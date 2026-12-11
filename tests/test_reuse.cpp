// State reuse between requests (prefix cache / snapshot / rollback), the way the engine and the API server use it:
// every chat prefill is cut at the end of the history (GenRequest::snapshot_at), a snapshot is saved there and the
// generation header follows as a chunk of 2-3 tokens; later requests continue from the cache, restore the snapshot,
// or reset. test_snapshot covers a 100-token suffix without a drafter; this one covers the engine's shapes.
//
// Part 1, model level (logits). Reference B: reset, prefill. A, for prompt lengths around the chunk size and tails of
// 2 / 3 tokens:
//   a  reset, prefill cut at k = P - tail, snapshot_save(k), tail                    (the first request after a reset)
//   b  speculative steps (draft, recorded verify, rollback, ingest) and plain steps, snapshot_restore(k), tail again
//   c  reset, prefill again                                                           (another conversation, then back)
//   d  the same generation steps on A and B after the prompt                         (what the reply is made from)
// against B with the SAME chunking (cut at k, no snapshot): bit-identical, whatever the kernels. The cut itself: B
// with the tail fed one token at a time is bit-identical too (a tail of <= kDecodeMaxT rows is a decode step, and
// decode steps do not depend on their size: test_step_size). Against B prefilled in one go (no cut: what a request
// without reuse feeds) the last rows take the prefill path instead of the decode path: other kernels and sum orders,
// a rounding-level difference that the model's fp8 / fp4 activation quantisers amplify: printed, not judged.
//
// Part 2, engine level (tokens, greedy). One request sequence (short, long, short, the same short again, a second
// turn that extends the cache, a second turn that restores the snapshot) through one engine in three modes: reuse on;
// a reset before every request with the same snapshot cut; a reset and no snapshot (the server's --no-reuse). The
// first two feed the model the same chunks wherever the reused prefix was prefilled from position 0: tokens identical.
// The third, and the requests that continue from a cached prefix, see other chunk boundaries (see above): printed,
// not judged. Then three more passes that must repeat the tokens exactly: reuse on again; reuse on with every request
// made from a new thread; no reuse with every request made from a new thread. The pool runs worker 0 on the calling
// thread: model state kept per OS thread would give replies that depend on the requests before, which no
// single-threaded test sees.
//   build/tests/test_reuse <pack> [chunk = 128] [--part model|engine] [--no-drafter] [--context N]
//                          [--load mmap|direct] [--ceepuq DIR --ceepuq-tables FILE --ceepuq-plan FILE] [--chat FILE]
// --part: one part only. --no-drafter: the engine without its DSpark drafter (other K-split call counts per step).
// --chat FILE: part 2 only, as chat requests around the text of FILE with the replies printed (a real pack).
// Prints REUSE OK.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "core/check.h"
#include "kernels/cpu/gemv.h"
#include "model/dsv4.h"
#include "runtime/engine.h"

using namespace xeno;

namespace {
struct Diff {
  double md = 0;
  long n = 0;
};
Diff diff(const std::vector<float>& a, const std::vector<float>& b) {
  Diff d;
  for (size_t i = 0; i < a.size(); ++i) {
    const double x = std::fabs((double)a[i] - (double)b[i]);
    if (!(x == 0)) ++d.n;  // counts NaN too
    if (x > d.md || x != x) d.md = x != x ? 1e30 : x;
  }
  return d;
}

// the engine's prefill loop (Engine::generate): chunks of `chunk`, cut at `cut`, a snapshot there when `save`
void prefill(Dsv4Model& M, const std::vector<int32_t>& p, int from, int chunk, int cut, bool save, float* logits) {
  const int P = (int)p.size();
  auto chunk_at = [&](int q) {
    int n = std::min(chunk, P - q);
    if (cut > q && cut < q + n) n = cut - q;
    return n;
  };
  for (int pos = from; pos < P;) {
    const int n = chunk_at(pos);
    const bool last = pos + n == P;
    if (!last) M.prefetch_next(p.data() + pos + n, chunk_at(pos + n));
    M.forward(p.data() + pos, n, pos, last ? logits : nullptr, 1);
    if (M.has_drafter()) M.drafter_ingest(pos, n);
    pos += n;
    if (save && pos == cut && pos < P) M.snapshot_save(pos);
  }
}

// generation after `pos` committed tokens as the engine's speculative loop makes it: a draft, a recorded verify of T
// rows, a rollback to `keep`, the kept rows ingested; then a plain step. Returns the new length, the last logits in lg.
int generate(Dsv4Model& M, const std::vector<int32_t>& g, int pos, std::vector<float>& lg) {
  const int V = M.vocab();
  std::vector<float> lv((size_t)kDecodeMaxT * V);
  size_t gi = 0;
  const int shapes[][2] = {{6, 2}, {kDecodeMaxT, 1}, {3, 3}, {5, 4}, {2, 1}};  // {verify rows, kept}
  for (auto& s : shapes) {
    const int T = s[0], keep = s[1];
    if (M.has_drafter()) M.draft(g[gi], pos - 1, 0.f, 1);
    M.set_recording(true);
    M.forward(g.data() + gi, T, pos, lv.data(), T);
    M.set_recording(false);
    M.rollback(keep);
    if (M.has_drafter()) M.drafter_ingest(pos, keep);
    pos += keep;
    gi += T;
    M.forward(g.data() + gi, 1, pos, lv.data(), 1);  // a step without drafts: nothing recorded
    if (M.has_drafter()) M.drafter_ingest(pos, 1);
    pos += 1;
    gi += 1;
  }
  lg.assign(lv.begin(), lv.begin() + V);
  return pos;
}

bool model_part(const std::string& pack_dir, int chunk, bool drafter) {
  Pack pack(pack_dir, LoadMode::Mmap);
  ThreadPool pool(topology());
  Dsv4Options o;
  o.max_seq = 4096;
  o.max_chunk = chunk;
  o.drafter = drafter;
  Dsv4Model A(pack, pool, o), B(pack, pool, o);
  const int V = A.vocab();
  std::mt19937 r(11);
  bool ok = true;
  printf("model level (chunk %d, drafter %s): A (snapshot at P - tail) against B\n", chunk,
         A.has_drafter() ? "on" : "off");
  auto judge = [&](const char* what, const std::vector<float>& a, const std::vector<float>& b, bool counted) {
    const Diff d = diff(a, b);
    const bool good = d.n == 0;
    printf("    %-58s %7ld of %d logits differ, max |d| %.3g  %s\n", what, d.n, V, d.md,
           good      ? "identical"
           : counted ? "FAIL"
                     : "(information)");
    if (counted) ok &= good;
  };
  const int cases[][2] = {{20, 3}, {700, 3}, {chunk + 3, 3}, {chunk + 2, 2}, {2 * chunk + 9, 2}, {333, 2}};
  for (auto& cs : cases) {
    const int P = cs[0], tail = cs[1], k = P - tail;
    std::vector<int32_t> p(P), g(64);
    for (auto& t : p) t = 1000 + r() % 100000;
    for (auto& t : g) t = 1000 + r() % 100000;
    std::vector<float> la(V), lb(V), l1(V), ga, gb;
    printf("  P = %d, tail %d\n", P, tail);
    B.reset();
    prefill(B, p, 0, chunk, -1, false, l1.data());  // one go: what a request without reuse feeds
    B.reset();
    prefill(B, p, 0, chunk, k, false, lb.data());  // the same chunks as A, no snapshot
    judge("B cut at k vs B in one go (prefill path for the tail)", lb, l1, false);
    {  // the tail one token at a time
      std::vector<float> lt(V);
      std::vector<int32_t> head(p.begin(), p.begin() + k);
      B.reset();
      prefill(B, head, 0, chunk, -1, false, nullptr);
      for (int q = k; q < P; ++q) {
        B.forward(p.data() + q, 1, q, lt.data(), 1);
        if (B.has_drafter()) B.drafter_ingest(q, 1);
      }
      judge("B cut at k vs B with the tail token by token", lb, lt, true);
    }
    A.reset();
    prefill(A, p, 0, chunk, k, true, la.data());
    judge("a  reset, prefill, snapshot_save(k), tail", la, lb, true);
    generate(A, g, P, ga);
    XENO_CHECK(A.snapshot_restore(k), "snapshot_restore({}) failed", k);
    prefill(A, p, k, chunk, k, true, la.data());
    judge("b  generation, snapshot_restore(k), tail", la, lb, true);
    A.reset();
    prefill(A, p, 0, chunk, k, true, la.data());
    judge("c  reset, prefill again", la, lb, true);
    generate(A, g, P, ga);
    generate(B, g, P, gb);
    judge("d  generation steps after the prompt", ga, gb, true);
  }
  return ok;
}

struct Req {
  std::string what;
  std::vector<int32_t> prompt;
  int snapshot_at = -1;
  bool same_chunks = true;  // reuse on feeds the chunks a reset + snapshot cut would (no prefix continued from a cache)
  // chat mode: the messages; `follow` = a second turn (the request before + this engine's reply to it + follow)
  std::vector<ChatMessage> msgs;
  std::string follow;
  // token mode: a second turn built from the request before: 1 = its prompt + reply + these tokens (extends the
  // cache), 2 = its history (prompt up to the snapshot) + these tokens (restores the snapshot)
  int turn2 = 0;
};

struct Reply {
  std::vector<int32_t> toks;
  std::string text;
  int prompt = 0, reused = 0;
};

// mode 0: reuse on; 1: a reset before every request, the snapshot cut kept; 2: a reset and no snapshot (--no-reuse)
// threads: every request from a thread of its own, as an HTTP server's handler threads call the engine (the pool runs
// worker 0 on the calling thread: nothing a request computes may depend on which thread that is)
std::vector<Reply> run_engine(Engine& e, std::vector<Req> reqs, int mode, int chunk, int max_tokens,
                              bool threads = false) {
  std::vector<Reply> out;
  for (size_t i = 0; i < reqs.size(); ++i) {
    Req& q = reqs[i];
    GenRequest rq;
    if (!q.msgs.empty() || !q.follow.empty()) {
      if (!q.follow.empty()) {
        q.msgs = reqs[i - 1].msgs;
        q.msgs.push_back({"assistant", out[i - 1].text});
        q.msgs.push_back({"user", q.follow});
      }
      ChatOptions co;
      co.thinking = false;
      e.chat_request(rq, q.msgs, co);
    } else {
      if (q.turn2 == 1) {
        std::vector<int32_t> p = reqs[i - 1].prompt;
        p.insert(p.end(), out[i - 1].toks.begin(), out[i - 1].toks.end());
        p.insert(p.end(), q.prompt.begin(), q.prompt.end());
        q.prompt = p;
        q.snapshot_at = (int)p.size() - 3;
      } else if (q.turn2 == 2) {
        std::vector<int32_t> p(reqs[i - 1].prompt.begin(), reqs[i - 1].prompt.begin() + reqs[i - 1].snapshot_at);
        p.insert(p.end(), q.prompt.begin(), q.prompt.end());
        q.prompt = p;
        q.snapshot_at = (int)p.size() - 2;
      }
      rq.prompt = q.prompt;
      rq.snapshot_at = q.snapshot_at;
    }
    rq.max_tokens = max_tokens;
    rq.sampling.temperature = 0;
    rq.chunk = chunk;
    if (mode == 2) rq.snapshot_at = -1;
    Reply r;
    GenStats st;
    auto serve = [&] {
      if (mode >= 1) e.reset_cache();
      st = e.generate(rq, [&](const std::string& piece, int32_t t) {
        if (t >= 0) r.toks.push_back(t);
        r.text += piece;
        return true;
      });
    };
    if (threads)
      std::thread(serve).join();
    else
      serve();
    XENO_CHECK(st.error.empty(), "{}", st.error);
    r.prompt = st.prompt_tokens;
    r.reused = st.reused_tokens;
    out.push_back(r);
  }
  return out;
}

std::string shown(const std::string& s, size_t n) {
  std::string o;
  for (char ch : s.substr(0, n)) o += ch == '\n' ? ' ' : ch;
  return o;
}

// chat_file: "" = random token prompts (the synthetic pack); else chat requests around that text (a real pack: a
// sequence of short and long requests and second turns, as an API client sends them), the replies printed
bool engine_part(EngineOptions o, int chunk, const std::string& chat_file) {
  const bool chat = !chat_file.empty();
  std::mt19937 r(23);
  auto rnd = [&](int n) {
    std::vector<int32_t> v(n);
    for (auto& t : v) t = 1000 + r() % 100000;
    return v;
  };
  std::vector<Req> reqs;
  auto tok = [&](const char* what, std::vector<int32_t> p, int snap, int turn2 = 0, bool same = true) {
    Req q;
    q.what = what;
    q.prompt = std::move(p);
    q.snapshot_at = snap;
    q.turn2 = turn2;
    q.same_chunks = same;
    reqs.push_back(q);
  };
  auto msg = [&](const char* what, const std::string& user, const std::string& follow = "", bool same = true) {
    Req q;
    q.what = what;
    if (follow.empty()) q.msgs = {{"user", user}};
    q.follow = follow;
    q.same_chunks = same;
    reqs.push_back(q);
  };
  // requests whose reused prefix was not prefilled from position 0 in chunks of `chunk` see other chunk boundaries
  // than a reset + cut: the two second turns
  if (chat) {
    const std::string text = read_file(chat_file).substr(0, 2400);
    const std::string S = "What is 17 * 23? One short sentence.", P = "Name the capital of France in one word.";
    const std::string Lq = "Give a one-sentence summary of this text.\n\n";
    msg("1 short S", S);
    msg("2 long L", Lq + text);
    msg("3 short P after long", P);
    msg("4 short P again (snapshot)", P);
    msg("5 short S (reset after short)", S);
    msg("6 medium", Lq + text.substr(0, 600));
    msg("7 short P after medium", P);
    msg("8 short S", S);
    msg("9 turn 2 of S", "", "Now multiply that result by 2. One short sentence.", false);
    msg("10 long L again", Lq + text);
    msg("11 turn 2 of L", "", "Which programming language is that text about? One word.", false);
    msg("12 short P", P);
  } else {
    const std::vector<int32_t> S = rnd(20), Lg = rnd(700), Pp = rnd(25), Md = rnd(200);
    tok("1 short S", S, 17);
    tok("2 long L (700)", Lg, 697);
    tok("3 short P after long", Pp, 22);
    tok("4 short P again (snapshot)", Pp, 22);
    tok("5 short S (reset after short)", S, 17);
    tok("6 medium M (200)", Md, 197);
    tok("7 short P after medium", Pp, 22);
    tok("8 short S", S, 17);
    tok("9 turn 2: extends the cache", rnd(30), -1, 1, false);
    tok("10 long L again", Lg, 697);
    tok("11 turn 2: restores the snapshot", rnd(12), -1, 2, false);
    tok("12 short P", Pp, 22);
  }
  Engine e(o);
  const int max_tokens = chat ? 40 : 20;
  // one engine, the three modes one after the other (a real pack is loaded once); reuse on comes last and starts from
  // the state the mode before left, as a server does
  const auto off = run_engine(e, reqs, 2, chunk, max_tokens);
  const auto cut = run_engine(e, reqs, 1, chunk, max_tokens);
  const auto on = run_engine(e, reqs, 0, chunk, max_tokens);
  const auto on2 = run_engine(e, reqs, 0, chunk, max_tokens);           // and again: the replies must repeat
  const auto thr = run_engine(e, reqs, 0, chunk, max_tokens, true);     // and from a new thread per request
  const auto offthr = run_engine(e, reqs, 2, chunk, max_tokens, true);  // --no-reuse from a new thread per request
  printf("engine level (chunk %d): reuse on against a reset before every request (same snapshot cut / no snapshot)\n",
         chunk);
  bool ok = true;
  for (size_t i = 0; i < reqs.size(); ++i) {
    const bool a = on[i].toks == cut[i].toks, b = on[i].toks == off[i].toks, c2 = on[i].toks == on2[i].toks;
    const bool d = on[i].toks == thr[i].toks, d2 = off[i].toks == offthr[i].toks;
    const bool count_a = reqs[i].same_chunks;
    printf("  %-34s %5d tok, reused %5d / %5d   vs reset + cut: %-9s %-13s vs no reuse: %-9s %-13s repeat: %s\n",
           reqs[i].what.c_str(), on[i].prompt, on[i].reused, on2[i].reused, a ? "identical" : "DIFFER",
           a         ? ""
           : count_a ? "FAIL"
                     : "(information)",
           b ? "identical" : "DIFFER", b ? "" : "(information)", c2 ? "identical" : "DIFFER FAIL");
    if (!d) printf("      from a thread of its own (reused %d): DIFFER FAIL\n", thr[i].reused);
    if (chat) {
      printf("      no reuse   : %s\n", shown(off[i].text, 110).c_str());
      if (!a || !b) printf("      reset + cut: %s\n", shown(cut[i].text, 110).c_str());
      if (!a || !b) printf("      reuse on   : %s\n", shown(on[i].text, 110).c_str());
      if (!c2) printf("      reuse again: %s\n", shown(on2[i].text, 110).c_str());
      if (!d) printf("      own thread : %s\n", shown(thr[i].text, 110).c_str());
      if (!d2) printf("      no reuse, own thread: %s\n", shown(offthr[i].text, 110).c_str());
    }
    ok &= a || !count_a;
    if (!d2) printf("      no reuse, from a thread of its own: DIFFER FAIL\n");
    ok &= c2 && d && d2;  // the same calls again, whichever thread makes them
  }
  // the reuse itself must have happened: the snapshot at the repeated request, most of the prompt at the second turns
  const bool used = on[3].reused > 0 && on[8].reused > on[7].prompt - 8 && on[10].reused > on[9].prompt - 8;
  if (!used)
    printf("  reuse did not engage (requests 4 / 9 / 11 reused %d / %d / %d tokens)\n", on[3].reused, on[8].reused,
           on[10].reused);
  return ok && used;
}
}  // namespace

int main(int argc, char** argv) {
  XENO_CHECK(argc >= 2,
             "usage: test_reuse <pack> [chunk = 128] [--part model|engine] [--chat FILE] [--ceepuq DIR "
             "--ceepuq-tables FILE --ceepuq-plan FILE] [--context N] [--load mmap|direct] [--no-drafter]");
  EngineOptions o;
  o.pack_dir = argv[1];
  o.load = LoadMode::Mmap;
  o.max_seq = 4096;
  o.park_gb = 0;
  int chunk = 128;
  std::string chat_file, part;
  for (int i = 2; i < argc; ++i) {
    const std::string s = argv[i];
    auto next = [&] {
      XENO_CHECK(i + 1 < argc, "{} needs a value", s);
      return std::string(argv[++i]);
    };
    if (s == "--chat")
      chat_file = next();
    else if (s == "--part")
      part = next();
    else if (s == "--ceepuq")
      o.ceepuq_dir = next();
    else if (s == "--ceepuq-tables")
      o.ceepuq_tables = next();
    else if (s == "--ceepuq-plan")
      o.ceepuq_plan = next();
    else if (s == "--context")
      o.max_seq = std::stoi(next());
    else if (s == "--load")
      o.load = next() == "direct" ? LoadMode::Direct : LoadMode::Mmap;
    else if (s == "--no-drafter")
      o.drafter = false;
    else
      chunk = std::stoi(s);
  }
  o.max_chunk = chunk;
  XENO_CHECK(part.empty() || part == "model" || part == "engine", "--part model|engine, not {}", part);
  const bool only_engine = !chat_file.empty() || part == "engine", only_model = part == "model";
  bool ok = true;
  if (!only_engine) ok &= model_part(argv[1], chunk, o.drafter);
  if (!only_model) ok &= engine_part(o, chunk, chat_file);
  printf("%s\n", ok ? "REUSE OK" : "REUSE FAILED");
  return ok ? 0 : 1;
}
