// Requests that share the engine (runtime/engine.h Engine::run): a prompt is fed a slice at a time between the
// decoding requests' steps, so no request waits for another one's prompt, and a background request runs only while
// nothing else does. A mock model with conversations (tests/mock_lm.h: the logits are a function of the token
// prefix, whatever the chunking) and the engine's real loop; every forward is logged with its conversation, rows
// and time.
//   decoders + a long prompt    every request's tokens equal generate()'s alone; while a request decodes no more than
//                               a slice of the prompt is fed between two of its steps; the prefill's share of the time
//   alone, then joined          a prompt fed in whole chunks while alone, in slices once a decoder is beside it, in
//                               whole chunks again when that one has ended
//   a decoder, then a prompt    the decoder goes on beside the prompt that comes
//   two prompts                 the shorter one is fed first
//   cancelled                   inside its prefill beside a decoder: the decoder goes on, the retry reuses the rows
//                               fed; given up before its turn: nothing of it runs
//   background                  fed in Tuning::idle_slice rows; it waits while a request runs in another conversation
//                               and then finishes; a request that extends it takes its conversation and the rows fed
//   two with one prefix         start together with nothing stored: the second resumes the prefix the first one leaves
//   build/tests/test_prefill_share [tokenizer.json = data/packs/dsv41-syn/tokenizer.json]
// Prints PREFILL SHARE OK.
#include <atomic>
#include <cstdio>
#include <cstring>
#include <random>

#include "core/check.h"
#include "mock_lm.h"
#include "tokenizer/bpe.h"
using namespace xeno;
using xeno::testing::MockLM;

namespace {
struct Fwd {
  int conv, pos, rows;
  int32_t tok0;
  double t0, t1;
};
struct ConvLM : LanguageModel {
  static constexpr int N = 4;
  MockLM c[N];
  int cur = 0;
  std::vector<Fwd> log;
  ConvLM() {
    for (MockLM& m : c) m.base_us = 100, m.per_tok_us = 20, m.drafter = false;
  }
  void run(int k, const int32_t* t, int n, int pos, float* logits, int n_out) {
    Fwd f{k, pos, n, t[0], now_sec(), 0};
    c[k].forward(t, n, pos, logits, n_out);
    f.t1 = now_sec();
    log.push_back(f);
  }
  void forward(const int32_t* t, int n, int pos, float* logits, int n_out) override {
    run(cur, t, n, pos, logits, n_out);
  }
  void forward_multi(const ConvStep* q, int n) override {
    for (int i = 0; i < n; ++i) run(q[i].conv, q[i].tokens, q[i].n, q[i].pos, q[i].logits, q[i].n_out);
  }
  void reset() override { c[cur].reset(); }
  int vocab() const override { return c[0].V; }
  int max_chunk() const override { return 256; }
  int max_seq() const override { return 1 << 16; }
  int conversations() const override { return N; }
  void set_conv(int k) override { cur = k; }
  // the conversation store's state: the tokens
  size_t state_size(int pos) override { return (size_t)pos * 4; }
  void state_export(int pos, uint8_t* dst) override { memcpy(dst, c[cur].hist.data(), (size_t)pos * 4); }
  bool state_import(int pos, const uint8_t* src, size_t n) override {
    if (n != state_size(pos)) return false;
    std::vector<int32_t> t(pos);
    memcpy(t.data(), src, n);
    c[cur].reset();
    c[cur].set_tokens(t.data(), pos, 0);
    return true;
  }
};

Engine::Tuning g_tune;  // every Rig's engine

struct Rig {
  ConvLM* lm;
  std::unique_ptr<Engine> e;
  explicit Rig(const std::string& tj) {
    auto m = std::make_unique<ConvLM>();
    lm = m.get();
    e = std::make_unique<Engine>(std::unique_ptr<LanguageModel>(std::move(m)), std::make_unique<BpeTokenizer>(tj),
                                 std::vector<int32_t>{});
    e->tune = g_tune;
  }
};

GenRequest request(uint64_t seed, int prompt, int max_tokens) {
  GenRequest rq;
  std::mt19937_64 rng(seed);
  for (int i = 0; i < prompt; ++i) rq.prompt.push_back((int32_t)(rng() % 500));
  rq.max_tokens = max_tokens;
  rq.sampling.temperature = 0;
  rq.speculative = 0;
  return rq;
}

struct Member {
  Engine::Task m;
  std::vector<int32_t> got;
  bool done = false;
  explicit Member(const GenRequest& rq) {
    m.req = rq;
    m.on_text = [this](const std::string&, int32_t t) {
      if (t >= 0) got.push_back(t);
      return true;
    };
    m.on_done = [this] { done = true; };
  }
};

std::vector<int32_t> alone(const std::string& tj, const GenRequest& rq) {
  Rig r(tj);
  std::vector<int32_t> out;
  r.e->generate(rq, [&](const std::string&, int32_t t) {
    if (t >= 0) out.push_back(t);
    return true;
  });
  return out;
}
// the conversation a request's prompt went into (the prompts start with different tokens), and its rows fed
int conv_of(const std::vector<Fwd>& log, const GenRequest& rq) {
  for (const Fwd& f : log)
    if (f.pos == 0 && f.rows > 1 && f.tok0 == rq.prompt[0]) return f.conv;
  return -1;
}
int rows_of(const std::vector<Fwd>& log, int conv) {
  int n = 0;
  for (const Fwd& f : log)
    if (f.conv == conv && f.rows > 1) n += f.rows;
  return n;
}
}  // namespace

int main(int argc, char** argv) {
  const std::string tj = argc > 1 ? argv[1] : "data/packs/dsv41-syn/tokenizer.json";
  const int kSlice = 128;
  g_tune.prefill_slice = kSlice;
  const GenRequest rd1 = request(1, 40, 300), rd2 = request(2, 70, 300), rl = request(3, 6000, 8),
                   rs = request(4, 700, 8);
  const std::vector<int32_t> wd1 = alone(tj, rd1), wd2 = alone(tj, rd2), wl = alone(tj, rl), ws = alone(tj, rs);
  bool ok = true;
  auto check = [&](bool c, const char* what) {
    if (!c) printf("  FAIL: %s\n", what);
    ok &= c;
    return c;
  };

  XENO_CHECK(rd1.prompt[0] != rl.prompt[0] && rd2.prompt[0] != rl.prompt[0] && rs.prompt[0] != rl.prompt[0] &&
                 rs.prompt[0] != rd2.prompt[0],
             "the test's prompts must start with different tokens");
  {  // two decoders and a long prompt from the start
    Rig r(tj);
    Member d1(rd1), d2(rd2), l(rl);
    r.e->run({&d1.m, &d2.m, &l.m});
    const std::vector<Fwd>& log = r.lm->log;
    const int cl = conv_of(log, rl);
    size_t first_fill = log.size(), last_dec = 0;  // the stretch in which the prompt is fed beside the decoders
    for (size_t i = 0; i < log.size(); ++i) {
      if (log[i].conv == cl && log[i].rows > 1 && first_fill == log.size()) first_fill = i;
      if (log[i].conv != cl && log[i].rows == 1) last_dec = i;
    }
    int worst = 0, since = 0, slices = 0, steps = 0, steps_min = 1 << 30, big_after = 0;
    double t_fill = 0, t_dec = 0;
    for (size_t i = first_fill; i < log.size(); ++i) {
      const Fwd& f = log[i];
      if (f.conv != cl) {  // a decoder's step
        since = 0;
        ++steps;
        t_dec += f.t1 - f.t0;
      } else if (f.rows > 1 && i < last_dec) {
        if (slices) steps_min = std::min(steps_min, steps);
        steps = 0;
        ++slices;
        since += f.rows;
        worst = std::max(worst, since);
        t_fill += f.t1 - f.t0;
      } else if (f.rows > 1) {
        big_after = std::max(big_after, f.rows);
      }
    }
    const double share = t_fill / std::max(1e-9, t_fill + t_dec);
    printf(
        "decoders + a %zu-token prompt: %d slices beside the decoders, at most %d rows between two of their steps, at "
        "least "
        "%d steps between two slices, the prefill had %.0f %% of the time; chunks of %d rows once alone\n",
        rl.prompt.size(), slices, worst, steps_min, share * 100, big_after);
    check(d1.got == wd1 && d2.got == wd2 && l.got == wl, "tokens differ from the requests run alone");
    check(d1.done && d2.done && l.done, "a member did not finish");
    check(slices >= 4 && worst <= kSlice, "more than a slice of the prompt between two decode steps");
    check(steps_min >= 1, "two slices without a decode step between");
    check(share > 0.35 && share < 0.65, "the prefill's share of the time is not near Tuning::prefill_share");
    check(big_after == 256, "alone again, the prefill did not go back to whole chunks");
    check(rows_of(log, cl) == (int)rl.prompt.size(), "prompt rows fed twice or not at all");
    check(l.m.st.prefill_s > 0 && l.m.st.ready_s > l.m.st.prefill_s, "prefill_s / ready_s");
  }
  {  // a prompt alone for 3 chunks, then a decoder beside it, then alone again
    Rig r(tj);
    Member l(rl), d(rd1);
    int calls = 0;
    bool in = false;
    r.e->run({&l.m}, [&]() -> Engine::Task* {
      if (in || ++calls < 4) return nullptr;
      in = true;
      return &d.m;
    });
    const std::vector<Fwd>& log = r.lm->log;
    const int cl = conv_of(log, rl);
    int before = 0, beside = 0, after = 0, big_beside = 0;  // the prompt's rows by where the decoder was
    size_t first_dec = log.size(), last_dec = 0;
    for (size_t i = 0; i < log.size(); ++i)
      if (log[i].conv != cl) first_dec = std::min(first_dec, i), last_dec = i;
    for (size_t i = 0; i < log.size(); ++i) {
      const Fwd& f = log[i];
      if (f.conv != cl || f.rows <= 1) continue;
      if (i < first_dec)
        before += f.rows;
      else if (i < last_dec)
        beside += f.rows, big_beside = std::max(big_beside, f.rows);
      else
        after += f.rows;
    }
    printf(
        "alone for %d rows in chunks, %d rows beside a decoder (forwards of at most %d), %d rows alone again: %zu + "
        "%zu tokens\n",
        before, beside, big_beside, after, l.got.size(), d.got.size());
    check(before == 3 * 256, "the prompt alone was not fed in whole chunks until the decoder came");
    check(beside > 0 && big_beside <= kSlice, "beside the decoder the prompt was not fed in slices");
    check(after > 0, "the decoder did not end before the prompt was in (the test's sizes)");
    check(l.got == wl && d.got == wd1 && l.done && d.done, "tokens differ from the requests run alone");
    check(rows_of(log, cl) == (int)rl.prompt.size(), "prompt rows fed twice or not at all");
  }
  {  // the server's usual case: a request between two of its tokens when a long prompt comes
    Rig r(tj);
    Member d(rd1), l(rl);
    bool in = false;
    size_t log0 = 0;
    r.e->run({&d.m}, [&]() -> Engine::Task* {
      if (in || d.got.size() < 5) return nullptr;
      in = true;
      log0 = r.lm->log.size();
      return &l.m;
    });
    int steps_beside = 0;  // the decoder's steps before the long prompt was in
    const int cl = conv_of(r.lm->log, rl);
    for (size_t i = log0; i < r.lm->log.size(); ++i) {
      const Fwd& f = r.lm->log[i];
      if (f.conv == cl && f.rows > 1 && f.pos + f.rows == (int)rl.prompt.size()) break;
      steps_beside += f.conv != cl;
    }
    printf(
        "a request at its 5th token, then a %zu-token prompt beside it: %d decode steps before the prompt was in; %zu "
        "+ %zu "
        "tokens\n",
        rl.prompt.size(), steps_beside, d.got.size(), l.got.size());
    check(in && d.got == wd1 && l.got == wl && d.done && l.done, "tokens differ from the requests run alone");
    check(steps_beside >= 20, "the decoder waited for the prompt");
  }
  {  // a decoder, a long prompt and a shorter one that comes later: the shorter is fed first
    Rig r(tj);
    Member d(rd2), l(rl), s(rs);
    int calls = 0;
    bool admitted = false;
    r.e->run({&d.m, &l.m}, [&]() -> Engine::Task* {
      if (admitted || ++calls < 40) return nullptr;
      admitted = true;
      return &s.m;
    });
    const std::vector<Fwd>& log = r.lm->log;
    const int cl = conv_of(log, rl), cs = conv_of(log, rs);
    int before = 0, between = 0, after = 0,
        phase = 0;  // rows of the long prompt before / during / after the short one's
    for (const Fwd& f : log) {
      if (f.conv == cs && f.rows > 1 && phase == 0) phase = 1;
      if (f.conv == cl && f.rows > 1) (phase == 0 ? before : phase == 1 ? between : after) += f.rows;
      if (f.conv == cs && f.rows > 1 && f.pos + f.rows == (int)rs.prompt.size()) phase = 2;
    }
    printf(
        "a %zu-token prompt joins a %zu-token one's prefill: of the long one %d rows before, %d while the short one "
        "was fed, "
        "%d after\n",
        rs.prompt.size(), rl.prompt.size(), before, between, after);
    check(cs >= 0 && before > 0 && after > 0 && between == 0, "the long prompt was fed before the shorter one was in");
    check(d.got == wd2 && l.got == wl && s.got == ws && s.done && l.done && d.done,
          "tokens differ from the requests run alone");
  }
  {  // cancelled inside its prefill beside a decoder; one given up before its turn; the retry
    Rig r(tj);
    Member d(rd1), l(rl), q(rs);
    std::atomic<bool> gone{false}, never{true};
    l.m.req.cancel = &gone;
    q.m.req.cancel = &never;
    d.m.on_text = [&](const std::string&, int32_t t) {
      if (t >= 0) d.got.push_back(t);
      if (d.got.size() == 150) gone = true;
      return true;
    };
    r.e->run({&d.m, &l.m, &q.m});
    const int fed = rows_of(r.lm->log, conv_of(r.lm->log, rl));
    check(d.got == wd1 && d.done, "the decoder beside a cancelled prefill");
    check(l.m.st.cancelled && l.done && l.got.empty() && fed > 0 && fed < (int)rl.prompt.size(),
          "the prefill was not cancelled on its way");
    check(q.m.st.cancelled && q.done && q.m.st.prompt_tokens == 0 && conv_of(r.lm->log, rs) < 0,
          "a request given up before its turn ran");
    Member again(rl);
    r.e->run({&again.m});
    printf("cancelled after %d of %zu prompt rows beside a decoder; the retry reused %d\n", fed, rl.prompt.size(),
           again.m.st.reused_tokens);
    check(again.got == wl && again.done && again.m.st.reused_tokens == fed, "the retry of a cancelled prefill");
  }
  {  // a background prompt: slices while nothing else runs, waiting while a request does, taken over by its own
     // next turn
    const int kIdle = 192;
    g_tune.idle_slice = kIdle;
    Rig r(tj);
    GenRequest rb = rl;
    rb.prefill_only = rb.background = true;
    GenRequest next = rl;  // the turn the background prompt prepares: the same tokens and more
    for (int i = 0; i < 300; ++i) next.prompt.push_back((int32_t)(i * 7 % 500));
    Member b(rb), d(rd1), n(next);
    const std::vector<int32_t> wn = alone(tj, next);
    int calls = 0, stage = 0, fed_at_d = 0, fed_at_n = 0;
    const std::vector<Fwd>& log = r.lm->log;
    r.e->run({&b.m}, [&]() -> Engine::Task* {
      ++calls;
      if (stage == 0 && calls >= 4) {  // a request in another conversation
        stage = 1;
        fed_at_d = rows_of(log, conv_of(log, rl));
        return &d.m;
      }
      if (stage == 1 && d.done) {
        stage = 2;
        calls = 0;
        return nullptr;
      }
      if (stage == 2 && calls >= 4) {  // its own next turn, before it is through
        stage = 3;
        fed_at_n = rows_of(log, conv_of(log, rl));
        return &n.m;
      }
      return nullptr;
    });
    const int cb = conv_of(log, rl);
    int big = 0, during_d = 0;
    size_t d0 = log.size(), d1 = 0;
    for (size_t i = 0; i < log.size(); ++i)
      if (log[i].conv != cb) d0 = std::min(d0, i), d1 = i;
    for (size_t i = 0; i < log.size(); ++i) {
      const Fwd& f = log[i];
      if (f.conv != cb || f.rows <= 1) continue;
      if (rows_of(std::vector<Fwd>(log.begin(), log.begin() + (long)i + 1), cb) <= fed_at_n)
        big = std::max(big, f.rows);
      if (i > d0 && i < d1) during_d += f.rows;
    }
    printf(
        "a background prompt: %d rows before a request came, %d while that one ran, %d when its next turn took over "
        "(slices of at most %d); the turn reused %d\n",
        fed_at_d, during_d, fed_at_n, big, n.m.st.reused_tokens);
    check(stage == 3 && fed_at_d > 0 && fed_at_d < (int)rl.prompt.size(),
          "the background prompt did not start before the request");
    check(during_d == 0, "the background prompt was fed while a request ran");
    check(fed_at_n > fed_at_d && fed_at_n < (int)rl.prompt.size(),
          "the background prompt did not go on after the request");
    check(big <= kIdle, "a background forward of more than Tuning::idle_slice rows");
    check(b.done && b.m.st.cancelled && d.done && d.got == wd1, "the background request and the one beside it");
    check(n.done && n.got == wn && n.m.st.reused_tokens == fed_at_n, "its next turn did not go on from the rows fed");
    check(rows_of(log, cb) == (int)next.prompt.size(), "prompt rows fed twice or not at all");
  }
  {  // two requests with one prefix start together, in two conversations, with nothing stored
    const int kPrefix = 3000;
    GenRequest ra = request(5, kPrefix, 8), rb = ra;
    for (int i = 0; i < 500; ++i) ra.prompt.push_back((int32_t)((i * 11 + 3) % 500));
    for (int i = 0; i < 900; ++i) rb.prompt.push_back((int32_t)((i * 13 + 7) % 500));
    ra.share_at = rb.share_at = kPrefix;
    const std::vector<int32_t> wa = alone(tj, ra), wb = alone(tj, rb);
    for (const bool behind : {false, true}) {  // at once; or the second one while the first one is inside the prefix
      Rig r(tj);
      r.e->configure_park(0.1, "", 0, 0x1234);
      Member a(ra), b(rb);
      int calls = 0;
      bool in = false;
      if (behind)
        r.e->run({&a.m}, [&]() -> Engine::Task* {
          if (in || ++calls < 4) return nullptr;
          in = true;
          return &b.m;
        });
      else
        r.e->run({&a.m, &b.m});
      int fed = 0;
      for (const Fwd& f : r.lm->log) fed += f.rows > 1 ? f.rows : 0;
      printf("one prefix of %d tokens, the second request %s: resumed %d and %d, %d prompt rows fed of %zu + %zu\n",
             kPrefix, behind ? "inside the first one's prefill" : "with the first one", a.m.st.resumed_tokens,
             b.m.st.resumed_tokens, fed, ra.prompt.size(), rb.prompt.size());
      check(a.done && b.done && a.got == wa && b.got == wb, "tokens differ from the requests run alone");
      check(a.m.st.resumed_tokens == 0 && b.m.st.resumed_tokens == kPrefix && b.m.st.reused_tokens == kPrefix,
            "the second request did not resume the prefix the first one left");
      check(fed == (int)(ra.prompt.size() + rb.prompt.size()) - kPrefix, "the shared prefix was fed twice");
      check(b.m.st.ready_s > b.m.st.prefill_s, "the second request's wait is not in ready_s");
    }
  }
  printf("%s\n", ok ? "PREFILL SHARE OK" : "PREFILL SHARE FAIL");
  return ok ? 0 : 1;
}
