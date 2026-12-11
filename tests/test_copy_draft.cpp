// In-context copy drafter (runtime/copy_draft.h): the index / draft rule on hand-made token sequences, the refutation
// memory, the cursor (a followed source, a resumed copy, a repeated replacement), text regions (code blocks, tool
// calls), a 200 K-token context (hash-chain growth, lookup cost), and the engine's two draft lanes around a mock model
// whose greedy continuation copies from its context 90 % of the time: greedy output must be identical for plain
// decoding, fixed and adaptive draft lengths, with the copy lane off and on, and for a model without a drafter (copy
// lane only); a sampled request's drafts are never cut by the refutation memory; a stop string inside accepted drafts
// leaves the conversation the next turn extends.
//   build/tests/test_copy_draft [tokenizer.json = data/packs/dsv41-syn/tokenizer.json]
// Prints COPY DRAFT OK.
#include <fmt/format.h>

#include <cstdio>
#include <random>

#include "mock_lm.h"
#include "runtime/copy_draft.h"
#include "runtime/engine.h"
#include "test_util.h"

using namespace xeno;
using xeno::testing::MockLM;

namespace {

std::string vec_str(const std::vector<int32_t>& v) {
  std::string s;
  for (int32_t x : v) s += fmt::format(" {}", x);
  return s;
}

std::vector<float> g_conf;  // classes of the last draft_of() / drafts below
CopyDrafter::Draft draft_of(const std::vector<int32_t>& seq, int kmax, std::vector<int32_t>& out) {
  CopyDrafter d;
  d.set_context(seq.data(), seq.size());
  return d.draft(kmax, out, g_conf);
}
int cls(size_t i) { return i < g_conf.size() ? CopyDrafter::conf_class(g_conf[i]) : -1; }
std::string cls_str() {
  std::string s;
  for (float c : g_conf) s += fmt::format(" {}", CopyDrafter::conf_class(c));
  return s;
}

void unit_tests() {
  printf(
      "the offer on hand-made sequences (the continuation of the longest match, classed; the gate decides the "
      "length):\n");
  std::vector<int32_t> out;
  // too short / no earlier occurrence
  TEST_CHECK(draft_of({1, 2, 3}, 7, out).n == 0, "no earlier gram");
  TEST_CHECK(draft_of({1, 2, 3, 4, 5, 6, 7, 8}, 7, out).n == 0, "no repeat");
  // one earlier occurrence of the gram, match 3: the whole continuation, first token class 0 (short, alone), then the
  // short-match offset classes
  {
    CopyDrafter::Draft r = draft_of({1, 2, 3, 4, 5, 6, 1, 2, 3}, 7, out);
    TEST_CHECK(r.n == 6 && out == std::vector<int32_t>({4, 5, 6, 1, 2, 3}) && r.match == 3 && r.agree == 1 &&
                   r.cands == 1 && cls(0) == 0 && cls(1) == 6 && cls(2) == 8 && cls(3) == 8 && cls(4) == 8 &&
                   cls(5) == 8,
               "got n={} match={} agree={}:{} classes:{}", r.n, r.match, r.agree, vec_str(out), cls_str());
  }
  // a 12-token match: long regime (classes 11, 12), kmax tokens
  {
    std::vector<int32_t> a, seq;
    for (int i = 10; i < 22; ++i) a.push_back(i);
    seq = a;
    for (int32_t t : {99, 98, 97, 96, 95, 94, 93}) seq.push_back(t);
    seq.insert(seq.end(), a.begin(), a.end());
    CopyDrafter::Draft r = draft_of(seq, 7, out);
    TEST_CHECK(r.n == 7 && out == std::vector<int32_t>({99, 98, 97, 96, 95, 94, 93}) && r.match == 12 && cls(0) == 11 &&
                   cls(1) == 12 && cls(6) == 12,
               "got n={} match={}:{} classes:{}", r.n, r.match, vec_str(out), cls_str());
    r = draft_of(seq, 3, out);
    TEST_CHECK(r.n == 3 && out == std::vector<int32_t>({99, 98, 97}), "kmax 3: n={}:{}", r.n, vec_str(out));
  }
  // two equally long matches that disagree on the next token: the most recent is offered, its first token a minority
  // (class 1), every later token "past the candidates' agreement" (13) — the gate's calibration decides
  {
    CopyDrafter::Draft r = draft_of({1, 2, 3, 4, 7, 7, 7, 1, 2, 3, 5, 8, 8, 8, 1, 2, 3}, 7, out);
    TEST_CHECK(r.n == 7 && out[0] == 5 && r.consensus == 0 && r.agree == 1 && r.cands == 2 && cls(0) == 1 &&
                   cls(1) == 13 && cls(2) == 13 && cls(3) == 13,
               "got n={} consensus={} agree={}:{} classes:{}", r.n, r.consensus, r.agree, vec_str(out), cls_str());
  }
  // the more recent match is longer (4): it alone counts for the consensus (over itself), but the shorter candidate
  // disagrees on the first token: a minority of one in two
  {
    CopyDrafter::Draft r = draft_of({0, 1, 2, 3, 4, 7, 7, 5, 1, 2, 3, 6, 8, 8, 5, 1, 2, 3}, 7, out);
    TEST_CHECK(r.n == 7 && out[0] == 6 && out[1] == 8 && r.match == 4 && r.agree == 1 && r.consensus == 7 &&
                   cls(0) == 1 && cls(1) == 6,
               "got n={} match={} agree={} consensus={}:{} classes:{}", r.n, r.match, r.agree, r.consensus,
               vec_str(out), cls_str());
  }
  // two agreeing matches of length 3 that part after one token: consensus 1, first token class 3 (short, unanimous),
  // the rest past the agreement
  {
    CopyDrafter::Draft r = draft_of({1, 2, 3, 4, 5, 9, 1, 2, 3, 4, 6, 8, 1, 2, 3}, 7, out);
    TEST_CHECK(
        r.n == 6 && out[0] == 4 && out[1] == 6 && r.agree == 2 && r.consensus == 1 && cls(0) == 3 && cls(1) == 13,
        "got n={} agree={} consensus={}:{} classes:{}", r.n, r.agree, r.consensus, vec_str(out), cls_str());
    // the same with the separator repeated: the recent match is longer (…9 1 2 3) and counts alone for the
    // consensus; the older one still agrees on the first token (unanimous)
    r = draft_of({1, 2, 3, 4, 5, 9, 1, 2, 3, 4, 6, 9, 1, 2, 3}, 7, out);
    TEST_CHECK(r.n == 6 && out == std::vector<int32_t>({4, 6, 9, 1, 2, 3}) && r.match == 4 && r.agree == 2 &&
                   cls(0) == 3 && cls(1) == 6,
               "got n={} match={} agree={}:{} classes:{}", r.n, r.match, r.agree, vec_str(out), cls_str());
  }
  // refutation: a rejected draft is not proposed again in the same context; the committed token clears it
  {
    CopyDrafter d;
    std::vector<int32_t> seq = {1, 2, 3, 4, 5, 6, 1, 2, 3};
    d.set_context(seq.data(), seq.size());
    TEST_CHECK(d.draft(7, out, g_conf).n == 6 && out[0] == 4, "before refute");
    d.refute(4);
    TEST_CHECK(d.draft(7, out, g_conf).n == 0, "after refute: n={}", out.size());
    const int32_t m[3] = {4, 9, 9};
    TEST_CHECK(d.unrefuted(m, 3) == 0, "model draft starting with the refuted token is cut to 0");
    const int32_t m2[3] = {9, 4, 9};
    TEST_CHECK(d.unrefuted(m2, 3) == 3, "the refutation is context-specific (4 after 2,3,9 is fine): {}",
               d.unrefuted(m2, 3));
    d.append(5);  // the target committed 5 here
    d.append(1);
    d.append(2);
    d.append(3);
    // two earlier occurrences, → 4 (refuted here, older) and → 5 (most recent): the recent one is offered, a minority
    // of one in two
    CopyDrafter::Draft r = d.draft(7, out, g_conf);
    TEST_CHECK(r.n == 4 && out[0] == 5 && r.consensus == 0 && cls(0) == 1,
               "disagreeing followers: n={} consensus={}:{} classes:{}", r.n, r.consensus, vec_str(out), cls_str());
    d.append(4);  // committed 4 after all → no longer refuted
    d.append(1);
    d.append(2);
    d.append(3);
    r = d.draft(7, out, g_conf);  // occurrences → 4, → 5, → 4: the most recent (→ 4) is offered, a majority of 2 in 3
    TEST_CHECK(r.n == 4 && out[0] == 4 && r.agree == 2 && r.cands == 3 && cls(0) == 2,
               "cleared refutation: n={} agree={}:{} classes:{}", r.n, r.agree, vec_str(out), cls_str());
  }
  // the refutation memory's committed streak classes the tokens it has seen committed ≥ 2 times in a row in their
  // context (14 at the first position, 15 later) — only tokens the target committed (append) count; the same
  // sequence as a prompt (set_context) has no streaks
  {
    std::vector<int32_t> seq = {1, 2, 3, 4, 5, 6, 7, 50, 1, 2, 3, 4, 5, 6, 7, 51, 60, 1, 2, 3};
    CopyDrafter d;
    for (int32_t t : seq) d.append(t);
    CopyDrafter::Draft r = d.draft(7, out, g_conf);
    TEST_CHECK(r.n == 7 && out == std::vector<int32_t>({4, 5, 6, 7, 51, 60, 1}) && r.agree == 2 && r.consensus == 4 &&
                   cls(0) == 14 && cls(1) == 15 && cls(3) == 15 && cls(4) == 13,
               "got n={} agree={} consensus={}:{} classes:{}", r.n, r.agree, r.consensus, vec_str(out), cls_str());
    r = draft_of(seq, 7, out);
    TEST_CHECK(r.n == 7 && cls(0) == 3 && cls(1) == 6 && cls(4) == 13, "prompt only: got n={} classes:{}", r.n,
               cls_str());
    d.reset();
    for (int32_t t : seq) d.append(t);
    r = d.draft(7, out, g_conf);
    TEST_CHECK(r.n == 7 && cls(0) == 14, "reset clears the memory: got n={} classes:{}", r.n, cls_str());
  }
  // extending the index one token at a time and rebuilding it from scratch give the same index
  {
    std::mt19937 rng(11);
    std::vector<int32_t> seq(5000);
    for (auto& t : seq) t = (int32_t)(rng() % 12);
    CopyDrafter a;
    std::vector<int32_t> oa, ob;
    int differ = 0, nonzero = 0;
    for (size_t i = 0; i < seq.size(); ++i) {
      a.set_context(seq.data(), i + 1);  // extends
      CopyDrafter b;
      b.set_context(seq.data(), i + 1);  // rebuilds
      std::vector<float> ca, cb;
      CopyDrafter::Draft ra = a.draft(7, oa, ca), rb = b.draft(7, ob, cb);
      if (ra.n != rb.n || oa != ob || ca != cb) ++differ;
      if (ra.n) ++nonzero;
    }
    TEST_CHECK(differ == 0 && nonzero > 1000, "extend vs rebuild: {} differ, {} non-empty drafts", differ, nonzero);
  }
}

void big_context() {
  printf("200 K-token context (hash-chain growth, planted phrases, lookup cost):\n");
  std::mt19937 rng(5);
  const int N = 200000, P = 300, PL = 24;
  std::vector<int32_t> seq;
  seq.reserve(N + 3 * P * PL);
  std::vector<std::vector<int32_t>> phrases(P, std::vector<int32_t>(PL));
  for (auto& ph : phrases)
    for (auto& t : ph) t = (int32_t)(rng() % 120000) + 100;  // never collides with the filler below
  std::uniform_int_distribution<int> filler(0, 99);
  std::vector<size_t> probe;  // positions right after a planted phrase's first 3 tokens (3rd copy)
  for (int copy = 0; copy < 3; ++copy) {
    for (int p = 0; p < P; ++p) {
      for (int i = 0; i < N / (3 * P); ++i) seq.push_back(filler(rng));
      if (copy == 2) probe.push_back(seq.size() + 3);
      seq.insert(seq.end(), phrases[p].begin(), phrases[p].end());
    }
  }
  CopyDrafter d;
  std::vector<int32_t> out;
  const double t0 = now_sec();
  for (int32_t t : seq) d.append(t);
  const double t_build = now_sec() - t0;
  // the drafter after the 3rd copy's first 3 tokens must draft the phrase's continuation
  int ok = 0, len_sum = 0;
  CopyDrafter probe_d;
  for (int p = 0; p < P; ++p) {
    probe_d.set_context(seq.data(), probe[p]);
    CopyDrafter::Draft r = probe_d.draft(7, out, g_conf);
    bool good = r.n >= 1;
    for (int i = 0; i < r.n && good; ++i) good = out[i] == phrases[p][3 + i];
    ok += good;
    len_sum += r.n;
  }
  TEST_CHECK(ok == P, "{} of {} planted phrases drafted correctly", ok, P);
  printf("  planted phrases: %d/%d continued, %.2f tokens offered per draft (match 3, the continuation to kmax)\n", ok,
         P, (double)len_sum / P);
  // lookup cost on the full context (printed, not asserted: timings are not a regression metric on the dev host)
  const double t1 = now_sec();
  int n_drafts = 0, n_nonzero = 0;
  for (int i = 0; i < 20000; ++i) {
    d.append(filler(rng));
    n_nonzero += d.draft(7, out, g_conf).n > 0;
    ++n_drafts;
  }
  const double us = (now_sec() - t1) * 1e6 / n_drafts;
  printf(
      "  build %.1f ms for %zu tokens (%.1f MB), %.2f us per append + draft at %zu tokens (%d of %d drafts non-empty, "
      "filler alphabet 100)\n",
      t_build * 1e3, seq.size(), d.bytes() / 1e6, us, d.size(), n_nonzero, n_drafts);
}

// ---- the mock model (tests/mock_lm.h) with copy_p = 0.9: its greedy continuation copies from its context 90 % of the
// time
constexpr int kMockV = 256;

struct Run {
  std::vector<int32_t> out;
  GenStats st;
};
Run run(Engine& eng, const GenRequest& rq0, int spec) {
  GenRequest rq = rq0;
  rq.speculative = spec;
  Run r;
  eng.reset_cache();
  r.st = eng.generate(rq, [&](const std::string&, int32_t t) {
    if (t >= 0) r.out.push_back(t);
    return true;
  });
  return r;
}
void report(const char* name, const Run& r, bool same) {
  const GenStats& st = r.st;
  std::string ks;
  for (size_t k = 0; k < st.spec_k_count.size(); ++k) ks += fmt::format(" {}", st.spec_k_count[k]);
  printf(
      "  %-28s %3zu tokens %.3f s, %3d steps, %.2f tok/step, accepted %5.1f %%; copy lane %3d steps %3d drafted %3d "
      "accepted; "
      "%d model drafts cut; steps per k:%s  %s\n",
      name, r.out.size(), st.decode_s, st.spec_steps, (double)st.gen_tokens / std::max(1, st.spec_steps),
      100.0 * st.spec_accepted / std::max(1, st.spec_drafted), st.copy_steps, st.copy_drafted, st.copy_accepted,
      st.refuted_cut, ks.c_str(), same ? "identical" : "DIFFERS");
}

// The refutation memory must not cut a sampled request's model drafts: the cut looks at the draft token itself, and a
// length that depends on the draft it is about to verify is not exact under sampling (runtime/spec.h). Refutations are
// only recorded by greedy requests, but a sampled request that continues a greedy one inherits its memory (its
// context extends the greedy run's). A model whose text is 1 2 3 x, 1 2 3 y, ... (a different token after every
// "1 2 3") and whose drafter always proposes 99 there: the greedy run rejects 99 once and cuts that draft from then on;
// the sampled continuation must verify it every time.
class RefLM : public LanguageModel {
 public:
  static constexpr int kV = 128, kWrong = 99;
  static int32_t text(int i) { return i % 4 == 3 ? 50 + (i / 4) % 40 : 1 + i % 4; }
  void forward(const int32_t*, int n, int pos, float* logits, int n_out) override {
    if (!logits) return;
    for (int r = 0; r < n_out; ++r) {
      float* lg = logits + (size_t)r * kV;
      for (int v = 0; v < kV; ++v) lg[v] = 0.f;
      lg[text(pos + n - n_out + r + 1)] = 12.f;  // the token after this row's position
    }
  }
  void reset() override {}
  int vocab() const override { return kV; }
  int max_chunk() const override { return 64; }
  int max_seq() const override { return 1 << 20; }
  bool has_drafter() const override { return true; }
  int draft_max() const override { return 15; }
  int draft_default() const override { return 15; }
  bool draft_block() const override { return true; }
  void draft(int32_t, int pos, int k, float, uint64_t, std::vector<int32_t>& toks, std::vector<float>& probs,
             std::vector<float>&, std::vector<float>*, const DraftController::Stop*) override {
    for (int i = 0; i < k; ++i) {  // the anchor is at pos + 1: drafts for pos + 2 ...
      toks.push_back((pos + 2 + i) % 4 == 3 ? kWrong : text(pos + 2 + i));  // always wrong after "1 2 3"
      probs.push_back(1.f);
    }
  }
};

void refuted_sampled(const std::string& tj) {
  Engine eng(std::unique_ptr<LanguageModel>(new RefLM()), std::make_unique<BpeTokenizer>(tj), std::vector<int32_t>{});
  eng.tune.copy_draft = 2;
  GenRequest rq;
  for (int i = 0; i < 8; ++i) rq.prompt.push_back(RefLM::text(i));
  rq.max_tokens = 120;
  rq.sampling.temperature = 0;
  Run g = run(eng, rq, 15);  // fixed length 15: the copy lane drafts only when its gate keeps all 15
  GenRequest rq2 = rq;
  rq2.prompt.insert(rq2.prompt.end(), g.out.begin(), g.out.end());
  rq2.sampling.temperature = 0.8f;
  rq2.sampling.seed = 9;
  Run s = run(eng, rq2, 15);
  report("greedy run", g, true);
  report("its sampled continuation", s, true);
  printf("  model drafts cut as refuted: greedy run %d, sampled continuation %d\n", g.st.refuted_cut, s.st.refuted_cut);
  TEST_CHECK(g.st.refuted_cut > 0, "the greedy run never used the refutation memory: nothing to inherit");
  TEST_CHECK(s.st.refuted_cut == 0, "a sampled request's drafts were cut by the refutation memory ({})",
             s.st.refuted_cut);
}

void engine_tests(const std::string& tj) {
  printf("engine generate loop on a copying mock model (greedy output must not depend on the draft lanes):\n");
  GenRequest rq;
  std::mt19937 rng(21);
  std::vector<int32_t> phrase(30);
  for (auto& t : phrase) t = 1 + (int32_t)(rng() % (kMockV - 1));
  for (int rep = 0; rep < 2; ++rep) rq.prompt.insert(rq.prompt.end(), phrase.begin(), phrase.end());
  rq.max_tokens = 240;
  rq.sampling.temperature = 0;
  auto make = [&](bool copy_on, bool drafter) {
    auto* mm = new MockLM();
    mm->V = kMockV;
    mm->copy_p = 0.9;
    mm->base_us = 150;
    mm->per_tok_us = 40;
    mm->drafter = drafter;
    auto e = std::make_unique<Engine>(std::unique_ptr<LanguageModel>(mm), std::make_unique<BpeTokenizer>(tj),
                                      std::vector<int32_t>{});
    e->tune.copy_draft = copy_on ? 2 : 0;  // everywhere: the mock's text has no code blocks
    return e;
  };
  auto off = make(false, true), on = make(true, true), on_nodraft = make(true, false), off_nodraft = make(false, false);
  Run ref = run(*off, rq, 0);
  report("plain", ref, true);
  TEST_CHECK((int)ref.out.size() == rq.max_tokens, "plain produced {}", ref.out.size());
  auto check = [&](const char* name, const Run& r) {
    const bool same = r.out == ref.out;
    report(name, r, same);
    TEST_CHECK(same, "{} differs from plain", name);
    return same;
  };
  Run f3_off = run(*off, rq, 3), f3_on = run(*on, rq, 3);
  check("fixed 3, copy off", f3_off);
  check("fixed 3, copy on", f3_on);
  TEST_CHECK(f3_on.st.copy_steps > 0, "the copy lane drafted no step at fixed 3");
  Run a_off = run(*off, rq, -1), a_on = run(*on, rq, -1), a_on2 = run(*on, rq, -1);
  check("adaptive, copy off", a_off);
  check("adaptive, copy on", a_on);
  check("adaptive, copy on (2nd)", a_on2);
  TEST_CHECK(a_on.st.copy_steps > 0, "the copy lane drafted no step in adaptive mode");
  const double acc_copy = (double)(a_on.st.copy_accepted + a_on2.st.copy_accepted) /
                          std::max(1, a_on.st.copy_drafted + a_on2.st.copy_drafted);
  TEST_CHECK(acc_copy >= 0.5, "copy-lane acceptance {:.2f} on a model that copies 90 % of the time", acc_copy);
  // no model drafter: the copy lane alone speculates; without the copy lane there is no speculation at all
  Run nd_on = run(*on_nodraft, rq, -1), nd_off = run(*off_nodraft, rq, -1);
  check("adaptive, no model drafter, copy on", nd_on);
  TEST_CHECK(nd_on.st.spec_steps > 0 && nd_on.st.copy_steps > 0, "copy-only speculation did not run");
  TEST_CHECK(nd_on.st.spec_drafted == nd_on.st.copy_drafted, "every draft came from the copy lane");
  check("adaptive, no model drafter, copy off", nd_off);
  TEST_CHECK(nd_off.st.spec_steps == 0, "a model without a drafter speculated with the copy lane off ({} steps)",
             nd_off.st.spec_steps);
  const DraftController& c = on->copy_controller();
  printf("  copy lane controller after the adaptive runs: p1..p%d =", c.kmax());
  for (int i = 1; i <= c.kmax(); ++i) printf(" %.2f", c.p(i));
  printf("; t(k) ms =");
  for (int k = 0; k <= c.kmax(); ++k) printf(" %.2f%s", c.t(k) * 1e3, c.timed(k) ? "" : "*");
  printf("  (* = not measured, interpolated)\n");
  // temperature > 0: the copy draft is a point mass; the two lanes must not crash and must honour max_tokens
  rq.sampling.temperature = 0.8f;
  rq.sampling.seed = 7;
  Run s_on = run(*on, rq, -1);
  report("sampled 0.8, adaptive, copy on", s_on, true);
  TEST_CHECK((int)s_on.out.size() == rq.max_tokens, "sampled run produced {} tokens", s_on.out.size());
  refuted_sampled(tj);
}

// ---- the cursor: the source the text follows, the one it comes back to, a replacement the target keeps making
void cursor_tests() {
  printf("the cursor (a followed source, a resumed copy, a repeated replacement, the same edit every line):\n");
  std::vector<int32_t> out;
  constexpr int K = CopyDrafter::kMaxDraft;
  auto range = [](int from, int n) {
    std::vector<int32_t> v(n);
    for (int i = 0; i < n; ++i) v[i] = from + i;
    return v;
  };
  auto cat = [](std::vector<int32_t> a, const std::vector<int32_t>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
  };
  // the engine's order: a committed token, then the offer
  auto say = [&](CopyDrafter& d, const std::vector<int32_t>& toks) {
    CopyDrafter::Draft r;
    for (int32_t x : toks) {
      d.append(x);
      r = d.draft(K, out, g_conf);
    }
    return r;
  };
  // a source with a common gram (1 2 3) in it, then six more recent occurrences of that gram elsewhere: the text
  // that follows the source is offered the source's continuation at the gram, not a recent occurrence's
  {
    const std::vector<int32_t> src = cat(cat(range(100, 12), {1, 2, 3}), range(112, 18));
    std::vector<int32_t> ctx = src;
    for (int k = 0; k < 6; ++k) ctx = cat(ctx, {1, 2, 3, 200 + k, 300 + k});
    CopyDrafter d;
    d.set_context(ctx.data(), ctx.size());
    const CopyDrafter::Draft r = say(d, std::vector<int32_t>(src.begin(), src.begin() + 15));
    TEST_CHECK(r.n == K && out[0] == 112 && out[1] == 113 && r.match >= CopyDrafter::kLongMatch && cls(0) == 11 &&
                   cls(1) == 12,
               "a followed source at a common gram: n={} match={}:{} classes:{}", r.n, r.match, vec_str(out),
               cls_str());
    CopyDrafter fresh;  // without the text's history the gram alone decides: a recent occurrence
    const std::vector<int32_t> all = cat(ctx, std::vector<int32_t>(src.begin() + 12, src.begin() + 15));
    fresh.set_context(all.data(), all.size());
    fresh.draft(K, out, g_conf);
    TEST_CHECK(out.size() && out[0] == 205, "the gram alone: {}", vec_str(out));
  }
  // an edit inside a copy: one token changed, the source's next token after it. The copy is resumed on that one
  // token (class 10), then on a gram (class 9), and is long again once ten tokens have matched
  {
    const std::vector<int32_t> src = range(100, 40);
    CopyDrafter d;
    d.set_context(src.data(), src.size());
    say(d, std::vector<int32_t>(src.begin(), src.begin() + 15));
    CopyDrafter::Draft r = say(d, {999});
    TEST_CHECK(r.n == 0, "after the changed token nothing is known: n={}:{}", r.n, vec_str(out));
    r = say(d, {116});
    TEST_CHECK(r.n == K && out[0] == 117 && r.resumed && cls(0) == 10 && cls(1) == 10,
               "resumed on one token: n={} resumed={}:{} classes:{}", r.n, r.resumed, vec_str(out), cls_str());
    r = say(d, {117, 118});
    TEST_CHECK(r.n == K && out[0] == 119 && r.resumed && cls(0) == 9,
               "resumed, a gram on: n={} resumed={}:{} classes:{}", r.n, r.resumed, vec_str(out), cls_str());
    r = say(d, range(119, 8));
    TEST_CHECK(out.size() && out[0] == 127 && !r.resumed && cls(0) == 11, "long again: resumed={}:{} classes:{}",
               r.resumed, vec_str(out), cls_str());
  }
  // a source whose lines carry numbers the text leaves out: after a line the text goes on with the next line's
  // first token, two source tokens further
  {
    const std::vector<int32_t> l1 = range(100, 12), l2 = range(200, 12), l3 = range(300, 12);
    const std::vector<int32_t> src = cat(cat(cat(cat(l1, {901, 902}), l2), {903, 904}), l3);
    CopyDrafter d;
    d.set_context(src.data(), src.size());
    CopyDrafter::Draft r = say(d, l1);
    TEST_CHECK(out.size() && out[0] == 901 && cls(0) == 11, "the source's own next token first:{}", vec_str(out));
    r = say(d, {200});
    TEST_CHECK(r.n > 0 && out[0] == 201 && r.resumed && cls(0) == 10,
               "the next line, its number left out: n={} resumed={}:{} classes:{}", r.n, r.resumed, vec_str(out),
               cls_str());
  }
  // a token the target replaces every time: rejected once (nothing offered there the second time), committed twice
  // in that context: the third time the replacement is offered and the source goes on behind it
  {
    std::vector<int32_t> src;
    for (int i = 0; i < 3; ++i)
      src = cat(cat(cat(src, range(100 + 20 * i, 12)), {1, 2, 3, 77}), range(500 + 10 * i, 4));
    CopyDrafter d;
    d.set_context(src.data(), src.size());
    const size_t line = 12 + 4 + 4;
    CopyDrafter::Draft r = say(d, std::vector<int32_t>(src.begin(), src.begin() + 15));
    TEST_CHECK(out.size() && out[0] == 77, "the source's token the first time:{}", vec_str(out));
    d.refute(77);
    say(d, cat({88}, std::vector<int32_t>(src.begin() + 16, src.begin() + line)));
    r = say(d, std::vector<int32_t>(src.begin() + line, src.begin() + line + 15));
    TEST_CHECK(r.n == 0, "rejected here and replaced once: nothing: n={}:{}", r.n, vec_str(out));
    say(d, cat({88}, std::vector<int32_t>(src.begin() + line + 16, src.begin() + 2 * line)));
    r = say(d, std::vector<int32_t>(src.begin() + 2 * line, src.begin() + 2 * line + 15));
    TEST_CHECK(
        r.n == K &&
            std::vector<int32_t>(out.begin(), out.begin() + 5) == std::vector<int32_t>({88, 520, 521, 522, 523}) &&
            cls(0) == 14,
        "replaced twice: the replacement, then the source: n={}:{} classes:{}", r.n, vec_str(out), cls_str());
  }
  // the same edit every line. Five lines of 12 tokens, each behind three tokens the text leaves out (the first and
  // the last the same every line): after two lines the offer steps over them itself and runs on into the next
  // line, and the cursor stays with the source across them
  {
    std::vector<int32_t> src;
    std::vector<std::vector<int32_t>> line;
    for (int i = 0; i < 5; ++i) {
      line.push_back(range(100 + 20 * i, 12));
      src = cat(cat(src, {901, 910 + i, 902}), line[i]);
    }
    CopyDrafter d;
    d.set_context(src.data(), src.size());
    say(d, line[0]);
    CopyDrafter::Draft r = say(d, line[1]);
    TEST_CHECK(out.size() && out[0] == 901, "one line left out so far: the source as it is:{}", vec_str(out));
    r = say(d, line[2]);
    TEST_CHECK(r.n == K && out[0] == line[3][0] && out[11] == line[3][11] && out[12] == line[4][0] && cls(0) == 10,
               "left out twice: the offer steps over the tokens: n={}:{} classes:{}", r.n, vec_str(out), cls_str());
    r = say(d, line[3]);
    TEST_CHECK(r.n == K && out[0] == line[4][0] && out[11] == line[4][11], "the cursor across a skip: n={}:{}", r.n,
               vec_str(out));
  }
  // a source that overlaps the text's end: an offer that steps over tokens still ends where the text does
  {
    std::mt19937 rng(7);
    CopyDrafter d;
    const std::vector<int32_t> start = {10, 11, 10, 10};
    d.set_context(start.data(), start.size());
    int strange = 0;
    for (int i = 0; i < 30000; ++i) {
      d.append(rng() % 10 < 7 ? 10 : 11);
      std::vector<float> cf;
      d.draft(K, out, cf);
      for (const int32_t t : out) strange += t != 10 && t != 11;
    }
    TEST_CHECK(strange == 0, "{} drafts that are not tokens of the text", strange);
  }
  // the same with a token of the text's own in the place of the three (a number's last token merged with the line's
  // first): the offer ends where they begin, and the copy is resumed right behind the text's token
  {
    std::vector<int32_t> src;
    std::vector<std::vector<int32_t>> line;
    for (int i = 0; i < 5; ++i) {
      line.push_back(range(100 + 20 * i, 12));
      src = cat(cat(src, {901, 910 + i, 920 + i}), line[i]);
    }
    CopyDrafter d;
    d.set_context(src.data(), src.size());
    say(d, line[0]);
    CopyDrafter::Draft r = say(d, {951});
    TEST_CHECK(r.n == 0, "the text's own token, the first time: nothing: n={}:{}", r.n, vec_str(out));
    say(d, line[1]);
    say(d, {952});
    r = say(d, line[2]);
    TEST_CHECK(r.n == 0, "the edit made twice: the offer ends before it: n={}:{}", r.n, vec_str(out));
    r = say(d, {953});
    TEST_CHECK(r.n == 12 && out[0] == line[3][0] && r.resumed && cls(0) == 10,
               "resumed behind the text's own token: n={} resumed={}:{} classes:{}", r.n, r.resumed, vec_str(out),
               cls_str());
  }
}

// ---- where the lane offers (runtime/text_region.h)
void region_tests() {
  printf("text regions (code blocks, tool calls):\n");
  const std::string open = tool_calls_open(), close = tool_calls_close();
  struct Case {
    const char* name;
    std::string text;
    bool code, call;
  };
  const Case cases[] = {
      {"ordinary text", "Plain words, nothing else.\n", false, false},
      {"an open block", "Here:\n```cpp\nint x;\n", true, false},
      {"a closed block", "Here:\n```cpp\nint x;\n```\nDone.\n", false, false},
      {"indented fences, blanks behind the closing one", "  ```\ncode\n  ```  \nafter\n", false, false},
      {"backticks inside a line", "the ``` in a sentence\n", false, false},
      {"backticks inside a block's line", "```\nx = 1 ``` y\n", true, false},
      {"text behind a closing run", "```\ncode\n``` trailing\n", true, false},
      {"a shorter fence inside a longer one", "````md\n```cpp\nx\n```\nstill\n", true, false},
      {"the longer fence closed", "````md\n```cpp\nx\n```\nstill\n````\n", false, false},
      {"the other fence character inside", "~~~\ncode\n```\nstill\n", true, false},
      {"the other fence character, closed", "~~~\ncode\n```\nstill\n~~~\n", false, false},
      {"two backticks", "``\nnot a block\n", false, false},
      {"an open tool call", "I will call it.\n\n" + open + ">\nargs", false, true},
      {"a closed tool call", "I will call it.\n\n" + open + ">\nargs\n" + close + "\n", false, false},
      {"a block inside a tool call", open + ">\n```\ncode\n", true, true},
  };
  for (const Case& c : cases) {
    TextRegion whole(open, close), bytes(open, close), threes(open, close);
    whole.push(c.text);
    for (const char ch : c.text) bytes.push(std::string_view(&ch, 1));
    for (size_t i = 0; i < c.text.size(); i += 3) threes.push(std::string_view(c.text).substr(i, 3));
    const bool ok = whole.in_code() == c.code && whole.in_call() == c.call && bytes.in_code() == c.code &&
                    bytes.in_call() == c.call && threes.in_code() == c.code && threes.in_call() == c.call;
    TEST_CHECK(ok, "{}: code {} call {} expected, whole text {} {}, by bytes {} {}, by threes {} {}", c.name, c.code,
               c.call, whole.in_code(), whole.in_call(), bytes.in_code(), bytes.in_call(), threes.in_code(),
               threes.in_call());
  }
  TextRegion r(open, close);
  r.push("```\ncode\n");
  r.reset();
  TEST_CHECK(!r.copies(), "reset left a region open");
  printf("  %zu cases, fed whole, by bytes and by threes\n", sizeof cases / sizeof cases[0]);
}

// A model that says a fixed text after its prompt, whatever the step sizes (no drafter: the copy lane alone drafts);
// a step costs what the mock's does, so that the lane's length rule has times to work with.
class ScriptLM : public LanguageModel {
 public:
  std::vector<int32_t> script;  // prompt, then reply
  int V = 0;
  void forward(const int32_t*, int n, int pos, float* logits, int n_out) override {
    xeno::testing::spin_us(150 + 40.0 * n);
    if (!logits) return;
    for (int r = 0; r < n_out; ++r) {
      float* lg = logits + (size_t)r * V;
      std::fill(lg, lg + V, 0.f);
      const size_t next = (size_t)(pos + n - n_out + r + 1);
      lg[next < script.size() ? script[next] : 0] = 12.f;
    }
  }
  void reset() override {}
  int vocab() const override { return V; }
  int max_chunk() const override { return 64; }
  int max_seq() const override { return 1 << 20; }
  bool can_rollback() const override { return true; }
};

const char* const kProse =
    "The harbour master counted eleven ships before the storm closed the northern channel. Nobody in the village "
    "remembered a "
    "winter that began so early, and the bakers had already doubled their orders of rye. A surveyor from the capital "
    "arrived on "
    "Thursday with two mules, a brass theodolite and very little patience for questions about the new road.";

// A reply that repeats its prompt in ordinary text, in a code block and in a tool call: the lane drafts in the last
// two only, and everywhere with Tuning::copy_draft 2; the tokens are the script's in every mode.
void region_engine(const std::string& tj) {
  printf("the copy lane by region (a scripted reply: prose, a code block, prose, a tool call, prose):\n");
  BpeTokenizer tk(tj);
  // (lines and sentences that share little: a match has one continuation)
  const std::string code =
      "size_t parked_bytes(const Store& store) {\n"
      "  size_t sum = 0;\n"
      "  for (const Entry& e : store.entries) sum += e.blob.size();\n"
      "  return sum + store.index.capacity() * sizeof(Slot);\n"
      "}\n"
      "bool evict_oldest(Store& store, Clock now) {\n"
      "  auto victim = std::min_element(store.entries.begin(), store.entries.end(), by_last_use);\n"
      "  if (victim == store.entries.end() || now - victim->used < kGrace) return false;\n"
      "  release(victim->blob);\n"
      "  store.entries.erase(victim);\n"
      "  return true;\n"
      "}\n";
  const std::string prose = kProse;
  const std::string prompt = "A file:\n\n```cpp\n" + code + "```\n\n" + prose + "\n\nAnswer.\n";
  const std::string reply = prose + "\n\n```cpp\n" + code + "```\n\n" + prose + "\n\n" + tool_calls_open() + ">\n" +
                            code + tool_calls_close() + "\n" + prose + "\n";
  const std::vector<int32_t> p = tk.encode(prompt, false), r = tk.encode(reply, false);
  GenRequest rq;
  rq.prompt = p;
  rq.max_tokens = (int)r.size();
  rq.sampling.temperature = 0;
  auto make = [&](int mode) {
    auto* m = new ScriptLM();
    m->script = p;
    m->script.insert(m->script.end(), r.begin(), r.end());
    m->V = tk.vocab_size();
    auto e = std::make_unique<Engine>(std::unique_ptr<LanguageModel>(m), std::make_unique<BpeTokenizer>(tj),
                                      std::vector<int32_t>{});
    e->tune.copy_draft = mode;
    return e;
  };
  auto off = make(0), regions = make(1), all = make(2);
  const Run a = run(*off, rq, -1), b = run(*regions, rq, -1), c = run(*all, rq, -1);
  TEST_CHECK(a.out == r, "the scripted model did not say its script ({} tokens of {})", a.out.size(), r.size());
  report("copy off", a, a.out == r);
  report("code blocks and tool calls", b, b.out == r);
  report("everywhere", c, c.out == r);
  TEST_CHECK(b.out == r && c.out == r, "the reply depends on the copy lane");
  printf("  steps that began in a region: %d of %d (regions), %d of %d (everywhere)\n", b.st.region_steps,
         b.st.spec_steps, c.st.region_steps, c.st.spec_steps);
  TEST_CHECK(a.st.copy_steps == 0, "the lane drafted with the copy drafter off");
  TEST_CHECK(b.st.copy_steps > 0, "the lane drafted nothing inside the code block and the tool call");
  TEST_CHECK(b.st.copy_steps <= b.st.region_steps, "the lane drafted {} steps, {} began in a region", b.st.copy_steps,
             b.st.region_steps);
  TEST_CHECK(b.st.region_steps < b.st.spec_steps, "every step began in a region: the reply's prose was not tested");
  TEST_CHECK(c.st.copy_drafted > b.st.copy_drafted,
             "everywhere drafted {} tokens, the regions alone {}: the prose repeats too", c.st.copy_drafted,
             b.st.copy_drafted);
}

// A reply that ends at a stop string inside a stretch the copy lane drafts: the drafts the verifier accepts past the
// string's last token are not the conversation's, so the next turn (prompt, reply, a new message) extends it.
void stop_string_engine(const std::string& tj) {
  printf("a stop string inside accepted drafts (the next turn extends the conversation):\n");
  BpeTokenizer tk(tj);
  const std::string prose = kProse, stop = "brass theodolite";
  const std::vector<int32_t> p = tk.encode("Read this:\n\n" + prose + "\n\nRepeat it.\n", false),
                             r = tk.encode(prose + "\n", false);
  for (int mode : {0, 2}) {
    auto* m = new ScriptLM();
    m->script = p;
    m->script.insert(m->script.end(), r.begin(), r.end());
    m->V = tk.vocab_size();
    Engine eng(std::unique_ptr<LanguageModel>(m), std::make_unique<BpeTokenizer>(tj), std::vector<int32_t>{});
    eng.tune.copy_draft = mode;
    GenRequest rq;
    rq.prompt = p;
    rq.max_tokens = (int)r.size();
    rq.sampling.temperature = 0;
    rq.stop_strings = {stop};
    const Run a = run(eng, rq, -1);
    const std::string text = tk.decode(a.out);
    GenRequest rq2 = rq;
    rq2.prompt.insert(rq2.prompt.end(), a.out.begin(), a.out.end());
    const std::vector<int32_t> more = tk.encode("\n\nAgain.\n", false);
    rq2.prompt.insert(rq2.prompt.end(), more.begin(), more.end());
    rq2.max_tokens = 2;
    rq2.stop_strings.clear();
    const GenStats st2 = eng.generate(rq2, [](const std::string&, int32_t) { return true; });
    // the conversation: the prompt and the reply without its last token (plain decoding never feeds it)
    const int want = (int)(p.size() + a.out.size()) - 1;
    printf("  copy lane %s: %zu tokens, %d copy steps (%d drafted, %d accepted); next turn reused %d of %d  %s\n",
           mode ? "on " : "off", a.out.size(), a.st.copy_steps, a.st.copy_drafted, a.st.copy_accepted,
           st2.reused_tokens, want, st2.reused_tokens == want ? "ok" : "FAIL");
    TEST_CHECK(text.size() >= stop.size() && text.compare(text.size() - stop.size(), stop.size(), stop) == 0,
               "the reply does not end at the stop string: \"{}\"", text);
    TEST_CHECK(st2.reused_tokens == want, "copy lane {}: the next turn reused {} tokens, the conversation is {}", mode,
               st2.reused_tokens, want);
    if (mode) TEST_CHECK(a.st.copy_accepted > 0, "the copy lane had no accepted draft: the case is not tested");
  }
}

}  // namespace

int main(int argc, char** argv) {
  const std::string tj = argc > 1 ? argv[1] : "data/packs/dsv41-syn/tokenizer.json";
  unit_tests();
  cursor_tests();
  region_tests();
  big_context();
  engine_tests(tj);
  region_engine(tj);
  stop_string_engine(tj);
  return test_finish("COPY DRAFT OK");
}
