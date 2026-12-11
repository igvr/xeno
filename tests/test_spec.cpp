// Speculative decoding: the adaptive draft length (DraftController) against synthetic acceptance / cost models; the
// confidence gate (calibration, per-position tables, the causal rule that keeps sampled requests exact, the in-chain
// stop); and the engine's generate loop around mock models: greedy output identical for plain decoding, every fixed
// draft length and the adaptive one, sampled output with the target's distribution, a NaN temperature refused,
// cancellation before / inside the prefill and mid-generation, a reply that ends inside its drafts.
//   build/tests/test_spec [tokenizer.json = data/packs/dsv41-syn/tokenizer.json]
// Prints SPEC OK.
#include <fmt/format.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <random>

#include "mock_lm.h"
#include "runtime/engine.h"
#include "runtime/spec.h"
using namespace xeno;
using xeno::testing::MockLM;

namespace {

// ---- controller vs synthetic models: acceptance p[i] (conditional, i = 1..kmax), step time t(k) = a + b·k
struct Synth {
  std::vector<double> p;  // [1..kmax]
  double a, b;
};
double rate(const Synth& m, int k) {  // expected tokens per unit time
  double e = 1, pr = 1;
  for (int i = 1; i <= k; ++i) {
    pr *= m.p[i];
    e += pr;
  }
  return e / (m.a + m.b * k);
}
bool run_synth(const char* name, const Synth& m, int kmax, int k0) {
  DraftController c;
  c.init(kmax, k0);
  std::mt19937 rng(3);
  std::uniform_real_distribution<double> u(0, 1);
  double tok2 = 0, time2 = 0;
  const int steps = 4000;
  for (int s = 0; s < steps; ++s) {
    const int k = c.choose();
    int acc = 0;
    while (acc < k && u(rng) < m.p[acc + 1]) ++acc;
    const double t = (m.a + m.b * k) * (1 + 0.05 * (u(rng) - 0.5));  // ±2.5 % timing noise
    c.update(k, acc, t);
    if (s >= steps / 2) {
      tok2 += acc + 1;
      time2 += t;
    }
  }
  int kopt = 0;
  for (int k = 1; k <= kmax; ++k)
    if (rate(m, k) > rate(m, kopt)) kopt = k;
  const double eff = (tok2 / time2) / rate(m, kopt);
  const int kb = c.best();
  // second half within 4 % of the optimum (exploration steps cost a little), and the final choice near-optimal
  const bool ok = eff > 0.96 && rate(m, kb) > 0.98 * rate(m, kopt);
  printf("  %-26s optimum k=%d (%.3f tok/unit)  chosen k=%d (%.3f)  achieved %.1f %% of optimal (2nd half)  %s\n", name,
         kopt, rate(m, kopt), kb, rate(m, kb), 100 * eff, ok ? "ok" : "FAIL");
  return ok;
}

// ---- the confidence gate (DraftController::gate / observe) on synthetic confidences
bool run_gate_unit() {
  bool ok = true;
  DraftController c;
  c.init(6, 3);
  // untimed: t(k) in prior units 1 + 0.3k. Confident drafts, one doubtful third: the gate stops before it
  const float conf[6] = {0.95f, 0.95f, 0.2f, 0.95f, 0.95f, 0.95f};
  const int g = c.gate(conf, 6);
  printf("  gate on [.95 .95 .2 .95 .95 .95], t = 1 + 0.3k: k=%d (E_c(2)/t(2) = %.3f, E_c(3)/t(3) = %.3f)  %s\n", g,
         c.expected(conf, 2) / c.t(2), c.expected(conf, 3) / c.t(3), g == 2 ? "ok" : "FAIL");
  ok &= g == 2;
  // all confident: every draft pays at this slope
  const float hi[6] = {0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f};
  ok &= c.gate(hi, 6) == 6;
  // all doubtful: a plain step
  const float lo[6] = {0.2f, 0.2f, 0.2f, 0.2f, 0.2f, 0.2f};
  ok &= c.gate(lo, 6) == 0;
  // calibration: a drafter that says 0.9 but is right half the time; the table learns 0.5 for that bin
  std::mt19937 rng(5);
  std::uniform_real_distribution<double> u(0, 1);
  for (int s = 0; s < 400; ++s) {
    const float cc[1] = {0.9f};
    c.observe(cc, 1, u(rng) < 0.5 ? 1 : 0, 1);
  }
  const double cal = c.calibrated(0.9f);
  printf("  calibration after 400 drafts at confidence 0.9 accepted 50 %%: cal(0.9) = %.3f, %lld observations  %s\n",
         cal, c.observed(), std::fabs(cal - 0.5) < 0.08 ? "ok" : "FAIL");
  ok &= std::fabs(cal - 0.5) < 0.08;
  // ... and with it the gate on 0.9-drafts drops to the plain controller's answer for p = 0.5 (k = 1 at this slope:
  // E(1)/t(1) = 1.5/1.3 > 1, E(2)/t(2) = 1.75/1.6 < 1.154)
  const float mid[6] = {0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f};
  const int g2 = c.gate(mid, 6);
  printf("  gate on six 0.9-drafts after calibration: k=%d  %s\n", g2, g2 == 1 ? "ok" : "FAIL");
  ok &= g2 == 1;
  return ok;
}

// ---- sampling: the gate must not look at the draft it is about to verify (spec.h; DSpark paper, appendix A)
// The paper's counter-example. The target's next token is A with 0.7 and B with 0.3; the drafter proposes A or B at
// 0.5 each. Its confidence in the SECOND draft follows the first draft's token (high after A, near 0 after B — what
// DSpark's confidence head does through W1[x_1]). Step times: one draft alone does not pay, two do.
struct TwoTok {
  static constexpr double pA = 0.7, qA = 0.5;
  static constexpr float c1 = 0.72f, cA = 0.97f, cB = 0.03f;
  std::mt19937_64 rng{11};
  std::uniform_real_distribution<double> u{0, 1};
  bool draw(double a) { return u(rng) < a; }  // true: token A
  // one draft position as Engine::generate verifies it: accepted with min(1, p/q), else the residual max(0, p − q)
  // (here all of it on A); *a = the committed token is A; returns whether the draft was accepted
  bool verify(bool x_is_a, bool* a) {
    const double ratio = x_is_a ? pA / qA : (1 - pA) / (1 - qA);
    if (u(rng) < std::min(1.0, ratio)) {
      *a = x_is_a;
      return true;
    }
    *a = true;  // residual: p − q is positive only on A
    return false;
  }
};

DraftController two_tok_controller() {
  DraftController c;
  c.init(2, 1);  // calibration prior: the confidence is the acceptance (bin centres)
  c.update(0, 0, 1.0);
  c.update(1, 0, 2.0);
  c.update(2, 0, 2.22);
  while (c.rate() > 0.8) c.update(2, 0, 2.22);  // λ into (0.70, 0.86): one draft does not pay, an average pair does
  const double pb[2] = {0.7, 0.5};              // position 2 on average: half the steps follow an A
  c.position_prior(pb, 2);
  return c;
}

bool run_gate_sampling() {
  bool ok = true;
  const DraftController c = two_tok_controller();  // frozen: every trial sees the same controller
  const float after_a[2] = {TwoTok::c1, TwoTok::cA}, after_b[2] = {TwoTok::c1, TwoTok::cB};
  const int ga = c.gate(after_a, 2), gb = c.gate(after_b, 2), ca = c.gate(after_a, 2, true),
            cb = c.gate(after_b, 2, true);
  printf(
      "  lambda %.3f, t = %.2f %.2f %.2f: the argmax rule keeps %d drafts after A and %d after B, the causal rule %d "
      "and %d\n",
      c.rate(), c.t(0), c.t(1), c.t(2), ga, gb, ca, cb);
  // the set-up is the counter-example: the argmax rule verifies draft 1 only when it is an A; the causal one always
  ok &= ga == 2 && gb == 0 && ca == 2 && cb == 1;
  double freq[2];
  for (int causal = 0; causal < 2; ++causal) {
    TwoTok w;
    const int trials = 200000;
    long a1 = 0;
    for (int s = 0; s < trials; ++s) {
      const bool x1 = w.draw(TwoTok::qA);
      const float conf[2] = {TwoTok::c1, x1 ? TwoTok::cA : TwoTok::cB};
      const int k = c.gate(conf, 2, causal);
      bool y1;
      if (k >= 1)
        w.verify(x1, &y1);
      else
        y1 = w.draw(TwoTok::pA);  // nothing verified: the target samples the position itself
      a1 += y1;
    }
    freq[causal] = (double)a1 / trials;
  }
  const bool exact = std::fabs(freq[1] - 0.7) < 0.005, detects = std::fabs(freq[0] - 0.7) > 0.05;
  printf("  first committed token is A (target 0.700, 200000 trials): argmax rule %.4f (%s), causal rule %.4f  %s\n",
         freq[0], detects ? "biased, as the paper's 0.85" : "NOT biased: the test lost its teeth", freq[1],
         exact && detects ? "ok" : "FAIL");
  return ok && exact && detects;
}

// The same through the controller's whole life, as the engine drives it (choose() counts the step and schedules the
// exploration draft, the gate, update / observe / observe_prior after the verify), in a world where the second
// draft's confidence is honest, so the calibration keeps it informative: after an A the drafter's second distribution
// is the target's (always accepted), after a B it proposes a token the target never produces (never accepted). On
// 15 % of the steps the drafter is lost and says so (both drafts hopeless, confidence 0.02): those are the plain steps
// that time t(0) — without a timed plain step neither rule can know the first draft is the expensive one.
// Step costs 1 / 1.76 / 1.8: the argmax rule settles on "two drafts after an A, none after a B" — it verifies the
// first draft only when it is an A — the causal rule on "the first draft always, the second after an A". Every
// committed token must be an A with 0.7 whatever came before it.
struct LiveStats {
  double pa, pa_after_a, pa_after_b, tok_per_step, rate;
};
LiveStats run_live(bool causal, long tokens) {
  DraftController c;
  c.init(2, 1);
  TwoTok w;
  const double t[3] = {1.0, 1.76, 1.8};
  long n = 0, na = 0, n_after[2] = {0, 0}, a_after[2] = {0, 0}, steps = 0;
  double time = 0;
  bool prev = true, have_prev = false;
  auto commit = [&](bool a) {
    if (have_prev) {
      ++n_after[prev];
      a_after[prev] += a;
    }
    prev = a;
    have_prev = true;
    ++n;
    na += a;
  };
  while (n < tokens) {
    c.choose();  // the engine's per-step call for a block drafter: counts the step
    const bool lost = w.u(w.rng) < 0.15;
    const bool x1 = w.draw(TwoTok::qA);
    // honest: draft 1 is accepted with 0.8, draft 2 with 1 / 0; a lost drafter's drafts never
    const float conf[2] = {lost ? 0.02f : 0.8f, !lost && x1 ? 0.97f : 0.02f};
    const int k = c.gate(conf, 2, causal);
    c.observe_prior(conf, 2);
    int acc = 0;
    bool y, alive = true;
    if (k >= 1 && lost) {
      commit(w.draw(TwoTok::pA));  // the draft has no mass under the target: rejected, the residual is p itself
      alive = false;
    } else if (k >= 1) {
      alive = w.verify(x1, &y);
      commit(y);
      acc += alive;
    }
    if (alive && k >= 2) {
      if (x1) {
        commit(w.draw(TwoTok::pA));  // q2 = p: the draft is a sample of the target, accepted
        ++acc;
      } else {
        commit(w.draw(TwoTok::pA));  // rejected (the target gives the draft no mass): the residual is p itself
        alive = false;
      }
    }
    if (acc == k) commit(w.draw(TwoTok::pA));  // the verifier's own token after the accepted drafts
    c.update(k, acc, t[k]);
    c.observe(conf, k, acc, k);
    time += t[k];
    ++steps;
  }
  return {(double)na / n, (double)a_after[1] / n_after[1], (double)a_after[0] / n_after[0], (double)n / steps,
          n / time};
}
bool run_gate_sampling_live() {
  const LiveStats ca = run_live(true, 400000), an = run_live(false, 400000);
  const bool exact = std::fabs(ca.pa - 0.7) < 0.004 && std::fabs(ca.pa_after_a - 0.7) < 0.005 &&
                     std::fabs(ca.pa_after_b - 0.7) < 0.008;
  const bool drafts = ca.tok_per_step > 1.8;  // the causal rule is drafting (not exact by never verifying anything)
  const bool detects = std::fabs(an.pa - 0.7) > 0.04;
  printf(
      "  live controller, causal rule, 400000 tokens: P(A) = %.4f, P(A | after A) = %.4f, P(A | after B) = %.4f; %.3f "
      "tokens/step, "
      "%.3f tokens/unit time  %s\n",
      ca.pa, ca.pa_after_a, ca.pa_after_b, ca.tok_per_step, ca.rate, exact && drafts ? "ok" : "FAIL");
  printf(
      "  live controller, argmax rule:                P(A) = %.4f, P(A | after A) = %.4f, P(A | after B) = %.4f; %.3f "
      "tokens/step, "
      "%.3f tokens/unit time  %s\n",
      an.pa, an.pa_after_a, an.pa_after_b, an.tok_per_step, an.rate,
      detects ? "(biased: what the causal rule removes)" : "NOT biased: the test lost its teeth  FAIL");
  return exact && drafts && detects;
}

// A chain drafter's in-chain stop and the gate over the drafts it made agree under the causal rule: the chain makes
// the admitted drafts and the one that was turned down (or its cap), and the gate over those is the gate over all.
bool run_stop_causal() {
  bool ok = true;
  std::mt19937 rng(17);
  std::uniform_real_distribution<float> u(0, 1);
  int checked = 0, stopped_early = 0;
  for (int timed = 0; timed < 2; ++timed) {
    DraftController c;
    c.init(6, 3);
    if (timed)
      for (int s = 0; s < 40; ++s) {
        const int k = s % 7;
        c.update(k, std::min(k, s % 4), 1.0 + 0.45 * k - (k >= 2 ? 0.2 : 0.0));  // a hump at k = 1
      }
    for (int s = 0; s < 3000; ++s) {
      float conf[6];
      for (float& x : conf) x = u(rng) < 0.25 ? 0.3f * u(rng) : 0.6f + 0.4f * u(rng);
      DraftController::Stop st = c.stop(6, true);  // counts the step (exploration schedule) like the engine
      int made = 0;
      for (int i = 0; i < 6; ++i) {
        ++made;
        if (i + 1 < 6 && !st.more(conf[i])) break;
      }
      const int k_made = c.gate(conf, made, true), k_all = c.gate(conf, 6, true);
      ok &= k_made == k_all;
      ok &= made >= k_all;      // never withholds a draft the gate verifies
      ok &= made <= k_all + 1;  // beyond them at most the one it turned down (the exploration step verifies that one)
      stopped_early += made < 6;
      ++checked;
      if (s % 3 == 0) c.observe_prior(conf, made);
    }
  }
  printf(
      "  causal chain stop: %d steps, the chain stopped before its cap on %d, gate over the drafts made == gate over "
      "all  %s\n",
      checked, stopped_early, ok && stopped_early > 0 ? "ok" : "FAIL");
  return ok && stopped_early > 0;
}

// Calibration per position: the same confidence means different acceptance at different positions (0.9 said at
// position 1 holds, at position 3 it is right half the time); the position tables separate them, the shared one mixes.
bool run_cal_position() {
  bool ok = true;
  DraftController c;
  c.init(4, 2);
  std::mt19937 rng(23);
  std::uniform_real_distribution<double> u(0, 1);
  const double acc_p[3] = {0.9, 0.9, 0.5};
  const float conf[3] = {0.9f, 0.9f, 0.9f};
  ok &= c.calibrated(0.9f, 3) == c.calibrated(0.9f);  // no observations: the shared table, bit for bit
  for (int s = 0; s < 3000; ++s) {
    int acc = 0;
    while (acc < 3 && u(rng) < acc_p[acc]) ++acc;
    c.observe(conf, 3, acc, 3);
  }
  const double s9 = c.calibrated(0.9f), p1 = c.calibrated(0.9f, 1), p3 = c.calibrated(0.9f, 3);
  ok &= std::fabs(p1 - 0.9) < 0.07 && std::fabs(p3 - 0.5) < 0.1 && s9 > p3 + 0.1 && s9 < p1 + 0.05;
  printf(
      "  calibration per position (confidence 0.9, right 0.9 at positions 1-2, 0.5 at 3): shared %.3f, position 1 "
      "%.3f, position 3 %.3f  %s\n",
      s9, p1, p3, ok ? "ok" : "FAIL");
  return ok;
}

// ---- the live world through Engine::generate: a model over two live tokens whose target distribution is (0.7, 0.3)
// whatever the context; a block drafter of two drafts — the first from (0.5, 0.5), the second from the target's own
// distribution after an A and a token the target never produces after a B — with honest confidences (0.8, then
// 0.97 / 0.02); on 15 % of the calls it is lost (both drafts that token, confidence 0.02: the plain steps that time
// t(0)); forwards of 1 / 2 / 3 rows busy-wait 100 / 176 / 180 us (the hump at the first draft).
class SampLM : public LanguageModel {
 public:
  static constexpr int kV = 16, kA = 10, kB = 11, kC = 12;
  void forward(const int32_t*, int n, int, float* logits, int n_out) override {
    static constexpr double us[3] = {100, 176, 180};
    xeno::testing::spin_us(n <= 3 ? us[n - 1] : 180 + 4.0 * (n - 3));
    if (!logits) return;
    for (int i = 0; i < n_out; ++i) {
      float* lg = logits + (size_t)i * kV;
      for (int v = 0; v < kV; ++v) lg[v] = -60.f;
      lg[kA] = std::log(0.7f);
      lg[kB] = std::log(0.3f);
    }
  }
  void reset() override {}
  int vocab() const override { return kV; }
  int max_chunk() const override { return 64; }
  int max_seq() const override { return 1 << 30; }
  bool has_drafter() const override { return true; }
  int draft_max() const override { return 2; }
  int draft_default() const override { return 2; }
  bool draft_block() const override { return true; }
  bool draft_confidence() const override { return true; }
  void draft(int32_t, int, int, float, uint64_t seed, std::vector<int32_t>& toks, std::vector<float>& probs,
             std::vector<float>& dist, std::vector<float>* conf, const DraftController::Stop*) override {
    std::mt19937_64 r(seed);
    auto u = [&] { return (r() >> 11) * 0x1p-53; };
    dist.assign(2 * kV, 0.f);
    if (u() < 0.15) {  // lost: two drafts the target gives no mass, and the drafter knows
      for (int i = 0; i < 2; ++i) {
        toks.push_back(kC);
        probs.push_back(1.f);
        dist[i * kV + kC] = 1.f;
      }
      if (conf) conf->assign(2, 0.02f);
      return;
    }
    const bool a1 = u() < 0.5;
    toks.push_back(a1 ? kA : kB);
    probs.push_back(0.5f);
    dist[kA] = dist[kB] = 0.5f;
    if (a1) {  // the second draft: a sample of the target's distribution
      const bool a2 = u() < 0.7;
      toks.push_back(a2 ? kA : kB);
      probs.push_back(a2 ? 0.7f : 0.3f);
      dist[kV + kA] = 0.7f;
      dist[kV + kB] = 0.3f;
    } else {  // ... or a token the target gives no mass
      toks.push_back(kC);
      probs.push_back(1.f);
      dist[kV + kC] = 1.f;
    }
    if (conf) {
      conf->clear();
      conf->push_back(0.8f);
      conf->push_back(a1 ? 0.97f : 0.02f);
    }
  }
};

bool run_engine_sampling(const std::string& tj) {
  bool ok = true;
  printf("the same through Engine::generate (sampled requests, gate on, 30000 tokens per row):\n");
  for (const bool copy : {false, true}) {
    Engine eng(std::unique_ptr<LanguageModel>(new SampLM()), std::make_unique<BpeTokenizer>(tj), {});
    eng.tune.copy_draft = copy ? 2 : 0;  // everywhere: the mock's text has no code blocks
    GenRequest rq;
    rq.prompt = {SampLM::kA, SampLM::kB, SampLM::kA, SampLM::kA};
    rq.max_tokens = 3000;
    rq.sampling.temperature = 1.0f;
    rq.speculative = -1;
    long n = 0, na = 0, steps = 0, drafted = 0, copy_steps = 0, bad = 0;
    for (int r = 0; r < 10; ++r) {  // the controllers persist across requests
      rq.sampling.seed = 1000 + r;
      eng.reset_cache();
      const GenStats st = eng.generate(rq, [&](const std::string&, int32_t t) {
        if (t < 0) return true;
        ++n;
        na += t == SampLM::kA;
        bad += t != SampLM::kA && t != SampLM::kB;
        return true;
      });
      steps += st.spec_steps;
      drafted += st.spec_drafted;
      copy_steps += st.copy_steps;
    }
    const double f = (double)na / n;
    const DraftController& dc = eng.draft_controller(true);
    // 30000 tokens: one sigma is 0.0026. The rows must be exact and must be drafting
    const bool pass = std::fabs(f - 0.7) < 0.012 && bad == 0 && n == 30000 && drafted > steps / 2;
    printf(
        "  copy lane %s: P(A) = %.4f, %.2f tokens/step, %.2f drafts verified/step, %ld copy steps; t(k) us = %.0f%s "
        "%.0f%s %.0f%s  %s\n",
        copy ? "on " : "off", f, (double)n / std::max(1L, steps), (double)drafted / std::max(1L, steps), copy_steps,
        dc.t(0) * 1e6, dc.timed(0) ? "" : "*", dc.t(1) * 1e6, dc.timed(1) ? "" : "*", dc.t(2) * 1e6,
        dc.timed(2) ? "" : "*", pass ? "ok" : "FAIL");
    ok &= pass;
    // sampled requests have their own controller: the greedy one never saw a step
    ok &= eng.draft_controller(false).observed() == 0;
  }
  return ok;
}

// a request whose temperature is NaN (a JSON body may carry one) is refused with an error before anything runs: no
// fatal check, no tokens
bool run_nan_temperature(const std::string& tj) {
  Engine eng(std::unique_ptr<LanguageModel>(new SampLM()), std::make_unique<BpeTokenizer>(tj), {});
  GenRequest rq;
  rq.prompt = {SampLM::kA, SampLM::kB, SampLM::kA, SampLM::kA};
  rq.max_tokens = 20;
  rq.sampling.temperature = std::nanf("");
  rq.speculative = -1;
  int calls = 0;
  const GenStats st = eng.generate(rq, [&](const std::string&, int32_t) {
    ++calls;
    return true;
  });
  const bool pass = !st.error.empty() && calls == 0 && st.gen_tokens == 0;
  printf("  temperature NaN: %s (%d callbacks)  %s\n", st.error.empty() ? "no error" : st.error.c_str(), calls,
         pass ? "ok" : "FAIL");
  return pass;
}

}  // namespace

int main(int argc, char** argv) {
  bool ok = true;
  printf("draft-length controller vs synthetic acceptance / cost:\n");
  // DSV4-like: one draft call per step (cost independent of k), verify cost from the routed-expert bytes per step
  ok &= run_synth("p=0.85, t=1+0.3k", {{0, .85, .85, .85, .85, .85}, 1.0, 0.3}, 5, 5);
  ok &= run_synth("p=0.6, t=1+0.3k", {{0, .6, .6, .6, .6, .6}, 1.0, 0.3}, 5, 5);
  ok &= run_synth("p=0.25, t=1+0.4k", {{0, .25, .25, .25, .25, .25}, 1.0, 0.4}, 5, 3);
  ok &= run_synth("p=0.95, t=1+0.05k", {{0, .95, .95, .95, .95, .95, .95}, 1.0, 0.05}, 6, 3);
  ok &= run_synth("p falls: .9 .7 .5 .3 .2", {{0, .9, .7, .5, .3, .2}, 1.0, 0.25}, 5, 5);
  printf("confidence gate on synthetic confidences:\n");
  ok &= run_gate_unit();
  ok &= run_cal_position();
  printf("confidence gate when the request samples (the length must not depend on the draft being verified):\n");
  ok &= run_gate_sampling();
  ok &= run_gate_sampling_live();
  ok &= run_stop_causal();

  printf("engine generate loop on a mock model (greedy output must not depend on the draft length):\n");
  const std::string tj = argc > 1 ? argv[1] : "data/packs/dsv41-syn/tokenizer.json";
  ok &= run_engine_sampling(tj);
  ok &= run_nan_temperature(tj);
  auto* mm = new MockLM();
  Engine eng(std::unique_ptr<LanguageModel>(mm), std::make_unique<BpeTokenizer>(tj), {});
  eng.tune.copy_draft = 2;  // everywhere: the mock's text has no code blocks
  GenRequest rq;
  for (int i = 0; i < 40; ++i) rq.prompt.push_back(1 + (i * 37) % (mm->V - 1));
  rq.max_tokens = 300;
  rq.sampling.temperature = 0;
  std::vector<int32_t> ref;
  for (int sp : {0, 1, 3, 6, -1, -1}) {
    rq.speculative = sp;
    std::vector<int32_t> out;
    eng.reset_cache();
    GenStats st = eng.generate(rq, [&](const std::string&, int32_t t) {
      if (t >= 0) out.push_back(t);
      return true;
    });
    if (sp == 0) ref = out;
    const bool same = out == ref && (int)out.size() == rq.max_tokens;
    std::string ks;
    for (size_t k = 0; k < st.spec_k_count.size(); ++k) ks += fmt::format(" {}", st.spec_k_count[k]);
    printf("  spec %-2s: %3zu tokens in %.3f s, %d steps, acceptance %.1f %%, steps per k:%s  %s\n",
           sp < 0 ? "a" : std::to_string(sp).c_str(), out.size(), st.decode_s, st.spec_steps,
           100.0 * st.spec_accepted / std::max(1, st.spec_drafted), ks.c_str(), same ? "identical" : "DIFFERS");
    ok &= same;
  }
  const DraftController& c = eng.draft_controller();
  printf("  controller after the adaptive runs: best k=%d, p1..p6 =", c.best());
  for (int i = 1; i <= c.kmax(); ++i) printf(" %.2f", c.p(i));
  printf("; t(k) ms =");
  for (int k = 0; k <= c.kmax(); ++k) printf(" %.2f%s", c.t(k) * 1e3, c.timed(k) ? "" : "*");
  printf("\n");
  // mock acceptance 0.85, verify 200 + 60 us/token, drafts 15 us each: E/t peaks at k = 4-6
  ok &= c.best() >= 3;
  // a drafter without confidences (draft_confidence() false) is never asked for them: the gate stays out of its way
  ok &= mm->conf_calls == 0;
  printf("  the mock has no confidences; the engine asked for them on %d draft calls\n", mm->conf_calls);

  // a cancelled request (GenRequest::cancel, a server's flag for a client that went away) stops at the next prefill
  // chunk boundary or before the next token, generated nothing wrong, and leaves the cache usable: the next request
  // over the same prompt runs as if nothing had happened
  {
    std::atomic<bool> gone{true};
    GenRequest cq = rq;
    cq.cancel = &gone;
    cq.speculative = -1;
    eng.reset_cache();
    int calls = 0;
    GenStats st = eng.generate(cq, [&](const std::string&, int32_t) {
      ++calls;
      return true;
    });
    const bool pre = st.cancelled && calls == 0 && st.gen_tokens == 0 && st.error.empty();
    gone = false;
    std::vector<int32_t> out;
    st = eng.generate(cq, [&](const std::string&, int32_t t) {
      if (t >= 0) out.push_back(t);
      if (out.size() == 5) gone = true;
      return true;
    });
    const size_t mid_n = out.size();
    const bool mid = st.cancelled && mid_n == 5 && std::equal(out.begin(), out.end(), ref.begin());
    gone = false;
    out.clear();
    st = eng.generate(cq, [&](const std::string&, int32_t t) {
      if (t >= 0) out.push_back(t);
      return true;
    });
    const bool after = !st.cancelled && out == ref;
    printf(
        "  cancel: before the prefill %s (%d callbacks), after 5 tokens %s (%zu tokens, the plain run's), the next "
        "request %s\n",
        pre ? "stopped" : "RAN", calls, mid ? "stopped" : "RAN ON", mid_n, after ? "identical" : "DIFFERS");
    ok &= pre && mid && after;
    // mid-prefill (8-token chunks, the flag set while the third chunk computes): the request stops at the boundary
    // after it, the 24 fed tokens are the cached prefix, and the retry feeds only the rest and generates the plain run
    eng.reset_cache();
    gone = false;
    cq.chunk = 8;
    calls = 0;
    mm->on_forward = [&](int p, int) {
      if (p == 16) gone = true;
    };
    st = eng.generate(cq, [&](const std::string&, int32_t) {
      ++calls;
      return true;
    });
    const bool stop_mid = st.cancelled && calls == 0 && st.gen_tokens == 0;
    gone = false;
    int first_fed = -1;
    mm->on_forward = [&](int p, int) {
      if (first_fed < 0) first_fed = p;
    };
    out.clear();
    st = eng.generate(cq, [&](const std::string&, int32_t t) {
      if (t >= 0) out.push_back(t);
      return true;
    });
    mm->on_forward = nullptr;
    const bool resumed = !st.cancelled && st.reused_tokens == 24 && first_fed == 24 && out == ref;
    printf("  cancel mid-prefill: %s; the retry reused %d tokens, fed from %d, output %s\n",
           stop_mid ? "stopped" : "RAN ON", st.reused_tokens, first_fed, out == ref ? "identical" : "DIFFERS");
    ok &= stop_mid && resumed;
  }

  // The drafts of a reply's last step may go on past its last token (a stop token, or the one that fills max_tokens):
  // the conversation keeps what plain decoding keeps, so the next turn extends it.
  {
    auto* m = new MockLM();
    m->miss = 0;  // every draft is accepted
    Engine e(std::unique_ptr<LanguageModel>(m), std::make_unique<BpeTokenizer>(tj), {});
    e.tune.copy_draft = 0;
    GenRequest eq = rq;
    eq.chunk = 0;
    int cases = 0, bad = 0;
    for (int j = 10; j < 26; ++j)  // the last token at every place in a step
      for (const bool by_token : {true, false}) {
        if (by_token && std::find(ref.begin(), ref.begin() + j, ref[j]) != ref.begin() + j) continue;  // (ends earlier)
        const size_t kept = rq.prompt.size() + (by_token ? j : j - 1);  // the last token is not fed
        for (const int sp : {0, 3, 6}) {
          e.reset_cache();
          eq.prompt = rq.prompt;
          eq.speculative = sp;
          eq.max_tokens = by_token ? rq.max_tokens : j;
          eq.stop_tokens.clear();
          if (by_token) eq.stop_tokens.push_back(ref[j]);
          std::vector<int32_t> out;
          e.generate(eq, [&](const std::string&, int32_t t) {
            if (t >= 0) out.push_back(t);
            return true;
          });
          const bool text = (int)out.size() == j && std::equal(out.begin(), out.end(), ref.begin());
          eq.prompt.insert(eq.prompt.end(), ref.begin(), ref.begin() + j);
          for (int i = 0; i < 20; ++i) eq.prompt.push_back(1 + (ref[j] + 1 + i * 5) % (m->V - 1));
          eq.max_tokens = 1;
          eq.stop_tokens.clear();
          const GenStats st = e.generate(eq, [](const std::string&, int32_t) { return true; });
          ++cases;
          bad += !text || st.reused_tokens != (int)kept;
        }
      }
    printf("  the next turn extends a reply that ends inside its drafts: %d of %d cases\n", cases - bad, cases);
    ok &= bad == 0 && cases > 48;
  }

  printf("confidence gate in the engine (a mock whose drafter knows which drafts are wrong; miss 0.3):\n");
  // The same model with the gate on and off: identical tokens, and the gated runs verify more tokens per step because
  // they stop before the drafts the drafter doubts. With the in-chain stop the chain also stops drafting there (one
  // doubtful draft per step, never the rest of the budget); without it the chain is asked for choose_gated() drafts
  // and the gate drops the doubtful tail after the fact.
  auto make = [&](bool gate, double info, bool stop) {
    auto* m = new MockLM();
    m->miss = 0.3;
    m->conf_info = info;
    m->stops = stop;
    auto e = std::make_unique<Engine>(std::unique_ptr<LanguageModel>(m), std::make_unique<BpeTokenizer>(tj),
                                      std::vector<int32_t>{});
    e->tune.copy_draft = 2;
    e->tune.draft_gate = gate;
    return std::pair<std::unique_ptr<Engine>, MockLM*>(std::move(e), m);
  };
  auto g_on = make(true, 1.0, true), g_nostop = make(true, 1.0, false), g_off = make(false, 1.0, true),
       g_blind = make(true, 0.0, true);
  rq.max_tokens = 600;
  auto gen = [&](std::pair<std::unique_ptr<Engine>, MockLM*>& e, int sp, std::vector<int32_t>& out) {
    rq.speculative = sp;
    out.clear();
    e.first->reset_cache();
    e.second->drafts_made = 0;
    return e.first->generate(rq, [&](const std::string&, int32_t t) {
      if (t >= 0) out.push_back(t);
      return true;
    });
  };
  std::vector<int32_t> ref2, o1, o2, o3, o4;
  gen(g_off, 0, ref2);
  double tps_on = 0, tps_nostop = 0, tps_off = 0;
  int made_on = 0, made_nostop = 0;
  for (int rep = 0; rep < 2; ++rep) {  // two requests: the calibration table persists across them
    GenStats s_off = gen(g_off, -1, o1);
    const GenStats s_on = gen(g_on, -1, o2);
    made_on = g_on.second->drafts_made;
    const GenStats s_nostop = gen(g_nostop, -1, o4);
    made_nostop = g_nostop.second->drafts_made;
    const GenStats s_blind = gen(g_blind, -1, o3);
    auto line = [&](const char* name, const GenStats& s, int made, const std::vector<int32_t>& o) {
      std::string ks;
      for (size_t k = 0; k < s.spec_k_count.size(); ++k) ks += fmt::format(" {}", s.spec_k_count[k]);
      printf(
          "  %-23s %3zu tokens %.3f s, %3d steps, %.2f tok/step, %.2f drafts made/step, accepted %5.1f %%, gate %3d "
          "steps %3d dropped "
          "%3d never drafted; steps per k:%s  %s\n",
          name, o.size(), s.decode_s, s.spec_steps, (double)s.gen_tokens / std::max(1, s.spec_steps),
          (double)made / std::max(1, s.spec_steps), 100.0 * s.spec_accepted / std::max(1, s.spec_drafted), s.gate_steps,
          s.gate_cut, s.gate_saved, ks.c_str(), o == ref2 ? "identical" : "DIFFERS");
      ok &= o == ref2 && (int)o.size() == rq.max_tokens;
    };
    line("adaptive, gate off", s_off, g_off.second->drafts_made, o1);
    line("gate on, chain stop", s_on, made_on, o2);
    line("gate on, no stop", s_nostop, made_nostop, o4);
    line("gate on, no confidences", s_blind, g_blind.second->drafts_made, o3);
    tps_off = (double)s_off.gen_tokens / s_off.spec_steps;
    tps_on = (double)s_on.gen_tokens / s_on.spec_steps;
    tps_nostop = (double)s_nostop.gen_tokens / s_nostop.spec_steps;
    ok &= s_off.gate_steps == 0 && s_on.gate_steps > 0 && s_nostop.gate_steps > 0 && s_blind.gate_steps == 0;
    // the stop: drafts the chain never made, and at most the one doubtful draft per step unverified (plus the
    // exploration step's extra one); without it: nothing saved, the gate drops what was drafted
    ok &= s_on.gate_saved > 0 && s_nostop.gate_saved == 0;
    ok &= made_on - s_on.spec_drafted <= s_on.spec_steps + s_on.spec_steps / DraftController::kExplore + 1;
  }
  const DraftController& cg = g_on.first->draft_controller();
  // the mock's doubtful drafts say 0.1 ± 0.04: bins 0..2 of 16; they are verified only on the exploration steps
  const int low_obs = cg.observations(0.03f) + cg.observations(0.1f) + cg.observations(0.16f);
  printf(
      "  gated controller: cal(0.1) = %.2f (%d observations in the low bins), cal(0.9) = %.2f, %lld observations in "
      "all; "
      "tokens/step gate on / off = %.2f / %.2f (%.2fx), without the chain stop %.2f (%.2fx)\n",
      cg.calibrated(0.1f), low_obs, cg.calibrated(0.9f), cg.observed(), tps_on, tps_off, tps_on / tps_off, tps_nostop,
      tps_nostop / tps_off);
  // a drafter that knows: the drafts it doubts are nearly all wrong (and the exploration step did verify some, else the
  // low bins would only hold their prior), the ones it trusts nearly all right
  ok &= low_obs >= 5 && cg.calibrated(0.1f) < 0.25 && cg.calibrated(0.9f) > 0.9;
  // the mock's oracle drafter at miss 0.3, kmax 6: a step keeps the run of right drafts, 1 + Σ 0.7^j = 3.06 tokens —
  // a count the stop reaches whatever the host's load (the ungated controller's k, and so tps_off, follows timings)
  ok &= tps_on > 2.9 && tps_on > 1.3 * tps_off && tps_on > tps_nostop && tps_nostop > 1.1 * tps_off;
  printf("%s\n", ok ? "SPEC OK" : "SPEC FAIL");
  return ok ? 0 : 1;
}
