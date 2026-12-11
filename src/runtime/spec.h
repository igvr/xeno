// Adaptive draft length for speculative decoding.
#pragma once
#include <algorithm>
#include <vector>

namespace xeno {

// Chooses the number of draft tokens k (0 .. kmax) of each speculative step to maximise the expected committed tokens
// per second, E(k) / t(k):
//   E(k) = 1 + Σ_{j=1..k} Π_{i<=j} p_i   p_i = P(draft i accepted | drafts 1..i-1 were): an EMA per position over the
//          steps that reached it (a rejection ends a step's observations; the verifier always adds one token);
//   t(k) = EMA of the measured step times (draft + verify + rollback / drafter update) with k drafts; t of an
//          unmeasured k is interpolated linearly between measured neighbours, extrapolated with the slope of the last
//          two measured points or, from a single point, with a prior of +30 % of a one-token step per extra verified
//          token (about the routed-expert bytes a token adds to a verify step).
// Every kExplore steps it tries a neighbour of the best k (alternately k+1 and k-1), so p beyond the current k and the
// neighbours' times stay current. The choice never changes greedy output (a token's computation does not depend on
// the step size), only speed. k = 0 is a plain decoding step (no draft call).
//
// Confidence gate: when the drafter reports its own confidence c_i per draft (its estimate that draft i is accepted
// given the earlier ones were: DSpark's confidence head, the copy drafter's token class), the step's length comes from
// this step's drafts instead of the position average:
// k = argmax E_c(k) − λ t(k), E_c(k) = 1 + Σ_{j<=k} Π_{i<=j} cal(c_i), λ = the lane's achieved rate (EMA of committed
// tokens per step time). The ratio E / t that choose() maximises is the long-run rate only when every step is alike
// (then Σ E / Σ t = E / t); over steps that differ — the gate's whole point — the long-run rate Σ E_s / Σ t_s is
// maximised step by step by E_s(k) − λ t_s(k) with λ that rate itself (Dinkelbach: the value of λ at which the
// maximum is 0 is the optimum; the achieved rate climbs to it). The ratio rule over-drafts a doubtful first token
// whose continuation looks sure (it buys the continuation's ratio at the first token's risk); the rate rule does not.
// cal() is a calibration table over the confidence (kCalBins bins, EMA of the observed acceptance of the verified
// drafts in each bin, prior = the confidence itself or the drafter's prior per class), so a drafter whose confidence
// is uninformative converges to its average acceptance and the gate to the controller's plain choice. Greedy: still
// exact, the gate only drops drafts and a deterministic verifier commits the same tokens whatever is dropped.
// Sampling (temperature > 0) needs more: speculative sampling reproduces the target's distribution only if the
// decision to verify draft j does not depend on draft j's token (DSpark paper, 2607.05147, section 3.2.2 / appendix A:
// a non-anticipating length). The argmax above reads c_{j+1}, which is a function of the sampled draft j (DSpark:
// W1[x_j] in the confidence head), so it selects on the token it is about to verify — the paper's example turns a
// 0.7 / 0.3 target into 0.85 / 0.15. The causal rule (gate(c, n, true), Stop::causal) decides left to right instead:
// draft j is admitted when, from c_1..c_j and a prior for the later positions that only earlier steps wrote (pb_: an
// average of cal(c_i) per position, weighted by the step's survival to i), some length m >= j is worth more than
// stopping at j - 1,
//   E(j-1) + a_{j-1} cal(c_j) (1 + Σ_{u=j+1..m} Π_{i=j+1..u} pb_i) − λ t(m)  >  E(j-1) − λ t(j-1),
// and the first draft not admitted ends the step. {k >= j} is then a function of the context, the earlier drafts and
// earlier steps, so given them draft j is still a sample of its draft distribution and accept / residual gives the
// target's. The prior look-ahead is what carries the rule over a step in t() that is not convex (the first verified
// draft costs more than the next); a plain "is value(j) > value(j-1)" stop would sit below it. The exploration draft
// (one past the choice, by the step counter) is causal too.
// Calibration per position (the paper calibrates each draft position with its own temperature; its reliability
// curves differ by position): next to the table over the confidence there is one per draft position, and the gate
// reads cal(c, i) = w · position table + (1 − w) · shared table, w = n / (n + kCalShrink), n the observations of that
// position's bin. A cell with few observations is the shared table, a well-observed one its own acceptance: no
// calibration data, it is learned from the verifier like the shared table.
// Greedy and sampled requests accept differently (argmax match against min(1, p/q)): the engine keeps one controller
// per regime.
// A block drafter's call costs about the same whatever is asked: its whole block is gated (greedy: the call ends where
// the Stop says no later draft can change the choice). A drafter that pays per draft (a chain drafter, e.g. the mock)
// runs the gate online inside its chain (Stop, LanguageModel::draft's `stop`): after each draft it asks whether any
// continuation can still beat the best prefix so far — the upper bound takes every later draft as accepted — and
// stops where the gate would stop, so the chain is asked for kmax and makes k + 1 drafts for a k-step (the doubtful
// one it stopped at, verified on the exploration step). Exact: it never withholds a draft the gate would have kept.
// A per-draft drafter without the stop is asked for choose_gated() drafts: one more than the gate has been keeping
// (under the gate the position EMA p_i only sees the drafts the gate kept and would drift to 1).
// A rate as the ratio of two EMAs (tokens, time): the long-run rate of steps that differ is Σ tokens / Σ time, which a
// mean of per-step ratios (a plain step's 1 / t(0), a 7-draft step's 8 / t(7)) does not estimate.
struct RateEma {
  double tok = 0, time = 0;
  static constexpr double kAlpha = 0.05;
  void add(double n, double dt) {
    tok = time > 0 ? tok + kAlpha * (n - tok) : n;
    time = time > 0 ? time + kAlpha * (dt - time) : dt;
  }
  void reset() { tok = time = 0; }
  double rate() const { return time > 0 ? tok / time : 0; }
};

class DraftController {
 public:
  static constexpr double kAlphaP = 0.08, kAlphaT = 0.2, kPriorSlope = 0.3, kAlphaC = 0.02, kAlphaG = 0.1,
                          kAlphaB = 0.05;
  static constexpr int kExplore = 12, kCalBins = 16;
  static constexpr double kCalShrink = 12;  // observations at which a position's bin weighs as much as the shared one
  static constexpr int kMaxK = 16;          // most drafts a step can gate (the engine's cap is kDecodeMaxT - 1)
  // The gate as an online decision inside a per-draft drafter's chain. A value: the drafter copies it per thread and
  // every thread reaches the same decision from the same confidence (no barrier). more(c): draft j (the next one, from
  // 0) was made with confidence c — make another? Yes while some k > j can beat the best value so far even if drafts
  // j+1..k were all accepted, E(j) + pr·(k - j) − λ t(k) > max_{i<=j} E(i) − λ t(i); on an exploration step one more
  // when the best prefix is the whole chain so far (the gate verifies one past its choice; a stop before a doubtful
  // draft already made that draft). λ = 0 before the lane's first step: the ratio rule then (value(k) = E(k) / t(k)).
  // causal (sampling): more(c) is "was this draft admitted, and is there room for another" — the chain makes the one
  // draft the rule turns down (its confidence is the decision) and that draft is the exploration step's extra one.
  struct Stop {
    int n = 0;  // drafts asked for (the chain's cap)
    bool explore = false;
    bool causal = false;
    double lambda = 0;
    double cal[kMaxK + 1][kCalBins];  // cal[i][bin]: the calibration of draft i = 1..n (position-blended)
    double t[kMaxK + 1];
    double pb[kMaxK + 1];            // causal: the position priors, pb[1..n]
    int j = 0, bj = 0;               // drafts made, the best prefix
    double pr = 1, e = 1, best = 0;  // Π cal, E(j), max_{i<=j} value(i)
    bool extra = false;              // the exploration draft was granted
    double value(double e_k, int k) const { return lambda > 0 ? e_k - lambda * t[k] : e_k / t[k]; }
    bool more(float c);
  };
  void init(int kmax, int k0, double p0 = 0.7);
  // calibration prior per confidence bin (after init(); default: the bin's centre — a drafter whose confidence is a
  // probability). A drafter whose "confidence" is a class index (CopyDrafter) supplies the acceptance it expects of
  // each class; the prior weighs one observation.
  void calibration_prior(const double* p, int n) {
    for (int b = 0; b < std::min(n, kCalBins); ++b) cal_[b] = p[b];
  }
  bool ready() const { return kmax_ > 0; }
  int kmax() const { return kmax_; }
  int choose();  // k for the next step (with exploration)
  // drafts to ask a per-draft drafter for when the gate decides the length: ceil(EMA of the gate's k) + 1, with
  // choose()'s exploration; choose() itself until the gate has decided a step
  int choose_gated();
  // a finished step: k drafts verified, `accepted` of them taken, wall time (< 0: not timed, e.g. a request's first
  // step)
  void update(int k, int accepted, double seconds);
  // the achieved rate of the generation this lane belongs to: committed tokens per step time (RateEma), in t()'s
  // units — prior units (1 + kPriorSlope · k, whatever the step's clock said) until a step of this lane is timed,
  // seconds from then on (the EMA restarts); 0 before the first step — the gate's λ. update() feeds it the lane's own
  // steps; the engine feeds the steps its other lane took (observe_step), so λ is the whole generation's rate: the
  // time a step takes is time the next step, whichever lane drafts it, does not get.
  double rate() const { return rate_.rate(); }
  void observe_step(int committed, int k, double seconds);
  int best() const;                        // argmax E(k) / t(k)
  double p(int i) const { return p_[i]; }  // i = 1 .. kmax
  double t(int k) const;                   // estimated step time, k = 0 .. kmax (prior units before any timing)
  double expected(int k) const;            // E(k)
  bool timed(int k) const { return nt_[k] > 0; }
  bool any_timed() const {  // t() is in seconds (else in prior units: 1 + kPriorSlope · k)
    for (int n : nt_)
      if (n) return true;
    return false;
  }
  // the confidence gate: of the n drafts with confidences c[0..n), the k <= min(n, kmax) to verify (argmax
  // E_c(k) − λ t(k); on the exploration step of choose() one more, so the calibration keeps seeing the gate's margin).
  // causal = the request samples (temperature > 0): the non-anticipating rule of the header, looking ahead over the
  // lane's kmax positions whatever n is (so a chain its Stop ended and the gate over the drafts it made agree).
  int gate(const float* c, int n, bool causal = false) const;
  // the causal rule's position priors: a gated step's confidences, all the drafter made (a block drafter: its whole
  // block every step, whatever the gate kept). Written after the step's gate, read by later steps only.
  void observe_prior(const float* c, int n);
  double prior(int i) const { return pb_[i]; }   // i = 1 .. kmax
  void position_prior(const double* p, int n) {  // p[0..n) for positions 1..n (tests; default: init()'s p0)
    for (int i = 1; i <= std::min(n, kmax_); ++i) pb_[i] = p[i - 1];
  }
  // the same for a lane whose steps the gate alone decides (the copy lane: no choose() counted the step): counts it,
  // so the exploration (one draft past the choice every kExplore steps) keeps every class under the margin observed
  int gate_step(const float* c, int n) {
    ++steps_;
    return gate(c, n);
  }
  double expected(const float* c, int k) const;  // E_c(k) with calibrated confidences
  double calibrated(float c) const;              // cal(c): acceptance observed at this confidence (the shared table)
  double calibrated(float c, int i) const;       // cal(c, i): for draft position i = 1..kmax (what the gate uses)
  int observations(float c, int i) const { return ncalp_[(size_t)i * kCalBins + bin(c)]; }
  // a finished gated step: drafts 1..min(k, accepted+1) with confidences c were verified (i <= accepted: taken) —
  // the calibration's observations; kgate = the gate's choice (k when nothing cut the step after the gate), the
  // running k for choose_gated()
  void observe(const float* c, int k, int accepted, int kgate);
  long long observed() const { return nobs_; }               // calibration observations so far
  int observations(float c) const { return ncal_[bin(c)]; }  // in the bin of this confidence
  double gate_k() const { return gk_; }                      // EMA of the gate's k (< 0: no gated step yet)
  // begins a step whose drafter runs the gate in its chain (counts the step like choose() does): the stop for a chain
  // of up to n drafts; gate() then decides over the drafts it made (with the same `causal`)
  Stop stop(int n, bool causal = false);
  // the same decision state without counting a step (a block drafter's step was counted by choose(): its drafter
  // asks the stop only whether the first draft can be worth verifying, before it pays for the rest of the call)
  Stop peek_stop(int n, bool causal = false) const;

 private:
  static int bin(float c) { return std::clamp((int)(c * kCalBins), 0, kCalBins - 1); }
  template <class P>
  int argmax_rate(int n, P p) const;  // argmax_{k<=n} (1 + Σ_j Π_{i<=j} p(i)) / t(k)
  template <class P>
  int argmax_value(int n, P p) const;  // argmax_{k<=n} (1 + Σ_j Π_{i<=j} p(i)) − rate() · t(k) (rate() > 0)
  bool explore_up() const { return steps_ % kExplore == kExplore / 2; }  // this step tries one past the choice
  int explore(int b, int top) const;                                     // choose()'s exploration around b (this step)
  int kmax_ = 0, k0_ = 0;
  long long steps_ = 0, nobs_ = 0;
  std::vector<double> p_, t_;  // p_[1..kmax], t_[0..kmax]
  std::vector<int> nt_;        // timed steps per k
  std::vector<double> cal_;    // [kCalBins] acceptance per confidence bin
  std::vector<double> pb_;     // pb_[1..kmax]: cal(c_i) averaged over earlier steps (the causal rule's look-ahead)
  std::vector<int> ncal_;      // observations per bin
  std::vector<double> calp_;   // [(kmax + 1) * kCalBins] acceptance per position and bin (mean, then EMA)
  std::vector<int> ncalp_;     // its observations
  double gk_ = -1;             // EMA of the gate's k
  RateEma rate_;               // committed tokens and step time per step, t()'s units
};

}  // namespace xeno
