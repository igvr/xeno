#include "runtime/spec.h"

#include <algorithm>
#include <cmath>

namespace xeno {

void DraftController::init(int kmax, int k0, double p0) {
  kmax_ = std::max(0, kmax);
  k0_ = std::clamp(k0, 0, kmax_);
  steps_ = 0;
  nobs_ = 0;
  p_.assign(kmax_ + 1, p0);
  t_.assign(kmax_ + 1, 0.0);
  nt_.assign(kmax_ + 1, 0);
  cal_.resize(kCalBins);
  for (int b = 0; b < kCalBins; ++b) cal_[b] = (b + 0.5) / kCalBins;  // prior: the confidence is a probability
  ncal_.assign(kCalBins, 0);
  calp_.assign((size_t)(kmax_ + 1) * kCalBins, 0.0);
  ncalp_.assign((size_t)(kmax_ + 1) * kCalBins, 0);
  pb_.assign(kmax_ + 1, p0);
  gk_ = -1;
  rate_.reset();
}

double DraftController::calibrated(float c) const { return cal_[bin(c)]; }

double DraftController::calibrated(float c, int i) const {
  const int b = bin(c);
  if (i < 1 || i > kmax_) return cal_[b];
  const size_t at = (size_t)i * kCalBins + b;
  const double w = ncalp_[at] / (ncalp_[at] + kCalShrink);
  return w > 0 ? cal_[b] + w * (calp_[at] - cal_[b]) : cal_[b];  // no observations: the shared table, bit for bit
}

namespace {
// The causal rule's decision on draft j (1-based) from what is known before its token is drawn: the admitted prefix's
// E(j-1) = e and survival a_{j-1} = pr, draft j's calibrated confidence pc, priors pb(i) for the positions after it.
// Admitted when some length m in j..n is worth more than stopping at j - 1 (λ = 0: the ratio rule, as the gate's).
// Ties stop (the shorter step, as the argmax rules).
template <class T, class PB>
bool admit(int j, int n, double e, double pr, double pc, double lambda, T t, PB pb) {
  const double stop = lambda > 0 ? e - lambda * t(j - 1) : e / t(j - 1);
  double s = 1, tail = 1;  // S(j, m) = 1 + Σ_{u=j+1..m} Π_{i=j+1..u} pb(i)
  for (int m = j; m <= n; ++m) {
    if (m > j) {
      tail *= pb(m);
      s += tail;
    }
    const double em = e + pr * pc * s;
    if ((lambda > 0 ? em - lambda * t(m) : em / t(m)) > stop) return true;
  }
  return false;
}
}  // namespace

DraftController::Stop DraftController::stop(int n, bool causal) {
  ++steps_;
  return peek_stop(n, causal);
}

DraftController::Stop DraftController::peek_stop(int n, bool causal) const {
  Stop s;
  s.n = std::clamp(n, 0, std::min(kmax_, kMaxK));
  s.explore = explore_up();
  s.causal = causal;
  s.lambda = rate();
  for (int i = 0; i <= s.n; ++i)
    for (int b = 0; b < kCalBins; ++b) s.cal[i][b] = calibrated((b + 0.5f) / kCalBins, i);
  for (int k = 0; k <= s.n; ++k) s.t[k] = t(k);
  s.pb[0] = 1;
  for (int k = 1; k <= s.n; ++k) s.pb[k] = pb_[k];
  s.best = s.value(1.0, 0);
  return s;
}

bool DraftController::Stop::more(float c) {
  if (j >= n) return false;
  if (causal) {  // draft j + 1 was made with confidence c: admitted (then another, while there is room)?
    const double pc = cal[j + 1][bin(c)];
    const bool in = admit(j + 1, n, e, pr, pc, lambda, [&](int m) { return t[m]; }, [&](int i) { return pb[i]; });
    ++j;
    if (!in) return false;  // the step ends before it (the exploration step verifies it: no further draft needed)
    pr *= pc;
    e += pr;
    bj = j;
    best = value(e, j);
    return j < n;
  }
  pr *= cal[j + 1][bin(c)];
  e += pr;
  ++j;
  const double r = value(e, j);
  if (r > best) {  // ties: the shorter prefix, as gate()
    best = r;
    bj = j;
  }
  for (int k = j + 1; k <= n; ++k)
    if (value(e + pr * (k - j), k) > best) return true;  // all later drafts accepted could still beat it
  if (explore && !extra && bj == j) {                    // the exploration step verifies one past the gate's choice
    extra = true;
    return true;
  }
  return false;
}

namespace {
// E(k) = 1 + Σ_{j=1..k} Π_{i<=j} p(i), p(i) the acceptance of draft i (i = 1..k) given the earlier ones were accepted
template <class P>
double expected_of(int k, P p) {
  double e = 1, pr = 1;
  for (int i = 1; i <= k; ++i) {
    pr *= p(i);
    e += pr;
  }
  return e;
}
}  // namespace

double DraftController::expected(int k) const {
  return expected_of(k, [&](int i) { return p_[i]; });
}

double DraftController::expected(const float* c, int k) const {
  return expected_of(k, [&](int i) { return calibrated(c[i - 1], i); });
}

template <class P>
int DraftController::argmax_rate(int n, P p) const {
  int b = 0;
  double bs = -1, e = 1, pr = 1;
  for (int k = 0; k <= n; ++k) {
    if (k > 0) {
      pr *= p(k);
      e += pr;
    }
    const double s = e / t(k);
    if (s > bs) {  // ties: the shorter step
      bs = s;
      b = k;
    }
  }
  return b;
}

template <class P>
int DraftController::argmax_value(int n, P p) const {
  int b = 0;
  double bs = -1e300, e = 1, pr = 1;
  for (int k = 0; k <= n; ++k) {
    if (k > 0) {
      pr *= p(k);
      e += pr;
    }
    const double s = e - rate() * t(k);
    if (s > bs) {  // ties: the shorter step
      bs = s;
      b = k;
    }
  }
  return b;
}

// every kExplore steps one more than the best (k+1 half), every kExplore steps one less (k-1 half): the neighbours'
// times and the acceptance beyond the current k stay current
int DraftController::explore(int b, int top) const {
  if (explore_up() && b < top) return b + 1;
  if (steps_ % kExplore == 0 && b > 0) return b - 1;
  return b;
}

int DraftController::gate(const float* c, int n, bool causal) const {
  n = std::min(n, kmax_);
  if (causal) {  // sampling: left to right, draft j's admission from c_1..c_j and the position priors (spec.h)
    const double lam = rate();
    const int top = std::min(kmax_, kMaxK);  // the look-ahead's reach: the lane's cap, as Stop's n
    double e = 1, pr = 1;
    int k = 0;
    for (int j = 1; j <= n; ++j) {
      const double pc = calibrated(c[j - 1], j);
      if (!admit(j, top, e, pr, pc, lam, [&](int m) { return t(m); }, [&](int i) { return pb_[i]; })) break;
      pr *= pc;
      e += pr;
      k = j;
    }
    return explore_up() && k < n ? k + 1 : k;  // the step counter's choice, not the drafts'
  }
  auto p = [&](int i) { return calibrated(c[i - 1], i); };
  const int b = rate() > 0 ? argmax_value(n, p) : argmax_rate(n, p);  // the ratio rule before the first step
  // only the k+1 half of the exploration: one draft past the gate's choice, so the bins just below its margin keep
  // getting verified (a gate that never verifies a low-confidence draft could never learn it was wrong about it);
  // shorter steps need no exploration, the gate takes them whenever a confidence is low
  return explore_up() && b < n ? b + 1 : b;
}

void DraftController::observe(const float* c, int k, int accepted, int kgate) {
  for (int i = 0; i < std::min(k, accepted + 1); ++i) {
    const int b = bin(c[i]);
    const double a = std::max(kAlphaC, 1.0 / (ncal_[b] + 2));  // the prior weighs one observation at first
    cal_[b] += a * ((i < accepted ? 1.0 : 0.0) - cal_[b]);
    ++ncal_[b];
    ++nobs_;
    if (i + 1 <= kmax_) {  // the position's own bin: a running mean, then the same EMA
      const size_t at = (size_t)(i + 1) * kCalBins + b;
      calp_[at] += std::max(kAlphaC, 1.0 / (ncalp_[at] + 1)) * ((i < accepted ? 1.0 : 0.0) - calp_[at]);
      ++ncalp_[at];
    }
  }
  gk_ = gk_ < 0 ? kgate : gk_ + kAlphaG * (kgate - gk_);
}

void DraftController::observe_prior(const float* c, int n) {
  double a = 1;  // the step's survival to position i by its own confidences: what a step that reaches i looks like
  for (int i = 1; i <= std::min(n, kmax_); ++i) {
    const double pc = calibrated(c[i - 1], i);
    pb_[i] += kAlphaB * a * (pc - pb_[i]);
    a *= pc;
  }
}

int DraftController::choose_gated() {
  if (gk_ < 0) return choose();
  ++steps_;
  const int b = std::min(kmax_, (int)std::ceil(gk_ - 1e-9) + 1);
  return explore_up() && b < kmax_ ? b + 1 : b;
}

double DraftController::t(int k) const {
  if (nt_[k]) return t_[k];
  int lo = -1, hi = -1;
  for (int j = k - 1; j >= 0 && lo < 0; --j)
    if (nt_[j]) lo = j;
  for (int j = k + 1; j <= kmax_ && hi < 0; ++j)
    if (nt_[j]) hi = j;
  if (lo >= 0 && hi >= 0) return t_[lo] + (t_[hi] - t_[lo]) * (k - lo) / (hi - lo);
  const int a = lo >= 0 ? lo : hi;  // nearest timed k (all on one side)
  if (a < 0) return 1.0 + kPriorSlope * k;
  int a2 = -1;  // the next timed k on the same side, for a slope
  if (lo >= 0) {
    for (int j = lo - 1; j >= 0 && a2 < 0; --j)
      if (nt_[j]) a2 = j;
  } else {
    for (int j = hi + 1; j <= kmax_ && a2 < 0; ++j)
      if (nt_[j]) a2 = j;
  }
  double slope = a2 >= 0 ? (t_[a] - t_[a2]) / (a - a2) : t_[a] * kPriorSlope / (1.0 + kPriorSlope * a);
  slope = std::max(slope, 0.0);
  return std::max(1e-9, t_[a] + slope * (k - a));
}

int DraftController::best() const {
  if (!any_timed()) return k0_;
  return argmax_rate(kmax_, [&](int i) { return p_[i]; });
}

int DraftController::choose() {
  ++steps_;
  return explore(best(), kmax_);
}

void DraftController::update(int k, int accepted, double seconds) {
  k = std::clamp(k, 0, kmax_);
  for (int i = 1; i <= std::min(k, accepted + 1); ++i) p_[i] += kAlphaP * ((i <= accepted ? 1.0 : 0.0) - p_[i]);
  if (seconds >= 0) {
    if (!any_timed())
      rate_.reset();  // t() switches to seconds with this lane's first timed step: λ restarts in seconds
    t_[k] = nt_[k] ? t_[k] + kAlphaT * (seconds - t_[k]) : seconds;
    nt_[k]++;
  }
  observe_step(accepted + 1, k, seconds);
}

void DraftController::observe_step(int committed, int k, double seconds) {
  // in t()'s units: prior units while nothing of this lane is timed (a step the other lane timed counts as its prior
  // cost), seconds after; an untimed step (a request's first, a cut draft) says nothing about a rate in seconds
  if (!any_timed())
    rate_.add(committed, 1.0 + kPriorSlope * std::clamp(k, 0, kMaxK));
  else if (seconds >= 0)
    rate_.add(committed, seconds);
}

}  // namespace xeno
