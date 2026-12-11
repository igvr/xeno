// Sampler: penalties, temperature, min-p / top-k / top-p truncation, categorical draw — on the vocabulary kernels of
// kernels/cpu/vocab.h. Semantics are those of the straightforward implementation (sort every candidate, walk the
// sorted list): the same kept set and the same probabilities up to the vector exp's 2 ulp; greedy argmax,
// the categorical scan and the final normalisation are bit-identical.
//
// Top-p / top-k without a sort: fp32 values in (0, 1] fall into power-of-two octaves [2^-j-1, 2^-j). One vector pass
// measures the mass (and count) above 8 octave thresholds; the cut-off's octave is the first whose cumulative mass
// (count) reaches the target. Everything above that octave is kept whole; only the octave's members are sorted and
// walked. Peaked distributions (the usual case) leave a handful of members to sort.
#include "runtime/sampler.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_map>

#include "core/check.h"
#include "core/trace.h"
#include "kernels/cpu/vocab.h"
#include "platform/threadpool.h"

namespace xeno {

// The vocabulary passes on the pool: every worker takes a 64-float aligned slice of the row, partial results go to
// its Slot, the caller (worker 0) combines them in worker order — deterministic for a given thread count. One dispatch
// per pass costs far less than a serial pass over a 129 K-float row.
void Sampler::range(int tid, int nth, int n, int& b, int& e) {
  const int blocks = (n + 63) / 64;
  int bb, be;
  WorkerCtx::split_range(blocks, tid, nth, bb, be);
  b = std::min(n, bb * 64);
  e = std::min(n, be * 64);
}

int Sampler::p_argmax(const float* x, int n) {
  if (!pool_) return argmax_f32(x, n);
  slots_.resize(pool_->nthreads());
  pool_->run([&](WorkerCtx& w) {
    int b, e;
    range(w.tid, w.nthreads, n, b, e);
    Slot& s = slots_[w.tid];
    s.cnt = e > b;
    if (e > b) {
      s.idx = b + argmax_f32(x + b, e - b);
      s.mx = x[s.idx];
    }
  });
  int best = -1;  // first maximal element: the lowest worker (lowest indices) among equal maxima
  for (const Slot& s : slots_)
    if (s.cnt && (best < 0 || s.mx > x[best])) best = s.idx;
  return std::max(best, 0);
}

double Sampler::p_max_exp(float* x, int n, float inv_t, int32_t top) {
  if (!pool_) {
    const float mx = top >= 0 ? x[top] : max_f32(x, n);
    return exp_shift_inplace(x, n, mx, inv_t);
  }
  slots_.resize(pool_->nthreads());
  const float known = top >= 0 ? x[top] : 0.f;
  pool_->run([&](WorkerCtx& w) {  // max of every slice, barrier, the shared max (or the known one); exp of every slice
    int b, e;
    range(w.tid, w.nthreads, n, b, e);
    Slot& s = slots_[w.tid];
    float mx = known;
    if (top < 0) {
      s.cnt = e > b;
      s.mx = e > b ? max_f32(x + b, e - b) : 0.f;
      w.barrier_all();
      mx = -INFINITY;
      for (int t = 0; t < w.nthreads; ++t)
        if (slots_[t].cnt) mx = std::max(mx, slots_[t].mx);
    }
    s.sum = e > b ? exp_shift_inplace(x + b, e - b, mx, inv_t) : 0.0;
  });
  double tot = 0;
  for (const Slot& s : slots_) tot += s.sum;
  return tot;
}

void Sampler::p_ladder(const float* x, int n, float floor, const float* tau, int nt, double* mass, int64_t* cnt) {
  if (!pool_) {
    ladder_pass(x, n, floor, tau, nt, mass, cnt);
    return;
  }
  slots_.resize(pool_->nthreads());
  pool_->run([&](WorkerCtx& w) {
    int b, e;
    range(w.tid, w.nthreads, n, b, e);
    Slot& s = slots_[w.tid];
    for (int j = 0; j < nt; ++j) s.mass[j] = 0, s.cnt16[j] = 0;
    if (e > b) ladder_pass(x + b, e - b, floor, tau, nt, mass ? s.mass : nullptr, cnt ? s.cnt16 : nullptr);
  });
  for (int j = 0; j < nt; ++j) {
    double m = 0;
    int64_t c = 0;
    for (const Slot& s : slots_) m += s.mass[j], c += s.cnt16[j];
    if (mass) mass[j] = m;
    if (cnt) cnt[j] = c;
  }
}

int Sampler::p_boundary(const float* x, int n, float floor, float lo, float hi, int32_t* idx, double& mass_hi,
                        int64_t& cnt_hi) {
  if (!pool_) return boundary_pass(x, n, floor, lo, hi, idx, mass_hi, cnt_hi);
  slots_.resize(pool_->nthreads());
  pool_->run([&](WorkerCtx& w) {  // every slice's members into its own part of idx (compacted below)
    int b, e;
    range(w.tid, w.nthreads, n, b, e);
    Slot& s = slots_[w.tid];
    s.cnt = 0;
    s.mass_hi = 0;
    s.cnt_hi = 0;
    if (e > b) {
      s.cnt = boundary_pass(x + b, e - b, floor, lo, hi, idx + b, s.mass_hi, s.cnt_hi);
      for (int k = 0; k < s.cnt; ++k) idx[b + k] += b;
    }
  });
  int m = 0;
  mass_hi = 0;
  cnt_hi = 0;
  const int nth = pool_->nthreads();
  for (int t = 0; t < nth; ++t) {
    const Slot& s = slots_[t];
    mass_hi += s.mass_hi;
    cnt_hi += s.cnt_hi;
    if (!s.cnt) continue;
    int b, e;
    range(t, nth, n, b, e);
    if (b != m) memmove(idx + m, idx + b, (size_t)s.cnt * 4);
    m += s.cnt;
  }
  return m;
}

void Sampler::p_div(const float* x, int n, double tot, float floor, float* out) {
  if (!pool_) {
    div_f64_masked(x, n, tot, floor, out);
    return;
  }
  pool_->run([&](WorkerCtx& w) {
    int b, e;
    range(w.tid, w.nthreads, n, b, e);
    if (e > b) div_f64_masked(x + b, e - b, tot, floor, out + b);
  });
}

// The categorical draw: the first i with Σ_{j<=i} p[j] >= r (index order), else the last non-zero entry. With a
// pool: slice sums in parallel, then the exact scan over the slice the cumulative sum crosses r in (carried on into
// the next slices if the per-entry accumulation falls short of the slice sum by rounding).
int Sampler::p_draw(const float* p, int n, double r) {
  double acc = 0;
  int last = -1;
  if (!pool_) {
    const int i = scan_first_ge(p, n, r, acc, last);
    return i >= 0 ? i : std::max(last, 0);
  }
  slots_.resize(pool_->nthreads());
  pool_->run([&](WorkerCtx& w) {
    int b, e;
    range(w.tid, w.nthreads, n, b, e);
    slots_[w.tid].sum = e > b ? sum_f64(p + b, e - b) : 0.0;
  });
  return p_draw_slots(p, n, r);
}

int Sampler::p_draw_slots(const float* p, int n, double r) {
  const int nth = pool_->nthreads();
  double acc = 0;
  int last = -1;
  int t = 0;
  for (; t < nth; ++t) {
    if (slots_[t].sum > 0 && acc + slots_[t].sum >= r) break;
    acc += slots_[t].sum;
  }
  for (; t < nth; ++t) {
    int b, e;
    range(t, nth, n, b, e);
    if (e <= b) continue;
    int l;
    const int i = scan_first_ge(p + b, e - b, r, acc, l);
    if (i >= 0) return b + i;
    if (l >= 0) last = b + l;
  }
  if (last < 0)  // the sum never reaches r: the last non-zero entry
    for (int i = n - 1; i >= 0 && last < 0; --i)
      if (p[i] > 0.f) last = i;
  return std::max(last, 0);
}

void Sampler::apply_penalties(float* logits, int vocab, const std::vector<int32_t>& history) {
  if (!penalised()) return;
  // token counts of the history, kept incrementally: successive calls see the same history plus a few tokens (the
  // generated ones, the accepted drafts of a verify step) — rebuilding the map from a long context on every call is
  // far slower. Rebuilt when the given history is not an extension of the counted one.
  size_t same = 0;
  while (same < hist_.size() && same < history.size() && hist_[same] == history[same]) ++same;
  if (same < hist_.size()) {
    cnt_.clear();
    hist_.clear();
    same = 0;
  }
  for (size_t i = same; i < history.size(); ++i) {
    const int32_t t = history[i];
    hist_.push_back(t);
    if (t >= 0 && t < vocab) cnt_[t]++;
  }
  for (auto& [t, c] : cnt_) {
    if (t >= vocab) continue;
    float& l = logits[t];
    if (p_.repetition_penalty != 1.f) l = l > 0 ? l / p_.repetition_penalty : l * p_.repetition_penalty;
    l -= p_.presence_penalty + p_.frequency_penalty * c;
  }
}

// Kept set of the truncation: {e >= tau_whole (and >= floor)} ∪ the explicit prefix `extra` (sorted descending, all
// below tau_whole), and its mass.
struct Sampler::Cut {
  float tau_whole = 0.f;  // 0: no truncation above the floor
  std::vector<std::pair<float, int32_t>> extra;
  double mass = 0;  // Σ of the kept set
};

// Locate the octave of the cut-off: the smallest threshold 2^-j (j = 0, 1, …) such that the measure (mass or count) of
// {e >= 2^-j} reaches `target`, by ladder passes of 8 thresholds. Returns the octave [lo, hi) = [2^-j, 2^-j+1) with
// hi = +inf for j = 0, lo = 0 when the ladder bottoms out (every candidate is needed).
void Sampler::find_octave(const float* e, int vocab, float floor, bool by_count, double target, float& lo, float& hi) {
  float tau[8];
  float prev = std::numeric_limits<float>::infinity();
  for (int j0 = 0; j0 < 152; j0 += 8) {
    for (int j = 0; j < 8; ++j) tau[j] = std::ldexp(1.f, -(j0 + j));  // 2^-j0 … 2^-(j0+7), > 0 down to the denormals
    double mass[8];
    int64_t cnt[8];
    p_ladder(e, vocab, floor, tau, 8, by_count ? nullptr : mass, by_count ? cnt : nullptr);
    for (int j = 0; j < 8; ++j) {
      const double v = by_count ? (double)cnt[j] : mass[j];
      if (v >= target) {
        lo = tau[j];
        hi = prev;
        return;
      }
      prev = tau[j];
    }
  }
  lo = 0.f;
  hi = prev;
}

// Exact selection within the octave found by the ladder (the ladder's fp32 masses only choose the octave; the walk
// uses double sums, and moves to the neighbouring octave if the fp32 estimate was off at the boundary). A large octave
// (flat distributions: every value within a factor of two) is refined before sorting: its members are split into 16
// linear sub-ranges, the sub-ranges above the cut-off are kept whole, the one holding it is refined again; a run of
// tied values needs no order at all. So the sort never exceeds ~kSortLimit elements whatever the shape.
void Sampler::select(const float* e, int vocab, float floor, bool by_count, double target, Cut& cut) {
  constexpr int kSortLimit = 1024;
  float lo, hi;
  find_octave(e, vocab, floor, by_count, target, lo, hi);
  for (int iter = 0; iter < 160; ++iter) {
    idx_.resize(vocab);
    double mass_hi;
    int64_t cnt_hi;
    int n = p_boundary(e, vocab, floor, lo, hi, idx_.data(), mass_hi, cnt_hi);
    double have = by_count ? (double)cnt_hi : mass_hi, mass = mass_hi;
    if (have >= target && hi != std::numeric_limits<float>::infinity()) {  // cut-off is above this octave: move up
      lo = hi;
      hi = hi * 2.f;
      if (!(hi > lo)) hi = std::numeric_limits<float>::infinity();
      continue;
    }
    const float olo = lo;  // the octave's lower edge (for moving down)
    bool reached = have >= target;
    int32_t* list = idx_.data();
    // ---- refinement of a large member list
    while (!reached && n > kSortLimit) {
      float vmin = e[list[0]], vmax = vmin;
      for (int i = 1; i < n; ++i) {
        const float v = e[list[i]];
        vmin = std::min(vmin, v);
        vmax = std::max(vmax, v);
      }
      if (vmin == vmax) {  // tied: any prefix is a valid order
        int m = 0;
        while (m < n && !reached) {
          have += by_count ? 1.0 : (double)vmin;
          mass += vmin;
          ++m;
          reached = have >= target;
        }
        n = m;
        break;
      }
      float edge[17];
      for (int b = 0; b <= 16; ++b) edge[b] = vmin + (vmax - vmin) * ((float)b / 16.f);
      edge[16] = std::numeric_limits<float>::infinity();
      double bm[16] = {0};
      int64_t bc[16] = {0};
      auto bucket = [&](float v) {
        int b = std::min(15, std::max(0, (int)((v - vmin) / (vmax - vmin) * 16.f)));
        while (b > 0 && v < edge[b]) --b;  // membership by threshold: b = max{b : v >= edge[b]}
        while (b < 15 && v >= edge[b + 1]) ++b;
        return b;
      };
      for (int i = 0; i < n; ++i) {
        const int b = bucket(e[list[i]]);
        bm[b] += e[list[i]];
        bc[b]++;
      }
      int bs = 0;  // the sub-range holding the cut-off (buckets above it kept whole)
      double h2 = have, m2 = mass;
      for (int b = 15; b >= 0; --b) {
        const double add = by_count ? (double)bc[b] : bm[b];
        if (h2 + add >= target) {
          bs = b;
          break;
        }
        h2 += add;
        m2 += bm[b];
      }
      have = h2;
      mass = m2;
      const float nlo = edge[bs], nhi = bs < 15 ? edge[bs + 1] : hi;
      int m = 0;
      for (int i = 0; i < n; ++i)
        if (bucket(e[list[i]]) == bs) list[m++] = list[i];
      if (m == n && bs == 0 && h2 == have) {  // no progress (degenerate edges): sort what is left
        break;
      }
      n = m;
      lo = nlo;
      hi = nhi;
    }
    // ---- sort and walk the rest
    size_t keep = n;
    if (!reached) {
      buf_.resize(n);
      for (int i = 0; i < n; ++i) buf_[i] = {e[list[i]], list[i]};
      std::sort(buf_.begin(), buf_.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
      for (size_t i = 0; i < buf_.size() && !reached; ++i) {
        have += by_count ? 1.0 : (double)buf_[i].first;
        mass += buf_[i].first;
        if (have >= target) {
          keep = i + 1;
          reached = true;
        }
      }
    } else {
      buf_.resize(n);
      for (int i = 0; i < n; ++i) buf_[i] = {e[list[i]], list[i]};
    }
    if (reached || olo == 0.f) {
      buf_.resize(reached ? keep : n);
      cut.tau_whole = hi;
      cut.extra = buf_;
      cut.mass = mass;
      return;
    }
    // fp32 ladder placed the octave too high: the cut-off is below it — the whole octave joins the kept set
    hi = olo;
    lo = olo > 1.4e-45f ? olo * 0.5f : 0.f;
  }
}

void Sampler::probs(float* logits, int vocab, const std::vector<int32_t>& history, std::vector<float>& out) {
  if (p_.temperature <= 0.f) {
    apply_penalties(logits, vocab, history);
    out.assign(vocab, 0.f);
    out[p_argmax(logits, vocab)] = 1.f;
    return;
  }
  kept(logits, vocab, history, kept_);
  fill(kept_, out);
}

void Sampler::fill(const Kept& k, std::vector<float>& out) {
  out.resize(k.n);                             // every entry is written (zeros for the dropped tokens)
  p_div(k.e, k.n, k.mass, k.thr, out.data());  // e / mass: double division, rounded once
  for (auto& x : k.extra) out[x.second] = (float)((double)x.first / k.mass);
}

void Sampler::truncate(float* logits, int vocab, Cut& cut, float& thr, int32_t top) {
  const float inv_t = 1.f / p_.temperature;
  float* e = logits;  // in place: e_i = exp((l_i - mx) / T) ∈ (0, 1], e = 1 for the argmax
  double tot = p_max_exp(e, vocab, inv_t, top);
  // min_p: keep p >= min_p · p_max, i.e. e >= min_p
  const float floor = p_.min_p > 0.f ? p_.min_p : 0.f;
  int64_t ncand = vocab;
  if (floor > 0.f) {  // exact mass and count of the candidates
    idx_.resize(vocab);
    p_boundary(e, vocab, floor, floor, floor, idx_.data(), tot, ncand);
  }
  cut.tau_whole = 0.f;
  cut.mass = tot;
  if (p_.top_k > 0 && p_.top_k < ncand) select(e, vocab, floor, true, (double)p_.top_k, cut);
  if (p_.top_p < 1.f) {
    const double target = p_.top_p * cut.mass;
    if (cut.tau_whole == 0.f) {
      select(e, vocab, floor, false, target, cut);
    } else {
      // after top-k: the kept set is {e >= tau_k} ∪ extra_k; find the cut-off inside it
      double mass_hi;
      int64_t cnt_hi;
      idx_.resize(vocab);
      p_boundary(e, vocab, floor, cut.tau_whole, cut.tau_whole, idx_.data(), mass_hi, cnt_hi);
      if (mass_hi >= target) {  // inside the whole part
        Cut c2;
        select(e, vocab, floor, false, target, c2);
        cut = c2;
      } else {
        double acc = mass_hi;
        size_t keep = cut.extra.size();
        for (size_t i = 0; i < cut.extra.size(); ++i) {
          acc += cut.extra[i].first;
          if (acc >= target) {
            keep = i + 1;
            break;
          }
        }
        cut.extra.resize(keep);
        cut.mass = acc;
      }
    }
  }
  thr = cut.tau_whole == 0.f ? floor : std::max(floor, cut.tau_whole);
  if (cut.tau_whole == 0.f) cut.extra.clear();
}

float Sampler::Kept::p(int32_t i) const {
  if (e[i] >= thr) return (float)((double)e[i] / mass);
  for (const auto& x : extra)
    if (x.second == i) return (float)((double)x.first / mass);
  return 0.f;
}

void Sampler::kept(float* logits, int vocab, const std::vector<int32_t>& history, Kept& out, int32_t top) {
  XENO_CHECK(p_.temperature > 0.f, "Sampler::kept: a sampled request's rows only");
  ZoneScopedN("sampler kept set");
  apply_penalties(logits, vocab, history);
  Cut cut;
  cut.extra.swap(out.extra);  // (its storage)
  truncate(logits, vocab, cut, out.thr, penalised() ? -1 : top);
  out.e = logits;
  out.n = vocab;
  out.mass = cut.mass;
  out.extra.swap(cut.extra);
}

// r_[i] over the vocabulary: p(i), or the residual max(0, p(i) - q(i)); the entries of the extra list (and the point
// mass's token) patched after the vector pass, which takes them as dropped
double Sampler::fill_r(const Kept& k, bool residual, const float* qw, double qtot, int32_t d, float q0, float ps) {
  const int n = k.n;
  r_.resize(n);
  auto slice = [&](int b, int e) {
    residual_f64(k.e + b, e - b, k.mass, k.thr, residual ? (qw ? qw + b : nullptr) : nullptr, qtot, r_.data() + b, ps);
    auto q = [&](int32_t i) { return !residual ? 0.f : qw ? (float)((double)qw[i] / qtot) : i == d ? q0 : 0.f; };
    for (const auto& x : k.extra)
      if (x.second >= b && x.second < e)
        r_[x.second] = std::max(0.f, (float)((double)x.first / k.mass) * ps - q(x.second));
    if (residual && !qw && d >= b && d < e) r_[d] = std::max(0.f, k.p(d) * ps - q0);
    return sum_f64(r_.data() + b, e - b);
  };
  if (!pool_) return slice(0, n);
  slots_.resize(pool_->nthreads());
  pool_->run([&](WorkerCtx& w) {
    int b, e;
    range(w.tid, w.nthreads, n, b, e);
    slots_[w.tid].sum = e > b ? slice(b, e) : 0.0;
  });
  double tot = 0;
  for (const Slot& s : slots_) tot += s.sum;
  return tot;
}

// (p_draw without its pool pass: fill_r left the slices' sums in the slots)
int32_t Sampler::draw(const Kept& k, double u) {
  fill_r(k, false, nullptr, 0, -1, 0.f);
  return pool_ ? p_draw_slots(r_.data(), k.n, u) : p_draw(r_.data(), k.n, u);
}

double Sampler::residual_fill(const Kept& k, const float* qw, double qtot, int32_t d, float q0, float ps) {
  return fill_r(k, true, qw, qtot, d, q0, ps);
}

int32_t Sampler::draw_filled(const Kept& k, double r) {
  return pool_ ? p_draw_slots(r_.data(), k.n, r) : p_draw(r_.data(), k.n, r);
}

int32_t Sampler::draw_residual(const Kept& k, const float* qw, double qtot, int32_t d, float q0, double u) {
  const double r = u * fill_r(k, true, qw, qtot, d, q0);
  return pool_ ? p_draw_slots(r_.data(), k.n, r) : p_draw(r_.data(), k.n, r);
}

int32_t Sampler::sample(float* logits, int vocab, const std::vector<int32_t>& history, int32_t top) {
  ZoneScopedN("sample");
  if (p_.temperature <= 0.f) {
    apply_penalties(logits, vocab, history);
    return p_argmax(logits, vocab);
  }
  std::uniform_real_distribution<double> u(0.0, 1.0);
  kept(logits, vocab, history, kept_, top);
  return draw(kept_, u(rng_));
}

}  // namespace xeno
