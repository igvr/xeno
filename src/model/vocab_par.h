// Vocabulary-wide reductions split over the pool's threads by the row ranges their head GEMV slices produced:
// argmax, softmax and a categorical draw over logits that sit in each thread's cache: for the drafters, whose
// per-draft argmax / softmax over 130-250 K logits would otherwise run on one thread while the pool idles (several
// drafts per speculative step). Every thread calls the phases in the same order; the caller places a barrier_all
// between phases (marked below). Row ranges may be empty and need not be in thread order.
#pragma once
#include "platform/threadpool.h"
#include "kernels/cpu/vocab.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace xeno {

class VocabPar {
 public:
  struct alignas(64) Slot {
    float mx = -std::numeric_limits<float>::infinity();
    int32_t idx = -1;
    int64_t r0 = 0, r1 = 0;
    double sum = 0;
  };
  void init(int nthreads) { slots_.assign(nthreads, Slot{}); }
  // phase 1: first-argmax of this thread's rows [r0, r1) of lg → its slot.      [barrier_all]
  void local_max(const WorkerCtx& w, const float* lg, int64_t r0, int64_t r1) {
    Slot& s = slots_[w.tid];
    s.r0 = r0;
    s.r1 = r1;
    s.sum = 0;
    if (r1 > r0) {
      const int i = argmax_f32(lg + r0, (int)(r1 - r0));
      s.idx = (int32_t)(r0 + i);
      s.mx = lg[r0 + i];
    } else {
      s.idx = -1;
      s.mx = -std::numeric_limits<float>::infinity();
    }
  }
  // phase 1 with the local softmax mass: also Σ exp(lg - local max) of this thread's rows → slot.sum, so total_at()
  // gives the global Σ exp(lg - mx) after the same barrier (online log-sum-exp; no second pass, no second barrier).
  void local_max_sum(const WorkerCtx& w, const float* lg, int64_t r0, int64_t r1) {
    local_max(w, lg, r0, r1);
    Slot& s = slots_[w.tid];
    if (r1 > r0) s.sum = exp_shift_sum(lg + r0, (int)(r1 - r0), s.mx, 1.f);
  }
  // after the barrier (local_max_sum): Σ exp(lg - mx) over every row, mx the global maximum (global_argmax): each
  // slot's local mass rescaled by exp(local max - mx), summed in row order — the same double on every thread
  double total_at(float mx) const {
    const std::vector<int>& ord = row_order();
    double t = 0;
    for (int i : ord) {
      const Slot& s = slots_[i];
      if (s.r1 > s.r0) t += s.sum * std::exp((double)s.mx - (double)mx);
    }
    return t;
  }
  // after the barrier: the global first-argmax (ties → lowest index) and the maximal value; any thread
  int32_t global_argmax(float* mx = nullptr) const {
    float best = -std::numeric_limits<float>::infinity();
    int32_t bi = 0x7fffffff;
    for (const Slot& s : slots_) {
      if (s.idx < 0) continue;
      if (s.mx > best || (s.mx == best && s.idx < bi)) {
        best = s.mx;
        bi = s.idx;
      }
    }
    if (mx) *mx = best;
    return bi == 0x7fffffff ? 0 : bi;
  }
  // phase 2: e = exp((lg - mx) · inv_t) over this thread's rows into out's (lg untouched), local sum → slot.
  //                                                                                                [barrier_all]
  void local_exp_to(const WorkerCtx& w, const float* lg, float* out, float mx, float inv_t) {
    Slot& s = slots_[w.tid];
    s.sum = s.r1 > s.r0 ? exp_shift_to(lg + s.r0, (int)(s.r1 - s.r0), mx, inv_t, out + s.r0) : 0.0;
  }
  // after the barrier: Σ of all slots in row order (the same double on every thread)
  double total() const {
    const std::vector<int>& ord = row_order();
    double t = 0;
    for (int i : ord) t += slots_[i].sum;
    return t;
  }
  // categorical draw: the first index whose cumulative e (rows in order, non-zero entries, double) reaches x;
  // falls back to the last row when rounding leaves x unreached
  int32_t draw(const float* e, double x) const {
    const std::vector<int>& ord = row_order();
    double acc = 0;
    int32_t fallback = 0;
    for (int i : ord) {
      const Slot& s = slots_[i];
      if (s.r1 <= s.r0) continue;
      fallback = (int32_t)(s.r1 - 1);
      // skip whole slots below x by their sums, scan the one that crosses entry by entry
      if (acc + s.sum < x && i != ord.back()) {
        acc += s.sum;
        continue;
      }
      int last;
      const int j = scan_first_ge(e + s.r0, (int)(s.r1 - s.r0), x, acc, last);
      if (j >= 0) return (int32_t)(s.r0 + j);
    }
    return fallback;
  }
  const Slot& slot(int tid) const { return slots_[tid]; }

 private:
  // slot indices in row order (threads call this concurrently: thread-local scratch). The order is a function of the
  // slots' first rows alone, which a caller's static row split repeats on every call: sorted again only when they
  // differ from the ones the thread's order was made from.
  const std::vector<int>& row_order() const {
    thread_local std::vector<int> ord;
    thread_local std::vector<int64_t> key;
    const int n = (int)slots_.size();
    bool same = (int)key.size() == n;
    for (int i = 0; i < n && same; ++i) same = key[i] == slots_[i].r0;
    if (same) return ord;
    ord.resize(n);
    key.resize(n);
    for (int i = 0; i < n; ++i) ord[i] = i, key[i] = slots_[i].r0;
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return slots_[a].r0 < slots_[b].r0; });
    return ord;
  }
  std::vector<Slot> slots_;
};

}  // namespace xeno
