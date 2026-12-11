// Work claiming inside a NUMA node: the cursors behind colpar's panel stealing and the prefill attention's token
// claims. Assignment only: whatever is computed per item must not depend on who computes it.
#pragma once
#include "model/dsv4_parts.h"

namespace xeno {

// One counter per cache line: each worker's cursor is written by its owner and by thieves only.
struct alignas(64) PadU64 {
  std::atomic<uint64_t> v{0};
  char pad[56];
};
struct alignas(64) PadI32 {
  std::atomic<int> v{0};
};

// Every worker's monotone claim cursor and its running base, indexed by worker id (never thread_local: worker 0 is
// whichever thread calls ThreadPool::run).
// claim() over items [0, n): every node thread first takes its own static share, then claims from the other threads'
// shares — `most`: from the share with the most left, else in ring order from its neighbour. take(from, e) returns the
// end of the claim that starts at `from` in a share ending at e; run(b, e) does the items. Cursors are never reset:
// every thread of a node makes the same sequence of calls with the same n, so its running base stays equal across the
// node, and a cursor below the current call's range is stale (its owner has not started; a thief starts the range for
// it). One CAS per claim, on the owner's line.
struct NodeClaims {
  std::unique_ptr<PadU64[]> cur, base;

  template <class Take, class Run>
  void claim(WorkerCtx& w, int n, bool most, Take&& take, Run&& run) {
    const int L = w.lthreads;
    std::atomic<uint64_t>& base_v = base[w.tid].v;
    const uint64_t base0 = base_v.load(std::memory_order_relaxed);
    PadU64* node_cur = cur.get() + (w.tid - w.ltid);  // the node's cursors, by ltid
    // claims of thread t's share until it is exhausted (once: one claim, false if nothing was left)
    auto drain = [&](int t, bool once) {
      int b, e;
      WorkerCtx::split_range(n, t, L, b, e);
      const uint64_t lo = base0 + (uint64_t)b, hi = base0 + (uint64_t)e;
      std::atomic<uint64_t>& c = node_cur[t].v;
      for (uint64_t v = c.load(std::memory_order_acquire);;) {
        const uint64_t from = std::max(v, lo);  // v < lo: stale from an earlier call
        if (from >= hi) return false;
        const uint64_t to = base0 + (uint64_t)take((int)(from - base0), e);
        if (!c.compare_exchange_weak(v, to, std::memory_order_acq_rel, std::memory_order_acquire)) continue;
        run((int)(from - base0), (int)(to - base0));
        if (once) return true;
        v = to;
      }
    };
    drain(w.ltid, false);
    if (most) {
      for (;;) {
        int best = -1;
        uint64_t left = 0;
        for (int t = 0; t < L; ++t) {
          if (t == w.ltid) continue;
          int b, e;
          WorkerCtx::split_range(n, t, L, b, e);
          const uint64_t from = std::max(node_cur[t].v.load(std::memory_order_acquire), base0 + (uint64_t)b),
                         hi = base0 + (uint64_t)e;
          if (from < hi && hi - from > left) left = hi - from, best = t;
        }
        if (best < 0) break;
        drain(best, true);
      }
    } else {
      for (int i = 1; i < L; ++i) drain((w.ltid + i) % L, false);
    }
    base_v.store(base0 + (uint64_t)n, std::memory_order_relaxed);
  }
};

// One of several narrow slices of a prefill chunk that read the same activations (colpar_set)
struct ColJob {
  const ColLinear* lin;  // null: skipped
  float* y;
  int64_t ldy;
};

}  // namespace xeno
