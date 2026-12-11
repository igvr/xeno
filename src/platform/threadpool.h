// Pinned, NUMA-grouped worker pool with hierarchical (node, then global) barriers.
//
// One worker per physical core, grouped by node. The thread that calls run() is worker 0 (node 0), so a dispatch
// costs one cache-line write. The constructor pins the constructing thread to worker 0's CPU; call the pool from that
// thread (a server: its one engine thread). A caller on another thread runs wherever it may and gets its own copies
// of every thread_local scratch buffer, so state a later job reads back belongs to WorkerCtx or a tid-indexed array,
// never to thread_local storage: results must not depend on which thread calls.
#pragma once
#include <immintrin.h>

#include <atomic>
#include <cstdio>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

#include "platform/numa.h"

namespace xeno {

class ThreadPool;

// One epoch per cache line: the nodes' phases of barrier_all, the job join, and every worker's barrier arrival.
struct alignas(64) EpochFlag {
  std::atomic<uint32_t> epoch{0};
  char pad[60];
};

// A worker's identity, barrier state and barrier prefetch. Own cache line(s): pf_ptr / pf_left are written in every
// barrier spin.
struct alignas(64) WorkerCtx {
  int tid;       // global worker index 0..nthreads-1
  int nthreads;  // total workers
  int node;      // node index 0..nnodes-1
  int nnodes;
  int ltid;      // index within the node
  int lthreads;  // workers of this node
  ThreadPool* pool;
  // barrier state (private to the worker)
  uint32_t glob_epoch = 0;
  uint32_t node_epoch = 0;           // node phases passed (barrier_node and barrier_all): the arrival value
  EpochFlag* node_arrive = nullptr;  // this node's arrival flags, one line per worker (index ltid); ltid 0 polls them
  uint64_t n_bar_all = 0, n_bar_node = 0;      // barriers passed (ThreadPool::barrier_counts)

  void barrier_node();
  void barrier_all();
  // barrier_node that runs f(arg) on the node's first worker once every worker of the node has arrived, before any
  // of them leaves: a node-local update of shared state for the cost of one node barrier
  void barrier_node_then(void (*f)(void*), void* arg);
  template <class F>
  void barrier_node_then(F&& f) {
    using FF = std::remove_reference_t<F>;
    barrier_node_then([](void* a) { (*(FF*)a)(); }, (void*)&f);
  }
  // barrier_all whose node phase runs f(arg) on the node's first worker once every worker of the node has arrived and
  // the node's arrival is published: node-local work on what the node's workers wrote, overlapping the wait for the
  // slowest node. Nothing in f may wait for another node.
  void barrier_all_then(void (*f)(void*), void* arg);
  template <class F>
  void barrier_all_then(F&& f) {
    using FF = std::remove_reference_t<F>;
    barrier_all_then([](void* a) { (*(FF*)a)(); }, (void*)&f);
  }
  // ---- Barrier prefetch: the weight bytes this worker streams next, set by the model before the barriers that
  // precede a GEMV phase. Barrier spins prefetch them into L2 (up to pf_max bytes), so the memory pipe stays busy
  // while the worker waits and the next GEMV starts from L2. Advisory only: results do not change. A hint set lives
  // until the phase it was set for starts (prefetch_clear) and may span several barriers.
  const char* pf_ptr = nullptr;
  size_t pf_left = 0, pf_max = 0;
  // A phase that streams several matrices back to back queues one range per matrix; the spin moves to the next range
  // when the current one is done. pf_max bounds the whole queue.
  static constexpr int kPfQueue = 6;
  struct PfRange {
    const char* p;
    size_t n;
  };
  PfRange pf_q[kPfQueue];
  int pf_qn = 0, pf_qi = 0;
  size_t pf_budget = 0;
  void prefetch_hint(const void* p, size_t bytes) {  // a new hint set: replaces whatever was queued
    pf_left = 0;
    pf_qn = pf_qi = 0;
    pf_budget = pf_max;
    prefetch_hint_add(p, bytes);
  }
  void prefetch_hint_add(const void* p, size_t bytes) {  // another range behind the current ones (same budget)
    bytes = std::min(bytes, pf_budget);
    if (!bytes) return;
    if (!pf_left) {
      pf_ptr = (const char*)p;
      pf_left = bytes;
    } else if (pf_qn < kPfQueue) {
      pf_q[pf_qn++] = {(const char*)p, bytes};
    } else {
      return;
    }
    pf_budget -= bytes;
  }
  void prefetch_clear() {  // the hinted phase has begun: nothing left to pull ahead of it
    pf_left = 0;
    pf_qn = pf_qi = 0;
  }
  // One step of the spin: 16 lines into L2 (T1; NTA would skip L2 but fills only the 48 KB L1).
  inline void pf_step() {
    if (!pf_left) return;
    const size_t n = std::min<size_t>(pf_left, 16 * 64);
    for (size_t o = 0; o < n; o += 64) _mm_prefetch(pf_ptr + o, _MM_HINT_T1);
    pf_ptr += n;
    pf_left -= n;
    if (!pf_left && pf_qi < pf_qn) {  // next queued range
      pf_ptr = pf_q[pf_qi].p;
      pf_left = pf_q[pf_qi].n;
      ++pf_qi;
    }
  }
  // Static partition of [0, n): [b, e) of this worker / of this worker within its node.
  template <class T>
  void split(T n, T& b, T& e) const {
    split_range(n, tid, nthreads, b, e);
  }
  template <class T>
  void split_node(T n, T& b, T& e) const {
    split_range(n, ltid, lthreads, b, e);
  }
  template <class T>
  static void split_range(T n, int i, int k, T& b, T& e) {
    T q = n / k, r = n % k;
    b = q * i + std::min<T>(i, r);
    e = b + q + (i < r ? 1 : 0);
  }
};

// Dynamic distribution of [0, n) in chunks for uneven work: every node starts on its own contiguous share (so data
// split the same way stays NUMA-local), its threads take chunks from it, and a node that runs dry steals chunks from
// the other nodes' shares. reset() before pool.run; next() from the workers.
class NodeTasks {
 public:
  void reset(int nnodes, int64_t n, int64_t chunk) {
    if ((int)parts_.size() != nnodes) parts_ = std::vector<Part>(nnodes);
    chunk_ = std::max<int64_t>(chunk, 1);
    for (int k = 0; k < nnodes; ++k) {
      int64_t b, e;
      WorkerCtx::split_range(n, k, nnodes, b, e);
      parts_[k].next.store(b, std::memory_order_relaxed);
      parts_[k].end = e;
    }
  }
  bool next(const WorkerCtx& w, int64_t& b, int64_t& e) {
    const int nn = (int)parts_.size();
    for (int i = 0; i < nn; ++i) {
      Part& p = parts_[(w.node + i) % nn];
      if (p.next.load(std::memory_order_relaxed) >= p.end) continue;
      b = p.next.fetch_add(chunk_, std::memory_order_relaxed);
      if (b < p.end) {
        e = std::min(b + chunk_, p.end);
        return true;
      }
    }
    return false;
  }

 private:
  struct alignas(64) Part {
    std::atomic<int64_t> next{0};
    int64_t end = 0;
    Part() = default;
    Part(const Part&) {}
  };
  std::vector<Part> parts_;
  int64_t chunk_ = 1;
};

using JobFn = void (*)(WorkerCtx&, void*);

class ThreadPool {
 public:
  explicit ThreadPool(const Topology& topo);
  ~ThreadPool();
  ThreadPool(const ThreadPool&) = delete;

  // Runs fn on every worker (the caller as tid 0); returns when all workers have finished.
  void run(JobFn fn, void* arg);
  template <class F>
  void run(F&& f) {
    using FF = std::remove_reference_t<F>;
    run([](WorkerCtx& c, void* a) { (*(FF*)a)(c); }, (void*)&f);
  }

  int nthreads() const { return (int)ctx_.size(); }
  // Global / node barriers worker 0 has passed so far (per-step counts: the difference of two calls).
  void barrier_counts(uint64_t& all, uint64_t& node) const {
    all = ctx_[0].n_bar_all;
    node = ctx_[0].n_bar_node;
  }
  // Jobs dispatched so far (a dispatch + join costs about one global barrier).
  uint64_t run_count() const { return n_runs_; }
  int nnodes() const { return (int)node_threads_.size(); }
  int node_threads(int node) const { return node_threads_[node]; }
  int node_first_tid(int node) const { return node_first_[node]; }
  const Topology& topo() const { return topo_; }
  // CPU for an auxiliary thread near `node` that must not take a worker's core (GPU driver threads): the SMT sibling
  // of the node's last worker; nth > 0: the sibling nth workers further back (the last one when there are fewer).
  // -1: no free CPU known (unpin instead). Threads created after the pool otherwise inherit worker 0's CPU.
  int aux_cpu(int node, int nth = 0) const;

  // ---- barrier internals (public for WorkerCtx)
  struct alignas(64) NodeBar {
    std::atomic<int> count{0};
    char pad0[60];
    std::atomic<int> sense{0};
    char pad1[60];
  };
  std::vector<NodeBar> node_bar_;
  // Global phase of barrier_all: each node's first worker, once its node has arrived, publishes the barrier's epoch in
  // the node's flag (own line) and waits until every node's flag has reached it: independent loads that overlap,
  // instead of serialised read-modify-writes of one counter line (half of them across UPI).
  using NodeFlag = EpochFlag;
  std::vector<NodeFlag> node_flag_;
  // Node phase: every worker but the node's first writes its own epoch line, the first polls them (independent loads
  // that overlap) and releases the node through NodeBar::sense. A shared counter would serialise the arrivals of a
  // node whose workers arrive together. Only the job join uses NodeBar::count (once per job).
  std::vector<EpochFlag> arrive_;
  // Job join: a finished worker arrives at its node's NodeBar::count; the node's last arriver publishes the job's
  // generation in the node's done flag and the dispatcher (worker 0) waits for every node's flag, instead of every
  // worker's read-modify-write on one global counter.
  std::vector<NodeFlag> node_done_;

 private:
  void worker_main(int tid);
  void job_done(WorkerCtx& c, uint64_t gen);  // this worker's share of the job is finished

  const Topology& topo_;
  std::vector<WorkerCtx> ctx_;
  std::vector<int> node_threads_, node_first_;
  std::vector<std::thread> threads_;
  alignas(64) std::atomic<uint64_t> gen_{0};
  alignas(64) JobFn job_ = nullptr;
  void* job_arg_ = nullptr;
  uint64_t n_runs_ = 0;
  std::atomic<bool> stop_{false};
  alignas(64) std::atomic<int> sleepers_{0};
};

// memcpy with every pool worker copying a slice (large state transfers, e.g. parking / resuming conversations).
inline void pool_memcpy(ThreadPool& pool, void* dst, const void* src, size_t n) {
  if (n < (size_t(8) << 20)) {
    if (n) memcpy(dst, src, n);
    return;
  }
  pool.run([&](WorkerCtx& w) {
    size_t b, e;
    w.split(n, b, e);
    memcpy((char*)dst + b, (const char*)src + b, e - b);
  });
}

}  // namespace xeno
