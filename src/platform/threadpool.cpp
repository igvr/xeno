#include "platform/threadpool.h"

#include <fmt/format.h>
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <climits>

#include "core/check.h"
#include "core/log.h"
#include "core/trace.h"
#include "platform/power.h"
#include "platform/wait.h"

namespace xeno {

// A barrier wait: keep issuing the barrier prefetch while there is any (useful work for the memory pipe), then a
// monitored wait on the flag's line (hands the core to the SMT sibling until the flag is written). The wait zone
// opens at the first failed check, so a barrier that finds its flag set records nothing.
template <class A, class Pred>
static inline void barrier_wait(WorkerCtx& w, const A& a, Pred ok, trace::LazyZone& zone) {
  amx_release();
  auto ready = [&] {
    if (ok()) return true;
    zone.open();
    return false;
  };
  while (w.pf_left) {
    if (ready()) return;
    w.pf_step();
    cpu_relax();
  }
  wait_until(a, ready);
}

// Idle wait of a worker between jobs: monitored waits until the word changes or `budget` cycles pass. Returns true
// when it changed. Pause backend: budget 0, the caller spins.
template <class A, class T>
static inline bool idle_wait(const A& a, T seen, uint64_t budget) {
  const uint64_t t0 = __rdtsc(), cap = wait_config().cap_tsc;
  while (__rdtsc() - t0 < budget) {
    wait_monitor(&a);
    if (a.load(std::memory_order_acquire) != seen) return true;
    wait_park(cap);
    if (a.load(std::memory_order_acquire) != seen) return true;
  }
  return false;
}

constexpr size_t kBarrierPrefetchBytes = 256 << 10;  // weight bytes a worker prefetches into L2 at a barrier
constexpr int kIdleSpins = 200000;                   // pause backend: spins between jobs before the futex sleep
constexpr double kIdleUs = 5000;  // monitored backends: idle waiting between jobs before the futex sleep, us

// A futex is a 32-bit word: wait on the generation's low half (every increment changes it).
static void futex_wait(std::atomic<uint64_t>* addr, uint64_t expected) {
  syscall(SYS_futex, (int*)addr, FUTEX_WAIT_PRIVATE, (int)(uint32_t)expected, nullptr, nullptr, 0);
}
static void futex_wake_all(std::atomic<uint64_t>* addr) {
  syscall(SYS_futex, (int*)addr, FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
}

// Flag barrier, node phase. ltid 0: wait until every other worker of the node has written this epoch to its own
// line (epochs only grow: a worker may already be at a later barrier). Others: write the flag, wait for the release.
static inline void node_gather(WorkerCtx& w, uint32_t e, trace::LazyZone& zone) {
  for (int i = 1; i < w.lthreads; ++i) {
    std::atomic<uint32_t>& f = w.node_arrive[i].epoch;
    barrier_wait(w, f, [&] { return (int32_t)(f.load(std::memory_order_acquire) - e) >= 0; }, zone);
  }
}
static inline void node_release_wait(WorkerCtx& w, std::atomic<int>& sense, uint32_t e, trace::LazyZone& zone) {
  w.node_arrive[w.ltid].epoch.store(e, std::memory_order_release);
  barrier_wait(w, sense, [&] { return (int32_t)((uint32_t)sense.load(std::memory_order_acquire) - e) >= 0; }, zone);
}

void WorkerCtx::barrier_node() {
  auto& nb = pool->node_bar_[node];
  ++n_bar_node;
  const uint32_t e = ++node_epoch;
  XENO_LAZY_ZONE(zone, "wait: node barrier");
  if (ltid == 0) {
    node_gather(*this, e, zone);
    nb.sense.store((int)e, std::memory_order_release);
  } else {
    node_release_wait(*this, nb.sense, e, zone);
  }
}

void WorkerCtx::barrier_node_then(void (*f)(void*), void* arg) {
  auto& nb = pool->node_bar_[node];
  ++n_bar_node;
  const uint32_t e = ++node_epoch;
  if (ltid == 0) {
    {
      XENO_LAZY_ZONE(zone, "wait: node barrier");
      node_gather(*this, e, zone);
    }
    f(arg);
    nb.sense.store((int)e, std::memory_order_release);
  } else {
    XENO_LAZY_ZONE(zone, "wait: node barrier");
    node_release_wait(*this, nb.sense, e, zone);
  }
}

void WorkerCtx::barrier_all() { barrier_all_then(nullptr, nullptr); }

void WorkerCtx::barrier_all_then(void (*f)(void*), void* arg) {
  auto& nb = pool->node_bar_[node];
  ++n_bar_all;
  const uint32_t e = ++glob_epoch;  // every worker counts the global barriers (equal on all of them)
  auto* fl = pool->node_flag_.data();
  const uint32_t ne = ++node_epoch;
  if (ltid == 0) {
    {
      XENO_LAZY_ZONE(zone, "wait: barrier");
      node_gather(*this, ne, zone);
    }
    // The node has arrived: publish it, then wait for every node (epochs only grow: a node may already be at the
    // next barrier).
    fl[node].epoch.store(e, std::memory_order_release);
    if (f) f(arg);
    {
      XENO_LAZY_ZONE(zone, "wait: barrier");
      for (int n = 0; n < nnodes; ++n)
        barrier_wait(
            *this, fl[n].epoch, [&] { return (int32_t)(fl[n].epoch.load(std::memory_order_acquire) - e) >= 0; }, zone);
    }
    nb.sense.store((int)ne, std::memory_order_release);
  } else {
    XENO_LAZY_ZONE(zone, "wait: barrier");
    node_release_wait(*this, nb.sense, ne, zone);
  }
}

ThreadPool::ThreadPool(const Topology& topo) : topo_(topo) {
  PowerProfile::global();  // the profile exists (and is busy) before the pool's first dispatch
  const WaitConfig& wc = wait_config();
  if (wc.backend == WaitBackend::Tpause)
    spdlog::info("waits: {} (spin {}, slices of {:.0f} ns){}", wait_backend_name(), wc.spin,
                 1e3 * (double)wc.slice_tsc / (double)wc.tsc_per_us,
                 wc.umwait_probed_dead ? "; umwait does not sleep on this machine (startup probe)" : "");
  else
    spdlog::info("waits: {} (spin {}, {:.0f} us per wait)", wait_backend_name(), wc.spin,
                 (double)wc.cap_tsc / (double)wc.tsc_per_us);
  int nn = (int)topo.nodes.size();
  node_bar_ = std::vector<NodeBar>(nn);
  node_flag_ = std::vector<NodeFlag>(nn);
  node_done_ = std::vector<NodeFlag>(nn);
  node_threads_.resize(nn);
  node_first_.resize(nn);
  int tid = 0;
  for (int n = 0; n < nn; ++n) {
    node_first_[n] = tid;
    node_threads_[n] = (int)topo.nodes[n].cpus.size();
    for (int l = 0; l < node_threads_[n]; ++l) {
      WorkerCtx c{};
      c.tid = tid++;
      c.node = n;
      c.nnodes = nn;
      c.ltid = l;
      c.lthreads = node_threads_[n];
      c.pool = this;
      ctx_.push_back(c);
    }
  }
  arrive_ = std::vector<EpochFlag>(ctx_.size());
  for (auto& c : ctx_) c.node_arrive = arrive_.data() + node_first_[c.node];
  for (auto& c : ctx_) {
    c.nthreads = (int)ctx_.size();
    c.pf_max = kBarrierPrefetchBytes;
  }
  XENO_CHECK(!ctx_.empty(), "no worker CPUs");
  pin_thread_to_cpu(topo.nodes[0].cpus[0]);  // the caller is worker 0
  // Flat mode: what the caller maps without naming a node goes to its cores' DDR. The caller also loads the model,
  // sets the GPU up and starts the GPU / Engram threads (which inherit its policy); on node 0's HBM that would be
  // memory no other node carries, and the experts are striped evenly, so the tightest node sets what fits on all.
  // Without DDR nodes: HBM.
  if (topo.ddr_nodes.empty())
    prefer_node_memory(0);
  else
    prefer_ddr_memory(0);
  for (int t = 1; t < (int)ctx_.size(); ++t) threads_.emplace_back([this, t] { worker_main(t); });
#ifdef TRACY_ENABLE
  confine_threads({"Tracy"}, spare_cpus(topo));  // the profiler's threads, started before main
#endif
}

int ThreadPool::aux_cpu(int node, int nth) const {
  if (node < 0 || node >= (int)topo_.nodes.size()) node = 0;
  const NumaNode& nd = topo_.nodes[node];
  int first = -1;
  for (int i = (int)nd.sibling.size() - 1; i >= 0; --i)
    if (nd.sibling[i] >= 0) {
      if (first < 0) first = nd.sibling[i];
      if (nth-- == 0) return nd.sibling[i];
    }
  if (first >= 0) return first;
  return nd.smt.empty() ? -1 : nd.smt.back();
}

ThreadPool::~ThreadPool() {
  stop_.store(true);
  gen_.fetch_add(1, std::memory_order_release);
  futex_wake_all(&gen_);
  for (auto& t : threads_) t.join();
}

void ThreadPool::worker_main(int tid) {
  WorkerCtx& c = ctx_[tid];
  trace::name_thread(fmt::format("worker {}", tid).c_str(), c.node + 1);
  trace::zones_thread(c.ltid == 0);  // sparse tracing: a node's first worker records the job's phases
  pin_thread_to_cpu(topo_.nodes[c.node].cpus[c.ltid]);
  prefer_node_memory(c.node);
  uint64_t seen = 0;
  // Between jobs: kIdleSpins pauses (pause backend), or a few pauses then monitored waits for kIdleUs
  // (monitored backends: the core goes to the sibling), then futex sleep.
  const bool monitored = wait_config().backend != WaitBackend::Pause;
  const int spin_limit = monitored ? wait_config().spin : kIdleSpins;
  const uint64_t idle_tsc = monitored ? wait_us_to_tsc(kIdleUs) : 0;
  for (;;) {
    uint64_t g;
    int spins = 0;
    while ((g = gen_.load(std::memory_order_acquire)) == seen) {
      if (++spins < spin_limit) {
        cpu_relax();
        continue;
      }
      if (idle_tsc && idle_wait(gen_, seen, idle_tsc)) {
        spins = 0;
        continue;
      }
      sleepers_.fetch_add(1);
      if (gen_.load(std::memory_order_acquire) == seen) futex_wait(&gen_, seen);
      sleepers_.fetch_sub(1);
      spins = 0;
    }
    seen = g;
    if (stop_.load()) return;
    {
      ZoneScopedN("pool job");
      job_(c, job_arg_);
    }
    amx_release();
    job_done(c, g);
  }
}

// The join's node arrival at NodeBar::count (0 between jobs: the barriers inside a job do not touch it). The node's
// last arriver publishes the job's generation; the release sequence of the counter's read-modify-writes carries
// every worker's job writes to the dispatcher's acquire load of the flag.
void ThreadPool::job_done(WorkerCtx& c, uint64_t gen) {
  NodeBar& nb = node_bar_[c.node];
  if (nb.count.fetch_add(1, std::memory_order_acq_rel) == c.lthreads - 1) {
    nb.count.store(0, std::memory_order_relaxed);
    node_done_[c.node].epoch.store((uint32_t)gen, std::memory_order_release);
  }
}

void ThreadPool::run(JobFn fn, void* arg) {
  power_touch();  // idle machine: busy profile first; otherwise one load and one store
  job_ = fn;
  job_arg_ = arg;
  const uint64_t g = gen_.fetch_add(1, std::memory_order_release) + 1;
  if (sleepers_.load(std::memory_order_acquire) > 0) futex_wake_all(&gen_);
  {
    ZoneScopedN("pool job");
    fn(ctx_[0], arg);
  }
  amx_release();
  job_done(ctx_[0], g);
  // The join: every node's done flag at this job's generation (independent lines, in node order).
  XENO_LAZY_ZONE(zone, "wait: join");
  for (size_t n = 0; n < node_done_.size(); ++n) {
    std::atomic<uint32_t>& f = node_done_[n].epoch;
    wait_until(f, [&] {
      if (f.load(std::memory_order_acquire) == (uint32_t)g) return true;
      zone.open();
      return false;
    });
  }
  ++n_runs_;
}

}  // namespace xeno
