// Smoke test: topology, barriers (correctness and latency), dispatch latency and the wait primitive (platform/wait.h:
// backend, hop latency, timed beat).
//   build/tests/test_pool [--threads N --nodes LIST]      ends with "POOL OK"
#include <fmt/format.h>
#include <x86intrin.h>

#include <algorithm>
#include <atomic>
#include <vector>

#include "platform/threadpool.h"
#include "platform/wait.h"
#include "test_flags.h"

using namespace xeno;

static int bench_pool(ThreadPool& pool) {
  // correctness: each round every worker adds its tid; check after node + global barriers
  std::vector<int64_t> acc(pool.nthreads(), 0);
  std::atomic<int64_t> errs{0};
  const int rounds = 2000;
  double t0 = now_sec();
  pool.run([&](WorkerCtx& c) {
    for (int r = 0; r < rounds; ++r) {
      acc[c.tid] = r * 1000 + c.tid;
      c.barrier_all();
      // verify a neighbour wrote this round
      int nb = (c.tid + 1) % c.nthreads;
      if (acc[nb] != r * 1000 + nb) errs++;
      c.barrier_all();
    }
  });
  double t1 = now_sec();
  fmt::print("barrier_all: {:.2f} us/barrier ({} threads), errors={}\n", (t1 - t0) / (2.0 * rounds) * 1e6,
             pool.nthreads(), errs.load());
  t0 = now_sec();
  pool.run([&](WorkerCtx& c) {
    for (int r = 0; r < rounds; ++r) c.barrier_node();
  });
  t1 = now_sec();
  fmt::print("barrier_node: {:.2f} us/barrier\n", (t1 - t0) / rounds * 1e6);
  int n = 20000;
  t0 = now_sec();
  for (int i = 0; i < n; ++i) pool.run([](WorkerCtx&, void*) {}, nullptr);
  t1 = now_sec();
  fmt::print("dispatch: {:.2f} us/job\n", (t1 - t0) / n * 1e6);
  return errs.load() ? 1 : 0;
}

// Two workers hand a counter back and forth through wait_until: the latency of one hop (store → wake).
static void bench_hops(ThreadPool& pool) {
  alignas(64) static std::atomic<int> v{0};
  v.store(0);
  const int hops = 20000;
  double t0 = now_sec();
  pool.run([&](WorkerCtx& c) {
    if (c.tid > 1 || c.nthreads < 2) return;
    for (int k = 0; k < hops; ++k) {
      const int mine = 2 * k + c.tid;
      wait_until(v, [&] { return v.load(std::memory_order_acquire) == mine; });
      v.store(mine + 1, std::memory_order_release);
    }
  });
  double t1 = now_sec();
  fmt::print("hop (worker 0 <-> 1, {}): {:.2f} us\n", wait_backend_name(), (t1 - t0) / (2.0 * hops) * 1e6);
  // the timed beat: requested vs measured (median of 21: an interrupt ends a monitored wait early, callers loop)
  for (double us : {1.0, 10.0, 50.0}) {
    const uint64_t want = wait_us_to_tsc(us);
    std::vector<double> m;
    for (int i = 0; i < 21; ++i) {
      const uint64_t t = __rdtsc();
      wait_cycles(want);
      m.push_back((double)(__rdtsc() - t) / (double)wait_config().tsc_per_us);
    }
    std::sort(m.begin(), m.end());
    fmt::print("wait_cycles({:.0f} us): {:.2f} us (min {:.2f})\n", us, m[m.size() / 2], m[0]);
  }
}

int main(int argc, char** argv) {
  take_test_flags(argc, argv);  // --threads / --nodes
  const Topology& t = topology();
  fmt::print("{}", t.describe());
  ThreadPool pool(t);
  int rc = bench_pool(pool);
  bench_hops(pool);
  fmt::print("{}\n", rc ? "POOL FAILED" : "POOL OK");
  return rc;
}
