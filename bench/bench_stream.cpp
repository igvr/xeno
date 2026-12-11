// Streaming GEMV bandwidth per core: every thread runs gemv() over its own node-local copies of a 256 x 4096 matrix.
//   bench_stream [fmt=f4] [MB per thread=256] [threads=all]   (threads: the first n workers, node 0 first)
// Environment:
//   XENO_BENCH_DDR=1   each thread's buffer in its socket's DDR tier (flat mode): the cost of DDR-resident experts.
//   XENO_BENCH_SECS=s  each timed pass loops over the thread's matrices until it lasts >= s seconds (pass count
//                      calibrated by one untimed pass), inside one pool.run: the timed phase dominates the buffer
//                      fill, so whole-run PMU counts / turbostat samples describe the streaming GEMV, and with
//                      L2-resident buffers (MB per thread = 1) the dispatch + join cost is amortised over the passes.
//   XENO_BENCH_ONLY=1  only the requested thread count (no 1 and threads/2 rows).
#include "platform/threadpool.h"
#include "platform/wait.h"
#include "kernels/cpu/gemv.h"
#include "bench_data.h"
#include <vector>
#include <cstdio>
#include <cmath>
using namespace xeno;

int main(int argc, char** argv) {
  WFmt fmt = argc > 1 ? wfmt_from_name(argv[1]) : WFmt::F4;
  size_t mb = argc > 2 ? atoi(argv[2]) : 256;
  const Topology& topo = topology();
  ThreadPool pool(topo);
  int nt_max = pool.nthreads();
  int nt_req = argc > 3 ? atoi(argv[3]) : nt_max;
  const int64_t N = 256, K = 4096;  // one "expert slice"
  size_t mat_bytes = packed_bytes(fmt, N, K);
  int nmat = (int)std::max<size_t>(1, (mb << 20) / mat_bytes);
  // per-thread node-local buffers filled with valid random data
  std::vector<NodeAlloc> bufs(nt_max);
  std::vector<uint8_t> proto(mat_bytes);
  fill_random_weights(fmt, proto.data(), mat_bytes, N, K);  // random codes, sane scales (bench_data.h)
  pool.run([&](WorkerCtx& c) {
    if (c.tid >= nt_req) return;
    static const bool ddr = getenv("XENO_BENCH_DDR") && atoi(getenv("XENO_BENCH_DDR")) != 0;
    bufs[c.tid] = ddr ? ddr_alloc(c.node, mat_bytes * nmat) : node_alloc(c.node, mat_bytes * nmat, false);
    for (int i = 0; i < nmat; ++i) memcpy((uint8_t*)bufs[c.tid].ptr + i * mat_bytes, proto.data(), mat_bytes);
  });
  std::vector<float> x(K, 0.1f);
  std::vector<std::vector<uint8_t>> scratch(nt_max, std::vector<uint8_t>(act_scratch_bytes(1, K) + 64));
  std::vector<std::vector<float>> ys(nt_max, std::vector<float>(N));
  const double bench_secs = getenv("XENO_BENCH_SECS") ? std::max(0.0, atof(getenv("XENO_BENCH_SECS"))) : 0.0;
  const bool bench_only = getenv("XENO_BENCH_ONLY") && atoi(getenv("XENO_BENCH_ONLY")) != 0;
  auto run = [&](int nthreads) {
    double best = 1e30;
    int passes = 1;  // over the thread's nmat matrices, inside one job (under XENO_BENCH_SECS only)
    for (int rep = bench_secs > 0 ? -1 : 0; rep < 3; ++rep) {  // rep -1: untimed calibration pass
      const int np = rep < 0 ? 1 : passes;
      double t0 = now_sec();
      pool.run([&](WorkerCtx& c) {
        if (c.tid >= nthreads) return;
        Act a;
        act_bind(a, (void*)(((uintptr_t)scratch[c.tid].data() + 63) & ~uintptr_t(63)), 1, K);
        act_prepare(a, x.data(), K, fmt);
        for (int p = 0; p < np; ++p)
          for (int i = 0; i < nmat; ++i) {
            PackedMat m;
            m.fmt = fmt; m.N = N; m.K = K; m.Np = N; m.Kp = K;
            m.data = (const uint8_t*)bufs[c.tid].ptr + (size_t)i * mat_bytes;
            m.bytes = mat_bytes;
            gemv(m, a, ys[c.tid].data(), N, 0, m.npanels());
          }
      });
      const double el = now_sec() - t0;
      if (rep < 0) {
        passes = std::max(1, (int)std::ceil(bench_secs / std::max(el, 1e-9)));
        continue;
      }
      best = std::min(best, el);
    }
    double gbs = (double)mat_bytes * nmat * passes * nthreads / best / 1e9;
    printf("  threads=%-3d %8.2f GB/s total  %6.2f GB/s/thread", nthreads, gbs, gbs / nthreads);
    if (passes > 1) printf("  (%d passes, %.2f s timed)", passes, best);
    printf("\n");
  };
  printf("%s, %zu MB per thread, %d threads max, waits=%s\n", wfmt_name(fmt), (size_t)nmat * mat_bytes >> 20, nt_max,
         wait_backend_name());
  std::vector<int> nts = {1, std::max(1, nt_req / 2), nt_req};
  if (bench_only) nts = {nt_req};
  for (int nt : nts) run(nt);
  for (auto& b : bufs) node_free(b);
  return 0;
}
