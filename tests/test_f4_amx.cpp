// F4 / F4I: the AMX-INT8 kernel (gemm_f4_amx) against the AVX-512 GEMV, bit for bit at every row count (whole
// matrix, accumulate, panel and chunk sub-ranges, wide-scale panels), plus core cycles per 64 weight bytes of each.
//   test_f4_amx [N K] [--fmt f4|f4i] [--rows 16,64] [--only FMT:ROWS:0|1]
// N K: the matrix (default 64 x 2048, L2-resident); pin to one core for stable cycle counts (taskset -c 60).
// --only runs one configuration (0: AVX-512, 1: AMX) in a loop for perf stat and checks nothing.
// Ends with "all ok". Needs AMX-INT8 and perf_event_open (user-space cycle counter).
#include <fmt/format.h>
#include <linux/perf_event.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "kernels/cpu/f4i.h"
#include "kernels/cpu/gemm_amx.h"
#include "kernels/cpu/gemv.h"

using namespace xeno;

namespace {

int g_perf_fd = -1;
uint64_t cycles() {
  uint64_t v = 0;
  return read(g_perf_fd, &v, 8) == 8 ? v : 0;
}

struct Args {
  int64_t N = 64, K = 2048;
  std::string fmt;  // "": both formats
  std::vector<int> rows = {1,  2,  3,  4,  5,  6,  7,   8,   9,   12,  15,  16,  17,
                           24, 31, 32, 33, 40, 64, 100, 128, 143, 144, 145, 200, 300};
  std::string only;  // FMT:ROWS:0|1
};

Args parse(int argc, char** argv) {
  Args a;
  std::vector<const char*> pos;
  for (int i = 1; i < argc; ++i) {
    const std::string s = argv[i];
    if ((s == "--fmt" || s == "--rows" || s == "--only") && i + 1 < argc) {
      const char* v = argv[++i];
      if (s == "--fmt") a.fmt = v;
      if (s == "--only") a.only = v;
      if (s == "--rows") {
        a.rows.clear();
        for (const char* q = v; *q;) {
          a.rows.push_back(atoi(q));
          while (*q && *q != ',') ++q;
          if (*q) ++q;
        }
      }
    } else {
      pos.push_back(argv[i]);
    }
  }
  if (pos.size() >= 2) a.N = atoll(pos[0]), a.K = atoll(pos[1]);
  return a;
}

}  // namespace

int main(int argc, char** argv) {
  const Args args = parse(argc, argv);
  const int64_t N = args.N, K = args.K;
  perf_event_attr pa{};
  pa.type = PERF_TYPE_HARDWARE, pa.size = sizeof(pa), pa.config = PERF_COUNT_HW_CPU_CYCLES;
  pa.exclude_kernel = 1, pa.exclude_hv = 1;
  g_perf_fd = (int)syscall(SYS_perf_event_open, &pa, 0, -1, -1, 0);
  if (g_perf_fd < 0) {
    perror("perf_event_open");
    return 1;
  }
  if (!amx_int8_available()) {
    fmt::print("no AMX-INT8\n");
    return 1;
  }
  std::mt19937 rng(5);
  std::vector<uint8_t> codes(N * K / 2), sc(N * K / 32);
  for (auto& c : codes) c = (uint8_t)rng();
  // per-panel scale spans: mostly <= 4 exponents (in-band), every 9th panel wide
  for (int64_t r = 0; r < N; ++r)
    for (int64_t b = 0; b < K / 32; ++b) sc[r * (K / 32) + b] = (uint8_t)(118 + rng() % ((r / 16) % 9 == 4 ? 9 : 4));
  int bad = 0;
  for (WFmt fmt : {WFmt::F4, WFmt::F4I}) {
    if (!args.fmt.empty() && wfmt_from_name(args.fmt) != fmt) continue;
    std::vector<uint8_t> packed =
        fmt == WFmt::F4I ? pack_f4i(codes.data(), sc.data(), N, K) : std::vector<uint8_t>(packed_bytes(fmt, N, K));
    uint8_t* w = (uint8_t*)aligned_alloc(4096, (packed.size() + 8191) & ~4095ull);
    if (fmt == WFmt::F4)
      pack_f4(w, codes.data(), sc.data(), N, K);
    else
      memcpy(w, packed.data(), packed.size());
    PackedMat m;
    m.fmt = fmt, m.N = N, m.K = K, m.Np = (N + 15) / 16 * 16, m.Kp = (K + 127) / 128 * 128, m.data = w;
    m.bytes = packed.size();
    const double units = (double)(m.npanels() * m.nchunks() * 16);  // 64 B weight vectors
    fmt::print("{} N={} K={}: cycles per 64 weight bytes\n{:>4} {:>9} {:>9} {:>7} {:>9}  {}\n", wfmt_name(fmt), N, K,
               "rows", "avx512", "amx", "ratio", "amx/row", "bits");
    for (int M : args.rows) {
      std::normal_distribution<float> nd(0, 1);
      std::vector<float> x((size_t)M * K);
      for (auto& v : x) v = nd(rng);
      void* scr = aligned_alloc(64, (act_scratch_bytes(M, K) + 127) & ~63ull);
      Act a;
      act_bind(a, scr, M, K);
      act_prepare(a, x.data(), K, fmt);
      a.large = false;  // the GEMV kernels at every row count (not the large-M bf16 GEMM)
      if (!args.only.empty()) {
        char f[16];
        int om, use_amx;
        if (sscanf(args.only.c_str(), "%15[^:]:%d:%d", f, &om, &use_amx) != 3 || wfmt_from_name(f) != fmt || om != M) {
          free(scr);
          continue;
        }
        g_f4_amx_min_m = 0;
        std::vector<float> y((size_t)M * N);
        const uint64_t c0 = cycles();
        const long it = 20000000000 / (long)(units * 64) / (use_amx ? 4 : 1);
        for (long i = 0; i < it; ++i)
          if (use_amx)
            gemm_f4_amx(m, a, y.data(), N, 0, m.npanels(), false);
          else
            gemv(m, a, y.data(), N, 0, m.npanels(), false);
        fmt::print("{} rows {} {}: {:.2f} cycles per 64 B\n", f, M, use_amx ? "amx" : "avx512",
                   (double)(cycles() - c0) / it / units);
        return 0;
      }
      std::vector<float> y0((size_t)M * N, 1.f), y1 = y0, y2 = y0;
      double t[2];
      g_f4_amx_min_m = 0;  // gemv(): the AVX-512 kernels
      for (int k = 0; k < 2; ++k) {
        std::vector<float>& y = k ? y1 : y0;
        const long iters = std::max<long>(3, 200000000 / (long)(units * 64 * (k ? 1 : M)) / 8);
        double best = 1e30;
        for (int rep = 0; rep < 5; ++rep) {
          const uint64_t c0 = cycles();
          for (long i = 0; i < iters; ++i)
            if (k)
              gemm_f4_amx(m, a, y.data(), N, 0, m.npanels(), false);
            else
              gemv(m, a, y.data(), N, 0, m.npanels(), false);
          best = std::min(best, (double)(cycles() - c0) / iters);
        }
        t[k] = best / units;
      }
      // gemv()'s own choice at the default threshold, then accumulate + sub-ranges
      g_f4_amx_min_m = 5;
      gemv(m, a, y2.data(), N, 0, m.npanels(), false);
      bool ok = !memcmp(y0.data(), y1.data(), y0.size() * 4) && !memcmp(y0.data(), y2.data(), y0.size() * 4);
      for (int v = 0; v < 3 && ok; ++v) {
        std::vector<float> z0((size_t)M * N, 0.25f), z1 = z0;
        const int pa0 = v ? v : 0, pa1 = v ? std::max(pa0 + 1, m.npanels() - 1) : m.npanels();
        const int ca = v ? 1 : 0, cb = v ? std::max(2, m.nchunks() - 2) : m.nchunks();
        g_f4_amx_min_m = 0;
        gemv(m, a, z0.data(), N, pa0, pa1, true, ca, cb);
        gemm_f4_amx(m, a, z1.data(), N, pa0, pa1, true, ca, cb);
        ok = !memcmp(z0.data(), z1.data(), z0.size() * 4);
      }
      bad += !ok;
      fmt::print("{:4} {:9.2f} {:9.2f} {:7.2f} {:9.3f}  {}\n", M, t[0], t[1], t[0] / t[1], t[1] / M,
                 ok ? "same" : "DIFFER");
      free(scr);
    }
    free(w);
  }
  fmt::print("{}\n", bad ? "FAILURES" : "all ok");
  return bad != 0;
}
