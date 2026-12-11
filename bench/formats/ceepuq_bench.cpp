// CEEPUQ CPU MoE throughput: xeno's kernels (kernels/cpu/ceepuq_gemv.h, ceepuq_moe.h) on a layer of E experts, the
// same work per call as exllamav3's forward_layer_raw: rotate + int8 the token rows (once per layer: CEEPUQ's basis is
// per layer), gate / up GEMMs, swiglu + rotate + int8 per expert, down GEMMs, routing-weighted sum + un-rotation.
// Every call routes all T rows to the same top-k experts; consecutive calls take disjoint expert groups.
//   synth: ceepuq_bench synth <tables> <threads> <H> <I> <K2> <E> <topk> <T> <iters> [amx|avx512]
//          random codes in paired records (the production layout), uniform region rate K2 (half bits: 4 = 2 bpw)
//   real:  ceepuq_bench real <tables> <threads> <L.ceepuq> <E> <topk> <T> <iters> [amx|avx512]
//          the first E experts of a production layer file (their own region rates)
// Threads: OpenMP (run under numactl; OMP_PLACES=cores OMP_PROC_BIND=close OMP_WAIT_POLICY=active).
#include <linux/perf_event.h>
#include <omp.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "kernels/cpu/ceepuq.h"
#include "kernels/cpu/ceepuq_gemv.h"
#include "kernels/cpu/ceepuq_moe.h"
#include "kernels/cpu/gemm_amx.h"

using namespace xeno;

static int perf_fd() {
  perf_event_attr pa{};
  pa.type = PERF_TYPE_HARDWARE, pa.size = sizeof(pa), pa.config = PERF_COUNT_HW_CPU_CYCLES;
  pa.exclude_kernel = 1, pa.exclude_hv = 1;
  return (int)syscall(SYS_perf_event_open, &pa, 0, -1, -1, 0);
}
static uint64_t rd(int fd) {
  uint64_t v = 0;
  if (fd < 0 || read(fd, &v, 8) != 8) return 0;
  return v;
}

struct Mat {
  const uint8_t* rec;
  int N, Kd;
  size_t bytes;
};

// one paired record N x Kd, uniform region rate K2, random tiles, sane fp16 scales
static size_t make_record(uint8_t* out, int N, int Kd, int K2, std::mt19937_64& rng) {
  const int nrb = N / 128, ncb = Kd / 128;
  std::vector<uint8_t> kmap((size_t)nrb * ncb, (uint8_t)K2);
  const size_t bytes = ceepuq::mat_record_bytes(N, Kd, kmap.data());
  if (!out) return bytes;
  for (size_t i = 0; i + 8 <= bytes; i += 8) {
    const uint64_t v = rng();
    memcpy(out + i, &v, 8);
  }
  memset(out + bytes - ceepuq::kRecTail, 0, ceepuq::kRecTail);
  ceepuq::MatHeader mh;
  mh.N = N, mh.Kd = (uint16_t)Kd, mh.flags = ceepuq::kMatPaired;
  memcpy(out, &mh, sizeof mh);
  memcpy(out + sizeof mh, kmap.data(), kmap.size());
  uint16_t* rs = (uint16_t*)(out + sizeof mh + kmap.size());
  uint16_t* cs = rs + N;
  for (int i = 0; i < N; ++i) rs[i] = (uint16_t)(0x2C00 | (rng() & 0x3FF));
  for (int i = 0; i < ncb; ++i) cs[i] = (uint16_t)(0x3800 | (rng() & 0x3FF));
  return bytes;
}

int main(int argc, char** argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: see header\n");
    return 2;
  }
  const std::string mode = argv[1];
  ceepuq::Tables tb;
  tb.load(argv[2]);
  ceepuq::DecodeConsts C;
  ceepuq::make_decode_consts(tb, C);
  const int threads = atoi(argv[3]);
  int H, I, E, topk, T, iters, K2 = 0;
  std::string path, path_kind;
  int ai;
  if (mode == "synth") {
    H = atoi(argv[4]), I = atoi(argv[5]), K2 = atoi(argv[6]), E = atoi(argv[7]), topk = atoi(argv[8]),
    T = atoi(argv[9]), iters = atoi(argv[10]);
    ai = 11;
  } else {
    path = argv[4], E = atoi(argv[5]), topk = atoi(argv[6]), T = atoi(argv[7]), iters = atoi(argv[8]);
    ai = 9;
    H = I = 0;
  }
  const bool use_amx = !(argc > ai && std::string(argv[ai]) == "avx512");
  const bool scramble = argc > ai + 1 && std::string(argv[ai + 1]) == "scramble";
  if (use_amx && !amx_int8_available()) {
    fprintf(stderr, "no AMX\n");
    return 1;
  }
  // ---- the layer's matrices in one buffer (memory policy: numactl)
  std::vector<Mat> w1(E), w3(E), w2(E);
  std::vector<uint8_t*> keep;
  size_t total = 0;
  if (mode == "synth") {
    std::mt19937_64 rng(7);
    const size_t b13 = make_record(nullptr, I, H, K2, rng), b2 = make_record(nullptr, H, I, K2, rng);
    const size_t per = 2 * ceepuq::align_up(b13) + ceepuq::align_up(b2);
    uint8_t* buf = (uint8_t*)aligned_alloc(4096, ((per * E + 4095) / 4096) * 4096);
    keep.push_back(buf);
    // one expert's records made once, copied to every expert (the decode does not depend on the codes)
    std::vector<uint8_t> proto(per + 64);
    uint8_t* p = (uint8_t*)(((uintptr_t)proto.data() + 63) & ~uintptr_t(63));
    make_record(p, I, H, K2, rng);
    make_record(p + ceepuq::align_up(b13), I, H, K2, rng);
    make_record(p + 2 * ceepuq::align_up(b13), H, I, K2, rng);
#pragma omp parallel for schedule(static)
    for (int e = 0; e < E; ++e) memcpy(buf + (size_t)e * per, p, per);
    for (int e = 0; e < E; ++e) {
      uint8_t* b = buf + (size_t)e * per;
      w1[e] = {b, I, H, b13};
      w3[e] = {b + ceepuq::align_up(b13), I, H, b13};
      w2[e] = {b + 2 * ceepuq::align_up(b13), H, I, b2};
    }
    total = per * E;
  } else {
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) return perror("open"), 1;
    const size_t fsz = lseek(fd, 0, SEEK_END);
    const uint8_t* f = (const uint8_t*)mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    ceepuq::LayerHeader lh;
    memcpy(&lh, f, sizeof lh);
    H = lh.D, I = lh.I;
    const uint64_t* off = (const uint64_t*)(f + sizeof lh);
    // experts whose records are in the file (an expert the plan gives the GPU has no records)
    std::vector<int> ids;
    for (int e = 0; e < lh.E && (int)ids.size() < E; ++e) {
      ceepuq::MatHeader mh;
      memcpy(&mh, f + off[3 * e], sizeof mh);
      if (mh.N == I && mh.Kd == H) ids.push_back(e);
    }
    E = (int)ids.size();
    std::vector<size_t> sz(3 * E);
    size_t per_all = 0;
    for (int i = 0; i < E; ++i)
      for (int w = 0; w < 3; ++w) {
        const uint8_t* r = f + off[3 * ids[i] + w];
        ceepuq::MatHeader mh;
        memcpy(&mh, r, sizeof mh);
        sz[3 * i + w] = ceepuq::mat_record_bytes(mh.N, mh.Kd, r + sizeof mh);
        per_all += ceepuq::align_up(sz[3 * i + w]);
      }
    uint8_t* buf = (uint8_t*)aligned_alloc(4096, ((per_all + 4095) / 4096) * 4096);
    keep.push_back(buf);
    size_t o = 0;
    for (int i = 0; i < E; ++i) {
      Mat* dst[3] = {&w1[i], &w3[i], &w2[i]};
      for (int w = 0; w < 3; ++w) {
        memcpy(buf + o, f + off[3 * ids[i] + w], sz[3 * i + w]);
        if (scramble) {  // same records, random tile bytes: the cost of the codes alone
          ceepuq::MatHeader mh;
          memcpy(&mh, buf + o, sizeof mh);
          std::mt19937_64 sr(1000 + 3 * i + w);
          for (size_t b = ceepuq::mat_header_bytes(mh.N, mh.Kd); b + 8 <= sz[3 * i + w] - ceepuq::kRecTail; b += 8) {
            const uint64_t v = sr();
            memcpy(buf + o + b, &v, 8);
          }
        }
        *dst[w] = {buf + o, w == 2 ? H : I, w == 2 ? I : H, sz[3 * i + w]};
        o += ceepuq::align_up(sz[3 * i + w]);
      }
    }
    total = per_all;
    munmap((void*)f, fsz);
    close(fd);
  }
  w1.resize(E), w3.resize(E), w2.resize(E);
  const int nsets = E / topk;
  // ---- activations and scratch
  const int lds = 16, nbH = H / 128, nbI = I / 128;
  std::vector<float> sh(H), si(I);
  ceepuq::basis_signs(1, 0, 0, H, sh.data());
  ceepuq::basis_signs(1, 0, 1, I, si.data());
  std::vector<float> x((size_t)T * H), y((size_t)T * H);
  std::mt19937 r32(1);
  std::normal_distribution<float> nd;
  for (auto& v : x) v = nd(r32);
  auto al = [](size_t n) { return (uint8_t*)aligned_alloc(64, ((n + 63) / 64) * 64 + 64); };
  int8_t* xq = (int8_t*)al((size_t)16 * H);
  float* xs = (float*)al(sizeof(float) * nbH * lds);
  int32_t* xb = (int32_t*)al(sizeof(int32_t) * nbH * lds);
  float* G = (float*)al(sizeof(float) * topk * T * I);
  float* U = (float*)al(sizeof(float) * topk * T * I);
  int8_t* hq = (int8_t*)al((size_t)topk * 16 * I);
  float* hs = (float*)al(sizeof(float) * topk * nbI * lds);
  int32_t* hb = (int32_t*)al(sizeof(int32_t) * topk * nbI * lds);
  float* Yp = (float*)al(sizeof(float) * topk * T * H);
  memset(xq, 0, 16 * H), memset(hq, 0, (size_t)topk * 16 * I);
  const float wr = 1.f / topk;
  const int chunk = 4;  // strips per GEMM work unit
  const int u13 = (I / 16 + chunk - 1) / chunk, u2 = (H / 16 + chunk - 1) / chunk;
  auto gemm = [&](const Mat& m, const int8_t* q, const float* s, const int32_t* b, float* Yo, int ldy, int rt0,
                  int rt1) {
    if (use_amx)
      ceepuq::gemm_amx(m.rec, C, q, s, b, lds, T, Yo, ldy, rt0, rt1, false);
    else
      ceepuq::gemm_avx512(m.rec, C, q, s, b, lds, T, Yo, ldy, rt0, rt1, false);
  };
  auto layer = [&](int set) {
    const int e0 = set * topk;
#pragma omp parallel num_threads(threads)
    {
      // 1. x' = H (s_h o x), int8 per (token, block): once per layer
#pragma omp for schedule(static)
      for (int u = 0; u < T * nbH; ++u) {
        const int m = u / nbH, b = u % nbH;
        ceepuq::rotate_quantize_block(&x[(size_t)m * H + 128 * b], &sh[128 * b], xq + (size_t)m * H + 128 * b,
                                      &xs[b * lds + m], &xb[b * lds + m]);
      }
      // 2. gate / up
#pragma omp for schedule(dynamic, 1)
      for (int u = 0; u < topk * 2 * u13; ++u) {
        const int j = u / (2 * u13), wsel = (u / u13) & 1, c = u % u13;
        const int rt0 = c * chunk, rt1 = std::min(I / 16, rt0 + chunk);
        gemm(wsel ? w3[e0 + j] : w1[e0 + j], xq, xs, xb, (wsel ? U : G) + (size_t)j * T * I, I, rt0, rt1);
      }
      // 3. h' = H (s_i o silu(g) u), routing weight in the block scale
#pragma omp for schedule(static)
      for (int u = 0; u < topk * T * nbI; ++u) {
        const int j = u / (T * nbI), m = (u / nbI) % T, b = u % nbI;
        const size_t o = (size_t)j * T * I + (size_t)m * I + 128 * b;
        ceepuq::swiglu_rotate_quantize_block(G + o, U + o, &si[128 * b], 0.f, wr,
                                             hq + (size_t)j * 16 * I + (size_t)m * I + 128 * b,
                                             &hs[(size_t)j * nbI * lds + b * lds + m],
                                             &hb[(size_t)j * nbI * lds + b * lds + m]);
      }
      // 4. down
#pragma omp for schedule(dynamic, 1)
      for (int u = 0; u < topk * u2; ++u) {
        const int j = u / u2, c = u % u2;
        const int rt0 = c * chunk, rt1 = std::min(H / 16, rt0 + chunk);
        gemm(w2[e0 + j], hq + (size_t)j * 16 * I, hs + (size_t)j * nbI * lds, hb + (size_t)j * nbI * lds,
             Yp + (size_t)j * T * H, H, rt0, rt1);
      }
      // 5. y = s_h o H (sum_j y'_j)
#pragma omp for schedule(static)
      for (int u = 0; u < T * nbH; ++u) {
        const int m = u / nbH, b = u % nbH;
        alignas(64) float acc[128];
        memcpy(acc, Yp + (size_t)m * H + 128 * b, sizeof acc);
        for (int j = 1; j < topk; ++j)
          for (int k = 0; k < 128; ++k) acc[k] += Yp[(size_t)j * T * H + (size_t)m * H + 128 * b + k];
        ceepuq::unrotate_block(acc, &sh[128 * b], &y[(size_t)m * H + 128 * b], false);
      }
    }
  };
  int cur = 0;
  for (int i = 0; i < 2 * nsets + 8; ++i) layer(cur++ % nsets);
  const int fd = perf_fd();
  std::vector<double> ts, cs;
  for (int it = 0; it < iters; ++it) {
    const uint64_t c0 = rd(fd);
    const auto t0 = std::chrono::steady_clock::now();
    layer(cur++ % nsets);
    ts.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    cs.push_back((double)(rd(fd) - c0));
  }
  std::sort(ts.begin(), ts.end()), std::sort(cs.begin(), cs.end());
  double bytes = 0;
  bytes = (double)total / E * topk;  // mean expert bytes (records, scales included) x topk
  const double wpc = (double)topk * 3 * H * I, med = ts[ts.size() / 2];
  printf("{\"fmt\": \"ceepuq-%s%s\", \"threads\": %d, \"H\": %d, \"I\": %d, \"bpw\": %.4f, \"E\": %d, \"topk\": %d, "
         "\"T\": %d, \"us\": %.3f, \"us_min\": %.3f, \"cyc_per_w\": %.5f, \"gbps\": %.3f, \"gw_s\": %.3f}\n",
         use_amx ? "amx" : "avx512", mode == "real" ? (scramble ? "-real-scrambled" : "-real") : "", threads, H, I, bytes * 8 / wpc, E, topk, T,
         med * 1e6, ts[0] * 1e6, cs[cs.size() / 2] / wpc, bytes / med / 1e9, wpc / med / 1e9);
  return 0;
}
