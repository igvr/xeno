// The exact GPU path of streamed CEEPUQ experts (GpuMoe::ceepuq_exact) against the CPU's chain of model/moe_cpu.cpp:
// x' by rotate_quantize_block, ceepuq_gemm over the w1 / w3 node slices, swiglu_rotate_quantize_block, ceepuq_gemm
// over the w2 slices. Experts of a real layer file cut into node slices as the engine cuts them; every stage compared
// bit for bit: g' / u', h' (codes and scales), the rotated down outputs y'.
//   build/tests/test_gpu_ceepuq_exact <L<l>.ceepuq> <tables file> [experts = 3] [rows = 300] [nodes = 8]
// e.g. <pack>/ceepuq/L0.ceepuq <pack>/ceepuq_tables_s256.bin of a CEEPUQ pack; ends with
// "GPU CEEPUQ EXACT OK".
#include <fcntl.h>
#include <fmt/format.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

#include "core/check.h"
#include "core/common.h"
#include "kernels/cpu/ceepuq.h"
#include "kernels/cpu/ceepuq_gemv.h"
#include "kernels/cpu/ceepuq_moe.h"
#include "kernels/cpu/ceepuq_simd.h"
#include "kernels/cuda/gpu_moe.h"
#include "model/ceepuq_place.h"

using namespace xeno;

#ifdef XENO_HAVE_CUDA
int main(int argc, char** argv) {
  XENO_CHECK(argc >= 3, "usage: test_gpu_ceepuq_exact <L<l>.ceepuq> <tables> [experts] [rows] [nodes]");
  const int nex = argc > 3 ? atoi(argv[3]) : 3, M = argc > 4 ? atoi(argv[4]) : 300, nn = argc > 5 ? atoi(argv[5]) : 8;
  const int fd = open(argv[1], O_RDONLY);
  XENO_CHECK(fd >= 0, "open {}", argv[1]);
  struct stat st;
  fstat(fd, &st);
  const uint8_t* file = (const uint8_t*)mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
  ceepuq::LayerHeader lh;
  memcpy(&lh, file, sizeof lh);
  ceepuq::Tables tb;
  tb.load(argv[2]);
  ceepuq::DecodeConsts C;
  ceepuq::make_decode_consts(tb, C);
  const int D = lh.D, I = lh.I, nbd = D / ceepuq::kBlk, nbi = I / ceepuq::kBlk, T = 1024;
  const float limit = 10.f;
  XENO_CHECK(M <= 512 && M <= T, "rows {}: at most 512", M);
  fmt::print("layer {}: {} experts, D {}, I {}, tables s256 {}, {} of {} rows per expert\n", lh.layer, lh.E, D, I,
             tb.s256, M, T);
  GpuMoe::Config gc;
  gc.n_layers = lh.layer + 1;
  gc.n_slots = lh.E + 1;
  gc.dim = D;
  gc.inter = I;
  gc.max_tokens = T;
  gc.swiglu_limit = limit;
  GpuMoe g(gc);
  std::vector<float> sh(D), si(I);
  ceepuq::basis_signs(lh.seed, lh.layer, 0, D, sh.data());
  ceepuq::basis_signs(lh.seed, lh.layer, 1, I, si.data());
  std::vector<const float*> vsh(lh.layer + 1, nullptr), vsi(lh.layer + 1, nullptr);
  vsh[lh.layer] = sh.data(), vsi[lh.layer] = si.data();
  GpuMoe::CeepuqTables tt;
  for (int K = 2; K <= 4; ++K)
    tt.table[K] = tb.table[K].data(), tt.size[K] = (int)tb.table[K].size(), tt.scale[K] = tb.scale[K];
  tt.s256 = tb.s256;
  XENO_CHECK(g.set_ceepuq(tt, vsh, vsi), "set_ceepuq");
  // the layer's input rows: unit Gaussians with a spread of row norms
  std::mt19937 rng(7);
  std::normal_distribution<float> nd;
  std::vector<float> x((size_t)T * D);
  for (int t = 0; t < T; ++t) {
    const float rs = std::exp(0.5f * nd(rng));
    for (int k = 0; k < D; ++k) x[(size_t)t * D + k] = rs * nd(rng);
  }
  // x' as moe_cpu_ceepuq_x makes it: q [T][D], scales / block sums block-major (lds T)
  std::vector<int8_t> xq((size_t)T * D);
  std::vector<float> xs((size_t)nbd * T);
  std::vector<int32_t> xb((size_t)nbd * T);
  for (int t = 0; t < T; ++t)
    for (int cb = 0; cb < nbd; ++cb) {
      const size_t o = (size_t)t * D + (size_t)cb * ceepuq::kBlk;
      ceepuq::rotate_quantize_block(x.data() + o, sh.data() + (size_t)cb * ceepuq::kBlk, xq.data() + o,
                                    &xs[(size_t)cb * T + t], &xb[(size_t)cb * T + t]);
    }
  const uint64_t* offs = (const uint64_t*)(file + sizeof(ceepuq::LayerHeader));
  std::vector<int> s13, s2;
  ceepuq_node_strips(I, D, nn, {}, s13, s2);
  // the CPU's stored order of a 16-column group (ceepuq_gemv.h QuantPerm): stored 4 ph + i holds column 4 i + ph
  auto natural = [](const int8_t* qs, int k) {
    const int g = k & ~15, c = k & 15;
    return qs[g + 4 * (c & 3) + (c >> 2)];
  };
  bool ok = true;
  int done = 0;
  for (int e = 0; e < lh.E && done < nex; ++e) {
    if (!offs[(size_t)e * 3]) continue;  // off 0: the expert has no records in this file
    ++done;
    GpuMoe::StreamExpert sx;
    sx.slot = e;
    std::vector<std::vector<uint8_t>> keep;
    struct Sl {
      const uint8_t* rec;
      int s0, s1;
    };
    std::vector<Sl> sl[3];
    for (int m = 0; m < 3; ++m) {
      const uint8_t* rec = file + offs[(size_t)e * 3 + m];
      const std::vector<int>& s = m < 2 ? s13 : s2;
      for (int n = 0; n < nn; ++n) {
        if (s[n + 1] <= s[n]) continue;
        keep.emplace_back(ceepuq::slice_record(rec, s[n], s[n + 1], nullptr));
        ceepuq::slice_record(rec, s[n], s[n + 1], keep.back().data());
        sx.r[m][sx.n[m]++] = {keep.back().data(), keep.back().size(), s[n]};
        sl[m].push_back({keep.back().data(), s[n], s[n + 1]});
      }
    }
    // the expert's rows and routing weights
    std::vector<int> tok(T);
    for (int t = 0; t < T; ++t) tok[t] = t;
    std::shuffle(tok.begin(), tok.end(), rng);
    tok.resize(M);
    std::sort(tok.begin(), tok.end());
    std::vector<float> wt(M);
    std::uniform_real_distribution<float> ud(0.02f, 0.6f);
    for (float& v : wt) v = ud(rng);
    // CPU: up (rows gathered, up_expert_ceepuq), in calls of at most kGemmMetaMax / nbd rows
    std::vector<float> gu_c((size_t)M * 2 * I);
    {
      std::vector<int8_t> gq((size_t)M * D);
      std::vector<float> gs((size_t)nbd * M);
      std::vector<int32_t> gb((size_t)nbd * M);
      for (int i = 0; i < M; ++i) {
        memcpy(&gq[(size_t)i * D], &xq[(size_t)tok[i] * D], D);
        for (int cb = 0; cb < nbd; ++cb)
          gs[(size_t)cb * M + i] = xs[(size_t)cb * T + tok[i]], gb[(size_t)cb * M + i] = xb[(size_t)cb * T + tok[i]];
      }
      const int mmax = ceepuq::kGemmMetaMax / nbd;
      for (int m = 0; m < 2; ++m)
        for (const Sl& s : sl[m])
          for (int m0 = 0; m0 < M; m0 += mmax)
            ceepuq::gemm_avx512(s.rec, C, &gq[(size_t)m0 * D], &gs[m0], &gb[m0], M, std::min(mmax, M - m0),
                                &gu_c[(size_t)m0 * 2 * I + (size_t)m * I + (size_t)s.s0 * 16], 2 * I, 0, s.s1 - s.s0,
                                false);
    }
    // h' (swiglu_rotate_quantize_block), block-major scales (lds M)
    std::vector<int8_t> qh_c((size_t)M * I);
    std::vector<float> hs_c((size_t)nbi * M);
    std::vector<int32_t> hb_c((size_t)nbi * M);
    for (int i = 0; i < M; ++i)
      for (int cb = 0; cb < nbi; ++cb) {
        const size_t o = (size_t)i * 2 * I + (size_t)cb * ceepuq::kBlk;
        ceepuq::swiglu_rotate_quantize_block(&gu_c[o], &gu_c[o + I], si.data() + (size_t)cb * ceepuq::kBlk, limit,
                                             wt[i], &qh_c[(size_t)i * I + (size_t)cb * ceepuq::kBlk],
                                             &hs_c[(size_t)cb * M + i], &hb_c[(size_t)cb * M + i]);
      }
    std::vector<float> y_c((size_t)M * D);
    {
      const int mmax = ceepuq::kGemmMetaMax / nbi;
      for (const Sl& s : sl[2])
        for (int m0 = 0; m0 < M; m0 += mmax)
          ceepuq::gemm_avx512(s.rec, C, &qh_c[(size_t)m0 * I], &hs_c[m0], &hb_c[m0], M, std::min(mmax, M - m0),
                              &y_c[(size_t)m0 * D + (size_t)s.s0 * 16], D, 0, s.s1 - s.s0, false);
    }
    // GPU
    std::vector<float> y_g((size_t)M * D), gu_g((size_t)M * 2 * I), hs_g((size_t)M * nbi);
    std::vector<int8_t> qh_g((size_t)M * I);
    XENO_CHECK(g.ceepuq_exact(lh.layer, sx, x.data(), T, tok.data(), wt.data(), M, y_g.data(), gu_g.data(), qh_g.data(),
                              hs_g.data()),
               "ceepuq_exact");
    size_t bad_gu = 0, bad_qh = 0, bad_hs = 0, bad_y = 0;
    double maxd = 0, maxr = 0;
    for (size_t i = 0; i < gu_c.size(); ++i) bad_gu += memcmp(&gu_c[i], &gu_g[i], 4) != 0;
    for (int i = 0; i < M; ++i)
      for (int cb = 0; cb < nbi; ++cb) {
        bad_hs += memcmp(&hs_c[(size_t)cb * M + i], &hs_g[(size_t)i * nbi + cb], 4) != 0;
        for (int k = 0; k < ceepuq::kBlk; ++k)
          bad_qh += natural(&qh_c[(size_t)i * I + (size_t)cb * ceepuq::kBlk], k) !=
                    qh_g[(size_t)i * I + (size_t)cb * ceepuq::kBlk + k];
      }
    for (size_t i = 0; i < y_c.size(); ++i) {
      if (memcmp(&y_c[i], &y_g[i], 4) == 0) continue;
      ++bad_y;
      maxd = std::max(maxd, (double)std::fabs(y_c[i] - y_g[i]));
      maxr = std::max(maxr, (double)std::fabs(y_c[i]));
    }
    const bool good = !bad_gu && !bad_qh && !bad_hs && !bad_y;
    ok &= good;
    fmt::print("expert {:3}: differing g'/u' {} of {}, h' codes {}, h' scales {}, y' {} of {} (max |diff| {:.3g}){}\n",
               e, bad_gu, gu_c.size(), bad_qh, bad_hs, bad_y, y_c.size(), maxd, good ? "  bit-identical" : "  FAIL");
  }
  fmt::print("{}\n", ok && done ? "GPU CEEPUQ EXACT OK" : "GPU CEEPUQ EXACT FAIL");
  return ok && done ? 0 : 1;
}
#else
int main() {
  fmt::print("built without CUDA\n");
  return 0;
}
#endif
