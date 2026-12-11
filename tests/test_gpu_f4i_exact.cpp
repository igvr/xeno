// The exact GPU paths of F4 experts against the CPU's chain of model/moe_cpu.cpp (the x rows' int8 activations
// (act_prepare), gemv over the w1 / w3 node slices, swiglu_row, the h rows' int8 activations, gemv over the w2 slices),
// for a synthetic expert of DSV4.1's shape: streamed as F4I node slices (GpuMoe::ceepuq_exact; some panels with plain
// scales, escaped lanes as the packer makes them), every stage compared bit for bit (g / u, the int8 h rows and their
// scales, the down outputs); and resident as F4 panels (add_expert) in a prefill submit, its rows of the result.
//   build/tests/test_gpu_f4i_exact [rows = 300] [nodes = 8] [seed = 1]      ends with "GPU F4I EXACT OK"
#include <fmt/format.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

#include "core/check.h"
#include "core/common.h"
#include "kernels/cpu/f4i.h"
#include "kernels/cpu/formats.h"
#include "kernels/cpu/gemv.h"
#include "kernels/cpu/swiglu.h"
#include "kernels/cuda/gpu_moe.h"

using namespace xeno;

#ifdef XENO_HAVE_CUDA
namespace {

// one matrix [N][K] as MXFP4 (codes [N][K/2], e8m0 scales [N][K/32]) cut into F4I node slices of whole panels
struct Slices {
  std::vector<uint8_t> codes, sc;  // the MXFP4 source
  std::vector<std::vector<uint8_t>> bytes;
  std::vector<size_t> size;
  uint8_t* at(size_t i) { return (uint8_t*)(((uintptr_t)bytes[i].data() + 63) & ~uintptr_t(63)); }
  std::vector<PackedMat> mats;
  std::vector<int> row0;
  F4iStats st;
};
Slices make_matrix(int64_t N, int64_t K, int nn, std::mt19937& rng) {
  std::vector<uint8_t> codes((size_t)N * K / 2), sc((size_t)N * K / 32);
  for (uint8_t& c : codes) c = (uint8_t)rng();
  // block scales around 2^-7 with a spread of 4 exponents; one panel in 40 spans more (stored with plain scales)
  const int64_t np = N / 16;
  for (int64_t p = 0; p < np; ++p) {
    const bool wide = rng() % 40 == 0;
    for (int64_t r = 16 * p; r < 16 * p + 16; ++r)
      for (int64_t b = 0; b < K / 32; ++b) sc[(size_t)r * (K / 32) + b] = (uint8_t)(118 + rng() % (wide ? 9 : 4));
  }
  Slices s;
  for (int n = 0; n < nn; ++n) {
    const int64_t p0 = np * n / nn, p1 = np * (n + 1) / nn;
    if (p1 <= p0) continue;
    F4iStats st;
    const std::vector<uint8_t> b =
        pack_f4i(codes.data() + (size_t)p0 * 16 * K / 2, sc.data() + (size_t)p0 * 16 * K / 32, (p1 - p0) * 16, K, &st);
    s.bytes.emplace_back(b.size() + 64);  // (the kernels read panels 64-aligned, as the pack has them)
    s.size.push_back(b.size());
    memcpy(s.at(s.bytes.size() - 1), b.data(), b.size());
    s.st.lanes += st.lanes, s.st.escaped += st.escaped, s.st.panels += st.panels, s.st.wide += st.wide;
    s.row0.push_back((int)(p0 * 16));
  }
  for (size_t i = 0; i < s.bytes.size(); ++i) {
    PackedMat m;
    m.fmt = WFmt::F4I;
    m.N = m.Np = (int64_t)(i + 1 < s.bytes.size() ? s.row0[i + 1] : N) - s.row0[i];
    m.K = m.Kp = K;
    m.data = s.at(i);
    m.bytes = s.size[i];
    s.mats.push_back(m);
  }
  s.codes = std::move(codes), s.sc = std::move(sc);
  return s;
}

}  // namespace

int main(int argc, char** argv) {
  const int M = argc > 1 ? atoi(argv[1]) : 300, nn = argc > 2 ? atoi(argv[2]) : 8, seed = argc > 3 ? atoi(argv[3]) : 1;
  const int D = 5120, I = 2304, T = 1024;
  const float limit = 10.f;
  XENO_CHECK(M >= 1 && M <= 512 && M <= T, "rows {}: 1 .. 512", M);
  std::mt19937 rng(seed);
  Slices W[3] = {make_matrix(I, D, nn, rng), make_matrix(I, D, nn, rng), make_matrix(D, I, nn, rng)};
  for (int m = 0; m < 3; ++m)
    fmt::print("w{}: {} slices, {} of {} lanes escaped, {} of {} panels with plain scales\n", m == 2 ? 2 : m * 2 + 1,
               W[m].mats.size(), W[m].st.escaped, W[m].st.lanes, W[m].st.wide, W[m].st.panels);
  GpuMoe::Config gc;
  gc.n_layers = 1;
  gc.n_slots = 2;
  gc.dim = D;
  gc.inter = I;
  gc.max_tokens = T;
  gc.swiglu_limit = limit;
  GpuMoe g(gc);
  {  // the exact path's buffers (no CEEPUQ layer: tables of zeros)
    static const int8_t zt[128] = {};
    GpuMoe::CeepuqTables tt;
    for (int K = 2; K <= 4; ++K) tt.table[K] = zt, tt.size[K] = 64, tt.scale[K] = 1.f;
    XENO_CHECK(g.set_ceepuq(tt, {nullptr}, {nullptr}), "set_ceepuq");
  }
  GpuMoe::StreamExpert sx;
  sx.slot = 0;
  for (int m = 0; m < 3; ++m) {
    sx.fmt[m] = (int)WFmt::F4I;
    for (size_t i = 0; i < W[m].mats.size(); ++i)
      sx.r[m][sx.n[m]++] = {W[m].mats[i].data, W[m].mats[i].bytes, W[m].row0[i] / 16, (int)(W[m].mats[i].N / 16)};
  }
  // the layer's input rows: unit Gaussians with a spread of row norms; the expert's rows and routing weights
  std::normal_distribution<float> nd;
  std::vector<float> x((size_t)T * D);
  for (int t = 0; t < T; ++t) {
    const float rs = std::exp(0.5f * nd(rng));
    for (int k = 0; k < D; ++k) x[(size_t)t * D + k] = rs * nd(rng);
  }
  std::vector<int> tok(T);
  for (int t = 0; t < T; ++t) tok[t] = t;
  std::shuffle(tok.begin(), tok.end(), rng);
  tok.resize(M);
  std::sort(tok.begin(), tok.end());
  std::vector<float> wt(M);
  std::uniform_real_distribution<float> ud(0.02f, 0.6f);
  for (float& v : wt) v = ud(rng);
  // CPU: as the engine's prefill expert (moe_cpu.cpp up_expert_prefill, moe_cpu_prep_h, down_prefill_dyn)
  const unsigned k8 = 1u << (int)ActKind::I8;
  auto bind = [&](std::vector<uint8_t>& mem, Act& a, int rows, int64_t K) {
    mem.resize(act_scratch_bytes(rows, K, k8) + 64);
    act_bind(a, (void*)(((uintptr_t)mem.data() + 63) & ~uintptr_t(63)), rows, K, k8);
  };
  std::vector<uint8_t> mx, mg, mh;
  Act xa, ga, ha;
  bind(mx, xa, T, D);
  act_prepare(xa, x.data(), D, WFmt::F4I, 0, T);
  bind(mg, ga, M, D);
  for (int i = 0; i < M; ++i) act_copy_row(ga, i, xa, tok[i], k8);
  ga.kinds = (uint8_t)k8;
  std::vector<float> gu_c((size_t)M * 2 * I), h((size_t)M * I), y_c((size_t)M * D);
  for (int m = 0; m < 2; ++m)
    for (size_t i = 0; i < W[m].mats.size(); ++i)
      gemv(W[m].mats[i], ga, gu_c.data() + (size_t)m * I + W[m].row0[i], 2 * I, 0, W[m].mats[i].npanels());
  for (int i = 0; i < M; ++i)
    swiglu_row(&gu_c[(size_t)i * 2 * I], &gu_c[(size_t)i * 2 * I + I], I, limit, wt[i], &h[(size_t)i * I]);
  bind(mh, ha, M, I);
  act_prepare(ha, h.data(), I, WFmt::F4I, 0, M);
  ha.kinds = (uint8_t)k8;
  for (size_t i = 0; i < W[2].mats.size(); ++i)
    gemv(W[2].mats[i], ha, y_c.data() + W[2].row0[i], D, 0, W[2].mats[i].npanels());
  // GPU
  std::vector<float> y_g((size_t)M * D), gu_g((size_t)M * 2 * I), hs_g((size_t)M * (I / 32));
  std::vector<int8_t> qh_g((size_t)M * I);
  XENO_CHECK(
      g.ceepuq_exact(0, sx, x.data(), T, tok.data(), wt.data(), M, y_g.data(), gu_g.data(), qh_g.data(), hs_g.data()),
      "ceepuq_exact");
  size_t bad_gu = 0, bad_qh = 0, bad_hs = 0, bad_y = 0;
  double maxd = 0;
  for (size_t i = 0; i < gu_c.size(); ++i) bad_gu += memcmp(&gu_c[i], &gu_g[i], 4) != 0;
  for (int i = 0; i < M; ++i)
    for (int b = 0; b < I / 32; ++b) {
      const float hs = 0.5f * ha.s[(size_t)i * (ha.Kp / 32) + b];
      bad_hs += memcmp(&hs, &hs_g[(size_t)i * (I / 32) + b], 4) != 0;
    }
  for (int i = 0; i < M; ++i) bad_qh += memcmp(ha.q + (size_t)i * ha.Kp, &qh_g[(size_t)i * I], I) != 0;
  for (size_t i = 0; i < y_c.size(); ++i)
    if (memcmp(&y_c[i], &y_g[i], 4)) ++bad_y, maxd = std::max(maxd, (double)std::fabs(y_c[i] - y_g[i]));
  fmt::print(
      "streamed, {} rows: differing g/u {} of {}, h rows {} of {}, h scales {}, outputs {} of {} (max |diff| {:.3g})\n",
      M, bad_gu, gu_c.size(), bad_qh, M, bad_hs, bad_y, y_c.size(), maxd);
  // the same expert resident as F4 panels; its tokens' rows of a prefill submit's result (the only expert: its rows)
  size_t bad_r = 0;
  {
    std::vector<uint8_t> f4[3];
    const int64_t NN[3] = {I, I, D}, KK[3] = {D, D, I};
    for (int m = 0; m < 3; ++m) {
      f4[m].assign(packed_bytes(WFmt::F4, NN[m], KK[m]), 0);
      pack_f4(f4[m].data(), W[m].codes.data(), W[m].sc.data(), NN[m], KK[m]);
    }
    XENO_CHECK(g.add_expert(0, 0, (int)WFmt::F4, f4[0].data(), f4[1].data(), f4[2].data()), "add_expert");
    std::vector<int32_t> tk(tok.begin(), tok.end()), sl(M, 0);
    g.submit(0, x.data(), T, tk.data(), sl.data(), wt.data(), M);
    const float* yr = g.wait();
    maxd = 0;
    for (int i = 0; i < M; ++i)
      for (int k = 0; k < D; ++k) {
        const float a = y_c[(size_t)i * D + k], b = yr[(size_t)tok[i] * D + k];
        if (a != b || std::isnan(a) != std::isnan(b)) ++bad_r, maxd = std::max(maxd, (double)std::fabs(a - b));
      }
    fmt::print("resident, {} rows: differing outputs {} of {} (max |diff| {:.3g})\n", M, bad_r, y_c.size(), maxd);
  }
  const bool ok = !bad_gu && !bad_qh && !bad_hs && !bad_y && !bad_r;
  fmt::print("{}\n", ok ? "GPU F4I EXACT OK" : "GPU F4I EXACT FAIL");
  return ok ? 0 : 1;
}
#else
int main() {
  fmt::print("built without CUDA\n");
  return 0;
}
#endif
