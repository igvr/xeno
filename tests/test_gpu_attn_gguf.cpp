// GpuAttn's GGUF matrix formats (Q5K, Q8B, Q6K panels: kernels/cpu/gguf_quants.h) at DeepSeek-V4.1-Flash's attention
// shapes, random blocks, against ggml's values (gguf_dequant_row):
//   * the dequantised copy (prefill path) = ggml's values rounded to bf16, bit for bit;
//   * the step GEMV against a double-precision reference, and a row's result the same whatever the step's row count;
//   * the prefill projection (cuBLAS on the copy) against a double-precision reference of the bf16-rounded operands.
//   build/tests/test_gpu_attn_gguf      ends with "all checks passed" (or "skipped" without CUDA / a device)
#include <fmt/format.h>

#include <cmath>
#include <cstring>
#include <random>
#include <vector>

#include "core/common.h"
#include "io/gguf.h"
#include "kernels/cpu/gguf_quants.h"
#include "kernels/cuda/gpu_attn.h"
#include "test_util.h"

using namespace xeno;

#ifdef XENO_HAVE_CUDA
namespace {

// N random rows of a GGUF type: random fields, the fp16 scales set to keep the weights moderate
std::vector<uint8_t> rand_rows(std::mt19937& rng, WFmt fmt, int64_t N, int64_t K) {
  const uint32_t t = wfmt_gguf_type(fmt);
  const size_t bb = gg_block_bytes(t);
  std::vector<uint8_t> rows(gg_bytes(t, K) * N);
  for (auto& b : rows) b = (uint8_t)rng();
  for (size_t o = 0; o < rows.size(); o += bb) {
    uint8_t* blk = rows.data() + o;
    const float u = 0.5f + (rng() % 1000) / 1000.f;
    auto put = [&](size_t off, float v) {
      const uint16_t h = f32_to_fp16(v);
      memcpy(blk + off, &h, 2);
    };
    if (fmt == WFmt::Q5K)
      put(0, 4e-3f * u), put(2, 2e-3f * u);
    else if (fmt == WFmt::Q6K)
      put(208, 1e-4f * u);
    else
      put(0, 2e-3f * u);
  }
  return rows;
}

void check(GpuAttn& g, WFmt fmt, int N, int K, std::mt19937& rng) {
  const uint32_t t = wfmt_gguf_type(fmt);
  const size_t stride = gg_bytes(t, K);
  const std::vector<uint8_t> rows = rand_rows(rng, fmt, N, K);
  std::vector<uint8_t> pan(packed_bytes(fmt, N, K));
  pack_gguf(fmt, pan.data(), rows.data(), stride, N, K);
  std::vector<float> w((size_t)N * K);
  for (int r = 0; r < N; ++r) gguf_dequant_row(t, rows.data() + stride * r, K, w.data() + (size_t)r * K);
  GpuAttn::Mat m;
  m.data = pan.data(), m.N = N, m.K = K;
  m.gguf = fmt == WFmt::Q5K ? 1 : fmt == WFmt::Q8B ? 2 : 3;
  const char* name = wfmt_name(fmt);
  // the dequantised copy
  {
    std::vector<float> dq((size_t)N * K);
    TEST_CHECK(g.test_linear(m, nullptr, 0, dq.data(), 2), "{} {}x{}: dequant", name, N, K);
    size_t bad = 0;
    for (size_t i = 0; i < dq.size(); ++i) {
      const uint16_t want = f32_to_bf16(w[i]);
      uint32_t u;
      memcpy(&u, &dq[i], 4);
      if ((uint16_t)(u >> 16) != want && !(w[i] == 0.f && dq[i] == 0.f)) ++bad;
    }
    TEST_CHECK(bad == 0, "{} {}x{}: {} of {} dequantised weights differ from ggml's values rounded to bf16", name, N, K,
               bad, dq.size());
  }
  // the step GEMV
  const int T = 16;
  std::normal_distribution<float> nd(0, 1);
  std::vector<float> x((size_t)T * K);
  for (auto& v : x) v = bf16_to_f32(f32_to_bf16(nd(rng)));  // (the step rows are bf16 values)
  std::vector<float> y((size_t)T * N);
  TEST_CHECK(g.test_linear(m, x.data(), T, y.data(), 0), "{}: gemv", name);
  double err = 0, mag = 0;
  for (int r = 0; r < T; ++r)
    for (int n = 0; n < N; ++n) {
      double a = 0;
      for (int k = 0; k < K; ++k) a += (double)w[(size_t)n * K + k] * x[(size_t)r * K + k];
      err = std::max(err, std::abs(a - y[(size_t)r * N + n])), mag = std::max(mag, std::abs(a));
    }
  TEST_CHECK(err <= 1e-5 * mag, "{} {}x{} gemv: max error {:.3g} of magnitude {:.3g}", name, N, K, err, mag);
  bool same = true;
  for (int Tn : {1, 3, 5, 8, 13}) {
    std::vector<float> z((size_t)Tn * N);
    for (int r0 = 0; r0 + Tn <= T; r0 += Tn) {
      g.test_linear(m, x.data() + (size_t)r0 * K, Tn, z.data(), 0);
      same &= memcmp(z.data(), y.data() + (size_t)r0 * N, z.size() * 4) == 0;
    }
  }
  TEST_CHECK(same, "{} {}x{} gemv: a row's result depends on the step's row count", name, N, K);
  // the prefill projection
  const int TP = 40;
  std::vector<float> xp((size_t)TP * K), yp((size_t)TP * N);
  for (auto& v : xp) v = nd(rng);
  TEST_CHECK(g.test_linear(m, xp.data(), TP, yp.data(), 1), "{}: gemm", name);
  double eg = 0, mg = 0;
  for (int r = 0; r < TP; ++r)
    for (int n = 0; n < N; n += 7) {
      double a = 0;
      for (int k = 0; k < K; ++k)
        a += (double)bf16_to_f32(f32_to_bf16(w[(size_t)n * K + k])) * bf16_to_f32(f32_to_bf16(xp[(size_t)r * K + k]));
      eg = std::max(eg, std::abs(a - yp[(size_t)r * N + n])), mg = std::max(mg, std::abs(a));
    }
  TEST_CHECK(eg <= 1e-4 * mg, "{} {}x{} gemm: max error {:.3g} of magnitude {:.3g}", name, N, K, eg, mg);
  fmt::print("{:<4} {:5} x {:<5} dequant exact, gemv err {:.2e} (rows independent: {}), gemm err {:.2e}\n", name, N, K,
             err / mag, same ? "yes" : "NO", eg / mg);
}

}  // namespace

int main() {
  if (!GpuAttn::available()) {
    fmt::print("no CUDA device: skipped\n");
    return 0;
  }
  GpuAttn::Config c;
  c.n_layers = 1, c.dim = 5120, c.n_heads = 64, c.head_dim = 512, c.rope_dim = 64, c.q_lora = 1280, c.o_lora = 1024;
  c.o_groups = 8, c.window = 128, c.index_heads = 32, c.index_dim = 128, c.index_topk = 512, c.cand_block = 8;
  c.cand_topk = 2048, c.max_seq = 4096, c.max_T = 64;
  GpuAttn g(c);
  std::mt19937 rng(7);
  for (WFmt f : {WFmt::Q6K, WFmt::Q5K, WFmt::Q8B}) {
    check(g, f, 1280, 5120, rng);   // wq_a
    check(g, f, 32768, 1280, rng);  // wq_b (a panel of an odd number of 256-K tail entries)
    check(g, f, 1024, 4096, rng);   // a wo_a group
    check(g, f, 5120, 8192, rng);   // wo_b
  }
  return test_finish("all checks passed");
}
#else
int main() {
  fmt::print("built without CUDA: skipped\n");
  return 0;
}
#endif
