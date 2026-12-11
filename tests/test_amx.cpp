// The large-M GEMM (gemm_large_m: panel dequantisation + the AMX brgemm) against a double-precision reference, and
// the panel dequantisation against the reference unpacker, bit for bit. Without AMX the GEMM part is skipped (Intel SDE
// runs it on other hosts: sde64 -spr -- build/tests/test_amx).
//   build/tests/test_amx [--threads N --nodes LIST]      ends with "ALL OK"
#include <fmt/format.h>

#include <cmath>
#include <random>
#include <tuple>
#include <vector>

#include "kernels/cpu/gemm_amx.h"
#include "kernels/cpu/gemv.h"
#include "test_flags.h"
using namespace xeno;

namespace {
std::mt19937 rng(5);

struct Mat {
  std::vector<uint8_t> buf;
  PackedMat W;
};
Mat make(WFmt fmt, int N, int K) {
  Mat t;
  t.buf.resize(packed_bytes(fmt, N, K) + 64);
  uint8_t* dst = (uint8_t*)(((uintptr_t)t.buf.data() + 63) & ~uintptr_t(63));
  std::uniform_int_distribution<int> u8(0, 255);
  if (fmt == WFmt::F4) {
    std::vector<uint8_t> codes(N * K / 2), sc(N * K / 32);
    for (auto& c : codes) c = (uint8_t)u8(rng);
    for (auto& s : sc) s = (uint8_t)(118 + u8(rng) % 8);
    pack_f4(dst, codes.data(), sc.data(), N, K);
  } else if (fmt == WFmt::E8S) {  // 32x32 e8m0 blocks: the scale changes every 8 vectors of a chunk
    std::vector<uint8_t> w(N * K), bs(((N + 31) / 32) * ((K + 31) / 32));
    for (auto& b : w) do
        b = (uint8_t)u8(rng);
      while ((b & 0x7f) == 0x7f);
    for (auto& s : bs) s = (uint8_t)(117 + u8(rng) % 8);
    pack_e8s(dst, w.data(), bs.data(), N, K, 32, 32);
  } else {
    std::normal_distribution<float> nd(0.f, 0.02f);
    std::vector<uint16_t> b(N * K);
    for (auto& x : b) x = f32_to_bf16(nd(rng));
    pack_bf16(dst, b.data(), N, K);
  }
  t.W.fmt = fmt, t.W.N = N, t.W.K = K, t.W.Np = (N + 15) / 16 * 16, t.W.Kp = (K + 127) / 128 * 128, t.W.data = dst;
  t.W.bytes = packed_bytes(fmt, N, K);
  return t;
}
}  // namespace

int main(int argc, char** argv) {
  take_test_flags(argc, argv);  // --threads / --nodes
  bool ok = true;
  std::normal_distribution<float> na(0.f, 1.f);
  const WFmt fmts[] = {WFmt::BF16, WFmt::E8S, WFmt::F4};
  if (!gemm_large_m_available())
    fmt::print("no AMX on this CPU: gemm_large_m not run\n");
  else
    for (WFmt fmt : fmts)
      for (auto [N, K, M] : std::vector<std::tuple<int, int, int>>{
               {32, 256, 16}, {48, 512, 37}, {16, 128, 5}, {64, 1024, 64}, {200, 384, 70}, {136, 256, 33}}) {
        const Mat t = make(fmt, N, K);
        const PackedMat& W = t.W;
        std::vector<uint16_t> A((size_t)M * W.Kp, 0);
        for (int m = 0; m < M; ++m)
          for (int k = 0; k < K; ++k) A[(size_t)m * W.Kp + k] = f32_to_bf16(na(rng));
        std::vector<float> dense((size_t)N * K);
        unpack_to_f32(W, dense.data());
        // the row stride is larger than N and the call accumulates onto a known base: both modes, and no write past N
        const int64_t ldy = N + 8;
        std::vector<float> Y((size_t)M * ldy, 0.5f);
        gemm_large_m(W, A.data(), W.Kp, M, Y.data(), ldy, 0, W.npanels(), true);
        double num = 0, den = 0, guard = 0;
        for (int m = 0; m < M; ++m) {
          for (int n = 0; n < N; ++n) {
            double ref = 0;
            for (int k = 0; k < K; ++k)
              ref += (double)bf16_to_f32(f32_to_bf16(dense[(size_t)n * K + k])) * bf16_to_f32(A[(size_t)m * W.Kp + k]);
            const double d = Y[(size_t)m * ldy + n] - 0.5 - ref;
            num += d * d, den += ref * ref;
          }
          for (int n = N; n < ldy; ++n) guard += std::fabs(Y[(size_t)m * ldy + n] - 0.5f);
        }
        const double rel = std::sqrt(num / (den + 1e-30));
        const bool good = rel < 1e-5 && guard == 0;
        fmt::print("  large_m {:<4} N={:<3} K={:<4} M={:<3} rel={:.3g}{} {}\n", wfmt_name(fmt), N, K, M, rel,
                   guard ? " (wrote past N!)" : "", good ? "ok" : "FAIL");
        ok &= good;
      }
  // panel dequantisation: the reference unpacker's values rounded to bf16 (RNE), in the tile layout
  // (k, n) → ((k / 2) * 16 + n) * 2 + k % 2
  for (WFmt fmt : fmts) {
    const int N = 512, K = 4096;
    const Mat t = make(fmt, N, K);
    const PackedMat& W = t.W;
    std::vector<uint16_t> B((size_t)K * 16 + 64);
    uint16_t* Bp = (uint16_t*)(((uintptr_t)B.data() + 63) & ~uintptr_t(63));
    std::vector<float> dense((size_t)N * K);
    unpack_to_f32(W, dense.data());
    size_t bad = 0;
    for (int p = 0; p < W.npanels(); ++p) {
      amx_dequant_panel(W, p, Bp);
      for (int n = 0; n < 16; ++n)
        for (int k = 0; k < K; ++k)
          bad += Bp[((size_t)(k / 2) * 16 + n) * 2 + k % 2] != f32_to_bf16(dense[(size_t)(p * 16 + n) * K + k]);
    }
    fmt::print("  dequant {:<4} bit-exact vs reference: {} ({} mismatches)\n", wfmt_name(fmt), bad ? "FAIL" : "ok",
               bad);
    ok &= bad == 0;
  }
  fmt::print("{}\n", ok ? "ALL OK" : "FAILURES");
  return ok ? 0 : 1;
}
