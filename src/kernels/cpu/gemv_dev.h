// The device's GEMV of an FP8 (E8S P16) panel on a core, in the device's order of sums: the same bits as
// kernels/cuda/gpu_attn_linear.cuh (panel_dot_e8s, reduce_rows8, gemv_reduce) gives for a row.
//
// The device: a warp per 16-row panel; a lane holds one of the 8 vectors (4 K) of a 32-K step for 4 rows, makes
// p = ((w0 x0 + w1 x1) + w2 x2) + w3 x3 by one product and three fused multiply-adds, and adds p · 2^(e8m0 - 127) to
// its sum by a fourth. The 8 lanes of a row fold by neighbours, pairs and fours. A matrix's K is cut into splits whose
// partial sums the reduce adds in order. Every operation is one IEEE rounding, so 16 fp32 lanes of a vector register
// repeat a row's sequence exactly (MXCSR as the threads have it: round to nearest, denormals kept).
#pragma once
#include "kernels/cpu/e8_decode.h"

namespace xeno {

constexpr size_t kE8DevChunk = 2048;  // 128 K x 16 rows of fp8, in 32-K steps of 8 vectors
constexpr int kE8DevStep = 32;

// The 16 rows of a panel (its 128-K chunks [c0, c1) of nch, the scales behind them) times x, x[0] the value of the
// first K of chunk c0: the partial sum of one split.
static inline __attribute__((always_inline)) __m512 e8s_dot_dev(const uint8_t* pan, int nch, int c0, int c1, const float* x) {
  __m512 acc[8];
  for (__m512& a : acc) a = _mm512_setzero_ps();
  const uint8_t* p = pan + (size_t)c0 * kE8DevChunk;
  const uint8_t* tail = pan + (size_t)nch * kE8DevChunk + (size_t)c0 * 4;
  const __m512i hi = _mm512_set1_epi32((int)0xffff0000u), none = _mm512_setzero_si512();
  for (int i = 0, n = (c1 - c0) * 4; i < n; ++i, p += 512, x += kE8DevStep) {
    const __m512 sq = _mm512_castsi512_ps(_mm512_set1_epi32((int)((uint32_t)tail[i] << 23)));
    for (int j = 0; j < 8; ++j) {
      __m512i wa, wb;  // bf16 pairs per row: K (4 j, 4 j + 1), (4 j + 2, 4 j + 3)
      e8_pairs(_mm512_loadu_si512(p + 64 * j), none, wa, wb);
      const __m512 w0 = _mm512_castsi512_ps(_mm512_slli_epi32(wa, 16)), w1 = _mm512_castsi512_ps(_mm512_and_si512(wa, hi));
      const __m512 w2 = _mm512_castsi512_ps(_mm512_slli_epi32(wb, 16)), w3 = _mm512_castsi512_ps(_mm512_and_si512(wb, hi));
      __m512 t = _mm512_mul_ps(w0, _mm512_set1_ps(x[4 * j]));
      t = _mm512_fmadd_ps(w1, _mm512_set1_ps(x[4 * j + 1]), t);
      t = _mm512_fmadd_ps(w2, _mm512_set1_ps(x[4 * j + 2]), t);
      t = _mm512_fmadd_ps(w3, _mm512_set1_ps(x[4 * j + 3]), t);
      acc[j] = _mm512_fmadd_ps(t, sq, acc[j]);
    }
  }
  return _mm512_add_ps(_mm512_add_ps(_mm512_add_ps(acc[0], acc[1]), _mm512_add_ps(acc[2], acc[3])),
                       _mm512_add_ps(_mm512_add_ps(acc[4], acc[5]), _mm512_add_ps(acc[6], acc[7])));
}

// The whole K of a panel in `ks` splits, added in order (the reduce).
static inline __m512 e8s_gemv_dev(const uint8_t* pan, int nch, int ks, const float* x) {
  const int per = (nch + ks - 1) / ks;
  __m512 s = e8s_dot_dev(pan, nch, 0, std::min(nch, per), x);
  for (int k = 1; k < ks; ++k)
    s = _mm512_add_ps(s, e8s_dot_dev(pan, nch, k * per, std::min(nch, (k + 1) * per), x + (size_t)k * per * 128));
  return s;
}

// fp32 values rounded to bf16, ties to even (the device's cvt.rn.bf16.f32 of a finite value), as fp32 values
static inline __m512 bf16_rne_ps(__m512 v) {
  const __m512i u = _mm512_castps_si512(v);
  const __m512i odd = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
  const __m512i r = _mm512_add_epi32(u, _mm512_add_epi32(odd, _mm512_set1_epi32(0x7fff)));
  return _mm512_castsi512_ps(_mm512_and_si512(r, _mm512_set1_epi32((int)0xffff0000u)));
}

// bf16 values as fp32 (n a multiple of 16)
static inline void bf16_to_ps(const uint16_t* x, float* y, int n) {
  for (int k = 0; k < n; k += 16)
    _mm512_storeu_ps(y + k, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(x + k))), 16)));
}

}  // namespace xeno
