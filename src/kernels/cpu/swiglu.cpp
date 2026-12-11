// See swiglu.h. Compiled with -ffp-contract=off (CMakeLists.txt): every fused operation below is written as one.
#include "kernels/cpu/swiglu.h"
#include "kernels/cpu/ops.h"
#include <immintrin.h>
#include <algorithm>
#include <cmath>

namespace xeno {

namespace {

// glibc __exp2f_data (sysdeps/ieee754/flt-32/e_exp2f_data.c, N = 32): tab[i] = bits(2^(i/N)) − (i << 47)
alignas(64) const uint64_t kExp2fTab[32] = {
    0x3ff0000000000000, 0x3fefd9b0d3158574, 0x3fefb5586cf9890f, 0x3fef9301d0125b51, 0x3fef72b83c7d517b, 0x3fef54873168b9aa,
    0x3fef387a6e756238, 0x3fef1e9df51fdee1, 0x3fef06fe0a31b715, 0x3feef1a7373aa9cb, 0x3feedea64c123422, 0x3feece086061892d,
    0x3feebfdad5362a27, 0x3feeb42b569d4f82, 0x3feeab07dd485429, 0x3feea47eb03a5585, 0x3feea09e667f3bcd, 0x3fee9f75e8ec5f74,
    0x3feea11473eb0187, 0x3feea589994cce13, 0x3feeace5422aa0db, 0x3feeb737b0cdc5e5, 0x3feec49182a3f090, 0x3feed503b23e255d,
    0x3feee89f995ad3ad, 0x3feeff76f2fb5e47, 0x3fef199bdd85529c, 0x3fef3720dcef9069, 0x3fef5818dcfba487, 0x3fef7c97337b9b5f,
    0x3fefa4afa2a490da, 0x3fefd0765b6e4540,
};
constexpr double kInvLn2N = 0x1.71547652b82fep+5;  // 32 / ln 2
constexpr double kShift = 0x1.8p+52;
constexpr double kC0 = 0x1.c6af84b912394p-20, kC1 = 0x1.ebfce50fac4f3p-13, kC2 = 0x1.62e42ff0c52d6p-6;  // poly_scaled

// libm's expf for 8 floats. Its main path (top 12 bits of |x| below those of 88.0f) as the FMA build evaluates it:
//   t = fma(InvLn2N, x, Shift); k = bits(t); kd = t − Shift; r = fma(InvLn2N, x, −kd)
//   s = double(tab[k & 31] + (k << 47)); z = fma(C0, r, C1); y = fma(C2, r, 1); y = fma(z, r·r, y); return float(y·s)
inline __attribute__((always_inline)) __m256 expf8(__m256 x) {
  const __m512d xd = _mm512_cvtps_pd(x);
  const __m512d inv = _mm512_set1_pd(kInvLn2N), shift = _mm512_set1_pd(kShift);
  const __m512d t = _mm512_fmadd_pd(inv, xd, shift);
  const __m512i ki = _mm512_castpd_si512(t);
  const __m512d kd = _mm512_sub_pd(t, shift);
  const __m512d r = _mm512_fmsub_pd(inv, xd, kd);
  const __m512i tb = _mm512_i64gather_epi64(_mm512_and_si512(ki, _mm512_set1_epi64(31)), (const long long*)kExp2fTab, 8);
  const __m512d s = _mm512_castsi512_pd(_mm512_add_epi64(tb, _mm512_slli_epi64(ki, 47)));
  const __m512d z = _mm512_fmadd_pd(_mm512_set1_pd(kC0), r, _mm512_set1_pd(kC1));
  const __m512d r2 = _mm512_mul_pd(r, r);
  __m512d y = _mm512_fmadd_pd(_mm512_set1_pd(kC2), r, _mm512_set1_pd(1.0));
  y = _mm512_fmadd_pd(z, r2, y);
  __m256 res = _mm512_cvtpd_ps(_mm512_mul_pd(y, s));
  // |x| ≥ 88, inf, NaN: libm's range checks, overflow / underflow and denormal results
  const __m256i top = _mm256_and_si256(_mm256_srli_epi32(_mm256_castps_si256(x), 20), _mm256_set1_epi32(0x7ff));
  const __mmask8 sp = _mm256_cmpgt_epi32_mask(top, _mm256_set1_epi32(0x42a));
  if (__builtin_expect(sp != 0, 0)) {
    alignas(32) float xs[8], rs[8];
    _mm256_store_ps(xs, x);
    for (int i = 0; i < 8; ++i) rs[i] = (sp >> i) & 1 ? std::exp(xs[i]) : 0.f;
    res = _mm256_mask_load_ps(res, sp, rs);
  }
  return res;
}

inline __mmask8 lanes8(int n) { return n >= 8 ? (__mmask8)0xff : (__mmask8)((1u << n) - 1); }

}  // namespace

void expf_rows(const float* x, int n, float* y) {
  for (int i = 0; i < n; i += 8) {
    const __mmask8 k = lanes8(n - i);
    _mm256_mask_storeu_ps(y + i, k, expf8(_mm256_maskz_loadu_ps(k, x + i)));
  }
}

void swiglu_row_ref(const float* gate, const float* up, int n, float limit, float wt, float* h) {
  for (int r = 0; r < n; ++r) {
    float gt = gate[r], u = up[r];
    if (limit > 0) {
      u = std::clamp(u, -limit, limit);
      gt = std::min(gt, limit);
    }
    h[r] = silu(gt) * u * wt;
  }
}

void swiglu_row(const float* gate, const float* up, int n, float limit, float wt, float* h) {
  const __m256 vl = _mm256_set1_ps(limit), vnl = _mm256_set1_ps(-limit), one = _mm256_set1_ps(1.f), vw = _mm256_set1_ps(wt);
  const __m256 sign = _mm256_set1_ps(-0.f);
  for (int r = 0; r < n; r += 8) {
    const __mmask8 k = lanes8(n - r);
    __m256 gt = _mm256_maskz_loadu_ps(k, gate + r), u = _mm256_maskz_loadu_ps(k, up + r);
    if (limit > 0) {
      // std::clamp / std::min keep a NaN argument: max / min return their second operand when one is a NaN
      u = _mm256_min_ps(vl, _mm256_max_ps(vnl, u));
      gt = _mm256_min_ps(vl, gt);
    }
    const __m256 s = _mm256_div_ps(gt, _mm256_add_ps(one, expf8(_mm256_xor_ps(gt, sign))));  // silu: x / (1 + exp(−x))
    _mm256_mask_storeu_ps(h + r, k, _mm256_mul_ps(_mm256_mul_ps(s, u), vw));
  }
}

}  // namespace xeno
