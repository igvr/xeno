// Vocabulary-sized vector primitives (vocab.h).
#include "kernels/cpu/vocab.h"

#include <immintrin.h>

#include <cmath>
#include <limits>

#include "kernels/cpu/ops.h"

namespace xeno {

namespace {
inline __mmask16 tail_mask(int rem) { return rem >= 16 ? 0xffff : (__mmask16)((1u << rem) - 1); }
// double accumulation of 16 fp32 lanes under a mask
inline void acc_f64(__m512d& lo, __m512d& hi, __m512 v, __mmask16 m) {
  lo = _mm512_mask_add_pd(lo, (__mmask8)m, lo, _mm512_cvtps_pd(_mm512_castps512_ps256(v)));
  hi = _mm512_mask_add_pd(hi, (__mmask8)(m >> 8), hi, _mm512_cvtps_pd(_mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v), 1))));
}
}  // namespace

int argmax_f32(const float* x, int n) {
  if (n <= 0) return -1;
  __m512 best = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
  __m512i bidx = _mm512_set1_epi32(0);
  __m512i idx = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
  const __m512i step = _mm512_set1_epi32(16);
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    const __m512 v = _mm512_loadu_ps(x + i);
    const __mmask16 gt = _mm512_cmp_ps_mask(v, best, _CMP_GT_OQ);  // strict: the first occurrence per lane stays
    best = _mm512_mask_mov_ps(best, gt, v);
    bidx = _mm512_mask_mov_epi32(bidx, gt, idx);
    idx = _mm512_add_epi32(idx, step);
  }
  if (i < n) {
    const __mmask16 m = tail_mask(n - i);
    const __m512 v = _mm512_mask_loadu_ps(_mm512_set1_ps(-std::numeric_limits<float>::infinity()), m, x + i);
    const __mmask16 gt = _mm512_mask_cmp_ps_mask(m, v, best, _CMP_GT_OQ);
    best = _mm512_mask_mov_ps(best, gt, v);
    bidx = _mm512_mask_mov_epi32(bidx, gt, idx);
  }
  // lanes: the maximal value, then the smallest index among the lanes holding it
  const float mx = _mm512_reduce_max_ps(best);
  const __mmask16 eq = _mm512_cmp_ps_mask(best, _mm512_set1_ps(mx), _CMP_EQ_OQ);
  if (!eq) {  // every element -inf (or NaN): first index, like std::max_element
    return 0;
  }
  const __m512i cand = _mm512_mask_mov_epi32(_mm512_set1_epi32(0x7fffffff), eq, bidx);
  return _mm512_reduce_min_epi32(cand);
}

float max_f32(const float* x, int n) {
  __m512 best = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
  int i = 0;
  for (; i + 16 <= n; i += 16) best = _mm512_max_ps(best, _mm512_loadu_ps(x + i));
  if (i < n) best = _mm512_mask_max_ps(best, tail_mask(n - i), best, _mm512_maskz_loadu_ps(tail_mask(n - i), x + i));
  return _mm512_reduce_max_ps(best);
}

double exp_shift_to(const float* x, int n, float mx, float inv_t, float* out) {
  const __m512 vmx = _mm512_set1_ps(mx), vt = _mm512_set1_ps(inv_t);
  __m512d lo = _mm512_setzero_pd(), hi = _mm512_setzero_pd();
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    const __m512 e = exp512(_mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(x + i), vmx), vt));
    _mm512_storeu_ps(out + i, e);
    acc_f64(lo, hi, e, 0xffff);
  }
  if (i < n) {
    const __mmask16 m = tail_mask(n - i);
    const __m512 e = exp512(_mm512_mul_ps(_mm512_sub_ps(_mm512_maskz_loadu_ps(m, x + i), vmx), vt));
    _mm512_mask_storeu_ps(out + i, m, e);
    acc_f64(lo, hi, e, m);
  }
  return _mm512_reduce_add_pd(_mm512_add_pd(lo, hi));
}

double exp_shift_inplace(float* x, int n, float mx, float inv_t) { return exp_shift_to(x, n, mx, inv_t, x); }

double exp_shift_sum(const float* x, int n, float mx, float inv_t) {
  const __m512 vmx = _mm512_set1_ps(mx), vt = _mm512_set1_ps(inv_t);
  __m512d lo = _mm512_setzero_pd(), hi = _mm512_setzero_pd();
  int i = 0;
  for (; i + 16 <= n; i += 16)
    acc_f64(lo, hi, exp512(_mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(x + i), vmx), vt)), 0xffff);
  if (i < n) {
    const __mmask16 m = tail_mask(n - i);
    acc_f64(lo, hi, exp512(_mm512_mul_ps(_mm512_sub_ps(_mm512_maskz_loadu_ps(m, x + i), vmx), vt)), m);
  }
  return _mm512_reduce_add_pd(_mm512_add_pd(lo, hi));
}

double sum_f64(const float* x, int n) {
  __m512d lo = _mm512_setzero_pd(), hi = _mm512_setzero_pd();
  int i = 0;
  for (; i + 16 <= n; i += 16) acc_f64(lo, hi, _mm512_loadu_ps(x + i), 0xffff);
  if (i < n) acc_f64(lo, hi, _mm512_maskz_loadu_ps(tail_mask(n - i), x + i), tail_mask(n - i));
  return _mm512_reduce_add_pd(_mm512_add_pd(lo, hi));
}

void div_f64_masked(const float* x, int n, double tot, float floor, float* out) {
  const __m512d vt = _mm512_set1_pd(tot);
  const __m512 vf = _mm512_set1_ps(floor);
  for (int i = 0; i < n; i += 16) {
    const __mmask16 m = tail_mask(n - i);
    const __m512 v = _mm512_maskz_loadu_ps(m, x + i);
    const __mmask16 keep = _mm512_mask_cmp_ps_mask(m, v, vf, _CMP_GE_OQ);
    const __m256 lo = _mm512_cvtpd_ps(_mm512_div_pd(_mm512_cvtps_pd(_mm512_castps512_ps256(v)), vt));
    const __m256 hi = _mm512_cvtpd_ps(_mm512_div_pd(_mm512_cvtps_pd(_mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v), 1))), vt));
    const __m512 r = _mm512_insertf32x8(_mm512_castps256_ps512(lo), hi, 1);
    _mm512_mask_storeu_ps(out + i, m, _mm512_maskz_mov_ps(keep, r));
  }
}

namespace {
// (float)((double)v / t) per lane
inline __m512 div16_f64(__m512 v, __m512d t) {
  const __m256 lo = _mm512_cvtpd_ps(_mm512_div_pd(_mm512_cvtps_pd(_mm512_castps512_ps256(v)), t));
  const __m256 hi = _mm512_cvtpd_ps(_mm512_div_pd(_mm512_cvtps_pd(_mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v), 1))), t));
  return _mm512_insertf32x8(_mm512_castps256_ps512(lo), hi, 1);
}
}  // namespace

void residual_f64(const float* x, int n, double tot, float floor, const float* qw, double qtot, float* out, float ps) {
  const __m512d vt = _mm512_set1_pd(tot), vq = _mm512_set1_pd(qtot);
  const __m512 vs = _mm512_set1_ps(ps);
  const __m512 vf = _mm512_set1_ps(floor), z = _mm512_setzero_ps();
  for (int i = 0; i < n; i += 16) {
    const __mmask16 m = tail_mask(n - i);
    const __m512 v = _mm512_maskz_loadu_ps(m, x + i);
    const __mmask16 keep = _mm512_mask_cmp_ps_mask(m, v, vf, _CMP_GE_OQ);
    const __m512 p = _mm512_mul_ps(_mm512_maskz_mov_ps(keep, div16_f64(v, vt)), vs);  // (ps = 1: p's bits)
    const __m512 q = qw ? div16_f64(_mm512_maskz_loadu_ps(m, qw + i), vq) : z;
    _mm512_mask_storeu_ps(out + i, m, _mm512_max_ps(_mm512_sub_ps(p, q), z));  // NaN, -0 → 0 as std::max(0.f, x)
  }
}

int scan_first_ge(const float* p, int n, double r, double& acc, int& last) {
  // 16-entry blocks whose sum is exactly 0 hold only zeros (non-negative inputs) and are skipped; the others are
  // accumulated entry by entry in double — the same arithmetic as a scalar loop.
  last = -1;
  int i = 0;
  for (; i < n; i += 16) {
    const __mmask16 m = tail_mask(n - i);
    const __m512 v = _mm512_maskz_loadu_ps(m, p + i);
    const __mmask16 nz = _mm512_mask_cmp_ps_mask(m, v, _mm512_setzero_ps(), _CMP_GT_OQ);
    if (!nz) continue;
    const int e = i + 16 < n ? i + 16 : n;
    for (int j = i; j < e; ++j) {
      if (p[j] <= 0.f) continue;
      acc += p[j];
      last = j;
      if (acc >= r) return j;
    }
  }
  return -1;
}

void ladder_pass(const float* x, int n, float floor, const float* tau, int nt, double* mass, int64_t* cnt) {
  constexpr int kMax = 16;
  if (nt > kMax) nt = kMax;
  __m512 m32[kMax];
  __m512i c32[kMax];
  __m512 vtau[kMax];
  for (int j = 0; j < nt; ++j) {
    m32[j] = _mm512_setzero_ps();
    c32[j] = _mm512_setzero_si512();
    vtau[j] = _mm512_set1_ps(tau[j]);
  }
  const __m512 vf = _mm512_set1_ps(floor);
  const __m512i one = _mm512_set1_epi32(1);
  for (int i = 0; i < n; i += 16) {
    const __mmask16 m = tail_mask(n - i);
    const __m512 v = _mm512_maskz_loadu_ps(m, x + i);
    const __mmask16 c = _mm512_mask_cmp_ps_mask(m, v, vf, _CMP_GE_OQ);
    if (!c) continue;
    for (int j = 0; j < nt; ++j) {
      const __mmask16 k = _mm512_mask_cmp_ps_mask(c, v, vtau[j], _CMP_GE_OQ);
      if (!k) continue;  // tau descending: the sets grow with j
      if (mass) m32[j] = _mm512_mask_add_ps(m32[j], k, m32[j], v);
      if (cnt) c32[j] = _mm512_mask_add_epi32(c32[j], k, c32[j], one);
    }
  }
  for (int j = 0; j < nt; ++j) {
    if (mass) mass[j] = _mm512_reduce_add_ps(m32[j]);
    if (cnt) cnt[j] = _mm512_reduce_add_epi32(c32[j]);
  }
}

int boundary_pass(const float* x, int n, float floor, float lo, float hi, int32_t* idx, double& mass_hi, int64_t& cnt_hi) {
  const __m512 vf = _mm512_set1_ps(floor), vlo = _mm512_set1_ps(lo), vhi = _mm512_set1_ps(hi);
  __m512d alo = _mm512_setzero_pd(), ahi = _mm512_setzero_pd();
  __m512i cv = _mm512_setzero_si512();
  __m512i iv = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
  const __m512i step = _mm512_set1_epi32(16), one = _mm512_set1_epi32(1);
  int cnt = 0;
  for (int i = 0; i < n; i += 16, iv = _mm512_add_epi32(iv, step)) {
    const __mmask16 m = tail_mask(n - i);
    const __m512 v = _mm512_maskz_loadu_ps(m, x + i);
    const __mmask16 c = _mm512_mask_cmp_ps_mask(m, v, vf, _CMP_GE_OQ);
    if (!c) continue;
    const __mmask16 up = _mm512_mask_cmp_ps_mask(c, v, vhi, _CMP_GE_OQ);
    if (up) {
      acc_f64(alo, ahi, v, up);
      cv = _mm512_mask_add_epi32(cv, up, cv, one);
    }
    const __mmask16 mid = _mm512_mask_cmp_ps_mask((__mmask16)(c & ~up), v, vlo, _CMP_GE_OQ);
    if (mid) {
      _mm512_mask_storeu_epi32(idx + cnt, tail_mask(__builtin_popcount(mid)), _mm512_maskz_compress_epi32(mid, iv));
      cnt += __builtin_popcount(mid);
    }
  }
  mass_hi = _mm512_reduce_add_pd(_mm512_add_pd(alo, ahi));
  cnt_hi = _mm512_reduce_add_epi32(cv);
  return cnt;
}

}  // namespace xeno
