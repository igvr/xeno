// See route.h.
#include "kernels/cpu/route.h"

#include <immintrin.h>

#include <cmath>

#include "core/check.h"
#include "core/common.h"
#include "kernels/cpu/ops.h"

namespace xeno {

namespace {

// The approximation's error against the libm score: |a − sc| ≤ kRel · sc for every finite gate (test_route sweeps
// the float range and requires the measured maximum to stay under kRel / 4); the selection margin is kSafety times
// the bound a row needs (2 × the worst error among its scores).
constexpr float kRel = 2e-6f;
constexpr float kSafety = 16.f;

thread_local uint64_t t_fast = 0, t_ref = 0;

// ln(w) for w in [1, 2]: w = 2^e · m with m in (1/√2, √2], ln m = 2 atanh z, z = (m − 1) / (m + 1), |z| ≤ 0.172,
// odd series to z^9 (next term 2e-9 relative)
inline __m512 log_1_2(__m512 w) {
  const __m512 one = _mm512_set1_ps(1.f);
  __m512 m = _mm512_getmant_ps(w, _MM_MANT_NORM_1_2, _MM_MANT_SIGN_src);
  __m512 e = _mm512_getexp_ps(w);
  const __mmask16 big = _mm512_cmp_ps_mask(m, _mm512_set1_ps(1.41421356f), _CMP_GT_OQ);
  m = _mm512_mask_mul_ps(m, big, m, _mm512_set1_ps(0.5f));
  e = _mm512_mask_add_ps(e, big, e, one);
  const __m512 z = _mm512_div_ps(_mm512_sub_ps(m, one), _mm512_add_ps(m, one));
  const __m512 z2 = _mm512_mul_ps(z, z);
  __m512 p = _mm512_set1_ps(1.f / 9.f);
  p = _mm512_fmadd_ps(p, z2, _mm512_set1_ps(1.f / 7.f));
  p = _mm512_fmadd_ps(p, z2, _mm512_set1_ps(1.f / 5.f));
  p = _mm512_fmadd_ps(p, z2, _mm512_set1_ps(1.f / 3.f));
  p = _mm512_fmadd_ps(p, z2, one);
  return _mm512_fmadd_ps(e, _mm512_set1_ps(0.693147180559945f), _mm512_mul_ps(_mm512_add_ps(z, z), p));
}

// sqrt(softplus(x)) ≈ sqrt(max(x, 0) + log1p(exp(−|x|))); log1p(u) = ln(1 + u) · u / ((1 + u) − 1) keeps the
// relative accuracy for small u (u itself where 1 + u rounds to 1)
inline __m512 sqrt_softplus(__m512 x) {
  const __m512 one = _mm512_set1_ps(1.f), zero = _mm512_setzero_ps();
  const __m512 ax = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(x), _mm512_set1_epi32(0x7fffffff)));
  const __m512 u = exp512(_mm512_sub_ps(zero, ax));
  const __m512 w = _mm512_add_ps(one, u), d = _mm512_sub_ps(w, one);
  __m512 l = _mm512_mul_ps(log_1_2(w), _mm512_div_ps(u, d));
  l = _mm512_mask_mov_ps(l, _mm512_cmp_ps_mask(d, zero, _CMP_EQ_OQ), u);
  return _mm512_sqrt_ps(_mm512_add_ps(_mm512_max_ps(x, zero), l));  // max(x, 0): a NaN gate stays a NaN
}

// the k-th largest of v[0, n) with multiplicity (1 ≤ k ≤ 16, k ≤ n, no NaN): a descending insertion list
inline float kth_largest(const float* v, int n, int k) {
  float best[16];
  int nb = 0;
  for (int i = 0; i < n; ++i) {
    const float x = v[i];
    if (nb == k && !(x > best[k - 1])) continue;
    int j = nb < k ? nb : k - 1;
    while (j > 0 && x > best[j - 1]) { best[j] = best[j - 1]; --j; }
    best[j] = x;
    if (nb < k) ++nb;
  }
  return best[k - 1];
}

// the k-th largest of the 16 lanes of v with multiplicity (1 ≤ k ≤ 16, no NaN): the least lane that fewer than k
// lanes exceed (each lane's count of greater lanes over the 15 rotations)
inline float kth_largest16(__m512 v, int k) {
  const __m512i vi = _mm512_castps_si512(v), one = _mm512_set1_epi32(1);
  __m512i gt = _mm512_setzero_si512();
#pragma GCC unroll 15
  for (int r = 1; r < 16; ++r) {
    const __m512 o = _mm512_castsi512_ps(_mm512_alignr_epi32(vi, vi, r));
    gt = _mm512_mask_add_epi32(gt, _mm512_cmp_ps_mask(o, v, _CMP_GT_OQ), gt, one);
  }
  const __mmask16 in = _mm512_cmp_epi32_mask(gt, _mm512_set1_epi32(k), _MM_CMPINT_LT);
  return _mm512_mask_reduce_min_ps(in, v);
}

inline __mmask16 lanes(int n) { return n >= 16 ? (__mmask16)0xffff : (__mmask16)((1u << n) - 1); }

}  // namespace

float route_score(float g, float temp) { return std::sqrt(softplus(temp == 1.f ? g : g / temp)); }

void route_scores_ref(const float* g, const float* bias, int E, float temp, float* sc, float* biased) {
  for (int e = 0; e < E; ++e) {
    sc[e] = route_score(g[e], temp);
    biased[e] = sc[e] + (bias ? bias[e] : 0.f);
  }
}

void route_topk_ref(const float* g, const float* bias, int E, int k, float temp, int32_t* idx, float* sc_sel) {
  float sc[kRouteMaxE], biased[kRouteMaxE];
  route_scores_ref(g, bias, E, temp, sc, biased);
  topk_indices(biased, E, k, idx);
  for (int j = 0; j < k; ++j) sc_sel[j] = sc[idx[j]];
}

void route_scores_approx(const float* g, int E, float temp, float* sc) {
  const __m512 vt = _mm512_set1_ps(temp);
  for (int e = 0; e < E; e += 16) {
    const __mmask16 mk = lanes(E - e);
    __m512 x = _mm512_maskz_loadu_ps(mk, g + e);
    if (temp != 1.f) x = _mm512_div_ps(x, vt);  // the reference's quotient (a reciprocal multiply is 1 ulp of x off:
                                                // 4e-6 of the score at x = -65)
    _mm512_mask_storeu_ps(sc + e, mk, sqrt_softplus(x));
  }
}

void route_topk_counts(uint64_t& fast, uint64_t& ref) {
  fast = t_fast;
  ref = t_ref;
}

void route_topk(const float* g, const float* bias, int E, int k, float temp, int32_t* idx, float* sc_sel) {
  XENO_CHECK(E >= 1 && E <= kRouteMaxE && k >= 1 && k <= E && k <= 64, "route_topk: {} experts top-{}", E, k);
  if (E < 32 || 2 * k > E) {  // nothing to cull
    ++t_ref;
    return route_topk_ref(g, bias, E, k, temp, idx, sc_sel);
  }
  // approximate biased scores; dead lanes of the last vector at -inf (never candidates)
  alignas(64) float ab[kRouteMaxE + 16];
  const __m512 vt = _mm512_set1_ps(temp), ninf = _mm512_set1_ps(-INFINITY);
  __m512 amax = _mm512_setzero_ps(), vmax = ninf;
  __mmask16 bad = 0;  // a NaN or infinite approximate score: the bound says nothing
  for (int e = 0; e < E; e += 16) {
    const __mmask16 mk = lanes(E - e);
    __m512 x = _mm512_maskz_loadu_ps(mk, g + e);
    if (temp != 1.f) x = _mm512_div_ps(x, vt);
    const __m512 a = sqrt_softplus(x);
    amax = _mm512_mask_max_ps(amax, mk, amax, a);
    const __m512 v = _mm512_mask_mov_ps(ninf, mk, bias ? _mm512_add_ps(a, _mm512_maskz_loadu_ps(mk, bias + e)) : a);
    // finite ⇔ v − v == 0 (NaN and ±inf give NaN)
    bad |= _mm512_mask_cmp_ps_mask(mk, _mm512_sub_ps(v, v), _mm512_setzero_ps(), _CMP_NEQ_UQ);
    vmax = _mm512_max_ps(vmax, v);
    _mm512_store_ps(ab + e, v);
  }
  if (bad) {
    ++t_ref;
    return route_topk_ref(g, bias, E, k, temp, idx, sc_sel);
  }
  // tau, the k-th largest approximate score (with multiplicity). The lanes' maxima are 16 distinct entries (E ≥ 32:
  // every lane holds live ones), so their k-th largest lb is at most tau, and the entries ≥ lb — a few more than k —
  // hold every entry ≥ tau: tau is their k-th largest.
  float tau;
  if (k <= 16) {
    alignas(64) float sel[kRouteMaxE + 32];
    const __m512 vlb = _mm512_set1_ps(kth_largest16(vmax, k));
    int n1 = 0;
    for (int e = 0; e < E; e += 16) {  // (branch-free as the candidates below)
      const __m512 v = _mm512_load_ps(ab + e);
      const __mmask16 m = _mm512_cmp_ps_mask(v, vlb, _CMP_GE_OQ);
      _mm512_storeu_ps(sel + n1, _mm512_maskz_compress_ps(m, v));
      n1 += __builtin_popcount(m);
    }
    if (n1 <= 16) {
      for (int i = n1; i < 16; ++i) sel[i] = -INFINITY;  // (k ≤ n1: the padding is never the k-th)
      tau = kth_largest16(_mm512_loadu_ps(sel), k);
    } else {
      tau = kth_largest(sel, n1, k);
    }
  } else {
    int32_t tmp[64];
    topk_indices(ab, E, k, tmp);
    tau = ab[tmp[k - 1]];
  }
  const float err = kRel * _mm512_reduce_max_ps(amax) + 3e-7f * std::fabs(tau) + 1e-30f;
  const float thr = tau - kSafety * 2.f * err;
  // candidates, in index order
  // (branch-free: a register compress and a whole-vector store per 16 experts, the next store overwriting the tail)
  alignas(64) int32_t cand[kRouteMaxCand + 32];
  int nc = 0;
  const __m512 vthr = _mm512_set1_ps(thr);
  __m512i ids = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
  const __m512i step = _mm512_set1_epi32(16);
  for (int e = 0; e < E; e += 16, ids = _mm512_add_epi32(ids, step)) {
    const __mmask16 m = _mm512_cmp_ps_mask(_mm512_load_ps(ab + e), vthr, _CMP_GE_OQ);
    _mm512_storeu_si512(cand + nc, _mm512_maskz_compress_epi32(m, ids));
    nc += __builtin_popcount(m);
    if (nc > kRouteMaxCand) break;
  }
  if (nc > kRouteMaxCand || nc < k) {  // a row of near-ties (nc < k cannot happen: tau has k scores at or above it)
    ++t_ref;
    return route_topk_ref(g, bias, E, k, temp, idx, sc_sel);
  }
  // exact scores of the candidates, the reference's order among them (their positions ascend with the expert index,
  // so topk_indices' tie rule — the earlier index wins — is the reference's)
  float sc[kRouteMaxCand], bv[kRouteMaxCand];
  for (int i = 0; i < nc; ++i) {
    const int e = cand[i];
    sc[i] = route_score(g[e], temp);
    bv[i] = sc[i] + (bias ? bias[e] : 0.f);
  }
  int32_t pos[64];
  topk_indices(bv, nc, k, pos);
  for (int j = 0; j < k; ++j) {
    idx[j] = cand[pos[j]];
    sc_sel[j] = sc[pos[j]];
  }
  ++t_fast;
}

}  // namespace xeno
