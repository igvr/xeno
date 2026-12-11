// See hc_ops.h. This file is compiled with -ffp-contract=off (CMakeLists.txt): the products below must stay
// separately rounded multiplies, as in the scalar definitions.
#include "kernels/cpu/hc_ops.h"

#include <immintrin.h>

#include "core/check.h"
#include "core/common.h"

namespace xeno {

float sum_sq(const float* x, int n);  // ops.h (not included: its inline functions keep the other files' flags)

namespace {

// one column group of hc_post: `mk` selects the live lanes (a full group: 0xffff). vpre != nullptr: also the
// pre-mix of the updated streams into y (hc_post_premix_dims). Store = false: y alone, the streams are not written.
template <int H, bool Store = true>
inline void post_group(float* xh, int64_t D, const __m512* vpost, const __m512* vcomb, const float* out, const float* out2,
                       const __m512* vpre, float* y, int d, __mmask16 mk) {
  __m512 x[H], r[H];
  for (int j = 0; j < H; ++j) x[j] = _mm512_maskz_loadu_ps(mk, xh + j * D + d);
  const __m512 o = _mm512_add_ps(_mm512_maskz_loadu_ps(mk, out + d),
                                 out2 ? _mm512_maskz_loadu_ps(mk, out2 + d) : _mm512_setzero_ps());
  for (int k = 0; k < H; ++k) {
    __m512 v = _mm512_mul_ps(vpost[k], o);
    for (int j = 0; j < H; ++j) v = _mm512_add_ps(v, _mm512_mul_ps(vcomb[j * H + k], x[j]));
    r[k] = v;
  }
  if (Store)
    for (int k = 0; k < H; ++k) _mm512_mask_storeu_ps(xh + k * D + d, mk, r[k]);
  if (vpre) {
    __m512 v = _mm512_setzero_ps();
    for (int h = 0; h < H; ++h) v = _mm512_add_ps(v, _mm512_mul_ps(vpre[h], r[h]));
    _mm512_mask_storeu_ps(y + d, mk, v);
  }
}

template <int H, bool Store = true>
void post_dims(float* xh, int64_t D, const float* post, const float* comb, const float* out, const float* out2,
               const float* pre, float* y, int d0, int d1) {
  __m512 vpost[H], vcomb[H * H], vp[H];
  for (int k = 0; k < H; ++k) vpost[k] = _mm512_set1_ps(post[k]);
  for (int i = 0; i < H * H; ++i) vcomb[i] = _mm512_set1_ps(comb[i]);
  if (pre)
    for (int h = 0; h < H; ++h) vp[h] = _mm512_set1_ps(pre[h]);
  const __m512* vpre = pre ? vp : nullptr;
  int d = d0;
  for (; d + 16 <= d1; d += 16) post_group<H, Store>(xh, D, vpost, vcomb, out, out2, vpre, y, d, 0xffff);
  if (d < d1) post_group<H, Store>(xh, D, vpost, vcomb, out, out2, vpre, y, d, (__mmask16)((1u << (d1 - d)) - 1));
}

template <int H>
void premix_dims(const float* xh, int64_t D, const float* pre, float* y, int d0, int d1) {
  __m512 vp[H];
  for (int h = 0; h < H; ++h) vp[h] = _mm512_set1_ps(pre[h]);
  auto group = [&](int d, __mmask16 mk) {
    __m512 v = _mm512_setzero_ps();
    for (int h = 0; h < H; ++h) v = _mm512_add_ps(v, _mm512_mul_ps(vp[h], _mm512_maskz_loadu_ps(mk, xh + h * D + d)));
    _mm512_mask_storeu_ps(y + d, mk, v);
  };
  int d = d0;
  for (; d + 16 <= d1; d += 16) group(d, 0xffff);
  if (d < d1) group(d, (__mmask16)((1u << (d1 - d)) - 1));
}

}  // namespace

void hc_post_dims(float* xh, int64_t D, int H, const float* post, const float* comb, const float* out, const float* out2,
                  int d0, int d1) {
  XENO_CHECK(H >= 1 && H <= 16, "hc_post_dims: {} streams", H);
  if (H == 4) return post_dims<4>(xh, D, post, comb, out, out2, nullptr, nullptr, d0, d1);
  // other stream counts: the scalar definition (no model in the tree uses one)
  for (int d = d0; d < d1; ++d) {
    float x[16], r[16];
    for (int j = 0; j < H; ++j) x[j] = xh[j * D + d];
    const float o = out[d] + (out2 ? out2[d] : 0.f);
    for (int k = 0; k < H; ++k) {
      float v = post[k] * o;
      for (int j = 0; j < H; ++j) v += comb[j * H + k] * x[j];
      r[k] = v;
    }
    for (int k = 0; k < H; ++k) xh[k * D + d] = r[k];
  }
}

void hc_post_premix_dims(float* xh, int64_t D, int H, const float* post, const float* comb, const float* out,
                         const float* out2, const float* pre, float* y, int d0, int d1) {
  XENO_CHECK(H >= 1 && H <= 16, "hc_post_premix_dims: {} streams", H);
  if (H == 4) return post_dims<4>(xh, D, post, comb, out, out2, pre, y, d0, d1);
  hc_post_dims(xh, D, H, post, comb, out, out2, d0, d1);
  hc_premix_dims(xh, D, H, pre, y, d0, d1);
}

void hc_post_premix_peek_dims(const float* xh, int64_t D, int H, const float* post, const float* comb, const float* out,
                              const float* out2, const float* pre, float* y, int d0, int d1) {
  XENO_CHECK(H >= 1 && H <= 16, "hc_post_premix_peek_dims: {} streams", H);
  if (H == 4) return post_dims<4, false>(const_cast<float*>(xh), D, post, comb, out, out2, pre, y, d0, d1);
  for (int d = d0; d < d1; ++d) {
    float x[16], r[16];
    for (int j = 0; j < H; ++j) x[j] = xh[j * D + d];
    const float o = out[d] + (out2 ? out2[d] : 0.f);
    for (int k = 0; k < H; ++k) {
      float v = post[k] * o;
      for (int j = 0; j < H; ++j) v += comb[j * H + k] * x[j];
      r[k] = v;
    }
    float v = 0;
    for (int h = 0; h < H; ++h) v += pre[h] * r[h];
    y[d] = v;
  }
}

void hc_premix_dims(const float* xh, int64_t D, int H, const float* pre, float* y, int d0, int d1) {
  if (H == 4) return premix_dims<4>(xh, D, pre, y, d0, d1);
  for (int d = d0; d < d1; ++d) {
    float v = 0;
    for (int h = 0; h < H; ++h) v += pre[h] * xh[h * D + d];
    y[d] = v;
  }
}

float hc_premix_sum_sq(const float* xh, int64_t D, int H, const float* pre, float* y) {
  if (H != 4 || D % 16) {
    hc_premix_dims(xh, D, H, pre, y, 0, (int)D);
    return sum_sq(y, (int)D);
  }
  __m512 vp[4], acc = _mm512_setzero_ps();
  for (int h = 0; h < 4; ++h) vp[h] = _mm512_set1_ps(pre[h]);
  for (int64_t d = 0; d < D; d += 16) {
    __m512 v = _mm512_setzero_ps();
    for (int h = 0; h < 4; ++h) v = _mm512_add_ps(v, _mm512_mul_ps(vp[h], _mm512_loadu_ps(xh + h * D + d)));
    _mm512_storeu_ps(y + d, v);
    acc = _mm512_fmadd_ps(v, v, acc);  // (fused, as in sum_sq)
  }
  return _mm512_reduce_add_ps(acc);
}

void hc_sinkhorn(float* comb, int H, int iters, float eps) {
  if (H != 4) {
    auto colnorm = [&] {
      for (int k = 0; k < H; ++k) {
        float cs = 0;
        for (int j = 0; j < H; ++j) cs += comb[j * H + k];
        for (int j = 0; j < H; ++j) comb[j * H + k] /= (cs + eps);
      }
    };
    auto rownorm = [&] {
      for (int j = 0; j < H; ++j) {
        float rsum = 0;
        for (int k = 0; k < H; ++k) rsum += comb[j * H + k];
        for (int k = 0; k < H; ++k) comb[j * H + k] /= (rsum + eps);
      }
    };
    colnorm();
    for (int it = 0; it < iters - 1; ++it) { rownorm(); colnorm(); }
    return;
  }
  // a[i] = line i of the matrix; a "line" is a row (lanes = columns) or, after a transpose, a column (lanes = rows).
  // Normalising across the lines — each lane's sum over the four lines in line order, from 0.f — is the column
  // normalisation in row form and the row normalisation in column form: the scalar loops' sums and quotients.
  __m128 a[4];
  for (int j = 0; j < 4; ++j) a[j] = _mm_loadu_ps(comb + 4 * j);
  const __m128 ve = _mm_set1_ps(eps);
  auto norm = [&] {
    __m128 s = _mm_setzero_ps();
    for (int j = 0; j < 4; ++j) s = _mm_add_ps(s, a[j]);
    s = _mm_add_ps(s, ve);
    for (int j = 0; j < 4; ++j) a[j] = _mm_div_ps(a[j], s);
  };
  norm();  // columns (row form)
  for (int it = 0; it < iters - 1; ++it) {
    _MM_TRANSPOSE4_PS(a[0], a[1], a[2], a[3]);
    norm();  // rows (column form)
    _MM_TRANSPOSE4_PS(a[0], a[1], a[2], a[3]);
    norm();  // columns
  }
  for (int j = 0; j < 4; ++j) _mm_storeu_ps(comb + 4 * j, a[j]);
}

}  // namespace xeno
