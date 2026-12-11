// The LM head's int8 copy and its exactness bound (head_q8.h).
#include "kernels/cpu/head_q8.h"

#include <immintrin.h>

#include <cmath>
#include <cstring>
#include <vector>

#include "core/check.h"
#include "core/common.h"
#include "core/trace.h"
#include "kernels/cpu/gguf_quants.h"

namespace xeno {

namespace {

constexpr double kU = 1.0 / 16777216.0;  // 2^-24

// a non-negative double rounded up to float (+inf for NaN / inf)
float up(double v) {
  if (!(v >= 0) || !std::isfinite(v)) return INFINITY;
  float f = (float)v;
  if ((double)f < v) f = std::nextafter(f, INFINITY);
  return f;
}

// sqrt of a sum of squares accumulated in double, with a relative margin for the double rounding of the sum
float norm_up(double ss, int64_t n) { return up(std::sqrt(ss * (1.0 + 4.0 * (double)n * 1.1102230246251565e-16)) * (1.0 + 1e-15)); }

}  // namespace

size_t head_q8_bytes(int64_t N, int64_t K) {
  PackedMat m;
  m.fmt = WFmt::Q8B, m.N = N, m.K = K, m.Np = round_up<int64_t>(N, kPanel), m.Kp = round_up<int64_t>(K, kChunk);
  return m.panel_bytes() * (size_t)m.npanels();
}

void head_q8_build(const PackedMat& bf16, uint8_t* dst, const HeadQ8Norms& norms, PackedMat& out) {
  ZoneScoped;
  XENO_CHECK(bf16.fmt == WFmt::BF16 && bf16.K % 32 == 0, "head_q8_build: a BF16 matrix with K % 32 == 0 ({}, K {})",
             wfmt_name(bf16.fmt), bf16.K);
  const int64_t N = bf16.N, K = bf16.K;
  out = PackedMat{};
  out.fmt = WFmt::Q8B, out.N = N, out.K = K, out.Np = bf16.Np, out.Kp = bf16.Kp;
  out.data = dst;
  out.bytes = head_q8_bytes(N, K);
  const size_t pb = out.panel_bytes(), bb = 34;  // a GGUF Q8_0 block: fp16 d, 32 int8
  std::vector<float> w((size_t)kPanel * bf16.Kp);
  std::vector<uint8_t> rows((size_t)kPanel * (K / 32) * bb);
  for (int p = 0; p < bf16.npanels(); ++p) {
    PackedMat v = bf16;  // one panel as a matrix of its rows
    v.data = bf16.panel(p);
    v.N = std::min<int64_t>(kPanel, N - (int64_t)p * kPanel);
    v.Np = kPanel;
    if (v.N <= 0) break;
    unpack_to_f32(v, w.data());
    for (int64_t r = 0; r < v.N; ++r) {
      const float* x = w.data() + (size_t)r * K;
      uint8_t* row = rows.data() + (size_t)r * (K / 32) * bb;
      double sw = 0, sq = 0, sd = 0;
      for (int64_t g = 0; g < K / 32; ++g) {
        float amax = 0;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[g * 32 + i]));
        const uint16_t dh = f32_to_fp16(amax / 127.f);
        const float d = fp16_to_f32(dh);
        uint8_t* blk = row + (size_t)g * bb;
        memcpy(blk, &dh, 2);
        for (int i = 0; i < 32; ++i) {
          const float xv = x[g * 32 + i];
          int q = d > 0 ? (int)std::nearbyint(xv / d) : 0;
          q = std::max(-127, std::min(127, q));
          blk[2 + i] = (uint8_t)(int8_t)q;
          const double wq = (double)d * q;
          sw += (double)xv * xv, sq += wq * wq, sd += ((double)xv - wq) * ((double)xv - wq);
        }
      }
      const size_t i = (size_t)p * kPanel + r;
      norms.w[i] = norm_up(sw, K), norms.wq[i] = norm_up(sq, K), norms.dw[i] = norm_up(sd, K);
    }
    pack_gguf(WFmt::Q8B, dst + pb * (size_t)p, rows.data(), (K / 32) * bb, v.N, K);
  }
}

HeadQ8Act head_q8_act(const Act& a, const float* x, int m) {
  XENO_CHECK(a.q16 && a.s16, "head_q8_act: the Act has no int16 rows");
  const int16_t* q = a.q16 + (size_t)m * a.Kp;
  const float* s = a.s16 + (size_t)m * (a.Kp / 32);
  __m512d vx = _mm512_setzero_pd(), vq = vx, vd = vx;
  int64_t k = 0;
  for (; k + 8 <= a.K; k += 8) {  // (8 K never straddle a 32-K block)
    const __m512d xh = _mm512_mul_pd(_mm512_set1_pd((double)s[k >> 5]),
                                     _mm512_cvtepi32_pd(_mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(q + k)))));
    const __m512d xv = _mm512_cvtps_pd(_mm256_loadu_ps(x + k)), d = _mm512_sub_pd(xv, xh);
    vx = _mm512_fmadd_pd(xv, xv, vx), vq = _mm512_fmadd_pd(xh, xh, vq), vd = _mm512_fmadd_pd(d, d, vd);
  }
  double sx = _mm512_reduce_add_pd(vx), sq = _mm512_reduce_add_pd(vq), sd = _mm512_reduce_add_pd(vd);
  for (; k < a.K; ++k) {
    const double xh = (double)s[k / 32] * q[k], xv = x[k];
    sx += xv * xv, sq += xh * xh, sd += (xv - xh) * (xv - xh);
  }
  for (k = a.K; k < a.Kp; ++k) {  // the K padding (zero activations in the exact kernel)
    const double xh = (double)s[k / 32] * q[k];
    sq += xh * xh, sd += xh * xh;
  }
  return {norm_up(sx, a.Kp), norm_up(sq, a.Kp), norm_up(sd, a.Kp)};
}

float head_q8_bound(const HeadQ8Norms& n, int64_t r, const HeadQ8Act& x, int64_t Kp) {
  const double nb = (double)(Kp / 32);
  const double b = (double)n.dw[r] * x.x + (double)n.wq[r] * x.dx + (nb + 3) * kU * (double)n.wq[r] * x.xq +
                   ((double)Kp + 2) * kU * (double)n.w[r] * x.x;
  return up(b * (1.0 + 1e-6));
}

HeadQ8Coef head_q8_coef(const HeadQ8Act& x, int64_t Kp) {
  const double nb = (double)(Kp / 32), m = 1.0 + 1e-15;  // (m: the double rounding of the sums)
  return {x.x, up(((double)x.dx + (nb + 3) * kU * x.xq) * m), up(((double)Kp + 2) * kU * x.x * m)};
}

// B = fma(w, g, fma(wq, b, dw · a)): three roundings of non-negative terms, at most (1 − 2^-24)^3 under the exact
// value; times (1 + 2^-19) and rounded: >= T (1 + 2^-20), T the exact bound. B' = |a|·2^-21 + that, rounded:
// >= T + T·2^-21 + |a|·2^-22, more than T plus the rounding error of a ∓ B' (<= (|a| + B')·2^-24).
float head_q8_scan(const float* a, const HeadQ8Norms& n, int64_t r0, int64_t r1, const HeadQ8Coef& c, float* ub) {
  const __m512 va = _mm512_set1_ps(c.a), vb = _mm512_set1_ps(c.b), vg = _mm512_set1_ps(c.g);
  const __m512 mg = _mm512_set1_ps(1.f + 0x1p-19f), ea = _mm512_set1_ps(0x1p-21f);
  __m512 lb = _mm512_set1_ps(-INFINITY);
  __mmask16 bad = 0;
  for (int64_t r = r0; r < r1; r += 16) {
    const __mmask16 k = r1 - r >= 16 ? (__mmask16)0xffff : (__mmask16)((1u << (r1 - r)) - 1);
    const __m512 av = _mm512_maskz_loadu_ps(k, a + r);
    __m512 B = _mm512_mul_ps(_mm512_maskz_loadu_ps(k, n.dw + r), va);
    B = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(k, n.wq + r), vb, B);
    B = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(k, n.w + r), vg, B);
    B = _mm512_fmadd_ps(_mm512_abs_ps(av), ea, _mm512_mul_ps(B, mg));
    const __m512 lo = _mm512_sub_ps(av, B), hi = _mm512_add_ps(av, B);
    bad |= k & (_mm512_fpclass_ps_mask(lo, 0x99) | _mm512_fpclass_ps_mask(hi, 0x99));  // NaN, ±inf
    lb = _mm512_mask_max_ps(lb, k, lb, lo);
    *ub++ = _mm512_mask_reduce_max_ps(k, hi);
  }
  return bad ? NAN : _mm512_reduce_max_ps(lb);
}

}  // namespace xeno
