// Small numeric ops of the CPU model (ops.h): RMSNorm, rotary embedding and its position window, Walsh–Hadamard
// transform, top-k, dot products.
#include "kernels/cpu/ops.h"

#include <immintrin.h>

#include <algorithm>
#include <cstring>
#include <numeric>
#include <vector>

#include "core/check.h"

namespace xeno {

float sum_sq(const float* x, int n) {
  __m512 acc = _mm512_setzero_ps();
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    __m512 v = _mm512_loadu_ps(x + i);
    acc = _mm512_fmadd_ps(v, v, acc);
  }
  float s = _mm512_reduce_add_ps(acc);
  for (; i < n; ++i) s += x[i] * x[i];
  return s;
}

float rms_scale_ss(float ss, int n, float eps) { return 1.f / std::sqrt(ss / n + eps); }
float rms_scale(const float* x, int n, float eps) { return rms_scale_ss(sum_sq(x, n), n, eps); }

void rms_apply(const float* x, const float* w, float* y, float r, int i0, int i1) {
  if (w)
    for (int i = i0; i < i1; ++i) y[i] = x[i] * r * w[i];
  else
    for (int i = i0; i < i1; ++i) y[i] = x[i] * r;
}

void rmsnorm(const float* x, const float* w, float* y, int n, float eps) { rms_apply(x, w, y, rms_scale(x, n, eps), 0, n); }

void rope_interleaved(float* x, const float* cs, int n, bool inverse) {
  for (int i = 0; i < n / 2; ++i) {
    float c = cs[2 * i], s = inverse ? -cs[2 * i + 1] : cs[2 * i + 1];
    float a = x[2 * i], b = x[2 * i + 1];
    x[2 * i] = a * c - b * s;
    x[2 * i + 1] = a * s + b * c;
  }
}

// n = 16·NR held in NR zmm. Same stages, same pairing, same order as the scalar loop, so bit-identical: in-lane stages
// h = 1, 2, 4, 8 are a permute to the partner + fmadd(v, ±1, partner) (×±1 is exact, one rounding = a+b / a−b),
// stages h ≥ 16 are add/sub between registers; the scale is a separate multiply, as in the scalar loop.
template <int NR>
static void hadamard_zmm(float* x, float scale) {
  __m512 v[NR];
  for (int r = 0; r < NR; ++r) v[r] = _mm512_loadu_ps(x + 16 * r);
  const __m512 s1 = _mm512_castsi512_ps(_mm512_set1_epi64(0xBF8000003F800000ll));  // +1 -1
  const __m512 s2 = _mm512_castsi512_ps(_mm512_set_epi32(0xBF800000, 0xBF800000, 0x3F800000, 0x3F800000, 0xBF800000, 0xBF800000,
                                                         0x3F800000, 0x3F800000, 0xBF800000, 0xBF800000, 0x3F800000, 0x3F800000,
                                                         0xBF800000, 0xBF800000, 0x3F800000, 0x3F800000));
  const __m512 s4 = _mm512_mask_blend_ps(0xF0F0, _mm512_set1_ps(1.f), _mm512_set1_ps(-1.f));
  const __m512 s8 = _mm512_mask_blend_ps(0xFF00, _mm512_set1_ps(1.f), _mm512_set1_ps(-1.f));
  for (int r = 0; r < NR; ++r) v[r] = _mm512_fmadd_ps(v[r], s1, _mm512_permute_ps(v[r], 0xB1));
  for (int r = 0; r < NR; ++r) v[r] = _mm512_fmadd_ps(v[r], s2, _mm512_permute_ps(v[r], 0x4E));
  for (int r = 0; r < NR; ++r) v[r] = _mm512_fmadd_ps(v[r], s4, _mm512_shuffle_f32x4(v[r], v[r], 0xB1));
  for (int r = 0; r < NR; ++r) v[r] = _mm512_fmadd_ps(v[r], s8, _mm512_shuffle_f32x4(v[r], v[r], 0x4E));
  for (int hr = 1; hr < NR; hr <<= 1)
    for (int i = 0; i < NR; i += 2 * hr)
      for (int r = i; r < i + hr; ++r) {
        const __m512 a = v[r], b = v[r + hr];
        v[r] = _mm512_add_ps(a, b);
        v[r + hr] = _mm512_sub_ps(a, b);
      }
  const __m512 sc = _mm512_set1_ps(scale);
  for (int r = 0; r < NR; ++r) _mm512_storeu_ps(x + 16 * r, _mm512_mul_ps(v[r], sc));
}

void hadamard(float* x, int n, float scale) {
  switch (n) {
    case 16: return hadamard_zmm<1>(x, scale);
    case 32: return hadamard_zmm<2>(x, scale);
    case 64: return hadamard_zmm<4>(x, scale);
    case 128: return hadamard_zmm<8>(x, scale);
    case 256: return hadamard_zmm<16>(x, scale);
    default: break;
  }
  for (int h = 1; h < n; h <<= 1)
    for (int i = 0; i < n; i += 2 * h)
      for (int j = i; j < i + h; ++j) {
        float a = x[j], b = x[j + h];
        x[j] = a + b;
        x[j + h] = a - b;
      }
  for (int i = 0; i < n; ++i) x[i] *= scale;
}

void rope_freqs(int dim, double base, int64_t original_seq_len, double factor, double beta_fast, double beta_slow,
                std::vector<float>& inv_freq) {
  // mirrors precompute_freqs_cis in DeepSeek's reference (float32 math)
  int half = dim / 2;
  inv_freq.assign(half, 0.f);
  std::vector<float> freqs(half);
  for (int i = 0; i < half; ++i) freqs[i] = (float)(1.0 / std::pow(base, (double)(2 * i) / dim));
  if (original_seq_len > 0) {
    auto corr_dim = [&](double rot) { return dim * std::log(original_seq_len / (rot * 2 * M_PI)) / (2 * std::log(base)); };
    double low = std::floor(corr_dim(beta_fast)), high = std::ceil(corr_dim(beta_slow));
    low = std::max(low, 0.0);
    high = std::min(high, (double)dim - 1);
    if (low == high) high += 0.001;
    for (int i = 0; i < half; ++i) {
      float ramp = (float)std::clamp(((double)i - low) / (high - low), 0.0, 1.0);
      float smooth = 1.f - ramp;
      freqs[i] = freqs[i] / (float)factor * (1.f - smooth) + freqs[i] * smooth;
    }
  }
  inv_freq = freqs;
}

std::vector<float> rope_table(int dim, int64_t max_pos, double base, int64_t original_seq_len, double factor, double beta_fast,
                              double beta_slow) {
  std::vector<float> f;
  rope_freqs(dim, base, original_seq_len, factor, beta_fast, beta_slow, f);
  int half = dim / 2;
  std::vector<float> t((size_t)max_pos * half * 2);
  for (int64_t p = 0; p < max_pos; ++p)
    for (int i = 0; i < half; ++i) {
      float ang = (float)p * f[i];  // torch.outer in float32
      t[((size_t)p * half + i) * 2] = std::cos(ang);
      t[((size_t)p * half + i) * 2 + 1] = std::sin(ang);
    }
  return t;
}

void RopeWindow::init(int dim, double base, int64_t original_seq_len, double factor, double beta_fast, double beta_slow,
                      int64_t cap) {
  dim_ = dim;
  cap_ = cap;
  lo_ = hi_ = end_ = 0;
  rope_freqs(dim, base, original_seq_len, factor, beta_fast, beta_slow, f_);
  t_.clear();
}

void RopeWindow::append(std::vector<float>& t, int64_t p0, int64_t p1) const {
  if (p1 <= p0) return;
  const int half = dim_ / 2;
  const size_t o = t.size();
  t.resize(o + (size_t)(p1 - p0) * dim_);
  float* d = t.data() + o;
  for (int64_t p = p0; p < p1; ++p, d += dim_)
    for (int i = 0; i < half; ++i) {
      float ang = (float)p * f_[i];  // as rope_table
      d[i * 2] = std::cos(ang);
      d[i * 2 + 1] = std::sin(ang);
    }
}

void RopeWindow::ensure(int64_t lo, int64_t hi) {
  lo = std::max<int64_t>(lo, 0);
  if (lo >= lo_ && hi <= hi_) return;
  // an eighth of the window ahead of the rows asked for (the next steps'), and up to one behind that is resident
  const int64_t e = cap_ / 8, nhi = hi + e;
  const bool joins = lo >= lo_ && lo <= hi_;  // the rows asked for follow the resident ones
  if (joins && nhi <= end_) {
    append(t_, hi_, nhi);
    hi_ = nhi;
    return;
  }
  const int64_t nlo = joins ? std::max(lo_, lo - e) : lo;
  const int64_t cap = std::max(cap_, nhi - nlo);
  // positions the current window also holds keep their rows: copied, not recomputed
  const int64_t k0 = std::max(lo_, nlo), k1 = std::min(hi_, nlo + cap);
  std::vector<float> nt;
  nt.reserve((size_t)cap * dim_);
  if (k0 < k1 && k0 <= nhi) {
    append(nt, nlo, k0);
    nt.insert(nt.end(), t_.begin() + (k0 - lo_) * dim_, t_.begin() + (k1 - lo_) * dim_);
    append(nt, k1, nhi);
  } else {
    append(nt, nlo, nhi);
  }
  t_.swap(nt);
  lo_ = nlo;
  hi_ = nlo + (int64_t)(t_.size() / (size_t)dim_);
  end_ = nlo + cap;
}

void RopeWindow::rope_window_miss(int64_t pos, int64_t lo, int64_t hi) {
  fatal("rope position {} outside the prepared window [{}, {})", pos, lo, hi);
}

void topk_indices(const float* v, int n, int k, int32_t* out) {
  // MoE routing (k = 10 of 512; route_topk: k of its ≤ 64 candidates): one pass with a sorted insertion list, the same
  // total order
  if (k <= 16 && k <= n) {
    int32_t best[16];
    int nb = 0;
    for (int32_t i = 0; i < n; ++i) {
      const float x = v[i];
      if (nb == k && !(x > v[best[k - 1]])) continue;  // ties lose to the earlier index already in the list
      int j = nb < k ? nb : k - 1;
      while (j > 0 && x > v[best[j - 1]]) { best[j] = best[j - 1]; --j; }
      best[j] = i;
      if (nb < k) ++nb;
    }
    memcpy(out, best, sizeof(int32_t) * k);
    return;
  }
  thread_local std::vector<int32_t> idx;
  idx.resize(n);
  std::iota(idx.begin(), idx.end(), 0);
  // (score desc, index asc) is a total order → the selected set and its order are unique
  auto cmp = [&](int32_t a, int32_t b) { return v[a] > v[b] || (v[a] == v[b] && a < b); };
  if (k < n && (int64_t)k * 8 < n) {  // indexer: k = 512 of up to n/4 entries — select in O(n), sort only the k
    std::nth_element(idx.begin(), idx.begin() + k, idx.end(), cmp);
    std::sort(idx.begin(), idx.begin() + k, cmp);
  } else if (k < n) {
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), cmp);
  } else {
    std::sort(idx.begin(), idx.end(), cmp);
  }
  memcpy(out, idx.data(), sizeof(int32_t) * k);
}

float dot_f32(const float* a, const float* b, int n) {
  __m512 acc = _mm512_setzero_ps();
  int i = 0;
  for (; i + 16 <= n; i += 16) acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc);
  float s = _mm512_reduce_add_ps(acc);
  for (; i < n; ++i) s += a[i] * b[i];
  return s;
}

void matvec_bf16_rows(const uint16_t* W, int rows, int D, const float* x, int64_t ldx, int n, float* y, int64_t ldy) {
  for (int t0 = 0; t0 < n; t0 += 8) {
    const int tn = std::min(8, n - t0);
    const float* xs = x + (size_t)t0 * ldx;
    for (int i = 0; i < rows; ++i) {
      const uint16_t* w = W + (size_t)i * D;
      __m512 acc[8];
      for (int t = 0; t < tn; ++t) acc[t] = _mm512_setzero_ps();
      for (int d = 0; d < D; d += 16) {
        const __m512 wv = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(w + d))), 16));
        for (int t = 0; t < tn; ++t) acc[t] = _mm512_fmadd_ps(wv, _mm512_loadu_ps(xs + (size_t)t * ldx + d), acc[t]);
      }
      for (int t = 0; t < tn; ++t) y[(size_t)(t0 + t) * ldy + i] = _mm512_reduce_add_ps(acc[t]);
    }
  }
}

void axpy(float a, const float* x, float* y, int n) {
  __m512 va = _mm512_set1_ps(a);
  int i = 0;
  for (; i + 16 <= n; i += 16) _mm512_storeu_ps(y + i, _mm512_fmadd_ps(va, _mm512_loadu_ps(x + i), _mm512_loadu_ps(y + i)));
  for (; i < n; ++i) y[i] += a * x[i];
}

}  // namespace xeno
