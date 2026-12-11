// Quantisation ops of DSV4.1 (ops.h): exact scalar fp8 / fp4 roundings, the fp8 / fp4 activation quant-sims, the KV
// entry codecs (kv41.h has their scalar definitions) and the lightning indexer's grouped key cache with its int8 VNNI
// scoring. Every vector kernel here equals its scalar definition bit for bit.
#include <immintrin.h>

#include <algorithm>
#include <cstring>

#include "kernels/cpu/kv41.h"
#include "kernels/cpu/ops.h"

namespace xeno {

static inline uint32_t fbits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float bitsf(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

float pow2_ceil(float v) {
  uint32_t b = fbits(v);
  int e = (int)((b >> 23) & 0xff) - 127 + ((b & 0x7fffff) ? 1 : 0);
  return bitsf((uint32_t)(e + 127) << 23);
}

float fp8e4m3_round(float x) {
  float a = std::fabs(x);
  if (std::isnan(x)) return x;
  if (a >= 448.f) return std::copysign(448.f, x);
  float r;
  if (a < 0x1p-6f) {
    // subnormal grid step 2^-9
    r = std::nearbyint(a * 512.f) / 512.f;  // nearbyint = RNE in default rounding mode
  } else {
    uint32_t u = fbits(a);
    uint32_t lsb = (u >> 20) & 1;
    u = (u + 0x7FFFF + lsb) & ~0xFFFFFu;
    r = bitsf(u);
    if (r > 448.f) r = 448.f;
  }
  return std::copysign(r, x);
}

uint8_t fp4_encode(float x) {
  // grid 0, .5, 1, 1.5, 2, 3, 4, 6 ; RNE on code parity at exact midpoints
  static const float g[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  float a = std::fabs(x);
  uint8_t s = (std::signbit(x) ? 8 : 0);
  if (a >= 6.f) return s | 7;
  int lo = 0;
  while (lo < 7 && g[lo + 1] <= a) ++lo;
  if (lo == 7) return s | 7;
  float d0 = a - g[lo], d1 = g[lo + 1] - a;
  int c = d0 < d1 ? lo : d1 < d0 ? lo + 1 : ((lo & 1) ? lo + 1 : lo);
  return s | (uint8_t)c;
}

void fp8_quant_sim_ref(float* x, int n, int block) {
  for (int b = 0; b < n; b += block) {
    int m = std::min(block, n - b);
    float amax = 0;
    for (int i = 0; i < m; ++i) amax = std::max(amax, std::fabs(x[b + i]));
    amax = std::max(amax, 1e-4f);
    float s = pow2_ceil(amax * (1.f / 448.f));
    float inv = 1.f / s;  // exact (power of two)
    for (int i = 0; i < m; ++i) x[b + i] = fp8e4m3_round(std::clamp(x[b + i] * inv, -448.f, 448.f)) * s;
  }
}

// fp8_quant_sim_ref for blocks of whole zmm vectors, bit for bit (test_hc_ops): the block maximum skips NaN elements
// as std::max(amax, NaN) does; std::clamp and fp8e4m3_round keep a NaN, so NaN lanes take x·inv·s. The rounding is
// kv41w_pack's (mantissa add + mask above 2^-6, the 2^-9 grid below it, 448 cap). The attention output of every
// DSV4.1 layer goes through this before wo_a (4096 values per node and token); the scalar definition is one
// fp8e4m3_round call with three branches per element.
void fp8_quant_sim(float* x, int n, int block) {
  if (block <= 0 || block % 16 || n % block) {
    fp8_quant_sim_ref(x, n, block);
    return;
  }
  const __m512i abs_m = _mm512_set1_epi32(0x7fffffff), sign_m = _mm512_set1_epi32((int)0x80000000u);
  const __m512 lim = _mm512_set1_ps(448.f), nlim = _mm512_set1_ps(-448.f), tiny = _mm512_set1_ps(0x1p-6f);
  for (int b = 0; b < n; b += block) {
    __m512 am = _mm512_setzero_ps();
    for (int i = 0; i < block; i += 16)  // max(|x|, am): a NaN first operand yields am
      am = _mm512_max_ps(_mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(x + b + i)), abs_m)), am);
    const float s = pow2_ceil(std::max(_mm512_reduce_max_ps(am), 1e-4f) * (1.f / 448.f));
    const __m512 vs = _mm512_set1_ps(s), vinv = _mm512_set1_ps(1.f / s);
    for (int i = 0; i < block; i += 16) {
      // std::clamp(x · inv, -448, 448): max / min with the product second keep a NaN (and -0)
      const __m512 y = _mm512_min_ps(lim, _mm512_max_ps(nlim, _mm512_mul_ps(_mm512_loadu_ps(x + b + i), vinv)));
      const __m512i yi = _mm512_castps_si512(y), sign = _mm512_and_si512(yi, sign_m), ai = _mm512_and_si512(yi, abs_m);
      const __m512 a = _mm512_castsi512_ps(ai);
      const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(ai, 20), _mm512_set1_epi32(1));
      const __m512i rn = _mm512_and_si512(_mm512_add_epi32(ai, _mm512_add_epi32(_mm512_set1_epi32(0x7FFFF), lsb)),
                                          _mm512_set1_epi32((int)~0xFFFFFu));
      const __m512 rs = _mm512_mul_ps(
          _mm512_roundscale_ps(_mm512_mul_ps(a, _mm512_set1_ps(512.f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC),
          _mm512_set1_ps(1.f / 512.f));
      __m512 r = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(a, tiny, _CMP_LT_OQ), _mm512_castsi512_ps(rn), rs);
      r = _mm512_min_ps(r, lim);
      r = _mm512_castsi512_ps(_mm512_or_si512(_mm512_castps_si512(r), sign));
      r = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(y, y, _CMP_UNORD_Q), r, y);  // fp8e4m3_round returns a NaN as it is
      _mm512_storeu_ps(x + b + i, _mm512_mul_ps(r, vs));
    }
  }
}

// ---- KV entry helpers
static inline int pow2_exp(float s) {  // s is an exact power of two
  int e;
  frexpf(s, &e);
  return e - 1;
}

// 2^e as a float from its bits (e in [-126, 127]); std::ldexp is a libm call per KV block in the attention loops
static inline float pow2f(int e) {
  uint32_t b = (uint32_t)(std::clamp(e, -126, 127) + 127) << 23;
  float f;
  memcpy(&f, &b, 4);
  return f;
}

// 16 e4m3 codes → fp32 × 2^-8 (exact for normal and subnormal codes; caller folds the 2^8)
static inline __m512 fp8x16_to_ps(const uint8_t* p) {
  __m256i c = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)p));
  __m256i h = _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(c, _mm256_set1_epi16(0x7f)), 7),
                              _mm256_slli_epi16(_mm256_and_si256(c, _mm256_set1_epi16(0x80)), 8));
  return _mm512_cvtph_ps(h);
}

// ---- DSV4.1 entries (kv41.h). kv41w_pack: kv41w_pack_ref per 32-element block, a vectorised per-element e4m3 code
// (same instructions; the block scale s = 2^ceil(log2(max(amax, 1e-4) / 448)) is a true division as in act_quant).
void kv41w_pack(float* x, int D, uint8_t* entry) {
  if (D % 32) {
    kv41w_pack_ref(x, D, entry);
    return;
  }
  int8_t* ex = (int8_t*)(entry + D);
  const __m512i abs_m = _mm512_set1_epi32(0x7fffffff), sign_m = _mm512_set1_epi32((int)0x80000000u);
  const __m512 lim = _mm512_set1_ps(448.f), nlim = _mm512_set1_ps(-448.f), tiny = _mm512_set1_ps(0x1p-6f);
  for (int b = 0; b < D; b += 32) {
    __m512 v[2], am = _mm512_setzero_ps();
    for (int j = 0; j < 2; ++j) {
      v[j] = _mm512_loadu_ps(x + b + 16 * j);
      am = _mm512_max_ps(_mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v[j]), abs_m)), am);  // NaN skipped
    }
    const float s = pow2_ceil(std::max(_mm512_reduce_max_ps(am), 1e-4f) / 448.f);
    const __m512 vs = _mm512_set1_ps(s), vinv = _mm512_set1_ps(1.f / s);  // x · (1/s) = x / s: s is a power of two
    for (int j = 0; j < 2; ++j) {
      const __m512 y = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v[j], vinv), nlim), lim);
      const __m512i yi = _mm512_castps_si512(y), sign = _mm512_and_si512(yi, sign_m), ai = _mm512_and_si512(yi, abs_m);
      const __m512 a = _mm512_castsi512_ps(ai);
      const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(ai, 20), _mm512_set1_epi32(1));
      const __m512i rn = _mm512_and_si512(_mm512_add_epi32(ai, _mm512_add_epi32(_mm512_set1_epi32(0x7FFFF), lsb)),
                                          _mm512_set1_epi32((int)~0xFFFFFu));
      const __m512 rs = _mm512_mul_ps(
          _mm512_roundscale_ps(_mm512_mul_ps(a, _mm512_set1_ps(512.f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC),
          _mm512_set1_ps(1.f / 512.f));
      __m512 r = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(a, tiny, _CMP_LT_OQ), _mm512_castsi512_ps(rn), rs);
      r = _mm512_min_ps(r, lim);
      const __m512i ri = _mm512_castps_si512(r);
      const __m512i cn = _mm512_or_si512(
          _mm512_slli_epi32(_mm512_sub_epi32(_mm512_srli_epi32(ri, 23), _mm512_set1_epi32(120)), 3),
          _mm512_and_si512(_mm512_srli_epi32(ri, 20), _mm512_set1_epi32(7)));
      const __m512i cs = _mm512_cvttps_epi32(_mm512_mul_ps(r, _mm512_set1_ps(512.f)));
      __m512i code = _mm512_mask_blend_epi32(_mm512_cmp_ps_mask(r, tiny, _CMP_LT_OQ), cn, cs);
      code = _mm512_or_si512(code, _mm512_srli_epi32(sign, 24));
      _mm_storeu_si128((__m128i*)(entry + b + 16 * j), _mm512_cvtepi32_epi8(code));
      _mm512_storeu_ps(x + b + 16 * j, _mm512_mul_ps(_mm512_castsi512_ps(_mm512_or_si512(ri, sign)), vs));
    }
    ex[b / 32] = (int8_t)pow2_exp(s);
  }
}

void kv41w_unpack(const uint8_t* entry, int D, float* x) {
  const int8_t* ex = (const int8_t*)(entry + D);
  for (int b = 0; b < D; b += 32) {
    const __m512 sc = _mm512_set1_ps(pow2f(8 + ex[b / 32]));
    _mm512_storeu_ps(x + b, _mm512_mul_ps(fp8x16_to_ps(entry + b), sc));
    _mm512_storeu_ps(x + b + 16, _mm512_mul_ps(fp8x16_to_ps(entry + b + 16), sc));
  }
}

void kv41w_unpack_bf16(const uint8_t* entry, int D, uint16_t* x) {
  const int8_t* ex = (const int8_t*)(entry + D);
  for (int b = 0; b < D; b += 32) {
    const __m512 sc = _mm512_set1_ps(pow2f(8 + ex[b / 32]));
    const __m512 lo = _mm512_mul_ps(fp8x16_to_ps(entry + b), sc), hi = _mm512_mul_ps(fp8x16_to_ps(entry + b + 16), sc);
    _mm512_storeu_si512(x + b, (__m512i)_mm512_cvtne2ps_pbh(hi, lo));  // e4m3 · 2^e: exact in bf16
  }
}

// kv41c_pack: kv41c_pack_ref per 16-element group, one zmm per group. The group scale is the reference's scalar
// e4m3_round / e4m3_code (32 per entry); x / s is a true division (IEEE, as the scalar one). e2m1 round to nearest,
// ties to the even code, branch-free: for a = |y| ≤ 6 the code magnitude is Σ_i [a > m_i] over the midpoints m_i of
// the grid (0.25 … 5), ≥ instead of > at the odd i (a tie at m_i rounds up to the even code i + 1) — equal to
// e2m1_code's d0 < d1 test, whose two differences are exact (Sterbenz) wherever they can tie. Sign from y (-0 → 8).
void kv41c_pack(float* x, int D, uint8_t* entry) {
  if (D % 16) {
    kv41c_pack_ref(x, D, entry);
    return;
  }
  uint8_t* sc = entry + D / 2;
  const __m512i abs_m = _mm512_set1_epi32(0x7fffffff), sign_m = _mm512_set1_epi32((int)0x80000000u);
  const __m512 lim = _mm512_set1_ps(6.f), nlim = _mm512_set1_ps(-6.f), lut = _mm512_loadu_ps(kFp4Values);
  static const float mid[7] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.f};
  for (int b = 0; b < D; b += 16) {
    const __m512 v = _mm512_loadu_ps(x + b);
    // max(|x|, acc): a NaN element is skipped, as std::max(amax, NaN) in the reference
    const float amax = _mm512_reduce_max_ps(
        _mm512_max_ps(_mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), abs_m)), _mm512_setzero_ps()));
    const float s = kv41::e4m3_round(std::max(amax, 6.f * 0x1p-9f) / 6.f);
    // std::clamp(x / s, -6, 6): max / min with the quotient second keep a NaN (and -0) as the reference does
    const __m512 y = _mm512_min_ps(lim, _mm512_max_ps(nlim, _mm512_div_ps(v, _mm512_set1_ps(s))));
    const __m512i yi = _mm512_castps_si512(y);
    const __m512 a = _mm512_castsi512_ps(_mm512_and_si512(yi, abs_m));
    __m512i code = _mm512_setzero_si512();
    const __m512i one = _mm512_set1_epi32(1);
    for (int i = 0; i < 7; i += 2)  // even midpoints: ties stay at the even code i
      code = _mm512_mask_add_epi32(code, _mm512_cmp_ps_mask(a, _mm512_set1_ps(mid[i]), _CMP_GT_OQ), code, one);
    for (int i = 1; i < 7; i += 2)  // odd: ties go up to i + 1
      code = _mm512_mask_add_epi32(code, _mm512_cmp_ps_mask(a, _mm512_set1_ps(mid[i]), _CMP_GE_OQ), code, one);
    code = _mm512_or_si512(code, _mm512_srli_epi32(_mm512_and_si512(yi, sign_m), 28));  // sign → bit 3
    _mm512_storeu_ps(x + b, _mm512_mul_ps(_mm512_permutexvar_ps(code, lut), _mm512_set1_ps(s)));
    // codes 2i (low dword of each qword) | 2i + 1 (high dword) << 4 → one byte per qword
    const __m512i q = _mm512_or_si512(code, _mm512_srli_epi64(code, 28));
    _mm_storel_epi64((__m128i*)(entry + b / 2), _mm512_cvtepi64_epi8(_mm512_and_si512(q, _mm512_set1_epi64(0xff))));
    sc[b / 16] = kv41::e4m3_code(s);
  }
}

// 16 e2m1 codes of a compressed entry (8 bytes, element 2i in the low nibble) × their group's e4m3 scale
static inline __m512 kv41c_x16(const uint8_t* codes, __m512 lut, float s) {
  const __m128i bytes = _mm_loadl_epi64((const __m128i*)codes);
  const __m512i w = _mm512_cvtepu8_epi32(_mm_unpacklo_epi8(_mm_and_si128(bytes, _mm_set1_epi8(0x0f)),
                                                           _mm_and_si128(_mm_srli_epi16(bytes, 4), _mm_set1_epi8(0x0f))));
  return _mm512_mul_ps(_mm512_permutexvar_ps(w, lut), _mm512_set1_ps(s));
}
// the D/16 e4m3 scales as floats (D ≤ 1024)
static inline void kv41c_scales(const uint8_t* entry, int D, float* s) {
  const uint8_t* sc = entry + D / 2;
  const __m512 k256 = _mm512_set1_ps(256.f);  // fp8x16_to_ps gives the value · 2^-8
  for (int g = 0; g < D / 16; g += 16) _mm512_storeu_ps(s + g, _mm512_mul_ps(fp8x16_to_ps(sc + g), k256));
}

void kv41c_unpack(const uint8_t* entry, int D, float* x) {
  alignas(64) float s[64 + 16];
  kv41c_scales(entry, D, s);
  const __m512 lut = _mm512_loadu_ps(kFp4Values);
  for (int b = 0; b < D; b += 16) _mm512_storeu_ps(x + b, kv41c_x16(entry + b / 2, lut, s[b / 16]));
}

void kv41c_unpack_bf16(const uint8_t* entry, int D, uint16_t* x) {
  alignas(64) float s[64 + 16];
  kv41c_scales(entry, D, s);
  const __m512 lut = _mm512_loadu_ps(kFp4Values);
  for (int b = 0; b < D; b += 32) {
    const __m512 lo = kv41c_x16(entry + b / 2, lut, s[b / 16]), hi = kv41c_x16(entry + b / 2 + 8, lut, s[b / 16 + 1]);
    _mm512_storeu_si512(x + b, (__m512i)_mm512_cvtne2ps_pbh(hi, lo));  // e2m1 · e4m3: ≤ 6 significant bits, exact
  }
}

void idx_store_grouped(float* x, int n, uint8_t* group, int lane) {
  int8_t* ex = (int8_t*)(group + 4 * 8 * 16 * 2);
  for (int b = 0; b < n / 32; ++b) {
    float amax = 0;
    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[b * 32 + i]));
    amax = std::max(amax, 6.f * 0x1p-126f);
    float sc = pow2_ceil(amax * (1.f / 6.f));
    float inv = 1.f / sc;
    uint8_t codes[32];
    for (int i = 0; i < 32; ++i) {
      codes[i] = fp4_encode(std::clamp(x[b * 32 + i] * inv, -6.f, 6.f));
      x[b * 32 + i] = kFp4Values[codes[i]] * sc;
    }
    for (int u = 0; u < 8; ++u) {
      uint8_t* p = group + ((size_t)(b * 8 + u) * 16 + lane) * 2;
      p[0] = (uint8_t)(codes[4 * u] | (codes[4 * u + 1] << 4));
      p[1] = (uint8_t)(codes[4 * u + 2] | (codes[4 * u + 3] << 4));
    }
    ex[b * 16 + lane] = (int8_t)pow2_exp(sc);
  }
}

void idx_load_grouped(const uint8_t* group, int lane, int n, float* x) {
  const int8_t* ex = (const int8_t*)(group + 4 * 8 * 16 * 2);
  for (int b = 0; b < n / 32; ++b) {
    float sc = pow2f(ex[b * 16 + lane]);
    for (int u = 0; u < 8; ++u) {
      const uint8_t* p = group + ((size_t)(b * 8 + u) * 16 + lane) * 2;
      x[b * 32 + 4 * u + 0] = kFp4Values[p[0] & 15] * sc;
      x[b * 32 + 4 * u + 1] = kFp4Values[p[0] >> 4] * sc;
      x[b * 32 + 4 * u + 2] = kFp4Values[p[1] & 15] * sc;
      x[b * 32 + 4 * u + 3] = kFp4Values[p[1] >> 4] * sc;
    }
  }
}

void fp4_to_i8(const float* x, int n, int8_t* q, float* s, int32_t* qsum) {
  for (int b = 0; b < n / 32; ++b) {
    float amax = 0;
    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[b * 32 + i]));
    float sc = amax > 0 ? pow2_ceil(amax * (1.f / 6.f)) : 1.f;  // any power of two ≥ amax/6 keeps 2x/sc integral
    float inv = 2.f / sc;
    int32_t sum = 0;
    for (int i = 0; i < 32; ++i) {
      int v = (int)std::lrintf(x[b * 32 + i] * inv);
      q[b * 32 + i] = (int8_t)v;
      sum += v;
    }
    s[b] = sc * 0.5f;
    qsum[b] = sum;
  }
}

// e2m1 code → u8 = 2v + 12
alignas(64) static const uint8_t kFp4U8Lut[64] = {12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
                                                 12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
                                                 12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
                                                 12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0};

void idx_scores_vnni(const int8_t* q, const float* sq, const int32_t* qsum, const float* w, int heads, const uint8_t* groups,
                     int g0, int g1, float* out) {
  constexpr int HB = 16;  // heads per register batch
  const __m512i lut = _mm512_load_si512((const void*)kFp4U8Lut);
  const __m512i m0f = _mm512_set1_epi16(0x000f), mf0 = _mm512_set1_epi16(0x00f0);
  alignas(64) float fsum[256 * 16];
  for (int g = g0; g < g1; ++g) {
    const uint8_t* grp = groups + (size_t)g * kIdxGroupBytes;
    const int8_t* ex = (const int8_t*)(grp + 4 * 8 * 16 * 2);
    for (int h = 0; h < heads; ++h) _mm512_store_ps(fsum + h * 16, _mm512_setzero_ps());
    for (int b = 0; b < 4; ++b) {
      // k scales of the 16 entries for this block: 2^e / 2 (codes were doubled)
      __m512i e = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(ex + b * 16)));
      __m512 sk = _mm512_scalef_ps(_mm512_set1_ps(0.5f), _mm512_cvtepi32_ps(e));
      __m512i kv[8];
      for (int u = 0; u < 8; ++u) {
        // 32 bytes = 16 entries × 2 bytes (4 nibbles) → 64 bytes = 16 entries × 4 u8 values (2v + 12)
        __m512i w16 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(grp + (size_t)(b * 8 + u) * 32)));
        __m512i lohi = _mm512_or_si512(_mm512_and_si512(w16, m0f), _mm512_slli_epi16(_mm512_and_si512(w16, mf0), 4));
        kv[u] = _mm512_permutexvar_epi8(lohi, lut);
      }
      for (int h0 = 0; h0 < heads; h0 += HB) {
        const int hn = std::min(HB, heads - h0);
        __m512i acc[HB];
        for (int i = 0; i < HB; ++i) acc[i] = _mm512_setzero_si512();
        for (int u = 0; u < 8; ++u)
          for (int i = 0; i < hn; ++i) {
            const int32_t qq = *(const int32_t*)(q + (size_t)(h0 + i) * 128 + b * 32 + 4 * u);
            acc[i] = _mm512_dpbusd_epi32(acc[i], kv[u], _mm512_set1_epi32(qq));
          }
        for (int i = 0; i < hn; ++i) {
          const int h = h0 + i;
          // Σ (2v+12)·q − 12·Σq = Σ 2v·q ; × sq[h][b] × sk
          __m512i d = _mm512_sub_epi32(acc[i], _mm512_set1_epi32(12 * qsum[h * 4 + b]));
          __m512 f = _mm512_mul_ps(_mm512_cvtepi32_ps(d), _mm512_mul_ps(sk, _mm512_set1_ps(sq[h * 4 + b])));
          _mm512_store_ps(fsum + h * 16, _mm512_add_ps(_mm512_load_ps(fsum + h * 16), f));
        }
      }
    }
    __m512 sc = _mm512_setzero_ps();
    for (int h = 0; h < heads; ++h)
      sc = _mm512_fmadd_ps(_mm512_max_ps(_mm512_load_ps(fsum + h * 16), _mm512_setzero_ps()), _mm512_set1_ps(w[h]), sc);
    _mm512_storeu_ps(out + (size_t)(g - g0) * 16, sc);
  }
}

void fp4_quant_sim_ref(float* x, int n, int block) {
  for (int b = 0; b < n; b += block) {
    int m = std::min(block, n - b);
    float amax = 0;
    for (int i = 0; i < m; ++i) amax = std::max(amax, std::fabs(x[b + i]));
    amax = std::max(amax, 6.f * 0x1p-126f);
    float s = pow2_ceil(amax * (1.f / 6.f));
    float inv = 1.f / s;
    for (int i = 0; i < m; ++i) x[b + i] = kFp4Values[fp4_encode(std::clamp(x[b + i] * inv, -6.f, 6.f))] * s;
  }
}

// fp4_quant_sim_ref for blocks of whole zmm vectors, bit for bit (test_hc_ops). The e2m1 code is kv41c_pack's
// branch-free count of the grid midpoints below |y| (> at the even ones, >= at the odd ones: a tie goes to the even
// code, as fp4_encode's exact differences decide it); a NaN counts none and keeps its sign, as fp4_encode makes it ±0.
void fp4_quant_sim(float* x, int n, int block) {
  if (block <= 0 || block % 16 || n % block) {
    fp4_quant_sim_ref(x, n, block);
    return;
  }
  const __m512i abs_m = _mm512_set1_epi32(0x7fffffff), sign_m = _mm512_set1_epi32((int)0x80000000u);
  const __m512i one = _mm512_set1_epi32(1);
  const __m512 lim = _mm512_set1_ps(6.f), nlim = _mm512_set1_ps(-6.f), lut = _mm512_loadu_ps(kFp4Values);
  static const float mid[7] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.f};
  for (int b = 0; b < n; b += block) {
    __m512 am = _mm512_setzero_ps();
    for (int i = 0; i < block; i += 16)
      am = _mm512_max_ps(_mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(x + b + i)), abs_m)), am);
    const float s = pow2_ceil(std::max(_mm512_reduce_max_ps(am), 6.f * 0x1p-126f) * (1.f / 6.f));
    const __m512 vs = _mm512_set1_ps(s), vinv = _mm512_set1_ps(1.f / s);
    for (int i = 0; i < block; i += 16) {
      const __m512 y = _mm512_min_ps(lim, _mm512_max_ps(nlim, _mm512_mul_ps(_mm512_loadu_ps(x + b + i), vinv)));
      const __m512i yi = _mm512_castps_si512(y);
      const __m512 a = _mm512_castsi512_ps(_mm512_and_si512(yi, abs_m));
      __m512i code = _mm512_setzero_si512();
      for (int j = 0; j < 7; j += 2)
        code = _mm512_mask_add_epi32(code, _mm512_cmp_ps_mask(a, _mm512_set1_ps(mid[j]), _CMP_GT_OQ), code, one);
      for (int j = 1; j < 7; j += 2)
        code = _mm512_mask_add_epi32(code, _mm512_cmp_ps_mask(a, _mm512_set1_ps(mid[j]), _CMP_GE_OQ), code, one);
      code = _mm512_or_si512(code, _mm512_srli_epi32(_mm512_and_si512(yi, sign_m), 28));  // sign → bit 3
      _mm512_storeu_ps(x + b + i, _mm512_mul_ps(_mm512_permutexvar_ps(code, lut), vs));
    }
  }
}

}  // namespace xeno
