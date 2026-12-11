// Activation rows for the GEMVs (gemv.h Act): scratch layout, binding, row copies and the quantisation of fp32 rows
// into the representations the weight formats consume (int8 / int16 with per-32 scales and block sums, bf16, fp32).
// Every 32-column block is prepared on its own, so any split of the rows or columns over threads gives the same bytes.
#include <immintrin.h>

#include <algorithm>
#include <cstring>

#include "core/check.h"
#include "kernels/cpu/f4i.h"
#include "kernels/cpu/gemm_amx.h"
#include "kernels/cpu/gemv.h"

namespace xeno {

// High-precision Q8B / Q5K / Q6K: int16 activations (per-32 scale, ~1.5e-5 relative precision), multiplied as two byte
// planes with vpdpbusd (gemv_gguf.cpp). On by default: BF16-trained weights lose measurable accuracy to per-32 int8
// activations; ~2x the int8 compute.
bool g_q8_hp = true;
bool g_act_i8_beside_i16 = false;
static inline unsigned bound_kinds(unsigned kinds) {
  return g_act_i8_beside_i16 && (kinds & (1u << (int)ActKind::I16)) ? kinds | (1u << (int)ActKind::I8) : kinds;
}

ActKind act_kind(WFmt f) {
  switch (f) {
    case WFmt::E8S: return ActKind::BF16;
    case WFmt::BF16:
    case WFmt::F32: return ActKind::F32;
    case WFmt::Q5K:
    case WFmt::Q6K:
    case WFmt::Q8B: return g_q8_hp ? ActKind::I16 : ActKind::I8;
    default: return ActKind::I8;
  }
}

// F4I scale tables of `rows` rows (16 floats per 32-column block)
static inline size_t f4t_bytes(int rows, int64_t Kp) { return round_up<size_t>((size_t)rows * (Kp / 32) * 64, 64); }
static inline int f4t_tab_rows(int M, int tab_rows) { return tab_rows < 0 ? M : std::min(tab_rows, M); }

size_t act_scratch_bytes(int M, int64_t K, unsigned kinds, int tab_rows) {
  kinds = bound_kinds(kinds);
  const int64_t Kp = round_up<int64_t>(K, kChunk);
  const size_t sc = round_up<size_t>((size_t)M * (Kp / 32) * 4, 64);  // one scale / block-sum array
  size_t b = 0;
  if (kinds & (1u << (int)ActKind::I8))  // q, s, bsum, f4t
    b += round_up<size_t>((size_t)M * Kp, 64) + 2 * sc + f4t_bytes(f4t_tab_rows(M, tab_rows), Kp);
  if (kinds & (1u << (int)ActKind::BF16)) b += round_up<size_t>((size_t)M * Kp * 2, 64);       // h
  if (kinds & (1u << (int)ActKind::F32)) b += round_up<size_t>((size_t)M * Kp * 4, 64);        // f
  if (kinds & (1u << (int)ActKind::I16)) b += round_up<size_t>((size_t)M * Kp * 2, 64) + 2 * sc;  // q16, s16, b16
  return b;
}

void act_bind(Act& a, void* scratch, int M, int64_t K, unsigned kinds, int tab_rows) {
  kinds = bound_kinds(kinds);
  a = Act{};
  a.M = M;
  a.K = K;
  a.Kp = round_up<int64_t>(K, kChunk);
  const size_t sc = round_up<size_t>((size_t)M * (a.Kp / 32) * 4, 64);
  char* p = (char*)scratch;
  if (kinds & (1u << (int)ActKind::I8)) {
    a.q = (int8_t*)p; p += round_up<size_t>((size_t)M * a.Kp, 64);
    a.s = (float*)p; p += sc;
    a.bsum = (int32_t*)p; p += sc;
    a.f4t_rows = f4t_tab_rows(M, tab_rows);
    a.f4t_buf = a.f4t_rows > 0 ? (float*)p : nullptr;
    p += f4t_bytes(a.f4t_rows, a.Kp);
  }
  if (kinds & (1u << (int)ActKind::BF16)) { a.h = (uint16_t*)p; p += round_up<size_t>((size_t)M * a.Kp * 2, 64); }
  if (kinds & (1u << (int)ActKind::F32)) { a.f = (float*)p; p += round_up<size_t>((size_t)M * a.Kp * 4, 64); }
  if (kinds & (1u << (int)ActKind::I16)) {
    a.q16 = (int16_t*)p; p += round_up<size_t>((size_t)M * a.Kp * 2, 64);
    a.s16 = (float*)p; p += sc;
    a.b16 = (int32_t*)p;
  }
}

void act_copy_row(Act& d, int i, const Act& s, int row, unsigned kinds) {
  const int64_t Kp = s.Kp, nb = Kp / 32;
  if (kinds & (1u << (int)ActKind::I8)) {
    memcpy(d.q + (size_t)i * Kp, s.q + (size_t)row * Kp, Kp);
    memcpy(d.s + (size_t)i * nb, s.s + (size_t)row * nb, nb * 4);
    memcpy(d.bsum + (size_t)i * nb, s.bsum + (size_t)row * nb, nb * 4);
    if (d.f4t_buf && i < d.f4t_rows) {  // the copy's table: the source row's, or made here when it carries none
      float* ft = d.f4t_buf + (size_t)i * nb * 16;
      if (s.f4t && row < s.f4t_rows) memcpy(ft, s.f4t + (size_t)row * nb * 16, nb * 64);
      else f4t_fill(ft, d.s + (size_t)i * nb, 0, nb);
      if (d.f4t_rows >= d.M && d.f4t != d.f4t_buf) d.f4t = d.f4t_buf;  // every row of d has storage: all get one
    }
  }
  if (kinds & (1u << (int)ActKind::BF16)) memcpy(d.h + (size_t)i * Kp, s.h + (size_t)row * Kp, Kp * 2);
  if (kinds & (1u << (int)ActKind::F32)) memcpy(d.f + (size_t)i * Kp, s.f + (size_t)row * Kp, Kp * 4);
  if (kinds & (1u << (int)ActKind::I16)) {
    memcpy(d.q16 + (size_t)i * Kp, s.q16 + (size_t)row * Kp, Kp * 2);
    memcpy(d.s16 + (size_t)i * nb, s.s16 + (size_t)row * nb, nb * 4);
    memcpy(d.b16 + (size_t)i * nb, s.b16 + (size_t)row * nb, nb * 4);
  }
}

static inline float hmax_abs(__m512 a, __m512 b) {
  const __m512 mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7fffffff));
  return _mm512_reduce_max_ps(_mm512_max_ps(_mm512_and_ps(a, mask), _mm512_and_ps(b, mask)));
}

// AMX tiles hold 16 rows, but even half-filled they beat the AVX-512 GEMVs (which re-stream the weights every 4 tokens)
int g_amx_min_m = 8;
void set_amx_min_m(int rows) { g_amx_min_m = rows; }

int act_large_min_m() { return g_amx_min_m; }
bool act_large_m(int total_m) { return total_m > kDecodeMaxT && total_m >= g_amx_min_m && gemm_large_m_available(); }

// The flags of a shared Act, written only when they change. Every node thread prepares its columns of the same Act
// (models/act_split.h), and the flags sit in the line that holds the Act's pointers: an unconditional store of the
// value already there still takes the line exclusive (x86 has no silent stores), so each of a node's threads would
// invalidate the others' copies once per (item, format) and their next read of a.Kp / a.q / a.h would be a cross-core
// transfer. Decode steps repeat the same flags, so the steady state writes nothing.
static inline void act_set_flags(Act& a, bool large, ActKind kind) {
  if (a.large != large) a.large = large;
  const uint8_t bit = (uint8_t)(1u << (int)kind);
  // an atomic OR: threads preparing different kinds of one Act (a node's, or a socket's workers on a prefill
  // chunk's rows: models/dsv4.cpp hc_pre_own) must not lose each other's bit
  if (!(a.kinds & bit)) __atomic_fetch_or(&a.kinds, bit, __ATOMIC_RELAXED);
}

void act_prepare(Act& a, const float* x, int64_t ldx, WFmt fmt, int m0, int m1, int total_m) {
  act_prepare_cols(a, x, ldx, fmt, m0, m1 < 0 ? a.M : m1, 0, a.Kp, total_m);
}

static void prepare_kinds(Act& a, const float* x, int64_t ldx, unsigned kinds, int m0, int m1, int64_t c0, int64_t c1,
                          int total_m);
void act_prepare_cols(Act& a, const float* x, int64_t ldx, WFmt fmt, int m0, int m1, int64_t c0, int64_t c1, int total_m) {
  prepare_kinds(a, x, ldx, 1u << (int)act_kind(fmt), m0, m1, c0, c1, total_m);
}
void act_prepare_cols(Act& a, const float* x, int64_t ldx, const WFmt* fmts, int n, int m0, int m1, int64_t c0, int64_t c1,
                      int total_m) {
  unsigned kinds = 0;
  for (int i = 0; i < n; ++i) kinds |= 1u << (int)act_kind(fmts[i]);
  prepare_kinds(a, x, ldx, kinds, m0, m1, c0, c1, total_m);
}

void act_prepare_set(Act& a, const float* x, int64_t ldx, const WFmt* fmts, int n, int m0, int m1, int total_m) {
  act_prepare_cols(a, x, ldx, fmts, n, m0, m1, 0, a.Kp, total_m);
}

// Lane j of the result = op over the 16 lanes of v[tree_slot(j)]: four rounds of two-source shuffles, 45 instructions
// for 16 reductions where one reduction takes 8. tree16_from8 starts at round 2: t[i] holds the vectors of slots 2i
// (lanes 0-7) and 2i + 1 (lanes 8-15), 8 partial values each.
template <class Op> static inline __m512 tree16_from8(const __m512* t, Op op) {
  __m512 u[4], w[2];
  for (int i = 0; i < 4; ++i)
    u[i] = op(_mm512_shuffle_f32x4(t[2 * i], t[2 * i + 1], 0x88), _mm512_shuffle_f32x4(t[2 * i], t[2 * i + 1], 0xDD));
  for (int i = 0; i < 2; ++i) w[i] = op(_mm512_shuffle_ps(u[2 * i], u[2 * i + 1], 0x44), _mm512_shuffle_ps(u[2 * i], u[2 * i + 1], 0xEE));
  return op(_mm512_shuffle_ps(w[0], w[1], 0x88), _mm512_shuffle_ps(w[0], w[1], 0xDD));
}
template <class Op> static inline __m512 tree16(const __m512* v, Op op) {
  __m512 t[8];
  for (int i = 0; i < 8; ++i)
    t[i] = op(_mm512_shuffle_f32x4(v[2 * i], v[2 * i + 1], 0x44), _mm512_shuffle_f32x4(v[2 * i], v[2 * i + 1], 0xEE));
  return tree16_from8(t, op);
}
static inline int tree_slot(int j) { return 4 * (j & 3) + (j >> 2); }
constexpr int kTreeMin = 7;  // blocks from which a group takes the trees

// Every representation of `kinds` (ActKind bits) of rows [m0, m1), columns [c0, c1) in one call: per row the bf16 /
// fp32 copies, then int8 and int16 together 16 32-column blocks at a time — one maximum per block for both, the
// blocks' maxima and integer sums reduced together, each kind's scales by one division for the 16. Every 32-column
// block is prepared on its own, so any column split gives the same bytes: a maximum and an integer sum do not depend on
// the order they are taken in, every division and product is per block, the int8 sum is that of the stored (saturated)
// bytes.
static void prepare_kinds(Act& a, const float* x, int64_t ldx, unsigned kinds, int m0, int m1, int64_t c0, int64_t c1,
                          int total_m) {
  XENO_CHECK(c0 % 32 == 0 && (c1 % 32 == 0 || c1 == a.Kp) && c1 <= a.Kp, "act_prepare_cols: columns [{}, {}) of {}", c0,
             c1, a.Kp);
  const int tm = total_m >= 0 ? total_m : a.M;
  const bool large = act_large_m(tm);
  // large-M int8/f32 consumers may be routed to AMX-BF16: also provide bf16 rows (when bound)
  if (a.h && large && (kinds & ~(1u << (int)ActKind::BF16))) kinds |= 1u << (int)ActKind::BF16;
  const bool i8 = kinds & (1u << (int)ActKind::I8), bf = kinds & (1u << (int)ActKind::BF16);
  const bool f32 = kinds & (1u << (int)ActKind::F32), i16 = kinds & (1u << (int)ActKind::I16);
  XENO_CHECK((!i8 || a.q) && (!bf || a.h) && (!f32 || a.f) && (!i16 || a.q16),
             "act_prepare: activations of kinds {:#x} not bound for this Act", kinds);
  for (int k = 0; k < 4; ++k)
    if (kinds & (1u << k)) act_set_flags(a, large, (ActKind)k);
  if (m1 <= m0) return;
  const int64_t K = a.K, Kp = a.Kp, nb = Kp / 32;
  // F4I tables: when every row of this prepare (tm of them, the same for each thread of a split) has storage;
  // otherwise the Act carries none (Act::f4t null: the consumer makes them). No store of the value it holds
  const bool tabs = i8 && a.f4t_buf && tm <= a.f4t_rows && m1 <= a.f4t_rows;
  if (i8 && a.f4t != (tabs ? a.f4t_buf : nullptr)) a.f4t = tabs ? a.f4t_buf : nullptr;
  const __m512 absm = _mm512_castsi512_ps(_mm512_set1_epi32(0x7fffffff)), zero = _mm512_setzero_ps();
  const __m512 c127 = _mm512_set1_ps(127.f), lim = _mm512_set1_ps(32767.f), nlim = _mm512_set1_ps(-32767.f);
  const __m512 patA = _mm512_set_ps(8, 4, 2, 1, 8, 4, 2, 1, 8, 4, 2, 1, 8, 4, 2, 1);
  const __m512 patB = _mm512_set_ps(8, 8, 8, 8, 4, 4, 4, 4, 2, 2, 2, 2, 1, 1, 1, 1);
  const __m256i ones = _mm256_set1_epi8(1);
  auto fmax = [](__m512 p, __m512 q) { return _mm512_max_ps(p, q); };
  auto iadd = [](__m512 p, __m512 q) { return _mm512_castsi512_ps(_mm512_add_epi32(_mm512_castps_si512(p), _mm512_castps_si512(q))); };
  for (int m = m0; m < m1; ++m) {
    const float* xm = x + (int64_t)m * ldx;
    float* const fr = f32 ? a.f + (int64_t)m * Kp : nullptr;
    const bool fcopy = f32 && fr != xm;  // (the Act's fp32 rows may be x itself, bound as an alias: no copy)
    uint16_t* const hr = bf ? a.h + (int64_t)m * Kp : nullptr;
    // the conversions without a scale: straight loops over the row's range (which the scaled kinds then read from L1)
    if (bf) {
      const int64_t ke = std::min(K, c1);
      int64_t k = c0;
      for (; k + 32 <= ke; k += 32)
        _mm512_storeu_si512((void*)(hr + k), (__m512i)_mm512_cvtne2ps_pbh(_mm512_loadu_ps(xm + k + 16), _mm512_loadu_ps(xm + k)));
      for (; k < ke; ++k) hr[k] = f32_to_bf16(xm[k]);
      for (; k < c1; ++k) hr[k] = 0;
    }
    if (fcopy) {
      const int64_t ke = std::max(c0, std::min(K, c1));
      memcpy(fr + c0, xm + c0, (ke - c0) * 4);
      for (int64_t k = ke; k < c1; ++k) fr[k] = 0.f;
    }
    if (!i8 && !i16) continue;
    // the row's outputs (locals: the compiler cannot keep the Act's pointers across the byte stores)
    int8_t* const q8r = i8 ? a.q + (int64_t)m * Kp : nullptr;
    float* const s8r = i8 ? a.s + (int64_t)m * nb : nullptr;
    int32_t* const bs8r = i8 ? a.bsum + (int64_t)m * nb : nullptr;
    float* const ftr = tabs ? a.f4t_buf + (int64_t)m * nb * 16 : nullptr;
    int16_t* const q16r = i16 ? a.q16 + (int64_t)m * Kp : nullptr;
    float* const s16r = i16 ? a.s16 + (int64_t)m * nb : nullptr;
    int32_t* const b16r = i16 ? a.b16 + (int64_t)m * nb : nullptr;
    auto load = [&](int64_t k0, __m512& v0, __m512& v1) {
      if (k0 + 32 <= K) {
        v0 = _mm512_loadu_ps(xm + k0);
        v1 = _mm512_loadu_ps(xm + k0 + 16);
      } else {  // zeros past K
        const int64_t rem = K - k0;
        const __mmask16 m0k = rem <= 0 ? 0 : rem >= 16 ? 0xffff : (__mmask16)((1u << rem) - 1);
        const __mmask16 m1k = rem <= 16 ? 0 : rem >= 32 ? 0xffff : (__mmask16)((1u << (rem - 16)) - 1);
        v0 = _mm512_maskz_loadu_ps(m0k, xm + k0);
        v1 = _mm512_maskz_loadu_ps(m1k, xm + k0 + 16);
      }
    };
    for (int64_t g0 = c0 / 32, ge = c1 / 32; g0 < ge; g0 += 16) {
      const int n = (int)std::min<int64_t>(16, ge - g0);
      const __mmask16 nm = (__mmask16)((1u << n) - 1);
      // a short group (a thread's few columns of a split row) block by block: the trees and the vector divisions cost
      // what several blocks' own reductions do
      if (n < kTreeMin) {
#pragma GCC unroll 1
        for (int j = 0; j < n; ++j) {
          const int64_t b = g0 + j, k0 = b * 32;
          __m512 v0, v1;
          load(k0, v0, v1);
          const float amax = hmax_abs(v0, v1);
          if (i8) {
            const float sc = amax / 127.f;
            const __m512 vi = _mm512_set1_ps(amax > 0 ? 127.f / amax : 0.f);
            const __m128i x0 = _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(v0, vi)));
            const __m128i x1 = _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(v1, vi)));
            const __m256i xb = _mm256_inserti128_si256(_mm256_castsi128_si256(x0), x1, 1);
            _mm256_storeu_si256((__m256i*)(q8r + k0), xb);
            s8r[b] = sc;
            bs8r[b] = _mm512_reduce_add_epi32(_mm512_zextsi256_si512(_mm256_dpbusd_epi32(_mm256_setzero_si256(), ones, xb)));
            if (tabs) _mm512_storeu_ps(ftr + b * 16, _mm512_mul_ps(b & 1 ? patB : patA, _mm512_set1_ps(0.5f * sc)));
          }
          if (i16) {
            const __m512 vi = _mm512_set1_ps(amax > 0 ? 32767.f / amax : 0.f);
            const __m512i q0 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v0, vi), nlim), lim));
            const __m512i q1 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v1, vi), nlim), lim));
            int16_t* q = q16r + k0;
            _mm256_storeu_si256((__m256i*)q, _mm512_cvtepi32_epi16(q0));
            _mm256_storeu_si256((__m256i*)(q + 16), _mm512_cvtepi32_epi16(q1));
            s16r[b] = amax / 32767.f;
            b16r[b] = _mm512_reduce_add_epi32(_mm512_add_epi32(q0, q1));
          }
        }
        continue;
      }
      // pass 1: the blocks' maxima
      __m512 mx[16];
      for (int j = 0; j < 16; ++j) mx[j] = zero;
#pragma GCC unroll 1
      for (int j = 0; j < n; ++j) {
        __m512 v0, v1;
        load((g0 + j) * 32, v0, v1);
        mx[tree_slot(j)] = _mm512_max_ps(_mm512_and_ps(v0, absm), _mm512_and_ps(v1, absm));
      }
      const __m512 amax = tree16(mx, fmax);
      // the 16 blocks' scales: amax / 127 and 127 / amax (0 for an all-zero block); int16 with 32767
      alignas(64) float inv8[16], sc8[16], inv16[16];
      if (i8) {
        _mm512_store_ps(inv8, _mm512_maskz_div_ps(_mm512_cmp_ps_mask(amax, zero, _CMP_GT_OQ), c127, amax));
        const __m512 s = _mm512_div_ps(amax, c127);
        _mm512_store_ps(sc8, s);
        _mm512_mask_storeu_ps(s8r + g0, nm, s);
      }
      if (i16) {
        _mm512_store_ps(inv16, _mm512_maskz_div_ps(_mm512_cmp_ps_mask(amax, zero, _CMP_GT_OQ), lim, amax));
        _mm512_mask_storeu_ps(s16r + g0, nm, _mm512_div_ps(amax, lim));
      }
      // pass 2: the integer rows and their block sums, by slot
      __m256i p8[16];  // int8: the stored bytes' sum in 8 parts
      __m512 s16[16];
      for (int j = 0; j < 16; ++j) p8[j] = _mm256_setzero_si256(), s16[j] = zero;
#pragma GCC unroll 1
      for (int j = 0; j < n; ++j) {
        const int64_t b = g0 + j, k0 = b * 32;
        __m512 v0, v1;
        load(k0, v0, v1);
        if (i8) {
          const __m512 vi = _mm512_set1_ps(inv8[j]);
          const __m128i x0 = _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(v0, vi)));
          const __m128i x1 = _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(v1, vi)));
          const __m256i xb = _mm256_inserti128_si256(_mm256_castsi128_si256(x0), x1, 1);
          _mm256_storeu_si256((__m256i*)(q8r + k0), xb);
          p8[tree_slot(j)] = _mm256_dpbusd_epi32(_mm256_setzero_si256(), ones, xb);
          if (tabs) _mm512_storeu_ps(ftr + b * 16, _mm512_mul_ps(b & 1 ? patB : patA, _mm512_set1_ps(0.5f * sc8[j])));
        }
        if (i16) {
          const __m512 vi = _mm512_set1_ps(inv16[j]);
          const __m512i q0 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v0, vi), nlim), lim));
          const __m512i q1 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v1, vi), nlim), lim));
          int16_t* q = q16r + k0;
          _mm256_storeu_si256((__m256i*)q, _mm512_cvtepi32_epi16(q0));
          _mm256_storeu_si256((__m256i*)(q + 16), _mm512_cvtepi32_epi16(q1));
          s16[tree_slot(j)] = _mm512_castsi512_ps(_mm512_add_epi32(q0, q1));
        }
      }
      if (i8) {
        __m512 t[8];
        for (int i = 0; i < 8; ++i) t[i] = _mm512_castsi512_ps(_mm512_inserti64x4(_mm512_castsi256_si512(p8[2 * i]), p8[2 * i + 1], 1));
        _mm512_mask_storeu_epi32(bs8r + g0, nm, _mm512_castps_si512(tree16_from8(t, iadd)));
      }
      if (i16) _mm512_mask_storeu_epi32(b16r + g0, nm, _mm512_castps_si512(tree16(s16, iadd)));
    }
  }
}

}  // namespace xeno
