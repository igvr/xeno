// The i-quants' block decode shared by the AVX-512 GEMVs (gemv_gguf.cpp) and the AMX-INT8 kernel
// (gemm_gguf_amx.cpp): a block (32 K) of one panel half → its four groups' magnitudes (8 rows x 8 K per vector), their
// sign masks and the rows' scales. Layouts: gguf_quants.h.
#pragma once
#include "kernels/cpu/gguf_quants.h"
#include <immintrin.h>

namespace xeno {

struct IqConsts {
  __m512i aff512;  // bit i < 7 of a byte unchanged, bit 7 = the parity of bits 0-6
  __m512 tab;             // float(2 ls + 1)
  __m512i even;           // the even dword lanes of two vectors
  __m512i m511, m300;
  __m256i m0f;
  __m512i ms512, bsel[4];  // the sign fields of a qword's low word; the bits of its byte j
  IqConsts() {
    // (the row of result bit i of the affine transform is matrix byte 7 − i)
    aff512 = _mm512_set1_epi64(0x010204081020407fll);
    alignas(64) float t[16];
    for (int i = 0; i < 16; ++i) t[i] = (float)(2 * i + 1);
    tab = _mm512_load_ps(t);
    even = _mm512_set_epi32(30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
    m511 = _mm512_set1_epi64(511), m300 = _mm512_set1_epi64(0x300);
    m0f = _mm256_set1_epi32(15);
    ms512 = _mm512_set1_epi64(0x150e0700ll);
    for (int j = 0; j < 4; ++j) bsel[j] = _mm512_set1_epi64(0x0706050403020100ll + 0x0808080808080808ll * j);
  }
};
inline const IqConsts& iq_consts() {
  static const IqConsts k;
  return k;
}

// A block (32 K) of one panel half: the four groups' magnitudes and sign masks, the rows' scales per scale group
// (float(2 ls + 1) · d · u, 8 rows). A format with kOff > 0 (IQ1S) gives no masks: mag holds w + kOff as unsigned
// bytes (w the signed weight), so Σ w · x = Σ mag · x − kOff · Σ x (the Act's bsum) with nothing signed per row.
struct IqBlock {
  __m512i mag[4];
  __mmask64 k[4];
  __m256 sc[2];
};

inline __attribute__((always_inline)) __m256 iq_scale(__m256i ls, __m256 du, const IqConsts& C) {
  return _mm256_mul_ps(_mm512_castps512_ps256(_mm512_permutexvar_ps(_mm512_zextsi256_si512(ls), C.tab)), du);
}
// four 64-bit masks in a vector → the mask registers
inline __attribute__((always_inline)) void iq_masks_out(__m256i m4, __mmask64* k) {
  alignas(32) uint64_t m[4];
  _mm256_store_si256((__m256i*)m, m4);
  __asm__ volatile("" : : "r"(m) : "memory");  // the store stays a store: four loads into the mask registers
  k[0] = _cvtu64_mask64(m[0]), k[1] = _cvtu64_mask64(m[1]), k[2] = _cvtu64_mask64(m[2]), k[3] = _cvtu64_mask64(m[3]);
}
// the four mask registers of a block from its 8 rows' sign words (7-bit sign index of group j at bit 7 j): a row's word
// in a qword, its byte j = the sign bits of group j with their parity, picked into the mask bit by bit
inline __attribute__((always_inline)) void iq_masks7(__m256i sas, const IqConsts& C, __mmask64* k) {
  const __m512i sg = _mm512_gf2p8affine_epi64_epi8(_mm512_multishift_epi64_epi8(C.ms512, _mm512_cvtepu32_epi64(sas)), C.aff512, 0);
  k[0] = _mm512_bitshuffle_epi64_mask(sg, C.bsel[0]), k[1] = _mm512_bitshuffle_epi64_mask(sg, C.bsel[1]);
  k[2] = _mm512_bitshuffle_epi64_mask(sg, C.bsel[2]), k[3] = _mm512_bitshuffle_epi64_mask(sg, C.bsel[3]);
}

struct FmtIq2xxs {
  static constexpr int kOff = 0;
  static constexpr WFmt fmt = WFmt::IQ2XXS;
  static constexpr int NS = 1;
  static constexpr float unit = 0.125f;
  static inline __attribute__((always_inline)) void decode(const uint8_t* ch, int b, int h, __m256 du, const IqConsts& C, IqBlock& o) {
    const uint8_t* u = ch + 128 * b + 64 * h;
#pragma GCC unroll 4
    for (int j = 0; j < 4; ++j)
      o.mag[j] = _mm512_i64gather_epi64(_mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i*)(u + 8 * j))),
                                        (const long long*)k_iq2xxs_grid, 8);
    const __m256i sas = _mm256_load_si256((const __m256i*)(u + 32));
    iq_masks7(sas, C, o.k);
    o.sc[0] = iq_scale(_mm256_srli_epi32(sas, 28), du, C);
  }
};

struct FmtIq3xxs {
  static constexpr int kOff = 0;
  static constexpr WFmt fmt = WFmt::IQ3XXS;
  static constexpr int NS = 1;
  static constexpr float unit = 0.25f;
  static inline __attribute__((always_inline)) void decode(const uint8_t* ch, int b, int h, __m256 du, const IqConsts& C, IqBlock& o) {
    const uint8_t* u = ch + 128 * b + 64 * h;
#pragma GCC unroll 4
    for (int j = 0; j < 4; ++j)
      o.mag[j] = _mm512_i32gather_epi32(_mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*)(u + 16 * j))),
                                        (const int*)k_iq3xxs_grid, 4);
    const __m256i sas = _mm256_load_si256((const __m256i*)(ch + 512 + 64 * b + 32 * h));
    iq_masks7(sas, C, o.k);
    o.sc[0] = iq_scale(_mm256_srli_epi32(sas, 28), du, C);
  }
};

// the two scale groups of a block from the rows' scale bytes
inline __attribute__((always_inline)) void iq_scales2(const uint8_t* p, __m256 du, const IqConsts& C, IqBlock& o) {
  const __m256i sb = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)p));
  o.sc[0] = iq_scale(_mm256_and_si256(sb, C.m0f), du, C);
  o.sc[1] = iq_scale(_mm256_srli_epi32(sb, 4), du, C);
}

struct FmtIq2xs {
  static constexpr int kOff = 0;
  static constexpr WFmt fmt = WFmt::IQ2XS;
  static constexpr int NS = 2;
  static constexpr float unit = 0.125f;
  static inline __attribute__((always_inline)) void decode(const uint8_t* ch, int b, int h, __m256 du, const IqConsts& C, IqBlock& o) {
    const uint8_t* u = ch + 128 * b + 64 * h;
#pragma GCC unroll 4
    for (int j = 0; j < 4; ++j)
      o.mag[j] = _mm512_i64gather_epi64(
          _mm512_and_si512(_mm512_cvtepu16_epi64(_mm_load_si128((const __m128i*)(u + 16 * j))), C.m511),
          (const long long*)k_iq2xs_grid, 8);
    // the words' sign indices → bytes with their parity; word 8 j + rr → byte 8 j + rr: mask order
    const __m512i sg = _mm512_gf2p8affine_epi64_epi8(_mm512_srli_epi16(_mm512_load_si512((const void*)u), 9), C.aff512, 0);
    iq_masks_out(_mm512_cvtepi16_epi8(sg), o.k);
    iq_scales2(ch + 512 + 16 * b + 8 * h, du, C, o);
  }
};

struct FmtIq2s {
  static constexpr int kOff = 0;
  static constexpr WFmt fmt = WFmt::IQ2S;
  static constexpr int NS = 2;
  static constexpr float unit = 0.125f;
  static inline __attribute__((always_inline)) void decode(const uint8_t* ch, int b, int h, __m256 du, const IqConsts& C, IqBlock& o) {
    const uint8_t* lo = ch + 64 * b + 32 * h;
    const uint64_t* sg = (const uint64_t*)(ch + 256 + 64 * b + 32 * h);
    const __m512i qh = _mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i*)(ch + 512 + 16 * b + 8 * h)));
#pragma GCC unroll 4
    for (int j = 0; j < 4; ++j) {
      const __m512i l = _mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i*)(lo + 8 * j)));
      // index bits 8-9 of group j are qh's bits 2 j, 2 j + 1
      const __m512i idx = _mm512_ternarylogic_epi64(l, _mm512_slli_epi64(qh, 8 - 2 * j), C.m300, 0xF8);
      o.mag[j] = _mm512_i64gather_epi64(idx, (const long long*)k_iq2s_grid, 8);
      o.k[j] = _cvtu64_mask64(sg[j]);
    }
    iq_scales2(ch + 576 + 16 * b + 8 * h, du, C, o);
  }
};

// IQ1S: the grid's -1 / 0 / +1 bytes as 8 g + 9 (1, 9, 17), so that adding the block's delta sign (±1 per row) gives
// w + 9 for w = 8 (g ± 1/8) in {-9, -7, -1, 1, 7, 9}; unit 1/8: ggml's d · (2 ls + 1) · (g ± 1/8)
inline const uint64_t* iq1s_grid9() {
  static const struct T {
    alignas(64) uint64_t v[2048];
    T() {
      for (int i = 0; i < 2048; ++i) {
        uint64_t e = 0;
        for (int j = 0; j < 8; ++j) e |= (uint64_t)(uint8_t)(8 * (int8_t)(k_iq1s_grid[i] >> (8 * j)) + 9) << (8 * j);
        v[i] = e;
      }
    }
  } t;
  return t.v;
}
struct FmtIq1s {
  static constexpr WFmt fmt = WFmt::IQ1S;
  static constexpr int NS = 1;
  static constexpr int kOff = 9;
  static constexpr float unit = 0.125f;
  static inline __attribute__((always_inline)) void decode(const uint8_t* ch, int b, int h, __m256 du, const IqConsts& C, IqBlock& o) {
    const uint8_t* lo = ch + 64 * b + 32 * h;
    const __m128i qh16 = _mm_load_si128((const __m128i*)(ch + 256 + 32 * b + 16 * h));
    const __m512i qh = _mm512_cvtepu16_epi64(qh16);
    // a row's delta: −1/8 (bit 15 set) → −1 in every byte of its lane, else +1
    const __m512i sv = _mm512_mask_blend_epi64(_mm512_test_epi64_mask(qh, _mm512_set1_epi64(0x8000)), _mm512_set1_epi8(1),
                                               _mm512_set1_epi8(-1));
    const uint64_t* g9 = iq1s_grid9();
#pragma GCC unroll 4
    for (int j = 0; j < 4; ++j) {
      const __m512i l = _mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i*)(lo + 8 * j)));
      // index bits 8-10 of group j are qh's bits 3 j .. 3 j + 2
      const __m512i hi = j < 3 ? _mm512_slli_epi64(qh, 8 - 3 * j) : _mm512_srli_epi64(qh, 1);
      const __m512i idx = _mm512_ternarylogic_epi64(l, hi, _mm512_set1_epi64(0x700), 0xF8);
      o.mag[j] = _mm512_add_epi8(_mm512_i64gather_epi64(idx, (const long long*)g9, 8), sv);
    }
    o.sc[0] = iq_scale(_mm256_and_si256(_mm256_srli_epi32(_mm256_cvtepu16_epi32(qh16), 12), _mm256_set1_epi32(7)), du, C);
  }
};

// group j of a block as signed bytes (the AMX image, the activations-offset GEMV)
template <class F>
inline __attribute__((always_inline)) __m512i iq_signed(const IqBlock& B, int j) {
  if constexpr (F::kOff > 0) return _mm512_sub_epi8(B.mag[j], _mm512_set1_epi8((char)F::kOff));
  else return _mm512_mask_sub_epi8(B.mag[j], B.k[j], _mm512_setzero_si512(), B.mag[j]);
}
// one scale group's integer sum over its 8-K groups j0 .. j1 − 1 for one activation row xq (int8, the group's first K)
// and that row's Σ x over the scale group (kOff formats): two dword sums per row in a qword lane, the correction in
// the even one
template <class F>
inline __attribute__((always_inline)) __m512i iq_dot(const IqBlock& B, int j0, int j1, const int8_t* xq, int32_t xsum) {
  const __m512i zero = _mm512_setzero_si512();
  __m512i s = F::kOff > 0 ? _mm512_maskz_set1_epi32(0x5555, -F::kOff * xsum) : zero;
#pragma GCC unroll 4
  for (int j = j0; j < j1; ++j) {
    const __m512i xb = _mm512_set1_epi64(*(const int64_t*)(xq + 8 * (j - j0)));
    if constexpr (F::kOff > 0) s = _mm512_dpbusd_epi32(s, B.mag[j], xb);
    else s = _mm512_dpbusd_epi32(s, B.mag[j], _mm512_mask_sub_epi8(xb, B.k[j], zero, xb));
  }
  return s;
}

// ---- Q5K: the decode shared by the GEMVs and the bf16 dequantisation of the large-M GEMM
struct Q5kScales {
  __m512 a, b;  // d · sc, dmin · m of the 16 rows
};
// the fp16 scales of the 16 rows in a 256-K entry of the tail: they hold for its 8 blocks
struct Q5kRow {
  __m512 d, dmin;
};
inline __attribute__((always_inline)) Q5kRow q5k_row(const uint8_t* t) {
  return {_mm512_cvtph_ps(_mm256_load_si256((const __m256i*)t)), _mm512_cvtph_ps(_mm256_load_si256((const __m256i*)(t + 32)))};
}
// block ib (0..7) of a 256-K entry of the tail (R: q5k_row of the entry)
inline __attribute__((always_inline)) Q5kScales q5k_scales(const uint8_t* t, int ib, const Q5kRow& R) {
  const __m512 d = R.d, dmin = R.dmin;
  const uint8_t* q = t + 64;
  const __m128i m3f = _mm_set1_epi8(0x3f), m0f = _mm_set1_epi8(0x0f), m03 = _mm_set1_epi8(0x03);
  __m128i sc, mn;
  if (ib < 4) {
    sc = _mm_and_si128(_mm_load_si128((const __m128i*)(q + 16 * ib)), m3f);
    mn = _mm_and_si128(_mm_load_si128((const __m128i*)(q + 16 * (ib + 4))), m3f);
  } else {
    const __m128i x = _mm_load_si128((const __m128i*)(q + 16 * (ib + 4)));
    const __m128i hs = _mm_and_si128(_mm_srli_epi16(_mm_load_si128((const __m128i*)(q + 16 * (ib - 4))), 6), m03);
    const __m128i hm = _mm_and_si128(_mm_srli_epi16(_mm_load_si128((const __m128i*)(q + 16 * ib)), 6), m03);
    sc = _mm_or_si128(_mm_and_si128(x, m0f), _mm_slli_epi16(hs, 4));
    mn = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(x, 4), m0f), _mm_slli_epi16(hm, 4));
  }
  return {_mm512_mul_ps(d, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(sc))), _mm512_mul_ps(dmin, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(mn)))};
}
inline __attribute__((always_inline)) Q5kScales q5k_scales(const uint8_t* t, int ib) { return q5k_scales(t, ib, q5k_row(t)); }
// the 8 code vectors (16 rows x 4 K, u8) of block b of a chunk
inline __attribute__((always_inline)) void q5k_codes(const uint8_t* ch, int b, __m512i* u) {
  const __m512i m0f = _mm512_set1_epi8(0x0f), c16 = _mm512_set1_epi8(16);
  const uint8_t* nb = ch + 64 * 8 * (b >> 1);
  const uint64_t* hb = (const uint64_t*)(ch + 1024 + 64 * b);
#pragma GCC unroll 8
  for (int j = 0; j < 8; ++j) {
    const __m512i w = _mm512_load_si512((const void*)(nb + 64 * j));
    const __m512i n = _mm512_and_si512(b & 1 ? _mm512_srli_epi16(w, 4) : w, m0f);
    u[j] = _mm512_mask_add_epi8(n, _cvtu64_mask64(hb[j]), n, c16);
  }
}

// ---- Q2K / Q6K: the codes of block b of a chunk (16 rows x 4 K per vector; vectors 0-3: 16-K group 2 b, 4-7: 2 b + 1)
// Q2K: the chunk's 8 code vectors as loaded (v8), the 2-bit codes of block b at bit 2 b of each byte
inline __attribute__((always_inline)) void q2k_codes(const __m512i* v8, int b, __m512i* u) {
  const __m512i m03 = _mm512_set1_epi8(3);
#pragma GCC unroll 8
  for (int v = 0; v < 8; ++v) u[v] = _mm512_and_si512(_mm512_srli_epi16(v8[v], 2 * b), m03);
}
// the 8 code vectors (16 rows x 4 K, 0..63) of block b of a Q6K chunk (a panel is 32-byte aligned: unaligned loads)
inline __attribute__((always_inline)) void q6k_codes(const uint8_t* ch, int b, __m512i* u) {
  const __m512i m0f = _mm512_set1_epi8(0x0f), m03 = _mm512_set1_epi8(3);
  const uint8_t* nb = ch + 64 * 8 * (b & 1);
#pragma GCC unroll 8
  for (int j = 0; j < 8; ++j) {
    const __m512i l = _mm512_loadu_si512((const void*)(nb + 64 * j));
    const __m512i n = _mm512_and_si512(b >> 1 ? _mm512_srli_epi16(l, 4) : l, m0f);
    const __m512i hb = _mm512_and_si512(_mm512_srli_epi16(_mm512_loadu_si512((const void*)(ch + 1024 + 64 * j)), 2 * b), m03);
    u[j] = _mm512_or_si512(n, _mm512_slli_epi16(hb, 4));
  }
}

}  // namespace xeno
