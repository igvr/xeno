// FP8 e4m3 bytes of an E8S panel vector → bf16 pairs, shared by the AVX-512 and the AMX GEMV (gemv_avx512.cpp,
// gemv_e8_amx.cpp): both multiply the same words, so their results agree bit for bit.
//
// A 64 B vector holds 16 rows × 4 K in "unpack order" (formats.cpp e8_pos): unpacklo / unpackhi of (low byte, high
// byte) give 16 dword lanes each, lane r = row r, words = K (4v, 4v + 1) / (4v + 2, 4v + 3) — an AMX B-tile row as
// it is.
//
// Normal codes (e = 1..15, not the NaN code) are affine over GF(2) in the byte's bits, one vgf2p8affineqb each
// (1 uop, port 0) instead of a 128-entry vpermi2b (3 uops, 2 of them port 5):
//   bf16 = s | (e + 120) << 7 | m << 4, and e + 120 has the bits [e3, ~e3, ~e3, ~e3, ~e3, e2, e1, e0]
//   high byte = [s, e3, ~e3, ~e3, ~e3, ~e3, e2, e1]      low byte = [e0, m2, m1, m0, 0, 0, 0, 0]
// The 18 other codes (±0, the 7 denormals m · 2^-9, NaN) are not: a third affine map sends exactly them to bytes
// >= 0xF7 ([~(e3^e2), ~(e2^e1), ~(e1^e0), 1, ~e0, m2, m1, m0]: e = 0 → 0xF8 | m, e = 15 → 0xF0 | m, any other e clears
// one of the top three bits), one unsigned compare finds them, and a vector that holds one takes the byte tables
// (e8_pairs_tables). On Gaussian weights under a block absmax scale ~1e-4 of the codes have e = 0 (|w| < 2^-14.8 of
// the block maximum): under 1 % of the vectors, 6 % of the 512 B sub-blocks.
#pragma once
#include "core/common.h"
#include <immintrin.h>

namespace xeno {

// vgf2p8affineqb matrix: output bit i = parity(in & row[i]); the instruction reads row i from byte 7 − i of the qword
constexpr uint64_t gf2_rows(uint8_t b7, uint8_t b6, uint8_t b5, uint8_t b4, uint8_t b3, uint8_t b2, uint8_t b1, uint8_t b0) {
  return (uint64_t)b7 | (uint64_t)b6 << 8 | (uint64_t)b5 << 16 | (uint64_t)b4 << 24 | (uint64_t)b3 << 32 |
         (uint64_t)b2 << 40 | (uint64_t)b1 << 48 | (uint64_t)b0 << 56;
}
constexpr uint64_t kE8AffHi = gf2_rows(0x80, 0x40, 0x40, 0x40, 0x40, 0x40, 0x20, 0x10);  // ^ 0x3C
constexpr uint64_t kE8AffLo = gf2_rows(0x08, 0x04, 0x02, 0x01, 0, 0, 0, 0);
constexpr uint64_t kE8AffTst = gf2_rows(0x60, 0x30, 0x18, 0, 0x08, 0x04, 0x02, 0x01);    // ^ 0xF8
constexpr int kE8XorHi = 0x3C, kE8XorTst = 0xF8, kE8TstMin = 0xF7;

// bf16 of every e4m3 magnitude code, as byte tables (exact: e4m3 ⊂ bf16; the NaN code maps to a bf16 NaN): the
// reference of the affine maps and the decode of the vectors that hold a zero, a denormal or a NaN.
struct E8ByteTables {
  alignas(64) uint8_t hi[128];
  alignas(64) uint8_t lo[128];
};
constexpr uint16_t e4m3_bf16(int v) {  // v: magnitude code 0..127
  const int e = v >> 3, m = v & 7;
  if (e == 15 && m == 7) return 0x7FC0;
  if (e == 0) {  // m · 2^-9
    if (m == 0) return 0;
    if (m == 1) return (uint16_t)(118 << 7);
    if (m < 4) return (uint16_t)(119 << 7 | (m - 2) << 6);
    return (uint16_t)(120 << 7 | (m - 4) << 5);
  }
  return (uint16_t)((e + 120) << 7 | m << 4);
}
constexpr E8ByteTables make_e8_byte_tables() {
  E8ByteTables t{};
  for (int v = 0; v < 128; ++v) t.hi[v] = (uint8_t)(e4m3_bf16(v) >> 8), t.lo[v] = (uint8_t)(e4m3_bf16(v) & 0xff);
  return t;
}
inline constexpr E8ByteTables kE8Bytes = make_e8_byte_tables();

// bf16 pairs of one weight vector by the affine maps alone (wrong for a vector that holds a zero, a denormal or a
// NaN code: tst then has a byte >= kE8TstMin). `delta` ((e8m0 − 127) << 7 in every word, E8S sub-block scales) is
// added to the bf16 exponents — exact for the scales pack_e8s admits.
static inline __attribute__((always_inline)) __m512i e8_pairs_fast(__m512i w, __m512i delta, __m512i& wa, __m512i& wb) {
  const __m512i tst = _mm512_gf2p8affine_epi64_epi8(w, _mm512_set1_epi64((long long)kE8AffTst), kE8XorTst);
  const __m512i hb = _mm512_gf2p8affine_epi64_epi8(w, _mm512_set1_epi64((long long)kE8AffHi), kE8XorHi);
  const __m512i lb = _mm512_gf2p8affine_epi64_epi8(w, _mm512_set1_epi64((long long)kE8AffLo), 0);
  wa = _mm512_unpacklo_epi8(lb, hb);
  wb = _mm512_unpackhi_epi8(lb, hb);
  wa = _mm512_add_epi16(wa, delta);
  wb = _mm512_add_epi16(wb, delta);
  return tst;
}
static inline __attribute__((always_inline)) bool e8_any_odd(__m512i tst) {
  return _mm512_cmpge_epu8_mask(tst, _mm512_set1_epi8((char)kE8TstMin)) != 0;
}
// The same through the byte tables: every code (zeros stay zeros under the scale). 2 vpermi2b = 6 uops, 4 on port 5.
static inline __attribute__((always_inline)) void e8_pairs_tables(__m512i w, __m512i delta, __m512i& wa, __m512i& wb) {
  const __m512i mag = _mm512_and_si512(w, _mm512_set1_epi8(0x7f));
  const __m512i h = _mm512_permutex2var_epi8(_mm512_load_si512((const void*)kE8Bytes.hi), mag,
                                             _mm512_load_si512((const void*)(kE8Bytes.hi + 64)));
  const __m512i lb = _mm512_permutex2var_epi8(_mm512_load_si512((const void*)kE8Bytes.lo), mag,
                                              _mm512_load_si512((const void*)(kE8Bytes.lo + 64)));
  const __m512i hb = _mm512_ternarylogic_epi32(h, w, _mm512_set1_epi8((char)0x80), 0xF8);  // h | (w & 0x80)
  wa = _mm512_unpacklo_epi8(lb, hb);
  wb = _mm512_unpackhi_epi8(lb, hb);
  const __m512i nz = _mm512_set1_epi16(0x7FFF);
  wa = _mm512_mask_add_epi16(wa, _mm512_test_epi16_mask(wa, nz), wa, delta);
  wb = _mm512_mask_add_epi16(wb, _mm512_test_epi16_mask(wb, nz), wb, delta);
}
// bf16 pairs of one weight vector, any codes: the affine maps, the tables for a vector they do not cover.
static inline __attribute__((always_inline)) void e8_pairs(__m512i w, __m512i delta, __m512i& wa, __m512i& wb) {
  if (__builtin_expect(e8_any_odd(e8_pairs_fast(w, delta, wa, wb)), 0)) e8_pairs_tables(w, delta, wa, wb);
}

// (e8m0 − 127) << 7 in every word
static inline __m512i e8s_delta(uint8_t e) { return _mm512_set1_epi16((short)(((int)e - 127) << 7)); }

// MXCSR with flush-to-zero and denormals-are-zero for the scope of an fp8 GEMV: the AMX tile product always computes
// that way, and the AVX-512 FMA chains must round the same in every case.
struct E8Mxcsr {
  unsigned saved;
  E8Mxcsr() : saved(_mm_getcsr()) { _mm_setcsr(0x1F80 | 0x8000 | 0x0040); }
  ~E8Mxcsr() { _mm_setcsr(saved); }
};

}  // namespace xeno
