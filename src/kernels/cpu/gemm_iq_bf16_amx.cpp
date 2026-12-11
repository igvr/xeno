// The GGUF i-quants (IQ2XXS, IQ2XS, IQ2S, IQ3XXS, IQ1S) over bf16 activation rows on AMX-BF16: the weights looked
// up once per (panel, super pass of up to a few passes of 64 rows) and every sum kept in its tile from the first K to
// the last (compiled with -mamx-tile -mamx-bf16).
//
// A tile product takes the same time whatever its K depth, and an int8 product has to leave its tile at every scale
// group (gemm_gguf_amx.cpp: a store and a float epilogue per 32 or 16 K). In bf16 both scales fold into the operands,
// so a product is 32 K of 16 weight rows under 16 activation rows and nothing else:
//   * A = the weights, row-major: tile row n = the 32 K of a block as bf16(d · (ls + ½) · u · magnitude · sign), each
//     the file's value rounded to bf16 once (the value itself is exact in fp32);
//   * B = the activations, K-major: line l = a K pair of the 16 rows of a group — the rows' bf16 values transposed
//     once per call;
//   * C[n][row] accumulates over the blocks of the whole K range; four C tiles = 64 rows per pass over a panel;
//     the later passes of a super pass multiply by the image the first one stored (super_rows).
// A cell's operations do not depend on the rows beside it, the panel range or the call's row count.
//
// The image of a block: a gather fills a vector with the codebook entries of two rows (2 x 32 K, one byte per
// weight: a table of magnitude codes in the image's byte order), a mask add puts the sign into the code, and one
// word permute per parity looks the bf16 words up in the two rows' table of 16 (magnitude, sign, scale group) values
// — the even bytes give the first 16 words of an image row, the odd bytes the last 16, so no interleave is needed:
// the K order inside a tile row is the activation lines' order (Fc::kap).
#include <immintrin.h>

#include <algorithm>
#include <vector>

#include "core/check.h"
#include "core/common.h"
#include "core/trace.h"
#include "kernels/cpu/gemm_amx.h"
#include "kernels/cpu/gemv.h"
#include "kernels/cpu/gguf_iq.h"

namespace xeno {

namespace {

struct alignas(64) TileCfg {
  uint8_t palette = 1, start_row = 0;
  uint8_t reserved[14] = {0};
  uint16_t colsb[16] = {0};
  uint8_t rows[16] = {0};
};

constexpr int kTok = 64;  // rows per pass: the four C tiles
constexpr int kWpf = 2;   // weight stream: chunks ahead of the one being looked up

// Image byte p of a codebook entry holds the entry's weight kPos[p]: the even bytes are consecutive weights, and so
// are the odd ones
constexpr int kPos8[8] = {0, 4, 1, 5, 2, 6, 3, 7};
constexpr int kPos4[8] = {0, 2, 1, 3, 4, 6, 5, 7};  // two 4-weight entries of a group

// Codes instead of magnitudes: a table word index is 2 · code (+ 1: second scale group) + 8 · sign (+ 16: second row)
// for the 8-weight codebooks, code + 8 · sign (+ 16) for IQ3XXS
struct Tables {
  alignas(64) uint64_t xxs[256], xs[512], s2[1024];
  alignas(64) uint32_t x3[256];
  // IQ1S by index: the grid's -1 / 0 / +1 as codes 0 / 2 / 4 (2 · (g + 1)); the delta's sign is the mask add (bit 3)
  alignas(64) uint64_t i1[2048];
  Tables() {
    for (int i = 0; i < 2048; ++i) {
      uint64_t v = 0;
      for (int p = 0; p < 8; ++p) v |= (uint64_t)(2 * ((int8_t)(k_iq1s_grid[i] >> (8 * kPos8[p])) + 1)) << (8 * p);
      i1[i] = v;
    }
    auto fill8 = [](uint64_t* t, const uint64_t* g, int n) {
      for (int i = 0; i < n; ++i) {
        uint64_t v = 0;
        for (int p = 0; p < 8; ++p) {
          const int m = (int)((g[i] >> (8 * kPos8[p])) & 0xff);
          XENO_CHECK(m == 8 || m == 25 || m == 43, "i-quant codebook: magnitude {}", m);
          v |= (uint64_t)(m == 8 ? 0 : m == 25 ? 2 : 4) << (8 * p);
        }
        t[i] = v;
      }
    };
    fill8(xxs, k_iq2xxs_grid, 256), fill8(xs, k_iq2xs_grid, 512), fill8(s2, k_iq2s_grid, 1024);
    for (int i = 0; i < 256; ++i) {
      uint32_t v = 0;
      for (int p = 0; p < 4; ++p) {
        const int m = (int)((k_iq3xxs_grid[i] >> (8 * kPos4[p])) & 0xff);
        XENO_CHECK(m == 62 || (m <= 52 && (m & 7) == 4), "IQ3XXS codebook: magnitude {}", m);
        v |= (uint32_t)(m >> 3) << (8 * p);
      }
      x3[i] = v;
    }
  }
};
const Tables g_tab;

// A format's constants. X = the gathered vector of rows (2 i, 2 i + 1) of a panel half: bytes 0-31 the first row's
// 32 K, 32-63 the second's.
struct Fc {
  __m512i ictl[4];  // index bytes of a half-block → the gather indices of X i
  __m512i offs[2];  // the table word index beside the code: by image byte, for X i even / odd (Lut)
  __m512 cm;        // table word i = bf16(scale · cm[i])
  __m512i aff;      // sign byte → its bits in image byte order (bit 7 of a 7-bit field: the parity)
  __m512i sctl;     // sign fields of a half-block → mask order (byte 8 i + 4 r + j)
  uint8_t kap[16];  // the K pair of tile line l
};

uint64_t aff_matrix(const int* pos, bool parity) {
  uint64_t m = 0;
  for (int p = 0; p < 8; ++p)  // (the row of result bit p is matrix byte 7 − p)
    m |= (parity && pos[p] == 7 ? 0x7full : 1ull << pos[p]) << (8 * (7 - p));
  return m;
}

// idx(i, r, e) → source byte of entry e (along K) of row 2 i + r; nb bytes per index, w bytes per gather lane; the
// other bytes of a lane read source byte `rest`
template <class Idx> void make_ictl(Fc& f, int w, int nb, int rest, Idx&& idx) {
  for (int i = 0; i < 4; ++i) {
    alignas(64) uint8_t c[64];
    memset(c, rest, 64);
    for (int r = 0; r < 2; ++r)
      for (int e = 0; e < 32 / w; ++e)
        for (int t = 0; t < nb; ++t) c[(r * (32 / w) + e) * w + t] = (uint8_t)(idx(i, r, e) + t);
    f.ictl[i] = _mm512_load_si512(c);
  }
}
// How a format's table of bf16 words is laid out (a word index is 5 bits, its code and sign bits the low four):
//   Rows:   one scale per row and block, three magnitudes: bit 0 = the row of X, 16 words serve an X, a table two
//   Groups: two scale groups per row: bit 0 = the group, bit 4 = the row
//   Wide:   eight magnitudes: bit 4 = the row
enum class Lut { Rows, Groups, Wide };

// words: the 16 values of a table (word index bits 1-3) instead of sign · magnitude
void make_common(Fc& f, Lut lut, const int* pos, bool parity, const float* words = nullptr) {
  const bool iq3 = lut == Lut::Wide;
  for (int odd = 0; odd < 2; ++odd) {
    alignas(64) uint8_t o[64];
    for (int p = 0; p < 64; ++p) {
      const int row = p >= 32, grp = (p & 31) >= 16;
      o[p] = (uint8_t)(lut == Lut::Rows ? row + 16 * odd : lut == Lut::Groups ? grp + 16 * row : 16 * row);
    }
    f.offs[odd] = _mm512_load_si512(o);
  }
  alignas(64) float cm[16];
  static const float mag2[4] = {8, 25, 43, 0}, mag3[8] = {4, 12, 20, 28, 36, 44, 52, 62};
  for (int i = 0; i < 16; ++i) cm[i] = words ? words[i] : (i & 8 ? -1.f : 1.f) * (iq3 ? mag3[i & 7] : mag2[(i >> 1) & 3]);
  f.cm = _mm512_load_ps(cm);
  f.aff = _mm512_set1_epi64((long long)aff_matrix(pos, parity));
  // word p of an image row: p < 16 the even bytes, else the odd ones
  for (int l = 0; l < 16; ++l) {
    const int b = 4 * (l & 7) + (l >> 3);  // image byte of the line's first weight (2 l or 2 (l − 8) + 1, as byte 2 p)
    const int k = iq3 ? 4 * (b >> 2) + pos[b & 3] : 8 * (b >> 3) + pos[b & 7];
    f.kap[l] = (uint8_t)(k >> 1);
  }
}

struct BXxs {
  static constexpr WFmt fmt = WFmt::IQ2XXS;
  static constexpr Lut lut = Lut::Rows;
  static constexpr float unit = 0.125f;
  static const Fc& fc() {
    static const Fc f = [] {
      Fc f;
      make_ictl(f, 8, 1, 63, [](int i, int r, int e) { return 8 * e + 2 * i + r; });  // (S: byte 63 is zero)
      make_common(f, lut, kPos8, true);
      // the 7-bit sign fields of two rows' words side by side in a qword → a byte per (row, group)
      f.sctl = _mm512_set1_epi64(0x352e2720150e0700ll);
      return f;
    }();
    return f;
  }
  static inline __attribute__((always_inline)) void prep(const uint8_t* ch, int b, int h, __m256 du, const IqConsts& C, const Fc& K, __m512i& S,
                                                         uint64_t* km, __m256& s0, __m256& s1) {
    const uint8_t* u = ch + 128 * b + 64 * h;
    S = _mm512_zextsi256_si512(_mm256_load_si256((const __m256i*)u));
    const __m256i sas = _mm256_load_si256((const __m256i*)(u + 32));
    _mm256_store_si256((__m256i*)km, _mm256_gf2p8affine_epi64_epi8(_mm256_multishift_epi64_epi8(_mm512_castsi512_si256(K.sctl), sas),
                                                                   _mm512_castsi512_si256(K.aff), 0));
    s0 = s1 = iq_scale(_mm256_srli_epi32(sas, 28), du, C);
  }
  static inline __attribute__((always_inline)) __m512i gather(__m512i S, const Fc& K, int i, const IqConsts&) {
    return _mm512_i64gather_epi64(_mm512_permutexvar_epi8(K.ictl[i], S), (const long long*)g_tab.xxs, 8);
  }
};

struct BX3 {
  static constexpr WFmt fmt = WFmt::IQ3XXS;
  static constexpr Lut lut = Lut::Wide;
  static constexpr float unit = 0.25f;
  static const Fc& fc() {
    static const Fc f = [] {
      Fc f;
      make_ictl(f, 4, 1, 0, [](int i, int r, int e) { return 16 * (e >> 1) + 2 * (2 * i + r) + (e & 1); });
      make_common(f, lut, kPos4, true);
      f.sctl = _mm512_set1_epi64(0x352e2720150e0700ll);
      return f;
    }();
    return f;
  }
  static inline __attribute__((always_inline)) void prep(const uint8_t* ch, int b, int h, __m256 du, const IqConsts& C, const Fc& K, __m512i& S,
                                                         uint64_t* km, __m256& s0, __m256& s1) {
    S = _mm512_loadu_si512((const void*)(ch + 128 * b + 64 * h));  // (a panel is 32-byte aligned)
    const __m256i sas = _mm256_load_si256((const __m256i*)(ch + 512 + 64 * b + 32 * h));
    _mm256_store_si256((__m256i*)km, _mm256_gf2p8affine_epi64_epi8(_mm256_multishift_epi64_epi8(_mm512_castsi512_si256(K.sctl), sas),
                                                                   _mm512_castsi512_si256(K.aff), 0));
    s0 = s1 = iq_scale(_mm256_srli_epi32(sas, 28), du, C);
  }
  static inline __attribute__((always_inline)) __m512i gather(__m512i S, const Fc& K, int i, const IqConsts&) {
    return _mm512_i32gather_epi32(_mm512_and_si512(_mm512_permutexvar_epi8(K.ictl[i], S), _mm512_set1_epi32(255)), (const int*)g_tab.x3, 4);
  }
};

struct BI1 {
  static constexpr WFmt fmt = WFmt::IQ1S;
  static constexpr Lut lut = Lut::Rows;
  static constexpr float unit = 0.125f;
  static const Fc& fc() {
    static const Fc f = [] {
      Fc f;
      // S: the index low bytes (8 j + rr), then at 32 + 2 rr the rows' qh words. A gather lane (row r of X i, group e)
      // gets [index bits 0-7][qh low][qh high]; aff holds the multishift control that moves qh bits 3 e .. 3 e + 2 to
      // the lane's bits 8-10 (sctl: unused)
      for (int i = 0; i < 4; ++i) {
        alignas(64) uint8_t c[64] = {0};
        for (int r = 0; r < 2; ++r)
          for (int e = 0; e < 4; ++e) {
            c[(4 * r + e) * 8] = (uint8_t)(8 * e + 2 * i + r);
            c[(4 * r + e) * 8 + 1] = (uint8_t)(32 + 2 * (2 * i + r));
            c[(4 * r + e) * 8 + 2] = (uint8_t)(32 + 2 * (2 * i + r) + 1);
          }
        f.ictl[i] = _mm512_load_si512(c);
      }
      // word index 2 (g + 1) + 8 · (delta < 0) (+ the row bit): 8 (g ± 1/8) = 8 g ± 1
      alignas(64) float w[16];
      for (int i = 0; i < 16; ++i) w[i] = (i >> 1 & 3) == 3 ? 0.f : 8.f * ((i >> 1 & 3) - 1) + (i & 8 ? -1.f : 1.f);
      make_common(f, lut, kPos8, false, w);
      alignas(64) uint8_t ms[64] = {0};
      for (int l = 0; l < 8; ++l) ms[8 * l] = 0, ms[8 * l + 1] = (uint8_t)(8 + 3 * (l & 3));
      f.aff = _mm512_load_si512(ms);
      f.sctl = _mm512_setzero_si512();
      return f;
    }();
    return f;
  }
  static inline __attribute__((always_inline)) void prep(const uint8_t* ch, int b, int h, __m256 du, const IqConsts& C, const Fc&, __m512i& S,
                                                         uint64_t* km, __m256& s0, __m256& s1) {
    const __m128i qh16 = _mm_load_si128((const __m128i*)(ch + 256 + 32 * b + 16 * h));
    S = _mm512_inserti32x4(_mm512_zextsi256_si512(_mm256_load_si256((const __m256i*)(ch + 64 * b + 32 * h))), qh16, 2);
    // the mask add of X i (rows 2 i, 2 i + 1: 32 bytes each) = the rows' delta signs
    static constexpr uint64_t kHalf[4] = {0, 0xffffffffull, 0xffffffff00000000ull, ~0ull};
    const unsigned dm = _mm_movepi16_mask(qh16);
    km[0] = kHalf[dm & 3], km[1] = kHalf[dm >> 2 & 3], km[2] = kHalf[dm >> 4 & 3], km[3] = kHalf[dm >> 6 & 3];
    s0 = s1 = iq_scale(_mm256_and_si256(_mm256_srli_epi32(_mm256_cvtepu16_epi32(qh16), 12), _mm256_set1_epi32(7)), du, C);
  }
  static inline __attribute__((always_inline)) __m512i gather(__m512i S, const Fc& K, int i, const IqConsts&) {
    const __m512i v = _mm512_multishift_epi64_epi8(K.aff, _mm512_permutexvar_epi8(K.ictl[i], S));
    return _mm512_i64gather_epi64(_mm512_and_si512(v, _mm512_set1_epi64(0x7ff)), (const long long*)g_tab.i1, 8);
  }
};

inline __attribute__((always_inline)) void scales2(const uint8_t* p, __m256 du, const IqConsts& C, __m256& s0, __m256& s1) {
  const __m256i sb = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)p));
  s0 = iq_scale(_mm256_and_si256(sb, C.m0f), du, C);
  s1 = iq_scale(_mm256_srli_epi32(sb, 4), du, C);
}

struct BXs {
  static constexpr WFmt fmt = WFmt::IQ2XS;
  static constexpr Lut lut = Lut::Groups;
  static constexpr float unit = 0.125f;
  static const Fc& fc() {
    static const Fc f = [] {
      Fc f;
      make_ictl(f, 8, 2, 0, [](int i, int r, int e) { return 2 * (8 * e + 2 * i + r); });
      make_common(f, lut, kPos8, true);
      alignas(64) uint8_t s[64] = {0};
      for (int i = 0; i < 4; ++i)
        for (int r = 0; r < 2; ++r)
          for (int j = 0; j < 4; ++j) s[8 * i + 4 * r + j] = (uint8_t)(2 * (8 * j + 2 * i + r));
      f.sctl = _mm512_load_si512(s);
      return f;
    }();
    return f;
  }
  static inline __attribute__((always_inline)) void prep(const uint8_t* ch, int b, int h, __m256 du, const IqConsts& C, const Fc& K, __m512i& S,
                                                         uint64_t* km, __m256& s0, __m256& s1) {
    S = _mm512_loadu_si512((const void*)(ch + 128 * b + 64 * h));  // (a panel is 32-byte aligned)
    const __m512i sg = _mm512_gf2p8affine_epi64_epi8(_mm512_srli_epi16(S, 9), K.aff, 0);
    _mm256_store_si256((__m256i*)km, _mm512_castsi512_si256(_mm512_permutexvar_epi8(K.sctl, sg)));
    scales2(ch + 512 + 16 * b + 8 * h, du, C, s0, s1);
  }
  static inline __attribute__((always_inline)) __m512i gather(__m512i S, const Fc& K, int i, const IqConsts& C) {
    return _mm512_i64gather_epi64(_mm512_and_si512(_mm512_permutexvar_epi8(K.ictl[i], S), C.m511),
                                  (const long long*)g_tab.xs, 8);
  }
};

struct BS2 {
  static constexpr WFmt fmt = WFmt::IQ2S;
  static constexpr Lut lut = Lut::Groups;
  static constexpr float unit = 0.125f;
  static const Fc& fc() {
    static const Fc f = [] {
      Fc f;
      // S: the index low bytes (8 j + rr), then at 32 + 8 j + rr the index bits 8-9
      for (int i = 0; i < 4; ++i) {
        alignas(64) uint8_t c[64] = {0};
        for (int r = 0; r < 2; ++r)
          for (int j = 0; j < 4; ++j) {
            c[(4 * r + j) * 8] = (uint8_t)(8 * j + 2 * i + r);
            c[(4 * r + j) * 8 + 1] = (uint8_t)(32 + 8 * j + 2 * i + r);
          }
        f.ictl[i] = _mm512_load_si512(c);
      }
      make_common(f, lut, kPos8, false);
      alignas(64) uint8_t s[64] = {0};
      for (int i = 0; i < 4; ++i)
        for (int r = 0; r < 2; ++r)
          for (int j = 0; j < 4; ++j) s[8 * i + 4 * r + j] = (uint8_t)(8 * j + 2 * i + r);
      f.sctl = _mm512_load_si512(s);
      return f;
    }();
    return f;
  }
  static inline __attribute__((always_inline)) void prep(const uint8_t* ch, int b, int h, __m256 du, const IqConsts& C, const Fc& K, __m512i& S,
                                                         uint64_t* km, __m256& s0, __m256& s1) {
    const __m256i lo = _mm256_load_si256((const __m256i*)(ch + 64 * b + 32 * h));
    // index bits 8-9 of group j: bits 2 j, 2 j + 1 of the row's qh byte
    const __m256i qh = _mm256_set1_epi64x(*(const long long*)(ch + 512 + 16 * b + 8 * h));
    const __m256i hi = _mm256_and_si256(_mm256_srlv_epi64(qh, _mm256_set_epi64x(6, 4, 2, 0)), _mm256_set1_epi8(3));
    S = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
    const __m256i sg = _mm256_load_si256((const __m256i*)(ch + 256 + 64 * b + 32 * h));
    _mm256_store_si256((__m256i*)km, _mm256_gf2p8affine_epi64_epi8(_mm256_permutexvar_epi8(_mm512_castsi512_si256(K.sctl), sg),
                                                                   _mm512_castsi512_si256(K.aff), 0));
    scales2(ch + 576 + 16 * b + 8 * h, du, C, s0, s1);
  }
  static inline __attribute__((always_inline)) __m512i gather(__m512i S, const Fc& K, int i, const IqConsts&) {
    return _mm512_i64gather_epi64(_mm512_and_si512(_mm512_permutexvar_epi8(K.ictl[i], S), _mm512_set1_epi64(0x3ff)), (const long long*)g_tab.s2, 8);
  }
};

// Half h (8 rows) of block b of a chunk → its 8 tile rows of 64 B in the block's image (du: the rows' d · u)
template <class F>
inline __attribute__((always_inline)) void decode_half(const uint8_t* ch, int b, int h, __m256 du, const IqConsts& C, const Fc& K, uint8_t* img) {
  const __m512i c8 = _mm512_set1_epi8(8);
  alignas(32) uint64_t km[4];
  alignas(64) double pf[8];  // scale pairs: Rows: (row 2 i, 2 i + 1) at i; else (group 0, group 1) of row r at kRow[r]
  __m512i S;
  __m256 s0, s1;
  F::prep(ch, b, h, du, C, K, S, km, s0, s1);
  if constexpr (F::lut == Lut::Rows) {
    _mm256_store_pd(pf, _mm256_castps_pd(s0));
  } else {  // rows 0 1 4 5, then 2 3 6 7
    _mm256_store_pd(pf, _mm256_castps_pd(_mm256_unpacklo_ps(s0, s1)));
    _mm256_store_pd(pf + 4, _mm256_castps_pd(_mm256_unpackhi_ps(s0, s1)));
  }
  __asm__ volatile("" : : "r"(km), "r"(pf) : "memory");  // both stay stores: mask and broadcast loads, no shuffles
  static constexpr int kRow[8] = {0, 1, 4, 5, 2, 3, 6, 7};
  __m512i lut = _mm512_setzero_si512();
#pragma GCC unroll 4
  for (int i = 0; i < 4; ++i) {
    __m512i X = F::gather(S, K, i, C);
    if constexpr (F::lut == Lut::Rows) {
      if ((i & 1) == 0)  // words 0-15: X i, 16-31: X i + 1
        lut = (__m512i)_mm512_cvtne2ps_pbh(_mm512_mul_ps(_mm512_castpd_ps(_mm512_set1_pd(pf[i + 1])), K.cm),
                                           _mm512_mul_ps(_mm512_castpd_ps(_mm512_set1_pd(pf[i])), K.cm));
    } else {  // words 0-15: the first row's
      lut = (__m512i)_mm512_cvtne2ps_pbh(_mm512_mul_ps(_mm512_castpd_ps(_mm512_set1_pd(pf[kRow[2 * i + 1]])), K.cm),
                                         _mm512_mul_ps(_mm512_castpd_ps(_mm512_set1_pd(pf[kRow[2 * i]])), K.cm));
    }
    X = _mm512_or_si512(X, K.offs[i & 1]);
    X = _mm512_mask_add_epi8(X, _cvtu64_mask64(km[i]), X, c8);
    const __m512i E = _mm512_permutexvar_epi16(X, lut), O = _mm512_permutexvar_epi16(_mm512_srli_epi16(X, 8), lut);
    uint8_t* r = img + 64 * (8 * h + 2 * i);
    _mm256_store_si256((__m256i*)r, _mm512_castsi512_si256(E));
    _mm256_store_si256((__m256i*)(r + 32), _mm512_castsi512_si256(O));
    _mm256_store_si256((__m256i*)(r + 64), _mm512_extracti64x4_epi64(E, 1));
    _mm256_store_si256((__m256i*)(r + 96), _mm512_extracti64x4_epi64(O, 1));
  }
}

// 16 vectors of 16 dwords → t[c] = dword c of every vector
inline __attribute__((always_inline)) void transpose16(const __m512i* r, __m512i* t) {
  __m512i u[16], v[16];
#pragma GCC unroll 8
  for (int a = 0; a < 8; ++a) u[2 * a] = _mm512_unpacklo_epi32(r[2 * a], r[2 * a + 1]), u[2 * a + 1] = _mm512_unpackhi_epi32(r[2 * a], r[2 * a + 1]);
#pragma GCC unroll 4
  for (int b = 0; b < 4; ++b) {  // v[4 b + s]: lane L = dword 4 L + s of vectors 4 b .. 4 b + 3
    v[4 * b] = _mm512_unpacklo_epi64(u[4 * b], u[4 * b + 2]), v[4 * b + 1] = _mm512_unpackhi_epi64(u[4 * b], u[4 * b + 2]);
    v[4 * b + 2] = _mm512_unpacklo_epi64(u[4 * b + 1], u[4 * b + 3]), v[4 * b + 3] = _mm512_unpackhi_epi64(u[4 * b + 1], u[4 * b + 3]);
  }
#pragma GCC unroll 4
  for (int s = 0; s < 4; ++s) {
    const __m512i wl = _mm512_shuffle_i32x4(v[s], v[4 + s], 0x88), wh = _mm512_shuffle_i32x4(v[s], v[4 + s], 0xdd);
    const __m512i xl = _mm512_shuffle_i32x4(v[8 + s], v[12 + s], 0x88), xh = _mm512_shuffle_i32x4(v[8 + s], v[12 + s], 0xdd);
    t[s] = _mm512_shuffle_i32x4(wl, xl, 0x88), t[8 + s] = _mm512_shuffle_i32x4(wl, xl, 0xdd);
    t[4 + s] = _mm512_shuffle_i32x4(wh, xh, 0x88), t[12 + s] = _mm512_shuffle_i32x4(wh, xh, 0xdd);
  }
}

struct Scratch {
  std::vector<uint8_t> mem;
  uint8_t* img = nullptr;  // two chunk images of 4 KB
  int32_t* cs = nullptr;   // the four stored C tiles
  uint8_t* pim = nullptr;  // a panel's whole image (4 KB per chunk) while the passes after the first multiply by it
  uint8_t* at = nullptr;   // the transposed activations of a super pass: 1 KB per (pass, block, group)
  size_t at_bytes = 0, pim_bytes = 0;
  void reserve(size_t n, size_t ni) {
    if (n <= at_bytes && ni <= pim_bytes && at) return;
    n = std::max(n, at_bytes), ni = std::max(ni, pim_bytes);
    mem.assign(n + ni + 4 * 4096, 0);
    img = (uint8_t*)(((uintptr_t)mem.data() + 4095) & ~uintptr_t(4095));
    cs = (int32_t*)(img + 2 * 4096), pim = img + 3 * 4096, at = pim + ni, at_bytes = n, pim_bytes = ni;
  }
};

// The activation rows: row i at tab[i], else at h + i · Kp
struct Rows {
  const uint16_t* h;
  int64_t Kp;
  const uint16_t* const* tab;
  const uint16_t* row(int i) const { return tab ? tab[i] : h + (int64_t)i * Kp; }
};

// rows [m0, m0 + mc) → at[block][group]: 16 lines of the group's 16 rows' K pairs (rows past mc: zero), the lines in
// the image's K order
void transpose_act(const Rows& src, int m0, int mc, int G, int nblk, const uint8_t* kap, uint8_t* at) {
  for (int g = 0; g < G; ++g) {
    const int nv = std::min(16, mc - 16 * g);
    const uint16_t* rp[16];
    for (int j = 0; j < nv; ++j) rp[j] = src.row(m0 + 16 * g + j);
    for (int blk = 0; blk < nblk; ++blk) {
      __m512i r[16], t[16];
      for (int j = 0; j < 16; ++j) r[j] = j < nv ? _mm512_loadu_si512((const void*)(rp[j] + (int64_t)blk * 32)) : _mm512_setzero_si512();
      transpose16(r, t);
      uint8_t* o = at + ((size_t)blk * G + g) * 1024;
      for (int l = 0; l < 16; ++l) _mm512_store_si512((void*)(o + 64 * l), t[kap[l]]);
    }
  }
}

// The products of one block: A = its image (tile 4 + AB), the groups' activation lines in tiles 6 / 7 by turns
// (PB: which comes first: tile registers are not renamed, a load into the tile a product is reading waits for it, so
// across blocks of an odd group count the order flips)
template <int AB, int PB>
inline __attribute__((always_inline)) void products(const uint8_t* im, const uint8_t* at, int G) {
#define XENO_IQB_DP(c, bt)                           \
  do {                                               \
    if constexpr (AB == 0) _tile_dpbf16ps(c, 4, bt); \
    else _tile_dpbf16ps(c, 5, bt);                   \
  } while (0)
#define XENO_IQB_B(even, g)              \
  do {                                   \
    if constexpr ((PB == 0) == even) {   \
      _tile_loadd(6, at + 1024 * g, 64); \
      XENO_IQB_DP(g, 6);                 \
    } else {                             \
      _tile_loadd(7, at + 1024 * g, 64); \
      XENO_IQB_DP(g, 7);                 \
    }                                    \
  } while (0)
  if constexpr (AB == 0) _tile_loadd(4, im, 64);
  else _tile_loadd(5, im, 64);
  XENO_IQB_B(true, 0);
  if (G == 1) return;
  XENO_IQB_B(false, 1);
  if (G == 2) return;
  XENO_IQB_B(true, 2);
  if (G == 3) return;
  XENO_IQB_B(false, 3);
#undef XENO_IQB_B
#undef XENO_IQB_DP
}
// block b of a chunk, in products()'s tile order
inline __attribute__((always_inline)) void block_products(const uint8_t* im, const uint8_t* at, int G, int b) {
  switch ((b & 1) * 2 + (G & b & 1)) {
    case 0: products<0, 0>(im, at, G); break;
    case 2: products<1, 0>(im, at, G); break;
    default: products<1, 1>(im, at, G); break;
  }
}

Scratch& scratch() {
  static thread_local Scratch st;
  return st;
}

inline __attribute__((always_inline)) void chunk_du(const uint8_t* tail, int c, __m256 unit, __m256& d0, __m256& d1) {
  const uint8_t* dp = tail + (size_t)(c >> 1) * 32;
  d0 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_load_si128((const __m128i*)dp)), unit);
  d1 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_load_si128((const __m128i*)(dp + 16))), unit);
}

// L2 bytes for the transposed rows of a super pass and a panel's image, beside the weight stream
constexpr size_t kL2Rows = (size_t)1472 << 10;

// Rows per super pass: they all multiply by the image of a panel that its first pass (kTok rows) looked up
int super_rows(int nch) {
  const size_t at_pass = (size_t)nch * 16 * 1024, pim = (size_t)nch * 4096;
  return (int)std::max<size_t>(1, (kL2Rows - std::min(kL2Rows, pim)) / at_pass) * kTok;
}

// at_ready (one super pass: M <= super_rows): the scratch holds this call's transposed activations already - the call
// before it on this thread had the same rows, K blocks and line order (gemm_iq_bf16_pair)
template <class F>
void kernel(const PackedMat& W, const Rows& src, int M, float* y, int64_t ldy, int p0, int p1, bool acc_out, bool at_ready = false) {
  const IqConsts& C = iq_consts();
  const Fc& K = F::fc();
  Scratch& st = scratch();
  const size_t pbytes = W.panel_bytes(), cbytes = wfmt_chunk_bytes(F::fmt);
  const int nch = W.nchunks(), nblk = nch * 4;
  const size_t at_pass = (size_t)nblk * 4 * 1024;
  const int SP = super_rows(nch), npmax = (std::min(M, SP) + kTok - 1) / kTok;
  st.reserve(at_pass * npmax, npmax > 1 ? (size_t)nch * 4096 : 0);
  TileCfg cfg;
  for (int t = 0; t < 8; ++t) cfg.colsb[t] = 64, cfg.rows[t] = 16;
  amx_config(&cfg);
  const __m256 unit = _mm256_set1_ps(F::unit);
  int32_t* const cs = st.cs;
  // the C tiles of a pass → rows [m0, m0 + mc) of panel p
  auto finish = [&](int m0, int mc, int G, int p) __attribute__((always_inline)) {
    _tile_stored(0, cs, 64);
    if (G > 1) _tile_stored(1, cs + 256, 64);
    if (G > 2) _tile_stored(2, cs + 512, 64);
    if (G > 3) _tile_stored(3, cs + 768, 64);
    const int64_t rows = std::min<int64_t>(16, W.N - (int64_t)p * 16);
    const __mmask16 mk = rows >= 16 ? 0xffff : (__mmask16)((1u << rows) - 1);
    for (int g = 0; g < G; ++g) {
      __m512i r[16], t[16];
      for (int n = 0; n < 16; ++n) r[n] = _mm512_load_si512((const void*)(cs + 256 * g + 16 * n));
      transpose16(r, t);
      const int nv = std::min(16, mc - 16 * g);
      for (int j = 0; j < nv; ++j) {
        float* yp = y + (int64_t)(m0 + 16 * g + j) * ldy + (int64_t)p * 16;
        __m512 v = _mm512_castsi512_ps(t[j]);
        if (acc_out) v = _mm512_add_ps(v, _mm512_maskz_loadu_ps(mk, yp));
        _mm512_mask_storeu_ps(yp, mk, v);
      }
    }
  };
  for (int s0 = 0; s0 < M; s0 += SP) {
    const int sc = std::min(SP, M - s0), npass = (sc + kTok - 1) / kTok;
    if (!at_ready)
      for (int j = 0; j < npass; ++j) {
        const int mc = std::min(kTok, sc - kTok * j);
        transpose_act(src, s0 + kTok * j, mc, (mc + 15) / 16, nblk, K.kap, st.at + at_pass * j);
      }
    // the first pass's images: in the panel's image when later passes read them, else in the ring of two
    uint8_t* const im0 = npass > 1 ? st.pim : st.img;
    const int imask = npass > 1 ? -1 : 1;
    const int mc0 = std::min(kTok, sc), G0 = (mc0 + 15) / 16;
    for (int p = p0; p < p1; ++p) {
      const uint8_t* pan = W.data + pbytes * (size_t)p;
      const uint8_t* tail = pan + cbytes * (size_t)nch;
      auto wprefetch = [&](int c) __attribute__((always_inline)) {
        if (c >= nch) return;
        const char* ch = (const char*)pan + (size_t)c * cbytes;
        for (size_t o = 0; o < cbytes; o += 64) _mm_prefetch(ch + o, _MM_HINT_T0);
      };
      _tile_zero(0);
      _tile_zero(1);
      _tile_zero(2);
      _tile_zero(3);
      for (int k = 0; k <= kWpf; ++k) wprefetch(k);
      __m256 d0 = _mm256_setzero_ps(), d1 = d0;
      // step (c, b): block b of chunk c + 1 is looked up, then block b of chunk c multiplied (its image was stored a
      // chunk ago: a tile load takes nothing from the store buffer)
      for (int c = -1; c < nch; ++c) {
        const uint8_t* im = im0 + 4096 * (size_t)(c & imask);
        uint8_t* nim = im0 + 4096 * (size_t)((c + 1) & imask);
        const uint8_t* nx = pan + (size_t)(c + 1) * cbytes;
        const bool more = c + 1 < nch;
        if (more) {
          wprefetch(c + 1 + kWpf);
          chunk_du(tail, c + 1, unit, d0, d1);
        }
        for (int b = 0; b < 4; ++b) {
          if (more) {
            decode_half<F>(nx, b, 0, d0, C, K, nim + 1024 * b);
            decode_half<F>(nx, b, 1, d1, C, K, nim + 1024 * b);
          }
          if (c < 0) continue;
          block_products(im + 1024 * b, st.at + ((size_t)c * 4 + b) * G0 * 1024, G0, b);
        }
      }
      finish(s0, mc0, G0, p);
      for (int j = 1; j < npass; ++j) {  // the later passes: products only
        const int mc = std::min(kTok, sc - kTok * j), G = (mc + 15) / 16;
        const uint8_t* at = st.at + at_pass * j;
        _tile_zero(0);
        _tile_zero(1);
        _tile_zero(2);
        _tile_zero(3);
        for (int c = 0; c < nch; ++c)
          for (int b = 0; b < 4; ++b) block_products(st.pim + 4096 * (size_t)c + 1024 * b, at + ((size_t)c * 4 + b) * G * 1024, G, b);
        finish(s0 + kTok * j, mc, G, p);
      }
    }
  }
}

template <class F> void image(const PackedMat& W, int p, uint16_t* out) {
  const IqConsts& C = iq_consts();
  const Fc& K = F::fc();
  const size_t cbytes = wfmt_chunk_bytes(F::fmt);
  const int nch = W.nchunks();
  const uint8_t* pan = W.data + W.panel_bytes() * (size_t)p;
  const __m256 unit = _mm256_set1_ps(F::unit);
  alignas(64) uint8_t img[1024];
  for (int c = 0; c < nch; ++c) {
    __m256 d0, d1;
    chunk_du(pan + cbytes * (size_t)nch, c, unit, d0, d1);
    for (int b = 0; b < 4; ++b) {
      decode_half<F>(pan + (size_t)c * cbytes, b, 0, d0, C, K, img);
      decode_half<F>(pan + (size_t)c * cbytes, b, 1, d1, C, K, img);
      for (int n = 0; n < 16; ++n)
        for (int l = 0; l < 16; ++l)
          memcpy(out + (size_t)n * W.Kp + (size_t)c * 128 + b * 32 + 2 * K.kap[l], img + 64 * n + 4 * l, 4);
    }
  }
}

void run(const PackedMat& W, const Rows& src, int M, float* y, int64_t ldy, int p0, int p1, bool accumulate, bool at_ready) {
  switch (W.fmt) {
    case WFmt::IQ2XXS: return kernel<BXxs>(W, src, M, y, ldy, p0, p1, accumulate, at_ready);
    case WFmt::IQ2XS: return kernel<BXs>(W, src, M, y, ldy, p0, p1, accumulate, at_ready);
    case WFmt::IQ2S: return kernel<BS2>(W, src, M, y, ldy, p0, p1, accumulate, at_ready);
    case WFmt::IQ1S: return kernel<BI1>(W, src, M, y, ldy, p0, p1, accumulate, at_ready);
    default: return kernel<BX3>(W, src, M, y, ldy, p0, p1, accumulate, at_ready);
  }
}

void pair(const PackedMat& W1, const PackedMat& W3, const Rows& src, int M, float* y1, float* y3, int64_t ldy, int p0, int p1) {
  XENO_CHECK(M >= 1 && wfmt_is_iq(W1.fmt) && wfmt_is_iq(W3.fmt) && src.Kp >= W1.Kp && src.Kp >= W3.Kp,
             "gemm_iq_bf16_pair: {} rows of {} / {}, row width {} for K {} / {}", M, wfmt_name(W1.fmt), wfmt_name(W3.fmt),
             src.Kp, W1.Kp, W3.Kp);
  if (p1 <= p0) return;
  run(W1, src, M, y1, ldy, p0, p1, false, false);
  auto fc = [](WFmt f) -> const Fc& {
    return f == WFmt::IQ2XXS ? BXxs::fc() : f == WFmt::IQ2XS ? BXs::fc() : f == WFmt::IQ2S ? BS2::fc() : f == WFmt::IQ1S ? BI1::fc() : BX3::fc();
  };
  // one super pass, the same K blocks, the same order of a tile's lines: the first call's transposed rows are the
  // second's
  const bool same = M <= super_rows(W1.nchunks()) && W3.nchunks() == W1.nchunks() && !memcmp(fc(W1.fmt).kap, fc(W3.fmt).kap, 16);
  run(W3, src, M, y3, ldy, p0, p1, false, same);
}

}  // namespace

void gemm_iq_bf16(const PackedMat& W, const uint16_t* h, int64_t Kp, int M, float* y, int64_t ldy, int p0, int p1, bool accumulate) {
  XENO_CHECK(M >= 1 && wfmt_is_iq(W.fmt) && h && Kp >= W.Kp, "gemm_iq_bf16: {} rows of {}, row stride {} for K {}", M,
             wfmt_name(W.fmt), Kp, W.Kp);
  if (p1 <= p0) return;
  run(W, Rows{h, Kp, nullptr}, M, y, ldy, p0, p1, accumulate, false);
}

void gemm_iq_bf16_pair(const PackedMat& W1, const PackedMat& W3, const uint16_t* h, int64_t Kp, int M, float* y1, float* y3,
                       int64_t ldy, int p0, int p1) {
  ZoneScoped;
  ZoneValue(M);
  XENO_CHECK(h, "gemm_iq_bf16_pair: no rows");
  pair(W1, W3, Rows{h, Kp, nullptr}, M, y1, y3, ldy, p0, p1);
}

void gemm_iq_bf16_pair_rows(const PackedMat& W1, const PackedMat& W3, const uint16_t* const* rows, int64_t width, int M, float* y1,
                            float* y3, int64_t ldy, int p0, int p1) {
  ZoneScoped;
  ZoneValue(M);
  XENO_CHECK(rows, "gemm_iq_bf16_pair_rows: no row table");
  pair(W1, W3, Rows{nullptr, width, rows}, M, y1, y3, ldy, p0, p1);
}

int gemm_iq_bf16_lookups(int64_t Kp, int M) { return (M + super_rows((int)(Kp / 128)) - 1) / super_rows((int)(Kp / 128)); }

void gemm_iq_bf16_image(const PackedMat& W, int p, uint16_t* out) {
  XENO_CHECK(wfmt_is_iq(W.fmt), "gemm_iq_bf16_image: {}", wfmt_name(W.fmt));
  switch (W.fmt) {
    case WFmt::IQ2XXS: return image<BXxs>(W, p, out);
    case WFmt::IQ2XS: return image<BXs>(W, p, out);
    case WFmt::IQ2S: return image<BS2>(W, p, out);
    case WFmt::IQ1S: return image<BI1>(W, p, out);
    default: return image<BX3>(W, p, out);
  }
}

}  // namespace xeno
