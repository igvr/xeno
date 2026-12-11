// AVX-512 GEMV kernels over the GGUF panel formats (gguf_quants.h).
//
// i-quants (IQ2XXS, IQ2XS, IQ2S, IQ3XXS). The method is ik_llama.cpp's (ggml/src/iqk/iqk_gemm_iquants.cpp, MIT,
// Copyright (c) 2024-2026 Iwan Kawrakow: rows interleaved so one gather fills a vector with codebook entries, the
// signs applied to the activations through a mask register, vpdpbusd on the unsigned magnitudes), on the engine's
// layout and arithmetic:
//   * a vector = the 8 rows of a panel half x the 8 K of a group: 8 gathered 64-bit codebook entries (IQ3XXS: 16
//     gathered 32-bit ones), against the group's 8 activation bytes broadcast to every lane;
//   * the signs of a group are 64 bits: its mask register. IQ2S stores them; the others store 7 bits per 8 weights
//     and the eighth is their parity — one affine byte transform, then a byte permute puts a block's four groups in
//     mask order;
//   * per (row, scale group: 32 K, IQ2XS / IQ2S 16 K) the products sum exactly in int32, then
//         acc = fma(float(sum), (float(2 ls + 1) · (d · u)) · s_x, acc)       u = 1/8 (IQ3XXS 1/4)
//     with the groups ascending: ggml's weight is d · (ls + 0.5) · u' · magnitude, s_x the activation block's scale.
//     gemm_gguf_amx.cpp computes the same sums and the same chain, so a row's result does not depend on the rows
//     beside it nor on the kernel that took the call.
// Q5K: u (0..31) from a nibble and a mask bit per code; per (row, 32 K): acc = fma(float(Σ u·x), (d · sc) · s_x, acc),
//   then acc = fnma(dmin · m, float(Σ x) · s_x, acc). Q8B: per (row, 32 K) acc = fma(float(Σ q·x), s_w · s_x, acc).
//   Both with int16 activations under g_q8_hp (as byte planes x = 256 xh + xl: two vpdpbusd per product), else int8.
// IQ1S: an i-quant (above) whose decode gives w + 9 unsigned. Q2K, Q6K: 16-K scale groups (q2k_kernel, q6k_kernel).
#include <immintrin.h>

#include <algorithm>
#include <vector>

#include "core/check.h"
#include "kernels/cpu/gemm_amx.h"
#include "kernels/cpu/gemv.h"
#include "kernels/cpu/gguf_iq.h"

namespace xeno {

// the GEMVs prefetch the weights this many bytes ahead of the chunk being read
constexpr size_t kIqPf = 1024;

namespace {

// One activation row: each panel half on its own (its gathers' magnitudes used as soon as they are there: fewer live
// vectors than iq_kernel's two halves at once, which costs one row more than it saves). Same sums and float chain.
template <class F, int MT>
void iq_kernel_half(const PackedMat& W, const Act& a, float* y, int64_t ldy, int p0, int p1, bool acc_out, int c0, int c1) {
  const IqConsts& C = iq_consts();
  const size_t cb = wfmt_chunk_bytes(F::fmt), pb = W.panel_bytes();
  const int nch = W.nchunks();
  const int64_t Kp = a.Kp, nbk = Kp / 32;
  const __m256 unit = _mm256_set1_ps(F::unit);
  for (int p = p0; p < p1; ++p) {
    const uint8_t* pan = W.data + pb * (size_t)p;
    const uint8_t* tail = pan + cb * nch;
    __m512 accf[2][MT];
    for (int h = 0; h < 2; ++h)
      for (int m = 0; m < MT; ++m) accf[h][m] = _mm512_setzero_ps();
    for (int c = c0; c < c1; ++c) {
      const uint8_t* ch = pan + (size_t)c * cb;
      for (size_t o = 0; o < cb; o += 64) _mm_prefetch((const char*)ch + kIqPf + o, _MM_HINT_T0);
      const __m256 du[2] = {_mm256_mul_ps(_mm256_cvtph_ps(_mm_load_si128((const __m128i*)(tail + (c >> 1) * 32))), unit),
                            _mm256_mul_ps(_mm256_cvtph_ps(_mm_load_si128((const __m128i*)(tail + (c >> 1) * 32 + 16))), unit)};
      for (int b = 0; b < 4; ++b) {
        const int64_t blk = (int64_t)c * 4 + b;
        for (int h = 0; h < 2; ++h) {
          IqBlock B;
          F::decode(ch, b, h, du[h], C, B);
          for (int m = 0; m < MT; ++m) {
            const int8_t* xq = a.q + (int64_t)m * Kp + blk * 32;
            const float sx = a.s[(int64_t)m * nbk + blk];
#pragma GCC unroll 2
            for (int e = 0; e < F::NS; ++e) {
              constexpr int GJ = 4 / F::NS;
              __m512i isum = iq_dot<F>(B, e * GJ, (e + 1) * GJ, xq + 8 * e * GJ, F::kOff > 0 ? a.bsum[(int64_t)m * nbk + blk] : 0);
              // a row's two dword sums → its even lane; the odd lanes meet a zero scale
              isum = _mm512_add_epi32(isum, _mm512_srli_epi64(isum, 32));
              const __m512 sc = _mm512_castsi512_ps(_mm512_cvtepu32_epi64(_mm256_castps_si256(_mm256_mul_ps(B.sc[e], _mm256_set1_ps(sx)))));
              accf[h][m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(isum), sc, accf[h][m]);
            }
          }
        }
      }
    }
    const int64_t rows = std::min<int64_t>(16, W.N - (int64_t)p * 16);
    const __mmask16 mk = rows >= 16 ? 0xffff : (__mmask16)((1u << rows) - 1);
    for (int m = 0; m < MT; ++m) {
      float* yp = y + (int64_t)m * ldy + (int64_t)p * 16;
      __m512 v = _mm512_permutex2var_ps(accf[0][m], C.even, accf[1][m]);
      if (acc_out) v = _mm512_add_ps(v, _mm512_maskz_loadu_ps(mk, yp));
      _mm512_mask_storeu_ps(yp, mk, v);
    }
  }
}

// Rows [0, MT) of a, panels [p0, p1), chunks [c0, c1). A block's two panel halves are decoded together and their sums
// meet in one vector of the 16 rows (two dword permutes and an add instead of a pair sum per half: one convert and
// one FMA per row and scale group for all 16 rows). From two activation rows on, the signs go onto the weights once
// per block and the activations are offset to unsigned (x + 128, once per call): Σ (x + 128) · w − 128 · Σ w = Σ x · w
// exactly, the correction the start value of the integer sum — instead of signing every row's activations per block.
// Every integer sum and every float operation of a row is the one-row path's (and gemm_gguf_amx.cpp's). A kOff format
// (IQ1S) has its signs in the weights already: every row multiplies them as they are.
template <class F, int MT>
void iq_kernel(const PackedMat& W, const Act& a, float* y, int64_t ldy, int p0, int p1, bool acc_out, int c0, int c1) {
  constexpr int NS = F::NS, GJ = 4 / NS;  // scale groups per block, 8-K groups per scale group
  constexpr bool OFF = MT >= 2 && F::kOff == 0;
  const IqConsts& C = iq_consts();
  const size_t cb = wfmt_chunk_bytes(F::fmt), pb = W.panel_bytes();
  const int nch = W.nchunks();
  const int64_t Kp = a.Kp, nbk = Kp / 32;
  const __m512i zero = _mm512_setzero_si512();
  const __m512i odd = _mm512_add_epi32(C.even, _mm512_set1_epi32(1));
  const __m256 unit = _mm256_set1_ps(F::unit);
  // OFF: the rows' activations + 128 as unsigned bytes over the call's K range (row m at xu + m · xs; the caller's
  // when the Act carries them)
  static thread_local std::vector<uint8_t> xub;
  const int64_t k0 = (int64_t)c0 * 128, kn = (int64_t)(c1 - c0) * 128;
  const uint8_t* xu = nullptr;
  [[maybe_unused]] int64_t xs = kn;
  if constexpr (OFF) {
    if (a.qu) {
      xu = a.qu + k0, xs = Kp;
    } else {
      if (xub.size() < (size_t)(MT * kn)) xub.resize((size_t)(MT * kn));
      const __m512i x80 = _mm512_set1_epi8((char)0x80);
      for (int m = 0; m < MT; ++m)
        for (int64_t k = 0; k < kn; k += 64)
          _mm512_storeu_si512((void*)(xub.data() + m * kn + k),
                              _mm512_xor_si512(_mm512_loadu_si512((const void*)(a.q + (int64_t)m * Kp + k0 + k)), x80));
      xu = xub.data();
    }
  }
  const __m512i c128 = _mm512_set1_epi8((char)0x80);
  for (int p = p0; p < p1; ++p) {
    const uint8_t* pan = W.data + pb * (size_t)p;
    const uint8_t* tail = pan + cb * nch;
    __m512 accf[MT];
    for (int m = 0; m < MT; ++m) accf[m] = _mm512_setzero_ps();
    for (int c = c0; c < c1; ++c) {
      const uint8_t* ch = pan + (size_t)c * cb;
      for (size_t o = 0; o < cb; o += 64) _mm_prefetch((const char*)ch + kIqPf + o, _MM_HINT_T0);
      const __m256 du[2] = {_mm256_mul_ps(_mm256_cvtph_ps(_mm_load_si128((const __m128i*)(tail + (c >> 1) * 32))), unit),
                            _mm256_mul_ps(_mm256_cvtph_ps(_mm_load_si128((const __m128i*)(tail + (c >> 1) * 32 + 16))), unit)};
      for (int b = 0; b < 4; ++b) {
        const int64_t blk = (int64_t)c * 4 + b;
        IqBlock B[2];
        F::decode(ch, b, 0, du[0], C, B[0]);
        F::decode(ch, b, 1, du[1], C, B[1]);
        __m512 sc16[NS];
        for (int e = 0; e < NS; ++e) sc16[e] = _mm512_insertf32x8(_mm512_castps256_ps512(B[0].sc[e]), B[1].sc[e], 1);
        __m512i ws[2][4], corr[2][NS];
        if constexpr (OFF) {
          for (int h = 0; h < 2; ++h)
            for (int e = 0; e < NS; ++e) {
              __m512i t = zero;
#pragma GCC unroll 4
              for (int j = e * GJ; j < (e + 1) * GJ; ++j) {
                ws[h][j] = iq_signed<F>(B[h], j);
                t = _mm512_dpbusd_epi32(t, c128, ws[h][j]);
              }
              corr[h][e] = _mm512_sub_epi32(zero, t);  // −128 · Σ w per dword
            }
        }
        for (int m = 0; m < MT; ++m) {
          const float sx = a.s[(int64_t)m * nbk + blk];
#pragma GCC unroll 2
          for (int e = 0; e < NS; ++e) {
            __m512i is[2];
            for (int h = 0; h < 2; ++h) {
              if constexpr (OFF) {
                const uint8_t* xr = xu + m * xs + (blk * 32 - k0);
                is[h] = corr[h][e];
#pragma GCC unroll 4
                for (int j = e * GJ; j < (e + 1) * GJ; ++j)
                  is[h] = _mm512_dpbusd_epi32(is[h], _mm512_set1_epi64(*(const int64_t*)(xr + 8 * j)), ws[h][j]);
              } else {
                const int8_t* xq = a.q + (int64_t)m * Kp + blk * 32;
                is[h] = iq_dot<F>(B[h], e * GJ, (e + 1) * GJ, xq + 8 * e * GJ, F::kOff > 0 ? a.bsum[(int64_t)m * nbk + blk] : 0);
              }
            }
            // rows 0..7 (half 0) then 8..15: each row's two dword sums added
            const __m512i v = _mm512_add_epi32(_mm512_permutex2var_epi32(is[0], C.even, is[1]), _mm512_permutex2var_epi32(is[0], odd, is[1]));
            accf[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(v), _mm512_mul_ps(sc16[e], _mm512_set1_ps(sx)), accf[m]);
          }
        }
      }
    }
    const int64_t rows = std::min<int64_t>(16, W.N - (int64_t)p * 16);
    const __mmask16 mk = rows >= 16 ? 0xffff : (__mmask16)((1u << rows) - 1);
    for (int m = 0; m < MT; ++m) {
      float* yp = y + (int64_t)m * ldy + (int64_t)p * 16;
      __m512 v = accf[m];
      if (acc_out) v = _mm512_add_ps(v, _mm512_maskz_loadu_ps(mk, yp));
      _mm512_mask_storeu_ps(yp, mk, v);
    }
  }
}

// ---- Q5K (the code and scale decode: gguf_iq.h)
template <int MT, bool HP>
void q5k_kernel(const PackedMat& W, const Act& a, float* y, int64_t ldy, int p0, int p1, bool acc_out, int c0, int c1) {
  const size_t cb = wfmt_chunk_bytes(WFmt::Q5K), pb = W.panel_bytes();
  const int nch = W.nchunks();
  const int64_t Kp = a.Kp, nbk = Kp / 32;
  // int16 rows: x = 256 xh + xl, xl its low byte (unsigned) and xh its high byte (signed), so the sum of u x is 256
  // times the byte products of u and xh plus those of xl and u - the int8 path's product twice, on the codes as they
  // are (0 .. 31: the signed operand of the low plane's product), and the same integers as 16-bit products give. The
  // two byte planes of the call's rows and chunks are made here once: every panel reads them.
  const uint8_t* plane = nullptr;
  if constexpr (HP) {
    thread_local std::vector<uint8_t> pl;
    const size_t need = (size_t)MT * 2 * Kp + 64;
    if (pl.size() < need) pl.resize(need);
    plane = pl.data();
    for (int m = 0; m < MT; ++m) {
      uint8_t* xl = pl.data() + (size_t)m * 2 * Kp;
      uint8_t* xh = xl + Kp;
      const int16_t* xq = a.q16 + (int64_t)m * Kp;
      for (int64_t k = (int64_t)c0 * 128; k < (int64_t)c1 * 128; k += 32) {
        const __m512i xw = _mm512_loadu_si512((const void*)(xq + k));
        _mm256_storeu_si256((__m256i*)(xl + k), _mm512_cvtepi16_epi8(xw));
        _mm256_storeu_si256((__m256i*)(xh + k), _mm512_cvtepi16_epi8(_mm512_srai_epi16(xw, 8)));
      }
    }
  }
  for (int p = p0; p < p1; ++p) {
    const uint8_t* pan = W.data + pb * (size_t)p;
    const uint8_t* tail = pan + cb * nch;
    __m512 accf[MT];
    for (int m = 0; m < MT; ++m) accf[m] = _mm512_setzero_ps();
    Q5kRow R{};
    for (int c = c0; c < c1; ++c) {
      const uint8_t* ch = pan + (size_t)c * cb;
      const uint8_t* te = tail + (size_t)(c >> 1) * 256;
      if (c == c0 || !(c & 1)) R = q5k_row(te);  // (a tail entry spans two chunks)
      for (int b = 0; b < 4; ++b) {
        const int64_t blk = (int64_t)c * 4 + b;
        __m512i u[8];
        q5k_codes(ch, b, u);
        const Q5kScales S = q5k_scales(te, (c & 1) * 4 + b, R);
        for (int m = 0; m < MT; ++m) {
          const int64_t bi = (int64_t)m * nbk + blk;
          __m512i isum;
          float sx, bs;
          if constexpr (HP) {
            const uint8_t* xl = plane + (size_t)m * 2 * Kp + blk * 32;
            const uint8_t* xh = xl + Kp;
            __m512i lo = _mm512_setzero_si512(), hi = lo, lo1 = lo, hi1 = lo;  // (two chains per plane)
#pragma GCC unroll 4
            for (int j = 0; j < 8; j += 2) {
              lo = _mm512_dpbusd_epi32(lo, _mm512_set1_epi32(*(const int32_t*)(xl + 4 * j)), u[j]);
              hi = _mm512_dpbusd_epi32(hi, u[j], _mm512_set1_epi32(*(const int32_t*)(xh + 4 * j)));
              lo1 = _mm512_dpbusd_epi32(lo1, _mm512_set1_epi32(*(const int32_t*)(xl + 4 * j + 4)), u[j + 1]);
              hi1 = _mm512_dpbusd_epi32(hi1, u[j + 1], _mm512_set1_epi32(*(const int32_t*)(xh + 4 * j + 4)));
            }
            isum = _mm512_add_epi32(_mm512_slli_epi32(_mm512_add_epi32(hi, hi1), 8), _mm512_add_epi32(lo, lo1));
            sx = a.s16[bi], bs = (float)a.b16[bi] * sx;
          } else {
            const int8_t* xq = a.q + (int64_t)m * Kp + blk * 32;
            isum = _mm512_setzero_si512();
#pragma GCC unroll 8
            for (int j = 0; j < 8; ++j) isum = _mm512_dpbusd_epi32(isum, u[j], _mm512_set1_epi32(*(const int32_t*)(xq + 4 * j)));
            sx = a.s[bi], bs = (float)a.bsum[bi] * sx;
          }
          accf[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(isum), _mm512_mul_ps(S.a, _mm512_set1_ps(sx)), accf[m]);
          accf[m] = _mm512_fnmadd_ps(S.b, _mm512_set1_ps(bs), accf[m]);
        }
      }
    }
    const int64_t rows = std::min<int64_t>(16, W.N - (int64_t)p * 16);
    const __mmask16 mk = rows >= 16 ? 0xffff : (__mmask16)((1u << rows) - 1);
    for (int m = 0; m < MT; ++m) {
      float* yp = y + (int64_t)m * ldy + (int64_t)p * 16;
      __m512 v = accf[m];
      if (acc_out) v = _mm512_add_ps(v, _mm512_maskz_loadu_ps(mk, yp));
      _mm512_mask_storeu_ps(yp, mk, v);
    }
  }
}

// the int16 rows' byte planes: xl the low byte (unsigned), xh the high byte (signed), [m][2 Kp]; with hs, also
// 32768 · Σ xh per 32-K block, [m][Kp / 32]
inline const uint8_t* act_planes(const Act& a, int MT, int c0, int c1, const int32_t** hs = nullptr) {
  thread_local std::vector<uint8_t> pl;
  thread_local std::vector<int32_t> hb;
  const int64_t Kp = a.Kp, nbk = Kp / 32;
  const size_t need = (size_t)MT * 2 * Kp + 64;
  if (pl.size() < need) pl.resize(need);
  if (hs && hb.size() < (size_t)(MT * nbk)) hb.resize((size_t)(MT * nbk));
  const __m512i ones = _mm512_set1_epi16(1);
  for (int m = 0; m < MT; ++m) {
    uint8_t* xl = pl.data() + (size_t)m * 2 * Kp;
    uint8_t* xh = xl + Kp;
    const int16_t* xq = a.q16 + (int64_t)m * Kp;
    for (int64_t k = (int64_t)c0 * 128; k < (int64_t)c1 * 128; k += 32) {
      const __m512i xw = _mm512_loadu_si512((const void*)(xq + k)), h = _mm512_srai_epi16(xw, 8);
      _mm256_storeu_si256((__m256i*)(xl + k), _mm512_cvtepi16_epi8(xw));
      _mm256_storeu_si256((__m256i*)(xh + k), _mm512_cvtepi16_epi8(h));
      if (hs) hb[(size_t)(m * nbk + k / 32)] = 32768 * _mm512_reduce_add_epi32(_mm512_madd_epi16(h, ones));
    }
  }
  if (hs) *hs = hb.data();
  return pl.data();
}

// ---- Q8B: u8 = q + 128 ; per 32 K: dot = Σ q·x ; acc = fma(float(dot), s_w · s_x, acc). int8 rows: Σ u·x − 128·Σx;
// int16 rows by byte planes x = xl + 256 xh: Σ q·xl + 256 Σ u·xh − 32768 Σ xh (the same integer). plane, hs: the
// rows' act_planes (HP)
template <int MT, bool HP>
void q8b_kernel(const PackedMat& W, const Act& a, const uint8_t* plane, const int32_t* hs, float* y, int64_t ldy, int p0, int p1, bool acc_out,
                int c0, int c1) {
  const size_t cb = wfmt_chunk_bytes(WFmt::Q8B), pb = W.panel_bytes();
  const int64_t Kp = a.Kp, nbk = Kp / 32;
  const __m512i flip = _mm512_set1_epi8((char)0x80);
  for (int p = p0; p < p1; ++p) {
    const uint8_t* pan = W.data + pb * (size_t)p;
    __m512 accf[MT];
    for (int m = 0; m < MT; ++m) accf[m] = _mm512_setzero_ps();
    for (int c = c0; c < c1; ++c) {
      stream_pf_chunk<1>(&pan, 1, cb, pb, c, c0, c1, p, p1);
      const uint8_t* ch = pan + (size_t)c * cb;
      for (int b = 0; b < 4; ++b) {
        const int64_t blk = (int64_t)c * 4 + b;
        const __m512 ws = _mm512_cvtph_ps(_mm256_load_si256((const __m256i*)(ch + 2048 + 32 * b)));
        __m512i w[8], q[8];
#pragma GCC unroll 8
        for (int j = 0; j < 8; ++j) {
          w[j] = _mm512_load_si512((const void*)(ch + 64 * (8 * b + j)));
          if constexpr (HP) q[j] = _mm512_xor_si512(w[j], flip);  // the signed codes
        }
        for (int m = 0; m < MT; ++m) {
          const int64_t bi = (int64_t)m * nbk + blk;
          __m512i isum;
          float sx;
          if constexpr (HP) {
            const uint8_t* xl = plane + (size_t)m * 2 * Kp + blk * 32;
            const uint8_t* xh = xl + Kp;
            __m512i lo = _mm512_setzero_si512(), hi = lo, lo1 = lo, hi1 = lo;  // (two chains per plane)
#pragma GCC unroll 4
            for (int j = 0; j < 8; j += 2) {
              lo = _mm512_dpbusd_epi32(lo, _mm512_set1_epi32(*(const int32_t*)(xl + 4 * j)), q[j]);
              hi = _mm512_dpbusd_epi32(hi, w[j], _mm512_set1_epi32(*(const int32_t*)(xh + 4 * j)));
              lo1 = _mm512_dpbusd_epi32(lo1, _mm512_set1_epi32(*(const int32_t*)(xl + 4 * j + 4)), q[j + 1]);
              hi1 = _mm512_dpbusd_epi32(hi1, w[j + 1], _mm512_set1_epi32(*(const int32_t*)(xh + 4 * j + 4)));
            }
            isum = _mm512_add_epi32(_mm512_slli_epi32(_mm512_add_epi32(hi, hi1), 8), _mm512_add_epi32(lo, lo1));
            isum = _mm512_sub_epi32(isum, _mm512_set1_epi32(hs[bi]));
            sx = a.s16[bi];
          } else {
            const int8_t* xq = a.q + (int64_t)m * Kp + blk * 32;
            isum = _mm512_setzero_si512();
#pragma GCC unroll 8
            for (int j = 0; j < 8; ++j) isum = _mm512_dpbusd_epi32(isum, w[j], _mm512_set1_epi32(*(const int32_t*)(xq + 4 * j)));
            isum = _mm512_sub_epi32(isum, _mm512_set1_epi32(128 * a.bsum[bi]));
            sx = a.s[bi];
          }
          accf[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(isum), _mm512_mul_ps(ws, _mm512_set1_ps(sx)), accf[m]);
        }
      }
    }
    const int64_t rows = std::min<int64_t>(16, W.N - (int64_t)p * 16);
    const __mmask16 mk = rows >= 16 ? 0xffff : (__mmask16)((1u << rows) - 1);
    for (int m = 0; m < MT; ++m) {
      float* yp = y + (int64_t)m * ldy + (int64_t)p * 16;
      __m512 v = accf[m];
      if (acc_out) v = _mm512_add_ps(v, _mm512_maskz_loadu_ps(mk, yp));
      _mm512_mask_storeu_ps(yp, mk, v);
    }
  }
}

// ---- Q2K and Q6K: a scale per (row, 16 K), so a block's two halves are two scale groups g = 2 b, 2 b + 1 of the
// chunk. Per (row, 16-K group), groups ascending:
//   Q2K: acc = fma(float(Σ q·x), (d · sc) · s_x, acc), then acc = fnma(dmin · m, float(Σ x) · s_x, acc)
//   Q6K: acc = fma(float(Σ q·x − 32 · Σ x), (d · sc) · s_x, acc)
// (q the unsigned code, Σ x the activations' sum over the 16 K, s_x their 32-K block's scale). Q6K reads int16 rows
// under g_q8_hp by byte planes (act_planes), else int8 rows; Q2K int8 rows.

// Σ x per 16 K of the call's MT rows over chunks [c0, c1): [m][Kp / 16], int8 rows or (I16) int16 rows
template <bool I16>
const int32_t* act_sums16(const Act& a, int MT, int c0, int c1) {
  thread_local std::vector<int32_t> buf;
  const int64_t n16 = a.Kp / 16;
  if (buf.size() < (size_t)MT * n16 + 16) buf.resize((size_t)MT * n16 + 16);
  const __m512i ones8 = _mm512_set1_epi8(1), ones16 = _mm512_set1_epi16(1);
  const __m512i pick = _mm512_set_epi32(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 12, 8, 4, 0);
  for (int m = 0; m < MT; ++m) {
    int32_t* o = buf.data() + (size_t)m * n16;
    for (int64_t k = (int64_t)c0 * 128; k < (int64_t)c1 * 128; k += 64) {
      __m512i s;
      if constexpr (I16) {  // 64 K: dword pair sums, then the 8 dwords of each 16-K group
        const int16_t* x = a.q16 + (int64_t)m * a.Kp + k;
        const __m512i s0 = _mm512_madd_epi16(_mm512_loadu_si512((const void*)x), ones16);         // groups 0, 1
        const __m512i s1 = _mm512_madd_epi16(_mm512_loadu_si512((const void*)(x + 32)), ones16);  // groups 2, 3
        const __m512i t0 = _mm512_add_epi32(s0, _mm512_shuffle_i32x4(s0, s0, _MM_SHUFFLE(2, 3, 0, 1)));  // lanes 0 / 2
        const __m512i t1 = _mm512_add_epi32(s1, _mm512_shuffle_i32x4(s1, s1, _MM_SHUFFLE(2, 3, 0, 1)));
        s = _mm512_shuffle_i32x4(t0, t1, _MM_SHUFFLE(2, 0, 2, 0));  // lane g: group g's 4 partial dwords
        s = _mm512_add_epi32(s, _mm512_shuffle_epi32(s, _MM_PERM_CDAB));
        s = _mm512_add_epi32(s, _mm512_shuffle_epi32(s, _MM_PERM_BADC));
        s = _mm512_permutexvar_epi32(pick, s);
      } else {
        const __m512i d = _mm512_dpbusd_epi32(_mm512_setzero_si512(), ones8, _mm512_loadu_si512((const void*)(a.q + (int64_t)m * a.Kp + k)));
        s = _mm512_add_epi32(d, _mm512_shuffle_epi32(d, _MM_PERM_CDAB));
        s = _mm512_add_epi32(s, _mm512_shuffle_epi32(s, _MM_PERM_BADC));
        s = _mm512_permutexvar_epi32(pick, s);
      }
      _mm_storeu_si128((__m128i*)(o + k / 16), _mm512_castsi512_si128(s));
    }
  }
  return buf.data();
}

template <int MT>
void q2k_kernel(const PackedMat& W, const Act& a, float* y, int64_t ldy, int p0, int p1, bool acc_out, int c0, int c1) {
  const size_t cb = wfmt_chunk_bytes(WFmt::Q2K), pb = W.panel_bytes();
  const int nch = W.nchunks();
  const int64_t Kp = a.Kp, nbk = Kp / 32, n16 = Kp / 16;
  const int32_t* xs = act_sums16<false>(a, MT, c0, c1);
  const __m128i m0f = _mm_set1_epi8(15);
  for (int p = p0; p < p1; ++p) {
    const uint8_t* pan = W.data + pb * (size_t)p;
    const uint8_t* tail = pan + cb * nch;
    __m512 accf[MT];
    for (int m = 0; m < MT; ++m) accf[m] = _mm512_setzero_ps();
    for (int c = c0; c < c1; ++c) {
      const uint8_t* ch = pan + (size_t)c * cb;
      for (size_t o = 0; o < cb; o += 64) _mm_prefetch((const char*)ch + kIqPf + o, _MM_HINT_T0);
      const uint8_t* te = tail + (size_t)(c >> 1) * 64;
      const __m512 d = _mm512_cvtph_ps(_mm256_load_si256((const __m256i*)te)), dmin = _mm512_cvtph_ps(_mm256_load_si256((const __m256i*)(te + 32)));
      __m512i v8[8];
#pragma GCC unroll 8
      for (int v = 0; v < 8; ++v) v8[v] = _mm512_load_si512((const void*)(ch + 64 * v));
      for (int b = 0; b < 4; ++b) {
        const int64_t blk = (int64_t)c * 4 + b;
        __m512i u[8];
        q2k_codes(v8, b, u);
        __m512 sa[2], sm[2];
        for (int e = 0; e < 2; ++e) {
          const __m128i sb = _mm_load_si128((const __m128i*)(ch + 512 + 16 * (2 * b + e)));
          sa[e] = _mm512_mul_ps(d, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(sb, m0f))));
          sm[e] = _mm512_mul_ps(dmin, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(sb, 4), m0f))));
        }
        for (int m = 0; m < MT; ++m) {
          const int8_t* xq = a.q + (int64_t)m * Kp + blk * 32;
          const float sx = a.s[(int64_t)m * nbk + blk];
          const int32_t* xg = xs + (size_t)m * n16 + 2 * blk;
          for (int e = 0; e < 2; ++e) {
            __m512i isum = _mm512_setzero_si512();
#pragma GCC unroll 4
            for (int v = 4 * e; v < 4 * e + 4; ++v) isum = _mm512_dpbusd_epi32(isum, u[v], _mm512_set1_epi32(*(const int32_t*)(xq + 4 * v)));
            accf[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(isum), _mm512_mul_ps(sa[e], _mm512_set1_ps(sx)), accf[m]);
            accf[m] = _mm512_fnmadd_ps(sm[e], _mm512_set1_ps((float)xg[e] * sx), accf[m]);
          }
        }
      }
    }
    const int64_t rows = std::min<int64_t>(16, W.N - (int64_t)p * 16);
    const __mmask16 mk = rows >= 16 ? 0xffff : (__mmask16)((1u << rows) - 1);
    for (int m = 0; m < MT; ++m) {
      float* yp = y + (int64_t)m * ldy + (int64_t)p * 16;
      __m512 v = accf[m];
      if (acc_out) v = _mm512_add_ps(v, _mm512_maskz_loadu_ps(mk, yp));
      _mm512_mask_storeu_ps(yp, mk, v);
    }
  }
}

template <int MT, bool HP>
void q6k_kernel(const PackedMat& W, const Act& a, float* y, int64_t ldy, int p0, int p1, bool acc_out, int c0, int c1) {
  const size_t cb = wfmt_chunk_bytes(WFmt::Q6K), pb = W.panel_bytes();
  const int nch = W.nchunks();
  const int64_t Kp = a.Kp, nbk = Kp / 32, n16 = Kp / 16;
  const int32_t* xs = act_sums16<HP>(a, MT, c0, c1);
  const uint8_t* plane = HP ? act_planes(a, MT, c0, c1) : nullptr;
  for (int p = p0; p < p1; ++p) {
    const uint8_t* pan = W.data + pb * (size_t)p;
    const uint8_t* tail = pan + cb * nch;
    __m512 accf[MT];
    for (int m = 0; m < MT; ++m) accf[m] = _mm512_setzero_ps();
    for (int c = c0; c < c1; ++c) {
      const uint8_t* ch = pan + (size_t)c * cb;
      for (size_t o = 0; o < cb; o += 64) _mm_prefetch((const char*)ch + kIqPf + o, _MM_HINT_T0);
      const __m512 d = _mm512_cvtph_ps(_mm256_load_si256((const __m256i*)(tail + (size_t)(c >> 1) * 32)));
      for (int b = 0; b < 4; ++b) {
        const int64_t blk = (int64_t)c * 4 + b;
        __m512i u[8];
        q6k_codes(ch, b, u);
        __m512 sa[2];
        for (int e = 0; e < 2; ++e)
          sa[e] = _mm512_mul_ps(d, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(ch + 1536 + 16 * (2 * b + e))))));
        for (int m = 0; m < MT; ++m) {
          const int64_t bi = (int64_t)m * nbk + blk;
          const int32_t* xg = xs + (size_t)m * n16 + 2 * blk;
          const float sx = HP ? a.s16[bi] : a.s[bi];
          for (int e = 0; e < 2; ++e) {
            __m512i isum;
            if constexpr (HP) {
              const uint8_t* xl = plane + (size_t)m * 2 * Kp + blk * 32 + 16 * e;
              const uint8_t* xh = xl + Kp;
              __m512i lo = _mm512_setzero_si512(), hi = lo;
#pragma GCC unroll 4
              for (int j = 0; j < 4; ++j) {
                lo = _mm512_dpbusd_epi32(lo, _mm512_set1_epi32(*(const int32_t*)(xl + 4 * j)), u[4 * e + j]);
                hi = _mm512_dpbusd_epi32(hi, u[4 * e + j], _mm512_set1_epi32(*(const int32_t*)(xh + 4 * j)));
              }
              isum = _mm512_add_epi32(_mm512_slli_epi32(hi, 8), lo);
            } else {
              const int8_t* xq = a.q + (int64_t)m * Kp + blk * 32 + 16 * e;
              isum = _mm512_setzero_si512();
#pragma GCC unroll 4
              for (int j = 0; j < 4; ++j) isum = _mm512_dpbusd_epi32(isum, u[4 * e + j], _mm512_set1_epi32(*(const int32_t*)(xq + 4 * j)));
            }
            isum = _mm512_sub_epi32(isum, _mm512_set1_epi32(32 * xg[e]));
            accf[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(isum), _mm512_mul_ps(sa[e], _mm512_set1_ps(sx)), accf[m]);
          }
        }
      }
    }
    const int64_t rows = std::min<int64_t>(16, W.N - (int64_t)p * 16);
    const __mmask16 mk = rows >= 16 ? 0xffff : (__mmask16)((1u << rows) - 1);
    for (int m = 0; m < MT; ++m) {
      float* yp = y + (int64_t)m * ldy + (int64_t)p * 16;
      __m512 v = accf[m];
      if (acc_out) v = _mm512_add_ps(v, _mm512_maskz_loadu_ps(mk, yp));
      _mm512_mask_storeu_ps(yp, mk, v);
    }
  }
}

using Kern = void (*)(const PackedMat&, const Act&, float*, int64_t, int, int, bool, int, int);

// Any row count through the kernels of 1..nk rows: beyond nk rows, 4 panels at a time under every row group, so the
// panels a group reads are the ones the group before left in the cache. f(m, n, pb, pe): rows [m, m + n), panels
// [pb, pe)
template <class F> void for_row_groups(int M, int nk, int p0, int p1, F f) {
  const int PB = M <= nk ? p1 - p0 : 4;
  for (int pb = p0; pb < p1; pb += PB) {
    const int pe = std::min(p1, pb + PB);
    for (int m = 0; m < M; m += nk) f(m, std::min(nk, M - m), pb, pe);
  }
}
// nk: the kernels of 1 .. nk rows in k
void run_rows(const Kern* k, const PackedMat& W, const Act& a, float* y, int64_t ldy, int p0, int p1, bool acc, int c0, int c1, int nk = 4) {
  for_row_groups(a.M, nk, p0, p1, [&](int m, int n, int pb, int pe) { k[n - 1](W, act_rows(a, m, n), y + (int64_t)m * ldy, ldy, pb, pe, acc, c0, c1); });
}

template <class F> void iq_rows(const PackedMat& W, const Act& a, float* y, int64_t ldy, int p0, int p1, bool acc, int c0, int c1) {
  // one row: the per-half kernel, except IQ3XXS (its 16-lane gathers leave room for both halves at once) and IQ1S
  // (no sign masks to apply per row)
  static const Kern k[8] = {F::fmt == WFmt::IQ3XXS || F::fmt == WFmt::IQ1S ? iq_kernel<F, 1> : iq_kernel_half<F, 1>, iq_kernel<F, 2>, iq_kernel<F, 3>,
                            iq_kernel<F, 4>, iq_kernel<F, 5>, iq_kernel<F, 6>, iq_kernel<F, 7>, iq_kernel<F, 8>};
  run_rows(k, W, a, y, ldy, p0, p1, acc, c0, c1, 8);
}

}  // namespace

int g_iq_amx_min_m = 4;

// The AMX kernel from g_iq_amx_min_m rows for IQ2XXS (one tile product per 32 K); IQ1S one row later (one product
// per 32 K too, but its GEMV signs nothing per row); IQ2XS / IQ2S / IQ3XXS from 7 rows (two tile products per 32 K,
// or 16-lane gathers: their GEMV of up to 6 rows is cheaper)
bool gemv_iq_amx_rows(WFmt fmt, int M) {
  if (g_iq_amx_min_m < 0) return amx_int8_available();  // (the tests: every row count on AMX)
  const int m0 = fmt == WFmt::IQ2XXS ? g_iq_amx_min_m : fmt == WFmt::IQ1S ? g_iq_amx_min_m + 1 : std::max<int>(g_iq_amx_min_m, 7);
  return g_iq_amx_min_m > 0 && M >= m0 && amx_int8_available();
}

// Rows from which the bf16 kernel is the cheaper one: its lookups cost more than the int8 kernels', a group of 16 rows
// less (no epilogue per scale group: the formats with two scale groups per 32 K gain the most)
bool gemv_iq_bf16_rows(WFmt fmt, int M) {
  if (!wfmt_is_iq(fmt) || !amx_available()) return false;
  return M >= (fmt == WFmt::IQ2XXS ? 12 : fmt == WFmt::IQ3XXS ? 32 : 16);
}

void gemv_gguf(const PackedMat& W, const Act& a, float* y, int64_t ldy, int p0, int p1, bool acc, int c0, int c1) {
  if (wfmt_is_iq(W.fmt)) {
    XENO_CHECK((a.kinds & (1u << (int)ActKind::I8)) && a.q, "gemv: {} weights need the int8 activations", wfmt_name(W.fmt));
    if (gemv_iq_amx_rows(W.fmt, a.M)) return gemm_iq_amx(W, a, y, ldy, p0, p1, acc, c0, c1);
    switch (W.fmt) {
      case WFmt::IQ2XXS: return iq_rows<FmtIq2xxs>(W, a, y, ldy, p0, p1, acc, c0, c1);
      case WFmt::IQ2XS: return iq_rows<FmtIq2xs>(W, a, y, ldy, p0, p1, acc, c0, c1);
      case WFmt::IQ2S: return iq_rows<FmtIq2s>(W, a, y, ldy, p0, p1, acc, c0, c1);
      case WFmt::IQ1S: return iq_rows<FmtIq1s>(W, a, y, ldy, p0, p1, acc, c0, c1);
      default: return iq_rows<FmtIq3xxs>(W, a, y, ldy, p0, p1, acc, c0, c1);
    }
  }
  if (W.fmt == WFmt::Q2K) {
    XENO_CHECK((a.kinds & (1u << (int)ActKind::I8)) && a.q, "gemv: Q2K weights need the int8 activations");
    static const Kern k8[8] = {q2k_kernel<1>, q2k_kernel<2>, q2k_kernel<3>, q2k_kernel<4>,
                               q2k_kernel<5>, q2k_kernel<6>, q2k_kernel<7>, q2k_kernel<8>};
    return run_rows(k8, W, a, y, ldy, p0, p1, acc, c0, c1, 8);
  }
  const bool hp = g_q8_hp && (a.kinds & (1u << (int)ActKind::I16)) && a.q16;
  XENO_CHECK(hp || ((a.kinds & (1u << (int)ActKind::I8)) && a.q), "gemv: {} weights need int16 or int8 activations",
             wfmt_name(W.fmt));
  if (W.fmt == WFmt::Q5K) {
    static const Kern k8[8] = {q5k_kernel<1, false>, q5k_kernel<2, false>, q5k_kernel<3, false>, q5k_kernel<4, false>,
                               q5k_kernel<5, false>, q5k_kernel<6, false>, q5k_kernel<7, false>, q5k_kernel<8, false>};
    static const Kern k16[8] = {q5k_kernel<1, true>, q5k_kernel<2, true>, q5k_kernel<3, true>, q5k_kernel<4, true>,
                                q5k_kernel<5, true>, q5k_kernel<6, true>, q5k_kernel<7, true>, q5k_kernel<8, true>};
    return run_rows(hp ? k16 : k8, W, a, y, ldy, p0, p1, acc, c0, c1, 8);
  }
  if (W.fmt == WFmt::Q6K) {
    static const Kern k8[8] = {q6k_kernel<1, false>, q6k_kernel<2, false>, q6k_kernel<3, false>, q6k_kernel<4, false>,
                               q6k_kernel<5, false>, q6k_kernel<6, false>, q6k_kernel<7, false>, q6k_kernel<8, false>};
    static const Kern k16[8] = {q6k_kernel<1, true>, q6k_kernel<2, true>, q6k_kernel<3, true>, q6k_kernel<4, true>,
                                q6k_kernel<5, true>, q6k_kernel<6, true>, q6k_kernel<7, true>, q6k_kernel<8, true>};
    return run_rows(hp ? k16 : k8, W, a, y, ldy, p0, p1, acc, c0, c1, 8);
  }
  XENO_CHECK(W.fmt == WFmt::Q8B, "gemv_gguf: format {}", wfmt_name(W.fmt));
  using KernQ8 = void (*)(const PackedMat&, const Act&, const uint8_t*, const int32_t*, float*, int64_t, int, int, bool, int, int);
  static const KernQ8 k8[8] = {q8b_kernel<1, false>, q8b_kernel<2, false>, q8b_kernel<3, false>, q8b_kernel<4, false>,
                               q8b_kernel<5, false>, q8b_kernel<6, false>, q8b_kernel<7, false>, q8b_kernel<8, false>};
  static const KernQ8 k16[8] = {q8b_kernel<1, true>, q8b_kernel<2, true>, q8b_kernel<3, true>, q8b_kernel<4, true>,
                                q8b_kernel<5, true>, q8b_kernel<6, true>, q8b_kernel<7, true>, q8b_kernel<8, true>};
  // int16 rows: the byte planes made once for every row group and panel block of a slab of rows
  const int64_t Kp = a.Kp, nbk = Kp / 32;
  for (int s0 = 0; s0 < a.M; s0 += 64) {
    const Act as = act_rows(a, s0, std::min(64, a.M - s0));
    const int32_t* hs = nullptr;
    const uint8_t* pl = hp ? act_planes(as, as.M, c0, c1, &hs) : nullptr;
    for_row_groups(as.M, 8, p0, p1, [&](int m, int n, int pb, int pe) {
      (hp ? k16 : k8)[n - 1](W, act_rows(as, m, n), hp ? pl + (size_t)m * 2 * Kp : nullptr, hp ? hs + m * nbk : nullptr,
                             y + (int64_t)(s0 + m) * ldy, ldy, pb, pe, acc, c0, c1);
    });
  }
}

}  // namespace xeno
