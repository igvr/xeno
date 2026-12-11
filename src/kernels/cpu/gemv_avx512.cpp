// AVX-512 (VNNI / BF16 / VBMI) GEMV kernels over the P16 formats F4, F4I, E8S, BF16 and F32, and gemv(), the entry
// that picks a kernel by format and row count (the GGUF formats: gemv_gguf.cpp; AMX kernels: *_amx.cpp).
#include <immintrin.h>

#include <vector>

#include "core/check.h"
#include "core/trace.h"
#include "kernels/cpu/e8_decode.h"
#include "kernels/cpu/f4i.h"
#include "kernels/cpu/gemm_amx.h"
#include "kernels/cpu/gemv.h"

namespace xeno {
// --------------------------------------------------------------------------------------------------------------
// F4 (MXFP4): u8 = 2*e2m1 + 12 ; dot = Σ u·x − 12·Σx ; y += dot · 2^(e−127) · s_x / 2
// --------------------------------------------------------------------------------------------------------------
static const int8_t kF4LutU8[16] = {12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0};

static inline __m512i f4_table() {
  alignas(64) int8_t t[64];
  for (int i = 0; i < 64; ++i) t[i] = kF4LutU8[i & 15];
  return _mm512_load_si512((const void*)t);
}

static inline __m512 e8m0_scales16(const uint8_t* p) {
  __m512i e = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)p));
  return _mm512_castsi512_ps(_mm512_slli_epi32(e, 23));
}

template <int NP, int MT>
static void gemv_f4_kernel(const PackedMat& W, const Act& a, float* y, int64_t ldy, int p0, int p1, bool acc_out, int c0, int c1) {
  const __m512i T = f4_table();
  const size_t cb = wfmt_chunk_bytes(WFmt::F4);
  const size_t pb = W.panel_bytes();
  const int64_t Kp = a.Kp;
  for (int p = p0; p < p1; p += NP) {
    const int np = std::min(NP, p1 - p);
    __m512 accf[NP][MT];
    for (int i = 0; i < NP; ++i)
      for (int m = 0; m < MT; ++m) accf[i][m] = _mm512_setzero_ps();
    const uint8_t* pan[NP];
    for (int i = 0; i < NP; ++i) pan[i] = W.data + pb * (size_t)(p + (i < np ? i : 0));
    for (int c = c0; c < c1; ++c) {
      stream_pf_chunk<NP>(pan, np, cb, pb, c, c0, c1, p, p1);
      for (int b = 0; b < 4; ++b) {
        const int blk = c * 4 + b;
        __m512i acc[NP][MT];
        for (int i = 0; i < NP; ++i)
          for (int m = 0; m < MT; ++m) acc[i][m] = _mm512_setzero_si512();
#pragma GCC unroll 4
        for (int j = 0; j < 4; ++j) {
          const int kofs = c * 128 + b * 32 + j * 8;
          __m512i xl[MT], xh[MT];
          for (int m = 0; m < MT; ++m) {
            const int32_t* xq = (const int32_t*)(a.q + (int64_t)m * Kp + kofs);
            xl[m] = _mm512_set1_epi32(xq[0]);
            xh[m] = _mm512_set1_epi32(xq[1]);
          }
          for (int i = 0; i < NP; ++i) {
            const __m512i w = _mm512_load_si512((const void*)(pan[i] + (size_t)c * cb + (b * 4 + j) * 64));
            const __m512i lo = _mm512_permutexvar_epi8(w, T);
            const __m512i hi = _mm512_permutexvar_epi8(_mm512_srli_epi16(w, 4), T);
            for (int m = 0; m < MT; ++m) {
              acc[i][m] = _mm512_dpbusd_epi32(acc[i][m], lo, xl[m]);
              acc[i][m] = _mm512_dpbusd_epi32(acc[i][m], hi, xh[m]);
            }
          }
        }
        for (int i = 0; i < NP; ++i) {
          const __m512 ws = e8m0_scales16(pan[i] + (size_t)c * cb + 16 * 64 + b * 16);
          for (int m = 0; m < MT; ++m) {
            const int64_t bi = (int64_t)m * (Kp / 32) + blk;
            __m512i d = _mm512_sub_epi32(acc[i][m], _mm512_set1_epi32(12 * a.bsum[bi]));
            __m512 sc = _mm512_mul_ps(ws, _mm512_set1_ps(0.5f * a.s[bi]));
            accf[i][m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d), sc, accf[i][m]);
          }
        }
      }
    }
    for (int i = 0; i < np; ++i)
      for (int m = 0; m < MT; ++m) {
        float* yp = y + (int64_t)m * ldy + (int64_t)(p + i) * 16;
        int64_t rows = std::min<int64_t>(16, W.N - (int64_t)(p + i) * 16);
        __mmask16 mk = rows >= 16 ? 0xffff : (__mmask16)((1u << rows) - 1);
        __m512 v = accf[i][m];
        if (acc_out) v = _mm512_add_ps(v, _mm512_maskz_loadu_ps(mk, yp));
        _mm512_mask_storeu_ps(yp, mk, v);
      }
  }
}

// --------------------------------------------------------------------------------------------------------------
// F4I (f4i.h): F4 codes, the block scales are the syndrome of the chunk's zero-code signs. Same products and the
// same fma chain as F4, so the outputs are bit-identical to the F4 packing of the same matrix:
//  * accumulators start at −12·Σx (exact in int32); a chunk's 4 block sums wait until the chunk's syndrome is known;
//  * the hi-nibble index of vector j of a block is ror(w, 4 − d_j) with a table per d (d = 0, 1, 2, 0), and the
//    rotated indices are the fold inputs: 1 xor + 7 ternlog per chunk and panel;
//  * syndrome: 2 vpclmulqdq + xor + vpshufb per chunk and panel → dword r = row r's offsets (2 bits per block);
//  * scales: vpermps from the activation's tables 2^o · s_x/2 (Act::f4t) (o = index bits 0–1 for even blocks, 2–3
//    for odd ones), the panel's 2^(base − 127) multiplies its result (powers of two: exact, so the fma chain rounds
//    as F4's).
// --------------------------------------------------------------------------------------------------------------
static inline __m512i f4_table_d(int d) {
  alignas(64) int8_t t[64];
  for (int i = 0; i < 64; ++i) t[i] = kF4LutU8[(i >> d) & 15];
  return _mm512_load_si512((const void*)t);
}

template <int NP, int MT>
static void gemv_f4i_kernel(const PackedMat& W, const Act& a, float* y, int64_t ldy, int p0, int p1, bool acc_out, int c0, int c1) {
  const __m512i T0 = f4_table_d(0), T1 = f4_table_d(1), T2 = f4_table_d(2);
  const size_t pb = W.panel_bytes();
  const uint8_t* meta = W.aux_data();
  const int64_t Kp = a.Kp, nbk = Kp / 32;
  // vpmultishiftqb controls: byte i of the result = 8 bits of its qword from bit 8 i + s
  __m512i msc[5];
  for (int s = 2; s <= 4; ++s) {
    uint64_t ctl = 0;
    for (int i = 0; i < 8; ++i) ctl |= (uint64_t)(8 * i + s) << (8 * i);
    msc[s] = _mm512_set1_epi64((long long)ctl);
  }
  const __m512i key = _mm512_load_si512((const void*)kF4iKey);
  // bytes 5..8 of each 128-bit lane → byte 0 of its dwords 0..3
  const __m512i win = _mm512_set_epi8(-1, -1, -1, 8, -1, -1, -1, 7, -1, -1, -1, 6, -1, -1, -1, 5,
                                      -1, -1, -1, 8, -1, -1, -1, 7, -1, -1, -1, 6, -1, -1, -1, 5,
                                      -1, -1, -1, 8, -1, -1, -1, 7, -1, -1, -1, 6, -1, -1, -1, 5,
                                      -1, -1, -1, 8, -1, -1, -1, 7, -1, -1, -1, 6, -1, -1, -1, 5);
  // scale tables [m][block][16]: the activation's (built once per token by act_prepare) or, for int8 rows prepared
  // without them, built here for this call's chunks
  const float* tabs = a.f4t;
  if (!tabs) {
    static thread_local std::vector<float> tabv;
    tabv.resize((size_t)MT * nbk * 16);
    for (int m = 0; m < MT; ++m) f4t_fill(&tabv[(size_t)m * nbk * 16], a.s + (size_t)m * nbk, 4 * c0, 4 * c1);
    tabs = tabv.data();
  }
  for (int p = p0; p < p1; p += NP) {
    const int np = std::min(NP, p1 - p);
    __m512 accf[NP][MT];
    for (int i = 0; i < NP; ++i)
      for (int m = 0; m < MT; ++m) accf[i][m] = _mm512_setzero_ps();
    const uint8_t* pan[NP];
    F4iPanel pc[NP];
    for (int i = 0; i < NP; ++i) {
      pan[i] = W.data + pb * (size_t)(p + (i < np ? i : 0));
      pc[i].init(meta, p + (i < np ? i : 0), c0);
    }
    for (int c = c0; c < c1; ++c) {
      stream_pf_chunk<NP>(pan, np, wfmt_chunk_bytes(WFmt::F4I), pb, c, c0, c1, p, p1);
      __m512i accb[NP][MT][4], X[NP], pend[NP];
#pragma GCC unroll 4
      for (int b = 0; b < 4; ++b) {
        const int blk = c * 4 + b;
        __m512i acc[NP][MT];
        for (int m = 0; m < MT; ++m) {
          const __m512i nb = _mm512_set1_epi32(-12 * a.bsum[m * nbk + blk]);
          for (int i = 0; i < NP; ++i) acc[i][m] = nb;
        }
#pragma GCC unroll 4
        for (int j = 0; j < 4; ++j) {
          const int kofs = c * 128 + b * 32 + j * 8;
          __m512i xl[MT], xh[MT];
          for (int m = 0; m < MT; ++m) {
            const int32_t* xq = (const int32_t*)(a.q + (int64_t)m * Kp + kofs);
            xl[m] = _mm512_set1_epi32(xq[0]);
            xh[m] = _mm512_set1_epi32(xq[1]);
          }
          for (int i = 0; i < NP; ++i) {
            const __m512i w = _mm512_load_si512((const void*)(pan[i] + (size_t)c * 1024 + (b * 4 + j) * 64));
            const __m512i lo = _mm512_permutexvar_epi8(w, T0);
            const __m512i sh = f4i_ms(b, j) ? _mm512_multishift_epi64_epi8(msc[kF4iRot[j]], w)
                               : j == 1 ? _mm512_ror_epi32(w, 3) : j == 2 ? _mm512_ror_epi32(w, 2) : _mm512_ror_epi32(w, 4);
            const __m512i hi = _mm512_permutexvar_epi8(sh, j == 1 ? T1 : j == 2 ? T2 : T0);
            for (int m = 0; m < MT; ++m) {
              acc[i][m] = _mm512_dpbusd_epi32(acc[i][m], lo, xl[m]);
              acc[i][m] = _mm512_dpbusd_epi32(acc[i][m], hi, xh[m]);
            }
            const __m512i f = j == 0 ? w : sh;
            if ((j & 1) == 0) pend[i] = f;
            else if (b == 0 && j == 1) X[i] = _mm512_xor_si512(pend[i], f);
            else X[i] = _mm512_ternarylogic_epi32(X[i], pend[i], f, 0x96);
          }
        }
        for (int i = 0; i < NP; ++i)
          for (int m = 0; m < MT; ++m) accb[i][m][b] = acc[i][m];
      }
      for (int i = 0; i < NP; ++i) {
        if (__builtin_expect(pc[i].wide, 0)) {  // plain e8m0 scales (span > 4 exponents): F4's products
          for (int b = 0; b < 4; ++b) {
            const __m512 ws = e8m0_scales16(pc[i].scales(c) + 16 * b);
            for (int m = 0; m < MT; ++m)
              accf[i][m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(accb[i][m][b]),
                                           _mm512_mul_ps(ws, _mm512_set1_ps(0.5f * a.s[m * nbk + c * 4 + b])), accf[i][m]);
          }
          continue;
        }
        const __m512i P = _mm512_xor_si512(_mm512_clmulepi64_epi128(X[i], key, 0x00), _mm512_clmulepi64_epi128(X[i], key, 0x11));
        const __m512i S = f4i_apply_escapes(_mm512_shuffle_epi8(P, win), pc[i], c);
        const __m512i S23 = _mm512_srli_epi32(S, 4);
        for (int m = 0; m < MT; ++m) {
          const float* tab = tabs + ((size_t)m * nbk + 4 * c) * 16;
          accf[i][m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(accb[i][m][0]), _mm512_permutexvar_ps(S, _mm512_loadu_ps(tab)), accf[i][m]);
          accf[i][m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(accb[i][m][1]), _mm512_permutexvar_ps(S, _mm512_loadu_ps(tab + 16)), accf[i][m]);
          accf[i][m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(accb[i][m][2]), _mm512_permutexvar_ps(S23, _mm512_loadu_ps(tab + 32)), accf[i][m]);
          accf[i][m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(accb[i][m][3]), _mm512_permutexvar_ps(S23, _mm512_loadu_ps(tab + 48)), accf[i][m]);
        }
      }
    }
    for (int i = 0; i < np; ++i) {
      const __m512 ps = _mm512_castsi512_ps(_mm512_set1_epi32(pc[i].base << 23));  // 2^(base − 127)
      for (int m = 0; m < MT; ++m) {
        float* yp = y + (int64_t)m * ldy + (int64_t)(p + i) * 16;
        int64_t rows = std::min<int64_t>(16, W.N - (int64_t)(p + i) * 16);
        __mmask16 mk = rows >= 16 ? 0xffff : (__mmask16)((1u << rows) - 1);
        __m512 v = _mm512_mul_ps(accf[i][m], ps);
        if (acc_out) v = _mm512_add_ps(v, _mm512_maskz_loadu_ps(mk, yp));
        _mm512_mask_storeu_ps(yp, mk, v);
      }
    }
  }
}

// --------------------------------------------------------------------------------------------------------------
// E8S (FP8 e4m3, exact) × bf16 activations. The arithmetic is the AMX tile product's, so that the AVX-512 kernel
// below and the AMX kernel (gemv_e8_amx.cpp) give the same bits and a step may take either by its row count:
//   per 32-K sub-block and row:  fe = fma chain from +0 over the even K, fo = the same over the odd K (K ascending)
//   the sub-block's e8m0 scale is added to the weights' bf16 exponents:  y = y + (fe + fo)
// with flush-to-zero / denormals-are-zero (E8Mxcsr) — TDPBF16PS computes C + (fe + fo) exactly so. vdpbf16ps would be
// one interleaved chain (odd K of a pair first) and costs 4 uops (2 on port 5) against 1 for an fma: per 64 weight
// bytes and token 2 vdpbf16ps = 4.2 cycles, 4 fma with the activation broadcast from memory = 2. The weights decode
// once per vector (e8_decode.h).
// xf: the bf16 activations as fp32 (row stride Kp), expanded once per call by the dispatcher.
// --------------------------------------------------------------------------------------------------------------
template <int NP, int MT>
static inline __attribute__((always_inline)) void gemv_e8_impl(const PackedMat& W, const float* xf, int64_t Kp, float* y,
                                                               int64_t ldy, int p0, int p1, bool acc_out, int c0, int c1) {
  const __m512i hmask = _mm512_set1_epi32((int)0xffff0000u);
  const int nch = W.nchunks();
  const size_t cb = wfmt_chunk_bytes(WFmt::E8S);
  const size_t pb = W.panel_bytes();
  for (int p = p0; p < p1; p += NP) {
    const int np = std::min(NP, p1 - p);
    __m512 accf[NP][MT];
    for (int i = 0; i < NP; ++i)
      for (int m = 0; m < MT; ++m) accf[i][m] = _mm512_setzero_ps();
    const uint8_t* pan[NP];
    for (int i = 0; i < NP; ++i) pan[i] = W.data + pb * (size_t)(p + (i < np ? i : 0));
    for (int c = c0; c < c1; ++c) {
      for (int t = 0; t < 4; ++t) {  // 32-K sub-blocks: one tile product each on AMX
        __m512 ae[NP][MT], ao[NP][MT];
        __m512i dl[NP];
        for (int i = 0; i < NP; ++i) {
          for (int m = 0; m < MT; ++m) ae[i][m] = ao[i][m] = _mm512_setzero_ps();
          dl[i] = e8s_delta(pan[i][cb * nch + c * 4 + t]);
        }
#pragma GCC unroll 4
        for (int v = t * 8; v < t * 8 + 8; ++v) {
          const int kofs = c * 128 + v * 4;
          for (int i = 0; i < NP; ++i) {
            __m512i wa, wb;
            e8_pairs(_mm512_load_si512((const void*)(pan[i] + (size_t)c * cb + v * 64)), dl[i], wa, wb);
            const __m512 e0 = _mm512_castsi512_ps(_mm512_slli_epi32(wa, 16)), o0 = _mm512_castsi512_ps(_mm512_and_si512(wa, hmask));
            const __m512 e1 = _mm512_castsi512_ps(_mm512_slli_epi32(wb, 16)), o1 = _mm512_castsi512_ps(_mm512_and_si512(wb, hmask));
            for (int m = 0; m < MT; ++m) {
              const float* x = xf + (int64_t)m * Kp + kofs;
              ae[i][m] = _mm512_fmadd_ps(e0, _mm512_set1_ps(x[0]), ae[i][m]);
              ao[i][m] = _mm512_fmadd_ps(o0, _mm512_set1_ps(x[1]), ao[i][m]);
              ae[i][m] = _mm512_fmadd_ps(e1, _mm512_set1_ps(x[2]), ae[i][m]);
              ao[i][m] = _mm512_fmadd_ps(o1, _mm512_set1_ps(x[3]), ao[i][m]);
            }
          }
        }
        for (int i = 0; i < NP; ++i)
          for (int m = 0; m < MT; ++m) accf[i][m] = _mm512_add_ps(accf[i][m], _mm512_add_ps(ae[i][m], ao[i][m]));
      }
    }
    for (int i = 0; i < np; ++i)
      for (int m = 0; m < MT; ++m) {
        float* yp = y + (int64_t)m * ldy + (int64_t)(p + i) * 16;
        int64_t rows = std::min<int64_t>(16, W.N - (int64_t)(p + i) * 16);
        __mmask16 mk = rows >= 16 ? 0xffff : (__mmask16)((1u << rows) - 1);
        __m512 v = accf[i][m];
        if (acc_out) v = _mm512_add_ps(v, _mm512_maskz_loadu_ps(mk, yp));
        _mm512_mask_storeu_ps(yp, mk, v);
      }
  }
}

// cnt bf16 activation rows from h (row stride Kp), columns [k0, k1), as fp32 (xf[m][k], row stride Kp)
static void e8_expand_acts(const uint16_t* h, int64_t Kp, int cnt, int64_t k0, int64_t k1, float* xf) {
  for (int m = 0; m < cnt; ++m) {
    const uint16_t* hr = h + (int64_t)m * Kp;
    float* fr = xf + (int64_t)m * Kp;
    for (int64_t k = k0; k < k1; k += 16)
      _mm512_storeu_si512((void*)(fr + k), _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(hr + k))), 16));
  }
}

// Rows per call from which the fp8 GEMVs take the AMX kernel (0 = never). Below it, and on CPUs without AMX, the
// AVX-512 kernel: the same bits either way. 2: a one-row call (plain decode) stays on AVX-512. The AMX kernel takes
// fewer cycles at one row too, but it would be the only AMX code of a plain decode step, and one AMX instruction per
// token keeps every core on the lower AMX turbo clock for the rest of the step.
int g_e8_amx_min_m = 2;

static void gemv_e8s(const PackedMat& W, const Act& a, float* y, int64_t ldy, int p0, int p1, bool acc, int c0, int c1) {
  const E8Mxcsr fpenv;
  const int M = a.M;
  const int64_t Kp = a.Kp;
  if (g_e8_amx_min_m > 0 && M >= g_e8_amx_min_m && amx_available()) {
    for (int m = 0; m < M; m += 16)
      gemv_e8_amx(W, a.h + (int64_t)m * Kp, Kp, std::min(16, M - m), y + (int64_t)m * ldy, ldy, p0, p1, acc, c0, c1);
    return;
  }
  // token groups of 16 (one expansion each, L2-resident), panel blocks of 4 inside so the panels stay in L1 across
  // the group's 4-token passes
  static thread_local std::vector<float> xbuf;
  const int G = std::min(M, 16);
  if (xbuf.size() < (size_t)G * Kp + 16) xbuf.resize((size_t)G * Kp + 16);
  float* xf = (float*)(((uintptr_t)xbuf.data() + 63) & ~uintptr_t(63));
  for (int g0 = 0; g0 < M; g0 += 16) {
    const int gm = std::min(16, M - g0);
    e8_expand_acts(a.h + (int64_t)g0 * Kp, Kp, gm, (int64_t)c0 * 128, (int64_t)c1 * 128, xf);
    float* yg = y + (int64_t)g0 * ldy;
    const int PB = gm <= 4 ? (p1 - p0) : 4;
    for (int pb = p0; pb < p1; pb += PB) {
      const int pe = std::min(p1, pb + PB);
      int m = 0;
      for (; m + 4 <= gm; m += 4) gemv_e8_impl<1, 4>(W, xf + (int64_t)m * Kp, Kp, yg + (int64_t)m * ldy, ldy, pb, pe, acc, c0, c1);
      const int rem = gm - m;
      const float* xr = xf + (int64_t)m * Kp;
      float* yr = yg + (int64_t)m * ldy;
      // two fma chains per (panel, row), 2 fma each per vector: 4 chains keep both fma ports busy, and more
      // panels at once only spill (32 zmm: 3 accumulators per chain pair + the decode's 8 temporaries)
      if (rem == 1) {
        const int pm = pb + ((pe - pb) & ~1);  // a last odd panel on its own: a padded pair would decode it twice
        if (pm > pb) gemv_e8_impl<2, 1>(W, xr, Kp, yr, ldy, pb, pm, acc, c0, c1);
        if (pm < pe) gemv_e8_impl<1, 1>(W, xr, Kp, yr, ldy, pm, pe, acc, c0, c1);
      } else if (rem == 2) gemv_e8_impl<1, 2>(W, xr, Kp, yr, ldy, pb, pe, acc, c0, c1);
      else if (rem == 3) gemv_e8_impl<1, 3>(W, xr, Kp, yr, ldy, pb, pe, acc, c0, c1);
    }
  }
}

// --------------------------------------------------------------------------------------------------------------
// BF16 weights × F32 activations (exact products, fp32 accumulate)
// --------------------------------------------------------------------------------------------------------------
template <int NP, int MT>
static void gemv_bf16_kernel(const PackedMat& W, const Act& a, float* y, int64_t ldy, int p0, int p1, bool acc_out, int c0, int c1) {
  const size_t cb = wfmt_chunk_bytes(WFmt::BF16);
  const size_t pb = W.panel_bytes();
  const int64_t Kp = a.Kp;
  const __m512i hmask = _mm512_set1_epi32((int)0xffff0000u);
  for (int p = p0; p < p1; p += NP) {
    const int np = std::min(NP, p1 - p);
    __m512 acc[NP][MT][2];
    for (int i = 0; i < NP; ++i)
      for (int m = 0; m < MT; ++m) acc[i][m][0] = acc[i][m][1] = _mm512_setzero_ps();
    const uint8_t* pan[NP];
    for (int i = 0; i < NP; ++i) pan[i] = W.data + pb * (size_t)(p + (i < np ? i : 0));
    for (int c = c0; c < c1; ++c) {
      stream_pf_chunk<NP>(pan, np, cb, pb, c, c0, c1, p, p1);
#pragma GCC unroll 4
      for (int v = 0; v < 64; ++v) {
        const int kofs = c * 128 + v * 2;
        for (int i = 0; i < NP; ++i) {
          const __m512i w = _mm512_load_si512((const void*)(pan[i] + (size_t)c * cb + v * 64));
          const __m512 we = _mm512_castsi512_ps(_mm512_slli_epi32(w, 16));
          const __m512 wo = _mm512_castsi512_ps(_mm512_and_si512(w, hmask));
          for (int m = 0; m < MT; ++m) {
            const float* xf = a.f + (int64_t)m * Kp + kofs;
            acc[i][m][0] = _mm512_fmadd_ps(we, _mm512_set1_ps(xf[0]), acc[i][m][0]);
            acc[i][m][1] = _mm512_fmadd_ps(wo, _mm512_set1_ps(xf[1]), acc[i][m][1]);
          }
        }
      }
    }
    for (int i = 0; i < np; ++i)
      for (int m = 0; m < MT; ++m) {
        float* yp = y + (int64_t)m * ldy + (int64_t)(p + i) * 16;
        int64_t rows = std::min<int64_t>(16, W.N - (int64_t)(p + i) * 16);
        __mmask16 mk = rows >= 16 ? 0xffff : (__mmask16)((1u << rows) - 1);
        __m512 v = _mm512_add_ps(acc[i][m][0], acc[i][m][1]);
        if (acc_out) v = _mm512_add_ps(v, _mm512_maskz_loadu_ps(mk, yp));
        _mm512_mask_storeu_ps(yp, mk, v);
      }
  }
}

template <int NP, int MT>
static void gemv_f32_kernel(const PackedMat& W, const Act& a, float* y, int64_t ldy, int p0, int p1, bool acc_out, int c0, int c1) {
  const size_t cb = wfmt_chunk_bytes(WFmt::F32);
  const size_t pb = W.panel_bytes();
  const int64_t Kp = a.Kp;
  for (int p = p0; p < p1; p += NP) {
    const int np = std::min(NP, p1 - p);
    __m512 acc[NP][MT][2];
    for (int i = 0; i < NP; ++i)
      for (int m = 0; m < MT; ++m) acc[i][m][0] = acc[i][m][1] = _mm512_setzero_ps();
    const uint8_t* pan[NP];
    for (int i = 0; i < NP; ++i) pan[i] = W.data + pb * (size_t)(p + (i < np ? i : 0));
    for (int c = c0; c < c1; ++c) {
#pragma GCC unroll 4
      for (int v = 0; v < 128; v += 2) {
        const int kofs = c * 128 + v;
        for (int i = 0; i < NP; ++i) {
          const __m512 w0 = _mm512_load_ps((const float*)(pan[i] + (size_t)c * cb + v * 64));
          const __m512 w1 = _mm512_load_ps((const float*)(pan[i] + (size_t)c * cb + (v + 1) * 64));
          for (int m = 0; m < MT; ++m) {
            const float* xf = a.f + (int64_t)m * Kp + kofs;
            acc[i][m][0] = _mm512_fmadd_ps(w0, _mm512_set1_ps(xf[0]), acc[i][m][0]);
            acc[i][m][1] = _mm512_fmadd_ps(w1, _mm512_set1_ps(xf[1]), acc[i][m][1]);
          }
        }
      }
    }
    for (int i = 0; i < np; ++i)
      for (int m = 0; m < MT; ++m) {
        float* yp = y + (int64_t)m * ldy + (int64_t)(p + i) * 16;
        int64_t rows = std::min<int64_t>(16, W.N - (int64_t)(p + i) * 16);
        __mmask16 mk = rows >= 16 ? 0xffff : (__mmask16)((1u << rows) - 1);
        __m512 v = _mm512_add_ps(acc[i][m][0], acc[i][m][1]);
        if (acc_out) v = _mm512_add_ps(v, _mm512_maskz_loadu_ps(mk, yp));
        _mm512_mask_storeu_ps(yp, mk, v);
      }
  }
}

// Panels [pb, pe) for MT rows: groups of NP panels (4 at one row, 2 otherwise: independent accumulator chains for the
// ports), then the remainder through the narrower instantiations. The kernels pad a short group with copies of its
// first panel, so a remainder run at full width costs a whole group: at one row a 1-panel slice (the narrow
// projections of a decode step, split over a node's threads) would take the cycles of 4 panels in every format.
// Panels are independent: the same bits. PAD3: the fp32 kernels (2 fma chains per panel and row, bound by the fma
// latency below 4 panels) keep a remainder of 3 as one padded group.
#define XENO_DEFINE_DISPATCH(NAME, KERNEL, PAD3)                                                                  \
  template <int MT>                                                                                              \
  static inline void NAME##_panels(const PackedMat& W, const Act& s, float* y, int64_t ldy, int pb, int pe, bool acc, \
                                   int c0, int c1) {                                                             \
    constexpr int NP = MT == 1 ? 4 : 2;                                                                          \
    int p = pb + (pe - pb) / NP * NP;                                                                            \
    if (p > pb) KERNEL<NP, MT>(W, s, y, ldy, pb, p, acc, c0, c1);                                                \
    if constexpr (NP == 4) {                                                                                     \
      if (PAD3 && pe - p == 3) {                                                                                 \
        KERNEL<4, MT>(W, s, y, ldy, p, pe, acc, c0, c1);                                                         \
        p = pe;                                                                                                  \
      } else if (pe - p >= 2) {                                                                                  \
        KERNEL<2, MT>(W, s, y, ldy, p, p + 2, acc, c0, c1);                                                      \
        p += 2;                                                                                                  \
      }                                                                                                          \
    }                                                                                                            \
    if (p < pe) KERNEL<1, MT>(W, s, y, ldy, p, pe, acc, c0, c1);                                                 \
  }                                                                                                              \
  static void NAME(const PackedMat& W, const Act& a, float* y, int64_t ldy, int p0, int p1, bool acc, int c0, int c1) { \
    const int M = a.M;                                                                                           \
    /* panel-blocked outer loop so the weight panels stay in L1/L2 across token blocks */                        \
    const int PB = M <= 4 ? (p1 - p0) : 4;                                                                       \
    for (int pb = p0; pb < p1; pb += PB) {                                                                       \
      const int pe = std::min(p1, pb + PB);                                                                      \
      int m = 0;                                                                                                 \
      for (; m + 4 <= M; m += 4) {                                                                               \
        Act s = act_rows(a, m, 4);                                                                               \
        NAME##_panels<4>(W, s, y + (int64_t)m * ldy, ldy, pb, pe, acc, c0, c1);                                  \
      }                                                                                                          \
      int rem = M - m;                                                                                           \
      if (!rem) continue;                                                                                        \
      Act s = act_rows(a, m, rem);                                                                               \
      float* yy = y + (int64_t)m * ldy;                                                                          \
      if (rem == 1) NAME##_panels<1>(W, s, yy, ldy, pb, pe, acc, c0, c1);                                        \
      else if (rem == 2) NAME##_panels<2>(W, s, yy, ldy, pb, pe, acc, c0, c1);                                   \
      else NAME##_panels<3>(W, s, yy, ldy, pb, pe, acc, c0, c1);                                                 \
    }                                                                                                            \
  }

XENO_DEFINE_DISPATCH(gemv_f4_avx, gemv_f4_kernel, false)
XENO_DEFINE_DISPATCH(gemv_f4i_avx, gemv_f4i_kernel, false)
XENO_DEFINE_DISPATCH(gemv_bf16w, gemv_bf16_kernel, true)
XENO_DEFINE_DISPATCH(gemv_f32w, gemv_f32_kernel, true)

// F4 / F4I: the AMX-INT8 kernel (gemm_f4_amx: any row count, one lookup of the weights for all rows) from
// g_f4_amx_min_m rows per call (tests/test_f4_amx): the tile path pays a fixed cost per 64 weight bytes before the
// first row (two lookups and two stores per weight vector, four TILESTOREDs of 16 store uops per chunk) and little
// per row after it, the AVX-512 kernel pays for every row.
int g_f4_amx_min_m = 5;
static inline bool f4_amx_rows(int M) { return g_f4_amx_min_m > 0 && M >= g_f4_amx_min_m && amx_int8_available(); }
bool gemv_wants_f4t(WFmt fmt, int M) { return fmt == WFmt::F4I && !f4_amx_rows(M); }
static void gemv_f4_any(const PackedMat& W, const Act& a, float* y, int64_t ldy, int p0, int p1, bool acc, int c0, int c1) {
  if (f4_amx_rows(a.M)) return gemm_f4_amx(W, a, y, ldy, p0, p1, acc, c0, c1);
  if (W.fmt == WFmt::F4I) gemv_f4i_avx(W, a, y, ldy, p0, p1, acc, c0, c1);
  else gemv_f4_avx(W, a, y, ldy, p0, p1, acc, c0, c1);
}

void gemv_pair(const PackedMat& W1, const PackedMat& W3, const Act& a, float* y1, float* y3, int64_t ldy, int p0, int p1) {
  if (p1 > p0 && a.M > 0 && a.large && (a.kinds & (1u << (int)ActKind::BF16)) && a.h && wfmt_is_iq(W1.fmt) && wfmt_is_iq(W3.fmt) &&
      gemv_iq_bf16_rows(W1.fmt, a.M) && gemv_iq_bf16_rows(W3.fmt, a.M))
    return gemm_iq_bf16_pair(W1, W3, a.h, a.Kp, a.M, y1, y3, ldy, p0, p1);
  // the i-quant GEMVs of two or more rows read the activations + 128 (gemv_gguf.cpp): made here once for both
  if (p1 > p0 && a.M >= 2 && !a.qu && a.q && wfmt_is_iq(W1.fmt) && wfmt_is_iq(W3.fmt) &&
      !(gemv_iq_amx_rows(W1.fmt, a.M) && gemv_iq_amx_rows(W3.fmt, a.M))) {
    thread_local std::vector<uint8_t> qu;
    const size_t n = (size_t)a.M * a.Kp;
    if (qu.size() < n) qu.resize(n);
    const __m512i x80 = _mm512_set1_epi8((char)0x80);
    for (size_t k = 0; k < n; k += 64)
      _mm512_storeu_si512((void*)(qu.data() + k), _mm512_xor_si512(_mm512_loadu_si512((const void*)(a.q + k)), x80));
    Act b = a;
    b.qu = qu.data();
    gemv(W1, b, y1, ldy, p0, p1);
    gemv(W3, b, y3, ldy, p0, p1);
    return;
  }
  gemv(W1, a, y1, ldy, p0, p1);
  gemv(W3, a, y3, ldy, p0, p1);
}

void gemv(const PackedMat& W, const Act& a, float* y, int64_t ldy, int p0, int p1, bool accumulate, int c0, int c1) {
  ZoneScoped;
  ZoneValue(a.M);
  if (p1 <= p0 || a.M <= 0) return;
  if (c1 < 0) c1 = W.nchunks();
  if (c1 <= c0) return;
  if (a.large && c0 == 0 && c1 == W.nchunks() && (a.kinds & (1u << (int)ActKind::BF16)) && a.h) {
    if (wfmt_is_iq(W.fmt)) {  // their own bf16 kernel; below its row count the int8 rows
      if (gemv_iq_bf16_rows(W.fmt, a.M)) return gemm_iq_bf16(W, a.h, a.Kp, a.M, y, ldy, p0, p1, accumulate);
    } else if (a.M >= g_amx_min_m && gemm_large_m_available()) {
      gemm_large_m(W, a.h, a.Kp, a.M, y, ldy, p0, p1, accumulate);
      return;
    }
  }
  switch (W.fmt) {
    case WFmt::F4:
    case WFmt::F4I: gemv_f4_any(W, a, y, ldy, p0, p1, accumulate, c0, c1); break;
    case WFmt::E8S: gemv_e8s(W, a, y, ldy, p0, p1, accumulate, c0, c1); break;
    case WFmt::BF16: gemv_bf16w(W, a, y, ldy, p0, p1, accumulate, c0, c1); break;
    case WFmt::F32: gemv_f32w(W, a, y, ldy, p0, p1, accumulate, c0, c1); break;
    case WFmt::IQ2XXS:
    case WFmt::IQ2XS:
    case WFmt::IQ2S:
    case WFmt::IQ3XXS:
    case WFmt::IQ1S:
    case WFmt::Q5K:
    case WFmt::Q8B:
    case WFmt::Q2K:
    case WFmt::Q6K: gemv_gguf(W, a, y, ldy, p0, p1, accumulate, c0, c1); break;
    default: fatal("gemv: format {} not implemented", wfmt_name(W.fmt));
  }
}

void gemv_ref(const PackedMat& W, const Act& a, float* y, int64_t ldy) {
  std::vector<float> dense((size_t)W.N * W.K);
  unpack_to_f32(W, dense.data());
  ActKind kind = act_kind(W.fmt);
  for (int m = 0; m < a.M; ++m) {
    std::vector<double> x(W.K);
    for (int64_t k = 0; k < W.K; ++k) {
      if (kind == ActKind::I8) x[k] = (double)a.q[(int64_t)m * a.Kp + k] * a.s[(int64_t)m * (a.Kp / 32) + k / 32];
      else if (kind == ActKind::BF16) x[k] = bf16_to_f32(a.h[(int64_t)m * a.Kp + k]);
      else if (kind == ActKind::I16) x[k] = (double)a.q16[(int64_t)m * a.Kp + k] * a.s16[(int64_t)m * (a.Kp / 32) + k / 32];
      else x[k] = a.f[(int64_t)m * a.Kp + k];
    }
    for (int64_t r = 0; r < W.N; ++r) {
      double acc = 0;
      for (int64_t k = 0; k < W.K; ++k) acc += (double)dense[r * W.K + k] * x[k];
      y[(int64_t)m * ldy + r] = (float)acc;
    }
  }
}

}  // namespace xeno
