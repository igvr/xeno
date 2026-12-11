// FP8 (E8S) GEMV on AMX-BF16 for decode and verify steps (compiled with -mamx-tile -mamx-bf16; gemv_avx512.cpp
// holds the arithmetic's definition and the AVX-512 kernel that gives the same bits).
//
// Why a kernel of our own and not the large-M GEMM (the brgemm): a token's result must not depend on how many rows
// its step holds (gemv.h kDecodeMaxT), so the 1-row AVX-512 path and this one must round alike. TDPBF16PS computes
// C + (fe + fo) with fe / fo the fma chains over a tile's even / odd K — the AVX-512 kernel is written to that order,
// and the weights go to the B tile exactly as e8_pairs decodes them (a tile row = one unpack result, no shuffle).
//
// Per (panel, 32-K sub-block): 8 weight vectors decode into 16 B rows on the stack (L1), one tile load, one tile
// product against the A tile — the step's bf16 activation rows read in place (row stride 2 Kp bytes), loaded once per
// sub-block for the panel group. The decode is the cost (~4 cycles per vector, port-bound); the tile product (10–16
// cycles per sub-block, one at a time in the TMUL unit) overlaps it, so a sub-block costs the same for 1 row as for 16
// where the AVX-512 kernel pays 4 fma per row and vector. The sub-block's e8m0 scale is added to the bf16 exponents
// (exact), so C accumulates the panel's whole K range and is stored once per panel.
#include <immintrin.h>

#include <algorithm>

#include "core/check.h"
#include "kernels/cpu/e8_decode.h"
#include "kernels/cpu/gemm_amx.h"

namespace xeno {

namespace {

struct alignas(64) TileCfg {
  uint8_t palette = 1, start_row = 0;
  uint8_t reserved[14] = {0};
  uint16_t colsb[16] = {0};
  uint8_t rows[16] = {0};
};

constexpr int kNP = 4;   // panels per pass: tmm0..3 = C, tmm4 = A, tmm5 / tmm6 = B (by panel parity)
constexpr int kLag = 2;  // blocks decoded ahead of the block being multiplied
constexpr int kRing = 4; // B buffers (1 KB each, L1)

// One (panel, sub-block): 8 weight vectors → 16 B rows. The affine decode runs unchecked and the test bytes fold into
// one maximum (per vector 3 uops on port 0, 2 on port 5, 1–3 on either); a block that holds a zero / denormal / NaN
// code (~6 % of them on Gaussian weights) then redoes the vectors that hold one through the tables — only the buffer
// was written, so nothing else has to be undone.
__attribute__((noinline)) void decode_block_fix(const uint8_t* src, __m512i delta, uint16_t* B) {
  for (int v = 0; v < 8; ++v) {
    const __m512i w = _mm512_load_si512((const void*)(src + v * 64));
    const __m512i tst = _mm512_gf2p8affine_epi64_epi8(w, _mm512_set1_epi64((long long)kE8AffTst), kE8XorTst);
    if (!e8_any_odd(tst)) continue;
    __m512i wa, wb;
    e8_pairs_tables(w, delta, wa, wb);
    _mm512_store_si512((void*)(B + (2 * v) * 32), wa);
    _mm512_store_si512((void*)(B + (2 * v + 1) * 32), wb);
  }
}
inline __attribute__((always_inline)) void decode_block(const uint8_t* src, __m512i delta, uint16_t* B) {
  __m512i tmax = _mm512_setzero_si512();
#pragma GCC unroll 8
  for (int v = 0; v < 8; ++v) {
    __m512i wa, wb;
    tmax = _mm512_max_epu8(tmax, e8_pairs_fast(_mm512_load_si512((const void*)(src + v * 64)), delta, wa, wb));
    _mm512_store_si512((void*)(B + (2 * v) * 32), wa);
    _mm512_store_si512((void*)(B + (2 * v + 1) * 32), wb);
  }
  if (__builtin_expect(e8_any_odd(tmax), 0)) decode_block_fix(src, delta, B);
}

void kernel(const PackedMat& W, const uint16_t* h, int64_t Kp, int M, float* y, int64_t ldy, int p0, int p1, bool acc_out,
            int c0, int c1) {
  TileCfg cfg;
  for (int i = 0; i < 5; ++i) cfg.colsb[i] = 64, cfg.rows[i] = (uint8_t)M;  // C (M × 16 fp32), A (M × 32 bf16)
  for (int i = 5; i < 7; ++i) cfg.colsb[i] = 64, cfg.rows[i] = 16;           // B (16 K pairs × 16 rows)
  amx_config(&cfg);
  const int nch = W.nchunks();
  const size_t cb = wfmt_chunk_bytes(WFmt::E8S);
  const size_t pb = W.panel_bytes();
  const size_t astride = (size_t)Kp * 2;
  alignas(64) uint16_t B[kRing][16 * 32];
  alignas(64) float C[16][16];
  for (int p = p0; p < p1; p += kNP) {
    const int np = std::min(kNP, p1 - p);
    const uint8_t* pan[kNP];
    for (int i = 0; i < kNP; ++i) pan[i] = W.data + pb * (size_t)(p + (i < np ? i : 0));
    _tile_zero(0);
    _tile_zero(1);
    _tile_zero(2);
    _tile_zero(3);
    // The blocks of the group in (chunk, sub-block, panel) order, multiplied kLag blocks behind their decode: a tile
    // load takes nothing from the store buffer, so a B tile loaded right after its 16 stores waits until they have
    // retired and committed — behind the previous tile product.
    const int nb = (c1 - c0) * 4 * np;
    int di = 0, dct = 0;  // decode cursor: panel in the group, sub-block index from c0
    int mi = 0, mct = 0;  // multiply cursor
    for (int n = 0; n < nb + kLag; ++n) {
      if (n < nb) {
        const int c = c0 + (dct >> 2), t = dct & 3;
        const __m512i delta = e8s_delta(pan[di][cb * nch + c * 4 + t]);
        decode_block(pan[di] + (size_t)c * cb + (size_t)t * 512, delta, B[n & (kRing - 1)]);
        if (++di == np) di = 0, ++dct;
      }
      if (n < kLag) continue;
      const int c = c0 + (mct >> 2), t = mct & 3;
      const uint16_t* b = B[(n - kLag) & (kRing - 1)];
      if (mi == 0) _tile_loadd(4, h + c * 128 + t * 32, astride);
      switch (mi) {
        case 0: _tile_loadd(5, b, 64); _tile_dpbf16ps(0, 4, 5); break;
        case 1: _tile_loadd(6, b, 64); _tile_dpbf16ps(1, 4, 6); break;
        case 2: _tile_loadd(5, b, 64); _tile_dpbf16ps(2, 4, 5); break;
        default: _tile_loadd(6, b, 64); _tile_dpbf16ps(3, 4, 6); break;
      }
      if (++mi == np) mi = 0, ++mct;
    }
    for (int i = 0; i < np; ++i) {
      switch (i) {
        case 0: _tile_stored(0, C, 64); break;
        case 1: _tile_stored(1, C, 64); break;
        case 2: _tile_stored(2, C, 64); break;
        default: _tile_stored(3, C, 64); break;
      }
      const int64_t rows = std::min<int64_t>(16, W.N - (int64_t)(p + i) * 16);
      const __mmask16 mk = rows >= 16 ? 0xffff : (__mmask16)((1u << rows) - 1);
      for (int m = 0; m < M; ++m) {
        float* yp = y + (int64_t)m * ldy + (int64_t)(p + i) * 16;
        __m512 v = _mm512_load_ps(C[m]);
        if (acc_out) v = _mm512_add_ps(v, _mm512_maskz_loadu_ps(mk, yp));
        _mm512_mask_storeu_ps(yp, mk, v);
      }
    }
  }
}

}  // namespace

void gemv_e8_amx(const PackedMat& W, const uint16_t* h, int64_t Kp, int M, float* y, int64_t ldy, int p0, int p1,
                 bool accumulate, int c0, int c1) {
  XENO_CHECK(M >= 1 && M <= 16 && W.fmt == WFmt::E8S, "gemv_e8_amx: {} rows of {}", M, wfmt_name(W.fmt));
  kernel(W, h, Kp, M, y, ldy, p0, p1, accumulate, c0, c1);
}

}  // namespace xeno
