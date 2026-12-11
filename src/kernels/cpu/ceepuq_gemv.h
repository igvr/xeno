// CEEPUQ (kernels/cpu/ceepuq.h) matrix × activations straight from a matrix record, in the rotated basis:
//   Y[m][row] (+)= Σ_k W'[row][k] · x'[m][k]   for the record's row tiles [rt0, rt1) (16 rows each), m < M.
// Per 16-row strip and 128-column block (one col-block scale, one table scale for every K): the 8 tiles decode to 32
// u8 VNNI rows (ceepuq_simd.h); the int32 block sums C[m][row] come from
//   AMX:     two 1 KB B tiles (tileloadd) × the activations' A tile, TDPBSUD (signed x × u8 code)   [serving path]
//   AVX-512: VPDPBUSD per phase (hosts without AMX: dev host, tests)
// and the identical epilogue  acc = fma(float(C − 128·bsum[m][cb]), (tscale·cs[cb])·s[m][cb], acc) over the blocks,
// Y = acc·rs[row] (accumulate: fma(acc, rs[row], Y)), so both paths are bit-identical (tests/test_ceepuq_gemv; the AMX
// path under Intel SDE on non-AMX hosts). The per-(row, block) factors g = (tscale·cs)·s and 128·bsum are gathered
// once per call into a dense kernel-local table: the strip loop then reads 4 lines of metadata per 16 rows instead of
// one line per block (the block-major layout below is writer-friendly, not reader-friendly), and rs multiplies once
// per strip.
// Activations: int8 with one scale per token and 128-column block (quantize_block / quantize_x: phase permutation
// within every 16 columns, per-block absmax, Σ q per block). The block scale is what makes the activation side
// embarrassingly parallel: a token's blocks are quantized independently (no absmax reduction over the row, so the
// hidden-side rotate + quantize splits over (token, block) units and the down input of an expert is quantized by the
// worker that just produced the block, in L1), and the quantization step of each block is at most the per-token one.
// Scales and block sums are block-major: entry (m, cb) at cb·lds + m, lds ≥ M. The producer of a block writes the
// block's M entries contiguously, so with lds = 16 and 64 B-aligned arrays every work unit owns whole cache lines (a
// row-major [m][cb] layout puts 16 blocks' scales — 16 workers' writes — on one line: false sharing).
#pragma once
#include <cstdint>
#include "kernels/cpu/ceepuq_simd.h"

namespace xeno::ceepuq {

// Phase permutation of one 64-element group after vpackssdw / vpackssdw / vpacksswb of four 16-float zmm (16-column
// groups j = 0..3): the packs leave x[16 j + 4 L + k] at byte 16 L + 4 j + k (128-bit lane L, k within the lane); the
// kernel's VNNI order wants it at 16 j + 4 k + L (x'[16 ct + 4 ph + i] = x[16 ct + 4 i + ph]: ph = k, i = L).
struct alignas(64) QuantPerm {
  uint8_t idx[64];
  constexpr QuantPerm() : idx() {
    for (int j = 0; j < 4; ++j)
      for (int k = 0; k < 4; ++k)
        for (int L = 0; L < 4; ++L) idx[16 * j + 4 * k + L] = (uint8_t)(16 * L + 4 * j + k);
  }
};
inline constexpr QuantPerm kQuantPerm{};

// Block sums of the activations, one word per (token, 128-column block): Σ q over the block's even 16-column groups
// in the high half, over the odd ones in the low half (each within ±64·127; a group's sum does not depend on the
// phase permutation inside it). The epilogue's Σx is their total; the halves are the K = 3 tiles' sums at the half
// rates (nb3 below).
inline int32_t bsum_pack(int32_t even, int32_t odd) { return (int32_t)((uint32_t)even << 16 | ((uint32_t)odd & 0xffff)); }
inline int32_t bsum_even(int32_t b) { return b >> 16; }
inline int32_t bsum_odd(int32_t b) { return (int16_t)b; }
inline int32_t bsum_all(int32_t b) { return bsum_even(b) + bsum_odd(b); }

// One 128-column block: x [128] float → q [128] int8 (phase-permuted), *s (q · s ≈ x: amax / 127), *bsum = its block
// sums (bsum_pack).
// q = round-to-nearest-even(x · (127 / amax)), |q| ≤ 127 (an all-zero block: q = 0, s = 0).
CEEPUQ_INLINE void quantize_block(const float* x, int8_t* q, float* s, int32_t* bsum) {
  const __m512 absmask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7fffffff));
  __m512 v[8], am = _mm512_setzero_ps();
  for (int i = 0; i < 8; ++i) {
    v[i] = _mm512_loadu_ps(x + 16 * i);
    am = _mm512_max_ps(am, _mm512_and_ps(v[i], absmask));
  }
  const float amax = _mm512_reduce_max_ps(am);
  const __m512 vi = _mm512_set1_ps(amax > 0 ? 127.f / amax : 0.f);
  const __m512i perm = _mm512_load_si512(kQuantPerm.idx);
  __m512i sum[2] = {_mm512_setzero_si512(), _mm512_setzero_si512()};  // the even / odd 16-column groups
  for (int h = 0; h < 2; ++h) {
    __m512i qi[4];
    for (int j = 0; j < 4; ++j) {
      qi[j] = _mm512_cvtps_epi32(_mm512_mul_ps(v[4 * h + j], vi));
      sum[j & 1] = _mm512_add_epi32(sum[j & 1], qi[j]);
    }
    const __m512i w01 = _mm512_packs_epi32(qi[0], qi[1]), w23 = _mm512_packs_epi32(qi[2], qi[3]);
    _mm512_storeu_si512(q + 64 * h, _mm512_permutexvar_epi8(perm, _mm512_packs_epi16(w01, w23)));
  }
  *s = amax / 127.f;
  *bsum = bsum_pack(_mm512_reduce_add_epi32(sum[0]), _mm512_reduce_add_epi32(sum[1]));
}

// tscale · cs[j] of n ≤ 16 col blocks (the fp16 col-block scales of a record), lanes n.. zero.
CEEPUQ_INLINE __m512 col_scales16(const uint16_t* cs, int n, float tscale) {
  return _mm512_mul_ps(_mm512_set1_ps(tscale), _mm512_cvtph_ps(_mm256_maskz_loadu_epi16((__mmask16)((1u << n) - 1), cs)));
}

// x [M][Kd] float → q [M][Kd] int8 (phase-permuted), s / bsum block-major (cb·lds + m), quantize_block per block.
void quantize_x(const float* x, int M, int Kd, int8_t* q, float* s, int32_t* bsum, int lds);

// s256 tables (ceepuq.h; DecodeConsts::s256): a K = 3 tile's weight is 4 (code − 128) + (p − 128) in units tscale =
// scale[3], p = its product bytes (decode_tile3_with_products); the K = 2, 4 tiles' 4 (code − 128). Per block
//   D = 4 (C − 128·Σx) + (Cp − nb3),   Cp = Σ over the K = 3 tiles of x · p (AMX: a second B tile set and C tile;
//   AVX-512: a second VPDPBUSD chain), nb3 = 128·Σx over the K = 3 tiles' columns: the whole block at an integer rate,
// the even / odd column tiles at the half rates (tile_K alternates by parity), 0 without K = 3 tiles.
// The 4× and tscale / 4 are exact, so K = 2, 4 blocks give the bits of a table set without s256.
// nb128 / nbe / nbo = 128 × the block sums' total / even half / odd half.
inline int32_t nb3(int KA, int KB, int32_t nb128, int32_t nbe, int32_t nbo) {
  return KA == 3 ? (KB == 3 ? nb128 : nbe) : KB == 3 ? nbo : 0;
}

// rec: one matrix record (N × Kd; a node slice with a row phase reads the same, ceepuq.h slice_record); q (row stride
// Kd) / s / bsum (block-major, stride lds) from quantize_x; Y row stride ldy. Per call (Kd / 128)·M ≤ kGemmMetaMax
// (the dense per-call metadata table): callers with more rows split them (models/moe_cpu.cpp).
// tiles: the strips' tile bytes from a copy instead of the record — the first tile byte of strip rt0 (of its
// ring pair in a paired record), followed by the bytes of strips [rt0, rt1) (pairs whole) as the record stores them
// and readable for kRecTail bytes past them (the decoder's funnel-shift reach; on the AVX-512 emulation also 1 B
// before them: SIMDe reads a masked load's masked-off lanes). The header, kmap and scales are read from rec. No
// engine caller passes a copy (tests/test_ceepuq_gemv.cpp does); nullptr = the record's own tiles.
constexpr int kGemmMetaMax = 8192;
// Bytes of its tile stream a kernel call of at most 16 rows prefetches ahead of the block it decodes
// (ceepuq_simd.h stream_pf_*); calls with more rows prefetch nothing.
constexpr size_t kStreamPrefetch = 4096;
void gemm_avx512(const uint8_t* rec, const DecodeConsts& C, const int8_t* q, const float* s, const int32_t* bsum, int lds,
                 int M, float* Y, int64_t ldy, int rt0, int rt1, bool accumulate, const uint8_t* tiles = nullptr);
void gemm_amx(const uint8_t* rec, const DecodeConsts& C, const int8_t* q, const float* s, const int32_t* bsum, int lds,
              int M, float* Y, int64_t ldy, int rt0, int rt1, bool accumulate,
              const uint8_t* tiles = nullptr);  // needs amx_int8_available()

// Large-M (prefill) form of gemm_amx, same arguments and bit-identical results: every (strip, 128-column block) is
// decoded ONCE for all M tokens and its B tiles multiply the token groups of 16 one after the other (gemm_amx decodes
// the record once per 16 tokens). Definition and layout: ceepuq_gemv_amx.cpp "large M".
void gemm_amx_lm(const uint8_t* rec, const DecodeConsts& C, const int8_t* q, const float* s, const int32_t* bsum, int lds,
                 int M, float* Y, int64_t ldy, int rt0, int rt1, bool accumulate, const uint8_t* tiles = nullptr,
                 int q_rows = 0);  // q_rows: rows of q that may be read (>= M; the kernel reads whole groups of 16)

// Decode-only rate (tests / target bring-up): decode every tile of the strips into the AMX B layout, no MAC. sink: the
// last block of each strip, 2 KB per strip of a ring pair (strip rt at sink + 2048·(rt & 1) in paired records).
void decode_only(const uint8_t* rec, const DecodeConsts& C, int rt0, int rt1, uint8_t* sink /* 4 KB */);

}  // namespace xeno::ceepuq
