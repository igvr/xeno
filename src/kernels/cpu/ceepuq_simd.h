// CEEPUQ SIMD tile decoder (AVX-512 VBMI + GFNI), shared by the AVX-512 VNNI and AMX MAC paths
// (ceepuq_gemv.cpp, ceepuq_gemv_amx.cpp). Checked bit-exact against ceepuq::decode_tile by tests/test_ceepuq_gemv.
// No function-local statics and no calls in this header; tile-loop state is one pointer or a compile-time constant.
// Check the generated code of the tile loops after any change.
//
// One tile (256 weights) → 4 zmm, phase ph: byte m = the u8 code (int8 + 128) of (row m >> 2, col 4 (m & 3) + ph) —
// one VNNI B row (16 rows × 4 k) against the phase-permuted input x'[16 ct + 4 ph + i] = x[16 ct + 4 i + ph].
// The ring seam (the window bits before the first symbol): S = 0 a 256-symbol ring (the tile's own last bytes); S = 1
// / 2 the first / second tile of a ring pair blob (ceepuq.h), whose streams are contiguous; at K = 3 both 1-bit planes
// are one 64 B load.
// The decode needs each 64 B of a tile's stream shifted by 2 to 14 bits (the symbols' earlier bits). Two sources:
//  * loads at the windows' own byte offsets (the stream 1 byte before a line and 7 after it, the seam merged under a
//    load mask): the fewest uops, three loads per tile that cross a cache line. Reads 1 byte before the tile (never
//    touched: masked) and 7 past it (the record's kRecTail covers the last).
//  * one load per line at its own offset (tiles start at multiples of 32 B of a 64 B-aligned record: a whole line, or
//    one split) and double shifts against the same line rotated by one qword: one shuffle more per line, no load
//    that splits, nothing read outside the tile or its blob.
// Loads that split queue for the core's few split registers (more or fewer with where the caller's buffers lie), and
// the shuffle port is the decode's busiest. So: K = 3 tiles (the most shuffles: the 1-bit plane's) take the loads;
// K = 4 tiles (ten such loads) one load per line; K = 2 tiles either — W = true one load per line (the AMX paths,
// which load twenty times per tile), W = false the loads (the AVX-512 MAC path, whose ports the extra uop unbalances).
#pragma once
#include <immintrin.h>
#include <cstddef>
#include <cstdint>
#include <utility>
#include "kernels/cpu/ceepuq.h"

namespace xeno::ceepuq {

// Everything below must inline into the caller's loop (the unrolled block keeps the accumulators in registers; an
// outlined call passes them through memory).
#define CEEPUQ_INLINE inline __attribute__((always_inline))

// Decoder constants of a table set (one table scale for every K: ceepuq.h).
struct alignas(64) DecodeConsts {
  uint8_t tab[kMaxK + 1][128];  // u8 = int8 + 128; 64 entries at K = 2, 3, 128 at K = 4
  uint8_t rot1[64];             // lo = hi one lane down
  uint8_t idxr[64];             // K = 3: qword q = 1-bit-plane bytes 4q − 1 .. 4q + 6 (ring: byte −1 = byte 31)
  uint8_t idxe[64], idxo[64];   // the same over both planes of a pair blob (bytes 0..31 first tile, 32..63 second):
                                // first tile 4q − 1 + b (byte −1 = 63), second 32 + 4q − 1 + b (mod 64)
  uint8_t cb3[4][64];           // K = 3: multishift controls of phase j: byte 8q + l = 4l + j + 1
  float tscale = 0;             // integer units → N(0, 1) units, all K (s256: scale[3] = scale[2] / 4, ceepuq_gemv.h)
  bool s256 = false;            // K = 3 tiles also multiply their product bytes (ceepuq.h s256)
};
void make_decode_consts(const Tables& tb, DecodeConsts& c);

struct DecodeRegs {
  __m512i T2, T3, T4a, T4b, ROT1, IDXR, IDXE, IDXO, CB3[4];
  explicit DecodeRegs(const DecodeConsts& c) {
    T2 = _mm512_load_si512(c.tab[2]);
    T3 = _mm512_load_si512(c.tab[3]);
    T4a = _mm512_load_si512(c.tab[4]);
    T4b = _mm512_load_si512(c.tab[4] + 64);
    ROT1 = _mm512_load_si512(c.rot1);
    IDXR = _mm512_load_si512(c.idxr);
    IDXE = _mm512_load_si512(c.idxe);
    IDXO = _mm512_load_si512(c.idxo);
    for (int j = 0; j < 4; ++j) CB3[j] = _mm512_load_si512(c.cb3[j]);
  }
};

// Software prefetch of the tile stream of one kernel call. A call reads its strips' tiles once, front to back, and in
// a decode step they come from memory: the hardware prefetchers leave that stream latency-bound (they restart at
// every 4 KB and at every call's start). The block decodes below ask for the lines `dist` bytes ahead, each tile for
// the lines it covers (a line or two per tile, spread over the decode: a block's worth at once holds every fill
// buffer), as plain prefetches at fixed offsets from one pointer:
//   stream_pf_start: once per call, the lines of its first `dist` bytes (the steady state never asks for them).
//   Returns the limit for stream_pf_block: the call's last tile byte + 1, or the call's first with dist 0;
//   stream_pf_block: the pointer of the block at tp — tp + dist, or tp itself (its own lines: a prefetch that
//   costs nothing) where that would reach past the limit. No test of dist here: a loop-invariant one makes the
//   compiler emit the caller's whole block loop twice.
CEEPUQ_INLINE const uint8_t* stream_pf_start(const uint8_t* tp, const uint8_t* end, size_t dist) {
  if (!dist) return tp;
  const uint8_t* to = tp + dist < end ? tp + dist : end;
  // from tp + 128: the first lines are the decode's own loads
  for (const uint8_t* p = tp + 128; p < to; p += 64) _mm_prefetch((const char*)p, _MM_HINT_T0);
  return end;
}
CEEPUQ_INLINE const char* stream_pf_block(const uint8_t* tp, size_t bytes, const uint8_t* limit, size_t dist) {
  return (const char*)(tp + dist + bytes <= limit ? tp + dist : tp);
}
// the lines that start in bytes [off, off + n) of a block, from the block's prefetch pointer
template <int off, int n>
CEEPUQ_INLINE void stream_pf_lines(const char* pf) {
  constexpr int l0 = (off + 63) / 64, l1 = (off + n + 63) / 64;
  [&]<int... i>(std::integer_sequence<int, i...>) __attribute__((always_inline)) {
    (_mm_prefetch(pf + 64 * (l0 + i), _MM_HINT_T0), ...);
  }(std::make_integer_sequence<int, l1 - l0>{});
}

// Windows of one 64 B line of a tile's stream from the line itself. prev: its qword q = the stream's qword before the
// line's qword q (the line rotated by one qword, the seam qword first). CEEPUQ_WINDOW(line, prev, n): qword q = the
// 64 stream bits that start n bits before the line's qword q.
CEEPUQ_INLINE __m512i window_prev(__m512i line, __m512i seam) { return _mm512_alignr_epi64(line, seam, 7); }
#define CEEPUQ_WINDOW(line, prev, n) _mm512_shldi_epi64(line, prev, n)

// K = 3 product bytes p_j = A_j ⊗ B_j (GF(2^8)) of one tile: phase j, byte m = the hash of position 4m + j, i.e. the
// table index before the lookup (the lookup reads bits 0..5).
// A_j: the 2-bit plane's window as at K = 2; B_j: one vpmultishiftqb of the 1-bit plane, ring-rotated by vpermb
// (S = 0: the tile's 32 B, byte −1 = its byte 31; S = 1, 2: both tiles' planes, byte −1 = the partner's byte 31)
template <int S>
CEEPUQ_INLINE void products3_simd(const uint8_t* tp, const DecodeRegs& R, __m512i (&p)[4]) {
  const __m512i A3 = _mm512_loadu_si512(tp), P7 = _mm512_loadu_si512(tp + 7);
  __m512i Q1, Bp;
  if constexpr (S == 0) {
    Q1 = _mm512_mask_loadu_epi8(_mm512_set1_epi64(*(const long long*)(tp + 63)), ~1ull, tp - 1);
    Bp = _mm512_permutexvar_epi8(R.IDXR, _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)(tp + 64))));
  } else if constexpr (S == 1) {
    Q1 = _mm512_mask_loadu_epi8(_mm512_set1_epi64(*(const long long*)(tp + 127)), ~1ull, tp - 1);
    Bp = _mm512_permutexvar_epi8(R.IDXE, _mm512_loadu_si512(tp + 128));
  } else {
    Q1 = _mm512_loadu_si512(tp - 1);
    Bp = _mm512_permutexvar_epi8(R.IDXO, _mm512_loadu_si512(tp + 64));
  }
  const __m512i A[4] = {_mm512_shrdi_epi64(Q1, P7, 2), _mm512_shrdi_epi64(Q1, P7, 4), _mm512_shrdi_epi64(Q1, P7, 6), A3};
  for (int j = 0; j < 4; ++j) p[j] = _mm512_gf2p8mul_epi8(A[j], _mm512_multishift_epi64_epi8(R.CB3[j], Bp));
}

// K = 3 tile decode that also returns the product bytes (s256 tables, ceepuq.h: w = 4 (v − 128) + (p − 128), the GEMVs
// multiply p into a second accumulator: ceepuq_gemv.h). v is decode_tile_simd<3, S>'s output.
template <int S>
CEEPUQ_INLINE void decode_tile3_with_products(const uint8_t* tp, const DecodeRegs& R, __m512i (&v)[4], __m512i (&p)[4]) {
  products3_simd<S>(tp, R, p);
  for (int j = 0; j < 4; ++j) v[j] = _mm512_permutexvar_epi8(p[j], R.T3);
}

// tp: the tile's first byte (K = 3: its 2-bit plane; S = 1, 2 its 1-bit plane is at the blob's byte 128 + 32 (S − 1))
template <int K, int S, bool W>
CEEPUQ_INLINE void decode_tile_simd(const uint8_t* tp, const DecodeRegs& R, __m512i (&v)[4]) {
  static_assert(S == 0 || K >= 3, "K = 2 tiles are never ring-paired");
  if constexpr (K == 2) {
    // hi_j = the newer byte of the window of position 4m + j, lo_j = hi_j one lane down; phase 3: hi = the tile's
    // byte m, lo = byte m − 1 (ring seam: byte 0 ← tile byte 63)
    const __m512i A = _mm512_loadu_si512(tp);
    __m512i Q1, hi0, hi1, hi2;
    if constexpr (W) {
      const __m512i prev = window_prev(A, A);
      Q1 = CEEPUQ_WINDOW(A, prev, 8), hi0 = CEEPUQ_WINDOW(A, prev, 6), hi1 = CEEPUQ_WINDOW(A, prev, 4), hi2 = CEEPUQ_WINDOW(A, prev, 2);
    } else {
      const __m512i P7 = _mm512_loadu_si512(tp + 7);
      Q1 = _mm512_mask_loadu_epi8(_mm512_set1_epi64(*(const long long*)(tp + 63)), ~1ull, tp - 1);
      hi0 = _mm512_shrdi_epi64(Q1, P7, 2), hi1 = _mm512_shrdi_epi64(Q1, P7, 4), hi2 = _mm512_shrdi_epi64(Q1, P7, 6);
    }
    v[0] = _mm512_permutexvar_epi8(_mm512_gf2p8mul_epi8(_mm512_permutexvar_epi8(R.ROT1, hi0), hi0), R.T2);
    v[1] = _mm512_permutexvar_epi8(_mm512_gf2p8mul_epi8(_mm512_permutexvar_epi8(R.ROT1, hi1), hi1), R.T2);
    v[2] = _mm512_permutexvar_epi8(_mm512_gf2p8mul_epi8(_mm512_permutexvar_epi8(R.ROT1, hi2), hi2), R.T2);
    v[3] = _mm512_permutexvar_epi8(_mm512_gf2p8mul_epi8(Q1, A), R.T2);
  } else if constexpr (K == 3) {
    __m512i p[4];
    products3_simd<S>(tp, R, p);
    for (int j = 0; j < 4; ++j) v[j] = _mm512_permutexvar_epi8(p[j], R.T3);
  } else {  // K = 4: zmm z covers tile bytes [64z, 64z + 64); phase 2z + j = positions 128z + 2m + j (byte m's nibbles)
    // The ring's last line: the tile's own second line, or in a pair blob the partner's (the blob's last line / the
    // line before the tile).
    const __m512i A[2] = {_mm512_loadu_si512(tp), _mm512_loadu_si512(tp + 64)};
    const __m512i last = S == 0 ? A[1] : _mm512_loadu_si512(tp + (S == 1 ? 192 : -64));
    const __m512i prev[2] = {window_prev(A[0], last), window_prev(A[1], A[0])};
    for (int z = 0; z < 2; ++z) {
      const __m512i hi0 = CEEPUQ_WINDOW(A[z], prev[z], 4), lo0 = CEEPUQ_WINDOW(A[z], prev[z], 12);
      v[2 * z] = _mm512_permutex2var_epi8(R.T4a, _mm512_gf2p8mul_epi8(lo0, hi0), R.T4b);
      v[2 * z + 1] = _mm512_permutex2var_epi8(R.T4a, _mm512_gf2p8mul_epi8(CEEPUQ_WINDOW(A[z], prev[z], 8), A[z]), R.T4b);
    }
  }
}

// The 8 tiles of one (row strip, 128-column block): one region rate K2, so the tile K alternates by parity — KA for
// tiles c8 = 0, 2, 4, 6 and KB for 1, 3, 5, 7 (tile_K(K2, rt, 8 cb) and tile_K(K2, rt, 8 cb + 1)). Fully unrolled with
// compile-time offsets: no per-tile scalar work competes with the decode for p0 / p5. sink(c8, v) consumes each tile.
// L: the record layout (ceepuq.h) — 0: strips (the block's tiles back to back, 4 (KA + KB) · 32 bytes); 1 / 2: the
// even / odd strip alone of a ring pair in a paired record (a strip range cutting a pair; both strips:
// decode_pair_block), tp = the pair's block (8 blobs of (KA + KB) · 32 bytes, tile c8 of this strip in blob c8); the
// K = 3, 4 blocks of integer rate (KA = KB) are ring pairs. Returns the pointer past the block (the pair's block for
// L = 1, 2).
// PS (s256 tables): sink(c8, v, p) with p = the K = 3 tile's product bytes (4 zmm), nullptr for the other K.
// W: where the K = 2 tiles' windows come from (the head of this file). pf: stream_pf_block of this block.
template <int KA, int KB, int L, bool PS = false, bool W = false, class F>
CEEPUQ_INLINE const uint8_t* decode_block(const uint8_t* tp, const char* pf, const DecodeRegs& R, F&& sink) {
  constexpr bool ring = L != 0 && KA == KB && KA >= 3;
  [&]<int... c8>(std::integer_sequence<int, c8...>) __attribute__((always_inline)) {
    (
        [&]() __attribute__((always_inline)) {
          constexpr int K = (c8 & 1) ? KB : KA;
          // L = 2: the even strip's tile of the blob comes first (K = the other parity's); ring-paired K = 3: the
          // 2-bit planes come first
          constexpr int off = L == 0 ? 32 * ((c8 >> 1) * (KA + KB) + ((c8 & 1) ? KA : 0))
                                     : 32 * (c8 * (KA + KB) + (L == 2 ? (ring && K == 3 ? 2 : (c8 & 1) ? KA : KB) : 0));
          // the stream this tile's decode passes: the tile, or its whole blob of a pair's block
          if constexpr (L == 0) stream_pf_lines<off, 32 * K>(pf);
          else stream_pf_lines<32 * c8 * (KA + KB), 32 * (KA + KB)>(pf);
          if constexpr (PS && K == 3) {
            __m512i v[4], p[4];
            decode_tile3_with_products<ring ? L : 0>(tp + off, R, v, p);
            sink(c8, v, (const __m512i*)p);
          } else {
            __m512i v[4];
            decode_tile_simd<K, ring ? L : 0, W>(tp + off, R, v);
            if constexpr (PS) sink(c8, v, (const __m512i*)nullptr);
            else sink(c8, v);
          }
        }(),
        ...);
  }(std::make_integer_sequence<int, 8>{});
  return tp + (L == 0 ? 128 : 256) * (KA + KB);
}
// Both strips of a ring pair's block (paired record, tp = the pair's block) tile by tile — even c8, odd c8, … — so the
// pair's stream is consumed at the rate of one strip (1.5 lines per tile at K = 3; decoding the strips block by block
// pulls the whole block's lines into L1 during the even strip's half).
// KA, KB: the even strip's rates (the odd strip's are swapped). sink(s, c8, v): s = 0 even, 1 odd strip; PS: sink(s,
// c8, v, p) as decode_block.
template <int KA, int KB, bool PS = false, bool W = false, class F>
CEEPUQ_INLINE const uint8_t* decode_pair_block(const uint8_t* tp, const char* pf, const DecodeRegs& R, F&& sink) {
  constexpr bool ring = KA == KB && KA >= 3;
  [&]<int... c8>(std::integer_sequence<int, c8...>) __attribute__((always_inline)) {
    (
        [&]() __attribute__((always_inline)) {
          constexpr int Ke = (c8 & 1) ? KB : KA, Ko = (c8 & 1) ? KA : KB;
          constexpr int blob = 32 * c8 * (KA + KB), odd = ring && Ke == 3 ? 64 : 32 * Ke;  // the odd tile in its blob
          stream_pf_lines<blob, 32 * (KA + KB)>(pf);
          __m512i v[4];
          // both decodes before both sinks: the two tiles' 1-bit planes are one load (gcc merges them), and the SPR
          // model reaches the p5 floor (sink between them: +1 cycle per block pair from p5 interference)
          __m512i w[4];
          if constexpr (PS) {
            __m512i pv[4], pw[4];
            if constexpr (Ke == 3) decode_tile3_with_products<ring ? 1 : 0>(tp + blob, R, v, pv);
            else decode_tile_simd<Ke, ring ? 1 : 0, W>(tp + blob, R, v);
            if constexpr (Ko == 3) decode_tile3_with_products<ring ? 2 : 0>(tp + blob + odd, R, w, pw);
            else decode_tile_simd<Ko, ring ? 2 : 0, W>(tp + blob + odd, R, w);
            sink(0, c8, v, Ke == 3 ? (const __m512i*)pv : nullptr);
            sink(1, c8, w, Ko == 3 ? (const __m512i*)pw : nullptr);
          } else {
            decode_tile_simd<Ke, ring ? 1 : 0, W>(tp + blob, R, v);
            decode_tile_simd<Ko, ring ? 2 : 0, W>(tp + blob + odd, R, w);
            sink(0, c8, v);
            sink(1, c8, w);
          }
        }(),
        ...);
  }(std::make_integer_sequence<int, 8>{});
  return tp + 256 * (KA + KB);
}
template <bool PS = false, bool W = false, class F>
CEEPUQ_INLINE const uint8_t* decode_pair_block(const uint8_t* tp, const char* pf, int KA, int KB, const DecodeRegs& R, F&& sink) {
  switch (KA * 8 + KB) {
    case 2 * 8 + 2: return decode_pair_block<2, 2, PS, W>(tp, pf, R, sink);
    case 2 * 8 + 3: return decode_pair_block<2, 3, PS, W>(tp, pf, R, sink);
    case 3 * 8 + 2: return decode_pair_block<3, 2, PS, W>(tp, pf, R, sink);
    case 3 * 8 + 3: return decode_pair_block<3, 3, PS, W>(tp, pf, R, sink);
    case 3 * 8 + 4: return decode_pair_block<3, 4, PS, W>(tp, pf, R, sink);
    case 4 * 8 + 3: return decode_pair_block<4, 3, PS, W>(tp, pf, R, sink);
    default: return decode_pair_block<4, 4, PS, W>(tp, pf, R, sink);
  }
}

// Runtime-rate dispatch of one block (layout L as above).
template <int L, bool PS = false, bool W = false, class F>
CEEPUQ_INLINE const uint8_t* decode_block(const uint8_t* tp, const char* pf, int KA, int KB, const DecodeRegs& R, F&& sink) {
  switch (KA * 8 + KB) {
    case 2 * 8 + 2: return decode_block<2, 2, L, PS, W>(tp, pf, R, sink);
    case 2 * 8 + 3: return decode_block<2, 3, L, PS, W>(tp, pf, R, sink);
    case 3 * 8 + 2: return decode_block<3, 2, L, PS, W>(tp, pf, R, sink);
    case 3 * 8 + 3: return decode_block<3, 3, L, PS, W>(tp, pf, R, sink);
    case 3 * 8 + 4: return decode_block<3, 4, L, PS, W>(tp, pf, R, sink);
    case 4 * 8 + 3: return decode_block<4, 3, L, PS, W>(tp, pf, R, sink);
    default: return decode_block<4, 4, L, PS, W>(tp, pf, R, sink);
  }
}

}  // namespace xeno::ceepuq
