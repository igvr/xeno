// F4I: MXFP4 with the e8m0 block scales carried in-band by the signs of the ±0 codes.
//
// Chunk data is the F4 chunk minus its 64 B scale line (16 x 64 B, codes identical except the sign bit of zero codes).
// Each panel stores a base exponent; a block's scale is 2^(base + o - 127) with a 2-bit offset o. The 16 offsets of a
// row's chunk (4 blocks) form one byte per row, o0 | o1 << 2 | o2 << 4 | o3 << 6, and the 4 rows of a 4-row lane
// share a 32-bit syndrome read off the chunk's codes:
//   1. fold: XOR of the chunk's 16 vectors, vector j of each block taken as the hi-nibble lookup index the kernel
//      builds anyway (ror32 or, for the vectors in kF4iMs, a vpmultishiftqb ror64 by kF4iRot[j]; j = 0 unrotated);
//   2. one 128-bit carry-less multiply per lane (qword 0 x K0 ^ qword 1 x K1), syndrome byte of row r = byte 5 + r.
// The encoder solves the GF(2) system over the zero-code signs per lane; an unsolvable lane (~0.9 %) escapes: its 4
// syndrome bytes are stored in the panel's record.
//
// Matrix layout: the panels (nch x 1024 B each, 64 B aligned like every format), then the metadata:
//   panel table   8 B per panel: u32 record offset (from the start of the metadata), u8 base, u8 flags (kF4iWide),
//                 u16 entries
//   records       ordinary panel: `entries` x u16 (chunk | lane mask << 12, chunk order), then 4 bytes per escaped
//                 lane (lane order within a chunk); wide panel (block scales span > 4 exponents, ~0.15 % of DSV4.1
//                 panels): its e8m0 scale lines, nch x 64 B ([chunk][block][row], as F4), base 127.
// The size depends on the data: packed_bytes(F4I, N, K) is the minimum (no escapes), the manifest has the real size.
// Blocks holding only ±0 codes don't count toward a panel's span.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>
#ifdef __AVX512F__
#include <immintrin.h>
#endif

namespace xeno {

// clmul keys: qword 2L = K0 and 2L + 1 = K1 of 128-bit lane L
alignas(64) inline constexpr uint64_t kF4iKey[8] = {0x9e3779b97f4a7c15ull, 0xd1b54a32d192ed03ull, 0xf1357aea2e62a9c5ull,
                                                    0xa0761d6478bd642full, 0xe7037ed1a0b428dbull, 0x8ebc6af09c88c6e3ull,
                                                    0x589965cc75374cc3ull, 0x1d8e4e27c47d124full};
inline constexpr int kF4iRot[4] = {4, 3, 2, 4};       // hi-index rotation of vector j of a block (4 - d_j)
inline constexpr int kF4iWinByte = 5;                 // syndrome byte of row r of a lane: 5 + r of the 128-bit product
// vectors (bit 4 b + j) whose hi index is a vpmultishiftqb (SPR p5) instead of a vprord (p0): balances p0 / p5
inline constexpr unsigned kF4iMs = 0x0f0f;
inline constexpr bool f4i_ms(int b, int j) { return (kF4iMs >> (b * 4 + j)) & 1; }
inline constexpr uint8_t kF4iWide = 1;
inline constexpr size_t kF4iPanelEntry = 8;

// Metadata cursor of one panel, positioned at chunk c0; escapes are consumed in chunk order.
struct F4iPanel {
  const uint8_t* rec = nullptr;   // the panel's record
  const uint8_t* side = nullptr;  // next escaped lane's bytes
  int base = 127, n = 0, k = 0;   // entries, next entry
  int next_c = 1 << 30;           // chunk of the next entry
  bool wide = false;
  unsigned mask = 0;              // lane mask of the next entry
  void init(const uint8_t* meta, int p, int c0) {
    const uint8_t* e = meta + kF4iPanelEntry * (size_t)p;
    uint32_t off;
    uint16_t cnt;
    memcpy(&off, e, 4), memcpy(&cnt, e + 6, 2);
    rec = meta + off, base = e[4], wide = e[5] & kF4iWide, n = wide ? 0 : cnt, k = 0;
    side = rec + 2 * (size_t)n;
    load();
    while (next_c < c0) skip();
  }
  void load() {
    if (k >= n) { next_c = 1 << 30; return; }
    uint16_t v;
    memcpy(&v, rec + 2 * (size_t)k, 2);
    next_c = v & 0xfff, mask = v >> 12;
  }
  void skip() { side += 4 * __builtin_popcount(mask), ++k, load(); }
  const uint8_t* scales(int c) const { return rec + 64 * (size_t)c; }  // wide panel: chunk c's e8m0 lines
};

#ifdef __AVX512F__
// Syndrome of a 1024 B chunk as the kernels see it (escapes not applied): byte 0 of dword r = row r's offsets.
inline __m512i f4i_syndrome16(const uint8_t* chunk) {
  auto msc = [](int s) {
    uint64_t ctl = 0;
    for (int i = 0; i < 8; ++i) ctl |= (uint64_t)(8 * i + s) << (8 * i);
    return _mm512_set1_epi64((long long)ctl);
  };
  __m512i X = _mm512_setzero_si512();
  for (int b = 0; b < 4; ++b)
    for (int j = 0; j < 4; ++j) {
      const __m512i w = _mm512_loadu_si512((const void*)(chunk + (b * 4 + j) * 64));
      X = _mm512_xor_si512(X, j == 0 ? w : f4i_ms(b, j) ? _mm512_multishift_epi64_epi8(msc(kF4iRot[j]), w)
                                         : _mm512_or_si512(_mm512_srli_epi32(w, kF4iRot[j]), _mm512_slli_epi32(w, 32 - kF4iRot[j])));
    }
  const __m512i key = _mm512_load_si512((const void*)kF4iKey);
  const __m512i P = _mm512_xor_si512(_mm512_clmulepi64_epi128(X, key, 0x00), _mm512_clmulepi64_epi128(X, key, 0x11));
  const __m512i win = _mm512_set_epi8(-1, -1, -1, 8, -1, -1, -1, 7, -1, -1, -1, 6, -1, -1, -1, 5,
                                      -1, -1, -1, 8, -1, -1, -1, 7, -1, -1, -1, 6, -1, -1, -1, 5,
                                      -1, -1, -1, 8, -1, -1, -1, 7, -1, -1, -1, 6, -1, -1, -1, 5,
                                      -1, -1, -1, 8, -1, -1, -1, 7, -1, -1, -1, 6, -1, -1, -1, 5);
  return _mm512_shuffle_epi8(P, win);
}
// Chunk c's escaped lanes (if c is the cursor's next entry) take their bytes from the record: byte 0 of dwords
// 4L..4L+3 for lane L. Call for every chunk in increasing order.
inline __m512i f4i_apply_escapes(__m512i S, F4iPanel& pc, int c) {
  if (__builtin_expect(c == pc.next_c, 0)) {
    const uint64_t k = _pdep_u64(_pdep_u64(pc.mask, 0x1111) * 15, 0x1111111111111111ull);
    S = _mm512_mask_expandloadu_epi8(S, (__mmask64)k, pc.side);
    pc.skip();
  }
  return S;
}
// F4I scale tables of one activation row from its block scales: entry i of block b = 2^o(i) · s/2 (gemv.h Act). One
// expression for act_prepare, act_copy_row and the F4I GEMV's own tables: the same bits wherever a table is made.
static inline void f4t_fill(float* ft, const float* s, int64_t b0, int64_t b1) {
  const __m512 patA = _mm512_set_ps(8, 4, 2, 1, 8, 4, 2, 1, 8, 4, 2, 1, 8, 4, 2, 1);
  const __m512 patB = _mm512_set_ps(8, 8, 8, 8, 4, 4, 4, 4, 2, 2, 2, 2, 1, 1, 1, 1);
  for (int64_t b = b0; b < b1; ++b) _mm512_storeu_ps(ft + b * 16, _mm512_mul_ps(b & 1 ? patB : patA, _mm512_set1_ps(0.5f * s[b])));
}
#endif

// Scalar decoder model: syndrome bytes of the 16 rows of one 1024 B chunk (escapes not applied).
void f4i_syndrome_ref(const uint8_t* chunk, uint8_t S[16]);

struct F4iStats {
  int64_t lanes = 0, escaped = 0;  // lanes encoded, lanes escaped
  int64_t panels = 0, wide = 0;    // panels, panels stored with plain scales
};
// MXFP4 source (as pack_f4): codes 2 per byte along K, e8m0 scales [N][K/32] → the F4I bytes of the matrix.
std::vector<uint8_t> pack_f4i(const uint8_t* codes, const uint8_t* scales, int64_t N, int64_t K, F4iStats* st = nullptr);
struct PackedMat;
// Back to the MXFP4 source form (zero codes come back as +0 / -0 as stored): codes [N][K/2], scales [N][K/32].
void f4i_to_mxfp4(const PackedMat& m, uint8_t* codes, uint8_t* scales);
void f4_to_mxfp4(const PackedMat& m, uint8_t* codes, uint8_t* scales);
// The F4 packing of the same matrix (e.g. for the GPU, which reads F4).
std::vector<uint8_t> f4i_to_f4(const PackedMat& m);

}  // namespace xeno
