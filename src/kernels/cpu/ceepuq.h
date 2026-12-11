// CEEPUQ: hash-LUT bitshift trellis code for expert weights, format v4 (v3 records decode as v4 without paired rings).
//
// A tile is 256 weights coded as a ring of 256 K-bit symbols (K = 2..4); position t has the weight table_K[v_t] (int8)
// × scales, with v_t a function of the bits that end at symbol t (ring: the stream wraps, no stored start state):
//   K = 2, 4: one bit stream, symbol t at bits [tK, tK + K). w = the little-endian 16-bit window of the stream
//             ending at bit (t + 1)K (symbol t in its top K bits), v = (lo ⊗ hi) & (TB − 1), lo = w & 255,
//             hi = w >> 8.
//   K = 3:    two planes: a 64 B plane of the symbols' 2-bit parts a_t (bits [2t, 2t + 2)), then a 32 B plane of their
//             1-bit parts b_t (bit t). A = the 8-bit window of the first plane ending at bit 2t + 2, B = the 8-bit
//             window of the second ending at bit t + 1, v = (A ⊗ B) & 63.
// ⊗ = GF(2^8) product with the AES polynomial (vgf2p8mulb), TB = table_size(K) = 64 / 64 / 128. On SPR, per 64
// weights: one vpshrdq of two plain loads per field, a vpermb (lo = hi one lane down), vgf2p8mulb and the table's
// vpermb / vpermi2b.
//
// Encoder view (the GPU Viterbi, viterbi_ref): a 16-bit state label s per position with
//   symbol(s) = s & (2^K − 1), survivor(s) = the low 16 − K bits (what every successor keeps), pred(s) = the survivor
//   of the predecessor (pred_state); per K:
//   K = 2, 4: s = the format's shift register ((s << K) | symbol) & 0xFFFF, newest symbol low; w = s with its K-bit
//             groups reversed; pred(s) = s >> K.
//   K = 3:    s = (A' & 3) | (B' & 1) << 2 | ((A' >> 2) & 15) << 3 | ((B' >> 1) & 63) << 7 | (A' >> 6) << 13
//                 | (B' >> 7) << 15
//             with A', B' = the plane windows newest-low (A = A' with its 2-bit groups reversed, B = bit-reversed B');
//             the low 13 bits are the survivor (A' & 63, B' & 127), the top 3 the dropped oldest bits, and pred(s)
//             is a fixed bit permutation of s (pred_state). Every predecessor group of 8 states is 8 consecutive
//             labels, so the GPU kernel's thread ownership is the same as at K = 2, 4.
// The per-label codebook cb[s] = table[value_index(s, K)] is all the encoder needs.
//
// s256 (Tables::s256, K = 3 only): the value of a position is not a table entry but
//   v = 4·table[p & 63] + p − 128   (p = product_byte, the 8-bit A ⊗ B before the table mask; |v| ≤ 636)
// in units of scale[3] = (the K = 2, 4 table scale) / 4: four copies of the trained 64-entry table, offset by p's top
// two bits in steps of 64 units, i.e. a 256-entry codebook (+0.0860 instead of +0.1074 bit over the Gaussian RD bound
// at K = 3) from the decoder's 64-entry vpermb plus the product byte it already holds, the two summed by the GEMV
// (AMX: a second B tile and C accumulator; ceepuq_gemv.h). Record bytes do not depend on s256: it is a property of
// the tables file (a pack is decoded with the tables it was encoded with).
//
// This file: the code definition shared by the encoder (CUDA, kernels/cuda/trellis_enc.cu), the converter and the
// reference decoder, plus a scalar Viterbi with exactly the encoder's arithmetic (tests).
#pragma once
#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace xeno::ceepuq {

constexpr int kL = 16;      // state label bits
constexpr int kT = 256;     // weights per tile
constexpr int kMinK = 2, kMaxK = 4;
constexpr int kVersion = 4;  // v4 = v3 + paired rings (MatHeader::flags); v3 files decode unchanged

uint8_t gf256_mul(uint8_t a, uint8_t b);         // AES polynomial
inline int table_size(int K) { return K == 4 ? 128 : 64; }
// Product byte (lo ⊗ hi, before the table mask) and table index of state label s (encoder view, above).
uint32_t product_byte(uint32_t s, int K);
inline uint32_t value_index(uint32_t s, int K) { return product_byte(s, K) & (uint32_t)(table_size(K) - 1); }
// Code value of product byte p (table units; s256: K = 3 units of scale[3], above).
inline int code_value(const int8_t* table, int K, bool s256, uint32_t p) {
  return s256 && K == 3 ? 4 * table[p & 63] + (int)p - 128 : table[p & (uint32_t)(table_size(K) - 1)];
}
// Survivor index (low 16 − K bits of the label) of the predecessor of label s.
inline uint32_t pred_state(uint32_t s, int K) {
  if (K != 3) return s >> K;
  return ((s >> 3) & 3) | ((s >> 7) & 1) << 2 | ((s >> 5) & 3) << 3 | ((s >> 13) & 3) << 5 | ((s >> 8) & 31) << 7 |
         ((s >> 15) & 1) << 12;
}
// Per-label codebook: cb[s] = code_value(table, K, s256, product_byte(s, K)), 65536 entries.
std::vector<int16_t> state_codebook(const int8_t* table, int K, bool s256 = false);

// Sequence order of a tile (rows r, cols c of its 16×16 block): K = 2, 3 row-major t = 16r + c; K = 4
// t ↦ (r, c) = ((t >> 3) & 15, 4 ((t >> 1) & 3) + 2 (t >> 7) + (t & 1)). The SIMD decoder's phase ph (0..3) zmm then
// holds, at every K, byte m = (row m >> 2, col 4 (m & 3) + ph): one AMX VNNI B row of 16 rows × 4 k against the
// per-token permuted input x'[16 ct + 4 ph + i] = x[16 ct + 4 i + ph] (K = 2, 3: positions 4m + ph; K = 4: positions
// 128 (ph >> 1) + 2m + (ph & 1)).
inline int seq_pos(int K, int r, int c) {
  return K == 4 ? ((c >> 1) & 1) << 7 | r << 3 | (c >> 2) << 1 | (c & 1) : 16 * r + c;
}
inline void seq_rc(int K, int t, int& r, int& c) {
  if (K == 4) r = (t >> 3) & 15, c = 4 * ((t >> 1) & 3) + 2 * (t >> 7) + (t & 1);
  else r = t >> 4, c = t & 15;
}

// Tile K of a region rate K2 (half bits): half rates alternate floor / ceil on the (row tile + col tile) checkerboard,
// so every 16-column group (one LDLQ step) holds both rates; no metadata beyond the region's K2.
inline int tile_K(int K2, int rt, int ct) { return (K2 + ((rt + ct) & K2 & 1)) >> 1; }

// Rings (v4). A record with kMatPaired codes the two row tiles (2i, 2i + 1) of a column tile as ONE ring of 512 symbols
// in its K = 3 and K = 4 regions (integer rates K2 = 6, 8): the bit stream runs through tile 2i then tile 2i + 1 and
// wraps, so each tile's window bits before its first symbol are its partner's last bits instead of its own. Both tiles
// belong to one LDLQ step (same 16 input columns), so the encoder codes them jointly (Gaussian ring code: −0.0019 bit
// at K = 3, −0.0011 at K = 4). Not paired: half rates (K alternates by tile) and K = 2, whose decoder derives the
// older window byte by a lane rotation of the newer (vpermb ROT1) that wraps inside the tile — a partner seam there
// would cost 3 p0 shifts per tile for −0.0023 bit.
// Layout: a paired record stores each strip pair (2i, 2i + 1) interleaved by column tile — pair blob ct = tile
// (2i, ct) then tile (2i + 1, ct), 32·K2 bytes — and in a ring-paired K = 3 blob the planes interleave so that both
// streams of the ring are contiguous: [2-bit plane of 2i | of 2i + 1 | 1-bit plane of 2i | of 2i + 1] (K = 4: the
// tiles back to back are the ring's stream). The decoder then reads the second tile's seam as the plain load of the
// bytes before it and both 1-bit planes as one 64 B load: a ring pair decodes in fewer uops than two 256-symbol rings
// (SPR model), and the pair's strips decode block by block from one stream.
constexpr uint16_t kMatPaired = 1;
inline int ring_partner(bool paired, int K2, int rt, int nrt) {
  const int p = rt ^ 1;
  return paired && (K2 == 6 || K2 == 8) && p < nrt ? p : rt;
}
// Byte offsets in its pair blob (region rate K2, column tile ct) of tile rt's 2-bit plane / all its bytes (a) and of
// its K = 3 1-bit plane (b).
inline void pair_tile_off(int K2, int rt, int ct, int& a, int& b) {
  if (K2 == 6) a = 64 * (rt & 1), b = 128 + 32 * (rt & 1);
  else a = rt & 1 ? 32 * tile_K(K2, rt - 1, ct) : 0, b = a + 64;
}
// Tile rt's bytes (pack_symbols order) from / into its pair blob.
void pair_tile_get(const uint8_t* blob, int K2, int rt, int ct, uint8_t* tile);
void pair_tile_put(uint8_t* blob, int K2, int rt, int ct, const uint8_t* tile);

// Tile bytes from the label sequence (symbol t = labels[t] & (2^K − 1); K = 3: the two planes): K·8 u32 words.
void pack_symbols(const uint16_t* states, int K, uint32_t* words);
// Ring decode to labels (the encoder's states) of a tile's bytes; prev = the bytes of the tile before it in its ring
// (its partner; nullptr: the tile itself, a 256-symbol ring).
void unpack_states(const uint32_t* words, int K, uint16_t* states, const uint32_t* prev = nullptr);
// Reference decoder of one tile straight from its bytes (the bit definition above, independent of the labels):
// codes[t] = code_value(table, K, s256, p_t) in sequence order. table: table_size(K) entries.
void decode_tile(const uint8_t* tile, int K, const int8_t* table, int16_t* codes, const uint8_t* prev = nullptr,
                 bool s256 = false);

// ---- Basis of an expert (converter, calibration, decode)
// Hidden side (w1/w3 input, w2 output): natural order, 128-blocks (layer-global, foldable into the residual basis).
// Intermediate side (w1/w3 rows, w2 columns): one permutation P_e per expert, unit importance h²_i · ‖w2[:, i]‖²
// descending (stable), so 128-blocks of equal importance get one bit width each. perm[j] = original index at j.
constexpr int kBlk = 128;

// Block Hessians of one layer (calibration run → converter): hess_L<l>.bin
//   HessHeader; double count[E]; uint16 perm[E][I]; then per expert (D + I) / 128 blocks (x blocks in natural order,
//   then h blocks in P_e order), each the upper triangle (row-major, j >= i) of Σ x xᵀ (h side: Σ w_t h hᵀ, version 2)
//   as float: 128·129/2 values.
inline constexpr char kHessMagic[4] = {'T', 'R', 'Q', 'H'};  // on-disk format magic
struct HessHeader {
  char magic[4] = {kHessMagic[0], kHessMagic[1], kHessMagic[2], kHessMagic[3]};
  int32_t version = 2, E = 0, D = 0, I = 0, B = kBlk;  // 2: h side token-weighted by 1 / mean(r²) (moe_calib.h hw)
  int64_t tokens = 0;
};
constexpr int kTri = kBlk * (kBlk + 1) / 2;

// Procedural signs of the two bases (one vector per layer and side; side 0 = hidden dim D, 1 = intermediate position
// in P_e order): ±1 from splitmix64(seed, layer, side, index).
void basis_signs(uint64_t seed, int layer, int side, int n, float* s);
// Block-128 orthonormal transforms of a row-major N×K matrix (N, K multiples of 128), H = Sylvester / sqrt(128):
//   rot_cols:   W ← W·diag(s)·H     unrot_cols: W ← W·H·diag(s)     (s: K signs; input side)
//   rot_rows:   W ← H·diag(s)·W     unrot_rows: W ← diag(s)·H·W     (s: N signs; output side)
void rot_cols(float* W, int64_t N, int64_t K, const float* s);
void unrot_cols(float* W, int64_t N, int64_t K, const float* s);
void rot_rows(float* W, int64_t N, int64_t K, const float* s);
void unrot_rows(float* W, int64_t N, int64_t K, const float* s);

// Trained tables (made by the CEEPUQ encoder, a separate project): per K: int8 table and its scale (code units → N(0,1)
// units). File: per K, int32 K | (s256 ? kTabS256 : 0), int32 table_size(K), float scale, int8 table[]. s256 (K = 3):
// scale[3] = scale[2] / 4 exactly (one integer unit across the K of a block: ceepuq_gemv.h).
constexpr int32_t kTabS256 = 0x100;
struct Tables {
  float scale[kMaxK + 1] = {};
  bool s256 = false;                            // K = 3 values are s256 (above)
  std::vector<int8_t> table[kMaxK + 1];         // table_size(K) entries
  std::vector<int16_t> cb[kMaxK + 1];           // 65536-entry label codebook (state_codebook)
  void load(const std::string& path);
};

// ---- Layer file L<l>.ceepuq (written by the CEEPUQ encoder, read by the engine)
//   LayerHeader; uint64 off[E][3] (byte offset of each matrix record); zero pad to 64; per expert: zero pad, uint16
//   perm[I] ending at its w1 record (off − 2·I), then the 3 matrix records. Every record starts 64 B-aligned:
//   MatHeader (flags: kMatPaired, row phase), uint8 kmap[N/128][Kd/128] (region rate in half bits, K2 = 4..8: 2, 2.5,
//   …, 4 bits/weight; a half rate alternates K2/2 and K2/2 + 1 by tile parity, tile_K), fp16 row scale[N], fp16
//   col-block scale[Kd/128], zero pad to 64; tiles in (row tile, col tile) order, K(region)·32 bytes each
//   (pack_symbols), or with kMatPaired in (row tile pair, col tile) order as pair blobs (Rings above); kRecTail zero
//   bytes (the SIMD decoder's funnel-shift loads read up to 7 B past a tile; also keeps the next record aligned).
// A tile is rows [16 rt, +16) × cols [16 ct, +16) of the rotated matrix in sequence order seq_pos(K, r, c). Weight =
// table_K[v] · tscale_K · rs[row] · cs[col block] in the rotated basis; the expert's natural weights are
//   w1, w3 (I×D): Pᵀ · unrot_rows(unrot_cols(W', s_hidden), s_inter)   (rows in P_e order → natural)
//   w2 (D×I):     unrot_rows(unrot_cols(W', s_inter), s_hidden) · P    (cols in P_e order → natural)
inline constexpr char kLayerMagic[4] = {'T', 'R', 'Q', 'L'};  // on-disk format magic
struct LayerHeader {
  char magic[4] = {kLayerMagic[0], kLayerMagic[1], kLayerMagic[2], kLayerMagic[3]};
  int32_t version = kVersion, layer = 0, E = 0, D = 0, I = 0;
  uint64_t seed = 0;
};
constexpr size_t kAlign = 64, kRecTail = 64;
inline size_t align_up(size_t b) { return (b + kAlign - 1) & ~(kAlign - 1); }
// Row phase (MatHeader::flags bits 8..10): a record may start `ph` strips (16-row tiles) into its first
// 128-row region — a node's row slice of a matrix (slice_record), stored on its own so every node streams its own
// memory, cut at any even strip (DSV4.1: I = 2304 = 18 strips per node of 8, not a multiple of 128 rows). Strip rt of
// the record is strip rt + ph of the region grid: kmap row (rt + ph) / 8, half-rate parity tile_K(K2, rt + ph, ct)
// (ph ≡ the source's strip index mod 2, so a strip keeps its source parity) and ring pairs (rt + ph even, + 1). The
// kmap then has mat_kmap_rows(N, ph) rows (N a multiple of 16); file records have ph = 0 and N a multiple of 128.
constexpr int kMatPhaseShift = 8;
inline int mat_phase(uint16_t flags) { return (flags >> kMatPhaseShift) & 7; }
inline int mat_kmap_rows(int N, int ph) { return (16 * ph + N + kBlk - 1) / kBlk; }
// Bytes before the first tile of a record (header, kmap, scales, padding).
inline size_t mat_header_bytes(int N, int Kd, int ph = 0) {
  return align_up(8 + (size_t)mat_kmap_rows(N, ph) * (Kd / 128) + 2 * (size_t)N + 2 * (size_t)(Kd / 128));
}
struct MatHeader {
  int32_t N = 0;
  uint16_t Kd = 0, flags = 0;  // a v3 record's int32 Kd: its high half reads as flags = 0 (256-symbol rings)
};
inline size_t tile_bytes(int K) { return (size_t)K * 32; }
constexpr int kMinK2 = 2 * kMinK, kMaxK2 = 2 * kMaxK;
// Tile bytes of one strip in kmap row `kr` (8 tiles per 128-column region, half at K2/2 and half at K2/2 + 1 for a half
// rate: 128·K2 bytes per region).
inline size_t strip_bytes(const uint8_t* kmap, int ncb, int kr) {
  size_t b = 0;
  for (int cb = 0; cb < ncb; ++cb) b += 128 * (size_t)kmap[(size_t)kr * ncb + cb];
  return b;
}
// Byte offset of strip rt's first tile from the record's first tile (strips are stored in order; a paired record's
// ring pair (rt even, rt + 1) interleaves its strips by column tile: pass the pair's first strip).
inline size_t strip_offset(const uint8_t* kmap, int ncb, int ph, int rt) {
  size_t off = 0;
  for (int g = ph, ge = rt + ph; g < ge;) {
    const int kr = g >> 3, n = std::min(ge, (kr + 1) * 8) - g;
    off += (size_t)n * strip_bytes(kmap, ncb, kr);
    g += n;
  }
  return off;
}
// Byte size of a matrix record from its kmap (ph: its row phase).
size_t mat_record_bytes(int N, int Kd, const uint8_t* kmap, int ph = 0);
// Standalone record of strips [rt0, rt1) of `rec` (rows [16 rt0, 16 rt1)): MatHeader (N = 16 (rt1 − rt0), Kd, the
// source's flags with the slice's row phase), the kmap rows its strips use, their row scales, the same col-block
// scales, their tiles (one contiguous byte range of the source), kRecTail zero bytes. A paired record's slices start
// and end on ring pairs (rt0 + ph, rt1 + ph even, or rt1 = the source's last strip). The kernels and decode_matrix read
// it like any record: strips [0, rt1 − rt0) of the slice = strips [rt0, rt1) of the source, bit for bit.
// out == nullptr: returns the byte size only.
size_t slice_record(const uint8_t* rec, int rt0, int rt1, uint8_t* out);
// Decode a matrix record to the rotated basis (weight units). Returns the record's byte size.
size_t decode_matrix(const uint8_t* rec, const Tables& tb, float* Wrot);
// Natural-basis expert matrices from a mapped layer file: which = 0 (w1), 1 (w3), 2 (w2); out N×Kd row-major.
void decode_expert_matrix(const uint8_t* file, const Tables& tb, int e, int which, float* out);

// Scalar Viterbi with the GPU encoder's exact arithmetic and tie-breaking (tests). x in table units. tailbite: the
// two-pass ring encode (pass 1: free Viterbi on the tile rotated by T/2, its state at original step T-1 is the
// junction s*; pass 2 starts from s* and is forced to end in s*).
// T: ring length (256, or 512 for a pair: the two tiles' sequences back to back). Returns the squared error;
// states [T].
double viterbi_ref(const float* x, const int16_t* cb, int K, bool tailbite, uint16_t* states, int T = kT);

}  // namespace xeno::ceepuq
