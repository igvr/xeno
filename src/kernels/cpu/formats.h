// Packed weight formats for the CPU kernels.
//
// All formats use the "P16" panel layout: output rows are grouped in panels of 16 (one 32-bit lane of a zmm per
// row), K is padded to a multiple of 128 ("chunk"). Within a panel the data for chunk c is contiguous, so every
// thread streams each panel sequentially. Panels are stored back-to-back.
//
//  F4   MXFP4 (OCP e2m1 + e8m0 scale / 32).  per chunk: 16 x [64 B]  (lane r: low nibbles = 4 K, high = next 4 K)
//       + 64 B scales ([block b][row r] e8m0). Codes are decoded by LUT to u8 = 2*e2m1 + 12. 4.25 bit/weight.
//  E8S  FP8 e4m3 (exact) with one e8m0 scale per (panel, 32-K sub-block) — DSV4.1's FP8 linears (32x32 blocks). Per
//       chunk: 32 x [64 B] in "unpack order" (see pack_e8s); tail: 4 e8m0 bytes per chunk ([chunk c][sub-block b],
//       K 128c + 32b ..+31). Kernels add a sub-block's scale to the bf16 exponents of its weights (exact: GEMV, AMX,
//       GPU).
//  BF16 bf16 weights for fp32 activations (exact): per chunk 64 x [64 B] (lane r: 2 K). No scales.
//  F32  fp32 weights: per chunk 128 x [64 B] (lane r: 1 K).
//  F4I  F4 with the block scales in the signs of the ±0 codes (see f4i.h): per chunk 16 x [64 B]; after all panels a
//       variable-length metadata area (panel table, escapes, plain scales of wide panels). ~4.003 bit/weight.
//  CEEPUQ  not a P16 format: a CEEPUQ trellis matrix record (kernels/cpu/ceepuq.h, kernels/cpu/ceepuq_gemv.h) — a
//       node's row slice of a routed expert matrix loaded from the CEEPUQ layer files, in the rotated basis.
//       PackedMat: data = the record, N = Np = its rows (whole 16-row strips: "panels" are strips of variable byte
//       size, see ceepuq::strip_offset), K = Kp = its columns, bytes = the record's size; panel_bytes() is 0 — only the
//       CEEPUQ paths of models/moe_cpu read it (gemv() rejects the format). Never stored in a pack.
//  GGUF block types, bit for bit (kernels/cpu/gguf_quants.h has the layouts and the repackers): the fields of a file's
//  blocks re-ordered so that a panel's 16 rows sit side by side, nothing requantised and no byte added.
//  IQ2XXS / IQ2XS / IQ2S / IQ3XXS  the i-quants (8-weight codebook entries of magnitudes 8 / 25 / 43, IQ3: 4-weight
//       entries of 4 .. 62; a sign per weight; a 4-bit scale per 32 K, IQ2XS / IQ2S per 16 K; an fp16 scale per (row,
//       256 K) in the panel tail). 2.0625 / 2.3125 / 2.5625 / 3.0625 bit/weight. Int8 activations.
//  Q5K  Q5_K: 5-bit codes u, w = d · sc · u − dmin · m with 6-bit sc, m per (row, 32 K) and fp16 d, dmin per (row,
//       256 K) in the panel tail. 5.5 bit/weight.
//  Q8B  Q8_0: per chunk 32 x [64 B] (lane r: 4 K as u8 = q + 128) with an fp16 scale per (row, 32 K). 8.5 bit/weight.
//  IQ1S IQ1_S, the fifth i-quant: 8-weight entries of a 2048-entry grid of -1 / 0 / +1, the block's delta ±1/8 added,
//       a 3-bit scale per 32 K, an fp16 scale per (row, 256 K) in the panel tail. Its kernels take the weight
//       8 · (g ± 1/8) = ±1 / ±7 / ±9 as the i-quants' magnitude and sign. 1.5625 bit/weight. Int8 activations.
//  Q2K  Q2_K: 2-bit codes q, w = d · sc · q − dmin · m with 4-bit sc, m per (row, 16 K) and fp16 d, dmin per (row,
//       256 K) in the panel tail. 2.625 bit/weight. Int8 activations.
//  Q6K  Q6_K: 6-bit codes q, w = d · sc · (q − 32) with an int8 sc per (row, 16 K) and an fp16 d per (row, 256 K) in
//       the panel tail. 6.5625 bit/weight. Int8 activations.
#pragma once
#include "core/common.h"
#include <xmmintrin.h>

namespace xeno {

// (the values are also the GPU side's format ids: kernels/cuda/gpu_moe.h)
enum class WFmt : uint8_t {
  F4 = 0, BF16 = 3, F32 = 4, F4I = 9, E8S = 10, CEEPUQ = 11,
  IQ2XXS = 12, IQ2XS = 13, IQ2S = 14, IQ3XXS = 15, Q5K = 16, Q8B = 17, IQ1S = 18, Q2K = 19, Q6K = 20,
};
constexpr WFmt kWFmts[] = {WFmt::F4,     WFmt::BF16, WFmt::F32,    WFmt::F4I, WFmt::E8S, WFmt::CEEPUQ,  WFmt::IQ2XXS, WFmt::IQ2XS,
                           WFmt::IQ2S, WFmt::IQ3XXS, WFmt::Q5K,  WFmt::Q8B, WFmt::IQ1S, WFmt::Q2K, WFmt::Q6K};
// the i-quants: codebook formats whose kernels gather their weights (kernels/cpu/gguf_quants.h)
constexpr bool wfmt_is_iq(WFmt f) {
  return f == WFmt::IQ2XXS || f == WFmt::IQ2XS || f == WFmt::IQ2S || f == WFmt::IQ3XXS || f == WFmt::IQ1S;
}
// a GGUF block type in panels (the i-quants, Q5K, Q8B, Q2K, Q6K)
constexpr bool wfmt_is_gguf(WFmt f) {
  return wfmt_is_iq(f) || f == WFmt::Q5K || f == WFmt::Q8B || f == WFmt::Q2K || f == WFmt::Q6K;
}
// the GGUF k-quants whose scale groups are 16 K (a code and a scale per (row, 16 K): Q2K, Q6K)
constexpr bool wfmt_is_k16(WFmt f) { return f == WFmt::Q2K || f == WFmt::Q6K; }
const char* wfmt_name(WFmt f);
WFmt wfmt_from_name(const std::string& s);

constexpr int kPanel = 16;
constexpr int kChunk = 128;
// The memory reads a core of the target keeps in flight: the entries of its L2 miss queue (Sapphire Rapids / Golden
// Cove). The kernels' weight stream prefetches ask for the lines two queues ahead of the read (one queue in flight,
// one arrived and waiting) with prefetcht1, which takes a queue entry and none of the fewer L1 fill buffers.
constexpr int kL2MissQueue = 48;
constexpr size_t kStreamPfBytes = 2 * (size_t)kL2MissQueue * 64;

// The panel kernels' weight stream prefetch. A kernel reads NP panels in lockstep, chunk by chunk, and in a decode step
// the chunks come from memory. A core keeps as many memory reads in flight as its L2 miss queue holds; a demand load or
// a prefetcht0 also holds one of the fewer L1 fill buffers until its line arrives, and the hardware streamer follows a
// stream only some 20 lines ahead and starts again at every 4 KB. prefetcht1 asks the L2 alone, so the requests of this
// helper are bounded by the miss queue and not by the fill buffers. It asks for the chunk `stream_pf_ahead` chunks
// further in every panel's stream: kStreamPfBytes over the NP streams. Past the last chunk a stream continues in the
// panel NP further, while the call has one.
constexpr int stream_pf_ahead(size_t chunk_bytes, int np) {
  const size_t step = chunk_bytes * (size_t)np;
  return (int)((kStreamPfBytes + step - 1) / step);
}
template <int NP>
inline void stream_pf_chunk(const uint8_t* const* pan, int np, size_t cb, size_t pb, int c, int c0, int c1, int p, int p1) {
  const int t = c + stream_pf_ahead(cb, NP);
  for (int i = 0; i < np; ++i) {
    const uint8_t* q;
    if (t < c1) q = pan[i] + (size_t)t * cb;
    else if (p + NP + i < p1) q = pan[i] + pb * (size_t)NP + (size_t)(c0 + t - c1) * cb;
    else continue;
    for (size_t o = 0; o < cb; o += 64) _mm_prefetch((const char*)q + o, _MM_HINT_T1);
  }
}

// bytes for one panel x one chunk (inline: every kernel call asks for its matrix's panel size)
constexpr size_t wfmt_chunk_bytes(WFmt f) {
  switch (f) {
    case WFmt::F4: return 16 * 64 + 64;
    case WFmt::BF16: return 64 * 64;
    case WFmt::F32: return 128 * 64;
    case WFmt::F4I: return 16 * 64;
    case WFmt::E8S: return 32 * 64;
    case WFmt::CEEPUQ: return 0;  // variable-size records (above)
    case WFmt::IQ2XXS: return 8 * 64;
    case WFmt::IQ2XS: return 8 * 64 + 64;
    case WFmt::IQ2S: return 4 * 64 + 4 * 64 + 64 + 64;
    case WFmt::IQ3XXS: return 8 * 64 + 4 * 64;
    case WFmt::Q5K: return 16 * 64 + 4 * 64;
    case WFmt::Q8B: return 32 * 64 + 2 * 64;
    case WFmt::IQ1S: return 4 * 64 + 2 * 64;
    case WFmt::Q2K: return 8 * 64 + 2 * 64;
    case WFmt::Q6K: return 16 * 64 + 8 * 64 + 2 * 64;
  }
  return 0;
}
// extra per-panel bytes (after all chunks)
constexpr size_t wfmt_panel_tail_bytes(WFmt f, int nchunks) {
  if (f == WFmt::E8S) return round_up<size_t>((size_t)nchunks * 4, 64);  // 4 sub-block scales per chunk
  // per 256 K: the rows' fp16 scale; Q5K: d, dmin and the 12 packed scale bytes of each row
  // Q2K: d and dmin; Q6K: d
  if (wfmt_is_iq(f) || f == WFmt::Q6K) return (size_t)((nchunks + 1) / 2) * 32;
  if (f == WFmt::Q5K) return (size_t)((nchunks + 1) / 2) * 256;
  if (f == WFmt::Q2K) return (size_t)((nchunks + 1) / 2) * 64;
  return 0;
}
// total packed bytes for an N x K matrix (F4I: the minimum — its metadata grows with the escapes, see f4i.h)
size_t packed_bytes(WFmt f, int64_t N, int64_t K);
// effective bits per weight (for planning; the GGUF formats: with their panel tail)
double wfmt_bits(WFmt f);

struct PackedMat {
  WFmt fmt = WFmt::F32;
  int64_t N = 0, K = 0;      // logical
  int64_t Np = 0, Kp = 0;    // padded (Np % 16 == 0, Kp % 128 == 0)
  const uint8_t* data = nullptr;
  size_t bytes = 0;
  // F4I metadata (after the panels; set by Pack::mat). Kept when data is rebased onto some of the panels (a view of
  // a panel range): the metadata stays where the whole matrix has it.
  const uint8_t* aux = nullptr;
  int npanels() const { return (int)(Np / kPanel); }
  int nchunks() const { return (int)(Kp / kChunk); }
  size_t panel_bytes() const { return wfmt_chunk_bytes(fmt) * nchunks() + wfmt_panel_tail_bytes(fmt, nchunks()); }
  const uint8_t* panel(int p) const { return data + panel_bytes() * (size_t)p; }
  const uint8_t* aux_data() const { return aux ? aux : data + panel_bytes() * (size_t)npanels(); }
};

// ---- Packers (offline / load-time, scalar) ----
// Source descriptions: row-major [N][K].
// MXFP4 source: codes packed 2 per byte along K (low nibble = even k), scales e8m0 [N][K/32].
void pack_f4(uint8_t* dst, const uint8_t* codes, const uint8_t* scales, int64_t N, int64_t K);
// FP8 e4m3 → E8S: source rows [row0, row0+N) of a matrix with K columns (w points at row row0), block scales as e8m0
// bytes [ceil(Nfull/sb_rows)][ceil(K/sb_cols)] for the *full* matrix, sb_rows % 16 == 0, sb_cols % 32 == 0. Exact;
// refuses a live block whose scale is outside 2^-117 .. 2^119 (the kernels scale by adding the exponent to bf16 /
// building the fp32 from the byte); an all-zero block's scale is stored as 1.
void pack_e8s(uint8_t* dst, const uint8_t* w, const uint8_t* block_scales, int64_t N, int64_t K, int64_t sb_rows = 32,
              int64_t sb_cols = 32, int64_t row0 = 0);
constexpr int kE8sMinScale = 127 - 117, kE8sMaxScale = 127 + 119;  // e8m0 bytes the E8S kernels take exactly
void pack_bf16(uint8_t* dst, const uint16_t* w, int64_t N, int64_t K);
void pack_f32(uint8_t* dst, const float* w, int64_t N, int64_t K);

// ---- Reference dequantisation (tests) ----
// Writes the dense float matrix [N][K] represented by the packed panels.
void unpack_to_f32(const PackedMat& m, float* out);

}  // namespace xeno
