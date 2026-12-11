// GGUF quantisation types in the engine's panel layout (formats.h: IQ2XXS, IQ2XS, IQ2S, IQ3XXS, IQ1S, Q5K, Q8B, Q2K,
// Q6K).
//
// A GGUF matrix is row-major: a row is a sequence of blocks, each with its own scale fields. The kernels compute 16
// rows at a time with one activation broadcast across them, so a panel stores the same fields with the rows side by
// side. A panel's rows r = 0..15 are two halves h = r >> 3 of 8 rows (rr = r & 7): the i-quant kernels look a codebook
// entry (8 weights of one row) up into each 64-bit lane of a vector, one lane per row of a half. A chunk is 128 K = 4
// blocks b of 32 K (ggml's sub-blocks; group j = 8 K of a block); the fp16 scales ggml keeps per 256 K are in the
// panel's tail, one entry per chunk pair S = c >> 1 (ib = (c & 1) · 4 + b is the block's index in ggml's block).
//
//  IQ2XXS chunk, 512 B: block b at 128 b, half h at + 64 h:
//           [32 B: byte 8 j + rr = the codebook index of group j of row rr] [32 B: u32 at 4 rr = ggml's second word of
//           the block: the 7-bit sign index of group j at bit 7 j, the block scale in bits 28-31]
//  IQ2XS  chunk, 576 B: block b at 128 b, half h at + 64 h: u16 at 2 (8 j + rr) = ggml's qs (9-bit index, 7-bit sign
//           index); at 512: byte 16 b + r = ggml's scale byte (low nibble: groups 0-1, high: groups 2-3)
//  IQ2S   chunk, 640 B: index low bytes at 64 b + 32 h + 8 j + rr; at 256 the sign bytes in the same order (so the 8
//           bytes of a group are the 64 sign bits of its vector); at 512: byte 16 b + r = ggml's qh (index bits 8-9 of
//           group j at bit 2 j); at 576: byte 16 b + r = the scale byte
//  IQ3XXS chunk, 768 B: block b at 128 b, half h at + 64 h: byte 16 j + 2 rr + t = the index of the 4 weights 4 t ..
//           of group j; at 512: u32 at 64 b + 32 h + 4 rr = signs and scale as IQ2XXS
//  tail of the four: per S, 32 B: fp16 d of the 16 rows
//  Q5K    chunk, 1280 B: block pair p = b >> 1, vector j (4 K): 64 B at 64 (8 p + j): byte 4 r + i = ggml's nibble
//           byte of K 4 j + i (low nibble: block 2 p, high: block 2 p + 1); at 1024: u64 at 8 (8 b + j): bit 4 r + i =
//           the code's bit 4 — the mask register of the vector
//         tail per S, 256 B: fp16 d [16] | fp16 dmin [16] | byte 16 t + r = ggml's packed scale byte t (0..11) of row r
//  Q8B    chunk, 2176 B: vector v (K 4 v ..) at 64 v: byte 4 r + i = q + 128; at 2048: fp16 at 2 (16 b + r)
//  IQ1S   chunk, 384 B: byte 64 b + 32 h + 8 j + rr = the index bits 0-7 of group j of row rr; at 256 + 32 b + 16 h:
//           u16 at 2 rr = ggml's qh word of the block (index bits 8-10 of group j at bit 3 j, ls in bits 12-14, the
//           delta's sign in bit 15); tail as the other i-quants
//  The k-quants with 16-K scale groups: chunk c is half n = c & 1 of superblock S = c >> 1, g = 0..7 its 16-K groups.
//  Q2K    chunk, 640 B: vector v at 64 v: byte 4 r + i = ggml's qs byte 32 n + 4 v + i (the codes of K 32 b + 4 v + i,
//           block b, at bit 2 b); at 512: byte 16 g + r = ggml's scale byte 8 n + g (low nibble sc, high m)
//         tail per S, 64 B: fp16 d [16] | fp16 dmin [16]
//  Q6K    chunk, 1664 B: vector 8 p + j at 64 (8 p + j): byte 4 r + i = ggml's ql byte 64 n + 32 p + 4 j + i (low
//           nibble: K 4 j + i of block p, high: of block p + 2); at 1024 + 64 j: byte 4 r + i = ggml's qh byte
//           32 n + 4 j + i (bits 2 b, 2 b + 1: block b); at 1536: byte 16 g + r = ggml's int8 scale 8 n + g
//         tail per S, 32 B: fp16 d of the 16 rows
//
// Rows past N in the last panel are zero bytes with zero scales.
#pragma once
#include "core/common.h"
#include "kernels/cpu/formats.h"

namespace xeno {

extern const uint64_t k_iq2xxs_grid[256];
extern const uint64_t k_iq2xs_grid[512];
extern const uint64_t k_iq2s_grid[1024];
extern const uint32_t k_iq3xxs_grid[256];
extern const uint64_t k_iq1s_grid[2048];
extern const int8_t k_iq4nl_values[16];

// The panel format of a ggml tensor type (core/gguf.h GgType); false: the type has none
bool gguf_wfmt(uint32_t gg_type, WFmt& fmt);
uint32_t wfmt_gguf_type(WFmt fmt);  // ~0u for a format that is not a GGUF type's

// K weights of one row of GGUF blocks as ggml dequantises them (the values the file means). Types: the panel formats'
// and IQ4_NL, MXFP4, F32, F16, BF16.
void gguf_dequant_row(uint32_t gg_type, const uint8_t* row, int64_t K, float* out);

// Rows of a row-major GGUF matrix (N rows of K weights, row stride `stride` bytes) → the panels [p0, p1) of its
// format at dst + p · panel bytes (p1 < 0: all; panels are independent: one thread each).
void pack_gguf(WFmt fmt, uint8_t* dst, const uint8_t* rows, size_t stride, int64_t N, int64_t K, int p0 = 0, int p1 = -1);
// The inverse: the N rows as the GGUF bytes they were packed from (the tests' round trip)
void unpack_gguf_rows(const PackedMat& m, uint8_t* rows, size_t stride);
void unpack_gguf_to_f32(const PackedMat& m, float* out);

// MXFP4 rows → what pack_f4 / the F4I packer take: codes 2 per byte along K (low nibble = even K), e8m0 scales
// [N][K / 32]. ggml's value of a code is 2 · e2m1 · 2^(e − 128): the same number as the checkpoint's
// e2m1 · 2^(e − 127). Fatal on a scale byte below 2 (ggml reads it as a denormal the kernels cannot build) or of 255.
void gguf_mxfp4_to_codes(const uint8_t* rows, size_t stride, int64_t N, int64_t K, uint8_t* codes, uint8_t* scales);

// Field accessors shared by the repackers, the reference and the kernels
inline int q5k_scale_min(const uint8_t* q, int ib, int& m) {  // ggml get_scale_min_k4 over one row's 12 bytes
  if (ib < 4) {
    m = q[ib + 4] & 63;
    return q[ib] & 63;
  }
  m = (q[ib + 4] >> 4) | ((q[ib] >> 6) << 4);
  return (q[ib + 4] & 0xF) | ((q[ib - 4] >> 6) << 4);
}

}  // namespace xeno
