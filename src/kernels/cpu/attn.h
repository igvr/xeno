// MQA attention of one query position over DSV4.1 KV entries (K = V = entry; kv41.h) for H heads with per-head sink
// logits:
//   out[h] = Σ_j softmax_j(scale · q_h·k_j  |  sink_h) · k_j      (the sink only enters the denominator)
// Flash-attention style: entries are processed in blocks of 64 with an online softmax; each block is decoded once for
// all heads. Two back-ends: fp32 AVX-512 (score / accumulate loops keep 8 heads in registers per loaded K/V chunk) and,
// on AMX machines, the AMX-BF16 brgemm (brgemm.h) with fp32 accumulation.
#pragma once
#include <cstdint>
#include "core/common.h"
#include <vector>

namespace xeno {

// The entries of one call (kv41.h): window entries (kv41w, e4m3 per 32) and compressed entries (kv41c, e2m1 per 16
// with e4m3 scales) in ONE list — a compressed entry's pointer carries tag bit 0 (kv41_comp_tag; entries are 16-byte
// aligned), so the per-entry decoder costs a bit test and the gather / owner split / attention order stay one list.
inline const uint8_t* kv41_comp_tag(const uint8_t* e) { return (const uint8_t*)((uintptr_t)e | 1u); }
inline bool kv41_is_comp(const uint8_t* e) { return (uintptr_t)e & 1u; }
inline const uint8_t* kv41_untag(const uint8_t* e) { return (const uint8_t*)((uintptr_t)e & ~(uintptr_t)1u); }

struct AttnScratch {
  std::vector<float> kv;       // decoded block [64][D]
  std::vector<float> s;        // scores / probabilities: fp32 path [H][64], bf16 path [H][G·64]
  std::vector<float> f;        // per-head rescale factor of the current block
  // bf16 brgemm path (cache-line aligned: the brgemm's A / B / C operands): packed Qᵀ, decoded rows [G·64][D],
  // row-pair packed V (G blocks), probabilities [G][H][64], raw scores [64][Hp] of one block
  Vec64<uint16_t> qb, kb, vb, pb;
  Vec64<float> st;
  // bf16 path: KV blocks of 64 per accumulate (one online-softmax rescale and one batch-reduce P·V brgemm per group,
  // so the fp32 accumulator is read + written once per G blocks). 0: attn.cpp's kKvGroupDefault; 1: per block.
  int kv_group = 0;
};

// Partial record of one head (ld floats): acc[0..D) first, then m at [D], l at [D + 1], padding to ld. ld = D + 16 is a
// multiple of 16 floats (D % 16 == 0), so with a 64-byte aligned base every head's acc row starts on a cache line —
// the bf16 back-end's AMX tile loads / stores of C never split lines, and per-thread record blocks never share one.
constexpr int attn_rec_ld(int D) { return D + 16; }
inline float& attn_rec_m(float* r, int D) { return r[D]; }
inline float& attn_rec_l(float* r, int D) { return r[D + 1]; }
inline float attn_rec_m(const float* r, int D) { return r[D]; }
inline float attn_rec_l(const float* r, int D) { return r[D + 1]; }

// Unnormalised partial over entries ents[0..n): per head h, record part + h*ld (layout above; ld ≥ D + 2, the bf16
// back-end requires ld % 16 == 0 and part 64-byte aligned — use attn_rec_ld(D) and a 64-byte aligned buffer):
//   m = max_j s_hj,  l = Σ_j exp(s_hj - m),  acc = Σ_j exp(s_hj - m) · k_j      (s_hj = scale · q_h·k_j)
// n == 0 gives m = -inf, l = 0, acc = 0. Partials over disjoint slices merge like flash-decoding split-K.
// fp32: force the fp32 back-end (precision-sensitive callers, e.g. the DSpark drafter's attention)
void mqa_partial(const float* q, int H, const uint8_t* const* ents, int n, int D, float scale, float* part, int ld,
                 AttnScratch& scr, bool fp32 = false);

// Full attention with the sink term. q: [H][D] fp32, out: [H][D] fp32 (normalised; rope post-processing is the
// caller's).
void mqa_attend(const float* q, int H, const uint8_t* const* ents, int n, int D, const float* sink, float scale, float* out,
                AttnScratch& scr, bool fp32 = false);

}  // namespace xeno
