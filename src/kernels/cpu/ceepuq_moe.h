// Activation side of a CEEPUQ MoE layer (kernels/cpu/ceepuq.h "Basis of an expert", ceepuq_gemv.h): the block-local
// basis changes and quantisations around the CEEPUQ GEMMs, shared by the engine (models/moe_cpu.cpp) and the tests
// (tests/test_ceepuq_moe.cpp). The hidden side has ONE sign vector per layer (s_h, basis_signs side 0) and the
// intermediate side one per layer in every expert's own P_e order (s_i, side 1), and both transforms are block-128
// (H = Sylvester / sqrt(128), symmetric):
//   w1 / w3 input   x' = H·(s_h ∘ x)                        once per token and layer, whatever the experts
//   w1 / w3 output  g = s_i ∘ H g', u = s_i ∘ H u'          rows in P_e order: never un-permuted (w2's columns are in
//                                                           the same order and swiglu / the routing weight are
//                                                           elementwise)
//   w2 input        h' = H·(s_i ∘ h),  h = silu(g)·u (DSV4 clamp: g ≤ L, |u| ≤ L)
//   w2 output       y = s_h ∘ H y'                          once per token and block after the routing-weighted sum
//                                                           over the experts (one s_h for all of them)
// Every helper works on one 128-block in L1 and quantises with quantize_block (one int8 scale per (token, block)), so
// the activation side splits over (token, block) units with no reduction over a row.
#pragma once
#include <cstdint>
#include "kernels/cpu/ceepuq_gemv.h"

namespace xeno::ceepuq {

constexpr float kHadScale = 0.08838834764831845f;  // 1 / sqrt(128)

// x' = H·(s ∘ x) of one 128-block (s: the block's hidden-side signs), quantised: q [128] int8 (phase-permuted), *sc,
// *bsum (quantize_block).
void rotate_quantize_block(const float* x, const float* s, int8_t* q, float* sc, int32_t* bsum);
// One 128-block of an expert's rotated gate / up outputs g', u' (P_e order; s: the block's intermediate-side signs) →
// its down input: g = s ∘ H g', u = s ∘ H u'; limit > 0: g = min(g, limit), u = clamp(u, −limit, limit);
// h = silu(g)·u; h' = H·(s ∘ h), quantised (quantize_block) with the routing weight w folded into the block scale
// (*sc = w · amax / 127: the same int8 codes for any w > 0).
void swiglu_rotate_quantize_block(const float* g, const float* u, const float* s, float limit, float w, int8_t* q,
                                  float* sc, int32_t* bsum);
// y (+)= s ∘ H y' of one 128-block of the rotated down output y' (s: the block's hidden-side signs).
void unrotate_block(const float* yr, const float* s, float* y, bool accumulate);

}  // namespace xeno::ceepuq
