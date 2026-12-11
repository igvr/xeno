// The LM head's int8 copy (Q8B panels of the bf16 head) and the bound that makes its greedy choice exact.
//
// A greedy row without penalties needs only the first largest logit. The Q8B copy (int8 per 32 K with an fp16 scale,
// 17/32 of the bf16 bytes) gives approximate logits a_v with the int16 activations of the Q8B kernel; for every vocab
// row v and activation row x
//     |exact_v − a_v| <= B_v = ‖w − ŵ‖·‖x‖ + ‖ŵ‖·‖x − x̂‖ + (nb + 3)·u·‖ŵ‖·‖x̂‖ + (Kp + 2)·u·‖w‖·‖x‖
// exact_v = the bf16 head kernel's fp32 result (bf16 weights w × fp32 x, fp32 accumulation in any order: (Kp + 2)·u
// Σ|w x|), ŵ / x̂ = the Q8B weights and the int16 activations (x̂ = s16 · q16), the Q8B kernel = exact int32 sums per
// 32-block, then fp32 fma(float(dot), s_w · s_x, acc) over the nb = Kp / 32 blocks ((nb + 3)·u Σ_b |s_w s_x dot_b|).
// u = 2^-24. Every norm is rounded up. Then the row with the largest exact logit has a_v + B_v >= max_u(a_u − B_u),
// and a row with a_v + B_v < that maximum has an exact logit strictly below the largest: recomputing the rows that
// pass with the bf16 kernel (a row's bits do not depend on its call) and leaving the others at −inf keeps the first
// largest logit and its index, bit for bit.
#pragma once
#include "kernels/cpu/gemv.h"
#include <cstddef>
#include <cstdint>

namespace xeno {

// A matrix's row norms, rounded up: three arrays of Np floats back to back in one buffer (12 B per row)
struct HeadQ8Norms {
  float *w = nullptr, *wq = nullptr, *dw = nullptr;  // ‖w‖, ‖ŵ‖, ‖w − ŵ‖ of row r at [r]
  HeadQ8Norms() = default;
  HeadQ8Norms(float* buf, int64_t Np) : w(buf), wq(buf + Np), dw(buf + 2 * Np) {}
};
struct HeadQ8Act {
  float x, xq, dx;  // ‖x‖, ‖x̂‖, ‖x − x̂‖ of an activation row, rounded up
};

// Bytes of the Q8B panels of an N × K matrix.
size_t head_q8_bytes(int64_t N, int64_t K);
// The Q8B copy of a BF16 PackedMat into dst (head_q8_bytes(N, K)), its rows' norms into norms; out: the copy's
// PackedMat (a view of dst). Per 32 K: d = fp16(amax / 127), q = round(w / d) clamped to ±127 (d = 0: q = 0).
void head_q8_build(const PackedMat& bf16, uint8_t* dst, const HeadQ8Norms& norms, PackedMat& out);
// The norms of activation row m of an Act prepared for Q8B with int16 rows (a.q16, a.s16), against its float row x.
HeadQ8Act head_q8_act(const Act& a, const float* x, int m);
// B_v of row r (rounded up; +inf for a non-finite term).
float head_q8_bound(const HeadQ8Norms& n, int64_t r, const HeadQ8Act& x, int64_t Kp);

// The bound of one activation row in the form head_q8_scan takes: B_v <= dw_v · a + wq_v · b + w_v · g, a = ‖x‖,
// b = ‖x − x̂‖ + (nb + 3)·u·‖x̂‖, g = (Kp + 2)·u·‖x‖ (rounded up).
struct HeadQ8Coef {
  float a, b, g;
};
HeadQ8Coef head_q8_coef(const HeadQ8Act& x, int64_t Kp);
// Rows [r0, r1) (r0 % 16 == 0) of one activation row's approximate logits a[r]: returns the largest lower bound
// a_v − B'_v and writes ub[i] = the largest upper bound a_v + B'_v of the rows of panel r0 / 16 + i. B'_v = the float
// bound of the coefficients times (1 + 2^-19), plus |a_v|·2^-21: it covers the float rounding of the bound and of
// a_v ∓ B'_v, so each of the two is a bound of the exact logit. NaN: a non-finite a_v ∓ B'_v.
float head_q8_scan(const float* a, const HeadQ8Norms& n, int64_t r0, int64_t r1, const HeadQ8Coef& c, float* ub);

}  // namespace xeno
