// Hyper-connection stream mixing of DeepSeek-V4 / V4.1 (hc_mult residual streams of `dim` floats per token) and the
// activation quant-sims of the decode path, AVX-512.
//
// Why these are kernels of their own: written as reductions over the streams, GCC leaves the loops scalar (a
// loop-carried float sum per element; with -mtune=sapphirerapids it also keeps the products out of FMAs), and at the
// real shapes (dim 5120, 4 streams) they are then the largest item of a decode step after the weight streams and the
// waits.
//
// Arithmetic: every function computes exactly what its scalar definition computes, element for element — the
// products are rounded on their own and added in stream order (this TU is compiled with -ffp-contract=off, see
// CMakeLists.txt: GCC contracts _mm512_mul_ps + _mm512_add_ps into an FMA otherwise). The engine's outputs are
// bit-identical to the scalar loops (tests/test_hc_ops.cpp compares against them).
#pragma once
#include <cstdint>

namespace xeno {

// x_hc[k][d] = post[k]·(out[d] + out2[d]) + Σ_j comb[j·H + k]·x_hc[j][d]   for d in [d0, d1), all k < H.
// xh: H streams of stride D; out2 may be null (then 0.f is added, as in the scalar definition). In place: a column's H
// inputs are read before its outputs are written. H ≤ 16.
void hc_post_dims(float* xh, int64_t D, int H, const float* post, const float* comb, const float* out, const float* out2,
                  int d0, int d1);
// y[d] = Σ_h pre[h]·xh[h][d] (from 0.f, h ascending) for d in [d0, d1)
void hc_premix_dims(const float* xh, int64_t D, int H, const float* pre, float* y, int d0, int d1);
// hc_premix_dims of the whole row [0, D); returns sum_sq(y, D) (ops.h), in the same pass when D is a multiple of 16:
// the groups of y are squared from the registers they were computed in, added in sum_sq's order (the bits of the two
// calls)
float hc_premix_sum_sq(const float* xh, int64_t D, int H, const float* pre, float* y);
// hc_post_dims, then hc_premix_dims of the updated streams with `pre` into y, in one pass: the streams' new values
// are mixed from the registers they were computed in instead of from a second read of the residual (the same
// products and sums on the same floats: the bits of the two calls). y must not overlap xh.
void hc_post_premix_dims(float* xh, int64_t D, int H, const float* post, const float* comb, const float* out,
                         const float* out2, const float* pre, float* y, int d0, int d1);
// hc_post_premix_dims' y alone (the same bits): the pre-mix the streams would have after the update; the streams stay
// as they are.
void hc_post_premix_peek_dims(const float* xh, int64_t D, int H, const float* post, const float* comb, const float* out,
                              const float* out2, const float* pre, float* y, int d0, int d1);

// Sinkhorn normalisation of the H × H mixing matrix (row-major comb[j·H + k], in place): one column normalisation,
// then (iters − 1) × (row, column) normalisations, each element divided by (its row / column sum + eps), the sums
// taken in index order — the scalar loops of Dsv4Model::hc_mix. H == 4 runs on xmm (4 divps per pass instead of 16
// divss: 39 passes per sub-layer on node thread 0, the thread every layer waits for); other H: the scalar loops.
void hc_sinkhorn(float* comb, int H, int iters, float eps);

}  // namespace xeno
