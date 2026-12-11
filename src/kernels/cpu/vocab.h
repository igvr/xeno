// Vocabulary-sized vector primitives (AVX-512) for sampling and drafting: argmax, shifted exp, exact cumulative scans
// and the power-of-two "ladder" that locates a top-p / top-k cut-off without sorting the whole vocabulary.
//
// Why: logits are 130–250 K floats per position, and the sampler and the drafters pass over them several times per
// speculative step: as scalar libm / std::max_element loops (and a full sort for top-p) that is more than the
// bandwidth-bound model step itself on the target. These kernels keep every one of those passes at O(V / 16) vector
// operations; the model code runs them per thread over the vocabulary slice the thread's head GEMV just produced.
#pragma once
#include <cstdint>

namespace xeno {

// index of the first maximal element of x[0..n) (ties → lowest index, like std::max_element). n ≥ 1.
int argmax_f32(const float* x, int n);
float max_f32(const float* x, int n);
// x[i] = exp((x[i] - mx) * inv_t) in place; returns Σ x[i] accumulated in double (2 ulp exp, see ops.h exp512)
double exp_shift_inplace(float* x, int n, float mx, float inv_t);
// the same into out[0..n) (x untouched; out may be x)
double exp_shift_to(const float* x, int n, float mx, float inv_t, float* out);
// Σ exp((x[i] - mx) * inv_t) in double, x untouched (the same exp as exp_shift_inplace)
double exp_shift_sum(const float* x, int n, float mx, float inv_t);
double sum_f64(const float* x, int n);  // Σ in double
// out[i] = (float)((double)x[i] / tot)  (the sampler's rounding), masked by x[i] >= floor (else 0)
void div_f64_masked(const float* x, int n, double tot, float floor, float* out);
// out[i] = max(0, ps · p - q): p = div_f64_masked's value of x[i] (tot, floor), q = (float)((double)qw[i] / qtot) (qw
// null: 0) — the speculative residual from the two distributions' weights, with the bits of the normalised rows'
// difference (ps = 1: token verification; block verification weighs p by the kept prefix's probability)
void residual_f64(const float* x, int n, double tot, float floor, const float* qw, double qtot, float* out, float ps = 1.f);
// Cumulative scan in index order (double, non-zero entries only): returns the first i with Σ_{j≤i} p[j] >= r,
// or -1 when the sum never reaches r (acc then holds the total; last = index of the last non-zero entry, or -1).
int scan_first_ge(const float* p, int n, double r, double& acc, int& last);
// Masses (fp32 lanes, decision quality only) and counts of {i : x[i] >= floor && x[i] >= tau[j]} for nt thresholds in
// one pass. tau descending. mass / cnt may be null when not needed.
void ladder_pass(const float* x, int n, float floor, const float* tau, int nt, double* mass, int64_t* cnt);
// Exact pass: indices of {i : floor <= x[i], lo <= x[i] < hi} appended to idx (returns their count), and the exact
// double mass / count of {i : x[i] >= floor, x[i] >= hi}. idx must have room for n entries.
int boundary_pass(const float* x, int n, float floor, float lo, float hi, int32_t* idx, double& mass_hi, int64_t& cnt_hi);

}  // namespace xeno
