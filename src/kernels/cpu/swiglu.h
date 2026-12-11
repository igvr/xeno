// SwiGLU of the MoE experts: h[r] = silu(min(gate[r], L)) · clamp(up[r], −L, L) · wt, silu(x) = x / (1 + expf(−x)).
//
// Its definition is libm's (std::exp), one call per intermediate value: 7 experts × 2304 rows = 16 128 calls per
// token and layer on DeepSeek-V4.1-Flash, in decode, verify steps and prefill alike.
//
// expf8: glibc's expf for 8 floats at once, bit for bit. The algorithm is ARM optimized-routines' (x·32/ln2 = k + r,
// a 32-entry table of 2^(i/32), a cubic in r, all in double); expf8 evaluates it as glibc's x86-64 FMA build does
// (the product folded into the shift add and into r, three fma for the polynomial), as read off libm.so.6 of
// glibc 2.44. tests/test_hc_ops.cpp sweeps the float range against std::exp; inputs outside the main path (|x| ≥ 88,
// inf, NaN) go to std::exp itself. On a libm with another expf the engine's SwiGLU is this kernel's, not libm's:
// deterministic across machines.
#pragma once
#include <cstdint>

namespace xeno {

// h[r] for r in [0, n); limit ≤ 0: no clamps. gate / up / h may be unaligned; h must not overlap gate / up.
void swiglu_row(const float* gate, const float* up, int n, float limit, float wt, float* h);
// the scalar definition (libm)
void swiglu_row_ref(const float* gate, const float* up, int n, float limit, float wt, float* h);
// y[i] = expf(x[i]) with expf8 (exposed for the test)
void expf_rows(const float* x, int n, float* y);

}  // namespace xeno
