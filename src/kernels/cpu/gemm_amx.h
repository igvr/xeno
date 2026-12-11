// AMX-BF16 GEMM over P16 packed weights (prefill / large-M paths). Sapphire Rapids and later.
#pragma once
#include "kernels/cpu/formats.h"

namespace xeno {

bool amx_available();  // CPUID + Linux permission (call once per process before use)
bool amx_int8_available();  // AMX-INT8 as well (Sapphire Rapids and later have both)

// The AMX kernels' tile configuration: a kernel takes its one with amx_config (64 bytes, ldtilecfg's layout; loaded
// only when the thread does not hold it already). The configuration stays for the thread's next kernel call; the
// thread releases it when it waits or its pool job ends (core/wait.h amx_release). A kernel zeroes or loads every
// tile it reads.
void amx_config(const void* cfg);

// FP8 (E8S) GEMV for 1..16 rows on AMX-BF16 (gemv_e8_amx.cpp): y[m][row] (+)= W[row, chunks c0..c1) · h[m]
// for panels [p0, p1); h: the step's bf16 activation rows, row stride Kp elements. Bit-identical to the AVX-512 fp8
// GEMV (gemv_avx512.cpp defines the arithmetic); the caller holds the E8Mxcsr scope. Needs amx_available().
void gemv_e8_amx(const PackedMat& W, const uint16_t* h, int64_t Kp, int M, float* y, int64_t ldy, int p0, int p1,
                 bool accumulate, int c0, int c1);

// Dequantise one 16-row panel of W into the bf16 VNNI layout used by AMX B tiles and the brgemm ("pack32"):
// element (k, n) at out[((k/2)*ldb + n0 + n)*2 + k%2], n in [0,16). ldb = 16, n0 = 0 gives out[Kp/32][16][32].
// Uses AVX-512 only (safe on CPUs without AMX).
void amx_dequant_panel(const PackedMat& W, int panel, uint16_t* out, int ldb = 16, int n0 = 0);

// Large-M GEMM backend for gemv(): the AMX-BF16 brgemm (brgemm.h) over dequantised panel groups.
// Y[m][row] (+)= W[row,:] · A[m,:] for rows in panels [p0, p1), m in [0, M). A: bf16 activations, row-major with
// stride lda (elements), K padded to W.Kp with zeros.
bool gemm_large_m_available();
// the prefill chunk when none is given: 512 where gemm_large_m runs (the routed experts then see >= 8 tokens: AMX
// GEMMs), else 256
inline int default_prefill_chunk() { return gemm_large_m_available() ? 512 : 256; }
// panels per B block of gemm_large_m (it dequantises that many at once and multiplies them by every row of the call):
// callers that cut a matrix into calls keep to multiples of it from panel 0
int gemm_large_group_panels(int64_t K);
// panels the last block of a gemm_large_m call takes beyond that (a short tail is dear in a block of its own)
int gemm_large_tail_panels(int64_t K);
void gemm_large_m(const PackedMat& W, const uint16_t* A, int64_t lda, int M, float* Y, int64_t ldy, int p0, int p1,
                  bool accumulate);
// While one lives, the calling thread's gemm_large_m calls of a single block (p1 - p0 <= group + tail panels) keep
// the dequantised block: the next such call for the same (owner, W, p0, p1) multiplies without dequantising. For
// calls that cut a block's rows into several. owner: a value from gemm_large_keep_owner(), one per set of weights
// whose bytes do not change while it is used (a loaded model): a block is never taken for another owner's.
uint64_t gemm_large_keep_owner();
struct GemmLargeKeep {
  explicit GemmLargeKeep(uint64_t owner);
  ~GemmLargeKeep();
  GemmLargeKeep(const GemmLargeKeep&) = delete;
  GemmLargeKeep& operator=(const GemmLargeKeep&) = delete;
 private:
  uint64_t prev_;
};

// Gate and up projections of an MoE expert in one pass: per group of up to 4 panels, W1's and W3's panels are
// dequantised side by side into one B block and multiplied by A in one brgemm call (N = 2 × group rows: A is read once
// for both, half the calls), and epi gets the fp32 results straight from the C block: token rows [m0, m0 + mb),
// columns [0, nvalid) = W1 rows row0 .. row0 + nvalid, columns [ncols, ncols + nvalid) = the same W3 rows (ldc floats
// per token row). W1 and W3: same shape. Panels [p0, p1).
using GateUpEpilogue = void (*)(void* ctx, int m0, int mb, int64_t row0, int nvalid, const float* C, int ldc, int ncols);
void gemm_large_m_gateup(const PackedMat& W1, const PackedMat& W3, const uint16_t* A, int64_t lda, int M, int p0, int p1,
                         GateUpEpilogue epi, void* ctx);

}  // namespace xeno
