// AMX-BF16 brgemm microkernels (bf16 × bf16 → fp32, Sapphire Rapids / Xeon Max), cached per shape: xeno's port of the
// oneDNN brgemm ukernel (brgemm_plan.h: plan, brgemm_amx.cpp: code generator; bit-identical to it). Used by the
// large-M GEMMs (gemm_large.cpp), prefill / decode attention (attn.cpp) and the indexer (index_bf16.cpp).
#pragma once
#include <cstdint>

namespace xeno {

struct BrgemmKernel;  // opaque (generated code, immutable, shared by all threads)

// C[M][N] (+)= A[M][K] (row-major, stride lda) · B, with B in the VNNI "pack32" layout: element (k, n) at
// ((k/2)·N + n)·2 + k%2 (bf16 pairs along K, ldb = N); C rows at stride ldc. nullptr without AMX or for an unsupported
// shape (odd K).
const BrgemmKernel* brgemm_bf16(int M, int N, int64_t K, int64_t lda, int64_t ldc, bool add_c);
// Run k (loads its hardware context — AMX tile configuration — when it differs from the thread's current one; the
// thread gives it up when it waits: kernels/cpu/gemm_amx.h amx_config).
void brgemm_exec(const BrgemmKernel* k, const void* A, const void* B, float* C);
// AMX-BF16 present and usable (the brgemm runs on this CPU).
bool brgemm_available();
// Debug aid (--perf-map): every kernel generated from here on is appended to perf's JIT map /tmp/perf-<pid>.map,
// named by its shape, so `perf report` resolves samples in the generated code.
void brgemm_perf_map(bool on);

}  // namespace xeno
