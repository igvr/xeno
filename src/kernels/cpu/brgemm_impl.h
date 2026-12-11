// Internals shared by brgemm.cpp (plan, cache) and brgemm_amx.cpp (kernel generator).
#pragma once
#include "kernels/cpu/brgemm_plan.h"
#include <cstddef>
#include <cstdint>

namespace xeno {

// A generated kernel: machine code specialised to the plan (immutable once built, shared by all threads).
struct BrgemmKernel {
  BrgemmPlan p;
  alignas(64) uint8_t palette[64] = {};  // its AMX tile configuration (one for the whole kernel)
  void (*code)(const void* A, const void* B, void* C, void* wsp) = nullptr;
  size_t code_bytes = 0;
  size_t wsp_bytes = 0;  // workspace of the fused copy of B
};

// Generates k.code / k.palette from k.p. false: an operand offset does not fit the kernel's 32-bit displacements.
bool brgemm_amx_prepare(BrgemmKernel& k);
// C (+)= A · B per the plan. Loads the kernel's tile configuration when the thread's current one differs.
void brgemm_amx_run(const BrgemmKernel& k, const void* A, const void* B, float* C);

}  // namespace xeno
