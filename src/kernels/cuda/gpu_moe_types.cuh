// GpuMoe: constants, job layouts and size helpers shared by the host code and the kernels (no kernels here).
#pragma once
#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>

#include "kernels/cuda/ggml/ggml_shim.cuh"
#include "kernels/cuda/gpu_moe.h"

namespace xeno::moe_cuda {

constexpr int kF4 = 0, kE8S = 10;  // WFmt values
constexpr int kMaxTok = GpuMoe::kMaxTok;
constexpr int kMaxJobs = GpuMoe::kMaxJobs;
constexpr int kMaxExactTok = GpuMoe::kMaxExactTok;
constexpr int kWarps = 4;                       // warps per block (each warp owns one panel)
constexpr int kFlatMax = 128, kGroupsMax = 32;  // multi-group (prefill) batches: jobs / token groups per launch set
constexpr size_t kF4Chunk = 16 * 64 + 64, kE8Chunk = 32 * 64;

struct Job {
  const uint8_t* w1;
  const uint8_t* w3;
  const uint8_t* w2;
  int fmt, ntok;
  int fmt2, fmt3;    // w2's and w3's formats (GGUF experts: a type per matrix; else fmt)
  int tok[kMaxTok];  // job-local index -> token
  int pos[kMaxTok];  // token -> job-local index (-1 = not in this job)
  float wt[kMaxTok];
};

struct alignas(64) Params {  // one group of <= kMaxTok tokens [t0, t0 + T)
  int njobs, T, t0, ks_up, ks_down;
  unsigned seq;  // published to the host flag by the last group's combine kernel
  int jtail;     // a job slot of the partials whose sums moe_combine adds after the njobs jobs' (-1: none)
  Job jobs[kMaxJobs];
};

// ---- GGUF experts (Config::gguf): a matrix is ggml's rows as the file has them (the pack's panels unpacked at
// upload), the arithmetic llama.cpp's (kernels/cuda/ggml: vec_dot_*_q8_1 on activations quantised by its quantize_q8_1,
// its dequantize_* for the tensor-core path). Formats: the WFmt values of the GGUF types.
constexpr int kIQ2XXS = 12, kIQ2XS = 13, kIQ2S = 14, kIQ3XXS = 15, kQ5K = 16, kQ8B = 17, kIQ1S = 18, kQ2K = 19,
              kQ6K = 20;
__host__ __device__ constexpr bool fmt_gg(int f) { return f >= kIQ2XXS && f <= kQ6K; }
__host__ __device__ inline size_t gg_row_bytes(int f, int K) {
  switch (f) {
    case kIQ2XXS:
      return (size_t)K / QK_K * sizeof(block_iq2_xxs);
    case kIQ2XS:
      return (size_t)K / QK_K * sizeof(block_iq2_xs);
    case kIQ2S:
      return (size_t)K / QK_K * sizeof(block_iq2_s);
    case kIQ3XXS:
      return (size_t)K / QK_K * sizeof(block_iq3_xxs);
    case kQ5K:
      return (size_t)K / QK_K * sizeof(block_q5_K);
    case kIQ1S:
      return (size_t)K / QK_K * sizeof(block_iq1_s);
    case kQ2K:
      return (size_t)K / QK_K * sizeof(block_q2_K);
    case kQ6K:
      return (size_t)K / QK_K * sizeof(block_q6_K);
    default:
      return (size_t)K / QK8_0 * sizeof(block_q8_0);
  }
}
__host__ __device__ inline size_t panel_bytes(int fmt, int nch) {
  if (fmt_gg(fmt)) return 16 * gg_row_bytes(fmt, nch * 128);  // GGUF rows: 16 of them
  if (fmt == kF4) return kF4Chunk * nch;
  return kE8Chunk * nch + ((nch * 4 + 63) / 64) * 64;  // E8S
}
// shared memory a block needs for its staged rows: nt rows of per·128 floats
__host__ __device__ inline size_t stage_bytes(int nt, int per) { return (size_t)nt * per * 128 * 4; }

// multi-group (prefill) batches: one launch per phase for many token groups. Flat job f ↔ (group, job) via refs.
struct Ref {
  int g, j;
};

// Multi-group submits, expert-major: a job is an expert with all its rows of the submit (rows a0 .. a0 + n - 1 of a
// launch's row lists), so its weights are read once, not once per token group. The jobs are in slot order (an expert
// with more rows than a launch holds is a job in each of several launches).
struct EJob {
  const uint8_t *w1, *w3, *w2;
  int fmt, fmt2, fmt3, a0, n;
};
constexpr int kRowsE = (kMaxJobs > kFlatMax ? kMaxJobs : kFlatMax) * kMaxTok;  // rows of one launch (d_h, d_hq)
// h_ej: the jobs of up to n_slots experts with `rows` rows (an expert per slot, cut where a launch ends), then the rows
inline size_t ej_job_bytes(int n_slots, size_t rows) {
  return (((size_t)n_slots + rows / kRowsE + 1) * sizeof(EJob) + 15) / 16 * 16;
}
inline size_t ej_bytes(int n_slots, size_t rows) { return ej_job_bytes(n_slots, rows) + rows * 9; }

// GGUF panels of the CPU's layout (kernels/cpu/gguf_quants.h): bytes of a panel of nch 128-K chunks
__host__ __device__ inline size_t gguf_panel_bytes(int f, int nch) {
  const size_t ch = f == kIQ2XXS   ? 512
                    : f == kIQ2XS  ? 576
                    : f == kIQ2S   ? 640
                    : f == kIQ3XXS ? 768
                    : f == kQ5K    ? 1280
                    : f == kIQ1S   ? 384
                    : f == kQ2K    ? 640
                    : f == kQ6K    ? 1664
                                   : 2176;
  const size_t tail = f == kQ8B ? 0 : (size_t)((nch + 1) / 2) * (f == kQ5K ? 256 : f == kQ2K ? 64 : 32);
  return ch * nch + tail;
}
// k_gguf_panels_to_rows: rows per pass (0: the panel does not fit in smem bytes) and the shared memory of a pass
__host__ __device__ inline int gg_conv_rows(size_t pb, size_t smem) {
  const size_t rowb = pb / 16;
  if (pb + 16 + rowb > smem) return 0;
  const size_t r = (smem - pb - 16) / rowb;
  return r < 16 ? (int)r : 16;
}
__host__ __device__ inline size_t gg_conv_smem(size_t pb, int rp) { return pb + 16 + (size_t)rp * (pb / 16); }

constexpr int kCombineThreads = 64;  // moe_combine's block

// ---- streamed CEEPUQ / F4I experts
struct CeepuqSliceD {
  const uint8_t* rec;  // device copy of a node slice record
  int strip0, nstrips;
};
constexpr int kCeepuqMaxSlices = 16;
struct CeepuqMatD {
  CeepuqSliceD s[kCeepuqMaxSlices];
  int ns, N, Kd;
};
constexpr int kGfBytes = 256 + 512;  // GF(2^8) log [256] and exp [510] tables
constexpr int kF4I = 9;  // WFmt::F4I

// a matrix of k_xmm: its int8 codes, row and column-block scales (F4: plain-scale strips), its output rows
struct XmmMat {
  const int8_t *p1, *p2;  // p2: null without s256 tables (F4: null)
  const float *rsf, *csf;
  const uint8_t *fw, *fe;  // F4: plain-scale strips, their rows' e8m0 bytes [N][Kd / 32]
  float* Y;
};

}  // namespace xeno::moe_cuda
