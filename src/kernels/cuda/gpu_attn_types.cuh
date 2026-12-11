// GpuAttn: weight formats, entry layouts and the launch values of the step graphs, shared by the host code and the
// kernels (no kernels here).
#pragma once
#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>

#include "kernels/cuda/gpu_attn.h"

namespace xeno::attn_cuda {

// ---- weight formats and state entries (the CPU's layouts)
constexpr int kSlot = 640;       // window ring slot (kv41w entry 528 B)
constexpr int kCompBytes = 288;  // kv41c entry (D = 512)
constexpr int kIdxGroup = 16, kIdxGroupBytes = 1088;
constexpr size_t kE8Chunk = 2048;  // 128 K x 16 rows of fp8
constexpr int kGemvRows = 8;       // rows per GEMV launch (the kernels' largest NT)

__host__ __device__ inline size_t e8s_panel_bytes(int nch) { return kE8Chunk * nch + ((nch * 4 + 63) / 64) * 64; }
constexpr size_t kBF16Chunk = 4096;  // 128 K x 16 rows of bf16: vector v = K (2v, 2v + 1), row r at bytes 4r .. 4r + 3
// weight formats of a matrix on the device
enum { kWE8S = 0, kWBF16 = 1, kWQ5K = 2, kWQ8B = 3, kWQ6K = 4 };
// GGUF Q5_K panels: 16 nibble vectors + 32 mask words per 128 K, 256 B of scales per 256 K
constexpr size_t kQ5KChunk = 1280;
// GGUF Q8_0 panels: 32 vectors of u8 = q + 128, fp16 scales [4 blocks][16 rows]
constexpr size_t kQ8BChunk = 2176;
// GGUF Q6_K panels: 16 nibble vectors, 8 vectors of high bits, int8 scales [8 groups][16 rows]
constexpr size_t kQ6KChunk = 1664;
// a panel's 128 K: its chunks lead the panel, in K order
__host__ __device__ inline size_t p16_chunk_bytes(int wf) {
  return wf == kWBF16  ? kBF16Chunk
         : wf == kWQ5K ? kQ5KChunk
         : wf == kWQ8B ? kQ8BChunk
         : wf == kWQ6K ? kQ6KChunk
                       : kE8Chunk;
}
__host__ __device__ inline size_t p16_panel_bytes(int wf, int nch) {
  return wf == kWBF16  ? kBF16Chunk * nch
         : wf == kWQ5K ? kQ5KChunk * nch + (size_t)256 * ((nch + 1) / 2)
         : wf == kWQ8B ? kQ8BChunk * nch
         : wf == kWQ6K ? kQ6KChunk * nch + (size_t)32 * ((nch + 1) / 2)
                       : e8s_panel_bytes(nch);
}

// The launch values of a step graph (GpuAttn::run_layer): what the graph's kernels read from device memory instead of
// their by-value arguments — the call's position and number, the addresses of the conversation's state of the call's
// layer and the layer's weights. One graph serves every conversation slot and every layer of a kind
// (GpuAttn::Impl::layer_kind).
constexpr int kDynMats = 24;  // a layer's matrices (DMat::wi): wq_a .. wo_b, then wo_a's groups
struct DynLayer {
  const uint8_t* w[kDynMats];
  const float *q_norm, *kv_norm, *c_norm, *k_norm, *sink;
  const __nv_bfloat16* wk;
};
struct alignas(16) Dyn {
  int pos, pad;
  int64_t rope_lo;
  unsigned seq, pad2;
  // the layer's window ring, its record, its own compressed cache / index keys; its kv source's
  uint8_t *ring, *rec_ring, *comp, *icomp;
  uint8_t *ks_comp, *ks_icomp;
  float *st_kv, *st_sc, *rec_kv, *rec_sc, *rec_ckv, *rec_csc;  // compressor state and the step's record of it
  float *rope, *rope_c;  // the forward's RoPE rows: the layer's table, the compressed one
  int32_t *sel, *nsel;   // the forward's selections
  uint32_t* cmask;
  uint8_t* call;
  int32_t* clist;
  DynLayer lw;
};
// launch values of a step graph: blocks of a ring in mapped host memory (wait_go copies the next one to the device)
constexpr int kDynRing = 64;

// matrices per GEMV launch
constexpr int kMaxJobs = 16;
// a launch's job whose rows are the attention queries [T][H][D] (q_post's work in the kernel's stores): bf16, RoPE on
// the last R dims of every head at position pos + row (graphs: pos, rope, rope_lo from dyn)
struct QEpi {
  __nv_bfloat16* out;  // null: no such job
  const float* rope;
  int64_t rope_lo;
  int job, pos, D, R;
  const Dyn* dyn;
};

// a recorded layer's state that a rollback restores (rollback_k)
struct RbLayer {
  uint8_t* ring;
  const uint8_t* rec_ring;
  float *st_kv, *st_sc;
  const float *rec_kv, *rec_sc, *rec_ckv, *rec_csc;
  int pos, T, ratio, kv;  // kv: a kv source (its state goes back)
};

// attention kernels: entries per tile, head dim and its shared-memory row (bf16), entries per decode partial
constexpr int kAE = 32;                   // entries per tile
constexpr int kAD = 512, kALD = kAD + 8;  // head dim, smem row (bf16)
constexpr int kAttnChunk = 32;            // decode / verify: entries per partial

}  // namespace xeno::attn_cuda
