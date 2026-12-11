// GpuAttn: the step graphs' control kernels (launch values, the go word, completion flags), the rows' input
// kernel and the reads that bring a layer's matrices into the device's cache ahead of its call.
#pragma once
#include <cuda_runtime.h>

#include "kernels/cuda/gpu_attn_types.cuh"

namespace xeno::attn_cuda {
namespace {

// The first kernel of a step graph, one warp: the graph's launch values (n sections) come from the next block of a
// ring of kDynRing blocks in the host's memory (its device view) — *ring_i: the blocks the graphs before it took — into
// dyn. go: the call may have been launched ahead of its input rows (GpuAttn::prelaunch); it goes on when the host's go
// word has reached the call's number.
__global__ void wait_go(const volatile unsigned* go, Dyn* dyn, unsigned* started, const Dyn* ring, unsigned* ring_i,
                        int n) {
  unsigned i = threadIdx.x ? 0 : *ring_i;
  i = __shfl_sync(0xffffffffu, i, 0);
  const uint4* src = reinterpret_cast<const uint4*>(ring + (size_t)(i % kDynRing) * GpuAttn::kMultiMax);
  uint4* dst = reinterpret_cast<uint4*>(dyn);
  for (int k = threadIdx.x; k < n * (int)(sizeof(Dyn) / 16); k += 32) dst[k] = src[k];
  __syncwarp();
  if (!threadIdx.x) *ring_i = i + 1;
  if (threadIdx.x || !go) return;
  const unsigned want = dyn->seq;
  while ((int)(*go - want) < 0) {
  }
  *started = want;
}
constexpr int kPreRanges = 20;                 // matrices of a layer read ahead (preload_k, side_read_k)
constexpr size_t kSideCap = size_t(56) << 20;  // what the device's cache keeps of matrices read ahead (64 MB of L2)
// The kernel before a call's side read (Impl::side_read): it ends when the call has been let go.
__global__ void wait_phase(const volatile unsigned* phase, unsigned want) {
  while ((int)(*phase - want) < 0) {
  }
}
// A step call's output matrices read into the device's cache beside the call, never further ahead of it than the
// cache holds: the 16-byte words of the ranges in order, every thread moving through them with the others; the first
// gate[0] words at once, up to gate[1] when the call's first input projections have read their matrices (phase[1]),
// up to gate[2] after the second (phase[0]), up to gate[3] after the first output projections (phase[2]), the rest —
// what the device runs behind the call (set_side_extra) — when the last output projection has read its matrix
// (phase[3]).
// A range is one run of n words, or (piece > 0) n words in pieces of `piece` words `stride` words apart: the part of
// every panel a call reads of a matrix it shares.
struct SideArgs {
  const uint4* w[kPreRanges];
  uint32_t n[kPreRanges], piece[kPreRanges], stride[kPreRanges];
  int nr;
  uint32_t gate[4];
  const volatile unsigned* phase;
  unsigned seq;
  unsigned* sink;
};
__global__ void side_read_k(SideArgs a) {
  const uint32_t nthr = gridDim.x * blockDim.x, b0 = blockIdx.x * blockDim.x;
  unsigned s = 0;
  uint32_t base = 0;
  int stage = 0;
  for (int k = 0; k < a.nr; ++k) {
    const uint4* __restrict__ w = a.w[k];
    for (uint32_t b = b0; b < a.n[k];
         b += nthr) {  // (b and the stage are the block's: its threads wait and go together)
      while (stage < 4 && base + b >= a.gate[stage]) {
        // one thread polls the call's word, the others wait at the barrier: a waiting block takes no SM time from
        // the call's kernels
        if (threadIdx.x == 0) {
          const volatile unsigned* ph = a.phase + (stage == 0 ? 1 : stage == 1 ? 0 : stage);
          while ((int)(*ph - a.seq) < 0) {
          }
        }
        __syncthreads();
        ++stage;
      }
      const uint32_t i = b + threadIdx.x;
      if (i < a.n[k]) {
        const uint32_t q = a.piece[k] ? i / a.piece[k] : 0;
        const uint4 v = w[(size_t)q * a.stride[k] + (i - q * a.piece[k])];
        s += v.x ^ v.y ^ v.z ^ v.w;
      }
    }
    base += a.n[k];
  }
  if (s == 0x9e3779b9u) *a.sink = s;  // (the loads have a use)
}
// A layer's projection matrices read ahead of its call (GpuAttn::preload): the 16-byte words of the ranges, in the
// order the call reads them, every thread moving through a range with the others. What has been read is in the device's
// L2 cache when the call's GEMVs ask for it: they do not wait for device memory there.
struct PreArgs {
  const uint4* w[kPreRanges];
  uint32_t n[kPreRanges];
  int nr;
  const volatile unsigned* started;  // the number of the last step call let go (wait_go): a change ends the preload
  unsigned* sink;
};
__global__ void preload_k(PreArgs a) {
  const uint32_t nthr = gridDim.x * blockDim.x, lane = threadIdx.x & 31,
                 w0 = blockIdx.x * blockDim.x + threadIdx.x - lane;
  const unsigned s0 = __shfl_sync(0xffffffffu, lane == 0 ? *a.started : 0u, 0);
  unsigned s = 0;
  for (int k = 0; k < a.nr; ++k) {
    const uint4* __restrict__ w = a.w[k];
    uint32_t it = 0;
    for (uint32_t b = w0; b < a.n[k]; b += nthr, ++it) {  // (the warp's lanes leave the loop together)
      if (it & 1) {
        const unsigned now = __shfl_sync(0xffffffffu, lane == 0 ? *a.started : 0u, 0);
        if (now != s0) return;  // the call has its rows: its kernels read what is left
      }
      const uint32_t i = b + lane;
      if (i < a.n[k]) {
        const uint4 v = w[i];
        s += v.x ^ v.y ^ v.z ^ v.w;
      }
    }
  }
  if (s == 0x9e3779b9u) *a.sink = s;  // (the loads have a use)
}
// A step's input rows read from the host's memory through its device view, one 16-byte word per thread: a copy node of
// a step graph starts late on the device, a kernel follows the one before it at once.
__global__ void rows_in(const uint4* __restrict__ src, int64_t ld, uint4* __restrict__ dst, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[(size_t)blockIdx.y * n + i] = src[(size_t)blockIdx.y * ld + i];
}
__global__ void flag_kernel(volatile unsigned* flag, unsigned seq, const Dyn* dyn) {
  __threadfence_system();
  *flag = dyn ? dyn->seq : seq;
}

}  // namespace
}  // namespace xeno::attn_cuda
