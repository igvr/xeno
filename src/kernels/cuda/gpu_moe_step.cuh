// GpuMoe: the kernels of decode / verify steps (up to kMaxExactTok rows: one or two token groups). Included by
// gpu_moe_step.cu only.
#pragma once
#include "kernels/cuda/gpu_moe_gemv.cuh"

namespace xeno::moe_cuda {
namespace {

// up projections and the activation: grid (inter/16/kWarps, ks_up, njobs). part layout:
// [job][ks][gate/up][kMaxTok][inter]; cnt = [job][inter/16/kWarps] tickets
template <int NT>
__global__ void __launch_bounds__(32 * kWarps)
    moe_up(const Params* __restrict__ P, const float* __restrict__ x, float* __restrict__ part, float* __restrict__ h,
           int dim, int inter, float limit, unsigned int* __restrict__ cnt) {
  extern __shared__ float xs[];
  const int job = blockIdx.z, ks = blockIdx.y;
  const int panel = blockIdx.x * kWarps + (threadIdx.x >> 5);
  if (job >= P->njobs) return;  // whole block: every warp of a block shares its job
  const Job& J = P->jobs[job];
  const int nch = dim / 128, per = (nch + P->ks_up - 1) / P->ks_up;
  const int c0 = ks * per, c1 = min(nch, c0 + per);
  const int ldx = per * 128;
  const float* xr = xs;
  if (NT == 1)
    xr = x + (size_t)J.tok[0] * dim + c0 * 128;  // one row: read it where it is (L1 hits), no staging
  else
    stage_rows(xs, ldx, J.ntok, c0, c1, [&](int t) { return x + (size_t)J.tok[t] * dim; });
  if (panel * 16 < inter)
    up_panel<NT>(J, nch, c0, c1, xr, ldx, part + (size_t)job * P->ks_up * 2 * kMaxTok * inter, ks, panel, inter);
  up_act_last(J, P->ks_up, part + (size_t)job * P->ks_up * 2 * kMaxTok * inter, h + (size_t)job * kMaxTok * inter,
              inter, limit, cnt + (size_t)job * gridDim.x + blockIdx.x);
}

// down projection, decode groups: grid (dim/16/kWarps, ks_down, njobs) — one block set per job, so a step's warps grow
// with its distinct experts (a job loop inside one block set leaves the device too few warps to use its memory
// bandwidth). Partials: ypart[(ks · kMaxJobs + job)][token][dim], written for the job's own tokens only; moe_combine
// adds them in (job, ks) order and skips the jobs without the token. Jobs are in slot order (enqueue), so every
// token's sum runs over its own experts in slot order — independent of which other tokens share the step
// (speculative decoding's exactness rule, test_step_size).
template <int NT>
__global__ void __launch_bounds__(32 * kWarps)
    moe_down(const Params* __restrict__ P, const float* __restrict__ h, float* __restrict__ ypart, int dim, int inter) {
  extern __shared__ float xs[];
  const int ks = blockIdx.y, j = blockIdx.z;
  const int panel = blockIdx.x * kWarps + (threadIdx.x >> 5);
  if (j >= P->njobs) return;
  const Job& J = P->jobs[j];
  const int nch = inter / 128, per = (nch + P->ks_down - 1) / P->ks_down;
  const int c0 = ks * per, c1 = min(nch, c0 + per);
  const int ldx = per * 128;
  const float* xr = xs;
  if (NT == 1)
    xr = h + ((size_t)j * kMaxTok) * inter + c0 * 128;
  else
    stage_rows(xs, ldx, J.ntok, c0, c1, [&](int t) { return h + ((size_t)j * kMaxTok + t) * inter; });
  if (panel * 16 >= dim) return;
  float a1[4][NT];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int t = 0; t < NT; ++t) a1[i][t] = 0.f;
  const uint8_t* pan = J.w2 + panel_bytes(J.fmt, nch) * panel;
  panel_dot<NT>(pan, J.fmt, nch, c0, c1, J.ntok, xr, ldx, a1);
  reduce_rows<NT>(a1);
  const int lane = threadIdx.x & 31;
  if (lane < 4) {
    float* yp = ypart + ((size_t)(ks * kMaxJobs + j) * kMaxTok) * dim + panel * 16 + lane * 4;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      if (t >= J.ntok) break;
      *reinterpret_cast<float4*>(yp + (size_t)(J.tok[t] - P->t0) * dim) =
          make_float4(a1[0][t], a1[1][t], a1[2][t], a1[3][t]);
    }
  }
}

// up projections and the activation: grid as moe_up; xq = the submit's rows as q8_1 blocks [row][dim / 32];
// h[job][t][r] as moe_up makes it from the two sums (no K split in GGUF mode: a sum is one partial)
template <int NT>
__global__ void __launch_bounds__(32 * kWarps) gg_up(const Params* __restrict__ P, const block_q8_1* __restrict__ xq,
                                                     float* __restrict__ h, int dim, int inter, float limit) {
  const int job = blockIdx.z;
  if (job >= P->njobs) return;
  const Job& J = P->jobs[job];
  const size_t rb = gg_row_bytes(J.fmt, dim), rb3 = gg_row_bytes(J.fmt3, dim);
  const int lane = threadIdx.x & 31;
  for (int r = gg_warp0(); r < inter; r += gg_warps()) {
    float gs[NT], us[NT];
    gg_row<NT>(J.fmt, J.w1 + rb * r, dim, xq, dim / QK8_1, J.tok, J.ntok, gs);
    gg_row<NT>(J.fmt3, J.w3 + rb3 * r, dim, xq, dim / QK8_1, J.tok, J.ntok, us);
    if (lane == 0)
      for (int t = 0; t < NT && t < J.ntok; ++t) {
        float g = 0.f, u = 0.f;
        g += gs[t];
        u += us[t];
        if (limit > 0.f) {
          u = fminf(fmaxf(u, -limit), limit);
          g = fminf(g, limit);
        }
        h[((size_t)job * kMaxTok + t) * inter + r] = g / (1.f + __expf(-g)) * u * J.wt[t];
      }
  }
}
// quantize_q8_1 (llama.cpp's quantize.cu, line for line) over a step's h rows [job][kMaxTok][inter], for the rows that
// exist: grid (ceil(inter / 256), kMaxTok, job slots), 256 threads, a warp = one q8_1 block
__global__ void gg_quantize_h(const Params* __restrict__ P, const float* __restrict__ h, block_q8_1* __restrict__ hq,
                              int inter) {
  const int job = blockIdx.z, t = blockIdx.y;
  if (job >= P->njobs || t >= P->jobs[job].ntok) return;
  const int64_t i0 = (int64_t)blockDim.x * blockIdx.x + threadIdx.x;
  if (i0 >= inter) return;
  const int64_t row = (int64_t)job * kMaxTok + t;
  const int64_t i_cont = row * inter + i0;
  const int64_t ib = i_cont / QK8_1;   // block index
  const int64_t iqs = i_cont % QK8_1;  // quant index
  const float xi = h[row * inter + i0];
  float amax = fabsf(xi);
  amax = warp_reduce_max<QK8_1>(amax);
  const float d = amax / 127.0f;
  const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
  const int sum = warp_reduce_sum<QK8_1>((int)q);
  hq[ib].qs[iqs] = q;
  if (iqs > 0) return;
  hq[ib].ds = make_half2(d, d * sum);
}
// down projection: grid as moe_down; hq = the h rows as q8_1 blocks [job][kMaxTok][inter / 32]
template <int NT>
__global__ void __launch_bounds__(32 * kWarps) gg_down(const Params* __restrict__ P, const block_q8_1* __restrict__ hq,
                                                       float* __restrict__ ypart, int dim, int inter) {
  const int j = blockIdx.z;
  if (j >= P->njobs) return;
  const Job& J = P->jobs[j];
  const size_t rb = gg_row_bytes(J.fmt2, inter);
  const int lane = threadIdx.x & 31;
  int rows[NT];
#pragma unroll
  for (int t = 0; t < NT; ++t) rows[t] = j * kMaxTok + t;
  float* yp = ypart + (size_t)j * kMaxTok * dim;
  for (int r = gg_warp0(); r < dim; r += gg_warps()) {
    float a[NT];
    gg_row<NT>(J.fmt2, J.w2 + rb * r, inter, hq, inter / QK8_1, rows, J.ntok, a);
    if (lane == 0)  // (the rows of the job's own tokens: moe_combine reads no others)
      for (int t = 0; t < NT && t < J.ntok; ++t) yp[(size_t)(J.tok[t] - P->t0) * dim + r] = a[t];
  }
}

// A step graph's staging - its groups' Params up to the graph's job slots, then its rows - read from the host's pinned
// buffers through their device views, 16 bytes per thread: a copy node of a step graph starts late on the device, a
// kernel follows the one before it at once (as GpuAttn's rows_in). n0 words from 0, n1 words from word o1 (src), then
// n2 words of rows from xs to word o2.
__global__ void stage_in(const uint4* __restrict__ src, const uint4* __restrict__ xs, uint4* __restrict__ dst, int n0,
                         int o1, int n1, int o2, int n2) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n0)
    dst[i] = src[i];
  else if ((i -= n0) < n1)
    dst[o1 + i] = src[o1 + i];
  else if ((i -= n1) < n2)
    dst[o2 + i] = xs[i];
}

// y[t] = Σ_job Σ_ks ypart[(ks, job)][t] (written to mapped host memory), then the tail job's partials (Params::jtail:
// the first part of a two-part step, which is the last job of the one-part order): grid (dim / (4 · blockDim),
// kMaxTok). The last block to finish (counter, reset by it for the next launch) publishes the group's sequence number
// to the host flag — every block fences its y writes system-wide before counting, the last one fences again before the
// flag.
__global__ void moe_combine(const Params* __restrict__ P, const float* __restrict__ ypart, float* __restrict__ yall,
                            int dim, unsigned int* __restrict__ counter, volatile unsigned int* flag) {
  const int t = blockIdx.y;
  const int d = (blockIdx.x * kCombineThreads + threadIdx.x) * 4;
  if (t < P->T && d < dim) {
    float4 s = make_float4(0, 0, 0, 0);
    const int nj = P->njobs + (P->jtail >= 0 ? 1 : 0), ks_down = P->ks_down;
    for (int i = 0; i < nj; ++i) {
      const int j = i < P->njobs ? i : P->jtail;
      // a job without the token would add an exact +0 (the sum, begun at +0, is never -0: the same bits without it).
      // The tail job holds every row (enqueue_pre)
      if (i < P->njobs && P->jobs[j].pos[t] < 0) continue;
      for (int ks = 0; ks < ks_down; ++ks) {
        float4 v = *reinterpret_cast<const float4*>(ypart + ((size_t)(ks * kMaxJobs + j) * kMaxTok + t) * dim + d);
        s.x += v.x;
        s.y += v.y;
        s.z += v.z;
        s.w += v.w;
      }
    }
    *reinterpret_cast<float4*>(yall + ((size_t)P->t0 + t) * dim + d) = s;
  }
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned int nblk = gridDim.x * gridDim.y;
    if (atomicAdd(counter, 1u) == nblk - 1) {
      *counter = 0;
      __threadfence_system();
      *flag = P->seq;
    }
  }
}

// A GGUF step graph's root (nothing but the quantiser reads its fp32 rows): stage_in's Params (n0 words from 0, n1
// words from word o1) in the first nb blocks, and in the nq blocks per row after them the rows quantised straight from
// xs (mapped host memory, rows of K floats) — gg_quantize's values (quantize_q8_1: one 256-thread block per 256 values
// of a row), with no staged copy of the rows for the quantiser to wait for.
__global__ void stage_quant(const uint4* __restrict__ src, const float* __restrict__ xs, uint4* __restrict__ dst,
                            int n0, int o1, int n1, int nb, int K, int nq, block_q8_1* __restrict__ q) {
  if ((int)blockIdx.x < nb) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n0)
      dst[i] = src[i];
    else if ((i -= n0) < n1)
      dst[o1 + i] = src[o1 + i];
    return;
  }
  const int b = blockIdx.x - nb, row = b / nq, i0 = (b - row * nq) * blockDim.x + threadIdx.x;
  if (i0 >= K) return;
  const size_t ic = (size_t)row * K + i0;
  const float xi = xs[ic];
  float amax = fabsf(xi);
  amax = warp_reduce_max<QK8_1>(amax);
  const float d = amax / 127.0f;
  const int8_t v = amax == 0.0f ? 0 : roundf(xi / d);
  const int sum = warp_reduce_sum<QK8_1>((int)v);
  q[ic / QK8_1].qs[ic % QK8_1] = v;
  if (ic % QK8_1 == 0) q[ic / QK8_1].ds = make_half2(d, d * sum);
}

}  // namespace
}  // namespace xeno::moe_cuda
