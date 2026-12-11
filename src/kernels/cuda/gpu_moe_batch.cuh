// GpuMoe: the GEMV-path kernels of multi-group (prefill) submits: per-group batches of the P16 formats,
// expert-major jobs of the GGUF formats, the combine and the completion flag. Included by gpu_moe_prefill.cu only.
#pragma once
#include "kernels/cuda/gpu_moe_gemv.cuh"

namespace xeno::moe_cuda {
namespace {

template <int NT>
__global__ void __launch_bounds__(32 * kWarps)
    moe_up_b(const Params* __restrict__ PP, const Ref* __restrict__ refs, int nflat, const float* __restrict__ x,
             float* __restrict__ part, float* __restrict__ h, int dim, int inter, float limit,
             unsigned int* __restrict__ cnt) {
  extern __shared__ float xs[];
  const int f = blockIdx.z, ks = blockIdx.y;
  const int panel = blockIdx.x * kWarps + (threadIdx.x >> 5);
  if (f >= nflat) return;
  const Params& P = PP[refs[f].g];
  const Job& J = P.jobs[refs[f].j];
  const int nch = dim / 128, per = (nch + P.ks_up - 1) / P.ks_up;
  const int c0 = ks * per, c1 = min(nch, c0 + per);
  const int ldx = per * 128;
  const float* xr = xs;
  if (NT == 1)
    xr = x + (size_t)J.tok[0] * dim + c0 * 128;  // one row: read it where it is (L1 hits), no staging
  else
    stage_rows(xs, ldx, J.ntok, c0, c1, [&](int t) { return x + (size_t)J.tok[t] * dim; });
  if (panel * 16 < inter)
    up_panel<NT>(J, nch, c0, c1, xr, ldx, part + (size_t)f * P.ks_up * 2 * kMaxTok * inter, ks, panel, inter);
  up_act_last(J, P.ks_up, part + (size_t)f * P.ks_up * 2 * kMaxTok * inter, h + (size_t)f * kMaxTok * inter, inter,
              limit, cnt + (size_t)f * gridDim.x + blockIdx.x);
}

// grid (dim/16/kWarps, ks_down, groups in batch); gbase[gl] = first flat job of local group gl. A row no job holds is
// not written (its partials would be exact zeros; moe_combine_b skips it)
template <int NT>
__global__ void __launch_bounds__(32 * kWarps)
    moe_down_b(const Params* __restrict__ PP, int g0, const int* __restrict__ gbase, const float* __restrict__ h,
               float* __restrict__ ypart, int dim, int inter) {
  extern __shared__ float xs[];
  const int ks = blockIdx.y, gl = blockIdx.z;
  const int panel = blockIdx.x * kWarps + (threadIdx.x >> 5);
  const bool active = panel * 16 < dim;  // every thread stays for the block-wide staging
  const Params& P = PP[g0 + gl];
  if (P.njobs == 0) return;
  unsigned rows = 0;  // (bit t: row t0 + t has a job)
  const int nch = inter / 128, per = (nch + P.ks_down - 1) / P.ks_down;
  const int c0 = ks * per, c1 = min(nch, c0 + per);
  const int ldx = per * 128;
  float acc[4][NT];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[i][t] = 0.f;
  for (int f = gbase[gl]; f < gbase[gl + 1]; ++f) {
    const Job& J = P.jobs[f - gbase[gl]];
    __syncthreads();  // every warp is done with the previous job's rows
    stage_rows(xs, ldx, J.ntok, c0, c1, [&](int t) { return h + ((size_t)f * kMaxTok + t) * inter; });
    if (!active) continue;
    const uint8_t* pan = J.w2 + panel_bytes(J.fmt, nch) * panel;
    float a1[4][NT];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int t = 0; t < NT; ++t) a1[i][t] = 0.f;
    panel_dot<NT>(pan, J.fmt, nch, c0, c1, J.ntok, xs, ldx, a1);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      if (t >= J.ntok) break;
      const int tok = J.tok[t] - P.t0;
      rows |= 1u << tok;
#pragma unroll
      for (int tt = 0; tt < NT; ++tt)
        if (tt == tok)
#pragma unroll
          for (int i = 0; i < 4; ++i) acc[i][tt] += a1[i][t];
    }
  }
  if (!active) return;
  reduce_rows<NT>(acc);
  const int lane = threadIdx.x & 31;
  if (lane < 4)
    for (int t = 0; t < NT && t < P.T; ++t)
      if ((rows >> t) & 1)
        *reinterpret_cast<float4*>(ypart + (((size_t)gl * 4 + ks) * kMaxTok + t) * dim + panel * 16 + lane * 4) =
            make_float4(acc[0][t], acc[1][t], acc[2][t], acc[3][t]);
}

// one block per local group: y rows of the group = base (the large-M experts' sums, or null) + base2 (the last large-M
// expert's, when it holds every row in order: its sums are added here, not into base; or null) + Σ_ks ypart (group gl's
// partials at rows gl · gsk · kMaxTok: gsk 4 = room for ks_down 4).
// The rows no job of the group holds have no partials (moe_down_b / gg_down_e do not write them). Their partials would
// be exact +0s, and base is +0 or a sum begun at +0 (never -0; FTZ, and a NaN result is canonical), so leaving them out
// gives the same bits.
__global__ void moe_combine_b(const Params* __restrict__ PP, int g0, const float* __restrict__ ypart,
                              float* __restrict__ yall, int dim, const float* __restrict__ base,
                              const float* __restrict__ base2, float* __restrict__ yall2, int gsk) {
  const int gl = blockIdx.x;
  const Params& P = PP[g0 + gl];
  const int n = P.T * dim;
  float* y = yall + (size_t)P.t0 * dim;
  __shared__ unsigned rows_s;
  if (threadIdx.x == 0) rows_s = 0;
  __syncthreads();
  if (threadIdx.x < P.njobs) {
    const Job& J = P.jobs[threadIdx.x];
    unsigned m = 0;
    for (int t = 0; t < J.ntok; ++t) m |= 1u << (J.tok[t] - P.t0);
    atomicOr(&rows_s, m);
  }
  __syncthreads();
  const unsigned rows = rows_s;
  for (int i = threadIdx.x * 4; i < n; i += blockDim.x * 4) {
    int t = i / dim, d = i % dim;
    float4 sum = base ? *reinterpret_cast<const float4*>(base + (size_t)P.t0 * dim + i) : make_float4(0, 0, 0, 0);
    if (base2) {
      const float4 v = *reinterpret_cast<const float4*>(base2 + (size_t)P.t0 * dim + i);
      sum.x += v.x;
      sum.y += v.y;
      sum.z += v.z;
      sum.w += v.w;
    }
    for (int ks = 0; ks < ((rows >> t) & 1 ? P.ks_down : 0); ++ks) {
      float4 v = *reinterpret_cast<const float4*>(ypart + (((size_t)gl * gsk + ks) * kMaxTok + t) * dim + d);
      sum.x += v.x;
      sum.y += v.y;
      sum.z += v.z;
      sum.w += v.w;
    }
    *reinterpret_cast<float4*>(y + i) = sum;
    if (yall2) *reinterpret_cast<float4*>(yall2 + (size_t)P.t0 * dim + i) = sum;  // GpuMoe::add_mirror
  }
  __threadfence_system();
}

__global__ void moe_flag(volatile unsigned int* flag, unsigned int seq) {
  __threadfence_system();
  *flag = seq;
}

// up projections and the activation of every row of the jobs: grid (inter / 16 / kWarps, 4, jobs); h[a][inter] (a = the
// row's place in the lists); tok[a] = its token, wt[a] its weight. A row's sums and h are the ones gg_up makes for it.
__global__ void __launch_bounds__(32 * kWarps)
    gg_up_e(const EJob* __restrict__ jobs, const int* __restrict__ tok, const float* __restrict__ wt,
            const block_q8_1* __restrict__ xq, float* __restrict__ h, int dim, int inter, float limit) {
  const EJob& J = jobs[blockIdx.z];
  const size_t rb = gg_row_bytes(J.fmt, dim), rb3 = gg_row_bytes(J.fmt3, dim);
  const int lane = threadIdx.x & 31;
  for (int r = gg_warp0(); r < inter; r += gg_warps())
    for (int b = 0; b < J.n; b += kMaxTok) {
      const int a = J.a0 + b, nt = min(kMaxTok, J.n - b);
      float gs[kMaxTok], us[kMaxTok];
      gg_row<kMaxTok>(J.fmt, J.w1 + rb * r, dim, xq, dim / QK8_1, tok + a, nt, gs);
      gg_row<kMaxTok>(J.fmt3, J.w3 + rb3 * r, dim, xq, dim / QK8_1, tok + a, nt, us);
      if (lane == 0)
        for (int t = 0; t < nt; ++t) {
          float g = 0.f, u = 0.f;
          g += gs[t];
          u += us[t];
          if (limit > 0.f) {
            u = fminf(fmaxf(u, -limit), limit);
            g = fminf(g, limit);
          }
          h[(size_t)(a + t) * inter + r] = g / (1.f + __expf(-g)) * u * wt[a + t];
        }
    }
}
// down projections of nj jobs into the token-major sums y[token][dim]: a warp owns output rows and goes through the
// jobs in their order, so a token's sum is taken in slot order from +0, as moe_combine takes a decode step's. first[a]:
// row a is its token's first of the submit's GEMV rows (the sum starts there; later rows, here or in a later launch,
// add).
__global__ void __launch_bounds__(32 * kWarps)
    gg_down_e(const EJob* __restrict__ jobs, int nj, const int* __restrict__ tok, const uint8_t* __restrict__ first,
              const block_q8_1* __restrict__ hq, float* __restrict__ y, int dim, int inter) {
  const int lane = threadIdx.x & 31;
  for (int r = gg_warp0(); r < dim; r += gg_warps())
    for (int j = 0; j < nj; ++j) {
      const EJob& J = jobs[j];
      const uint8_t* w = J.w2 + gg_row_bytes(J.fmt2, inter) * r;
      for (int b = 0; b < J.n; b += kMaxTok) {
        const int a = J.a0 + b, nt = min(kMaxTok, J.n - b);
        int rows[kMaxTok];
#pragma unroll
        for (int t = 0; t < kMaxTok; ++t) rows[t] = a + t;
        float v[kMaxTok];
        gg_row<kMaxTok>(J.fmt2, w, inter, hq, inter / QK8_1, rows, nt, v);
        if (lane == 0)
          for (int t = 0; t < nt; ++t) {
            float* d = y + (size_t)tok[a + t] * dim + r;
            const float s = first[a + t] ? 0.f : *d;
            *d = s + v[t];
          }
      }
    }
}

}  // namespace
}  // namespace xeno::moe_cuda
