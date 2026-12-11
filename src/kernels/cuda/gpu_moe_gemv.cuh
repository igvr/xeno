// GpuMoe: device pieces of the panel GEMVs (P16 formats: MXFP4 / E8S decode, row staging, split-K partials; GGUF
// rows: llama.cpp's dot products on q8_1 activations) and the q8_1 quantiser launch. Inline functions only.
#pragma once
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include "kernels/cuda/gguf_vecdot_nt.cuh"
#include "kernels/cuda/gpu_moe_types.cuh"

namespace xeno::moe_cuda {
namespace {

// L2 cache policies: the weights stream through once (evict-first), the activation rows are read by every block
// (evict-last; they are staged into shared memory per block). It costs nothing and protects the small reused data on
// a busy L2.
struct L2Policy {
  uint64_t w, x;
  __device__ __forceinline__ L2Policy() {
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(w));
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(x));
  }
};
__device__ __forceinline__ uint4 ld_stream(const void* p, uint64_t pol) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p), "l"(pol));
  return v;
}
__device__ __forceinline__ uint32_t ld_stream32(const void* p, uint64_t pol) {
  uint32_t v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(p), "l"(pol));
  return v;
}
// activation rows (fp32, re-read by every block): keep them in L2
__device__ __forceinline__ float4 ld_act4(const float* p, uint64_t pol) {
  float4 v;
  asm("ld.global.nc.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
      : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
      : "l"(p), "l"(pol));
  return v;
}

__device__ __forceinline__ float2 f4pair(uint32_t x) {
  uint32_t h = ((x & 0x00070007u) << 9) | ((x & 0x00080008u) << 12);
  __half2 hv = *reinterpret_cast<__half2*>(&h);
  return __half22float2(hv);
}
// 8 MXFP4 values of one row word, decoded once (scaled by 2^-14): q[0] = (k0, k2), q[1] = (k1, k3), q[2] = (k4, k6),
// q[3] = (k5, k7). The decode is hoisted out of the token loop: a verify step multiplies the same word by up to 8
// activation rows, and decoding it per row would make the kernels compute-bound from T = 2 on (the weight bytes are
// the same for every T).
__device__ __forceinline__ void f4decode8(uint32_t w, float2 (&q)[4]) {
  q[0] = f4pair(w);
  q[1] = f4pair(w >> 8);
  q[2] = f4pair(w >> 4);
  q[3] = f4pair(w >> 12);
}
__device__ __forceinline__ float f4dot8(const float2 (&q)[4], const float4& xa, const float4& xb) {
  float s = q[0].x * xa.x;
  s = fmaf(q[1].x, xa.y, s);
  s = fmaf(q[0].y, xa.z, s);
  s = fmaf(q[1].y, xa.w, s);
  s = fmaf(q[2].x, xb.x, s);
  s = fmaf(q[3].x, xb.y, s);
  s = fmaf(q[2].y, xb.z, s);
  s = fmaf(q[3].y, xb.w, s);
  return s;
}
__device__ __forceinline__ float e8m0_scale14(uint32_t s) { return __int_as_float((int)((s + 14u) << 23)); }

__device__ __forceinline__ float2 fp8pair(uint32_t u16) {
  __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)u16, __NV_E4M3);
  __half2 h = *reinterpret_cast<__half2*>(&hr);
  return __half22float2(h);
}

// Accumulate one panel (16 rows) of a P16 matrix over chunks [c0, c1) for nt (<= NT) activation rows.
// acc[i][t]: row 4*(lane%4)+i, activation t. Activations: xs[t][k - c0*128] (ldx floats per row) in shared memory,
// staged by the block (stage_rows) — the token loop reads them with broadcast LDS instead of 2·T global loads per
// weight word; for a single row (NT = 1) the callers pass the global row itself (its loads hit L1, staging only
// costs). Weights: the next chunk's loads are issued before the current chunk's arithmetic (register double
// buffering), so a warp always has its next 1-2 KB in flight — with 12-16 resident warps per SM (T ≥ 4 needs 120-150
// registers) a plain load → wait → compute loop leaves the memory pipe idle during the compute.
template <int NT>
__device__ __forceinline__ void panel_dot(const uint8_t* pan, int fmt, int nch, int c0, int c1, int nt,
                                          const float* __restrict__ xs, int ldx, float (&acc)[4][NT]) {
  const int lane = threadIdx.x & 31;
  const L2Policy pol;
  if (c0 >= c1) return;
  if (fmt == kF4) {
    uint4 d[2];
    uint32_t sc[2];
    auto load = [&](int c, uint4(&dd)[2], uint32_t (&ss)[2]) {
      const uint8_t* ch = pan + (size_t)c * kF4Chunk;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        dd[h] = ld_stream(ch + h * 512 + lane * 16, pol.w);
        const int b = h * 2 + (lane >> 4);
        ss[h] = ld_stream32(ch + 1024 + b * 16 + (lane & 3) * 4, pol.w);
      }
    };
    load(c0, d, sc);
    for (int c = c0; c < c1; ++c) {
      uint4 dn[2];
      uint32_t scn[2];
      const bool more = c + 1 < c1;
      if (more) load(c + 1, dn, scn);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int v = h * 8 + (lane >> 2);
        const int kl = (c - c0) * 128 + (v >> 2) * 32 + (v & 3) * 8;  // K offset within the staged slice
        const float s0 = e8m0_scale14(sc[h] & 255), s1 = e8m0_scale14((sc[h] >> 8) & 255);
        const float s2 = e8m0_scale14((sc[h] >> 16) & 255), s3 = e8m0_scale14(sc[h] >> 24);
        float2 q0[4], q1[4], q2[4], q3[4];  // the 4 rows' 8 values, decoded once for every token
        f4decode8(d[h].x, q0);
        f4decode8(d[h].y, q1);
        f4decode8(d[h].z, q2);
        f4decode8(d[h].w, q3);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
          if (t >= nt) break;
          const float* xr = xs + t * ldx + kl;
          const float4 xa = *reinterpret_cast<const float4*>(xr);
          const float4 xb = *reinterpret_cast<const float4*>(xr + 4);
          acc[0][t] = fmaf(f4dot8(q0, xa, xb), s0, acc[0][t]);
          acc[1][t] = fmaf(f4dot8(q1, xa, xb), s1, acc[1][t]);
          acc[2][t] = fmaf(f4dot8(q2, xa, xb), s2, acc[2][t]);
          acc[3][t] = fmaf(f4dot8(q3, xa, xb), s3, acc[3][t]);
        }
      }
      if (more) {
        d[0] = dn[0];
        d[1] = dn[1];
        sc[0] = scn[0];
        sc[1] = scn[1];
      }
    }
  } else {  // E8S (s holds the chunk's 4 sub-block e8m0 bytes; group q of the lane's vectors is sub-block q)
    const float* tail = reinterpret_cast<const float*>(pan + (size_t)nch * kE8Chunk);
    uint4 d[4];
    float s;
    auto load = [&](int c, uint4(&dd)[4], float& ss) {
      const uint8_t* ch = pan + (size_t)c * kE8Chunk;
#pragma unroll
      for (int q = 0; q < 4; ++q) dd[q] = ld_stream(ch + q * 512 + lane * 16, pol.w);
      ss = __ldg(tail + c);
    };
    load(c0, d, s);
    for (int c = c0; c < c1; ++c) {
      uint4 dn[4];
      float sn = 0.f;
      const bool more = c + 1 < c1;
      if (more) load(c + 1, dn, sn);
      float p[4][NT];
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int t = 0; t < NT; ++t) p[i][t] = 0.f;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int v = q * 8 + (lane >> 2);
        const int kl = (c - c0) * 128 + v * 4;
        const float2 r0a = fp8pair(d[q].x & 0xffff), r0b = fp8pair(d[q].z & 0xffff);
        const float2 r1a = fp8pair(d[q].x >> 16), r1b = fp8pair(d[q].z >> 16);
        const float2 r2a = fp8pair(d[q].y & 0xffff), r2b = fp8pair(d[q].w & 0xffff);
        const float2 r3a = fp8pair(d[q].y >> 16), r3b = fp8pair(d[q].w >> 16);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
          if (t >= nt) break;
          const float4 xv = *reinterpret_cast<const float4*>(xs + t * ldx + kl);
          p[0][t] += r0a.x * xv.x + r0a.y * xv.y + r0b.x * xv.z + r0b.y * xv.w;
          p[1][t] += r1a.x * xv.x + r1a.y * xv.y + r1b.x * xv.z + r1b.y * xv.w;
          p[2][t] += r2a.x * xv.x + r2a.y * xv.y + r2b.x * xv.z + r2b.y * xv.w;
          p[3][t] += r3a.x * xv.x + r3a.y * xv.y + r3b.x * xv.z + r3b.y * xv.w;
        }
        // fold sub-block q with its own scale 2^(e - 127)
        const float sq = __int_as_float((int)(((__float_as_uint(s) >> (8 * q)) & 255u) << 23));
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
          for (int t = 0; t < NT; ++t) {
            acc[i][t] = fmaf(p[i][t], sq, acc[i][t]);
            p[i][t] = 0.f;
          }
      }
      if (more) {
#pragma unroll
        for (int q = 0; q < 4; ++q) d[q] = dn[q];
        s = sn;
      }
    }
  }
}

// Stage nt activation rows (K range [c0·128, c1·128) of row(t), fp32) into shared memory xs[nt][ldx] — the whole block
// cooperates (blockDim.x threads, float4 copies); ends with __syncthreads(). Rows beyond nt are left as they are.
template <class RowFn>
__device__ __forceinline__ void stage_rows(float* xs, int ldx, int nt, int c0, int c1, RowFn row) {
  const L2Policy pol;
  const int kn = (c1 - c0) * 128, q4 = kn / 4;
  for (int i = threadIdx.x; i < nt * q4; i += blockDim.x) {
    const int t = i / q4, k = (i - t * q4) * 4;
    *reinterpret_cast<float4*>(xs + t * ldx + k) = ld_act4(row(t) + c0 * 128 + k, pol.x);
  }
  __syncthreads();
}

template <int NT>
__device__ __forceinline__ void reduce_rows(float (&acc)[4][NT]) {
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      float v = acc[i][t];
      v += __shfl_xor_sync(0xffffffffu, v, 4);
      v += __shfl_xor_sync(0xffffffffu, v, 8);
      v += __shfl_xor_sync(0xffffffffu, v, 16);
      acc[i][t] = v;
    }
}

// one warp's panel of w1 and w3 against the staged rows; partials to part = the job's [ks][gate/up][kMaxTok][inter]
template <int NT>
__device__ __forceinline__ void up_panel(const Job& J, int nch, int c0, int c1, const float* xr, int ldx, float* part,
                                         int ks, int panel, int inter) {
  const size_t pb = panel_bytes(J.fmt, nch);
  float ag[4][NT], au[4][NT];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int t = 0; t < NT; ++t) ag[i][t] = au[i][t] = 0.f;
  panel_dot<NT>(J.w1 + pb * panel, J.fmt, nch, c0, c1, J.ntok, xr, ldx, ag);
  panel_dot<NT>(J.w3 + pb * panel, J.fmt, nch, c0, c1, J.ntok, xr, ldx, au);
  reduce_rows<NT>(ag);
  reduce_rows<NT>(au);
  const int lane = threadIdx.x & 31;
  if (lane < 4)
    for (int t = 0; t < NT && t < J.ntok; ++t) {
      float* pg = part + (((size_t)ks * 2 + 0) * kMaxTok + t) * inter + panel * 16 + lane * 4;
      float* pu = part + (((size_t)ks * 2 + 1) * kMaxTok + t) * inter + panel * 16 + lane * 4;
      *reinterpret_cast<float4*>(pg) = make_float4(ag[0][t], ag[1][t], ag[2][t], ag[3][t]);
      *reinterpret_cast<float4*>(pu) = make_float4(au[0][t], au[1][t], au[2][t], au[3][t]);
    }
}

// The up kernels' epilogue: the block's partials are published, and the last of the ks_up blocks of one (job, column
// block) — ticket *cnt, reset by it for the next launch — sums the partials in ks order and writes
// h[t][r] = silu(min(g, L)) * clamp(u, -L, L) * wt[t] for its kWarps·16 columns. part = the job's
// [ks][gate/up][kMaxTok][inter]
__device__ __forceinline__ void up_act_last(const Job& J, int ks_up, const float* part, float* h, int inter,
                                            float limit, unsigned int* cnt) {
  __shared__ unsigned int last;
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) last = atomicAdd(cnt, 1u) == (unsigned)ks_up - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  constexpr int kCols = kWarps * 16;
  const int r0 = blockIdx.x * kCols;
  for (int i = threadIdx.x; i < J.ntok * kCols; i += blockDim.x) {
    const int t = i / kCols, r = r0 + i % kCols;
    if (r >= inter) continue;
    float g = 0.f, u = 0.f;
    for (int ks = 0; ks < ks_up; ++ks) {
      g += __ldcg(part + (((size_t)ks * 2 + 0) * kMaxTok + t) * inter + r);
      u += __ldcg(part + (((size_t)ks * 2 + 1) * kMaxTok + t) * inter + r);
    }
    if (limit > 0.f) {
      u = fminf(fmaxf(u, -limit), limit);
      g = fminf(g, limit);
    }
    h[(size_t)t * inter + r] = g / (1.f + __expf(-g)) * u * J.wt[t];
  }
  if (threadIdx.x == 0) *cnt = 0;
}

template <ggml_type type, int NT>
__device__ __forceinline__ void gg_vec_dot(const void* vx, const block_q8_1* y, int ys, const int* rows, int nt,
                                           int kby, const int& kbx, const int& kqs, float (&acc)[NT]) {
  if constexpr (type == GGML_TYPE_IQ2_XXS)
    vec_dot_iq2_xxs_q8_1_nt<NT>(vx, y, ys, rows, nt, kby, kbx, kqs, acc);
  else if constexpr (type == GGML_TYPE_IQ2_XS)
    vec_dot_iq2_xs_q8_1_nt<NT>(vx, y, ys, rows, nt, kby, kbx, kqs, acc);
  else if constexpr (type == GGML_TYPE_IQ2_S)
    vec_dot_iq2_s_q8_1_nt<NT>(vx, y, ys, rows, nt, kby, kbx, kqs, acc);
  else if constexpr (type == GGML_TYPE_IQ3_XXS)
    vec_dot_iq3_xxs_q8_1_nt<NT>(vx, y, ys, rows, nt, kby, kbx, kqs, acc);
  else if constexpr (type == GGML_TYPE_Q5_K)
    vec_dot_q5_K_q8_1_nt<NT>(vx, y, ys, rows, nt, kby, kbx, kqs, acc);
  else if constexpr (type == GGML_TYPE_IQ1_S)
    vec_dot_iq1_s_q8_1_nt<NT>(vx, y, ys, rows, nt, kby, kbx, kqs, acc);
  else if constexpr (type == GGML_TYPE_Q2_K)
    vec_dot_q2_K_q8_1_nt<NT>(vx, y, ys, rows, nt, kby, kbx, kqs, acc);
  else if constexpr (type == GGML_TYPE_Q6_K)
    vec_dot_q6_K_q8_1_nt<NT>(vx, y, ys, rows, nt, kby, kbx, kqs, acc);
  else
    vec_dot_q8_0_q8_1_nt<NT>(vx, y, ys, rows, nt, kby, kbx, kqs, acc);
}
template <ggml_type type>
constexpr int gg_vdr() {
  return type == GGML_TYPE_IQ2_XXS   ? VDR_IQ2_XXS_Q8_1_MMVQ
         : type == GGML_TYPE_IQ2_XS  ? VDR_IQ2_XS_Q8_1_MMVQ
         : type == GGML_TYPE_IQ2_S   ? VDR_IQ2_S_Q8_1_MMVQ
         : type == GGML_TYPE_IQ3_XXS ? VDR_IQ3_XXS_Q8_1_MMVQ
         : type == GGML_TYPE_Q5_K    ? VDR_Q5_K_Q8_1_MMVQ
         : type == GGML_TYPE_IQ1_S   ? VDR_IQ1_S_Q8_1_MMVQ
         : type == GGML_TYPE_Q2_K    ? VDR_Q2_K_Q8_1_MMVQ
         : type == GGML_TYPE_Q6_K    ? VDR_Q6_K_Q8_1_MMVQ
                                     : VDR_Q8_0_Q8_1_MMVQ;
}
// One row w (K weights) against nt (<= NT) activation rows y + rows[t] · ys, by one warp: llama.cpp mul_mat_vec_q's
// thread loop (ggml-cuda/mmvq.cu: kbx = tid / (qi / vdr) step vdr · 32 / qi, kqs = vdr · (tid % (qi / vdr))) and its
// warp sum, the vec_dot decoding a weight block once for the nt rows (gguf_vecdot_nt.cuh). Every lane returns the sums.
// A row's result is the same for any nt and any other rows of the call.
template <ggml_type type, int NT>
__device__ __forceinline__ void gg_row_t(const void* w, int K, const block_q8_1* __restrict__ y, int ys,
                                         const int* rows, int nt, float (&out)[NT]) {
  constexpr int qk = ggml_cuda_type_traits<type>::qk, qi = ggml_cuda_type_traits<type>::qi, vdr = gg_vdr<type>();
  constexpr int blocks_per_iter = vdr * WARP_SIZE / qi;
  const int lane = threadIdx.x & 31;
  const int blocks_per_row_x = K / qk;
  float tmp[NT];
#pragma unroll
  for (int t = 0; t < NT; ++t) tmp[t] = 0.f;
  for (int kbx = lane / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
    const int kby = kbx * (qk / QK8_1);
    const int kqs = vdr * (lane % (qi / vdr));
    gg_vec_dot<type, NT>(w, y, ys, rows, nt, kby, kbx, kqs, tmp);
  }
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    float v = tmp[t];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    out[t] = v;
  }
}
template <int NT>
__device__ __forceinline__ void gg_row(int fmt, const void* w, int K, const block_q8_1* __restrict__ y, int ys,
                                       const int* rows, int nt, float (&out)[NT]) {
  switch (fmt) {
    case kIQ2XXS:
      gg_row_t<GGML_TYPE_IQ2_XXS, NT>(w, K, y, ys, rows, nt, out);
      break;
    case kIQ2XS:
      gg_row_t<GGML_TYPE_IQ2_XS, NT>(w, K, y, ys, rows, nt, out);
      break;
    case kIQ2S:
      gg_row_t<GGML_TYPE_IQ2_S, NT>(w, K, y, ys, rows, nt, out);
      break;
    case kIQ3XXS:
      gg_row_t<GGML_TYPE_IQ3_XXS, NT>(w, K, y, ys, rows, nt, out);
      break;
    case kQ5K:
      gg_row_t<GGML_TYPE_Q5_K, NT>(w, K, y, ys, rows, nt, out);
      break;
    case kIQ1S:
      gg_row_t<GGML_TYPE_IQ1_S, NT>(w, K, y, ys, rows, nt, out);
      break;
    case kQ2K:
      gg_row_t<GGML_TYPE_Q2_K, NT>(w, K, y, ys, rows, nt, out);
      break;
    case kQ6K:
      gg_row_t<GGML_TYPE_Q6_K, NT>(w, K, y, ys, rows, nt, out);
      break;
    default:
      gg_row_t<GGML_TYPE_Q8_0, NT>(w, K, y, ys, rows, nt, out);
      break;
  }
}
// The warps of a launch's (x, y) grid share out a matrix's rows (GGUF jobs ignore the K split: Params ks = 1)
__device__ __forceinline__ int gg_warp0() {
  return (blockIdx.y * gridDim.x + blockIdx.x) * kWarps + (threadIdx.x >> 5);
}
__device__ __forceinline__ int gg_warps() { return gridDim.x * gridDim.y * kWarps; }

// rows [n][K] fp32 (row stride ld floats) → q8_1 blocks [n][K / 32]: llama.cpp's quantize_q8_1 (one row per grid y)
static void gg_quantize(const float* x, int n, int K, size_t ld, block_q8_1* q, cudaStream_t st) {
  if (n <= 0) return;
  constexpr int kBlock = 256;  // CUDA_QUANTIZE_BLOCK_SIZE
  quantize_q8_1<<<dim3((K + kBlock - 1) / kBlock, n, 1), kBlock, 0, st>>>(x, q, K, (int64_t)ld, 0, 0, K, (uint32_t)n,
                                                                          init_fastdiv_values(1));
}

}  // namespace
}  // namespace xeno::moe_cuda
