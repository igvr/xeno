// GpuAttn: the exact scalar pieces (the CPU's quantisers, RoPE), the weights' dequantisation for the GEMM path
// and the projections' GEMV kernels. Included by gpu_attn_enqueue.cu only, like every GpuAttn kernel header.
#pragma once
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include "kernels/cuda/gpu_attn_types.cuh"

namespace xeno::attn_cuda {
namespace {

// a device address read from memory (Dyn): the compiler is told it is global, as a kernel argument's is, so that the
// loads through it are global loads (a generic load costs more)
template <class T>
__device__ __forceinline__ T* gptr(T* p) {
  __builtin_assume(__isGlobal(p));
  return p;
}
// Read by no kernel: it keeps c_e2m1 at its constant-bank offset (without it the compiler addresses c_e2m1
// differently and the fp4 kernels' code changes).
__constant__ float c_bank_pad[256];
__constant__ float c_e2m1[16];

// ---------------------------------------------------------------------------------------------------------------
// exact scalar pieces (kv41.h / ops.cpp)
__device__ __forceinline__ uint32_t fbits(float f) { return __float_as_uint(f); }
__device__ __forceinline__ float bitsf(uint32_t u) { return __uint_as_float(u); }
__device__ __forceinline__ float pow2_ceil(float v) {
  const uint32_t b = fbits(v);
  const int e = (int)((b >> 23) & 0xff) - 127 + ((b & 0x7fffff) ? 1 : 0);
  return bitsf((uint32_t)(e + 127) << 23);
}
__device__ __forceinline__ int pow2_log(float s) { return (int)((fbits(s) >> 23) & 0xff) - 127; }
__device__ __forceinline__ float pow2i(int e) { return bitsf((uint32_t)(e + 127) << 23); }
__device__ __forceinline__ float clampf(float x, float lo, float hi) { return fminf(fmaxf(x, lo), hi); }
// e4m3fn RNE with saturation (fp8e4m3_round / kv41::e4m3_round)
__device__ __forceinline__ float e4m3_round(float x) {
  if (isnan(x)) return x;
  const float a = fabsf(x);
  if (a >= 448.f) return copysignf(448.f, x);
  float r;
  if (a < 0x1p-6f) {
    r = __fmul_rn(rintf(__fmul_rn(a, 512.f)), 1.f / 512.f);  // /512 exact
  } else {
    uint32_t u = fbits(a);
    u = (u + 0x7FFFFu + ((u >> 20) & 1)) & ~0xFFFFFu;
    r = fminf(bitsf(u), 448.f);
  }
  return copysignf(r, x);
}
__device__ __forceinline__ uint8_t e4m3_code(float r) {
  const uint8_t s = signbit(r) ? 0x80 : 0;
  const float a = fabsf(r);
  if (a == 0.f) return s;
  if (a < 0x1p-6f) return s | (uint8_t)__float2int_rn(__fmul_rn(a, 512.f));
  const uint32_t u = fbits(a);
  return s | (uint8_t)((((u >> 23) & 0xff) - 120) << 3) | (uint8_t)((u >> 20) & 7);
}
// e2m1 code, ties to the even code (kv41::e2m1_code == fp4_encode)
__device__ __forceinline__ uint8_t e2m1_code(float x) {
  const float g[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  const float a = fabsf(x);
  const uint8_t s = signbit(x) ? 8 : 0;
  if (a >= 6.f) return s | 7;
  int lo = 0;
#pragma unroll
  for (int i = 1; i < 8; ++i) lo += g[i] <= a;
  if (lo == 7) return s | 7;
  const float d0 = __fsub_rn(a, g[lo]), d1 = __fsub_rn(g[lo + 1], a);
  return s | (uint8_t)(d0 < d1 ? lo : d1 < d0 ? lo + 1 : ((lo & 1) ? lo + 1 : lo));
}

// sum of squares / dot product in the CPU's order: 16 lanes of fma over i ≡ lane (mod 16), then _mm512_reduce_add_ps
// (256-bit halves, 128-bit halves, (0,2)(1,3), 0+1). Called by the 16 lanes l = 0..15 of a half warp (the other half
// may run another row); every lane returns the sum.
__device__ __forceinline__ float reduce16_cpu(float a, int l) {
  // lanes of a half warp: partner l ^ 8 etc.; the tree adds hi + lo (commutative per element)
  const unsigned m = 0xffffffffu;
  float t = __fadd_rn(a, __shfl_xor_sync(m, a, 8));  // t[i] = a[i] + a[i+8]   (i < 8 meaningful)
  t = __fadd_rn(t, __shfl_xor_sync(m, t, 4));        // t[i] = t[i] + t[i+4]   (i < 4)
  t = __fadd_rn(t, __shfl_xor_sync(m, t, 2));        // T8[0] = t0 + t2, T8[1] = t1 + t3
  t = __fadd_rn(t, __shfl_xor_sync(m, t, 1));        // T8[0] + T8[1]
  (void)l;
  return t;
}
// rms scale of x[0, n) (n a multiple of 16) as rms_scale: half warp (16 lanes, lane = threadIdx & 15)
__device__ __forceinline__ float rms_scale16(const float* x, int n, float eps, int l) {
  float acc = 0.f;
  for (int i = l; i < n; i += 16) acc = __fmaf_rn(x[i], x[i], acc);
  const float s = reduce16_cpu(acc, l);
  return __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fdiv_rn(s, (float)n), eps)));
}

// sum over the block (blockDim.x a multiple of 32, <= 1024); every thread returns it
__device__ __forceinline__ float block_sum(float v, float* red) {
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  __syncthreads();
  if ((threadIdx.x & 31) == 0) red[w] = v;
  __syncthreads();
  float t = 0.f;
  for (int i = 0; i < nw; ++i) t += red[i];
  return t;
}
__device__ __forceinline__ float rms_of(float ss, int n, float eps) {
  return __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, (float)n), eps)));
}

// fp8 quant-sim of 32 values in place (fp8_quant_sim_ref, block 32)
__device__ __forceinline__ void fp8_sim32(float* x) {
  float amax = 0.f;
  for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(x[i]));
  amax = fmaxf(amax, 1e-4f);
  const float s = pow2_ceil(__fmul_rn(amax, 1.f / 448.f));
  const float inv = __fdiv_rn(1.f, s);
  for (int i = 0; i < 32; ++i) x[i] = __fmul_rn(e4m3_round(clampf(__fmul_rn(x[i], inv), -448.f, 448.f)), s);
}
// fp4 quant-sim of 32 values (fp4_quant_sim_ref / idx_store_grouped): codes out, values in place; returns log2 scale
__device__ __forceinline__ int fp4_sim32(float* x, uint8_t* codes) {
  float amax = 0.f;
  for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(x[i]));
  amax = fmaxf(amax, 6.f * 0x1p-126f);
  const float sc = pow2_ceil(__fmul_rn(amax, 1.f / 6.f));
  const float inv = __fdiv_rn(1.f, sc);
  for (int i = 0; i < 32; ++i) {
    const uint8_t c = e2m1_code(clampf(__fmul_rn(x[i], inv), -6.f, 6.f));
    if (codes) codes[i] = c;
    x[i] = __fmul_rn(c_e2m1[c], sc);
  }
  return pow2_log(sc);
}

__device__ __forceinline__ void rope_pairs(float* x, const float* cs, int n, bool inverse) {
  for (int i = 0; i < n / 2; ++i) {
    const float c = cs[2 * i], s = inverse ? -cs[2 * i + 1] : cs[2 * i + 1];
    const float a = x[2 * i], b = x[2 * i + 1];
    x[2 * i] = __fsub_rn(__fmul_rn(a, c), __fmul_rn(b, s));
    x[2 * i + 1] = __fadd_rn(__fmul_rn(a, s), __fmul_rn(b, c));
  }
}

// ---------------------------------------------------------------------------------------------------------------
// P16 panel decoding; the GEMM path's dequantisation to bf16 rows [N][K]
__device__ __forceinline__ float2 fp8pair(uint32_t u16) {
  __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(u16 & 0xffff), __NV_E4M3);
  return __half22float2(*reinterpret_cast<__half2*>(&hr));
}

// E8S P16 -> bf16 row-major [N][K] (one thread per 16-byte segment: 4 rows x 4 K of one vector)
__global__ void dequant_e8s(const uint8_t* __restrict__ w, int N, int K, __nv_bfloat16* __restrict__ out) {
  const int nch = K / 128, P = N / 16;
  const size_t pb = e8s_panel_bytes(nch);
  const size_t total = (size_t)P * nch * 128;  // segments
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
    const int seg = (int)(i & 3), v = (int)((i >> 2) & 31);
    const size_t pc = i >> 7;
    const int c = (int)(pc % nch), p = (int)(pc / nch);
    const uint8_t* pan = w + pb * p;
    const uint4 d = *reinterpret_cast<const uint4*>(pan + (size_t)c * kE8Chunk + v * 64 + seg * 16);
    const uint32_t sc4 = *reinterpret_cast<const uint32_t*>(pan + (size_t)nch * kE8Chunk + (size_t)c * 4);
    const float s = __uint_as_float(((sc4 >> (8 * (v >> 3))) & 255u) << 23);
    // 16-bit word (row r, k pair q2) at 2 r + 4 q2 / (d.x d.y: K 0, 1; d.z d.w: K 2, 3) of the segment (rows 4 seg ..)
    const uint32_t wv[4] = {d.x, d.y, d.z, d.w};
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const float2 a = fp8pair(wv[r >> 1] >> (16 * (r & 1))), b = fp8pair(wv[2 + (r >> 1)] >> (16 * (r & 1)));
      __align__(8)
          __nv_bfloat16 o[4] = {__float2bfloat16_rn(__fmul_rn(a.x, s)), __float2bfloat16_rn(__fmul_rn(a.y, s)),
                                __float2bfloat16_rn(__fmul_rn(b.x, s)), __float2bfloat16_rn(__fmul_rn(b.y, s))};
      *reinterpret_cast<uint2*>(out + (size_t)(p * 16 + seg * 4 + r) * K + (size_t)c * 128 + v * 4) =
          *reinterpret_cast<uint2*>(o);
    }
  }
}

// BF16 P16 -> row-major [N][K] (one thread per 4-byte (row, K pair))
__global__ void dequant_bf16p(const uint8_t* __restrict__ w, int N, int K, __nv_bfloat16* __restrict__ out) {
  const int nch = K / 128;
  const size_t total = (size_t)N * K / 2;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
    const int r = (int)(i & 15), v = (int)((i >> 4) & 63);
    const size_t pc = i >> 10;
    const int c = (int)(pc % nch), p = (int)(pc / nch);
    const uint32_t x =
        *reinterpret_cast<const uint32_t*>(w + (size_t)p * nch * kBF16Chunk + (size_t)c * kBF16Chunk + v * 64 + r * 4);
    *reinterpret_cast<uint32_t*>(out + (size_t)(p * 16 + r) * K + (size_t)c * 128 + 2 * v) = x;
  }
}

__device__ __forceinline__ uint32_t pack2(__nv_bfloat16 lo, __nv_bfloat16 hi) {
  return (uint32_t)__bfloat16_as_ushort(lo) | ((uint32_t)__bfloat16_as_ushort(hi) << 16);
}

// ---- GGUF panels (kernels/cpu/gguf_quants.h has the layouts)
__device__ __forceinline__ float f16f(uint32_t h) {
  return __half2float(__ushort_as_half((unsigned short)(h & 0xffff)));
}
// Q5K: d · sc and dmin · m of rows 4 seg .. 4 seg + 3 for block ib (0..7) of a 256-K tail entry
__device__ __forceinline__ void q5k_scale4(const uint8_t* __restrict__ T, int seg, int ib, float (&a)[4],
                                           float (&b)[4]) {
  const uint2 dd = *reinterpret_cast<const uint2*>(T + 8 * seg), mm = *reinterpret_cast<const uint2*>(T + 32 + 8 * seg);
  const uint32_t* q = reinterpret_cast<const uint32_t*>(T + 64);  // packed byte t of the four rows: q[4 t + seg]
  uint32_t sc, mn;
  if (ib < 4) {
    sc = q[4 * ib + seg] & 0x3f3f3f3fu;
    mn = q[4 * (ib + 4) + seg] & 0x3f3f3f3fu;
  } else {
    const uint32_t x = q[4 * (ib + 4) + seg];
    sc = (x & 0x0f0f0f0fu) | (((q[4 * (ib - 4) + seg] >> 6) & 0x03030303u) << 4);
    mn = ((x >> 4) & 0x0f0f0f0fu) | (((q[4 * ib + seg] >> 6) & 0x03030303u) << 4);
  }
  const uint32_t dv[4] = {dd.x, dd.x >> 16, dd.y, dd.y >> 16}, mv[4] = {mm.x, mm.x >> 16, mm.y, mm.y >> 16};
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    a[r] = __fmul_rn(f16f(dv[r]), (float)((sc >> (8 * r)) & 255u));
    b[r] = __fmul_rn(f16f(mv[r]), (float)((mn >> (8 * r)) & 255u));
  }
}

// Q5K P16 -> bf16 row-major [N][K] (one thread per 16-byte segment of a nibble vector: 4 rows x 4 K of two blocks);
// ggml's value d · sc · u − dmin · m (the product is exact: one rounding), then bf16
__global__ void dequant_q5k(const uint8_t* __restrict__ w, int N, int K, __nv_bfloat16* __restrict__ out) {
  const int nch = K / 128, P = N / 16;
  const size_t pb = p16_panel_bytes(kWQ5K, nch);
  const size_t total = (size_t)P * nch * 64;  // segments
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
    const int seg = (int)(i & 3), j = (int)((i >> 2) & 7), p2 = (int)((i >> 5) & 1);
    const size_t pc = i >> 6;
    const int c = (int)(pc % nch), p = (int)(pc / nch);
    const uint8_t* pan = w + pb * p;
    const uint8_t* ch = pan + (size_t)c * kQ5KChunk;
    const uint4 d = *reinterpret_cast<const uint4*>(ch + 512 * p2 + 64 * j + 16 * seg);
    const uint32_t wv[4] = {d.x, d.y, d.z, d.w};
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int b = 2 * p2 + e;
      const uint64_t m = *reinterpret_cast<const uint64_t*>(ch + 1024 + 8 * (8 * b + j));
      const uint32_t hb = (uint32_t)(m >> (16 * seg)) & 0xffffu;
      float sa[4], sb[4];
      q5k_scale4(pan + (size_t)nch * kQ5KChunk + (size_t)(c >> 1) * 256, seg, (c & 1) * 4 + b, sa, sb);
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        __align__(8) __nv_bfloat16 o[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const uint32_t by = (wv[r] >> (8 * k)) & 255u;
          const float u = (float)((e ? by >> 4 : by & 15u) + (((hb >> (4 * r + k)) & 1u) << 4));
          o[k] = __float2bfloat16_rn(__fmaf_rn(sa[r], u, -sb[r]));
        }
        *reinterpret_cast<uint2*>(out + (size_t)(p * 16 + seg * 4 + r) * K + (size_t)c * 128 + 32 * b + 4 * j) =
            *reinterpret_cast<uint2*>(o);
      }
    }
  }
}
// Q8B P16 -> bf16 row-major [N][K] (one thread per 16-byte segment: 4 rows x 4 K of one vector)
__global__ void dequant_q8b(const uint8_t* __restrict__ w, int N, int K, __nv_bfloat16* __restrict__ out) {
  const int nch = K / 128, P = N / 16;
  const size_t total = (size_t)P * nch * 128;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
    const int seg = (int)(i & 3), v = (int)((i >> 2) & 31);
    const size_t pc = i >> 7;
    const int c = (int)(pc % nch), p = (int)(pc / nch);
    const uint8_t* ch = w + ((size_t)p * nch + c) * kQ8BChunk;
    const uint4 d = *reinterpret_cast<const uint4*>(ch + v * 64 + seg * 16);
    const uint2 sv = *reinterpret_cast<const uint2*>(ch + 2048 + 32 * (v >> 3) + 8 * seg);
    const uint32_t wv[4] = {d.x, d.y, d.z, d.w}, sh[4] = {sv.x, sv.x >> 16, sv.y, sv.y >> 16};
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const float s = f16f(sh[r]);
      __align__(8) __nv_bfloat16 o[4];
#pragma unroll
      for (int k = 0; k < 4; ++k)
        o[k] = __float2bfloat16_rn(__fmul_rn((float)((int)((wv[r] >> (8 * k)) & 255u) - 128), s));
      *reinterpret_cast<uint2*>(out + (size_t)(p * 16 + seg * 4 + r) * K + (size_t)c * 128 + v * 4) =
          *reinterpret_cast<uint2*>(o);
    }
  }
}

// Q6K: d · sc of rows 4 seg .. 4 seg + 3 for 16-K group g (0..7) of chunk ch, d from the panel's tail entry T
__device__ __forceinline__ float4 q6k_scale4(const uint8_t* __restrict__ ch, const uint8_t* __restrict__ T, int seg,
                                             int g) {
  const uint32_t sc = *reinterpret_cast<const uint32_t*>(ch + 1536 + 16 * g + 4 * seg);
  const uint2 dd = *reinterpret_cast<const uint2*>(T + 8 * seg);
  return make_float4(__fmul_rn(f16f(dd.x), (float)(int8_t)(sc & 255u)),
                     __fmul_rn(f16f(dd.x >> 16), (float)(int8_t)((sc >> 8) & 255u)),
                     __fmul_rn(f16f(dd.y), (float)(int8_t)((sc >> 16) & 255u)),
                     __fmul_rn(f16f(dd.y >> 16), (float)(int8_t)(sc >> 24)));
}
// Q6K: the four codes q − 32 of row word w (low or high nibbles) and its high-bit word h for block b, code k in byte k
__device__ __forceinline__ uint32_t q6k_codes(uint32_t w, uint32_t h, int hi, int b) {
  return ((hi ? w >> 4 : w) & 0x0f0f0f0fu) | (((h >> (2 * b)) & 0x03030303u) << 4);
}
// Q6K P16 -> bf16 row-major [N][K] (one thread per 16-byte segment of a nibble vector: 4 rows x 4 K of blocks p, p +
// 2); ggml's value d · sc · (q − 32) (exact in fp32), then bf16
__global__ void dequant_q6k(const uint8_t* __restrict__ w, int N, int K, __nv_bfloat16* __restrict__ out) {
  const int nch = K / 128, P = N / 16;
  const size_t pb = p16_panel_bytes(kWQ6K, nch);
  const size_t total = (size_t)P * nch * 64;  // segments
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
    const int seg = (int)(i & 3), j = (int)((i >> 2) & 7), p2 = (int)((i >> 5) & 1);
    const size_t pc = i >> 6;
    const int c = (int)(pc % nch), p = (int)(pc / nch);
    const uint8_t* pan = w + pb * p;
    const uint8_t* ch = pan + (size_t)c * kQ6KChunk;
    const uint4 d = *reinterpret_cast<const uint4*>(ch + 512 * p2 + 64 * j + 16 * seg);
    const uint4 h = *reinterpret_cast<const uint4*>(ch + 1024 + 64 * j + 16 * seg);
    const uint32_t wv[4] = {d.x, d.y, d.z, d.w}, hv[4] = {h.x, h.y, h.z, h.w};
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int b = p2 + 2 * e;
      const float4 s4 = q6k_scale4(ch, pan + (size_t)nch * kQ6KChunk + (size_t)(c >> 1) * 32, seg, 2 * b + (j >= 4));
      const float s[4] = {s4.x, s4.y, s4.z, s4.w};
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const uint32_t v = q6k_codes(wv[r], hv[r], e, b);
        __align__(8) __nv_bfloat16 o[4];
#pragma unroll
        for (int k = 0; k < 4; ++k)
          o[k] = __float2bfloat16_rn(__fmul_rn(s[r], (float)((int)((v >> (8 * k)) & 255u) - 32)));
        *reinterpret_cast<uint2*>(out + (size_t)(p * 16 + seg * 4 + r) * K + (size_t)c * 128 + 32 * b + 4 * j) =
            *reinterpret_cast<uint2*>(o);
      }
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------
// GEMV (steps of <= kGemvMaxT rows): a warp streams one 16-row panel over chunks [c0, c1) for NT rows, one 512-byte
// step of the panel (16 rows x 8 vectors) at a time, the next step's load in flight while this one is computed. Each
// row's sum is the same instruction sequence whatever NT is (explicit roundings), so a row's result does not depend
// on the rows it is computed with. The warps of a block share the staged rows: fp32 in shared memory, the NT rows of
// a group of 4 K next to each other, so a step's loads are fixed offsets from one pointer.
__device__ __forceinline__ uint4 ld_stream(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}
// E8S P16 panel: a step = 8 vectors of 4 K (lanes 4j .. 4j + 3 hold vector j's rows 4 seg .. 4 seg + 3), one scale byte
template <int NT>
__device__ __forceinline__ void panel_dot_e8s(const uint8_t* pan, int nch, int c0, int c1, const float* __restrict__ xs,
                                              float (&acc)[4][NT]) {
  const int lane = threadIdx.x & 31;
  const int n = (c1 - c0) * 4;
  if (n <= 0) return;
  const uint8_t* p = pan + (size_t)c0 * kE8Chunk + lane * 16;
  const uint32_t* tail = reinterpret_cast<const uint32_t*>(pan + (size_t)nch * kE8Chunk) + c0;
  const float4* xp = reinterpret_cast<const float4*>(xs) + (lane >> 2) * NT;
  uint4 d = ld_stream(p);
  uint32_t s = 0, sn = __ldg(tail);
  for (int i = 0; i < n; ++i) {
    const float2 r0a = fp8pair(d.x & 0xffff), r0b = fp8pair(d.z & 0xffff);
    const float2 r1a = fp8pair(d.x >> 16), r1b = fp8pair(d.z >> 16);
    const float2 r2a = fp8pair(d.y & 0xffff), r2b = fp8pair(d.w & 0xffff);
    const float2 r3a = fp8pair(d.y >> 16), r3b = fp8pair(d.w >> 16);
    p += 512;
    d = ld_stream(i + 1 < n ? p : p - 512);
    if (!(i & 3)) {  // a chunk's 4 scale bytes
      s = sn;
      sn = __ldg(tail + min((i >> 2) + 1, c1 - c0 - 1));
    }
    const float sq = __uint_as_float((s & 255u) << 23);
    s >>= 8;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const float4 xv = xp[t];
      float p0 = __fmul_rn(r0a.x, xv.x), p1 = __fmul_rn(r1a.x, xv.x), p2 = __fmul_rn(r2a.x, xv.x),
            p3 = __fmul_rn(r3a.x, xv.x);
      p0 = __fmaf_rn(r0a.y, xv.y, p0);
      p1 = __fmaf_rn(r1a.y, xv.y, p1);
      p2 = __fmaf_rn(r2a.y, xv.y, p2);
      p3 = __fmaf_rn(r3a.y, xv.y, p3);
      p0 = __fmaf_rn(r0b.x, xv.z, p0);
      p1 = __fmaf_rn(r1b.x, xv.z, p1);
      p2 = __fmaf_rn(r2b.x, xv.z, p2);
      p3 = __fmaf_rn(r3b.x, xv.z, p3);
      p0 = __fmaf_rn(r0b.y, xv.w, p0);
      p1 = __fmaf_rn(r1b.y, xv.w, p1);
      p2 = __fmaf_rn(r2b.y, xv.w, p2);
      p3 = __fmaf_rn(r3b.y, xv.w, p3);
      acc[0][t] = __fmaf_rn(p0, sq, acc[0][t]);
      acc[1][t] = __fmaf_rn(p1, sq, acc[1][t]);
      acc[2][t] = __fmaf_rn(p2, sq, acc[2][t]);
      acc[3][t] = __fmaf_rn(p3, sq, acc[3][t]);
    }
    xp += 8 * NT;
  }
}
// BF16 P16 panel: a step = 8 vectors of 2 K (vector j of step q: K 16 q + 2 j, 2 j + 1)
template <int NT>
__device__ __forceinline__ void panel_dot_bf16(const uint8_t* pan, int c0, int c1, const float* __restrict__ xs,
                                               float (&acc)[4][NT]) {
  const int lane = threadIdx.x & 31, j = lane >> 2;
  const int n = (c1 - c0) * 8;
  if (n <= 0) return;
  const uint8_t* p = pan + (size_t)c0 * kBF16Chunk + lane * 16;
  const float* xp = xs + (j >> 1) * NT * 4 + (j & 1) * 2;
  uint4 d = ld_stream(p);
  for (int i = 0; i < n; ++i) {
    const uint32_t w[4] = {d.x, d.y, d.z, d.w};
    p += 512;
    d = ld_stream(i + 1 < n ? p : p - 512);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const float2 xv = *reinterpret_cast<const float2*>(xp + t * 4);
#pragma unroll
      for (int r = 0; r < 4; ++r)
        acc[r][t] = __fmaf_rn(__uint_as_float(w[r] << 16), xv.x,
                              __fmaf_rn(__uint_as_float(w[r] & 0xffff0000u), xv.y, acc[r][t]));
    }
    xp += 16 * NT;
  }
}
// Q8B P16 panel: a step = a 32-K block (8 vectors of 4 K, bytes q + 128; lanes 4 j .. 4 j + 3 hold vector j's rows
// 4 seg .. 4 seg + 3), an fp16 scale per row; the chunk's four steps are followed by its 128 scale bytes
template <int NT>
__device__ __forceinline__ void panel_dot_q8b(const uint8_t* pan, int c0, int c1, const float* __restrict__ xs,
                                              float (&acc)[4][NT]) {
  const int lane = threadIdx.x & 31, seg = lane & 3;
  const int n = (c1 - c0) * 4;
  if (n <= 0) return;
  const uint8_t* ch = pan + (size_t)c0 * kQ8BChunk;
  const float4* xp = reinterpret_cast<const float4*>(xs) + (lane >> 2) * NT;
  uint4 d = ld_stream(ch + lane * 16);
  for (int i = 0; i < n; ++i) {
    const int b = i & 3;
    const uint32_t wv[4] = {d.x, d.y, d.z, d.w};
    const uint2 sv = *reinterpret_cast<const uint2*>(ch + 2048 + 32 * b + 8 * seg);
    const float s[4] = {f16f(sv.x), f16f(sv.x >> 16), f16f(sv.y), f16f(sv.y >> 16)};
    if (b == 3) ch += kQ8BChunk;
    if (i + 1 < n) d = ld_stream(ch + (b == 3 ? 0 : 512 * (b + 1)) + lane * 16);
    float w[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
      for (int k = 0; k < 4; ++k) w[r][k] = (float)((int)((wv[r] >> (8 * k)) & 255u) - 128);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const float4 xv = xp[t];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        float q = __fmul_rn(w[r][0], xv.x);
        q = __fmaf_rn(w[r][1], xv.y, q);
        q = __fmaf_rn(w[r][2], xv.z, q);
        q = __fmaf_rn(w[r][3], xv.w, q);
        acc[r][t] = __fmaf_rn(q, s[r], acc[r][t]);
      }
    }
    xp += 8 * NT;
  }
}
// Q5K P16 panel: a step = a pair of 32-K blocks (8 nibble vectors: the low nibbles are block 2 p's codes of K 4 j ..,
// the high ones block 2 p + 1's), the codes' bit 4 from the vectors' mask words, d · sc and dmin · m per row and block:
// acc = fma(Σ u·x, d · sc, acc), then acc = fnma(dmin · m, Σ x, acc) per lane (the sums are linear in the lanes).
// A chunk's scales (4 blocks x 16 rows) are made once per warp, lanes 0 .. 15 = (block, seg) four rows' each, into the
// warp's 128 floats of shared memory (sw: [4 blocks][d · sc, dmin · m][16 rows]); the sums Σ x of a group of 4 K are
// the staged rows' (xsum, gemv_rows) when it has them, else made here.
template <int NT>
__device__ __forceinline__ void panel_dot_q5k(const uint8_t* pan, int nch, int c0, int c1, const float* __restrict__ xs,
                                              const float* __restrict__ xsum, float* sw, float (&acc)[4][NT]) {
  const int lane = threadIdx.x & 31, seg = lane & 3, j = lane >> 2;
  const int n = (c1 - c0) * 2;
  if (n <= 0) return;
  const uint8_t* tail = pan + (size_t)nch * kQ5KChunk;
  const float4* xp = reinterpret_cast<const float4*>(xs) + j * NT;
  const float* xq = xsum ? xsum + j * NT : nullptr;
  uint4 d = ld_stream(pan + (size_t)c0 * kQ5KChunk + lane * 16);
  for (int i = 0; i < n; ++i) {
    const int c = c0 + (i >> 1), p2 = i & 1;
    if (!p2) {       // a chunk's first step: its scales
      __syncwarp();  // (the chunk before is read)
      if (j < 4) {
        float sa[4], sb[4];
        q5k_scale4(tail + (size_t)(c >> 1) * 256, seg, (c & 1) * 4 + j, sa, sb);
        *reinterpret_cast<float4*>(sw + j * 32 + 4 * seg) = make_float4(sa[0], sa[1], sa[2], sa[3]);
        *reinterpret_cast<float4*>(sw + j * 32 + 16 + 4 * seg) = make_float4(sb[0], sb[1], sb[2], sb[3]);
      }
      __syncwarp();
    }
    const uint8_t* ch = pan + (size_t)c * kQ5KChunk;
    const uint32_t wv[4] = {d.x, d.y, d.z, d.w};
    if (i + 1 < n) d = ld_stream((p2 ? ch + kQ5KChunk : ch + 512) + lane * 16);
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int b = 2 * p2 + e;
      const uint64_t m = *reinterpret_cast<const uint64_t*>(ch + 1024 + 8 * (8 * b + j));
      const uint32_t hb = (uint32_t)(m >> (16 * seg)) & 0xffffu;
      const float* sv = sw + b * 32 + 4 * seg;
      const float4 sa4 = *reinterpret_cast<const float4*>(sv), sb4 = *reinterpret_cast<const float4*>(sv + 16);
      const float sa[4] = {sa4.x, sa4.y, sa4.z, sa4.w}, sb[4] = {sb4.x, sb4.y, sb4.z, sb4.w};
      float u[4][4];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        // a row's four codes at once, code k in byte k: its nibble, and bit 4 r + k of hb as bit 4 (the multiply moves
        // bit k of the four to bit 8 k + 4)
        const uint32_t v =
            ((e ? wv[r] >> 4 : wv[r]) & 0x0f0f0f0fu) | ((((hb >> (4 * r)) & 15u) * 0x02040810u) & 0x10101010u);
#pragma unroll
        for (int k = 0; k < 4; ++k) u[r][k] = (float)__byte_perm(v, 0u, 0x4440u + k);
      }
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        const float4 xv = xp[(8 * e) * NT + t];
        const float sx = xsum ? xq[(8 * e) * NT + t] : __fadd_rn(__fadd_rn(xv.x, xv.y), __fadd_rn(xv.z, xv.w));
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          float q = __fmul_rn(u[r][0], xv.x);
          q = __fmaf_rn(u[r][1], xv.y, q);
          q = __fmaf_rn(u[r][2], xv.z, q);
          q = __fmaf_rn(u[r][3], xv.w, q);
          acc[r][t] = __fmaf_rn(q, sa[r], acc[r][t]);
          acc[r][t] = __fmaf_rn(-sb[r], sx, acc[r][t]);
        }
      }
    }
    xp += 16 * NT;
    if (xsum) xq += 16 * NT;
  }
}
// Q6K P16 panel: a step = the nibble vectors of block pair p (the low nibbles are block p's codes of K 4 j .., the high
// ones block p + 2's) with the chunk's vectors of high bits (loaded once per chunk, the next chunk's in flight during
// the second step), d · sc per row and 16-K group: acc = fma(Σ (q − 32)·x, d · sc, acc). A chunk's scales (8 groups x
// 16 rows) are made once per warp, lane (g, seg) four rows' each, into the warp's 128 floats of shared memory (sw: [8
// groups][16 rows]).
template <int NT>
__device__ __forceinline__ void panel_dot_q6k(const uint8_t* pan, int nch, int c0, int c1, const float* __restrict__ xs,
                                              float* sw, float (&acc)[4][NT]) {
  const int lane = threadIdx.x & 31, seg = lane & 3, j = lane >> 2;
  const int n = (c1 - c0) * 2;
  if (n <= 0) return;
  const uint8_t* tail = pan + (size_t)nch * kQ6KChunk;
  const float4* xp = reinterpret_cast<const float4*>(xs) + j * NT;
  uint4 d = ld_stream(pan + (size_t)c0 * kQ6KChunk + lane * 16);
  uint4 h = ld_stream(pan + (size_t)c0 * kQ6KChunk + 1024 + lane * 16), hn = h;
  for (int i = 0; i < n; ++i) {
    const int c = c0 + (i >> 1), p2 = i & 1;
    const uint8_t* ch = pan + (size_t)c * kQ6KChunk;
    if (!p2) {  // a chunk's first step: its high bits and scales
      if (i) h = hn;
      __syncwarp();  // (the chunk before is read)
      *reinterpret_cast<float4*>(sw + 16 * j + 4 * seg) = q6k_scale4(ch, tail + (size_t)(c >> 1) * 32, seg, j);
      __syncwarp();
    }
    const uint32_t wv[4] = {d.x, d.y, d.z, d.w}, hv[4] = {h.x, h.y, h.z, h.w};
    if (i + 1 < n) d = ld_stream((p2 ? ch + kQ6KChunk : ch + 512) + lane * 16);
    if (p2 && i + 1 < n) hn = ld_stream(ch + kQ6KChunk + 1024 + lane * 16);
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int b = p2 + 2 * e;
      const float4 s4 = *reinterpret_cast<const float4*>(sw + 16 * (2 * b + (j >= 4)) + 4 * seg);
      const float s[4] = {s4.x, s4.y, s4.z, s4.w};
      float u[4][4];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const uint32_t v = q6k_codes(wv[r], hv[r], e, b);
#pragma unroll
        for (int k = 0; k < 4; ++k) u[r][k] = (float)((int)__byte_perm(v, 0u, 0x4440u + k) - 32);
      }
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        const float4 xv = xp[(8 * b) * NT + t];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          float q = __fmul_rn(u[r][0], xv.x);
          q = __fmaf_rn(u[r][1], xv.y, q);
          q = __fmaf_rn(u[r][2], xv.z, q);
          q = __fmaf_rn(u[r][3], xv.w, q);
          acc[r][t] = __fmaf_rn(q, s[r], acc[r][t]);
        }
      }
    }
    if (p2) xp += 32 * NT;
  }
}
template <int NT>
__device__ __forceinline__ void reduce_rows8(float (&acc)[4][NT]) {
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      float v = acc[i][t];
      v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 4));
      v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 8));
      v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 16));
      acc[i][t] = v;
    }
}

struct GJob {  // one matrix of a GEMV launch
  const uint8_t* w;
  const float* x;           // fp32 rows (bf16 values), ldx floats apart
  const __nv_bfloat16* xb;  // or bf16 rows, ldx elements apart
  float* part;              // [ks][T][N] partial sums (ks > 1)
  float* y;                 // ks == 1: the result, ldy apart
  int N, K, ks, ldx, ldy;
  int bf16;    // the weights' format: kWE8S, kWBF16, kWQ5K, kWQ8B, kWQ6K
  int b0, bp;  // the launch's blocks of this matrix: the first, and how many a split of K has
  int kc;      // the first kc 128-K chunks only (0: all of K)
  int wi;      // graphs: the matrix's place in DynLayer::w
};
struct GJobs {
  GJob j[kMaxJobs];
  int n;
  // a launch with Q5K / Q6K matrices: the warps' scales at xf + kq_sw (128 floats each); with Q5K ones the staged rows'
  // sums of 4 K at xf + q5k_sum (0: not staged)
  int kq_sw, q5k_sum;
  QEpi q;
  const Dyn* dyn;  // graphs: the weights from dyn->lw
};

// A launch's blocks: per matrix, per split of K, bp blocks of kGemvWarps panels; rows [t0, t0 + NT) of every matrix.
// The launch bounds hold a thread to the registers that let an SM run two blocks (one beside a block of the side
// read): with more, the launches of the large matrices would run in turns.
// A step of the Q5K, Q6K and Q8B panels holds more values than those registers once NT > kGemvNarrowRows, and a value
// kept in the thread's memory instead costs the SM's memory port like any load: a call of those formats with a launch
// of more rows has blocks of kGemvWarpsWide panels, whose threads get the registers.
constexpr int kGemvWarps = 16;
constexpr int kGemvWarpsWide = 10;
constexpr int kGemvNarrowRows = 3;
constexpr size_t kGemvSmemTwo = 48 * 1024;  // a block's shared memory with which two fit on an SM
inline int gemv_warps(int nt, bool gguf) { return gguf && nt > kGemvNarrowRows ? kGemvWarpsWide : kGemvWarps; }
template <int NT, int W>
__global__ void __launch_bounds__(32 * W, 2) gemv_rows(GJobs J, int T, int t0) {
  extern __shared__ float xf[];
  int z = 0;
  while (z + 1 < J.n && (int)blockIdx.x >= J.j[z + 1].b0) ++z;
  const GJob& g = J.j[z];
  const uint8_t* const gw = gptr(J.dyn ? J.dyn->lw.w[g.wi] : g.w);
  const int b = blockIdx.x - g.b0, split = b / g.bp, panel0 = (b - split * g.bp) * W;
  const int nch = g.K / 128, nk = g.kc ? g.kc : nch;
  const int per = (nk + g.ks - 1) / g.ks, c0 = split * per, c1 = min(nk, c0 + per);
  const int ng = (c1 - c0) * 32;  // groups of 4 K
  for (int i = threadIdx.x; i < NT * ng; i += blockDim.x) {
    const int kg = i / NT, t = i - kg * NT;
    uint4 f;
    if (g.xb) {
      const uint2 v = *reinterpret_cast<const uint2*>(g.xb + (size_t)(t0 + t) * g.ldx + c0 * 128 + kg * 4);
      f = make_uint4(v.x << 16, v.x & 0xffff0000u, v.y << 16, v.y & 0xffff0000u);
    } else {
      f = *reinterpret_cast<const uint4*>(g.x + (size_t)(t0 + t) * g.ldx + c0 * 128 + kg * 4);
    }
    *reinterpret_cast<uint4*>(xf + (size_t)i * 4) = f;
    if (J.q5k_sum) {
      const float4 v = *reinterpret_cast<const float4*>(&f);
      xf[J.q5k_sum + i] = __fadd_rn(__fadd_rn(v.x, v.y), __fadd_rn(v.z, v.w));
    }
  }
  __syncthreads();
  const int panel = panel0 + (threadIdx.x >> 5);
  if (panel * 16 >= g.N) return;
  float acc[4][NT];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[i][t] = 0.f;
  if (g.bf16 == kWBF16)
    panel_dot_bf16<NT>(gw + kBF16Chunk * nch * panel, c0, c1, xf, acc);
  else if (g.bf16 == kWQ5K)
    panel_dot_q5k<NT>(gw + p16_panel_bytes(kWQ5K, nch) * panel, nch, c0, c1, xf, J.q5k_sum ? xf + J.q5k_sum : nullptr,
                      xf + J.kq_sw + (threadIdx.x >> 5) * 128, acc);
  else if (g.bf16 == kWQ8B)
    panel_dot_q8b<NT>(gw + kQ8BChunk * nch * panel, c0, c1, xf, acc);
  else if (g.bf16 == kWQ6K)
    panel_dot_q6k<NT>(gw + p16_panel_bytes(kWQ6K, nch) * panel, nch, c0, c1, xf,
                      xf + J.kq_sw + (threadIdx.x >> 5) * 128, acc);
  else
    panel_dot_e8s<NT>(gw + e8s_panel_bytes(nch) * panel, nch, c0, c1, xf, acc);
  reduce_rows8<NT>(acc);
  const int lane = threadIdx.x & 31;
  if (J.q.out && z == J.q.job) {
    if (lane >= 4) return;
    const QEpi& q = J.q;
    const int n = panel * 16 + lane * 4, d = n % q.D;
    const int pos = q.dyn ? q.dyn->pos : q.pos;
    const float* rope = q.dyn ? q.dyn->rope : q.rope;
    const int64_t rope_lo = q.dyn ? q.dyn->rope_lo : q.rope_lo;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      float v[4] = {acc[0][t], acc[1][t], acc[2][t], acc[3][t]};
      if (d >= q.D - q.R) {  // (four dims = two RoPE pairs, all in the RoPE part or none)
        const float* cs = rope + (size_t)(pos + t0 + t - rope_lo) * q.R + (d - (q.D - q.R));
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const float c = cs[2 * i], s = cs[2 * i + 1], x0 = v[2 * i], x1 = v[2 * i + 1];
          v[2 * i] = __fsub_rn(__fmul_rn(x0, c), __fmul_rn(x1, s));
          v[2 * i + 1] = __fadd_rn(__fmul_rn(x0, s), __fmul_rn(x1, c));
        }
      }
      *reinterpret_cast<uint2*>(q.out + (size_t)(t0 + t) * g.ldy + n) =
          make_uint2(pack2(__float2bfloat16_rn(v[0]), __float2bfloat16_rn(v[1])),
                     pack2(__float2bfloat16_rn(v[2]), __float2bfloat16_rn(v[3])));
    }
    return;
  }
  if (lane < 4)
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      float* dst = g.ks == 1 ? g.y + (size_t)(t0 + t) * g.ldy : g.part + ((size_t)split * T + t0 + t) * g.N;
      *reinterpret_cast<float4*>(dst + panel * 16 + lane * 4) = make_float4(acc[0][t], acc[1][t], acc[2][t], acc[3][t]);
    }
}
// every instance of the kernel: a call's launches share its blocks, so the wide blocks exist for every NT
template <class F>
void gemv_kernels(F&& f) {
#define XENO_GEMV_K(NT)         \
  f(gemv_rows<NT, kGemvWarps>); \
  f(gemv_rows<NT, kGemvWarpsWide>);
  XENO_GEMV_K(1)
  XENO_GEMV_K(2) XENO_GEMV_K(3) XENO_GEMV_K(4) XENO_GEMV_K(5) XENO_GEMV_K(6) XENO_GEMV_K(7) XENO_GEMV_K(8)
#undef XENO_GEMV_K
}
// rows [t0, t0 + nt) in blocks of `warps` panels (gemv_warps of the call's largest launch)
inline void gemv_launch(int nt, int warps, int blocks, size_t sm, cudaStream_t st, const GJobs& gj, int T, int t0) {
  switch (nt) {
#define XENO_GEMV_K(NT)                                                                \
  if (warps == kGemvWarpsWide)                                                         \
    gemv_rows<NT, kGemvWarpsWide><<<blocks, 32 * kGemvWarpsWide, sm, st>>>(gj, T, t0); \
  else                                                                                 \
    gemv_rows<NT, kGemvWarps><<<blocks, 32 * kGemvWarps, sm, st>>>(gj, T, t0);
    case 1:
      XENO_GEMV_K(1) break;
    case 2:
      XENO_GEMV_K(2) break;
    case 3:
      XENO_GEMV_K(3) break;
    case 4:
      XENO_GEMV_K(4) break;
    case 5:
      XENO_GEMV_K(5) break;
    case 6:
      XENO_GEMV_K(6) break;
    case 7:
      XENO_GEMV_K(7) break;
    default:
      XENO_GEMV_K(8) break;
#undef XENO_GEMV_K
  }
}

struct RJob {
  const float* part;
  float* y;           // fp32 sums (optional)
  __nv_bfloat16* yb;  // their bf16 rounding (optional)
  float* yh[2];       // device views of host rows (optional: the output rows of a decode step)
  int N, ks, ldy, ldh;
};
struct RJobs {
  RJob j[kMaxJobs];
  int n;
  // when set: every block fences its writes system-wide and counts itself; the last one publishes seq (or dyn->seq) in
  // the host flag (the step's completion: no copy, no flag kernel)
  unsigned* counter;
  volatile unsigned* flag;
  unsigned seq;
  const Dyn* dyn;
  unsigned* phase;  // when set: the call's number goes there (the GEMV before this reduce has read its matrices)
};
// y[t][n] = sum over ks (in order) of the partials; grid (ceil(N / 256), T, jobs)
__global__ void gemv_reduce(RJobs J, int T) {
  if (J.phase && !(blockIdx.x | blockIdx.y | blockIdx.z | threadIdx.x)) *J.phase = J.dyn ? J.dyn->seq : J.seq;
  const RJob& r = J.j[blockIdx.z];
  const int n = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
  if (n < r.N) {
    float s = r.part[(size_t)t * r.N + n];
    for (int k = 1; k < r.ks; ++k) s = __fadd_rn(s, r.part[((size_t)k * T + t) * r.N + n]);
    if (r.y) r.y[(size_t)t * r.ldy + n] = s;
    if (r.yb) r.yb[(size_t)t * r.ldy + n] = __float2bfloat16_rn(s);
    if (r.yh[0]) r.yh[0][(size_t)t * r.ldh + n] = s;
    if (r.yh[1]) r.yh[1][(size_t)t * r.ldh + n] = s;
  }
  if (!J.flag) return;
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned nb = gridDim.x * gridDim.y * gridDim.z;
    if (atomicAdd(J.counter, 1u) == nb - 1) {
      *J.counter = 0;
      __threadfence_system();
      *J.flag = J.dyn ? J.dyn->seq : J.seq;
    }
  }
}

}  // namespace
}  // namespace xeno::attn_cuda
