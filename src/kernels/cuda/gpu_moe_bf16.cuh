// GpuMoe: the large-M (tensor-core) path's kernels: expert weights decoded to dense bf16 rows (P16, GGUF rows, GGUF
// panels), the rows gathered to bf16, the SwiGLU activation, the weighted scatter-add. Included by gpu_moe_prefill.cu.
#pragma once
#include "kernels/cuda/ggml/ggml_cuda_quants.cuh"
#include "kernels/cuda/gpu_moe_types.cuh"

namespace xeno::moe_cuda {
namespace {

// ---- large-M experts (prefill chunks): bf16 copies of the weights + cuBLAS tensor-core GEMMs
// P16 panels → dense bf16 rows [N][K] (exact for F4 / E8S).
// One block per (panel, chunk), 256 threads: row r = t / 16, 8 consecutive K each.
__global__ void k_p16_to_bf16(const uint8_t* __restrict__ W, int fmt, int nch, int N, __nv_bfloat16* __restrict__ out) {
  const int p = blockIdx.x, c = blockIdx.y, t = threadIdx.x, r = t >> 4, k8 = (t & 15) * 8;
  const int row = p * 16 + r;
  if (row >= N) return;
  const uint8_t* pan = W + panel_bytes(fmt, nch) * p;
  float v[8];
  if (fmt == kF4) {  // vector 4b + j: K = 32b + 8j + q (low nibble of byte q), +4 (high nibble); scales [b][r] e8m0
    const uint8_t* ch = pan + (size_t)c * kF4Chunk;
    const int b = k8 / 32, j = (k8 % 32) / 8;
    const uint32_t w = *reinterpret_cast<const uint32_t*>(ch + (b * 4 + j) * 64 + 4 * r);
    const float sc = __int_as_float((int)((uint32_t)ch[16 * 64 + b * 16 + r] << 23));
    const float lut[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[i] = lut[(w >> (8 * i)) & 15] * sc;
      v[i + 4] = lut[(w >> (8 * i + 4)) & 15] * sc;
    }
  } else {  // E8S: vector v: K = 4v + q at byte 16(r/4) + 8(q/2) + 2(r%4) + q%2; an e8m0 byte per 32-K sub-block
    const uint8_t* ch = pan + (size_t)c * kE8Chunk;  // (k8 .. k8 + 7 lie in one)
    const float sc = __int_as_float((int)((uint32_t)pan[(size_t)nch * kE8Chunk + c * 4 + k8 / 32] << 23));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int kk = k8 + i, q = kk % 4;
      const uint8_t b = ch[(kk / 4) * 64 + 16 * (r / 4) + 8 * (q / 2) + 2 * (r % 4) + q % 2];
      __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)b, __NV_E4M3);
      v[i] = __half2float(*reinterpret_cast<__half*>(&hr)) * sc;
    }
  }
  __nv_bfloat16* o = out + (size_t)row * nch * 128 + c * 128 + k8;
#pragma unroll
  for (int i = 0; i < 8; ++i) o[i] = __float2bfloat16_rn(v[i]);
}

// rows [N][K] of a GGUF type → bf16 [N][K]: llama.cpp's dequantize_block_* (convert.cu), one 256-K block per grid block
template <ggml_type type>
__global__ void gg_to_bf16_k(const void* __restrict__ vx, __nv_bfloat16* __restrict__ yy) {
  const int64_t i = blockIdx.x;
  if constexpr (type == GGML_TYPE_IQ2_XXS)
    dequantize_iq2_xxs(vx, i, yy + i * QK_K, threadIdx.x);
  else if constexpr (type == GGML_TYPE_IQ2_XS)
    dequantize_iq2_xs(vx, i, yy + i * QK_K, threadIdx.x);
  else if constexpr (type == GGML_TYPE_IQ2_S)
    dequantize_iq2_s(vx, i, yy + i * QK_K, threadIdx.x);
  else if constexpr (type == GGML_TYPE_IQ3_XXS)
    dequantize_iq3_xxs(vx, i, yy + i * QK_K, threadIdx.x);
  else if constexpr (type == GGML_TYPE_Q5_K)
    dequantize_q5_K(vx, i, yy + i * QK_K, threadIdx.x);
  else if constexpr (type == GGML_TYPE_IQ1_S)
    dequantize_iq1_s(vx, i, yy + i * QK_K, threadIdx.x);
  else if constexpr (type == GGML_TYPE_Q2_K)
    dequantize_q2_K(vx, i, yy + i * QK_K, threadIdx.x);
  else if constexpr (type == GGML_TYPE_Q6_K)
    dequantize_q6_K(vx, i, yy + i * QK_K, threadIdx.x);
}
// Q8_0: convert.cu's dequantize_block<QK8_0, QR8_0, dequantize_q8_0> for contiguous rows (two values per thread)
__global__ void gg_q8_0_to_bf16_k(const void* __restrict__ vx, __nv_bfloat16* __restrict__ y, int64_t n) {
  const int64_t i00 = 2 * ((int64_t)blockDim.x * blockIdx.x + threadIdx.x);
  if (i00 >= n) return;
  float2 v;
  dequantize_q8_0(vx, i00 / QK8_0, (int)(i00 % QK8_0), v);
  y[i00] = ggml_cuda_cast<__nv_bfloat16>(v.x);
  y[i00 + 1] = ggml_cuda_cast<__nv_bfloat16>(v.y);
}
static void gg_to_bf16(const void* w, int fmt, int N, int K, __nv_bfloat16* out, cudaStream_t st) {
  const int nb = (int)((size_t)N * K / QK_K);
  switch (fmt) {
    case kIQ2XXS:
      gg_to_bf16_k<GGML_TYPE_IQ2_XXS><<<nb, 32, 0, st>>>(w, out);
      break;
    case kIQ2XS:
      gg_to_bf16_k<GGML_TYPE_IQ2_XS><<<nb, 32, 0, st>>>(w, out);
      break;
    case kIQ2S:
      gg_to_bf16_k<GGML_TYPE_IQ2_S><<<nb, 32, 0, st>>>(w, out);
      break;
    case kIQ3XXS:
      gg_to_bf16_k<GGML_TYPE_IQ3_XXS><<<nb, 32, 0, st>>>(w, out);
      break;
    case kQ5K:
      gg_to_bf16_k<GGML_TYPE_Q5_K><<<nb, 64, 0, st>>>(w, out);
      break;
    case kIQ1S:
      gg_to_bf16_k<GGML_TYPE_IQ1_S><<<nb, 32, 0, st>>>(w, out);
      break;
    case kQ2K:
      gg_to_bf16_k<GGML_TYPE_Q2_K><<<nb, 64, 0, st>>>(w, out);
      break;
    case kQ6K:
      gg_to_bf16_k<GGML_TYPE_Q6_K><<<nb, 64, 0, st>>>(w, out);
      break;
    default: {
      const int64_t n = (int64_t)N * K;
      gg_q8_0_to_bf16_k<<<(unsigned)((n / 2 + 255) / 256), 256, 0, st>>>(w, out, n);
    }
  }
}

// ---- GGUF experts streamed from the CPU's panels (kernels/cpu/gguf_quants.h has the layout) → bf16 rows [N][K]:
// ggml's values (d · (ls + ½) · ¼ · grid · sign and the like; the same floats llama.cpp's dequantize_* give the rows)
__device__ __forceinline__ uint32_t gg_ksigns(uint32_t s7) { return s7 | (__popc(s7) & 1u) << 7; }
__device__ __forceinline__ int gg_q5k_scale_min(const uint8_t* q, int ib, int& m) {  // ggml get_scale_min_k4
  if (ib < 4) {
    m = q[ib + 4] & 63;
    return q[ib] & 63;
  }
  m = (q[ib + 4] >> 4) | ((q[ib] >> 6) << 4);
  return (q[ib + 4] & 0xF) | ((q[ib - 4] >> 6) << 4);
}

// one block per (panel, chunk), 256 threads: row r = t / 16 of the panel, K 8 (t % 16) .. + 8 of the chunk
__global__ void k_gguf_panels_to_bf16(const uint8_t* __restrict__ W, int fmt, int nch, int N,
                                      __nv_bfloat16* __restrict__ out) {
  const int p = blockIdx.x, c = blockIdx.y, t = threadIdx.x, r = t >> 4, k8 = (t & 15) * 8;
  const int row = p * 16 + r;
  if (row >= N) return;
  const uint8_t* pan = W + gguf_panel_bytes(fmt, nch) * p;
  const int b = k8 / 32, j = (k8 % 32) / 8, h = r >> 3, rr = r & 7;
  float v[8];
  if (fmt == kQ5K) {
    const uint8_t* ch = pan + (size_t)c * 1280;
    const uint8_t* T = pan + (size_t)nch * 1280 + (size_t)(c >> 1) * 256;
    const float d = __half2float(reinterpret_cast<const __half*>(T)[r]),
                dmin = __half2float(reinterpret_cast<const __half*>(T + 32)[r]);
    uint8_t q[12];
    for (int i = 0; i < 12; ++i) q[i] = T[64 + 16 * i + r];
    int m;
    const int sc = gg_q5k_scale_min(q, (c & 1) * 4 + b, m);
    const float d1 = d * sc, m1 = dmin * m;  // ggml dequantize_row_q5_K: d1 * q - m1
    const int pp = b >> 1, e = b & 1;
    for (int jv = 0; jv < 2; ++jv) {
      const int vj = 2 * j + jv;
      const uint32_t wv = *reinterpret_cast<const uint32_t*>(ch + 64 * (8 * pp + vj) + 4 * r);
      const uint64_t mk = *reinterpret_cast<const uint64_t*>(ch + 1024 + 8 * (8 * b + vj));
      for (int i = 0; i < 4; ++i) {
        const uint32_t by = (wv >> (8 * i)) & 255u;
        const int u = (int)(e ? by >> 4 : by & 15u) + (int)((mk >> (4 * r + i)) & 1u) * 16;
        v[4 * jv + i] = d1 * u - m1;
      }
    }
  } else if (fmt == kQ2K) {  // ggml dequantize_row_q2_K: dl * q - ml
    const uint8_t* ch = pan + (size_t)c * 640;
    const uint8_t* T = pan + (size_t)nch * 640 + (size_t)(c >> 1) * 64;
    const float d = __half2float(reinterpret_cast<const __half*>(T)[r]),
                dmin = __half2float(reinterpret_cast<const __half*>(T + 32)[r]);
    const uint32_t s = ch[512 + 16 * (2 * b + (j >= 2)) + r];
    const float dl = d * (float)(s & 0xF), ml = dmin * (float)(s >> 4);
    for (int i = 0; i < 8; ++i) {
      const int l = 8 * j + i;
      v[i] = dl * (float)((ch[64 * (l / 4) + 4 * r + (l & 3)] >> (2 * b)) & 3) - ml;
    }
  } else if (fmt == kQ6K) {  // ggml dequantize_row_q6_K: d * sc * (q - 32)
    const uint8_t* ch = pan + (size_t)c * 1664;
    const float d = __half2float(reinterpret_cast<const __half*>(pan + (size_t)nch * 1664 + (size_t)(c >> 1) * 32)[r]);
    const int sc = (int8_t)ch[1536 + 16 * (2 * b + (j >= 2)) + r];
    const int p6 = b & 1, nib = b >> 1;
    for (int i = 0; i < 8; ++i) {
      const int l = 8 * j + i, o = 4 * r + (l & 3);
      const uint32_t ql = ch[64 * (8 * p6 + l / 4) + o], qh = ch[1024 + 64 * (l / 4) + o];
      const int q = (int)((nib ? ql >> 4 : ql & 15u) | ((qh >> (2 * b)) & 3u) << 4) - 32;
      v[i] = d * sc * q;
    }
  } else if (fmt == kIQ1S) {  // ggml dequantize_row_iq1_s: dl * (grid + delta)
    const uint8_t* ch = pan + (size_t)c * 384;
    const float d = __half2float(reinterpret_cast<const __half*>(pan + (size_t)nch * 384 + (size_t)(c >> 1) * 32)[r]);
    const uint32_t qh = *reinterpret_cast<const uint16_t*>(ch + 256 + 32 * b + 16 * h + 2 * rr);
    const float dl = d * (float)(2 * ((qh >> 12) & 7) + 1);
    const float delta = qh & 0x8000 ? -1.f - 0.125f : -1.f + 0.125f;
    const uint32_t g = iq1s_grid_gpu[ch[64 * b + 32 * h + 8 * j + rr] | ((qh >> (3 * j)) & 7u) << 8];
    for (int i = 0; i < 8; ++i) v[i] = dl * ((float)((g >> (8 * (i & 3) + 4 * (i >> 2))) & 15u) + delta);
  } else if (fmt == kQ8B) {
    const uint8_t* ch = pan + (size_t)c * 2176;
    const float d = __half2float(reinterpret_cast<const __half*>(ch + 2048)[16 * b + r]);
    for (int jv = 0; jv < 2; ++jv) {
      const uint32_t wv = *reinterpret_cast<const uint32_t*>(ch + 64 * (k8 / 4 + jv) + 4 * r);
      for (int i = 0; i < 4; ++i) v[4 * jv + i] = (float)((int)((wv >> (8 * i)) & 255u) - 128) * d;
    }
  } else {
    const size_t CH = fmt == kIQ2XXS ? 512 : fmt == kIQ2XS ? 576 : fmt == kIQ2S ? 640 : 768;
    const uint8_t* ch = pan + (size_t)c * CH;
    const float d = __half2float(reinterpret_cast<const __half*>(pan + (size_t)nch * CH + (size_t)(c >> 1) * 32)[r]);
    const uint8_t* g8;
    uint8_t g3[8];
    uint32_t s8;
    float db;
    if (fmt == kIQ2XXS || fmt == kIQ3XXS) {
      const uint8_t* hb = ch + 128 * b + 64 * h;
      const uint32_t sw =
          *reinterpret_cast<const uint32_t*>(fmt == kIQ2XXS ? hb + 32 + 4 * rr : ch + 512 + 64 * b + 32 * h + 4 * rr);
      s8 = gg_ksigns((sw >> (7 * j)) & 127u);
      if (fmt == kIQ2XXS) {
        db = d * (0.5f + (sw >> 28)) * 0.25f;  // ggml dequantize_row_iq2_xxs
        g8 = reinterpret_cast<const uint8_t*>(iq2xxs_grid + hb[8 * j + rr]);
      } else {
        db = d * (0.5f + (sw >> 28)) * 0.5f;  // dequantize_row_iq3_xxs
        const uint32_t a0 = iq3xxs_grid[hb[16 * j + 2 * rr]], a1 = iq3xxs_grid[hb[16 * j + 2 * rr + 1]];
        for (int i = 0; i < 4; ++i) g3[i] = (uint8_t)(a0 >> (8 * i)), g3[4 + i] = (uint8_t)(a1 >> (8 * i));
        g8 = g3;
      }
    } else if (fmt == kIQ2XS) {
      const uint32_t q = reinterpret_cast<const uint16_t*>(ch + 128 * b + 64 * h)[8 * j + rr];
      g8 = reinterpret_cast<const uint8_t*>(iq2xs_grid + (q & 511u));
      s8 = gg_ksigns(q >> 9);
      db = d * (0.5f + ((ch[512 + 16 * b + r] >> (j < 2 ? 0 : 4)) & 15)) * 0.25f;
    } else {  // IQ2S
      const uint32_t lo = ch[64 * b + 32 * h + 8 * j + rr], qh = ch[512 + 16 * b + r];
      g8 = reinterpret_cast<const uint8_t*>(iq2s_grid + (lo | ((qh >> (2 * j)) & 3u) << 8));
      s8 = ch[256 + 64 * b + 32 * h + 8 * j + rr];
      db = d * (0.5f + ((ch[576 + 16 * b + r] >> (j < 2 ? 0 : 4)) & 15)) * 0.25f;
    }
    for (int i = 0; i < 8; ++i) v[i] = db * g8[i] * (s8 >> i & 1 ? -1.f : 1.f);
  }
  __nv_bfloat16* o = out + (size_t)row * nch * 128 + c * 128 + k8;
  for (int i = 0; i < 8; ++i) o[i] = __float2bfloat16(v[i]);
}

// X[i] = bf16(x[tok[i]])
__global__ void k_gather_bf16(const float* __restrict__ x, const int* __restrict__ tok, int M, int dim,
                              __nv_bfloat16* __restrict__ X) {
  const int i = blockIdx.x;
  if (i >= M) return;
  const float* xr = x + (size_t)tok[i] * dim;
  for (int d = threadIdx.x; d < dim; d += blockDim.x) X[(size_t)i * dim + d] = __float2bfloat16_rn(xr[d]);
}

// H[i][r] = bf16(silu(min(g, L)) · clamp(u, -L, L) · wt[i]),  g = GU[i][r], u = GU[i][inter + r]
__global__ void k_act_bf16(const float* __restrict__ GU, int M, int inter, float limit, const float* __restrict__ wt,
                           __nv_bfloat16* __restrict__ H) {
  const int i = blockIdx.x;
  if (i >= M) return;
  const float w = wt[i];
  for (int r = threadIdx.x; r < inter; r += blockDim.x) {
    float g = GU[(size_t)i * 2 * inter + r], u = GU[(size_t)i * 2 * inter + inter + r];
    if (limit > 0.f) {
      u = fminf(fmaxf(u, -limit), limit);
      g = fminf(g, limit);
    }
    H[(size_t)i * inter + r] = __float2bfloat16_rn(g / (1.f + __expf(-g)) * u * w);
  }
}

// ysum[tok[i]] += Y[i]   (an expert lists each token once: no conflicts within a launch)
__global__ void k_scatter_add(const float* __restrict__ Y, const int* __restrict__ tok, int M, int dim,
                              float* __restrict__ ysum) {
  const int i = blockIdx.x;
  if (i >= M) return;
  float* yo = ysum + (size_t)tok[i] * dim;
  for (int d = threadIdx.x * 4; d < dim; d += blockDim.x * 4) {
    float4 a = *reinterpret_cast<const float4*>(yo + d), b = *reinterpret_cast<const float4*>(Y + (size_t)i * dim + d);
    *reinterpret_cast<float4*>(yo + d) = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
  }
}

}  // namespace
}  // namespace xeno::moe_cuda
