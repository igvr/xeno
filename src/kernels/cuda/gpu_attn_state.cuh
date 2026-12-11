// GpuAttn: query epilogues, KV entries, window ring and compressor kernels.
#pragma once
#include "kernels/cuda/gpu_attn_linear.cuh"
#include "kernels/cuda/gpu_attn_types.cuh"

namespace xeno::attn_cuda {
namespace {

// ---------------------------------------------------------------------------------------------------------------
// tensor-core helpers
__device__ __forceinline__ void mma16816(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t ld32(const __nv_bfloat16* p) { return *reinterpret_cast<const uint32_t*>(p); }

// ---------------------------------------------------------------------------------------------------------------
// row-wise pieces of the q path

// q_norm: qb = bf16(rmsnorm(qa, w)) as bf16 rows, and their fp32 values when qf is set; one block per row, the sum of
// squares over the block (block_sum)
__global__ void qnorm_rows(const float* __restrict__ qa, int ldqa, const float* __restrict__ w, int n, float eps,
                           __nv_bfloat16* __restrict__ qb, float* __restrict__ qf, unsigned* phase, unsigned seq,
                           const Dyn* dyn) {
  __shared__ float red[32];
  if (phase && !(blockIdx.x | threadIdx.x)) *phase = dyn ? dyn->seq : seq;  // (the first input projections are done)
  if (dyn) w = dyn->lw.q_norm;
  const int t = blockIdx.x;
  const float* x = qa + (size_t)t * ldqa;
  float ss = 0.f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) ss = __fmaf_rn(x[i], x[i], ss);
  const float r = rms_of(block_sum(ss, red), n, eps);
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const float y = __fmul_rn(__fmul_rn(x[i], r), __ldg(w + i));
    const __nv_bfloat16 b = __float2bfloat16_rn(y);
    qb[(size_t)t * n + i] = b;
    if (qf) qf[(size_t)t * n + i] = __bfloat162float(b);
  }
}

// attention queries: RoPE on the last R dims of every head, bf16 rows [T][H][D]; grid (T, H), block 64
__global__ void q_post(const float* __restrict__ q, int H, int D, int R, const float* __restrict__ rope,
                       int64_t rope_lo, int pos, __nv_bfloat16* __restrict__ out, const Dyn* dyn, unsigned* phase,
                       unsigned seq) {
  if (phase && !(blockIdx.x | blockIdx.y | threadIdx.x)) *phase = dyn ? dyn->seq : seq;  // (the call's side read goes)
  if (dyn) pos = dyn->pos, rope_lo = dyn->rope_lo, rope = dyn->rope;
  const int t = blockIdx.x, h = blockIdx.y;
  const float* x = q + ((size_t)t * H + h) * D;
  __nv_bfloat16* o = out + ((size_t)t * H + h) * D;
  const float* cs = rope + (size_t)(pos + t - rope_lo) * R;
  for (int i = threadIdx.x; i < D - R; i += blockDim.x) o[i] = __float2bfloat16_rn(x[i]);
  for (int i = threadIdx.x; i < R / 2; i += blockDim.x) {
    const float c = cs[2 * i], s = cs[2 * i + 1];
    const float a = x[D - R + 2 * i], b = x[D - R + 2 * i + 1];
    o[D - R + 2 * i] = __float2bfloat16_rn(__fsub_rn(__fmul_rn(a, c), __fmul_rn(b, s)));
    o[D - R + 2 * i + 1] = __float2bfloat16_rn(__fadd_rn(__fmul_rn(a, s), __fmul_rn(b, c)));
  }
}

// index queries: RoPE, fp4 quant-sim per 32 -> bf16 (exact); weights scaled. grid (T), one thread per (head, 32-block)
// (the RoPE dims are whole 32-blocks: R a multiple of 32)
__global__ void iq_post(const float* __restrict__ iq, int IH, int ID, int R, const float* __restrict__ rope,
                        int64_t rope_lo, int pos, __nv_bfloat16* __restrict__ out, float* __restrict__ iw, float wscale,
                        const Dyn* dyn, unsigned* phase, unsigned seq) {
  if (phase && !(blockIdx.x | threadIdx.x))
    *phase = dyn ? dyn->seq : seq;  // (queries written by wq_b's GEMV: the side read goes)
  if (dyn) pos = dyn->pos, rope_lo = dyn->rope_lo, rope = dyn->rope;
  const int t = blockIdx.x, nb = ID / 32;
  const float* cs = rope + (size_t)(pos + t - rope_lo) * R;
  for (int it = threadIdx.x; it < IH * nb; it += blockDim.x) {
    const int h = it / nb, b = it % nb, d0 = b * 32;
    float x[32];
    const float* src = iq + ((size_t)t * IH + h) * ID + d0;
#pragma unroll
    for (int i = 0; i < 32; ++i) x[i] = src[i];
    if (d0 >= ID - R) rope_pairs(x, cs + (d0 - (ID - R)), 32, false);
    fp4_sim32(x, nullptr);
    __nv_bfloat16* o = out + ((size_t)t * IH + h) * ID + d0;
#pragma unroll
    for (int i = 0; i < 32; i += 2)
      *reinterpret_cast<uint32_t*>(o + i) = pack2(__float2bfloat16_rn(x[i]), __float2bfloat16_rn(x[i + 1]));
    if (b == 0) iw[(size_t)t * IH + h] = __fmul_rn(iw[(size_t)t * IH + h], wscale);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// state: window entries. kv rows [T][D] -> rmsnorm(kv_norm), RoPE at pos + t, kv41w into slot t of kve. grid (T), 128
__global__ void kv_entries(const float* __restrict__ kv, int D, int R, const float* __restrict__ w, float eps,
                           const float* __restrict__ rope, int64_t rope_lo, int pos, uint8_t* __restrict__ kve,
                           const Dyn* dyn, unsigned* phase, unsigned seq) {
  if (phase && !(blockIdx.x | threadIdx.x))
    *phase = dyn ? dyn->seq : seq;  // (queries written by wq_b's GEMV: the side read goes)
  if (dyn) pos = dyn->pos, rope_lo = dyn->rope_lo, rope = dyn->rope, w = dyn->lw.kv_norm;
  __shared__ float x[1024];
  __shared__ float red[32];
  const int t = blockIdx.x;
  float ss = 0.f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    const float v = kv[(size_t)t * D + i];
    x[i] = v;
    ss = __fmaf_rn(v, v, ss);
  }
  const float rs = rms_of(block_sum(ss, red), D, eps);
  for (int i = threadIdx.x; i < D; i += blockDim.x) x[i] = __fmul_rn(__fmul_rn(x[i], rs), w[i]);
  __syncthreads();
  {
    const float* cs = rope + (size_t)(pos + t - rope_lo) * R;
    for (int i = threadIdx.x; i < R / 2; i += blockDim.x) rope_pairs(x + D - R + 2 * i, cs + 2 * i, 2, false);
  }
  __syncthreads();
  uint8_t* e = kve + (size_t)t * kSlot;
  int8_t* ex = reinterpret_cast<int8_t*>(e + D);
  for (int b = threadIdx.x; b < D / 32; b += blockDim.x) {  // kv41w_pack_ref per 32-block
    float* xb = x + b * 32;
    float amax = 0.f;
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(xb[i]));
    const float s = pow2_ceil(__fdiv_rn(fmaxf(amax, 1e-4f), 448.f));
    const float inv = __fdiv_rn(1.f, s);
    for (int i = 0; i < 32; ++i) {
      const float y = e4m3_round(clampf(__fmul_rn(xb[i], inv), -448.f, 448.f));
      e[b * 32 + i] = e4m3_code(y);
    }
    ex[b] = (int8_t)pow2_log(s);
  }
  for (int i = D + D / 32 + threadIdx.x; i < kSlot; i += blockDim.x) e[i] = 0;  // the slot's padding (state blob bytes)
}

// window commit: ring slots of positions pos + t, t in [t0, T)
__global__ void ring_commit(const uint8_t* __restrict__ kve, uint8_t* __restrict__ ring, int W, int pos, int t0, int T,
                            const Dyn* dyn) {
  if (dyn) pos = dyn->pos, ring = dyn->ring;
  const int t = t0 + blockIdx.x;
  if (t >= T) return;
  const uint4* s = reinterpret_cast<const uint4*>(kve + (size_t)t * kSlot);
  uint4* d = reinterpret_cast<uint4*>(ring + (size_t)((pos + t) % W) * kSlot);
  for (int i = threadIdx.x; i < kSlot / 16; i += blockDim.x) d[i] = s[i];
}

// a recorded step's ring slots before it writes them: rec[t - t0] = ring[(pos + t) % W], t in [t0, T)
__global__ void ring_record(const uint8_t* __restrict__ ring, uint8_t* __restrict__ rec, int W, int pos, int t0, int T,
                            const Dyn* dyn) {
  if (dyn) pos = dyn->pos, ring = dyn->ring, rec = dyn->rec_ring;
  const int t = t0 + blockIdx.x;
  if (t >= T) return;
  const uint4* sp = reinterpret_cast<const uint4*>(ring + (size_t)((pos + t) % W) * kSlot);
  uint4* dp = reinterpret_cast<uint4*>(rec + (size_t)(t - t0) * kSlot);
  for (int i = threadIdx.x; i < kSlot / 16; i += blockDim.x) dp[i] = sp[i];
}

// compressor: completed block B (positions [B r, B r + r)) -> compressed entry B and index key B. grid (blocks),
// block max(D, 128) threads. Rows q >= pos come from the step's projections, earlier ones from the carried state rows.
struct CompArgs {
  const float *ckv, *csc;      // [T][D]
  const float *st_kv, *st_sc;  // [r][D] carried rows
  const float *c_norm, *k_norm;
  const __nv_bfloat16* wk;  // [ID][D]
  const float* rope;        // compressed table rows
  int64_t rope_lo;
  uint8_t* comp;   // [cap][288]
  uint8_t* icomp;  // groups of 16
  int D, R, ID, r, pos;
  int64_t B0;
  float eps;
  const Dyn* dyn;  // graphs: pos from it, B0 = pos / r, blocks past the completed ones exit
  int T;
};
__global__ void __launch_bounds__(512) comp_blocks(CompArgs a) {
  __shared__ float lat[1024];
  __shared__ float k[128];
  __shared__ float scal[2];
  if (a.dyn) {
    a.pos = a.dyn->pos, a.rope_lo = a.dyn->rope_lo;
    a.st_kv = a.dyn->st_kv, a.st_sc = a.dyn->st_sc, a.rope = a.dyn->rope_c, a.comp = a.dyn->comp,
    a.icomp = a.dyn->icomp;
    a.c_norm = a.dyn->lw.c_norm, a.k_norm = a.dyn->lw.k_norm, a.wk = a.dyn->lw.wk;
    a.B0 = a.pos / a.r;
    if (a.B0 + (int64_t)blockIdx.x >= ((int64_t)a.pos + a.T) / a.r) return;
  }
  const int64_t B = a.B0 + blockIdx.x;
  const int D = a.D, d = threadIdx.x, r = a.r;
  if (d < D) {
    if (r == 1) {
      lat[d] = a.ckv[(size_t)(B - a.pos) * D + d];
    } else {  // softmax_pool over the block's r rows
      auto row_kv = [&](int j) {
        const int64_t q = B * r + j;
        return q >= a.pos ? a.ckv[(size_t)(q - a.pos) * D + d] : a.st_kv[(size_t)(q % r) * D + d];
      };
      auto row_sc = [&](int j) {
        const int64_t q = B * r + j;
        return q >= a.pos ? a.csc[(size_t)(q - a.pos) * D + d] : a.st_sc[(size_t)(q % r) * D + d];
      };
      float m = -INFINITY;
      for (int j = 0; j < r; ++j) m = fmaxf(m, row_sc(j));
      float den = 0.f, num = 0.f;
      for (int j = 0; j < r; ++j) {
        const float e = expf(__fsub_rn(row_sc(j), m));
        den = __fadd_rn(den, e);
        num = __fmaf_rn(e, row_kv(j), num);
      }
      lat[d] = __fdiv_rn(num, den);
    }
  }
  __syncthreads();
  if (threadIdx.x < 32) {  // c_norm scale
    const float rr = rms_scale16(lat, D, a.eps, threadIdx.x & 15);
    if (threadIdx.x == 0) scal[0] = rr;
  }
  __syncthreads();
  if (d < D) lat[d] = __fmul_rn(__fmul_rn(lat[d], scal[0]), __ldg(a.c_norm + d));
  __syncthreads();
  // k[i] = wk[i] . lat (matvec_bf16_rows: 16 fma lanes, reduce_add tree): a half warp per row
  {
    const int hw = threadIdx.x >> 4, l = threadIdx.x & 15, nhw = blockDim.x >> 4;
    for (int i = hw; i < a.ID; i += nhw) {
      const __nv_bfloat16* wr = a.wk + (size_t)i * D;
      float acc = 0.f;
      for (int j = l; j < D; j += 16) acc = __fmaf_rn(__bfloat162float(__ldg(wr + j)), lat[j], acc);
      const float s = reduce16_cpu(acc, l);
      if (l == 0) k[i] = s;
    }
  }
  __syncthreads();
  const float* cs = a.rope + (size_t)(B * r - a.rope_lo) * a.R;
  if (threadIdx.x < 32) {
    const float rr = rms_scale16(k, a.ID, a.eps, threadIdx.x & 15);
    if (threadIdx.x == 0) scal[1] = rr;
  }
  __syncthreads();
  if (d < a.ID) k[d] = __fmul_rn(__fmul_rn(k[d], scal[1]), __ldg(a.k_norm + d));
  __syncthreads();
  if (threadIdx.x == 0) {
    rope_pairs(k + a.ID - a.R, cs, a.R, false);
    rope_pairs(lat + D - a.R, cs, a.R, false);
  }
  __syncthreads();
  // index key: fp4 per 32 into the grouped cache (idx_store_grouped), one thread per 32-block
  if (threadIdx.x < a.ID / 32) {
    const int b = threadIdx.x;
    uint8_t codes[32];
    float tmp[32];
    for (int i = 0; i < 32; ++i) tmp[i] = k[b * 32 + i];
    const int e = fp4_sim32(tmp, codes);
    uint8_t* grp = a.icomp + (size_t)(B / kIdxGroup) * kIdxGroupBytes;
    const int lane = (int)(B % kIdxGroup);
    for (int u = 0; u < 8; ++u) {
      uint8_t* p = grp + ((size_t)(b * 8 + u) * 16 + lane) * 2;
      p[0] = (uint8_t)(codes[4 * u] | (codes[4 * u + 1] << 4));
      p[1] = (uint8_t)(codes[4 * u + 2] | (codes[4 * u + 3] << 4));
    }
    reinterpret_cast<int8_t*>(grp + 4 * 8 * 16 * 2)[b * 16 + lane] = (int8_t)e;
  }
  // compressed entry: kv41c_pack_ref, one thread per 16-group
  if (threadIdx.x >= 32 && threadIdx.x < 32 + D / 16) {
    const int g = threadIdx.x - 32;
    uint8_t* ent = a.comp + (size_t)B * kCompBytes;
    const float* x = lat + g * 16;
    float amax = 0.f;
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(x[i]));
    const float s = e4m3_round(__fdiv_rn(fmaxf(amax, 6.f * 0x1p-9f), 6.f));
    uint8_t q[16];
    for (int i = 0; i < 16; ++i) q[i] = e2m1_code(clampf(__fdiv_rn(x[i], s), -6.f, 6.f));
    for (int i = 0; i < 8; ++i) ent[g * 8 + i] = (uint8_t)(q[2 * i] | (q[2 * i + 1] << 4));
    ent[D / 2 + g] = e4m3_code(s);
  }
}

// carried compressor rows after the step: positions [max(pos, pos + T - r), pos + T) into slot q % r
__global__ void comp_tail(const float* __restrict__ ckv, const float* __restrict__ csc, float* __restrict__ st_kv,
                          float* __restrict__ st_sc, int D, int r, int pos, int T, const Dyn* dyn) {
  if (dyn) pos = dyn->pos, st_kv = dyn->st_kv, st_sc = dyn->st_sc;
  const int q = max(pos, pos + T - r) + blockIdx.x;
  if (q >= pos + T) return;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    st_kv[(size_t)(q % r) * D + d] = ckv[(size_t)(q - pos) * D + d];
    st_sc[(size_t)(q % r) * D + d] = csc[(size_t)(q - pos) * D + d];
  }
}

}  // namespace
}  // namespace xeno::attn_cuda
