// GpuMoe: CEEPUQ and F4I experts streamed in prefill, computed exactly as the CPU computes them: tile decode,
// int8 tensor-core products (k_xmm), activations. Included by gpu_moe_stream.cu only.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "kernels/cuda/cuda_check.h"
#include "kernels/cuda/gpu_moe_types.cuh"

namespace xeno::moe_cuda {
namespace {

// ---- CEEPUQ records (kernels/cpu/ceepuq.h, format v3 / v4) of streamed prefill experts: their tiles decoded as
// decode_matrix does (ring windows, GF(2^8) product byte, table / s256 value, fp16 row and column-block scales)
__constant__ int8_t c_ceepuq_tab[5][128];
__constant__ int c_ceepuq_s256;
__device__ __forceinline__ int ceepuq_tile_K(int K2, int rt, int ct) { return (K2 + ((rt + ct) & K2 & 1)) >> 1; }
__device__ __forceinline__ int ceepuq_kmap_rows(int N, int ph) { return (16 * ph + N + 127) / 128; }
__device__ __forceinline__ size_t ceepuq_header_bytes(int N, int Kd, int ph) {
  return ((size_t)8 + (size_t)ceepuq_kmap_rows(N, ph) * (Kd / 128) + 2 * (size_t)N + 2 * (size_t)(Kd / 128) + 63) &
         ~(size_t)63;
}
__device__ __forceinline__ size_t ceepuq_strip_offset(const uint8_t* kmap, int ncb, int ph, int rt) {
  size_t off = 0;
  for (int g = ph, ge = rt + ph; g < ge;) {
    const int kr = g >> 3, n = min(ge, (kr + 1) * 8) - g;
    size_t sb = 0;
    for (int cb = 0; cb < ncb; ++cb) sb += 128 * (size_t)kmap[kr * ncb + cb];
    off += (size_t)n * sb;
    g += n;
  }
  return off;
}
// pair blob offsets of tile rt (ceepuq.h pair_tile_off)
__device__ __forceinline__ void ceepuq_pair_off(int K2, int rt, int ct, int& a, int& b) {
  if (K2 == 6)
    a = 64 * (rt & 1), b = 128 + 32 * (rt & 1);
  else
    a = (rt & 1) ? 32 * ceepuq_tile_K(K2, rt - 1, ct) : 0, b = a + 64;
}
__device__ __forceinline__ float h2f(uint16_t h) { return __half2float(__ushort_as_half(h)); }
// a · b in GF(2^8) from the log / exp tables (gf: kGfBytes)
__device__ __forceinline__ uint32_t gf_mul(const uint8_t* gf, uint32_t a, uint32_t b) {
  return a && b ? gf[256 + gf[a] + gf[b]] : 0u;
}
// Shared memory of the decode: the GF(2^8) log / exp tables, the value tables (c_ceepuq_tab: divergent indices into
// constant memory serialise), and each tile's bytes as the symbol loop reads them (kCeepuqStg per tile): K = 2, 4: the
// ring's last two bytes at 2, 3, the tile's 32 K bytes from 4, zeros after; K = 3: plane A's ring byte at 3, its 64
// bytes from 4, a zero, plane B's ring byte at 71, its 32 bytes from 72, a zero.
constexpr int kCeepuqStg = 136;
struct CeepuqSmem {
  uint8_t gf[kGfBytes];
  int8_t tab[5 * 128];
  alignas(16) uint8_t stg[64 * kCeepuqStg];
};
// the tables into shared memory (every thread of the block, then a barrier)
__device__ __forceinline__ void ceepuq_smem_load(CeepuqSmem& sm, const uint8_t* __restrict__ gf) {
  for (int i = threadIdx.x; i < kGfBytes; i += blockDim.x) sm.gf[i] = gf[i];
  for (int i = threadIdx.x; i < 5 * 128; i += blockDim.x) sm.tab[i] = c_ceepuq_tab[i >> 7][i & 127];
  __syncthreads();
}
// The 64 tiles (8 strips x 8 column tiles) of the 128 x 128 block (rb, cb) of a matrix held as node slice records, 4
// threads per tile (256), 64 symbols each (every 4th), as decode_matrix decodes them (ring windows, GF(2^8) product
// byte), from shared memory (sm: ceepuq_smem_load's tables; the tiles' bytes staged here, between two barriers).
// sink(r, c, K, p, v, rs, cs) per weight: (r, c) in the block, its tile's rate K, product byte p and table value v,
// the fp16 scales of the 16 rows of its strip and of the column block in its slice.
template <class Sink>
__device__ __forceinline__ void ceepuq_decode_tiles(const CeepuqMatD& M, int rb, int cb, CeepuqSmem& sm, Sink&& sink) {
  const int tid = threadIdx.x;
  const int tile = tid >> 2, q = tid & 3, i = tile >> 3, j = tile & 7;
  const int g = 8 * rb + i, ct = 8 * cb + j;  // strip and column tile of the full matrix
  int k = 0;
  while (k < M.ns - 1 && !(g >= M.s[k].strip0 && g < M.s[k].strip0 + M.s[k].nstrips)) ++k;
  const uint8_t* rec = M.s[k].rec;
  const int Nr = *reinterpret_cast<const int32_t*>(rec), Kd = *reinterpret_cast<const uint16_t*>(rec + 4);
  const int flags = *reinterpret_cast<const uint16_t*>(rec + 6), ph = (flags >> 8) & 7;
  const bool paired = flags & 1;
  const int rt = g - M.s[k].strip0, gg = rt + ph, ncb = Kd / 128, nrt = Nr / 16;
  const uint8_t* kmap = rec + 8;
  const uint16_t* rs = reinterpret_cast<const uint16_t*>(kmap + (size_t)ceepuq_kmap_rows(Nr, ph) * ncb);
  const uint16_t csh = (rs + Nr)[cb];
  const uint8_t* tiles = rec + ceepuq_header_bytes(Nr, Kd, ph);
  const uint8_t* krow = kmap + (size_t)(gg >> 3) * ncb;
  const int K2 = krow[cb], K = ceepuq_tile_K(K2, gg, ct);
  const uint8_t *ownA, *ownB, *prvA, *prvB;  // K = 3: the 2-bit / 1-bit planes; else ownA / prvA
  if (paired) {
    const int ru = rt & ~1;
    size_t off = ceepuq_strip_offset(kmap, ncb, ph, ru);
    for (int c2 = 0; c2 < cb; ++c2) off += 8 * 32 * (size_t)krow[c2];
    off += (size_t)j * 32 * K2;
    const uint8_t* blob = tiles + off;
    int a, b;
    ceepuq_pair_off(K2, gg, ct, a, b);
    ownA = blob + a, ownB = blob + b;
    const int pg = (K2 == 6 || K2 == 8) && (gg ^ 1) < nrt + ph ? (gg ^ 1) : gg;
    if (pg != gg) {
      ceepuq_pair_off(K2, pg, ct, a, b);
      prvA = blob + a, prvB = blob + b;
    } else {
      prvA = ownA, prvB = ownB;
    }
  } else {
    size_t off = ceepuq_strip_offset(kmap, ncb, ph, rt);
    for (int c2 = 0; c2 < cb; ++c2) off += 128 * (size_t)krow[c2];
    for (int j2 = 0; j2 < j; ++j2) off += 32 * (size_t)ceepuq_tile_K(K2, gg, 8 * cb + j2);
    ownA = tiles + off, ownB = ownA + 64;
    prvA = ownA, prvB = ownB;
  }
  // stage (the tile's 4 threads; tiles start at multiples of 32 bytes: 4-byte words)
  uint8_t* st = sm.stg + tile * kCeepuqStg;
  uint32_t* sw = reinterpret_cast<uint32_t*>(st);
  if (K == 3) {
    for (int w = q; w < 16; w += 4) sw[1 + w] = reinterpret_cast<const uint32_t*>(ownA)[w];
    for (int w = q; w < 8; w += 4) sw[18 + w] = reinterpret_cast<const uint32_t*>(ownB)[w];
    if (q == 0) st[3] = prvA[63], st[68] = 0, st[71] = prvB[31], st[104] = 0;
  } else {
    const int nw = 8 * K;
    for (int w = q; w < nw; w += 4) sw[1 + w] = reinterpret_cast<const uint32_t*>(ownA)[w];
    if (q == 0) st[2] = prvA[32 * K - 2], st[3] = prvA[32 * K - 1], st[4 + 32 * K] = 0, st[5 + 32 * K] = 0;
  }
  __syncthreads();
  const int8_t* tab = sm.tab + K * 128;
  const int tmask = K == 4 ? 127 : 63;
  const uint16_t* rss = rs + rt * 16;
  // symbols t = q, q + 4, ...: the tile's 4 threads store neighbouring bytes of a row (one shared-memory word)
  for (int u = 0; u < 64; ++u) {
    const int t = 4 * u + q;
    uint32_t p;
    if (K == 3) {  // A: 8 bits of [prvA[63], ownA[0..63]] from bit 2t + 2; B: of [prvB[31], ownB[0..31]] from bit t + 1
      const int ea = 2 * t + 2, eb = t + 1;
      const int ia = ea >> 3, ib = eb >> 3;
      const uint32_t A = ((st[3 + ia] | (uint32_t)st[4 + ia] << 8) >> (ea & 7)) & 255;
      const uint32_t B = ((st[71 + ib] | (uint32_t)st[72 + ib] << 8) >> (eb & 7)) & 255;
      p = gf_mul(sm.gf, A, B);
    } else {  // 16 bits of [prv[nb - 2], prv[nb - 1], own[0 ..]] from bit (t + 1) K
      const int e = (t + 1) * K, i0 = e >> 3;
      const uint32_t w = ((st[2 + i0] | (uint32_t)st[3 + i0] << 8 | (uint32_t)st[4 + i0] << 16) >> (e & 7)) & 0xFFFF;
      p = gf_mul(sm.gf, w & 255, w >> 8);
    }
    int y, x;
    if (K == 4)
      y = (t >> 3) & 15, x = 4 * ((t >> 1) & 3) + 2 * (t >> 7) + (t & 1);
    else
      y = t >> 4, x = t & 15;
    sink(i * 16 + y, j * 16 + x, K, p, tab[p & tmask], rss, csh);
  }
}

// ---- Streamed CEEPUQ experts computed exactly as the CPU computes them (kernels/cpu/ceepuq_moe.cpp, ceepuq_gemv.h):
// the same rotated-basis int8 activations, the records' integer weights in the rotated basis, int32 sums per 128-column
// block, the same fp32 epilogue, SwiGLU and quantisations — every output row bit-identical to ceepuq_gemm's. The float
// operations are written as PTX with explicit rounding and no flush to zero (this file builds with --use_fast_math).
__device__ __forceinline__ float xadd(float a, float b) {
  float r;
  asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float xsub(float a, float b) {
  float r;
  asm("sub.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float xmul(float a, float b) {
  float r;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float xdiv(float a, float b) {
  float r;
  asm("div.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float xfma(float a, float b, float c) {
  float r;
  asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
  return r;
}
__device__ __forceinline__ float xmax(float a, float b) {
  float r;
  asm("max.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float xmin(float a, float b) {
  float r;
  asm("min.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float xabs(float a) {
  float r;
  asm("abs.f32 %0, %1;" : "=f"(r) : "f"(a));
  return r;
}
__device__ __forceinline__ float xi2f(int a) {
  float r;
  asm("cvt.rn.f32.s32 %0, %1;" : "=f"(r) : "r"(a));
  return r;
}
__device__ __forceinline__ int xf2i(float a) {
  int r;
  asm("cvt.rni.s32.f32 %0, %1;" : "=r"(r) : "f"(a));
  return r;
}
__device__ __forceinline__ float xrint(float a) {
  float r;
  asm("cvt.rni.f32.f32 %0, %1;" : "=f"(r) : "f"(a));
  return r;
}
__device__ __forceinline__ float pow2f(int k) { return __int_as_float((k + 127) << 23); }  // 2^k, -126 <= k <= 127
// p · 2^n for an integral n in [-151, 128], one rounding (vscalefps)
__device__ __forceinline__ float xscalef(float p, float nf) {
  const int n = (int)nf;
  if (n > 127) return xmul(xmul(p, pow2f(127)), pow2f(n - 127));
  if (n < -126) return xmul(xmul(p, pow2f(n + 64)), pow2f(-64));
  return xmul(p, pow2f(n));
}
// ops.h exp512 and silu512, operation for operation
__device__ __forceinline__ float xexp(float x) {
  x = xmin(xmax(x, -104.f), 88.7f);
  const float n = xrint(xmul(x, 1.44269504088896341f));
  float r = xfma(-n, 0.693359375f, x);
  r = xfma(-n, -2.12194440e-4f, r);
  float p = 1.9875691500e-4f;
  p = xfma(p, r, 1.3981999507e-3f);
  p = xfma(p, r, 8.3334519073e-3f);
  p = xfma(p, r, 4.1665795894e-2f);
  p = xfma(p, r, 1.6666665459e-1f);
  p = xfma(p, r, 5.0000001201e-1f);
  p = xfma(p, xmul(r, r), xadd(r, 1.f));
  return xscalef(p, n);
}
__device__ __forceinline__ float xsilu(float x) { return xdiv(x, xadd(1.f, xexp(xsub(0.f, x)))); }
// ops.cpp hadamard of the 128 values a warp holds (lane l: 4 l .. 4 l + 3): Sylvester stages h = 1 .. 64, each value
// a + b (lower) or a − b (upper) of its pair as the scalar loop computes them, then × scale
__device__ __forceinline__ void xhad128(float (&v)[4]) {
  const float a0 = xadd(v[0], v[1]), a1 = xsub(v[0], v[1]), a2 = xadd(v[2], v[3]), a3 = xsub(v[2], v[3]);
  v[0] = xadd(a0, a2), v[2] = xsub(a0, a2), v[1] = xadd(a1, a3), v[3] = xsub(a1, a3);
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int m = 1; m < 32; m <<= 1)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float o = __shfl_xor_sync(0xffffffffu, v[i], m);
      v[i] = (lane & m) ? xsub(o, v[i]) : xadd(v[i], o);
    }
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = xmul(v[i], 0.08838834764831845f);
}
// ceepuq_gemv.h quantize_block of the warp's 128 values: q = rne(v · (127 / amax)), returns amax / 127
__device__ __forceinline__ float xquant128(const float (&v)[4], int8_t* q) {
  float am = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) am = xmax(am, xabs(v[i]));
#pragma unroll
  for (int m = 16; m; m >>= 1) am = xmax(am, __shfl_xor_sync(0xffffffffu, am, m));
  const float vi = __float_as_int(am) > 0 ? xdiv(127.f, am) : 0.f;  // (am >= +0: a bit test, no flush to zero)
  char4 c;
  c.x = (int8_t)max(-128, min(127, xf2i(xmul(v[0], vi))));
  c.y = (int8_t)max(-128, min(127, xf2i(xmul(v[1], vi))));
  c.z = (int8_t)max(-128, min(127, xf2i(xmul(v[2], vi))));
  c.w = (int8_t)max(-128, min(127, xf2i(xmul(v[3], vi))));
  *reinterpret_cast<char4*>(q + 4 * (threadIdx.x & 31)) = c;
  return xdiv(am, 127.f);
}
// x' = H·(s ∘ x) per (row, 128-block), quantised (ceepuq_moe.cpp rotate_quantize_block): one warp per unit
__global__ void __launch_bounds__(256)
    k_ceepuq_rotq(const float* __restrict__ x, int rows, int K, const float* __restrict__ s, int8_t* __restrict__ q,
                  float* __restrict__ qs) {
  const int nb = K / 128, u = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (u >= rows * nb) return;
  const int r = u / nb, cb = u - r * nb;
  const float4 xv = *reinterpret_cast<const float4*>(x + (size_t)r * K + 128 * cb + 4 * lane);
  const float4 sv = *reinterpret_cast<const float4*>(s + 128 * cb + 4 * lane);
  float v[4] = {xmul(xv.x, sv.x), xmul(xv.y, sv.y), xmul(xv.z, sv.z), xmul(xv.w, sv.w)};
  xhad128(v);
  const float sc = xquant128(v, q + (size_t)r * K + 128 * cb);
  if (lane == 0) qs[(size_t)r * nb + cb] = sc;
}
// h' of one (row, 128-block): g = s ∘ H g', u = s ∘ H u', clamped (limit > 0), h = silu(g)·u, h' = H·(s ∘ h) quantised
// with the routing weight in the scale (ceepuq_moe.cpp swiglu_rotate_quantize_block). gu: [rows][2·I] (g' then u')
__global__ void __launch_bounds__(256)
    k_ceepuq_swiglu_q(const float* __restrict__ gu, int rows, int I, const float* __restrict__ s, float limit,
                      const float* __restrict__ wt, int8_t* __restrict__ q, float* __restrict__ qs) {
  const int nb = I / 128, u = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (u >= rows * nb) return;
  const int r = u / nb, cb = u - r * nb, k = 128 * cb + 4 * lane;
  const float4 gv4 = *reinterpret_cast<const float4*>(gu + (size_t)r * 2 * I + k);
  const float4 uv4 = *reinterpret_cast<const float4*>(gu + (size_t)r * 2 * I + I + k);
  const float4 sv4 = *reinterpret_cast<const float4*>(s + k);
  float a[4] = {gv4.x, gv4.y, gv4.z, gv4.w}, b[4] = {uv4.x, uv4.y, uv4.z, uv4.w};
  const float sv[4] = {sv4.x, sv4.y, sv4.z, sv4.w};
  xhad128(a);
  xhad128(b);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float g = xmul(a[i], sv[i]), v = xmul(b[i], sv[i]);
    if (limit > 0.f) g = xmin(g, limit), v = xmax(xmin(v, limit), -limit);
    a[i] = xmul(xmul(xsilu(g), v), sv[i]);
  }
  xhad128(a);
  const float sc = xquant128(a, q + (size_t)r * I + 128 * cb);
  if (lane == 0) qs[(size_t)r * nb + cb] = xmul(sc, wt[r]);
}
// A matrix's integer weights in the rotated basis from its records: p1[n][k] = the table value (ceepuq_gemv.h: the
// weight is p1, or with s256 tables 4·p1 + p2, p2 = the product byte − 128 on K = 3 tiles, 0 elsewhere); rsf[n] = the
// row scale, csf[strip][cb] = tscale · the column-block scale of the strip's slice. Grid (N / 128, Kd / 128).
__global__ void __launch_bounds__(256)
    k_ceepuq_codes(CeepuqMatD M, const uint8_t* __restrict__ gf, float tscale, int8_t* __restrict__ p1,
                   int8_t* __restrict__ p2, float* __restrict__ rsf, float* __restrict__ csf) {
  __shared__ __align__(16) int8_t S1[128 * 128], S2[128 * 128];  // the block's codes, written out in 16 B stores
  const int rb = blockIdx.x, cb = blockIdx.y, ncb = M.Kd / 128;
  __shared__ CeepuqSmem sm;
  ceepuq_smem_load(sm, gf);
  const bool s256 = c_ceepuq_s256;
  ceepuq_decode_tiles(M, rb, cb, sm, [&](int r, int c, int K, uint32_t p, int v, const uint16_t* rss, uint16_t csh) {
    S1[r * 128 + c] = (int8_t)v;
    S2[r * 128 + c] = s256 && K == 3 ? (int8_t)((int)p - 128) : (int8_t)0;
    if (c == 0 && cb == 0) rsf[128 * rb + r] = h2f(rss[r & 15]);
    if (c == 0 && (r & 15) == 0) csf[(size_t)(8 * rb + (r >> 4)) * ncb + cb] = xmul(tscale, h2f(csh));
  });
  __syncthreads();
  for (int i = threadIdx.x; i < 128 * 8; i += 256) {
    const int r = i >> 3, c = (i & 7) * 16;
    const size_t o = (size_t)(128 * rb + r) * M.Kd + 128 * cb + c;
    *reinterpret_cast<uint4*>(p1 + o) = *reinterpret_cast<const uint4*>(S1 + r * 128 + c);
    if (p2) *reinterpret_cast<uint4*>(p2 + o) = *reinterpret_cast<const uint4*>(S2 + r * 128 + c);
  }
}
// ---- Streamed F4I experts computed exactly as the CPU computes them (gemm_f4_amx, act_prepare, swiglu.cpp): int8
// activations with a scale s per 32 columns, the codes' values 2·e2m1 shifted left by their block offset (the CPU's
// folded lookup, f4i.h), int32 sums per 32-column block, acc = fma(float(sum), s / 2, acc) with the blocks ascending,
// times 2^(base − 127) of the row's panel. Panels with plain e8m0 scales (kF4iWide) take fma(float(sum), f · (s / 2),
// acc) with the block's scale f of the row.
__constant__ uint64_t c_f4i_key[8] = {0x9e3779b97f4a7c15ull, 0xd1b54a32d192ed03ull, 0xf1357aea2e62a9c5ull,
                                      0xa0761d6478bd642full, 0xe7037ed1a0b428dbull, 0x8ebc6af09c88c6e3ull,
                                      0x589965cc75374cc3ull, 0x1d8e4e27c47d124full};
// 2·e2m1 of a code (sign in bit 3)
__device__ __forceinline__ int f4_val(uint32_t c) {
  const int m = (0xC8643210u >> (4 * (c & 7))) & 15;
  return c & 8 ? -m : m;
}
// A matrix's codes from its F4I node slices (f4i.h layout, slices ascending) or, PLAIN, from F4 panels (the P16 layout:
// 1088 B chunks, the e8m0 scale line [block][row] after the codes; one slice): p1[n][k] = 2·e2m1 << o (o: the row's
// block offset; 0 in plain-scale panels), rsf[n] = 2^(base − 127) of the row's panel (fp32 bits base << 23, as the CPU
// builds it; F4: 1), fw[strip] = the panel has plain scales, then fe[n][Kd / 32] its e8m0 bytes. One 16-row panel per
// CTA, one chunk (16 rows x 128 columns) per warp at a time: the chunk's syndrome (the fold of its 16 vectors, a
// carry-less product per 128-bit lane; escaped lanes from the record), then its codes, staged in shared memory, out in
// 16 B stores. Grid N / 16.
constexpr int kF4iMaxCh = 64;  // chunks per row (Kd <= 8192)
template <bool PLAIN>
__global__ void __launch_bounds__(256) k_f4i_codes(CeepuqMatD M, int8_t* __restrict__ p1, float* __restrict__ rsf,
                                                   uint8_t* __restrict__ fw, uint8_t* __restrict__ fe) {
  __shared__ __align__(16) uint8_t sin[8][1024];
  __shared__ __align__(16) int8_t sout[8][16 * 128];
  __shared__ uint8_t emask[kF4iMaxCh];
  __shared__ uint16_t eoff[kF4iMaxCh];
  const int strip = blockIdx.x, nch = M.Kd / 128, nbk = M.Kd / 32;
  int si = 0;
  while (si + 1 < M.ns && strip >= M.s[si + 1].strip0) ++si;
  const CeepuqSliceD& sl = M.s[si];
  const int lp = strip - sl.strip0;
  constexpr size_t cbytes = PLAIN ? kF4Chunk : 1024;
  const size_t pbytes = (size_t)nch * cbytes;
  const uint8_t* meta = sl.rec + pbytes * sl.nstrips;
  const uint8_t* ent = meta + 8 * lp;  // u32 record offset, u8 base, u8 flags, u16 entries
  const uint32_t roff = PLAIN ? 0 : ent[0] | (uint32_t)ent[1] << 8 | (uint32_t)ent[2] << 16 | (uint32_t)ent[3] << 24;
  const int base = PLAIN ? 127 : ent[4], cnt = PLAIN ? 0 : ent[6] | ent[7] << 8;
  const bool wide = PLAIN || (ent[5] & 1);
  const uint8_t* rec = meta + roff;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid < kF4iMaxCh) emask[tid] = 0;
  __syncthreads();
  if (tid == 0 && !wide)  // entries: chunk | lane mask << 12, chunk order; 4 bytes per escaped lane after them
    for (int k = 0, so = 0; k < cnt; ++k) {
      const int v = rec[2 * k] | rec[2 * k + 1] << 8, c = v & 0xfff, m = v >> 12;
      emask[c] = (uint8_t)m, eoff[c] = (uint16_t)so;
      so += 4 * __popc(m);
    }
  if (tid < 16) rsf[16 * strip + tid] = __int_as_float(base << 23);
  if (tid == 0) fw[strip] = wide;
  __syncthreads();
  const uint8_t* side = rec + 2 * cnt;
  const uint8_t* pan = sl.rec + pbytes * lp;
  const int n = lane >> 1, h = lane & 1;  // decode: this lane's row and half of the chunk's vectors
  for (int c = warp; c < nch; c += 8) {
    const uint4* src = reinterpret_cast<const uint4*>(pan + (size_t)c * cbytes);
    reinterpret_cast<uint4*>(sin[warp])[lane] = src[lane];
    reinterpret_cast<uint4*>(sin[warp])[lane + 32] = src[lane + 32];
    __syncwarp();
    uint32_t S = 0;  // row n's offsets: o0 | o1 << 2 | o2 << 4 | o3 << 6
    if (!wide) {
      // fold: qword qi of block b's four vectors, vector j rotated right by kF4iRot[j] (64-bit in blocks 0 and 2, else
      // per 32-bit half), XOR over the blocks across the lanes
      const int qi = lane & 7, b = lane >> 3;
      uint64_t X = 0;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint64_t w = *reinterpret_cast<const uint64_t*>(sin[warp] + 64 * (4 * b + j) + 8 * qi);
        const int r = j == 1 ? 3 : j == 2 ? 2 : 4;
        if (j == 0)
          X ^= w;
        else if (!(b & 1))
          X ^= (w >> r) | (w << (64 - r));
        else {
          const uint32_t lo = (uint32_t)w, hi = (uint32_t)(w >> 32);
          X ^= (uint64_t)((lo >> r) | (lo << (32 - r))) | (uint64_t)((hi >> r) | (hi << (32 - r))) << 32;
        }
      }
      X ^= __shfl_xor_sync(0xffffffffu, X, 8);
      X ^= __shfl_xor_sync(0xffffffffu, X, 16);
      // bits 40 .. 71 of the carry-less product of X with the key of qword qi; the lane's 128 bits: qwords 2 L, 2 L + 1
      const uint64_t key = c_f4i_key[qi];
      uint32_t win = 0;
#pragma unroll 8
      for (int jb = 0; jb < 64; ++jb)
        if ((key >> jb) & 1) win ^= (uint32_t)(jb <= 40 ? X >> (40 - jb) : X << (jb - 40));
      win ^= __shfl_xor_sync(0xffffffffu, win, 1);
      const int L = n >> 2;
      S = (__shfl_sync(0xffffffffu, win, 2 * L) >> (8 * (n & 3))) & 255;
      const int m = emask[c];
      if ((m >> L) & 1) S = side[eoff[c] + 4 * __popc(m & ((1 << L) - 1)) + (n & 3)];
    }
    // vector v holds, for row n, the dword at 4 n: byte kk = columns 8 v + kk (low nibble) and 8 v + 4 + kk (high)
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int v = 2 * i + h, o = (S >> (2 * (v >> 2))) & 3;
      const uint32_t d = *reinterpret_cast<const uint32_t*>(sin[warp] + 64 * v + 4 * n);
      uint32_t lo = 0, hi = 0;
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint32_t byte = d >> (8 * kk);
        lo |= (uint32_t)(uint8_t)(f4_val(byte & 15) * (1 << o)) << (8 * kk);
        hi |= (uint32_t)(uint8_t)(f4_val((byte >> 4) & 15) * (1 << o)) << (8 * kk);
      }
      *reinterpret_cast<uint2*>(sout[warp] + 128 * n + 8 * v) = make_uint2(lo, hi);
    }
    if (wide) {  // the scale line [block][row]: the record's chunk c, or the chunk's own
      const uint8_t* sc = PLAIN ? pan + (size_t)c * cbytes + 1024 : rec + 64 * c;
#pragma unroll
      for (int b = 2 * h; b < 2 * h + 2; ++b) fe[(size_t)(16 * strip + n) * nbk + 4 * c + b] = sc[16 * b + n];
    }
    __syncwarp();
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int i = lane + 32 * k, row = i >> 3;
      *reinterpret_cast<uint4*>(p1 + (size_t)(16 * strip + row) * M.Kd + 128 * c + 16 * (i & 7)) =
          reinterpret_cast<const uint4*>(sout[warp])[i];
    }
    __syncwarp();
  }
}
// act_prepare's int8 row of the warp's 128 values (gemv_avx512.cpp): per 32 columns (8 lanes)
// q = rne(v · (127 / amax)) saturated; returns s / 2 = (amax / 127) / 2, the factor the F4 kernels multiply by
__device__ __forceinline__ float xquant32(const float (&v)[4], int8_t* q) {
  float am = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) am = xmax(am, xabs(v[i]));
#pragma unroll
  for (int m = 4; m; m >>= 1) am = xmax(am, __shfl_xor_sync(0xffffffffu, am, m));
  const float vi = __float_as_int(am) > 0 ? xdiv(127.f, am) : 0.f;
  char4 c;
  c.x = (int8_t)max(-128, min(127, xf2i(xmul(v[0], vi))));
  c.y = (int8_t)max(-128, min(127, xf2i(xmul(v[1], vi))));
  c.z = (int8_t)max(-128, min(127, xf2i(xmul(v[2], vi))));
  c.w = (int8_t)max(-128, min(127, xf2i(xmul(v[3], vi))));
  *reinterpret_cast<char4*>(q + 4 * (threadIdx.x & 31)) = c;
  return xmul(xdiv(am, 127.f), 0.5f);
}
// x rows → int8 rows q [rows][K] and s / 2 per block hs [rows][K / 32]: one warp per (row, 128 columns)
__global__ void __launch_bounds__(256)
    k_f4_xq(const float* __restrict__ x, int rows, int K, int8_t* __restrict__ q, float* __restrict__ hs) {
  const int nb = K / 128, u = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (u >= rows * nb) return;
  const int r = u / nb, cb = u - r * nb;
  const float4 xv = *reinterpret_cast<const float4*>(x + (size_t)r * K + 128 * cb + 4 * lane);
  const float v[4] = {xv.x, xv.y, xv.z, xv.w};
  const float hv = xquant32(v, q + (size_t)r * K + 128 * cb);
  if (!(lane & 7)) hs[(size_t)r * (K / 32) + 4 * cb + (lane >> 3)] = hv;
}
// glibc's expf (swiglu.cpp expf8: the main path in double as the FMA build evaluates it, the range checks of libm)
__device__ __forceinline__ float xexpf(float x, const uint64_t* tab) {
  const uint32_t ux = __float_as_uint(x), top = (ux >> 20) & 0x7ff;
  if (top >= 0x42b) {  // |x| >= 88, inf, NaN
    if (ux == 0xff800000u) return 0.f;
    if (top >= 0x7f8) return xadd(x, x);
    if (x > 0x1.62e42ep6f) return __int_as_float(0x7f800000);
    if (x < -0x1.9fe368p6f) return 0.f;
    if (x < -0x1.9d1d9ep6f) return __int_as_float(1);  // libm's may-underflow result: 0x1.4p-75f squared
  }
  const double xd = (double)x;
  const double t = __fma_rn(0x1.71547652b82fep+5, xd, 0x1.8p+52);
  const uint64_t ki = (uint64_t)__double_as_longlong(t);
  const double kd = __dsub_rn(t, 0x1.8p+52);
  const double r = __fma_rn(0x1.71547652b82fep+5, xd, -kd);
  const double s = __longlong_as_double((long long)(tab[ki & 31] + (ki << 47)));
  const double z = __fma_rn(0x1.c6af84b912394p-20, r, 0x1.ebfce50fac4f3p-13);
  const double r2 = __dmul_rn(r, r);
  double y = __fma_rn(0x1.62e42ff0c52d6p-6, r, 1.0);
  y = __fma_rn(z, r2, y);
  return __double2float_rn(__dmul_rn(y, s));
}
// glibc __exp2f_data (N = 32): bits(2^(i/N)) − (i << 47)
__constant__ uint64_t c_exp2f_tab[32] = {
    0x3ff0000000000000, 0x3fefd9b0d3158574, 0x3fefb5586cf9890f, 0x3fef9301d0125b51, 0x3fef72b83c7d517b,
    0x3fef54873168b9aa, 0x3fef387a6e756238, 0x3fef1e9df51fdee1, 0x3fef06fe0a31b715, 0x3feef1a7373aa9cb,
    0x3feedea64c123422, 0x3feece086061892d, 0x3feebfdad5362a27, 0x3feeb42b569d4f82, 0x3feeab07dd485429,
    0x3feea47eb03a5585, 0x3feea09e667f3bcd, 0x3fee9f75e8ec5f74, 0x3feea11473eb0187, 0x3feea589994cce13,
    0x3feeace5422aa0db, 0x3feeb737b0cdc5e5, 0x3feec49182a3f090, 0x3feed503b23e255d, 0x3feee89f995ad3ad,
    0x3feeff76f2fb5e47, 0x3fef199bdd85529c, 0x3fef3720dcef9069, 0x3fef5818dcfba487, 0x3fef7c97337b9b5f,
    0x3fefa4afa2a490da, 0x3fefd0765b6e4540,
};
// h of one (row, 128 columns) as write_h makes it (swiglu_row: silu(min(g, L)) · clamp(u, −L, L) · wt, limit > 0),
// then its int8 row (act_prepare). gu: [rows][2·I] (g then u)
__global__ void __launch_bounds__(256)
    k_f4_swiglu_q(const float* __restrict__ gu, int rows, int I, float limit, const float* __restrict__ wt,
                  int8_t* __restrict__ q, float* __restrict__ hs) {
  __shared__ uint64_t tab[32];
  if (threadIdx.x < 32) tab[threadIdx.x] = c_exp2f_tab[threadIdx.x];
  __syncthreads();
  const int nb = I / 128, u = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (u >= rows * nb) return;
  const int r = u / nb, cb = u - r * nb, k = 128 * cb + 4 * lane;
  const float4 gv = *reinterpret_cast<const float4*>(gu + (size_t)r * 2 * I + k);
  const float4 uv = *reinterpret_cast<const float4*>(gu + (size_t)r * 2 * I + I + k);
  const float g4[4] = {gv.x, gv.y, gv.z, gv.w}, u4[4] = {uv.x, uv.y, uv.z, uv.w};
  const float w = wt[r];
  float a[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float g = g4[i], v = u4[i];
    if (limit > 0.f) v = xmin(limit, xmax(-limit, v)), g = xmin(limit, g);
    const float s = xdiv(g, xadd(1.f, xexpf(__int_as_float(__float_as_int(g) ^ 0x80000000), tab)));
    a[i] = xmul(xmul(s, v), w);
  }
  const float hv = xquant32(a, q + (size_t)r * I + 128 * cb);
  if (!(lane & 7)) hs[(size_t)r * (I / 32) + 4 * cb + (lane >> 3)] = hv;
}
// CEEPUQ: Y[m][n] = rsf[n] · Σ_cb fma(float(D), csf[n/16][cb] · qs[row m][cb]), D = Σ_k w[n][k] q[row m][k] over the
// 128-column block (exact int32), blocks ascending: ceepuq_gemm's epilogue. F4: the same over 32-column blocks with
// qs [row][Kd / 32] (s / 2) as the scale, times the row's e8m0 scale in plain-scale strips (fw, fe): gemm_f4_amx's.
// Rows of q: tok[m] (null: m). CTA = 128 weight rows x 8 NJ rows of q of matrix blockIdx.z, warp w the 16 rows of
// strip 8 blockIdx.x + w; mma.m16n8k32 s8 from ldmatrix fragments. Steps of 64 columns, double-buffered (cp.async: the
// next step loads while this one multiplies); a stage holds rows of 64 B, their four 16 B chunks swizzled by row
// (chunk c of row r at c ^ (r >> 1 & 3): the 8 rows an ldmatrix reads are on 8 distinct bank groups). 41 KB of shared
// memory: two CTAs per SM.

constexpr int kXmmTok = 64;
constexpr int kXmmStage = (2 * 128 + kXmmTok) * 64;  // W1 | W2 | Q
// per stage: CEEPUQ the q rows' and strips' scales of a block (kXmmTok + 8), F4 the q rows' of the step's two blocks
constexpr int kXmmGs = 2 * kXmmTok;
constexpr size_t kXmmSmem = (size_t)2 * kXmmStage + 2 * kXmmGs * 4;
__device__ __forceinline__ void cp16(void* sm, const void* g, bool valid) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(sm);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(a), "l"(g), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void cp4(void* sm, const void* g) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"((uint32_t)__cvta_generic_to_shared(sm)), "l"(g));
}
__device__ __forceinline__ void cp8(void* sm, const void* g) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"((uint32_t)__cvta_generic_to_shared(sm)), "l"(g));
}
// byte of chunk c of row r in a stage
__device__ __forceinline__ int xsw(int r, int c) {
  return r * 64 + ((c ^ (r >> 1 & 3)) << 4);
}
__device__ __forceinline__ void ldm4(const int8_t* p, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(a));
}
__device__ __forceinline__ void mma8(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                     uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
template <int NJ, bool F4>
__global__ void __launch_bounds__(256, 2)
    k_xmm(XmmMat J0, XmmMat J1, int N, int Kd, const int8_t* __restrict__ q, const float* __restrict__ qs,
          const int* __restrict__ tok, int M, int ldy) {
  extern __shared__ __align__(16) int8_t xsm[];
  const XmmMat& J = blockIdx.z ? J1 : J0;
  const int8_t* const p1 = J.p1;
  const int8_t* const p2 = F4 ? nullptr : J.p2;
  float* const gs = reinterpret_cast<float*>(xsm + 2 * kXmmStage);  // [2][kXmmGs]
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
  constexpr int TM = 8 * NJ;  // rows of q
  const int rb = blockIdx.x, m0 = blockIdx.y * TM, ncb = Kd / 128, nbk = Kd / 32;
  // this thread's chunk of a step's q rows (TM rows x 4 chunks)
  const int qn = tid >> 2, qc = tid & 3;
  const int qrow = qn < TM && m0 + qn < M ? (tok ? tok[m0 + qn] : m0 + qn) : -1;
  const int8_t* qsrc = q + (size_t)max(qrow, 0) * Kd + 16 * qc;
  // this thread's scales: q row tid (tid < TM), or (CEEPUQ) strip tid - TM's column-block scale
  const float* ssrc = nullptr;
  if (tid < TM && m0 + tid < M)
    ssrc = qs + (size_t)(tok ? tok[m0 + tid] : m0 + tid) * (F4 ? nbk : ncb);
  else if (!F4 && tid >= kXmmTok && tid < kXmmTok + 8)
    ssrc = J.csf + (size_t)(8 * rb + tid - kXmmTok) * ncb;
  if (tid < TM && m0 + tid >= M) {
    if (F4)
      gs[2 * tid] = gs[2 * tid + 1] = gs[kXmmGs + 2 * tid] = gs[kXmmGs + 2 * tid + 1] = 0.f;
    else
      gs[tid] = gs[kXmmGs + tid] = 0.f;
  }
  // F4: a strip with plain scales (warp-uniform) and the e8m0 bytes of this thread's two rows
  const int r0 = 128 * rb + 16 * warp + gid;
  const bool wide = F4 && J.fw[8 * rb + warp];
  const uint8_t* fe0 = F4 ? J.fe + (size_t)r0 * nbk : nullptr;
  auto issue = [&](int step, int stg) {
    const int cb = step >> 1, col = 128 * cb + 64 * (step & 1);
    int8_t* W1s = xsm + stg * kXmmStage;
    int8_t* W2s = W1s + 128 * 64;
    int8_t* Qs = W2s + 128 * 64;
#pragma unroll
    for (int u = 0; u < 2; ++u) {  // 128 rows x 4 chunks per plane
      const int i = tid + 256 * u, r = i >> 2, c = i & 3;
      const size_t o = (size_t)(128 * rb + r) * Kd + col + 16 * c;
      cp16(W1s + xsw(r, c), p1 + o, true);
      if (p2) cp16(W2s + xsw(r, c), p2 + o, true);
    }
    if (qn < TM) cp16(Qs + xsw(qn, qc), qsrc + col, qrow >= 0);
    if (F4) {
      if (ssrc) cp8(gs + stg * kXmmGs + 2 * tid, ssrc + 2 * step);
    } else if (!(step & 1) && ssrc) {
      cp4(gs + (cb & 1) * kXmmGs + tid, ssrc + cb);
    }
    asm volatile("cp.async.commit_group;");
  };
  float acc[NJ][4];
#pragma unroll
  for (int j = 0; j < NJ; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e) acc[j][e] = 0.f;
  int c1[NJ][4], c2[NJ][4];
  // ldmatrix rows of this lane: A (matrix lane / 8: rows + 8 for odd, chunk + 1 from 16), B (n-tile pair: n + 8 from
  // 16, chunk + 1 for odd)
  const int ar = 16 * warp + (lane >> 3 & 1) * 8 + (lane & 7), ac = lane >> 4;
  const int bn = (lane >> 4) * 8 + (lane & 7), bc = lane >> 3 & 1;
  const int nsteps = 2 * ncb;
  issue(0, 0);
  for (int step = 0; step < nsteps; ++step) {
    const int stg = step & 1;
    if (step + 1 < nsteps) {
      issue(step + 1, stg ^ 1);
      asm volatile("cp.async.wait_group 1;");
    } else {
      asm volatile("cp.async.wait_group 0;");
    }
    __syncthreads();
    const int8_t* W1s = xsm + stg * kXmmStage;
    const int8_t* W2s = W1s + 128 * 64;
    const int8_t* Qs = W2s + 128 * 64;
    if (F4 || !(step & 1))
#pragma unroll
      for (int j = 0; j < NJ; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) c1[j][e] = 0, c2[j][e] = 0;
#pragma unroll
    for (int kc = 0; kc < 4; kc += 2) {  // k = 32 per mma: chunks kc, kc + 1
      uint32_t a0, a1, a2, a3, d0 = 0, d1 = 0, d2 = 0, d3 = 0;
      ldm4(W1s + xsw(ar, kc + ac), a0, a1, a2, a3);
      if (p2) ldm4(W2s + xsw(ar, kc + ac), d0, d1, d2, d3);
#pragma unroll
      for (int j = 0; j < NJ; j += 2) {
        uint32_t b0, b1, b2, b3;
        ldm4(Qs + xsw(8 * j + bn, kc + bc), b0, b1, b2, b3);
        mma8(c1[j], a0, a1, a2, a3, b0, b1);
        if (j + 1 < NJ) mma8(c1[j + 1], a0, a1, a2, a3, b2, b3);
        if (p2) {
          mma8(c2[j], d0, d1, d2, d3, b0, b1);
          if (j + 1 < NJ) mma8(c2[j + 1], d0, d1, d2, d3, b2, b3);
        }
      }
      if constexpr (F4) {  // one 32-column block's sums: its epilogue
        const int h = kc >> 1, bk = 2 * step + h;
        const float* g = gs + stg * kXmmGs;
        float f0 = 1.f, f1 = 1.f;
        if (wide) f0 = __int_as_float((int)fe0[bk] << 23), f1 = __int_as_float((int)fe0[8 * (size_t)nbk + bk] << 23);
#pragma unroll
        for (int j = 0; j < NJ; ++j)
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float hs = g[2 * (8 * j + 2 * tig + (e & 1)) + h];
            acc[j][e] = xfma(xi2f(c1[j][e]), wide ? xmul(e >> 1 ? f1 : f0, hs) : hs, acc[j][e]);
            c1[j][e] = 0;
          }
      }
    }
    if (!F4 && (step & 1)) {  // the block's sums are complete: the epilogue
      const int cb = step >> 1;
      const float* g = gs + (cb & 1) * kXmmGs;
      const float f = g[kXmmTok + warp];
#pragma unroll
      for (int j = 0; j < NJ; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int n = 8 * j + 2 * tig + (e & 1);
          const int D = p2 ? 4 * c1[j][e] + c2[j][e] : c1[j][e];
          acc[j][e] = xfma(xi2f(D), xmul(f, g[n]), acc[j][e]);
        }
    }
    __syncthreads();  // (the stage is loaded again two steps on)
  }
  const float rs0 = J.rsf[r0], rs1 = J.rsf[r0 + 8];
#pragma unroll
  for (int j = 0; j < NJ; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int m = m0 + 8 * j + 2 * tig + (e & 1);
      if (m < M) J.Y[(size_t)m * ldy + r0 + (e >> 1) * 8] = xmul(acc[j][e], e >> 1 ? rs1 : rs0);
    }
}
// k_xmm over nrb x nz row blocks and M rows of q: the rows of q per CTA (8 NJ) that fill the device's waves best
// (two CTAs per SM; a CTA costs about NJ + 3 n-tiles: its weights' loads)
template <int NJ, bool F4>
static void xmm_go(dim3 g, cudaStream_t st, const XmmMat& a, const XmmMat& b, int N, int Kd, const int8_t* q,
                   const float* qs, const int* tok, int M, int ldy) {
  g.y = (M + 8 * NJ - 1) / (8 * NJ);
  k_xmm<NJ, F4><<<g, 256, kXmmSmem, st>>>(a, b, N, Kd, q, qs, tok, M, ldy);
}
template <bool F4>
static void xmm_launch(int nsm, int nrb, int nz, cudaStream_t st, const XmmMat& a, const XmmMat& b, int N, int Kd,
                       const int8_t* q, const float* qs, const int* tok, int M, int ldy) {
  int best = 8;
  double bc = 1e30;
  for (int nj = 8; nj >= 4; --nj) {
    const long items = (long)nrb * nz * ((M + 8 * nj - 1) / (8 * nj)), waves = (items + 2L * nsm - 1) / (2L * nsm);
    const double cost = (double)waves * (nj + 3);
    if (cost < bc) bc = cost, best = nj;
  }
  const dim3 g(nrb, 1, nz);
  switch (best) {
    case 4:
      return xmm_go<4, F4>(g, st, a, b, N, Kd, q, qs, tok, M, ldy);
    case 5:
      return xmm_go<5, F4>(g, st, a, b, N, Kd, q, qs, tok, M, ldy);
    case 6:
      return xmm_go<6, F4>(g, st, a, b, N, Kd, q, qs, tok, M, ldy);
    case 7:
      return xmm_go<7, F4>(g, st, a, b, N, Kd, q, qs, tok, M, ldy);
    default:
      return xmm_go<8, F4>(g, st, a, b, N, Kd, q, qs, tok, M, ldy);
  }
}
template <bool F4>
static void xmm_attrs1() {
  XENO_CUDA_CHECK(cudaFuncSetAttribute(k_xmm<4, F4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kXmmSmem));
  XENO_CUDA_CHECK(cudaFuncSetAttribute(k_xmm<5, F4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kXmmSmem));
  XENO_CUDA_CHECK(cudaFuncSetAttribute(k_xmm<6, F4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kXmmSmem));
  XENO_CUDA_CHECK(cudaFuncSetAttribute(k_xmm<7, F4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kXmmSmem));
  XENO_CUDA_CHECK(cudaFuncSetAttribute(k_xmm<8, F4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kXmmSmem));
}
static void xmm_attrs() { xmm_attrs1<false>(), xmm_attrs1<true>(); }

}  // namespace
}  // namespace xeno::moe_cuda
