// GpuMoe: GGUF panel slices (the CPU's layout) turned into ggml's rows in device memory (add_expert_panels).
// Included by gpu_moe.cu only.
#pragma once
#include "kernels/cuda/gpu_moe_types.cuh"

namespace xeno::moe_cuda {
namespace {

// A panel's rows as ggml's blocks (kernels/cpu/gguf_quants.cpp unpack_gguf_rows: xfer_iq, unpack_q5k_block, Q8B):
// a row's unit u is its 256-K superblock (Q8_0: its 128-K chunk, 4 blocks of 32), gg_unit_bytes(fmt) bytes at
// u · gg_unit_bytes in the row. A panel of 16 rows and its 16 rows as blocks are the same number of bytes.
__host__ __device__ inline int gg_unit_bytes(int f) {
  return f == kIQ2XXS   ? 66
         : f == kIQ2XS  ? 74
         : f == kIQ2S   ? 82
         : f == kIQ3XXS ? 98
         : f == kQ5K    ? 176
         : f == kIQ1S   ? 50
         : f == kQ2K    ? 84
         : f == kQ6K    ? 210
                        : 4 * 34;
}
__host__ __device__ inline int gg_units(int f, int nch) { return f == kQ8B ? nch : nch / 2; }
__device__ void gg_panel_unit(int fmt, const uint8_t* __restrict__ pan, int nch, int r, int S,
                              uint8_t* __restrict__ blk) {
  const int h = r >> 3, rr = r & 7;
  if (fmt == kQ8B) {
    const uint8_t* ch = pan + (size_t)S * 2176;
    for (int b = 0; b < 4; ++b, blk += 34) {
      blk[0] = ch[2048 + 2 * (16 * b + r)], blk[1] = ch[2048 + 2 * (16 * b + r) + 1];
      for (int j = 0; j < 8; ++j)
        for (int i = 0; i < 4; ++i) blk[2 + 4 * j + i] = (uint8_t)(ch[64 * (8 * b + j) + 4 * r + i] ^ 0x80);
    }
    return;
  }
  if (fmt == kQ2K) {  // gguf_quants.cpp xfer_k16
    const uint8_t* t = pan + (size_t)nch * 640 + (size_t)S * 64;
    blk[80] = t[2 * r], blk[81] = t[2 * r + 1], blk[82] = t[32 + 2 * r], blk[83] = t[32 + 2 * r + 1];
    for (int n = 0; n < 2; ++n) {
      const uint8_t* ch = pan + (size_t)(2 * S + n) * 640;
      for (int v = 0; v < 8; ++v)
        for (int i = 0; i < 4; ++i) blk[16 + 32 * n + 4 * v + i] = ch[64 * v + 4 * r + i];
      for (int g = 0; g < 8; ++g) blk[8 * n + g] = ch[512 + 16 * g + r];
    }
    return;
  }
  if (fmt == kQ6K) {
    const uint8_t* t = pan + (size_t)nch * 1664 + (size_t)S * 32;
    blk[208] = t[2 * r], blk[209] = t[2 * r + 1];
    for (int n = 0; n < 2; ++n) {
      const uint8_t* ch = pan + (size_t)(2 * S + n) * 1664;
      for (int p = 0; p < 2; ++p)
        for (int j = 0; j < 8; ++j)
          for (int i = 0; i < 4; ++i) blk[64 * n + 32 * p + 4 * j + i] = ch[64 * (8 * p + j) + 4 * r + i];
      for (int j = 0; j < 8; ++j)
        for (int i = 0; i < 4; ++i) blk[128 + 32 * n + 4 * j + i] = ch[1024 + 64 * j + 4 * r + i];
      for (int g = 0; g < 8; ++g) blk[192 + 8 * n + g] = ch[1536 + 16 * g + r];
    }
    return;
  }
  if (fmt == kQ5K) {
    const uint8_t* t = pan + (size_t)nch * 1280 + (size_t)S * 256;
    blk[0] = t[2 * r], blk[1] = t[2 * r + 1], blk[2] = t[32 + 2 * r], blk[3] = t[32 + 2 * r + 1];
    for (int i = 0; i < 12; ++i) blk[4 + i] = t[64 + 16 * i + r];
    uint8_t *qh = blk + 16, *ql = blk + 48;
    for (int P = 0; P < 4; ++P) {
      const uint8_t* ch = pan + (size_t)(2 * S + (P >> 1)) * 1280;
      const int p = P & 1;
      for (int j = 0; j < 8; ++j)
        for (int i = 0; i < 4; ++i) ql[32 * P + 4 * j + i] = ch[64 * (8 * p + j) + 4 * r + i];
    }
    for (int k = 0; k < 32; ++k) qh[k] = 0;
    for (int ib = 0; ib < 8; ++ib) {
      const uint8_t* ch = pan + (size_t)(2 * S + (ib >> 2)) * 1280;
      const int b = ib & 3;
      for (int j = 0; j < 8; ++j) {
        const uint8_t* mb = ch + 1024 + 8 * (8 * b + j);
        const uint32_t m = (uint32_t)(mb[r >> 1] >> (4 * (r & 1))) & 15u;  // bits 4r .. 4r + 3 of the 64-bit mask
        for (int i = 0; i < 4; ++i) qh[4 * j + i] |= (uint8_t)(((m >> i) & 1u) << ib);
      }
    }
    return;
  }
  const size_t CH = fmt == kIQ2XXS ? 512 : fmt == kIQ2XS ? 576 : fmt == kIQ2S ? 640 : fmt == kIQ1S ? 384 : 768;
  const uint8_t* tail = pan + (size_t)nch * CH;
  blk[0] = tail[S * 32 + 2 * r], blk[1] = tail[S * 32 + 2 * r + 1];
  for (int ib = 0; ib < 8; ++ib) {
    const uint8_t* ch = pan + (size_t)(2 * S + (ib >> 2)) * CH;
    const int b = ib & 3;
    if (fmt == kIQ2XXS) {
      const uint8_t* u = ch + 128 * b + 64 * h;
      uint8_t* d = blk + 2 + 8 * ib;
      for (int j = 0; j < 4; ++j) d[j] = u[8 * j + rr], d[4 + j] = u[32 + 4 * rr + j];
    } else if (fmt == kIQ2XS) {
      const uint8_t* u = ch + 128 * b + 64 * h;
      for (int j = 0; j < 4; ++j)
        blk[2 + 2 * (4 * ib + j)] = u[2 * (8 * j + rr)], blk[2 + 2 * (4 * ib + j) + 1] = u[2 * (8 * j + rr) + 1];
      blk[2 + 64 + ib] = ch[512 + 16 * b + r];
    } else if (fmt == kIQ1S) {
      for (int j = 0; j < 4; ++j) blk[2 + 4 * ib + j] = ch[64 * b + 32 * h + 8 * j + rr];
      blk[34 + 2 * ib] = ch[256 + 32 * b + 16 * h + 2 * rr], blk[35 + 2 * ib] = ch[256 + 32 * b + 16 * h + 2 * rr + 1];
    } else if (fmt == kIQ2S) {
      for (int j = 0; j < 4; ++j) {
        blk[2 + 4 * ib + j] = ch[64 * b + 32 * h + 8 * j + rr];
        blk[2 + 32 + 4 * ib + j] = ch[256 + 64 * b + 32 * h + 8 * j + rr];
      }
      blk[2 + 64 + ib] = ch[512 + 16 * b + r];
      blk[2 + 72 + ib] = ch[576 + 16 * b + r];
    } else {
      const uint8_t* u = ch + 128 * b + 64 * h;
      for (int j = 0; j < 4; ++j)
        blk[2 + 8 * ib + 2 * j] = u[16 * j + 2 * rr], blk[2 + 8 * ib + 2 * j + 1] = u[16 * j + 2 * rr + 1];
      for (int j = 0; j < 4; ++j) blk[2 + 64 + 4 * ib + j] = ch[512 + 64 * b + 32 * h + 4 * rr + j];
    }
  }
}
// The panels of a matrix (np of them, pb bytes each) turned into its rows in place: a block per panel reads it into
// shared memory, then builds `rp` of its rows at a time in a second shared buffer and writes them over the panel in
// 16-byte words (a unit is 50-210 bytes: one thread per unit writing global memory byte by byte would put every
// store of a warp in a different sector). A panel is 16 rows of pb / 16 bytes; the rows of a pass start at
// r0 · pb / 16, which need not be 16-byte aligned: the staging buffer takes the same phase, the words between the
// pass's first and last aligned byte go as words, the bytes before and after them one by one.
// Shared memory: pb + 16 + rp · pb / 16 bytes (gg_conv_smem).
__global__ void k_gguf_panels_to_rows(uint8_t* __restrict__ W, int fmt, int nch, size_t pb, int rp) {
  extern __shared__ uint4 s_pan[];
  uint8_t* g = W + pb * blockIdx.x;
  const int n16 = (int)(pb / 16);
  for (int i = threadIdx.x; i < n16; i += blockDim.x) s_pan[i] = reinterpret_cast<const uint4*>(g)[i];
  __syncthreads();
  const int nS = gg_units(fmt, nch), ub = gg_unit_bytes(fmt);
  const size_t rowb = pb / 16;
  uint8_t* so = reinterpret_cast<uint8_t*>(s_pan + n16);  // 16-byte aligned staging
  for (int r0 = 0; r0 < 16; r0 += rp) {
    const int nr = min(rp, 16 - r0);
    const size_t a = (size_t)r0 * rowb, n = (size_t)nr * rowb;
    const int ph = (int)(a & 15);
    uint8_t* st = so + ph;  // byte i of the pass at st + i: the same phase as g + a + i
    for (int u = threadIdx.x; u < nr * nS; u += blockDim.x) {
      const int rr = u / nS, S = u - rr * nS;
      gg_panel_unit(fmt, reinterpret_cast<const uint8_t*>(s_pan), nch, r0 + rr, S, st + (size_t)u * ub);
    }
    __syncthreads();
    const size_t h16 = (size_t)((16 - ph) & 15), head = h16 < n ? h16 : n;
    const size_t nw = (n - head) / 16, tail0 = head + nw * 16;
    for (size_t i = threadIdx.x; i < head; i += blockDim.x) g[a + i] = st[i];
    const uint4* sw = reinterpret_cast<const uint4*>(st + head);
    uint4* gw = reinterpret_cast<uint4*>(g + a + head);
    for (size_t i = threadIdx.x; i < nw; i += blockDim.x) gw[i] = sw[i];
    for (size_t i = tail0 + threadIdx.x; i < n; i += blockDim.x) g[a + i] = st[i];
    __syncthreads();  // the staging buffer is the next pass's
  }
}

}  // namespace
}  // namespace xeno::moe_cuda
