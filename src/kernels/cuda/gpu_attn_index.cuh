// GpuAttn: indexer kernels (scores, top-k selection), rollback, bf16 rounding of rows.
#pragma once
#include <cub/block/block_scan.cuh>

#include "kernels/cuda/gpu_attn_linear.cuh"
#include "kernels/cuda/gpu_attn_types.cuh"

namespace xeno::attn_cuda {
namespace {

// ---------------------------------------------------------------------------------------------------------------
// indexer: scores s[t][j] = sum_h w[t][h] relu(q[t][h] . k[j]) over the visible keys. A CTA = (row t, key range) with
// 4 warps; keys decoded from the grouped fp4 cache to bf16 in tiles of 64; IH = 32 heads (2 m-tiles) x 16 keys per
// warp.
constexpr int kIKT = 64;
struct IdxArgs {
  int T, pos, r, IH, ID;
  const __nv_bfloat16* q;  // [T][IH][ID]
  const float* w;          // [T][IH]
  const uint8_t* icomp;
  float* sc;  // [rows][ld]
  int64_t ld;
  int t0;            // first row of this group
  int keys_per_cta;  // 0: from the visible keys and gridDim.y (graphs)
  const Dyn* dyn;
  // masked layers with candidate lists: a row with call[row0 + t] == 0 scores only the keys of its CK candidate blocks
  // (clist row: ascending block numbers, CB keys each), the CTAs splitting those CK * CB keys
  const int32_t* clist;
  const uint8_t* call;
  int row0, CB, CK;
  bool masked;
  // the candidate source (ratio 1, a block = CB = 8 keys = one n-tile): the maxima of the row's blocks, [rows][ld_b]
  float* bm;
  int64_t ld_b;
  int nr;  // the group's rows (idx_scores_rows)
};
// Two e2m1 codes (one byte of the grouped cache, low nibble first) times 2^E as two bf16 (low half first): the bits of
// __float2bfloat16_rn(c_e2m1[code] * pow2i(E)). The product is exact, so a half is the sign, the exponent field
// 126 + E + ee and the mantissa bit m of the code s.ee.m (0.5 = 1.0 * 2^-1: the field 126 + E alone), i.e.
// sign | ((126 + E) << 7) + off with off = (x == 1 ? 0 : x) << 6 for the code's x = ee.m, and zero for x = 0.
// e2m1x2_tab(byte): both halves' sign | off, and bit 0 of a half set when its code is not zero (a half's low six bits
// are free); e2m1x2_bf16 adds the exponent field to the flagged halves.
__device__ __forceinline__ uint32_t e2m1x2_tab(uint32_t p) {
  const uint32_t x0 = p & 7, x1 = (p >> 4) & 7;
  const uint32_t lo = ((p & 8) << 12) | (x0 ? ((x0 == 1 ? 0u : x0) << 6) | 1u : 0u);
  const uint32_t hi = ((p & 0x80) << 8) | (x1 ? ((x1 == 1 ? 0u : x1) << 6) | 1u : 0u);
  return lo | hi << 16;
}
__device__ __forceinline__ uint32_t e2m1x2_bf16(const uint32_t* tab, uint32_t p, int E) {
  if ((unsigned)(E + 125) > 250u) {  // a field outside 1..254 (denormal, overflow): the float path
    const float sc = pow2i(E);
    return pack2(__float2bfloat16_rn(c_e2m1[p & 15] * sc), __float2bfloat16_rn(c_e2m1[p >> 4] * sc));
  }
  const uint32_t t = tab[p], nz = t & 0x00010001u;
  return (t ^ nz) + nz * ((uint32_t)(126 + E) << 7);
}
// A warp scores 16 keys (two n-tiles) against the row's 32 heads (two m-tiles) per pass. A key fragment register (one
// key, two consecutive dims) is one byte of the grouped fp4 cache, decoded in the lane that feeds it to the MMA; the
// bytes of half a pass are loaded before its MMAs (the loads' latency overlaps). The query rows sit in shared memory.
__global__ void __launch_bounds__(128) idx_scores(IdxArgs a) {
  constexpr int ID = 128, KS = ID / 16,
                LD = ID + 8;  // (the grouped cache's layout; checked where the kernel is launched)
  __shared__ __align__(16) __nv_bfloat16 Qs[32 * LD];
  __shared__ uint32_t Tab[256];
  if (a.dyn) a.pos = a.dyn->pos, a.icomp = a.dyn->ks_icomp, a.clist = a.dyn->clist, a.call = a.dyn->call;
  if (!a.masked) a.clist = nullptr;
  const int t = a.t0 + blockIdx.x;
  const int64_t nvis = ((int64_t)a.pos + t + 1) / a.r;
  // the keys this row scores: positions 0 .. nvis - 1, or (candidate list) entries v = 0 .. CK * CB - 1 of the row's
  // blocks, key(v) = clist[v / CB] * CB + v % CB (ascending), those at or past nvis skipped
  const int32_t* cl = a.clist && !a.call[a.row0 + t] ? a.clist + (size_t)(a.row0 + t) * a.CK : nullptr;
  const int64_t nkeys = cl ? (int64_t)a.CK * a.CB : nvis;
  int64_t kpc = cl ? 0 : a.keys_per_cta;
  if (cl)
    kpc = (nkeys + gridDim.y - 1) / gridDim.y + 63 & ~(int64_t)63;
  else if (!kpc)
    kpc = (((int64_t)a.pos + a.T) / a.r + gridDim.y - 1) / gridDim.y + 63 & ~(int64_t)63;
  const int64_t j0c = (int64_t)blockIdx.y * kpc;
  if (j0c >= nkeys) return;
  const int64_t j1c = min(nkeys, j0c + kpc);
  auto key_of = [&](int64_t v) -> int64_t { return cl ? (int64_t)cl[v / a.CB] * a.CB + v % a.CB : v; };
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
  // query rows: heads 0 .. 31 (zero rows past IH), each padded to LD
  for (int i = tid; i < 32 * ID / 8; i += blockDim.x) {
    const int h = i / (ID / 8), k = (i % (ID / 8)) * 8;
    *reinterpret_cast<uint4*>(Qs + h * LD + k) =
        h < a.IH ? *reinterpret_cast<const uint4*>(a.q + ((size_t)t * a.IH + h) * ID + k) : make_uint4(0u, 0u, 0u, 0u);
  }
  for (int i = tid; i < 256; i += blockDim.x) Tab[i] = e2m1x2_tab((uint32_t)i);
  float wh[2][2];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const int h0 = mt * 16 + g, h1 = h0 + 8;
    wh[mt][0] = h0 < a.IH ? a.w[(size_t)t * a.IH + h0] : 0.f;
    wh[mt][1] = h1 < a.IH ? a.w[(size_t)t * a.IH + h1] : 0.f;
  }
  __syncthreads();
  for (int64_t j0 = j0c + warp * 16; j0 < j1c; j0 += kIKT) {
    // this lane's key of each n-tile: the byte of dims 16 ks + 2c, 2c + 1 is row 4 ks + (c >> 1) of its group's
    // [32 dim quads][16 keys][2 bytes], byte c & 1; dims + 8: two rows on
    const uint8_t* kb[2];
    const int8_t* ex[2];
    bool ok[2];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int64_t v = j0 + nt * 8 + g, j = v < j1c ? key_of(v) : nvis;
      ok[nt] = j < nvis;
      const uint8_t* grp = a.icomp + (size_t)((ok[nt] ? j : 0) / kIdxGroup) * kIdxGroupBytes;
      const int ln = (int)((ok[nt] ? j : 0) % kIdxGroup);
      kb[nt] = grp + ((size_t)(c >> 1) * 16 + ln) * 2 + (c & 1);
      ex[nt] = reinterpret_cast<const int8_t*>(grp + 4 * 8 * 16 * 2) + ln;
    }
    float acc[2][2][4] = {};
#pragma unroll
    for (int hp = 0; hp < 2; ++hp) {  // half a pass: 4 k-steps, 64 dims (two exponent blocks)
      uint32_t by[2][KS / 2][2];
      int E[2][2];
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {  // (a key past the row's: code 0, exponent 0 = +0)
#pragma unroll
        for (int q = 0; q < KS / 2; ++q) {
          const int ks = hp * (KS / 2) + q;
          by[nt][q][0] = ok[nt] ? kb[nt][(size_t)(4 * ks) * 32] : 0u;
          by[nt][q][1] = ok[nt] ? kb[nt][(size_t)(4 * ks + 2) * 32] : 0u;
        }
#pragma unroll
        for (int e = 0; e < 2; ++e) E[nt][e] = ok[nt] ? ex[nt][(hp * 2 + e) * 16] : 0;
      }
#pragma unroll
      for (int q = 0; q < KS / 2; ++q) {
        const int ks = hp * (KS / 2) + q;
        uint32_t b0[2], b1[2];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          b0[nt] = e2m1x2_bf16(Tab, by[nt][q][0], E[nt][q >> 1]);
          b1[nt] = e2m1x2_bf16(Tab, by[nt][q][1], E[nt][q >> 1]);
        }
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          const __nv_bfloat16* q0 = Qs + (mt * 16 + g) * LD + 16 * ks + 2 * c;
          const uint32_t a0 = ld32(q0), a1 = ld32(q0 + 8 * LD), a2 = ld32(q0 + 8), a3 = ld32(q0 + 8 * LD + 8);
#pragma unroll
          for (int nt = 0; nt < 2; ++nt) mma16816(acc[mt][nt], a0, a1, a2, a3, b0[nt], b1[nt]);
        }
      }
    }
    // relu, head weights, sum over the 32 heads: lane holds heads g, g+8, g+16, g+24 for keys 2c, 2c+1 of each n-tile
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const float w0 = wh[mt][0], w1 = wh[mt][1];
        s0 += w0 * fmaxf(acc[mt][nt][0], 0.f) + w1 * fmaxf(acc[mt][nt][2], 0.f);
        s1 += w0 * fmaxf(acc[mt][nt][1], 0.f) + w1 * fmaxf(acc[mt][nt][3], 0.f);
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 4);
      s0 += __shfl_xor_sync(0xffffffffu, s0, 8);
      s0 += __shfl_xor_sync(0xffffffffu, s0, 16);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 4);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 8);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 16);
      if (g == 0) {
        const int64_t v = j0 + nt * 8 + 2 * c;
        float* o = a.sc + (size_t)blockIdx.x * a.ld;
        if (v < j1c) {
          const int64_t j = key_of(v);
          if (j < nvis) o[j] = s0;
        }
        if (v + 1 < j1c) {
          const int64_t j = key_of(v + 1);
          if (j < nvis) o[j] = s1;
        }
      }
      if (a.bm) {  // (never a masked layer: v is the position)
        const int64_t v = j0 + nt * 8 + 2 * c;
        float mx = fmaxf(v < j1c ? s0 : -INFINITY, v + 1 < j1c ? s1 : -INFINITY);
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        if (lane == 0 && j0 + nt * 8 < j1c) a.bm[(size_t)blockIdx.x * a.ld_b + (j0 + nt * 8) / 8] = mx;
      }
    }
  }
}

// The scores of several rows: a CTA = (a chunk of RC rows, a key range) with the rows looped inside, so a key's
// fragments are loaded and decoded once for all of them; the query fragments by ldmatrix. Every row's sums are
// idx_scores' instruction sequence. Not for rows with candidate lists (each has its own keys). NW warps: 8 for the
// few rows of a step, 16 for a long forward's (more warps on an SM beside the 8 rows' queries in shared memory).
constexpr int kIdxRowsCta = 8;
inline size_t idx_rows_smem(int rc) { return 256 * 4 + (size_t)rc * 32 * 4 + (size_t)rc * 32 * (128 + 8) * 2; }
template <int NW>
__global__ void __launch_bounds__(32 * NW) idx_scores_rows(IdxArgs a, int RC) {
  constexpr int ID = 128, KS = ID / 16, LD = ID + 8;
  extern __shared__ __align__(16) unsigned char ism[];
  uint32_t* Tab = reinterpret_cast<uint32_t*>(ism);                    // [256]
  float* Ws = reinterpret_cast<float*>(Tab + 256);                     // [RC][32] head weights (zero past IH)
  __nv_bfloat16* Qs = reinterpret_cast<__nv_bfloat16*>(Ws + RC * 32);  // [RC][32][LD]
  if (a.dyn) a.pos = a.dyn->pos, a.icomp = a.dyn->ks_icomp;
  const int tr0 = a.t0 + blockIdx.x * RC, nrr = min(RC, a.t0 + a.nr - tr0);
  const int64_t nv_hi = ((int64_t)a.pos + tr0 + nrr) / a.r;  // (the CTA's last row sees the most keys)
  int64_t kpc = a.keys_per_cta;
  if (!kpc) kpc = (((int64_t)a.pos + a.T) / a.r + gridDim.y - 1) / gridDim.y + 63 & ~(int64_t)63;
  const int64_t j0c = (int64_t)blockIdx.y * kpc;
  if (j0c >= nv_hi) return;
  const int64_t j1c = min(nv_hi, j0c + kpc);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
  for (int i = tid; i < nrr * 32 * ID / 8; i += blockDim.x) {
    const int rr = i / (32 * ID / 8), h = i / (ID / 8) % 32, k = (i % (ID / 8)) * 8;
    *reinterpret_cast<uint4*>(Qs + (rr * 32 + h) * LD + k) =
        h < a.IH ? *reinterpret_cast<const uint4*>(a.q + ((size_t)(tr0 + rr) * a.IH + h) * ID + k)
                 : make_uint4(0u, 0u, 0u, 0u);
  }
  for (int i = tid; i < nrr * 32; i += blockDim.x) {
    const int rr = i >> 5, h = i & 31;
    Ws[i] = h < a.IH ? a.w[(size_t)(tr0 + rr) * a.IH + h] : 0.f;
  }
  for (int i = tid; i < 256; i += blockDim.x) Tab[i] = e2m1x2_tab((uint32_t)i);
  __syncthreads();
  // this lane's ldmatrix row: query row mt * 16 + (lane & 15), dims 16 ks + 8 (lane >> 4)
  const uint32_t qlane = (uint32_t)__cvta_generic_to_shared(Qs + (lane & 15) * LD + 8 * (lane >> 4));
  for (int64_t j0 = j0c + warp * 16; j0 < j1c; j0 += 16 * NW) {
    // this lane's key of each n-tile (idx_scores' layout), decoded once: b[nt][ks][0 / 1]
    uint32_t b[2][KS][2];
    {
      const uint8_t* kb[2];
      const int8_t* ex[2];
      bool ok[2];
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int64_t j = j0 + nt * 8 + g;
        ok[nt] = j < j1c;
        const uint8_t* grp = a.icomp + (size_t)((ok[nt] ? j : 0) / kIdxGroup) * kIdxGroupBytes;
        const int ln = (int)((ok[nt] ? j : 0) % kIdxGroup);
        kb[nt] = grp + ((size_t)(c >> 1) * 16 + ln) * 2 + (c & 1);
        ex[nt] = reinterpret_cast<const int8_t*>(grp + 4 * 8 * 16 * 2) + ln;
      }
      uint32_t by[2][KS][2];
      int E[2][4];
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          by[nt][ks][0] = ok[nt] ? kb[nt][(size_t)(4 * ks) * 32] : 0u;
          by[nt][ks][1] = ok[nt] ? kb[nt][(size_t)(4 * ks + 2) * 32] : 0u;
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) E[nt][e] = ok[nt] ? ex[nt][e * 16] : 0;
      }
#pragma unroll
      for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          b[nt][ks][0] = e2m1x2_bf16(Tab, by[nt][ks][0], E[nt][ks >> 1]);
          b[nt][ks][1] = e2m1x2_bf16(Tab, by[nt][ks][1], E[nt][ks >> 1]);
        }
    }
    for (int rr = 0; rr < nrr; ++rr) {
      const int t = tr0 + rr;
      const int64_t nvis = ((int64_t)a.pos + t + 1) / a.r, j1 = min(nvis, j0c + kpc);
      if (j0 >= j1) continue;
      float acc[2][2][4] = {};
#pragma unroll
      for (int ks = 0; ks < KS; ++ks)
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          uint32_t a0, a1, a2, a3;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                       : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                       : "r"(qlane + (uint32_t)(((rr * 32 + mt * 16) * LD + 16 * ks) * 2)));
#pragma unroll
          for (int nt = 0; nt < 2; ++nt) mma16816(acc[mt][nt], a0, a1, a2, a3, b[nt][ks][0], b[nt][ks][1]);
        }
      // relu, head weights, sum over the 32 heads (as idx_scores)
      const float* wr = Ws + rr * 32;
      float* o = a.sc + (size_t)(t - a.t0) * a.ld;
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        float s0 = 0.f, s1 = 0.f;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          const float w0 = wr[mt * 16 + g], w1 = wr[mt * 16 + g + 8];
          s0 += w0 * fmaxf(acc[mt][nt][0], 0.f) + w1 * fmaxf(acc[mt][nt][2], 0.f);
          s1 += w0 * fmaxf(acc[mt][nt][1], 0.f) + w1 * fmaxf(acc[mt][nt][3], 0.f);
        }
        s0 += __shfl_xor_sync(0xffffffffu, s0, 4);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 8);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 16);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 4);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 8);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 16);
        const int64_t v = j0 + nt * 8 + 2 * c;
        if (g == 0) {
          if (v < j1) o[v] = s0;
          if (v + 1 < j1) o[v + 1] = s1;
        }
        if (a.bm) {
          float mx = fmaxf(v < j1 ? s0 : -INFINITY, v + 1 < j1 ? s1 : -INFINITY);
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
          if (lane == 0 && j0 + nt * 8 < j1) a.bm[(size_t)(t - a.t0) * a.ld_b + (j0 + nt * 8) / 8] = mx;
        }
      }
    }
  }
}

// order key of a score (idx_key's high word): larger = better
__device__ __forceinline__ uint32_t skey(float s) {
  s = __fadd_rn(s, 0.f);
  uint32_t u = __float_as_uint(s);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Top-k of row t: the K best eligible positions by (score desc, position asc), written in ascending position order.
// One CTA of 1024 threads per row (block_topk).
constexpr int kSelThreads = 1024, kSelBins = 256, kSelCap = 4096, kSelStride = 64, kSelSmall = 8192;
struct SelArgs {
  int pos, r, K, row0, t0;
  const float* sc;  // group rows, ld
  int64_t ld;
  int32_t *sel, *nsel;  // rows of K entries, their counts
  // masks (masked layers): eligible = call[t] || bit(j / CB) of cmask row; null: every visible position
  const uint32_t* cmask;
  const uint8_t* call;
  int64_t cm_words;
  int CB;
  bool masked;
  const Dyn* dyn;
  // candidate lists (step scratch; null: masks only): idx_cand writes each masked row's CK blocks in ascending order,
  // in place of its mask, and idx_select of a masked layer walks them instead of every visible position
  int32_t* clist;
  int CK;
};
// block_topk's shared memory (one set per kernel)
struct TopkMem {
  uint16_t (*wh)[kSelBins];  // [32 warps][bins]: each warp's own histogram; after the select, the taken elements
  uint32_t* tot;             // [bins]
  int32_t* cand;             // [kSelCap]
  int* si;                   // [4]
};
// One radix digit (8 bits at `shift`) of the need-th largest key among the elements i < cnt that get(i, key) admits
// and whose key continues `prefix`: prefix / pmask / need move on to the next digit; `bucket` = the elements at the
// digit found. False (nothing changed): fewer than `need` such elements. A warp's lanes of one digit are merged by
// __match_any_sync; the warp counts into its own histogram (no atomics; at most 65535 elements per warp and digit:
// cnt <= 2^21), or, for at most kSelSmall elements, straight into the shared one (an atomic per warp and digit).
template <class Get>
__device__ __forceinline__ bool topk_digit(int64_t cnt, Get get, int shift, uint32_t& prefix, uint32_t& pmask,
                                           int& need, int& bucket, const TopkMem& m) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const bool small = cnt <= kSelSmall;
  if (small) {
    if (tid < kSelBins) m.tot[tid] = 0;
  } else {
    uint16_t* wf = &m.wh[0][0];
    for (int i = tid; i < 32 * kSelBins; i += kSelThreads) wf[i] = 0;
  }
  __syncthreads();
  for (int64_t i0 = 0; i0 < cnt; i0 += kSelThreads) {
    uint32_t k = 0;
    const bool v = i0 + tid < cnt && get(i0 + tid, k) && (k & pmask) == prefix;
    const unsigned act = __ballot_sync(0xffffffffu, v);
    if (v) {
      const unsigned bin = (k >> shift) & 255u;
      const unsigned peers = __match_any_sync(act, bin);
      if (lane == __ffs(peers) - 1) {
        if (small)
          atomicAdd(&m.tot[bin], (uint32_t)__popc(peers));
        else
          m.wh[warp][bin] += (uint16_t)__popc(peers);
      }
    }
  }
  __syncthreads();
  if (!small) {
    if (tid < kSelBins) {
      uint32_t sum = 0;
      for (int w = 0; w < 32; ++w) sum += m.wh[w][tid];
      m.tot[tid] = sum;
    }
    __syncthreads();
  }
  if (tid < 32) {  // the digit where the count from the top reaches `need`: lane l sums digits 255 - 8l .. 248 - 8l
    int part[8], sum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) part[i] = (int)m.tot[255 - 8 * tid - i], sum += part[i];
    int incl = sum;  // inclusive scan over the lanes (lane 0 = the highest digits)
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (tid >= o) incl += v;
    }
    const int excl = incl - sum;
    const unsigned hit = __ballot_sync(0xffffffffu, excl < need && incl >= need);
    if (tid == 0) m.si[2] = hit != 0;
    if (hit && tid == __ffs(hit) - 1) {
      int cum = excl, i = 0;
      while (cum + part[i] < need) cum += part[i++];
      m.si[0] = 255 - 8 * tid - i;
      m.si[1] = need - cum;  // still needed from this digit
    }
  }
  __syncthreads();
  const bool ok = m.si[2] != 0;
  if (ok) {
    bucket = (int)m.tot[m.si[0]];
    prefix |= (uint32_t)m.si[0] << shift;
    pmask |= 255u << shift;
    need = m.si[1];
  }
  __syncthreads();  // (the next pass rewrites si and tot)
  return ok;
}
__device__ __forceinline__ bool sel_elig(const SelArgs& a, int t, int64_t j) {
  const int64_t b = j / a.CB;
  return (a.cmask[(size_t)(a.row0 + t) * a.cm_words + (b >> 5)] >> (b & 31)) & 1u;
}
// The K best of the elements 0 .. n - 1 that elig() admits (n_elig of them, K <= n_elig) by (key desc, element asc):
// emit(i, element), i = 0 .. K - 1 in ascending element order. A radix select (topk_digit) finds the K-th largest key
// and how many of its elements, the lowest, are taken.
//  * K small against n_elig: the select first runs over a sample (every kSelStride-th element) for a key that about
//    kSelCap / 2 elements reach; one pass over the elements collects those, and the select, the ties and the order by
//    element are worked out among them. At least K collected = the K best are among them. A sample that misleads
//    (fewer than K, more than kSelCap, or more elements at the K-th key than the list holds: many equal keys) leaves
//  * the select over every element and an ordered compaction (every element above the K-th key, the lowest at it).
template <class Key, class Elig, class Emit>
__device__ void block_topk(int64_t n, int64_t n_elig, int K, Key key, Elig elig, Emit emit, const TopkMem& m) {
  using Scan = cub::BlockScan<int, kSelThreads>;
  __shared__ typename Scan::TempStorage scan_tmp;
  const int tid = threadIdx.x;
  if (K <= 0) return;
  auto every = [&](int64_t j, uint32_t& k) {
    if (!elig(j)) return false;
    k = key(j);
    return true;
  };
  uint32_t prefix = 0, pmask = 0;
  int need = K, bucket = 0;
  if ((int64_t)K * 8 <= kSelCap && n_elig > kSelCap) {
    // the sample's key of rank kSelCap / 2 / kSelStride: about kSelCap / 2 >= 4 K elements at or above it
    auto smp = [&](int64_t i, uint32_t& k) { return every(i * kSelStride + kSelStride / 2, k); };
    uint32_t tp = 0, tm = 0;
    int tn = kSelCap / 2 / kSelStride, tb = 0;
    bool ok = true;
    for (int pass = 0; pass < 4 && ok; ++pass) ok = topk_digit(n / kSelStride, smp, 24 - 8 * pass, tp, tm, tn, tb, m);
    if (ok) {
      if (tid == 0) m.si[3] = 0;
      __syncthreads();
      for (int64_t j = tid; j < n; j += kSelThreads) {
        uint32_t k;
        if (every(j, k) && k >= tp) {
          const int slot = atomicAdd(&m.si[3], 1);
          if (slot < kSelCap) m.cand[slot] = (int32_t)j;
        }
      }
      __syncthreads();
      const int C = m.si[3];
      __syncthreads();
      if (C >= K && C <= kSelCap) {
        auto cnd = [&](int64_t i, uint32_t& k) {
          k = key(m.cand[i]);
          return true;
        };
        for (int pass = 0; pass < 4; ++pass) topk_digit(C, cnd, 24 - 8 * pass, prefix, pmask, need, bucket, m);
        // prefix = the K-th largest key, bucket = the collected elements at it, need = how many of them are taken.
        // The taken ones, unordered, in the histograms' memory: [0, K), the elements at the key behind them.
        int32_t* tk = reinterpret_cast<int32_t*>(&m.wh[0][0]);
        int32_t* eq = tk + K;
        if (bucket <= 32 * kSelBins / 2 - K) {
          if (tid == 0) m.si[3] = 0, m.si[1] = 0;
          __syncthreads();
          for (int i = tid; i < C; i += kSelThreads) {
            const int32_t e = m.cand[i];
            const uint32_t k = key(e);
            if (k > prefix)
              tk[atomicAdd(&m.si[3], 1)] = e;
            else if (k == prefix)
              eq[atomicAdd(&m.si[1], 1)] = e;
          }
          __syncthreads();
          for (int i = tid; i < bucket; i += kSelThreads) {
            const int32_t e = eq[i];
            int lower = 0;
            if (need < bucket)
              for (int u = 0; u < bucket; ++u) lower += eq[u] < e;
            if (lower < need) tk[atomicAdd(&m.si[3], 1)] = e;
          }
          __syncthreads();
          if (tid < K) {
            const int32_t e = tk[tid];
            int rank = 0;
            for (int u = 0; u < K; ++u) rank += tk[u] < e;
            emit(rank, e);
          }
          return;
        }
        prefix = 0, pmask = 0, need = K;
      }
    }
  }
  for (int pass = 0; pass < 4; ++pass) topk_digit(n, every, 24 - 8 * pass, prefix, pmask, need, bucket, m);
  // threshold key `prefix`: all keys above it, the first `need` at it (by element). A thread takes a run of
  // consecutive elements; the runs' counts scanned once give where each thread's taken elements start.
  const int64_t per = (n + kSelThreads - 1) / kSelThreads, lo = min(n, (int64_t)tid * per), hi = min(n, lo + per);
  int gt = 0, eq = 0;
  for (int64_t j = lo; j < hi; ++j)
    if (elig(j)) {
      const uint32_t k = key(j);
      gt += k > prefix;
      eq += k == prefix;
    }
  int gt0, eq0;
  Scan(scan_tmp).ExclusiveSum(gt, gt0);
  __syncthreads();
  Scan(scan_tmp).ExclusiveSum(eq, eq0);
  __syncthreads();
  int out = gt0 + min(eq0, need);  // taken by the threads before this one
  for (int64_t j = lo; j < hi; ++j)
    if (elig(j)) {
      const uint32_t k = key(j);
      if (k > prefix || (k == prefix && eq0++ < need)) emit(out++, j);
    }
}
__global__ void __launch_bounds__(kSelThreads) idx_select(SelArgs a) {
  __shared__ uint16_t wh[32][kSelBins];
  __shared__ uint32_t tot[kSelBins];
  __shared__ int32_t cand[kSelCap];
  __shared__ int si[4];
  const TopkMem m{wh, tot, cand, si};
  if (a.dyn)
    a.pos = a.dyn->pos, a.sel = a.dyn->sel, a.nsel = a.dyn->nsel, a.cmask = a.dyn->cmask, a.call = a.dyn->call,
    a.clist = a.dyn->clist;
  const int t = a.t0 + blockIdx.x;
  const int64_t nvis = ((int64_t)a.pos + t + 1) / a.r;
  int32_t* sel = a.sel + (size_t)(a.row0 + t) * a.K;
  if (nvis <= a.K) {
    for (int64_t j = threadIdx.x; j < nvis; j += blockDim.x) sel[j] = (int32_t)j;
    if (threadIdx.x == 0) a.nsel[a.row0 + t] = (int32_t)nvis;
    return;
  }
  const float* s = a.sc + (size_t)blockIdx.x * a.ld;
  // the elements: every visible position; masked rows: those of the mask's blocks, or (candidate list) the entries
  // v of the row's CK blocks in ascending order, position J(v) — the same eligible positions in the same order
  const bool open = !a.masked || a.call[a.row0 + t];
  const int32_t* cl = !open && a.clist ? a.clist + (size_t)(a.row0 + t) * a.CK : nullptr;
  const int CB = a.CB;
  auto J = [&](int64_t v) -> int64_t { return cl ? (int64_t)cl[v / CB] * CB + v % CB : v; };
  auto elig = [&](int64_t v) -> bool { return open || (cl ? J(v) < nvis : sel_elig(a, t, v)); };
  const int64_t n = cl ? (int64_t)a.CK * CB : nvis;
  int64_t ne = n;
  if (!open) {  // masked rows may have fewer than K eligible
    __shared__ int cnt;
    if (threadIdx.x == 0) cnt = 0;
    __syncthreads();
    int c = 0;
    for (int64_t v = threadIdx.x; v < n; v += blockDim.x) c += elig(v);
    atomicAdd(&cnt, c);
    __syncthreads();
    ne = cnt;
  }
  const int K = (int)min((int64_t)a.K, ne);
  block_topk(
      n, ne, K, [&](int64_t v) { return skey(s[J(v)]); }, elig, [&](int i, int64_t v) { sel[i] = (int32_t)J(v); }, m);
  if (threadIdx.x == 0) a.nsel[a.row0 + t] = K;
}

// candidate source: block maxima (blocks of CB positions, the newest visible block +inf) -> the CK best blocks' mask
// bits or (step scratch) their ascending list; call[t] = every reachable block fits CK (neither). One CTA per row;
// bm: scratch [rows][ld_b]
__global__ void __launch_bounds__(kSelThreads)
    idx_cand(SelArgs a, int CK, float* bm, int64_t ld_b, uint32_t* cmask, uint8_t* call, bool have_bm) {
  __shared__ uint16_t wh[32][kSelBins];
  __shared__ uint32_t tot[kSelBins];
  __shared__ int32_t cand[kSelCap];
  __shared__ int si[4];
  const TopkMem m{wh, tot, cand, si};
  if (a.dyn) {
    a.pos = a.dyn->pos, a.sel = a.dyn->sel, a.nsel = a.dyn->nsel, a.cmask = a.dyn->cmask, a.call = a.dyn->call;
    cmask = a.dyn->cmask, call = a.dyn->call, a.clist = a.dyn->clist;
  }
  const int t = a.t0 + blockIdx.x;
  const int64_t nvis = ((int64_t)a.pos + t + 1) / a.r;
  const int64_t nb = (nvis + a.CB - 1) / a.CB;
  const bool all = nb <= CK;
  if (threadIdx.x == 0) call[a.row0 + t] = all;
  if (all || nvis <= 0) return;
  const float* s = a.sc + (size_t)blockIdx.x * a.ld;
  float* b = bm + (size_t)blockIdx.x * ld_b;
  const int64_t last = (nvis - 1) / a.CB;
  if (have_bm) {  // idx_scores wrote the maxima
    if (threadIdx.x == 0) b[last] = INFINITY;
  } else {
    for (int64_t i = threadIdx.x; i < nb; i += blockDim.x) {
      float mx = -INFINITY;
      for (int64_t j = i * a.CB; j < min(nvis, (i + 1) * a.CB); ++j) mx = fmaxf(mx, s[j]);
      b[i] = i == last ? INFINITY : mx;
    }
  }
  int32_t* cl = a.clist ? a.clist + (size_t)(a.row0 + t) * CK : nullptr;  // (CK == a.CK)
  uint32_t* mk = cmask + (size_t)(a.row0 + t) * a.cm_words;
  if (!cl)
    for (int64_t i = threadIdx.x; i < (nb + 31) / 32; i += blockDim.x) mk[i] = 0;
  __syncthreads();
  block_topk(
      nb, nb, CK, [&](int64_t i) { return skey(b[i]); }, [](int64_t) { return true; },
      [&](int k, int64_t i) {
        if (cl)
          cl[k] = (int32_t)i;
        else
          atomicOr(&mk[i >> 5], 1u << (i & 31));
      },
      m);
}
// graphs: a recorded step's compressor state and rows into the conversation's record (the plain path's four copies)
__global__ void rec_state_k(const Dyn* dyn, const float* __restrict__ ckv, const float* __restrict__ csc, int sf,
                            int td) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < sf) dyn->rec_kv[i] = dyn->st_kv[i], dyn->rec_sc[i] = dyn->st_sc[i];
  if (i < td) dyn->rec_ckv[i] = ckv[i], dyn->rec_csc[i] = csc[i];
}
// A recorded forward's rejected rows taken back (GpuAttn::rollback), one block per recorded layer: the ring slots the
// rows from `keep` on wrote get their old entries; a kv source's compressor state is the recorded one with the kept
// rows' in their slots (a slot's last kept row: comp_step's order of writes).
__global__ void rollback_k(const RbLayer* __restrict__ tab, int keep, int W, int D) {
  const RbLayer L = tab[blockIdx.x];
  const int t0 = max(0, L.T - W), tb = max(keep, t0), nw = kSlot / 16;
  for (int i = threadIdx.x; i < (L.T - tb) * nw; i += blockDim.x) {
    const int t = tb + i / nw, k = i % nw;
    reinterpret_cast<uint4*>(L.ring + (size_t)((L.pos + t) % W) * kSlot)[k] =
        reinterpret_cast<const uint4*>(L.rec_ring + (size_t)(t - t0) * kSlot)[k];
  }
  if (!L.kv) return;
  const int r = max(1, L.ratio);
  for (int i = threadIdx.x; i < r * D; i += blockDim.x) {
    const int s = i / D, d = i - s * D;
    float kv = L.rec_kv[i], sc = L.rec_sc[i];
    if (L.ratio > 1)
      for (int t = keep - 1; t >= 0; --t)
        if ((L.pos + t) % r == s) {
          kv = L.rec_ckv[(size_t)t * D + d], sc = L.rec_csc[(size_t)t * D + d];
          break;
        }
    L.st_kv[i] = kv, L.st_sc[i] = sc;
  }
}
// fp32 rows -> bf16 rows (+ their fp32 values)
__global__ void round_rows_k(const float* __restrict__ x, __nv_bfloat16* __restrict__ y, float* __restrict__ yf,
                             size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const __nv_bfloat16 b = __float2bfloat16_rn(x[i]);
    y[i] = b;
    if (yf) yf[i] = __bfloat162float(b);
  }
}
void round_rows(const float* x, __nv_bfloat16* y, float* yf, size_t n, cudaStream_t st) {
  round_rows_k<<<(unsigned)std::min<size_t>(1024, (n + 255) / 256), 256, 0, st>>>(x, y, yf, n);
}

}  // namespace
}  // namespace xeno::attn_cuda
