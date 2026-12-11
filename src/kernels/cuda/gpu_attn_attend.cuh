// GpuAttn: attention kernels (chunk partials, merge, prefill epilogue).
#pragma once
#include "kernels/cuda/gpu_attn_state.cuh"
#include "kernels/cuda/gpu_attn_types.cuh"

namespace xeno::attn_cuda {
namespace {

// ---------------------------------------------------------------------------------------------------------------
// attention. A CTA = (row t, entry range, HB blocks of 16 heads from head block HB · blockIdx.z): per head block 2
// halves of the head dim x NS warps, 2 HB NS warps in all (the first 4 H threads also run the softmax). Warp (hb, dh,
// ns) keeps its heads' queries over its half of the dims as mma A fragments in registers and its share of the output
// accumulator; an entry tile of 32 is decoded once into shared memory (bf16, rows padded to
// 1040 B: conflict-free 32-bit fragment loads and ldmatrix), S = Q K^T in two dim halves summed in shared memory, the
// online softmax by 4 threads per head, O += P V with V fragments by ldmatrix.trans. Final (prefill): the epilogue
// (sink, normalisation, inverse RoPE, fp8 quant-sim, bf16) in registers. Partial (decode / verify, fixed chunks of
// kAttnChunk entries: a row's result does not depend on the other rows of its step): records (acc, m, l) per head,
// merged in chunk order by attn_merge.
struct AttnArgs {
  int T, pos, row0, H, D, R, W, K;
  const __nv_bfloat16* q;  // [T][H][D]
  const uint8_t *ring, *kve, *comp;
  const int32_t *sel, *nsel;  // rows row0 + t, sel K entries apart (null: window only)
  int64_t win_lo;             // >= 0: window positions below it invisible from it on
  const float* sink;
  const float* rope;
  int64_t rope_lo;
  float scale;
  bool oq;
  __nv_bfloat16* o;  // [T][H][D] (final)
  float* part;       // decode: [T][chunks][H][D + 4]: acc, m, l (rows of 16-byte multiples)
  int chunks;
  const Dyn* dyn;
  unsigned*
      phase;  // when set: the call's number goes there (the side read's gate of a layer whose indexer comes first)
  unsigned seq;
  // decode, the o path shared with the CPUs (attn_merge): the heads from h_host on go to the host's o rows through
  // their device view instead of o; with oflag set, the launch's last such block publishes the call's number there
  // (the CPUs' rows are complete: no copy, no flag kernel)
  __nv_bfloat16* oh;
  int h_host;
  unsigned* ocount;
  volatile unsigned* oflag;
};
__device__ __forceinline__ void attn_dyn(AttnArgs& a) {
  if (!a.dyn) return;
  a.pos = a.dyn->pos, a.rope_lo = a.dyn->rope_lo, a.ring = a.dyn->ring, a.rope = a.dyn->rope, a.sink = a.dyn->lw.sink;
  if (a.comp) a.comp = a.dyn->ks_comp;
  if (a.sel) a.sel = a.dyn->sel, a.nsel = a.dyn->nsel;
}
__device__ __forceinline__ int attn_count(const AttnArgs& a, int t, int64_t& p0) {
  const int64_t q = (int64_t)a.pos + t;
  p0 = max((int64_t)0, q - a.W + 1);
  if (a.win_lo > p0 && q >= a.win_lo) p0 = a.win_lo;
  return (int)(q - p0 + 1) + (a.sel ? a.nsel[a.row0 + t] : 0);
}
// entry i of row t: window positions first, then the selected compressed entries
__device__ __forceinline__ const uint8_t* attn_entry(const AttnArgs& a, int t, int64_t p0, int nwin, int i,
                                                     bool& comp) {
  if (i < nwin) {
    comp = false;
    const int64_t p = p0 + i;
    return p >= a.pos ? a.kve + (size_t)(p - a.pos) * kSlot : a.ring + (size_t)(p % a.W) * kSlot;
  }
  comp = true;
  return a.comp + (size_t)a.sel[(size_t)(a.row0 + t) * a.K + (i - nwin)] * kCompBytes;
}
__device__ __forceinline__ uint32_t bf2(float x, float y) {
  return pack2(__float2bfloat16_rn(x), __float2bfloat16_rn(y));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(a));
}

// eight e2m1 codes (a word, low nibble first; sign bit 3) times an e4m3 scale given as sc64 = scale * 64, as eight
// bf16: a code s.ee.m becomes the e4m3 byte s << 7 | ee.m << 2, whose value is exactly the code's times 2^-6, so the
// product with sc64 is the code times the scale (exact: at most 6 significant bits), without a table lookup
__device__ __forceinline__ uint4 e2m1x8_bf16(uint32_t x, float sc64) {
  const uint32_t lo = x & 0x0f0f0f0fu, hi = (x >> 4) & 0x0f0f0f0fu;
  const uint32_t fl = ((lo & 0x08080808u) << 4) | ((lo & 0x07070707u) << 2);
  const uint32_t fh = ((hi & 0x08080808u) << 4) | ((hi & 0x07070707u) << 2);
  const uint32_t q0 = __byte_perm(fl, fh, 0x5140), q1 = __byte_perm(fl, fh, 0x7362);
  const float2 a0 = fp8pair(q0), a1 = fp8pair(q0 >> 16), a2 = fp8pair(q1), a3 = fp8pair(q1 >> 16);
  return make_uint4(bf2(a0.x * sc64, a0.y * sc64), bf2(a1.x * sc64, a1.y * sc64), bf2(a2.x * sc64, a2.y * sc64),
                    bf2(a3.x * sc64, a3.y * sc64));
}
// attn_kernel's shared memory without the prefill staging: Ks, Sp, Ps, Fs, Ls
__host__ __device__ inline size_t attn_smem(int H) {
  return (size_t)kAE * kALD * 2 + 2 * (size_t)H * kAE * 4 + (size_t)H * (kAE + 8) * 2 + 2 * H * 4;
}
// prefill: the next tile's raw entries (kv41w 528 B / kv41c 288 B) are copied into shared memory (cp.async) while the
// current tile is computed. Rows 576 B apart, every other pair shifted by 32 B: the decode's 8-byte (window) and 4-byte
// (compressed) reads of a warp's four entries fall on distinct banks.
constexpr int kStageRow = 576, kStageBytes = kAE * kStageRow + 32;
__device__ __forceinline__ int stage_off(int e) { return e * kStageRow + ((e & 2) << 4); }
__device__ __forceinline__ void cp_async16(void* s, const void* g) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((uint32_t)__cvta_generic_to_shared(s)), "l"(g)
               : "memory");
}

// NS (decode / verify): warps per (head block, dim half). Warp ns of them takes the S n-tiles and the output n-tiles of
// its share, each sum the same chain as with one warp (the same bits), with 32 / NS output tiles in registers
template <int HB, bool Final, int NS = 1>
__global__ void __launch_bounds__(64 * HB * NS) attn_kernel(AttnArgs a) {
  static_assert(NS == 1 || (NS == 2 && !Final), "attn_kernel: prefill takes one warp per (head block, dim half)");
  constexpr int H = 16 * HB, NT = 64 * HB * NS, NO = 32 / NS, NTS = 4 / NS;
  if (a.phase && !(blockIdx.x | blockIdx.y | blockIdx.z | threadIdx.x)) *a.phase = a.dyn ? a.dyn->seq : a.seq;
  attn_dyn(a);
  extern __shared__ __align__(16) unsigned char smem[];
  __nv_bfloat16* Ks = reinterpret_cast<__nv_bfloat16*>(smem);              // [32][kALD]
  float* Sp = reinterpret_cast<float*>(Ks + kAE * kALD);                   // [2][H][32]
  __nv_bfloat16* Ps = reinterpret_cast<__nv_bfloat16*>(Sp + 2 * H * kAE);  // [H][40]
  float* Fs = reinterpret_cast<float*>(Ps + H * (kAE + 8));                // [H] factor, then m
  float* Ls = Fs + H;                                                      // [H] l
  uint8_t* St = smem + ((attn_smem(H) + 15) & ~(size_t)15);                // prefill: [32][kStageRow] raw entries
  const int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, c = lane & 3, hb = blockIdx.z * HB + warp % HB;  // hb: global head block
  const int dh = warp / HB % 2, ns = warp / (2 * HB);
  int64_t p0;
  const int n = attn_count(a, t, p0);
  const int nwin = (int)((int64_t)a.pos + t - p0 + 1);
  int e0 = 0, e1 = n;
  if (!Final) {
    e0 = blockIdx.y * kAttnChunk;
    e1 = min(n, e0 + kAttnChunk);
    if (e0 >= n) return;  // a chunk past the row's entries: attn_merge reads the row's own chunks only
  }
  // queries: rows 16 hb + g (+8), dims 256 dh + 16 ks + 2c (+8)
  uint32_t qa[16][4];
  {
    const __nv_bfloat16* q0 = a.q + ((size_t)t * a.H + 16 * hb + g) * kAD + 256 * dh + 2 * c;
    const __nv_bfloat16* q1 = q0 + 8 * kAD;
#pragma unroll
    for (int ks = 0; ks < 16; ++ks) {
      qa[ks][0] = ld32(q0 + 16 * ks);
      qa[ks][1] = ld32(q1 + 16 * ks);
      qa[ks][2] = ld32(q0 + 16 * ks + 8);
      qa[ks][3] = ld32(q1 + 16 * ks + 8);
    }
  }
  float o[NO][4];  // output n-tiles NO ns ..
#pragma unroll
  for (int i = 0; i < NO; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
  float m = -INFINITY, l = 0.f;           // head tid / 4 (4 threads keep the same copy)
  const int sh = tid >> 2, ss = tid & 3;  // (the softmax's threads: tid < 4 H)
  // prefill: copy the tile at entry j into St (8 threads per entry, 16-byte pieces)
  // (one item per thread, NT = 256: the entry's address is looked up a phase ahead, when the next tile is known)
  constexpr bool kOne = NT == kAE * 8;
  auto copy_entry = [&](int e, const uint8_t* ent, bool comp) {
    const int nch = comp ? kCompBytes / 16 : (kAD + kAD / 32) / 16;
    uint8_t* dst = St + stage_off(e);
    for (int q = tid & 7; q < nch; q += 8) cp_async16(dst + 16 * q, ent + 16 * q);
  };
  auto stage = [&](int j) {
    const int nj = min(kAE, e1 - j);
    for (int it = tid; it < kAE * 8; it += NT) {
      const int e = it >> 3;
      if (e >= nj) continue;
      bool comp;
      const uint8_t* ent = attn_entry(a, t, p0, nwin, j + e, comp);
      copy_entry(e, ent, comp);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  const uint8_t* nxt = nullptr;  // kOne: this thread's entry of the next tile (null: none)
  if (Final) stage(e0);
  for (int j0 = e0; j0 < e1; j0 += kAE) {
    const int ne = min(kAE, e1 - j0);
    if (Final) asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();  // the previous tile's readers are done (prefill: and this tile's entries are in St)
    if (Final && kOne) {
      bool comp;
      nxt = j0 + kAE + (tid >> 3) < e1 ? attn_entry(a, t, p0, nwin, j0 + kAE + (tid >> 3), comp) : nullptr;
    }
    // decode / verify (one tile per CTA): (entry, 64-dim segment) items, 16-byte global loads
    if (!Final) {
      for (int it = tid; it < kAE * 8; it += NT) {
        const int e = it >> 3, sg = it & 7;
        uint4* d4 = reinterpret_cast<uint4*>(Ks + e * kALD + sg * 64);
        if (e >= ne) {
#pragma unroll
          for (int k = 0; k < 8; ++k) d4[k] = make_uint4(0, 0, 0, 0);
          continue;
        }
        bool comp;
        const uint8_t* ent = attn_entry(a, t, p0, nwin, j0 + e, comp);
        if (!comp) {
          const int8_t* ex = reinterpret_cast<const int8_t*>(ent + kAD);
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const float sc = pow2i(ex[sg * 2 + hh]);
#pragma unroll
            for (int q4 = 0; q4 < 2; ++q4) {
              const uint4 w = *reinterpret_cast<const uint4*>(ent + sg * 64 + hh * 32 + q4 * 16);
              const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
              uint32_t ob[8];
#pragma unroll
              for (int k = 0; k < 4; ++k) {
                const float2 lo = fp8pair(ww[k]), hi = fp8pair(ww[k] >> 16);
                ob[2 * k] = bf2(lo.x * sc, lo.y * sc);
                ob[2 * k + 1] = bf2(hi.x * sc, hi.y * sc);
              }
              d4[hh * 4 + q4 * 2] = make_uint4(ob[0], ob[1], ob[2], ob[3]);
              d4[hh * 4 + q4 * 2 + 1] = make_uint4(ob[4], ob[5], ob[6], ob[7]);
            }
          }
        } else {
          const uint8_t* scb = ent + kAD / 2;
          const uint4 w0 = *reinterpret_cast<const uint4*>(ent + sg * 32),
                      w1 = *reinterpret_cast<const uint4*>(ent + sg * 32 + 16);
          const uint32_t ww[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
          for (int k = 0; k < 8; ++k)  // word k: dims 8k .. 8k + 7 of the segment; scale per 16 dims
            d4[k] = e2m1x8_bf16(ww[k], fp8pair(scb[sg * 4 + (k >> 1)]).x * 64.f);
        }
      }
    }
    // prefill: (entry, lane sg) items from St; item sg writes the 16-byte chunks sg + 8k (dims 8 sg + 64 k ..), so the
    // 8 lanes of a store phase cover one 128-byte run (conflict-free)
    if (Final)
      for (int it = tid; it < kAE * 8; it += NT) {
        const int e = it >> 3, sg = it & 7;
        uint4* d4 = reinterpret_cast<uint4*>(Ks + e * kALD) + sg;
        if (e < ne) {
          const bool comp = j0 + e >= nwin;
          const uint8_t* ent = St + stage_off(e);
          if (!comp) {
            const int8_t* ex = reinterpret_cast<const int8_t*>(ent + kAD);
#pragma unroll
            for (int k = 0; k < 8; ++k) {  // dims 8 sg + 64 k .. + 8, exponent per 32 dims
              const float sc = pow2i(ex[2 * k + (sg >> 2)]);
              const uint2 w = *reinterpret_cast<const uint2*>(ent + 8 * sg + 64 * k);
              const float2 a0 = fp8pair(w.x), a1 = fp8pair(w.x >> 16), a2 = fp8pair(w.y), a3 = fp8pair(w.y >> 16);
              d4[8 * k] = make_uint4(bf2(a0.x * sc, a0.y * sc), bf2(a1.x * sc, a1.y * sc), bf2(a2.x * sc, a2.y * sc),
                                     bf2(a3.x * sc, a3.y * sc));
            }
          } else {
            const uint8_t* scb = ent + kAD / 2;
#pragma unroll
            for (int k = 0; k < 8;
                 ++k) {  // dims 8 sg + 64 k .. + 8 = one word of codes (low nibble first), scale per 16 dims
              d4[8 * k] = e2m1x8_bf16(*reinterpret_cast<const uint32_t*>(ent + 4 * sg + 32 * k),
                                      fp8pair(scb[4 * k + (sg >> 1)]).x * 64.f);
            }
          }
        } else {
#pragma unroll
          for (int k = 0; k < 8; ++k) d4[8 * k] = make_uint4(0, 0, 0, 0);
        }
      }
    __syncthreads();
    if (Final && j0 + kAE < e1) {  // St is free: the decode above was its last reader
      if (kOne) {
        if (nxt) copy_entry(tid >> 3, nxt, j0 + kAE + (tid >> 3) >= nwin);
        asm volatile("cp.async.commit_group;" ::: "memory");
      } else {
        stage(j0 + kAE);
      }
    }
    // S partial over this warp's dim half: its NTS n-tiles of 8 entries
    {
      float sp[NTS][4] = {};
#pragma unroll
      for (int j = 0; j < NTS; ++j) {
        const __nv_bfloat16* kr = Ks + ((ns * NTS + j) * 8 + g) * kALD + 256 * dh + 2 * c;
#pragma unroll
        for (int ks = 0; ks < 16; ++ks)
          mma16816(sp[j], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], ld32(kr + 16 * ks), ld32(kr + 16 * ks + 8));
      }
      float* dst = Sp + (size_t)dh * H * kAE;
      const int hl = 16 * (warp % HB);  // the CTA's local head rows
#pragma unroll
      for (int j = 0; j < NTS; ++j) {
        const int en = (ns * NTS + j) * 8 + 2 * c;
        *reinterpret_cast<float2*>(dst + (hl + g) * kAE + en) = make_float2(sp[j][0], sp[j][1]);
        *reinterpret_cast<float2*>(dst + (hl + g + 8) * kAE + en) = make_float2(sp[j][2], sp[j][3]);
      }
    }
    __syncthreads();
    // online softmax: head sh, entries 8 ss .. 8 ss + 7
    if (tid < 4 * H) {
      float v[8], mx = -INFINITY;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int e = ss * 8 + i;
        v[i] = e < ne ? (Sp[sh * kAE + e] + Sp[H * kAE + sh * kAE + e]) * a.scale : -INFINITY;
        mx = fmaxf(mx, v[i]);
      }
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      const float mn = fmaxf(m, mx);
      const float fac = m == -INFINITY ? 0.f : __expf(m - mn);
      float sum = 0.f;
      uint32_t pb[4];
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        const float p0v = v[i] == -INFINITY ? 0.f : __expf(v[i] - mn),
                    p1v = v[i + 1] == -INFINITY ? 0.f : __expf(v[i + 1] - mn);
        sum += p0v + p1v;
        pb[i / 2] = bf2(p0v, p1v);
      }
      *reinterpret_cast<uint4*>(Ps + sh * (kAE + 8) + ss * 8) = make_uint4(pb[0], pb[1], pb[2], pb[3]);
      sum += __shfl_xor_sync(0xffffffffu, sum, 1);
      sum += __shfl_xor_sync(0xffffffffu, sum, 2);
      l = l * fac + sum;
      m = mn;
      if (ss == 0) Fs[sh] = fac;
    }
    __syncthreads();
    // O = O * fac + P V over this warp's 16 heads x 256 dims (32 n-tiles)
    {
      const int hl = 16 * (warp % HB);
      const float f0 = Fs[hl + g], f1 = Fs[hl + g + 8];
#pragma unroll
      for (int i = 0; i < NO; ++i) {
        o[i][0] *= f0;
        o[i][1] *= f0;
        o[i][2] *= f1;
        o[i][3] *= f1;
      }
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const __nv_bfloat16* pr = Ps + (hl + g) * (kAE + 8) + 16 * ks + 2 * c;
        const uint32_t a0 = ld32(pr), a1 = ld32(pr + 8 * (kAE + 8)), a2 = ld32(pr + 8),
                       a3 = ld32(pr + 8 * (kAE + 8) + 8);
        // ldmatrix.trans rows: entries 16 ks + (lane & 15), dims 256 dh + 16 np + 8 (lane >> 4)
        const __nv_bfloat16* vr = Ks + (16 * ks + (lane & 15)) * kALD + 256 * dh + 8 * (lane >> 4);
#pragma unroll
        for (int np = 0; np < NO / 2; ++np) {
          uint32_t b0, b1, b2, b3;
          ldsm_x4_t(b0, b1, b2, b3, vr + 16 * (NO / 2 * ns + np));
          mma16816(o[2 * np], a0, a1, a2, a3, b0, b1);
          mma16816(o[2 * np + 1], a0, a1, a2, a3, b2, b3);
        }
      }
    }
  }
  // the heads' m and l for the record; prefill: the heads' sink + normalisation factors, once per head
  __syncthreads();
  if (ss == 0 && tid < 4 * H) {
    if (Final) {
      const float sink = __ldg(a.sink + blockIdx.z * H + sh);
      const float M = fmaxf(m, sink);
      const double em = m == -INFINITY ? 0.0 : exp((double)m - M);
      const double den = (double)l * em + exp((double)sink - M);
      Fs[sh] = (float)(em / den);
    } else {
      Fs[sh] = m;
      Ls[sh] = l;
    }
  }
  __syncthreads();
  const int h0 = 16 * hb + g, hl0 = 16 * (warp % HB) + g, hl1 = hl0 + 8;  // global / CTA-local heads
  if constexpr (!Final) {                                                 // records: acc (unnormalised), m, l
    float* r0 = a.part + (((size_t)t * a.chunks + blockIdx.y) * a.H + h0) * (kAD + 4);
    float* r1 = r0 + 8 * (kAD + 4);
#pragma unroll
    for (int i = 0; i < NO; ++i) {
      const int d = 256 * dh + 8 * (NO * ns + i) + 2 * c;
      *reinterpret_cast<float2*>(r0 + d) = make_float2(o[i][0], o[i][1]);
      *reinterpret_cast<float2*>(r1 + d) = make_float2(o[i][2], o[i][3]);
    }
    if (dh == 0 && ns == 0 && c == 0) {
      r0[kAD] = Fs[hl0], r0[kAD + 1] = Ls[hl0];
      r1[kAD] = Fs[hl1], r1[kAD + 1] = Ls[hl1];
    }
  } else {
    // final: sink + normalisation, inverse RoPE (dims D - R ..: the dh = 1 warps' last n-tiles), fp8 quant-sim per
    // 32 dims (4 n-tiles: the 4 lanes of a row hold them), bf16
    const float gs[2] = {Fs[hl0], Fs[hl1]};
    const float* cs = a.rope + (size_t)(a.pos + t - a.rope_lo) * a.R;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      o[i][0] = __fmul_rn(o[i][0], gs[0]);
      o[i][1] = __fmul_rn(o[i][1], gs[0]);
      o[i][2] = __fmul_rn(o[i][2], gs[1]);
      o[i][3] = __fmul_rn(o[i][3], gs[1]);
      const int d = 256 * dh + 8 * i + 2 * c;
      if (d >= kAD - a.R) {
        const int pi = (d - (kAD - a.R)) / 2;
        const float cc = cs[2 * pi], sn = -cs[2 * pi + 1];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const float x0 = o[i][2 * r], x1 = o[i][2 * r + 1];
          o[i][2 * r] = __fsub_rn(__fmul_rn(x0, cc), __fmul_rn(x1, sn));
          o[i][2 * r + 1] = __fadd_rn(__fmul_rn(x0, sn), __fmul_rn(x1, cc));
        }
      }
    }
    if (a.oq) {
#pragma unroll
      for (int b = 0; b < 8; ++b) {  // 32-dim block b = n-tiles 4b .. 4b + 3
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          float amax = 0.f;
#pragma unroll
          for (int i = 4 * b; i < 4 * b + 4; ++i) amax = fmaxf(amax, fmaxf(fabsf(o[i][2 * r]), fabsf(o[i][2 * r + 1])));
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
          amax = fmaxf(amax, 1e-4f);
          const float s2 = pow2_ceil(__fmul_rn(amax, 1.f / 448.f)), inv = __fdiv_rn(1.f, s2);
#pragma unroll
          for (int i = 4 * b; i < 4 * b + 4; ++i)
#pragma unroll
            for (int k = 0; k < 2; ++k)
              o[i][2 * r + k] = __fmul_rn(e4m3_round(clampf(__fmul_rn(o[i][2 * r + k], inv), -448.f, 448.f)), s2);
        }
      }
    }
    __nv_bfloat16* d0 = a.o + ((size_t)t * a.H + h0) * kAD + 256 * dh + 2 * c;
    __nv_bfloat16* d1 = d0 + 8 * kAD;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      *reinterpret_cast<uint32_t*>(d0 + 8 * i) = bf2(o[i][0], o[i][1]);
      *reinterpret_cast<uint32_t*>(d1 + 8 * i) = bf2(o[i][2], o[i][3]);
    }
  }
}
// the prefill kernel's (attn_kernel<HB, true>): plus the staged entries
inline size_t attn_smem_final(int H) { return ((attn_smem(H) + 15) & ~(size_t)15) + kStageBytes; }

// decode / verify: merge the chunk partials of (row t, head h) in chunk order, then the final epilogue. grid (T, H),
// 128 threads of 4 dims each (the RoPE pairs and the fp8 32-blocks are inside a thread / 8 threads)
__global__ void __launch_bounds__(128) attn_merge(AttnArgs a) {
  attn_dyn(a);
  __shared__ float fk[64];
  __shared__ float gs;  // the factor of the sums (sink and normalisation)
  const int t = blockIdx.x, h = blockIdx.y, D = kAD, tid = threadIdx.x;
  // the step's window entries into the ring (ring_commit's work): every row's attention is done
  if (h == 0 && t >= a.T - a.W && tid < kSlot / 16)  // (the ring is the layer's own: writable)
    reinterpret_cast<uint4*>(const_cast<uint8_t*>(a.ring) + (size_t)((a.pos + t) % a.W) * kSlot)[tid] =
        reinterpret_cast<const uint4*>(a.kve + (size_t)t * kSlot)[tid];
  int64_t p0;
  const int n = attn_count(a, t, p0);
  const int nc = (n + kAttnChunk - 1) / kAttnChunk;
  auto rec = [&](int k) { return a.part + (((size_t)t * a.chunks + k) * a.H + h) * (D + 4); };
  if (tid < 32) {  // chunk maxima and weights (nc <= 64)
    float mk0 = -INFINITY, mk1 = -INFINITY;
    if (tid < nc) mk0 = rec(tid)[D];
    if (tid + 32 < nc) mk1 = rec(tid + 32)[D];
    float M = fmaxf(mk0, mk1);
#pragma unroll
    for (int o = 16; o; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
    float L = 0.f;
    for (int k = tid; k < nc; k += 32) {
      const float* r = rec(k);
      const float f = r[D + 1] > 0.f ? __expf(r[D] - M) : 0.f;
      fk[k] = f;
      L += r[D + 1] * f;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) L += __shfl_xor_sync(0xffffffffu, L, o);
    if (tid == 0) {  // (once per block: the device's double precision is slow)
      const float sink = __ldg(a.sink + h);
      const float MM = fmaxf(M, sink);
      const double em = M == -INFINITY ? 0.0 : exp((double)M - MM);
      const double den = (double)L * em + exp((double)sink - MM);
      gs = (float)(em / den);
    }
  }
  __syncthreads();
  const float gsc = gs;
  const int d0 = tid * 4;
  float x[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
  for (int k = 0; k < nc; ++k) {  // (every chunk's record is loaded, so that the loads go ahead of the sums)
    const float4 v = *reinterpret_cast<const float4*>(rec(k) + d0);
    const float f = fk[k];
    if (f == 0.f) continue;
    x[0] = __fmaf_rn(f, v.x, x[0]);
    x[1] = __fmaf_rn(f, v.y, x[1]);
    x[2] = __fmaf_rn(f, v.z, x[2]);
    x[3] = __fmaf_rn(f, v.w, x[3]);
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) x[i] = __fmul_rn(x[i], gsc);
  if (d0 >= D - a.R) rope_pairs(x, a.rope + (size_t)(a.pos + t - a.rope_lo) * a.R + (d0 - (D - a.R)), 4, true);
  if (a.oq) {  // fp8 quant-sim per 32 dims: 8 threads
    float amax = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    amax = fmaxf(amax, 1e-4f);
    const float s2 = pow2_ceil(__fmul_rn(amax, 1.f / 448.f)), inv = __fdiv_rn(1.f, s2);
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = __fmul_rn(e4m3_round(clampf(__fmul_rn(x[i], inv), -448.f, 448.f)), s2);
  }
  const uint2 v = make_uint2(pack2(__float2bfloat16_rn(x[0]), __float2bfloat16_rn(x[1])),
                             pack2(__float2bfloat16_rn(x[2]), __float2bfloat16_rn(x[3])));
  if (!a.oh || h < a.h_host) {
    *reinterpret_cast<uint2*>(a.o + ((size_t)t * a.H + h) * D + d0) = v;
    return;
  }
  *reinterpret_cast<uint2*>(a.oh + ((size_t)t * a.H + h) * D + d0) = v;
  __threadfence_system();
  if (!a.oflag) return;
  __syncthreads();
  if (tid == 0 && atomicAdd(a.ocount, 1u) == (unsigned)(gridDim.x * (a.H - a.h_host)) - 1) {
    *a.ocount = 0;
    __threadfence_system();
    *a.oflag = a.dyn ? a.dyn->seq : a.seq;
  }
}

}  // namespace
}  // namespace xeno::attn_cuda
