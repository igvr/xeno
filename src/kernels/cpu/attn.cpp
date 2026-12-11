// MQA attention over DSV4.1 KV entries (attn.h): the fp32 AVX-512 back-end and the AMX-BF16 brgemm back-end.
#include "kernels/cpu/attn.h"

#include <immintrin.h>

#include <algorithm>
#include <cmath>

#include "core/check.h"
#include "core/common.h"
#include "core/trace.h"
#include "kernels/cpu/brgemm.h"
#include "kernels/cpu/gemm_amx.h"
#include "kernels/cpu/ops.h"

namespace xeno {

namespace {
constexpr int kBlk = 64;  // entries per block (decoded block: 64 × 2 KB, stays in L2)

inline __mmask16 tail_mask(int n) { return n >= 16 ? (__mmask16)0xFFFF : (__mmask16)((1u << n) - 1); }

// s[(h0+i)*kBlk + j] = scale · q[h0+i] · kv[j] for i < hb (≤ 8 heads share every loaded K chunk)
inline void scores8(const float* q, int D, int h0, int hb, const float* kv, int nb, float scale, float* s) {
  for (int j = 0; j < nb; ++j) {
    const float* k = kv + (size_t)j * D;
    __m512 acc[8];
    for (int i = 0; i < 8; ++i) acc[i] = _mm512_setzero_ps();
    for (int d = 0; d < D; d += 16) {
      const __m512 kk = _mm512_loadu_ps(k + d);
      for (int i = 0; i < hb; ++i) acc[i] = _mm512_fmadd_ps(_mm512_loadu_ps(q + (size_t)(h0 + i) * D + d), kk, acc[i]);
    }
    for (int i = 0; i < hb; ++i) s[(size_t)(h0 + i) * kBlk + j] = _mm512_reduce_add_ps(acc[i]) * scale;
  }
}

// acc[h0+i] = acc[h0+i] · f[h0+i] + Σ_j p[h0+i][j] · kv[j]   (16-dim chunks; 8 heads' accumulators in registers)
inline void accum8(int D, int h0, int hb, const float* kv, int nb, const float* p, const float* f, float* part, int ld) {
  for (int d = 0; d < D; d += 16) {
    __m512 acc[8];
    for (int i = 0; i < hb; ++i)
      acc[i] = _mm512_mul_ps(_mm512_loadu_ps(part + (size_t)(h0 + i) * ld + d), _mm512_set1_ps(f[h0 + i]));
    for (int j = 0; j < nb; ++j) {
      const __m512 v = _mm512_loadu_ps(kv + (size_t)j * D + d);
      for (int i = 0; i < hb; ++i) acc[i] = _mm512_fmadd_ps(_mm512_set1_ps(p[(size_t)(h0 + i) * kBlk + j]), v, acc[i]);
    }
    for (int i = 0; i < hb; ++i) _mm512_storeu_ps(part + (size_t)(h0 + i) * ld + d, acc[i]);
  }
}

// online-softmax update of one head over a block of scores s[0..nb) (already scaled): returns the rescale factor of
// the running sums and leaves exp(s - m_new) in s; m, l updated.
inline float softmax_block(float* s, int nb, float& m, float& l) {
  __m512 vmx = _mm512_set1_ps(m);
  for (int j = 0; j < nb; j += 16) vmx = _mm512_mask_max_ps(vmx, tail_mask(nb - j), vmx, _mm512_maskz_loadu_ps(tail_mask(nb - j), s + j));
  const float mx = _mm512_reduce_max_ps(vmx);
  const float fac = m == -INFINITY ? 0.f : std::exp(m - mx);
  __m512 vs = _mm512_setzero_ps();
  for (int j = 0; j < nb; j += 16) {
    const __mmask16 k = tail_mask(nb - j);
    const __m512 e = _mm512_maskz_mov_ps(k, exp512(_mm512_sub_ps(_mm512_maskz_loadu_ps(k, s + j), _mm512_set1_ps(mx))));
    _mm512_mask_storeu_ps(s + j, k, e);
    vs = _mm512_add_ps(vs, e);
  }
  l = l * fac + _mm512_reduce_add_ps(vs);
  m = mx;
  return fac;
}

void init_part(int H, int D, float* part, int ld) {
  for (int h = 0; h < H; ++h) {
    float* r = part + (size_t)h * ld;
    std::fill(r, r + D, 0.f);
    attn_rec_m(r, D) = -INFINITY;
    attn_rec_l(r, D) = 0.f;
  }
}

// entry j's row (K = V) as fp32 / bf16: window entries kv41w, compressed entries (tagged) kv41c — both exact in bf16
inline void decode_f32(const uint8_t* const* ents, int j, int D, float* k) {
  if (kv41_is_comp(ents[j])) kv41c_unpack(kv41_untag(ents[j]), D, k);
  else kv41w_unpack(ents[j], D, k);
}
inline void decode_bf16(const uint8_t* const* ents, int j, int D, uint16_t* k) {
  if (kv41_is_comp(ents[j])) kv41c_unpack_bf16(kv41_untag(ents[j]), D, k);
  else kv41w_unpack_bf16(ents[j], D, k);
}

// The fp32 back-end: blocks of kBlk entries, each decoded once for all heads, online softmax.
void mqa_partial_f32(const float* q, int H, const uint8_t* const* ents, int n, int D, float scale, float* part, int ld,
                     AttnScratch& scr) {
  scr.kv.resize((size_t)kBlk * D);
  scr.s.resize((size_t)H * kBlk);
  scr.f.resize(H);
  float *kb = scr.kv.data(), *s = scr.s.data(), *fac = scr.f.data();
  const float* vb = kb;  // K = V
  init_part(H, D, part, ld);
  for (int j0 = 0; j0 < n; j0 += kBlk) {
    const int nb = std::min(kBlk, n - j0);
    for (int j = 0; j < nb; ++j) decode_f32(ents, j0 + j, D, kb + (size_t)j * D);
    for (int h0 = 0; h0 < H; h0 += 8) scores8(q, D, h0, std::min(8, H - h0), kb, nb, scale, s);
    for (int h = 0; h < H; ++h) {
      float* r = part + (size_t)h * ld;
      fac[h] = softmax_block(s + (size_t)h * kBlk, nb, attn_rec_m(r, D), attn_rec_l(r, D));
    }
    for (int h0 = 0; h0 < H; h0 += 8) accum8(D, h0, std::min(8, H - h0), vb, nb, s, fac, part, ld);
  }
}

// KV blocks per P·V accumulate on the bf16 path. Each accumulate is ONE brgemm with K = G·64 (the G packed V blocks are
// consecutive pair rows, i.e. one pack32 matrix; P is [H][G·64]): C stays in tile registers over the whole K loop, so
// the fp32 accumulator acc[H][D] is read + written once per G·64 entries instead of once per 64.
// The L2 traffic does not fall as C/G: with K = G·64 the A + B operands (G·80 KB) do not fit L1, so the brgemm plan
// (brgemm_plan.h) runs the ld loop innermost and re-reads B per 32-head block (or the bd order with a dense B copy
// where its L1 model says so).
// L2 working set of one call (D = 512, H = 128, K = V, G = 4): decoded rows 256 KB + packed V 256 KB + Qᵀ 128 KB +
// acc 264 KB + scores [H][256] 128 KB + P 64 KB + Sᵀ 32 KB ≈ 1.1 MB of the 2 MB L2 (split mode H = 8: ≈ 0.55 MB).
// G = 8 at H = 128 would not fit beside the streaming entries.
constexpr int kKvGroupDefault = 4;
constexpr int kKvGroupMax = 16;
int kv_group(const AttnScratch& scr) { return std::clamp(scr.kv_group > 0 ? scr.kv_group : kKvGroupDefault, 1, kKvGroupMax); }

// Same contract as mqa_partial_f32 on the AMX-BF16 brgemm (brgemm.h): per group of G blocks of 64 entries
//   Sᵀ[64][Hp] = Kb[64][D] · Qᵀ          per block (A = decoded bf16 entry rows, B = Qᵀ packed once per call, heads
//                                         padded to 16)
//   m' = max(m, max over the group), acc = acc · exp(m − m'), P = exp(S − m') rounded to bf16
//   acc[H][D] += P[H][gn·64] · Vb[gn·64][D]   one brgemm per group (A = the group's probabilities, B = its entries
//                                             packed in row pairs; gn = G except in the tail group)
// Q and P are rounded to bf16 (fp32 accumulation); the entries are exact in bf16. G = 1 is the per-block online
// softmax bit for bit; G > 1 differs only by the rescale granularity (one shared max per group).
// part: 64-byte aligned, ld % 16 == 0 (attn_rec_ld) — acc rows are AMX C tile rows and must not split cache lines.
bool mqa_partial_bf16(const float* q, int H, const uint8_t* const* ents, int n, int D, float scale, float* part, int ld,
                      AttnScratch& scr) {
  XENO_CHECK((uintptr_t)part % 64 == 0 && (size_t)ld * 4 % 64 == 0 && ld >= D + 2 && D % 32 == 0,
             "attention partial records: part {}, ld {}, D {} (acc rows must start on cache lines: attn_rec_ld)",
             (const void*)part, ld, D);
  const int Hp = (H + 15) / 16 * 16;
  const int G = kv_group(scr), GK = G * kBlk;
  const int nblk = (n + kBlk - 1) / kBlk;
  const BrgemmKernel* ks = brgemm_bf16(kBlk, Hp, D, D, Hp, false);
  // P·V kernels: full groups and the tail group (cached by shape; created up front so the call can still fall back)
  const BrgemmKernel* ko_full = nblk >= G ? brgemm_bf16(H, D, GK, GK, ld, true) : nullptr;
  const BrgemmKernel* ko_tail = nblk % G ? brgemm_bf16(H, D, (nblk % G) * kBlk, GK, ld, true) : nullptr;
  if (!ks || (nblk >= G && !ko_full) || (nblk % G && !ko_tail)) return false;
  scr.qb.resize((size_t)D * Hp);
  scr.kb.resize((size_t)GK * D);
  scr.vb.resize((size_t)GK * D);
  scr.pb.resize((size_t)H * GK);
  scr.st.resize((size_t)kBlk * Hp);
  scr.s.resize((size_t)H * GK);
  uint16_t *qb = scr.qb.data(), *kb = scr.kb.data(), *vb = scr.vb.data(), *pb = scr.pb.data();
  const uint16_t* vrows = kb;  // K = V: the value rows before the pair interleave
  float *st = scr.st.data(), *s = scr.s.data();
  for (int pr = 0; pr < D / 2; ++pr)
    for (int h = 0; h < Hp; ++h) {
      qb[((size_t)pr * Hp + h) * 2] = h < H ? f32_to_bf16(q[(size_t)h * D + 2 * pr]) : 0;
      qb[((size_t)pr * Hp + h) * 2 + 1] = h < H ? f32_to_bf16(q[(size_t)h * D + 2 * pr + 1]) : 0;
    }
  init_part(H, D, part, ld);
  // row-pair interleave (pack32 for K = entries): out[(i·D + d)·2 + {0,1}] = (row 2i, row 2i+1)[d]
  const __m512i ilo = _mm512_set_epi16(47, 15, 46, 14, 45, 13, 44, 12, 43, 11, 42, 10, 41, 9, 40, 8, 39, 7, 38, 6, 37, 5, 36, 4,
                                       35, 3, 34, 2, 33, 1, 32, 0);
  const __m512i ihi = _mm512_set_epi16(63, 31, 62, 30, 61, 29, 60, 28, 59, 27, 58, 26, 57, 25, 56, 24, 55, 23, 54, 22, 53, 21,
                                       52, 20, 51, 19, 50, 18, 49, 17, 48, 16);
  for (int b0 = 0; b0 < nblk; b0 += G) {
    const int gn = std::min(G, nblk - b0);           // blocks in this group
    const int j0 = b0 * kBlk, ne = std::min(gn * kBlk, n - j0);  // entries in this group (only the last block is short)
    for (int j = 0; j < ne; ++j) decode_bf16(ents, j0 + j, D, kb + (size_t)j * D);
    if (ne < gn * kBlk) std::fill(kb + (size_t)ne * D, kb + (size_t)gn * kBlk * D, (uint16_t)0);
    // pair rows of the whole group in order: the gn blocks form one pack32 matrix of gn·64 rows (B of the P·V call)
    for (int i = 0; i < gn * kBlk / 2; ++i) {
      const uint16_t* r0 = vrows + (size_t)(2 * i) * D;
      const uint16_t* r1 = r0 + D;
      uint16_t* o = vb + (size_t)i * D * 2;
      for (int d = 0; d < D; d += 32) {
        const __m512i a = _mm512_loadu_si512(r0 + d), b = _mm512_loadu_si512(r1 + d);
        _mm512_storeu_si512(o + 2 * d, _mm512_permutex2var_epi16(a, ilo, b));
        _mm512_storeu_si512(o + 2 * d + 32, _mm512_permutex2var_epi16(a, ihi, b));
      }
    }
    // scores of every block of the group → s[head][group entry] (scaled)
    for (int g = 0; g < gn; ++g) {
      brgemm_exec(ks, kb + (size_t)g * kBlk * D, qb, st);
      const int nb = std::min(kBlk, ne - g * kBlk);
      for (int j = 0; j < nb; ++j)
        for (int h = 0; h < H; ++h) s[(size_t)h * GK + g * kBlk + j] = st[(size_t)j * Hp + h] * scale;
    }
    // online softmax per head over the whole group (one rescale of acc), probabilities → bf16 P[h][group entry]
    for (int h = 0; h < H; ++h) {
      float* sh = s + (size_t)h * GK;
      float* r = part + (size_t)h * ld;
      const float fac = softmax_block(sh, ne, attn_rec_m(r, D), attn_rec_l(r, D));
      uint16_t* ph = pb + (size_t)h * GK;
      for (int j = 0; j < gn * kBlk; j += 32) {  // entries ≥ ne (short last block) → 0
        const __m512 lo = _mm512_maskz_loadu_ps(tail_mask(std::max(0, ne - j)), sh + j);
        const __m512 hi = _mm512_maskz_loadu_ps(tail_mask(std::max(0, ne - j - 16)), sh + j + 16);
        _mm512_storeu_si512(ph + j, (__m512i)_mm512_cvtne2ps_pbh(hi, lo));
      }
      const __m512 f = _mm512_set1_ps(fac);
      for (int d = 0; d < D; d += 16) _mm512_store_ps(r + d, _mm512_mul_ps(_mm512_load_ps(r + d), f));
    }
    brgemm_exec(gn == G ? ko_full : ko_tail, pb, vb, part);
  }
  return true;
}

// CPU attention runs on the AMX-BF16 brgemm where AMX exists
bool bf16_enabled() {
  static const bool v = [] {  // thread-safe static init (workers probe concurrently)
    return amx_available() && brgemm_available();
  }();
  return v;
}
// decode slices of a few entries per thread stay on fp32 (brgemm setup + Qᵀ packing per call)
constexpr int kBf16MinEntries = kBlk;
}  // namespace

void mqa_partial(const float* q, int H, const uint8_t* const* ents, int n, int D, float scale, float* part, int ld,
                 AttnScratch& scr, bool fp32) {
  ZoneScoped;
  ZoneValue(n);
  if (!fp32 && bf16_enabled() && n >= kBf16MinEntries && mqa_partial_bf16(q, H, ents, n, D, scale, part, ld, scr))
    return;
  mqa_partial_f32(q, H, ents, n, D, scale, part, ld, scr);
}

void mqa_attend(const float* q, int H, const uint8_t* const* ents, int n, int D, const float* sink, float scale, float* out,
                AttnScratch& scr, bool fp32) {
  thread_local std::vector<float> buf;
  const int ld = attn_rec_ld(D);
  buf.resize((size_t)H * ld + 16);
  float* part = (float*)(((uintptr_t)buf.data() + 63) & ~(uintptr_t)63);  // records on cache lines (attn.h)
  mqa_partial(q, H, ents, n, D, scale, part, ld, scr, fp32);
  for (int h = 0; h < H; ++h) {  // the sink joins the denominator
    const float* r = part + (size_t)h * ld;
    const float m = attn_rec_m(r, D), l = attn_rec_l(r, D);
    const float mx = std::max(m, sink[h]);
    const double em = m == -INFINITY ? 0.0 : std::exp((double)m - mx);
    const double den = (double)l * em + std::exp((double)sink[h] - mx);
    const __m512 g = _mm512_set1_ps((float)(em / den));
    const float* a = r;
    float* o = out + (size_t)h * D;
    for (int d = 0; d < D; d += 16) _mm512_storeu_ps(o + d, _mm512_mul_ps(_mm512_loadu_ps(a + d), g));
  }
}

}  // namespace xeno
