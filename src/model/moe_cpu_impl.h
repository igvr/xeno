// Internals of the CPU MoE sub-layer shared by moe_cpu.cpp, moe_flow*.cpp and moe_tiers.cpp: kernel choice and task
// cost models per weight format, CEEPUQ record geometry and GEMM dispatch, activation gathers, the per-expert up / down
// bodies.
#pragma once
#include "model/moe_cpu.h"
#include "core/check.h"
#include "core/common.h"
#include "core/trace.h"
#include "io/split.h"
#include "kernels/cpu/ceepuq_gemv.h"
#include "kernels/cpu/ceepuq_moe.h"
#include "kernels/cpu/gemm_amx.h"
#include "kernels/cpu/ops.h"
#include "kernels/cpu/swiglu.h"
#include "platform/wait.h"
#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstring>
#include <immintrin.h>

namespace xeno {

// Prefill load balance: estimated cost of one (expert, panel) task with M tokens, in units of one token's panel GEMM.
// brgemm path: the panel is dequantised to bf16 once (≈ alpha tokens of GEMM work), then M tokens; GEMV path: the
// panel is streamed and decoded once per group of 4 tokens (≈ beta each).
constexpr double g_alpha = 8.0;
constexpr double g_beta = 8.0;

inline bool large_m(int M) { return M >= g_amx_min_m && gemm_large_m_available(); }
// F4 / F4I experts keep int8 rows at every token count where AMX-INT8 exists: prefill and decode then give the same
// bits. The GGUF i-quants: int8 rows up to gemv_iq_bf16_rows, from there bf16 rows and gemm_iq_bf16.
const bool g_moe_f4_int8 = amx_int8_available();
inline bool f4_int8(WFmt fmt) {
  return wfmt_is_iq(fmt) ? amx_int8_available() : g_moe_f4_int8 && (fmt == WFmt::F4 || fmt == WFmt::F4I);
}
// the rows of an expert of this format are read as bf16: the large-M GEMM, the i-quants' bf16 kernel
inline bool large_m(WFmt fmt, int M) { return wfmt_is_iq(fmt) ? gemv_iq_bf16_rows(fmt, M) : large_m(M) && !f4_int8(fmt); }
// ... or the AMX-INT8 GEMM of its int8 rows (task costs)
inline bool f4_gemm(WFmt fmt, int M) {
  if (wfmt_is_iq(fmt)) return f4_int8(fmt) && !gemv_iq_bf16_rows(fmt, M) && gemv_iq_amx_rows(fmt, M);
  return f4_int8(fmt) && g_f4_amx_min_m > 0 && M >= g_f4_amx_min_m;
}
// gate and up of an expert read one copy of its rows: bf16 only when both matrices take it
inline bool large_m_up(WFmt f1, WFmt f3, int M) { return large_m(f1, M) && (!wfmt_is_iq(f1) || large_m(f3, M)); }
inline unsigned kinds_up(WFmt f1, WFmt f3, int M);
// Byte-split weight of a DDR expert's bytes: a core streams them at the DDR / HBM bandwidth ratio. Evaluated on first
// use, not at static init: topology() reads state of other translation units, unconstructed before main().
inline double ddr_weight() {
  static const double w = [] {
    if (topology().ddr_nodes.empty()) return 1.0;
    return 3.0;
  }();
  return w;
}
// representation an expert's kernel reads: bf16 for the brgemm path, else its format's kind
inline unsigned kinds_for(WFmt fmt, int M) {
  return large_m(fmt, M) ? 1u << (int)ActKind::BF16 : 1u << (int)act_kind(fmt);
}
inline unsigned kinds_up(WFmt f1, WFmt f3, int M) {
  if (wfmt_is_iq(f1)) return large_m_up(f1, f3, M) ? 1u << (int)ActKind::BF16 : 1u << (int)act_kind(f1);
  return kinds_for(f1, M);
}
inline double panel_cost(WFmt fmt, int M) {
  if (f4_gemm(fmt, M)) return 2.0 + 0.75 * M;  // one lookup of the panel, then 0.75 of a bf16 row per row
  if (wfmt_is_iq(fmt) && large_m(fmt, M)) return 3.0 + 0.4 * M;
  return std::max(1e-6, large_m(fmt, M) ? g_alpha + M : g_beta * (double)((M + 3) / 4));
}

// ---- CEEPUQ experts (moe_cpu.h)
inline bool g_ceepuq_amx = amx_int8_available();
// AMX from this many tokens per call; below it the AVX-512 kernel (bit-identical). One token pays the tile set-up of
// every 16-row strip for a single column: decode at M = 1 is faster on AVX-512, prefill chunks on AMX — hence a
// threshold, not a global switch. A verify step of two or three rows stays below it too: its few AMX rows cost the
// cores' clock more than the tiles save.
inline int g_ceepuq_amx_min_m = 4;
// From this many tokens per call the large-M AMX kernel (ceepuq::gemm_amx_lm: one decode per (strip, block) for all the
// tokens, products in groups of 16; bit-identical).
inline int g_ceepuq_lm_min_m = 8;
constexpr int kCeepuqLmChunk = 128;  // tokens per call of the large-M kernel from a gathered copy (its token super-group)
inline bool ceepuq_lm(int M) { return g_ceepuq_amx && g_ceepuq_lm_min_m > 0 && M >= g_ceepuq_lm_min_m; }
// q_rows: rows of q that may be read from its first row (>= M; the large-M kernel reads whole groups of 16)
inline void ceepuq_gemm(const uint8_t* rec, const ceepuq::DecodeConsts& C, const int8_t* q, const float* s, const int32_t* bsum,
                     int lds, int M, float* Y, int64_t ldy, int rt0, int rt1, int q_rows = 0) {
  if (ceepuq_lm(M)) ceepuq::gemm_amx_lm(rec, C, q, s, bsum, lds, M, Y, ldy, rt0, rt1, false, nullptr, q_rows);
  else if (g_ceepuq_amx && M >= g_ceepuq_amx_min_m) ceepuq::gemm_amx(rec, C, q, s, bsum, lds, M, Y, ldy, rt0, rt1, false);
  else ceepuq::gemm_avx512(rec, C, q, s, bsum, lds, M, Y, ldy, rt0, rt1, false);
}
// prefill split cost of a CEEPUQ strip (16 rows, `bytes` of tiles, K columns) with M tokens, in token-GEMMs of one
// 16-row strip: the strip decodes once per 16 tokens (the AMX A tile; ≈ alpha token-GEMMs at 3 bit/w, scaled by the
// strip's bytes), then M MACs (the SPR model's decode of a K = 3 block costs ~75-100 cycles against ~1-2 per token
// of TDPBSUD).
constexpr double g_alpha_ceepuq = 64.0;
inline double ceepuq_strip_cost(int M, double bytes, int64_t K) {
  // large-M kernel: one decode, then ~0.55 of gemm_amx's per-group cost for each group of 16
  if (ceepuq_lm(M)) return (0.45 + 0.55 * (double)((M + 15) / 16)) * (g_alpha_ceepuq * bytes / (6.0 * (double)K) + 16.0);
  return (double)((M + 15) / 16) * g_alpha_ceepuq * bytes / (6.0 * (double)K) + M;  // 6·K bytes = a 3 bit/w strip
}
inline bool is_ceepuq(const PackedMat& m) { return m.fmt == WFmt::CEEPUQ; }
// record geometry of a CEEPUQ part (kernels/cpu/ceepuq.h; a node slice with its row phase)
struct CeepuqRec {
  const uint8_t* kmap;
  const uint8_t* tiles;
  int ncb, ph;
  bool paired;
};
inline CeepuqRec ceepuq_rec(const PackedMat& m) {
  ceepuq::MatHeader mh;
  memcpy(&mh, m.data, sizeof(mh));
  CeepuqRec r;
  r.ncb = mh.Kd / ceepuq::kBlk, r.ph = ceepuq::mat_phase(mh.flags), r.paired = mh.flags & ceepuq::kMatPaired;
  r.kmap = m.data + sizeof(ceepuq::MatHeader);
  r.tiles = m.data + ceepuq::mat_header_bytes(mh.N, mh.Kd, r.ph);
  return r;
}
// First byte and byte count of panels [p0, p1) of W: P16 panels, or a CEEPUQ record's strips (a paired record's ring
// pairs whole: the kernel decodes a lone strip of a pair from the pair's stream)
inline const uint8_t* panels_ptr(const PackedMat& W, int p0) {
  if (!is_ceepuq(W)) return W.panel(p0);
  const CeepuqRec r = ceepuq_rec(W);
  return r.tiles + ceepuq::strip_offset(r.kmap, r.ncb, r.ph, r.paired ? p0 & ~1 : p0);
}
inline size_t panels_bytes(const PackedMat& W, int p0, int p1) {
  if (p1 <= p0) return 0;
  if (!is_ceepuq(W)) return W.panel_bytes() * (size_t)(p1 - p0);
  const CeepuqRec r = ceepuq_rec(W);
  const int a = r.paired ? p0 & ~1 : p0, b = r.paired ? std::min(W.npanels(), (p1 + 1) & ~1) : p1;
  return ceepuq::strip_offset(r.kmap, r.ncb, r.ph, b) - ceepuq::strip_offset(r.kmap, r.ncb, r.ph, a);
}
// Split cost of the (expert, panel) sequence over act: cum[g] = cost of the panels before sequence panel g, start[j]
// = expert j's first panel. Decode: the bytes streamed (DDR-tier experts × the bandwidth ratio); prefill: the work
// (panel_cost; CEEPUQ: ceepuq_strip_cost). A CEEPUQ part's strips differ in size with their kmap row (its regions'
// rates): costed per strip.
inline void seq_costs(const MoeCpuArgs& a, int node, const std::vector<int>& act, bool prefill, std::vector<int>& start,
               std::vector<double>& cum) {
  start.clear();
  cum.assign(1, 0.0);
  for (size_t j = 0; j < act.size(); ++j) {
    const int ex = act[j];
    const PackedMat& W1 = a.w1[ex].part[node];
    const PackedMat& W3 = a.w3[ex].part[node];
    const int np = W1.npanels(), M = (int)(*a.tokens)[ex].size();
    start.push_back((int)cum.size() - 1);
    if (is_ceepuq(W1)) {
      if (np == 0) continue;
      const double dw = a.w1[ex].ddr ? ddr_weight() : 1.0;  // a DDR-tier CEEPUQ expert's bytes (ceepuq_place.h)
      const CeepuqRec r1 = ceepuq_rec(W1), r3 = ceepuq_rec(W3);
      int kr = -1;
      double by = 0;
      for (int p = 0; p < np; ++p) {
        if (((p + r1.ph) >> 3) != kr) {  // w1 and w3 slices share the row geometry (the same ring-pair split)
          kr = (p + r1.ph) >> 3;
          by = (double)(ceepuq::strip_bytes(r1.kmap, r1.ncb, kr) + ceepuq::strip_bytes(r3.kmap, r3.ncb, (p + r3.ph) >> 3));
        }
        cum.push_back(cum.back() + (prefill ? ceepuq_strip_cost(M, by, W1.K) : by * dw));
      }
      continue;
    }
    const double pc = prefill ? panel_cost(W1.fmt, M)
                              : std::max(1.0, (double)(W1.panel_bytes() + W3.panel_bytes()) *
                                                  (a.w1[ex].ddr ? ddr_weight() : 1.0));
    for (int p = 0; p < np; ++p) cum.push_back(cum.back() + pc);
  }
}
// first sequence panel whose preceding cost reaches x
inline int seq_bound(const std::vector<double>& cum, double x) {
  const int total = (int)cum.size() - 1;
  const double eps = total ? 1e-9 * cum.back() / total : 0;
  return std::min<int>(total, (int)(std::lower_bound(cum.begin(), cum.end(), x - eps) - cum.begin()));
}
// First ceepuq_h row of each active expert (expert-major over the active CEEPUQ experts; the others hold no rows
// there): off[ai] .. off[ai + 1]. Every thread derives the same offsets. Returns whether any active expert is CEEPUQ.
inline bool ceepuq_offsets(const MoeCpuArgs& a, int node, std::vector<int>& off) {
  const std::vector<int>& act = *a.active;
  if (!a.ceepuq) {  // a layer without CEEPUQ experts
    off.assign(act.size() + 1, 0);
    return false;
  }
  off.resize(act.size() + 1);
  off[0] = 0;
  bool any = false;
  for (size_t ai = 0; ai < act.size(); ++ai) {
    const bool t = is_ceepuq(a.w2[act[ai]].part[node]);
    any |= t;
    off[ai + 1] = off[ai] + (t ? (int)(*a.tokens)[act[ai]].size() : 0);
  }
  return any;
}
// 64 B-aligned scratch of n bytes
inline uint8_t* aligned_scratch(std::vector<uint8_t>& v, size_t n) {
  if (v.size() < n + 64) v.resize(n + 64);
  return (uint8_t*)(((uintptr_t)v.data() + 63) & ~uintptr_t(63));
}
inline bool ceepuq_shared(const MoeCpuArgs& a) { return a.ceepuq_hn && a.T > kMoeDecodeT; }
// first unit of node n's share of U units (block-major: unit = block · groups + group)
inline int ceepuq_unit_bound(int U, int n, int nn) { return (int)((int64_t)U * n / nn); }
// Rows [r, r + mc) of the CEEPUQ down inputs as a GEMM reads them: q rows at stride I (q_rows of them readable), scales
// and block sums [block][lds]. The node's own ceepuq_h, or (ceepuq_shared) a copy gathered from the nodes that prepared
// each (block, 16-row group) unit; rows = the CEEPUQ rows of the call (ceepuq_offsets' last), nn = the nodes.
struct CeepuqRows {
  const int8_t* q;
  const float* s;
  const int32_t* bsum;
  int lds, q_rows;
};
inline CeepuqRows ceepuq_h_rows(const MoeCpuArgs& a, int nn, int rows, int r, int mc) {
  const CeepuqAct& H = *a.ceepuq_h;
  if (!ceepuq_shared(a)) return {H.q + (size_t)r * a.I, H.s + r, H.bsum + r, H.lds, H.lds + kCeepuqActPad - r};
  thread_local std::vector<uint8_t> scratch;
  const int I = a.I, nbi = I / ceepuq::kBlk, ng = (rows + 15) / 16, U = ng * nbi, mcp = (mc + 15) & ~15;
  const size_t qb = (size_t)mcp * I, sb = ((size_t)nbi * mc * 4 + 63) & ~(size_t)63;
  uint8_t* base = aligned_scratch(scratch, qb + 2 * sb);
  int8_t* q = (int8_t*)base;
  float* sc = (float*)(base + qb);
  int32_t* bs = (int32_t*)(base + qb + sb);
  for (int cb = 0; cb < nbi; ++cb)
    for (int i = 0; i < mc;) {
      // the node holding (block cb, group of row r + i), and the rows of the range it holds from there
      const int u = cb * ng + ((r + i) >> 4);
      int n = (int)((int64_t)u * nn / U);
      while (ceepuq_unit_bound(U, n, nn) > u) --n;
      while (ceepuq_unit_bound(U, n + 1, nn) <= u) ++n;
      const int i1 = std::min<int64_t>(mc, (int64_t)(ceepuq_unit_bound(U, n + 1, nn) - cb * ng) * 16 - r);
      const CeepuqAct& S = *a.ceepuq_hn[n];
      const int8_t* src = S.q + (size_t)(r + i) * I + (size_t)cb * ceepuq::kBlk;
      int8_t* dst = q + (size_t)i * I + (size_t)cb * ceepuq::kBlk;
      memcpy(sc + (size_t)cb * mc + i, S.s + (size_t)cb * S.lds + r + i, (size_t)(i1 - i) * 4);
      memcpy(bs + (size_t)cb * mc + i, S.bsum + (size_t)cb * S.lds + r + i, (size_t)(i1 - i) * 4);
      for (; i < i1; ++i, src += I, dst += I) {
        _mm512_store_si512(dst, _mm512_load_si512(src));
        _mm512_store_si512(dst + 64, _mm512_load_si512(src + 64));
      }
    }
  return {q, sc, bs, mc, mcp};
}

// CEEPUQ gate / up of one expert over strips [pb, pe) of this node's slices: the expert's tokens' x' rows gathered once
// per call (q rows, block-major scales at lds = the chunk's rows), raw g' / u' rows → g_h / g_u (P_e order; prep_h
// does the block transforms after the all-gather). Tokens in chunks of the kernels' metadata limit (prefill).
// tokens: the expert's token codes (null: a.tokens')
inline void up_expert_ceepuq(const MoeCpuArgs& a, int node, int ex, int pb, int pe, std::vector<uint8_t>& scratch,
                   std::vector<float>& gbuf, std::vector<float>& ubuf, const std::vector<int>* tokens = nullptr) {
  const PackedMat& W1 = a.w1[ex].part[node];
  const PackedMat& W3 = a.w3[ex].part[node];
  XENO_CHECK(is_ceepuq(W3) && W1.N == W3.N, "CEEPUQ expert {}: w1 / w3 node slices differ", ex);
  XENO_CHECK(a.ceepuq && a.ceepuq_x && a.g_u, "CEEPUQ experts active without MoeCpuArgs::ceepuq / ceepuq_x / g_u");
  const std::vector<int>& toks = tokens ? *tokens : (*a.tokens)[ex];
  const int M = (int)toks.size(), D = a.dim, ncb = D / ceepuq::kBlk, mmax = ceepuq::kGemmMetaMax / ncb;
  const CeepuqAct& X = *a.ceepuq_x;
  const int rows = (pe - pb) * 16;
  const int64_t col0 = a.w1[ex].row0[node] + (int64_t)pb * 16;  // g_h / g_u column of strip pb
  // the large-M kernel: chunks of its token super-group, the q rows padded to whole groups of 16 (read, not used)
  const int mstep = ceepuq_lm(M) ? std::min(mmax, kCeepuqLmChunk) : mmax;
  for (int m0 = 0; m0 < M; m0 += mstep) {
    const int mc = std::min(mstep, M - m0), mcp = (mc + 15) & ~15;
    // tokens t0 .. t0 + mc - 1 (one token always): a view of x' (its q rows readable 16 past the last:
    // ceepuq_act_bind); one token: its scales and block sums from the row-major copy, a row on a few lines (entry
    // stride: a CeepuqSB)
    const int t0 = toks[m0] / (a.A + 1);
    bool run = true;
    for (int i = 1; i < mc && run; ++i) run = toks[m0 + i] / (a.A + 1) == t0 + i;
    const int8_t* q;
    const float* sc;
    const int32_t* bs;
    int lds, q_rows;
    if (run) {
      q = X.q + (size_t)t0 * D, q_rows = X.lds + kCeepuqActPad - t0;
      if (mc == 1) {
        const CeepuqSB* sbt = X.sb + (size_t)t0 * ncb;
        sc = &sbt->s, bs = &sbt->bsum, lds = (int)(sizeof(CeepuqSB) / sizeof(float));
      } else {
        sc = X.s + t0, bs = X.bsum + t0, lds = X.lds;
      }
    } else {
      const size_t qb = ((size_t)mcp * D + 63) & ~(size_t)63, sb = ((size_t)ncb * mc * 4 + 63) & ~(size_t)63;
      uint8_t* base = aligned_scratch(scratch, qb + 2 * sb);
      int8_t* gq = (int8_t*)base;
      float* gs = (float*)(base + qb);
      int32_t* gb = (int32_t*)(base + qb + sb);
      for (int i = 0; i < mc; ++i) {
        const int t = toks[m0 + i] / (a.A + 1);
        memcpy(gq + (size_t)i * D, X.q + (size_t)t * D, D);
        const CeepuqSB* sbt = X.sb + (size_t)t * ncb;
        for (int cb = 0; cb < ncb; ++cb) {
          gs[cb * mc + i] = sbt[cb].s;
          gb[cb * mc + i] = sbt[cb].bsum;
        }
      }
      q = gq, sc = gs, bs = gb, lds = mc, q_rows = mcp;
    }
    // the kernels write Y[m·ldy + 16·strip] relative to strip 0 → offset by −16·pb
    if (mc == 1) {  // one row: straight into g_h / g_u (a strip is written whole and once, like the copy below)
      const size_t o = (size_t)toks[m0] * a.I + a.w1[ex].row0[node];
      ceepuq_gemm(W1.data, *a.ceepuq->C, q, sc, bs, lds, 1, a.g_h + o, rows, pb, pe, q_rows);
      ceepuq_gemm(W3.data, *a.ceepuq->C, q, sc, bs, lds, 1, a.g_u + o, rows, pb, pe, q_rows);
      continue;
    }
    gbuf.resize((size_t)mc * rows);
    ubuf.resize((size_t)mc * rows);
    ceepuq_gemm(W1.data, *a.ceepuq->C, q, sc, bs, lds, mc, gbuf.data() - (int64_t)pb * 16, rows, pb, pe, q_rows);
    ceepuq_gemm(W3.data, *a.ceepuq->C, q, sc, bs, lds, mc, ubuf.data() - (int64_t)pb * 16, rows, pb, pe, q_rows);
    for (int i = 0; i < mc; ++i) {
      const size_t o = (size_t)toks[m0 + i] * a.I + col0;
      memcpy(a.g_h + o, gbuf.data() + (size_t)i * rows, (size_t)rows * 4);
      memcpy(a.g_u + o, ubuf.data() + (size_t)i * rows, (size_t)rows * 4);
    }
  }
}
// CEEPUQ down of one expert (h' rows hrow .. hrow + M of ceepuq_h) over w2 strips [b, e) → ybuf [M][rows]. nn, hrows:
// the nodes and the call's CEEPUQ rows (ceepuq_h_rows); y1 (a one-row expert): where its sums go instead of ybuf.
inline void down_expert_ceepuq(const MoeCpuArgs& a, int node, int nn, int hrows, int ex, int hrow, int b, int e,
                     std::vector<float>& ybuf, float* y1 = nullptr) {
  const PackedMat& W2 = a.w2[ex].part[node];
  const int M = (int)(*a.tokens)[ex].size(), mmax = ceepuq::kGemmMetaMax / (a.I / ceepuq::kBlk);
  const int rows = (e - b) * 16;
  if (!y1) ybuf.resize((size_t)M * rows);
  float* Y = (y1 ? y1 : ybuf.data()) - (int64_t)b * 16;
  for (int m0 = 0; m0 < M; m0 += mmax) {
    const int mc = std::min(mmax, M - m0);
    const CeepuqRows h = ceepuq_h_rows(a, nn, hrows, hrow + m0, mc);
    ceepuq_gemm(W2.data, *a.ceepuq->C, h.q, h.s, h.bsum, h.lds, mc, Y + (size_t)m0 * rows, rows, b, e, h.q_rows);
  }
}
// h' of the active CEEPUQ experts' (expert, token) rows (off: ceepuq_offsets) → ceepuq_h; units of (16 rows, 128-block)
// over the node threads, each owning whole lines of the block-major scales (moe_cpu.h)
inline void ceepuq_prep_h(WorkerCtx& w, const MoeCpuArgs& a, const std::vector<int>& off) {
  XENO_CHECK(a.ceepuq && a.ceepuq_h && a.g_u, "CEEPUQ experts active without MoeCpuArgs::ceepuq / ceepuq_h / g_u");
  const std::vector<int>& act = *a.active;
  const CeepuqAct& H = *a.ceepuq_h;
  const int A = a.A, nbi = a.I / ceepuq::kBlk, rows = off.back(), ng = (rows + 15) / 16;
  XENO_CHECK(rows <= H.lds && H.K == a.I, "CEEPUQ down inputs: {} rows, room for {}", rows, H.lds);
  // every unit on this node's threads, or (ceepuq_shared) the node's share of the block-major order on them
  const bool sh = ceepuq_shared(a);
  int ub, ue;
  if (sh) {
    const int n0 = ceepuq_unit_bound(ng * nbi, w.node, w.nnodes), n1 = ceepuq_unit_bound(ng * nbi, w.node + 1, w.nnodes);
    WorkerCtx::split_range(n1 - n0, w.ltid, w.lthreads, ub, ue);
    ub += n0, ue += n0;
  } else {
    WorkerCtx::split_range(ng * nbi, w.ltid, w.lthreads, ub, ue);
  }
  for (int u = ub; u < ue; ++u) {
    const int gi = sh ? u % ng : u / nbi, cb = sh ? u / ng : u % nbi;
    const int r0 = gi * 16, r1 = std::min(rows, r0 + 16);
    size_t ai = std::upper_bound(off.begin(), off.end(), r0) - off.begin() - 1;
    for (int r = r0; r < r1; ++r) {
      while (off[ai + 1] <= r) ++ai;
      const int code = (*a.tokens)[act[ai]][r - off[ai]], t = code / (A + 1), slot = code % (A + 1);
      const float wt = slot < A ? a.topw[t * A + slot] : (a.sgate ? a.sgate[t] : 1.f);
      const size_t go = (size_t)code * a.I + (size_t)cb * ceepuq::kBlk;
      ceepuq::swiglu_rotate_quantize_block(a.g_h + go, a.g_u + go, a.ceepuq->si + (size_t)cb * ceepuq::kBlk, a.swiglu_limit, wt,
                                        H.q + (size_t)r * a.I + (size_t)cb * ceepuq::kBlk, H.s + (size_t)cb * H.lds + r,
                                        H.bsum + (size_t)cb * H.lds + r);
      if (sh) cache_demote(H.q + (size_t)r * a.I + (size_t)cb * ceepuq::kBlk, ceepuq::kBlk);
    }
    if (sh) cache_demote(H.s + (size_t)cb * H.lds + r0, 64), cache_demote(H.bsum + (size_t)cb * H.lds + r0, 64);  // (other nodes gather)
  }
}


// Gathered activations of one expert in a per-thread scratch Act (rows of src picked by `row`; large: the rows may take
// the large-M GEMM, prefill experts only). Rows that are one consecutive run of src (every expert of a plain decode
// step, the shared expert's x rows, every single-token expert of a verify step) are a view of src, not a copy: a copy
// is ~16 KB per expert and thread ahead of its weight stream at dim 5120. The scratch holds only the kinds that are
// copied. tabs: the copy carries F4I scale tables (gemv_wants_f4t of the consumer: 2 B per value that only the
// AVX-512 F4I kernel reads).
template <class RowFn>
Act gather(const Act& src, int M, int64_t K, unsigned kinds, bool large, bool tabs, std::vector<uint8_t>& scratch, RowFn&& row) {
  if (M > 0 && src.K == K) {
    const int r0 = row(0);
    bool run = true;
    for (int i = 1; i < M && run; ++i) run = row(i) == r0 + i;
    if (run) {
      Act ga = act_rows(src, r0, M);
      ga.kinds = (uint8_t)kinds;
      ga.large = large;
      return ga;
    }
  }
  const size_t need = act_scratch_bytes(M, K, kinds, tabs ? -1 : 0);
  if (scratch.size() < need + 64) scratch.resize(need + 64);
  Act ga;
  act_bind(ga, (void*)(((uintptr_t)scratch.data() + 63) & ~uintptr_t(63)), M, K, kinds, tabs ? -1 : 0);
  for (int i = 0; i < M; ++i) act_copy_row(ga, i, src, row(i), kinds);
  ga.kinds = (uint8_t)kinds;
  ga.large = large;
  return ga;
}

// gate / up of an i-quant expert on its bf16 rows (gemm_iq_bf16_pair): the kernel reads the tokens' rows of the x Act
// through a table, no gathered copy
inline bool up_iq_direct(const MoeCpuArgs& a, WFmt f1, WFmt f3, bool lm) {
  const Act& src = *a.act_x;
  return lm && wfmt_is_iq(f1) && wfmt_is_iq(f3) && src.h && src.K == a.dim;
}
inline void up_iq_rows(const MoeCpuArgs& a, const PackedMat& W1, const PackedMat& W3, const std::vector<int>& toks, float* g, float* u,
                int64_t ldy, int pb, int pe) {
  const Act& src = *a.act_x;
  const int M = (int)toks.size();
  thread_local std::vector<const uint16_t*> tab;
  tab.resize(M);
  for (int i = 0; i < M; ++i) tab[i] = src.h + (int64_t)(toks[i] / (a.A + 1)) * src.Kp;
  gemm_iq_bf16_pair_rows(W1, W3, tab.data(), src.Kp, M, g, u, ldy, pb, pe);
}

// fused gate + up (gemm_large_m_gateup): h rows straight from the C block of a panel group
struct GateUpCtx {
  const MoeCpuArgs* a;
  const std::vector<int>* toks;
  int64_t col0;  // h column of the node slice's first row
};
inline void gateup_epi(void* ctx, int m0, int mb, int64_t row0, int nvalid, const float* C, int ldc, int ncols) {
  const GateUpCtx& g = *(const GateUpCtx*)ctx;
  const MoeCpuArgs& a = *g.a;
  const int A = a.A;
  const float L = a.swiglu_limit;
  for (int i = m0; i < m0 + mb; ++i) {
    const int code = (*g.toks)[i], t = code / (A + 1), slot = code % (A + 1);
    const float wt = slot < A ? a.topw[t * A + slot] : (a.sgate ? a.sgate[t] : 1.f);
    float* hrow = a.g_h + ((size_t)t * (A + 1) + slot) * a.I + g.col0 + row0;
    const float* c = C + (size_t)(i - m0) * ldc;
    swiglu_row(c, c + ncols, nvalid, L, wt, hrow);  // kernels/cpu/swiglu.h: libm's bits, 8 values at a time
  }
}

// gate / up rows of tokens toks[0..M) → h (this node's columns r0 .. r0 + rlim)
inline void write_h(const MoeCpuArgs& a, const std::vector<int>& toks, int M, const float* gb, const float* ub, int rows,
             int64_t r0, int64_t rlim) {
  const int A = a.A;
  const float L = a.swiglu_limit;
  for (int i = 0; i < M; ++i) {
    const int t = toks[i] / (A + 1), slot = toks[i] % (A + 1);
    const float wt = slot < A ? a.topw[t * A + slot] : (a.sgate ? a.sgate[t] : 1.f);
    float* hrow = a.g_h + ((size_t)t * (A + 1) + slot) * a.I;
    swiglu_row(gb + (size_t)i * rows, ub + (size_t)i * rows, (int)std::min<int64_t>(rows, rlim), L, wt, hrow + r0);
  }
}

// a.ceepuq_y: token t's entry for the model's row r (n0 = the node's first w2 row); rows of ceepuq_ld floats hold the
// node's rows only
inline float* ceepuq_yp(const MoeCpuArgs& a, int64_t n0, int t, int64_t r) {
  return a.ceepuq_y + (size_t)t * a.ceepuq_ld + (r - n0);
}
// a CEEPUQ expert among the GPU's (MoeCpuArgs::gx): their rotated rows go to ceepuq_y
inline bool gx_ceepuq(const MoeCpuArgs& a, int node) {
  for (int j = 0, n = a.gxn(); j < n; ++j)
    if (is_ceepuq(a.w2[(*a.gx)[j]].part[node])) return true;
  return false;
}

void copy_stream(uint8_t* d, const uint8_t* s, size_t n);

}  // namespace xeno
