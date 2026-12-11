// Internals of the decode dataflow (moe_flow.h) shared by moe_flow.cpp (step set-up, routing, read-ahead) and
// moe_flow_units.cpp (the up / copy / down units the node's threads claim): the per-expert decode bodies and helpers.
#pragma once
#include "model/moe_cpu_impl.h"
#ifdef TRACY_ENABLE
#include <tracy/TracyC.h>
#endif

namespace xeno {

// threads per node that take the tiers' copy units first (a node's share of a DIMM is ~14 GB/s: a few sequential
// copies saturate it)
constexpr int kStageThreads = 4;
constexpr size_t kFlowCopyChunk = size_t(64) << 10;  // bytes of one copy unit of a tier move

// ---- per-expert bodies of the dataflow's units (decode / verify steps)
// gate / up GEMVs of one expert over panels [pb, pe) of this node's slice → h (bit-identical to the phased loop's
// path); tokens: the expert's token codes (null: a.tokens')
inline void up_expert_decode(const MoeCpuArgs& a, int node, int ex, int pb, int pe, std::vector<uint8_t>& scratch,
                             std::vector<float>& gbuf, std::vector<float>& ubuf, const std::vector<int>* tokens = nullptr) {
  const PackedMat& W1 = a.w1[ex].part[node];
  if (is_ceepuq(W1)) return up_expert_ceepuq(a, node, ex, pb, pe, scratch, gbuf, ubuf, tokens);
  const PackedMat& W3 = a.w3[ex].part[node];
  const std::vector<int>& toks = tokens ? *tokens : (*a.tokens)[ex];
  const int M = (int)toks.size();
  Act ga = gather(*a.act_x, M, a.dim, 1u << (int)act_kind(W1.fmt), false, gemv_wants_f4t(W1.fmt, M), scratch,
                  [&](int i) { return toks[i] / (a.A + 1); });
  const int rows = (pe - pb) * 16;
  gbuf.resize((size_t)M * rows);
  ubuf.resize((size_t)M * rows);
  gemv_pair(W1, W3, ga, gbuf.data() - (int64_t)pb * 16, ubuf.data() - (int64_t)pb * 16, rows, pb, pe);
  write_h(a, toks, M, gbuf.data(), ubuf.data(), rows, a.w1[ex].row0[node] + (int64_t)pb * 16, W1.N - (int64_t)pb * 16);
}
// Raw gate / up rows of x rows t[0 .. M) (ascending) of one expert over panels [pb, pe) of this node's slice → G / U,
// row i at + i·ld, column 0 = panel pb's first: CEEPUQ g' / u' (what up_expert_ceepuq writes to g_h / g_u), pack
// experts gate / up before SwiGLU (what write_h reads): the kernel calls of up_expert_decode, row for row.
inline void up_expert_raw(const MoeCpuArgs& a, int node, int ex, int pb, int pe, const int* t, int M, float* G, float* U,
                          int64_t ld, std::vector<uint8_t>& scratch) {
  const PackedMat& W1 = a.w1[ex].part[node];
  const PackedMat& W3 = a.w3[ex].part[node];
  if (!is_ceepuq(W1)) {
    Act ga = gather(*a.act_x, M, a.dim, 1u << (int)act_kind(W1.fmt), false, gemv_wants_f4t(W1.fmt, M), scratch,
                    [&](int i) { return t[i]; });
    gemv_pair(W1, W3, ga, G - (int64_t)pb * 16, U - (int64_t)pb * 16, ld, pb, pe);
    return;
  }
  XENO_CHECK(is_ceepuq(W3) && W1.N == W3.N, "CEEPUQ expert {}: w1 / w3 node slices differ", ex);
  const int D = a.dim, ncb = D / ceepuq::kBlk;
  XENO_CHECK(M * ncb <= ceepuq::kGemmMetaMax, "CEEPUQ up ahead: {} rows", M);
  const CeepuqAct& X = *a.ceepuq_x;
  bool run = true;
  for (int i = 1; i < M && run; ++i) run = t[i] == t[0] + i;
  const int8_t* q;
  const float* sc;
  const int32_t* bs;
  int lds, q_rows;
  if (run) {  // (up_expert_ceepuq's view of x')
    q = X.q + (size_t)t[0] * D, q_rows = X.lds + kCeepuqActPad - t[0];
    if (M == 1) {
      const CeepuqSB* sbt = X.sb + (size_t)t[0] * ncb;
      sc = &sbt->s, bs = &sbt->bsum, lds = (int)(sizeof(CeepuqSB) / sizeof(float));
    } else {
      sc = X.s + t[0], bs = X.bsum + t[0], lds = X.lds;
    }
  } else {
    const int mcp = (M + 15) & ~15;
    const size_t qb = ((size_t)mcp * D + 63) & ~(size_t)63, sb = ((size_t)ncb * M * 4 + 63) & ~(size_t)63;
    uint8_t* base = aligned_scratch(scratch, qb + 2 * sb);
    int8_t* gq = (int8_t*)base;
    float* gs = (float*)(base + qb);
    int32_t* gb = (int32_t*)(base + qb + sb);
    for (int i = 0; i < M; ++i) {
      memcpy(gq + (size_t)i * D, X.q + (size_t)t[i] * D, D);
      const CeepuqSB* sbt = X.sb + (size_t)t[i] * ncb;
      for (int cb = 0; cb < ncb; ++cb) gs[cb * M + i] = sbt[cb].s, gb[cb * M + i] = sbt[cb].bsum;
    }
    q = gq, sc = gs, bs = gb, lds = M, q_rows = mcp;
  }
  ceepuq_gemm(W1.data, *a.ceepuq->C, q, sc, bs, lds, M, G - (int64_t)pb * 16, ld, pb, pe, q_rows);
  ceepuq_gemm(W3.data, *a.ceepuq->C, q, sc, bs, lds, M, U - (int64_t)pb * 16, ld, pb, pe, q_rows);
}
// down GEMV of one expert over w2 panels [b, e) → ybuf [M][rows] (rows relative to panel b)
// h0: the expert's first row of act_h (its rows are consecutive there: a view, no copy), or -1: rows by token code.
// y1 (a one-row expert): where its sums go instead of ybuf.
inline void down_expert_decode(const MoeCpuArgs& a, int node, int ex, int b, int e, std::vector<uint8_t>& scratch,
                               std::vector<float>& ybuf, int h0, float* y1) {
  const PackedMat& W2 = a.w2[ex].part[node];
  const std::vector<int>& toks = (*a.tokens)[ex];
  const int M = (int)toks.size();
  Act ga = gather(*a.act_h, M, a.I, 1u << (int)act_kind(W2.fmt), false,
                  gemv_wants_f4t(W2.fmt, M), scratch, [&](int i) { return h0 >= 0 ? h0 + i : toks[i]; });
  const int rows = (e - b) * 16;
  if (y1) return gemv(W2, ga, y1 - (int64_t)b * 16, rows, b, e);
  ybuf.resize((size_t)M * rows);
  gemv(W2, ga, ybuf.data() - (int64_t)b * 16, rows, b, e);
}

// ---- helpers of the dataflow (moe_flow.cpp, moe_flow_units.cpp)
// panels of one up task: a CEEPUQ ring pair; pack formats ~160 KB of gate + up panels
inline int flow_piece(const PackedMat& W1, const PackedMat& W3) {
  if (is_ceepuq(W1)) return 2;
  const size_t pb = std::max<size_t>(1, W1.panel_bytes() + W3.panel_bytes());
  return (int)std::clamp<size_t>(((size_t(160) << 10) + pb / 2) / pb, 1, 8);
}
// the shared expert's up projections run as pre tasks (before the routing) when it is a pack expert: the same answer
// on every node (a node without rows of it has no pre task and reports them complete at once)
inline bool flow_pre_shared(const MoeCpuArgs& a, int shared) {
  const ColLinear& c1 = a.w1[shared];
  if (!c1.present || !a.shared_cpu) return false;  // (the GPU's upload leaves the CPU copy present)
  for (const PackedMat& p : c1.part)
    if (p.npanels() > 0) return !is_ceepuq(p);
  return false;
}
inline bool epoch_reached(const std::atomic<uint64_t>& e, uint64_t ep) { return e.load(std::memory_order_acquire) >= ep; }
// A stretch without a claimable unit; with Tracy, one zone "wait: moe flow" per stretch.
struct FlowIdle {
  WorkerCtx& w;
  bool idle = false;
  int n = 0;
#ifdef TRACY_ENABLE
  TracyCZoneCtx zone{};
  static constexpr ___tracy_source_location_data kLoc{"wait: moe flow", "FlowIdle", __FILE__, (uint32_t)__LINE__, 0};
#endif
  // one beat without a claimable unit: the configured pauses first (units appear within a few hundred ns while the
  // node works), then timed waits of the backend's slice
  void beat() {
    if (!idle) {
      idle = true, amx_release();
#ifdef TRACY_ENABLE
      zone = ___tracy_emit_zone_begin(&kLoc, trace::zones_on);
#endif
    }
    const WaitConfig& c = wait_config();
    if (++n <= c.spin || !c.slice_tsc) {
      for (int i = 0; i < 4; ++i) cpu_relax();
    } else {
      wait_cycles(c.slice_tsc);
    }
  }
  void end() {
    if (idle) {
      idle = false;
#ifdef TRACY_ENABLE
      ___tracy_emit_zone_end(zone);
#endif
    }
    n = 0;
  }
};

}  // namespace xeno
