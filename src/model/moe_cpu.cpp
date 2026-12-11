// CPU MoE sub-layer, the phased path (moe_cpu.h): CEEPUQ activation quantisation, up projections, h preparation and
// down projections with static splits (or the dynamic prefill tasks of moe_prefill_dyn.h).
#include "model/moe_prefill_dyn.h"
#include "core/log.h"

namespace xeno {

int MoeTasks::ddr_threads(int L) const {
  if (list[1].empty()) return 0;
  return std::clamp((int)std::lround(L * cost[1] / std::max(1e-30, cost[0] + cost[1])), 1, std::max(1, L - 1));
}

void moe_ceepuq_set_amx(bool on) {
  XENO_CHECK(!on || amx_int8_available(), "moe_ceepuq_set_amx: no AMX-INT8 on this CPU");
  g_ceepuq_amx = on;
  if (on) g_ceepuq_amx_min_m = 1;  // the tests' A/B: AMX at every M
}

ColLinear ceepuq_col(int64_t N, int64_t K, const std::vector<int>& s, const std::vector<const uint8_t*>& rec,
                  const std::vector<size_t>& bytes) {
  const int nn = (int)s.size() - 1;
  XENO_CHECK(nn >= 1 && s[nn] * 16 == N && (int)rec.size() == nn && (int)bytes.size() == nn, "ceepuq_col: {} rows, {} nodes",
             N, nn);
  ColLinear l;
  l.present = true;
  l.N = N, l.K = K;
  l.part.resize(nn);
  l.row0.assign(nn, 0);
  for (int n = 0; n < nn; ++n) {
    PackedMat& pm = l.part[n];
    pm.fmt = WFmt::CEEPUQ;
    pm.N = pm.Np = 16 * (int64_t)(s[n + 1] - s[n]);
    pm.K = pm.Kp = K;
    pm.data = pm.N ? rec[n] : nullptr;
    pm.bytes = pm.N ? bytes[n] : 0;
    XENO_CHECK(!pm.N || pm.data, "ceepuq_col: node {} has rows but no record", n);
    if (pm.N) {
      ceepuq::MatHeader mh;
      memcpy(&mh, pm.data, sizeof(mh));
      XENO_CHECK(mh.N == pm.N && mh.Kd == K, "ceepuq_col: node {}'s record is {}x{}, expected {}x{}", n, mh.N, mh.Kd,
                 pm.N, K);
    }
    l.row0[n] = 16 * (int64_t)s[n];
  }
  return l;
}

// q holds lds + kCeepuqActPad rows: the large-M kernel reads whole groups of 16 rows from any first row
size_t ceepuq_act_bytes(int rows, int64_t K, bool row_sb) {
  const size_t lds = (size_t)(rows + 15) & ~(size_t)15, nb = (size_t)K / ceepuq::kBlk;
  return (((lds + kCeepuqActPad) * K + 63) & ~(size_t)63) + 2 * ((nb * lds * 4 + 63) & ~(size_t)63) +
         (row_sb ? nb * lds * sizeof(CeepuqSB) : 0);
}
void ceepuq_act_bind(CeepuqAct& a, void* mem, int rows, int64_t K, bool row_sb) {
  XENO_CHECK(K % ceepuq::kBlk == 0 && ((uintptr_t)mem & 63) == 0, "ceepuq_act_bind: K {}, memory {}", K, mem);
  const size_t lds = (size_t)(rows + 15) & ~(size_t)15, nb = (size_t)K / ceepuq::kBlk;
  uint8_t* p = (uint8_t*)mem;
  a.K = K;
  a.lds = (int)lds;
  a.q = (int8_t*)p;
  p += ((lds + kCeepuqActPad) * K + 63) & ~(size_t)63;
  a.s = (float*)p;
  p += (nb * lds * 4 + 63) & ~(size_t)63;
  a.bsum = (int32_t*)p;
  p += (nb * lds * 4 + 63) & ~(size_t)63;
  a.sb = row_sb ? (CeepuqSB*)p : nullptr;
}

void moe_cpu_ceepuq_x(WorkerCtx& w, const MoeCeepuq& t, const float* x, int T, int dim, const CeepuqAct& out, int t0) {
  const int k = w.lthreads - t0;
  if (w.ltid < t0 || k <= 0 || T <= 0) return;
  ZoneScopedN("moe ceepuq x");
  XENO_CHECK(dim % ceepuq::kBlk == 0 && out.K == dim && T <= out.lds && out.sb, "moe_cpu_ceepuq_x: {} rows of {} into {} × {}", T, dim,
             out.lds, out.K);
  const int nb = dim / ceepuq::kBlk, ng = (T + 15) / 16;
  int ub, ue;
  WorkerCtx::split_range(nb * ng, w.ltid - t0, k, ub, ue);
  for (int u = ub; u < ue; ++u) {
    const int cb = u % nb, g = u / nb;
    for (int tok = 16 * g; tok < std::min(T, 16 * g + 16); ++tok) {
      const size_t o = (size_t)tok * dim + (size_t)cb * ceepuq::kBlk;
      float* s = out.s + (size_t)cb * out.lds + tok;
      int32_t* bs = out.bsum + (size_t)cb * out.lds + tok;
      ceepuq::rotate_quantize_block(x + o, t.sh + (size_t)cb * ceepuq::kBlk, out.q + o, s, bs);
      out.sb[(size_t)tok * nb + cb] = {*s, *bs};
      if (T > kMoeDecodeT) {  // prefill: the experts' gathers on the node's other cores read the row
        cache_demote(out.q + o, ceepuq::kBlk);
        if (cb % 8 == 7 || cb == nb - 1) cache_demote(out.sb + (size_t)tok * nb + (cb & ~7), 64);
      }
    }
  }
}

void moe_cpu_up(WorkerCtx& w, const MoeCpuArgs& a) {
  ZoneScopedN("moe up");
  const std::vector<int>& act = *a.active;
  const int node = w.node;
  const bool prefill = a.T > kMoeDecodeT;
  if (prefill && a.dyn) {  // tasks claimed through the node's cursors (up_prefill_dyn)
    up_prefill_dyn(w, a);
    if (!act.empty() && !(a.dyn->dy)) {  // row-split down: barrier prefetch hint, this thread's w2 panels
      const int64_t P2 = (a.dim + 15) / 16;
      const int64_t np0 = P2 * node / w.nnodes, np1 = P2 * (node + 1) / w.nnodes;
      int db, de;
      WorkerCtx::split_range((int)(np1 - np0), w.ltid, w.lthreads, db, de);
      const PackedMat& W2 = a.w2[act[0]].part[node];
      if (de > db) w.prefetch_hint(panels_ptr(W2, db), panels_bytes(W2, db, de));
    }
    return;
  }
  // (expert, panel) sequence over the active experts; this thread's range [b, e2): equal shares of the estimated cost
  // per panel (seq_costs): prefill = work (dequantisation + tokens × GEMM), decode = bytes streamed (DDR-tier experts
  // weighted by the bandwidth ratio; CEEPUQ strips by their own bytes)
  thread_local std::vector<int> start;
  thread_local std::vector<double> cum;
  seq_costs(a, node, act, prefill, start, cum);
  const int total = (int)cum.size() - 1;
  const double C = cum.back();
  const int b = w.ltid == 0 ? 0 : seq_bound(cum, C * w.ltid / w.lthreads);
  const int e2 = w.ltid + 1 == w.lthreads ? total : seq_bound(cum, C * (w.ltid + 1) / w.lthreads);
  thread_local std::vector<float> gbuf, ubuf;
  thread_local std::vector<uint8_t> scratch;
  for (size_t ai = 0; ai < act.size(); ++ai) {
    const int ex = act[ai];
    const PackedMat& W1 = a.w1[ex].part[node];
    const PackedMat& W3 = a.w3[ex].part[node];
    const int pb = std::max(b, start[ai]) - start[ai], pe = std::min(e2, start[ai] + W1.npanels()) - start[ai];
    if (pe <= pb) continue;
    if (is_ceepuq(W1)) {  // CEEPUQ: the same kernels at every step size (moe_cpu.h)
      up_expert_ceepuq(a, node, ex, pb, pe, scratch, gbuf, ubuf);
      continue;
    }
    const std::vector<int>& toks = (*a.tokens)[ex];
    const int M = (int)toks.size();
    // decode / verify steps: the GEMVs only (kDecodeMaxT: a token's result must not depend on the step size)
    const bool lm = prefill && large_m_up(W1.fmt, W3.fmt, M);
    const unsigned kinds = prefill ? kinds_up(W1.fmt, W3.fmt, M) : 1u << (int)act_kind(W1.fmt);
    const bool direct = up_iq_direct(a, W1.fmt, W3.fmt, lm);
    Act ga;
    if (!direct) {
      ga = gather(*a.act_x, M, a.dim, kinds, lm, !lm && gemv_wants_f4t(W1.fmt, M), scratch,
                  [&](int i) { return toks[i] / (a.A + 1); });
    }
    if (lm && !wfmt_is_iq(W1.fmt) && W1.N == W3.N && W1.Kp == W3.Kp) {  // one brgemm pass for gate and up
      GateUpCtx ctx{&a, &toks, a.w1[ex].row0[node]};
      gemm_large_m_gateup(W1, W3, ga.h, ga.Kp, M, pb, pe, gateup_epi, &ctx);
      continue;
    }
    const int rows = (pe - pb) * 16;
    gbuf.resize((size_t)M * rows);
    ubuf.resize((size_t)M * rows);
    // gemv writes y[m*ldy + panel*16 ...] relative to panel 0 → offset pointer by -pb*16
    if (direct) {
      up_iq_rows(a, W1, W3, toks, gbuf.data() - (int64_t)pb * 16, ubuf.data() - (int64_t)pb * 16, rows, pb, pe);
    } else {
      gemv_pair(W1, W3, ga, gbuf.data() - (int64_t)pb * 16, ubuf.data() - (int64_t)pb * 16, rows, pb, pe);
    }
    write_h(a, toks, M, gbuf.data(), ubuf.data(), rows, a.w1[ex].row0[node] + (int64_t)pb * 16, W1.N - (int64_t)pb * 16);
  }
  if (!act.empty()) {  // barrier prefetch hint: this thread's w2 panels of the first expert of the down projection
    const int64_t P2 = (a.dim + 15) / 16;
    const int64_t np0 = P2 * node / w.nnodes, np1 = P2 * (node + 1) / w.nnodes;
    int db, de;
    WorkerCtx::split_range((int)(np1 - np0), w.ltid, w.lthreads, db, de);
    const PackedMat& W2 = a.w2[act[0]].part[node];
    if (de > db) w.prefetch_hint(panels_ptr(W2, db), panels_bytes(W2, db, de));
  }
}

bool moe_cpu_ceepuq_h_shared(const MoeCpuArgs& a) { return ceepuq_shared(a); }

void moe_cpu_prep_h(WorkerCtx& w, const MoeCpuArgs& a) {
  ZoneScopedN("moe prep h");
  const std::vector<int>& act = *a.active;
  const int node = w.node;
  Act& h = *a.act_h;
  thread_local std::vector<int> toff;
  const bool ceepuq = ceepuq_offsets(a, node, toff);  // CEEPUQ experts: h' → ceepuq_h (their act_h rows stay unused)
  if (a.T <= kMoeDecodeT) {  // token-major: rows = (token, slot) codes; every kind an active expert's kernel reads
    if (ceepuq) ceepuq_prep_h(w, a, toff);
    const int nrows = a.T * (a.A + 1);
    int b, e;
    WorkerCtx::split_range(nrows, w.ltid, w.lthreads, b, e);
    unsigned need = 0;
    for (int ex : act)
      if (!is_ceepuq(a.w2[ex].part[node])) need |= 1u << (int)act_kind(a.w2[ex].part[node].fmt);
    const WFmt rep[4] = {WFmt::F4, WFmt::E8S, WFmt::BF16, WFmt::Q8B};  // a format per ActKind (I8, BF16, F32, I16)
    for (int k = 0; k < 4; ++k)
      if (need & (1u << k)) act_prepare(h, a.g_h, a.I, rep[k], b, e, a.T);  // total rows = T (flow_prep_expert)
    if (w.ltid == 0 && h.M != nrows) h.M = nrows;  // before the barrier: moe_cpu_down copies the Act right after it
    w.barrier_node();
    return;
  }
  if (ceepuq) ceepuq_prep_h(w, a, toff);
  // expert-major: act_h rows off[ai] .. off[ai+1] = the tokens of active expert ai, converted straight from g_h
  // (none for CEEPUQ experts). With act_hp the rows are the socket's: its threads split them, each row made once (every
  // node has the same experts, tokens and offsets), and the barrier that publishes them is global.
  Act& hp = a.act_hp ? *a.act_hp : h;
  const int ptid = a.act_hp ? a.hp_tid : w.ltid, pthr = a.act_hp ? a.hp_threads : w.lthreads;
  std::vector<int>& off = *a.off;
  if (w.ltid == 0) {
    off.assign(act.size() + 1, 0);
    for (size_t ai = 0; ai < act.size(); ++ai)
      off[ai + 1] = off[ai] + (is_ceepuq(a.w2[act[ai]].part[node]) ? 0 : (int)(*a.tokens)[act[ai]].size());
    if (a.dyn && a.dyn->dy) down_dyn_tables(a);  // moe_cpu_down's (after the barrier below)
  }
  // h' prepared once: every node's share is complete before any node's down GEMMs gather their rows
  if (ceepuq_shared(a)) w.barrier_all();
  else w.barrier_node();
  const int nrows = off.back();
  int b, e;
  WorkerCtx::split_range(nrows, ptid, pthr, b, e);
  size_t ai = std::upper_bound(off.begin(), off.end(), b) - off.begin() - 1;
  for (int r = b; r < e; ++r) {
    while (off[ai + 1] <= r) ++ai;
    const int ex = act[ai];
    const std::vector<int>& toks = (*a.tokens)[ex];
    const int M = (int)toks.size();
    const WFmt wf = a.w2[ex].part[node].fmt;
    Act row = act_rows(hp, r, 1);
    const float* src = a.g_h + (size_t)toks[r - off[ai]] * a.I;
    const WFmt f = large_m(wf, M) ? WFmt::E8S : wf;  // E8S → bf16 representation
    act_prepare(row, src, a.I, f, 0, 1);
  }
  if (ptid == 0 && hp.M != nrows) hp.M = nrows;  // before the barrier: moe_cpu_down copies the Act right after it
  if (a.act_hp) w.barrier_all();
  else w.barrier_node();
}

void moe_cpu_down(WorkerCtx& w, const MoeCpuArgs& a) {
  ZoneScopedN("moe down");
  const std::vector<int>& act = *a.active;
  const int node = w.node, nn = w.nnodes;
  const bool prefill = a.T > kMoeDecodeT;
  w.prefetch_clear();  // the w2 barrier hint (moe_cpu_up) was for this phase: whatever is left must not replay later
  if (prefill && a.dyn && a.dyn->dy) return down_prefill_dyn(w, a);
  // canonical w2 row split (identical for every expert; the converter balances 16-row panels across nodes)
  const int64_t P2 = (a.dim + 15) / 16;
  const int64_t np0 = P2 * node / nn, np1 = P2 * (node + 1) / nn;
  // CEEPUQ experts: rotated rows into a.ceepuq_y, then — every thread of the node, whichever branch it takes — a node
  // barrier and the un-rotation of the node's 128-row blocks into g_out (one s_h per layer: once per token and block)
  thread_local std::vector<int> toff;
  const bool ceepuq_cpu = ceepuq_offsets(a, node, toff), ceepuq = ceepuq_cpu || gx_ceepuq(a, node);
  XENO_CHECK(!ceepuq || (a.ceepuq && a.ceepuq_y && a.ceepuq_ld >= (np1 - np0) * 16 && (!ceepuq_cpu || a.ceepuq_h)),
             "CEEPUQ experts active without MoeCpuArgs::ceepuq / ceepuq_h / ceepuq_y (ceepuq_ld {} for the node's {} rows)",
             a.ceepuq_ld, (np1 - np0) * 16);
  XENO_CHECK(!ceepuq || (a.dim % ceepuq::kBlk == 0 && np0 % 8 == 0 && np1 % 8 == 0),
             "CEEPUQ down: node {}'s w2 rows [{}, {}) are not whole 128-row blocks", node, np0 * 16,
         np1 * 16);
  auto ceepuq_finish = [&] {
    if (!ceepuq) return;
    w.barrier_node();
    const int b0 = (int)(np0 / 8), nb = (int)((np1 - np0) / 8);
    int ub, ue;
    WorkerCtx::split_range(nb * a.T, w.ltid, w.lthreads, ub, ue);
    for (int u = ub; u < ue; ++u) {
      const size_t o = (size_t)(u / nb) * a.dim + (size_t)(b0 + u % nb) * ceepuq::kBlk;
      ceepuq::unrotate_block(ceepuq_yp(a, np0 * 16, u / nb, (int64_t)(b0 + u % nb) * ceepuq::kBlk),
                          a.ceepuq->sh + (size_t)(b0 + u % nb) * ceepuq::kBlk, a.g_out + o, true);
    }
  };
  int b, e;
  WorkerCtx::split_range((int)(np1 - np0), w.ltid, w.lthreads, b, e);
  if (e <= b) return ceepuq_finish();
  const int rows = (e - b) * 16;
  const int64_t r0 = np0 * 16 + (int64_t)b * 16;
  const int64_t rlim = std::min<int64_t>(rows, a.dim - r0);
  for (int t = 0; t < a.T; ++t) {
    memset(a.g_out + (size_t)t * a.dim + r0, 0, rlim * 4);
    if (ceepuq) memset(ceepuq_yp(a, np0 * 16, t, r0), 0, rlim * 4);
  }
  thread_local std::vector<float> ybuf;
  thread_local std::vector<uint8_t> scratch;
  // the GPU's experts' rows (MoeCpuArgs::gx) at their place among the active experts
  int jg = 0;
  const int ngx = a.gxn();
  auto add_gpu = [&](int below) {
    if (jg == 0 && jg < ngx && (*a.gx)[jg] < below) {
      ZoneScopedN("wait: gpu experts");
      while (!a.gx_ready(a.gx_ctx)) _mm_pause();
    }
    for (; jg < ngx && (*a.gx)[jg] < below; ++jg) {
      const int ex = (*a.gx)[jg];
      const std::vector<int>& toks = (*a.tokens)[ex];
      const bool tq = is_ceepuq(a.w2[ex].part[node]);
      for (size_t i = 0; i < toks.size(); ++i) {
        const int t = toks[i] / (a.A + 1);
        float* yo = tq ? ceepuq_yp(a, np0 * 16, t, r0) : a.g_out + (size_t)t * a.dim + r0;
        const float* yi = a.gx_rows + (size_t)((*a.gx_r0)[jg] + (int)i) * a.dim + r0;
        for (int r = 0; r < rlim; ++r) yo[r] += yi[r];
      }
    }
  };
  for (size_t ai = 0; ai < act.size(); ++ai) {
    const int ex = act[ai];
    add_gpu(ex);
    const PackedMat& W2 = a.w2[ex].part[node];
    const std::vector<int>& toks = (*a.tokens)[ex];
    const int M = (int)toks.size();
    const bool tq = is_ceepuq(W2);
    if (is_ceepuq(W2)) {  // the same kernels at every step size; rows of the expert-major h' (moe_cpu_prep_h)
      down_expert_ceepuq(a, node, nn, toff.back(), ex, toff[ai], b, e, ybuf);
    } else {
      Act ga;
      if (prefill) {  // rows prepared in expert-major order by moe_cpu_prep_h
        ga = act_rows(a.act_hp ? *a.act_hp : *a.act_h, (*a.off)[ai], M);
        ga.kinds = (uint8_t)kinds_for(W2.fmt, M);
        ga.large = large_m(W2.fmt, M);
      } else {
        ga = gather(*a.act_h, M, a.I, 1u << (int)act_kind(W2.fmt), false, gemv_wants_f4t(W2.fmt, M), scratch,
                    [&](int i) { return toks[i]; });
      }
      ybuf.resize((size_t)M * rows);
      gemv(W2, ga, ybuf.data() - (int64_t)b * 16, rows, b, e);
    }
    for (int i = 0; i < M; ++i) {
      const int t = toks[i] / (a.A + 1);
      float* yo = tq ? ceepuq_yp(a, np0 * 16, t, r0) : a.g_out + (size_t)t * a.dim + r0;
      const float* yi = ybuf.data() + (size_t)i * rows;
      for (int r = 0; r < rlim; ++r) yo[r] += yi[r];
    }
  }
  add_gpu(INT_MAX);
  ceepuq_finish();
}

}  // namespace xeno
