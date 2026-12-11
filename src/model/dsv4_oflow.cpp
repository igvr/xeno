// DSV4: a prefill chunk's attention output path as one dataflow per node (dsv4_oflow.h).
#include "model/dsv4_impl.h"

namespace xeno {

// one thread per node, before the global barrier that precedes oflow_run
void Dsv4Model::Impl::oflow_reset(WorkerCtx& w, const LayerW& lw, int T) {
  OFlow& f = *of.node[w.node];
  NodeScratch& s = ns[w.node];
  f.T = T;
  f.NB = std::max(1, T / OFlow::kRows);
  OFlow::blocks(lw.wo_a.part[w.node], f.ba);
  OFlow::blocks(lw.wo_b.part[w.node], f.bb);
  if (f.cap_rows < f.NB) {
    f.cap_rows = f.NB;
    for (auto& d : f.done) d.reset(new std::atomic<int>[f.NB]);
  }
  if (f.cap_a < (int)f.ba.size()) f.cap_a = (int)f.ba.size(), f.wa_cur.reset(new PadI32[f.cap_a]);
  if (f.cap_b < (int)f.bb.size()) f.cap_b = (int)f.bb.size(), f.wb_cur.reset(new PadI32[f.cap_b]);
  for (auto& d : f.done)
    for (int r = 0; r < f.NB; ++r) d[r].store(0, std::memory_order_relaxed);
  for (size_t i = 0; i < f.ba.size(); ++i) f.wa_cur[i].v.store(0, std::memory_order_relaxed);
  for (size_t i = 0; i < f.bb.size(); ++i) f.wb_cur[i].v.store(0, std::memory_order_relaxed);
  f.pol_cur.v.store(0, std::memory_order_relaxed);
  f.mir_cur.v.store(0, std::memory_order_relaxed);
  for (auto& x : f.front) x.store(0, std::memory_order_relaxed);
  if (s.act_o.M != T) s.act_o.M = T;
  if (s.act_ol.M != T) s.act_ol.M = T;
  if (hc.sock[hc.of_node[w.node]].nodes[0] == w.node) of.hc[hc.of_node[w.node]].v.store(0, std::memory_order_relaxed);
}

void Dsv4Model::Impl::oflow_run(WorkerCtx& w, int l, int pos, int T) {
  ZoneScopedN("o path dataflow");
  LayerW& lw = L[l];
  NodeScratch& s = ns[w.node];
  OFlow& f = *of.node[w.node];
  const int NB = f.NB, RB = OFlow::kRows;
  const int64_t Ko = (int64_t)hpn * c.head_dim, Kol = (int64_t)c.o_groups * c.o_lora;
  const Fmts ko = lw.f_o, kol = lw.f_ol;
  const int qblk = o_act_quant ? 32 : 0;
  XENO_CHECK(qblk <= 0 || (kPrepCols % qblk == 0 && s.act_o.K == s.act_o.Kp), "oflow: quant block {}", qblk);
  act_prepare_cols(s.act_o, s.o_grp, Ko, ko.begin(), ko.n, 0, 0, 0, 0, T);  // the Acts' flags, from every thread
  act_prepare_cols(s.act_ol, bufs.ol, Kol, kol.begin(), kol.n, 0, 0, 0, 0, T);
  const bool split = out_split();
  const PackedMat& pa = lw.wo_a.part[w.node];
  const PackedMat& pb = lw.wo_b.part[w.node];
  float* out = out_buf(w);
  const int nco = (int)((s.act_o.Kp + kPrepCols - 1) / kPrepCols),
            ncl = (int)((s.act_ol.Kp + kPrepCols - 1) / kPrepCols);
  auto full = [&](OFlow& g, int st, int r) {
    return st == OFlow::kWa   ? (int)g.ba.size()
           : st == OFlow::kWb ? (int)g.bb.size()
                              : OFlow::tok(r + 1, NB, T) - OFlow::tok(r, NB, T);
  };
  auto advance = [&](OFlow& g, int st) {
    std::atomic<int>& F = g.front[st];
    int v = F.load(std::memory_order_acquire);
    while (v < NB && g.done[st][v].load(std::memory_order_acquire) == full(g, st, v))
      if (F.compare_exchange_weak(v, v + 1, std::memory_order_acq_rel, std::memory_order_acquire)) ++v;
  };
  auto tok_done = [&](OFlow& g, int st, int b, int e) {
    for (int r = std::min(b / RB, NB - 1); r < NB && OFlow::tok(r, NB, T) < e; ++r)
      g.done[st][r].fetch_add(std::min(e, OFlow::tok(r + 1, NB, T)) - std::max(b, OFlow::tok(r, NB, T)),
                              std::memory_order_acq_rel);
    advance(g, st);
  };
  auto claim_tok = [&](std::atomic<int>& cur, int lim, int chunk, int& b, int& e) {
    for (int v = cur.load(std::memory_order_acquire); v < lim;) {
      const int to = std::min(v + chunk, lim);
      if (cur.compare_exchange_weak(v, to, std::memory_order_acq_rel, std::memory_order_acquire)) {
        b = v, e = to;
        return true;
      }
    }
    return false;
  };
  // a row block of a B block: the thread's own block while it has ready rows, else the block with the most
  auto claim_blk = [&](PadI32* cur, int nb, int lim, int& mine, int& r) {
    int b = mine, v = cur[b].v.load(std::memory_order_acquire);
    if (v >= lim) {
      int best = -1, left = 0;
      for (int i = 0; i < nb; ++i) {
        const int vi = cur[i].v.load(std::memory_order_acquire);
        if (lim - vi > left) left = lim - vi, best = i;
      }
      if (best < 0 || (left < 2 && lim < NB)) return false;  // one ready row block: its own threads take it
      b = best;
      v = cur[b].v.load(std::memory_order_acquire);
    }
    while (v < lim)
      if (cur[b].v.compare_exchange_weak(v, v + 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
        mine = b, r = v;
        return true;
      }
    return false;
  };
  int mine_a = (int)((int64_t)w.ltid * (int64_t)f.ba.size() / w.lthreads);
  int mine_b = (int)((int64_t)w.ltid * (int64_t)f.bb.size() / w.lthreads);
  std::atomic<int>& hc_cur = of.hc[hc.of_node[w.node]].v;
  const int hchunk =
      std::clamp(T / hc.sock[hc.of_node[w.node]].nw, 1, 9);  // hc_pre_own goes slice-major over a claim's tokens
  auto hc_lim = [&] {  // tokens whose output rows are complete in this socket's copy
    int lim = NB;
    const int st = split ? OFlow::kMir : OFlow::kWb;
    for (int n = 0; n < nn; ++n) lim = std::min(lim, of.node[n]->front[st].load(std::memory_order_acquire));
    return OFlow::tok(lim, NB, T);
  };
  const int achunk = std::clamp(T / (w.lthreads * 8), 1, 16);
  const Fmts ffn_f = ffn_fmts(lw, T);
  // the FFN input's flags from every worker (no tokens)
  hc_pre_own(w, lw.hc_ffn_fn, lw.hc_ffn_base[w.node], lw.hc_ffn_scale[w.node], lw.ffn_norm[w.node], T, ffn_f, 0, 0);
  claims.claim(
      w, T, true, [&](int from, int e) { return std::min(from + achunk, e); },
      [&](int b, int e) {
        attention_rows(w, l, pos, T, b, e);
        for_item_cols(b * nco, e * nco, s.act_o.Kp, [&](int t, int64_t c0, int64_t c1) {
          if (qblk > 0) fp8_quant_sim(s.o_grp + (size_t)t * Ko + c0, (int)(c1 - c0), qblk);
          act_prepare_cols(s.act_o, s.o_grp, Ko, ko.begin(), ko.n, t, t + 1, c0, c1, T);
        });
        tok_done(f, OFlow::kAtt, b, e);
      });
  for (;;) {
    int b, e, r;
    if (claim_tok(hc_cur, hc_lim(), hchunk, b, e)) {
      hc_post(w, out, T, nullptr, false, b, e);
      hc_pre_own(w, lw.hc_ffn_fn, lw.hc_ffn_base[w.node], lw.hc_ffn_scale[w.node], lw.ffn_norm[w.node], T, ffn_f, b, e);
      continue;
    }
    if (claim_blk(f.wa_cur.get(), (int)f.ba.size(), f.front[OFlow::kAtt].load(std::memory_order_acquire), mine_a, r)) {
      const int t0 = OFlow::tok(r, NB, T), t1 = OFlow::tok(r + 1, NB, T);
      {
        GemmLargeKeep keep(of.keep_owner);
        gemv(pa, act_rows(s.act_o, t0, t1 - t0), bufs.ol + lw.wo_a.row0[w.node] + (int64_t)t0 * Kol, Kol,
             f.ba[mine_a].first, f.ba[mine_a].second);
      }
      f.done[OFlow::kWa][r].fetch_add(1, std::memory_order_acq_rel);
      advance(f, OFlow::kWa);
      continue;
    }
    int lim = NB;
    for (int n = 0; n < nn; ++n) lim = std::min(lim, of.node[n]->front[OFlow::kWa].load(std::memory_order_acquire));
    if (claim_tok(f.pol_cur.v, OFlow::tok(lim, NB, T), 16, b, e)) {
      for_item_cols(b * ncl, e * ncl, s.act_ol.Kp, [&](int t, int64_t c0, int64_t c1) {
        act_prepare_cols(s.act_ol, bufs.ol, Kol, kol.begin(), kol.n, t, t + 1, c0, c1, T);
      });
      tok_done(f, OFlow::kPol, b, e);
      continue;
    }
    if (claim_blk(f.wb_cur.get(), (int)f.bb.size(), f.front[OFlow::kPol].load(std::memory_order_acquire), mine_b, r)) {
      const int t0 = OFlow::tok(r, NB, T), t1 = OFlow::tok(r + 1, NB, T);
      {
        GemmLargeKeep keep(of.keep_owner);
        gemv(pb, act_rows(s.act_ol, t0, t1 - t0), out + lw.wo_b.row0[w.node] + (int64_t)t0 * c.dim, c.dim,
             f.bb[mine_b].first, f.bb[mine_b].second);
      }
      f.done[OFlow::kWb][r].fetch_add(1, std::memory_order_acq_rel);
      advance(f, OFlow::kWb);
      continue;
    }
    if (split &&
        claim_tok(f.mir_cur.v, OFlow::tok(f.front[OFlow::kWb].load(std::memory_order_acquire), NB, T), 32, b, e)) {
      out_mirror_rows(w, b, e, lw.wo_b.row0[w.node], pb.N);
      tok_done(f, OFlow::kMir, b, e);
      continue;
    }
    if (hc_cur.load(std::memory_order_acquire) >= T) break;  // every stage before it is finished on every node
    wait_cycles(4000);
  }
}

}  // namespace xeno
