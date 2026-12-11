// Decode dataflow (moe_flow.h), the control side: per-step set-up (moe_flow_pre, moe_flow_routed), the gate and
// routing waits, and the read-ahead / compute-ahead of the experts a step is predicted to route.
#include "model/moe_flow_impl.h"

namespace xeno {

void MoeFlow::init(MoeFlowShared* s, int nslots, int expert_slots, int node_panels) {
  sh = s;
  slots = nslots;
  max_chunks = std::max(1, (node_panels + kMoeFlowChunk - 1) / kMoeFlowChunk);
  up_left.reset(new std::atomic<int>[slots]);
  prep.reset(new std::atomic<uint8_t>[slots]);
  blk_left.reset(new std::atomic<int>[max_chunks]);
  dn_cur.reset(new Count[slots]);
  pb_cur.reset(new Count[slots]);
  pb_left.reset(new Count[slots]);
  chunk_left.reset(new std::atomic<int>[max_chunks]);
  kind.assign(slots, 0);
  up_n.assign(slots, 0);
  up_pp.assign(slots, 1);
  up_cur.reset(new Count[slots]);
  up_own.assign(slots, -1);
  dn_own.assign(slots, -1);
  up_mask.reset(new std::atomic<uint64_t>[(size_t)slots * kMaskW]);
  dn_mask.reset(new std::atomic<uint64_t>[(size_t)slots * kMaskW]);
  for (int i = 0; i < slots * kMaskW; ++i) up_mask[i].store(0), dn_mask[i].store(0);
  ahead_n = 0;
  spec_st.reset(new std::atomic<uint8_t>[(size_t)kAhead * kSpecPieces]);
  for (int i = 0; i < kAhead * kSpecPieces; ++i) spec_st[i].store(0, std::memory_order_relaxed);
  spec_k.assign(slots, -1);
  spec_n.store(0, std::memory_order_relaxed);
  up_open.reset(new std::atomic<uint8_t>[slots]);
  w2_ok.reset(new std::atomic<uint8_t>[slots]);
  for (int i = 0; i < slots; ++i) up_open[i].store(0), w2_ok[i].store(0);
  stage.assign(slots, Stage{});
  c1_cur.reset(new Count[slots]);
  c1_left.reset(new Count[slots]);
  c2_cur.reset(new Count[slots]);
  c2_left.reset(new Count[slots]);
  move.assign(kMoeTierMoves, Stage{});
  mv_cur.reset(new Count[kMoeTierMoves]);
  mv_left.reset(new Count[kMoeTierMoves]);
  nmove = 0;
  for (int i = 0; i < slots; ++i) up_left[i].store(0), prep[i].store(0);
  for (int i = 0; i < max_chunks; ++i) blk_left[i].store(0), chunk_left[i].store(0);
  pre_tokens.assign(expert_slots, {});
  epoch = 0;
  x_ready.store(0);
  routed.store(0);
}

void moe_flow_pre(WorkerCtx& w, const MoeCpuArgs& a, int shared) {
  ZoneScopedN("moe flow pre");
  MoeFlow& F = *a.flow;
  const int node = w.node;
  const uint64_t ep = ++F.epoch;
  F.pre_n = 0;
  if (flow_pre_shared(a, shared) && a.w1[shared].part[node].npanels() > 0) {
    const PackedMat& W1 = a.w1[shared].part[node];
    const int np = W1.npanels(), pp = flow_piece(W1, a.w3[shared].part[node]);
    F.pre_n = (np + pp - 1) / pp, F.pre_pp = pp, F.pre_np = np;
    // token t of the step is code t (A + 1) + A: kept while T and A are the last step's
    std::vector<int>& pt = F.pre_tokens[shared];
    if ((int)pt.size() != a.T || (a.T > 0 && pt[0] != a.A)) {
      pt.resize(a.T);
      for (int t = 0; t < a.T; ++t) pt[t] = t * (a.A + 1) + a.A;
    }
  }
  F.pre_cur.v.store(0, std::memory_order_relaxed);
  F.pre_left.v.store(F.pre_n, std::memory_order_relaxed);
  if (!F.pre_n) F.sh->shared[node].v.store(ep, std::memory_order_release);  // nothing to wait for on this node
  F.gate_left.v.store(w.lthreads, std::memory_order_relaxed);
  F.ceepuq_layer = a.ceepuq != nullptr;
  if (F.ceepuq_layer) F.x_left.v.store(w.lthreads, std::memory_order_relaxed);
  else F.x_ready.store(ep, std::memory_order_relaxed);
}

void moe_flow_gate_done(WorkerCtx& w, MoeFlow& F) {
  if (F.gate_left.v.fetch_sub(1, std::memory_order_acq_rel) == 1) F.sh->gate[w.node].v.store(F.epoch, std::memory_order_release);
}
void moe_flow_x_done(WorkerCtx& w, MoeFlow& F) {
  (void)w;
  if (F.ceepuq_layer && F.x_left.v.fetch_sub(1, std::memory_order_acq_rel) == 1) F.x_ready.store(F.epoch, std::memory_order_release);
}
void moe_flow_gate_wait(WorkerCtx& w, MoeFlow& F) {
  ZoneScopedN("wait: moe gate");
  const uint64_t ep = F.epoch;
  for (int n = 0; n < w.nnodes; ++n) {
    const std::atomic<uint64_t>& g = F.sh->gate[n].v;
    wait_until(g, [&] { return epoch_reached(g, ep); });
  }
}

void moe_flow_pre_up(WorkerCtx& w, const MoeCpuArgs& a, int shared) {
  MoeFlow& F = *a.flow;
  const int n = F.pre_n;
  if (F.pre_cur.v.load(std::memory_order_relaxed) >= n) return;
  ZoneScopedN("moe shared up");
  thread_local std::vector<float> gbuf, ubuf;
  thread_local std::vector<uint8_t> scratch;
  const std::vector<int>& pt = F.pre_tokens[shared];
  while (F.pre_cur.v.load(std::memory_order_relaxed) < n) {
    const int i = F.pre_cur.v.fetch_add(1, std::memory_order_relaxed);
    if (i >= n) break;
    const int pb = i * F.pre_pp;
    up_expert_decode(a, w.node, shared, pb, std::min(F.pre_np, pb + F.pre_pp), scratch, gbuf, ubuf, &pt);
    if (F.pre_left.v.fetch_sub(1, std::memory_order_acq_rel) == 1) {
      F.sh->shared[w.node].v.store(F.epoch, std::memory_order_release);
    }
  }
}

void moe_flow_routed(WorkerCtx& w, const MoeCpuArgs& a, int shared) {
  ZoneScopedN("moe flow routed");
  MoeFlow& F = *a.flow;
  const std::vector<int>& act = *a.active;
  const int node = w.node, nact = (int)act.size();
  const uint64_t ep = F.epoch;
  XENO_CHECK(nact <= F.slots, "MoE dataflow: {} active experts, {} slots", nact, F.slots);
  F.nact = nact;
  // the tiers' moves in flight are booked before anything of this step reads where an expert is
  if (a.tier) a.tier->begin_step();
  const bool pre_shared = flow_pre_shared(a, shared);
  const int spec_n = F.spec_n.load(std::memory_order_relaxed);
  F.nstage = 0;
  F.nmove = 0;
  F.moves_left.v.store(0, std::memory_order_relaxed);
  {
    MoeTier* T = a.tier;
    const bool moving = T != nullptr;
    if (T && a.tier_tick) T->tick(a.T);
    const bool via_dsa = T && T->step_dsa;  // begin_step above
#ifdef TRACY_ENABLE
    const uint64_t n_hbm0 = T ? T->n_hbm : 0, n_ddr0 = T ? T->n_ddr : 0;
#endif
    double cm = 0, cd = 0;  // estimated cost of the node-memory / in-place DDR pieces
    int nd = 0;             // experts of the step that read the DDR tier
    for (int ai = 0; ai < nact; ++ai) {
      const int ex = act[ai];
      F.prep[ai].store(0, std::memory_order_relaxed);
      F.pb_cur[ai].v.store(0, std::memory_order_relaxed);
      F.pb_left[ai].v.store(a.I / ceepuq::kBlk, std::memory_order_relaxed);
      F.up_left[ai].store(0, std::memory_order_relaxed);
      F.up_cur[ai].v.store(0, std::memory_order_relaxed);
      F.up_own[ai] = F.dn_own[ai] = -1;
      for (int k = 0; k < MoeFlow::kMaskW; ++k) {
        F.up_mask[(size_t)ai * MoeFlow::kMaskW + k].store(0, std::memory_order_relaxed);
        F.dn_mask[(size_t)ai * MoeFlow::kMaskW + k].store(0, std::memory_order_relaxed);
      }
      F.spec_k[ai] = -1;
      for (int k = 0; k < F.ahead_n; ++k)
        if (F.ahead_ex[k] == ex) F.up_own[ai] = F.ahead_up[k], F.dn_own[ai] = F.ahead_dn[k], F.spec_k[ai] = k < spec_n ? k : -1;
      F.up_n[ai] = 0;
      F.kind[ai] = 0;
      F.up_open[ai].store(1, std::memory_order_relaxed);
      F.w2_ok[ai].store(1, std::memory_order_relaxed);
      MoeTier::Ent* en = T ? T->find(a.layer, ex) : nullptr;
      if (en) T->use(*en, (double)(*a.tokens)[ex].size(), ep);
      if (pre_shared && ex == shared) {  // its up rows: the pre tasks (MoeFlowShared::shared)
        F.kind[ai] = 3;
        continue;
      }
      const PackedMat& W1 = a.w1[ex].part[node];
      const PackedMat& W3 = a.w3[ex].part[node];
      const int np = W1.npanels();
      if (np <= 0) {  // no rows of this expert on the node: complete at once
        F.sh->at(node, ai).store(ep, std::memory_order_release);
        continue;
      }
      F.up_pp[ai] = flow_piece(W1, W3);
      F.up_n[ai] = (np + F.up_pp[ai] - 1) / F.up_pp[ai];
      XENO_CHECK(F.up_n[ai] <= 64 * MoeFlow::kMaskW, "MoE dataflow: {} up pieces of an expert on node {}", F.up_n[ai], node);
      F.up_left[ai].store(F.up_n[ai], std::memory_order_relaxed);
      // (a CEEPUQ record's size is in its descriptor: the record itself is not read here)
      auto mat_bytes = [&](const PackedMat& m) { return is_ceepuq(m) ? m.bytes : panels_bytes(m, 0, np); };
      const double by = (double)(mat_bytes(W1) + mat_bytes(W3));
      if (en ? !en->ddr : !a.w1[ex].ddr) {
        if (en) ++T->n_hbm;
        cm += by;
        continue;
      }
      ++nd;
      MoeTier::Slot to;
      if (en) ++T->n_ddr;
      // promoted: copied into node memory by this step, its pieces read the copy — or (DSA) read in place now and
      // copied by the device after the step
      if (en && moving && T->promote(*en, to) && !via_dsa) {
        MoeFlow::Stage& S = F.stage[F.nstage];
        S.ai = ai;
        for (int i = 0; i < 3; ++i) {
          S.pm[i] = en->pm[i];
          S.src[i] = en->pm[i]->data;
          S.dst[i] = to.rec[i];
          S.bytes[i] = en->b[i];
          S.nch[i] = (int)((en->b[i] + kFlowCopyChunk - 1) / kFlowCopyChunk);
        }
        F.c1_cur[F.nstage].v.store(0, std::memory_order_relaxed);
        F.c1_left[F.nstage].v.store(S.nch[0] + S.nch[1], std::memory_order_relaxed);
        F.c2_cur[F.nstage].v.store(0, std::memory_order_relaxed);
        F.c2_left[F.nstage].v.store(S.nch[2], std::memory_order_relaxed);
        F.up_open[ai].store(0, std::memory_order_relaxed);
        F.w2_ok[ai].store(0, std::memory_order_relaxed);
        F.kind[ai] = 2;
        ++F.nstage;
        cm += by;
        continue;
      }
      F.kind[ai] = 1;  // read in place
      cd += by * ddr_weight();
    }
    if (moving && !via_dsa) {  // demotions by the node's threads: after every expert of the step is pinned
      MoeTier::Move mv[kMoeTierMoves];
      F.nmove = T->demote(nd, ep, mv, kMoeTierMoves);
      for (int k = 0; k < F.nmove; ++k) {
        const MoeTier::Ent& e = T->ents[mv[k].ent];
        MoeFlow::Stage& S = F.move[k];
        int n = 0;
        for (int i = 0; i < 3; ++i) {
          S.pm[i] = e.pm[i];
          S.src[i] = mv[k].from.rec[i];
          S.dst[i] = mv[k].to.rec[i];
          S.bytes[i] = e.b[i];
          n += S.nch[i] = (int)((e.b[i] + kFlowCopyChunk - 1) / kFlowCopyChunk);
        }
        F.mv_cur[k].v.store(0, std::memory_order_relaxed);
        F.mv_left[k].v.store(n, std::memory_order_relaxed);
      }
      F.moves_left.v.store(F.nmove, std::memory_order_relaxed);
    }
#ifdef TRACY_ENABLE
    if (T && node == 0) {  // the share of this step's tiered selections that read the DDR tier
      const uint64_t nh = T->n_hbm - n_hbm0, nd2 = T->n_ddr - n_ddr0;
      if (nh + nd2) TracyPlot("moe tier ddr share", (double)nd2 / (double)(nh + nd2));
    }
#endif
    const int nd_thr = cd > 0 ? std::clamp((int)std::lround(w.lthreads * cd / std::max(1e-30, cm + cd)), 1, std::max(1, w.lthreads - 1)) : 0;
    F.stage_threads = std::min(std::max(1, w.lthreads - 1), std::max(nd_thr, F.nstage || F.nmove ? kStageThreads : 0));
  }
  F.ceepuq = ceepuq_offsets(a, node, F.toff);
  F.hoff.assign(nact + 1, 0);
  for (int ai = 0; ai < nact; ++ai) F.hoff[ai + 1] = F.hoff[ai] + (int)(*a.tokens)[act[ai]].size();
  // the flags act_prepare sets on the shared Act, once, before several threads prepare rows of different kinds
  Act& h = *a.act_h;
  const int nrows = a.T * (a.A + 1);
  const WFmt rep[4] = {WFmt::F4, WFmt::E8S, WFmt::BF16, WFmt::Q8B};
  for (int ai = 0; ai < nact; ++ai)
    if (!is_ceepuq(a.w2[act[ai]].part[node])) act_prepare(h, a.g_h, a.I, rep[(int)act_kind(a.w2[act[ai]].part[node].fmt)], 0, 0, a.T);
  if (h.M != nrows) h.M = nrows;
  // down chunks of the node's w2 panels
  const int64_t P2 = (a.dim + 15) / 16;
  const int NP = (int)(P2 * (node + 1) / w.nnodes - P2 * node / w.nnodes);
  F.nchunks = (NP + kMoeFlowChunk - 1) / kMoeFlowChunk;
  XENO_CHECK(F.nchunks <= F.max_chunks, "MoE dataflow: {} chunks, room for {}", F.nchunks, F.max_chunks);
  XENO_CHECK(F.nchunks <= 64 * MoeFlow::kMaskW, "MoE dataflow: {} down chunks on node {}", F.nchunks, node);
  F.ahead_n = 0;  // the prediction is consumed: the next step makes its own
  F.spec_n.store(0, std::memory_order_relaxed);  // (the threads computing ahead stop at `routed` below)
  XENO_CHECK(!F.ceepuq || (a.ceepuq && a.ceepuq_h && a.ceepuq_y && a.dim % ceepuq::kBlk == 0 && NP % 8 == 0 && (P2 * node / w.nnodes) % 8 == 0 &&
                    a.ceepuq_ld >= (int64_t)NP * 16),
             "MoE dataflow: CEEPUQ experts active on node {} without whole 128-row blocks / buffers", node);
  for (int c = 0; c < F.nchunks; ++c) F.chunk_left[c].store(nact, std::memory_order_relaxed);
  for (int ai = 0; ai < nact; ++ai) F.dn_cur[ai].v.store(0, std::memory_order_relaxed);
  if (F.ceepuq)
    for (int b = 0; b < NP / 8; ++b) F.blk_left[b].store(8 / kMoeFlowChunk, std::memory_order_relaxed);
  F.chunks_left.v.store(F.nchunks, std::memory_order_relaxed);
  F.routed.store(ep, std::memory_order_release);
}

void moe_flow_wait(WorkerCtx& w, const MoeCpuArgs& a, int shared) {
  MoeFlow& F = *a.flow;
  moe_flow_pre_up(w, a, shared);
  moe_flow_spec(w, a);
  const uint64_t ep = F.epoch;
  ZoneScopedN("wait: moe flow");
  wait_until(F.routed, [&] { return epoch_reached(F.routed, ep); });
  wait_until(F.x_ready, [&] { return epoch_reached(F.x_ready, ep); });
}

void moe_flow_predict(WorkerCtx& w, const MoeCpuArgs& a, const int32_t* ex, const uint32_t* rows, int n) {
  ZoneScopedN("moe flow predict");
  MoeFlow& F = *a.flow;
  const int node = w.node;
  const int64_t P2 = (a.dim + 15) / 16;
  const int NP = (int)(P2 * (node + 1) / w.nnodes - P2 * node / w.nnodes), nch = (NP + kMoeFlowChunk - 1) / kMoeFlowChunk;
  int k = 0, cu = 0, cd = 0;
  for (int i = 0; i < n && k < MoeFlow::kAhead; ++i) {
    const ColLinear &c1 = a.w1[ex[i]], &c2 = a.w2[ex[i]];
    if (!c1.present || !c2.present) continue;
    const PackedMat& W1 = c1.part[node];
    const int np = W1.npanels();
    if (np <= 0 || !W1.data) continue;
    const int pp = flow_piece(W1, a.w3[ex[i]].part[node]);
    F.ahead_ex[k] = ex[i], F.ahead_up[k] = cu, F.ahead_dn[k] = cd;
    F.spec_rows[k] = rows ? rows[i] : (a.T >= 32 ? ~0u : (1u << a.T) - 1);
    for (int j = 0; j < MoeFlow::kSpecPieces; ++j) F.spec_st[(size_t)k * MoeFlow::kSpecPieces + j].store(0, std::memory_order_relaxed);
    cu += (np + pp - 1) / pp, cd += nch;
    ++k;
  }
  F.ahead_n = k;
  // pieces ahead of the routing: steps whose rows fit the buffers and an expert's pieces in the state table
  const bool spec = F.spec_g && a.T <= MoeFlow::kSpecRows;
  F.spec_n.store(spec ? k : 0, std::memory_order_relaxed);
}

// The predicted experts' up pieces while node thread 0 routes (MoeFlow::spec_*): this thread's own pieces (the ones it
// read ahead) in prediction order, until the routing is published. CEEPUQ pieces wait for x' (the node's other threads
// make it just before).
void moe_flow_spec(WorkerCtx& w, const MoeCpuArgs& a) {
  MoeFlow& F = *a.flow;
  const int n = F.spec_n.load(std::memory_order_relaxed);
  if (n <= 0 || w.ltid == 0) return;
  ZoneScopedN("moe spec up");
  const uint64_t ep = F.epoch;
  const int node = w.node, L = w.lthreads;
  thread_local std::vector<uint8_t> scratch;
  int t[MoeFlow::kSpecRows];
  for (int k = 0; k < n; ++k) {
    const int ex = F.ahead_ex[k];
    const PackedMat &W1 = a.w1[ex].part[node], &W3 = a.w3[ex].part[node];
    const int np = W1.npanels(), pp = flow_piece(W1, W3), un = std::min((np + pp - 1) / pp, MoeFlow::kSpecPieces);
    if (np <= 0 || W1.N > F.spec_ld) continue;
    int M = 0;
    for (uint32_t r = F.spec_rows[k]; r && M < MoeFlow::kSpecRows; r &= r - 1) {
      const int tr = __builtin_ctz(r);
      if (tr < a.T) t[M++] = tr;
    }
    if (!M) continue;
    if (is_ceepuq(W1))
      while (!epoch_reached(F.x_ready, ep)) {
        if (epoch_reached(F.routed, ep)) return;
        cpu_relax();
      }
    for (int j = ((w.ltid - F.ahead_up[k]) % L + L) % L; j < un; j += L) {
      if (epoch_reached(F.routed, ep)) return;
      std::atomic<uint8_t>& st = F.spec_st[(size_t)k * MoeFlow::kSpecPieces + j];
      uint8_t z = 0;
      if (!st.compare_exchange_strong(z, 1, std::memory_order_acq_rel)) continue;
      const int pb = j * pp, pe = std::min(np, pb + pp);
      float* G = F.spec_g + (size_t)k * MoeFlow::kSpecRows * F.spec_ld + (int64_t)pb * 16;
      float* U = F.spec_u + (size_t)k * MoeFlow::kSpecRows * F.spec_ld + (int64_t)pb * 16;
      // row t of the step at its rank among the predicted rows (where flow_spec_take looks for it)
      up_expert_raw(a, node, ex, pb, pe, t, M, G, U, F.spec_ld, scratch);
      st.store(2, std::memory_order_release);
    }
  }
}
int moe_flow_ahead_ranges(const WorkerCtx& w, const MoeCpuArgs& a, MoeRange* out, int max, bool down) {
  const MoeFlow& F = *a.flow;
  const int node = w.node, L = w.lthreads;
  const int64_t P2 = (a.dim + 15) / 16;
  const int NP = (int)(P2 * (node + 1) / w.nnodes - P2 * node / w.nnodes), nch = (NP + kMoeFlowChunk - 1) / kMoeFlowChunk;
  int n = 0;
  auto add = [&](const PackedMat& W, int p0, int p1) {
    const size_t b = W.data ? panels_bytes(W, p0, p1) : 0;
    if (b && n < max) out[n++] = {panels_ptr(W, p0), b};
  };
  auto first = [&](int base) { return ((w.ltid - base) % L + L) % L; };
  for (int k = 0; k < F.ahead_n; ++k) {  // the up pieces (the step's first work), then the down chunks
    const PackedMat &W1 = a.w1[F.ahead_ex[k]].part[node], &W3 = a.w3[F.ahead_ex[k]].part[node];
    const int np = W1.npanels(), pp = flow_piece(W1, W3), un = (np + pp - 1) / pp;
    for (int j = first(F.ahead_up[k]); j < un; j += L) {
      add(W1, j * pp, std::min(np, (j + 1) * pp));
      add(W3, j * pp, std::min(np, (j + 1) * pp));
    }
  }
  for (int k = 0; down && k < F.ahead_n; ++k) {
    const PackedMat& W2 = a.w2[F.ahead_ex[k]].part[node];
    for (int ci = first(F.ahead_dn[k]); ci < nch; ci += L) add(W2, ci * kMoeFlowChunk, std::min(NP, (ci + 1) * kMoeFlowChunk));
  }
  return n;
}

}  // namespace xeno
