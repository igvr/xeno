// Decode dataflow (moe_flow.h), the data side: the units the node's threads claim (up pieces, tier copy chunks, h
// prepares, down chunks) and the per-chunk merge in active order.
#include "model/moe_flow_impl.h"

namespace xeno {

namespace {
// the next 128-column blocks of the rows of active CEEPUQ expert ai (the expert's claimant and the threads that wait
// for it: a block's bytes, scales and sums lie on lines of their own); the last block's thread publishes the rows.
// False: no block was left
bool flow_prep_blocks(const MoeCpuArgs& a, int ai, MoeFlow& F) {
  const std::vector<int>& toks = (*a.tokens)[(*a.active)[ai]];
  const CeepuqAct& H = *a.ceepuq_h;
  const int A = a.A, nbi = a.I / ceepuq::kBlk;
  ZoneNamedN(zone, "moe prep h",
             trace::zones_on && F.pb_cur[ai].v.load(std::memory_order_relaxed) < nbi);  // (idle helpers find none)
  bool did = false;
  for (int cb; F.pb_cur[ai].v.load(std::memory_order_relaxed) < nbi && (cb = F.pb_cur[ai].v.fetch_add(1, std::memory_order_relaxed)) < nbi;) {
    for (int i = 0; i < (int)toks.size(); ++i) {
      const int r = F.toff[ai] + i, code = toks[i], t = code / (A + 1), slot = code % (A + 1);
      const float wt = slot < A ? a.topw[t * A + slot] : (a.sgate ? a.sgate[t] : 1.f);
      const size_t go = (size_t)code * a.I + (size_t)cb * ceepuq::kBlk;
      ceepuq::swiglu_rotate_quantize_block(a.g_h + go, a.g_u + go, a.ceepuq->si + (size_t)cb * ceepuq::kBlk, a.swiglu_limit, wt,
                                        H.q + (size_t)r * a.I + (size_t)cb * ceepuq::kBlk, H.s + (size_t)cb * H.lds + r,
                                        H.bsum + (size_t)cb * H.lds + r);
    }
    if (F.pb_left[ai].v.fetch_sub(1, std::memory_order_acq_rel) == 1) F.prep[ai].store(2, std::memory_order_release);
    did = true;
  }
  return did;
}
// this node's h rows of active pack expert ai from the complete g_h: the rows moe_cpu_prep_h makes
void flow_prep_expert(const MoeCpuArgs& a, int node, int ai, const MoeFlow& F) {
  ZoneScopedN("moe prep h");
  const int ex = (*a.active)[ai];
  const std::vector<int>& toks = (*a.tokens)[ex];
  const WFmt rep[4] = {WFmt::F4, WFmt::E8S, WFmt::BF16, WFmt::Q8B};  // a format per ActKind (moe_cpu_prep_h)
  const WFmt f = rep[(int)act_kind(a.w2[ex].part[node].fmt)];
  // total rows = the step's, not rows x slots: past kDecodeMaxT that would count as a large-M call and make bf16
  // rows as well, which no kernel of a step reads. Expert-major: row hoff[ai] + i is the expert's token i, so a down
  // unit of an expert with several rows takes them as a view (the source row of destination row r is the token's:
  // the source pointer is moved by their distance).
  for (int i = 0; i < (int)toks.size(); ++i) {
    const int r = F.hoff[ai] + i;
    const float* x = (const float*)((uintptr_t)a.g_h + (intptr_t)(toks[i] - r) * a.I * (intptr_t)sizeof(float));
    act_prepare(*a.act_h, x, a.I, f, r, r + 1, a.T);
  }
}

struct FlowBufs {
  std::vector<float> gbuf, ubuf, ybuf;
  std::vector<uint8_t> scratch, known;
};
// a copy chunk of an expert being promoted into node memory: w1 / w3 of every staged expert first (their up pieces
// wait for them), then w2. The thread that copies a record set's last chunk installs the copies.
bool flow_copy_unit(const MoeCpuArgs& a) {
  MoeFlow& F = *a.flow;
  for (int pass = 0; pass < 2; ++pass)
    for (int si = 0; si < F.nstage; ++si) {
      MoeFlow::Stage& S = F.stage[si];
      const int n = pass == 0 ? S.nch[0] + S.nch[1] : S.nch[2];
      std::atomic<int>& cur = pass == 0 ? F.c1_cur[si].v : F.c2_cur[si].v;
      if (cur.load(std::memory_order_relaxed) >= n) continue;
      const int j = cur.fetch_add(1, std::memory_order_relaxed);
      if (j >= n) continue;
      const int r = pass == 1 ? 2 : j < S.nch[0] ? 0 : 1, c = r == 1 ? j - S.nch[0] : j;
      const size_t o = (size_t)c * kFlowCopyChunk, nb = std::min(kFlowCopyChunk, S.bytes[r] - o);
      ZoneScopedN("moe tier promote copy");
      ZoneValue(nb);
      memcpy(S.dst[r] + o, S.src[r] + o, nb);
      std::atomic<int>& left = pass == 0 ? F.c1_left[si].v : F.c2_left[si].v;
      if (left.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        if (pass == 0) {
          S.pm[0]->data = S.dst[0];
          S.pm[1]->data = S.dst[1];
          F.up_open[S.ai].store(1, std::memory_order_release);
        } else {
          S.pm[2]->data = S.dst[2];
          F.w2_ok[S.ai].store(1, std::memory_order_release);
        }
      }
      return true;
    }
  return false;
}
// a copy chunk of a demotion (node memory -> a free DDR slot); the thread that copies the last chunk points the
// expert's parts at the DDR records. Nothing reads the expert in this step (MoeTier::coldest skips the step's own).
bool flow_move_unit(const MoeCpuArgs& a) {
  MoeFlow& F = *a.flow;
  for (int mi = 0; mi < F.nmove; ++mi) {
    MoeFlow::Stage& S = F.move[mi];
    const int n = S.nch[0] + S.nch[1] + S.nch[2];
    std::atomic<int>& cur = F.mv_cur[mi].v;
    if (cur.load(std::memory_order_relaxed) >= n) continue;
    const int j = cur.fetch_add(1, std::memory_order_relaxed);
    if (j >= n) continue;
    const int r = j < S.nch[0] ? 0 : j < S.nch[0] + S.nch[1] ? 1 : 2, c = j - (r > 0 ? S.nch[0] : 0) - (r > 1 ? S.nch[1] : 0);
    const size_t o = (size_t)c * kFlowCopyChunk, nb = std::min(kFlowCopyChunk, S.bytes[r] - o);
    ZoneScopedN("moe tier demote copy");
    ZoneValue(nb);
    copy_stream(S.dst[r] + o, S.src[r] + o, nb);
    if (F.mv_left[mi].v.fetch_sub(1, std::memory_order_acq_rel) == 1) {
      for (int i = 0; i < 3; ++i) S.pm[i]->data = S.dst[i];
      F.moves_left.v.fetch_sub(1, std::memory_order_acq_rel);
    }
    return true;
  }
  return false;
}
// the step's demotions that are left when this thread's part of the sub-layer is done; node thread 0 then books the
// step's moves (every copy of the step is complete: the promotions' pieces waited for theirs)
void flow_moves_finish(WorkerCtx& w, const MoeCpuArgs& a) {
  MoeFlow& F = *a.flow;
  FlowIdle idle{w};
  while (F.moves_left.v.load(std::memory_order_acquire) > 0)
    if (flow_move_unit(a)) idle.end();
    else idle.beat();
  idle.end();
  if (w.ltid == 0 && a.tier) a.tier->end_step(F.epoch);
}
// piece j of a mask's expert: true when this call took it
inline bool flow_take(std::atomic<uint64_t>* m, int j) {
  const uint64_t b = uint64_t(1) << (j & 63);
  std::atomic<uint64_t>& wd = m[j >> 6];
  if (wd.load(std::memory_order_relaxed) & b) return false;
  return !(wd.fetch_or(b, std::memory_order_acq_rel) & b);
}
// this thread's first own piece (read ahead) of [0, n) that nobody has taken, or -1
inline int flow_take_own(const WorkerCtx& w, std::atomic<uint64_t>* m, int base, int n) {
  const int L = w.lthreads;
  for (int j = ((w.ltid - base) % L + L) % L; j < n; j += L)
    if (flow_take(m, j)) return j;
  return -1;
}
// the next piece of [0, n) behind the cursor that nobody has taken, or -1
inline int flow_take_next(std::atomic<int>& cur, std::atomic<uint64_t>* m, int n) {
  while (cur.load(std::memory_order_relaxed) < n) {
    const int j = cur.fetch_add(1, std::memory_order_relaxed);
    if (j >= n) break;
    if (flow_take(m, j)) return j;
  }
  return -1;
}
bool flow_spec_take(WorkerCtx& w, const MoeCpuArgs& a, int ai, int j, int pb, int pe, FlowBufs& B);
// an up piece of an open expert; ddr: the experts read in place from the DDR tier / the others. A thread's own pieces
// first, then the experts nobody read ahead, then whatever is left.
bool flow_up_piece(WorkerCtx& w, const MoeCpuArgs& a, bool ddr, FlowBufs& B) {
  MoeFlow& F = *a.flow;
  const std::vector<int>& act = *a.active;
  for (int pass = 0; pass < 3; ++pass)
    for (int ai = 0; ai < F.nact; ++ai) {
      if (F.kind[ai] == 3 || (F.kind[ai] == 1) != ddr || F.up_n[ai] == 0) continue;
      if (pass < 2 && (F.up_own[ai] >= 0) != (pass == 0)) continue;
      std::atomic<int>& cur = F.up_cur[ai].v;
      if (cur.load(std::memory_order_relaxed) >= F.up_n[ai] || !F.up_open[ai].load(std::memory_order_acquire)) continue;
      std::atomic<uint64_t>* m = &F.up_mask[(size_t)ai * MoeFlow::kMaskW];
      const int j = pass == 0 ? flow_take_own(w, m, F.up_own[ai], F.up_n[ai]) : flow_take_next(cur, m, F.up_n[ai]);
      if (j < 0) continue;
      const int np = a.w1[act[ai]].part[w.node].npanels(), pb = j * F.up_pp[ai], pe = std::min(np, pb + F.up_pp[ai]);
      if (!flow_spec_take(w, a, ai, j, pb, pe, B)) up_expert_decode(a, w.node, act[ai], pb, pe, B.scratch, B.gbuf, B.ubuf);
      if (F.up_left[ai].fetch_sub(1, std::memory_order_acq_rel) == 1)  // the node's last piece: its h columns done
        F.sh->at(w.node, ai).store(F.epoch, std::memory_order_release);
      return true;
    }
  return false;
}
// piece j (panels [pb, pe)) of active expert ai through what moe_flow_spec made of it. False: nothing (the caller
// computes the piece). True: the rows computed ahead are in g_h / g_u (CEEPUQ) or h (pack experts: SwiGLU with the
// routing weight, as write_h), and the expert's other rows were computed here.
bool flow_spec_take(WorkerCtx& w, const MoeCpuArgs& a, int ai, int j, int pb, int pe, FlowBufs& B) {
  MoeFlow& F = *a.flow;
  const int k = F.spec_k[ai];
  if (k < 0 || j >= MoeFlow::kSpecPieces) return false;
  std::atomic<uint8_t>& st = F.spec_st[(size_t)k * MoeFlow::kSpecPieces + j];
  uint8_t z = 0;
  if (st.compare_exchange_strong(z, 3, std::memory_order_acq_rel)) return false;  // not started: the step's
  while (z == 1) cpu_relax(), z = st.load(std::memory_order_acquire);  // its owner computes it (one piece at most)
  const int ex = (*a.active)[ai], node = w.node, A = a.A;
  const PackedMat& W1 = a.w1[ex].part[node];
  const bool tq = is_ceepuq(W1);
  const int rows = (pe - pb) * 16, valid = (int)std::min<int64_t>(rows, W1.N - (int64_t)pb * 16);
  const int64_t col0 = a.w1[ex].row0[node] + (int64_t)pb * 16;
  const uint32_t mask = F.spec_rows[k];
  const size_t base = (size_t)k * MoeFlow::kSpecRows * F.spec_ld + (size_t)pb * 16;
  thread_local std::vector<int> miss;
  miss.clear();
  for (int code : (*a.tokens)[ex]) {
    const int t = code / (A + 1), slot = code % (A + 1);
    if (t >= MoeFlow::kSpecRows || !((mask >> t) & 1)) {
      miss.push_back(code);
      continue;
    }
    const size_t o = base + (size_t)__builtin_popcount(mask & ((1u << t) - 1)) * F.spec_ld;
    float* h = a.g_h + (size_t)code * a.I + col0;
    if (tq) {
      memcpy(h, F.spec_g + o, (size_t)rows * 4);
      memcpy(a.g_u + (size_t)code * a.I + col0, F.spec_u + o, (size_t)rows * 4);
    } else {
      const float wt = slot < A ? a.topw[t * A + slot] : (a.sgate ? a.sgate[t] : 1.f);
      swiglu_row(F.spec_g + o, F.spec_u + o, valid, a.swiglu_limit, wt, h);
    }
  }
  if (!miss.empty()) up_expert_decode(a, node, ex, pb, pe, B.scratch, B.gbuf, B.ubuf, &miss);
  return true;
}
// one unit of the up side in this thread's order: the DDR-first threads copy, then read in place, then take
// node-memory pieces; the others the node-memory pieces first
inline bool flow_up_unit(WorkerCtx& w, const MoeCpuArgs& a, bool ddr_first, FlowBufs& B) {
  if (ddr_first) return flow_copy_unit(a) || flow_up_piece(w, a, true, B) || flow_move_unit(a) || flow_up_piece(w, a, false, B);
  return flow_up_piece(w, a, false, B) || flow_copy_unit(a) || flow_up_piece(w, a, true, B);
}
inline bool flow_ddr_first(const WorkerCtx& w, const MoeFlow& F) { return w.ltid >= w.lthreads - F.stage_threads; }
}  // namespace

void moe_flow_up(WorkerCtx& w, const MoeCpuArgs& a) {
  ZoneScopedN("moe up");
  MoeFlow& F = *a.flow;
  w.prefetch_clear();
  // every up-side unit this thread can take now; the rest (copies in flight) in moe_flow_down
  thread_local FlowBufs B;
  const bool df = flow_ddr_first(w, F);
  while (flow_up_unit(w, a, df, B)) {
  }
}

// down side: (expert, chunk) units into the partial rows, merged per chunk in active order (MoeFlow); the up
// side's units keep their priority (an expert's w1 / w3 copies may complete while this thread is here)
static void flow_down_units(WorkerCtx& w, const MoeCpuArgs& a, int shared) {
  ZoneScopedN("moe down");
  MoeFlow& F = *a.flow;
  const std::vector<int>& act = *a.active;
  const int node = w.node, nn = w.nnodes, nact = F.nact, nch = F.nchunks;
  const uint64_t ep = F.epoch;
  const int64_t P2 = (a.dim + 15) / 16, np0 = P2 * node / nn, np1 = P2 * (node + 1) / nn;
  const int NP = (int)(np1 - np0), b0 = (int)(np0 / 8);
  const bool pre_shared = flow_pre_shared(a, shared);
  thread_local FlowBufs B;
  B.known.assign(nact, 0);  // active experts this thread has seen ready
  auto ready = [&](int ai) {
    if (B.known[ai]) return true;
    const uint8_t st = F.prep[ai].load(std::memory_order_acquire);
    if (st == 1) return false;
    if (st == 0) {
      const bool sh = pre_shared && act[ai] == shared;
      for (int n = 0; n < nn; ++n)
        if (!epoch_reached(sh ? F.sh->shared[n].v : F.sh->at(n, ai), ep)) return false;
      uint8_t z = 0;
      if (F.prep[ai].compare_exchange_strong(z, 1, std::memory_order_acq_rel)) {
        const bool tq = is_ceepuq(a.w2[act[ai]].part[node]);
        if (tq) flow_prep_blocks(a, ai, F);
        else flow_prep_expert(a, node, ai, F), F.prep[ai].store(2, std::memory_order_release);
        if (tq && F.prep[ai].load(std::memory_order_acquire) != 2) return false;  // (a helper's block is not done)
      } else if (z != 2) {
        return false;
      }
    }
    B.known[ai] = 1;
    return true;
  };
  // the chunk's units are all computed: its rows = the experts' rows in active order; a finished CEEPUQ block is
  // un-rotated
  auto finalize = [&](int ci) {
    const int b = ci * kMoeFlowChunk, e = std::min(NP, b + kMoeFlowChunk), rows = (e - b) * 16;
    const int64_t r0 = np0 * 16 + (int64_t)b * 16, rlim = std::min<int64_t>(rows, a.dim - r0);
    for (int t = 0; t < a.T; ++t) {
      memset(a.g_out + (size_t)t * a.dim + r0, 0, rlim * 4);
      if (F.ceepuq) memset(ceepuq_yp(a, np0 * 16, t, r0), 0, rlim * 4);
    }
    for (int ai = 0; ai < nact; ++ai) {
      const int ex = act[ai];
      const bool tq = is_ceepuq(a.w2[ex].part[node]);
      for (int code : (*a.tokens)[ex]) {
        const int t = code / (a.A + 1);
        float* yo = tq ? ceepuq_yp(a, np0 * 16, t, r0) : a.g_out + (size_t)t * a.dim + r0;
        const float* yi = F.part + (size_t)code * F.part_ld + (size_t)b * 16;
        for (int r = 0; r < rlim; ++r) yo[r] += yi[r];
      }
    }
    if (F.ceepuq) {
      const int blk = b / 8;
      if (F.blk_left[blk].fetch_sub(1, std::memory_order_acq_rel) == 1)
        for (int t = 0; t < a.T; ++t)
          ceepuq::unrotate_block(ceepuq_yp(a, np0 * 16, t, (int64_t)(b0 + blk) * ceepuq::kBlk), a.ceepuq->sh + (size_t)(b0 + blk) * ceepuq::kBlk,
                              a.g_out + (size_t)t * a.dim + (size_t)(b0 + blk) * ceepuq::kBlk, true);
    }
    F.chunks_left.v.fetch_sub(1, std::memory_order_acq_rel);
  };
  if (nact == 0) {  // nothing routed to this node's CPU threads: the rows are zero (the static split's memset)
    int b, e;
    WorkerCtx::split_range(NP, w.ltid, w.lthreads, b, e);
    const int64_t r0 = np0 * 16 + (int64_t)b * 16, rlim = std::min<int64_t>((int64_t)(e - b) * 16, a.dim - r0);
    if (e > b)
      for (int t = 0; t < a.T; ++t) memset(a.g_out + (size_t)t * a.dim + r0, 0, rlim * 4);
    flow_moves_finish(w, a);
    return;
  }
  // a down unit of a ready expert whose w2 may be read; ddr: the experts read in place from the DDR tier / the others
  auto down_unit = [&](bool ddr) {
    for (int pass = 0; pass < 3; ++pass)  // own chunks, the experts nobody read ahead, the rest (flow_up_piece)
      for (int ai = 0; ai < nact; ++ai) {
        if ((F.kind[ai] == 1) != ddr) continue;
        if (pass < 2 && (F.dn_own[ai] >= 0) != (pass == 0)) continue;
        std::atomic<int>& cur = F.dn_cur[ai].v;
        if (cur.load(std::memory_order_relaxed) >= nch || !F.w2_ok[ai].load(std::memory_order_acquire) || !ready(ai)) continue;
        std::atomic<uint64_t>* m = &F.dn_mask[(size_t)ai * MoeFlow::kMaskW];
        const int ci = pass == 0 ? flow_take_own(w, m, F.dn_own[ai], nch) : flow_take_next(cur, m, nch);
        if (ci < 0) continue;
        const int ex = act[ai];
        const int b = ci * kMoeFlowChunk, e = std::min(NP, b + kMoeFlowChunk), rows = (e - b) * 16;
        const std::vector<int>& toks = (*a.tokens)[ex];
        const int M = (int)toks.size();
        const bool tq = is_ceepuq(a.w2[ex].part[node]);
        float* y1 = M == 1 ? F.part + (size_t)toks[0] * F.part_ld + (size_t)b * 16 : nullptr;  // (no copy below)
        if (tq) down_expert_ceepuq(a, node, 1, F.toff.back(), ex, F.toff[ai], b, e, B.ybuf, y1);
        else down_expert_decode(a, node, ex, b, e, B.scratch, B.ybuf, F.hoff[ai], y1);
        for (int i = 0; i < M && !y1; ++i)
          memcpy(F.part + (size_t)toks[i] * F.part_ld + (size_t)b * 16, B.ybuf.data() + (size_t)i * rows, (size_t)rows * 4);
        if (F.chunk_left[ci].fetch_sub(1, std::memory_order_acq_rel) == 1) finalize(ci);
        return true;
      }
    return false;
  };
  // a thread with nothing else to do: the blocks left of a prepare that is running
  auto help_prep = [&] {
    for (int ai = 0; F.ceepuq && ai < nact; ++ai)
      if (F.prep[ai].load(std::memory_order_acquire) == 1 && is_ceepuq(a.w2[act[ai]].part[node]) && flow_prep_blocks(a, ai, F)) return true;
    return false;
  };
  const bool df = flow_ddr_first(w, F);
  FlowIdle idle{w};
  while (F.chunks_left.v.load(std::memory_order_acquire) > 0) {
    // DDR-first threads: copies, in-place DDR pieces and units, a demotion's copy, then the node-memory side; the
    // others: node-memory pieces and units, then the DDR side, a demotion's copy last
    const bool did = df ? flow_copy_unit(a) || flow_up_piece(w, a, true, B) || down_unit(true) || flow_move_unit(a) ||
                              flow_up_piece(w, a, false, B) || down_unit(false)
                        : flow_up_piece(w, a, false, B) || down_unit(false) || flow_copy_unit(a) || flow_up_piece(w, a, true, B) ||
                              down_unit(true) || flow_move_unit(a);
    if (did || help_prep()) idle.end();
    else idle.beat();
  }
  idle.end();
  flow_moves_finish(w, a);
}

void moe_flow_down(WorkerCtx& w, const MoeCpuArgs& a, int shared) { flow_down_units(w, a, shared); }

}  // namespace xeno
