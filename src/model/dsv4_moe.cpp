// DSV4: the FFN sub-layer: the router, the experts on the CPUs (model/moe_cpu.h) and on the GPU.
#include "model/dsv4_impl.h"

namespace xeno {

// the window ring after the attention: one thread per node writes its node's replica (node 0's records the entries it
// overwrites, for rollback)
void Dsv4Model::Impl::window_commit(int l, int pos, int T, int node) {
  if (L[l].dspark) return;  // drafter windows only hold main-model KV (drafter_ingest)
  const int W = c.window;
  uint8_t* win = S[l].win[node];
  int t0 = std::max(0, T - W);
  if (recording && node == 0) {
    LayerRecord& rc = rec[l];
    rc.ring_old.resize((size_t)(T - t0) * kKvEntryBytes);
    for (int t = t0; t < T; ++t)
      memcpy(rc.ring_old.data() + (size_t)(t - t0) * kKvEntryBytes, win + (size_t)((pos + t) % W) * kKvEntryBytes,
             kKvEntryBytes);
  }
  for (int t = t0; t < T; ++t)
    memcpy(win + (size_t)((pos + t) % W) * kKvEntryBytes, bufs.kve + (size_t)t * kKvEntryBytes, kKvEntryBytes);
}

// the node's view of layer l's MoE sub-layer (model/moe_cpu.h)
void Dsv4Model::Impl::moe_args(WorkerCtx& w, int l, int T, MoeCpuArgs& ma) {
  LayerW& lw = L[l];
  NodeScratch& s = ns[w.node];
  ma.T = T;
  ma.A = lw.n_act;
  ma.I = c.moe_inter;
  ma.dim = c.dim;
  ma.swiglu_limit = c.swiglu_limit;
  ma.w1 = lw.w1.data();
  ma.w3 = lw.w3.data();
  ma.w2 = lw.w2.data();
  ma.tokens = &s.exp_tokens;
  ma.active = &s.active_experts;
  ma.topw = s.topw;
  ma.act_x = &ax(w);
  ma.act_h = &s.act_h;
  if (lw.w2_one && T > kMoeDecodeT && bufs.hp_nthr[w.node] > w.lthreads) {
    NodeScratch& s0 = ns[bufs.hp_node0[w.node]];
    ma.act_hp = s0.act_hp_mem ? &s0.act_hp : &s0.act_h;
    ma.hp_tid = w.tid - bufs.hp_tid0[w.node];
    ma.hp_threads = bufs.hp_nthr[w.node];
  }
  XENO_CHECK(ma.act_hp || T <= kMoeDecodeT || !ns[bufs.hp_node0[w.node]].act_hp_mem,
             "layer {}: no h rows of the node's own for a chunk of {}", l, T);
  ma.g_h = bufs.h;
  ma.g_out = out_buf(w);
  ma.g_out_far = out_split() && hc.sock.size() == 2 ? hc.sock[1 - hc.of_node[w.node]].out : nullptr;
  ma.far_done = false;
  ma.off = &s.moe_off;
  ma.dyn = s.moe_dyn.get();  // zeroed by this node's routing thread before the barrier that precedes the experts
  ma.flow = s.moe_flow.get();
  ma.tier = tiers.node.empty() ? nullptr : tiers.node[w.node].get();
  ma.shared_cpu = !(gpu.moe && !gpu.on.empty() && gpu.on[l][c.n_experts]);
  ma.layer = l;
  ma.tier_tick = l == lo;
  if (!lw.ceepuq.empty()) {
    ma.ceepuq = &lw.ceepuq[w.node];
    ma.g_u = bufs.u;
    ma.ceepuq_x = &s.ceepuq_x;
    ma.ceepuq_h = &s.ceepuq_h;
    // one preparation of h' for all the nodes (prefill chunks): the routing above gives every node the same
    // active experts and token lists, and every node holds a slice of each CEEPUQ expert (ceepuq_col)
    if (w.nnodes > 1 && (int)cq.hn.size() == w.nnodes) ma.ceepuq_hn = cq.hn.data();
    ma.ceepuq_y = s.ceepuq_y;
    ma.ceepuq_ld = s.ceepuq_ld;
    if (gpu.exact_stream && gpu.xrows) {  // the GPU's exact experts of a prefill chunk (moe: s.gpu_stream), merged here
      ma.gx = &s.gpu_stream, ma.gx_r0 = &s.gpu_stream_r0, ma.gx_rows = gpu.xrows;
      ma.gx_ready = &Impl::exact_rows_ready, ma.gx_ctx = this;
    }
  }
}

// Routing and experts of a layer-step (ma: its moe_args). flow: the decode dataflow (moe_flow.h MoeFlow), which runs
// the gate itself; else the phased path after the gate's barrier. mix_late: the FFN's mixes are made here.
void Dsv4Model::Impl::moe(WorkerCtx& w, int l, int T, MoeCpuArgs& ma, bool flow, bool mix_late) {
  LayerW& lw = L[l];
  NodeScratch& s = ns[w.node];
  // E routed experts top-A of this layer (the drafter's differ), the shared expert in slot Es of every layer
  const int E = lw.n_exp, A = lw.n_act, Es = c.n_experts;
  if (flow) {
    // before the routing: this thread's gate panels and its share of x', then the shared expert's up projections
    // (every thread but the node's routing thread, which waits for all the nodes' gate rows)
    MoeFlow& F = *ma.flow;
    {
      const ColJob gj{&lw.gate, bufs.gate, c.n_experts};
      colpar_set(w, &gj, 1, ax(w));
    }
    moe_flow_gate_done(w, F);
    if (!lw.ceepuq.empty())
      moe_cpu_ceepuq_x(w, lw.ceepuq[w.node], xnp(w), T, c.dim, s.ceepuq_x, w.lthreads > 1 ? 1 : 0);
    moe_flow_x_done(w, F);
    if (w.ltid == 0)
      moe_flow_gate_wait(w, F);
    else
      moe_flow_pre_up(w, ma, Es);
  }
  // weights normalised when norm_topk_prob and k > 1, by Σ + 1e-20
  const bool wnorm = c.norm_topk_prob && A > 1;
  // ---- routing (node-redundant)
  // Decode / verify steps: node thread 0 routes while the node's other threads rotate the CEEPUQ input. Prefill
  // chunks: the node's threads split the tokens' selections (s.topi, s.topw: per token, the same values), then thread 0
  // builds the experts' token lists in token order — the lists of the serial loop — while the others rotate the input.
  const int32_t* forced = m->route_input ? m->route_input(l, T) : nullptr;  // validation only
  const bool route_par = T > kDecodeMaxT && w.lthreads > 1 && !m->on_gate;
  XENO_CHECK(A <= 64 && E <= kRouteMaxE && Es <= kRouteMaxE, "layer {}: {} experts top-{}, slot {}", l, E, A, Es);
  // token t's selection: s.topi [t][A], s.topw [t][A]
  auto route_tok = [&](int t) {
    // scores sc[e] = sqrt(softplus(gr[e] / temp)) (libm), selection by sc + bias. Only the selected experts' scores
    // are needed: route_topk (kernels/cpu/route.h) evaluates libm for the few experts a vector bound cannot rule out —
    // the same experts, order and scores as scoring all E.
    const float* gr = bufs.gate + (size_t)t * Es;  // colpar's row stride: n_experts
    const float* gbias = lw.gate_bias ? lw.gate_bias[w.node] : nullptr;
    const bool report = w.node == 0 && m->on_gate;  // validation: every biased score
    int32_t* ti = s.topi + t * A;
    float scs[64];  // sc of ti[0..A)
    if (forced) {
      for (int k = 0; k < A; ++k) {
        ti[k] = forced[(size_t)t * A + k];
        XENO_CHECK(ti[k] >= 0 && ti[k] < E, "route_input: layer {} token {} expert {} outside [0, {})", l, t, ti[k], E);
      }
    }
    if (report) {
      float sc[kRouteMaxE], biased[kRouteMaxE];
      route_scores_ref(gr, gbias, E, c.gate_temp, sc, biased);
      m->on_gate(l, t, biased, E);
      if (!forced) topk_indices(biased, E, A, ti);
      for (int k = 0; k < A; ++k) scs[k] = sc[ti[k]];
    } else if (forced) {
      for (int k = 0; k < A; ++k) scs[k] = route_score(gr[ti[k]], c.gate_temp);
    } else {
      route_topk(gr, gbias, E, A, c.gate_temp, ti, scs);
    }
    float sum = 0;
    for (int k = 0; k < A; ++k) sum += scs[k];
    sum += 1e-20f;  // Gate.forward: "not norm_eps, matches training"
    for (int k = 0; k < A; ++k) s.topw[t * A + k] = (wnorm ? scs[k] / sum : scs[k]) * c.route_scale;
  };
  if (route_par) {
    ZoneScopedN("routing");
    int tb, te;
    node_split(w, T, tb, te);
    for (int t = tb; t < te; ++t) route_tok(t);
    w.barrier_node();
  }
  if (w.ltid == 0) {
    ZoneScopedN("routing (lists)");
    // the token lists of the experts the last routing used, and a bitmap of this one's: a decode step routes a few of
    // the slots, and walking every list header twice would be most of what this thread does here
    for (int e : s.used_experts) s.exp_tokens[e].clear();
    s.used_experts.clear();
    s.active_experts.clear();
    uint64_t used[kRouteMaxE / 64 + 1] = {0};
    for (int t = 0; t < T; ++t) {
      if (!route_par) route_tok(t);
      const int32_t* ti = s.topi + t * A;
      for (int k = 0; k < A; ++k) {
        s.exp_tokens[ti[k]].push_back(t * (A + 1) + k);  // encoded (token, slot)
        used[ti[k] >> 6] |= uint64_t(1) << (ti[k] & 63);
      }
      s.exp_tokens[Es].push_back(t * (A + 1) + A);  // shared expert slot
      used[Es >> 6] |= uint64_t(1) << (Es & 63);
    }
    if (w.node == 0 && m->on_route) m->on_route(l, s.topi, A, T);
    const bool use_gpu = gpu.moe && !gpu.on.empty();
    // on the GPU in this forward: the experts chosen by gpu_follow take decode / verify steps only, and none before the
    // conversation's first choice — a prefill's result does not depend on what an earlier conversation left there
    auto ong = [&](int e) {
      return gpu.on[l][e] && !((T > kDecodeMaxT || follow.fresh) && e < Es && !gpu.dyn.empty() && gpu.dyn[l][e]);
    };
    // prefill: the routed experts with the most tokens, streamed to the GPU (the same choice on every node)
    std::vector<int>& strm = s.gpu_stream;
    strm.clear();
    const long ns_max = gpu.panel_stream ? GpuExperts::kGgufStream : GpuExperts::kExactStream,
               ns_min = gpu.panel_stream ? GpuExperts::kGgufStreamMin : GpuExperts::kExactStreamMin;
    if (use_gpu && (gpu.exact_stream || gpu.panel_stream) && T > kDecodeMaxT && !lw.dspark) {
      std::vector<std::pair<int, int>> cand, want;  // (-tokens, expert); want: as if every expert were pinned
      for (int wd = 0; wd <= (E - 1) >> 6; ++wd)
        for (uint64_t bits = used[wd]; bits; bits &= bits - 1) {
          const int e = wd * 64 + __builtin_ctzll(bits);
          if (e >= E || ong(e)) continue;
          const int nt = (int)s.exp_tokens[e].size();
          if (nt < ns_min) continue;
          if (gpu.exact_stream) {
            if (!streamable(lw, l, e)) continue;
            if (w.node == 0) want.push_back({-nt, e});
            if (!xpinned(l, e)) continue;
          } else if (!lw.w1[e].present || !wfmt_is_gguf(lin_fmt(lw.w1[e]))) {
            continue;
          }
          cand.push_back({-nt, e});
        }
      if (!want.empty()) {  // (node 0) the picks as if every expert were pinned: their heat, the pin set's hit rate
        const size_t kw = std::min<size_t>(want.size(), (size_t)ns_max);
        std::partial_sort(want.begin(), want.begin() + kw, want.end());
        gpu.picks += (long)kw;
        for (size_t i = 0; i < kw; ++i)
          gpu.pin_heat[l][want[i].second] += (float)-want[i].first, gpu.picks_pinned += xpinned(l, want[i].second);
      }
      const size_t k = std::min<size_t>(cand.size(), (size_t)ns_max);
      std::partial_sort(cand.begin(), cand.begin() + k, cand.end());
      size_t rows = 0;  // (CEEPUQ: what the host rows hold)
      for (size_t i = 0; i < k; ++i)
        if (!gpu.exact_stream || (rows += (size_t)-cand[i].first) <= (size_t)T_max)
          strm.push_back(cand[i].second);
        else
          rows -= (size_t)-cand[i].first;
      std::sort(strm.begin(), strm.end());
    }
    // the CPU adds the GPU's exact experts' rows into its own sum (MoeCpuArgs::gx)
    s.gpu_stream_r0.clear();
    for (size_t i = 0, r = 0; i < strm.size(); r += s.exp_tokens[strm[i]].size(), ++i)
      s.gpu_stream_r0.push_back((int)r);
    for (int wd = 0; wd <= Es >> 6; ++wd)  // ascending expert order, as a scan over every slot gives
      for (uint64_t bits = used[wd]; bits; bits &= bits - 1) {
        const int e = wd * 64 + __builtin_ctzll(bits);
        s.used_experts.push_back(e);
        if (!(use_gpu && ong(e)) && !std::binary_search(strm.begin(), strm.end(), e)) s.active_experts.push_back(e);
      }
    if (w.node == 0 && !lw.dspark && !follow.heat.empty()) {
      if (T > kDecodeMaxT) {
        for (int e : s.used_experts)
          if (e < Es) follow.heat[l][e] += (uint32_t)s.exp_tokens[e].size();
      } else if (follow.pend_dst && A <= GpuFollow::kPendA) {
        const int r0 = s.set ? follow.pend_r1 : 0;  // (the second row batch of a split or group step)
        if (r0 + T <= follow.pend_rows)
          memcpy(follow.pend_dst + ((size_t)l * GpuFollow::kPendRows * GpuFollow::kPendA + (size_t)r0 * A), s.topi,
                 (size_t)T * A * sizeof(int32_t));
      }
    }
    // a phased step's routing counts for the tiers (the dataflow counts its own in moe_flow_routed)
    if (!flow && !tiers.node.empty() && !lw.dspark)
      moe_tier_observe(*tiers.node[w.node], l, s.used_experts, s.exp_tokens, l == lo ? T : 0);
    s.moe_dyn->reset();  // before the node barrier below: the node's threads claim from 0
    // decode / verify steps: the routed experts' tasks open here — on node 0 before the GPU's lists and submit, which
    // the node's other threads (and every node's down projections) would otherwise wait behind
    if (flow) moe_flow_routed(w, ma, Es);
    if (w.node == 0) {
      gpu.job = false;
      if (use_gpu) {
        gpu.tok.clear();
        gpu.slot.clear();
        gpu.wt.clear();
        for (int e : s.used_experts) {  // (the experts with tokens, ascending: the order of a scan over every slot)
          if (!ong(e) && !std::binary_search(strm.begin(), strm.end(), e)) continue;
          for (int code : s.exp_tokens[e]) {
            int t = code / (A + 1), k = code % (A + 1);
            gpu.tok.push_back(t);
            gpu.slot.push_back(e);
            gpu.wt.push_back(k < A ? s.topw[t * A + k] : 1.f);
          }
        }
        gpu.sx.resize(strm.size());
        for (size_t i = 0; i < strm.size(); ++i) {  // the streamed experts' node-slice records
          GpuMoe::StreamExpert& x = gpu.sx[i];
          x = GpuMoe::StreamExpert{};
          x.slot = strm[i];
          const ColLinear* cl[3] = {&lw.w1[strm[i]], &lw.w3[strm[i]], &lw.w2[strm[i]]};
          for (int m2 = 0; m2 < 3; ++m2)
            for (int n = 0; n < nn; ++n) {
              const PackedMat& pm = cl[m2]->part[n];
              if (!pm.data || !pm.N) continue;
              XENO_CHECK((pm.fmt == WFmt::CEEPUQ || pm.fmt == WFmt::F4I || wfmt_is_gguf(pm.fmt)) &&
                             x.n[m2] < GpuMoe::kMaxSlices,
                         "layer {} expert {}: {} node slices", l, strm[i], wfmt_name(pm.fmt));
              if (pm.fmt == WFmt::CEEPUQ)
                x.r[m2][x.n[m2]++] = {pm.data, pm.bytes, (int)(cl[m2]->row0[n] / 16)};
              else if (pm.fmt == WFmt::F4I) {  // panels and metadata in one piece (f4i_streamable)
                x.fmt[m2] = (int)pm.fmt;
                x.r[m2][x.n[m2]++] = {pm.data, pm.bytes, (int)(cl[m2]->row0[n] / 16), pm.npanels()};
              } else {
                x.fmt[m2] = (int)pm.fmt;
                x.r[m2][x.n[m2]++] = {pm.data, pm.panel_bytes() * (size_t)pm.npanels(), (int)(cl[m2]->row0[n] / 16)};
              }
            }
        }
        if (!gpu.tok.empty()) {
          ZoneScopedN("gpu experts submit");
          if (!gpu.sx.empty()) {
            gpu.moe->submit(l, xnp(w), T, gpu.tok.data(), gpu.slot.data(), gpu.wt.data(), (int)gpu.tok.size(),
                            gpu.sx.data(), (int)gpu.sx.size());
            if (gpu.exact_stream) gpu.xrows_seq.store(gpu.moe->last_seq(), std::memory_order_release);
          } else
            gpu.moe->submit(l, xnp(w), T, gpu.tok.data(), gpu.slot.data(), gpu.wt.data(), (int)gpu.tok.size());
          gpu.job = true;
        }
      }
    }
  }
  if (flow) {
    // the routed experts' tasks (opened by node thread 0 in its routing above): every thread's left-over shared
    // tasks, the routed up tasks, and prepare / down / un-rotate until this node's output rows are complete. The FFN's
    // mixes (mix_late) on the node's second thread, which would wait for the routing here.
    if (mix_late && w.ltid == 1) hc_mixes(w, lw.hc_ffn_base[w.node], lw.hc_ffn_scale[w.node], T);
    {
      ZoneScopedN("moe up");
      moe_flow_wait(w, ma, Es);
      moe_flow_up(w, ma);
    }
    {
      ZoneScopedN("moe down");
      moe_flow_down(w, ma, Es);
    }
    w.barrier_all();                                // the MoE output gathered in the output rows
    if (w.ltid == 0 && ma.tier) ma.tier->submit();  // every node's DDR reads of the step are over (MoeTier)
    return;
  }
  // CEEPUQ layers: x' = H·(s_h ∘ xn) of the chunk for this node's CEEPUQ experts, on the threads that wait for the
  // routing thread above (moe_cpu.h)
  if (!lw.ceepuq.empty()) moe_cpu_ceepuq_x(w, lw.ceepuq[w.node], xnp(w), T, c.dim, s.ceepuq_x, w.lthreads > 1 ? 1 : 0);
  w.barrier_node();
  // ---- experts on this node's CPU threads (model/moe_cpu.h)
  {
    ZoneScopedN("moe up");
    moe_cpu_up(w, ma);
  }
  w.barrier_all();  // h gathered
  {
    ZoneScopedN("moe down");
    moe_cpu_prep_h(w, ma);  // ends with barrier_node
    moe_cpu_down(w, ma);
  }
  if (out_split() &&
      !ma.far_done) {  // a path that did not copy as it went: the node's columns (moe_cpu's split of dim)
    w.barrier_node();
    const int64_t P2 = (c.dim + 15) / 16, np0 = P2 * w.node / nn, np1 = P2 * (w.node + 1) / nn;
    out_mirror(w, T, np0 * 16, std::min<int64_t>(np1 * 16, c.dim) - np0 * 16);
  }
  w.barrier_all();  // the MoE output gathered in the output rows
}

}  // namespace xeno
