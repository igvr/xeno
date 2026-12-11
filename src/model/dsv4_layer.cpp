// DSV4: one layer on every worker of the pool job: the attention sub-layer, then the FFN.
#include "model/dsv4_impl.h"

namespace xeno {

// pre_in / pre_out (decode and verify steps, hc_finish's `premixed`): the attention input's pre-mix was made by the
// caller's last hc_post (the layer before, with nothing touching x_hc or the carry in between) / make the next
// layer's in this layer's last hc_post. The FFN's is made by the attention's hc_post in the same steps.
// kv_only (decoder row windows: rows whose output in this layer nothing reads): the rows only publish what later rows
// read of them — the window entry, and on a kv source the compressed positions and index keys. The stream (x_hc) is
// not written; the carried pre-mix of these rows is, and is dead with them.
void Dsv4Model::Impl::run_layer(WorkerCtx& w, int l, int pos, int T, bool pre_in, bool pre_out, bool kv_only) {
  ZoneScopedN("layer");
  ZoneValue(l);
  const bool gon = gattn_on(l);
  // Only steps whose hc_finish splits by dims fuse: hc_post's owner of a dim is then the thread that normalises and
  // prepares it. A chunk's hc_finish splits by tokens; the pre-mix made by the dims' owners would be read back by the
  // tokens' owners from the node's other caches.
  const bool fuse = !hc.own && hc_rowsplit(w, T);  // a stream owned by token: the owner pre-mixes its rows whole
  pre_in = pre_in && fuse;
  pre_out = pre_out && fuse;
  LayerW& lw = L[l];
  NodeScratch& s = ns[w.node];
  const int D = c.head_dim, R = c.rope_dim;
  if (kv_only) {
    XENO_CHECK(!recording && !lw.dspark && !pre_in, "run_layer: layer {} has no rows that only publish KV", l);
    if (!gon) {  // (the GPU's matrices: nothing here reads them)
      colpar_hint(w, lw.wkv, false, false, T);
      if (lw.ratio) {
        colpar_hint(w, lw.c_wkv, false, true, T);
        colpar_hint(w, lw.c_wgate, false, true, T);
      }
    }
    if (hc.own) {
      hc_pre_own(w, lw.hc_attn_fn, lw.hc_attn_base[w.node], lw.hc_attn_scale[w.node], lw.attn_norm[w.node], T,
                 lw.f_attn, -1, -1, gon);
      w.barrier_all();
    } else {
      hc_partial(w, lw.hc_attn_fn, T);
      w.barrier_all();
      hc_finish(w, lw.hc_attn_base[w.node], lw.hc_attn_scale[w.node], lw.attn_norm[w.node], T, lw.f_attn, false, true,
                gon);
      w.barrier_node();
    }
    if (gon) {
      gattn_sublayer(w, l, pos, T, true);
      return;
    }
    colpar(w, lw.wkv, ax(w), bufs.kv, D);
    if (lw.ratio) {  // kv sources only (absent matrices are skipped by colpar)
      colpar(w, lw.c_wkv, ax(w), bufs.ckv, D);
      colpar(w, lw.c_wgate, ax(w), bufs.csc, D);
    }
    w.barrier_all();
    // the state update of the rows: a chunk's split over all workers, else the state thread alone (every worker is at
    // the barrier below: no q path to keep clear of, no key rows to share — Comp41Coop parts 0)
    const bool st_thread = w.tid == w.nthreads - 1;
    if (st_thread) c41co.parts = 0;
    if (T > kDecodeMaxT)
      state_update_par(w, l, pos, T);
    else if (st_thread)
      layer_state_update(l, pos, T);
    w.barrier_all();  // bufs.kve complete
    if (w.ltid == 0) window_commit(l, pos, T, w.node);
    return;  // the caller's next barrier comes before anything reads the ring
  }
  // The layer state update runs in parallel with the q path. Prefill chunks: split over all workers
  // (state_update_par), before their share of the q path. Decode / verify steps: on the last worker, which takes no
  // part in the q path (excl) and updates the state while the others compute q_b — its node barriers are the only
  // ones it must keep in step with.
  const bool par_state = T > kDecodeMaxT && !recording;
  const bool excl = !par_state;
  const bool st_thread = w.tid == w.nthreads - 1;
  // ===== attention sub-layer
  // barrier prefetch (colpar_hint): the q_a / kv / compressor projections behind the barriers before them (a layer
  // whose attention the GPU runs has no such phase: its matrices are the GPU's)
  if (!gon) {
    colpar_hint(w, lw.wq_a, false, false, T);
    colpar_hint(w, lw.wkv, false, true, T);
    if (lw.ratio) {
      colpar_hint(w, lw.c_wkv, false, true, T);
      colpar_hint(w, lw.c_wgate, false, true, T);
      if (has_indexer(l)) colpar_hint(w, lw.i_wproj, false, true, T);
    }
  }
  // A GPU call's rows are the node's normalised pre-mix, which depends on the carried mix alone: they go to the GPU
  // first, and this sub-layer's mixes (every worker's partials, a global barrier, their reduction) are made while it
  // computes. Nothing reads them before the wait (the routing predicted there, then the residual update).
  const bool mix_late = !hc.own && gon && ahead_rowsplit(T);  // (every node: it adds a global barrier)
  if (hc.own) {
    hc_pre_own(w, lw.hc_attn_fn, lw.hc_attn_base[w.node], lw.hc_attn_scale[w.node], lw.attn_norm[w.node], T, lw.f_attn,
               -1, -1, gon);
    w.barrier_all();
  } else if (mix_late) {
    // every node has read the FFN's output rows (its last hc_post): the call writes its own into the same rows
    hc_in_barrier(w, T, pre_in, true);
    hc_finish(w, lw.hc_attn_base[w.node], lw.hc_attn_scale[w.node], lw.attn_norm[w.node], T, lw.f_attn, pre_in, false,
              true);
    w.barrier_node();
  } else {
    hc_partial(w, lw.hc_attn_fn, T);
    hc_in_barrier(w, T, pre_in, gon);
    hc_finish(w, lw.hc_attn_base[w.node], lw.hc_attn_scale[w.node], lw.attn_norm[w.node], T, lw.f_attn, pre_in, true,
              gon);
    w.barrier_node();
  }
  if (gon) {  // the attention sub-layer on the GPU, then the phased path's tail from wo_b's output on
    const uint64_t want = gattn_submit(w, l, pos, T, false);
    if (gattn.chain && l < hi && gattn_on(l + 1)) gattn_ahead(w, l + 1, pos, T);  // the next call: the next layer
    if (mix_late) attn_mixes_late(w, lw, T);
    gattn_finish(w, l, pos, T, want, fuse, pre_out);
    return;
  }
  {
    // the compressor exists on kv sources only (ratio 1: no gate) — absent matrices are skipped
    const ColJob jobs[5] = {
        {&lw.wq_a, bufs.qa, c.q_lora},
        {&lw.wkv, bufs.kv, D},
        {lw.ratio ? &lw.c_wkv : nullptr, ckv_rows(l, T), D},
        {lw.ratio ? &lw.c_wgate : nullptr, csc_rows(l, T), D},
        {lw.ratio && has_indexer(l) ? &lw.i_wproj : nullptr, bufs.iw, c.index_heads}};  // index source
    colpar_set(w, jobs, 5, ax(w));
  }
  // q_b (and the indexer's) behind the "kv ready" global barrier and the q_norm node barrier
  colpar_hint(w, lw.wq_b, excl, false, T);
  if (has_indexer(l)) colpar_hint(w, lw.i_wq_b, excl, true, T);
  w.barrier_all();
  // kv source with positions completing in this decode / verify step: the state node's workers project their
  // index keys (Comp41Coop) — all of the node's workers but the state thread
  const int c41_n = owns_comp(l) && excl ? (int)((pos + T) / lw.ratio - pos / lw.ratio) : 0;
  const int c41_parts = c41_n > 0 ? pool.node_threads(st_node) - 1 : 0;
  if (st_thread) c41co.parts = c41_parts;  // before the state update runs
  auto state_update = [&] {
    if (par_state)
      state_update_par(w, l, pos, T);
    else
      layer_state_update(l, pos, T);
  };
  if (par_state || (!excl && st_thread)) state_update();
  // q_norm (node-redundant) and its activations, the same items per thread (no barrier between)
  norm_prep(w, s.act_qr, bufs.qa, lw.q_norm[w.node], s.qr, c.q_lora, T, lw.f_qr, excl);
  w.barrier_node();
  if (excl && st_thread) state_update();
  colpar(w, lw.wq_b, s.act_qr, bufs.q, (int64_t)c.n_heads * D, excl);
  if (has_indexer(l)) colpar(w, lw.i_wq_b, s.act_qr, bufs.iq, (int64_t)c.index_heads * c.index_dim, excl);
  if (c41_parts > 0 && w.node == st_node && !st_thread) comp41_coop_rows(l, w.ltid, c41_parts);
  // wo_a behind every barrier from here to the attention output (q post, selection, attention: its whole per-thread
  // slice)
  colpar_hint(w, lw.wo_a, false, false, T);
  w.barrier_node();
  // per-head q post-processing for this node's heads (and indexer heads)
  {
    ZoneScopedN("q post");
    int b, e;
    node_split_x(w, T * hpn, b, e, excl);
    for (int idx = b; idx < e; ++idx) {
      int t = idx / hpn, h = w.node * hpn + idx % hpn;
      float* qh = bufs.q + ((size_t)t * c.n_heads + h) * D;
      rope_interleaved(qh + D - R, rope_at(lw, pos + t), R, false);
    }
    if (has_indexer(l)) {
      int ihpn = c.index_heads / nn;
      node_split_x(w, T * ihpn, b, e, excl);
      for (int idx = b; idx < e; ++idx) {
        int t = idx / ihpn, h = w.node * ihpn + idx % ihpn;
        float* qh = bufs.iq + ((size_t)t * c.index_heads + h) * c.index_dim;
        rope_interleaved(qh + c.index_dim - R, rope_at(lw, pos + t), R, false);
        fp4_quant_sim(qh, c.index_dim, 32);
        const size_t qi = (size_t)t * c.index_heads + h;
        // the bf16 indexer's query row in bf16 (exact) into the shared buffer here, complete for every node after
        // the "q ready" global barrier
        if (bufs.iq16)
          idx_queries_bf16(qh, 1, bufs.iq16 + qi * c.index_dim);
        else
          fp4_to_i8(qh, c.index_dim, bufs.iq8 + qi * c.index_dim, bufs.iqs + qi * (c.index_dim / 32),
                    bufs.iqsum + qi * (c.index_dim / 32));
      }
      // the head weights' scaling, once (nobody else reads bufs.iw before the barrier)
      if (w.tid == 0)
        for (int t = 0; t < T; ++t)
          for (int h = 0; h < c.index_heads; ++h)
            bufs.iw[(size_t)t * c.index_heads + h] *=
                (1.f / std::sqrt((float)c.index_dim)) * (1.f / std::sqrt((float)c.index_heads));
    }
  }
  const bool oflow_step = oflow_on(lw, T);
  if (oflow_step && w.ltid == 0) oflow_reset(w, lw, T);
  w.barrier_all();       // state updated, q ready
  if (has_indexer(l)) {  // the layers after an index source reuse its bufs.sel / bufs.nsel (attention_entries)
    indexer_select(w, l, pos, T);
    w.barrier_all();
    if (m->on_topk && w.tid == 0)  // read-only beside attention's readers
      m->on_topk(l, bufs.sel, bufs.nsel, c.window + std::max<int>(c.index_topk, (int)(max_seq / 128) + 2), T);
  }
  if (oflow_step) {
    oflow_run(w, l, pos, T);
    if (w.tid == 0 && !tiers.node.empty()) tiers.node[0]->sync_flags();
    colpar_hint(w, lw.gate, false, false, T);
  } else {
    attention(w, l, pos, T);
    w.barrier_node();  // this node's heads are done (wo_a reads only them)
    // wo_a for this node's group, after act_quant(o, 32) per (token, head): the 32-blocks are column-local, so each
    // thread quantises the columns it prepares in place just before converting them (prep's quant_block)
    prep(w, s.act_o, s.o_grp, (int64_t)hpn * D, T, lw.f_o, false, o_act_quant ? 32 : 0);
    w.barrier_node();
    colpar(w, lw.wo_a, s.act_o, bufs.ol, (int64_t)c.o_groups * c.o_lora);
    colpar_hint(w, lw.wo_b, false, false, T);  // behind the "o_lora ready" global barrier and its prep's node barrier
    w.barrier_all();
    // every node has finished attention: the window ring may change now (nothing reads it before the next step)
    if (w.ltid == 0) window_commit(l, pos, T, w.node);
    prep(w, s.act_ol, bufs.ol, (int64_t)c.o_groups * c.o_lora, T, lw.f_ol);
    w.barrier_node();
    colpar(w, lw.wo_b, s.act_ol, out_buf(w), c.dim);
    // the router behind the FFN's hc barriers (the experts themselves are known only after it: moe_cpu hints w2)
    colpar_hint(w, lw.gate, false, false, T);
    if (out_split()) {  // the node's columns to the other sockets' copies; they are complete behind a node barrier
      w.barrier_node();
      out_mirror(w, T, lw.wo_b.row0[w.node], lw.wo_b.part[w.node].N);
    }
    w.barrier_all();
    hc_post(w, out_buf(w), T, nullptr,
            fuse);  // no node barrier: each thread's hc_partial reads only the dims it posted
    // ===== FFN sub-layer
    if (!hc.own) hc_partial(w, lw.hc_ffn_fn, T);  // owned by token: with the mixes, behind hc_post on the same rows
    // the experts' tier flags (ColLinear::ddr) follow the moves booked since the last sub-layer: written here, before
    // the global barrier every reader of this sub-layer is behind (nothing reads them in the attention sub-layer)
    if (w.tid == 0 && !tiers.node.empty()) tiers.node[0]->sync_flags();
    if (!hc.own)
      hc_in_barrier(w, T, fuse, false);  // owned by token: the barrier that publishes the FFN input below is global
    const Fmts ffn_f = ffn_fmts(lw, T);
    if (hc.own)
      hc_pre_own(w, lw.hc_ffn_fn, lw.hc_ffn_base[w.node], lw.hc_ffn_scale[w.node], lw.ffn_norm[w.node], T, ffn_f);
    else
      hc_finish(w, lw.hc_ffn_base[w.node], lw.hc_ffn_scale[w.node], lw.ffn_norm[w.node], T, ffn_f, fuse);
  }
  run_ffn(w, l, pos, T, oflow_step, pre_out);
}

// The attention sub-layer's mixes behind its GPU call (run_layer's mix_late, the two-batch steps' submits): every
// worker's partials, a global barrier, each node's reduction. The next writer of the partial records is behind a
// global barrier (gattn_finish's before its hc_partial), which every node reaches after its reduction.
void Dsv4Model::Impl::attn_mixes_late(WorkerCtx& w, LayerW& lw, int T) {
  ZoneScopedN("hc mixes (attention, late)");
  hc_partial(w, lw.hc_attn_fn, T);
  w.barrier_all();
  if (w.ltid == 0) hc_mixes(w, lw.hc_attn_base[w.node], lw.hc_attn_scale[w.node], T);
  w.barrier_node();
}

// The FFN sub-layer, from the barrier that publishes its input: gate, routing, experts, the residual update.
// mix_late: the sub-layer's mixes are still to be made (gattn_finish): moe makes them. pre: this layer-step's moe_args.
void Dsv4Model::Impl::run_ffn(WorkerCtx& w, int l, int pos, int T, bool oflow_step, bool pre_out, bool mix_late,
                              MoeCpuArgs* pre) {
  ZoneScopedN("ffn");
  LayerW& lw = L[l];
  MoeCpuArgs own;
  if (!pre) moe_args(w, l, T, own);
  MoeCpuArgs& ma = pre ? *pre : own;
  // decode / verify steps: gate, routing and experts as one task graph per node (moe_flow.h MoeFlow) — moe() runs
  // the gate itself; node thread 0 opens the step before the barrier that publishes the FFN input
  const bool flow = moe_flow_step(T);
  if (flow && w.ltid == 0) moe_flow_pre(w, ma, c.n_experts);
  hc_sync(w);
  if (w.node == 0 && w.ltid == 0 && gpu.moe) {  // what the GPU reads when this FFN's experts are done: the next
    const int ln = l < hi ? l + 1 : lo;         // attention call's matrices (after the last layer: the next step's)
    gpu.tail_layer.store(gattn.chain && gattn_on(ln) ? ln : -1, std::memory_order_release);
  }
  // the GPU starts the shared expert as soon as the FFN's input is there (the routed ones follow the routing)
  if (w.node == 0 && w.ltid == 0 && gpu.moe && !gpu.on.empty() && gpu.on[l][c.n_experts] && T <= GpuMoe::kMaxExactTok)
    gpu.moe->submit_pre(l, xnp(w), T, c.n_experts);
  if (oflow_step && w.ltid == 0) window_commit(l, pos, T, w.node);  // every node has finished attention
  if (!flow) {
    {
      const ColJob gj{&lw.gate, bufs.gate, c.n_experts};
      colpar_set(w, &gj, 1, ax(w));
    }
    w.barrier_all();
  }
  XENO_CHECK(!mix_late || flow, "run_ffn: mixes made inside the FFN need its dataflow");
  moe(w, l, T, ma, flow, mix_late);
  const float* gy = nullptr;
  if (gpu.job) {  // published by node 0's routing thread before the MoE barriers
    {
      ZoneScopedN("wait: gpu experts");
      if (!gpu.moe->ready()) amx_release();
      while (!gpu.moe->ready()) _mm_pause();
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    gy = gpu.moe->result();
    if (gpu.res[1] && gpu.node_sock[w.node] == 1)
      if (const float* m = gpu.moe->result_mirror()) gy = m;
  }
  // the pre-mix made here is the next layer's attention input: when the GPU runs that, worker 0's node alone reads it
  hc_post(w, out_buf(w), T, gy, pre_out && !(w.node != 0 && l < hi && gattn_on(l + 1)));
  // no trailing node barrier: the next layer's hc_partial needs none (hc_split); every other reader of x_hc
  // (head norm, DSpark hidden, on_layer) is preceded by run_layer_end
}

}  // namespace xeno
