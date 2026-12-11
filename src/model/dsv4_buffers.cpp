// DSV4: activation buffers, the KV caches, reset.
#include "model/dsv4_impl.h"

namespace xeno {

// The largest KV capacity (tokens) whose caches fit every node's available memory after the weights (90 %, capped at
// max_position_embeddings, a multiple of 4096): bytes per token = Σ over the kv sources of (288 + 68) / ratio (only the
// kv sources own caches).
int64_t Dsv4Model::Impl::auto_max_seq() {
  double per_tok = 0;
  for (int l = lo; l <= hi; ++l)
    if (owns_comp(l)) per_tok += (double)(kKv41CompBytes + kIdxGroupBytes / kIdxGroup) / L[l].ratio;
  size_t avail = (size_t)-1;
  for (int n = 0; n < nn; ++n) {  // CEEPUQ experts are placed after the buffers: leave their node-memory bytes
    const size_t fr = node_free_bytes(n), tq = ceepuq_node_pending(n);
    avail = std::min(avail, fr == (size_t)-1 ? fr : fr - std::min(fr, tq));
  }
  int64_t ms = c.max_positions;
  if (avail != (size_t)-1 && per_tok > 0) {
    const double usable = std::max(0.0, ((double)avail - (512.0 * (1 << 20))) * 0.9) * nn;
    ms = std::min<int64_t>(ms, (int64_t)(usable / per_tok));
  }
  ms = std::max<int64_t>(4096, ms / 4096 * 4096);
  spdlog::info("max_seq auto: {} tokens (KV {:.2f} KB/token over {} nodes)", (long long)ms, per_tok / 1024, nn);
  return ms;
}

void Dsv4Model::Impl::alloc_buffers() {
  ZoneScoped;
  const int T = T_max;
  o_share_slices();
  bufs.arena = NodeArena(kArenaInterleaved, size_t(16) << 20);  // blocks of whole 8 × 2 MiB node rounds
  head.w = col("head");
  head.norm = f32("norm");
  // the last FFN's pre-mix collapses the copies for the head (Transformer.forward): no hc_head_* (DeepSeek-V4's)
  XENO_CHECK(!pack.has("hc_head_fn"),
             "hc_head_fn in the pack: a DeepSeek-V4 pack (xeno runs DeepSeek-V4.1-Flash only)");
  auto A = [&](size_t n) { return (float*)bufs.arena.alloc(n * 4, 64); };
  // rows of the decode / verify steps (the buffers only they use), of the main hidden kept for drafter_ingest
  const int Td = std::min(T, kDecodeMaxT);
  drafter.mh_rows = std::min(T, std::max(c.window, kDecodeMaxT));
  // Rows of the CPUs' attention sub-layer. With the main layers' attention on the GPU it is the drafter's blocks' and
  // the CPUs' share of a decode / verify step's o path; the kv rows also hold a drafter ingest's. The compressor and
  // the indexer are main layers' alone, and so are the compressed cache's selections and candidate masks (further
  // down): not allocated then.
  const int Ta = gattn.want ? std::min(T, std::max(kDecodeMaxT, c.dspark_block)) : T;
  const int Tkv = gattn.want ? std::max(drafter.mh_rows, Ta) : T;
  PhaseBufs gp;  // shared phase buffers (PhaseBufs): attention q / indexer queries / o_lora, MoE h, Engram wkv output
  gp.arr(0, (size_t)Ta * c.q_lora, bufs.qa);
  bufs.kv = A((size_t)Tkv * c.head_dim);
  bufs.kve = (uint8_t*)bufs.arena.alloc((size_t)Tkv * kKvEntryBytes, 64);
  gp.arr(0, (size_t)Ta * c.n_heads * c.head_dim, bufs.q);
  gp.arr(0, (size_t)Ta * c.o_groups * c.o_lora, bufs.ol);
  if (!gattn.want) {
    bufs.ckv = A((size_t)T * c.head_dim);
    bufs.csc = A((size_t)T * c.head_dim);
    bufs.iw = A((size_t)T * c.index_heads);
    gp.arr(0, (size_t)T * c.index_heads * c.index_dim, bufs.iq);
    if (indexer.bf16) {  // the bf16 indexer scores the queries' bf16 rows, the VNNI one their int8 form
      gp.arr(0, (size_t)T * c.index_heads * c.index_dim, bufs.iq16);
    } else {
      gp.arr(0, (size_t)T * c.index_heads * c.index_dim, bufs.iq8);
      gp.arr(0, (size_t)T * c.index_heads * (c.index_dim / 32), bufs.iqs);
      gp.arr(0, (size_t)T * c.index_heads * (c.index_dim / 32), bufs.iqsum);
    }
  }
  bufs.out = A((size_t)T * c.dim);
  bufs.gate = A((size_t)T * c.n_experts);
  gp.arr(1, (size_t)T * (c.n_active + 1) * c.moe_inter, bufs.h);
  if (cq.bufs) gp.arr(1, (size_t)T * (c.n_active + 1) * c.moe_inter, bufs.u);
  if (eng.mask) gp.arr(2, (size_t)T * (c.hc_mult + 1) * c.dim, eng.kv);
  gp.place(bufs.arena);
  hc.part = A((size_t)std::min(T, kDecodeMaxT) * pool.nthreads() * hc.part_ld);  // (hc_partial: node replicas only)
  if (!gattn.want) {
    bufs.sel = (int32_t*)bufs.arena.alloc((size_t)T * max_sel() * 4, 64);
    bufs.nsel = (int32_t*)bufs.arena.alloc((size_t)T * 4, 64);
  }
  if (!gattn.want && c.candidate_source_layer >= lo && c.candidate_source_layer <= hi) {
    // DSV4.1 candidate masks of the step's tokens: one bit per block of candidate_block_size positions of the
    // candidate source's compressed index (16 KB per token at 1M positions), + the per-token "every reachable block"
    // flag that lets the masked layers skip the mask
    const int64_t nb = max_seq / L[c.candidate_source_layer].ratio / c.candidate_block_size + 2;
    indexer.cm_words = nb / 32 + 1;
    indexer.cmask = (uint32_t*)bufs.arena.alloc((size_t)T * indexer.cm_words * 4, 64);
    indexer.call = (uint8_t*)bufs.arena.alloc((size_t)T, 64);
  }
  drafter.logits =
      A((size_t)std::max(1, c.dspark_block) * c.vocab);  // drafter logits (the main head writes the caller's)
  drafter.bias = A((size_t)c.vocab);
  drafter.vpar.init(pool.nthreads());
  int ntar = std::max<int>(1, (int)c.dspark_target_layers.size());
  drafter.mainh = A((size_t)drafter.mh_rows * ntar * c.dim);
  drafter.dx = A((size_t)std::max(1, c.dspark_block) * c.dim);
  drafter.target_slot.assign(c.n_layers, -1);
  for (size_t i = 0; i < c.dspark_target_layers.size(); ++i)
    if (c.dspark_target_layers[i] < c.n_layers) drafter.target_slot[c.dspark_target_layers[i]] = (int)i;
  // representations each Act is prepared in: q_norm / attention outputs / DSpark main hidden feed FP8 (E8S) matrices
  // → bf16; h: the experts' w2 formats (+ bf16 for the large-M path); x: everything (dense, gate, experts, head)
  const unsigned kBf16 = 1u << (int)ActKind::BF16;
  unsigned h_kinds = kBf16;
  for (int l : active_layers())
    for (int e = 0; e <= c.n_experts; ++e) {
      const LayerW& lw = L[l];
      if (lw.w2[e].present && !ceepuq_replaces(l, e))  // CEEPUQ (placed after the buffers): ceepuq_h (moe_cpu.h)
        for (const PackedMat& pm : lw.w2[e].part)
          if (pm.fmt != WFmt::CEEPUQ) h_kinds |= 1u << (int)act_kind(pm.fmt);
      if (!lw.gpu_only.empty() && lw.gpu_only[e][1].data) h_kinds |= 1u << (int)act_kind(lw.gpu_only[e][1].fmt);
    }
  {
    const Topology& tp = topology();
    auto sock = [&](int n) { return n < (int)tp.nodes.size() ? tp.nodes[n].socket : 0; };
    bufs.hp_node0.assign(nn, 0), bufs.hp_tid0.assign(nn, 0), bufs.hp_nthr.assign(nn, 0);
    for (int n = 0; n < nn; ++n) {
      int n0 = n;
      while (n0 > 0 && sock(n0 - 1) == sock(n)) --n0;
      bufs.hp_node0[n] = n0, bufs.hp_tid0[n] = pool.node_first_tid(n0);
      for (int k = n0; k < nn && sock(k) == sock(n); ++k) bufs.hp_nthr[n] += pool.node_threads(k);
    }
  }
  // A prefill chunk's h rows are made once per socket (moe_args): their Act is one of the socket's, over its nodes'
  // memory, and a node's own holds a decode / verify step's rows. A layer with an expert whose w2 has several formats,
  // or a socket of one node, needs every row on each node.
  const int hrows_d = Td * (c.n_active + 1);
  bool h_socket = T > kMoeDecodeT;
  for (int n = 0; n < nn; ++n) h_socket &= bufs.hp_nthr[n] > pool.node_threads(n);
  any_f4i = false;
  pack.for_each([&](const PackTensorInfo& ti) { any_f4i |= ti.packed && !ti.dropped && ti.fmt == WFmt::F4I; });
  for (int l : active_layers())
    for (int e = 0; e <= c.n_experts; ++e) {
      const ColLinear& m = L[l].w2[e];
      if (!m.present || ceepuq_replaces(l, e)) continue;  // (CEEPUQ: one format on every node)
      int f = -1;
      for (const PackedMat& pm : m.part)
        if (pm.N > 0) h_socket &= f < 0 || f == (int)pm.fmt, f = (int)pm.fmt;
    }
  // q_norm output / o / o_lora / main hidden: bf16 (+ what a layer's consumers read: LayerW::f_qr ...)
  unsigned qr_kinds = kBf16, o_kinds = kBf16, ol_kinds = kBf16;
  for (const LayerW& lw : L) {
    qr_kinds |= lw.f_qr.kinds();
    o_kinds |= lw.f_o.kinds();
    ol_kinds |= lw.f_ol.kinds();
  }
  // act_x (the sub-layer input xn in every representation its consumers read): int8 + bf16 for all, int16 only
  // with a Q5K / Q6K / Q8B consumer on the high-precision path; fp32 is xn itself (an alias: act_prepare copies
  // nothing); F4I scale tables for the decode / verify rows only, and only if the pack holds an F4I matrix (gemv.h
  // act_bind tab_rows). A kind some consumer needs and this misses is fatal in act_prepare (never silent).
  drafter.i8 = n_draft > 0 && g_q8_hp;
  if (drafter.i8) g_act_i8_beside_i16 = true;
  unsigned x_kinds = (1u << (int)ActKind::I8) | kBf16 | (1u << (int)act_kind(head_fmt())) | drafter.f_mx.kinds();
  if (head_q8_wanted()) x_kinds |= 1u << (int)ActKind::I16;  // the head's int8 copy (head_q8_fit): Q8B, int16 rows
  if (ffn_i16) x_kinds |= 1u << (int)ActKind::I16;
  for (int l : active_layers()) x_kinds |= L[l].f_attn.kinds();
  const bool x_alias = c.dim % kChunk == 0;
  if (x_alias)
    x_kinds &= ~(1u << (int)ActKind::F32);
  else
    x_kinds |= 1u << (int)ActKind::F32;
  hc.x_kinds = x_kinds, hc.x_alias = x_alias;
  ns.resize(nn);
  cq.hn.resize(nn);
  for (int n = 0; n < nn; ++n) cq.hn[n] = &ns[n].ceepuq_h;
  claims.cur.reset(new PadU64[pool.nthreads()]);
  claims.base.reset(new PadU64[pool.nthreads()]);
  of.node.resize(nn);
  for (auto& f : of.node) f = std::make_unique<OFlow>();
  of.hc.reset(new PadI32[nn]);
  hc_free_init();
  for (int n = 0; n < nn; ++n) {
    NodeScratch& s = ns[n];
    s.arena = NodeArena(n, size_t(8) << 20);  // 8 MiB chunks: ≤ ~8 MiB idle per node
    auto bind = [&](Act& a, int M, int64_t K, unsigned kinds = 0xF, int tabs = -1) {
      if (!any_f4i) tabs = 0;
      act_bind(a, s.arena.alloc(act_scratch_bytes(M, K, kinds, tabs), 64), M, K, kinds, tabs);
    };
    // phase buffers of the node (PhaseBufs): 0 attention, 1 MoE, 2 Engram
    PhaseBufs np;
    auto pbind = [&](int ph, Act& a, int M, int64_t K, unsigned kinds, int tabs = -1) {
      if (!any_f4i) tabs = 0;
      np.add(ph, act_scratch_bytes(M, K, kinds, tabs),
             [&a, M, K, kinds, tabs](void* m) { act_bind(a, m, M, K, kinds, tabs); });
    };
    bind(s.act_x, T, c.dim, x_kinds, Td);
    pbind(0, s.act_qr, Ta, c.q_lora, qr_kinds);
    pbind(0, s.act_o, Ta, (int64_t)hpn * c.head_dim, o_kinds);
    pbind(0, s.act_ol, Ta, (int64_t)c.o_groups * c.o_lora, ol_kinds);
    // F4I tables for the rows of a decode / verify step; a prefill chunk's rows are views per expert (act_rows)
    pbind(1, s.act_h, h_socket ? hrows_d : T * (c.n_active + 1), c.moe_inter, h_kinds, hrows_d);
    bind(s.act_mh, drafter.mh_rows, (int64_t)std::max<int>(1, (int)c.dspark_target_layers.size()) * c.dim,
         kBf16 | drafter.f_mh.kinds());
    if (eng.mask)  // Engram rows → wkv: the representation its format consumes (+ bf16 for the large-M path)
      pbind(2, s.act_e, T, eng.K, kBf16 | 1u << (int)act_kind(eng.fmt));
    auto F = [&](size_t n2) { return (float*)s.arena.alloc(n2 * 4, 64); };
    s.xn = F((size_t)T * c.dim);
    if (x_alias) s.act_x.f = s.xn;
    // the stream's replica and mixes: the rows of a decode / verify step (a longer forward: hc_own_init's stream)
    s.x_hc = F((size_t)Td * c.hc_mult * c.dim);
    np.arr(0, (size_t)Ta * c.q_lora, s.qr);
    s.mixes = F((size_t)T * hc.mix);
    s.pre = F((size_t)Td * c.hc_mult);
    s.pin = F((size_t)Td * c.hc_mult);
    s.post = F((size_t)Td * c.hc_mult);
    s.comb = F((size_t)Td * c.hc_mult * c.hc_mult);
    s.x_hc_rep = s.x_hc, s.pre_rep = s.pre, s.pin_rep = s.pin, s.post_rep = s.post, s.comb_rep = s.comb;
    s.hraw = F((size_t)kDecodeMaxT * c.dim);
    s.ra_ss = F((size_t)pool.node_threads(n) * kDecodeMaxT);
    s.hrs = F(kDecodeMaxT);
    if (n_draft) s.noise_row = F(c.dim);
    if (eng.mask) np.arr(2, (size_t)T * eng.K, s.erow);
    np.arr(0, (size_t)Ta * hpn * c.head_dim, s.o_grp);
    if (const int oc = o_cpu_wanted(); oc > 0 && oshare.dev) {  // a group's o row in fp32, per thread
      oshare.dev_xn = std::max((size_t)(c.n_heads / c.o_groups) * c.head_dim, (size_t)oc * c.o_lora);
      np.arr(0, (size_t)pool.node_threads(n) * oshare.dev_xn, s.o_cg);
    } else if (oc > 0) {
      s.act_og.resize(oc);
      for (Act& a : s.act_og) pbind(0, a, Td, (int64_t)hpn * c.head_dim, o_kinds);
      np.arr(0, (size_t)oc * Td * hpn * c.head_dim, s.o_cg);
    }
    for (int l : active_layers()) {  // DSV4.1 kv sources: the index-key projection in bf16 (exact: a bf16 tensor)
      LayerW& lw = L[l];
      if (!lw.i_wk) continue;
      const size_t nw = (size_t)c.index_dim * c.head_dim;
      uint16_t* d = (uint16_t*)s.arena.alloc(nw * 2, 64);
      const float* src = lw.i_wk[n];
      for (size_t i = 0; i < nw; ++i) {
        uint32_t u;
        memcpy(&u, src + i, 4);
        d[i] = (uint16_t)(u >> 16);
        XENO_CHECK((u & 0xffffu) == 0,
                   "DSV4.1 layer {}: indexer wk[{}] = {:g} is not a bf16 value (the checkpoint's "
                   "wk is bf16; a pack from another source needs the fp32 path back)",
                   l, i, src[i]);
      }
      lw.i_wk16.p.resize(nn);
      lw.i_wk16.p[n] = d;
    }
    for (int l : active_layers()) {  // Engram gates: the product of the two weight rows, as engram_gate formed it
      LayerW& lw = L[l];
      if (!lw.engram) continue;
      const size_t nw = (size_t)c.hc_mult * c.dim;
      float* d = (float*)s.arena.alloc(nw * 4, 64);
      const float* q = lw.e_q[n];
      if (lw.e_k) {
        const float* k = lw.e_k[n];
        for (size_t i = 0; i < nw; ++i) d[i] = q[i] * k[i];
      } else {
        memcpy(d, q, nw * 4);  // (engram.qk: the product as the pack holds it)
      }
      lw.e_qk.p.resize(nn);
      lw.e_qk.p[n] = d;
    }
    s.att_part = F((size_t)pool.node_threads(n) * kParTok * hpn * attn_rec_ld(c.head_dim));
    s.topi = (int32_t*)s.arena.alloc((size_t)T * c.n_active * 4, 64);
    s.moe_dyn = std::make_unique<MoeDyn>();
    const int64_t P2 = (c.dim + 15) / 16;
    const int R = (int)(P2 * (n + 1) / nn - P2 * n / nn) * 16;  // the node's w2 rows (whole panels)
    // decode dataflow: every node's state starts with the shared epochs (re-created together, never one alone)
    if (n == 0) moe_flow_sh.init(nn, kDecodeMaxT * c.n_active + 1);
    s.moe_flow = std::make_unique<MoeFlow>();
    s.moe_flow->init(&moe_flow_sh, kDecodeMaxT * c.n_active + 1, c.n_experts + 1, R / 16);
    s.moe_flow->part = F((size_t)kDecodeMaxT * (c.n_active + 1) * R);  // (expert, token) rows of the down units
    s.moe_flow->part_ld = R;
    {  // the up pieces computed ahead of the routing: rows of the node's widest w1 slice (whole panels)
      const int64_t I16 = c.moe_inter / 16, w1r = (I16 + nn - 1) / nn * 16;
      s.moe_flow->spec_ld = w1r;
      s.moe_flow->spec_g = F((size_t)MoeFlow::kAhead * MoeFlow::kSpecRows * w1r);
      s.moe_flow->spec_u = F((size_t)MoeFlow::kAhead * MoeFlow::kSpecRows * w1r);
    }
    if (T > kMoeDecodeT) {  // prefill chunks: the expert-major down output (moe_cpu.h MoeDyn::dy)
      s.moe_dyn->R = R;
      np.arr(1, (size_t)T * (c.n_active + 1) * R, s.moe_dyn->dy);
    }
    s.topw = F((size_t)T * c.n_active);
    s.exp_tokens.resize(c.n_experts + 1);
    if (cq.bufs) {  // CEEPUQ layers: x' of the chunk, h' of the routed (expert, token) rows, the rotated down output
      const int64_t dim = c.dim, I = c.moe_inter;
      const int hrows = T * c.n_active;
      np.add(1, ceepuq_act_bytes(T, dim, true),
             [&s, T, dim](void* m) { ceepuq_act_bind(s.ceepuq_x, m, T, dim, true); });
      np.add(1, ceepuq_act_bytes(hrows, I), [&s, hrows, I](void* m) { ceepuq_act_bind(s.ceepuq_h, m, hrows, I); });
      s.ceepuq_ld = R;  // the node's rows only
      np.arr(1, (size_t)T * R, s.ceepuq_y);
    }
    np.place(s.arena);
    if (eng.mask)
      XENO_CHECK(s.act_e.Kp == eng.K, "Engram wkv input {}: not a multiple of the activation block", (long long)eng.K);
  }
  hc_own_init(T);
  if (gattn.pipe && !hc.sock.empty()) {  // the second micro-chunk's streams: the same layout again
    std::vector<size_t> nb = hc.node_bytes;
    std::swap(hc.sock, hc.sock2);
    hc_own_init(T);
    std::swap(hc.sock, hc.sock2);
    for (int n = 0; n < nn; ++n) hc.node_bytes[n] += nb[n];
  }
  for (int n0 = 0; h_socket && n0 < nn; ++n0) {  // the sockets' h rows, in their first nodes' scratch
    if (bufs.hp_node0[n0] != n0) continue;
    std::vector<int> sn;
    for (int n = n0; n < nn && bufs.hp_node0[n] == n0; ++n) sn.push_back(n);
    std::vector<size_t> hb(sn.size());
    NodeScratch& s = ns[n0];
    const int rows = T * (c.n_active + 1);
    s.act_hp_mem = nodes_striped_alloc(act_scratch_bytes(rows, c.moe_inter, h_kinds, 0), sn.data(), (int)sn.size(),
                                       &s.act_hp_map, hb.data(), "prefill expert activations");
    act_bind(s.act_hp, s.act_hp_mem, rows, c.moe_inter, h_kinds, 0);
    for (size_t i = 0; i < sn.size(); ++i) hc.node_bytes[sn[i]] += hb[i];
  }
  S.resize(L.size());
  rec.resize(L.size());
  // node-local layer state: window ring replicas (every node; a layer whose attention the GPU runs has its ring
  // there: none), compressor states (the state thread's node)
  st_node = nn - 1;
  while (st_node > 0 && pool.node_first_tid(st_node) > pool.nthreads() - 1) --st_node;
  for (int l : active_layers()) {
    if (!gattn.want || L[l].dspark) S[l].win.resize(nn);
    for (int n = 0; n < (int)S[l].win.size(); ++n)
      S[l].win[n] = (uint8_t*)ns[n].arena.alloc((size_t)c.window * kKvEntryBytes, 64);
    if (const int r = owns_comp(l) ? L[l].ratio : 0) {  // reset() refills them
      if (r > 1) S[l].cstate.init(ns[st_node].arena, r, c.head_dim);
      rec[l].ckv.resize((size_t)kDecodeMaxT * c.head_dim);  // the compressor rows of a verify step (comp_in_rec)
      rec[l].csc.resize((size_t)kDecodeMaxT * c.head_dim);
    }
  }
  size_t node_max = 0, node_cap = 0;
  for (auto& s : ns) node_max = std::max(node_max, s.arena.used()), node_cap = std::max(node_cap, s.arena.capacity());
  spdlog::info("DSV4 activations for chunks of {} tokens: {} per node, + {} of shared buffers {} (allocated: {}, {})",
               T, human_bytes((double)node_max), human_bytes((double)bufs.arena.used()),
               bufs.arena.node() == kArenaInterleaved ? "interleaved over the nodes" : "on node 0",
               human_bytes((double)node_cap), human_bytes((double)bufs.arena.capacity()));
}

void Dsv4Model::Impl::reset() {
  ZoneScopedN("reset");
  ingest_flush();  // (a drafter ingest kept for the next draft call: made first)
  for (auto& h : follow.heat) std::fill(h.begin(), h.end(), 0u);
  follow.pend_T = 0, follow.n = follow.next = 0, follow.fresh = true;
  cks.report();
  tier_report();  // (a request reports at its end, request_done: here only what ran outside one)
  tier_state_save_due();
  if (eng.hash) eng.hash->reset();  // a new sequence: no n-gram look-back
  conv.snaps.clear();               // (their rolling states point into caches that are empty now)
  eng.next.clear();
  eng.rec.valid = false;
  span_drop();
  for (int l : active_layers()) {
    LayerState& st = S[l];
    // GPU attention (gattn.want: decided before the device exists): the main layers' compressed caches live on the GPU
    const int r = owns_comp(l) && !(gattn.want && !L[l].dspark) ? L[l].ratio : 0;
    XENO_CHECK(c.head_dim == 512 && c.rope_dim == 64 && c.index_dim == 128,
               "compact KV layout expects D=512, R=64, ID=128");
    for (uint8_t* wr : st.win)
      memset(wr, 0, (size_t)c.window * kKvEntryBytes);  // (none: a GPU layer's ring is the device's)
    st.n_comp = 0;
    st.n_icomp = 0;
    if (r) {
      if (!kv_checked) {  // whole-model KV need per node vs free memory (fail early, with the fix in the message)
        const size_t tot = dsv4_comp_kv_bytes(c, lo, hi, max_seq);  // dsv4_fit.h: the allocations below
        check_striped_fit(tot / nn, fmt::format("DSV4.1 KV cache for max_seq={}", max_seq).c_str());
        kv_checked = true;
      }
      st.comp.assign((size_t)(max_seq / r + 2) * kKv41CompBytes, 0, (size_t)64 * kKv41CompBytes);
      if (r > 1) st.cstate.init(ns[st_node].arena, r, c.head_dim);
      // the kv source's index keys (grouped layout, striped in 64-key blocks)
      st.icomp.assign(((size_t)(max_seq / r + 2) / kIdxGroup + 4) * kIdxGroupBytes, 0, (size_t)4 * kIdxGroupBytes);
    }
  }
  if (gattn.dev) gattn.dev->reset();
}

}  // namespace xeno
