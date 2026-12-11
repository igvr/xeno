// DSV4: construction, weight loading, buffers, reset.
#include "model/dsv4_impl.h"

namespace xeno {

Dsv4Model::Impl::~Impl() {
  for (NodeAlloc& a : head.q8_mem)
    if (a.ptr) node_free(a);
  if (cks.on) ingest_flush();  // (the drafter window checksum counts every ingest: a pending one is made first)
  for (HcSock& h : hc.sock)
    nodes_striped_free(h.x_hc, h.map_bytes), nodes_striped_free(h.out, h.out_map), nodes_striped_free(h.xn, h.xn_map),
        nodes_striped_free(h.act_mem, h.act_map);
  cks.report();
  for (auto& t : tiers.node)
    t->settle();  // the tiers' moves in flight (the pool is idle: this thread may wait for them)
  tier_report();
  if (!tiers.node.empty() && !tiers.state_path.empty() && tiers.node[0]->hash != tiers.saved_hash) {
    tier_state_save();
    spdlog::info("CEEPUQ tiers: residency kept for the next start in {} ({} experts away from this load's slots)",
                 tiers.state_path, tiers.node[0]->displaced);
  }
  if (eng.rows) eng_report();
  gattn.dev.reset();  // unregisters the host rows before their memory goes
  gpu.moe.reset();    // unregisters the result rows before their memory goes
  for (int i = 0; i < 2; ++i) nodes_striped_free(gpu.res[i], gpu.res_map[i]);
  nodes_striped_free(gpu.xrows, gpu.xrows_map);
  for (NodeScratch& s : ns) nodes_striped_free(s.act_hp_mem, s.act_hp_map);
}

Dsv4Model::Impl::Impl(Dsv4Model* mm, const Pack& p, ThreadPool& pl, const Dsv4Options& o)
    : m(mm), c(mm->cfg_), pack(p), pool(pl) {
  ZoneScopedN("model load");
  nn = pack.nnodes();
  XENO_CHECK(pool.nnodes() == nn, "pack has {} nodes, this machine runs {}", nn, pool.nnodes());
  XENO_CHECK(
      !pack.config().get_bool("dry_run", false) || o.accounting,
      "{} is a dry-run pack (xeno-convert --dry-run: sparse segments, every weight zero): sizes / accounting only "
      "(Dsv4Options::accounting), it cannot run",
      pack.dir());
  if (pack.config()["node_weights"].is_array())
    for (auto& v : pack.config()["node_weights"].arr()) node_w.push_back(v.num());
  cks.on = o.checksum;
  par_select = o.hooks.par_select;
  T_max = o.max_chunk;
  max_seq = o.max_seq;
  rowwin.prefill_keep = std::max(0, o.prefill_keep);
  {
    // on for a pack whose attention projections are in gpu.bin (the CPU then has them only as views of the mapped file)
    const bool gpu_pack = pack.has_in("l0.attn.wq_b", kSegGpu);
    gattn.want = (o.hooks.gpu_attn < 0 ? gpu_pack : o.hooks.gpu_attn != 0) && GpuAttn::available() && !o.accounting;
    gattn.pipe = gattn.want && T_max > kDecodeMaxT;
    f_max = gattn.pipe ? 2 * T_max : T_max;
  }
  hpn = c.n_heads / nn;
  XENO_CHECK(c.n_heads % nn == 0 && c.o_groups == nn, "DSV4 TP requires o_groups ({}) == nodes ({})", c.o_groups, nn);
  XENO_CHECK((c.hc_mult * c.dim) % 128 == 0 && (c.hc_mult * c.dim / nn) % 128 == 0, "hc_fn slices: hc*dim/nodes % 128");
  // hc_split: a node's slice of the hc_fn columns lies inside one stream (nodes = o_groups >= hc_mult)
  XENO_CHECK(c.dim % 128 == 0 && c.dim % (c.hc_mult * c.dim / nn) == 0, "hc_fn slices: {} per node, dim {}",
             c.hc_mult * c.dim / nn, c.dim);
  hc.mix = (2 + c.hc_mult) * c.hc_mult;
  hc.part_ld = (hc.mix + 1 + 15) / 16 * 16;
  // fixed-size per-token arrays: hc_post's tmp[4][64], hc_mix's acc / mx[64], the routing scores sc[512]
  XENO_CHECK(c.hc_mult <= 4 && hc.mix <= 64, "hc_mult {}: the HC kernels hold at most 4 copies", c.hc_mult);
  XENO_CHECK(c.n_experts <= 512, "{} routed experts: the router holds at most 512 scores", c.n_experts);
  load_weights(o);
  gpu_attn_formats();
  oshare.n = std::max(0, o.o_share);
  XENO_CHECK(oshare.n >= 0 && oshare.n < c.o_groups, "o-share {}: 0 .. {} of the {} o groups", oshare.n, c.o_groups - 1,
             c.o_groups);
  engram_layers();
  v41_setup();
  // GPU attention: the caches are on the device, mapped as conversations grow (setup_gpu_context) — the capacity is
  // address space, the model's limit unless the caller asks for less
  if (gattn.want)
    max_seq = max_seq <= 0 ? c.max_positions : std::min<int64_t>(max_seq, c.max_positions);
  else if (max_seq <= 0)
    max_seq = auto_max_seq();
  alloc_buffers();
  engram_setup(o);
  conv_alloc();  // (counted by the fit: the node arenas)
  fit_check(o);  // the whole model against the free memory, before the CEEPUQ experts and the KV caches are placed
  o_share_fit();
  head_q8_fit();
  place_ceepuq();
  rope_win.init(c.rope_dim, c.rope_theta, 0, 1, c.beta_fast, c.beta_slow);
  rope_comp.init(c.rope_dim, c.compress_rope_theta, c.original_seq_len, c.rope_factor, c.beta_fast, c.beta_slow);
  if (!o.accounting) reset();  // accounting: no KV caches (the table counts dsv4_comp_kv_bytes, == reset's sizes)
  fit_report();
  if (pack.config().has("embed_file")) {
    const size_t cache_rows = dsv4_embed_cache_rows();
    embedding.file = std::make_unique<RowFile>(pack.dir() + "/" + pack.config()["embed_file"].str(),
                                               pack.config()["embed_rows"].i64(),
                                               (size_t)pack.config()["embed_dim"].i64() * 2, cache_rows);
  }
  {  // indexer_select_v41's per-thread sorted lists (any T: rounds of IndexerScratch::kSub tokens)
    indexer.cnd.resize((size_t)pool.nthreads() * IndexerScratch::kSub * c.index_topk);
    indexer.ncnd.assign((size_t)pool.nthreads() * IndexerScratch::kSub, 0);
    if (indexer.cmask) indexer.bcnd.resize((size_t)pool.nthreads() * IndexerScratch::kSub);
  }
  gattn.ctx_want = o.gpu_context_bytes;
  setup_gpu_attn();  // before the experts: the attention weights and the slots' fixed state
  // a layer whose attention the GPU runs: its input has one reader, the call, which takes bf16 rows
  for (int l = lo; l <= hi; ++l)
    if (gattn_on(l)) L[l].f_attn = Fmts{WFmt::E8S};
  std::string gspec = o.gpu_experts;
  bool any_gpu_only = false;
  for (int l = 0; l < (int)L.size(); ++l)
    for (auto& g : L[l].gpu_only) any_gpu_only |= g[0].data != nullptr;
  if (any_gpu_only && gspec.empty()) gspec = "pack";
  if (!gspec.empty() && gspec != "none") setup_gpu(gspec);
  conv_attach();
  // GPU-only experts have no copy in node memory: the mapped gpu.bin is their only other home, page cache that the
  // loaded model leaves no room for. Without a CUDA device (tests on another host) they run from there; with one
  // they are all resident or the load stops.
  int fallback = 0;
  for (int l = 0; l < (int)L.size(); ++l)
    for (int e = 0; e <= c.n_experts; ++e) {
      auto& g = L[l].gpu_only.empty() ? empty_full_ : L[l].gpu_only[e];
      if (!g[0].data || (!gpu.on.empty() && gpu.on[l][e])) continue;
      L[l].w1[e] = split_view(g[0]);
      L[l].w2[e] = split_view(g[1], true);
      L[l].w3[e] = split_view(g[2]);
      ++fallback;
    }
  for (LayerW& lw : L) layer_lists(lw);  // (every expert is where it runs from)
  embed_index();
  XENO_CHECK(
      !fallback || !gpu.moe,
      "{} of the pack's GPU experts do not fit the device beside the attention weights ({:.2f} GB free, {:.2f} GB kept "
      "for "
      "step graphs and the conversations' context): they would run from the mapped gpu.bin, i.e. from disk. Free "
      "the device's memory (nvidia-smi) or build the pack with fewer GPU experts",
      fallback, gpu.moe ? gpu.moe->free_device_bytes() / 1e9 : 0.0, gpu_keep_free() / 1e9);
  // the CPU attention path of a GPU-attention pack reads views of gpu.bin: kept mapped while it can run
  bool cpu_attn_views = false;
  for (int l = lo; l <= hi; ++l)
    if (!L[l].dspark && !gattn_on(l))
      for (const ColLinear* m : {&L[l].wq_a, &L[l].wq_b, &L[l].wkv, &L[l].wo_a, &L[l].wo_b, &L[l].c_wkv, &L[l].c_wgate,
                                 &L[l].i_wq_b, &L[l].i_wproj})
        cpu_attn_views |= m->gfull.data != nullptr;
  if (o.gpu_context_bytes) setup_gpu_context(o);
  setup_gpu_ceepuq();
  setup_gpu_panel_stream();
  // a layer's shared expert runs on the device right behind its attention call
  if (gattn.dev && gpu.moe && !gpu.on.empty())
    for (int l : state_ids()) {
      if (l < lo || l > hi) continue;
      const void* w = nullptr;
      size_t b = 0;
      if (gattn_on(l) && gpu.on[l][c.n_experts] && gpu.moe->expert_range(l, c.n_experts, w, b))
        gattn.dev->set_side_extra(l, w, b);
    }
  if (!o.gpu_context_bytes) setup_gpu_context(o);
  setup_gpu_graphs();
  if (fallback)
    spdlog::warn("{} GPU-only experts run on the CPU from the mapped gpu.bin (no CUDA device)", fallback);
  else if (cpu_attn_views)
    spdlog::warn("attention weights are in gpu.bin but attention runs on the CPU: from the mapped file");
  else
    pack.release_gpu_segment_if_unused();
}

ColLinear Dsv4Model::Impl::col(const std::string& name, bool gpu_view) {
  ColLinear l;
  if (!pack.has(name, 0) && !pack.has(name, nn - 1)) {
    bool any = false;
    for (int n = 0; n < nn; ++n) any |= pack.has(name, n);
    if (!any) {
      // a GPU-attention pack keeps the matrix whole in gpu.bin: the GPU uploads it
      // (setup_gpu_attn), the CPU path runs from even row views of the mapped segment
      if (!gpu_view || !pack.has_in(name, kSegGpu)) return l;
      const PackedMat f = pack.mat(name, kSegGpu);
      l = split_view(f, true);
      l.gfull = f;
      return l;
    }
  }
  l.present = true;
  l.part.resize(nn);
  l.row0.assign(nn, 0);
  for (int n = 0; n < nn; ++n) {
    if (!pack.has(name, n)) continue;
    const PackTensorInfo& ti = pack.info(name, n);
    if (ti.seg != n) continue;
    l.part[n] = pack.mat(name, n);
    l.row0[n] = ti.meta.get_int("row0", 0);
    l.N = ti.meta.get_int("rows_total", l.part[n].N);
    l.K = ti.K;
    l.ddr |= ti.ddr;
  }
  return l;
}

// l: the model's layer index (n_layers + k for DSpark block k; it reads its own expert counts, Dsv4Config::experts_of)
void Dsv4Model::Impl::load_layer(LayerW& w, const std::string& p, int l, int ratio) {
  w.ratio = ratio;
  w.n_exp = c.experts_of(l);
  w.n_act = c.active_of(l);
  w.attn_norm = f32(p + "attn_norm");
  w.ffn_norm = f32(p + "ffn_norm");
  XENO_CHECK(w.attn_norm, "layer {} missing in pack", p);
  w.hc_attn_fn.resize(nn);
  w.hc_ffn_fn.resize(nn);
  for (int n = 0; n < nn; ++n) {
    w.hc_attn_fn[n] = pack.mat(p + "hc_attn_fn", n);
    w.hc_ffn_fn[n] = pack.mat(p + "hc_ffn_fn", n);
  }
  w.hc_attn_base = f32(p + "hc_attn_base");
  w.hc_attn_scale = f32(p + "hc_attn_scale");
  w.hc_ffn_base = f32(p + "hc_ffn_base");
  w.hc_ffn_scale = f32(p + "hc_ffn_scale");
  w.wq_a = col(p + "attn.wq_a", true);
  w.wq_b = col(p + "attn.wq_b", true);
  w.wkv = col(p + "attn.wkv", true);
  w.wo_a = col(p + "attn.wo_a", true);
  w.wo_b = col(p + "attn.wo_b", true);
  w.wo_a_g.clear();
  for (int g = 0; g < c.o_groups && l < c.n_layers; ++g) {
    ColLinear m = col(p + "attn.wo_a.g" + std::to_string(g));
    if (!m.present) {
      w.wo_a_g.clear();
      break;
    }
    w.wo_a_g.push_back(std::move(m));
  }
  w.q_norm = f32(p + "attn.q_norm");
  w.kv_norm = f32(p + "attn.kv_norm");
  w.attn_sink = f32(p + "attn.attn_sink");
  if (w.ratio) {
    // only kv sources carry a compressor (no ape: groups do not overlap; ratio 1 = norm(wkv(x)), no gate)
    // and the index-key projection; only index sources carry the indexer's query / weights_proj. The rest read
    // the sources' caches and top-k (kv_src / idx_src; Dsv4Config::validate checked the chain).
    w.kv_src = c.kv_source_of(l);
    w.idx_src = c.index_source_of(l);
    const bool ks = c.is_kv_source(l), is = c.is_index_source(l);
    auto need = [&](bool have, const char* t, bool want) {  // the pack must match the config's source lists
      XENO_CHECK(have == want, "DSV4.1 layer {} ({}, ratio {}): {}{} {} in the pack", l,
                 ks   ? "kv source"
                 : is ? "index source"
                      : "cache reader",
                 w.ratio, p, t, want ? "missing" : "unexpected");
    };
    if (ks) {
      w.c_wkv = col(p + "attn.compressor.wkv", true);
      if (w.ratio > 1) w.c_wgate = col(p + "attn.compressor.wgate", true);
      w.c_norm = f32(p + "attn.compressor.norm");
      w.i_wk = f32(p + "attn.indexer.wk");
      w.i_k_norm = f32(p + "attn.indexer.k_norm");
      need(w.c_wkv.present && (w.ratio == 1 || w.c_wgate.present) && (bool)w.c_norm, "attn.compressor.{wkv,wgate,norm}",
           true);
      need(w.i_wk && w.i_k_norm, "attn.indexer.{wk,k_norm}", true);
      XENO_CHECK(w.c_wkv.N == c.head_dim && (w.ratio == 1 || w.c_wgate.N == c.head_dim) &&
                     pack.info(p + "attn.indexer.wk").bytes == (size_t)c.index_dim * c.head_dim * 4,
                 "DSV4.1 layer {}: compressor wkv {} rows, indexer wk {} B (head_dim {}, index_dim {}: fp32)", l,
                 (long long)w.c_wkv.N, pack.info(p + "attn.indexer.wk").bytes, c.head_dim, c.index_dim);
    } else {
      need(col(p + "attn.compressor.wkv", true).present || pack.has(p + "attn.indexer.wk"), "compressor / index keys",
           false);
    }
    if (is) {
      w.i_wq_b = col(p + "attn.indexer.wq_b", true);
      w.i_wproj = col(p + "attn.indexer.weights_proj", true);
      need(w.i_wq_b.present && w.i_wproj.present, "attn.indexer.{wq_b,weights_proj}", true);
      XENO_CHECK(w.i_wq_b.N == (int64_t)c.index_heads * c.index_dim && w.i_wproj.N == c.index_heads,
                 "DSV4.1 layer {}: indexer wq_b {} / weights_proj {} rows ({} heads x {})", l, (long long)w.i_wq_b.N,
                 (long long)w.i_wproj.N, c.index_heads, c.index_dim);
    } else {
      need(col(p + "attn.indexer.wq_b", true).present, "attn.indexer.wq_b", false);
    }
  }
  if (l < c.n_layers && c.is_engram(l)) {
    // DSV4.1 Engram: the projection and gates here, the table rows through the pack's row file (forward: engram())
    w.engram = true;
    w.e_wkv = col(p + "engram.wkv");
    // the gate's weights as their product already (a GGUF's engram_gate: q_weight · k_weight per element, in fp32) or
    // the two rows (the product is formed at alloc_buffers)
    const bool qk = pack.has(p + "engram.qk");
    w.e_q = f32(p + (qk ? "engram.qk" : "engram.q_weight"));
    if (!qk) w.e_k = f32(p + "engram.k_weight");
    const int64_t kin = (int64_t)(c.engram_max_ngram - 1) * c.engram_heads * c.engram_head_dim;
    XENO_CHECK(
        w.e_wkv.present && w.e_wkv.N == (int64_t)c.dim * (c.hc_mult + 1) && w.e_wkv.K == kin && w.e_q && (qk || w.e_k),
        "DSV4.1 Engram layer {}: {}engram.{{wkv,q_weight,k_weight | qk}} (wkv {} x {}, expected {} x {})", l, p,
        (long long)w.e_wkv.N, (long long)w.e_wkv.K, (long long)c.dim * (c.hc_mult + 1), (long long)kin);
    XENO_CHECK(pack.info(p + (qk ? "engram.qk" : "engram.q_weight")).bytes == (size_t)c.hc_mult * c.dim * 4 &&
                   (qk || pack.info(p + "engram.k_weight").bytes == (size_t)c.hc_mult * c.dim * 4),
               "DSV4.1 Engram layer {}: q_weight / k_weight (or qk) must be fp32 [{}][{}] in the pack", l, c.hc_mult,
               c.dim);
    const Json& et = pack.config()["engram_tables"][std::to_string(l)];
    XENO_CHECK(et.is_object() && et.get_int("rows", -1) == c.engram_rows[c.engram_index(l)] &&
                   et.get_int("dim", -1) == c.engram_head_dim,
               "DSV4.1 Engram layer {}: the pack's engram_tables entry is missing or disagrees with the config ({} "
               "rows of {})",
               l, (long long)c.engram_rows[c.engram_index(l)], c.engram_head_dim);
  } else {
    XENO_CHECK(!col(p + "engram.wkv").present, "layer {} carries Engram tensors the config does not list", p);
  }
  w.gate = col(p + "ffn.gate");
  w.gate_bias = f32(p + "ffn.gate.bias");
  XENO_CHECK(!w.gate.present || w.gate.N == w.n_exp, "layer {}: router of {} experts, config {}", p,
             (long long)w.gate.N, w.n_exp);
  // slots [0, n_exp) routed, slot n_experts = the shared expert in every layer (the drafter's unused slots stay empty)
  w.w1.resize(c.n_experts + 1);
  w.w2.resize(c.n_experts + 1);
  w.w3.resize(c.n_experts + 1);
  for (int e = 0; e < w.n_exp; ++e) {
    std::string ep = p + "e" + std::to_string(e) + ".";
    w.w1[e] = col(ep + "w1");
    w.w2[e] = col(ep + "w2");
    w.w3[e] = col(ep + "w3");
  }
  w.w1[c.n_experts] = col(p + "ffn.shared_experts.w1");
  w.w2[c.n_experts] = col(p + "ffn.shared_experts.w2");
  w.w3[c.n_experts] = col(p + "ffn.shared_experts.w3");
  // experts that only exist in the GPU segment
  w.gpu_only.assign(c.n_experts + 1, {});
  for (int e = 0; e <= c.n_experts; ++e) {
    if (e >= w.n_exp && e < c.n_experts) continue;
    std::string ep = e < c.n_experts ? p + "e" + std::to_string(e) + "." : p + "ffn.shared_experts.";
    if (w.w1[e].present || !pack.has_in(ep + "w1", kSegGpu)) continue;
    w.gpu_only[e] = {pack.mat(ep + "w1", kSegGpu), pack.mat(ep + "w2", kSegGpu), pack.mat(ep + "w3", kSegGpu)};
  }
  w.f_attn = Fmts::of({WFmt::E8S, WFmt::BF16}, {&w.wq_a, &w.wkv, &w.c_wkv, &w.c_wgate, &w.i_wproj});
  w.f_gate = Fmts::of({}, {&w.gate});
  w.f_qr = Fmts::of({WFmt::E8S}, {&w.wq_b, &w.i_wq_b});
  w.f_o = Fmts::of({WFmt::E8S}, {&w.wo_a});
  w.f_ol = Fmts::of({WFmt::E8S}, {&w.wo_b});
}

// node row-slice views over a full P16 matrix (same split as the converter: balanced by 16-row panels)
ColLinear Dsv4Model::Impl::split_view(const PackedMat& full, bool balanced) {
  ColLinear l;
  l.present = true;
  l.N = full.N;
  l.K = full.K;
  l.part.resize(nn);
  l.row0.assign(nn, 0);
  const int64_t P = full.npanels();
  for (int n = 0; n < nn; ++n) {
    static const std::vector<double> none;
    const std::vector<double>& wv = balanced ? none : node_w;
    int64_t p0 = panel_bound(P, n, nn, wv), p1 = panel_bound(P, n + 1, nn, wv);
    PackedMat v = full;
    v.data = full.data + full.panel_bytes() * p0;
    v.N = std::min<int64_t>(full.N, p1 * 16) - std::min<int64_t>(full.N, p0 * 16);
    v.Np = (p1 - p0) * 16;
    v.bytes = full.panel_bytes() * (p1 - p0);
    l.part[n] = v;
    l.row0[n] = p0 * 16;
  }
  return l;
}

// The activation kinds of a decode / verify step taken from the layer's consumers (a step's rows go through the
// GEMVs: each reads its format's kind and nothing else). A CEEPUQ expert counts as int8, as in the fixed list.
void Dsv4Model::Impl::layer_lists(LayerW& lw) const {
  auto take = [](Fmts& f, const ColLinear& m) {
    if (!m.present) return;
    for (const PackedMat& pm : m.part)
      if (pm.N > 0) f.add(pm.fmt);
  };
  auto ffn = [&] {
    Fmts f;
    take(f, lw.gate);
    for (size_t e = 0; e < lw.w1.size(); ++e) take(f, lw.w1[e]), take(f, lw.w3[e]);
    return f;
  };
  lw.f_ffn = ffn();
  lw.f_og = lw.f_olc = Fmts{};
  if (lw.dspark) {
    // A drafter layer runs inside draft() only, which makes its int16 consumers read int8: its lists
    // are its consumers' kinds under that setting (Fmts::add merges by kind), without the fixed bf16 base
    const bool hp = g_q8_hp;
    if (drafter.i8) g_q8_hp = false;
    lw.f_attn = Fmts::of({}, {&lw.wq_a, &lw.wkv, &lw.c_wkv, &lw.c_wgate, &lw.i_wproj});
    lw.f_qr = Fmts::of({}, {&lw.wq_b, &lw.i_wq_b});
    lw.f_o = Fmts::of({}, {&lw.wo_a});
    lw.f_ol = Fmts::of({}, {&lw.wo_b});
    lw.f_ffn = ffn();
    g_q8_hp = hp;
  }
  for (const ColLinear& m : lw.wo_a_g) take(lw.f_og, m);
  take(lw.f_olc, lw.wo_b);
  lw.w2_one = true;
  for (const ColLinear& m : lw.w2) {
    if (!m.present) continue;
    int f = -1;
    for (const PackedMat& pm : m.part)
      if (pm.N > 0) {
        if (f >= 0 && f != (int)pm.fmt) lw.w2_one = false;
        f = (int)pm.fmt;
      }
  }
}

void Dsv4Model::Impl::load_weights(const Dsv4Options& o) {
  ZoneScoped;
  lo = o.layer_lo;
  hi = o.layer_hi < 0 ? c.n_layers - 1 : o.layer_hi;
  L.resize(c.n_layers + std::max(c.n_mtp, 0) + 4);
  XENO_CHECK(lo >= 0 && hi < c.n_layers, "layer range {}-{} outside the model's {} layers", lo, hi, c.n_layers);
  // a sub-range must contain every layer whose caches / top-k / candidates its layers read
  for (int l = lo; l <= hi; ++l) {
    const int ks = c.kv_source_of(l), is = c.index_source_of(l);
    XENO_CHECK(
        (ks < 0 || ks >= lo) && (is < 0 || is >= lo) && (!c.uses_candidates(l) || c.candidate_source_layer >= lo),
        "DSV4.1 layer range {}-{}: layer {} reads the compressed KV of layer {}, the top-k of layer {}{} — the range "
        "must start at or before them",
        lo, hi, l, ks, is, c.uses_candidates(l) ? " and the candidate blocks" : "");
  }
  for (int l = lo; l <= hi; ++l) {
    load_layer(L[l], "l" + std::to_string(l) + ".", l, c.ratio(l));
    for (int e = 0; e <= c.n_experts; ++e)  // Q5K / Q6K / Q8B experts read I16 activations of the FFN input (act_kind)
      for (const PackedMat& pm : L[l].w1[e].part)
        ffn_i16 |= pm.N > 0 && pm.fmt != WFmt::CEEPUQ && act_kind(pm.fmt) == ActKind::I16;
  }
  {
    bool in_ddr = false, in_mem = false;
    for (int l = lo; l <= hi && l < c.n_layers; ++l)
      for (int e = 0; e < L[l].n_exp; ++e)
        if (L[l].w1[e].present) (L[l].w1[e].ddr ? in_ddr : in_mem) = true;
    tiers.pack_tiered = o.pack_tiers && in_ddr && in_mem;
  }
  load_ceepuq(o);
  // DSpark drafter blocks (stored as d0., d1., ...)
  if (o.drafter && c.dspark_block > 0) {
    for (int d = 0; pack.has("d" + std::to_string(d) + ".attn_norm"); ++d) {
      LayerW& w = L[c.n_layers + d];
      load_layer(w, "d" + std::to_string(d) + ".", c.n_layers + d, 0);
      w.dspark = true;
      n_draft = d + 1;
    }
    if (n_draft) {
      drafter.main_proj = col("d0.main_proj");
      drafter.main_norm = f32("d0.main_norm");
      std::string last = "d" + std::to_string(n_draft - 1) + ".";
      drafter.norm = f32(last + "norm");
      drafter.conf = f32(last + "confidence_head.proj");
      // DSV4.1: the stages chain the HC pre-mix and the last one collapses with it (DSparkBlock.forward_head): no
      // hc_head; all n_mtp stages are one drafter (stage 0 owns main_proj, the last the heads)
      XENO_CHECK(!pack.has(last + "hc_head_fn"), "DSpark {}hc_head_fn: unexpected (DSV4.1 carries the HC pre-mix)",
                 last);
      XENO_CHECK(n_draft == c.n_mtp, "DSV4.1 DSpark: {} blocks in the pack, config {}", n_draft, c.n_mtp);
      drafter.markov_w2 = col(last + "markov_head.markov_w2");
      drafter_check(last);
      spdlog::info("DSpark drafter: {} blocks, block size {}, {} experts top-{}", n_draft, c.dspark_block,
                   L[c.n_layers].n_exp, L[c.n_layers].n_act);
      // drafter_ingest reads the main hidden rows the last forward() captured at the target layers: a range without
      // them leaves rows no forward wrote (set_main_hidden fills them: tests). Drafts are then meaningless; the
      // verification keeps the output exact, so this is allowed (test_draft_sample times drafts on layers 0-3).
      if (lo <= hi)
        for (int t : c.dspark_target_layers)
          if (t < lo || t > hi)
            spdlog::warn(
                "DSpark: layer range {}-{} does not compute target layer {}: the drafter sees no main hidden state", lo,
                hi, t);
    }
  }
}

}  // namespace xeno
