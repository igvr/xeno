// DSV4: GPU expert and attention setup.
#include "model/dsv4_impl.h"

namespace xeno {

// A GGUF matrix as ggml's rows (the GPU's GGUF experts: llama.cpp's kernels read the file's blocks)
static std::vector<uint8_t> gguf_rows(const PackedMat& m) {
  const size_t stride = gg_bytes(wfmt_gguf_type(m.fmt), m.K);
  std::vector<uint8_t> out(stride * (size_t)m.N);
  unpack_gguf_rows(m, out.data(), stride);
  return out;
}

std::vector<uint8_t> Dsv4Model::Impl::gguf_rows_full(const ColLinear& lin) {
  const WFmt f = lin_fmt(lin);
  const size_t stride = gg_bytes(wfmt_gguf_type(f), lin.K);
  std::vector<uint8_t> out(stride * (size_t)lin.N);
  for (int n = 0; n < nn; ++n) {
    const PackedMat& pm = lin.part[n];
    if (!pm.data || pm.N == 0) continue;
    XENO_CHECK(pm.fmt == f, "row slices of one matrix in {} and {}", wfmt_name(f), wfmt_name(pm.fmt));
    unpack_gguf_rows(pm, out.data() + stride * (size_t)lin.row0[n], stride);
  }
  return out;
}

// The conversations' context memory, taken from the device here: the amount asked for (before the CEEPUQ streaming's
// buffers: the amount is a promise), else all the device has left after everything else and the step graphs'
// reserve — though no more than every conversation at max_seq would take.
void Dsv4Model::Impl::setup_gpu_context(const Dsv4Options& o) {
  ZoneScoped;
  if (!gattn.dev) return;
  const size_t fr = gattn.dev->free_device_bytes(), keep = GpuMoe::step_reserve_bytes();
  const size_t left = fr > keep ? fr - keep : 0;
  const size_t most = (size_t)gattn.dev->slots() * gattn.dev->context_bytes_for(max_seq);
  gattn.dev->set_context_budget(o.gpu_context_bytes ? o.gpu_context_bytes : std::min(left, most));
  // an amount asked for is taken now: what is placed on the device from here on leaves the step graphs' reserve only
  gattn.ctx_want = 0;
  if (gpu.moe) gpu.moe->set_keep_free(gpu_keep_free());
  const size_t budget = gattn.dev->context_budget(), chunk = gattn.dev->context_chunk_bytes();
  XENO_CHECK(
      !o.gpu_context_bytes || budget >= o.gpu_context_bytes / chunk * chunk,
      "GPU context memory: {} asked, the device has {} left beside the weights and the step graphs' reserve ({})",
      human_bytes((double)o.gpu_context_bytes), human_bytes((double)left), human_bytes((double)keep));
  XENO_CHECK(gattn.dev->reserve(1), "GPU context memory: {} cannot hold one conversation ({} per cache chunk)",
             human_bytes((double)budget), human_bytes((double)chunk));
}

// ... and what is left after it is the step graphs': as many as fit (GpuAttn keeps the most recently used)
void Dsv4Model::Impl::setup_gpu_graphs() {
  if (!gattn.dev) return;
  const size_t fr = gattn.dev->free_device_bytes(), other = size_t(48)
                                                            << 20;  // the experts' graphs, the driver's own needs
  const size_t n = fr > other ? (fr - other) / GpuAttn::kGraphBytes : 0;
  gattn.dev->set_graph_limit(std::min<size_t>(n, 4096));
  const double per = gattn.dev->context_bytes_per_position();
  const size_t budget = gattn.dev->context_budget(), one = gattn.dev->context_bytes_for(max_seq);
  spdlog::info(
      "GPU context memory: {} for {} conversations together ({:.0f} B per position: {:.0f}k positions; one of {} takes "
      "{}); {} of the device left: up to {} step graphs",
      human_bytes((double)budget), gattn.dev->slots(), per, budget / per / 1e3, (long long)max_seq,
      human_bytes((double)one), human_bytes((double)fr), std::clamp<size_t>(n, 64, 4096));
  if (budget < one)
    spdlog::warn(
        "GPU context memory: {} holds no conversation of {} positions ({}): a conversation ends as full at about "
        "{:.0f}k",
        human_bytes((double)budget), (long long)max_seq, human_bytes((double)one), budget / per / 1e3);
  if (n < 160)
    spdlog::warn("GPU: {} of the device free for step graphs: decode steps will launch kernels one by one at times",
                 human_bytes((double)fr));
}

// full (unsplit) P16 matrix = node slices concatenated in node order (panels are independent)
std::vector<uint8_t> Dsv4Model::Impl::gather_full(const ColLinear& lin) {
  std::vector<uint8_t> out;
  int64_t next_row = 0;
  for (int n = 0; n < nn; ++n) {
    const PackedMat& pm = lin.part[n];
    if (!pm.data || pm.N == 0) continue;
    XENO_CHECK(lin.row0[n] == next_row && pm.N % 16 == 0, "non-contiguous row slices");
    if (pm.fmt == WFmt::F4I) {  // exact transcode to F4 (slices of one matrix may mix F4 and F4I)
      auto f4 = f4i_to_f4(pm);
      out.insert(out.end(), f4.begin(), f4.end());
    } else {
      out.insert(out.end(), pm.data, pm.data + pm.panel_bytes() * pm.npanels());
    }
    next_row += pm.N;
  }
  XENO_CHECK(next_row == lin.N, "row slices do not cover the matrix");
  return out;
}

// An expert's three matrices (w1, w3, w2) as the panel slices GpuMoe::add_expert_panels takes: the GPU segment's
// whole matrices, else the node slices (false: more slices than it takes, or slices of one matrix in two formats)
bool Dsv4Model::Impl::expert_slices(int l, int e, GpuMoe::StreamExpert& sx) const {
  const LayerW& lw = L[l];
  sx = GpuMoe::StreamExpert{};
  sx.slot = e;
  if (lw.gpu_only.size() > (size_t)e && lw.gpu_only[e][0].data) {
    const auto& g = lw.gpu_only[e];  // {w1, w2, w3}
    const PackedMat* pm[3] = {&g[0], &g[2], &g[1]};
    for (int m = 0; m < 3; ++m)
      sx.fmt[m] = (int)pm[m]->fmt, sx.n[m] = 1,
      sx.r[m][0] = {pm[m]->data, pm[m]->panel_bytes() * (size_t)pm[m]->npanels(), 0};
    return true;
  }
  const ColLinear* cl[3] = {&lw.w1[e], &lw.w3[e], &lw.w2[e]};
  for (int m = 0; m < 3; ++m)
    for (int n = 0; n < nn; ++n) {
      const PackedMat& pm = cl[m]->part[n];
      if (!pm.data || !pm.N) continue;
      if (sx.n[m] >= GpuMoe::kMaxSlices || (sx.n[m] && sx.fmt[m] != (int)pm.fmt)) return false;
      sx.fmt[m] = (int)pm.fmt;
      sx.r[m][sx.n[m]++] = {pm.data, pm.panel_bytes() * (size_t)pm.npanels(), (int)(cl[m]->row0[n] / 16)};
    }
  return true;
}

void Dsv4Model::Impl::setup_gpu(const std::string& spec) {
  ZoneScoped;
  if (!GpuMoe::available()) {
    spdlog::warn("GPU experts requested ({}) but no CUDA device is available: running all experts on the CPU", spec);
    return;
  }
  const int E = c.n_experts;
  std::vector<std::pair<int, int>> sel;  // (layer, slot)
  // experts stored only in the pack's GPU segment always come first
  for (int l = lo; l <= hi; ++l)
    for (int e = 0; e <= E; ++e)
      if (L[l].gpu_only.size() > (size_t)e && L[l].gpu_only[e][0].data) sel.push_back({l, e});
  auto add_shared = [&] {
    for (int l = lo; l <= hi; ++l) sel.push_back({l, E});
  };
  if (spec == "pack") {
  } else if (spec == "shared") {
    add_shared();
  } else if (spec.rfind("shared+hot:", 0) == 0) {
    add_shared();
    std::string rest = spec.substr(11);
    size_t cpos = rest.rfind(':');
    XENO_CHECK(cpos != std::string::npos, "gpu spec shared+hot:<calib.json>:<N>");
    int nhot = std::stoi(rest.substr(cpos + 1));
    Json cj = Json::parse(read_file(rest.substr(0, cpos)));
    std::vector<std::tuple<double, int, int>> cand;
    for (int l = lo; l <= hi; ++l) {
      const Json& lj = cj[fmt::format("layer{}", l)];
      if (!lj.is_object()) continue;
      for (int e = 0; e < E; ++e) cand.push_back({lj["experts"][e]["count"].num(), l, e});
    }
    std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return std::get<0>(a) > std::get<0>(b); });
    for (int i = 0; i < nhot && i < (int)cand.size(); ++i) sel.push_back({std::get<1>(cand[i]), std::get<2>(cand[i])});
  } else if (spec.rfind("plan:", 0) == 0) {
    Json pj = Json::parse(read_file(spec.substr(5)));
    for (auto& v : pj["gpu"].arr()) {
      int l = -1, e = -1;
      const std::string& nm = v.str();
      if (sscanf(nm.c_str(), "l%d.e%d", &l, &e) != 2) {
        XENO_CHECK(sscanf(nm.c_str(), "l%d.shared", &l) == 1, "bad gpu entry {}", nm);
        e = E;
      }
      if (l >= lo && l <= hi) sel.push_back({l, e});
    }
  } else {
    fatal("unknown gpu expert spec '{}'", spec);
  }
  // upload order: shared experts (used by every token) first, then the rest in plan order
  std::stable_partition(sel.begin(), sel.end(), [&](const std::pair<int, int>& x) { return x.second == E; });
  // GGUF experts: the GPU runs llama.cpp's kernels on their rows, and then only those (Config::gguf)
  auto efmt = [&](int l, int e) {
    const LayerW& lw = L[l];
    if (lw.gpu_only.size() > (size_t)e && lw.gpu_only[e][0].data) return lw.gpu_only[e][0].fmt;
    return lw.w1[e].present ? lin_fmt(lw.w1[e]) : WFmt::F32;
  };
  bool gguf = false;
  for (auto [l, e] : sel) gguf |= wfmt_is_gguf(efmt(l, e));
  GpuMoe::Config gc;
  gc.gguf = gguf;
  gc.n_layers = (int)L.size();
  gc.n_slots = E + 1;
  gc.dim = c.dim;
  gc.inter = c.moe_inter;
  gc.max_tokens = T_max;
  gc.swiglu_limit = c.swiglu_limit;
  gc.graphs = m->opt_.cuda_graphs;
  gc.driver_init = [cpu = pool.aux_cpu(0)] { cpu >= 0 ? pin_thread_to_cpu(cpu) : unpin_thread(); };
  // Every worker of a socket reads all of the prefill result in hc_post: one copy per socket, striped over its
  // nodes (whole on one node, that node's workers are the last through hc_post).
  const Topology& t = topology();
  std::vector<int> sk;
  std::vector<std::vector<int>> sn;  // the nodes of each socket
  gpu.node_sock.assign(nn, 0);
  for (int n = 0; n < nn; ++n) {
    const int s = n < (int)t.nodes.size() ? t.nodes[n].socket : 0;
    const size_t i = std::find(sk.begin(), sk.end(), s) - sk.begin();
    if (i == sk.size()) sk.push_back(s), sn.emplace_back();
    sn[i].push_back(n);
    gpu.node_sock[n] = (int)i;
  }
  const size_t rb = (size_t)T_max * c.dim * 4;
  gpu.res[0] = nodes_striped_alloc(rb, sn[0].data(), (int)sn[0].size(), &gpu.res_map[0], nullptr, "GPU result rows");
  gc.result_host = gpu.res[0];
  gc.decode_driver = pool.aux_cpu(0) >= 0;  // the driver has an SMT sibling of its own: decode submits go there
  gc.tail = [this](void* stream) {
    const int l = gpu.tail_layer.load(std::memory_order_acquire);
    if (l >= 0 && gattn.dev) gattn.dev->preload(l, GpuExperts::kAttnPreloadBytes, stream);
  };
  gc.keep_free = gpu_keep_free();
  gpu.moe = std::make_unique<GpuMoe>(gc);
  // node 0 submits its input rows from where they are: a prefill chunk's DMA'd, a decode step's read by the device
  gpu.moe->register_input(ns[0].xn, (size_t)T_max * c.dim * 4);
  if (!hc.sock.empty()) gpu.moe->register_input(hc.sock[hc.of_node[0]].xn, (size_t)T_max * c.dim * 4);
  if (!hc.sock2.empty()) gpu.moe->register_input(hc.sock2[hc.of_node[0]].xn, (size_t)T_max * c.dim * 4);
  if (ns[0].xn2)
    gpu.moe->register_input(ns[0].xn2, (size_t)std::min(T_max, kDecodeMaxT) * c.dim * 4);  // (the second set's steps)
  if (T_max > GpuMoe::kMaxTok && sn.size() == 2) {
    gpu.res[1] = nodes_striped_alloc(rb, sn[1].data(), (int)sn[1].size(), &gpu.res_map[1], nullptr, "GPU result rows");
    if (!gpu.moe->add_mirror(gpu.res[1], gpu.res_map[1])) {
      nodes_striped_free(gpu.res[1], gpu.res_map[1]);
      gpu.res[1] = nullptr;
    }
  }
  gpu.on.assign(L.size(), std::vector<uint8_t>(E + 1, 0));
  follow.heat.assign(L.size(), std::vector<uint32_t>(E, 0));
  gpu.dyn.assign(L.size(), std::vector<uint8_t>(E, 0));
  double t0 = now_sec();
  int n_up = 0;
  for (auto [l, e] : sel) {
    const LayerW& lw = L[l];
    if (gpu.on[l][e]) continue;
    bool ok;
    if (wfmt_is_gguf(efmt(l, e)) != gguf) {
      spdlog::warn("expert l{}.{} has format {}: the GPU takes GGUF experts here, kept on the CPU", l, e,
                   wfmt_name(efmt(l, e)));
      continue;
    }
    if (gguf) {  // w1 / w3 / w2 as rows, each in its own type
      const bool own = lw.gpu_only[e][0].data != nullptr;
      if (!own && !lw.w1[e].present) continue;
      const auto& g = lw.gpu_only[e];  // {w1, w2, w3}
      const WFmt f1 = own ? g[0].fmt : lin_fmt(lw.w1[e]), f3 = own ? g[2].fmt : lin_fmt(lw.w3[e]),
                 f2 = own ? g[1].fmt : lin_fmt(lw.w2[e]);
      if (!wfmt_is_gguf(f1) || !wfmt_is_gguf(f3) || !wfmt_is_gguf(f2)) {
        spdlog::warn("expert l{}.{}: w1 {}, w3 {}, w2 {}: kept on the CPU", l, e, wfmt_name(f1), wfmt_name(f3),
                     wfmt_name(f2));
        continue;
      }
      // the panels go to the device and become rows there; else the rows are unpacked here
      GpuMoe::StreamExpert sx;
      ok = expert_slices(l, e, sx) && gpu.moe->add_expert_panels(l, sx);
      if (!ok) {
        std::vector<uint8_t> r1, r3, r2;
        if (own)
          r1 = gguf_rows(g[0]), r3 = gguf_rows(g[2]), r2 = gguf_rows(g[1]);
        else
          r1 = gguf_rows_full(lw.w1[e]), r3 = gguf_rows_full(lw.w3[e]), r2 = gguf_rows_full(lw.w2[e]);
        ok = gpu.moe->add_expert(l, e, (int)f1, r1.data(), r3.data(), r2.data(), (int)f2, (int)f3);
      }
    } else if (lw.gpu_only[e][0].data) {
      const auto& g = lw.gpu_only[e];
      ok = gpu.moe->add_expert(l, e, (int)g[0].fmt, g[0].data, g[2].data, g[1].data);
    } else {
      if (!lw.w1[e].present) continue;
      WFmt f = lw.w1[e].part[0].fmt;
      if (f != WFmt::F4 && f != WFmt::F4I && f != WFmt::E8S) {
        spdlog::warn("expert l{}.{} has format {}: not supported on the GPU, kept on the CPU", l, e, wfmt_name(f));
        continue;
      }
      if (f == WFmt::F4I) f = WFmt::F4;  // gather_full transcodes F4I slices: the GPU reads F4
      auto w1 = gather_full(lw.w1[e]), w3 = gather_full(lw.w3[e]), w2 = gather_full(lw.w2[e]);
      ok = gpu.moe->add_expert(l, e, (int)f, w1.data(), w3.data(), w2.data());
    }
    if (!ok) {
      spdlog::warn("GPU memory limit reached after {} experts", n_up);
      break;
    }
    gpu.on[l][e] = 1;
    ++n_up;
  }
  gpu.moe->sync();  // (the panels' uploads and their turning into rows)
  spdlog::info("GPU {}: {} experts resident ({:.2f} GB) in {:.2f}s, {:.2f} GB free", gpu.moe->device_name(), n_up,
               gpu.moe->device_bytes() / 1e9, now_sec() - t0, gpu.moe->free_device_bytes() / 1e9);
}

// Attention weights the device has no kernels for: the CPU path, decided before the buffers are sized (a pack whose
// attention the GPU runs has CPU attention buffers for the drafter's rows only, and no CPU caches)
void Dsv4Model::Impl::gpu_attn_formats() {
  if (!gattn.want) {
    if (m->opt_.hooks.gpu_attn > 0 && !GpuAttn::available())
      spdlog::warn("GPU attention asked for, but no CUDA device: attention on the CPU");
    return;
  }
  auto e8s = [&](const ColLinear& m) {
    if (!m.present) return true;
    for (const PackedMat& pm : m.part)
      if (pm.N && pm.fmt != WFmt::E8S && pm.fmt != WFmt::BF16 && pm.fmt != WFmt::Q5K && pm.fmt != WFmt::Q8B &&
          pm.fmt != WFmt::Q6K)
        return false;
    return true;
  };
  for (int l = lo; l <= hi; ++l) {
    const LayerW& lw = L[l];
    if (lw.dspark) continue;
    for (const ColLinear* m :
         {&lw.wq_a, &lw.wkv, &lw.c_wkv, &lw.c_wgate, &lw.i_wproj, &lw.wq_b, &lw.i_wq_b, &lw.wo_a, &lw.wo_b})
      if (!e8s(*m)) {
        spdlog::warn(
            "GPU attention: layer {} has attention weights that are not E8S / BF16 / Q5K / Q8B / Q6K: attention on "
            "the CPU",
            l);
        gattn.want = gattn.pipe = false;
        f_max = T_max;
        return;
      }
  }
}

// every main layer's attention on the GPU (gattn.want)
void Dsv4Model::Impl::setup_gpu_attn() {
  ZoneScoped;
  if (!gattn.want) return;
  XENO_CHECK(c.o_groups == nn, "GPU attention: o_groups {} != nodes {}", c.o_groups, nn);
  GpuAttn::Config gc;
  gc.n_layers = (int)L.size();
  gc.dim = c.dim;
  gc.n_heads = c.n_heads;
  gc.head_dim = c.head_dim;
  gc.rope_dim = c.rope_dim;
  gc.q_lora = c.q_lora;
  gc.o_lora = c.o_lora;
  gc.o_groups = c.o_groups;
  gc.window = c.window;
  gc.index_heads = c.index_heads;
  gc.index_dim = c.index_dim;
  gc.index_topk = c.index_topk;
  gc.cand_block = c.candidate_block_size;
  gc.cand_topk = c.candidate_topk_blocks;
  gc.eps = c.norm_eps;
  gc.o_act_quant = o_act_quant;
  oshare.cpu = o_cpu_wanted();
  gc.o_cpu_groups = oshare.cpu;
  gc.o_cpu_rows = oshare.dev ? OShareState::kDevRows : 0;
  gc.max_seq = (int)max_seq;
  gc.max_T = T_max;
  gc.max_fwd = f_max;
  gc.n_slots = Dsv4Model::kConversations;
  gc.n_snap = Conversations::kSnapshots;
  gc.graphs = m->opt_.cuda_graphs;
  gc.row_invariant = m->opt_.hooks.gpu_row_invariant;
  // the step calls' launches on a thread of their own, on an SMT sibling no other side thread has (the GPU experts'
  // driver and the Engram reader take node 0's last two)
  if (const int cpu = pool.aux_cpu(0, 2); cpu >= 0 && cpu != pool.aux_cpu(0, 0) && cpu != pool.aux_cpu(0, 1)) {
    gc.driver = true;
    gc.driver_init = [cpu] { pin_thread_to_cpu(cpu); };
  }
  const double t0 = now_sec();
  gattn.dev = std::make_unique<GpuAttn>(gc);
  const size_t fixed = gattn.dev->device_bytes();
  for (int l = lo; l <= hi; ++l) {
    LayerW& lw = L[l];
    if (lw.dspark) continue;
    std::vector<std::vector<uint8_t>> keep;
    auto gg = [](WFmt f) {
      return f == WFmt::Q5K ? 1 : f == WFmt::Q8B ? 2 : f == WFmt::Q6K ? 3 : 0;
    };  // GpuAttn::Mat::gguf
    auto full = [&](const ColLinear& m) -> GpuAttn::Mat {
      if (!m.present) return {};
      if (m.gfull.data)
        return {m.gfull.data, (int)m.gfull.N, (int)m.gfull.K, m.gfull.fmt == WFmt::BF16, gg(m.gfull.fmt)};
      keep.push_back(gather_full(m));
      WFmt f = WFmt::E8S;
      for (const PackedMat& pm : m.part)
        if (pm.N) f = pm.fmt;
      return {keep.back().data(), (int)m.N, (int)m.K, f == WFmt::BF16, gg(f)};
    };
    GpuAttn::Layer y;
    y.ratio = lw.ratio;
    y.kv_src = lw.kv_src;
    y.idx_src = lw.idx_src;
    y.kv_source = owns_comp(l);
    y.idx_source = has_indexer(l);
    y.cand_source = l == c.candidate_source_layer;
    y.uses_cand = c.uses_candidates(l);
    y.wq_a = full(lw.wq_a);
    y.wkv = full(lw.wkv);
    if (y.kv_source) {
      y.c_wkv = full(lw.c_wkv);
      y.c_wgate = full(lw.c_wgate);
    }
    if (y.idx_source) {
      y.i_wproj = full(lw.i_wproj);
      y.i_wq_b = full(lw.i_wq_b);
    }
    y.wq_b = full(lw.wq_b);
    y.wo_b = full(lw.wo_b);
    for (int n = 0; n < nn; ++n) {
      const PackedMat& pm = lw.wo_a.part[n];
      y.wo_a.push_back({pm.data, (int)pm.N, (int)pm.K, pm.fmt == WFmt::BF16, gg(pm.fmt)});
    }
    y.q_norm = lw.q_norm[0];
    y.kv_norm = lw.kv_norm[0];
    y.sink = lw.attn_sink[0];
    if (y.kv_source) {
      y.c_norm = lw.c_norm[0];
      y.i_k_norm = lw.i_k_norm[0];
      y.i_wk16 = lw.i_wk16[0];
    }
    XENO_CHECK(gattn.dev->add_layer(l, y),
               "GPU attention: the device's memory is full at layer {} (layers {}-{} need theirs there). "
               "Free it (nvidia-smi)",
               l, lo, hi);
  }
  // the rows the GPU reads and writes: pinned (DMA)
  const size_t xb = (size_t)T_max * c.dim;
  auto reg = [&](void* q, size_t b) {
    if (q && b && !gattn.dev->register_host(q, b))
      spdlog::warn("GPU attention: host rows at {} not pinned (copies staged)", fmt::ptr(q));
  };
  for (std::vector<HcSock>* set : {&hc.sock, &hc.sock2})
    for (HcSock& hs : *set) {
      reg(hs.out, xb * 4);
      reg(hs.xn, xb * 4);
      reg(hs.act_x.h, (size_t)T_max * hs.act_x.Kp * 2);
    }
  reg(bufs.out, xb * 4);
  reg(ns[0].xn, xb * 4);
  reg(ns[0].act_x.h, (size_t)T_max * ns[0].act_x.Kp * 2);
  {  // the second decode buffer set's (conv_alloc: forward_multi, forward_split)
    const size_t Td = std::min(T_max, kDecodeMaxT);
    reg(ns[0].xn2, Td * c.dim * 4);
    reg(ns[0].act_x2.h, Td * ns[0].act_x2.Kp * 2);
    reg(bufs.out2, Td * c.dim * 4);
  }
  if (oshare.cpu) {
    const int Td = std::min(T_max, kDecodeMaxT);
    const size_t ob = (size_t)Td * c.n_heads * c.head_dim * 2;
    for (uint16_t*& b : oshare.obuf) {
      b = (uint16_t*)bufs.arena.alloc(ob, 64);
      reg(b, ob);
    }
    oshare.cpart = (float*)bufs.arena.alloc((size_t)Td * c.dim * 4, 64);
    gattn.dev->set_o_buffer(bufs.out, oshare.obuf[0], Td);
    if (bufs.out2) gattn.dev->set_o_buffer(bufs.out2, oshare.obuf[1], Td);
    spdlog::info("GPU attention: {} share the o path, the CPUs computing {} of its {} groups",
                 oshare.dev ? "one-row steps" : "decode / verify steps", oshare.cpu, c.o_groups);
  }
  gattn.cnt.reset(new std::atomic<uint64_t>[pool.nthreads()]);
  for (int i = 0; i < pool.nthreads(); ++i) gattn.cnt[i] = 0;
  spdlog::info(
      "GPU attention: {} layers, {:.2f} GB weights and slot state + {:.2f} GB scratch in {:.1f}s, {:.2f} GB free",
      hi - lo + 1, (gattn.dev->device_bytes() - fixed) / 1e9, fixed / 1e9, now_sec() - t0,
      gattn.dev->free_device_bytes() / 1e9);
}

}  // namespace xeno
