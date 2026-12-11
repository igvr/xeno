// DSV4: CEEPUQ routed experts: loading and placement.
#include "model/dsv4_impl.h"

namespace xeno {

static constexpr size_t kCeepuqLoadThreads = 32;  // threads that read the layer files

// fn(i) for i in [0, n), claimed by threads spread over the nodes' CPUs. The caller is the pool's worker 0, pinned to
// its CPU, and a thread starts with its creator's CPUs: each pins itself.
template <class F>
static void load_parallel(size_t n, const F& fn) {
  const Topology& topo = topology();
  const size_t nn = topo.nodes.size();
  const size_t nt = std::min({n, kCeepuqLoadThreads, (size_t)std::max(1u, std::thread::hardware_concurrency())});
  std::atomic<size_t> next{0};
  std::vector<std::thread> th;
  for (size_t t = 0; t < nt; ++t)
    th.emplace_back([&, t] {
      trace::name_thread("ceepuq load");
      if (const std::vector<int>& cpus = topo.nodes[t % nn].cpus; !cpus.empty())
        pin_thread_to_cpu(cpus[t / nn % cpus.size()]);
      prefer_ddr_memory();  // the files' page cache (what is placed goes where its allocation is bound)
      for (size_t i; (i = next.fetch_add(1)) < n;) fn(i);
    });
  for (auto& t : th) t.join();
}

void Dsv4Model::Impl::load_ceepuq(const Dsv4Options& o) {
  ZoneScoped;
  XENO_CHECK(o.ceepuq_plan.empty() || !o.ceepuq_dir.empty(),
             "a CEEPUQ placement plan ({}) without CEEPUQ experts (ceepuq_dir / --ceepuq)", o.ceepuq_plan);
  accounting = o.accounting;
  if (o.ceepuq_dir.empty() && o.accounting && !o.ceepuq_layers.empty()) {
    cq.acct.assign(L.size(), 0);
    for (int l : parse_ceepuq_layers(o.ceepuq_layers)) {
      XENO_CHECK(l >= lo && l <= hi, "ceepuq_layers lists layer {} outside the loaded range {}-{}", l, lo, hi);
      cq.acct[l] = 1;
    }
    cq.bufs = true;
  }
  if (o.ceepuq_dir.empty()) return;
  XENO_CHECK(!o.ceepuq_tables.empty(),
             "CEEPUQ experts ({}) need the tables file they were encoded with (ceepuq_tables)", o.ceepuq_dir);
  const std::vector<int> want = parse_ceepuq_layers(o.ceepuq_layers);  // "" = every layer of the range with a file
  for (int l : want)
    XENO_CHECK(l >= lo && l <= hi, "ceepuq_layers lists layer {} outside the loaded range {}-{}", l, lo, hi);
  cq.tb.load(o.ceepuq_tables);
  const int E = c.n_experts, D = c.dim, I = c.moe_inter;
  // pass 1: validate and size every listed layer (headers, offset tables, kmaps only)
  ceepuq_node_strips(I, D, nn, node_w, cq.s13, cq.s2);
  std::vector<std::pair<int, std::string>> files;
  for (int l = lo; l <= hi; ++l) {
    const bool listed = want.empty() || std::count(want.begin(), want.end(), l);
    const std::string path = fmt::format("{}/L{}.ceepuq", o.ceepuq_dir, l);
    if (!listed) continue;
    if (!file_exists(path)) {
      XENO_CHECK(want.empty(), "ceepuq_layers lists layer {} but {} is missing", l, path);
      continue;
    }
    files.push_back({l, path});
  }
  cq.plan.resize(files.size());
  load_parallel(files.size(), [&](size_t i) {
    const int l = files[i].first;
    const std::string& path = files[i].second;
    std::vector<uint8_t> keep(E, 1);  // experts only in the pack's GPU segment keep it
    const std::vector<uint8_t> has = ceepuq_layer_records(path);
    XENO_CHECK((int)has.size() == E, "{}: {} experts, the model has {}", path, has.size(), E);
    for (int e = 0; e < E; ++e) {
      const bool dev = !L[l].gpu_only.empty() && L[l].gpu_only[e][0].data;
      keep[e] = !dev && has[e];
      // an exact expert of the recipe (no record): the pack must hold it, resident in the node segments or in gpu.bin
      XENO_CHECK(
          has[e] || dev || L[l].w1[e].present,
          "{} has no record for expert {} (an exact expert of the recipe) and the pack does not hold it either: build "
          "the pack from the allocation plan (xeno-convert --experts plan:<plan with \"layers\">)",
          path, e);
    }
    cq.plan[i] = ceepuq_layer_sizes(l, path, E, D, I, cq.s13, cq.s2, keep, node_w);
  });
  for (size_t i = 0; i < files.size(); ++i) cq.dropped += (i ? "|" : "") + std::to_string(files[i].first);
  cq.at.assign(L.size(), -1);
  for (size_t i = 0; i < cq.plan.size(); ++i) cq.at[cq.plan[i].l] = (int)i;
  cq.any = !cq.plan.empty();
  cq.bufs = cq.any;
  // the tier of every expert: the placement plan's DDR list (from routing counts), else node memory
  cq.tier.assign(L.size(), {});
  for (const CeepuqLayerSizes& p : cq.plan) cq.tier[p.l].assign(p.keep.size(), 0);
  const std::string pp = ceepuq_placement_path(o.ceepuq_plan, o.ceepuq_dir);
  cq.pl = ceepuq_placement_load(pp);
  tiers.ceepuq_option = o.ceepuq_tiers;
  int n_ddr = 0;
  if (!pp.empty()) {
    XENO_CHECK(cq.pl.nodes == nn, "{} was planned for {} nodes, the pack has {}", pp, cq.pl.nodes, nn);
    bool same_w = cq.pl.node_weights.empty() == node_w.empty() && cq.pl.node_weights.size() == node_w.size();
    for (size_t i = 0; same_w && i < node_w.size(); ++i) same_w = std::fabs(cq.pl.node_weights[i] - node_w[i]) < 1e-9;
    if (!same_w)  // the slices' bytes per node differ from the plan's; the fit check below uses the real ones
      spdlog::warn("{} was planned with other node weights than the pack's: its per-node fit table does not apply", pp);
    for (const auto& [l, e] : cq.pl.ddr) {
      if (l < lo || l > hi) continue;  // a sub-range: the plan covers the whole model
      XENO_CHECK(l < (int)cq.tier.size() && !cq.tier[l].empty(),
                 "{} places l{}.e{} in the DDR tier, but layer {} has no CEEPUQ file in {} (the pack's own DDR tier is "
                 "decided when the pack is built)",
                 pp, l, e, l, o.ceepuq_dir);
      XENO_CHECK(e < E && ceepuq_replaces(l, e), "{} places l{}.e{} in the DDR tier: {}", pp, l, e,
                 e < E ? "that expert lives in the pack's GPU segment" : "no such expert");
      cq.tier[l][e] = 1;
      ++n_ddr;
    }
  }
  if (tier_wanted()) ceepuq_tier_pad(cq.plan, nn, ExpertTiers::kSpare, MoeTier::kExactClasses);
  tier_state_load(o, pp, n_ddr);  // the residency a previous run kept, in place of the plan's
  cq.mem.clear();
  cq.ddr.clear();
  for (int n = 0; n < nn; ++n) {
    cq.mem.push_back(std::make_unique<CeepuqNodeMem>());
    cq.ddr.push_back(std::make_unique<CeepuqNodeMem>());
    cq.mem[n]->node = cq.ddr[n]->node = n;
    cq.ddr[n]->ddr = true;
  }
  ceepuq_sizes();
  if (cq.any)
    spdlog::info(
        "CEEPUQ experts: {} layers from {}, {} experts in the DDR tier{}", (int)cq.plan.size(), o.ceepuq_dir, n_ddr,
        pp.empty()
            ? " (no placement plan: every expert in node memory)"
            : fmt::format(" (plan {}{})", pp, tiers.state_loaded ? "; which ones: the last run's residency" : ""));
}

// pass 2: the slices into their tier, the ColLinears and bases (after alloc_buffers and the fit check)
void Dsv4Model::Impl::place_ceepuq() {
  ZoneScoped;
  if (!cq.any) {
    check_dropped_replaced();
    build_tiers();  // (the pack's own experts, when it holds them in both tiers)
    return;
  }
  const double t0 = now_sec();
  cq.dc.clear();
  // DDR tiers: every node's blocks that fit its own DDR node first (round by round over the nodes, so two nodes of
  // one DIMM share its 1 GiB pages), then what is left, wherever the pool has the most room
  // (platform/numa_ddr.cpp ddr_alloc)
  {
    std::vector<std::vector<size_t>> want(nn), left(nn);
    size_t rounds = 0;
    for (int n = 0; n < nn; ++n) want[n] = cq.ddr[n]->start_blocks(), rounds = std::max(rounds, want[n].size());
    for (size_t k = 0; k < rounds; ++k)
      for (int n = 0; n < nn; ++n) {
        if (k >= want[n].size()) continue;
        const size_t b = want[n][k];
        const bool big = b >= (size_t(1) << 30);
        if (ddr_home_fits(n, b))
          cq.ddr[n]->add(cq.ddr[n]->grab(b, big));
        else
          left[n].push_back(b);
      }
    // a GiB block the pool has no 1 GiB page for: regular pages, in pieces of 256 MiB (the DIMMs' regular memory
    // is a GB or two each; whole GiBs do not pack into it)
    constexpr size_t kPiece = size_t(256) << 20;
    for (size_t k = 0; k < rounds; ++k)
      for (int n = 0; n < nn; ++n) {
        if (k >= left[n].size()) continue;
        const size_t b = left[n][k];
        if (b >= (size_t(1) << 30) && ddr_pool_has_1g(n)) {
          cq.ddr[n]->add(cq.ddr[n]->grab(b, true));
          continue;
        }
        for (size_t o = 0; o < b; o += kPiece) cq.ddr[n]->add(cq.ddr[n]->grab(std::min(kPiece, b - o), false));
      }
  }
  for (int n = 0; n < nn; ++n) {
    cq.mem[n]->start();
    auto* dc = new (cq.mem[n]->take(sizeof(ceepuq::DecodeConsts))) ceepuq::DecodeConsts();
    ceepuq::make_decode_consts(cq.tb, *dc);
    cq.dc.push_back(dc);
  }
  size_t total = 0, waste = 0;
  for (const CeepuqLayerSizes& p : cq.plan) total += place_ceepuq_layer(p, waste);
  size_t alloc = 0, alloc_ddr = 0, in_ddr = 0;
  for (int n = 0; n < nn; ++n) {
    for (CeepuqNodeMem* m : {cq.mem[n].get(), cq.ddr[n].get()})
      XENO_CHECK(m->placed == m->total, "CEEPUQ node {}{}: placed {} of the planned {} B", n, m->ddr ? " (DDR)" : "",
                 m->placed, m->total);
    alloc += cq.mem[n]->allocated();
    alloc_ddr += cq.ddr[n]->allocated();
    in_ddr += cq.ddr[n]->placed;
  }
  spdlog::info(
      "CEEPUQ experts: {} layers ({} tables), {:.2f} GB of slices over {} nodes: {:.2f} GB node memory, {:.2f} GB DDR "
      "tier "
      "({:.2f} GB of DDR allocations{}) in {:.1f}s",
      (int)cq.plan.size(), cq.tb.s256 ? "s256" : "v4", total / 1e9, nn, alloc / 1e9, in_ddr / 1e9, alloc_ddr / 1e9,
      topology().ddr_nodes.empty() && in_ddr ? ", no DDR here: node memory" : "", now_sec() - t0);
  if (in_ddr && !topology().ddr_nodes.empty())  // where each node's DDR tier went (GB per DDR node)
    for (int n = 0; n < nn; ++n) {
      std::string m;
      for (const CeepuqNodeMem::Lane& l : cq.ddr[n]->lanes)
        if (l.placed >= (size_t(8) << 20)) m += fmt::format("  DDR node {}: {:.2f} GB", l.os, l.placed / 1e9);
      spdlog::info("node {}: CEEPUQ DDR tier on{}", n, m);
    }
  if (waste)  // a Pack built without dsv4_ceepuq_pack_skip (the engine passes it)
    spdlog::warn(
        "CEEPUQ: the pack also holds {:.2f} GB of these layers' routed experts in node memory, unused (resident with "
        "--load direct): construct the Pack with dsv4_ceepuq_pack_skip, or build the pack without the tensors "
        "'^l({})\\.e[0-9]+\\.w[123]$'",
        waste / 1e9, cq.dropped);
  check_dropped_replaced();
  build_tiers();
}

// pass 2 of one layer file → its node slices (in the planned order, each in its expert's tier) and CEEPUQ ColLinears;
// returns the bytes placed, `waste` += the pack's node bytes of the experts it replaces that are still resident
// (no Pack skip)
size_t Dsv4Model::Impl::place_ceepuq_layer(const CeepuqLayerSizes& p, size_t& waste) {
  ZoneScoped;
  ZoneValue(p.l);
  CeepuqFileMap f(p.path, true);
  XENO_CHECK(f.size == p.fsize, "{} changed while loading ({} B, was {})", p.path, f.size, p.fsize);
  const int E = c.n_experts, D = c.dim, I = c.moe_inter;
  const std::vector<int>& s2 = cq.s2;
  ceepuq::LayerHeader lh;
  memcpy(&lh, f.p, sizeof(lh));
  XENO_CHECK(lh.seed == p.seed, "{} changed while loading (seed)", p.path);
  const uint64_t* off = (const uint64_t*)(f.p + sizeof(lh));
  LayerW& lw = L[p.l];
  const std::vector<uint8_t>& in_ddr = cq.tier[p.l];
  std::vector<uint8_t*> dst(p.sz.size(), nullptr);
  size_t bytes = 0;
  // one slot per expert and node: its three records back to back (MoeTier::fit moves them as one), then the tiers'
  // size-class padding (ceepuq_tier_pad); records are multiples of 64 B, so every slice is 64 B-aligned
  for (int n = 0; n < nn; ++n)
    for (int e = 0; e < E; ++e) {
      const size_t k0 = (size_t)e * 3 * nn + n;
      if (!p.sz[k0] && !p.sz[k0 + nn] && !p.sz[k0 + 2 * (size_t)nn]) continue;
      const size_t nb = p.node_bytes(e, n);
      uint8_t* q = (uint8_t*)(in_ddr[e] ? *cq.ddr[n] : *cq.mem[n]).take(nb);
      for (int mm = 0; mm < 3; ++mm) {
        const size_t k = k0 + (size_t)mm * nn;
        if (p.sz[k]) dst[k] = q, q += ceepuq::align_up(p.sz[k]);
      }
      bytes += nb;
    }
  load_parallel(E, [&](size_t e) {
    if (!p.keep[e]) return;
    const std::vector<int> se = p.strips13((int)e);  // the expert's own w1 / w3 cuts (ceepuq_expert_strips)
    for (int m = 0; m < 3; ++m) {
      const std::vector<int>& sp = m < 2 ? se : s2;
      for (int n = 0; n < nn; ++n) {
        const size_t k = (e * 3 + m) * nn + n;
        if (!p.sz[k]) continue;
        const size_t got = ceepuq::slice_record(f.p + off[e * 3 + m], sp[n], sp[n + 1], dst[k]);
        XENO_CHECK(got == p.sz[k], "{} changed while loading (expert {} slice {} B, was {})", p.path, (int)e, got,
                   p.sz[k]);
      }
    }
  });
  for (int e = 0; e < E; ++e) {
    if (!p.keep[e]) continue;
    ColLinear* cl[3] = {&lw.w1[e], &lw.w3[e], &lw.w2[e]};
    for (int m = 0; m < 3; ++m) {
      for (const PackedMat& pm : cl[m]->part)
        if (pm.data) waste += pm.bytes;
      std::vector<const uint8_t*> rec(nn);
      std::vector<size_t> by(nn);
      for (int n = 0; n < nn; ++n) {
        const size_t k = ((size_t)e * 3 + m) * nn + n;
        rec[n] = dst[k];
        by[n] = p.sz[k];
      }
      *cl[m] = ceepuq_col(m < 2 ? I : D, m < 2 ? D : I, m < 2 ? p.strips13(e) : s2, rec, by);
      cl[m]->ddr = in_ddr[e];  // moe_cpu: DDR weight in the decode split
    }
  }
  // the layer's bases, node-local
  std::vector<float> sh(D), si(I);
  ceepuq::basis_signs(lh.seed, lh.layer, 0, D, sh.data());
  ceepuq::basis_signs(lh.seed, lh.layer, 1, I, si.data());
  lw.ceepuq.assign(nn, MoeCeepuq{});
  for (int n = 0; n < nn; ++n) {
    float* s = (float*)cq.mem[n]->take((size_t)(D + I) * 4);
    memcpy(s, sh.data(), (size_t)D * 4);
    memcpy(s + D, si.data(), (size_t)I * 4);
    lw.ceepuq[n] = MoeCeepuq{cq.dc[n], s, s + D};
  }
  return bytes;
}

// the exact bytes of each tier per node from cq.tier (place_ceepuq places in this order): decode constants, then
// per layer its slices and its signs
void Dsv4Model::Impl::ceepuq_sizes() {
  for (int n = 0; n < nn; ++n) {
    CeepuqNodeMem &m = *cq.mem[n], &d = *cq.ddr[n];
    m.total = d.total = 0;
    if (!cq.any) continue;
    m.total = ceepuq::align_up(sizeof(ceepuq::DecodeConsts));
    for (const CeepuqLayerSizes& p : cq.plan) {
      for (int e = 0; e < p.E; ++e) (cq.tier[p.l][e] ? d : m).total += p.node_bytes(e, n);
      m.total += ceepuq_basis_bytes(c.dim, c.moe_inter);
    }
  }
}

// planned CEEPUQ bytes on node n's memory: its node-memory experts, and its DDR tier when the machine has no DDR
// (ddr_alloc falls back to node memory) — what auto_max_seq must leave for them
size_t Dsv4Model::Impl::ceepuq_node_pending(int n) const {
  if (!cq.any || cq.mem.empty()) return 0;
  return cq.mem[n]->total - cq.mem[n]->placed +
         (topology().ddr_nodes.empty() ? cq.ddr[n]->total - cq.ddr[n]->placed : 0);
}

// Every routed-expert tensor the Pack dropped (dsv4_ceepuq_pack_skip) must have been replaced by a CEEPUQ slice: the
// predicate and load_ceepuq resolve the layer list from the same options, this keeps them from drifting apart.
void Dsv4Model::Impl::check_dropped_replaced() const {
  if (accounting) return;  // the dropped experts are modelled, never run (forward refuses)
  for (int l = lo; l <= hi; ++l)
    for (int e = 0; e < c.n_experts; ++e)
      for (const ColLinear* cl : {&L[l].w1[e], &L[l].w3[e], &L[l].w2[e]})
        for (const PackedMat& pm : cl->part)
          XENO_CHECK(
              pm.data || !pm.N || pm.fmt == WFmt::CEEPUQ,
              "layer {} expert {}: the pack's tensor was dropped (CEEPUQ skip) but no CEEPUQ layer file replaces it", l,
              e);
}

}  // namespace xeno
