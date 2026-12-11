// DSV4: CEEPUQ expert tiers: the HBM / DDR residency of experts and its record across restarts.
#include "model/dsv4_impl.h"

namespace xeno {

// the record sizes and plan-slot capacities of node n's tiered experts, in build_tiers' add order
std::vector<std::array<size_t, 3>> Dsv4Model::Impl::tier_sizes(int n, std::vector<size_t>* caps) const {
  std::vector<std::array<size_t, 3>> sz;
  if (caps) caps->clear();
  if (!cq.any)
    pack_experts(n, [&](int l, int e) {
      const std::array<size_t, 3> b = {L[l].w1[e].part[n].bytes, L[l].w3[e].part[n].bytes, L[l].w2[e].part[n].bytes};
      if (b[0] && b[1] && b[2]) {
        sz.push_back(b);
        if (caps) caps->push_back(MoeTier::slot_bytes(b));
      }
    });
  for (const CeepuqLayerSizes& p : cq.plan)
    for (int e = 0; e < p.E; ++e) {
      if (!p.keep[e]) continue;
      std::array<size_t, 3> b;
      for (int m2 = 0; m2 < 3; ++m2) b[m2] = p.sz[((size_t)e * 3 + m2) * nn + n];
      if (b[0] && b[1] && b[2]) {
        sz.push_back(b);
        if (caps) caps->push_back(p.node_bytes(e, n));
      }
    }
  return sz;
}

// the spare slots' bytes on node n's DDR tier (the fit check runs before place_ceepuq): one slot set per record size
// class
size_t Dsv4Model::Impl::tier_spare_bytes(int n) const {
  if (!tier_wanted()) return 0;
  std::vector<size_t> caps;
  const std::vector<std::array<size_t, 3>> sz = tier_sizes(n, &caps);
  return MoeTier::spare_bytes(sz, caps, ExpertTiers::kSpare);
}

std::array<size_t, 3> Dsv4Model::Impl::ceepuq_sig(const CeepuqLayerSizes& p, int e) const {
  const std::array<size_t, 3> b = {p.sz[((size_t)e * 3 + 0) * nn], p.sz[((size_t)e * 3 + 1) * nn],
                                   p.sz[((size_t)e * 3 + 2) * nn]};
  if (tiers.sig0.empty()) {  // node 0's size classes: an expert's record sizes -> its class's
    std::vector<size_t> caps;
    const std::vector<std::array<size_t, 3>> sz = tier_sizes(0, &caps);
    const MoeTier::Classes k = MoeTier::classify(sz, caps, ExpertTiers::kSpare);
    for (size_t i = 0; i < sz.size(); ++i) tiers.sig0[sz[i]] = k.b[k.of[i]];
  }
  const auto it = tiers.sig0.find(b);
  return it == tiers.sig0.end() ? b : it->second;
}

void Dsv4Model::Impl::tier_state_load(const Dsv4Options& o, const std::string& pp, int& n_ddr) {
  std::string path = o.tier_state;
  if (path == "0" || path == "off" || pp.empty() || !cq.any) path.clear();
  if (path == "auto") path = pp + ".tiers";
  tiers.state_path = path;
  tiers.plan_hash = ExpertTiers::ddr_list_hash(cq.pl.ddr);
  if (path.empty() || !file_exists(path)) return;
  const Json j = Json::parse(read_file(path));
  auto reject = [&](const std::string& why) {
    spdlog::warn("CEEPUQ tiers: {} is not used ({}): the plan's tiers; it is rewritten from this run", path, why);
  };
  if (!j.is_object() || !j["kind"].is_string() || j["kind"].str() != "ceepuq_tiers") return reject("not a tier state");
  if (!j["plan"].is_string() || j["plan"].str() != std::filesystem::path(pp).filename().string())
    return reject("made for another plan file");
  if ((uint64_t)j.get_int("plan_hash", 0) != (tiers.plan_hash & ((1ull << 48) - 1)))
    return reject("the plan's DDR list has changed since");
  if ((int)j.get_int("nodes", 0) != nn || lo != 0 || hi != c.n_layers - 1)
    return reject("another node count or a layer sub-range");
  std::vector<std::vector<uint8_t>> t2(cq.tier.size());
  for (const CeepuqLayerSizes& p : cq.plan) t2[p.l].assign(p.keep.size(), 0);
  std::map<std::pair<int, int>, double> keys;
  auto parse = [](const std::string& s2, int& l, int& e) {
    int len = -1;
    return sscanf(s2.c_str(), "l%d.e%d%n", &l, &e, &len) == 2 && len == (int)s2.size() && l >= 0 && e >= 0;
  };
  if (!j["ddr"].is_array()) return reject("no ddr list");
  for (const Json& v : j["ddr"].arr()) {
    int l, e;
    if (!v.is_string() || !parse(v.str(), l, e) || l >= (int)t2.size() || e >= (int)t2[l].size() ||
        !ceepuq_replaces(l, e) || t2[l][e])
      return reject("an entry of its ddr list is not a CEEPUQ expert of this model");
    t2[l][e] = 1;
  }
  // per size class: as many DDR experts as the plan
  std::map<std::array<size_t, 3>, long> bal;
  int moved = 0, nd2 = 0;
  for (const CeepuqLayerSizes& p : cq.plan)
    for (int e = 0; e < p.E; ++e) {
      if (!p.keep[e]) continue;
      bal[ceepuq_sig(p, e)] += (long)t2[p.l][e] - (long)cq.tier[p.l][e];
      moved += t2[p.l][e] != cq.tier[p.l][e];
      nd2 += t2[p.l][e];
    }
  for (const auto& [sig, d] : bal)
    if (d)
      return reject(fmt::format("{:+} DDR experts of the {:.2f} MB size class against the plan", d,
                                (sig[0] + sig[1] + sig[2]) * nn / 1e6));
  if (j["score"].is_object())
    for (const auto& [k, v] : j["score"].obj()) {
      int l, e;
      if (parse(k, l, e) && v.is_number()) keys[{l, e}] = v.num();
    }
  cq.tier = std::move(t2);
  tiers.state_key = std::move(keys);
  tiers.state_loaded = true;
  n_ddr = nd2;
  spdlog::info(
      "CEEPUQ tiers: the residency of the last run ({}): {} experts in another tier than the plan's, {} with use "
      "counts",
      path, moved, tiers.state_key.size());
}

// node 0's view (every node holds the same); the pool is idle
void Dsv4Model::Impl::tier_state_save() {
  ZoneScopedN("tier state save");
  if (tiers.state_path.empty() || tiers.node.empty()) return;
  MoeTier& t = *tiers.node[0];
  if (t.njobs || !t.moves.empty()) return;  // (the callers settle first)
  std::vector<uint8_t> in_ddr(t.ents.size());
  for (size_t i = 0; i < t.ents.size(); ++i) in_ddr[i] = t.ents[i].ddr;
  for (const MoeTier::Class& C : t.cls) {  // the free node-memory slots to the hottest DDR experts of the class
    std::vector<int> d;
    for (int id : C.ent)
      if (in_ddr[id]) d.push_back(id);
    size_t back = C.free_hbm.size();
    if (cq.n_shed)
      for (int id : C.ent) back += cq.shed[t.ents[id].layer][t.ents[id].expert];
    const size_t n = std::min(back, d.size());
    std::partial_sort(d.begin(), d.begin() + n, d.end(), [&](int a2, int b2) {
      return t.ents[a2].key != t.ents[b2].key ? t.ents[a2].key > t.ents[b2].key : a2 < b2;
    });
    for (size_t i = 0; i < n; ++i) in_ddr[d[i]] = 0;
  }
  const std::string tmp = tiers.state_path + ".tmp";
  FILE* f = fopen(tmp.c_str(), "w");
  if (!f) {
    spdlog::warn("CEEPUQ tiers: cannot write {} ({}): the residency is not kept", tmp, strerror(errno));
    tiers.state_path.clear();
    return;
  }
  fprintf(
      f,
      "{\"kind\": \"ceepuq_tiers\", \"version\": 1, \"plan\": \"%s\", \"plan_hash\": %llu, \"nodes\": %d,\n \"ddr\": [",
      std::filesystem::path(cq.pl.path).filename().c_str(), (unsigned long long)(tiers.plan_hash & ((1ull << 48) - 1)),
      nn);
  bool first = true;
  for (size_t i = 0; i < t.ents.size(); ++i)
    if (in_ddr[i]) fprintf(f, "%s\"l%d.e%d\"", first ? "" : ", ", t.ents[i].layer, t.ents[i].expert), first = false;
  fprintf(f, "],\n \"score\": {");
  first = true;
  const double lt = t.lambda * t.clock;
  for (const MoeTier::Ent& e : t.ents)
    if (e.key > MoeTier::kNever / 2)
      fprintf(f, "%s\"l%d.e%d\": %.4f", first ? "" : ", ", e.layer, e.expert, e.key - lt), first = false;
  fprintf(f, "}}\n");
  const bool ok = !ferror(f) && fflush(f) == 0 && fsync(fileno(f)) == 0;
  fclose(f);
  if (!ok || rename(tmp.c_str(), tiers.state_path.c_str()) != 0) {
    spdlog::warn("CEEPUQ tiers: writing {} failed ({})", tiers.state_path, strerror(errno));
    return;
  }
  tiers.saved_hash = t.hash;
  tiers.saved_at = now_sec();
}

void Dsv4Model::Impl::build_tiers() {
  ZoneScoped;
  tiers.node.clear();
  if (!tier_wanted()) return;
  size_t bytes = 0, n_ent = 0;
  int n_spare = 0;
  for (int n = 0; n < nn; ++n) {
    auto t = std::make_unique<MoeTier>();
    t->init(n, (int)L.size(), ExpertTiers::kHalf, ExpertTiers::kDemoteMax);
    if (!cq.any) pack_experts(n, [&](int l, int e) { t->add(l, e, &L[l].w1[e], &L[l].w3[e], &L[l].w2[e]); });
    for (const CeepuqLayerSizes& p : cq.plan)
      for (int e = 0; e < p.E; ++e)
        if (p.keep[e]) t->add(p.l, e, &L[p.l].w1[e], &L[p.l].w3[e], &L[p.l].w2[e], p.node_bytes(e, n));
    XENO_CHECK(t->finish(ExpertTiers::kSpare), "node {}: no DDR memory for the tiers' spare slots", n);
    bytes += t->spare_mem.size;
    n_ent = t->ents.size();
    if (n == 0)
      for (const MoeTier::Class& C : t->cls) n_spare += (int)(C.free_ddr.size());
    tiers.node.push_back(std::move(t));
  }
  // the copies by the nodes' DSAs: every node or none (the nodes take the same decisions)
  bool dsa_all = true;
  for (auto& t : tiers.node) dsa_all = dsa_all && t->open_dsa();
  if (!dsa_all)
    for (auto& t : tiers.node) t->dsa.reset(), t->jobs.reset(), t->max_jobs = 0;
  for (auto& t : tiers.node)  // a kept state's use counts
    for (const auto& [k, v] : tiers.state_key) t->set_key(k.first, k.second, v);
  tiers.state_key.clear();
  std::string cs;
  for (const MoeTier::Class& C : tiers.node[0]->cls) {
    size_t nd = 0;
    for (int id : C.ent) nd += tiers.node[0]->ents[id].ddr;
    cs += fmt::format("  {:.2f} MB x {} ({} DDR)", (C.b[0] + C.b[1] + C.b[2]) / 1e6, C.ent.size(), nd);
  }
  spdlog::info(
      "{} tiers: {} experts per node move between node memory and the DDR tier; node records ({}):{}; {} spare "
      "slots, {:.0f} MB of DDR over {} nodes; use counts halve every {:.0f} tokens; copies by {}",
      cq.any ? "CEEPUQ" : "pack expert", n_ent,
      tiers.node[0]->exact ? "a class per record size" : "a class per slot total", cs, n_spare, bytes / 1e6, nn,
      ExpertTiers::kHalf,
      dsa_all ? fmt::format("the nodes' DSAs (node 0: {}, {} moves in flight, {:.1f} MB per step)",
                            tiers.node[0]->dsa->info() ? tiers.node[0]->dsa->info()->wq.c_str() : "software queue",
                            tiers.node[0]->max_jobs, tiers.node[0]->step_budget / 1e6)
                    .c_str()
              : "the nodes' threads (no DSA work queue for every node)");
}

// one line per generation: the CEEPUQ selections by tier and the moves since the last report (per node: every node
// takes the same decisions — checked here)
void Dsv4Model::Impl::tier_report() {
  ZoneScopedN("tier report");
  if (tiers.node.empty()) return;
  bool flying = false;
  for (auto& t : tiers.node) flying = flying || t->njobs > 0;
  if (flying)  // the last step's moves: booked by the threads that submitted them
    pool.run([&](WorkerCtx& w) {
      if (w.ltid == 0) tiers.node[w.node]->settle();
    });
  MoeTier& t0 = *tiers.node[0];
  bool same = true;
  for (auto& t : tiers.node) same = same && t->hash == t0.hash && t->displaced == t0.displaced;
  if (!same && t0.exact) {  // (slot-total classes are each node's own: their decisions differ by design)
    std::string hs;
    for (auto& t : tiers.node) hs += fmt::format(" {:016x}/{}", (unsigned long long)t->hash, t->displaced);
    spdlog::warn(
        "CEEPUQ tiers: the nodes' decisions differ (hash/displaced per node:{}): ColLinear::ddr follows node 0", hs);
  }
  if (t0.n_hbm + t0.n_ddr) {
    std::string fs;
    for (const MoeTier::Class& C : t0.cls) fs += fmt::format(" {}+{}", C.free_hbm.size(), C.free_ddr.size());
    spdlog::info(
        "expert tiers: {} selections in node memory, {} from the DDR tier ({:.2f} %), {} promoted, {} demoted; {} "
        "experts "
        "away from this load's slot; free slots per class (node memory + DDR):{}",
        (unsigned long long)t0.n_hbm, (unsigned long long)t0.n_ddr, 100.0 * t0.n_ddr / (double)(t0.n_hbm + t0.n_ddr),
        (unsigned long long)t0.n_promo, (unsigned long long)t0.n_demo, t0.displaced, fs);
    uint64_t nw = 0, wt = 0, sw = 0;
    for (auto& t : tiers.node) nw += t->n_wait, wt += t->wait_tsc, sw += t->n_soft;
    if (t0.dsa && (t0.n_promo + t0.n_demo))
      spdlog::info(
          "CEEPUQ tiers, DSA copies: {} of {} moves (all nodes) were waited for before the next routing, {:.1f} us "
          "each; {} "
          "records copied in software",
          (unsigned long long)nw, (unsigned long long)((t0.n_promo + t0.n_demo) * tiers.node.size()),
          nw ? (double)wt / (double)std::max<uint64_t>(1, wait_config().tsc_per_us) / (double)nw : 0.0,
          (unsigned long long)sw);
  }
  for (auto& t : tiers.node) t->n_hbm = t->n_ddr = t->n_promo = t->n_demo = t->n_wait = t->wait_tsc = t->n_soft = 0;
}

// The tiers of a fresh process: the placement and the use counts of the load (every node's thread 0 copies its
// experts back). For runs that are compared: none inherits the placement an earlier one adapted to the same text.
void Dsv4Model::Impl::tier_reset() {
  ZoneScopedN("tier reset");
  if (tiers.node.empty()) return;
  const double t0 = now_sec();
  const int nd = tiers.node[0]->displaced;
  pool.run([&](WorkerCtx& w) {
    if (w.ltid != 0) return;
    tiers.node[w.node]->restore();
    tiers.node[w.node]->forget();
  });
  if (nd)
    spdlog::info("CEEPUQ tiers: {} experts per node back in the slots of the load in {:.2f}s", nd, now_sec() - t0);
}

// the residency for the next start: at the end of a request and at a reset, at most once a minute (and at exit)
void Dsv4Model::Impl::tier_state_save_due() {
  if (tiers.node.empty() || tiers.state_path.empty() || tiers.node[0]->hash == tiers.saved_hash ||
      now_sec() - tiers.saved_at <= 60)
    return;
  if (tiers.node[0]->njobs || !tiers.node[0]->moves.empty()) return;  // (tier_report settles before this)
  tier_state_save();
  tiers.saved_at = now_sec();  // also after a failed write: the next attempt in a minute, not at every request
}

}  // namespace xeno
