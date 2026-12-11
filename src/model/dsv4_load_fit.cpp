// DSV4: memory fit of a load: per node and DDR node, shedding to the DDR tier.
#include "model/dsv4_impl.h"

namespace xeno {

// free hugetlb pages (1 GiB, 2 MiB pools) of a kernel node, split evenly over the `sharers` nodes on it (as
// node_free_bytes splits MemFree): not in MemFree
static HugePools hugetlb_pools(int os, int sharers) {
  HugePools p;
  for (int i = 0; i < 2; ++i) {
    const size_t kb = i ? 2048 : 1048576;
    FILE* f = fopen(
        fmt::format("/sys/devices/system/node/node{}/hugepages/hugepages-{}kB/free_hugepages", os, kb).c_str(), "r");
    long long v = 0;
    if (!f) continue;
    if (fscanf(f, "%lld", &v) == 1 && v > 0) (i ? p.m2 : p.g1) = (size_t)(v / std::max(1, sharers)) * kb * 1024;
    fclose(f);
  }
  return p;
}

// hugetlb bytes the CEEPUQ tiers will take from `p`, in place_ceepuq's order: every tier's whole-GiB block, then the
// tails; credited at most the tiers' bytes
static double ceepuq_hugetlb(const std::vector<const CeepuqNodeMem*>& tiers, HugePools& p) {
  size_t got = 0, want = 0;
  std::vector<std::vector<FitBlock>> bl;
  for (const CeepuqNodeMem* m : tiers) {
    bl.push_back(ceepuq_tier_blocks(m->total, m->ddr ? CeepuqNodeMem::kDdrBlock : SIZE_MAX));
    want += m->total;
  }
  for (int pass = 0; pass < 2; ++pass)
    for (const auto& v : bl)
      for (const FitBlock& b : v)
        if (b.allow_1g == (pass == 0)) got += hugetlb_take(b, p);
  return (double)std::min(got, want);
}

void Dsv4Model::Impl::fit_report() {
  fit_build(false);
  spdlog::info("{}", fit.table(fmt::format("DSV4.1 memory (max_seq {})", (long long)max_seq).c_str()));
}

void Dsv4Model::Impl::fit_build(bool caps) {
  const std::vector<double> hcap = fit.hbm_cap;
  const std::map<int, double> dcap = fit.ddr_cap;
  MemFit& f = fit;
  f.init(nn);
  f.note.clear();  // init keeps it: the report's table printed the check's note and its own
  const Topology& t = topology();
  for (int n = 0; n < nn; ++n)  // the DDR pool is the group (its lowest DDR node names it)
    f.ddr_group[n] = t.ddr_nodes.empty() || n >= (int)t.nodes.size()
                         ? -1
                         : (t.nodes[n].ddr_pool.empty() ? t.nodes[n].ddr_node : t.nodes[n].ddr_pool.front());
  const bool direct = pack.mode() == LoadMode::Direct;
  std::vector<double> held(nn, 0);  // already resident in the node's memory at the check
  if (direct) {
    std::vector<double> listed(nn, 0);
    pack.for_each([&](const PackTensorInfo& ti) {
      if (ti.dropped || ti.seg == kSegGpu || ti.ddr) return;  // DDR tensors: ddr_segment_bytes below
      const int it = dsv4_fit_item(ti.name);
      for (int n = 0; n < nn; ++n)
        if (ti.seg == kSegCommon || ti.seg == n) {
          f.hbm[n][it] += (double)ti.bytes;
          listed[n] += (double)ti.bytes;
        }
    });
    for (int n = 0; n < nn; ++n) {
      held[n] =
          (double)std::max(pack.node_alloc_bytes(n), pack.segment_bytes(n) + pack.common_bytes());  // + page rounding
      f.hbm[n][kFitPad] = std::max(0.0, held[n] - listed[n]);
      f.ddr_pack[n] = (double)pack.ddr_segment_bytes(n);
    }
  } else {
    f.note = "the pack is mapped (--load mmap): its pages are page cache, not counted";
  }
  for (int n = 0; n < nn; ++n) {
    if (n < (int)head.q8_bytes.size()) {  // the head's int8 copy (head_q8_fit: counted, held once made)
      f.hbm[n][kFitEmbedHead] += head.q8_bytes[n];
      if (head.q8_held) held[n] += head.q8_bytes[n];
    }
    const double gsh =
        bufs.arena.node() == kArenaInterleaved ? 1.0 / nn : n == 0;  // shared buffers: interleaved or node 0
    f.hbm[n][kFitAct] = (double)ns[n].arena.capacity() + gsh * (double)bufs.arena.capacity() +
                        (n == 0 ? (double)eng.buf_bytes : 0) +
                        (n < (int)hc.node_bytes.size() ? (double)hc.node_bytes[n] : 0);
    held[n] += f.hbm[n][kFitAct];
    if (n < (int)oshare.plan.size()) f.hbm[n][kFitAct] += oshare.plan[n];  // (not held yet: o_share_fit)
    // striped (reset); with GPU attention the main layers' caches are on the GPU only
    f.hbm[n][kFitKv] = gattn.want ? 0.0 : (double)dsv4_comp_kv_bytes(c, lo, hi, max_seq) / nn;
    if (cq.any) {
      f.hbm[n][kFitCeepuq] = (double)cq.mem[n]->total;
      f.ddr_ceepuq[n] = (double)cq.ddr[n]->total + (double)tier_spare_bytes(n);  // + the tiers' spare slots (MoeTier)
    } else {
      f.ddr_ceepuq[n] = (double)tier_spare_bytes(n);  // the spare slots of the pack experts' tiers
    }
  }
  f.ddr_shared = (double)eng.cache_bytes;
  if (pack.config().has("embed_file"))  // the embedding's row cache (RowFile: this thread's heap, DDR in flat mode)
    f.ddr_shared += (double)dsv4_embed_cache_rows() * (double)pack.config()["embed_dim"].i64() * 2;
  // the placement plan's runtime reserves (runtime_gb / ddr_reserve_gb): what this process takes after
  // the check besides the items (worker scratch, heap growth, libraries, kernel) and the DDR kept free for the OS —
  // so the check refuses a load that would run a node into its watermark later, and the table shows every consumer
  if (!cq.pl.runtime.empty()) {
    XENO_CHECK((int)cq.pl.runtime.size() == nn, "{}: runtime_gb has {} nodes, the pack {}", cq.pl.path,
               cq.pl.runtime.size(), nn);
    for (int n = 0; n < nn; ++n) f.hbm[n][kFitRuntime] = cq.pl.runtime[n];
  }
  if (!cq.pl.ddr_reserve.empty()) {  // the plan's DDR groups are sockets in order: the sorted DDR nodes here
    std::set<int> gs;
    for (int g : f.ddr_group)
      if (g >= 0) gs.insert(g);
    int i = 0;
    for (int g : gs) {
      const auto it = cq.pl.ddr_reserve.find(i++);
      if (it != cq.pl.ddr_reserve.end()) f.ddr_reserve[g] = it->second;
    }
  }
  auto huge_note = [&] {
    if (fit_huge > 0)
      f.note += fmt::format(
          "{}capacities include {:.2f} GB of free hugetlb pages, as far as the CEEPUQ blocks will take them",
          f.note.empty() ? "" : "; ", fit_huge / 1e9);
    if (!fit_parked.empty()) f.note += (f.note.empty() ? "" : "; ") + fit_parked;
  };
  if (!caps) {
    f.hbm_cap = hcap;
    f.ddr_cap = dcap;
    huge_note();
    return;
  }
  const double margin = double(size_t(192) << 20);
  double huge_all = 0;
  for (int n = 0; n < nn; ++n) {
    const size_t fr = node_free_bytes(n);
    const int os = n < (int)t.nodes.size() && t.nodes[n].os_node >= 0 ? t.nodes[n].os_node : 0;
    int sharers = 0;  // nodes on one kernel node share its pools (as node_free_bytes does)
    for (const auto& tn : t.nodes) sharers += (tn.os_node >= 0 ? tn.os_node : 0) == os;
    HugePools hp = hugetlb_pools(os, sharers);
    std::vector<const CeepuqNodeMem*> mems;
    if (cq.any) {
      mems.push_back(cq.mem[n].get());
      if (f.ddr_group[n] < 0) mems.push_back(cq.ddr[n].get());  // no DDR: ddr_alloc places the tier in node memory
    }
    const double huge = ceepuq_hugetlb(mems, hp);
    huge_all += huge;
    f.hbm_cap[n] = fr == (size_t)-1 ? -1 : (double)fr + huge + held[n] - margin;
  }
  for (int n = 0; n < nn; ++n) {
    const int g = f.ddr_group[n];
    if (g < 0 || f.ddr_cap.count(g)) continue;
    HugePools hp;
    for (int d : t.nodes[n].ddr_pool) {
      const HugePools q = hugetlb_pools(d, 1);
      hp.g1 += q.g1, hp.m2 += q.m2;
    }
    std::vector<const CeepuqNodeMem*> mems;
    double cap = (double)ddr_free_bytes(n);
    for (int k = 0; k < nn; ++k)
      if (f.ddr_group[k] == g) {
        if (direct) cap += f.ddr_pack[k];
        if (cq.any) mems.push_back(cq.ddr[k].get());
      }
    const double huge = ceepuq_hugetlb(mems, hp);
    huge_all += huge;
    f.ddr_cap[g] = cap + huge;
  }
  fit_huge = huge_all;
  size_t pk_ddr = 0;  // at the check; the report after the load repeats the figure with the capacities it belongs to
  const size_t pk = parked_free_bytes(&pk_ddr);
  fit_parked = pk >= (size_t(256) << 20)
                   ? fmt::format(
                         "at the check {:.2f} GB of the free memory ({:.2f} GB of the DDR) was on the "
                         "kernel's per-CPU free lists",
                         pk / 1e9, pk_ddr / 1e9)
                   : std::string();
  huge_note();
}

// true: the fit holds with more experts in the DDR tier. false: the tiers are as they were; `tried` is what the
// move came to, for the failure message.
bool Dsv4Model::Impl::fit_shed(std::string& tried) {
  if (!cq.any || accounting) return false;
  auto short_of = [&](std::string* txt) {
    double s = 0;
    for (int n = 0; n < nn; ++n) {
      const double d = fit.hbm_cap[n] >= 0 && fit.ddr_group[n] >= 0 ? fit.node_total(n) - fit.hbm_cap[n] : 0;
      if (d <= 0) continue;
      s += d;
      if (txt) *txt += fmt::format("{}node {} by {:.3f} GB", txt->empty() ? "" : ", ", n, d / 1e9);
    }
    return s;
  };
  std::string where;
  double sh = short_of(&where);
  if (sh <= 0) return false;
  const std::vector<std::vector<uint8_t>> tier0 = cq.tier;
  int moved = 0;
  double bytes = 0;
  for (;;) {
    std::vector<CeepuqCand> cands;
    for (const CeepuqLayerSizes& p : cq.plan)
      for (int e = 0; e < p.E; ++e) {
        if (!p.keep[e] || cq.tier[p.l][e]) continue;
        CeepuqCand x;
        x.l = p.l, x.e = e;
        const auto k = tiers.state_key.find({p.l, e});
        x.p = !tiers.state_loaded ? (double)e : k == tiers.state_key.end() ? MoeTier::kNever : k->second;
        x.bytes.resize(nn);
        for (int n = 0; n < nn; ++n) x.bytes[n] = (double)p.node_bytes(e, n);
        cands.push_back(std::move(x));
      }
    const int m = fit_ceepuq_ddr_coldest(fit, cands);
    if (!m) break;
    for (const CeepuqCand& x : cands)
      if (x.ddr) {
        cq.tier[x.l][x.e] = 1;
        for (double b : x.bytes) bytes += b;
      }
    moved += m;
    ceepuq_sizes();
    fit_build(true);  // the capacities again: they count the hugetlb pages the tiers' blocks take
    const double s2 = short_of(nullptr);
    if (s2 <= 0 || s2 >= sh) break;
    sh = s2;
  }
  if (!moved) return false;
  const std::string v = fit.violations();
  if (!v.empty()) {
    tried = fmt::format("{} more CEEPUQ experts in the DDR tier ({:.3f} GB of DDR) would not make it fit:\n{}", moved,
                        bytes / 1e9, v);
    cq.tier = tier0;
    ceepuq_sizes();
    fit_build(true);
    return false;
  }
  int n_ddr = 0;
  cq.shed.assign(cq.tier.size(), {});
  for (size_t l = 0; l < cq.tier.size(); ++l) {
    cq.shed[l].assign(cq.tier[l].size(), 0);
    for (size_t e = 0; e < cq.tier[l].size(); ++e) {
      cq.shed[l][e] = cq.tier[l][e] && !tier0[l][e];
      n_ddr += cq.tier[l][e];
    }
  }
  cq.n_shed = moved;
  spdlog::warn(
      "CEEPUQ experts: node memory is short of the plan at this load ({}): {} more of the coldest experts in the DDR "
      "tier, "
      "{} there now (+{:.3f} GB of DDR; coldest by {}). A load with the memory free has the plan's tiers again",
      where, moved, n_ddr, bytes / 1e9,
      tiers.state_loaded ? "the last run's use counts" : "expert index: no use counts kept");
  return true;
}

void Dsv4Model::Impl::fit_check(const Dsv4Options& o) {
  ZoneScoped;
  if (cq.pl.chunk && T_max > cq.pl.chunk)
    spdlog::warn(
        "{}: its runtime reserve was measured for chunks of {} tokens, this load runs {} (worker scratch grows with "
        "the chunk): the fit check under-counts",
        cq.pl.path, cq.pl.chunk, T_max);
  fit_build(true);
  if (fit.violations().empty()) return;
  std::string tried;
  if (fit_shed(tried)) return;
  const std::string v = fit.violations();
  if (v.empty()) return;
  std::string msg = fit.table(fmt::format("DSV4.1 memory fit at max_seq {}", (long long)max_seq).c_str()) + v + tried;
  if (cq.any)
    msg += fmt::format(
        "CEEPUQ experts: more of the coldest ones into the DDR tier — a placement plan for {} at context {} "
        "in {}/placement.json (the plan in use: {}); ",
        o.ceepuq_dir, (long long)max_seq, o.ceepuq_dir, cq.pl.path.empty() ? "none" : cq.pl.path);
  msg +=
      "or a smaller max_seq (compressed KV), a smaller --engram-cache-rows (Engram rows in DDR), a smaller chunk "
      "(activations)";
  if (!o.accounting) fatal("{}", msg);
  spdlog::warn("{}", msg);
}

}  // namespace xeno
