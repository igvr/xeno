// The tiers of the pack's tensors: the GPU segment's experts (--gpu-experts), then the routed experts that do not fit
// the nodes' budgets to the DDR tier, coldest first by the routing profile (by index without one).
#include <fmt/format.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstring>
#include <map>
#include <tuple>

#include "builder.h"
#include "core/check.h"
#include "core/common.h"
#include "core/trace.h"

namespace xeno {

// routing counts, uint32 [layers][experts] (--profile); empty without one
std::vector<uint32_t> Builder::profile() const {
  std::vector<uint32_t> prof;
  if (a.profile.empty()) return prof;
  const std::string b = read_file(a.profile);
  XENO_CHECK(b.size() == (size_t)c.n_layers * c.n_experts * 4, "{}: {} bytes, expected uint32 [{}][{}]", a.profile, b.size(),
             c.n_layers, c.n_experts);
  prof.resize(b.size() / 4);
  memcpy(prof.data(), b.data(), b.size());
  return prof;
}

// Every main layer's shared expert, then routed experts hottest first, each matrix whole in the GPU segment (its node
// slices merged: the slices are consecutive rows of the same GGUF tensor), --gpu-experts GB of them in all.
void Builder::to_gpu() {
  if (a.gpu_experts_gb <= 0) return;
  ZoneScopedN("gpu experts");
  std::map<std::string, std::vector<size_t>> by_name;  // a matrix's node slices
  for (size_t i = 0; i < recs.size(); ++i) {
    const Rec& r = recs[i];
    if (r.layer < 0 || r.layer >= c.n_layers || r.t.seg < 0 || r.t.ddr || !r.t.packed) continue;
    if (r.expert >= 0 || r.t.name.find(".ffn.shared_experts.") != std::string::npos) by_name[r.t.name].push_back(i);
  }
  auto whole_bytes = [&](const std::string& n) {
    const Rec& r = recs[by_name.at(n)[0]];
    return (double)round_up<size_t>(packed_bytes(r.t.fmt, r.t.meta["rows_total"].i64(), r.t.K), 4096);
  };
  std::vector<std::string> pick;
  double used = 0;
  auto take = [&](const std::string& base) {  // base: "l3.e17." or "l3.ffn.shared_experts."
    double b = 0;
    for (const char* w : {"w1", "w2", "w3"}) b += whole_bytes(base + w);
    if (used + b > a.gpu_experts_gb * 1e9) return false;
    used += b;
    for (const char* w : {"w1", "w2", "w3"}) pick.push_back(base + w);
    return true;
  };
  int n_shared = 0, n_routed = 0;
  for (int l = 0; l < c.n_layers; ++l)
    if (by_name.count(fmt::format("l{}.ffn.shared_experts.w1", l)) && take(fmt::format("l{}.ffn.shared_experts.", l))) ++n_shared;
  const std::vector<uint32_t> prof = profile();
  std::vector<std::tuple<double, int, int>> hot;
  for (int l = 0; l < c.n_layers; ++l) {
    double tot = 0;
    for (int e = 0; e < c.n_experts && !prof.empty(); ++e) tot += prof[(size_t)l * c.n_experts + e];
    for (int e = 0; e < c.experts_of(l); ++e)
      if (by_name.count(fmt::format("l{}.e{}.w1", l, e))) hot.push_back({tot > 0 ? prof[(size_t)l * c.n_experts + e] / tot : 0.0, l, e});
  }
  std::stable_sort(hot.begin(), hot.end(), [](const auto& x, const auto& y) { return std::get<0>(x) > std::get<0>(y); });
  double sel = 0;
  for (const auto& [p, l, e] : hot) {
    if (!take(fmt::format("l{}.e{}.", l, e))) break;
    ++n_routed, sel += p;
  }
  std::vector<char> drop(recs.size(), 0);
  for (const std::string& n : pick) {
    std::vector<size_t> v = by_name.at(n);
    std::sort(v.begin(), v.end(), [&](size_t x, size_t y) { return recs[x].t.meta["row0"].i64() < recs[y].t.meta["row0"].i64(); });
    Rec w = recs[v[0]];
    const int64_t N = w.t.meta["rows_total"].i64();
    int64_t next = 0;
    for (size_t i : v) {
      XENO_CHECK(recs[i].t.meta["row0"].i64() == next, "{}: node slices not consecutive", n);
      next = recs[i].t.meta["row1"].i64();
      drop[i] = 1;
    }
    XENO_CHECK(next == N && w.t.meta["row0"].i64() == 0, "{}: node slices cover {} of {} rows", n, next, N);
    w.t.seg = kSegGpu, w.t.N = N, w.t.bytes = packed_bytes(w.t.fmt, N, w.t.K), w.t.meta = slice_meta(0, N, N);
    w.t.src.rows = N;
    w.expert = -1;
    recs.push_back(std::move(w));
  }
  size_t k = 0;
  for (size_t i = 0; i < recs.size(); ++i)
    if (i >= drop.size() || !drop[i]) {
      if (k != i) recs[k] = std::move(recs[i]);  // (a self-move would empty the strings)
      ++k;
    }
  recs.resize(k);
  spdlog::info("GPU segment: {} shared and {} routed experts ({:.2f} GB{})", n_shared, n_routed, used / 1e9,
               prof.empty() ? std::string(", no routing profile: by index")
                            : fmt::format(", {:.1f} % of the profile's routed selections", 100 * sel / c.n_layers));
}

// The routed experts of the main layers that do not fit the nodes' budgets (--node-gb, default 15.9 GB: a 16 GiB HBM
// node less what the engine's fit table counts beside the weights) go to the DDR tier, coldest first.
void Builder::place(std::set<std::string>& ddr_list) {
  ZoneScopedN("place experts");
  std::vector<double> budget(nn, 15.9 * 1e9);
  for (int n = 0; n < nn && !a.node_gb.empty(); ++n) budget[n] = a.node_gb[std::min<size_t>(n, a.node_gb.size() - 1)] * 1e9;
  std::vector<double> used(nn, 0);
  std::map<std::pair<int, int>, std::vector<size_t>> ex;  // (layer, expert) -> its records
  double common = 0;
  for (size_t i = 0; i < recs.size(); ++i) {
    const Rec& r = recs[i];
    if (r.t.seg == kSegCommon) common += (double)round_up<size_t>(r.t.bytes, 4096);
    else if (r.t.ddr || r.t.seg == kSegGpu) continue;
    else if (r.expert >= 0 && r.layer < c.n_layers) ex[{r.layer, r.expert}].push_back(i);
    else used[r.t.seg] += (double)round_up<size_t>(r.t.bytes, 4096);
  }
  for (int n = 0; n < nn; ++n) used[n] += common;
  const std::vector<double> fixed = used;
  // heat: the profile's count of an expert over its layer's total
  const std::vector<uint32_t> prof = profile();
  struct Cand {
    std::pair<int, int> key;
    double p;
  };
  std::vector<Cand> cands;
  for (const auto& [k, v] : ex) {
    double p = 0;
    if (!prof.empty()) {
      double tot = 0;
      for (int e = 0; e < c.n_experts; ++e) tot += prof[(size_t)k.first * c.n_experts + e];
      p = tot > 0 ? prof[(size_t)k.first * c.n_experts + k.second] / tot * c.n_active : 0;
    }
    cands.push_back({k, p});
  }
  std::stable_sort(cands.begin(), cands.end(), [](const Cand& x, const Cand& y) { return x.p > y.p; });
  double sel = 0, sel_ddr = 0, ddr_bytes = 0, hbm_bytes = 0;
  size_t n_ddr = 0;
  std::vector<double> ddr_node(nn, 0);
  for (const Cand& cd : cands) {
    const std::vector<size_t>& v = ex[cd.key];
    std::vector<double> b(nn, 0);
    for (size_t i : v) b[recs[i].t.seg] += (double)round_up<size_t>(recs[i].t.bytes, 4096);
    bool fits = a.ddr_experts != "all";
    for (int n = 0; n < nn && fits; ++n) fits = a.ddr_experts == "none" || used[n] + b[n] <= budget[n];
    sel += cd.p;
    for (int n = 0; n < nn; ++n) (fits ? used[n] : ddr_node[n]) += b[n];
    for (int n = 0; n < nn; ++n) (fits ? hbm_bytes : ddr_bytes) += b[n];
    if (fits) continue;
    for (size_t i : v) recs[i].t.ddr = true;
    ddr_list.insert("l" + std::to_string(cd.key.first) + ".e" + std::to_string(cd.key.second));
    sel_ddr += cd.p, ++n_ddr;
  }
  spdlog::info("routed experts: {} in node memory ({:.2f} GB), {} in the DDR tier ({:.2f} GB){}", cands.size() - n_ddr,
               hbm_bytes / 1e9, n_ddr, ddr_bytes / 1e9,
               prof.empty() ? std::string(" — no routing profile: by index")
                            : fmt::format(", {:.1f} % of the profile's selections", 100 * sel_ddr / std::max(sel, 1e-9)));
  for (int n = 0; n < nn; ++n)
    spdlog::info("  node {}: {:.3f} GB in node memory ({:.3f} of it not routed experts; budget {:.2f}), {:.3f} GB DDR tier", n,
                 used[n] / 1e9, fixed[n] / 1e9, budget[n] / 1e9, ddr_node[n] / 1e9);
}

}  // namespace xeno
