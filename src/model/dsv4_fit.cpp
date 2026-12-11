// DSV4: the memory fit accounting (dsv4_fit.h).
#include "model/dsv4_fit.h"

#include <fmt/format.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <set>

#include "core/check.h"
#include "core/json.h"
#include "kernels/cpu/formats.h"
#include "model/dsv4_config.h"
#include "model/engram.h"

namespace xeno {

double dsv4_ddr_shared_bytes(const Dsv4Config& c, const Json& pack_config, size_t engram_cache_rows, int forward_rows) {
  double b = 0;
  if (pack_config["engram_tables"].is_object()) {
    const double cols = (double)(c.engram_max_ngram - 1) * c.engram_heads;  // EngramMeta::n_cols
    for (const auto& [k, t] : pack_config["engram_tables"].obj())
      b += ((double)engram_cache_rows + (double)EngramRows::kSlots * forward_rows * cols) * t["row_bytes"].num();
  }
  if (pack_config.has("embed_file")) b += (double)dsv4_embed_cache_rows() * (double)pack_config["embed_dim"].i64() * 2;
  return b;
}

size_t dsv4_comp_kv_bytes(const Dsv4Config& c, int lo, int hi, int64_t max_seq) {
  size_t tot = 0;
  for (int l = lo; l <= hi; ++l) {
    const int r = c.ratio(l) && c.is_kv_source(l) ? c.ratio(l) : 0;  // Impl::owns_comp
    if (!r) continue;
    const size_t n = (size_t)(max_seq / r + 2);
    tot += n * kFitKv41Comp + (n / kFitIdxGroup + 4) * kFitIdxGroupBytes;  // compressed entries + their index keys
  }
  return tot;
}

const char* fit_item_name(int item) {
  static const char* names[kFitItems] = {"attention",
                                         "shared experts",
                                         "router",
                                         "routed experts (pack)",
                                         "Engram wkv",
                                         "embed / head",
                                         "DSpark drafter",
                                         "norms / hc",
                                         "segment padding",
                                         "CEEPUQ experts",
                                         "compressed KV",
                                         "activations / rings",
                                         "runtime (scratch etc.)"};
  return item >= 0 && item < kFitItems ? names[item] : "?";
}

int dsv4_fit_item(const std::string& name) {
  int a = 0, b = 0, len = -1;
  char w = 0;
  if (sscanf(name.c_str(), "l%d.e%d.w%c%n", &a, &b, &w, &len) == 3 && len == (int)name.size()) return kFitRouted;
  if (sscanf(name.c_str(), "d%d.%n", &a, &len) == 1 && len > 0) return kFitDrafter;
  if (sscanf(name.c_str(), "l%d.%n", &a, &len) == 1 && len > 0) {
    const std::string r = name.substr(len);
    if (r.rfind("attn", 0) == 0) return kFitAttn;
    if (r.rfind("ffn.shared_experts.", 0) == 0) return kFitShared;
    if (r.rfind("ffn.gate", 0) == 0) return kFitRouter;
    if (r.rfind("engram.", 0) == 0) return kFitEngram;
    return kFitLayerMisc;
  }
  return kFitEmbedHead;
}

void MemFit::init(int nodes) {
  nn = nodes;
  hbm.assign(nn, {});
  for (auto& h : hbm) h.fill(0);
  ddr_pack.assign(nn, 0);
  ddr_ceepuq.assign(nn, 0);
  ddr_group.assign(nn, -1);
  hbm_cap.assign(nn, -1);
  ddr_cap.clear();
  ddr_shared = 0;
}

int MemFit::ddr_groups() const {
  std::set<int> g;
  for (int x : ddr_group)
    if (x >= 0) g.insert(x);
  return (int)g.size();
}

double MemFit::node_total(int n) const {
  double t = std::accumulate(hbm[n].begin(), hbm[n].end(), 0.0);
  if (ddr_group[n] < 0)
    t += ddr_pack[n] + ddr_ceepuq[n];  // no DDR: the tier is node memory (platform/numa.h ddr_alloc)
  const int ng = ddr_groups();
  if (ng == 0 && nn > 0) t += ddr_shared / nn;  // interleaved over the nodes instead
  return t;
}

double MemFit::group_total(int g) const {
  double t = 0;
  for (int n = 0; n < nn; ++n)
    if (ddr_group[n] == g) t += ddr_pack[n] + ddr_ceepuq[n];
  const int ng = ddr_groups();
  const auto r = ddr_reserve.find(g);
  return t + (ng ? ddr_shared / ng : 0) + (r == ddr_reserve.end() ? 0.0 : r->second);
}

std::string MemFit::table(const char* title) const {
  std::string s = fmt::format("{} (GB)\n  {:<22}", title, "");
  for (int n = 0; n < nn; ++n) s += fmt::format(" {:>7}", fmt::format("node{}", n));
  s += "\n";
  for (int i = 0; i < kFitItems; ++i) {
    double any = 0;
    for (int n = 0; n < nn; ++n) any += hbm[n][i];
    if (any == 0) continue;
    s += fmt::format("  {:<22}", fit_item_name(i));
    for (int n = 0; n < nn; ++n) s += fmt::format(" {:7.3f}", hbm[n][i] / 1e9);
    s += "\n";
  }
  bool ddr_local = false;
  for (int n = 0; n < nn; ++n) ddr_local |= ddr_group[n] < 0 && ddr_pack[n] + ddr_ceepuq[n] > 0;
  if (ddr_local) {
    s += fmt::format("  {:<22}", "DDR tier (node memory)");
    for (int n = 0; n < nn; ++n)
      s += fmt::format(" {:7.3f}", ddr_group[n] < 0 ? (ddr_pack[n] + ddr_ceepuq[n]) / 1e9 : 0.0);
    s += "\n";
  }
  s += fmt::format("  {:<22}", "= node memory");
  for (int n = 0; n < nn; ++n) s += fmt::format(" {:7.3f}", node_total(n) / 1e9);
  s += fmt::format("\n  {:<22}", "capacity");
  for (int n = 0; n < nn; ++n)
    s += hbm_cap[n] < 0 ? fmt::format(" {:>7}", "?") : fmt::format(" {:7.3f}", hbm_cap[n] / 1e9);
  s += fmt::format("\n  {:<22}", "headroom");
  for (int n = 0; n < nn; ++n)
    s += hbm_cap[n] < 0 ? fmt::format(" {:>7}", "?") : fmt::format(" {:7.3f}", (hbm_cap[n] - node_total(n)) / 1e9);
  s += "\n";
  std::set<int> gs;
  for (int x : ddr_group)
    if (x >= 0) gs.insert(x);
  for (int g : gs) {
    double pk = 0, tq = 0;
    std::string nodes;
    for (int n = 0; n < nn; ++n)
      if (ddr_group[n] == g) {
        pk += ddr_pack[n], tq += ddr_ceepuq[n];
        nodes += fmt::format("{}{}", nodes.empty() ? "" : ",", n);
      }
    auto it = ddr_cap.find(g);
    const double cap = it == ddr_cap.end() ? -1 : it->second;
    const auto rv = ddr_reserve.find(g);
    s += fmt::format(
        "  DDR {} (nodes {}): pack {:.3f} + CEEPUQ experts {:.3f} + row caches (Engram, embedding) {:.3f} + reserve "
        "(OS buffer, runtime) "
        "{:.3f} = {:.3f} GB, capacity {}\n",
        g, nodes, pk / 1e9, tq / 1e9, ddr_shared / gs.size() / 1e9, rv == ddr_reserve.end() ? 0.0 : rv->second / 1e9,
        group_total(g) / 1e9,
        cap < 0 ? "?" : fmt::format("{:.3f} GB (headroom {:.3f})", cap / 1e9, (cap - group_total(g)) / 1e9));
  }
  if (!note.empty()) s += "  " + note + "\n";
  return s;
}

std::string MemFit::violations() const {
  std::string v;
  for (int n = 0; n < nn; ++n)
    if (hbm_cap[n] >= 0 && node_total(n) > hbm_cap[n])
      v += fmt::format("node {} needs {:.3f} GB of node memory, has {:.3f} GB (short by {:.3f} GB)\n", n,
                       node_total(n) / 1e9, hbm_cap[n] / 1e9, (node_total(n) - hbm_cap[n]) / 1e9);
  std::set<int> gs;
  for (int x : ddr_group)
    if (x >= 0) gs.insert(x);
  for (int g : gs) {
    auto it = ddr_cap.find(g);
    if (it == ddr_cap.end() || it->second < 0 || group_total(g) <= it->second) continue;
    v += fmt::format("DDR node {} needs {:.3f} GB, has {:.3f} GB (short by {:.3f} GB)\n", g, group_total(g) / 1e9,
                     it->second / 1e9, (group_total(g) - it->second) / 1e9);
  }
  return v;
}

int fit_ceepuq_ddr_coldest(MemFit& f, std::vector<CeepuqCand>& cands) {
  std::vector<size_t> ord(cands.size());
  std::iota(ord.begin(), ord.end(), 0);
  std::stable_sort(ord.begin(), ord.end(), [&](size_t a, size_t b) {
    const CeepuqCand &x = cands[a], &y = cands[b];
    return x.p != y.p ? x.p < y.p : x.l != y.l ? x.l < y.l : x.e < y.e;
  });
  auto over = [&](int n) { return f.hbm_cap[n] >= 0 && f.node_total(n) > f.hbm_cap[n]; };
  int moved = 0;
  for (size_t i : ord) {
    bool need = false;  // some node is over capacity and moving would relieve it (it has a DDR group)
    for (int n = 0; n < f.nn; ++n) need |= over(n) && f.ddr_group[n] >= 0;
    if (!need) break;
    CeepuqCand& c = cands[i];
    if (c.ddr) continue;
    XENO_CHECK((int)c.bytes.size() == f.nn, "CEEPUQ candidate l{}.e{}: {} node sizes for {} nodes", c.l, c.e,
               c.bytes.size(), f.nn);
    for (int n = 0; n < f.nn; ++n) {
      f.hbm[n][kFitCeepuq] -= c.bytes[n];
      f.ddr_ceepuq[n] += c.bytes[n];
    }
    c.ddr = true;
    ++moved;
  }
  return moved;
}

std::vector<FitBlock> ceepuq_tier_blocks(size_t total, size_t tail_block) {
  constexpr size_t G = size_t(1) << 30, M = size_t(2) << 20;
  std::vector<FitBlock> v;
  if (!total) return v;
  const size_t g = total & ~(G - 1);
  // DDR tiers (a tail_block): one block per GiB, so a pool short of the whole-GiB count still covers all but the
  // missing pages (one block of the tier's whole GiBs would get none)
  if (g && tail_block != SIZE_MAX)
    for (size_t k = 0; k < g / G; ++k) v.push_back({G, true});
  else if (g)
    v.push_back({g, true});
  if (total == g) return v;
  size_t rest = (total - g + M - 1) / M * M + (g ? M : 0);
  const size_t cap = std::max(M, tail_block / M * M);
  while (rest) {
    const size_t b = std::min(rest, cap);
    v.push_back({b, false});
    rest -= b;
  }
  return v;
}

size_t hugetlb_take(const FitBlock& b, HugePools& p) {
  constexpr size_t G = size_t(1) << 30, M = size_t(2) << 20;
  if (b.allow_1g && b.bytes >= G / 2) {
    const size_t sz = (b.bytes + G - 1) / G * G;
    if (p.g1 >= sz) {
      p.g1 -= sz;
      return sz;
    }
  }
  if (b.bytes >= M) {
    const size_t sz = (b.bytes + M - 1) / M * M;
    if (p.m2 >= sz) {
      p.m2 -= sz;
      return sz;
    }
  }
  return 0;
}

size_t pack_alloc_rounding(size_t bytes) {
  constexpr size_t M = size_t(2) << 20;
  return (bytes + M - 1) / M * M - bytes;
}

size_t dsv4_head_q8_bytes(int64_t N, int64_t K) {
  const int64_t np = (N + 15) / 16, nch = (K + 127) / 128;
  const size_t panels = (size_t)np * (size_t)nch * wfmt_chunk_bytes(WFmt::Q8B);
  return ((panels + 63) & ~(size_t)63) + (size_t)np * 16 * 12;
}

}  // namespace xeno
