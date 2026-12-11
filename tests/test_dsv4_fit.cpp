// Memory fit and CEEPUQ tier placement (model/dsv4_fit.h, model/ceepuq_place.h). Portable (no intrinsics): runs
// natively on any host.
//  1. dsv4_comp_kv_bytes == the KV allocations of Dsv4Model reset() (model/dsv4_buffers.cpp; re-derived here from the
//     config: the kv sources at 288 B + their index keys), for DSV4.1-Flash (<dir>/dsv41-flash/config.json): 890 B per
//     token;
//  2. dsv4_fit_item on the pack's tensor names (apps/xeno-convert/dsv4_tensors.h naming);
//  3. ceepuq_node_strips: DSV4.1-Flash's I = 2304 over 8 nodes = 18 strips each (even, at ring pairs), w2 = 40 panels
//     (5 whole 128-row blocks) per node; weighted splits stay at ring pairs and cover every strip;
//  4. ceepuq_layer_sizes on a synthetic layer file (random region rates, paired / unpaired records): every expert's
//     w1 / w3 cuts == ceepuq_expert_strips of its records, every slice size == ceepuq::slice_record of the record,
//     node_bytes == the 64 B-aligned sum, unkept experts sized 0, the header seed;
//  5. ceepuq_placement_load of a plan file; ceepuq_placement_path's precedence (option, <dir>/placement.json);
//  6. fit_ceepuq_ddr_coldest on random fits: afterwards every node with a DDR group fits, the moved experts are exactly
//     the coldest prefix of the (p, layer, expert) order, and moving the last one back breaks some node's fit
//     (minimal); a node without a DDR group or with an unknown capacity never triggers a move.
//  7. the hugetlb share of the capacity: ceepuq_tier_blocks covers a tier with its whole-GiB block + tails (DDR tails
//     below 512 MiB, at most one 2 MiB page + rounding over the total), hugetlb_take follows alloc_on's 1 GiB -> 2 MiB
//     -> regular order with whole-block granularity; a tier never takes more than the pools hold.
//  8. ceepuq_layer_sizes_model (the placement plan's size model for a target bpw): on a synthetic file whose kmaps are
//     the model's own error-diffused rates, the modelled slice sizes == ceepuq_layer_sizes' of the real records;
//     DSV4.1-Flash at 2.70 bpw totals 184.0 GB (2.70 bpw + 0.01 of scales); pack_alloc_rounding stays below one 2 MiB
//     page.
//   build/tests/test_dsv4_fit [config dir = tests/data]      ends with "test_dsv4_fit: PASS" (scratch files in $TMPDIR)
#include <fmt/format.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include "core/check.h"
#include "core/common.h"
#include "core/json.h"
#include "kernels/cpu/ceepuq.h"
#include "model/ceepuq_place.h"
#include "model/dsv4_config.h"
#include "model/dsv4_fit.h"

using namespace xeno;

namespace {

int g_fail = 0;
void fail(const char* what, double a, double b) {
  if (g_fail++ < 30) fmt::print("FAIL {} ({:g}, {:g})\n", what, a, b);
}

// 1. the KV bytes, re-derived from the config the way reset() allocates them
size_t kv_ref(const Dsv4Config& c, int64_t ms) {
  size_t t = 0;
  for (int l = 0; l < c.n_layers; ++l) {
    const int r = c.ratio(l);
    if (!r) continue;
    if (std::find(c.kv_source_layers.begin(), c.kv_source_layers.end(), l) == c.kv_source_layers.end()) continue;
    t += (size_t)(ms / r + 2) * 288 + ((size_t)(ms / r + 2) / 16 + 4) * 1088;
  }
  return t;
}

void test_kv(const std::string& models) {
  for (const char* m : {"dsv41-flash"}) {
    const std::string p = models + "/" + m + "/config.json";
    if (!file_exists(p)) {
      fmt::print("  (no {}: KV check skipped)\n", p);
      continue;
    }
    const Dsv4Config c = Dsv4Config::from_hf(Json::parse(read_file(p)));
    for (int64_t ms : {4096LL, 65536LL, 1048576LL, 1000003LL}) {
      const size_t a = dsv4_comp_kv_bytes(c, 0, c.n_layers - 1, ms), b = kv_ref(c, ms);
      if (a != b) fail("dsv4_comp_kv_bytes vs reset()", (double)a, (double)b);
    }
    // sub-range: a range holding no compressing layer has no KV
    if (dsv4_comp_kv_bytes(c, 0, 1, 1 << 20) != 0)
      fail("layers 0-1 hold KV", (double)dsv4_comp_kv_bytes(c, 0, 1, 1 << 20), 0);
    const double per_tok = (double)dsv4_comp_kv_bytes(c, 0, c.n_layers - 1, 1 << 20) / (1 << 20);
    fmt::print(
        "  {:<12} compressed KV + index keys: {:.1f} B/token, {:.3f} GB at 1M tokens ({:.1f} MB per node of 8)\n", m,
        per_tok, per_tok * (1 << 20) / 1e9, per_tok * (1 << 20) / 8 / 1e6);
    if (std::fabs(per_tok - 890.0) > 1.0) fail("DSV4.1-Flash KV per token", per_tok, 890);
  }
}

void test_items() {
  const std::pair<const char*, int> cases[] = {{"l3.e17.w1", kFitRouted},
                                               {"l39.e383.w2", kFitRouted},
                                               {"l3.ffn.shared_experts.w3", kFitShared},
                                               {"l3.ffn.gate", kFitRouter},
                                               {"l3.ffn.gate.bias", kFitRouter},
                                               {"l2.attn.wq_a", kFitAttn},
                                               {"l2.attn.indexer.wq_b", kFitAttn},
                                               {"l2.attn_norm", kFitAttn},
                                               {"l14.engram.wkv", kFitEngram},
                                               {"l1.hc_attn_fn", kFitLayerMisc},
                                               {"l1.ffn_norm", kFitLayerMisc},
                                               {"d0.main_proj", kFitDrafter},
                                               {"d2.markov_head.markov_w2", kFitDrafter},
                                               {"d1.e5.w1", kFitDrafter},
                                               {"embed", kFitEmbedHead},
                                               {"head", kFitEmbedHead},
                                               {"norm", kFitEmbedHead},
                                               {"l3.e17.w1.x", kFitLayerMisc}};
  for (auto& [n, it] : cases)
    if (dsv4_fit_item(n) != it) {
      fmt::print("  item of {}: {}, want {}\n", n, dsv4_fit_item(n), it);
      fail("dsv4_fit_item", dsv4_fit_item(n), it);
    }
}

void test_strips() {
  std::vector<int> s13, s2;
  ceepuq_node_strips(2304, 5120, 8, {}, s13, s2);
  for (int n = 0; n < 8; ++n) {
    if (s13[n + 1] - s13[n] != 18 || s13[n] % 2) fail("DSV4.1 w1/w3 strips per node", s13[n + 1] - s13[n], 18);
    if (s2[n + 1] - s2[n] != 40 || s2[n] % 8) fail("DSV4.1 w2 panels per node", s2[n + 1] - s2[n], 40);
  }
  ceepuq_node_strips(2304, 5120, 8, {1.0, 1.1, 0.9, 1.0, 1.2, 1.0, 0.8, 1.0}, s13, s2);
  if (s13[0] != 0 || s13[8] != 144) fail("weighted split covers the strips", s13[0], s13[8]);
  for (int n = 0; n < 8; ++n)
    if (s13[n] % 2 || s13[n + 1] < s13[n]) fail("weighted split at ring pairs", s13[n], s13[n + 1]);
}

// 4. synthetic layer file (ceepuq.h "Layer file"): header, offsets, per expert the perm then w1, w3, w2 records
std::string write_layer(const std::string& path, int l, int E, int D, int I, uint64_t seed, std::mt19937& rng,
                        std::vector<std::vector<uint8_t>>& recs, double model_bpw = 0) {
  int k2lo = (int)std::floor(2 * model_bpw);
  double frac = 2 * model_bpw - k2lo, acc = 0;  // ceepuq_layer_sizes_model's error diffusion
  std::vector<std::vector<uint8_t>> kmaps((size_t)E * 3);
  std::vector<size_t> sz(kmaps.size()), off(kmaps.size());
  size_t pos = ceepuq::align_up(sizeof(ceepuq::LayerHeader) + (size_t)E * 3 * 8);
  for (int e = 0; e < E; ++e) {
    pos = ceepuq::align_up(pos + 2 * (size_t)I);
    for (int m = 0; m < 3; ++m) {
      const int N = m < 2 ? I : D, Kd = m < 2 ? D : I;
      auto& km = kmaps[(size_t)e * 3 + m];
      km.resize((size_t)(N / 128) * (Kd / 128));
      for (auto& k : km) {
        if (model_bpw <= 0)
          k = (uint8_t)(4 + rng() % 5);
        else {
          acc += frac;
          const int up = acc >= 1 ? 1 : 0;
          acc -= up;
          k = (uint8_t)(k2lo + up);
        }
      }
      sz[(size_t)e * 3 + m] = ceepuq::mat_record_bytes(N, Kd, km.data());
      off[(size_t)e * 3 + m] = pos;
      pos += sz[(size_t)e * 3 + m];
    }
  }
  std::vector<uint8_t> f(pos, 0);
  ceepuq::LayerHeader lh;
  lh.layer = l, lh.E = E, lh.D = D, lh.I = I, lh.seed = seed;
  memcpy(f.data(), &lh, sizeof lh);
  memcpy(f.data() + sizeof lh, off.data(), off.size() * 8);
  recs.assign((size_t)E * 3, {});
  for (int e = 0; e < E; ++e)
    for (int m = 0; m < 3; ++m) {
      const size_t k = (size_t)e * 3 + m;
      const int N = m < 2 ? I : D, Kd = m < 2 ? D : I, ncb = Kd / 128;
      uint8_t* r = f.data() + off[k];
      ceepuq::MatHeader mh;
      mh.N = N, mh.Kd = (uint16_t)Kd, mh.flags = (e + m) & 1 ? ceepuq::kMatPaired : 0;
      memcpy(r, &mh, sizeof mh);
      memcpy(r + sizeof mh, kmaps[k].data(), kmaps[k].size());
      uint16_t* rs = (uint16_t*)(r + sizeof mh + kmaps[k].size());
      for (int i = 0; i < N + ncb; ++i) rs[i] = (uint16_t)(0x3800 | (rng() & 0x7FF));
      for (size_t i = ceepuq::mat_header_bytes(N, Kd); i < sz[k] - ceepuq::kRecTail; ++i) r[i] = (uint8_t)rng();
      recs[k].assign(r, r + sz[k]);
    }
  FILE* fo = fopen(path.c_str(), "wb");
  XENO_CHECK(fo, "cannot write {}", path);
  fwrite(f.data(), 1, f.size(), fo);
  fclose(fo);
  return path;
}

void test_layer_sizes(const std::string& dir, std::mt19937& rng) {
  const int E = 6, D = 512, I = 384, nn = 4, l = 9;
  std::vector<std::vector<uint8_t>> recs;
  const std::string path = write_layer(dir + "/L9.ceepuq", l, E, D, I, ceepuq::kDefaultSeed, rng, recs);
  for (const std::vector<double>& w : {std::vector<double>{}, std::vector<double>{1.0, 1.3, 0.7, 1.0}}) {
    std::vector<int> s13, s2;
    ceepuq_node_strips(I, D, nn, w, s13, s2);
    std::vector<uint8_t> keep = {1, 1, 0, 1, 1, 1};  // expert 2: GPU-segment only
    const CeepuqLayerSizes ls = ceepuq_layer_sizes(l, path, E, D, I, s13, s2, keep, w);
    if (ls.seed != ceepuq::kDefaultSeed || ls.l != l || ls.E != E || ls.nn != nn)
      fail("layer sizes header", (double)ls.seed, l);
    for (int e = 0; e < E; ++e) {
      if (ls.keep[e] != keep[e]) fail("keep", e, ls.keep[e]);
      // w1 / w3 on the expert's own cuts: ceepuq_expert_strips of its records (the layer's split when not kept)
      std::vector<int> se(nn + 1);
      if (keep[e])
        ceepuq_expert_strips(recs[(size_t)e * 3].data(), recs[(size_t)e * 3 + 1].data(), nn, w, s13, se.data());
      else
        se = s13;
      if (ls.strips13(e) != se) fail("expert cuts", e, 0);
      for (int n = 0; n < nn; ++n) {
        size_t nb = 0;
        for (int m = 0; m < 3; ++m) {
          const std::vector<int>& sp = m < 2 ? se : s2;
          std::vector<uint8_t> a(recs[(size_t)e * 3 + m].size() + 64);
          uint8_t* rec = a.data() + (64 - ((uintptr_t)a.data() & 63));
          memcpy(rec, recs[(size_t)e * 3 + m].data(), recs[(size_t)e * 3 + m].size());
          const size_t want = keep[e] && sp[n + 1] > sp[n] ? ceepuq::slice_record(rec, sp[n], sp[n + 1], nullptr) : 0;
          const size_t got = ls.sz[((size_t)e * 3 + m) * nn + n];
          if (got != want) fail("slice size", (double)got, (double)want);
          nb += ceepuq::align_up(want);
        }
        if (ls.node_bytes(e, n) != nb) fail("node_bytes", (double)ls.node_bytes(e, n), (double)nb);
      }
    }
  }
}

void test_placement(const std::string& dir) {
  const std::string p = dir + "/placement.json";
  FILE* f = fopen(p.c_str(), "wb");
  fputs(
      "{\"kind\": \"ceepuq_placement\", \"nodes\": 8, \"node_weights\": [1, 1, 1, 1, 1, 1, 1, 1], \"ddr\": "
      "[\"l3.e17\", "
      "\"l39.e383\", \"l0.e0\"]}",
      f);
  fclose(f);
  const CeepuqPlacement pl = ceepuq_placement_load(p);
  if (pl.nodes != 8 || pl.node_weights.size() != 8 || pl.ddr.size() != 3)
    fail("placement fields", pl.nodes, (double)pl.ddr.size());
  if (!pl.in_ddr(3, 17) || !pl.in_ddr(39, 383) || !pl.in_ddr(0, 0) || pl.in_ddr(3, 18)) fail("placement in_ddr", 0, 0);
  if (!ceepuq_placement_load("").path.empty() || !ceepuq_placement_load("").ddr.empty()) fail("no plan", 0, 0);
  if (ceepuq_placement_path("x.json", dir) != "x.json") fail("option first", 0, 0);
  if (ceepuq_placement_path("", dir) != p) fail("<dir>/placement.json", 0, 0);
  if (!ceepuq_placement_path("", dir + "/none").empty()) fail("no plan file", 0, 0);
}

void test_coldest(std::mt19937& rng) {
  int checked = 0;
  for (int it = 0; it < 200; ++it) {
    const int nn = 4 + 4 * (int)(rng() % 2);
    MemFit f;
    f.init(nn);
    std::uniform_real_distribution<double> u(0, 1);
    for (int n = 0; n < nn; ++n) {
      f.ddr_group[n] = n * 2 / nn;
      f.hbm[n][kFitAttn] = 1e9 * (1 + u(rng));
      f.hbm[n][kFitKv] = 1e8;
    }
    std::vector<CeepuqCand> cands;
    for (int l = 0; l < 4; ++l)
      for (int e = 0; e < 32; ++e) {
        CeepuqCand x;
        x.l = l, x.e = e;
        x.p = (rng() % 50) / 400.0;  // ties on purpose
        x.bytes.resize(nn);
        for (int n = 0; n < nn; ++n) f.hbm[n][kFitCeepuq] += x.bytes[n] = 1e7 * (0.5 + u(rng));
        cands.push_back(x);
      }
    for (int n = 0; n < nn; ++n) f.hbm_cap[n] = f.node_total(n) * (0.6 + 0.45 * u(rng));
    const bool no_ddr_node = it % 7 == 3, unknown = it % 11 == 5;
    if (no_ddr_node) f.ddr_group[0] = -1, f.hbm_cap[0] = f.node_total(0) - 1;  // over, and DDR cannot help it
    if (unknown) f.hbm_cap[nn - 1] = -1;
    std::vector<CeepuqCand> c0 = cands;
    MemFit f0 = f;
    const int moved = fit_ceepuq_ddr_coldest(f, cands);
    // every node with a DDR group fits, unless every candidate moved
    bool fits = true;
    for (int n = 0; n < nn; ++n)
      if (f.ddr_group[n] >= 0 && f.hbm_cap[n] >= 0 && f.node_total(n) > f.hbm_cap[n] * (1 + 1e-12)) fits = false;
    if (!fits && moved != (int)cands.size()) fail("fit after the coldest moves", it, moved);
    // exactly the coldest prefix
    std::vector<size_t> ord(cands.size());
    for (size_t i = 0; i < ord.size(); ++i) ord[i] = i;
    std::stable_sort(ord.begin(), ord.end(), [&](size_t a, size_t b) {
      return c0[a].p != c0[b].p ? c0[a].p < c0[b].p : c0[a].l != c0[b].l ? c0[a].l < c0[b].l : c0[a].e < c0[b].e;
    });
    for (size_t k = 0; k < ord.size(); ++k)
      if (cands[ord[k]].ddr != ((int)k < moved)) fail("not the coldest prefix", it, (double)k);
    // minimal: with the last moved one back in node memory some DDR-grouped node is over
    if (moved > 0) {
      const CeepuqCand& last = cands[ord[moved - 1]];
      bool over = false;
      for (int n = 0; n < nn; ++n)
        if (f.ddr_group[n] >= 0 && f.hbm_cap[n] >= 0 && f.node_total(n) + last.bytes[n] > f.hbm_cap[n]) over = true;
      if (!over) fail("moved one more than needed", it, moved);
    }
    // byte conservation
    for (int n = 0; n < nn; ++n)
      if (std::fabs(f.hbm[n][kFitCeepuq] + f.ddr_ceepuq[n] - f0.hbm[n][kFitCeepuq]) > 1)
        fail("CEEPUQ bytes lost", it, n);
    ++checked;
    if (it == 0) fmt::print("{}", f.table("example fit"));
  }
  // only a node without DDR over its capacity: nothing to move
  MemFit f;
  f.init(2);
  f.ddr_group = {-1, 0};
  f.hbm[0][kFitCeepuq] = 2e9, f.hbm[1][kFitCeepuq] = 1e9;
  f.hbm_cap = {1e9, 2e9};
  std::vector<CeepuqCand> c(1);
  c[0].bytes = {1e8, 1e8};
  if (fit_ceepuq_ddr_coldest(f, c) != 0) fail("moved for a node without DDR", 0, 0);
  if (f.violations().empty()) fail("violations() misses node 0", 0, 0);
  fmt::print("  fit_ceepuq_ddr_coldest: {} random fits\n", checked);
}

// 7. hugetlb pages credited to the capacity
void test_huge(std::mt19937& rng) {
  constexpr size_t G = size_t(1) << 30, M = size_t(2) << 20, DB = (size_t(1) << 29) - M;
  auto sum = [](const std::vector<FitBlock>& v) {
    size_t t = 0;
    for (const FitBlock& b : v) t += b.bytes;
    return t;
  };
  {  // node tier 5.3 GiB: [5 GiB, 1 GiB pages allowed] + one tail
    const size_t T = 5 * G + 3 * G / 10;
    const auto v = ceepuq_tier_blocks(T, SIZE_MAX);
    if (v.size() != 2 || v[0].bytes != 5 * G || !v[0].allow_1g || v[1].allow_1g)
      fail("node tier blocks", (double)v.size(), 0);
    HugePools p{5 * G, 0};  // the pack's leftover 1 GiB pages: the whole-GiB block, nothing for the tail
    size_t got = 0;
    for (const FitBlock& b : v) got += hugetlb_take(b, p);
    if (got != 5 * G || p.g1 != 0) fail("1 GiB pool: whole-GiB block only", (double)got, (double)p.g1);
    HugePools q{4 * G,
                6 * G};  // 1 GiB pool too small for the block (all or nothing) → 2 MiB pool takes it, then the tail
    got = 0;
    for (const FitBlock& b : v) got += hugetlb_take(b, q);
    if (q.g1 != 4 * G || got != sum(v) || q.m2 != 6 * G - sum(v)) fail("2 MiB fallback", (double)got, (double)q.m2);
  }
  {  // DDR tier 7.2 GiB with a pool of 5 pages: 5 GiB from the pool
    const auto v = ceepuq_tier_blocks(7 * G + G / 5, DB);
    HugePools p{5 * G, 0};
    size_t got = 0;
    for (const FitBlock& b : v) got += hugetlb_take(b, p);
    if (got != 5 * G || p.g1 != 0) fail("DDR tier: partial 1 GiB pool used page by page", (double)got, (double)p.g1);
  }
  {  // 20 GiB of free 1 GiB pages and no CEEPUQ: no credit at all (KV / Engram cache / tails cannot use them)
    HugePools p{20 * G, 0};
    size_t got = 0;
    for (const FitBlock& b : ceepuq_tier_blocks(0, SIZE_MAX)) got += hugetlb_take(b, p);
    for (const FitBlock& b : ceepuq_tier_blocks(G / 3, SIZE_MAX)) got += hugetlb_take(b, p);  // tail only: never 1 GiB
    if (got != 0 || p.g1 != 20 * G) fail("no whole-GiB block, no 1 GiB pages", (double)got, 0);
  }
  int checked = 0;
  for (int it = 0; it < 2000; ++it) {
    const size_t T = std::uniform_int_distribution<size_t>(1, 12 * G)(rng) & ~size_t(63);
    const bool ddr = it & 1;
    const auto v = ceepuq_tier_blocks(T, ddr ? DB : SIZE_MAX);
    const size_t s = sum(v);
    if (s < T || s > T + 2 * M) fail("tier blocks cover the tier", (double)s, (double)T);
    for (size_t i = 0; i < v.size(); ++i) {
      const size_t ng = ddr ? T / G : (T >= G);  // DDR: one 1 GiB block per whole GiB; node tier: one whole-GiB block
      if (v[i].allow_1g != (i < ng)) fail("only the leading whole-GiB blocks allow 1 GiB pages", (double)i, 0);
      if (v[i].allow_1g && v[i].bytes % G) fail("whole-GiB block", (double)v[i].bytes, 0);
      if (ddr && v[i].allow_1g && v[i].bytes != G) fail("DDR: 1 GiB per block", (double)v[i].bytes, 0);
      if (!v[i].allow_1g && v[i].bytes % M) fail("tail in 2 MiB pages", (double)v[i].bytes, 0);
      if (ddr && !v[i].allow_1g && v[i].bytes > DB) fail("DDR tail below 512 MiB", (double)v[i].bytes, 0);
    }
    HugePools p{std::uniform_int_distribution<size_t>(0, 12)(rng) * G,
                std::uniform_int_distribution<size_t>(0, 6144)(rng) * M};
    const HugePools p0 = p;
    size_t got = 0;
    for (const FitBlock& b : v) {
      const HugePools before = p;
      const size_t t = hugetlb_take(b, p);
      if (t && t != (before.g1 - p.g1) + (before.m2 - p.m2)) fail("take == pool decrease", (double)t, 0);
      if (t && t < b.bytes) fail("whole block or nothing", (double)t, (double)b.bytes);
      if (!t && ((b.allow_1g && before.g1 >= b.bytes) || before.m2 >= b.bytes)) fail("missed a pool that fits", 0, 0);
      got += t;
    }
    if (got > p0.g1 + p0.m2) fail("took more than the pools", (double)got, 0);
    ++checked;
  }
  fmt::print("  hugetlb share: {} random tiers\n", checked);
}

// 8. modelled CEEPUQ layers
void test_model(const std::string& dir, std::mt19937& rng, const std::string& models) {
  const int E = 5, D = 512, I = 384, nn = 4, l = 3;
  for (double bpw : {2.0, 2.7, 3.25, 4.0}) {
    std::vector<std::vector<uint8_t>> recs;
    const std::string path = write_layer(dir + "/L3.ceepuq", l, E, D, I, 7, rng, recs, bpw);
    std::vector<int> s13, s2;
    ceepuq_node_strips(I, D, nn, {}, s13, s2);
    const std::vector<uint8_t> keep = {1, 0, 1, 1, 1};
    const CeepuqLayerSizes a = ceepuq_layer_sizes(l, path, E, D, I, s13, s2, keep);
    const CeepuqLayerSizes b = ceepuq_layer_sizes_model(l, E, D, I, s13, s2, keep, bpw);
    // the model skips unkept experts in its diffusion, the file does not: compare on a file of kept experts only
    const CeepuqLayerSizes c = ceepuq_layer_sizes_model(l, E, D, I, s13, s2, {}, bpw);
    const CeepuqLayerSizes d = ceepuq_layer_sizes(l, path, E, D, I, s13, s2, {});
    // the model's slices are on the layer's split, the records' on each expert's own cuts (ceepuq_expert_strips): w2
    // slices equal, w1 / w3 bytes over the nodes equal up to the slices' header rounding
    for (int e = 0; e < E; ++e)
      for (int m = 0; m < 3; ++m) {
        size_t tc = 0, td = 0;
        for (int n = 0; n < nn; ++n) {
          const size_t k = ((size_t)e * 3 + m) * nn + n;
          if (m == 2 && c.sz[k] != d.sz[k]) fail("modelled w2 slice == the record's", bpw, (double)n);
          tc += c.sz[k], td += d.sz[k];
        }
        const size_t tol = (size_t)nn * (2 * (size_t)(D / ceepuq::kBlk) + 64);
        if ((tc > td ? tc - td : td - tc) > tol) fail("modelled w1 / w3 bytes == the records'", (double)tc, (double)td);
      }
    for (int e = 0; e < E; ++e)
      for (int n = 0; n < nn; ++n)
        if (!keep[e] && (b.node_bytes(e, n) || a.node_bytes(e, n))) fail("unkept expert sized", e, n);
    remove(path.c_str());
  }
  const std::string p = models + "/dsv41-flash/config.json";
  if (!file_exists(p)) {
    fmt::print("  (no {}: DSV4.1-Flash CEEPUQ total skipped)\n", p);
    return;
  }
  const Dsv4Config c = Dsv4Config::from_hf(Json::parse(read_file(p)));
  std::vector<int> s13, s2;
  ceepuq_node_strips(c.moe_inter, c.dim, 8, {}, s13, s2);
  const CeepuqLayerSizes ls = ceepuq_layer_sizes_model(0, c.n_experts, c.dim, c.moe_inter, s13, s2, {}, 2.70);
  double layer = 0, mx = 0, mn = 1e30;
  for (int n = 0; n < 8; ++n) {
    double nb = 0;
    for (int e = 0; e < c.n_experts; ++e) nb += (double)ls.node_bytes(e, n);
    layer += nb, mx = std::max(mx, nb), mn = std::min(mn, nb);
  }
  const double tot = layer * c.n_layers + (double)c.n_layers * 8 * ceepuq_basis_bytes(c.dim, c.moe_inter);
  const double w = 3.0 * c.dim * c.moe_inter * c.n_experts * c.n_layers;
  fmt::print(
      "  DSV4.1-Flash CEEPUQ at 2.70 bpw (modelled): {:.2f} GB ({:.4f} bit/w incl. slice headers, bases), node spread "
      "{:.4f} %\n",
      tot / 1e9, tot * 8 / w, 100 * (mx - mn) / mx);
  if (std::fabs(tot / 1e9 - 184.0) > 0.6) fail("DSV4.1-Flash CEEPUQ total at 2.70 bpw vs 184.0 GB", tot / 1e9, 184.0);
  for (size_t b : {size_t(0), size_t(1), size_t(2) << 20, (size_t(5) << 30) + 12345})
    if (pack_alloc_rounding(b) >= (size_t(2) << 20) || (b + pack_alloc_rounding(b)) % (size_t(2) << 20))
      fail("pack_alloc_rounding", (double)b, (double)pack_alloc_rounding(b));
}

}  // namespace

int main(int argc, char** argv) {
  const std::string models = argc > 1 ? argv[1] : "tests/data";
  std::mt19937 rng(25);
  std::string tmpl = (std::filesystem::temp_directory_path() / "test_dsv4_fit.XXXXXX").string();
  XENO_CHECK(mkdtemp(tmpl.data()), "mkdtemp {}", tmpl);
  const std::string dir = tmpl;
  fmt::print("test_dsv4_fit (scratch {})\n", dir);
  test_kv(models);
  test_items();
  test_strips();
  test_layer_sizes(dir, rng);
  test_placement(dir);
  test_coldest(rng);
  test_huge(rng);
  test_model(dir, rng, models);
  remove((dir + "/L9.ceepuq").c_str());
  remove((dir + "/placement.json").c_str());
  rmdir(dir.c_str());
  fmt::print("test_dsv4_fit: {}\n", g_fail ? "FAIL" : "PASS");
  return g_fail ? 1 : 0;
}
