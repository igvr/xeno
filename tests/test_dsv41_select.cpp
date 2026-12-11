// DeepSeek-V4.1 indexer selection (model/dsv41_select.h; portable: runs natively anywhere).
//   build/tests/test_dsv41_select [torch_dump.bin]      ends with "DSV41 SELECT OK"
// 1. The engine's structure (model/dsv4_attention.cpp): threads own 64-key blocks (here a scattered assignment),
//    masked layers score the 16-key groups holding a token's candidate (cmask_groups), threads keep per token a sorted
//    local top-k (idx_key) of the keys they scored (+ the top-CK blocks of 8 at the candidate source), and a k-way
//    merge (key heap) picks the k best of the union — against a direct implementation of model.py's rule on whole score
//    rows (Indexer.forward + select_candidate_blocks), for the candidate source and a masked index source, prefill
//    chunks at any start position, with and without score ties (the engine's tie rule makes every split agree).
// 2. With a dump of model.py's selections made by torch on tie-free scores (format at the reader in main): the direct
//    implementation and the engine split against torch itself.
#include <fmt/format.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <string>

#include "model/dsv41_select.h"

using namespace xeno;

namespace {

struct Case {
  int P, T, r, K, CK, CB;
  std::vector<float> s1, s2;  // [T][W] scores of the candidate source / of the masked layer (W = (P + T) / r)
  int W() const { return (P + T) / r; }
  int nvis(int t) const { return (P + t + 1) / r; }
};
struct Sel {
  std::vector<std::vector<int>> sel1, sel2;  // per token: selected keys, ascending
  std::vector<std::vector<uint8_t>> cand;    // per token: candidate flag of each block (all reachable when within CK)
};

// model.py on whole rows (the semantics; idx_better breaks ties)
Sel direct(const Case& c) {
  Sel o;
  const int W = c.W();
  for (int t = 0; t < c.T; ++t) {
    const int n = c.nvis(t), nb = (n + c.CB - 1) / c.CB;
    std::vector<uint8_t> cand((W + c.CB - 1) / c.CB, 0);
    if (nb <= c.CK) {
      for (int b = 0; b < nb; ++b) cand[b] = 1;
    } else {
      std::vector<IdxCand> bl;
      idx_block_max(&c.s1[(size_t)t * W], 0, n, n, c.CB, bl);
      std::sort(bl.begin(), bl.end(), idx_better);
      for (int i = 0; i < c.CK; ++i) cand[bl[i].j] = 1;
    }
    auto top = [&](const float* s, bool masked) {
      std::vector<IdxCand> v;
      for (int j = 0; j < n; ++j)
        if (!masked || cand[j / c.CB]) v.push_back({s[j], j});
      std::sort(v.begin(), v.end(), idx_better);
      std::vector<int> r;
      for (int i = 0; i < std::min<int>(c.K, (int)v.size()); ++i) r.push_back(v[i].j);
      std::sort(r.begin(), r.end());
      return r;
    };
    o.sel1.push_back(top(&c.s1[(size_t)t * W], false));
    o.sel2.push_back(top(&c.s2[(size_t)t * W], true));
    o.cand.push_back(cand);
  }
  return o;
}

// the engine's split: NT threads, scattered ownership of 64-key blocks, sorted local lists, k-way merges
Sel engine(const Case& c, int NT, uint32_t salt) {
  Sel o;
  const int W = c.W(), T = c.T, K = c.K, CK = c.CK, CB = c.CB;
  const int nvis_last = c.nvis(T - 1), nblk = (nvis_last + 63) / 64;
  std::vector<std::vector<int>> mine(NT);
  for (int kb = 0; kb < nblk; ++kb) mine[(kb * 7 + salt) % NT].push_back(kb);
  const int words = ((W + CB - 1) / CB + 31) / 32 + 1;
  std::vector<uint32_t> cmask((size_t)T * words, 0xA5A5A5A5u);  // stale bits: only the reachable words are written
  std::vector<uint8_t> call(T, 0);
  o.sel1.resize(T);
  o.sel2.resize(T);
  for (int pass = 0; pass < 2; ++pass) {  // 0: candidate source, 1: masked layer
    const bool csrc = pass == 0, ucand = pass == 1;
    const std::vector<float>& S = csrc ? c.s1 : c.s2;
    auto groups_of = [&](int t, int kb) { return cmask_groups(&cmask[(size_t)t * words], kb, c.nvis(t), CB, call[t]); };
    std::vector<std::vector<std::vector<uint64_t>>> lk(NT, std::vector<std::vector<uint64_t>>(T)), lb = lk;
    for (int th = 0; th < NT; ++th) {
      std::vector<int> m = mine[th];
      if (ucand) {  // the engine's step union (its blocks ascend; the scattered assignment here does too)
        std::vector<uint8_t> mgrp;
        std::vector<uint32_t> uw;
        std::vector<int64_t> mwords;
        cmask_step_union(
            {T, K, CB, cmask.data(), words, call.data()}, [&](int t) { return (int64_t)c.nvis(t); }, m, mgrp, uw,
            mwords);
      }
      for (int t = 0; t < T; ++t) {
        const int n = c.nvis(t);
        if (n <= K) continue;
        const bool all = !ucand || call[t];
        for (int kb : m) {
          const int64_t j0 = (int64_t)kb * 64;
          if (j0 >= n) continue;
          const unsigned gm = ucand ? groups_of(t, kb) : 15u;  // the groups the engine scores (block-sparse)
          if (!gm) continue;
          const int jn = (int)std::min<int64_t>(64, n - j0);
          idx_local_keys(&S[(size_t)t * W + j0], j0, jn, gm, &cmask[(size_t)t * words], all, CB, lk[th][t]);
          if (csrc && !cand_all(n, CB, CK)) idx_block_max_keys(&S[(size_t)t * W + j0], j0, jn, n, CB, lb[th][t]);
        }
        idx_keep_best_keys(lk[th][t], K);
        if (csrc) idx_keep_best_keys(lb[th][t], CK);
      }
    }
    for (int t = 0; t < T; ++t) {  // merge
      const int n = c.nvis(t);
      std::vector<const uint64_t*> lists(NT);
      std::vector<int> lens(NT);
      if (csrc) {
        call[t] = cand_all(n, CB, CK);
        if (!call[t]) {
          for (int th = 0; th < NT; ++th) lists[th] = lb[th][t].data(), lens[th] = (int)lb[th][t].size();
          std::vector<int> cut(NT);  // the engine's set selection (idx_kway_top_set)
          cmask_from_lists(lists.data(), lens.data(), NT, CK, (n + CB - 1) / CB, &cmask[(size_t)t * words], cut.data());
        }
      }
      std::vector<int>& sel = csrc ? o.sel1[t] : o.sel2[t];
      if (n <= K) {
        for (int j = 0; j < n; ++j) sel.push_back(j);
        continue;
      }
      for (int th = 0; th < NT; ++th) lists[th] = lk[th][t].data(), lens[th] = (int)lk[th][t].size();
      idx_kway_merge_keys(lists.data(), lens.data(), NT, K, [&](uint64_t x) { sel.push_back(idx_key_j(x)); });
      std::sort(sel.begin(), sel.end());
    }
  }
  for (int t = 0; t < T; ++t) {
    const int n = c.nvis(t), nb = (n + CB - 1) / CB;
    std::vector<uint8_t> cand((W + CB - 1) / CB, 0);
    for (int b = 0; b < nb; ++b) cand[b] = call[t] || cmask_bit(&cmask[(size_t)t * words], b);
    o.cand.push_back(cand);
  }
  return o;
}

bool same(const Sel& a, const Sel& b, const char* what, int ci) {
  for (size_t t = 0; t < a.sel1.size(); ++t)
    if (a.sel1[t] != b.sel1[t] || a.sel2[t] != b.sel2[t] || a.cand[t] != b.cand[t]) {
      fmt::print("  case {} token {}: {} differ (source {}/{} keys, masked {}/{}, candidates {})\n", ci, t, what,
                 a.sel1[t].size(), b.sel1[t].size(), a.sel2[t].size(), b.sel2[t].size(),
                 a.cand[t] == b.cand[t] ? "same" : "differ");
      return false;
    }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  int bad = 0, ncase = 0;
  std::mt19937 rng(41);
  std::normal_distribution<float> nd;
  // (P, T, r, K, CK, CB): candidates bind once a token reaches > CK·CB keys; (CK − 1)·CB + 1 ≥ K as v41_setup requires
  const int shapes[][6] = {{0, 300, 1, 16, 8, 8},  {517, 40, 1, 16, 8, 8},  {1200, 1, 1, 24, 4, 8},
                           {999, 8, 2, 16, 8, 8},  {0, 257, 2, 8, 4, 4},    {4000, 3, 1, 64, 32, 8},
                           {64, 64, 1, 16, 16, 2}, {3001, 17, 1, 33, 6, 16}};
  for (const auto& sh : shapes)
    for (int ties = 0; ties < 2; ++ties)
      for (int NT : {1, 3, 7, 16}) {
        Case c{sh[0], sh[1], sh[2], sh[3], sh[4], sh[5], {}, {}};
        const size_t n = (size_t)c.T * c.W();
        c.s1.resize(n);
        c.s2.resize(n);
        for (size_t i = 0; i < n; ++i) {  // ties: scores on a coarse grid (many equal values; idx_better decides)
          c.s1[i] = ties ? std::round(nd(rng) * 2) / 2 : nd(rng);
          c.s2[i] = ties ? std::round(nd(rng) * 2) / 2 : nd(rng);
        }
        const Sel d = direct(c), e = engine(c, NT, (uint32_t)(ncase * 13 + 5));
        bad += !same(d, e, "engine split vs direct", ncase);
        ++ncase;
      }
  fmt::print("engine split / merge vs model.py rule: {} of {} cases differ\n", bad, ncase);
  {  // striped_thread_blocks (the engine's owned_blocks) == the scan of every block through striped_node + split
    int sbad = 0, scase = 0;
    const size_t unit = 4 * 1088;  // a 64-key block of the grouped index cache
    for (int nn : {1, 2, 8})
      for (size_t stripe :
           {unit * 1, unit * 7, unit * 482, (size_t)4096 * 1088 / 4 * 17})  // multiples of the unit, and not
        for (int64_t nblk : {0, 1, 5, 481, 482, 483, 3000, 16384, 16401})
          for (int lthreads : {1, 2, 14}) {
            std::vector<int> ref, got;
            for (int node = 0; node < nn; ++node)
              for (int ltid = 0; ltid < lthreads; ++ltid) {
                ref.clear();
                std::vector<int> nb;
                for (int64_t b = 0; b < nblk; ++b)
                  if ((int)(((size_t)b * unit / stripe) % (size_t)nn) == node) nb.push_back((int)b);
                const int64_t n = (int64_t)nb.size(), q = n / lthreads, r = n % lthreads;
                const int64_t b0 = q * ltid + std::min<int64_t>(ltid, r), e0 = b0 + q + (ltid < r ? 1 : 0);
                ref.assign(nb.begin() + b0, nb.begin() + e0);
                striped_thread_blocks(nblk, stripe, unit, nn, node, ltid, lthreads, got);
                if (got != ref) {
                  if (sbad < 5)
                    fmt::print("striped_thread_blocks nn {} stripe {} nblk {} node {} thread {}/{}: {} vs {} blocks\n",
                               nn, stripe, nblk, node, ltid, lthreads, got.size(), ref.size());
                  ++sbad;
                }
                ++scase;
              }
          }
    fmt::print("striped_thread_blocks vs the per-block scan: {} of {} cases differ\n", sbad, scase);
    bad += sbad;
  }
  if (argc > 1) {  // torch dump: int32 ncase, then per case int32 P T r K CK CB, float s1[T][W], s2[T][W], and per
                   // token int32 n1, keys…, int32 n2, keys…, uint8 cand[nblocks] (model.py's selections)
    FILE* f = fopen(argv[1], "rb");
    if (!f) {
      fmt::print("cannot open {}\n", argv[1]);
      return 1;
    }
    int32_t nc = 0, tbad = 0;
    auto rd = [&](void* p, size_t n) {
      if (fread(p, 1, n, f) != n) {
        fmt::print("short dump\n");
        exit(1);
      }
    };
    rd(&nc, 4);
    for (int ci = 0; ci < nc; ++ci) {
      int32_t h[6];
      rd(h, sizeof h);
      Case c{h[0], h[1], h[2], h[3], h[4], h[5], {}, {}};
      c.s1.resize((size_t)c.T * c.W());
      c.s2.resize(c.s1.size());
      rd(c.s1.data(), c.s1.size() * 4);
      rd(c.s2.data(), c.s2.size() * 4);
      Sel ts;
      for (int t = 0; t < c.T; ++t) {
        for (auto* v : {&ts.sel1, &ts.sel2}) {
          int32_t k;
          rd(&k, 4);
          std::vector<int32_t> keys(k);
          rd(keys.data(), (size_t)k * 4);
          v->push_back(std::vector<int>(keys.begin(), keys.end()));
        }
        std::vector<uint8_t> cand((c.W() + c.CB - 1) / c.CB);
        rd(cand.data(), cand.size());
        ts.cand.push_back(cand);
      }
      const Sel d = direct(c), e = engine(c, 5, (uint32_t)ci);
      tbad += !same(ts, d, "torch vs direct", ci);
      tbad += !same(ts, e, "torch vs engine split", ci);
    }
    fclose(f);
    fmt::print("model.py (torch) vs direct / engine split: {} mismatches over {} cases\n", tbad, nc);
    bad += tbad;
  }
  fmt::print("{}\n", bad ? "DSV41 SELECT FAILED" : "DSV41 SELECT OK");
  return bad ? 1 : 0;
}
