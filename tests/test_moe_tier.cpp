// CEEPUQ expert tiers (model/moe_tier.h MoeTier) driven the way the MoE flow drives them on its worker-copy path: per
// step the used experts' use(), a promotion of every used DDR expert that gets a node-memory slot (records copied,
// PackedMat::data repointed), the demotions, reap(). Synthetic experts with patterned records, exact size classes (a
// few record sizes, the uniform-rate packs) and slot-total classes (every expert its own record sizes, few totals:
// per-region rates). After every step: every expert's records intact at PackedMat::data, its tier flag where they lie,
// its records inside a slot that holds them, no two experts or free slots overlapping; at the end restore() puts every
// expert back in its plan slot, intact.
//   build/tests/test_moe_tier [steps = 3000]      ends with "ALL OK"
#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

#include "core/check.h"
#include "core/common.h"
#include "model/moe_cpu.h"

using namespace xeno;

namespace {

uint8_t pat(int e, int m, size_t i) { return (uint8_t)((e * 131 + m * 31 + i * 7 + (i >> 8)) ^ 0x5A); }
size_t al(size_t b) { return (b + 63) & ~size_t(63); }

struct Range {
  const uint8_t* p;
  size_t n;
};

int run(bool variable, int steps, std::mt19937& rng) {
  const int E = variable ? 600 : 400, kHbm = E * 2 / 3;
  std::vector<std::array<size_t, 3>> sz(E);
  for (int e = 0; e < E; ++e)
    for (int m = 0; m < 3; ++m) {
      // variable: 64 B multiples between 1 and 3 KB per record; exact: one of three record sizes per expert
      const size_t b = variable ? 64 * (16 + rng() % 32) : 64 * (16 + 16 * (e % 3));
      sz[e][m] = b;
    }
  size_t hb = 0, db = 0;
  for (int e = 0; e < E; ++e) (e < kHbm ? hb : db) += MoeTier::slot_bytes(sz[e]);
  std::vector<uint8_t> hbm(hb + 64), ddr(db + 64);
  uint8_t* hp = (uint8_t*)(((uintptr_t)hbm.data() + 63) & ~(uintptr_t)63);
  uint8_t* dp = (uint8_t*)(((uintptr_t)ddr.data() + 63) & ~(uintptr_t)63);
  std::vector<ColLinear> cl((size_t)E * 3);
  for (int e = 0; e < E; ++e) {
    uint8_t*& p = e < kHbm ? hp : dp;
    for (int m = 0; m < 3; ++m) {
      ColLinear& c = cl[(size_t)e * 3 + m];
      c.part.assign(1, PackedMat{});
      c.part[0].data = p;
      c.part[0].bytes = sz[e][m];
      c.ddr = e >= kHbm;
      for (size_t i = 0; i < sz[e][m]; ++i) p[i] = pat(e, m, i);
      p += al(sz[e][m]);
    }
  }
  MoeTier t;
  t.init(0, 1, 200.0, 2);
  for (int e = 0; e < E; ++e) t.add(0, e, &cl[(size_t)e * 3], &cl[(size_t)e * 3 + 1], &cl[(size_t)e * 3 + 2]);
  XENO_CHECK(t.finish(8), "no DDR memory for the spare slots");
  const uint8_t *h0 = (const uint8_t*)(((uintptr_t)hbm.data() + 63) & ~(uintptr_t)63), *h1 = h0 + hb;
  int fails = 0;
  auto fail = [&](const char* what, int e) {
    if (fails++ < 10) fmt::print("  FAIL {}: {}, expert {}\n", variable ? "variable" : "exact", what, e);
  };
  auto check = [&]() {
    std::vector<Range> r;
    for (int e = 0; e < E; ++e) {
      const MoeTier::Ent& en = *t.find(0, e);
      const uint8_t* b = cl[(size_t)e * 3].part[0].data;
      for (int m = 0; m < 3; ++m) {
        const uint8_t* p = cl[(size_t)e * 3 + m].part[0].data;
        if (p != b + (m ? al(sz[e][0]) + (m > 1 ? al(sz[e][1]) : 0) : 0)) fail("records not back to back", e);
        for (size_t i = 0; i < sz[e][m]; i += 61)
          if (p[i] != pat(e, m, i)) {
            fail("record bytes", e);
            break;
          }
      }
      const bool in_hbm = b >= h0 && b < h1;
      if (in_hbm == (en.ddr != 0)) fail("tier flag", e);
      if (cl[(size_t)e * 3].ddr != (en.ddr != 0)) fail("ColLinear::ddr", e);
      if (en.cap < MoeTier::slot_bytes(sz[e])) fail("slot smaller than its records", e);
      r.push_back({b, en.cap});
    }
    for (const MoeTier::Class& C : t.cls) {
      for (const MoeTier::Slot& s : C.free_hbm) r.push_back({s.rec[0], s.cap});
      for (const MoeTier::Slot& s : C.free_ddr) r.push_back({s.rec[0], s.cap});
    }
    std::sort(r.begin(), r.end(), [](const Range& a, const Range& b) { return a.p < b.p; });
    for (size_t i = 1; i < r.size(); ++i)
      if (r[i - 1].p + r[i - 1].n > r[i].p) {
        fail("slots overlap", -1);
        break;
      }
  };
  check();
  // skewed use: expert popularity ~ 1 / rank over a rank order that drifts every 500 steps
  std::vector<int> order(E);
  for (int e = 0; e < E; ++e) order[e] = e;
  std::shuffle(order.begin(), order.end(), rng);
  std::vector<double> w(E);
  for (int i = 0; i < E; ++i) w[i] = 1.0 / (i + 1);
  std::discrete_distribution<int> pick(w.begin(), w.end());
  uint64_t promo = 0, demo = 0;
  for (int s = 1; s <= steps; ++s) {
    if (s % 500 == 0) std::shuffle(order.begin(), order.end(), rng);
    const uint64_t epoch = (uint64_t)s;
    t.tick(8);
    std::vector<int> used;
    for (int k = 0; k < 8; ++k) used.push_back(order[pick(rng)]);
    std::sort(used.begin(), used.end());
    used.erase(std::unique(used.begin(), used.end()), used.end());
    int nd = 0;
    for (int e : used) {
      MoeTier::Ent& en = *t.find(0, e);
      t.use(en, 1.0, epoch);
      if (!en.ddr) continue;
      ++nd;
      MoeTier::Slot to;
      if (t.promote(en, to)) {
        for (int m = 0; m < 3; ++m) {
          memcpy(to.rec[m], en.pm[m]->data, en.b[m]);
          en.pm[m]->data = to.rec[m];
        }
        ++promo;
      }
    }
    MoeTier::Move mv[kMoeTierMoves];
    const int n = t.demote(nd, epoch, mv, kMoeTierMoves);
    for (int k = 0; k < n; ++k) {
      MoeTier::Ent& en = t.ents[mv[k].ent];
      for (int m = 0; m < 3; ++m) {
        memcpy(mv[k].to.rec[m], mv[k].from.rec[m], en.b[m]);
        en.pm[m]->data = mv[k].to.rec[m];
      }
    }
    demo += n;
    t.reap();
    t.sync_flags();
    if (s % 50 == 0 || s == steps) check();
  }
  t.restore();
  check();
  for (int e = 0; e < E; ++e) {
    const MoeTier::Ent& en = *t.find(0, e);
    if (cl[(size_t)e * 3].part[0].data != en.home.rec[0] || en.ddr != en.home_ddr || en.cap != en.home.cap)
      fail("not home after restore", e);
  }
  size_t spare = 0;
  for (const MoeTier::Class& C : t.cls) spare += C.free_ddr.size();
  fmt::print(
      "{}: {} experts, {} classes, {} spare slots ({:.1f} KB); {} steps: {} promotions, {} demotions; "
      "restore: every expert home: {}\n",
      variable ? "slot-total classes (every expert its own record sizes)" : "exact classes (three record sizes)", E,
      t.cls.size(), spare, t.spare_mem.size / 1e3, steps, promo, demo, fails ? "FAIL" : "ok");
  if (t.exact == variable) {
    fmt::print("  FAIL: classify chose {} classes\n", t.exact ? "exact" : "variable");
    ++fails;
  }
  return fails;
}

}  // namespace

int main(int argc, char** argv) {
  const int steps = argc > 1 ? atoi(argv[1]) : 3000;
  std::mt19937 rng(7);
  int fails = run(false, steps, rng);
  fails += run(true, steps, rng);
  if (fails)
    fmt::print("FAIL ({})\n", fails);
  else
    fmt::print("ALL OK\n");
  return fails ? 1 : 0;
}
