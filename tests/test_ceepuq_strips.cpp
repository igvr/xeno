// Node cuts of CEEPUQ experts (model/ceepuq_place.h ceepuq_expert_strips) on a directory of layer files: every
// expert's w1 / w3 cuts start at 0, end at the last strip, rise and sit at ring pairs; an expert with the same tile
// bytes in every ring pair takes the layer's even split; the node slices of every matrix together hold its whole
// record's tiles; the tiers' size classes agree across nodes; the per-node bytes of each layer, balanced and even, are
// reported (max / mean node).
//   build/tests/test_ceepuq_strips <ceepuq dir> [layers = 0-39] [nodes = 8]      ends with "ALL OK"
// e.g. test_ceepuq_strips <pack>/ceepuq (reads the layer files' headers and records only).
#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "core/common.h"
#include "kernels/cpu/ceepuq.h"
#include "model/ceepuq_place.h"
#include "model/moe_cpu.h"

using namespace xeno;

int main(int argc, char** argv) {
  if (argc < 2) {
    fmt::print(stderr, "usage: test_ceepuq_strips <ceepuq dir> [layers 0-39] [nodes 8]\n");
    return 2;
  }
  const std::string dir = argv[1];
  int l0 = 0, l1 = 39;
  if (argc > 2) sscanf(argv[2], "%d-%d", &l0, &l1);
  const int nn = argc > 3 ? atoi(argv[3]) : 8;
  int fails = 0, layers = 0;
  double worst_bal = 0, worst_even = 0;
  for (int l = l0; l <= l1; ++l) {
    const std::string path = dir + "/L" + std::to_string(l) + ".ceepuq";
    if (!file_exists(path)) continue;
    CeepuqFileMap f(path, false);
    ceepuq::LayerHeader lh;
    memcpy(&lh, f.p, sizeof lh);
    const int E = lh.E, D = lh.D, I = lh.I;
    std::vector<int> s13, s2;
    ceepuq_node_strips(I, D, nn, {}, s13, s2);
    const std::vector<uint8_t> keep = ceepuq_layer_records(path);
    const CeepuqLayerSizes p = ceepuq_layer_sizes(l, path, E, D, I, s13, s2, keep);
    const uint64_t* off = (const uint64_t*)(f.p + sizeof lh);
    std::vector<double> bal(nn, 0), even(nn, 0);
    int uneven = 0;
    for (int e = 0; e < E; ++e) {
      if (!p.keep[e]) continue;
      const std::vector<int> s = p.strips13(e);
      bool ok = s[0] == 0 && s[nn] == I / 16;
      for (int n = 0; n < nn; ++n) ok = ok && s[n] <= s[n + 1] && s[n] % 2 == 0;
      bool same = true;
      for (int n = 0; n <= nn; ++n) same = same && s[n] == s13[n];
      uneven += !same;
      // each node slice's size == the layer table's; the slices together hold the record's tiles
      for (int m = 0; m < 2; ++m) {
        const uint8_t* rec = f.p + off[(size_t)e * 3 + m];
        ceepuq::MatHeader mh;
        memcpy(&mh, rec, sizeof mh);
        const uint8_t* km = rec + sizeof mh;
        const int ncb = mh.Kd / ceepuq::kBlk;
        size_t tiles = 0;
        for (int n = 0; n < nn; ++n) {
          if (s[n + 1] == s[n]) continue;
          const size_t b = ceepuq::slice_record(rec, s[n], s[n + 1], nullptr);
          const int ph2 = s[n] & 7;
          tiles += b - ceepuq::mat_header_bytes(16 * (s[n + 1] - s[n]), mh.Kd, ph2) - ceepuq::kRecTail;
          ok = ok && b == p.sz[((size_t)e * 3 + m) * nn + n];
          bal[n] += (double)b;
          even[n] += (double)ceepuq::slice_record(rec, s13[n], s13[n + 1], nullptr);
        }
        ok = ok && tiles == ceepuq::strip_offset(km, ncb, 0, mh.N / 16);
      }
      if (!ok) {
        if (fails < 10) {
          fmt::print("FAIL layer {} expert {}: cuts", l, e);
          for (int v : s) fmt::print(" {}", v);
          fmt::print("\n");
        }
        ++fails;
      }
    }
    // per-node w1 + w3 bytes, max / mean node, for the balanced and the even cuts
    auto spread = [&](const std::vector<double>& v) {
      double mx = 0, sum = 0;
      for (double x : v) mx = std::max(mx, x), sum += x;
      return sum > 0 ? mx / (sum / nn) : 1.0;
    };
    const double sb = spread(bal), se = spread(even);
    worst_bal = std::max(worst_bal, sb), worst_even = std::max(worst_even, se);
    fmt::print(
        "layer {:2}: {} experts with records, {} off the even split; w1 + w3 bytes max / mean node: balanced {:.4f}, "
        "even {:.4f}\n",
        l, (int)std::count(keep.begin(), keep.end(), 1), uneven, sb, se);
    ++layers;
  }
  // the tiers' size classes (ceepuq_tier_pad + MoeTier::classify, as the loader runs them): exact classes put every
  // expert in the same class on every node (the nodes' tiers take the same decisions); slot-total classes are each
  // node's own
  {
    std::vector<CeepuqLayerSizes> ls;
    for (int l = l0; l <= l1; ++l) {
      const std::string path = dir + "/L" + std::to_string(l) + ".ceepuq";
      if (!file_exists(path)) continue;
      CeepuqFileMap f(path, false);
      ceepuq::LayerHeader lh;
      memcpy(&lh, f.p, sizeof lh);
      std::vector<int> s13, s2;
      ceepuq_node_strips(lh.I, lh.D, nn, {}, s13, s2);
      ls.push_back(ceepuq_layer_sizes(l, path, lh.E, lh.D, lh.I, s13, s2, ceepuq_layer_records(path)));
    }
    ceepuq_tier_pad(ls, nn, MoeTier::kSpare, MoeTier::kExactClasses);
    std::vector<int> of0;
    size_t nc0 = 0;
    double pad = 0, tot = 0, spare = 0;
    bool same = true, exact = false;
    for (int n = 0; n < nn; ++n) {
      std::vector<std::array<size_t, 3>> sz;
      std::vector<size_t> caps;
      for (const CeepuqLayerSizes& p : ls)
        for (int e = 0; e < p.E; ++e) {
          if (!p.keep[e]) continue;
          const std::array<size_t, 3> b = {p.sz[((size_t)e * 3) * nn + n], p.sz[((size_t)e * 3 + 1) * nn + n],
                                           p.sz[((size_t)e * 3 + 2) * nn + n]};
          if (!b[0] || !b[1] || !b[2]) continue;
          sz.push_back(b), caps.push_back(p.node_bytes(e, n));
          pad += (double)p.node_pad(e, n), tot += (double)p.node_bytes(e, n);
        }
      const MoeTier::Classes k = MoeTier::classify(sz, caps, MoeTier::kSpare);
      spare += (double)MoeTier::spare_bytes(sz, caps, MoeTier::kSpare);
      if (n == 0)
        of0 = k.of, nc0 = k.cap.size(), exact = k.exact;
      else
        same = same && k.of == of0 && k.cap.size() == nc0 && k.exact == exact;
    }
    fmt::print(
        "tier size classes: {}, {} classes on node 0, the same expert classes on every node: {}; padding {:.3f} GB, "
        "spare slots {:.3f} GB (of {:.2f} GB of slots)\n",
        exact ? "exact" : "slot totals per node", nc0, same ? "yes" : "no", pad / 1e9, spare / 1e9, tot / 1e9);
    fails += exact && !same;
  }
  // a flat record keeps the even split
  {
    const int N = 2304, Kd = 4096, nr = N / ceepuq::kBlk, nc = Kd / ceepuq::kBlk;
    std::vector<uint8_t> r(sizeof(ceepuq::MatHeader) + (size_t)nr * nc, 5);
    ceepuq::MatHeader mh;
    mh.N = N, mh.Kd = (uint16_t)Kd, mh.flags = 0;
    memcpy(r.data(), &mh, sizeof mh);
    std::vector<int> s13, s2, s(nn + 1);
    ceepuq_node_strips(N, Kd, nn, {}, s13, s2);
    ceepuq_expert_strips(r.data(), r.data(), nn, {}, s13, s.data());
    bool same = true;
    for (int n = 0; n <= nn; ++n) same = same && s[n] == s13[n];
    fmt::print("flat record (every region K2 5): {}\n", same ? "even split" : "FAIL: moved");
    fails += !same;
  }
  fmt::print("{} layers; worst max / mean node bytes: balanced {:.4f}, even {:.4f}\n", layers, worst_bal, worst_even);
  if (fails)
    fmt::print("FAIL ({})\n", fails);
  else
    fmt::print("ALL OK\n");
  return fails ? 1 : 0;
}
