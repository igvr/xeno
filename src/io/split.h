// Row split of column-parallel matrices across NUMA nodes at 16-row panel granularity. Shared by the converter and
// the models (both must agree). Optional per-node weights give a node a smaller share (e.g. node 0, which also hosts
// the OS in HBM-only mode); without weights the split is balanced: node n gets panels [P*n/nn, P*(n+1)/nn).
#pragma once
#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace xeno {

// First panel of node n of nn when P panels are split by weights w (balanced without weights).
inline int64_t panel_bound(int64_t P, int n, int nn, const std::vector<double>& w) {
  if (w.empty() || (int)w.size() != nn) return P * n / nn;
  double tot = 0, cum = 0;
  for (int i = 0; i < nn; ++i) tot += w[i];
  for (int i = 0; i < n; ++i) cum += w[i];
  return n >= nn ? P : (int64_t)(P * cum / tot);
}

// [row0, row1) per node
inline std::vector<std::pair<int64_t, int64_t>> panel_split(int64_t N, int nn, const std::vector<double>& w = {}) {
  const int64_t P = (N + 15) / 16;
  std::vector<std::pair<int64_t, int64_t>> r;
  for (int n = 0; n < nn; ++n) {
    int64_t p0 = panel_bound(P, n, nn, w), p1 = panel_bound(P, n + 1, nn, w);
    r.push_back({std::min(N, p0 * 16), std::min(N, p1 * 16)});
  }
  return r;
}

// Weighted split with a fractional rounding offset `phase` in [0, 1): with a different phase per expert (golden-ratio
// sequence, expert_phase) the per-node panel counts dither between neighbours, so that summed over many experts every
// node's share is P * w_n / sum(w) (plain flooring would give the same nodes the extra panel for every expert).
inline std::vector<std::pair<int64_t, int64_t>> panel_split_dither(int64_t N, int nn, const std::vector<double>& w,
                                                                   double phase) {
  if (w.empty() || (int)w.size() != nn) return panel_split(N, nn);
  const int64_t P = (N + 15) / 16;
  double tot = 0;
  for (double v : w) tot += v;
  std::vector<int64_t> b(nn + 1);
  double cum = 0;
  b[0] = 0;
  for (int n = 1; n < nn; ++n) {
    cum += w[n - 1];
    b[n] = std::clamp<int64_t>((int64_t)(P * cum / tot + phase), b[n - 1], P);
  }
  b[nn] = P;
  std::vector<std::pair<int64_t, int64_t>> r;
  for (int n = 0; n < nn; ++n) r.push_back({std::min(N, b[n] * 16), std::min(N, b[n + 1] * 16)});
  return r;
}
inline double expert_phase(int layer, int expert) {
  double x = (double)(layer * 1009 + expert) * 0.6180339887498949;
  return x - (int64_t)x;
}

}  // namespace xeno
