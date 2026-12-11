// Block verification (runtime/block_verify.h) on a toy model: vocabulary of 3, target and drafter distributions per
// prefix from a hash, up to 4 drafts per step with a causal stop (draft j + 1 is made or not from X^j only, as the
// engine's gate), the copy drafter's point masses as a second drafter. 4M generations of 3 tokens each:
//   1. the 27 outcomes' frequencies match the target's probabilities (|z| < 5 each, and the chi-square);
//   2. block verification keeps at least token verification's drafts per step;
//   3. the harness sees a fault: a stop that looks at the sampled draft it drops breaks (1) (the copy drafter's draft
//      is a function of its prefix: that stop is causal there, and is only printed).
//   build/tests/test_block_verify      ends with "ALL OK" (24M generations on one thread, ~15 s)
#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "runtime/block_verify.h"

using namespace xeno;

namespace {

constexpr int V = 3, L = 3, B = 4;

uint64_t mix(uint64_t x) {
  x ^= x >> 33, x *= 0xff51afd7ed558ccdull, x ^= x >> 33, x *= 0xc4ceb9fe1a85ec53ull, x ^= x >> 33;
  return x;
}
uint64_t key(const std::vector<int>& s, uint64_t salt) {
  uint64_t h = salt;
  for (int t : s) h = mix(h * 31 + (uint64_t)t + 1);
  return mix(h ^ (s.size() * 0x9e3779b97f4a7c15ull));
}
// a distribution per prefix: target sharp-ish, drafter a noisy copy of it
void dist(const std::vector<int>& s, bool target, double* p) {
  const uint64_t h = key(s, 1);
  double tot = 0;
  for (int v = 0; v < V; ++v) {
    const double a = (double)((mix(h + (uint64_t)v) >> 11) * 0x1.0p-53) + 0.02;
    double x = a * a;
    if (!target) x = 0.6 * x + 0.4 * (double)((mix(key(s, 2) + (uint64_t)v) >> 11) * 0x1.0p-53);
    p[v] = x, tot += x;
  }
  for (int v = 0; v < V; ++v) p[v] /= tot;
}
int draw(const double* p, double u) {
  double c = 0;
  for (int v = 0; v < V; ++v)
    if (u < (c += p[v])) return v;
  return V - 1;
}

enum class Mode { Block, Token, BlockNonCausal };

struct Run {
  std::vector<long> count = std::vector<long>(27, 0);
  double steps = 0, kept = 0;
};

// one generation of L tokens; copy: the drafter proposes its argmax as a point mass
void generate(std::mt19937_64& rng, Mode mode, bool copy, Run& run) {
  std::uniform_real_distribution<double> U(0, 1);
  std::vector<int> out;
  while ((int)out.size() < L) {
    // draft: causal stop from the prefix so far
    std::vector<int> ctx = out, X;
    std::vector<std::array<double, V>> Q, P;
    for (int j = 0; j < B; ++j) {
      if (j > 0 && mix(key(ctx, 3)) % 4 == 0) break;  // stop before drawing draft j + 1, from X^j
      std::array<double, V> q;
      dist(ctx, false, q.data());
      int x;
      if (copy) {
        x = (int)(std::max_element(q.begin(), q.end()) - q.begin());
        q.fill(0), q[x] = 1;
      } else {
        x = draw(q.data(), U(rng));
      }
      Q.push_back(q), X.push_back(x), ctx.push_back(x);
    }
    if (mode == Mode::BlockNonCausal && !X.empty() && X.back() == 0) X.pop_back(), Q.pop_back();  // looks at the draft
    const int k = (int)X.size();
    ctx = out;
    for (int i = 0; i <= k; ++i) {  // P_i behind X^i
      std::array<double, V> p;
      dist(ctx, true, p.data());
      P.push_back(p);
      if (i < k) ctx.push_back(X[i]);
    }
    std::vector<double> r(k), eta(k);
    for (int i = 0; i < k; ++i) r[i] = P[i][X[i]] / Q[i][X[i]], eta[i] = U(rng);
    int tau;
    double w = 1;
    std::array<double, V> res;
    if (mode == Mode::Token) {
      tau = 0;
      while (tau < k && eta[tau] < std::min(1.0, r[tau])) ++tau;
    } else {
      bool filled;
      tau = block_verify(
          k, r.data(), eta.data(),
          [&](int i, double wi) {
            double s = 0;
            for (int v = 0; v < V; ++v) s += res[v] = std::max(0.0, wi * P[i][v] - Q[i][v]);
            return s;
          },
          w, filled);
    }
    for (int i = 0; i < tau; ++i) out.push_back(X[i]);
    int y;
    if (tau == k) {
      y = draw(P[k].data(), U(rng));
    } else {
      double s = 0;
      for (int v = 0; v < V; ++v) s += res[v] = std::max(0.0, w * P[tau][v] - Q[tau][v]);
      for (int v = 0; v < V; ++v) res[v] = s > 0 ? res[v] / s : P[tau][v];
      y = draw(res.data(), U(rng));
    }
    out.push_back(y);
    run.steps++, run.kept += tau;
  }
  run.count[out[0] * 9 + out[1] * 3 + out[2]]++;
}

// worst |z| and chi-square of the counts against the target's probabilities
void score(const Run& run, long n, double& zmax, double& chi) {
  zmax = 0, chi = 0;
  for (int o = 0; o < 27; ++o) {
    std::vector<int> s;
    double p = 1, d[V];
    for (int i = 0; i < L; ++i) {
      const int t = o / (int)std::pow(3, L - 1 - i) % 3;
      dist(s, true, d);
      p *= d[t];
      s.push_back(t);
    }
    const double e = p * n, z = (run.count[o] - e) / std::sqrt(e * (1 - p));
    zmax = std::max(zmax, std::fabs(z));
    chi += (run.count[o] - e) * (run.count[o] - e) / e;
  }
}

}  // namespace

int main() {
  const long N = 4000000;
  int fails = 0;
  for (int copy = 0; copy < 2; ++copy) {
    Run rb, rt, rn;
    std::mt19937_64 g1(11 + copy), g2(12 + copy), g3(13 + copy);
    for (long i = 0; i < N; ++i) {
      generate(g1, Mode::Block, copy, rb);
      generate(g2, Mode::Token, copy, rt);
      generate(g3, Mode::BlockNonCausal, copy, rn);
    }
    double zb, cb, zt, ct, zn, cn;
    score(rb, N, zb, cb);
    score(rt, N, zt, ct);
    score(rn, N, zn, cn);
    // chi-square, 26 degrees of freedom: 54.05 is its 0.999 quantile
    const bool ok_b = zb < 5 && cb < 54.05, ok_t = zt < 5 && ct < 54.05,
               more = rb.kept / rb.steps >= rt.kept / rt.steps;
    const bool caught = !(zn < 5 && cn < 54.05);
    fmt::print(
        "{} drafter: block |z| {:.2f} chi2 {:.1f}, {:.4f} drafts kept per step; token |z| {:.2f} chi2 {:.1f}, "
        "{:.4f}; non-causal stop |z| {:.1f} chi2 {:.0f} ({})\n",
        copy ? "copy   " : "sampled", zb, cb, rb.kept / rb.steps, zt, ct, rt.kept / rt.steps, zn, cn,
        caught ? "caught" : "NOT caught");
    if (!ok_b) ++fails, fmt::print("FAIL block verification's outputs are not the target's distribution\n");
    if (!ok_t) ++fails, fmt::print("FAIL token verification's outputs are not the target's distribution\n");
    if (!more) ++fails, fmt::print("FAIL block verification kept fewer drafts than token verification\n");
    if (!copy && !caught) ++fails, fmt::print("FAIL the harness does not see a non-causal stop\n");
  }
  if (fails)
    fmt::print("{} FAILED\n", fails);
  else
    fmt::print("ALL OK\n");
  return fails ? 1 : 0;
}
