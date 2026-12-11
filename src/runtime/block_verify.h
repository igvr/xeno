// Block verification of a sampled request's drafts (Sun et al., "Block Verification Accelerates Speculative
// Decoding", 2024, Algorithm 2): the drafts kept and the next token have exactly the target's distribution, as with
// token verification, and the expected number of drafts kept is at least token verification's (P(τ >= i | X^i) = w_i,
// the product below, instead of Π_{j<=i} min(1, r_j)).
//   rows i = 0 .. k − 1: P_i = the target's distribution behind the first i drafts, Q_i = the drafter's for
//     draft i + 1, r_i = P_i(X_{i+1}) / Q_i(X_{i+1});
//   w_0 = 1, w_i = min(1, w_{i−1} · r_{i−1});
//   h_k = w_k;  h_i = S_i / (S_i + 1 − w_i) for i < k, S_i = Σ_x max(0, w_i · P_i(x) − Q_i(x));
//   τ = the largest i >= 1 with η_i <= h_i (0: none);
//   then Y ~ the target's row k (τ = k), else Y ~ max(0, w_τ · P_τ − Q_τ) / S_τ.
// The drafts' count k may depend on the drafts themselves as long as the decision to draft i + 1 reads only X^i (the
// engine's causal gate): a stop is a drafter whose next distribution is "no draft" (tests/test_block_verify).
#pragma once
#include <algorithm>
#include <vector>

namespace xeno {

// r[i] (i < k) as above, eta[i] = η_{i+1} (uniform), mass(i, w) = S_i with weight w (i < k; it may leave the residual
// it computed ready for the draw). Returns τ; w_tau = w_τ (1 for τ = 0); filled: the last mass() call was (τ, w_τ).
// h_i <= w_i, so η_i > w_i needs no mass; w_i = 1 makes h_i = 1.
template <class Mass>
int block_verify(int k, const double* r, const double* eta, Mass&& mass, double& w_tau, bool& filled) {
  thread_local std::vector<double> w;
  w.resize((size_t)k + 1);
  w[0] = 1.0;
  for (int i = 1; i <= k; ++i) w[i] = std::min(1.0, w[i - 1] * r[i - 1]);
  filled = false;
  for (int i = k; i >= 1; --i) {
    if (!(eta[i - 1] <= w[i])) continue;
    if (i == k || w[i] >= 1.0) {
      w_tau = w[i];
      return i;
    }
    const double s = mass(i, w[i]);
    if (eta[i - 1] <= s / (s + 1.0 - w[i])) {
      w_tau = w[i];
      filled = true;
      return i;
    }
  }
  w_tau = 1.0;
  return 0;
}

}  // namespace xeno
