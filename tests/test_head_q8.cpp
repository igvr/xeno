// The LM head's int8 copy (kernels/cpu/head_q8.h) on a synthetic head (vocab slice × dim 5120, bf16) and
// activation rows with a few massive dims, M = 1 .. 16 rows:
//   1. the bound: |exact − approx| <= B for every (vocab row, activation row) — exact = the bf16 head GEMV, approx =
//      the Q8B GEMV of the copy on the int16 rows (prints the largest |error| / B);
//   2. one panel's bf16 GEMV alone (the greedy pass's recompute) == the whole matrix's GEMV, bit for bit;
//   3. the selection (rows whose upper bound reaches the largest lower bound, the rest −inf) keeps every row's first
//      largest logit and its index (prints the candidate rows per activation row);
//   4. the copy's norms against a float64 recomputation;
//   5. head_q8_scan (the engine's form of the bound): its lower bound is at most the largest exact logit, every
//      panel's upper bound at least the panel's largest exact logit, a non-finite logit gives NaN; prints its
//      candidate rows beside the scalar bound's.
//   build/tests/test_head_q8      ends with "ALL OK"
#include <fmt/format.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "core/common.h"
#include "kernels/cpu/gemv.h"
#include "kernels/cpu/gguf_quants.h"
#include "kernels/cpu/head_q8.h"

using namespace xeno;

int main() {
  const int64_t N = 8192 + 40, K = 5120;  // a node's slice of the vocabulary (not a multiple of 16)
  std::mt19937 rng(7);
  std::normal_distribution<float> g(0.f, 1.f);
  std::vector<uint16_t> wb((size_t)N * K);
  for (int64_t r = 0; r < N; ++r) {
    const float rs = 0.01f * (0.5f + (float)(r % 97) / 64.f);
    for (int64_t k = 0; k < K; ++k) wb[(size_t)r * K + k] = f32_to_bf16(rs * g(rng) * (k % 1000 == 7 ? 6.f : 1.f));
  }
  PackedMat B;
  B.fmt = WFmt::BF16, B.N = N, B.K = K, B.Np = round_up<int64_t>(N, 16), B.Kp = round_up<int64_t>(K, 128);
  B.bytes = B.panel_bytes() * B.npanels();
  uint8_t* bm = (uint8_t*)aligned_alloc(4096, (B.bytes + 4095) & ~size_t(4095));
  pack_bf16(bm, wb.data(), N, K);
  B.data = bm;
  const size_t qb = head_q8_bytes(N, K);
  uint8_t* qm = (uint8_t*)aligned_alloc(4096, (qb + 4095) & ~size_t(4095));
  std::vector<float> nbuf((size_t)B.Np * 3);
  const HeadQ8Norms nrm(nbuf.data(), B.Np);
  PackedMat Q;
  head_q8_build(B, qm, nrm, Q);
  int fails = 0;
  {  // 4. norms
    double worst = 0;
    std::vector<float> wq((size_t)Q.Np * K);
    unpack_to_f32(Q, wq.data());
    for (int64_t r = 0; r < N; r += 37) {
      double sw = 0, sq = 0, sd = 0;
      for (int64_t k = 0; k < K; ++k) {
        const double w = bf16_to_f32(wb[(size_t)r * K + k]), q = wq[(size_t)r * K + k];
        sw += w * w, sq += q * q, sd += (w - q) * (w - q);
      }
      const bool ok = nrm.w[r] >= std::sqrt(sw) && nrm.wq[r] >= std::sqrt(sq) && nrm.dw[r] >= std::sqrt(sd) &&
                      nrm.w[r] <= std::sqrt(sw) * (1 + 1e-6) + 1e-30 && nrm.dw[r] <= std::sqrt(sd) * (1 + 1e-6) + 1e-30;
      worst = std::max(worst, nrm.dw[r] / std::max(std::sqrt(sw), 1e-30));
      if (!ok)
        ++fails, fmt::print("FAIL norms row {}: {:g} {:g} {:g} vs {:g} {:g} {:g}\n", r, nrm.w[r], nrm.wq[r], nrm.dw[r],
                            std::sqrt(sw), std::sqrt(sq), std::sqrt(sd));
    }
    fmt::print("norms: rounded up, within 1e-6 of float64; largest |w - q| / |w| {:.4f}\n", worst);
  }
  const int np = B.npanels();
  for (int M : {1, 3, 6, 16}) {
    for (int peaked = 0; peaked < 2; ++peaked) {
      std::vector<float> x((size_t)M * K);
      for (int m = 0; m < M; ++m)
        for (int64_t k = 0; k < K; ++k) x[(size_t)m * K + k] = g(rng) * (k % 311 == 5 ? 40.f : 1.f);
      if (peaked)  // a clear winner per row: x along one vocab row
        for (int m = 0; m < M; ++m) {
          const int64_t v = (int64_t)(rng() % N);
          for (int64_t k = 0; k < K; ++k) x[(size_t)m * K + k] += 60.f * bf16_to_f32(wb[(size_t)v * K + k]) / 0.01f;
        }
      void* am = aligned_alloc(64, (act_scratch_bytes(M, K) + 127) & ~size_t(63));
      Act a;
      act_bind(a, am, M, K);
      act_prepare(a, x.data(), K, WFmt::BF16);
      act_prepare(a, x.data(), K, WFmt::Q8B);
      a.large = false;
      std::vector<float> ye((size_t)M * N), ya((size_t)M * N), yp((size_t)M * N);
      gemv(B, a, ye.data(), N, 0, np);
      gemv(Q, a, ya.data(), N, 0, np);
      for (int p = 0; p < np; ++p) gemv(B, a, yp.data(), N, p, p + 1);  // 2.
      if (memcmp(ye.data(), yp.data(), ye.size() * 4))
        ++fails, fmt::print("FAIL M={}: one-panel GEMVs != the whole GEMV\n", M);
      double worst = 0;
      long cand = 0, scand = 0;
      for (int m = 0; m < M; ++m) {
        const HeadQ8Act xa = head_q8_act(a, x.data() + (size_t)m * K, m);
        float lbm = -INFINITY;
        std::vector<float> bnd(N);
        for (int64_t v = 0; v < N; ++v) {
          bnd[v] = head_q8_bound(nrm, v, xa, Q.Kp);
          const float e = ye[(size_t)m * N + v], ap = ya[(size_t)m * N + v];
          worst = std::max(worst, (double)std::fabs(e - ap) / bnd[v]);
          if (!(std::fabs((double)e - ap) <= bnd[v])) {
            if (++fails < 5) fmt::print("FAIL M={} row {} vocab {}: |{:g} - {:g}| > B {:g}\n", M, m, v, e, ap, bnd[v]);
          }
          lbm = std::max(lbm, ap - bnd[v]);
        }
        // 3. the selection keeps the first largest exact logit
        int64_t want = 0, got = -1;
        float best = -INFINITY;
        for (int64_t v = 0; v < N; ++v)
          if (ye[(size_t)m * N + v] > ye[(size_t)m * N + want]) want = v;
        for (int64_t v = 0; v < N; ++v) {
          const bool c = !(ya[(size_t)m * N + v] + bnd[v] < lbm);
          cand += c;
          const float lv = c ? ye[(size_t)m * N + v] : -INFINITY;
          if (lv > best) best = lv, got = v;
        }
        if (got != want) ++fails, fmt::print("FAIL M={} row {}: argmax {}, selection {}\n", M, m, want, got);
        // 5. the scan, over the whole slice and over a part starting at a panel
        for (const int64_t r0 : {(int64_t)0, (int64_t)16 * 37}) {
          std::vector<float> ub((size_t)(N - r0 + 15) / 16);
          const float* am_ = ya.data() + (size_t)m * N;
          const float lb = head_q8_scan(am_, nrm, r0, N, head_q8_coef(xa, Q.Kp), ub.data());
          float emax = -INFINITY;
          for (int64_t v = r0; v < N; ++v) emax = std::max(emax, ye[(size_t)m * N + v]);
          if (!(lb <= emax))
            ++fails, fmt::print("FAIL M={} row {}: scan lower bound {:g} > largest exact {:g}\n", M, m, lb, emax);
          for (size_t i = 0; i < ub.size(); ++i) {
            float pm = -INFINITY;
            for (int64_t v = r0 + 16 * (int64_t)i; v < std::min<int64_t>(N, r0 + 16 * (int64_t)i + 16); ++v)
              pm = std::max(pm, ye[(size_t)m * N + v]);
            if (!(ub[i] >= pm))
              ++fails, fmt::print("FAIL M={} row {} panel {}: scan upper bound {:g} < {:g}\n", M, m, i, ub[i], pm);
            if (r0 == 0) scand += 16 * !(ub[i] < lb);
          }
        }
        {
          std::vector<float> bad(ya.begin() + (size_t)m * N, ya.begin() + (size_t)(m + 1) * N),
              ub((size_t)(N + 15) / 16);
          bad[N / 2] = NAN;
          if (!std::isnan(head_q8_scan(bad.data(), nrm, 0, N, head_q8_coef(xa, Q.Kp), ub.data())))
            ++fails, fmt::print("FAIL M={} row {}: a NaN logit does not make the scan NaN\n", M, m);
        }
      }
      fmt::print(
          "M={:2} {}: max |exact - approx| / B = {:.4f}, candidate rows {:.1f} (scan: {:.1f} in panels) of {} per "
          "activation row\n",
          M, peaked ? "peaked" : "flat  ", worst, (double)cand / M, (double)scand / M, N);
      free(am);
    }
  }
  free(bm), free(qm);
  if (fails)
    fmt::print("{} FAILED\n", fails);
  else
    fmt::print("ALL OK\n");
  return fails ? 1 : 0;
}
