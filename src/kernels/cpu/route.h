// MoE router top-k (DeepSeek-V4 / V4.1 "sqrtsoftplus" gates): score sc[e] = sqrt(softplus(g[e] / temp)), selection by
// biased[e] = sc[e] + bias[e], the k largest in (score descending, index ascending) order — topk_indices(biased).
//
// The scores are libm values (expf, log1pf), and the routing is node-redundant: thread 0 of every node selects per
// token and layer while the node's other threads wait at the barrier behind it. A libm evaluation of all E gates there
// is time every layer waits for, nearly all of it for experts that cannot be selected.
//
// route_topk: a cheap bound before the exact test. A vector approximation of every biased score (relative error
// < 2e-6 on sc, checked by tests/test_route.cpp against libm over the whole input range) gives the k-th largest
// approximate score; only the experts within a margin of it — 16× the approximation's worst error over the row, so
// that no expert outside can reach the exact k-th score — are evaluated with libm, and the top-k is taken among
// those with the reference's total order. The result is the reference's, bit for bit: the same experts in the same
// order with the same libm scores (the test compares them on adversarial rows: ties, 1-ulp neighbours, clusters).
// Rows the bound cannot decide (a NaN / infinite score, more than kRouteMaxCand candidates) take the reference.
#pragma once
#include <cstdint>

namespace xeno {

constexpr int kRouteMaxE = 512;     // experts per layer (the callers' stack arrays)
constexpr int kRouteMaxCand = 64;   // candidates evaluated exactly before a row falls back to the reference

// libm scores of experts [0, E): sc[e] and biased[e] = sc[e] + bias[e] (bias == nullptr: + 0.f)
void route_scores_ref(const float* g, const float* bias, int E, float temp, float* sc, float* biased);
// one expert's score
float route_score(float g, float temp);
// idx[0..k): topk_indices(biased, E, k); sc_sel[j] = sc[idx[j]]. E ≤ kRouteMaxE, 1 ≤ k ≤ min(E, 64).
void route_topk(const float* g, const float* bias, int E, int k, float temp, int32_t* idx, float* sc_sel);
// the same by the reference alone (all E libm scores): what route_topk must return
void route_topk_ref(const float* g, const float* bias, int E, int k, float temp, int32_t* idx, float* sc_sel);
// the bound's approximation of sc for 16 gates at a time over [0, E) (exposed for the test's error sweep)
void route_scores_approx(const float* g, int E, float temp, float* sc);
// rows the calling thread's route_topk calls decided by the bound / handed to the reference (diagnostics, test)
void route_topk_counts(uint64_t& fast, uint64_t& ref);

}  // namespace xeno
