// MoE router top-k with a vector bound (kernels/cpu/route.h) against the reference that scores every expert with
// libm: the same experts, in the same order, with the same scores, bit for bit — on ordinary rows and on rows built
// to break a bound (ties, 1-ulp neighbours, clusters around the k-th score, cancelling biases, extreme and non-finite
// gates). Also the approximation's error over the gate range, against the bound route.cpp assumes (2e-6 relative).
//   build/tests/test_route      ends with "ROUTE OK"
#include <fmt/format.h>

#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include "core/check.h"
#include "core/common.h"
#include "kernels/cpu/route.h"

using namespace xeno;

int main() {
  std::mt19937 rng(5);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::uniform_real_distribution<float> ud(0.f, 1.f);

  // ---- 1. approximation error: a dense sweep of the range where softplus bends, and every binade beyond it
  double worst = 0;
  float worst_g = 0, worst_t = 1;
  long swept = 0;
  auto sweep = [&](const std::vector<float>& g, float temp) {
    std::vector<float> a(g.size());
    route_scores_approx(g.data(), (int)g.size(), temp, a.data());
    for (size_t i = 0; i < g.size(); ++i) {
      const float ex = route_score(g[i], temp);
      ++swept;
      if (!(ex > 1e-18f)) {  // underflow: the exact score is (near) zero, the approximation must be too
        XENO_CHECK(std::fabs(a[i] - ex) < 1e-17f, "approximation at gate {:g} (temp {:g}): {:g} vs {:g}", g[i], temp,
                   a[i], ex);
        continue;
      }
      const double rel = std::fabs((double)a[i] - ex) / ex;
      if (rel > worst) worst = rel, worst_g = g[i], worst_t = temp;
    }
  };
  for (float temp : {1.f, 0.7f, 2.f, 0.05f}) {
    std::vector<float> g;
    for (int i = 0; i < 4000000; ++i) g.push_back(-130.f + 200.f * (float)i / 4000000.f + 1e-4f * ud(rng));
    for (int e = -40; e < 100; ++e)
      for (int i = 0; i < 2000; ++i) {
        const float v = std::ldexp(1.f + ud(rng), e);
        g.push_back(v);
        g.push_back(-v);
      }
    g.push_back(0.f);
    g.push_back(-0.f);
    g.push_back(20.f);
    g.push_back(std::nextafter(20.f, 21.f));
    sweep(g, temp);
  }
  fmt::print("approximation: {} gates, worst relative error {:.3g} (gate {:g}, temp {:g}); bound 2e-6\n", swept, worst,
             worst_g, worst_t);
  XENO_CHECK(worst < 5e-7, "approximation error {:.3g}: route.cpp assumes 2e-6 with a 4x reserve", worst);

  // ---- 2. rows
  long rows = 0, differ = 0;
  uint64_t f0, r0, f1, r1;
  auto check = [&](const std::vector<float>& g, const float* bias, int E, int k, float temp, const char* what) {
    int32_t ia[64], ib[64];
    float sa[64], sb[64];
    route_topk(g.data(), bias, E, k, temp, ia, sa);
    route_topk_ref(g.data(), bias, E, k, temp, ib, sb);
    ++rows;
    if (memcmp(ia, ib, 4 * k) || memcmp(sa, sb, 4 * k)) {
      ++differ;
      fmt::print("DIFFER ({}): E {} k {} temp {:g}\n  bound:", what, E, k, temp);
      for (int j = 0; j < k; ++j) fmt::print(" {}:{:.9g}", ia[j], sa[j]);
      fmt::print("\n  ref:  ");
      for (int j = 0; j < k; ++j) fmt::print(" {}:{:.9g}", ib[j], sb[j]);
      fmt::print("\n");
    }
  };
  // ordinary rows: the share the bound decides
  route_topk_counts(f0, r0);
  for (int cse = 0; cse < 20000; ++cse) {
    const int E = cse % 3 == 0 ? 384 : cse % 3 == 1 ? 128 : 32 + (int)(rng() % 481);
    const int k = cse % 3 == 0 ? 6 : cse % 3 == 1 ? 3 : 1 + (int)(rng() % 24);  // (k > 16: route_topk's full top-k)
    std::vector<float> g(E), b(E);
    const float sg = std::exp(nd(rng));
    for (auto& v : g) v = nd(rng) * sg + nd(rng);
    for (auto& v : b) v = 0.05f * nd(rng);
    check(g, cse % 2 ? b.data() : nullptr, E, k, cse % 7 == 0 ? 0.5f : 1.f, "ordinary");
  }
  route_topk_counts(f1, r1);
  fmt::print("ordinary rows: {} by the bound, {} by the reference\n", f1 - f0, r1 - r0);
  XENO_CHECK((f1 - f0) > 19 * (r1 - r0), "the bound decides too few ordinary rows");
  // adversarial rows
  const float inf = std::numeric_limits<float>::infinity(), qnan = std::numeric_limits<float>::quiet_NaN();
  for (int cse = 0; cse < 60000; ++cse) {
    const int E = 32 + (int)(rng() % 481), k = 1 + (int)(rng() % std::min(16, E / 2));
    std::vector<float> g(E), b(E);
    const int kind = cse % 12;
    const float base = nd(rng) * 4.f, sg = std::exp(nd(rng) * 2.f);
    for (auto& v : g) v = base + nd(rng) * sg;
    for (auto& v : b) v = 0.05f * nd(rng);
    const float* bias = cse % 2 ? b.data() : nullptr;
    switch (kind) {
      case 0:  // exact duplicates of the top gates
        for (int i = 0; i < E; i += 3) g[i] = g[(i * 7) % E];
        break;
      case 1:  // 1-ulp neighbours
        for (int i = 1; i < E; i += 2) g[i] = std::nextafter(g[i - 1], rng() % 2 ? inf : -inf);
        break;
      case 2:  // a cluster of gates within 1e-7 .. 1e-3 of one value
        for (int i = 0; i < E; ++i)
          if (rng() % 3) g[i] = base + (ud(rng) - 0.5f) * std::ldexp(1.f, -(int)(rng() % 14) - 10);
        break;
      case 3:  // all equal (ties decided by index), with and without bias
        for (auto& v : g) v = base;
        break;
      case 4:  // biases that cancel the score spread: biased scores nearly equal
        for (int i = 0; i < E; ++i) b[i] = -route_score(g[i], 1.f) + 1e-6f * nd(rng);
        bias = b.data();
        break;
      case 5:  // very negative gates: scores underflow to zero / denormals
        for (auto& v : g) v = -80.f - 60.f * ud(rng);
        break;
      case 6:  // large gates (softplus(x) = x beyond 20), huge ones
        for (auto& v : g) v = 15.f + 10.f * ud(rng);
        if (cse % 24 == 6)
          for (int i = 0; i < E; i += 5) g[i] = std::ldexp(1.f + ud(rng), 20 + (int)(rng() % 60));
        break;
      case 7:  // non-finite gates or biases: the reference decides
        g[rng() % E] = cse % 3 == 0 ? inf : cse % 3 == 1 ? -inf : qnan;
        if (cse % 5 == 0) {
          b[rng() % E] = cse % 2 ? inf : qnan;
          bias = b.data();
        }
        break;
      case 8:  // large biases dominate, scores break their ties
        for (int i = 0; i < E; ++i) b[i] = (float)(rng() % 4) * 100.f;
        bias = b.data();
        break;
      case 9:  // the k-th and (k+1)-th gate one ulp apart, the rest far below
        for (auto& v : g) v = -5.f + nd(rng) * 0.1f;
        for (int j = 0; j <= k; ++j) g[rng() % E] = 3.f;
        g[rng() % E] = std::nextafter(3.f, 0.f);
        break;
      case 10:  // huge score with a cancelling bias: the absolute error of the bound is largest here
        for (int i = 0; i < E; ++i) {
          g[i] = 1e6f * (1.f + 1e-3f * nd(rng));
          b[i] = -route_score(g[i], 1.f) + nd(rng) * 1e-3f;
        }
        bias = b.data();
        break;
      default:  // mixtures
        for (int i = 0; i < E; i += 4) g[i] = g[(i + 4) % E];
        for (int i = 2; i < E; i += 9) g[i] = std::nextafter(g[i - 1], inf);
        break;
    }
    check(g, bias, E, k, kind == 11 ? 0.3f + 2.f * ud(rng) : 1.f, "adversarial");
  }
  XENO_CHECK(differ == 0, "{} of {} rows differ from the reference", differ, rows);
  fmt::print("ROUTE OK ({} rows identical to the reference)\n", rows);
  return 0;
}
