// hadamard(): the zmm path must be bit-identical to the scalar butterfly (same stages, pairing and order) for
// every n it handles, then cycles per call for n = 128 (DSV4 indexer: every q head and compressed key).
//   build/tests/test_hadamard      ends with "HADAMARD OK"
#include <fmt/format.h>
#include <x86intrin.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "kernels/cpu/ops.h"

using namespace xeno;

static void hadamard_scalar(float* x, int n, float scale) {
  for (int h = 1; h < n; h <<= 1)
    for (int i = 0; i < n; i += 2 * h)
      for (int j = i; j < i + h; ++j) {
        float a = x[j], b = x[j + h];
        x[j] = a + b;
        x[j + h] = a - b;
      }
  for (int i = 0; i < n; ++i) x[i] *= scale;
}

int main() {
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::uniform_real_distribution<float> ud(-1.f, 1.f);
  int bad = 0;
  for (int n : {16, 32, 64, 128, 256, 512}) {
    for (int trial = 0; trial < 2000; ++trial) {
      std::vector<float> a(n), b;
      for (int i = 0; i < n; ++i) {
        float v = trial % 3 == 0 ? nd(rng) : ud(rng) * std::ldexp(1.f, (int)(rng() % 60) - 30);  // wide exponents
        if (trial % 7 == 0 && i % 13 == 0) v = 0.f;
        if (trial % 11 == 0 && i == 5) v = -0.f;
        a[i] = v;
      }
      b = a;
      const float sc = 1.f / std::sqrt((float)n);
      hadamard(a.data(), n, sc);
      hadamard_scalar(b.data(), n, sc);
      if (std::memcmp(a.data(), b.data(), n * 4)) {
        if (bad++ < 5) fmt::print("MISMATCH n={} trial={}\n", n, trial);
      }
    }
    fmt::print("n={:<4} bit-identical to scalar: {}\n", n, bad ? "NO" : "yes");
  }
  // timing, n = 128, 64 vectors in flight (one decode step's index heads)
  const int n = 128, V = 64, IT = 20000;
  std::vector<float> buf(n * V), keep(n * V);
  for (auto& v : buf) v = nd(rng);
  keep = buf;
  auto run = [&](auto f) {
    double best = 1e30;
    for (int rep = 0; rep < 5; ++rep) {
      buf = keep;
      uint64_t t0 = __rdtsc();
      for (int it = 0; it < IT; ++it)
        for (int h = 0; h < V; ++h) f(buf.data() + h * n, n, 0.0883883f);
      best = std::min(best, (double)(__rdtsc() - t0) / ((double)IT * V));
    }
    return best;
  };
  const double ts = run(hadamard_scalar), tv = run(hadamard);
  fmt::print("n=128: scalar {:.1f} ref-cycles/call, zmm {:.1f} ref-cycles/call ({:.1f}x)\n", ts, tv, ts / tv);
  fmt::print("{}\n", bad ? "HADAMARD FAIL" : "HADAMARD OK");
  return bad ? 1 : 0;
}
