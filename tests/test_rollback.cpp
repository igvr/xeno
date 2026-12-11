// Recording + rollback(keep) leaves the model in exactly the state of having processed only the kept tokens (window
// ring, compressors, indexer caches): A records a verify forward of K tokens and rolls back to `keep`, B feeds only the
// kept tokens; both continue with the same two tokens and their logits must agree (|d| < 1e-4). K defaults to
// kDecodeMaxT, the largest verify step the engine makes. A also gets the engine's prefill lookahead hints
// (prefetch_next: DSV4.1 Engram rows), including one for the rejected continuation that the rollback makes wrong
// (dropped by the row reader); B gets none: hints never change results.
//   build/tests/test_rollback <pack> [layers lo-hi = 0-3] [prompt tokens = 126] [K] [--chunk N = 256] [test flags]
// A prompt of more than 2048 tokens exercises the indexer's top-k. Test flags: tests/test_flags.h. Prints ROLLBACK OK.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "core/check.h"
#include "kernels/cpu/gemv.h"
#include "model/dsv4.h"
#include "model/engram.h"
#include "test_flags.h"

using namespace xeno;
int main(int argc, char** argv) {
  const TestFlags flags = take_test_flags(argc, argv);
  int chunk = 256;  // prefill chunk
  std::vector<const char*> pos;
  for (int i = 1; i < argc; ++i) {
    if (strcmp(argv[i], "--chunk")) {
      pos.push_back(argv[i]);
      continue;
    }
    XENO_CHECK(i + 1 < argc, "--chunk needs a value");
    chunk = atoi(argv[++i]);
  }
  XENO_CHECK(!pos.empty(), "usage: test_rollback <pack> [lo-hi] [prompt] [K] [--chunk N]");
  int lo = 0, hi = 3;
  if (pos.size() > 1) sscanf(pos[1], "%d-%d", &lo, &hi);
  const int P = pos.size() > 2 ? atoi(pos[2]) : 126, K = pos.size() > 3 ? atoi(pos[3]) : kDecodeMaxT;
  Pack pack(pos[0], LoadMode::Mmap);
  ThreadPool pool(topology());
  Dsv4Options o;
  flags.apply(o);
  o.max_seq = std::max(1024, P + 64);
  o.max_chunk = chunk;
  o.layer_lo = lo;
  o.layer_hi = hi;
  o.drafter = false;
  Dsv4Model A(pack, pool, o), B(pack, pool, o);
  std::mt19937 r(3);
  std::vector<int32_t> toks(P + K + 4);
  for (auto& t : toks) t = 1000 + r() % 100000;
  int V = A.vocab();
  bool ok = true;
  for (int keep : {1, 2, 4, 6, 9, 13, K}) {
    if (keep > K) continue;
    A.reset();
    B.reset();
    std::vector<float> la(V), lb(V), lv((size_t)K * V);
    for (int p0 = 0; p0 < P; p0 += o.max_chunk) {
      const int e = std::min(P, p0 + o.max_chunk);
      A.prefetch_next(toks.data() + e, e < P ? std::min(o.max_chunk, P - e) : K);  // the next chunk / the verify call
      A.forward(toks.data() + p0, std::min(o.max_chunk, P - p0), p0, nullptr);
      B.forward(toks.data() + p0, std::min(o.max_chunk, P - p0), p0, nullptr);
    }
    // A: verify K tokens with recording, keep `keep`
    A.set_recording(true);
    A.prefetch_next(toks.data() + P + K, 2);  // as if all K were accepted: wrong after the rollback
    A.forward(toks.data() + P, K, P, lv.data(), K);
    A.set_recording(false);
    A.rollback(keep);
    // B: just the kept tokens
    B.forward(toks.data() + P, keep, P, nullptr);
    // both continue with 2 new tokens (different from the rejected ones)
    std::vector<int32_t> cont = {77777, 4242};
    A.forward(cont.data(), 2, P + keep, la.data(), 1);
    B.forward(cont.data(), 2, P + keep, lb.data(), 1);
    double md = 0;
    for (int v = 0; v < V; ++v) md = std::max(md, (double)std::fabs(la[v] - lb[v]));
    printf("  keep=%d: max |Δlogit| = %.3g %s\n", keep, md, md < 1e-4 ? "ok" : "FAIL");
    ok &= md < 1e-4;
  }
  EngramRows::Stats es;
  if (A.engram_stats(es))
    printf(
        "  Engram rows (A): %llu batches (%llu inline), %llu prefetched, %llu adopted, %llu dropped, %llu skipped, "
        "%llu cancelled\n",
        (unsigned long long)es.batches, (unsigned long long)es.inline_batches, (unsigned long long)es.prefetched,
        (unsigned long long)es.adopted, (unsigned long long)es.dropped, (unsigned long long)es.skipped,
        (unsigned long long)es.cancelled);
  printf("%s\n", ok ? "ROLLBACK OK" : "ROLLBACK MISMATCH");
  return ok ? 0 : 1;
}
