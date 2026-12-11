// Prefix snapshots: save at k, keep decoding (rings / compressors / indexer caches move on), restore, feed a different
// suffix → logits must equal a fresh model fed prefix + suffix with the same chunking. A gets the engine's lookahead
// hints (prefetch_next: DSV4.1 Engram rows; a no-op elsewhere), including one the restore makes wrong; B gets none.
//   build/tests/test_snapshot <pack> [layers lo-hi = 0-3]
// Prints SNAPSHOT OK.
#include <cmath>
#include <cstdio>
#include <random>

#include "core/check.h"
#include "model/dsv4.h"
#include "model/engram.h"
using namespace xeno;

// the lookahead hint (Engram rows of the next tokens)
template <class M>
static void hint(M& A, const int32_t* t, int n) {
  if constexpr (requires { A.prefetch_next(t, n); }) A.prefetch_next(t, n);
}

template <class M>
static bool run(M& A, M& B, int V) {
  std::mt19937 r(7);
  const int K = 200, P1 = 300, S2 = 80, G = 24;
  std::vector<int32_t> p1(P1), suf(S2), gen(G);
  for (auto& t : p1) t = 1000 + r() % 100000;
  for (auto& t : suf) t = 1000 + r() % 100000;
  for (auto& t : gen) t = 1000 + r() % 100000;
  std::vector<float> la(V), lb(V);
  A.reset();
  hint(A, p1.data() + K, P1 - K);  // adopted by the second forward (across the snapshot save)
  A.forward(p1.data(), K, 0, nullptr, 0);
  A.snapshot_save(K);
  A.forward(p1.data() + K, P1 - K, K, nullptr, 0);
  for (int i = 0; i < G; ++i) {
    if (i == G - 1) hint(A, &gen[0], 1);  // the step after this one, which the restore replaces: dropped
    A.forward(&gen[i], 1, P1 + i, nullptr, 0);
  }
  if (!A.snapshot_restore(K)) {
    printf("restore failed\n");
    return false;
  }
  hint(A, &gen[0], 1);  // the decode step after the restored suffix: adopted
  A.forward(suf.data(), S2, K, la.data(), 1);
  B.reset();
  B.forward(p1.data(), K, 0, nullptr, 0);
  B.forward(suf.data(), S2, K, lb.data(), 1);
  double md = 0;
  for (int v = 0; v < V; ++v) md = std::max(md, (double)std::fabs(la[v] - lb[v]));
  // and one more decode step after the restored prefix
  A.forward(&gen[0], 1, K + S2, la.data(), 1);
  B.forward(&gen[0], 1, K + S2, lb.data(), 1);
  for (int v = 0; v < V; ++v) md = std::max(md, (double)std::fabs(la[v] - lb[v]));
  printf("  max |dlogit| restored vs fresh: %.3g\n", md);
  return md == 0;
}

int main(int argc, char** argv) {
  XENO_CHECK(argc >= 2, "usage: test_snapshot <pack> [lo-hi]");
  int lo = 0, hi = 3;
  if (argc > 2) sscanf(argv[2], "%d-%d", &lo, &hi);
  Pack pack(argv[1], LoadMode::Mmap);
  ThreadPool pool(topology());
  bool ok;
  {
    Dsv4Options o;
    o.max_seq = 1024;
    o.max_chunk = 256;
    o.layer_lo = lo;
    o.layer_hi = hi;
    o.drafter = false;
    Dsv4Model A(pack, pool, o), B(pack, pool, o);
    ok = run(A, B, A.vocab());
    EngramStats es;
    if (A.engram_stats(es))
      printf(
          "  Engram rows (A): %llu batches (%llu inline), %llu prefetched, %llu adopted, %llu dropped, %llu skipped, "
          "%llu cancelled\n",
          (unsigned long long)es.batches, (unsigned long long)es.inline_batches, (unsigned long long)es.prefetched,
          (unsigned long long)es.adopted, (unsigned long long)es.dropped, (unsigned long long)es.skipped,
          (unsigned long long)es.cancelled);
  }
  printf("%s\n", ok ? "SNAPSHOT OK" : "SNAPSHOT MISMATCH");
  return ok ? 0 : 1;
}
