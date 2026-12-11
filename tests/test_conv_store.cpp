// Conversation store at the model level: export the complete state of conversation A after K tokens, run another
// conversation B through the same model (overwriting every cache), import A's state and continue — logits must equal
// a fresh model fed A's prefix and the same continuation, bit for bit. K is long enough for the compressed caches and
// the sparse-attention indexer (top-k) to be in use. An import at another position is refused.
//   build/tests/test_conv_store <pack> [layers lo-hi = 0-3] [K = 2600]
// Prints CONV STORE OK.
#include <cmath>
#include <cstdio>
#include <random>

#include "core/check.h"
#include "model/dsv4.h"
using namespace xeno;

template <class M>
static bool run(M& A, M& B, int V, int K) {
  std::mt19937 r(11);
  const int S2 = 80, PB = K + 300, G = 4, CH = 256;
  std::vector<int32_t> pa(K), suf(S2), pb(PB), gen(G);
  for (auto* v : {&pa, &suf, &pb, &gen})
    for (auto& t : *v) t = 1000 + r() % 100000;
  auto feed = [&](M& m, const std::vector<int32_t>& t, int pos0) {
    for (int p = 0; p < (int)t.size(); p += CH)
      m.forward(t.data() + p, std::min<int>(CH, (int)t.size() - p), pos0 + p, nullptr, 0);
  };
  std::vector<float> la(V), lb(V);
  A.reset();
  feed(A, pa, 0);
  std::vector<uint8_t> blob(A.state_size(K));
  double t0 = now_sec();
  A.state_export(K, blob.data());
  double t1 = now_sec();
  A.reset();
  feed(A, pb, 0);  // another conversation overwrites the caches
  for (int i = 0; i < G; ++i) A.forward(&gen[i], 1, PB + i, nullptr, 0);
  double t2 = now_sec();
  if (!A.state_import(K, blob.data(), blob.size())) {
    printf("import failed\n");
    return false;
  }
  double t3 = now_sec();
  A.forward(suf.data(), S2, K, la.data(), 1);
  B.reset();
  feed(B, pa, 0);
  B.forward(suf.data(), S2, K, lb.data(), 1);
  double md = 0;
  for (int v = 0; v < V; ++v) md = std::max(md, (double)std::fabs(la[v] - lb[v]));
  for (int i = 0; i < G; ++i) {  // decode steps after the resumed prefix
    A.forward(&gen[i], 1, K + S2 + i, la.data(), 1);
    B.forward(&gen[i], 1, K + S2 + i, lb.data(), 1);
    for (int v = 0; v < V; ++v) md = std::max(md, (double)std::fabs(la[v] - lb[v]));
  }
  printf("  state after %d tokens: %s (export %.1f ms, import %.1f ms); max |dlogit| resumed vs fresh: %.3g\n", K,
         human_bytes((double)blob.size()).c_str(), (t1 - t0) * 1e3, (t3 - t2) * 1e3, md);
  // a blob is refused at another position
  if (A.state_import(K + 1, blob.data(), blob.size())) {
    printf("  import accepted a wrong position\n");
    return false;
  }
  return md == 0;
}

int main(int argc, char** argv) {
  XENO_CHECK(argc >= 2, "usage: test_conv_store <pack> [lo-hi] [K]");
  int lo = 0, hi = 3;
  if (argc > 2) sscanf(argv[2], "%d-%d", &lo, &hi);
  const int K = argc > 3 ? atoi(argv[3]) : 2600;
  Pack pack(argv[1], LoadMode::Mmap);
  ThreadPool pool(topology());
  bool ok;
  {
    Dsv4Options o;
    o.max_seq = 4096;
    o.max_chunk = 256;
    o.layer_lo = lo;
    o.layer_hi = hi;
    Dsv4Model A(pack, pool, o), B(pack, pool, o);
    ok = run(A, B, A.vocab(), K);
  }
  printf("%s\n", ok ? "CONV STORE OK" : "CONV STORE MISMATCH");
  return ok ? 0 : 1;
}
