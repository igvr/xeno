// Conversation store deltas at the model level (Dsv4Model::state_export_delta / state_import_delta): conversation A
// after K tokens exported whole (the base W), then S more tokens; its state then exported whole (F) and as a delta on
// W (D). Another conversation overwrites every cache, W + D go back in, and the state exported again must be F byte
// for byte; decode logits after it equal those after an import of F. Several S (inside one compressed entry, across
// entries and indexer groups, more than the window), a delta of a delta's base kept at its position, and refusals
// (a base after the state's position, a delta at another position, a base of another size).
//   build/tests/test_park_delta <pack> [layers lo-hi = 0-3] [K = 600]
// Prints PARK DELTA OK.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

#include "core/check.h"
#include "model/dsv4.h"
using namespace xeno;

int main(int argc, char** argv) {
  XENO_CHECK(argc >= 2, "usage: test_park_delta <pack> [lo-hi] [K]");
  int lo = 0, hi = 3;
  if (argc > 2) sscanf(argv[2], "%d-%d", &lo, &hi);
  const int K = argc > 3 ? atoi(argv[3]) : 600;
  Pack pack(argv[1], LoadMode::Mmap);
  ThreadPool pool(topology());
  Dsv4Options o;
  o.max_seq = 4096;
  o.max_chunk = 256;
  o.layer_lo = lo;
  o.layer_hi = hi;
  Dsv4Model A(pack, pool, o);
  const int V = A.vocab();
  std::mt19937 r(5);
  auto toks = [&](int n) {
    std::vector<int32_t> t(n);
    for (auto& x : t) x = 1000 + (int32_t)(r() % 100000);
    return t;
  };
  auto feed = [&](const std::vector<int32_t>& t, int pos0) {
    for (int p = 0; p < (int)t.size(); p += 256)
      A.forward(t.data() + p, std::min<int>(256, (int)t.size() - p), pos0 + p, nullptr, 0);
  };
  auto whole = [&](int pos) {
    std::vector<uint8_t> b(A.state_size(pos));
    A.state_export(pos, b.data());
    return b;
  };
  const std::vector<int32_t> pa = toks(K), other = toks(K + 700), gen = toks(4);
  bool ok = true;
  for (int S : {1, 3, 70, 300, 1100}) {
    A.reset();
    feed(pa, 0);
    const std::vector<uint8_t> W = whole(K);
    const std::vector<int32_t> suf = toks(S);
    feed(suf, K);
    const int P = K + S;
    const std::vector<uint8_t> F = whole(P);
    const size_t head = std::min<size_t>(W.size(), 4096);
    const size_t dn = A.state_delta_size(P, W.data(), head);
    std::vector<uint8_t> D(dn);
    if (dn) A.state_export_delta(P, W.data(), head, D.data());
    bool c = dn > 0 && dn < F.size();
    // refusals: a base after the state's position; a delta read at another position; a base of another size
    c &= A.state_delta_size(K, F.data(), std::min<size_t>(F.size(), 4096)) == 0;
    A.reset();
    feed(other, 0);  // another conversation overwrites the caches
    c &= !A.state_import_delta(P + 1, W.data(), W.size(), D.data(), D.size());
    c &= !A.state_import_delta(P, W.data(), W.size() - 8, D.data(), D.size());
    A.reset();
    feed(other, 0);
    const bool imp = A.state_import_delta(P, W.data(), W.size(), D.data(), D.size());
    const std::vector<uint8_t> F2 = imp ? whole(P) : std::vector<uint8_t>();
    const bool same = F2 == F;
    std::vector<float> la(V), lb(V);
    double md = 0;
    if (imp) {
      for (int i = 0; i < 4; ++i) A.forward(&gen[i], 1, P + i, la.data(), 1);
      A.reset();
      feed(other, 0);
      XENO_CHECK(A.state_import(P, F.data(), F.size()), "whole import");
      for (int i = 0; i < 4; ++i) {
        A.forward(&gen[i], 1, P + i, lb.data(), 1);
        if (i == 3)
          for (int v = 0; v < V; ++v) md = std::max(md, (double)std::fabs(la[v] - lb[v]));
      }
    }
    // a second delta on the same base after more tokens (what a conversation parked again stores)
    bool again = false;
    if (imp && md == 0) {
      A.reset();
      XENO_CHECK(A.state_import(P, F.data(), F.size()), "whole import");
      const std::vector<int32_t> more = toks(90);
      feed(more, P);
      const int P2 = P + 90;
      const std::vector<uint8_t> F3 = whole(P2);
      std::vector<uint8_t> D2(A.state_delta_size(P2, W.data(), head));
      if (!D2.empty()) A.state_export_delta(P2, W.data(), head, D2.data());
      A.reset();
      feed(other, 0);
      again = !D2.empty() && A.state_import_delta(P2, W.data(), W.size(), D2.data(), D2.size()) && whole(P2) == F3;
    }
    c &= imp && same && md == 0 && again;
    printf("  K %d + %4d: whole %s, delta %s; import %s, state %s, logits %s, a later delta on the same base %s  %s\n",
           K, S, human_bytes((double)F.size()).c_str(), human_bytes((double)dn).c_str(), imp ? "ok" : "REFUSED",
           same ? "identical" : "DIFFERS", md == 0 ? "identical" : "DIFFER", again ? "ok" : "FAILS",
           c ? "PASS" : "FAIL");
    ok &= c;
  }
  printf("%s\n", ok ? "PARK DELTA OK" : "PARK DELTA FAIL");
  return ok ? 0 : 1;
}
