// The GPU's followed routed experts with several conversations (Dsv4Model gpu_follow_*, conv_exchange): every
// conversation keeps its own counts, pending step and choice positions.
//  * A decodes; B starts (reset) and is given up inside its prefill (no prefill_done): A still follows (its choice
//    stands, its count goes on) and B has no choice yet.
//  * A and B step together (forward_multi): each one's rows count for it alone, settled at its next step.
//   build/tests/test_conv_follow <GGUF pack, e.g. data/packs/gguf-syn-native> [prefill chunk C = 64] --gpu-attn 1
//                                [test flags]
// The pack's routed experts must be GGUF (the ones the GPU follows); the GPU experts are set up ("shared"). Needs a
// CUDA device. Test flags: tests/test_flags.h. Prints CONV FOLLOW OK.
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "core/check.h"
#include "io/pack.h"
#include "model/dsv4.h"
#include "platform/numa.h"
#include "platform/threadpool.h"
#include "test_flags.h"
#include "test_util.h"

using namespace xeno;

int main(int argc, char** argv) {
  const TestFlags flags = take_test_flags(argc, argv);
  XENO_CHECK(argc >= 2, "usage: test_conv_follow <GGUF pack> [chunk]");
  const int C = argc > 2 ? atoi(argv[2]) : 64;
  Dsv4Options o;
  flags.apply(o);
  o.max_chunk = C;
  o.max_seq = 4096;
  o.gpu_experts = "shared";
  Pack pack(argv[1], LoadMode::Mmap);
  ThreadPool pool(topology());
  Dsv4Model M(pack, pool, o);
  XENO_CHECK(M.conversations() >= 2, "conversations: {} (GPU attention and a CUDA device needed: --gpu-attn 1)",
             M.conversations());
  const int V = M.config().vocab;
  std::mt19937 r(5);
  auto tokens = [&](int n) {
    std::vector<int32_t> t(n);
    for (auto& x : t) x = 1000 + r() % 100000;
    return t;
  };
  const int PA = 301, PB = 177, D = 5, G = 6;
  const std::vector<int32_t> a = tokens(PA + D + G + 1), b = tokens(PB + G + 1);
  std::vector<float> lg((size_t)2 * V);
  auto prefill = [&](const std::vector<int32_t>& t, int P) {
    M.reset();
    for (int pos = 0; pos < P; pos += C) M.forward(t.data() + pos, std::min(C, P - pos), pos, nullptr, 1);
  };
  auto show = [&](const char* what) {
    const Dsv4Model::FollowState f = M.follow_state();
    printf("  %-58s fresh %d, %3lld generated, next choice at %3lld, %8llu pairs\n", what, f.fresh, (long long)f.n,
           (long long)f.next, (unsigned long long)f.pairs);
    return f;
  };

  printf("A decodes, B starts and is given up in its prefill:\n");
  M.set_conv(0);
  prefill(a, PA);
  M.prefill_done(PA);
  const Dsv4Model::FollowState a0 = show("A after its prefill");
  XENO_CHECK(a0.on && !a0.fresh, "the GPU follows nothing (GPU experts set up, routed experts GGUF?)");
  TEST_CHECK(a0.n == 0 && a0.next == 128, "n {}, next {}", a0.n, a0.next);
  int pa = PA;
  for (int i = 0; i < D; ++i, ++pa) M.forward(a.data() + pa, 1, pa, lg.data(), 1);
  const Dsv4Model::FollowState a1 = show("A after 5 steps (the last one pending)");
  TEST_CHECK(a1.n == D - 1 && !a1.fresh, "n {}", a1.n);
  M.set_conv(1);
  M.reset();
  M.forward(b.data(), C, 0, nullptr, 1);  // one chunk of its prompt, then given up: no prefill_done
  const Dsv4Model::FollowState b0 = show("B after a reset and one prefill chunk");
  TEST_CHECK(b0.fresh && b0.next == 0 && b0.n == 0 && b0.pairs > 0, "B: fresh {}, next {}", b0.fresh, b0.next);
  M.set_conv(0);
  const Dsv4Model::FollowState a2 = show("A again");
  TEST_CHECK(!a2.fresh && a2.next == a1.next && a2.n == a1.n && a2.pairs == a1.pairs,
             "B's reset changed A's following: fresh {}, next {}, n {}, pairs {} (were 0, {}, {}, {})", a2.fresh,
             a2.next, a2.n, a2.pairs, a1.next, a1.n, a1.pairs);
  M.forward(a.data() + pa, 1, pa, lg.data(), 1);
  ++pa;
  const Dsv4Model::FollowState a3 = show("A after one more step");
  TEST_CHECK(a3.n == a1.n + 1 && a3.pairs > a1.pairs, "n {}", a3.n);

  printf("A and B step together:\n");
  M.set_conv(1);
  prefill(b, PB);
  M.prefill_done(PB);
  const Dsv4Model::FollowState b1 = show("B after its prefill");
  TEST_CHECK(!b1.fresh && b1.n == 0 && b1.next == 128, "B: fresh {}, n {}", b1.fresh, b1.n);
  int pb = PB;
  for (int i = 0; i < G; ++i, ++pa, ++pb) {
    const Dsv4Model::ConvStep st[2] = {{0, a.data() + pa, 1, pa, lg.data(), 1},
                                       {1, b.data() + pb, 1, pb, lg.data() + V, 1}};
    M.forward_multi(st, 2);
  }
  M.set_conv(0);
  const Dsv4Model::FollowState a4 = show("A after 6 group steps (the last one pending)");
  TEST_CHECK(a4.n == a3.n + G, "A: n {}, want {} (its step before and {} group steps settled)", a4.n, a3.n + G, G - 1);
  TEST_CHECK(a4.pairs > a3.pairs, "A's group steps added no pairs");
  M.set_conv(1);
  const Dsv4Model::FollowState b2 = show("B after 6 group steps (the last one pending)");
  TEST_CHECK(b2.n == G - 1 && b2.pairs > b1.pairs, "B: n {}, want {}", b2.n, G - 1);
  M.forward(b.data() + pb, 1, pb, lg.data(), 1);  // its next step settles the last group step
  const Dsv4Model::FollowState b3 = show("B after a step of its own");
  TEST_CHECK(b3.n == G, "B: n {}, want {}", b3.n, G);
  M.set_conv(0);
  TEST_CHECK(M.follow_state().n == a4.n, "B's step changed A's count");
  return test_finish("CONV FOLLOW OK");
}
