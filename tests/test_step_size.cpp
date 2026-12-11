// Exactness rule of speculative decoding: a token's logits must not depend on the step size T it is processed in
// (decode T = 1 vs verify steps of T = 2..kDecodeMaxT tokens), bit for bit; otherwise greedy speculative output can
// differ from plain decoding wherever two logits are close. Prefill, then the same continuation fed as T-token steps
// for every T; every token's logits are compared with the T = 1 run's.
//   build/tests/test_step_size <pack> <lo-hi> [prompt tokens = 300] [steps = 24] [max T = kDecodeMaxT]
//                              [--pack-tiers] [--ceepuq DIR --ceepuq-tables FILE [--ceepuq-plan FILE]] [test flags]
// --pack-tiers: the pack's experts move between the tiers. --ceepuq*: a CEEPUQ pack's layer files, their tables and
// placement (default <DIR>/placement.json). Test flags: tests/test_flags.h. Prints STEP SIZE OK.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "core/check.h"
#include "kernels/cpu/gemv.h"
#include "model/dsv4.h"
#include "test_flags.h"

using namespace xeno;

int main(int argc, char** argv) {
  const TestFlags flags = take_test_flags(argc, argv);
  Dsv4Options o;
  flags.apply(o);
  std::vector<const char*> pos;
  for (int i = 1; i < argc; ++i) {
    const std::string s = argv[i];
    auto next = [&]() -> std::string {
      XENO_CHECK(i + 1 < argc, "{} needs a value", s);
      return argv[++i];
    };
    if (s == "--pack-tiers")
      o.pack_tiers = true;
    else if (s == "--ceepuq")
      o.ceepuq_dir = next();
    else if (s == "--ceepuq-tables")
      o.ceepuq_tables = next();
    else if (s == "--ceepuq-plan")
      o.ceepuq_plan = next();
    else
      pos.push_back(argv[i]);
  }
  XENO_CHECK(pos.size() >= 2,
             "usage: test_step_size <pack> <lo-hi> [prompt] [steps] [max T] [--pack-tiers] "
             "[--ceepuq DIR --ceepuq-tables FILE [--ceepuq-plan FILE]]");
  int lo = 0, hi = 0;
  sscanf(pos[1], "%d-%d", &lo, &hi);
  const int prompt = pos.size() > 2 ? atoi(pos[2]) : 300, steps = pos.size() > 3 ? atoi(pos[3]) : 24;
  const int maxT = pos.size() > 4 ? atoi(pos[4]) : kDecodeMaxT;  // the largest verify step the engine makes
  const int total = prompt + steps;
  o.max_seq = std::max(4096, total + 64);
  o.max_chunk = 256;
  o.layer_lo = lo;
  o.layer_hi = hi;
  o.drafter = false;
  Pack pack(pos[0], LoadMode::Mmap);
  ThreadPool pool(topology());
  Dsv4Model d(pack, pool, o);
  const int V = d.vocab();
  std::mt19937 r(11);
  std::vector<int32_t> toks(total);
  for (auto& t : toks) t = 1000 + (int32_t)(r() % 100000);
  // logits of positions prompt .. total-1 with steps of T tokens
  auto run = [&](int T, std::vector<float>& out) {
    d.reset();
    for (int p = 0; p < prompt; p += 256) d.forward(toks.data() + p, std::min(256, prompt - p), p, nullptr, 0);
    out.assign((size_t)steps * V, 0.f);
    for (int s = 0; s < steps; s += T) {
      const int n = std::min(T, steps - s);
      d.forward(toks.data() + prompt + s, n, prompt + s, out.data() + (size_t)s * V, n);
    }
  };
  std::vector<float> ref, got;
  run(1, ref);
  bool ok = true;
  for (int T = 2; T <= maxT; ++T) {
    run(T, got);
    size_t bad = 0;
    double md = 0;
    int first = -1;
    for (size_t i = 0; i < got.size(); ++i)
      if (memcmp(&got[i], &ref[i], 4)) {
        ++bad;
        md = std::max(md, (double)std::fabs(got[i] - ref[i]));
        if (first < 0) first = (int)(i / V);
      }
    printf("  T=%d: %zu of %zu logits differ from T=1 (max |d| %.3g, first at step token %d)  %s\n", T, bad, got.size(),
           md, first, bad ? "FAIL" : "ok");
    ok &= bad == 0;
  }
  printf("%s\n", ok ? "STEP SIZE OK" : "STEP SIZE DEPENDENT");
  return ok ? 0 : 1;
}
