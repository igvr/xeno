// A greedy-only forward (Dsv4Model::set_greedy_only: the head's int8 copy + exact recompute of the rows whose bound
// reaches the largest, kernels/cpu/head_q8.h) against the full head on the same tokens: every output row's first
// largest logit and its index (the buffer's scan and logits_argmax) are the full pass's, and every logit the greedy
// pass leaves finite is the full pass's bit for bit. Steps of T = 1 .. max T tokens after a prompt, so the decode,
// split and verify head paths all run.
//   build/tests/test_head_greedy <pack> [prompt = 200] [steps = 48] [max T = kDecodeMaxT]
// Prints ALL OK.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

#include "core/check.h"
#include "model/dsv4.h"
using namespace xeno;

int main(int argc, char** argv) {
  XENO_CHECK(argc >= 2, "usage: test_head_greedy <pack> [prompt] [steps] [max T]");
  const int prompt = argc > 2 ? atoi(argv[2]) : 200, steps = argc > 3 ? atoi(argv[3]) : 48;
  const int maxT = argc > 4 ? atoi(argv[4]) : kDecodeMaxT;
  Pack pack(argv[1], LoadMode::Mmap);
  ThreadPool pool(topology());
  Dsv4Options o;
  o.max_seq = std::max(4096, prompt + steps + 64);
  o.max_chunk = 256;
  o.drafter = false;
  Dsv4Model d(pack, pool, o);
  const int V = d.vocab();
  std::mt19937 r(5);
  std::vector<int32_t> toks(prompt + steps);
  for (auto& t : toks) t = 1000 + (int32_t)(r() % (uint32_t)(V - 2000));
  auto run = [&](int T, bool greedy, std::vector<float>& out, std::vector<int32_t>& am) {
    d.reset();
    for (int p = 0; p < prompt; p += 256) d.forward(toks.data() + p, std::min(256, prompt - p), p, nullptr, 0);
    out.assign((size_t)steps * V, 0.f);
    am.assign(steps, -1);
    for (int s = 0; s < steps; s += T) {
      const int n = std::min(T, steps - s);
      d.set_greedy_only(greedy);
      d.forward(toks.data() + prompt + s, n, prompt + s, out.data() + (size_t)s * V, n);
      for (int i = 0; i < n; ++i) am[s + i] = d.logits_argmax(out.data() + (size_t)(s + i) * V);
    }
  };
  int fails = 0;
  for (int T = 1; T <= maxT; T = T < 4 ? T + 1 : T * 2) {
    std::vector<float> full, gr;
    std::vector<int32_t> amf, amg;
    run(T, false, full, amf);
    run(T, true, gr, amg);
    long finite = 0, diff = 0, bad_am = 0;
    for (int s = 0; s < steps; ++s) {
      const float* a = full.data() + (size_t)s * V;
      const float* b = gr.data() + (size_t)s * V;
      int ia = 0, ib = 0;
      for (int v = 1; v < V; ++v) {
        if (a[v] > a[ia]) ia = v;
        if (b[v] > b[ib]) ib = v;
      }
      for (int v = 0; v < V; ++v)
        if (std::isfinite(b[v])) ++finite, diff += memcmp(&a[v], &b[v], 4) != 0;
      bad_am += ia != ib || a[ia] != b[ib] || amf[s] != amg[s] || (amg[s] >= 0 && amg[s] != ib);
    }
    const bool ok = diff == 0 && bad_am == 0;
    fails += !ok;
    printf(
        "T=%2d: argmax rows differing %ld of %d, finite greedy logits %.1f per row (%ld differ from the full pass): "
        "%s\n",
        T, bad_am, steps, (double)finite / steps, diff, ok ? "ok" : "FAIL");
  }
  printf(fails ? "%d FAILED\n" : "ALL OK\n", fails);
  return fails ? 1 : 0;
}
