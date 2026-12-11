// The GPU-attention prefill pipeline (Dsv4Model forward_pipe): a forward of 2C rows runs as two micro-chunks of C rows
// whose layers interleave with the GPU. With the row windows off (Dsv4Options::Hooks::row_windows) every call the
// pipeline makes (the GPU's attention of C rows, the CPU's FFN of C rows) is the call a plain forward of C rows makes,
// so prefilling in forwards of 2C rows (pipelined) must give the logits of prefilling in forwards of C rows bit for
// bit, and so must the decode steps after it. With the row windows on the two differ by the row plan's batches only:
// judged by KL (< 1e-2).
//   build/tests/test_gpu_pipe <GPU-attention pack> [chunk C = 64] [prompt P = 700] [decode steps = 8] [test flags]
// Needs a CUDA device. Test flags: tests/test_flags.h. Prints GPU PIPE OK.
#include <algorithm>
#include <cmath>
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

using namespace xeno;

int main(int argc, char** argv) {
  const TestFlags flags = take_test_flags(argc, argv);
  XENO_CHECK(argc >= 2, "usage: test_gpu_pipe <pack> [chunk] [prompt] [decode steps]");
  const int C = argc > 2 ? atoi(argv[2]) : 64, P = argc > 3 ? atoi(argv[3]) : 700, G = argc > 4 ? atoi(argv[4]) : 8;
  Dsv4Options o;
  flags.apply(o);
  o.max_chunk = C;
  o.max_seq = std::max(4096, P + G + 64);
  Pack pack(argv[1], LoadMode::Mmap);
  ThreadPool pool(topology());
  Dsv4Model M(pack, pool, o);
  XENO_CHECK(M.max_forward_rows() == 2 * C,
             "the pipeline is off (a GPU-attention pack and a CUDA device needed): "
             "forwards of {} rows",
             M.max_forward_rows());
  const int V = M.config().vocab;
  std::mt19937 r(7);
  std::vector<int32_t> p(P + G);
  for (auto& t : p) t = 1000 + r() % 100000;
  auto run = [&](int F) {  // prefill in forwards of F rows (the last C rows' logits), then G decode steps
    std::vector<float> out((size_t)(C + G) * V), lg((size_t)F * V);
    M.reset();
    for (int pos = 0; pos < P; pos += F) {
      const int n = std::min(F, P - pos);
      const int no = std::min(n, C);
      M.forward(p.data() + pos, n, pos, pos + n == P ? lg.data() : nullptr, pos + n == P ? no : 1);
      if (pos + n == P) std::copy(lg.begin(), lg.begin() + (size_t)no * V, out.begin() + (size_t)(C - no) * V);
    }
    lg.resize(V);
    for (int g = 0; g < G; ++g) {
      M.forward(p.data() + P + g, 1, P + g, lg.data(), 1);
      std::copy(lg.begin(), lg.end(), out.begin() + (size_t)(C + g) * V);
    }
    return out;
  };
  auto cmp = [&](const std::vector<float>& a, const std::vector<float>& b, double& kl) {
    double md = 0;
    kl = 0;
    for (int i = 0; i < C + G; ++i) {
      const float* x = a.data() + (size_t)i * V;
      const float* y = b.data() + (size_t)i * V;
      double mx = -1e30, my = -1e30;
      for (int v = 0; v < V; ++v)
        mx = std::max(mx, (double)x[v]), my = std::max(my, (double)y[v]),
        md = std::max(md, (double)std::fabs(x[v] - y[v]));
      double sx = 0, sy = 0;
      for (int v = 0; v < V; ++v) sx += std::exp(x[v] - mx), sy += std::exp(y[v] - my);
      double k = 0;
      for (int v = 0; v < V; ++v) {
        const double px = std::exp(x[v] - mx) / sx;
        k += px * ((x[v] - mx - std::log(sx)) - (y[v] - my - std::log(sy)));
      }
      kl = std::max(kl, k);
    }
    return md;
  };
  bool ok = true;
  for (int yoco : {0, 1}) {
    M.hooks().row_windows = yoco;
    M.hooks().pipe_min_rows = 1 << 30;
    const std::vector<float> plain = run(C);
    M.hooks().pipe_min_rows = 2 * C;  // (a shorter last forward runs as one chunk, as in the plain run)
    const std::vector<float> piped = run(2 * C);
    double kl;
    const double md = cmp(plain, piped, kl);
    printf(
        "row windows %s: prefill in forwards of %d (plain) vs %d (pipelined): logits max |d| %g, max KL %.3g over %d "
        "rows%s\n",
        yoco ? "on " : "off", C, 2 * C, md, kl, C + G, yoco ? "" : (md == 0 ? "  bit-identical" : "  DIFFER"));
    if (!yoco)
      ok &= md == 0;
    else
      ok &= kl < 1e-2;
  }
  printf("%s\n", ok ? "GPU PIPE OK" : "GPU PIPE FAIL");
  return ok ? 0 : 1;
}
