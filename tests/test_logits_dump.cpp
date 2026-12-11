// Logits of a deterministic token stream into a file, for bit-exactness checks across code changes or options (run it
// twice, compare the files with cmp; the oshare*_same tests: with and without --o-share). Prefill in chunks
// (logits of every chunk's last token), then steps of T = 1, 4, 9 tokens (logits of all of them): the decode / verify
// path and small prefill chunks.
//   build/tests/test_logits_dump <pack> <lo-hi> <prompt tokens> <chunk> <out.bin> [direct] [--pack-tiers]
//                                [--layer-stats] [test flags]
// direct: the pack read into node memory (default: mapped). --pack-tiers: the pack's experts move between the tiers.
// --layer-stats: print the RMS and the non-finite count of every layer's output rows. Test flags: tests/test_flags.h.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "core/check.h"
#include "model/dsv4.h"
#include "test_flags.h"

using namespace xeno;

int main(int argc, char** argv) {
  const TestFlags flags = take_test_flags(argc, argv);
  Dsv4Options o;
  flags.apply(o);
  bool layer_stats = false;
  std::vector<std::string> pos;
  for (int i = 1; i < argc; ++i) {
    const std::string s = argv[i];
    if (s == "--pack-tiers")
      o.pack_tiers = true;
    else if (s == "--layer-stats")
      layer_stats = true;
    else
      pos.push_back(s);
  }
  XENO_CHECK(
      pos.size() >= 5,
      "usage: test_logits_dump <pack> <lo-hi> <prompt> <chunk> <out.bin> [direct] [--pack-tiers] [--layer-stats]");
  int lo = 0, hi = 0;
  sscanf(pos[1].c_str(), "%d-%d", &lo, &hi);
  const int prompt = std::stoi(pos[2]), chunk = std::stoi(pos[3]);
  const std::string out_path = pos[4];
  const bool direct = pos.size() > 5 && pos[5] == "direct";
  const int steps[3] = {1, 4, 9};
  const int total = prompt + 1 + 4 + 9;
  o.max_seq = std::max(8192, total + 64);
  o.max_chunk = std::max(chunk, 16);
  o.layer_lo = lo;
  o.layer_hi = hi;
  Pack pack(pos[0], direct ? LoadMode::Direct : LoadMode::Mmap);
  ThreadPool pool(topology());
  Dsv4Model d(pack, pool, o);
  const int V = d.vocab();
  if (layer_stats)
    d.on_layer = [&](int layer, const float* x, int n) {
      const size_t m = (size_t)n * d.config().hc_mult * d.config().dim;
      double ss = 0;
      size_t bad = 0;
      for (size_t i = 0; i < m; ++i) {
        if (std::isfinite(x[i]))
          ss += (double)x[i] * x[i];
        else
          ++bad;
      }
      std::string rows;  // the first rows with a non-finite value
      const size_t per = m / (size_t)n;
      for (int r = 0, k = 0; r < n && k < 8; ++r)
        for (size_t i = 0; i < per; ++i)
          if (!std::isfinite(x[(size_t)r * per + i])) {
            rows += " " + std::to_string(r), ++k;
            break;
          }
      printf("  layer %2d: %d rows, rms %.6g, %zu non-finite%s%s\n", layer, n,
             std::sqrt(ss / std::max<size_t>(1, m - bad)), bad, bad ? " (rows" : "",
             bad ? (rows + " ..)").c_str() : "");
    };
  std::mt19937 r(7);
  std::vector<int32_t> toks(total);
  for (auto& t : toks) t = 1000 + (int32_t)(r() % 100000);
  FILE* f = fopen(out_path.c_str(), "wb");
  XENO_CHECK(f, "cannot write {}", out_path);
  std::vector<float> lg((size_t)9 * V);
  int at = 0;
  for (; at < prompt; at += chunk) {
    const int n = std::min(chunk, prompt - at);
    d.forward(toks.data() + at, n, at, lg.data(), 1);
    fwrite(lg.data(), 4, V, f);
  }
  at = prompt;
  for (int s : steps) {
    d.forward(toks.data() + at, s, at, lg.data(), s);
    fwrite(lg.data(), 4, (size_t)s * V, f);
    at += s;
  }
  fclose(f);
  double sum = 0;
  for (int i = 0; i < V; ++i) sum += lg[i];
  printf("wrote %s (%d prefill chunks + steps 1/4/9), last logits sum %.6f\n", out_path.c_str(),
         (prompt + chunk - 1) / chunk, sum);
  return 0;
}
