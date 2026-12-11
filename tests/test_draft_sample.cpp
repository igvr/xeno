// Drafters through the engine's model interface: greedy and sampled drafts after a short prefill. Checks the sampled
// draft's invariants (the rows' weights sum to the reported totals, the distributions to 1, the reported q is the
// distribution's entry for the pick), the confidence output of the greedy draft (one value in (0, 1] per draft, the
// same picks with and without it) and times draft calls (greedy / with confidences / sampled).
//   build/tests/test_draft_sample <pack> [layers lo-hi = 0-3] [reps = 5]
// Prints DRAFT OK.
#include <fmt/format.h>

#include <cmath>
#include <cstdio>

#include "core/check.h"
#include "runtime/engine.h"
using namespace xeno;

int main(int argc, char** argv) {
  XENO_CHECK(argc >= 2, "usage: test_draft_sample <pack> [lo-hi] [reps]");
  EngineOptions o;
  o.pack_dir = argv[1];
  o.load = LoadMode::Mmap;
  o.max_seq = 4096;
  if (argc > 2) sscanf(argv[2], "%d-%d", &o.layer_lo, &o.layer_hi);
  const int reps = argc > 3 ? atoi(argv[3]) : 5;
  o.park_gb = 0;
  Engine e(o);
  LanguageModel& m = e.model();
  XENO_CHECK(m.has_drafter(), "the pack has no drafter");
  const int V = m.vocab();
  std::vector<int32_t> prompt =
      e.tokenizer().encode("The quick brown fox jumps over the lazy dog. Once upon a time, in a land far away,");
  std::vector<float> lg(V);
  m.forward(prompt.data(), (int)prompt.size(), 0, lg.data(), 1);
  m.drafter_ingest(0, (int)prompt.size());
  int32_t t = 0;
  for (int v = 1; v < V; ++v)
    if (lg[v] > lg[t]) t = v;
  const int L = (int)prompt.size();
  const int k = std::min(m.draft_max(), 4);
  bool ok = true;
  std::vector<int32_t> toks;
  std::vector<float> q, dist, conf;
  m.draft(t, L - 1, k, 0.f, 1, toks, q, dist, nullptr, nullptr);  // warm-up (pages the drafter in)
  // greedy
  double tg = 0;
  for (int r = 0; r < reps; ++r) {
    m.drafter_ingest(0, L);  // re-arms the pending position (the draft consumes it)
    const double t0 = now_sec();
    m.draft(t, L - 1, k, 0.f, 1, toks, q, dist, nullptr, nullptr);
    tg += now_sec() - t0;
  }
  printf("greedy draft: %zu tokens, %.3f ms per call\n", toks.size(), tg * 1e3 / reps);
  std::vector<int32_t> greedy = toks;
  for (float x : q) ok &= x == 1.f;
  // greedy with the drafter's confidences (the engine's confidence gate asks for them): same picks, one value in
  // (0, 1] per draft — or none at all from a drafter without a confidence signal
  double tc = 0;
  for (int r = 0; r < reps; ++r) {
    m.drafter_ingest(0, L);
    const double t0 = now_sec();
    m.draft(t, L - 1, k, 0.f, 1, toks, q, dist, &conf, nullptr);
    tc += now_sec() - t0;
  }
  if (toks != greedy) {
    printf("FAIL: the picks differ when confidences are asked for\n");
    ok = false;
  }
  if (!conf.empty() && conf.size() != toks.size()) {
    printf("FAIL: %zu confidences for %zu drafts\n", conf.size(), toks.size());
    ok = false;
  }
  std::string cs;
  for (float c : conf) {
    ok &= c > 0.f && c <= 1.f;
    cs += fmt::format(" {:.3f}", c);
  }
  printf("greedy draft with confidences: %.3f ms per call, %zu confidences:%s\n", tc * 1e3 / reps, conf.size(),
         cs.c_str());
  // sampled
  double ts = 0;
  for (int r = 0; r < reps; ++r) {
    m.drafter_ingest(0, L);
    const double t0 = now_sec();
    m.draft(t, L - 1, k, 0.8f, 1000 + r, toks, q, dist, nullptr, nullptr);
    ts += now_sec() - t0;
    const int n = (int)toks.size();
    if (dist.size() != (size_t)n * V) {
      printf("FAIL: dist size %zu for %d drafts\n", dist.size(), n);
      ok = false;
      break;
    }
    // the rows are the weights the draw read and their sums: q = weight / sum (the probabilities checked below)
    if ((int)m.draft_tot.size() != n) {
      printf("FAIL: %zu row sums for %d drafts\n", m.draft_tot.size(), n);
      ok = false;
      break;
    }
    for (int i = 0; i < n; ++i) {
      double ws = 0;
      for (int v = 0; v < V; ++v) ws += dist[(size_t)i * V + v];
      if (!(std::fabs(ws / m.draft_tot[i] - 1) < 1e-9)) {
        printf("FAIL rep %d draft %d: weights sum %.9g, reported %.9g\n", r, i, ws, m.draft_tot[i]);
        ok = false;
      }
      for (int v = 0; v < V; ++v) dist[(size_t)i * V + v] = (float)((double)dist[(size_t)i * V + v] / m.draft_tot[i]);
    }
    for (int i = 0; i < n; ++i) {
      const float* d = dist.data() + (size_t)i * V;
      double sum = 0;
      int am = 0;
      for (int v = 0; v < V; ++v) {
        sum += d[v];
        if (d[v] > d[am]) am = v;
      }
      const bool okq = q[i] == d[toks[i]], oks = std::fabs(sum - 1) < 1e-4,
                 okv = toks[i] >= 0 && toks[i] < V && d[toks[i]] > 0;
      if (!(okq && oks && okv)) {
        printf("FAIL rep %d draft %d: tok %d q %.6g dist[tok] %.6g sum %.6f\n", r, i, toks[i], q[i], d[toks[i]], sum);
        ok = false;
      }
      if (r == 0)
        printf("  draft %d: tok %d (q %.4f, argmax %d%s)\n", i, toks[i], q[i], am,
               i < (int)greedy.size() && am == greedy[i] ? " = greedy" : "");
    }
  }
  printf("sampled draft (T=0.8): %.3f ms per call\n", ts * 1e3 / reps);
  printf("%s\n", ok ? "DRAFT OK" : "DRAFT FAIL");
  return ok ? 0 : 1;
}
