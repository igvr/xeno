// A decode step's drafter ingest is kept for the next draft call and made at its head; any other call that reads or
// writes the drafter state makes it first. Where it is made must not matter: the same decode steps and greedy drafts
// twice, once leaving each step's ingest to the draft call, once making it right after drafter_ingest (through
// state_delta_size, which makes a pending ingest and changes nothing else), must give the same draft logits bit for
// bit, and the drafter window checksum the model prints on stderr when it is destroyed (Dsv4Options::checksum) must
// count and hash the same ingests, the last step's (no draft behind it) included.
//   build/tests/test_draft_flush <pack with a drafter> <lo-hi> [prompt tokens = 300] [steps = 12]
// Prints DRAFT FLUSH OK.
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>

#include "core/check.h"
#include "model/dsv4.h"

using namespace xeno;

int main(int argc, char** argv) {
  XENO_CHECK(argc >= 3, "usage: test_draft_flush <pack> <lo-hi> [prompt] [steps]");
  int lo = 0, hi = 0;
  sscanf(argv[2], "%d-%d", &lo, &hi);
  const int prompt = argc > 3 ? atoi(argv[3]) : 300, steps = argc > 4 ? atoi(argv[4]) : 12;
  Pack pack(argv[1], LoadMode::Mmap);
  ThreadPool pool(topology());
  std::mt19937 r(7);
  std::vector<int32_t> toks(prompt + steps + 2);
  for (auto& t : toks) t = 1000 + (int32_t)(r() % 100000);
  // the draft logits of every step, and the window checksum line the model prints on stderr when it is destroyed
  auto run = [&](bool flush, std::vector<float>& out, std::string& cks) {
    std::unique_ptr<Dsv4Model> m;
    {
      Dsv4Options o;
      o.checksum = true;
      o.max_seq = 4096;
      o.max_chunk = 256;
      o.layer_lo = lo;
      o.layer_hi = hi;
      m = std::make_unique<Dsv4Model>(pack, pool, o);
    }
    XENO_CHECK(m->has_drafter(), "the pack has no drafter");
    m->draft_keep_logits = true;
    const int V = m->vocab();
    std::vector<float> lg(V);
    for (int p = 0; p < prompt; p += 256) {
      const int n = std::min(256, prompt - p);
      m->forward(toks.data() + p, n, p, lg.data(), 1);
      m->drafter_ingest(p, n);
    }
    out.clear();
    for (int s = 0; s <= steps; ++s) {
      const int pos = prompt + s;
      m->forward(toks.data() + pos, 1, pos, lg.data(), 1);
      m->drafter_ingest(pos, 1);
      if (flush) m->state_delta_size(pos + 1, nullptr, 0);
      if (s == steps) break;  // the last step's ingest: no draft behind it
      const DraftResult d = m->draft(toks[pos + 1], pos, 0.f, 0);
      out.insert(out.end(), d.logits.begin(), d.logits.end());
    }
    FILE* cap = tmpfile();
    fflush(stderr);
    const int saved = dup(2);
    XENO_CHECK(cap && saved >= 0, "stderr capture");
    dup2(fileno(cap), 2);
    m.reset();
    fflush(stderr);
    dup2(saved, 2);
    close(saved);
    cks.clear();
    rewind(cap);
    char line[512];
    while (fgets(line, sizeof line, cap))
      if (strstr(line, "[drafter window checksum")) cks = line;
    fclose(cap);
    if (!cks.empty() && cks.back() == '\n') cks.pop_back();
  };
  std::vector<float> lazy, eager;
  std::string ck_lazy, ck_eager;
  run(false, lazy, ck_lazy);
  run(true, eager, ck_eager);
  size_t bad = 0;
  for (size_t i = 0; i < lazy.size() && i < eager.size(); ++i) bad += memcmp(&lazy[i], &eager[i], 4) != 0;
  const bool logits_ok = !lazy.empty() && lazy.size() == eager.size() && bad == 0;
  printf("  draft logits: %zu of %zu differ between the ingest made in the draft call and made at once  %s\n", bad,
         lazy.size(), logits_ok ? "ok" : "FAIL");
  const bool cks_ok = !ck_eager.empty() && ck_lazy == ck_eager;
  printf("  teardown, ingest left to the draft call: %s\n  teardown, ingest made at once:           %s  %s\n",
         ck_lazy.c_str(), ck_eager.c_str(), cks_ok ? "ok" : "FAIL");
  printf("%s\n", logits_ok && cks_ok ? "DRAFT FLUSH OK" : "DRAFT FLUSH DIFFERS");
  return logits_ok && cks_ok ? 0 : 1;
}
