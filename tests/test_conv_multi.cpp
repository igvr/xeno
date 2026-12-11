// Several conversations in one model (Dsv4Options::conversations, set_conv, forward_multi): conversation k in slot k
// (default 2 conversations) is prefilled, then all are stepped together by forward_multi (the GPU's attention of one
// beside the CPU's FFN of another): G steps of one row, one of 3 rows, one more single row, then verify steps as the
// speculative loop runs them (recorded, some rows rolled back, the next step from there). Every logit of every step,
// and the drafter's tokens after each step's ingest, must equal what each conversation gets alone (forward() in slot
// 0). Each conversation is also stepped by forward() in its own slot, which tells a slot's state from forward_multi's.
//   build/tests/test_conv_multi <GPU-attention pack> [prefill chunk C = 64] [steps G = 6] [conversations = 2]
//                               [test flags]
// Needs a CUDA device. Test flags: tests/test_flags.h. Prints CONV MULTI OK.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
  XENO_CHECK(argc >= 2, "usage: test_conv_multi <pack> [chunk] [steps] [conversations]");
  const int C = argc > 2 ? atoi(argv[2]) : 64, G = argc > 3 ? atoi(argv[3]) : 6, NC = argc > 4 ? atoi(argv[4]) : 2;
  Dsv4Options o;
  flags.apply(o);
  o.max_chunk = C;
  o.max_seq = 4096;
  Pack pack(argv[1], LoadMode::Mmap);
  ThreadPool pool(topology());
  Dsv4Model M(pack, pool, o);
  XENO_CHECK(M.conversations() >= NC, "conversations: {}, {} asked (a GPU-attention pack and a CUDA device needed)",
             M.conversations(), NC);
  const int V = M.config().vocab;
  const bool drafts = M.has_drafter();
  std::mt19937 r(11);
  std::vector<int> P(NC);
  for (int k = 0; k < NC; ++k) P[k] = k == 0 ? 301 : k == 1 ? 177 : 90 + 61 * k;
  // steps: G of one row, then one of 3 rows (logits of all 3), then one more single row, then verify steps as the
  // speculative loop runs them: recorded, some rows rolled back (keep: per conversation 1 + (k + i) % n rows of step
  // i stay), the next step from there
  std::vector<int> rows(G, 1);
  rows.push_back(3);
  rows.push_back(1);
  const size_t rec0 = rows.size();  // the recorded steps from here
  for (int n : {3, 1, 4, 2, 1, 3, 1}) rows.push_back(n);
  auto keep_of = [&](int k, size_t i, int n) { return i < rec0 ? n : 1 + (k + (int)i) % n; };
  std::vector<int> ntok(NC);
  std::vector<std::vector<int32_t>> tok(NC);
  for (int k = 0; k < NC; ++k) {
    ntok[k] = P[k];
    for (int n : rows) ntok[k] += n;
    tok[k].resize(ntok[k]);
    for (auto& t : tok[k]) t = 1000 + r() % 100000;
  }
  struct Out {
    std::vector<std::vector<float>> logits;
    std::vector<std::vector<int32_t>> draft;
  };
  auto prefill = [&](int k) {
    M.reset();
    for (int pos = 0; pos < P[k]; pos += C) M.forward(tok[k].data() + pos, std::min(C, P[k] - pos), pos, nullptr, 1);
    if (drafts) M.drafter_ingest(std::max(0, P[k] - C), std::min(C, P[k]));
  };
  // a step of the current conversation: its logits recorded, its first `keep` rows stay
  auto settle = [&](int pos, int keep, bool rec, Out& out, const std::vector<float>& lg) {
    out.logits.push_back(lg);
    if (rec) {
      M.set_recording(false);
      M.rollback(keep);
    }
    if (drafts) M.drafter_ingest(pos, keep);
  };
  auto draft = [&](int k, size_t i, int pos, int keep, Out& out) {
    if (!drafts || i % 4 == 3) return;  // (every fourth step none: its ingests are the next forward's to make)
    DraftResult d = M.draft(tok[k][pos + keep - 1], pos + keep, 0.f, 1);
    out.draft.push_back(d.tokens);
  };
  auto after_step = [&](int k, size_t i, int pos, int keep, Out& out, const std::vector<float>& lg) {
    settle(pos, keep, i >= rec0, out, lg);
    draft(k, i, pos, keep, out);
  };
  // alone: each conversation in slot 0
  std::vector<Out> solo(NC), multi(NC), slot(NC);
  for (int k = 0; k < NC; ++k) {
    M.set_conv(0);
    prefill(k);
    int pos = P[k];
    for (size_t i = 0; i < rows.size(); ++i) {
      const int n = rows[i], keep = keep_of(k, i, n);
      std::vector<float> lg((size_t)n * V);
      if (i >= rec0) M.set_recording(true);
      M.forward(tok[k].data() + pos, n, pos, lg.data(), n);
      after_step(k, i, pos, keep, solo[k], lg);
      pos += keep;
    }
  }
  // each in its own slot, stepped by forward() alone: separates the slot's state from forward_multi
  for (int k = NC - 1; k >= 0; --k) {
    M.set_conv(k);
    prefill(k);
    int pos = P[k];
    for (size_t i = 0; i < rows.size(); ++i) {
      const int n = rows[i], keep = keep_of(k, i, n);
      std::vector<float> lg((size_t)n * V);
      if (i >= rec0) M.set_recording(true);
      M.forward(tok[k].data() + pos, n, pos, lg.data(), n);
      after_step(k, i, pos, keep, slot[k], lg);
      pos += keep;
    }
  }
  // together: conversation k in slot k; the step's logits in one block (the head then runs once, or once per row batch
  // when the step has more rows than a decode buffer set)
  for (int k = NC - 1; k >= 0; --k) {
    M.set_conv(k);
    prefill(k);
  }
  std::vector<int> pos = P;
  for (size_t i = 0; i < rows.size(); ++i) {
    const int n = rows[i];
    std::vector<float> lg((size_t)NC * n * V);
    std::vector<Dsv4Model::ConvStep> st(NC);
    for (int k = 0; k < NC; ++k) {
      st[k] = {k, tok[k].data() + pos[k], n, pos[k], lg.data() + (size_t)k * n * V, n};
      if (i >= rec0) M.set_conv(k), M.set_recording(true);
    }
    M.forward_multi(st.data(), NC);
    // odd steps as the engine's: every conversation's rows settled before any drafts (their ingests are one job)
    const bool apart = i % 2 == 1;
    for (int k = 0; k < NC; ++k) {
      const int keep = keep_of(k, i, n);
      const std::vector<float> own(lg.begin() + (size_t)k * n * V, lg.begin() + (size_t)(k + 1) * n * V);
      M.set_conv(k);
      if (apart)
        settle(pos[k], keep, i >= rec0, multi[k], own);
      else
        after_step(k, i, pos[k], keep, multi[k], own);
    }
    for (int k = 0; k < NC; ++k) {
      const int keep = keep_of(k, i, n);
      if (apart) M.set_conv(k), draft(k, i, pos[k], keep, multi[k]);
      pos[k] += keep;
    }
  }
  bool ok = true;
  auto compare = [&](const char* what, int k, const Out& got) {
    size_t diff = 0, tot = 0, first = SIZE_MAX;
    float maxd = 0.f;
    for (size_t i = 0; i < solo[k].logits.size(); ++i)
      for (size_t v = 0; v < solo[k].logits[i].size(); ++v, ++tot)
        if (memcmp(&solo[k].logits[i][v], &got.logits[i][v], 4) != 0) {
          ++diff;
          maxd = std::max(maxd, std::fabs(solo[k].logits[i][v] - got.logits[i][v]));
          if (first == SIZE_MAX) first = i;
        }
    size_t dd = 0;
    for (size_t i = 0; i < solo[k].draft.size(); ++i) dd += solo[k].draft[i] != got.draft[i];
    printf(
        "conversation %d, %s: %zu of %zu logits differ from it alone (first at step %lld, max |d| %g); %zu of %zu "
        "drafts differ\n",
        k, what, diff, tot, first == SIZE_MAX ? -1LL : (long long)first, maxd, dd, solo[k].draft.size());
    ok &= diff == 0 && dd == 0;
  };
  for (int k = 0; k < NC; ++k) compare("own slot, forward()", k, slot[k]);
  for (int k = 0; k < NC; ++k) compare("forward_multi", k, multi[k]);
  printf("%s\n", ok ? "CONV MULTI OK" : "CONV MULTI FAIL");
  return ok ? 0 : 1;
}
