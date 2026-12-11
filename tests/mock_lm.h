// Mock LanguageModel for engine tests (test_spec, test_copy_draft): the logits after a position are a pseudo-random
// function of the token prefix (rolling hash), so every step size gives the same greedy tokens; the "model" busy-waits
// its step costs (verify = base + per_tok · T, draft = per_draft · k). Its drafter predicts the greedy continuation,
// wrong with probability `miss` per position. With copy_p > 0 the argmax is, with that probability (decided by the
// prefix hash), the token that followed the most recent earlier occurrence of the last 3 tokens, backing off to the
// last 2, then 1 — text that copies from its context like a language model does, for the in-context copy drafter.
// conf_info > 0: the drafter reports a confidence per draft (the engine's confidence gate) that knows whether the draft
// is wrong with probability conf_info (then 0.9 / 0.1 ± noise), else says the base rate 1 - miss; conf_info = 0: none.
#pragma once
#include <algorithm>
#include <functional>
#include <vector>

#include "runtime/engine.h"

namespace xeno::testing {

inline uint64_t mock_mix(uint64_t h, uint64_t x) {
  h ^= x + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
  h *= 0xbf58476d1ce4e5b9ull;
  return h ^ (h >> 31);
}
inline void spin_us(double us) {
  const double t0 = now_sec();
  while ((now_sec() - t0) * 1e6 < us) {
  }
}

class MockLM : public LanguageModel {
 public:
  int V = 512;
  double miss = 0.15, copy_p = 0.0, conf_info = 0.0;
  int conf_calls = 0;   // draft calls that asked for confidences
  int drafts_made = 0;  // drafts produced (the engine's spec_drafted counts the verified ones)
  bool stops = true;    // honour the gate's in-chain stop
  double base_us = 200, per_tok_us = 60, per_draft_us = 15;
  int kmax = 6, kdefault = 3;
  bool drafter = true;
  std::vector<int32_t> hist;
  std::vector<uint64_t> h;  // h[j] = hash of hist[0..j]
  int last_pos = 0;
  std::function<void(int pos, int n)> on_forward;  // test hook: called before every forward (e.g. a cancel mid-prefill)

  void logits_of(const std::vector<int32_t>& hs, const std::vector<uint64_t>& hh, int j, float* lg) const {
    uint64_t s = hh[j];
    for (int v = 0; v < V; ++v) {
      s = mock_mix(s, (uint64_t)v);
      lg[v] = (float)((s >> 11) * 0x1p-53) * 8.f;
    }
    if (copy_p <= 0) return;
    const uint64_t r = mock_mix(hh[j], 0x5851f42d4c957f2dull);
    if ((double)(r >> 11) * 0x1p-53 >= copy_p) return;  // this position: no copying
    for (int order = 3; order >= 1; --order) {
      if (j < order - 1) continue;
      for (int p = j - 1; p >= order - 1; --p) {
        bool eq = true;
        for (int i = 0; i < order && eq; ++i) eq = hs[p - i] == hs[j - i];
        if (eq) {
          lg[hs[p + 1]] += 20.f;
          return;
        }
      }
    }
  }
  void set_tokens(const int32_t* t, int n, int pos) {
    hist.resize(pos);
    h.resize(pos);
    for (int i = 0; i < n; ++i) {
      hist.push_back(t[i]);
      h.push_back(mock_mix(pos + i ? h[pos + i - 1] : 7, (uint64_t)t[i]));
    }
  }
  void forward(const int32_t* t, int n, int pos, float* logits, int n_out) override {
    if (on_forward) on_forward(pos, n);
    spin_us(base_us + per_tok_us * n);
    set_tokens(t, n, pos);
    last_pos = pos;
    if (logits)
      for (int i = 0; i < n_out; ++i) logits_of(hist, h, pos + n - n_out + i, logits + (size_t)i * V);
  }
  void reset() override {
    hist.clear();
    h.clear();
  }
  int vocab() const override { return V; }
  int max_chunk() const override { return 64; }
  int max_seq() const override { return 4096; }
  bool has_drafter() const override { return drafter; }
  bool can_rollback() const override { return true; }
  int draft_max() const override { return kmax; }
  int draft_default() const override { return kdefault; }
  void rollback(int keep) override {
    hist.resize(last_pos + keep);
    h.resize(last_pos + keep);
  }
  bool draft_confidence() const override { return conf_info > 0; }
  bool draft_stop() const override { return stops; }
  void draft(int32_t tok, int pos, int k, float, uint64_t, std::vector<int32_t>& toks, std::vector<float>& probs,
             std::vector<float>&, std::vector<float>* conf, const DraftController::Stop* stop) override {
    if (conf) {
      conf->clear();
      ++conf_calls;
    }
    DraftController::Stop st;
    const bool stopping = stops && stop && conf && conf_info > 0;
    if (stopping) st = *stop;
    // continuation of hist[0..pos] + tok under the model (greedy), each position wrong with probability `miss`
    std::vector<int32_t> hs(hist.begin(), hist.begin() + pos + 1);
    std::vector<uint64_t> hh(h.begin(), h.begin() + pos + 1);
    hs.push_back(tok);
    hh.push_back(mock_mix(hh.empty() ? 7 : hh.back(), (uint64_t)tok));
    std::vector<float> lg(V);
    for (int i = 0; i < k; ++i) {
      spin_us(per_draft_us);  // a chain pays per draft made
      ++drafts_made;
      logits_of(hs, hh, (int)hs.size() - 1, lg.data());
      int32_t d = (int32_t)(std::max_element(lg.begin(), lg.end()) - lg.begin());
      const uint64_t r = mock_mix(hh.back(), 0xd1b54a32d192ed03ull + i);
      const bool wrong = (double)(r >> 11) * 0x1p-53 < miss;
      if (wrong) d = (d + 1 + (int32_t)(r % (V - 1))) % V;
      float c = 1.f;
      if (conf && conf_info > 0) {
        const uint64_t r2 = mock_mix(r, 0x2545f4914f6cdd1dull);
        const double u = (double)(r2 >> 11) * 0x1p-53, noise = 0.08 * ((double)((r2 >> 3) & 0xff) / 255.0 - 0.5);
        c = (float)(u < conf_info ? (wrong ? 0.1 : 0.9) + noise : 1.0 - miss);
        conf->push_back(c);
      }
      toks.push_back(d);
      probs.push_back(1.f);
      hs.push_back(d);
      hh.push_back(mock_mix(hh.back(), (uint64_t)d));
      if (stopping && i + 1 < k && !st.more(c)) break;  // the gate's in-chain stop
    }
  }
};

}  // namespace xeno::testing
