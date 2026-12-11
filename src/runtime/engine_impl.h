// Internals shared by the engine's source files (engine*.cpp, dsv4_adapter.cpp).
#pragma once
#include <memory>
#include <random>
#include <vector>

#include "runtime/engine.h"

namespace xeno {

// The pack's model behind the LanguageModel interface (dsv4_adapter.cpp)
std::unique_ptr<LanguageModel> make_dsv4_model(const Pack& pack, ThreadPool& pool, const EngineOptions& opt);

inline size_t common_prefix(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
  size_t k = 0;
  while (k < a.size() && k < b.size() && a[k] == b[k]) ++k;
  return k;
}

constexpr int kGroupDrafts = 1;  // group decode: drafts per member while a group of two decodes (0: plain)

// The draft lanes of one request (Engine::propose / commit, Lanes::Full): what it may draft, its buffers, and the
// step in flight.
struct Engine::Task::Spec {
  bool on = false;  // the request drafts at all
  int kcap_model = 0, kcap_copy = 0, kcap = 0, spec_k = 0;
  bool adaptive = false, sampled = false, causal = false, gate = false;
  int copy_mode = 0;  // Tuning::copy_draft as the request found it
  std::vector<int32_t> dtoks, ctoks;
  int dn = 0;             // the drafts the last model-drafter call made (dtoks[0, dn))
  int32_t left_tok = -1;  // GenStats::left_second: the token the next step's first row must choose
  std::vector<float> dq, ddist, dconf, cconf;
  std::vector<double> dtot;  // ddist's row sums when the drafter left them unnormalised (LanguageModel::draft_tot)
  std::vector<Sampler::Kept> kept;   // the verified rows' kept sets (block verification)
  std::vector<double> bv_r, bv_eta;  // its ratios and uniforms
  std::uniform_real_distribution<double> u01{0, 1};
  // the step
  int want_c = 0, offer_c = 0, kgate = 0;
  bool use_copy = false, cut = false, gated = false, full = false, dist_valid = false;
  double ts = 0;
};

}  // namespace xeno
