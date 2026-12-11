// A request's sampling parameters and the sampler that applies them to a row of logits.
#pragma once
#include <cstdint>
#include <random>
#include <unordered_map>
#include <vector>

namespace xeno {

class ThreadPool;

struct SamplerParams {
  float temperature = 1.0f;  // 0 → greedy
  int top_k = 0;             // 0 = off
  float top_p = 1.0f;
  float min_p = 0.0f;
  float repetition_penalty = 1.0f;
  float presence_penalty = 0.0f;
  float frequency_penalty = 0.0f;
  uint64_t seed = 0;
};

// Vectorised sampler (sampler.cpp): O(V) vector passes per call, no vocabulary-wide sort for top-p / top-k. With a
// thread pool (set_pool) the vocabulary passes run split over its workers (the caller must be the pool's worker 0):
// the same kept set and draws; the normalising sums are then accumulated in a different order, so probabilities can
// differ from the serial path by double rounding (far below fp32 resolution; a draw could differ only when the
// uniform lands within that of a cumulative boundary).
class Sampler {
 public:
  explicit Sampler(const SamplerParams& p) : p_(p), rng_(p.seed ? p.seed : std::random_device{}()) {}
  void set_pool(ThreadPool* pool) { pool_ = pool; }
  // logits are modified in place; history = previously generated/context tokens for penalties. top (here and below):
  // the index of a largest element of the row as given, when the caller knows it (LanguageModel::logits_argmax;
  // -1: it does not) — read by a sampled row without penalties instead of a pass for the maximum
  int32_t sample(float* logits, int vocab, const std::vector<int32_t>& history, int32_t top = -1);
  // The distribution under the same transformation as its kept set (sample() and speculative verification read it
  // without writing the vocabulary's probabilities): e = the call's logits, exp-shifted in place; kept =
  // {i : e[i] >= thr} ∪ extra (entries below thr); p(i) = (float)((double)e[i] / mass) for a kept i, else 0.
  struct Kept {
    const float* e = nullptr;
    int n = 0;
    float thr = 0.f;
    double mass = 1;
    std::vector<std::pair<float, int32_t>> extra;
    float p(int32_t i) const;
  };
  // temperature > 0 only (a sampled request's rows); logits modified in place
  void kept(float* logits, int vocab, const std::vector<int32_t>& history, Kept& out, int32_t top = -1);
  // the kept set's probabilities written out: out[i] = p(i) for every i
  void fill(const Kept& k, std::vector<float>& out);
  // probabilities under the same transformation, written out (kept() + fill(); temperature 0: the argmax's point mass);
  // logits modified in place
  void probs(float* logits, int vocab, const std::vector<int32_t>& history, std::vector<float>& out);
  // sample()'s draw with uniform u from the kept set: the first index whose cumulative p reaches u, in one pass
  int32_t draw(const Kept& k, double u);
  // speculative sampling's draw after a rejection: from max(0, p - q), q(i) = (float)((double)qw[i] / qtot) (the
  // drafter's row; qw null: a point mass q0 at token d), u scaled by the residual's mass (pooled: summed in
  // slice order instead of index order)
  int32_t draw_residual(const Kept& k, const float* qw, double qtot, int32_t d, float q0, double u);
  // block verification's residual max(0, ps · p - q) (q as draw_residual's): returns its mass; draw_filled then draws
  // from it with r in [0, mass) (the values stay until the sampler's next pass)
  double residual_fill(const Kept& k, const float* qw, double qtot, int32_t d, float q0, float ps);
  int32_t draw_filled(const Kept& k, double r);
  std::mt19937_64& rng() { return rng_; }
  const SamplerParams& params() const { return p_; }
  // sample() is the logits' argmax (first index of the maximum): greedy, no penalty changes the logits
  bool plain_greedy() const { return plain_greedy(p_); }
  static bool plain_greedy(const SamplerParams& p) {
    return p.temperature <= 0.f && p.repetition_penalty == 1.f && p.presence_penalty == 0.f &&
           p.frequency_penalty == 0.f;
  }

 private:
  struct Cut;
  struct alignas(64) Slot {  // one worker's partial results of a pass
    float mx = 0;
    int32_t idx = 0;
    int32_t cnt = 0;
    double sum = 0;
    double mass_hi = 0;
    int64_t cnt_hi = 0;
    double mass[16];
    int64_t cnt16[16];
  };
  bool penalised() const {
    return p_.repetition_penalty != 1.f || p_.presence_penalty != 0.f || p_.frequency_penalty != 0.f;
  }
  void apply_penalties(float* logits, int vocab, const std::vector<int32_t>& history);
  void find_octave(const float* e, int vocab, float floor, bool by_count, double target, float& lo, float& hi);
  void select(const float* e, int vocab, float floor, bool by_count, double target, Cut& cut);
  // the vocabulary passes: split over the pool's workers when there is one, else the kernels directly
  static void range(int tid, int nth, int n, int& b, int& e);
  int p_argmax(const float* x, int n);
  // x[i] = exp((x[i] - max) * inv_t), returns Σ; top >= 0: a largest element's index
  double p_max_exp(float* x, int n, float inv_t, int32_t top);
  void p_ladder(const float* x, int n, float floor, const float* tau, int nt, double* mass, int64_t* cnt);
  int p_boundary(const float* x, int n, float floor, float lo, float hi, int32_t* idx, double& mass_hi,
                 int64_t& cnt_hi);
  void p_div(const float* x, int n, double tot, float floor, float* out);
  int p_draw(const float* p, int n, double r);
  int p_draw_slots(const float* p, int n, double r);  // p_draw's scan, the slots holding the slices' sums of p
  // truncation of the exp-shifted logits (temperature > 0): the kept set {e >= thr} ∪ cut.extra, mass cut.mass
  void truncate(float* logits, int vocab, Cut& cut, float& thr, int32_t top);
  // r_ = the residual (residual) or p of the kept set, and the slices' sums in slots_ (pool) / its sum (returned)
  double fill_r(const Kept& k, bool residual, const float* qw, double qtot, int32_t d, float q0, float ps = 1.f);
  SamplerParams p_;
  std::mt19937_64 rng_;
  ThreadPool* pool_ = nullptr;
  std::vector<Slot> slots_;
  std::vector<std::pair<float, int32_t>> buf_;
  std::vector<int32_t> idx_;
  Kept kept_;                             // sample()'s
  std::vector<float> r_;                  // draw / draw_residual's values
  std::unordered_map<int32_t, int> cnt_;  // token counts of hist_ (penalties)
  std::vector<int32_t> hist_;
};

}  // namespace xeno
