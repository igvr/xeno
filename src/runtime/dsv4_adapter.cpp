// The DeepSeek-V4.1 model (model/dsv4.h) behind the engine's LanguageModel interface.
#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>

#include "model/dsv4.h"
#include "runtime/engine_impl.h"

namespace xeno {

namespace {
class Dsv4Adapter : public LanguageModel {
 public:
  Dsv4Adapter(const Pack& p, ThreadPool& pool, const EngineOptions& o) {
    Dsv4Options d;
    d.max_seq = o.max_seq;
    d.max_chunk = o.max_chunk;
    d.prefill_keep = o.prefill_keep;
    d.layer_lo = o.layer_lo;
    d.layer_hi = o.layer_hi;
    d.ceepuq_dir = o.ceepuq_dir;
    d.ceepuq_tables = o.ceepuq_tables;
    d.ceepuq_layers = o.ceepuq_layers;
    d.ceepuq_plan = o.ceepuq_plan;
    d.tier_state = o.tier_state;
    d.engram_meta = o.engram_meta;
    d.engram_cache_rows = o.engram_cache_rows;
    d.drafter = o.drafter;
    d.ceepuq_tiers = o.ceepuq_tiers;
    d.o_share = o.o_share;
    d.pack_tiers = true;  // the engine's model is its pack's only user
    d.gpu_context_bytes = (size_t)(std::max(0.0, o.gpu_context_mb) * 1048576.0);
    d.gpu_experts = o.gpu_experts;
    d.checksum = o.checksum;
    d.cuda_graphs = o.cuda_graphs;
    d.hooks = o.hooks;
    m_ = std::make_unique<Dsv4Model>(p, pool, d);
    max_chunk_ = m_->max_forward_rows();  // 2 x o.max_chunk with the GPU-attention prefill pipeline
    max_seq_ = (int)m_->max_seq();  // o.max_seq <= 0: what fits the nodes (CPU attention) / the model's limit (GPU)
  }
  void forward(const int32_t* t, int n, int pos, float* logits, int n_out) override {
    m_->forward(t, n, pos, logits, n_out);
  }
  void reset() override { m_->reset(); }
  void request_done() override { m_->request_done(); }
  void tier_reset() override { m_->tier_reset(); }
  int prefill_keep() const override { return m_->prefill_keep(); }
  void prefill_done(int pos) override { m_->prefill_done(pos); }
  int step_limit() override { return m_->step_limit(); }
  void prefetch_next(const int32_t* t, int n) override { m_->prefetch_next(t, n); }
  void prefill_span(int begin, int end, int n_out) override { m_->prefill_span(begin, end, n_out); }
  bool state_complete() const override { return m_->state_complete(); }
  bool span_continues(int begin, int end, int n_out) const override { return m_->span_continues(begin, end, n_out); }
  int vocab() const override { return m_->vocab(); }
  int max_chunk() const override { return max_chunk_; }
  int max_seq() const override { return max_seq_; }
  bool reserve(int n) override { return n <= max_seq_ && m_->reserve(n); }
  void context_memory(size_t* budget, size_t* used) const override {
    const Dsv4Model::ContextMemory cm = m_->context_memory();
    *budget = cm.budget, *used = cm.used;
  }
  bool has_drafter() const override { return m_->has_drafter(); }
  Dsv4Model* dsv4() override { return m_.get(); }
  // DSpark drafts a whole block per call (its cost does not depend on how many drafts are used)
  int draft_max() const override { return m_->draft_block(); }
  int draft_default() const override { return m_->draft_block(); }
  bool draft_block() const override { return true; }
  // the confidence head loads with the drafter: false only without one
  bool draft_confidence() const override { return m_->draft_confidence(); }
  bool can_rollback() const override { return true; }
  void set_recording(bool on) override { m_->set_recording(on); }
  void rollback(int keep) override { m_->rollback(keep); }
  void drafter_ingest(int pos0, int n) override { m_->drafter_ingest(pos0, n); }
  int32_t logits_argmax(const float* lg) const override { return m_->logits_argmax(lg); }
  void set_greedy_only(bool on) override { m_->set_greedy_only(on); }
  int snapshot_slots() const override { return m_->snapshot_slots(); }
  void snapshot_save(int pos) override { m_->snapshot_save(pos); }
  bool snapshot_restore(int pos) override { return m_->snapshot_restore(pos); }
  size_t state_size(int pos) override { return m_->state_size(pos); }
  void state_export(int pos, uint8_t* dst) override { m_->state_export(pos, dst); }
  bool state_import(int pos, const uint8_t* src, size_t n) override { return m_->state_import(pos, src, n); }
  size_t state_delta_size(int pos, const uint8_t* b, size_t hb) override { return m_->state_delta_size(pos, b, hb); }
  void state_export_delta(int pos, const uint8_t* b, size_t hb, uint8_t* dst) override {
    m_->state_export_delta(pos, b, hb, dst);
  }
  bool state_import_delta(int pos, const uint8_t* b, size_t bb, const uint8_t* d, size_t n) override {
    return m_->state_import_delta(pos, b, bb, d, n);
  }
  int conversations() const override { return m_->conversations(); }
  void set_conv(int k) override { m_->set_conv(k); }
  void forward_multi(const ConvStep* q, int n) override {
    std::vector<Dsv4Model::ConvStep> st(n);
    for (int i = 0; i < n; ++i) st[i] = {q[i].conv, q[i].tokens, q[i].n, q[i].pos, q[i].logits, q[i].n_out};
    m_->forward_multi(st.data(), n);
  }
  void draft(int32_t tok, int pos, int, float temp, uint64_t seed, std::vector<int32_t>& toks,
             std::vector<float>& probs, std::vector<float>& dist, std::vector<float>* conf,
             const DraftController::Stop* stop) override {
    // A whole block: nothing to stop inside it, but the gate's stop can tell from the first draft's confidence alone
    // that no length will be verified (its more() is false and its best prefix empty: the bound takes every later
    // draft as accepted; under the causal rule the first draft was simply not admitted) — then the call ends before
    // the head pass. Not on the gate's exploration step, which verifies one draft past its choice.
    // A greedy call asks the stop again after each draft and ends where no later draft can change the gate's choice (a
    // sampled one makes its whole block: the causal rule's priors are averages over whole blocks).
    std::function<bool(float)> early, more;
    auto prob = [](float logit) { return (float)std::max(1e-9, 1.0 / (1.0 + std::exp(-(double)logit))); };
    if (stop && conf && m_->draft_confidence()) {
      early = [stop, prob](float logit) {
        DraftController::Stop st = *stop;
        const bool go = st.more(prob(logit));
        return go || st.bj != 0 || st.explore;
      };
      if (temp <= 0.f) more = [st = *stop, prob](float logit) mutable { return st.more(prob(logit)); };
    }
    // The last sampled call's distributions come back in `dist` (the engine does not clear it between steps): at full
    // size, so the drafter's resize neither allocates nor zero-fills 2.6 MB per call
    if (dist.size() > dist_buf_.size()) dist_buf_.swap(dist);
    DraftResult r = m_->draft(tok, pos, temp, seed, early ? &early : nullptr, temp > 0.f ? &dist_buf_ : nullptr,
                              more ? &more : nullptr);
    draft_tot.swap(r.dist_tot);  // (empty: greedy, or ended early)
    toks = r.tokens;
    probs = r.probs;
    if (!r.dist.empty())
      dist = std::move(r.dist);  // the buffer goes to the caller, who hands it back with the next call
    else
      dist.clear();  // greedy, or ended early: dist_buf_ still holds it
    if (!conf) return;
    conf->clear();
    if (!m_->draft_confidence()) return;
    // the confidence head's survival logit → probability (the engine's calibration table absorbs its scale); in
    // double and floored, so a very negative logit stays inside (0, 1]
    for (float c : r.confidence) conf->push_back(prob(c));
  }

 private:
  std::unique_ptr<Dsv4Model> m_;
  int max_chunk_, max_seq_;
  std::vector<float> dist_buf_;  // storage for the next sampled draft's distributions
};
}  // namespace

std::unique_ptr<LanguageModel> make_dsv4_model(const Pack& pack, ThreadPool& pool, const EngineOptions& opt) {
  return std::make_unique<Dsv4Adapter>(pack, pool, opt);
}

}  // namespace xeno
