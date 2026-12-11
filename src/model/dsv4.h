// DeepSeek-V4.1-Flash: the model on the CPUs (NUMA tensor parallelism over the nodes) with the GPU beside them
// (attention, some experts). The implementation is Dsv4Model::Impl (dsv4_impl.h).
#pragma once
#include <functional>
#include <memory>
#include <vector>

#include "io/pack.h"
#include "kernels/cpu/gemv.h"
#include "model/dsv4_config.h"
#include "model/dsv4_options.h"
#include "model/moe_cpu.h"
#include "platform/threadpool.h"

namespace xeno {

struct EngramStats;  // model/engram.h
struct MemFit;

// Pack skip predicate (io/pack.h); construct the Pack with it (the engine does). Never loaded are: for
// Dsv4Options::ceepuq_*, the pack's node / DDR copies of the routed experts the CEEPUQ layer files replace (the same
// layer resolution as the model's loader; the model checks that every one was replaced), the drafter without
// Dsv4Options::drafter, and the per-group wo_a slices of the o groups the CPUs never compute.
PackSkip dsv4_ceepuq_pack_skip(const Dsv4Options& o);
// Dsv4Options::ceepuq_layers syntax ("3,5-9") -> layer list (the loader's own parser)
std::vector<int> dsv4_parse_layer_list(const std::string& s);

// Result of one DSpark draft step.
struct DraftResult {
  int n = 0;                      // number of draft tokens (block size)
  std::vector<int32_t> tokens;    // draft tokens d_1..d_n
  std::vector<float> probs;       // q(d_i) under the drafter's (temperature-scaled) distribution
  std::vector<float> confidence;  // per-position confidence logits (survival)
  std::vector<float> dist;  // [n][vocab] the drafter distributions' weights (temperature > 0 only): q = dist / dist_tot
  std::vector<double> dist_tot;  // [n] the rows' sums
  std::vector<float> logits;     // [n][vocab] drafter logits incl. Markov bias (only if requested)
};

class Dsv4Model {
 public:
  Dsv4Model(const Pack& pack, ThreadPool& pool, const Dsv4Options& opt);
  ~Dsv4Model();
  const Dsv4Config& config() const { return cfg_; }

  // Process `n` tokens starting at absolute position `pos` (pos == current sequence length).
  // logits: if non-null, receives [n_out][vocab] for the last `n_out` tokens (n_out = 1 normally; n for verification).
  void forward(const int32_t* tokens, int n, int pos, float* logits, int n_out = 1);
  void reset();  // clear the KV caches and every rolling state
  // ---- several conversations (GPU attention: kConversations of them): each keeps its own state (KV on the GPU, the
  // drafter's rings, the Engram look-back, snapshots, span, rollback record). set_conv(k) makes conversation k the one
  // every other call acts on (forward, reset, snapshot, rollback, state_*, draft / drafter_ingest). forward_multi steps
  // several at once — the GPU's attention of some beside the CPUs' FFN of the others — a decode / verify step of up to
  // kDecodeMaxT rows each, with the results each would get from its own forward (bit for bit); afterwards each
  // conversation's drafter_ingest (after set_conv) reads its own rows of the step. The current conversation is
  // unchanged by it.
  struct ConvStep {
    int conv;
    const int32_t* tokens;
    int T, pos;
    float* logits;  // [n_out][vocab] for the step's last n_out rows (null: none)
    int n_out;
  };
  static constexpr int kConversations = 6;  // with the attention on the GPU (= GpuAttn::kMultiMax); else 1
  int conversations() const;
  void set_conv(int k);
  void forward_multi(const ConvStep* steps, int n);
  // Context memory (GPU attention; without it reserve is n <= max_seq and the numbers are 0). reserve(n): the current
  // conversation can hold positions [0, n) — every forward needs pos + n rows reserved (forward() reserves its own
  // and is fatal when the memory is not there: a caller that can do something about it asks first). false: the
  // budget is used up; reset() of another conversation returns what that one holds.
  bool reserve(int64_t positions);
  struct ContextMemory {
    size_t budget = 0, used = 0, conv = 0;  // bytes: all conversations may take / take now, the current one's
    double per_position = 0;                // bytes a position costs
  };
  ContextMemory context_memory() const;
  // a prompt's prefill is complete (the conversation holds pos positions): the GPU's routed experts follow its routing
  void prefill_done(int64_t pos);
  // rows the next decode / verify step may have (the followed GPU experts are chosen again at fixed token counts)
  int step_limit() const;
  // the current conversation's following of the GPU's routed experts: on (GPU experts set up), no choice yet (its steps
  // leave the followed experts out), generated tokens counted, the count of its next choice (0: none), (token, expert)
  // pairs counted
  struct FollowState {
    bool on = false, fresh = true;
    int64_t n = 0, next = 0;
    uint64_t pairs = 0;
  };
  FollowState follow_state() const;
  void request_done();  // a request has ended: the tiers' and GPU memory reports, the tiers' residency saved
  void tier_reset();    // the expert tiers of a fresh process: the placement and use counts of the load (compared runs)
  // Prefill lookahead (advisory): the tokens the forward() after the next one will process, at the next forward's
  // pos + n. The next forward() hashes them with its own end as look-back and queues their Engram row reads behind
  // its own, so they land while it computes; the forward that then processes them uses those reads only if its row ids
  // are exactly the prefetched ones — outputs never depend on the hint. No-op without Engram layers in the range;
  // consumed by the next forward, cleared by reset.
  void prefetch_next(const int32_t* tokens, int n);
  // Prefill span (optional): the forward() calls that follow feed positions [begin, end) in order, logits are read
  // only from the last one (its last n_out rows; 0: none, the span ends in a snapshot or another span), and nothing
  // reads the model's state before `end` — no snapshot, no export, no draft. The layers after the last kv source then
  // run only the rows the end of the span needs (dsv4_row_windows.h), not the rows each chunk's own end would. The
  // same outputs and the same state at `end` as without the call, to the rounding of another chunking. Without it
  // every forward is a span of its own (the state is whole after each).
  // state_complete(): false between the forwards of a span that left rows to its later ones — the state is then no
  // prefix of an arbitrary continuation: it cannot be saved or exported, and only prefill_span from the position it
  // stands at, to an end - n_out no earlier than the unfinished span's, continues it (span_continues says whether a
  // span would: a cancelled request's retry, or a prompt that extends the same tokens further). Anything else needs
  // reset / snapshot_restore / state_import first. A span is over when its last position is fed.
  void prefill_span(int begin, int end, int n_out = 1);
  bool state_complete() const;
  bool span_continues(int begin, int end, int n_out) const;
  // what the forwards ran so far (cumulative; never reset): token-layers fed (rows × layers of the range), of them
  // run whole, and rows that only published their window entry in a layer. fed == run without row windows.
  void row_stats(uint64_t* fed, uint64_t* run, uint64_t* kv_only) const;
  // the layer the row windows start at (the last kv source); -1: this model / range has none
  int decoder_first_layer() const;
  // the Engram row reader's counters (false: no Engram layer in the range)
  bool engram_stats(EngramStats& s) const;
  int vocab() const { return cfg_.vocab; }
  int64_t max_seq()
      const;  // KV capacity actually allocated (Dsv4Options::max_seq <= 0: the largest that fits every node)
  // rows one forward() takes: max_chunk, or twice that while the GPU-attention prefill pipeline is on (two
  // micro-chunks)
  int max_forward_rows() const;
  void set_prefill_keep(int rows);  // Dsv4Options::prefill_keep, between forwards
  int prefill_keep() const;
  // the test hooks the model was loaded with; those documented "may change between forwards" may be set here
  Dsv4Options::Hooks& hooks() { return opt_.hooks; }
  // the memory fit table after loading (model/dsv4_fit.h; the one the load logs): activations / KV / Engram cache /
  // CEEPUQ tiers as allocated, the pack's resident bytes under --load direct
  const MemFit& memory_fit() const;

  // ---- speculative decoding
  // While recording, a forward keeps what is needed to roll back to `keep` of its tokens.
  void set_recording(bool on);
  void rollback(int keep);
  // prefix snapshots: save the state after `pos` tokens; restore it later (false: no snapshot at pos). The current
  // conversation holds up to snapshot_slots() of them at ascending positions: saving one more drops the one at the
  // lowest position, restoring one drops the ones after it; reset and state_import drop all.
  int snapshot_slots() const;
  void snapshot_save(int pos);
  bool snapshot_restore(int pos);
  // Conversation store: the complete state after `pos` tokens (rolling state + KV / indexer caches up to pos) as a blob
  size_t state_size(int pos);
  void state_export(int pos, uint8_t* dst);
  bool state_import(int pos, const uint8_t* src, size_t bytes);  // false: blob from another configuration
  // ... or as a delta on a base (LanguageModel::state_delta_size): the rolling state and the cache rows past the
  // base's counts
  size_t state_delta_size(int pos, const uint8_t* base_head, size_t head_bytes);
  void state_export_delta(int pos, const uint8_t* base_head, size_t head_bytes, uint8_t* dst);
  bool state_import_delta(int pos, const uint8_t* base, size_t base_bytes, const uint8_t* delta, size_t bytes);
  bool has_drafter() const;
  // fp8 act-quant of the attention output o before wo_a (the checkpoint's model.py)
  bool o_act_quant() const;
  int draft_block() const { return cfg_.dspark_block; }
  bool draft_confidence() const;  // the drafter has a confidence head (DraftResult::confidence is meaningful)
  // Feed main-model hidden states of tokens [0, n) of the most recent forward() (positions pos0..pos0+n-1) into
  // the drafter's KV windows. Must be called for every committed token. (A step's ingests are made together, with the
  // next call that needs them: after a forward_multi one job for all its conversations.)
  void drafter_ingest(int pos0, int n);
  // The greedy choice of a logits row the last forward() wrote (decode / verify steps): the first index of the
  // row's maximum, as the sampler's argmax takes it, found by the head pass's threads; -1 when it has none for that
  // row (another forward's buffer, a row with a NaN or nothing above -inf, a group step).
  int32_t logits_argmax(const float* logits_row) const;
  // The next forward() / forward_multi() serves greedy rows without penalties only (the caller reads each output row's
  // first largest logit, through logits_argmax or a scan): the head may then take its int8 copy and recompute only the
  // rows whose bound reaches the largest (kernels/cpu/head_q8.h) — the other logits are −inf. Cleared by each forward.
  void set_greedy_only(bool on);
  // Draft a block after committed position `pos` (last token whose main hidden was ingested), starting with the
  // already-sampled token `tok` at position pos+1. temperature 0 = greedy.
  // early (optional): asked once the blocks have run, with the first draft's confidence logit — known before the LM
  // head pass and the Markov loop (it reads the drafter's last hidden state and W1[tok] only). false = no draft of
  // this call will be verified: the call returns no drafts (n = 0) without the head pass and the Markov passes.
  // more (optional, temperature 0 only, a drafter with a confidence head): asked after each draft but the last with
  // its confidence logit. false = no later draft of this call will be verified: the call ends there, n = the drafts
  // made (logits: their rows).
  // dist_reuse (optional, temperature > 0): a vector whose storage becomes DraftResult::dist — a caller that hands the
  // previous call's back saves the 2.6 MB allocation and zero-fill of every sampled call (its contents are
  // overwritten). DraftResult::dist row i = the weights of position i's distribution (the exp-shifted logits the draw
  // read), dist_tot[i] their sum.
  DraftResult draft(int32_t tok, int pos, float temperature, uint64_t seed,
                    const std::function<bool(float)>* early = nullptr, std::vector<float>* dist_reuse = nullptr,
                    const std::function<bool(float)>* more = nullptr);
  bool draft_keep_logits = false;  // tests: fill DraftResult::logits
  // tests: set the main-model hidden rows [n][n_target*dim] that drafter_ingest() consumes
  void set_main_hidden(const float* rows, int n);
  // tests: the main-hidden rows the last forward() kept for drafter_ingest() (its own tap: the mean over the hc copies
  // of every DSpark target layer's input, concatenated) — row t of that forward at index t − *t0, *rows rows at most
  // (a longer forward keeps its last *rows). nullptr without a drafter.
  const float* main_hidden(int* t0, int* rows) const;

  // debug hook: called after each layer with the residual stream [n][hc][dim] (node 0 replica)
  std::function<void(int layer, const float* x_hc, int n)> on_layer;
  // optional: residual stream input override for layer_lo (validation): [n][hc][dim]
  const float* x_hc_input = nullptr;
  // The HC pre-mix carried from layer to layer (model.py Block.forward returns the FFN's pre-mix; the next attention
  // collapses its input with it, the head with the last one). It is per token and never crosses forward calls.
  // pre_mix_input [n][hc]: the carry into layer_lo — required when layer_lo > 0 or only the head runs
  // (layer_lo > layer_hi), else layer 0's one-hot is used. on_layer_mix: after each layer, its FFN pre-mix (the carry
  // out, [n][hc], node 0). The pair lets layer-wise runs and tests chain sub-ranges exactly like x_hc.
  const float* pre_mix_input = nullptr;
  std::function<void(int layer, const float* pre_mix, int n)> on_layer_mix;
  // validation hooks on the discrete decisions (node 0 thread 0, right after they are made; no cost when unset):
  // on_topk — an index source's selection, per token t the nsel[t] compressed indices
  // sel[t * stride ..] it attends (unordered, no window part); on_route — the k routed experts of each token [n][k]
  // (this layer's active count; the shared expert not included). The end-to-end stream cannot see a wrong candidate
  // mask or stale index keys (below the reference's own noise); exact set overlaps can (tests/test_dsv41_ref.cpp).
  std::function<void(int layer, const int32_t* sel, const int32_t* nsel, int stride, int n)> on_topk;
  std::function<void(int layer, const int32_t* experts, int k, int n)> on_route;
  // validation input on the same decision: when set and it returns non-null, the routed experts [n][k] of layer l for
  // the call's n tokens REPLACE the gate's top-k (the routing weights follow from the gate scores of those experts, as
  // model.py's Gate does with its indices). Called by every node's routing thread (concurrently: must be read-only).
  // test_dsv41_ref --ref-routes feeds the reference's experts: the stream without routing flips, which separates a
  // near-tie flip (chaos) from a wrong computation upstream of the router.
  std::function<const int32_t*(int layer, int n)> route_input;
  // validation: token t's biased gate scores [E] of layer l, the key the top-k selects on (node 0's routing thread,
  // tokens in order; not called on hash-routed layers). Reported with route_input set too: test_dsv41_ref measures a
  // routing flip's margin (how near a tie the swapped experts were) against the score noise.
  std::function<void(int layer, int t, const float* biased, int E)> on_gate;
  // validation: teacher forcing. When set (with on_layer or on_layer_mix: the layers then end on a barrier) and it
  // returns true, layer l > layer_lo starts from *x_hc [n][hc][dim] and the carry *pre_mix [n][hc] instead of layer
  // l - 1's output — every layer judged on the reference's own input, which localises a deviation to one layer without
  // the chaos the layers before it add (test_dsv41_ref --teacher). Read-only, called by every worker.
  std::function<bool(int layer, int n, const float** x_hc, const float** pre_mix)> layer_input;

  struct Impl;

 private:
  Dsv4Config cfg_;
  Dsv4Options opt_;
  const Pack& pack_;
  ThreadPool& pool_;
  std::unique_ptr<Impl> impl_;
};

}  // namespace xeno
