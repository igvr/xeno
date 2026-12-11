// The model interface the engine drives: forwards (steps and prefill chunks), rollback of verify steps, drafts,
// snapshots, exported states and several conversations. Everything but forward / reset / sizes is optional.
#pragma once
#include <climits>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "kernels/cpu/gemv.h"  // kDecodeMaxT: the rows of a step
#include "runtime/spec.h"

namespace xeno {

class Dsv4Model;

class LanguageModel {
 public:
  virtual ~LanguageModel() = default;
  // Process n tokens at absolute position pos; write logits for the last n_out tokens (if logits != nullptr).
  // The two kinds of call, by their rows:
  //   a step   n <= step_rows(): a row's result does not depend on the rows it shares the call with. Decoding, the
  //            verification of drafts (which therefore commits what plain decoding would) and short prompt tails.
  //   a chunk  n > step_rows(): the same function to the rounding of other kernels, which may also differ between
  //            chunk sizes. Prefill only.
  // So the state after a prompt is a function of the prompt up to rounding, and exactly a function of how its rows
  // were split into calls: Engine::fill_rows is the one place that splits them.
  virtual void forward(const int32_t* tokens, int n, int pos, float* logits, int n_out) = 0;
  virtual int step_rows() const { return kDecodeMaxT; }
  virtual void reset() = 0;
  // A request has ended (finished, stopped or cancelled; the pool is idle): per-request reports and housekeeping.
  // reset() is not enough for these: a request that continues or resumes a conversation never reaches it.
  virtual void request_done() {}
  // what the model adapted to the texts it has run goes back to its state after loading (optional): runs that are
  // compared start alike
  virtual void tier_reset() {}
  virtual int prefill_keep() const { return 0; }  // rows the approximate prefill keeps (0: exact)
  // A prompt's prefill is complete and its decode steps follow (the pool is idle): what a model sets up from the
  // prompt it has just seen
  virtual void prefill_done(int /*pos*/) {}
  // rows the next step may have beyond which the model wants a step of its own (it changes something at a fixed
  // token count, the same whatever the step sizes were)
  virtual int step_limit() { return INT_MAX; }
  // prefill lookahead (optional, advisory): the tokens the forward() after the next one will process (DSV4.1 issues
  // their Engram row reads during the next forward; never changes results)
  virtual void prefetch_next(const int32_t*, int) {}
  // prefill span (optional): the forward() calls that follow feed positions [begin, end) in order, logits are read
  // only from the last one (its last n_out rows; 0: none) and nothing reads the model's state before `end` (no
  // snapshot, no park, no draft). DSV4.1 then runs its upper layers on the rows the span's end needs instead of every
  // chunk's (model/dsv4.h Dsv4Model::prefill_span). state_complete(): false while such a span is unfinished — the
  // state can then be neither saved nor exported, and only a span that span_continues() accepts (from the same
  // position, ending no earlier) may follow; anything else needs reset / snapshot_restore / state_import first.
  virtual void prefill_span(int, int, int) {}
  virtual bool state_complete() const { return true; }
  virtual bool span_continues(int, int, int) const { return false; }
  virtual int vocab() const = 0;
  virtual int max_chunk() const = 0;
  virtual int max_seq() const = 0;
  // the DeepSeek-V4.1 model behind this interface, for tests that reach into it (its hooks); null for others
  virtual Dsv4Model* dsv4() { return nullptr; }
  // speculative decoding (optional)
  virtual bool has_drafter() const { return false; }
  virtual int draft_max() const { return 0; }      // most drafts one step can use
  virtual int draft_default() const { return 0; }  // fixed drafts per step when the length is not adaptive
  // a draft call costs the same whatever k is asked for (a whole-block drafter: DSpark); false: it costs per draft
  // (a chain drafter), so the confidence gate stops the chain (draft_stop) or budgets how many to ask for
  // (DraftController::choose_gated)
  virtual bool draft_block() const { return false; }
  // draft() reports a confidence per draft when asked (the confidence gate runs only then)
  virtual bool draft_confidence() const { return false; }
  // the drafter honours draft()'s `stop`: it ends its chain after the draft the gate stops at (per-draft drafters)
  virtual bool draft_stop() const { return false; }
  // verify steps (set_recording + forward of up to verify_max() tokens + rollback) are supported: the copy drafter
  // (runtime/copy_draft.h) speculates on such a model even without a model drafter
  virtual bool can_rollback() const { return has_drafter(); }
  // most tokens a recorded (verify) forward may have: step_rows(), or fewer when the model's rollback state holds
  // fewer rows. The engine drafts at most verify_max() - 1.
  virtual int verify_max() const { return step_rows(); }
  virtual void set_recording(bool) {}
  virtual void rollback(int) {}
  virtual void drafter_ingest(int, int) {}
  // optional: the greedy choice (first index of the maximum) of a logits row the last forward() wrote, when the
  // model found it on the way (-1: not known; the sampler passes over the row)
  virtual int32_t logits_argmax(const float*) const { return -1; }
  // optional: the next forward() / forward_multi() serves greedy rows without penalties only — the caller reads the
  // first largest logit of each output row and nothing else, so a model may write −inf for rows that cannot be it
  virtual void set_greedy_only(bool) {}
  // up to k draft tokens (a drafter that drafts whole blocks may return more), their drafter probabilities, and
  // (temperature > 0) full drafter distributions [n][vocab]. conf (when asked for, non-null): the drafter's own
  // confidence per draft in (0, 1] — its estimate that the draft is accepted given the earlier ones were (DSpark's
  // confidence head) — for the confidence gate (runtime/spec.h); left empty by a drafter without one. stop (non-null
  // with conf, a drafter with draft_stop()): the gate's online decision — after each draft, stop->more(confidence)
  // says whether to make another (a copy per thread; every thread decides alike).
  virtual void draft(int32_t, int, int, float, uint64_t, std::vector<int32_t>&, std::vector<float>&,
                     std::vector<float>&, std::vector<float>*, const DraftController::Stop*) {}
  // a sampled draft's distributions as weights: a drafter that leaves dist row i unnormalised puts the row's sum here
  // (q = dist / draft_tot[i]); empty after a call whose rows are probabilities
  std::vector<double> draft_tot;
  // prefix snapshots (optional): the state after `pos` tokens, restorable while the conversation has only grown
  // since. The current conversation holds up to snapshot_slots() of them (0: none) at ascending positions: saving
  // one more drops the one at the lowest position, restoring one drops the ones after it, reset() and state_import
  // drop all.
  virtual int snapshot_slots() const { return 0; }
  virtual void snapshot_save(int) {}
  virtual bool snapshot_restore(int) { return false; }
  // conversation store (optional): the complete state after `pos` tokens as a blob (0 = unsupported)
  virtual size_t state_size(int) { return 0; }
  virtual void state_export(int, uint8_t*) {}
  virtual bool state_import(int, const uint8_t*, size_t) { return false; }
  // ... or as a delta (optional): the state after `pos` tokens given a base — a blob state_export gave at an earlier
  // position of the current conversation, whose cache rows the conversation still holds (it only grew since, through
  // nothing that went back before the base). Only the base's header is read (its first head_bytes bytes).
  // state_delta_size 0: no delta on that base. state_import_delta: base + delta into the current conversation, as
  // state_import of the whole state would.
  virtual size_t state_delta_size(int, const uint8_t*, size_t) { return 0; }
  virtual void state_export_delta(int, const uint8_t*, size_t, uint8_t*) {}
  virtual bool state_import_delta(int, const uint8_t*, size_t, const uint8_t*, size_t) { return false; }
  // several conversations (optional; model/dsv4.h set_conv / forward_multi): set_conv selects the one every call
  // above acts on (max_seq / max_chunk are the selected one's); forward_multi steps two at once, each with the
  // results of its own forward
  virtual int conversations() const { return 1; }
  virtual void set_conv(int) {}
  // context memory (optional; model/dsv4.h Dsv4Model::reserve): the current conversation can hold positions [0, n).
  // false: the conversations' shared memory is used up — reset() of another conversation returns what that one holds.
  // context_memory: bytes the conversations may take together / take now (0: no shared budget).
  virtual bool reserve(int n) { return n <= max_seq(); }
  virtual void context_memory(size_t* budget, size_t* used) const { *budget = *used = 0; }
  struct ConvStep {
    int conv;
    const int32_t* tokens;
    int n, pos;
    float* logits;
    int n_out;
  };
  virtual void forward_multi(const ConvStep*, int) {}
};

}  // namespace xeno
