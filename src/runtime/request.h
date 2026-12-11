// A generation request and what it reports: the engine's request API (Engine::Task, Engine::generate).
#pragma once
#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

#include "runtime/sampler.h"

namespace xeno {

struct GenStats {
  int prompt_tokens = 0, gen_tokens = 0, reused_tokens = 0;
  bool context_full = false;  // stopped because the context (max_seq, or the conversations' shared memory) is full
  bool no_room = false;       // rejected (error set): the context memory is held by conversations that are running
  int resumed_tokens = 0;     // of the reused ones: resumed from a parked conversation (conversation store)
  int spec_steps = 0, spec_drafted = 0, spec_accepted = 0;
  std::vector<int> spec_k_count;  // speculative steps per draft length k (index k)
  // of the speculative steps: those drafted by the in-context copy drafter (no model draft call), their drafts and
  // accepted drafts, the copy tokens its confidence gate left out of those steps; model-drafter drafts cut by the
  // refutation memory
  int copy_steps = 0, copy_drafted = 0, copy_accepted = 0, copy_cut = 0, refuted_cut = 0;
  int region_steps = 0;  // draft steps that began inside a code block or a tool call (runtime/text_region.h)
  // confidence gate on the model lane: steps it decided (the drafter reported confidences), drafts it dropped after
  // they were made, drafts a chain never made because the gate stopped it (asked - made)
  int gate_steps = 0, gate_cut = 0, gate_saved = 0;
  // the dropped drafts a model-drafter call made (greedy; a call the gate ends makes few): steps whose kept drafts
  // were all accepted with two or more dropped ones behind them; of those, the next token was the first dropped
  // draft; of those, the step after would have accepted the second
  int left_steps = 0, left_first = 0, left_second = 0;
  // block-drafter calls the gate ended after the drafter's blocks: the first draft's confidence already ruled every
  // length out, so the LM head pass and the Markov passes of the call were not made (a plain step followed)
  int gate_early = 0;
  // where a speculative step's time goes (seconds over the request's steps): the model drafter's calls, the verify
  // forwards, the drafter's ingest of the accepted rows; draft_calls = model draft calls made
  double draft_s = 0, verify_s = 0, ingest_s = 0;
  int draft_calls = 0;
  // model-lane steps by the number of drafts accepted (index 0..kmax), counted only for steps that verified the
  // drafter's full block uncut (fixed length, gate and copy lane off): then P(acc >= i) / P(acc >= i-1) is the
  // conditional acceptance of position i, free of the gate's selection
  std::vector<int> spec_acc_count;
  int spec_full_k = 0;  // the block length those steps verified (0: none)
  // prefill_s: in this request's own prefill forwards; ready_s: from its start to the whole prompt ready to decode —
  // prefix reuse, the conversation store's restore, the prefill, and the other requests' steps between its chunks
  double prefill_s = 0, decode_s = 0;
  double ready_s = 0;
  // seconds since the decode began at every 100th generated token: the speed over a long generation (does it fall
  // with the position — indexer scans, clock, tiers — or stay flat)
  std::vector<float> decode_marks;
  // pool work of the decode phase (every dispatch and barrier of worker 0: forwards, drafts, sampler passes) — the
  // synchronisation count of a step, comparable across environments without timing
  uint64_t decode_dispatches = 0, decode_bar_all = 0, decode_bar_node = 0;
  // non-empty: the request was rejected (nothing generated), e.g. prompt longer than the KV capacity
  std::string error;
  bool cancelled = false;  // the request's cancel flag was set: stopped at a prefill chunk boundary or before a token
  // the conversation it ran in, and that conversation's generation when it started there (it changes whenever a
  // request starts in the conversation or the conversation is emptied): GenRequest::conv / conv_gen of a
  // background request that prepares this one's next turn
  int conv = -1;
  uint64_t conv_gen = 0;
  double prefill_tps() const { return prefill_s > 0 ? (prompt_tokens - reused_tokens) / prefill_s : 0; }
  double ready_tps() const { return ready_s > 0 ? prompt_tokens / ready_s : 0; }
  double decode_tps() const { return decode_s > 0 ? gen_tokens / decode_s : 0; }
};

struct GenRequest {
  std::vector<int32_t> prompt;
  int max_tokens = 256;
  SamplerParams sampling;
  std::vector<int32_t> stop_tokens;  // in addition to the model's EOS
  std::vector<std::string> stop_strings;
  // draft tokens per step: -1 = the model's default (adaptive length, DraftController; a fixed K: the model's
  // fixed default), 0 = off, K = K per step. At most the model's verify_max() - 1: a verify forward is a step.
  int speculative = -1;
  int chunk = 0;  // prefill chunk (0 = the model's; at most its max_chunk)
  // Snapshots (LanguageModel::snapshot_save) on the prompt's way in, -1 = none: a later prompt that diverges from
  // the conversation after one of them restores it instead of re-prefilling everything.
  //   snapshot_at  the end of the conversation history, before the generation prompt: the next turn diverges there
  //                (chat templates drop earlier turns' reasoning), and so does a regenerated reply
  //   turn_at      where the last message's own text starts: a rephrased or edited last message diverges there
  int snapshot_at = -1;
  int turn_at = -1;
  // A prefix other conversations are likely to start with (the system prompt and tool definitions; -1 = none): its
  // state goes to the conversation store as a shared entry when the prefill passes it (Engine::fill_step).
  int share_at = -1;
  // Feed the prompt and stop (no token is generated): the state is ready for a prompt that extends this one.
  bool prefill_only = false;
  // Runs only while no other request does, a slice (Tuning::idle_slice rows) at a time; it waits where it stands while
  // others run and ends (GenStats::cancelled) when one of them takes its conversation — a prompt that extends what
  // it has fed goes on from there. Nothing to do when a conversation already holds its prompt.
  bool background = false;
  // Start from an empty conversation: nothing is reused (the conversation's cache, snapshots, the store) and the
  // prompt leaves no snapshot or shared prefix behind.
  bool fresh = false;
  // The conversation to run in; -1: the engine's choice (Engine::pick_conv). conv_gen (a background request,
  // 0 = any): only while the conversation is as the request with that GenStats::conv_gen left it.
  int conv = -1;
  uint64_t conv_gen = 0;
  // Set from another thread (a server whose client went away): the request stops at the next prefill chunk boundary
  // or before the next token, GenStats::cancelled. The prompt fed so far stays in the KV cache as the cached prefix,
  // so a retry of the same prompt continues from there. (DSV4.1: a prefill stopped inside a span leaves a state only
  // a prompt that extends all of it, at least as far, can continue — the retry does; any other request starts from
  // the snapshot, the conversation store or position 0, as after a reset.)
  const std::atomic<bool>* cancel = nullptr;
};

}  // namespace xeno
