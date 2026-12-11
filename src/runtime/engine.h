// The engine: a model, its tokenizer and chat format, and the loop that runs requests in the model's conversations
// (prefill slices beside decode steps, speculative decoding through two draft lanes, prefix reuse, the conversation
// store). Single-threaded: every call but chat_request / next_turn_prefix runs on the thread that built the engine.
#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "io/pack.h"
#include "model/dsv4_options.h"
#include "platform/threadpool.h"
#include "runtime/chat.h"
#include "runtime/conv_store.h"
#include "runtime/copy_draft.h"
#include "runtime/language_model.h"
#include "runtime/request.h"
#include "runtime/sampler.h"
#include "runtime/spec.h"
#include "runtime/text_region.h"
#include "tokenizer/bpe.h"
#include "tokenizer/encode_cache.h"

namespace xeno {

struct EngineOptions {
  std::string pack_dir;
  LoadMode load = LoadMode::Direct;
  // positions a conversation can reach (Dsv4Options::max_seq): CPU attention allocates its KV caches for it (0 = the
  // largest that fits), GPU attention takes context memory only as conversations grow (0 = the model's limit)
  int max_seq = 32768;
  int max_chunk = 0;  // prefill chunk; 0 = auto: 512 on AMX CPUs (experts then see ≥ 8 tokens → AMX GEMMs), else 256
  // Conversation store: GB of parked conversation states (DDR); < 0 = auto: with DDR (flat mode) 3/4 of the DDR left
  // after loading (minus 4 GB), without DDR 0 = off.
  double park_gb = -1;
  // Disk tier of the conversation store (runtime/park_disk.h): "" = off; every parked conversation is written
  // through to it and resumed from it when DDR no longer holds it — also after a restart.
  // park_disk_gb < 0 = auto: half of (what the directory already holds + the file system's free space).
  std::string park_dir;
  double park_disk_gb = -1;
  int layer_lo = 0, layer_hi = -1;  // layer range (tests with partial packs); -1 = all
  // DeepSeek-V4: CEEPUQ routed experts (Dsv4Options::ceepuq_dir / ceepuq_tables / ceepuq_layers) and their placement
  // plan (Dsv4Options::ceepuq_plan: "" = <ceepuq_dir>/placement.json when it exists)
  std::string ceepuq_dir, ceepuq_tables, ceepuq_layers, ceepuq_plan;
  // DeepSeek-V4: the CEEPUQ tiers' state file (Dsv4Options::tier_state: "" = not kept, "auto" = <plan>.tiers;
  // xeno-server defaults to "auto": the residency a server adapted survives its restart)
  std::string tier_state;
  // DeepSeek-V4.1: Engram metadata (Dsv4Options::engram_meta: "" = <pack>/engram_meta.bin) and the rows per table
  // cached in DDR
  std::string engram_meta;
  size_t engram_cache_rows = size_t(1) << 16;
  // APPROXIMATE prefill (Dsv4Options::prefill_keep): > 0 = a prefill of more new tokens runs the layers after the
  // last kv source on its last N rows only; 0 = exact
  int prefill_keep = 0;
  int o_share = 0;  // Dsv4Options::o_share
  // the uncores' clock in MHz while the engine works (0: their highest; PowerProfile::set_uncore_busy)
  int uncore_busy_mhz = 0;
  // DeepSeek-V4: false = the pack's DSpark drafter (d<k>. tensors) is neither loaded nor used (--no-drafter)
  bool drafter = true;
  // DeepSeek-V4: false = the CEEPUQ experts stay where the placement plan put them (Dsv4Options::ceepuq_tiers)
  bool ceepuq_tiers = true;
  // DSV4.1 with the attention on the GPU: MiB of device memory for the conversations' KV state, all of them together
  // (Dsv4Options::gpu_context_bytes); 0 = all the device has left beside the weights
  double gpu_context_mb = 0;
  // Tuning::step_clock's model of a step, in one-row steps: + row per verified draft, + draft for the model drafter's
  // call (--spec-clock ROW,DRAFT; the pack's step costs: serve.json)
  double spec_clock_row = 0.4, spec_clock_draft = 0.24;
  // experts on the GPU when the pack names none (Dsv4Options::gpu_experts; tests)
  std::string gpu_experts;
  // debug aids (Dsv4Options::checksum / cuda_graphs; the tools' Debug options --checksum, --no-cuda-graphs)
  bool checksum = false;
  bool cuda_graphs = true;
  Dsv4Options::Hooks hooks;  // test hooks (Dsv4Options::Hooks)
};

class Engine {
 public:
  explicit Engine(const EngineOptions& opt);
  // tests: an engine around a given model and tokenizer (no pack)
  Engine(std::unique_ptr<LanguageModel> model, std::unique_ptr<BpeTokenizer> tok, std::vector<int32_t> eos);
  ~Engine();
  const BpeTokenizer& tokenizer() const { return *tok_; }
  const std::string& arch() const { return arch_; }
  int vocab() const { return model_->vocab(); }
  int max_chunk() const { return model_->max_chunk(); }  // rows of the largest prefill forward
  std::vector<int32_t> eos_tokens() const { return eos_; }

  // A request's prompt on its way into the model, between two of its forwards: the conversation holds the prompt
  // up to `pos`, so the engine may step other conversations in between.
  struct Prefill {
    int pos = 0, P = 0;  // prompt rows fed, of P
    int chunk = 0;       // rows of a forward when nothing limits it further
    int span_end = 0;    // end of the span announced to the model (LanguageModel::prefill_span); == pos: none open
    int cuts[4] = {-1, -1, -1, -1};           // where something reads the model before the prompt's end, and what:
    enum { kTurn, kHistory, kShare, kFork };  // a snapshot (GenRequest::turn_at, snapshot_at), a shared-prefix entry
    double t_begin = 0;
    std::vector<float> logits;  // the last prompt row's, when done
    int next_cut(int p) const;  // the first cut after p, or P
  };

  // A request in the engine. The caller sets req and on_text (and on_done) and keeps the Task alive until on_done
  // was called (run() with a list, generate(): until they return); everything else is the engine's (and so is
  // req.prompt while the request decodes: it is the start of the history then, back in req when the request has ended).
  struct Task {
    GenRequest req;
    std::function<bool(const std::string& piece, int32_t token)> on_text;  // return false to stop
    std::function<void()> on_done;  // on the engine's thread, when the request has ended; `st` is final then
    GenStats st;
    Task();
    ~Task();
    Task(const Task&) = delete;
    Task& operator=(const Task&) = delete;

   private:
    friend class Engine;
    struct Spec;  // the request's draft lanes (engine_impl.h)
    enum class Phase { New, Fill, Decode, Done } phase = Phase::New;
    int conv = -1;
    Prefill pf;
    // decoding: `pos` committed tokens in the model, `next` (already streamed) goes in with the next step
    int pos = 0;
    int32_t next = -1;
    double t1 = 0;  // the decode phase's start
    std::unique_ptr<Sampler> sampler;
    std::unique_ptr<StreamDecoder> sd;
    std::vector<int32_t> history;
    std::string text;
    TextRegion region;  // where `text` ends: the copy lane's ground
    std::unique_ptr<Spec> spec;
    std::vector<int32_t> batch;  // the step's rows: next, then its drafts
    float* lg = nullptr;         // their logits
    bool lane_step = false;      // the engine's step before this one was this request's, on the draft lanes: timed
    uint64_t runs0 = 0, ba0 = 0, bn0 = 0;
  };
  // Where run() takes its requests from. next(): a request to start now, or null when none waits. idle: the engine
  // has nothing to do — next() may then block until there is something, and null ends run(). Called on the engine's
  // thread between two steps, so it is also where a caller runs short jobs of its own on that thread.
  struct Source {
    virtual ~Source() = default;
    virtual Task* next(bool idle) = 0;
  };
  // The engine's loop; call it from the thread that constructed the engine (the pool's worker 0:
  // platform/threadpool.h).
  // Every request runs in a conversation of its own (prefix reuse, snapshots, parking and resuming per
  // conversation); with a model of one conversation they run one after another. Between two steps the loop admits
  // what the source has, then makes one step:
  //   a prefill forward   of one request. Alone: whole chunks. Beside decoding requests: Tuning::prefill_slice
  //                       rows, then decode steps until those have had their part of the time (prefill_share is the
  //                       prefill's percent); of several prefills the one with the least left goes first.
  //   a decode step       of every decoding request together (LanguageModel::forward_multi; one alone: forward).
  //                       One alone drafts through both lanes (model drafter and copy drafter, adaptive length);
  //                       two draft kGroupDrafts tokens each when greedy; more decode plain.
  //   a background slice  when nothing else runs (GenRequest::background).
  // Streams each request's text through its on_text. A request stops at its next step when its cancel flag is set.
  // At temperature 0 every request generates the tokens it generates alone (a prompt fed in slices: the tokens of
  // a request with that chunk, GenRequest::chunk, where the model's rounding depends on the chunking).
  void run(Source& src);
  // the given requests, and those admit() returns between steps, until all have ended
  void run(const std::vector<Task*>& tasks, const std::function<Task*()>& admit = nullptr);
  // one request, to its end, in the current conversation (use_conv) unless it names one
  GenStats generate(const GenRequest& req, const std::function<bool(const std::string& piece, int32_t token)>& on_text);

  int conversations() const { return (int)convs_.size(); }
  // the conversation a prompt should run in (free_only: among those no running request holds): the one it
  // continues (the longest such), else an empty one, else the one used longest ago, which goes to the store when
  // the prompt replaces it. -1: none.
  int pick_conv(const std::vector<int32_t>& prompt, bool free_only = false);
  void use_conv(int k);
  // Context memory for the current conversation to hold `positions` positions (LanguageModel::reserve). When the
  // conversations' shared memory is used up, idle conversations give theirs back, least recently used first, each
  // parked in the conversation store before it is reset. false: beyond the model's limit, or every other
  // conversation is running a request.
  bool make_room(int positions);
  // Raw forward access (benchmarks / tests)
  LanguageModel& model() { return *model_; }
  // A chat's prompt tokens and its snapshot points (GenRequest::snapshot_at, turn_at, share_at). Reads nothing of
  // the model: a server calls it (and next_turn_prefix) on the request's own thread, not the engine's.
  void chat_request(GenRequest& rq, const std::vector<ChatMessage>& msgs, const ChatOptions& co) const;
  void reset_cache();                           // the current conversation: empty
  void reset_tiers() { model_->tier_reset(); }  // LanguageModel::tier_reset
  // conversation store stats
  size_t parked_count() const { return store_.count(); }
  size_t parked_bytes() const { return store_.bytes(); }
  size_t parked_disk_count() const { return store_.disk_count(); }
  size_t parked_disk_bytes() const { return store_.disk_bytes(); }
  // Conversation store set-up (the pack constructor calls it from EngineOptions; tests call it directly)
  void configure_park(double ddr_gb, const std::string& dir, double disk_gb, uint64_t fingerprint) {
    store_.configure(ddr_gb, dir, disk_gb, fingerprint);
  }
  // Park every conversation (shutdown: the disk tier keeps them for the next run). No-op without a store.
  void park_flush();
  // The part of the next turn's prompt that is already known when a turn has ended: the conversation with the reply
  // as the template will render it then (an earlier turn's reasoning dropped), up to where the next message's text
  // starts — that turn's GenRequest::turn_at. `next_role`: the role that follows ("user", or "tool" after tool
  // calls). Empty when nothing can be told.
  std::vector<int32_t> next_turn_prefix(const std::vector<ChatMessage>& msgs_with_reply, const ChatOptions& co,
                                        const std::string& next_role) const;
  // adaptive draft length state (persists across requests): the model drafter's lane and the copy drafter's lane,
  // each kept per regime (sampled = temperature > 0: acceptance is min(1, p/q) there, an argmax match when greedy)
  const DraftController& draft_controller(bool sampled = false) const { return lane_.ctl[sampled]; }
  const DraftController& copy_controller(bool sampled = false) const { return lane_.cctl[sampled]; }
  const CopyDrafter& copy_drafter() const { return copy_; }
  // What the engine has learned from the requests so far (the draft lanes' acceptance and step times): a benchmark
  // that compares runs starts each of them from one copy of it.
  struct Adaptation {
    DraftController ctl[2], cctl[2];
    RateEma gate_rate[2];
    int copy_declined = 0;
  };
  Adaptation adaptation() const;
  void set_adaptation(const Adaptation& a);
  // The loop's sizes and the draft lanes. The defaults are what is served; tests on mock models set their own.
  struct Tuning {
    // smallest common prefix (tokens) stored as a shared entry of the conversation store; 0 = none
    int prefix_share_min = 1024;
    // a prefill of at most this many new rows is fed in steps, not chunks (LanguageModel::forward); 0 = off
    int tail_exact = 32;
    int prefill_share = 50;    // percent of the time a prefill beside decoding requests gets, their steps the rest
    int prefill_slice = 2048;  // rows a prefill feeds between two turns of the decoding requests (0: its whole chunk)
    // rows a background prefill feeds before the engine looks for requests again (0: its whole chunk)
    int idle_slice = 512;
    int copy_draft = 1;      // the in-context copy lane: 0 = off, 1 = inside code blocks and tool calls, 2 = everywhere
    bool draft_gate = true;  // the confidence gate on the model draft lane (adaptive draft length)
    // the draft gates' step times from a fixed model of a step (EngineOptions::spec_clock_*) instead of the wall
    // clock: the same draft lengths in every run of a prompt (xeno bench; the output is the same either way)
    bool step_clock = false;
  } tune;

 private:
  // One conversation of the model: what its KV state holds.
  struct Conv {
    std::vector<int32_t> tokens;
    // a prefill stopped inside a span (LanguageModel::state_complete() false): `tokens` is a prefix only for a
    // prompt whose first span from its end the model accepts (span_continues)
    bool partial = false;
    std::vector<int> saves;  // positions of the model's snapshots, ascending; each is a prefix of `tokens`
    // The end of the history of the conversation's last turn (-1: none): what follows it is the reply as generated
    // and what was prepared of the next turn, which any next prompt brings itself. Going back to a snapshot at or
    // after it is the conversation's own next step; going back before it leaves a turn behind.
    int floor = -1;
    uint64_t used = 0;  // conv_clock_ when a request last started in it
    bool busy = false;  // a running request is in it (not a background one): not to be taken or reset
    // the store entry whose cache rows the model holds for this conversation (ConvStore::Base): its next park can be
    // a delta on it. Gone with a reset, an import, or a return to a snapshot from before it.
    ConvStore::Base base;
  };
  std::vector<Conv> convs_;
  int cur_ = 0;
  uint64_t conv_clock_ = 0;
  Conv& cv() { return convs_[cur_]; }
  void conv_save(int pos, bool history = false);  // a snapshot of the current conversation at its end (Conv::floor)
  bool conv_restore(int pos);                     // back to its snapshot at pos
  void conv_reset();
  // The current conversation into the store, at the point its next prompt continues from: its last snapshot (the
  // reply after it is rendered anew by the next turn; the conversation is rewound to it), else its end.
  void park_current();
  ConvStore store_;
  void convs_init();  // the conversation records

  // run(): the requests by what they wait for
  std::vector<Task*> fills_, runs_;      // prefilling; decoding (one step is a token or more of each)
  std::vector<Task*> waiting_, noroom_;  // no free conversation; the running ones hold the context memory
  Task* bg_ = nullptr;                   // the background request, in its prefill
  Task* copy_owner_ = nullptr;           // the request the copy drafter's index follows
  bool in_run_ = false;
  std::vector<float> step_lg_;  // a decode step's logits, one block
  bool start(Task& t);          // false: it waits for a free conversation
  void finish(Task& t);         // the request has ended (it is in none of the lists)
  void retire_background();
  // A request's way to its first token. prefill_begin: what is reused (the conversation's cache, a snapshot, the
  // store), the room for the prompt, the cuts; false: rejected (st.error). fill_rows: the rows of the next forward.
  // fill_step: that forward, at most `slice` rows (0: no limit of the caller's).
  enum class FillStep { More, Done, Cancelled };
  bool prefill_begin(Task& t);
  void place_prompt(Task& t, int snap);  // prefill_begin: the start of a prompt the conversation does not extend into
  int fill_rows(const Task& t, int p, int slice) const;
  FillStep fill_step(Task& t, int slice);
  bool to_decode(Task& t);  // the prompt is in: its first token. false: the request ended there
  // One step of every decoding request: each proposes its rows (the token that goes in, then drafts), one model
  // call, each commits (accepted drafts, the next token, both streamed). A request that ended has left runs_.
  enum class Lanes { Plain, Fixed, Full };
  void decode_step();
  void fill_turn(double& owed, bool& step_first);  // run(): a slice of the prefill whose turn it is
  void plot_conversations() const;                 // Tracy: the running conversations and the store's bytes
  void propose(Task& t, Lanes lanes, int rows);
  void propose_fixed(Task& t, int room_k);
  void propose_full(Task& t, int room_k);
  // the model lane of a full-lane step: drafts asked for, the cap, the gate's stop and how the drafter takes it
  struct ModelLane {
    int want = 0, kcap = 0;
    bool stopper = false, block_early = false;
    DraftController::Stop stop;
  };
  int draft_model(Task& t, ModelLane& ml);
  bool copy_lane_wins(const Task::Spec& sp, int kcap_model, int want_m, int& want_c);
  bool commit(Task& t, Lanes lanes, bool recorded, bool ingest, bool count);
  int verify_sampled(Task& t, int k, int32_t& next);
  void learn_lanes(Task& t, int k, int acc);
  bool end_token(const Task& t, int32_t tok) const;  // the model's or the request's end token: never part of the reply
  bool emit(Task& t, int32_t tok);                   // the token into the request's stream; false: the request is done
  bool room(Task& t);                                // the positions of the next step
  void spec_begin(Task& t);

  EngineOptions opt_;
  std::string arch_;
  std::unique_ptr<Pack> pack_;
  std::unique_ptr<ThreadPool> pool_;
  std::unique_ptr<LanguageModel> model_;
  std::unique_ptr<BpeTokenizer> tok_;
  std::unique_ptr<EncodeCache> enc_;  // the prompts tokenized last (chat_request, next_turn_prefix: any thread)
  std::vector<int32_t> eos_;
  // What the draft lanes have learnt
  struct LaneStats {
    DraftController ctl[2], cctl[2];  // model-drafter lane, copy-drafter lane; [0] greedy requests, [1] sampled
    // what the gated model lane's timed steps achieve, tokens and seconds per step: under the gate the controller's
    // E(k) sees only the drafts the gate kept (biased towards 1), so the copy lane is weighed against this
    RateEma gate_rate[2];   // per regime, as the controllers
    int copy_declined = 0;  // adaptive: consecutive steps the copy lane offered drafts and the model lane was chosen
  };
  LaneStats lane_;
  // In-context copy drafter: a second draft lane over the request's own tokens
  CopyDrafter copy_;
  static constexpr int kCopyExplore = 12;
};

}  // namespace xeno
