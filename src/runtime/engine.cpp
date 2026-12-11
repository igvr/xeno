// Engine: construction, a request's life (start, first token, emit, finish), the decode step and the loop.
#include "runtime/engine.h"

#include <fmt/format.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <optional>

#include "core/check.h"
#include "core/trace.h"
#include "kernels/cpu/gemm_amx.h"
#include "model/dsv4.h"
#include "platform/numa.h"
#include "platform/power.h"
#include "runtime/engine_impl.h"

namespace xeno {

// Bytes of tokenized prompts kept (text and ids): a chat's next turn tokenizes only its new part
constexpr size_t kTokCacheBytes = size_t(48) << 20;

namespace {

// The settings of this process that change a state's bits beside the options (the stored states' fingerprint): the
// machine shape, the large-M GEMM threshold, the test hooks
std::string bit_settings(const EngineOptions& opt) {
  const TopologyOptions& t = topology_options();
  return fmt::format("threads {} nodes {} hk {} amx_min_m {} gpu_experts {} hooks {}", t.threads, t.nodes,
                     t.housekeeping_cpus, act_large_min_m(), opt.gpu_experts, opt.hooks.describe());
}

// What this process runs under that is not the default
void log_environment(const EngineOptions& opt) {
  std::string debug;
  if (opt.checksum) debug += " --checksum";
  if (!opt.cuda_graphs) debug += " --no-cuda-graphs";
  if (!debug.empty()) spdlog::info("debug options:{}", debug);
  if (const std::string h = opt.hooks.describe(); !h.empty()) spdlog::warn("test hooks not at their defaults: {}", h);
#ifdef NDEBUG
  if (!address_space_fixed())
    spdlog::warn(
        "the address space is randomised (the start gained privileges, or the kernel refused the flag): this "
        "process's speed is not comparable with another's");
#endif
}

// Everything that decides the bits of a stored state: a disk-tier file is only imported by an engine that would
// have computed the same bits (ParkDisk)
uint64_t store_fingerprint(const EngineOptions& opt, const std::string& arch, const Pack& pack) {
  uint64_t fp = park_mix(0, arch.data(), arch.size());
  const std::string config = pack.config().dump();
  fp = park_mix(fp, config.data(), config.size());
  for (const std::string* path :
       {&opt.pack_dir, &opt.ceepuq_dir, &opt.ceepuq_tables, &opt.ceepuq_plan, &opt.engram_meta})
    fp = park_fingerprint_path(fp, *path);
  const std::string layers = opt.ceepuq_layers + fmt::format("|{}|{}|{}", opt.layer_lo, opt.layer_hi, opt.prefill_keep);
  fp = park_mix(fp, layers.data(), layers.size());
  return park_fingerprint_process(fp, bit_settings(opt));
}

}  // namespace

Engine::Engine(const EngineOptions& o) : opt_(o) {
  ZoneScopedN("engine load");
  place_process_start();  // flat mode: the main thread and what the loader already mapped go to DDR, not to an HBM node
  PowerProfile::global().set_uncore_busy((long)o.uncore_busy_mhz * 1000);
  if (o.uncore_busy_mhz > 0 && PowerProfile::global().active())
    spdlog::info("power profile: uncores at {} MHz while busy", o.uncore_busy_mhz);
  PowerHold power_hold;  // the load is work: busy profile until the model is up
  EngineOptions& opt = opt_;
  log_environment(opt);
  if (opt.max_chunk <= 0) opt.max_chunk = default_prefill_chunk();
  // CEEPUQ routed experts (--ceepuq): the pack's copies of the replaced experts are not loaded
  Dsv4Options ceepuq;
  ceepuq.layer_lo = opt.layer_lo;
  ceepuq.layer_hi = opt.layer_hi;
  ceepuq.ceepuq_dir = opt.ceepuq_dir;
  ceepuq.ceepuq_layers = opt.ceepuq_layers;
  ceepuq.drafter = opt.drafter;
  pack_ = std::make_unique<Pack>(opt.pack_dir, opt.load, dsv4_ceepuq_pack_skip(ceepuq));
  pool_ = std::make_unique<ThreadPool>(topology());
  arch_ = pack_->config().get_str("arch", "");
  tok_ = std::make_unique<BpeTokenizer>(opt.pack_dir + "/tokenizer.json");
  enc_ = std::make_unique<EncodeCache>(*tok_, kTokCacheBytes);
  // (Dsv4Config::from_hf refuses anything but a DeepSeek-V4.1-Flash config)
  XENO_CHECK(arch_ == "dsv4", "unsupported model (arch '{}'): xeno serves DeepSeek-V4.1-Flash only", arch_);
  model_ = make_dsv4_model(*pack_, *pool_, opt);
  eos_.push_back((int32_t)pack_->config()["hf_config"].get_int("eos_token_id", 1));
  convs_init();
  // conversation store capacity (after the model: what DDR is left)
  double gb = opt.park_gb;
  if (gb < 0) {
    const double avail = topology().ddr_nodes.empty() ? 0.0 : (double)ddr_free_bytes(-1);
    gb = std::max(0.0, (avail - 4e9) * 0.75) / 1e9;
  }
  configure_park(gb, opt.park_dir, opt.park_disk_gb, store_fingerprint(opt, arch_, *pack_));
  place_program_files();  // the model is up: the code its steps run, where the weight streams are not
}

Engine::Engine(std::unique_ptr<LanguageModel> model, std::unique_ptr<BpeTokenizer> tok, std::vector<int32_t> eos) {
  model_ = std::move(model);
  tok_ = std::move(tok);
  enc_ = std::make_unique<EncodeCache>(*tok_, kTokCacheBytes);
  eos_ = std::move(eos);
  arch_ = "test";
  convs_init();
}

Engine::Task::Task() : region(tool_calls_open(), tool_calls_close()) {}
Engine::Task::~Task() = default;
Engine::~Engine() = default;

void Engine::convs_init() { convs_.resize((size_t)std::max(1, model_->conversations())); }

// ---- a request's life in the loop

void Engine::plot_conversations() const {
#ifdef TRACY_ENABLE
  int busy = 0;
  for (const Conv& c : convs_) busy += c.busy;
  TracyPlot("active conversations", (int64_t)busy);
  TracyPlot("store bytes", (int64_t)store_.bytes());
#endif
}

bool Engine::start(Task& t) {
  ZoneScopedN("request start");
  const GenRequest& req = t.req;
  GenStats& st = t.st;
  st = GenStats{};
  t.phase = Task::Phase::New;
  t.conv = -1;
  auto ended = [&] {
    finish(t);
    return true;
  };
  if (req.cancel &&
      req.cancel->load(std::memory_order_relaxed)) {  // given up while it waited: nothing of it is looked at
    st.cancelled = true;
    return ended();
  }
  if (std::isnan(req.sampling.temperature)) {  // neither greedy nor sampled to every test of it below
    st.error = "temperature is not a number";
    return ended();
  }
  const int P = (int)req.prompt.size();
  st.prompt_tokens = P;
  TracyPlot("prompt tokens", (int64_t)P);
  if (P == 0 || P + 1 >= model_->max_seq()) {
    st.error = P == 0 ? "empty prompt"
                      : "prompt of " + std::to_string(P) + " tokens does not fit the KV capacity of " +
                            std::to_string(model_->max_seq()) +
                            " tokens (start with a larger --context, or 0 = the most there is room for)";
    return ended();
  }
  XENO_CHECK(req.conv < (int)convs_.size(), "GenRequest::conv {} of {} conversations", req.conv, convs_.size());
  XENO_CHECK(!req.background || req.prefill_only,
             "a background request feeds a prompt and stops (GenRequest::prefill_only)");
  if (req.background) {
    // only while nothing else runs, and only for the conversation as its request left it; nothing to do when that
    // one already holds the prompt
    const bool stale = req.conv >= 0 && req.conv_gen && convs_[req.conv].used != req.conv_gen;
    bool covered = false;
    for (const Conv& c : convs_)
      covered |= c.tokens.size() >= (size_t)P && std::equal(req.prompt.begin(), req.prompt.end(), c.tokens.begin());
    if (stale || covered || bg_ || !fills_.empty() || !runs_.empty()) {
      st.cancelled = !covered;
      st.reused_tokens = covered ? P : 0;
      return ended();
    }
  }
  const int k = req.conv >= 0 ? (convs_[req.conv].busy ? -1 : req.conv) : pick_conv(req.prompt, true);
  if (k < 0) return false;
  if (bg_ && bg_->conv == k)
    retire_background();  // (what it fed stays: this prompt goes on from there if it extends it)
  use_conv(k);
  t.conv = k;
  convs_[k].busy = !req.background;
  if (!prefill_begin(t)) {
    convs_[k].busy = false;
    t.conv = -1;
    if (st.no_room &&
        !(fills_.empty() && runs_.empty())) {  // the running requests hold the memory: again when one has ended
      noroom_.push_back(&t);
      return true;
    }
    return ended();
  }
  t.phase = Task::Phase::Fill;
  if (req.background)
    bg_ = &t;
  else
    fills_.push_back(&t);
  plot_conversations();
  return true;
}

void Engine::finish(Task& t) {
  ZoneScopedN("request end");
  GenStats& st = t.st;
  if (t.phase == Task::Phase::Decode) {
    const std::string tail = t.sd->flush();
    if (!tail.empty() && !st.cancelled)
      t.on_text(tail, -1);  // a cancelled request's caller is gone: nothing more to say
    st.decode_s = now_sec() - t.t1;
    if (pool_) {  // the pool's work while it decoded (alone: its own steps)
      uint64_t ba1, bn1;
      pool_->barrier_counts(ba1, bn1);
      st.decode_dispatches = pool_->run_count() - t.runs0;
      st.decode_bar_all = ba1 - t.ba0;
      st.decode_bar_node = bn1 - t.bn0;
    }
    t.history.resize((size_t)st.prompt_tokens);
    t.req.prompt = std::move(t.history);
    TracyPlot("decode tok/s", st.decode_tps());
  }
  if (copy_owner_ == &t) copy_owner_ = nullptr;
  if (t.conv >= 0 && !t.req.background) {  // its conversation is free again, and so may be the memory others wait for
    convs_[t.conv].busy = false;
    waiting_.insert(waiting_.end(), noroom_.begin(), noroom_.end());
    noroom_.clear();
  }
  const bool ran = t.phase != Task::Phase::New;
  t.phase = Task::Phase::Done;
  t.conv = -1;
  t.sampler.reset();
  t.sd.reset();
  t.spec.reset();
  if (ran) model_->request_done();
  plot_conversations();
  if (t.on_done) t.on_done();  // (the caller may let go of the Task here)
}

void Engine::retire_background() {
  Task* t = bg_;
  bg_ = nullptr;
  t->st.cancelled = true;
  finish(*t);
}

bool Engine::end_token(const Task& t, int32_t tok) const {
  return std::find(eos_.begin(), eos_.end(), tok) != eos_.end() ||
         std::find(t.req.stop_tokens.begin(), t.req.stop_tokens.end(), tok) != t.req.stop_tokens.end();
}

bool Engine::emit(Task& t, int32_t tok) {
  const GenRequest& req = t.req;
  GenStats& st = t.st;
  if (req.cancel && req.cancel->load(std::memory_order_relaxed)) {
    st.cancelled = true;
    return false;
  }
  if (end_token(t, tok)) return false;
  t.history.push_back(tok);
  if (copy_owner_ == &t) copy_.append(tok);
  st.gen_tokens++;
  if (st.gen_tokens % 100 == 0) st.decode_marks.push_back((float)(now_sec() - t.t1));
  const std::string piece = t.sd->push(tok);
  t.text += piece;
  t.region.push(piece);
  bool cont = t.on_text(piece, tok);
  for (auto& s2 : req.stop_strings)
    if (!s2.empty() &&
        t.text.find(s2, t.text.size() > piece.size() + s2.size() ? t.text.size() - piece.size() - s2.size() : 0) !=
            std::string::npos)
      cont = false;
  return cont && st.gen_tokens < req.max_tokens;
}

// the next step's positions: the token that goes in, and room for the rows a step may add to it
bool Engine::room(Task& t) {
  const int cap = model_->max_seq();
  return t.pos + 1 < cap && make_room(std::min(cap, t.pos + 1 + model_->step_rows()));
}

bool Engine::to_decode(Task& t) {
  ZoneScopedN("first token");
  const GenRequest& req = t.req;
  t.pos = t.pf.pos;
  t.sampler = std::make_unique<Sampler>(req.sampling);
  t.sampler->set_pool(pool_.get());  // vocabulary passes split over the workers
  t.sd = std::make_unique<StreamDecoder>(*tok_);
  t.history = std::move(t.req.prompt);  // (back in finish(): the prompt is the history's start while it decodes)
  t.text.clear();
  t.region.reset();
  t.lane_step = false;
  t.t1 = now_sec();
  if (pool_) {
    t.runs0 = pool_->run_count();
    pool_->barrier_counts(t.ba0, t.bn0);
  }
  t.phase = Task::Phase::Decode;
  spec_begin(t);
  t.next = t.sampler->sample(t.pf.logits.data(), model_->vocab(), t.history, model_->logits_argmax(t.pf.logits.data()));
  std::vector<float>().swap(t.pf.logits);
  // the first token is out before what the next step needs is made
  const bool go = emit(t, t.next);
  const double te = now_sec();
  model_->prefill_done(t.pos);
  t.t1 += now_sec() - te;  // (the prefill's work: not the decode phase's time)
  if (go) {
    if (t.spec->on && t.spec->kcap_copy > 0 && !copy_owner_) {  // the copy drafter's index follows this request
      copy_.set_context(t.history.data(), t.history.size() - 1);
      copy_.append(t.next);
      copy_owner_ = &t;
    }
    if (room(t)) return true;
    t.st.context_full = true;
  }
  finish(t);
  return false;
}

void Engine::decode_step() {
  ZoneScopedN("decode step");
  const int n = (int)runs_.size(), V = model_->vocab();
  ZoneValue((uint64_t)n);
  // rows a request may have in the step: a step's rows alone, a share of them in a step of several (forward_multi
  // runs the conversations in two row batches)
  const int rows = std::min({model_->verify_max(), model_->max_chunk(), model_->step_rows()}) / ((n + 1) / 2);
  // alone: both draft lanes. Two: the model drafter's first drafts. More: plain — their steps are full of rows that
  // each give a token, a draft row only its acceptance rate.
  auto lanes_of = [&](const Task& t) {
    if (n == 1) return t.spec->on ? Lanes::Full : Lanes::Plain;
    return n == 2 ? Lanes::Fixed : Lanes::Plain;
  };
  std::vector<Lanes> lanes(n);
  size_t total = 0;
  for (int i = 0; i < n; ++i) {
    Task& t = *runs_[i];
    use_conv(t.conv);
    propose(t, lanes[i] = lanes_of(t), rows);
    total += t.batch.size();
  }
  if (step_lg_.size() < total * (size_t)V) step_lg_.resize(total * (size_t)V);
  // One model call for the requests (the model steps their conversations together), each request committed behind
  // it. A call with drafts is recorded for the rollback: alone the request's own, together every member's.
  std::vector<Task*> ended;
  bool drafted = false;
  for (int i = 0; i < n; ++i) drafted |= runs_[i]->batch.size() > 1;
  size_t row = 0;
  // every request of the step reads only its rows' first largest logit (commit's pick): the model may skip the rest
  bool greedy_only = true;
  for (int i = 0; i < n; ++i)
    greedy_only = greedy_only && runs_[i]->req.sampling.temperature <= 0.f && runs_[i]->sampler->plain_greedy();
  model_->set_greedy_only(greedy_only);
  if (n == 1) {
    Task& t = *runs_[0];
    const int T = (int)t.batch.size();
    t.lg = step_lg_.data();
    use_conv(t.conv);
    if (drafted) model_->set_recording(true);
    const double tv = now_sec();
    {
      ZoneScopedN("verify");
      ZoneValue((uint64_t)T);
      model_->forward(t.batch.data(), T, t.pos, t.lg, T);
    }
    if (lanes[0] == Lanes::Full) t.st.verify_s += now_sec() - tv;
    if (drafted) model_->set_recording(false);
  } else {
    std::vector<LanguageModel::ConvStep> q;
    for (int i = 0; i < n; ++i) {
      Task* t = runs_[i];
      const int T = (int)t->batch.size();
      t->lg = step_lg_.data() + row * (size_t)V;
      if (drafted) use_conv(t->conv), model_->set_recording(true);
      q.push_back({t->conv, t->batch.data(), T, t->pos, t->lg, T});
      row += (size_t)T;
    }
    {
      ZoneScopedN("verify group");
      ZoneValue((uint64_t)row);
      model_->forward_multi(q.data(), (int)q.size());
    }
    if (drafted)
      for (int i = 0; i < n; ++i) use_conv(runs_[i]->conv), model_->set_recording(false);
  }
  for (int i = 0; i < n; ++i) {
    Task& t = *runs_[i];
    use_conv(t.conv);
    if (!commit(t, lanes[i], drafted, t.spec->on, lanes[i] == Lanes::Full || drafted)) ended.push_back(&t);
  }
  for (Task* t : ended) {
    runs_.erase(std::find(runs_.begin(), runs_.end(), t));
    finish(*t);
  }
  FrameMarkNamed(trace::kFrameDecode);
}

// ---- the loop

void Engine::run(Source& src) {
  XENO_CHECK(!in_run_, "Engine::run from inside Engine::run");
  struct Running {  // (also on the way out by an exception: the requests in flight are the caller's to fail)
    Engine& e;
    ~Running() {
      for (Conv& c : e.convs_) c.busy = false;
      e.fills_.clear(), e.runs_.clear(), e.waiting_.clear(), e.noroom_.clear();
      e.bg_ = e.copy_owner_ = nullptr;
      e.in_run_ = false;
    }
  } running{*this};
  in_run_ = true;
  // The engine's time between the requests that prefill and the ones that decode: a slice of a prefill, then decode
  // steps until they have had their part of the time, 100 - share to the prefill's share (and one step at least).
  double owed = 0;  // seconds of decode steps before the next slice
  bool step_first = false;
  std::optional<PowerHold> power;  // requests stay in the busy profile through their GPU-only and I/O-only stretches
  for (;;) {
    for (size_t i = 0; i < waiting_.size();)
      if (start(*waiting_[i]))
        waiting_.erase(waiting_.begin() + (std::ptrdiff_t)i);
      else
        ++i;
    for (;;) {
      const bool idle = fills_.empty() && runs_.empty() && !bg_ && waiting_.empty() && noroom_.empty();
      if (idle) power.reset();
      ZoneNamedN(wait_zone, "wait: requests", idle);
      Task* t = src.next(idle);
      if (!t) {
        if (idle) return;
        break;
      }
      if (!power) power.emplace();
      if (!start(*t)) waiting_.push_back(t);
    }
    if (fills_.empty() && runs_.empty()) {
      if (bg_) {  // nothing else runs: a slice of the background prefill, then a look at the source again
        use_conv(bg_->conv);
        if (fill_step(*bg_, tune.idle_slice) != FillStep::More) {
          Task* t = bg_;
          bg_ = nullptr;
          finish(*t);
        }
      } else {  // (cannot happen: a waiting prompt fits some conversation, and they are all free)
        std::vector<Task*> stuck = waiting_;
        stuck.insert(stuck.end(), noroom_.begin(), noroom_.end());
        waiting_.clear(), noroom_.clear();
        for (Task* t : stuck) t->st.error = "no conversation", finish(*t);
      }
      continue;
    }
    if (!fills_.empty() && (runs_.empty() || (!step_first && owed <= 0))) {
      fill_turn(owed, step_first);
      continue;
    }
    const double t0 = now_sec();
    decode_step();
    owed = fills_.empty() ? 0 : owed - (now_sec() - t0);
    step_first = false;
  }
}

// A slice of the prefill with the least left to feed (a short prompt does not wait behind a long one); beside
// decoding requests it puts their share of the time on `owed`
void Engine::fill_turn(double& owed, bool& step_first) {
  const double share = std::clamp(tune.prefill_share, 1, 100);
  size_t f = 0;
  for (size_t i = 1; i < fills_.size(); ++i)
    if (fills_[i]->pf.P - fills_[i]->pf.pos < fills_[f]->pf.P - fills_[f]->pf.pos) f = i;
  Task& t = *fills_[f];
  use_conv(t.conv);
  const double t0 = now_sec();
  const FillStep fs = fill_step(t, runs_.empty() ? 0 : tune.prefill_slice);
  for (Task* r : runs_) r->lane_step = false;  // (their next step finds the caches cold: not a step's time)
  if (runs_.empty())
    owed = 0;
  else
    owed += (now_sec() - t0) * (100 - share) / share, step_first = share < 100;
  if (fs != FillStep::More) {
    fills_.erase(fills_.begin() + (std::ptrdiff_t)f);
    if (fs == FillStep::Cancelled || t.req.prefill_only)
      finish(t);
    else if (to_decode(t))
      runs_.push_back(&t);
  }
}

void Engine::run(const std::vector<Task*>& tasks, const std::function<Task*()>& admit) {
  struct List : Source {
    const std::vector<Task*>& tasks;
    const std::function<Task*()>& admit;
    size_t i = 0;
    List(const std::vector<Task*>& t, const std::function<Task*()>& a) : tasks(t), admit(a) {}
    Task* next(bool) override { return i < tasks.size() ? tasks[i++] : admit ? admit() : nullptr; }
  } list{tasks, admit};
  run(list);
}

GenStats Engine::generate(const GenRequest& req, const std::function<bool(const std::string&, int32_t)>& on_text) {
  Task t;
  t.req = req;
  if (t.req.conv < 0) t.req.conv = cur_;
  t.on_text = on_text;
  run({&t});
  return std::move(t.st);
}

Engine::Adaptation Engine::adaptation() const {
  Adaptation a;
  const LaneStats& ls = lane_;
  for (int i = 0; i < 2; ++i) a.ctl[i] = ls.ctl[i], a.cctl[i] = ls.cctl[i], a.gate_rate[i] = ls.gate_rate[i];
  a.copy_declined = ls.copy_declined;
  return a;
}
void Engine::set_adaptation(const Adaptation& a) {
  LaneStats& ls = lane_;
  for (int i = 0; i < 2; ++i) ls.ctl[i] = a.ctl[i], ls.cctl[i] = a.cctl[i], ls.gate_rate[i] = a.gate_rate[i];
  ls.copy_declined = a.copy_declined;
}

}  // namespace xeno
