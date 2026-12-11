// Engine: a request's prompt into the model. What is reused (the conversation, a snapshot, the conversation store),
// where the prompt must be cut (snapshots, shared prefixes), and the forwards that feed the rest.
#include <algorithm>
#include <string>

#include "core/trace.h"
#include "runtime/engine_impl.h"

namespace xeno {

int Engine::Prefill::next_cut(int p) const {
  int e = P;
  for (int c : cuts)
    if (c > p && c < e) e = c;
  return e;
}

// The conversation does not simply go on into the prompt. Back to a snapshot from the end of the last turn's
// history on: the conversation's own next step, nothing of it is lost. Anything else leaves a conversation behind,
// which goes to the store first; then the longest of an earlier snapshot (in place: no copy) and a stored state, or
// the empty model.
void Engine::place_prompt(Task& t, int snap) {
  const std::vector<int32_t>& prompt = t.req.prompt;
  Conv& c = cv();
  bool placed = snap >= 0 && c.floor >= 0 && snap >= c.floor && conv_restore(snap);
  if (!placed) {
    park_current();
    // the room for the whole prompt now: making it parks other conversations, and the store must not change
    // under the resume (what this conversation holds is about to be replaced: its memory counts as room)
    const bool room = make_room((int)prompt.size() + 1);
    const size_t stored = room ? store_.longest(prompt) : 0;
    std::vector<int32_t> tokens;
    if (snap >= 0 && (size_t)snap >= stored && conv_restore(snap)) {
      placed = true;
    } else if (stored && store_.resume(*model_, prompt, &tokens, &c.base)) {
      c.tokens = std::move(tokens);
      c.saves.clear();
      c.partial = false;
      conv_save((int)c.tokens.size(), true);  // the conversation's next turn diverges here again
      t.st.resumed_tokens = (int)c.tokens.size();
      placed = true;
    }
  }
  if (!placed) conv_reset();
}

// What of the prompt is already there — the conversation as it stands, one of its snapshots, a stored
// conversation — then the cuts of the rest. The conversation is the request's own (Engine::start).
bool Engine::prefill_begin(Task& t) {
  ZoneScopedN("prefill begin");
  const GenRequest& req = t.req;
  GenStats& st = t.st;
  Prefill& pf = t.pf;
  Conv& c = cv();
  pf = Prefill{};
  pf.t_begin = now_sec();
  const int P = pf.P = (int)req.prompt.size();
  if (req.fresh) conv_reset();
  size_t common = common_prefix(c.tokens, req.prompt);
  // the prompt goes on from the conversation's end, or from the last snapshot inside what they share
  const bool extends = common == c.tokens.size() && common < (size_t)P;
  int snap = -1;
  for (int s : c.saves)
    if ((size_t)s <= common && s < P) snap = s;
  if (model_->snapshot_slots() > 0 && !req.fresh) {
    if (req.snapshot_at > 0 && req.snapshot_at < P) pf.cuts[Prefill::kHistory] = req.snapshot_at;
    if (req.turn_at > 0 && req.turn_at < (req.snapshot_at > 0 ? req.snapshot_at : P))
      pf.cuts[Prefill::kTurn] = req.turn_at;
  }
  // shared prefixes: the request's, and where the prompt forks off another conversation — a stored one, one beside
  // this one, or this one unless the prompt is its own next step (looked up before this request's parking and
  // resuming change the store)
  const long share_min = tune.prefix_share_min;
  const bool own_step = extends || (snap >= 0 && c.floor >= 0 && snap >= c.floor);
  size_t fork = 0;
  if (store_.on() && share_min > 0 && !req.fresh) {
    if (req.share_at >= share_min && req.share_at < P) pf.cuts[Prefill::kShare] = req.share_at;
    fork = store_.fork_point(req.prompt);
    for (const Conv& o : convs_) {
      if (&o == &c && own_step) continue;
      const size_t f = &o == &c ? common : common_prefix(o.tokens, req.prompt);
      if (f < o.tokens.size() && f < (size_t)P) fork = std::max(fork, f);
    }
  }
  // (a fork that close to where the prefill starts gives a later prompt nothing the start does not: the
  // conversation's own next turn leaves a snapshot a few tokens before)
  auto fork_cut = [&](size_t from) {
    if (fork >= from + (size_t)share_min && (int)fork < P && (int)fork != pf.cuts[Prefill::kShare])
      pf.cuts[Prefill::kFork] = (int)fork;
  };
  auto n_out = [&](int end) { return end == P && !req.prefill_only ? 1 : 0; };
  // (an empty conversation looks in the store: the disk tier holds the previous run's)
  bool keep = extends && (req.fresh || !(c.tokens.empty() && store_.on()));
  if (keep && c.partial) {  // left inside a span: only a span the model can continue the unfinished one by
    fork_cut(common);
    const int e = pf.next_cut((int)common);
    keep = model_->span_continues((int)common, e, n_out(e));
  }
  if (!keep) {
    pf.cuts[Prefill::kFork] = -1;
    place_prompt(t, snap);
    common = c.tokens.size();
  }
  c.used = ++conv_clock_;
  st.conv = cur_;
  st.conv_gen = c.used;
  if (!make_room(P + 1)) {  // (what it reused stays in the conversation: a later request may find the room)
    size_t budget = 0, used = 0;
    model_->context_memory(&budget, &used);
    st.error = "prompt of " + std::to_string(P) + " tokens does not fit the context memory (" +
               human_bytes((double)budget) + " for all conversations, " + human_bytes((double)used) +
               " held by the ones running now)";
    st.no_room = true;
    return false;
  }
  st.reused_tokens = (int)common;
  if (!req.prefill_only) pf.logits.assign(model_->vocab(), 0.f);
  pf.pos = pf.span_end = (int)common;
  // A prompt that starts exactly on one of its snapshot points (a prepared turn) takes the snapshot now: a prepared
  // prefix leaves none itself, so the conversation keeps its last turn's until the next turn is there.
  for (int which : {Prefill::kTurn, Prefill::kHistory})
    if (pf.cuts[which] == pf.pos && !c.partial && std::find(c.saves.begin(), c.saves.end(), pf.pos) == c.saves.end())
      conv_save(pf.pos, which == Prefill::kHistory);
  fork_cut(common);
  // The rows of a forward, decided here and in fill_rows only (LanguageModel::forward: steps and chunks). A short
  // tail goes in as steps: the state it leaves does not depend on how the cuts split it. Anything longer goes in
  // as chunks, which cost less per row.
  pf.chunk = req.chunk > 0 ? std::min(req.chunk, model_->max_chunk()) : model_->max_chunk();
  if (P - pf.pos <= tune.tail_exact) pf.chunk = std::min(pf.chunk, model_->step_rows());
  return true;
}

// a caller's slice is a chunk, not a step, unless the request's own forwards are steps
static constexpr int kSliceMin = 64;

int Engine::fill_rows(const Task& t, int p, int slice) const {
  int n = std::min(t.pf.chunk, t.pf.next_cut(p) - p);
  if (slice > 0) n = std::min(n, std::max(slice, kSliceMin));
  return n;
}

Engine::FillStep Engine::fill_step(Task& t, int slice) {
  ZoneScopedN("prefill step");
  const GenRequest& req = t.req;
  GenStats& st = t.st;
  Prefill& pf = t.pf;
  Conv& c = cv();
  // the caller gave up: the rows fed so far stay as the conversation — of any prompt when the state is whole, else
  // (inside a span that left rows to its later forwards) of the prompts that can continue that span
  if (req.cancel && req.cancel->load(std::memory_order_relaxed)) {
    st.cancelled = true;
    return FillStep::Cancelled;
  }
  // A request that found nothing and has fed nothing yet looks in the store again: one that started beside it may
  // have left the prefix they share there since. Its start over, in its conversation, which is empty: what a request
  // that starts now in an empty conversation does.
  if (pf.pos == 0 && c.tokens.empty() && !req.fresh && !req.background && store_.on() &&
      store_.longest(req.prompt) > 0) {
    const double begun = pf.t_begin;
    if (!prefill_begin(t)) return FillStep::Cancelled;  // (st.error; the memory of the first start is still its own)
    pf.t_begin = begun;
  }
  const double t0 = now_sec();
  const int P = pf.P;
  if (pf.pos == pf.span_end) {
    pf.span_end = pf.next_cut(pf.pos);
    model_->prefill_span(pf.pos, pf.span_end, pf.span_end == P && !req.prefill_only ? 1 : 0);
  }
  const int n = fill_rows(t, pf.pos, slice);
  const bool last = pf.pos + n == P;
  // the forward after this one: its inputs (DSV4.1 Engram rows) are fetched while this one computes
  if (!last) model_->prefetch_next(req.prompt.data() + pf.pos + n, fill_rows(t, pf.pos + n, slice));
  // the first token of a plain greedy request: only the last row's first largest logit is read (to_decode)
  model_->set_greedy_only(last && !req.prefill_only && Sampler::plain_greedy(req.sampling));
  FrameMarkStart(trace::kFramePrefill);
  {
    ZoneScopedN("prefill forward");
    ZoneValue((uint64_t)n);
    model_->forward(req.prompt.data() + pf.pos, n, pf.pos, last && !req.prefill_only ? pf.logits.data() : nullptr, 1);
    if (model_->has_drafter()) model_->drafter_ingest(pf.pos, n);
  }
  FrameMarkEnd(trace::kFramePrefill);
  c.tokens.insert(c.tokens.end(), req.prompt.begin() + pf.pos, req.prompt.begin() + pf.pos + n);
  c.partial = !model_->state_complete();
  pf.pos += n;
  if (pf.pos == pf.cuts[Prefill::kTurn] || pf.pos == pf.cuts[Prefill::kHistory])
    conv_save(pf.pos, pf.pos == pf.cuts[Prefill::kHistory]);
  if (pf.pos == pf.cuts[Prefill::kShare] || pf.pos == pf.cuts[Prefill::kFork])
    c.base = store_.put(*model_, c.tokens, true, c.base);
  const double t1 = now_sec();
  st.prefill_s += t1 - t0;
  if (!last) return FillStep::More;
  st.ready_s = t1 - pf.t_begin;
  return FillStep::Done;
}

}  // namespace xeno
