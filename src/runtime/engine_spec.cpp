// Engine: draft lanes, verification and commit of speculative steps.
#include <algorithm>
#include <cmath>

#include "core/check.h"
#include "core/trace.h"
#include "kernels/cpu/gemv.h"
#include "runtime/block_verify.h"
#include "runtime/engine_impl.h"

namespace xeno {

// ---- decoding
//
// Speculative decoding: draft k tokens, verify k + 1 rows in one step, roll the rest back. A verify forward is a
// step (LanguageModel::forward), so a token's computation does not depend on the drafts beside it and the committed
// tokens are those of plain decoding. Two draft lanes: the model drafter and the in-context copy drafter
// (runtime/copy_draft.h: no draft call, no weight bytes; it offers inside code blocks and tool calls only, where a
// reply repeats its context: runtime/text_region.h). Adaptive (the default): each lane has its own
// DraftController (acceptance per position and step times of its steps), and the copy lane drafts the step when the
// n tokens it offers promise more committed tokens per second than the model lane's k,
// E_c(n) − λ t_c(n) >= E_m(k) − λ t_m(k), λ the generation's rate (no model drafter: than a plain step). Fixed length
// K: the copy lane drafts when its gate keeps all K. The refutation memory also cuts a model draft before a token
// the target rejected in the same context, and the confidence gate picks each lane's length per step from this
// step's drafts (DraftController::gate): the model lane's from the drafter's per-draft confidences (adaptive mode),
// the copy lane's from the copy tokens' classes (CopyDrafter::kClasses, calibrated by the copy lane's controller).
// Neither lane changes the committed tokens: the verifier does.
static_assert(CopyDrafter::kMaxDraft == kDecodeMaxT - 1, "copy drafts and the token before them are one step");
static_assert(CopyDrafter::kClasses == DraftController::kCalBins, "a copy token's class is its calibration bin");

void Engine::spec_begin(Task& t) {
  const GenRequest& req = t.req;
  t.spec = std::make_unique<Task::Spec>();
  Task::Spec& sp = *t.spec;
  // rows a verify step may have
  const int vmax = std::min({model_->verify_max(), model_->max_chunk(), model_->step_rows()});
  sp.kcap_model = model_->has_drafter() ? std::min(model_->draft_max(), vmax - 1) : 0;
  sp.kcap_copy = tune.copy_draft != 0 && model_->can_rollback() ? std::min(CopyDrafter::kMaxDraft, vmax - 1) : 0;
  sp.copy_mode = tune.copy_draft;
  sp.kcap = std::max(sp.kcap_model, sp.kcap_copy);
  sp.adaptive = req.speculative < 0;
  sp.spec_k =
      std::min(req.speculative < 0 ? (sp.kcap_model > 0 ? model_->draft_default() : 3) : req.speculative, sp.kcap);
  // a sampled request: the length rules must not look at the draft they are about to verify (spec.h: the causal gate,
  // no refutation cut), and acceptance means something else than for a greedy one — its own controllers.
  sp.sampled = sp.causal = req.sampling.temperature > 0.f;
  sp.on = sp.kcap > 0 && (sp.adaptive || sp.spec_k > 0);
  if (!sp.on) return;
  DraftController &ctl = lane_.ctl[sp.sampled], &cctl = lane_.cctl[sp.sampled];
  if (sp.adaptive && sp.kcap_model > 0 && (!ctl.ready() || ctl.kmax() != sp.kcap_model))
    ctl.init(sp.kcap_model, std::max(1, sp.spec_k));
  if (sp.kcap_copy > 0 &&
      (!cctl.ready() || cctl.kmax() != sp.kcap_copy)) {  // every mode: the copy lane's gate is its rule
    cctl.init(sp.kcap_copy, 1);
    cctl.calibration_prior(CopyDrafter::kClassPrior, CopyDrafter::kClasses);
  }
  t.st.spec_k_count.assign(sp.kcap + 1, 0);
  t.st.spec_acc_count.assign(sp.kcap + 1, 0);
  // ask the drafter for its confidences (a drafter without them is not asked: its lengths come from the controller)
  sp.gate = sp.adaptive && sp.kcap_model > 0 && tune.draft_gate && model_->draft_confidence();
}

// The request's rows of the step into t.batch: the token that goes in, then its drafts (at most rows - 1).
void Engine::propose(Task& t, Lanes lanes, int rows) {
  // (the token after them needs a position; the model may end a step early: step_limit)
  const int room_k = std::max(0, std::min({rows - 1, model_->max_seq() - t.pos - 2, model_->step_limit() - 1}));
  t.batch.assign(1, t.next);
  if (lanes == Lanes::Plain) return;
  ZoneScopedN("draft");
  if (lanes == Lanes::Fixed)
    propose_fixed(t, room_k);
  else
    propose_full(t, room_k);
  TracyPlot("draft length", (int64_t)t.batch.size() - 1);
}

// A member of a group step: the model drafter's first drafts, as they come
void Engine::propose_fixed(Task& t, int room_k) {
  const int want = std::min<int>({kGroupDrafts, model_->has_drafter() ? model_->draft_max() : 0, room_k});
  if (want <= 0 || t.req.sampling.temperature > 0.f || !t.spec->on || !model_->can_rollback()) return;
  std::vector<int32_t> d;
  std::vector<float> dq, ddist;
  const double td = now_sec();
  model_->draft(t.next, t.pos - 1, want, 0.f, 0, d, dq, ddist, nullptr, nullptr);
  t.st.draft_s += now_sec() - td;
  t.st.draft_calls++;
  t.batch.insert(t.batch.end(), d.begin(), d.begin() + std::min<int>((int)d.size(), want));
}

// A request alone: both lanes. The model lane's k for this step and the copy lane's offer, then the lane, its drafts.
void Engine::propose_full(Task& t, int room_k) {
  GenStats& st = t.st;
  Task::Spec& sp = *t.spec;
  DraftController& ctl = lane_.ctl[sp.sampled];
  DraftController& cctl = lane_.cctl[sp.sampled];
  const bool adaptive = sp.adaptive, gate = sp.gate, causal = sp.causal;
  const int kroom = std::max(0, model_->step_limit() - 1);  // drafts the model lets this step verify
  const int kcap_model = std::min(sp.kcap_model, kroom), kcap_copy = std::min(sp.kcap_copy, kroom);
  const int spec_k = std::min(sp.spec_k, kroom);
  if (kcap_copy > 0 && copy_owner_ != &t) {  // the copy drafter's index follows this request from here
    copy_.set_context(t.history.data(), t.history.size());
    copy_owner_ = &t;
  }
  sp.ts = now_sec();
  // (adaptive: the controller's k; a per-draft drafter whose length the gate decides: the cap when its chain runs
  // the gate itself (stop), else one more than the gate has been keeping)
  ModelLane ml;
  ml.stopper = gate && !model_->draft_block() && model_->draft_stop();
  ml.block_early = gate && model_->draft_block();
  ml.kcap = kcap_model;
  if (kcap_model > 0) {
    if (!adaptive)
      ml.want = std::min(spec_k, kcap_model);
    else if (ml.stopper)
      ml.want = (ml.stop = ctl.stop(kcap_model, causal)).n;
    else
      ml.want = gate && !model_->draft_block() ? ctl.choose_gated() : ctl.choose();
    // a block drafter under the gate: the stop of this step (already counted by choose()), for its early exit
    if (ml.block_early) ml.stop = ctl.peek_stop(kcap_model, causal);
  }
  // the copy lane's offer (its classed continuation) and its gate's length (fixed length K: the lane drafts when
  // the gate keeps all K). It offers where the reply repeats its context: inside a code block or a tool call
  // (Task::region); its index and the refutation memory follow the whole text either way. (Mode 2: everywhere.)
  const bool in_region = t.region.copies();
  st.region_steps += in_region;
  int offer_c = 0, want_c = 0;
  if (kcap_copy > 0 && (in_region || sp.copy_mode == 2)) {
    offer_c = copy_.draft(adaptive ? kcap_copy : spec_k, sp.ctoks, sp.cconf).n;
    want_c = offer_c > 0 ? cctl.gate_step(sp.cconf.data(), offer_c) : 0;
  }
  bool use_copy = false;
  if (!adaptive)
    use_copy = want_c > 0 && want_c >= spec_k;
  else if (offer_c > 0)
    use_copy = copy_lane_wins(sp, kcap_model, ml.want, want_c);
  std::vector<int32_t>& dtoks = sp.dtoks;
  dtoks.clear();
  sp.dq.clear();
  sp.dist_valid = false;  // ddist holds this step's draft distributions (it keeps the last model draft's storage)
  int k = 0;
  sp.cut = false;    // a model draft shortened after it was made: its time is not a k-draft step's
  sp.gated = false;  // the confidence gate chose this step's k (dconf holds the drafts' confidences)
  sp.full = false;   // a fixed-length model step over the drafter's whole offer (nothing gated)
  sp.kgate = 0;      // the gate's choice (k itself may be cut further by the refutation memory)
  if (use_copy) {
    dtoks.assign(sp.ctoks.begin(), sp.ctoks.begin() + want_c);
    sp.dq.assign(want_c, 1.f);  // a point mass: sampling accepts d with probability p(d), the residual is p without d
    k = want_c;
  } else if (ml.want > 0) {
    k = draft_model(t, ml);
    // the refutation memory looks at the draft tokens themselves: greedy only (a sampled request may inherit the
    // memory of a greedy one over the same context, and a cut by the draft's own value is an anticipating length)
    if (kcap_copy > 0 && !causal) {
      const int u = copy_.unrefuted(dtoks.data(), k);
      st.refuted_cut += k - u;
      sp.cut |= u < k;
      k = u;
    }
  }
  if (k > room_k) {  // the context's end
    k = room_k;
    sp.cut = true;
  }
  sp.use_copy = use_copy;
  sp.want_c = want_c;
  sp.offer_c = offer_c;
  t.batch.insert(t.batch.end(), dtoks.begin(), dtoks.begin() + k);
}

// The lane by the gates' own rule: the step's value E − λ t, λ the generation's rate (both controllers see every
// step). The model lane's alternative: its chosen k — under the gate what its steps achieve (tokens and time per
// step: its controller's E(k) sees only the drafts the gate kept) — or, without a model drafter, a plain step, which
// the copy lane's controller times as k = 0. A controller without a timed step reports t() in prior units, not
// seconds, so when only one lane is timed its t() stands in for both (the model lane's t(n) is an upper bound of a
// copy step's cost — the same verify plus a draft call — the copy lane's t(k) a lower bound of a model step's) and
// λ comes from the timed one. Before any step (λ = 0) the ratios decide. Every kCopyExplore offers not taken
// (declined, or gated down to nothing) the copy lane takes one anyway, at least its first token (want_c): its
// calibration and step times stay current.
bool Engine::copy_lane_wins(const Task::Spec& sp, int kcap_model, int want_m, int& want_c) {
  const DraftController& ctl = lane_.ctl[sp.sampled];
  const DraftController& cctl = lane_.cctl[sp.sampled];
  const RateEma& gate_rate = lane_.gate_rate[sp.sampled];
  const bool mt = kcap_model > 0 && ctl.any_timed(), ct = cctl.any_timed();
  double tc = cctl.t(want_c), tm, em, lam;
  const double ec = cctl.expected(sp.cconf.data(), want_c);
  if (kcap_model > 0) {
    tm = ctl.t(want_m);
    em = ctl.expected(want_m);
    if (mt && !ct)
      tc = ctl.t(std::min(want_c, ctl.kmax()));
    else if (ct && !mt)
      tm = cctl.t(want_m);
    lam = (ct ? cctl : ctl).rate();
    if (sp.gate && ct && gate_rate.time > 0) {
      em = gate_rate.tok;
      tm = gate_rate.time;
    }
  } else {
    tm = cctl.t(0);
    em = 1.0;
    lam = cctl.rate();
  }
  bool use_copy = want_c > 0 && (lam > 0 ? ec - lam * tc >= em - lam * tm : ec / tc >= em / tm);
  if (!use_copy && ++lane_.copy_declined >= kCopyExplore) {
    use_copy = true;
    want_c = std::max(want_c, 1);
  }
  if (use_copy) lane_.copy_declined = 0;
  return use_copy;
}

// The model drafter's call of a full-lane step and the confidence gate over its drafts: the drafts in sp.dtoks,
// returns how many to verify
int Engine::draft_model(Task& t, ModelLane& ml) {
  GenStats& st = t.st;
  Task::Spec& sp = *t.spec;
  DraftController& ctl = lane_.ctl[sp.sampled];
  std::vector<int32_t>& dtoks = sp.dtoks;
  sp.dconf.clear();
  const double td = now_sec();
  model_->draft(t.next, t.pos - 1, ml.want, t.req.sampling.temperature, t.sampler->rng()(), dtoks, sp.dq, sp.ddist,
                sp.gate ? &sp.dconf : nullptr, ml.stopper || ml.block_early ? &ml.stop : nullptr);
  st.draft_s += now_sec() - td;
  st.draft_calls++;
  sp.dtot.swap(model_->draft_tot);
  const int n = std::min<int>(ml.kcap, (int)dtoks.size());  // a block drafter may return more than asked for
  sp.dn = n;
  sp.dist_valid = true;
  if (ml.block_early && n == 0) st.gate_early++;  // ended after the blocks: a plain step (k = 0) follows
  sp.gated = sp.gate && (int)sp.dconf.size() >= n && n > 0;
  int k;
  if (sp.gated) {  // this step's drafts decide the length (over the whole block: the controller's k was a prior)
    k = sp.kgate = ctl.gate(sp.dconf.data(), n, sp.causal);
    ctl.observe_prior(sp.dconf.data(), n);  // after the gate: the position priors serve later steps only
    st.gate_steps++;
    st.gate_cut += n - k;
    if (ml.stopper) st.gate_saved += ml.want - n;
    // a per-draft drafter's step that dropped more than the one draft past the gate (the stop's doubtful draft,
    // choose_gated()'s margin) paid for drafts a k-step does not: not a k-step's time (a block drafter's call
    // costs the same for any k)
    sp.cut = !model_->draft_block() && n - k > 1;
  } else {
    k = std::min(ml.want, n);
  }
  sp.full = !sp.adaptive && k == n && n > 0;
  return k;
}

// Block verification of a sampled request's k drafts (runtime/block_verify.h): every draft row's kept set (the
// target's distribution behind the drafts before it: they join the history for its penalties), its ratio p / q at
// the draft; the drafter's row as weights (q = qd / dtot[i]) or, without a row, a point mass q at d. Returns the drafts
// accepted; next: the token drawn from the residual after a rejection (-1: all accepted).
int Engine::verify_sampled(Task& t, int k, int32_t& next) {
  Task::Spec* sp = t.spec.get();
  Sampler& sampler = *t.sampler;
  const int V = model_->vocab();
  std::vector<int32_t>& hist = t.history;
  const size_t h0 = hist.size();
  int acc;
  if (sp->kept.size() < (size_t)k) sp->kept.resize(k);
  sp->bv_r.resize(k);
  sp->bv_eta.resize(k);
  auto qrow = [&](int i) {
    return sp->dist_valid && sp->ddist.size() >= (size_t)(i + 1) * V ? sp->ddist.data() + (size_t)i * V : nullptr;
  };
  auto qtot = [&](int i) { return qrow(i) && !sp->dtot.empty() ? sp->dtot[i] : 1.0; };
  for (int i = 0; i < k; ++i) {
    float* lg = t.lg + (size_t)i * V;
    const int32_t d = t.batch[1 + i];
    sampler.kept(lg, V, hist, sp->kept[i], model_->logits_argmax(lg));  // (the probabilities are not written)
    sp->bv_r[i] = (double)sp->kept[i].p(d) / std::max(sp->dq[i], 1e-20f);
    sp->bv_eta[i] = sp->u01(sampler.rng());
    hist.push_back(d);
  }
  double s_last = 0;  // the last residual's mass (its values stay in the sampler for draw_filled)
  auto mass = [&](int i, double w) {
    return s_last = sampler.residual_fill(sp->kept[i], qrow(i), qtot(i), t.batch[1 + i], std::max(sp->dq[i], 1e-20f),
                                          (float)w);
  };
  double w = 1;
  bool filled = false;
  acc = block_verify(k, sp->bv_r.data(), sp->bv_eta.data(), mass, w, filled);
  hist.resize(h0 + acc);
  if (acc < k) {
    const double s = filled ? s_last : mass(acc, w);
    const double u = sp->u01(sampler.rng());
    // (a residual of no mass: w · p <= q everywhere, which τ = acc leaves only at w = 1 and p == q: draw from p)
    next = s > 0 ? sampler.draw_filled(sp->kept[acc], u * s) : sampler.draw(sp->kept[acc], u);
  }
  return acc;
}

// A full-lane step's statistics and what its lanes learn from it
void Engine::learn_lanes(Task& t, int k, int acc) {
  GenStats& st = t.st;
  const Task::Spec& sp = *t.spec;
  DraftController& ctl = lane_.ctl[sp.sampled];
  DraftController& cctl = lane_.cctl[sp.sampled];
  st.spec_k_count[k]++;
  if (sp.full && !sp.cut && !sp.use_copy) {  // the acceptance histogram of unselected full-length steps
    st.spec_acc_count[acc]++;
    st.spec_full_k = k;
  }
  if (sp.use_copy) {
    st.copy_steps++;
    st.copy_drafted += k;
    st.copy_accepted += acc;
    st.copy_cut += sp.offer_c - k;
  }
  // The first step of a run of lane steps is not timed (cold caches after the prefill, or after steps with other
  // requests); a step is credited to the lane that drafted it (a plain step without a model drafter: the copy
  // lane's k = 0); a cut model draft's time (a longer draft call before a k-token verify) is not a k-step's and
  // goes untimed. The other lane sees the step's tokens and time too (its gate's λ is the generation's rate,
  // not its own steps').
  const double secs = !t.lane_step      ? -1.0
                      : tune.step_clock ? 1.0 + opt_.spec_clock_row * k +
                                              (!sp.use_copy && sp.kcap_model > 0 ? opt_.spec_clock_draft : 0.0)
                                        : now_sec() - sp.ts;
  if (sp.use_copy) {  // every mode: the copy lane's gate learns from its steps
    cctl.update(k, acc, sp.cut ? -1.0 : secs);
    cctl.observe(sp.cconf.data(), k, acc, sp.want_c);  // calibration: what the verifier made of each class
  }
  if (sp.adaptive) {
    if (sp.use_copy) {
      if (sp.kcap_model > 0) ctl.observe_step(acc + 1, k, secs);
    } else if (sp.kcap_model > 0) {
      ctl.update(k, acc, sp.cut ? -1.0 : secs);
      if (sp.kcap_copy > 0) cctl.observe_step(acc + 1, k, secs);
    } else {
      cctl.update(0, 0, secs);
    }
    if (sp.gated) {
      ctl.observe(sp.dconf.data(), k, acc, sp.kgate);  // calibration: what the verifier made of each confidence
      if (secs > 0) lane_.gate_rate[sp.sampled].add(acc + 1, secs);
    }
  }
}

// The step's logits (t.lg, a row per batch row) into the request: the drafts the target confirms are committed, the
// first other row's choice is the next token; all of them streamed. false: the request is done.
bool Engine::commit(Task& t, Lanes lanes, bool recorded, bool ingest, bool count) {
  ZoneScopedN("accept");
  const GenRequest& req = t.req;
  GenStats& st = t.st;
  Sampler& sampler = *t.sampler;
  const int V = model_->vocab();
  const int k = (int)t.batch.size() - 1;
  const bool greedy = req.sampling.temperature <= 0.f;
  Task::Spec* sp = lanes == Lanes::Full ? t.spec.get() : nullptr;
  // the accepted drafts join the history as they are accepted (penalties see what plain decoding would have seen)
  // and leave it again: emit() puts every committed token there
  std::vector<int32_t>& hist = t.history;
  const size_t h0 = hist.size();
  int acc = 0;
  int32_t next = -1;
  // the first largest logit of the row, which the model's head pass may have found already: greedy without penalties
  // it is the choice, a sampled row's probabilities are relative to it
  const bool plain = greedy && sampler.plain_greedy();
  auto pick = [&](float* lg) {
    const int32_t a = plain ? model_->logits_argmax(lg) : -1;
    return a >= 0 ? a : sampler.sample(lg, V, hist);
  };
  if (greedy) {
    for (int i = 0; i < k; ++i) {
      const int32_t m = pick(t.lg + (size_t)i * V);
      if (m != t.batch[1 + i]) {
        next = m;
        break;
      }
      ++acc;
      hist.push_back(m);
    }
  } else if (k > 0) {
    XENO_CHECK(sp, "a sampled request's drafts come from its lanes");
    acc = verify_sampled(t, k, next);
  }
  if (next < 0) {
    float* lg = t.lg + (size_t)k * V;
    next = greedy ? pick(lg) : sampler.sample(lg, V, hist, model_->logits_argmax(lg));
  }
  hist.resize(h0);
  if (sp && greedy && count) {
    if (sp->left_tok >= 0) st.left_second += (k > 0 && acc > 0 ? t.batch[1] : next) == sp->left_tok;
    sp->left_tok = -1;
    if (!sp->use_copy && k > 0 && acc == k && sp->dn - k >= 2 && (int)sp->dtoks.size() >= k + 2) {
      st.left_steps++;
      if (next == sp->dtoks[k]) st.left_first++, sp->left_tok = sp->dtoks[k + 1];
    }
  }
  // The accepted drafts the conversation keeps: those emit() takes before the reply ends (at an end token, a stop
  // string, the token that fills max_tokens, or a cancel). Plain decoding feeds neither the reply's last token nor what
  // the drafts put behind it, and the next turn extends the conversation only if it holds nothing else than the reply.
  bool go = true;
  int keep = 0;
  while (keep < acc && (go = emit(t, t.batch[1 + keep]))) ++keep;
  if (recorded) {
    ZoneScopedN("rollback");
    model_->rollback(keep + 1);
  }
  if (ingest && model_->has_drafter()) {
    ZoneScopedN("drafter ingest");
    const double ti = now_sec();
    model_->drafter_ingest(t.pos, keep + 1);
    st.ingest_s += now_sec() - ti;
  }
  Conv& c = cv();
  c.tokens.insert(c.tokens.end(), t.batch.begin(), t.batch.begin() + keep + 1);
  t.pos += keep + 1;
  if (count) {
    st.spec_steps++;
    st.spec_drafted += k;
    st.spec_accepted += acc;
  }
  TracyPlot("tokens per step", (int64_t)acc + 1);
  if (k > 0) {
    TracyPlot("acceptance", (double)acc / k);
  }
  if (sp) learn_lanes(t, k, acc);
  t.lane_step = sp != nullptr;
  // the rejected draft, at the context it was proposed in (the copy drafter's index ends with the accepted drafts;
  // `next` joins it below). Greedy only: a sampled rejection is a coin, not a verdict on the token.
  if (sp && go && acc < k && sp->kcap_copy > 0 && greedy) copy_.refute(t.batch[1 + acc]);
  if (go) go = emit(t, next);
  if (go && !room(t)) st.context_full = true, go = false;
  t.next = next;
  return go;
}

}  // namespace xeno
