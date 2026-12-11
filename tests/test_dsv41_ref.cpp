// DeepSeek-V4.1-Flash end to end: the engine's Dsv4Model against the dumps of tests/reference/dsv41_ref.py (the
// checkpoint's own inference/model.py + engram.py on pure-torch kernels: layer outputs [n][hc][dim], the carried HC
// pre-mix [n][hc], logits, index top-k and routed experts, DSpark draft blocks; format: dsv41_ref_dumps.h).
// The reference runs one prefill call and single-token decodes; every other call shape of the engine must reproduce
// them position by position:
//   A  prefill in chunks of --chunk (logits of the dumped tail positions), then the D decode steps;
//   B  reset, prefill in chunks of --chunk2 (default 37: odd, so chunks end mid compression group, mid candidate block
//      and off the 128-window), then the D decode tokens in ONE recorded call at P (the verify shape), rollback(K)
//      (--rollback-keep, default D / 2; -1: none) and tokens K .. D - 1 one at a time: the speculative path's verify /
//      reject / continue, compared with run A (B/A: engine against engine, fp32-noise bounds; counted with
//      --self-strict, which also makes GPU attention rows independent of the call shape);
//   R  only against real-checkpoint dumps when A / B left decode rows out after a routing flip: the same calls with
//      the reference's experts forced (Dsv4Model::route_input), every row held to the bounds;
//   C  DSpark (dumps with spec blocks, a pack with a drafter): the reference's main-hidden rows fed to the drafter
//      (set_main_hidden + drafter_ingest), one draft block per decode position. The engine's own tap (main_hidden
//      after every forward of run A) is compared with the same dump when the range holds every DSpark target layer.
// Judged (dsv41_ref_dumps.h Tol): every layer's stream and pre-mix rows, the logits (KL, top-1), every index source's
// top-k overlap per call kind, the routed experts' overlap (gated on the prefill against real-checkpoint dumps), the
// DSpark block logits. Every prefill chunk hands the next chunk's tokens to Dsv4Model::prefetch_next as the engine
// does (Engram row lookahead); the Engram row reader's counters are printed after each run.
//   build/tests/test_dsv41_ref <pack> <ref dir> [options] [test flags]        prints MATCH (or MISMATCH)
//   build/tests/test_dsv41_ref --dumps <ref dir A> <ref dir B> [--tol-scale S]
// --dumps: B judged against A with the engine's tolerances, no engine (calibration of the bounds; also prints the
// top-k and expert overlaps of every layer). Options of the engine run: kUsage below. Test flags: tests/test_flags.h.
// The synthetic checkpoint, its dumps and pack: tests/README.md.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <vector>

#include "core/check.h"
#include "dsv41_ref_dumps.h"
#include "dsv41_ref_engine.h"
#include "test_flags.h"

using namespace xeno;
using namespace xeno::dsv41_ref;

namespace {

constexpr const char* kUsage = R"(usage: test_dsv41_ref <pack> <ref dir> [options] [test flags]
  --chunk N          run A's prefill chunk (64)
  --chunk2 N         run B's prefill chunk (37)
  --layers LO-HI     a range inside the dumps': layer LO gets the dumped output / pre-mix of LO - 1 as its input
                     (Dsv4Model::x_hc_input / pre_mix_input); logits are compared only when HI is the dumps' last layer
  --direct           the pack read into node memory (default: mapped)
  --no-spec          no DSpark run
  --tol-scale S      multiply every bound by S
  --top1 F           the logits' top-1 bound (after --tol-scale; the flatter dim-1024 synthetic checkpoint: 0.6)
  --self-strict      count run B against run A (and make GPU attention rows independent of the call shape)
  --rollback-keep K  rows of run B's verify call kept (default D / 2; -1: no rollback)
  --ceepuq DIR --ceepuq-tables FILE
                     the routed experts of the range's layers with an L<l>.ceepuq file in DIR run the CEEPUQ path,
                     against dumps made with dsv41_ref.py --ceepuq-recipe (the CEEPUQ layers must match the dumps')
  --ref-routes       force the reference's routed experts in every run (diagnosis: the stream shows only numerics)
  --teacher          feed every layer > LO the reference's output of the layer before (diagnosis: each layer's own
                     distance; with --ref-routes the per-layer, per-position localiser)
  --dump DIR         the engine's rows and logits as raw f32 files in DIR (byte comparisons of two builds)
  --topk-dump FILE   every index-source selection as int32 {layer, n, K} + [n][K] records (byte comparisons)
test_dsv41_ref --dumps <ref A> <ref B> [--tol-scale S])";

Args parse_args(int argc, char** argv) {
  XENO_CHECK(argc >= 3, "{}", kUsage);
  Args a;
  a.pack_dir = argv[1];
  a.ref_dir = argv[2];
  for (int i = 3; i < argc; ++i) {
    const std::string s = argv[i];
    auto next = [&]() -> std::string {
      XENO_CHECK(i + 1 < argc, "missing value for {}", s);
      return argv[++i];
    };
    if (s == "--chunk")
      a.chunk = std::stoi(next());
    else if (s == "--chunk2")
      a.chunk2 = std::stoi(next());
    else if (s == "--layers")
      XENO_CHECK(sscanf(next().c_str(), "%d-%d", &a.lo, &a.hi) == 2, "--layers lo-hi");
    else if (s == "--direct")
      a.direct = true;
    else if (s == "--no-spec")
      a.spec = false;
    else if (s == "--tol-scale")
      a.tol_scale = std::stod(next());
    else if (s == "--top1")
      a.top1 = std::stod(next());
    else if (s == "--self-strict")
      a.self_strict = true;
    else if (s == "--ceepuq")
      a.ceepuq_dir = next();
    else if (s == "--ceepuq-tables")
      a.ceepuq_tables = next();
    else if (s == "--rollback-keep")
      a.rb_keep = std::stoi(next());
    else if (s == "--ref-routes")
      a.ref_routes = true;
    else if (s == "--teacher")
      a.teacher = true;
    else if (s == "--dump")
      a.dump_dir = next();
    else if (s == "--topk-dump")
      a.topk_dump = next();
    else
      fatal("unknown argument {}\n{}", s, kUsage);
  }
  XENO_CHECK(a.chunk > 0 && a.chunk2 > 0, "chunk sizes");
  XENO_CHECK(a.ceepuq_dir.empty() == a.ceepuq_tables.empty(), "--ceepuq and --ceepuq-tables go together");
  return a;
}

}  // namespace

namespace xeno::dsv41_ref {

// prefill in chunks of C: layer rows accumulated, logits of the dumped tail positions; `after`: the rows of the call
// after the prefill (the last chunk's lookahead hint)
bool EngineRun::prefill(int C, const char* run, int after) {
  for (int l = lo_; l <= hi_; ++l) acc_h_[l].assign((size_t)P_ * row_, NAN), acc_pm_[l].assign((size_t)P_ * hc_, NAN);
  eng_mh_.assign(ref_.mh_rows == P_ + D_ && ref_.n_target ? (size_t)(P_ + D_) * mh_row_ : 0, 0.f);
  eng_mh_have_.assign(P_ + D_, 0);
  for (int l = lo_; l <= hi_; ++l) acc_tk_[l].assign((size_t)P_ * K_, -1);
  acc_rt_.clear();
  logits_.assign((size_t)(P_ - ref_.pos0) * V_, NAN);
  const double t0 = now_sec();
  for (int p = 0; p < P_; p += C) {
    const int n = std::min(C, P_ - p), n_out = std::max(0, p + n - std::max(p, ref_.pos0));
    acc_off_ = p;
    call_pos_ = p;
    set_inputs(lo_ > 0 ? in_h_pre_.data() + (size_t)p * row_ : nullptr,
               lo_ > 0 ? in_pm_pre_.data() + (size_t)p * hc_ : nullptr);
    hint(p + n, p + n < P_ ? std::min(C, P_ - p - n) : after);  // the next chunk, after the last one the next call
    model_.forward(ref_.toks.data() + p, n, p,
                   n_out ? logits_.data() + (size_t)(p + n - n_out - ref_.pos0) * V_ : nullptr, n_out);
    keep_tap(p, n);
  }
  acc_off_ = -1;
  printf("run %s: prefill %d tokens in chunks of %d: %.2f s\n", run, P_, C, now_sec() - t0);
  bool ok = true;
  for (int l = lo_; l <= hi_; ++l) {
    ok &= cmp_rows(fmt::format("prefill layer {}", l), acc_h_[l].data(), ref_pre_h_[l].data(), P_, row_, tol_, false,
                   l - lo_);
    ok &= cmp_rows(fmt::format("prefill mix {}", l), acc_pm_[l].data(), ref_pre_pm_[l].data(), P_, hc_, tol_, true,
                   l - lo_);
    dump_rows(fmt::format("{}_prefill_layer{}", run, l), acc_h_[l]);
    if (!a_.dump_dir.empty() && acc_tk_.count(l) && tk_seen_.count(l)) {  // the index source's selection [P][K]
      const std::string p = fmt::format("{}/xeno_{}_prefill_topk{}.bin", a_.dump_dir, run, l);
      FILE* f = fopen(p.c_str(), "wb");
      XENO_CHECK(f, "--dump: cannot write {}", p);
      fwrite(acc_tk_[l].data(), 4, acc_tk_[l].size(), f);
      fclose(f);
    }
  }
  dump_rows(fmt::format("{}_prefill_logits", run), logits_);
  if (cmp_lg_) ok &= cmp_logits("prefill logits", logits_.data(), ref_prefill_logits_.data(), P_ - ref_.pos0, V_, tol_);
  ok &= cmp_decisions(fmt::format("run {} prefill", run), "prefill", P_, acc_tk_, acc_rt_);
  return ok;
}

Calls EngineRun::decode_calls(const char* run, bool verify) {
  Calls d;
  d.h.resize(hi_ + 1), d.pm.resize(hi_ + 1);
  d.lg.assign((size_t)D_ * V_, 0.f);
  if (verify) {
    set_inputs(lo_ > 0 ? in_h_ver_.data() : nullptr, lo_ > 0 ? in_pm_ver_.data() : nullptr);
    call_pos_ = P_;
    model_.set_recording(true);  // a speculative verification step: rollback after it
    model_.forward(ref_.toks.data() + P_, D_, P_, d.lg.data(), D_);
    model_.set_recording(false);
    printf("run %s: %d tokens at %d in one call (n_out %d)\n", run, D_, P_, D_);
    d.h = cur_h_, d.pm = cur_pm_, d.tk = cur_tk_, d.rt = cur_rt_, d.gate = cur_gate_;
    return d;
  }
  for (int i = 0; i < D_; ++i) {
    set_inputs(lo_ > 0 ? in_h_dec_[i].data() : nullptr, lo_ > 0 ? in_pm_dec_[i].data() : nullptr);
    const double t0 = now_sec();
    call_pos_ = P_ + i;
    model_.forward(ref_.toks.data() + P_ + i, 1, P_ + i, d.lg.data() + (size_t)i * V_, 1);
    keep_tap(P_ + i, 1);
    printf("run %s: decode %d at %d: %.1f ms\n", run, i, P_ + i, (now_sec() - t0) * 1e3);
    for (int l = lo_; l <= hi_; ++l) {
      d.h[l].insert(d.h[l].end(), cur_h_[l].begin(), cur_h_[l].end());
      d.pm[l].insert(d.pm[l].end(), cur_pm_[l].begin(), cur_pm_[l].end());
      if (cur_tk_.count(l)) d.tk[l].insert(d.tk[l].end(), cur_tk_[l].begin(), cur_tk_[l].end());
      if (cur_rt_.count(l)) d.rt[l].insert(d.rt[l].end(), cur_rt_[l].begin(), cur_rt_[l].end());
      if (cur_gate_.count(l)) d.gate[l].insert(d.gate[l].end(), cur_gate_[l].begin(), cur_gate_[l].end());
    }
  }
  return d;
}

// the decode calls vs the reference: stream / pre-mix rows (free routing against ckpt dumps: flipped rows left to run
// R, `cross` set), logits, decisions
bool EngineRun::judge_calls(const char* kind, const char* dec_what, Calls& d, bool& cross) {
  bool ok = true;
  const auto fl = flips_of(d.rt);
  for (int l = lo_; l <= hi_; ++l) {
    ok &= cmp_rows_kept(fmt::format("{} layer {}", kind, l), d.h[l], ref_.decode_layers(l), D_, row_, false, l, fl,
                        cross);
    ok &= cmp_rows_kept(fmt::format("{} mix {}", kind, l), d.pm[l], ref_.decode_mixes(l), D_, hc_, true, l, fl, cross);
  }
  if (cmp_lg_)
    ok &= cmp_logits(fmt::format("{} logits", kind), d.lg.data(), ref_.decode_logits_all().data(), D_, V_, tol_);
  ok &= cmp_decisions(dec_what, "decode", D_, d.tk, d.rt);
  return ok;
}

// A free decode row's first routing flip, measured on the gate: the swapped experts' biased-score margin in the free
// run (> 0: why it chose them) and in run R (the same calls on the reference's routes: its ordering of the pair)
// against the score noise between the two runs (rms over all E) and the typical top-k boundary gap (k-th minus
// (k+1)-th score, median over run R's rows and layers). A near tie pushed over by upstream noise: |margin in R|
// comparable to the noise and far below the boundary gap. Gated: the free margin <= Tol::flip_margin x the boundary
// gap; a selection bug confined to the decode calls (forced away in run R, unseen by the prefill gate) chooses
// experts by a wide margin.
bool EngineRun::flip_margins(Calls& fr, Calls& rr) {
  bool ok = true;
  std::vector<double> gaps;
  for (int l = lo_; l <= hi_; ++l) {
    if (!rr.gate.count(l) || !rt_k_.count(l)) continue;
    const int E = (int)(rr.gate[l].size() / D_), k = rt_k_[l];
    for (int i = 0; i < D_; ++i) {
      std::vector<float> b(rr.gate[l].begin() + (size_t)i * E, rr.gate[l].begin() + (size_t)(i + 1) * E);
      std::nth_element(b.begin(), b.begin() + k, b.end(), std::greater<float>());
      const float kp1 = b[k];
      gaps.push_back(*std::min_element(b.begin(), b.begin() + k) - kp1);
    }
  }
  const double gap = gaps.empty() ? 0 : quantile(gaps, 0.5);
  for (int i = 0; i < D_; ++i)
    for (int l = lo_; l <= hi_; ++l) {
      if (!row_flips(fr.rt, l)[i]) continue;
      const auto rrt = ref_i32("decode", "route", l, D_);
      const int k = rt_k_[l], E = fr.gate.count(l) ? (int)(fr.gate[l].size() / D_) : 0;
      if (!E || !rr.gate.count(l) || rr.gate[l].size() != fr.gate[l].size()) break;
      const float* bf = fr.gate[l].data() + (size_t)i * E;
      const float* br = rr.gate[l].data() + (size_t)i * E;
      std::set<int> X(fr.rt[l].begin() + i * k, fr.rt[l].begin() + (i + 1) * k),
          R(rrt.begin() + i * k, rrt.begin() + (i + 1) * k);
      std::string sx, sr;
      double mf = INFINITY, mr = INFINITY, mf_r = -INFINITY, mr_r = -INFINITY;
      for (int e : X)
        if (!R.count(e))
          sx += fmt::format(" {}", e), mf = std::min(mf, (double)bf[e]), mr = std::min(mr, (double)br[e]);
      for (int e : R)
        if (!X.count(e))
          sr += fmt::format(" {}", e), mf_r = std::max(mf_r, (double)bf[e]), mr_r = std::max(mr_r, (double)br[e]);
      double n2 = 0;
      for (int e = 0; e < E; ++e) n2 += ((double)bf[e] - br[e]) * ((double)bf[e] - br[e]);
      const bool pass = gap > 0 && mf - mf_r <= tol_.flip_margin * gap;
      ok &= pass;
      printf(
          "  decode row %d: first routing flip at layer %d (engine%s / reference%s): margin free %+.5f (%.2f x gap), "
          "run R %+.5f; score noise rms %.5f; top-%d boundary gap median %.5f%s\n",
          i, l, sx.c_str(), sr.c_str(), mf - mf_r, gap > 0 ? (mf - mf_r) / gap : INFINITY, mr - mr_r, std::sqrt(n2 / E),
          k, gap, pass ? "" : "   <-- FAIL");
      break;
    }
  return ok;
}

// the engine's own DSpark tap against the reference's main hidden (the prefill and decode positions run A kept); a
// target's input is the stream after the layer before it: the stream bound of the deepest one
bool EngineRun::engine_tap() {
  if (eng_mh_.empty() || !model_.has_drafter()) return true;
  int tmin = 1 << 30, tmax = -1;
  for (size_t i = 0; i < ref_.meta["targets"].arr().size(); ++i) {
    const int tl = (int)ref_.meta["targets"][i].i64();
    tmin = std::min(tmin, tl), tmax = std::max(tmax, tl);
  }
  if (tmin < lo_ || tmax > hi_) {
    printf("  main hidden (engine tap): skipped, target layers %d-%d outside the range %d-%d\n", tmin, tmax, lo_, hi_);
    return true;
  }
  const auto rmh = ref_.main_hidden();
  std::vector<float> xs, rs;
  for (int p = 0; p < P_ + D_; ++p)
    if (eng_mh_have_[p]) {
      xs.insert(xs.end(), eng_mh_.begin() + (size_t)p * mh_row_, eng_mh_.begin() + (size_t)(p + 1) * mh_row_);
      rs.insert(rs.end(), rmh.begin() + (size_t)p * mh_row_, rmh.begin() + (size_t)(p + 1) * mh_row_);
    }
  const int n = (int)(xs.size() / mh_row_);
  XENO_CHECK(n > 0, "no main-hidden rows were kept");
  return cmp_rows(fmt::format("main hidden (engine tap, {} of {} positions)", n, P_ + D_), xs.data(), rs.data(), n,
                  mh_row_, tol_, false, std::max(0, tmax - 1 - lo_));
}

// B: other chunking, then the decode tokens as one verify call, a rollback and the rejected tokens one at a time;
// against the reference and against run A
bool EngineRun::run_b(const Calls& da, const std::vector<std::vector<float>>& a_h,
                      const std::vector<std::vector<float>>& a_pm, const std::vector<float>& a_logits, bool& self_ok) {
  model_.reset();
  bool ok = prefill(a_.chunk2, "B", D_);
  printf("run B vs run A (self-consistency, %s):\n",
         a_.self_strict ? "counted" : "information; --self-strict counts it");
  for (int l = lo_; l <= hi_; ++l) {
    self_ok &= cmp_rows(fmt::format("B/A prefill layer {}", l), acc_h_[l].data(), a_h[l].data(), P_, row_, self_tol_,
                        false, l - lo_);
    self_ok &= cmp_rows(fmt::format("B/A prefill mix {}", l), acc_pm_[l].data(), a_pm[l].data(), P_, hc_, self_tol_,
                        true, l - lo_);
  }
  self_ok &= cmp_logits("B/A prefill logits", logits_.data(), a_logits.data(), P_ - ref_.pos0, V_, self_tol_);
  if (D_ == 0) return ok;
  Calls vb = decode_calls("B", true);
  engram_counters("B");
  ok &= judge_calls("verify", "verify", vb, cross_verify_);
  for (int l = lo_; l <= hi_; ++l) dump_rows(fmt::format("B_verify_layer{}", l), vb.h[l]);
  dump_rows("B_verify_logits", vb.lg);
  for (int l = lo_; l <= hi_; ++l)  // the verify call vs run A's single-token decodes
    self_ok &= cmp_rows(fmt::format("B/A verify layer {}", l), vb.h[l].data(), da.h[l].data(), D_, row_, self_tol_,
                        false, l - lo_);
  self_ok &= cmp_logits("B/A verify logits", vb.lg.data(), da.lg.data(), D_, V_, self_tol_);
  // reject the verified tokens after the first `keep`, then decode them one at a time (as run A did)
  const int keep = a_.rb_keep == -2 ? D_ / 2 : a_.rb_keep;
  if (keep < 0 || keep >= D_) return ok;
  model_.rollback(keep);
  std::vector<std::vector<float>> rh(hi_ + 1);
  std::vector<float> rlg((size_t)(D_ - keep) * V_);
  for (int i = keep; i < D_; ++i) {
    set_inputs(lo_ > 0 ? in_h_dec_[i].data() : nullptr, lo_ > 0 ? in_pm_dec_[i].data() : nullptr);
    call_pos_ = P_ + i;
    model_.forward(ref_.toks.data() + P_ + i, 1, P_ + i, rlg.data() + (size_t)(i - keep) * V_, 1);
    for (int l = lo_; l <= hi_; ++l) rh[l].insert(rh[l].end(), cur_h_[l].begin(), cur_h_[l].end());
  }
  long same_rows = 0, rows = 0;
  for (int l = lo_; l <= hi_; ++l) {
    const float* a = da.h[l].data() + (size_t)keep * row_;
    self_ok &= cmp_rows(fmt::format("B/A rollback({}) layer {}", keep, l), rh[l].data(), a, D_ - keep, row_, self_tol_,
                        false, l - lo_);
    for (int i = 0; i < D_ - keep; ++i, ++rows)
      same_rows += !memcmp(rh[l].data() + (size_t)i * row_, a + (size_t)i * row_, row_ * 4);
  }
  self_ok &= cmp_logits("B/A rollback logits", rlg.data(), da.lg.data() + (size_t)keep * V_, D_ - keep, V_, self_tol_);
  printf(
      "run B: rollback(%d) of the %d-token verify, then %d decodes at %d: %ld of %ld layer rows bit-identical to "
      "run A's\n",
      keep, D_, D_ - keep, P_ + keep, same_rows, rows);
  return ok;
}

// R: the routing cross-check (only when run A / B left flipped rows out): the reference's routes forced, every call
// kind that left rows out again from a fresh prefill, every row compared
bool EngineRun::run_r(Calls& da) {
  if (!cross_decode_ && !cross_verify_) return true;
  XENO_CHECK(!force_routes_, "rows left out under forced routes");
  load_ref_routes();
  force_routes_ = true;
  printf(
      "run R (routing cross-check: the free runs left flipped %s%s%s rows out; reference routes forced, every row "
      "compared):\n",
      cross_decode_ ? "decode" : "", cross_decode_ && cross_verify_ ? " and " : "", cross_verify_ ? "verify" : "");
  bool ok = true, left_out = false;
  if (cross_decode_) {
    model_.reset();
    ok &= prefill(a_.chunk, "R", 0);
    Calls dr = decode_calls("R", false);
    ok &= judge_calls("R decode", "run R decode", dr, left_out);
    ok &= flip_margins(da, dr);
  }
  if (cross_verify_) {
    model_.reset();
    ok &= prefill(a_.chunk2, "R2", D_);
    Calls vr = decode_calls("R2", true);
    ok &= judge_calls("R verify", "run R verify", vr, left_out);
  }
  XENO_CHECK(!left_out, "run R left rows out");
  force_routes_ = a_.ref_routes;
  return ok;
}

// C: DSpark on the reference's main-hidden rows (0..P in max_chunk pieces, then one row per draft), draft(tok, P + j)
bool EngineRun::run_dspark() {
  if (!opt_.drafter) {
    if (ref_.nspec()) printf("  DSpark: skipped (--no-spec)\n");
    return true;
  }
  XENO_CHECK(model_.has_drafter(),
             "the dumps have DSpark blocks but the pack has no drafter (convert without "
             "--no-drafter)");
  XENO_CHECK(model_.draft_block() == ref_.B, "drafter block {}, dumps {}", model_.draft_block(), ref_.B);
  XENO_CHECK(ref_.mh_rows == P_ + D_, "main_hidden rows {}", ref_.mh_rows);
  model_.reset();
  model_.draft_keep_logits = true;
  const auto mh = ref_.main_hidden();
  for (int p = 0; p < P_; p += opt_.max_chunk) {
    const int n = std::min(opt_.max_chunk, P_ - p);
    model_.set_main_hidden(mh.data() + (size_t)p * mh_row_, n);
    model_.drafter_ingest(p, n);
  }
  std::vector<double> coss;
  for (int j = 0; j < ref_.nspec(); ++j) {
    const Json& s = ref_.meta["spec"][(size_t)j];
    const int pos = (int)s["pos"].i64();
    XENO_CHECK(pos == P_ + j, "spec {} at {}", j, pos);
    model_.set_main_hidden(mh.data() + (size_t)pos * mh_row_, 1);
    model_.drafter_ingest(pos, 1);
    DraftResult r = model_.draft((int32_t)s["tok"].i64(), pos, 0.f, 0);
    XENO_CHECK(r.n == ref_.B && (int)r.logits.size() == ref_.B * V_, "draft: {} tokens, {} logits", r.n,
               r.logits.size());
    cmp_spec(j, ref_, r.logits.data(), r.tokens, r.confidence, coss);
  }
  return spec_verdict(coss, tol_);
}

int EngineRun::run() {
  bool ok = true, self_ok = true;
  // ---- A: chunked prefill, then single-token decodes, unhinted (the engine hints prefill chunks only)
  ok &= prefill(a_.chunk, "A", 0);
  const std::vector<std::vector<float>> a_h = acc_h_, a_pm = acc_pm_;
  const std::vector<float> a_logits = logits_;
  Calls da;
  if (D_) {
    da = decode_calls("A", false);
    ok &= judge_calls("decode", "run A decode", da, cross_decode_);
    ok &= engine_tap();
    for (int l = lo_; l <= hi_; ++l) dump_rows(fmt::format("A_decode_layer{}", l), da.h[l]);
    dump_rows("A_decode_logits", da.lg);
  }
  engram_counters("A");
  ok &= run_b(da, a_h, a_pm, a_logits, self_ok);
  ok &= run_r(da);
  ok &= run_dspark();
  if (a_.self_strict)
    ok &= self_ok;
  else if (!self_ok)
    printf("self-consistency: outside the fp32-noise bound (not counted; --self-strict counts it)\n");
  printf("%s\n", ok ? "MATCH" : "MISMATCH");
  return ok ? 0 : 1;
}

}  // namespace xeno::dsv41_ref

int main(int argc, char** argv) {
  if (argc >= 2 && std::string(argv[1]) == "--dumps") {
    XENO_CHECK(argc >= 4, "usage: test_dsv41_ref --dumps <ref A> <ref B> [--tol-scale S]");
    Tol t;
    if (argc >= 6 && std::string(argv[4]) == "--tol-scale") t.scale(std::stod(argv[5]));
    return compare_dumps(argv[2], argv[3], t);
  }
  const TestFlags flags = take_test_flags(argc, argv);
  const Args a = parse_args(argc, argv);
  const Ref ref(a.ref_dir);
  EngineRun run(a, flags, ref);
  return run.run();
}
