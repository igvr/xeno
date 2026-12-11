// The machinery of test_dsv41_ref's engine run: the model built for a dump set's range, the hooks that capture every
// layer's rows, the index sources' selections, the routed experts and the gate scores per call (and feed forced
// routes / teacher inputs back), and the comparisons of those captures with the dumps. The runs themselves (A, B, R,
// C) are in test_dsv41_ref.cpp.
#pragma once
#include <fmt/format.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "core/check.h"
#include "core/common.h"
#include "core/json.h"
#include "dsv41_ref_dumps.h"
#include "model/dsv4.h"
#include "model/engram.h"
#include "test_flags.h"

namespace xeno::dsv41_ref {

// The options of the engine run (test_dsv41_ref.cpp kUsage).
struct Args {
  std::string pack_dir, ref_dir;
  int chunk = 64, chunk2 = 37, lo = -1, hi = -1;
  bool direct = false, spec = true, self_strict = false, ref_routes = false, teacher = false;
  std::string ceepuq_dir, ceepuq_tables, dump_dir, topk_dump;
  double tol_scale = 1, top1 = -1;
  int rb_keep = -2;  // -2: D / 2
};

inline std::string layer_list(const std::vector<int>& v) {
  std::string r;
  for (int l : v) r += (r.empty() ? "" : ",") + std::to_string(l);
  return r.empty() ? std::string("none") : r;
}

// The model's options for the run (before the pack: the CEEPUQ layers decide which pack tensors are skipped).
inline Dsv4Options model_options(const Args& a, const TestFlags& flags, const Ref& ref, int lo, int hi) {
  Dsv4Options o;
  flags.apply(o);
  if (a.self_strict) o.hooks.gpu_row_invariant = true;  // GPU attention: rows independent of the call shape
  o.ceepuq_dir = a.ceepuq_dir;
  o.ceepuq_tables = a.ceepuq_tables;
  o.max_seq = std::max<int>((int)ref.meta.get_int("max_seq", 4096), ref.P + ref.D + 8);
  o.max_chunk = std::max({a.chunk, a.chunk2, ref.D, 16});
  o.layer_lo = lo;
  o.layer_hi = hi;
  o.drafter = a.spec && ref.nspec() > 0;
  return o;
}

// The rows, decisions and gate scores of the D decode tokens: one call per token (decode) or all in one (verify).
struct Calls {
  std::vector<std::vector<float>> h, pm;
  std::map<int, std::vector<int32_t>> tk, rt;
  std::map<int, std::vector<float>> gate;
  std::vector<float> lg;
};

class EngineRun {
 public:
  EngineRun(const Args& a, const TestFlags& flags, const Ref& ref)
      : a_(a),
        ref_(ref),
        lo_(a.lo >= 0 ? a.lo : ref.lo),
        hi_(a.hi >= 0 ? a.hi : ref.hi),
        P_(ref.P),
        D_(ref.D),
        V_(ref.V),
        hc_(ref.hc),
        dim_(ref.dim),
        row_((size_t)ref.hc * ref.dim),
        K_((int)ref.meta["index_topk"].i64()),
        ckpt_(ref.meta["mode"].str() == "ckpt"),
        opt_(model_options(a, flags, ref, lo_, hi_)),
        pack_(open_pack()),
        pool_(topology()),
        model_(pack_, pool_, opt_) {
    set_tolerances();
    check_model();
    load_inputs();
    install_hooks();
  }
  ~EngineRun() {
    if (topk_dump_) fclose(topk_dump_);
  }

  int run();

 private:
  // ---- set-up
  Pack open_pack();
  void set_tolerances();
  void check_model();
  void load_inputs();
  void install_hooks();
  void set_inputs(const float* h, const float* pm) {
    model_.x_hc_input = lo_ > 0 ? h : nullptr;
    model_.pre_mix_input = lo_ > 0 ? pm : nullptr;
  }
  // ---- the dumps
  std::vector<int32_t> ref_i32(const std::string& tag, const char* what, int l, int rows) const;
  void load_ref_routes();
  void dump_rows(const std::string& what, const std::vector<float>& v) const;
  // ---- the runs
  bool prefill(int C, const char* run, int after);
  Calls decode_calls(const char* run, bool verify);
  bool judge_calls(const char* kind, const char* dec_what, Calls& d, bool& cross);
  bool cmp_decisions(const std::string& what, const std::string& tag, int rows, std::map<int, std::vector<int32_t>>& tk,
                     std::map<int, std::vector<int32_t>>& rt);
  bool cmp_rows_kept(const std::string& what, const std::vector<float>& x, const std::vector<float>& r, int n,
                     size_t rw, bool mix, int l, const std::vector<std::vector<bool>>& flipped, bool& cross);
  std::vector<bool> row_flips(std::map<int, std::vector<int32_t>>& rt, int l) const;
  std::vector<std::vector<bool>> flips_of(std::map<int, std::vector<int32_t>>& rt) const;
  bool flip_margins(Calls& fr, Calls& rr);
  bool engine_tap();
  void engram_counters(const char* run);
  void hint(int p, int n) {
    if (n > 0 && p + n <= (int)ref_.toks.size()) model_.prefetch_next(ref_.toks.data() + p, n);
  }
  void keep_tap(int pos, int n);
  bool run_b(const Calls& da, const std::vector<std::vector<float>>& a_h, const std::vector<std::vector<float>>& a_pm,
             const std::vector<float>& a_logits, bool& self_ok);
  bool run_r(Calls& da);
  bool run_dspark();

  const Args& a_;
  const Ref& ref_;
  const int lo_, hi_, P_, D_, V_, hc_, dim_;
  const size_t row_;
  const int K_;      // index_topk: the width of a top-k row
  const bool ckpt_;  // real-checkpoint dumps (else "synthetic")
  Tol tol_, self_tol_;
  Dsv4Options opt_;
  std::vector<int> ceepuq_layers_;
  Pack pack_;
  ThreadPool pool_;
  Dsv4Model model_;
  bool cmp_lg_ = true;  // the dumps' logits follow the range's last layer

  // validation inputs for lo > 0: the dumped output / pre-mix of layer lo - 1, rows of the current call
  std::vector<float> in_h_pre_, in_pm_pre_, in_h_ver_, in_pm_ver_;
  std::vector<std::vector<float>> in_h_dec_, in_pm_dec_;
  // the reference's prefill rows per layer, and its prefill logits
  std::vector<std::vector<float>> ref_pre_h_, ref_pre_pm_;
  std::vector<float> ref_prefill_logits_;

  // captures: the current call's rows, and the prefill's accumulated at acc_off_ (-1: not in a prefill)
  std::vector<std::vector<float>> cur_h_, cur_pm_, acc_h_, acc_pm_;
  int acc_off_ = -1;
  // the discrete decisions: index sources' top-k [rows][K] (-1 padded) and routed experts [rows][k] per layer
  std::map<int, std::vector<int32_t>> cur_tk_, acc_tk_, cur_rt_, acc_rt_;
  std::map<int, int> rt_k_;
  std::set<int> tk_seen_;  // layers that reported a selection (index sources)
  FILE* topk_dump_ = nullptr;
  // the biased gate scores of the current call [n][E] per layer (Dsv4Model::on_gate): a flip's margin
  std::map<int, std::vector<float>> cur_gate_;
  std::vector<float> logits_;  // the prefill's logits of the dumped tail positions

  int call_pos_ = 0;                                // first position of the current forward call
  bool force_routes_ = false;                       // routed experts = the reference's (--ref-routes, run R)
  std::map<int, std::vector<int32_t>> ref_rt_all_;  // layer -> [P + D][k]
  std::vector<std::vector<float>> tch_h_, tch_pm_;  // --teacher: inputs of layer l + 1, [P + D] rows

  // the engine's own DSpark tap: the main-hidden rows each forward kept, by position ([P + D][n_target * dim])
  size_t mh_row_ = 0;
  std::vector<float> eng_mh_;
  std::vector<char> eng_mh_have_;
  // the free runs left decode / verify rows out after a routing flip: run R must compare them
  bool cross_decode_ = false, cross_verify_ = false;
};

inline Pack EngineRun::open_pack() {
  const int lo = lo_, hi = hi_;
  XENO_CHECK(lo >= ref_.lo && hi <= ref_.hi && lo <= hi, "--layers {}-{} outside the dumps' {}-{}", lo, hi, ref_.lo,
             ref_.hi);
  // the CEEPUQ layers this run has (the loader's rule for ceepuq_layers ""): every layer of the range with a file;
  // they must be the dumps' (no CEEPUQ engine against MXFP4 dumps, or the reverse)
  std::vector<int> want;
  for (int l = lo; l <= hi && !a_.ceepuq_dir.empty(); ++l)
    if (file_exists(fmt::format("{}/L{}.ceepuq", a_.ceepuq_dir, l))) ceepuq_layers_.push_back(l);
  if (ref_.meta["ceepuq_layers"].is_array())
    for (const auto& v : ref_.meta["ceepuq_layers"].arr())
      if (v.i64() >= lo && v.i64() <= hi) want.push_back((int)v.i64());
  XENO_CHECK(ceepuq_layers_ == want,
             "CEEPUQ layers in range {}-{}: engine {} (--ceepuq {}) vs dumps {} (dsv41_ref.py --ceepuq-recipe)", lo, hi,
             layer_list(ceepuq_layers_), a_.ceepuq_dir.empty() ? "-" : a_.ceepuq_dir, layer_list(want));
  XENO_CHECK(a_.ceepuq_dir.empty() || !ceepuq_layers_.empty(), "--ceepuq {}: no L<l>.ceepuq file for layers {}-{}",
             a_.ceepuq_dir, lo, hi);
  return Pack(a_.pack_dir, a_.direct ? LoadMode::Direct : LoadMode::Mmap, dsv4_ceepuq_pack_skip(opt_));
}

inline void EngineRun::set_tolerances() {
  if (ckpt_) tol_.topk = tol_.topk_ckpt;
  tol_.scale(a_.tol_scale);
  if (a_.top1 >= 0) tol_.top1 = a_.top1;
  // engine vs engine (run B vs run A): the same tokens through other call shapes must agree to the engine's own fp32
  // noise. Bound: the reference under 1e-6 relative noise per layer with the engine's activation numerics
  // (dsv41_ref.py --numerics engine --perturb 1e-6), x ~2. A chunk-boundary bug (compressor group / candidate block /
  // window ring split across calls) shows here far above it, where the comparison with the reference cannot resolve it
  self_tol_.rel0 = 0.002, self_tol_.rel_d = 0.001, self_tol_.mix0 = 0.002, self_tol_.mix_d = 0.001;
  self_tol_.kl_mean = 0.002, self_tol_.kl_max = 0.02, self_tol_.top1 = 0.95;
  self_tol_.scale(a_.tol_scale);
}

inline void EngineRun::check_model() {
  const Dsv4Config& c = model_.config();
  XENO_CHECK(c.dim == dim_ && c.hc_mult == hc_ && c.vocab == V_, "pack (dim {}, hc {}, vocab {}) vs dumps ({}, {}, {})",
             c.dim, c.hc_mult, c.vocab, dim_, hc_, V_);
  printf(
      "pack %s: DSV4.1 %d layers, dim %d; layers %d-%d against %s (P %d, D %d, logits from %d; o_act_quant %d, "
      "precise %d, model.py %s; CEEPUQ layers %s)\n",
      a_.pack_dir.c_str(), c.n_layers, c.dim, lo_, hi_, ref_.dir.c_str(), P_, D_, ref_.pos0,
      (int)ref_.meta["o_act_quant"].boolean(), (int)ref_.meta["precise"].boolean(), ref_.meta["model_py"].str().c_str(),
      layer_list(ceepuq_layers_).c_str());
  // dumps made with dsv41_ref.py --override index_topk / candidate_topk_blocks need a pack with the same values
  XENO_CHECK(c.index_topk == (int)ref_.meta["index_topk"].i64() &&
                 c.candidate_topk_blocks == (int)ref_.meta.get_int("candidate_topk_blocks", c.candidate_topk_blocks),
             "pack index_topk {} / candidate_topk_blocks {} vs dumps {} / {} (dsv41_ref.py --override: edit the pack's "
             "manifest hf_config to match)",
             c.index_topk, c.candidate_topk_blocks, ref_.meta["index_topk"].i64(),
             ref_.meta.get_int("candidate_topk_blocks", -1));
  // the end-to-end metrics cannot see this switch (dumps with and without it MATCH each other), so a reference /
  // engine disagreement would pass silently: require the same model on both sides
  XENO_CHECK(model_.o_act_quant() == ref_.meta["o_act_quant"].boolean(),
             "engine o act-quant {} vs dumps {}: regenerate the dumps with --o-act-quant {} (the engine follows the "
             "checkpoint)",
             model_.o_act_quant(), ref_.meta["o_act_quant"].boolean(), (int)model_.o_act_quant());
}

inline void EngineRun::load_inputs() {
  in_h_dec_.resize(D_), in_pm_dec_.resize(D_);
  if (lo_ > 0) {
    XENO_CHECK(lo_ - 1 >= ref_.lo, "layer {} needs the dumps of layer {}", lo_, lo_ - 1);
    in_h_pre_ = ref_.layer("prefill", lo_ - 1, P_), in_pm_pre_ = ref_.mix("prefill", lo_ - 1, P_);
    for (int i = 0; i < D_; ++i) {
      in_h_dec_[i] = ref_.layer(fmt::format("decode{}", i), lo_ - 1, 1);
      in_pm_dec_[i] = ref_.mix(fmt::format("decode{}", i), lo_ - 1, 1);
      in_h_ver_.insert(in_h_ver_.end(), in_h_dec_[i].begin(), in_h_dec_[i].end());  // the verify call's D rows
      in_pm_ver_.insert(in_pm_ver_.end(), in_pm_dec_[i].begin(), in_pm_dec_[i].end());
    }
  }
  // the dumps' logits follow their last layer: a range ending before it puts the head on layer hi's stream, which
  // nothing in the dumps describes: the reference logits gates are skipped (the per-layer rows, decisions and the B/A
  // logits, engine vs engine, still run)
  cmp_lg_ = hi_ == ref_.hi;
  if (!cmp_lg_)
    printf("  logits: not compared (the dumps' logits follow layer %d, the range ends at %d)\n", ref_.hi, hi_);
  ref_prefill_logits_ = ref_.prefill_logits();
  ref_pre_h_.resize(hi_ + 1), ref_pre_pm_.resize(hi_ + 1);
  for (int l = lo_; l <= hi_; ++l)
    ref_pre_h_[l] = ref_.layer("prefill", l, P_), ref_pre_pm_[l] = ref_.mix("prefill", l, P_);
  cur_h_.resize(hi_ + 1), cur_pm_.resize(hi_ + 1), acc_h_.resize(hi_ + 1), acc_pm_.resize(hi_ + 1);
  mh_row_ = (size_t)ref_.n_target * dim_;
  if (!a_.topk_dump.empty()) {
    topk_dump_ = fopen(a_.topk_dump.c_str(), "wb");
    XENO_CHECK(topk_dump_, "--topk-dump: cannot write {}", a_.topk_dump);
  }
}

inline void EngineRun::install_hooks() {
  model_.on_layer = [this](int l, const float* x, int n) {
    if (l < lo_ || l > hi_) return;  // DSpark blocks (l >= n_layers)
    cur_h_[l].assign(x, x + (size_t)n * row_);
    if (acc_off_ >= 0) memcpy(acc_h_[l].data() + (size_t)acc_off_ * row_, x, (size_t)n * row_ * 4);
  };
  model_.on_layer_mix = [this](int l, const float* pm, int n) {
    if (l < lo_ || l > hi_) return;
    cur_pm_[l].assign(pm, pm + (size_t)n * hc_);
    if (acc_off_ >= 0) memcpy(acc_pm_[l].data() + (size_t)acc_off_ * hc_, pm, (size_t)n * hc_ * 4);
  };
  model_.on_topk = [this](int l, const int32_t* sel, const int32_t* nsel, int stride, int n) {
    if (l < lo_ || l > hi_) return;
    tk_seen_.insert(l);
    auto& v = cur_tk_[l];
    v.assign((size_t)n * K_, -1);
    for (int t = 0; t < n; ++t) {
      XENO_CHECK(nsel[t] >= 0 && nsel[t] <= K_, "layer {} token {}: {} selected > index_topk {}", l, t, nsel[t], K_);
      std::copy(sel + (size_t)t * stride, sel + (size_t)t * stride + nsel[t], v.begin() + (size_t)t * K_);
    }
    if (topk_dump_) {  // in the engine's order (selection exactness, order included)
      const int32_t h[3] = {l, n, K_};
      fwrite(h, 4, 3, topk_dump_);
      fwrite(v.data(), 4, v.size(), topk_dump_);
      fflush(topk_dump_);
    }
    if (acc_off_ >= 0) std::copy(v.begin(), v.end(), acc_tk_[l].begin() + (size_t)acc_off_ * K_);
  };
  model_.on_route = [this](int l, const int32_t* e, int k, int n) {
    if (l < lo_ || l > hi_) return;
    rt_k_[l] = k;
    cur_rt_[l].assign(e, e + (size_t)n * k);
    if (acc_off_ >= 0) {
      auto& v = acc_rt_[l];
      if (v.size() != (size_t)P_ * k) v.assign((size_t)P_ * k, -1);
      std::copy(e, e + (size_t)n * k, v.begin() + (size_t)acc_off_ * k);
    }
  };
  // forced routes (--ref-routes, run R): positions [0, P) from the prefill dump, P + i from decode i. A stream
  // deviation that disappears under them was a routing flip (near-tie gate scores pushed over by upstream noise); one
  // that stays is computed wrongly before or outside the router
  model_.route_input = [this](int l, int n) -> const int32_t* {
    if (!force_routes_) return nullptr;
    const auto it = ref_rt_all_.find(l);  // read-only: every node's routing thread calls this
    if (it == ref_rt_all_.end()) return nullptr;
    const size_t k = it->second.size() / (P_ + D_);
    XENO_CHECK((size_t)(call_pos_ + n) * k <= it->second.size(), "reference routes: layer {} rows {}+{}", l, call_pos_,
               n);
    return it->second.data() + (size_t)call_pos_ * k;
  };
  if (a_.ref_routes) {
    load_ref_routes();
    force_routes_ = true;
    printf("  --ref-routes: routed experts forced to the reference's (diagnosis; the experts overlaps below read 1)\n");
  }
  model_.on_gate = [this](int l, int t, const float* b, int E) {
    if (l < lo_ || l > hi_) return;
    auto& v = cur_gate_[l];
    if (t == 0) v.clear();
    v.insert(v.end(), b, b + E);
  };
  // --teacher: every layer l > lo starts from the reference's output / pre-mix of l - 1 (Dsv4Model::layer_input; KV
  // caches and index keys are then built from the reference's stream too): each layer's numbers are its own distance,
  // not the accumulated chaos of the layers before it. With --ref-routes: one layer, nothing discrete
  if (a_.teacher) {
    tch_h_.resize(hi_ + 1), tch_pm_.resize(hi_ + 1);
    for (int l = lo_; l < hi_; ++l) {
      tch_h_[l] = ref_pre_h_[l], tch_pm_[l] = ref_pre_pm_[l];
      const auto dh = ref_.decode_layers(l), dp = ref_.decode_mixes(l);
      tch_h_[l].insert(tch_h_[l].end(), dh.begin(), dh.end());
      tch_pm_[l].insert(tch_pm_[l].end(), dp.begin(), dp.end());
    }
    model_.layer_input = [this](int l, int n, const float** x, const float** pm) {
      if (l <= lo_ || l > hi_) return false;  // read-only: every worker calls this
      XENO_CHECK((size_t)(call_pos_ + n) * row_ <= tch_h_[l - 1].size(), "--teacher: layer {} rows {}+{}", l, call_pos_,
                 n);
      *x = tch_h_[l - 1].data() + (size_t)call_pos_ * row_;
      *pm = tch_pm_[l - 1].data() + (size_t)call_pos_ * hc_;
      return true;
    };
    printf("  --teacher: every layer > %d fed the reference's output of the layer before (diagnosis)\n", lo_);
  }
}

// The dumped decisions of `rows` positions of call `tag` ("prefill", or "decode" = the D decode dumps stacked). A
// top-k dump is [t][min(index_topk, end_pos / ratio)] (a call that sees fewer compressed positions than index_topk
// dumps narrower rows, and the decode calls differ from each other): rows padded with -1 to index_topk, the engine's
// width. Empty when the dumps have none.
inline std::vector<int32_t> EngineRun::ref_i32(const std::string& tag, const char* what, int l, int rows) const {
  const bool tk = std::string(what) == "topk";
  std::vector<int32_t> v;
  auto add = [&](const std::string& f, int n) {
    auto r = load_i32(f);
    XENO_CHECK(n > 0 && r.size() % n == 0, "{}: {} ids for {} rows", f, r.size(), n);
    const size_t w = r.size() / n;
    XENO_CHECK(!tk || w <= (size_t)K_, "{}: rows of {} > index_topk {}", f, w, K_);
    for (int t = 0; t < n; ++t) {
      v.insert(v.end(), r.begin() + t * w, r.begin() + (t + 1) * w);
      if (tk) v.insert(v.end(), K_ - w, -1);
    }
  };
  if (tag == "prefill") {
    const std::string f = ref_.path(fmt::format("prefill_{}{}.bin", what, l));
    if (file_exists(f)) add(f, rows);
    return v;
  }
  for (int i = 0; i < rows; ++i) {
    const std::string f = ref_.path(fmt::format("decode{}_{}{}.bin", i, what, l));
    if (!file_exists(f)) return {};
    add(f, 1);
  }
  return v;
}

inline void EngineRun::load_ref_routes() {
  if (!ref_rt_all_.empty()) return;
  for (int l = lo_; l <= hi_; ++l) {
    auto v = ref_i32("prefill", "route", l, P_), d = ref_i32("decode", "route", l, D_);
    XENO_CHECK(!v.empty() && (D_ == 0 || !d.empty()), "reference routes: layer {} has no route dumps", l);
    v.insert(v.end(), d.begin(), d.end());
    ref_rt_all_[l] = std::move(v);
  }
}

// --dump DIR: xeno_<run>_<what>.bin (A / B prefill layers and logits, A's decode layers and logits, B's verify layers
// and logits) for byte comparisons between two builds
inline void EngineRun::dump_rows(const std::string& what, const std::vector<float>& v) const {
  if (a_.dump_dir.empty()) return;
  const std::string p = fmt::format("{}/xeno_{}.bin", a_.dump_dir, what);
  FILE* f = fopen(p.c_str(), "wb");
  XENO_CHECK(f, "--dump: cannot write {}", p);
  fwrite(v.data(), 4, v.size(), f);
  fclose(f);
}

// The decisions of `rows` positions against the dumps of call `tag`: every index source's top-k overlap is gated
// (>= tol.topk; semantic compressed-path bugs 0.14-0.54, reference noise >= 0.78); the experts' overlap is information
// (routing flips follow the continuous noise), gated on the prefill against real-checkpoint dumps.
inline bool EngineRun::cmp_decisions(const std::string& what, const std::string& tag, int rows,
                                     std::map<int, std::vector<int32_t>>& tk, std::map<int, std::vector<int32_t>>& rt) {
  bool ok = true;
  for (int l = lo_; l <= hi_; ++l) {
    std::string line;
    const auto rtk = ref_i32(tag, "topk", l, rows);
    if (!rtk.empty()) {
      XENO_CHECK(rtk.size() == (size_t)rows * K_, "layer {} {} top-k dump: {} ids for {} rows of {}", l, tag,
                 rtk.size(), rows, K_);
      const bool have = tk.count(l) && tk[l].size() == rtk.size();
      const double ov = have ? set_overlap(tk[l], rtk, rows) : 0.0;
      const bool pass = ov >= tol_.topk;
      ok &= pass;
      line += fmt::format("  top-k overlap {:.4f}{}{}", ov, have ? "" : " (engine reported none)",
                          pass ? "" : "   <-- FAIL");
    }
    const auto rrt = ref_i32(tag, "route", l, rows);
    if (!rrt.empty() && rt.count(l) && rt[l].size() == rrt.size()) {
      std::string per;  // decode / verify calls: experts shared per row (a stream outlier on a flipped row is routing)
      const size_t k = rrt.size() / rows;
      if (rows <= 8)
        for (int t = 0; t < rows; ++t)
          per += fmt::format(" {}", (int)lround(k * set_overlap({rt[l].begin() + t * k, rt[l].begin() + (t + 1) * k},
                                                                {rrt.begin() + t * k, rrt.begin() + (t + 1) * k}, 1)));
      // gated on the prefill against ckpt dumps (300 rows: a selection bug moves it far, flips do not; the 4-row
      // decode calls are left to run R's forced routes)
      const double ov = set_overlap(rt[l], rrt, rows);
      const bool gate = ckpt_ && tag == "prefill" && !force_routes_, pass = !gate || ov >= tol_.experts_ckpt;
      ok &= pass;
      line = fmt::format("  experts overlap {:.4f}", ov) +
             (per.empty() ? "" : fmt::format(" (shared of {} per row:{})", k, per)) + (pass ? "" : "   <-- FAIL") +
             line;
    }
    if (!line.empty()) printf("  %-26s%s\n", fmt::format("{} {}", what, l).c_str(), line.c_str());
  }
  return ok;
}

// Real-checkpoint dumps: a decode / verify row whose routed experts differ from the reference's at any layer lo..l
// has left the comparison at l (a near-tie flip, pushed over by upstream noise, moves the row by a whole expert's
// output). With 4 rows one flip decides the median, so the free run leaves those rows out of its stream bounds
// (printed), never unchecked: any row left out makes run R mandatory, where every row of every layer is held to the
// same bounds. A bug that perturbs a row enough to flip its experts stays visible there; a bug in the selection
// itself (forced away in run R) moves the 300-row prefill experts overlap, gated against ckpt dumps. The synthetic
// checkpoint's bounds are calibrated with flips in: no exclusion there.
inline bool EngineRun::cmp_rows_kept(const std::string& what, const std::vector<float>& x, const std::vector<float>& r,
                                     int n, size_t rw, bool mix, int l, const std::vector<std::vector<bool>>& flipped,
                                     bool& cross) {
  std::vector<int> keep;
  for (int i = 0; i < n; ++i)
    if (flipped.empty() || !flipped[l][i]) keep.push_back(i);
  if ((int)keep.size() == n) return cmp_rows(what, x.data(), r.data(), n, rw, tol_, mix, l - lo_);
  cross = true;
  std::string ex;
  for (int i = 0; i < n; ++i)
    if (std::find(keep.begin(), keep.end(), i) == keep.end()) ex += fmt::format(" {}", i);
  if (keep.empty()) {
    printf("  %-26s every row after a routing flip (rows%s): compared in run R only\n", what.c_str(), ex.c_str());
    return true;
  }
  std::vector<float> xs, rs;
  for (int i : keep) {
    xs.insert(xs.end(), x.begin() + (size_t)i * rw, x.begin() + (size_t)(i + 1) * rw);
    rs.insert(rs.end(), r.begin() + (size_t)i * rw, r.begin() + (size_t)(i + 1) * rw);
  }
  printf("  %-26s rows after a routing flip left to run R:%s\n", what.c_str(), ex.c_str());
  return cmp_rows(what, xs.data(), rs.data(), (int)keep.size(), rw, tol_, mix, l - lo_);
}

// per decode row: does layer l route it to other experts than the reference (non-hash layers; hash routing is the
// token's table row on both sides)
inline std::vector<bool> EngineRun::row_flips(std::map<int, std::vector<int32_t>>& rt, int l) const {
  std::vector<bool> f(D_, false);
  const auto rrt = ref_i32("decode", "route", l, D_);
  if (!rrt.empty() && rt.count(l) && rt[l].size() == rrt.size()) {
    const size_t k = rrt.size() / D_;
    for (int i = 0; i < D_; ++i)
      f[i] = set_overlap({rt[l].begin() + i * k, rt[l].begin() + (i + 1) * k},
                         {rrt.begin() + i * k, rrt.begin() + (i + 1) * k}, 1) < 1.0;
  }
  return f;
}

// per layer l, per decode row: flipped at some layer in lo..l (cumulative); empty unless ckpt dumps and free routing
inline std::vector<std::vector<bool>> EngineRun::flips_of(std::map<int, std::vector<int32_t>>& rt) const {
  std::vector<std::vector<bool>> f;
  if (!ckpt_ || force_routes_) return f;
  f.assign(hi_ + 1, std::vector<bool>(D_, false));
  std::vector<bool> acc(D_, false);
  for (int l = lo_; l <= hi_; ++l) {
    const auto fl = row_flips(rt, l);
    for (int i = 0; i < D_; ++i) acc[i] = acc[i] || fl[i];
    f[l] = acc;
  }
  return f;
}

inline void EngineRun::engram_counters(const char* run) {
  EngramRows::Stats es;
  if (!model_.engram_stats(es)) return;
  printf(
      "run %s: Engram rows (cumulative): %llu lookups, %llu dedup, %llu hits, %llu reads, %llu cancelled; %llu "
      "batches, %llu prefetched / %llu adopted / %llu dropped / %llu skipped, %llu reads issued a forward ahead, %llu "
      "reaps; %llu inline batches: %llu waits, %llu blocked, %llu rows outstanding at wait entry\n",
      run, (unsigned long long)es.lookups, (unsigned long long)es.dedup, (unsigned long long)es.hits,
      (unsigned long long)es.reads, (unsigned long long)es.cancelled, (unsigned long long)es.batches,
      (unsigned long long)es.prefetched, (unsigned long long)es.adopted, (unsigned long long)es.dropped,
      (unsigned long long)es.skipped, (unsigned long long)es.lead_reads, (unsigned long long)es.reaps,
      (unsigned long long)es.inline_batches, (unsigned long long)es.inline_waits, (unsigned long long)es.inline_blocked,
      (unsigned long long)es.inline_wait_rows);
  for (int k = 0; k < EngramRows::kStatLayers; ++k)
    if (es.waits[k])
      printf("run %s: Engram layer index %d: %llu waits, %llu blocked, %llu rows outstanding at wait entry\n", run, k,
             (unsigned long long)es.waits[k], (unsigned long long)es.blocked[k], (unsigned long long)es.wait_rows[k]);
}

inline void EngineRun::keep_tap(int pos, int n) {  // after model.forward(..., n, pos, ...)
  int t0 = 0, rows = 0;
  const float* mh = model_.main_hidden(&t0, &rows);
  if (!mh || eng_mh_.empty()) return;
  for (int t = t0; t < n; ++t) {
    memcpy(eng_mh_.data() + (size_t)(pos + t) * mh_row_, mh + (size_t)(t - t0) * mh_row_, mh_row_ * 4);
    eng_mh_have_[pos + t] = 1;
  }
}

}  // namespace xeno::dsv41_ref
