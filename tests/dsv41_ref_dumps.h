// The reference dumps of tests/reference/dsv41_ref.py and the metrics test_dsv41_ref judges against them.
// A dump set (one directory, format "dsv41_ref v1"; little-endian f32 unless noted; l = layer, i = decode call):
//   meta.json, tokens.json (P prefill + D decode tokens)
//   prefill_layer<l>.bin [P][hc][dim]  block l's output     decode<i>_layer<l>.bin [1][hc][dim]
//   prefill_mix<l>.bin   [P][hc]       its FFN pre-mix      decode<i>_mix<l>.bin   [1][hc]
//   prefill_logits.bin   [P - logit_pos0][vocab]            decode<i>_logits.bin   [vocab]
//   prefill_topk<l>.bin / decode<i>_topk<l>.bin   int32 [t][<= index_topk]: an index source's compressed positions
//   prefill_route<l>.bin / decode<i>_route<l>.bin int32 [t][n_active]: routed experts
//   main_hidden.bin [P + D][n_target * dim] (DSpark input rows), spec<j>_logits.bin [block][vocab] (meta "spec": the
//   draft blocks' position, input token, greedy tokens and confidences)
// Metrics: per row rel = |x - r| / |r| and cos (over hc x dim; pre-mix over hc); logits per position KL(ref || xeno)
// in double and top-1 agreement; DSpark block logits cos; top-k / expert set overlaps.
#pragma once
#include <fmt/format.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <string>
#include <vector>

#include "core/check.h"
#include "core/common.h"
#include "core/json.h"

namespace xeno::dsv41_ref {

// Bounds of the comparison with the reference (scaled by --tol-scale). Calibrated on dump pairs (test_dsv41_ref
// --dumps): the engine's activation numerics (dsv41_ref.py --numerics engine), the bf16 reference and 1e-6 noise per
// layer pass with a margin on the synthetic checkpoint, as does --numerics engine on the real checkpoint's first
// layers; dropping Engram fails.
struct Tol {
  // residual stream per token (rel over hc x dim) at depth d = l - layer_lo: median <= rel0 + rel_d * d, p90 <= p90_x
  // times that. Noise grows with depth (each layer's fp8 / fp4 quantisation points re-amplify what reaches them), so a
  // flat bound is either blind at layer 0 or fails a correct engine at layer 9.
  double rel0 = 0.04, rel_d = 0.01, p90_x = 3;
  double mix0 = 0.03, mix_d = 0.005;  // carried pre-mix [hc] per token, same shape
  double kl_mean = 0.05;              // logits: mean KL(ref || xeno) over the dumped positions
  double kl_max = 0.5;                // ... worst position
  double top1 = 0.75;                 // ... top-1 agreement, judged from 16 positions up (fewer: one tie flip decides)
  // index sources: mean top-k set overlap per call kind. Bugs confined to the compressed path (no candidate mask,
  // stale index keys, no HC carry, no fp4 KV) move the stream less than the reference's own chaos, but not the
  // selections: they fall below this bound, noise stays above
  double topk = 0.65;
  // ... against real-checkpoint dumps (meta mode "ckpt"): the real model's selections are far less chaotic (the
  // reference without the candidate mask overlaps the one with it by more than 0.65)
  double topk_ckpt = 0.90;
  // ... and the routed experts' mean overlap on the prefill against ckpt dumps (flips only); the decode rows go to
  // run R's forced routes instead
  double experts_ckpt = 0.90;
  // ... a free decode row's first routing flip: the engine's margin for its choice over the reference's (biased gate
  // scores) <= flip_margin x the median top-k boundary gap (a near tie's margin is below it, a decode-only selection
  // bug's can be above)
  double flip_margin = 2.5;
  // DSpark block logits (positions up to the first differing greedy token, over all blocks): median cos >= spec_cos
  // and every position >= spec_min_cos (a routing flip in a 16-expert drafter block moves one position to ~0.988
  // under the engine's numerics; a wrong drafter is far below)
  double spec_cos = 0.999, spec_min_cos = 0.95;
  void scale(double s) {
    rel0 *= s, rel_d *= s, mix0 *= s, mix_d *= s, kl_mean *= s, kl_max *= s;
    spec_cos = 1 - (1 - spec_cos) * s, spec_min_cos = 1 - (1 - spec_min_cos) * s,
    top1 = std::max(0.0, 1 - (1 - top1) * s);
    topk = std::max(0.0, 1 - (1 - topk) * s);
  }
};

inline std::vector<float> load_f32(const std::string& p, size_t want = 0) {
  const std::string s = read_file(p);
  XENO_CHECK(s.size() % 4 == 0 && (!want || s.size() == want * 4), "{}: {} bytes, expected {} floats", p, s.size(),
             want);
  std::vector<float> v(s.size() / 4);
  memcpy(v.data(), s.data(), s.size());
  return v;
}

inline std::vector<int32_t> load_i32(const std::string& p) {
  const std::string s = read_file(p);
  std::vector<int32_t> v(s.size() / 4);
  memcpy(v.data(), s.data(), v.size() * 4);
  return v;
}

// mean over rows of |A ∩ B| / |A| for rows of k ids (-1 = none, ignored): the indexer's top-k / the router's experts
inline double set_overlap(const std::vector<int32_t>& a, const std::vector<int32_t>& b, int rows) {
  if (!rows || a.size() != b.size() || a.empty()) return a.size() == b.size() ? 1.0 : 0.0;
  const size_t k = a.size() / rows;
  double acc = 0;
  int counted = 0;
  for (int r = 0; r < rows; ++r) {
    std::vector<int32_t> x(a.begin() + r * k, a.begin() + (r + 1) * k), y(b.begin() + r * k, b.begin() + (r + 1) * k);
    x.erase(std::remove(x.begin(), x.end(), -1), x.end());
    y.erase(std::remove(y.begin(), y.end(), -1), y.end());
    if (x.empty()) continue;
    std::sort(x.begin(), x.end()), std::sort(y.begin(), y.end());
    std::vector<int32_t> i;
    std::set_intersection(x.begin(), x.end(), y.begin(), y.end(), std::back_inserter(i));
    acc += (double)i.size() / x.size(), ++counted;
  }
  return counted ? acc / counted : 1.0;
}

// One dump set.
struct Ref {
  std::string dir;
  Json meta;
  std::vector<int32_t> toks;
  int P = 0, D = 0, lo = 0, hi = -1, dim = 0, hc = 0, V = 0, pos0 = 0, B = 0, mh_rows = 0, n_target = 0;
  explicit Ref(const std::string& d) : dir(d) {
    meta = Json::parse(read_file(d + "/meta.json"));
    XENO_CHECK(meta["format"].str() == "dsv41_ref v1", "{}: not a dsv41_ref.py dump (format '{}')", d,
               meta.get_str("format", "?"));
    const Json tj = Json::parse(read_file(d + "/tokens.json"));  // named: a range-for over a temporary's arr() dangles
    for (auto& t : tj.arr()) toks.push_back((int32_t)t.i64());
    P = (int)meta["prefill"].i64(), D = (int)meta["decode"].i64();
    lo = (int)meta["layer_lo"].i64(), hi = (int)meta["layer_hi"].i64();
    dim = (int)meta["dim"].i64(), hc = (int)meta["hc"].i64(), V = (int)meta["vocab"].i64();
    pos0 = (int)meta["logit_pos0"].i64(), B = (int)meta.get_int("block", 0);
    mh_rows = (int)meta.get_int("main_hidden_rows", 0), n_target = (int)meta["targets"].arr().size();
    XENO_CHECK((int)toks.size() == P + D, "{}: {} tokens for {} + {}", d, toks.size(), P, D);
  }
  int nspec() const { return meta["spec"].is_array() ? (int)meta["spec"].arr().size() : 0; }
  std::string path(const std::string& name) const { return dir + "/" + name; }
  // tag: "prefill" or "decode<i>"
  std::vector<float> layer(const std::string& tag, int l, int n) const {
    return load_f32(path(fmt::format("{}_layer{}.bin", tag, l)), (size_t)n * hc * dim);
  }
  std::vector<float> mix(const std::string& tag, int l, int n) const {
    return load_f32(path(fmt::format("{}_mix{}.bin", tag, l)), (size_t)n * hc);
  }
  std::vector<float> prefill_logits() const { return load_f32(path("prefill_logits.bin"), (size_t)(P - pos0) * V); }
  std::vector<float> decode_logits(int i) const { return load_f32(path(fmt::format("decode{}_logits.bin", i)), V); }
  // the D decode calls stacked: [D][hc][dim], [D][hc], [D][vocab]
  std::vector<float> decode_layers(int l) const {
    std::vector<float> v;
    for (int i = 0; i < D; ++i) {
      auto r = layer(fmt::format("decode{}", i), l, 1);
      v.insert(v.end(), r.begin(), r.end());
    }
    return v;
  }
  std::vector<float> decode_mixes(int l) const {
    std::vector<float> v;
    for (int i = 0; i < D; ++i) {
      auto r = mix(fmt::format("decode{}", i), l, 1);
      v.insert(v.end(), r.begin(), r.end());
    }
    return v;
  }
  std::vector<float> decode_logits_all() const {
    std::vector<float> v;
    for (int i = 0; i < D; ++i) {
      auto r = decode_logits(i);
      v.insert(v.end(), r.begin(), r.end());
    }
    return v;
  }
  std::vector<float> spec_logits(int j) const {
    return load_f32(path(fmt::format("spec{}_logits.bin", j)), (size_t)B * V);
  }
  std::vector<float> main_hidden() const { return load_f32(path("main_hidden.bin"), (size_t)mh_rows * n_target * dim); }
};

inline void rel_cos(const float* a, const float* b, size_t n, double& rel, double& cs) {
  double dot = 0, na = 0, nb = 0, nd = 0;
  for (size_t i = 0; i < n; ++i) {
    dot += (double)a[i] * b[i], na += (double)a[i] * a[i], nb += (double)b[i] * b[i];
    const double d = (double)a[i] - b[i];
    nd += d * d;
  }
  rel = std::sqrt(nd / (nb + 1e-300));
  cs = dot / std::sqrt(na * nb + 1e-300);
}

inline double quantile(std::vector<double> v, double q) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, (size_t)(q * (v.size() - 1) + 0.5))];
}

// x vs r: n rows of `row` floats, at depth `depth` below the first compared layer. Prints one line; returns pass.
inline bool cmp_rows(const std::string& what, const float* x, const float* r, int n, size_t row, const Tol& t, bool mix,
                     int depth) {
  std::vector<double> rels;
  double min_cos = 1, max_rel = 0;
  for (int i = 0; i < n; ++i) {
    double rel, cs;
    rel_cos(x + (size_t)i * row, r + (size_t)i * row, row, rel, cs);
    rels.push_back(rel), min_cos = std::min(min_cos, cs), max_rel = std::max(max_rel, rel);
  }
  const double med = quantile(rels, 0.5), p90 = quantile(rels, 0.9);
  const double bound = mix ? t.mix0 + t.mix_d * depth : t.rel0 + t.rel_d * depth;
  const bool ok = med <= bound && p90 <= t.p90_x * bound;
  std::string per;  // decode / verify calls: each position's rel (a failure confined to some steps shows which)
  if (n <= 8 && !mix)
    for (double v : rels) per += fmt::format(" {:.4f}", v);
  printf("  %-26s median rel %.5f  p90 %.5f  max %.4f  min cos %.6f  (bound %.3f)%s%s%s\n", what.c_str(), med, p90,
         max_rel, min_cos, bound, per.empty() ? "" : "  rows", per.c_str(), ok ? "" : "   <-- FAIL");
  return ok;
}

// logits rows (n positions of V)
inline bool cmp_logits(const std::string& what, const float* x, const float* r, int n, int V, const Tol& t) {
  double kl_sum = 0, kl_max = 0, min_cos = 1;
  int agree = 0;
  for (int i = 0; i < n; ++i) {
    const float* a = x + (size_t)i * V;
    const float* b = r + (size_t)i * V;
    double ma = -1e300, mb = -1e300;
    int ia = 0, ib = 0;
    for (int v = 0; v < V; ++v) {
      if (a[v] > ma) ma = a[v], ia = v;
      if (b[v] > mb) mb = b[v], ib = v;
    }
    double za = 0, zb = 0;
    for (int v = 0; v < V; ++v) za += std::exp(a[v] - ma), zb += std::exp(b[v] - mb);
    const double la = ma + std::log(za), lb = mb + std::log(zb);
    double kl = 0;
    for (int v = 0; v < V; ++v) {
      const double lpb = b[v] - lb, lpa = a[v] - la;
      kl += std::exp(lpb) * (lpb - lpa);
    }
    double rel, cs;
    rel_cos(a, b, V, rel, cs);
    kl_sum += kl, kl_max = std::max(kl_max, kl), min_cos = std::min(min_cos, cs), agree += ia == ib;
  }
  const double kl_mean = kl_sum / std::max(1, n), top1 = (double)agree / std::max(1, n);
  const bool ok = kl_mean < t.kl_mean && kl_max < t.kl_max && (n < 16 || top1 >= t.top1);
  printf("  %-26s %d pos: KL mean %.6f max %.6f  top-1 %d/%d  min cos %.6f%s\n", what.c_str(), n, kl_mean, kl_max,
         agree, n, min_cos, ok ? "" : "   <-- FAIL");
  return ok;
}

// One DSpark block: logits [B][V] and greedy tokens / confidence vs the reference's spec j. Position i's logits carry
// the Markov bias of the token drafted at i - 1, so after the first differing greedy token (a near tie decided the
// other way) the later positions legitimately differ: they are compared up to and including that position.
inline void cmp_spec(int j, const Ref& ref, const float* lg, const std::vector<int32_t>& toks,
                     const std::vector<float>& conf, std::vector<double>& coss) {
  const Json& s = ref.meta["spec"][(size_t)j];
  auto rl = ref.spec_logits(j);
  int same_tok = 0, upto = ref.B;
  double min_cos = 1, max_dconf = 0;
  for (int i = 0; i < ref.B; ++i) {
    if (i < upto) {
      double rel, cs;
      rel_cos(lg + (size_t)i * ref.V, rl.data() + (size_t)i * ref.V, ref.V, rel, cs);
      min_cos = std::min(min_cos, cs);
      coss.push_back(cs);
      max_dconf = std::max(max_dconf, std::fabs((double)conf[i] - s["conf"][(size_t)i].num()));
    }
    const bool same = toks[i] == (int32_t)s["out_ids"][(size_t)i + 1].i64();
    same_tok += same;
    if (!same && upto == ref.B) upto = i + 1;
  }
  printf(
      "  spec %d (pos %lld tok %lld): logits min cos %.6f over %d positions  greedy tokens %d/%d same  max |d conf| "
      "%.4f\n",
      j, (long long)s["pos"].i64(), (long long)s["tok"].i64(), min_cos, upto, same_tok, ref.B, max_dconf);
}

inline bool spec_verdict(const std::vector<double>& coss, const Tol& t) {
  if (coss.empty()) return true;
  const double med = quantile(coss, 0.5), mn = *std::min_element(coss.begin(), coss.end());
  const bool ok = med >= t.spec_cos && mn >= t.spec_min_cos;
  printf("  DSpark logits             %zu positions: median cos %.6f  min %.6f%s\n", coss.size(), med, mn,
         ok ? "" : "   <-- FAIL");
  return ok;
}

// ---------------------------------------------------------------------------------------------------------------------
// --dumps A B: B judged against A with the engine's tolerances (B plays the engine)

inline int compare_dumps(const std::string& da, const std::string& db, const Tol& t) {
  Ref a(da), b(db);
  XENO_CHECK(a.P == b.P && a.D == b.D && a.lo == b.lo && a.hi == b.hi && a.dim == b.dim && a.V == b.V &&
                 a.toks == b.toks && a.pos0 == b.pos0,
             "dump sets of different schedules");
  printf("%s (reference) vs %s: mutant '%s' / '%s', o_act_quant %d / %d, precise %d / %d\n", da.c_str(), db.c_str(),
         a.meta.get_str("mutant", "").c_str(), b.meta.get_str("mutant", "").c_str(),
         (int)a.meta["o_act_quant"].boolean(), (int)b.meta["o_act_quant"].boolean(), (int)a.meta["precise"].boolean(),
         (int)b.meta["precise"].boolean());
  bool ok = true;
  const size_t row = (size_t)a.hc * a.dim;
  for (int l = a.lo; l <= a.hi; ++l) {
    ok &= cmp_rows(fmt::format("prefill layer {}", l), b.layer("prefill", l, a.P).data(),
                   a.layer("prefill", l, a.P).data(), a.P, row, t, false, l - a.lo);
    ok &= cmp_rows(fmt::format("prefill mix {}", l), b.mix("prefill", l, a.P).data(), a.mix("prefill", l, a.P).data(),
                   a.P, a.hc, t, true, l - a.lo);
  }
  ok &= cmp_logits("prefill logits", b.prefill_logits().data(), a.prefill_logits().data(), a.P - a.pos0, a.V, t);
  if (a.D) {
    for (int l = a.lo; l <= a.hi; ++l) {
      ok &= cmp_rows(fmt::format("decode layer {}", l), b.decode_layers(l).data(), a.decode_layers(l).data(), a.D, row,
                     t, false, l - a.lo);
      ok &= cmp_rows(fmt::format("decode mix {}", l), b.decode_mixes(l).data(), a.decode_mixes(l).data(), a.D, a.hc, t,
                     true, l - a.lo);
    }
    ok &= cmp_logits("decode logits", b.decode_logits_all().data(), a.decode_logits_all().data(), a.D, a.V, t);
  }
  // the discrete decisions (information): indexer top-k sets and routed experts. Exact set comparisons are immune to
  // the continuous noise, so they localise a semantic difference to a layer (a wrong candidate mask, stale index
  // keys) where the residual stream cannot
  for (int l = a.lo; l <= a.hi; ++l) {
    std::string line;
    const std::string tk = a.path(fmt::format("prefill_topk{}.bin", l));
    if (file_exists(tk)) {
      line += fmt::format("  top-k overlap prefill {:.4f}",
                          set_overlap(load_i32(tk), load_i32(b.path(fmt::format("prefill_topk{}.bin", l))), a.P));
      double d = 0;
      for (int i = 0; i < a.D; ++i)
        d += set_overlap(load_i32(a.path(fmt::format("decode{}_topk{}.bin", i, l))),
                         load_i32(b.path(fmt::format("decode{}_topk{}.bin", i, l))), 1);
      line += fmt::format(" decode {:.4f}", a.D ? d / a.D : 1.0);
    }
    const double r = set_overlap(load_i32(a.path(fmt::format("prefill_route{}.bin", l))),
                                 load_i32(b.path(fmt::format("prefill_route{}.bin", l))), a.P);
    printf("  layer %d decisions (info): experts overlap %.4f%s\n", l, r, line.c_str());
  }
  if (a.mh_rows && b.mh_rows)
    cmp_rows("main hidden (info)", b.main_hidden().data(), a.main_hidden().data(), a.mh_rows,
             (size_t)a.n_target * a.dim, t, false, 0);
  std::vector<double> coss;
  for (int j = 0; j < std::min(a.nspec(), b.nspec()); ++j) {
    const Json& s = b.meta["spec"][(size_t)j];
    if (s["tok"].i64() != a.meta["spec"][(size_t)j]["tok"].i64()) {  // B's main model drafted from another token
      printf("  spec %d: input token %lld vs %lld (the main logits' top-1 differs): not comparable\n", j,
             (long long)s["tok"].i64(), (long long)a.meta["spec"][(size_t)j]["tok"].i64());
      continue;
    }
    std::vector<int32_t> tk;
    std::vector<float> cf;
    for (int i = 0; i < b.B; ++i)
      tk.push_back((int32_t)s["out_ids"][(size_t)i + 1].i64()), cf.push_back((float)s["conf"][(size_t)i].num());
    cmp_spec(j, a, b.spec_logits(j).data(), tk, cf, coss);
  }
  ok &= spec_verdict(coss, t);
  printf("%s\n", ok ? "MATCH" : "MISMATCH");
  return ok ? 0 : 1;
}

}  // namespace xeno::dsv41_ref
