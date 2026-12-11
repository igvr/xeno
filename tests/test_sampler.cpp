// Sampler vs the straightforward reference implementation (sort every candidate, walk the sorted list):
// greedy argmax and the categorical draws must be identical, the kept set of min-p / top-k / top-p identical except
// for a boundary element whose inclusion hinges on 2-ulp exp differences, probabilities within 4e-7 relative.
// Also Kept::p / draw / draw_residual against the dense probabilities, and the time of a verify row on the pool.
//   build/tests/test_sampler [vocab = 248320] [--verbose]      ends with "SAMPLER OK" (--verbose: times per shape)
#include <fmt/format.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <unordered_map>

#include "core/common.h"
#include "kernels/cpu/vocab.h"
#include "platform/threadpool.h"
#include "runtime/sampler.h"
using namespace xeno;

namespace {
// ---- the reference: every candidate sorted, the sorted list walked
class RefSampler {
 public:
  explicit RefSampler(const SamplerParams& p) : p_(p), rng_(p.seed ? p.seed : 1) {}
  int32_t sample(float* logits, int vocab, const std::vector<int32_t>& history) {
    if (p_.temperature <= 0.f) {
      apply_penalties(logits, vocab, history);
      return (int32_t)(std::max_element(logits, logits + vocab) - logits);
    }
    std::vector<float> pr;
    probs(logits, vocab, history, pr);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    double r = u(rng_), acc = 0;
    int32_t last = 0;
    for (int i = 0; i < vocab; ++i) {
      if (pr[i] <= 0.f) continue;
      acc += pr[i];
      last = i;
      if (acc >= r) return i;
    }
    return last;
  }
  void probs(float* logits, int vocab, const std::vector<int32_t>& history, std::vector<float>& out) {
    apply_penalties(logits, vocab, history);
    out.assign(vocab, 0.f);
    if (p_.temperature <= 0.f) {
      int best = (int)(std::max_element(logits, logits + vocab) - logits);
      out[best] = 1.f;
      return;
    }
    float inv_t = 1.f / p_.temperature;
    float mx = *std::max_element(logits, logits + vocab);
    buf_.clear();
    double sum = 0;
    for (int i = 0; i < vocab; ++i) {
      float e = std::exp((logits[i] - mx) * inv_t);
      buf_.push_back({e, i});
      sum += e;
    }
    float pmax = 1.f / (float)sum;
    if (p_.min_p > 0.f) {
      float thr = p_.min_p * pmax * (float)sum;
      buf_.erase(std::remove_if(buf_.begin(), buf_.end(), [&](auto& x) { return x.first < thr; }), buf_.end());
    }
    bool need_sort = p_.top_k > 0 || p_.top_p < 1.f;
    if (need_sort) {
      size_t k = p_.top_k > 0 ? std::min<size_t>(p_.top_k, buf_.size()) : buf_.size();
      std::partial_sort(buf_.begin(), buf_.begin() + k, buf_.end(), [](auto& a, auto& b) { return a.first > b.first; });
      buf_.resize(k);
      if (p_.top_p < 1.f) {
        double tot = 0;
        for (auto& x : buf_) tot += x.first;
        double acc = 0;
        size_t keep = buf_.size();
        for (size_t i = 0; i < buf_.size(); ++i) {
          acc += buf_[i].first;
          if (acc >= p_.top_p * tot) {
            keep = i + 1;
            break;
          }
        }
        buf_.resize(keep);
      }
    }
    double tot = 0;
    for (auto& x : buf_) tot += x.first;
    for (auto& x : buf_) out[x.second] = (float)(x.first / tot);
  }
  std::mt19937_64& rng() { return rng_; }

 private:
  void apply_penalties(float* logits, int vocab, const std::vector<int32_t>& history) {
    if (p_.repetition_penalty == 1.f && p_.presence_penalty == 0.f && p_.frequency_penalty == 0.f) return;
    std::unordered_map<int32_t, int> cnt;
    for (int32_t t : history)
      if (t >= 0 && t < vocab) cnt[t]++;
    for (auto& [t, c] : cnt) {
      float& l = logits[t];
      if (p_.repetition_penalty != 1.f) l = l > 0 ? l / p_.repetition_penalty : l * p_.repetition_penalty;
      l -= p_.presence_penalty + p_.frequency_penalty * c;
    }
  }
  SamplerParams p_;
  std::mt19937_64 rng_;
  std::vector<std::pair<float, int32_t>> buf_;
};

struct Shape {
  const char* name;
  std::vector<float> l;
};
}  // namespace

int main(int argc, char** argv) {
  bool verbose = false;
  int V = 248320;
  for (int i = 1; i < argc; ++i)
    if (!strcmp(argv[i], "--verbose"))
      verbose = true;
    else
      V = atoi(argv[i]);
  std::mt19937 r(7);
  std::normal_distribution<float> nd(0, 1);
  std::vector<Shape> shapes;
  auto mk = [&](const char* name, auto&& f) {
    Shape s{name, std::vector<float>(V)};
    for (int i = 0; i < V; ++i) s.l[i] = f(i);
    shapes.push_back(std::move(s));
  };
  mk("peaked", [&](int i) {
    float x = nd(r) * 3;
    return i == 1234 ? 25.f : i == 77 ? 22.f : i == 9000 ? 21.5f : x;
  });
  mk("flat", [&](int) { return nd(r) * 0.01f; });
  mk("ties", [&](int i) { return (float)(i % 7); });
  mk("two-scale", [&](int i) { return i < 500 ? 10.f + nd(r) : nd(r) * 2; });
  mk("wide", [&](int) { return nd(r) * 6; });
  mk("neg-inf", [&](int i) { return i % 3 ? -INFINITY : nd(r); });
  std::vector<int32_t> hist(3000);
  for (auto& t : hist) t = r() % V;
  // clang-format off
  struct P { const char* name; SamplerParams p; } ps[] = {
      {"greedy", [] { SamplerParams p; p.temperature = 0; return p; }()},
      {"t1", [] { SamplerParams p; p.temperature = 1; return p; }()},
      {"t0.6 p0.95", [] { SamplerParams p; p.temperature = 0.6f; p.top_p = 0.95f; return p; }()},
      {"t0.7 p0.8", [] { SamplerParams p; p.temperature = 0.7f; p.top_p = 0.8f; return p; }()},
      {"t1 p0.5", [] { SamplerParams p; p.temperature = 1.f; p.top_p = 0.5f; return p; }()},
      {"t1 k20", [] { SamplerParams p; p.temperature = 1.f; p.top_k = 20; return p; }()},
      {"t1 k1", [] { SamplerParams p; p.temperature = 1.f; p.top_k = 1; return p; }()},
      {"t0.8 k40 p0.9", [] { SamplerParams p; p.temperature = 0.8f; p.top_k = 40; p.top_p = 0.9f; return p; }()},
      {"t1 k100000 p0.99", [] { SamplerParams p; p.temperature = 1.f; p.top_k = 100000; p.top_p = 0.99f; return p; }()},
      {"t1 minp0.05", [] { SamplerParams p; p.temperature = 1.f; p.min_p = 0.05f; return p; }()},
      {"t0.7 minp0.1 p0.9", [] { SamplerParams p; p.temperature = 0.7f; p.min_p = 0.1f; p.top_p = 0.9f; return p; }()},
      {"t0.6 p0.95 rep1.1", [] { SamplerParams p; p.temperature = 0.6f; p.top_p = 0.95f; p.repetition_penalty = 1.1f;
                                 p.presence_penalty = 0.2f; p.frequency_penalty = 0.1f; return p; }()},
      {"t2 p0.999", [] { SamplerParams p; p.temperature = 2.f; p.top_p = 0.999f; return p; }()},
  };
  // clang-format on
  bool ok = true;
  ThreadPool pool(topology());  // mode 1: the vocabulary passes on the pool (the engine's way)
  for (int mode = 0; mode < 2; ++mode) {
    fmt::print("-- {} ({} threads)\n", mode ? "pool" : "serial", mode ? pool.nthreads() : 1);
    for (auto& pp : ps) {
      double tref = 0, tnew = 0;
      int boundary = 0, draws_diff = 0;
      for (auto& sh : shapes) {
        SamplerParams p = pp.p;
        p.seed = 42;
        RefSampler a(p);
        Sampler b(p);
        if (mode) b.set_pool(&pool);
        std::vector<float> la = sh.l, lb = sh.l, pa, pb;
        {  // warm-up: the engine reuses its buffers, so the timed call must not page-fault a fresh 1 MB output
          std::vector<float> l0 = sh.l, l1 = sh.l;
          a.probs(l0.data(), V, hist, pa);
          b.probs(l1.data(), V, hist, pb);
        }
        // the sampler under test is timed first, right after its warm-up: in the engine a call follows a pool job
        // within microseconds, so the workers are spinning (a reference call takes long enough for them to sleep)
        double t0 = now_sec();
        b.probs(lb.data(), V, hist, pb);
        const double dnew = now_sec() - t0;
        t0 = now_sec();
        a.probs(la.data(), V, hist, pa);
        const double dref = now_sec() - t0;
        tref += dref;
        tnew += dnew;
        // kept sets
        int ka = 0, kb = 0, mism = 0, mism_idx = -1;
        double maxrel = 0;
        for (int i = 0; i < V; ++i) {
          ka += pa[i] > 0;
          kb += pb[i] > 0;
          if ((pa[i] > 0) != (pb[i] > 0)) {
            ++mism;
            mism_idx = i;
          } else if (pa[i] > 0)
            maxrel = std::max(maxrel, std::fabs((double)pa[i] - pb[i]) / std::max(pa[i], pb[i]));
        }
        bool shape_ok = true;
        bool sets_equal = mism == 0;
        if (mism) {
          // tolerated: elements at the cut-off (probability at the smallest kept one: ties, or exp rounding moving the
          // boundary element) — any other difference is a semantic error
          float mina = 1.f, minb = 1.f;
          for (int i = 0; i < V; ++i) {
            if (pa[i] > 0) mina = std::min(mina, pa[i]);
            if (pb[i] > 0) minb = std::min(minb, pb[i]);
          }
          bool bnd = ka == kb;
          for (int i = 0; i < V && bnd; ++i)
            if ((pa[i] > 0) != (pb[i] > 0)) bnd = std::max(pa[i], pb[i]) <= std::max(mina, minb) * (1 + 1e-5);
          if (bnd)
            ++boundary;
          else
            shape_ok = false;
        }
        if (maxrel > 4e-7) shape_ok = false;
        // greedy argmax exact
        if (p.temperature <= 0.f) {
          std::vector<float> l1 = sh.l, l2 = sh.l;
          if (a.sample(l1.data(), V, hist) != b.sample(l2.data(), V, hist)) shape_ok = false;
        } else if (sets_equal) {
          // draws with the same seed: identical except when r lands within exp rounding of a cumulative boundary
          for (int d = 0; d < 100; ++d) {
            std::vector<float> l1 = sh.l, l2 = sh.l;
            if (a.sample(l1.data(), V, hist) != b.sample(l2.data(), V, hist)) ++draws_diff;
          }
        }
        if (verbose)
          fmt::print("      {:<10} ref {:7.3f} new {:7.3f} ms  kept {}/{}\n", sh.name, dref * 1e3, dnew * 1e3, ka, kb);
        if (!shape_ok) {
          fmt::print("FAIL {} / {}: kept {} vs {}, mismatches {} (idx {}), max rel {:.2e}\n", pp.name, sh.name, ka, kb,
                     mism, mism_idx, maxrel);
          ok = false;
        }
      }
      if (draws_diff > 3) {
        fmt::print("FAIL {}: {} of {} draws differ\n", pp.name, draws_diff, 100 * shapes.size());
        ok = false;
      }
      fmt::print("  {:<20} ref {:7.3f} ms  new {:7.3f} ms  ({:5.1f}x)  boundary diffs {}  draw diffs {}\n", pp.name,
                 tref * 1e3 / shapes.size(), tnew * 1e3 / shapes.size(), tref / std::max(tnew, 1e-9), boundary,
                 draws_diff);
    }
  }
  // the drafters' confidence: exp_shift_sum (the mass of a slice without writing it, VocabPar::local_max_sum) must
  // be the double exp_shift_inplace returns for the same slice (same exp, same accumulation order), and the online
  // log-sum-exp over slices (VocabPar::total_at's rescale by exp(local max - global max)) must match the one-pass sum
  {
    std::mt19937_64 rng(11);
    std::normal_distribution<float> nd(0.f, 3.f);
    bool kok = true;
    double worst = 0;
    for (int n : {1, 15, 16, 17, 1000, 4099}) {
      std::vector<float> x(n), y;
      for (float& v : x) v = nd(rng);
      y = x;
      const float mx = max_f32(x.data(), n);
      const double a = exp_shift_sum(x.data(), n, mx, 0.7f), b = exp_shift_inplace(y.data(), n, mx, 0.7f);
      kok &= a == b;
      // two slices, each at its own max, rescaled to the global max
      const int h = std::max(1, n / 3);
      const float m0 = max_f32(x.data(), h), m1 = n > h ? max_f32(x.data() + h, n - h) : mx;
      const double s0 = exp_shift_sum(x.data(), h, m0, 1.f),
                   s1 = n > h ? exp_shift_sum(x.data() + h, n - h, m1, 1.f) : 0.0;
      const double online = s0 * std::exp((double)m0 - mx) + s1 * std::exp((double)m1 - mx),
                   direct = exp_shift_sum(x.data(), n, mx, 1.f);
      worst = std::max(worst, std::fabs(online - direct) / direct);
    }
    kok &= worst < 1e-6;
    fmt::print(
        "  exp_shift_sum == exp_shift_inplace's sum: {}; online log-sum-exp over slices vs one pass: rel {:.1e}  {}\n",
        kok ? "yes" : "NO", worst, kok ? "ok" : "FAIL");
    ok &= kok;
  }
  // The kept set (Sampler::kept, what sample() and speculative verification read): Kept::p(i) against the written-out
  // probabilities (probs(), checked against the reference above) at every i; draw() against a scalar cumulative scan
  // of those for the same uniform; draw_residual against the scalar residual draw (the same values, summed in another
  // order — the same token except within rounding of a cumulative boundary). Then a verify row's sampler time on the
  // pool, the dense way (probs + the residual's three scalar passes over the vocabulary) against the kept set's (kept
  // + draw_residual), for an accepted and a rejected row.
  {
    std::mt19937_64 rng(5);
    std::uniform_real_distribution<double> u01(0, 1);
    bool kok = true;
    long draws = 0, rdiff = 0, ddiff = 0;
    double t_old_acc = 0, t_new_acc = 0, t_old_rej = 0, t_new_rej = 0;
    int nt = 0;
    for (auto& pp : ps) {
      if (pp.p.temperature <= 0.f) continue;
      for (auto& sh : shapes) {
        Sampler a(pp.p), b(pp.p);
        a.set_pool(&pool);
        b.set_pool(&pool);
        // the drafter's row: weights of perturbed logits (unnormalised) and the normalised row the dense way reads
        std::vector<float> qw(V), qn(V);
        for (int i = 0; i < V; ++i)
          qw[i] = std::isfinite(sh.l[i]) ? std::exp(std::min(0.f, (sh.l[i] - 30.f) * 0.5f + 0.3f * nd(r))) : 0.f;
        double qt = 0;
        for (float x : qw) qt += x;
        for (int i = 0; i < V; ++i) qn[i] = (float)((double)qw[i] / qt);
        std::vector<float> la = sh.l, lb = sh.l, pa;
        a.probs(la.data(), V, hist, pa);
        Sampler::Kept k;
        b.kept(lb.data(), V, hist, k);
        for (int i = 0; i < V && kok; ++i)
          if (k.p(i) != pa[i]) {
            fmt::print("FAIL kept {} / {}: p({}) {:.9g} vs probs {:.9g}\n", pp.name, sh.name, i, k.p(i), pa[i]);
            kok = false;
          }
        int32_t dtok = 0;  // a kept token as the draft
        for (int i = 0; i < V; ++i)
          if (pa[i] > pa[dtok]) dtok = i;
        for (int rep = 0; rep < 200; ++rep) {
          const double u = u01(rng);
          // categorical draw: the first index whose cumulative probability reaches u (sample()'s scan, serially)
          double acc = 0;
          int32_t ref = -1, last = 0;
          for (int i = 0; i < V && ref < 0; ++i)
            if (pa[i] > 0) {
              acc += pa[i];
              last = i;
              if (acc >= u) ref = i;
            }
          if (ref < 0) ref = last;
          ddiff += b.draw(k, u) != ref;
          // the scalar residual max(0, p - q) (q: the drafter row / a point mass, alternately)
          const bool row = rep & 1;
          std::vector<float> res = pa;
          if (row)
            for (int i = 0; i < V; ++i) res[i] = std::max(0.f, res[i] - qn[i]);
          else
            res[dtok] = std::max(0.f, res[dtok] - 0.5f);
          double sum = 0;
          for (float x : res) sum += x;
          double a2 = 0;
          int32_t rr = V - 1;
          for (int i = 0; i < V; ++i) {
            a2 += res[i];
            if (a2 >= u * sum) {
              rr = i;
              break;
            }
          }
          if (sum <= 0) continue;  // nothing left (a one-token kept set at its draft): never drawn from
          const int32_t nr = b.draw_residual(k, row ? qw.data() : nullptr, qt, dtok, 0.5f, u);
          rdiff += nr != rr;
          ++draws;
        }
        // timing, one verify row: accepted (probs + p[d] | kept + p(d)), rejected (+ the residual draw)
        auto told = [&](bool rej) {
          std::vector<float> l = sh.l, p;
          const double t0 = now_sec();
          a.probs(l.data(), V, hist, p);
          volatile float pd = p[dtok];
          (void)pd;
          if (rej) {
            for (int i = 0; i < V; ++i) p[i] = std::max(0.f, p[i] - qn[i]);
            double sum = 0;
            for (float x : p) sum += x;
            double a2 = 0;
            volatile int nx = V - 1;
            for (int i = 0; i < V; ++i) {
              a2 += p[i];
              if (a2 >= 0.5 * sum) {
                nx = i;
                break;
              }
            }
            (void)nx;
          }
          return now_sec() - t0;
        };
        auto tnew = [&](bool rej) {
          std::vector<float> l = sh.l;
          const double t0 = now_sec();
          b.kept(l.data(), V, hist, k);
          volatile float pd = k.p(dtok);
          (void)pd;
          if (rej) {
            volatile int nx = b.draw_residual(k, qw.data(), qt, dtok, 0.5f, 0.5);
            (void)nx;
          }
          return now_sec() - t0;
        };
        told(true), tnew(true);  // warm-up
        t_new_acc += tnew(false), t_old_acc += told(false), t_new_rej += tnew(true), t_old_rej += told(true);
        ++nt;
      }
    }
    kok &= ddiff == 0 && rdiff * 200 <= draws;  // draw: same token; residual: < 0.5 % (rounding at a boundary)
    fmt::print(
        "  Kept::p == probs(): {}; draw() vs probs + scan: {} of {} differ; draw_residual vs the scalar residual: {} "
        "of {} differ\n",
        kok ? "yes" : "NO", ddiff, draws, rdiff, draws);
    fmt::print(
        "  verify row on the pool (mean over {} cases): accepted dense {:.3f} ms kept {:.3f} ms; rejected dense {:.3f} "
        "ms kept {:.3f} ms  {}\n",
        nt, t_old_acc * 1e3 / nt, t_new_acc * 1e3 / nt, t_old_rej * 1e3 / nt, t_new_rej * 1e3 / nt,
        kok ? "ok" : "FAIL");
    ok &= kok;
  }
  fmt::print("{}\n", ok ? "SAMPLER OK" : "SAMPLER FAIL");
  return ok ? 0 : 1;
}
