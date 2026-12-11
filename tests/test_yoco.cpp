// DSV4.1 decoder row windows (model/dsv4_row_windows.h, Dsv4Options::Hooks::row_windows): a prefill runs the layers
// after the last kv source only on the rows its end needs. Checked against the every-row prefill (row_windows off) of
// the same model object, by everything a later step can read: the last row's logits, the complete state blob
// (state_export: every ring, the compressed caches, the index keys, the drafter's rings), a draft block's logits,
// teacher-forced decode steps after the prompt and the state after them.
//
// Part 1, exact kernels (judged bit for bit). A token's result does not depend on its step's rows on the decode path
// (test_step_size), so with chunks of <= kDecodeMaxT rows, and Hooks::row_window_min_rows = 1 (the row plan cuts such
// forwards too), both prefills compute every value they share from the same operations: any difference is a wrong row
// set, a stale window entry or a lost carry, not rounding. Shapes: spans of one chunk and of many, spans whose end
// falls inside the window reach of every layer, a snapshot cut 3 rows before the end (the engine's chat prefill), a
// snapshot restored and continued, a second turn after decode steps, a forward that is its own span, a span left
// unfinished and continued.
//
// Part 2, the prefill kernels (chunks of 64 ... 256 rows: AMX GEMMs, the expert-major MoE). With row windows the rows
// a layer runs arrive in other batches, never of fewer than row_window_min_rows = 32 rows (the plan widens them), so
// every value a later step reads still comes from the prefill kernels. Where those do not depend on the rows per
// call the result is the every-row prefill's bit for bit: measured first (the yardstick: the same prompt, every row,
// chunks from 32 rows to the chunk size), then required of the row plan when that yardstick is 0; otherwise (a
// configuration whose every-row prefill itself moves with the chunk size, e.g. a routed expert on the GPU below 32
// rows of a submit) the plan must stay within the yardstick.
//
// Part 3, the approximate mode (Dsv4Options::prefill_keep): runs, stays finite, is exactly the exact mode when the
// span is no longer than the kept rows, and its distance to the exact prefill is printed (not judged: a model
// property). Every case of parts 1-3 also checks the work actually skipped (Dsv4Model::row_stats) against the closed
// form.
//
// Part 4, the engine (its own spans: up to the snapshot cut, then to the end): greedy replies with the row windows on
// and off, a second turn that extends the cache, and a request cancelled inside its prefill: its retry continues the
// unfinished span (reused tokens > 0), a prompt that cannot continue it starts over; the replies are the fresh ones.
//
//   build/tests/test_yoco <pack> [--prefill-chunk N = 256] [--part model|engine] [--yard N,N,...] [--context N]
//                         [--load mmap|direct] [--ceepuq DIR --ceepuq-tables FILE --ceepuq-plan FILE] [--no-drafter]
//                         [test flags]
// --yard: the yardstick's chunk sizes (default: 3/4, 1/2 of the chunk, 64, 32, nudged so no last chunk is a smaller
// batch than a row plan makes). A real pack: --part model --prefill-chunk <the served chunk> with the server's
// --ceepuq* options. Test flags: tests/test_flags.h. Prints YOCO OK.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "core/check.h"
#include "kernels/cpu/gemv.h"
#include "model/dsv4.h"
#include "platform/numa.h"
#include "runtime/engine.h"
#include "test_flags.h"

using namespace xeno;

namespace {
struct Out {
  std::vector<float> end;               // the prompt's last-row logits
  std::vector<std::vector<float>> dec;  // logits of the decode steps after it
  std::vector<float> draft;             // a draft block's logits after the prompt
  std::vector<uint8_t> st0, st1;        // state after the prompt / after the decode steps
  uint64_t fed = 0, run = 0, kv = 0;    // row_stats of the prefill
};
struct Case {
  std::vector<int> cuts;  // span ends (ascending; the last is the prompt length)
  int chunk;
  bool spans;  // announce the spans (prefill_span); false: every forward is its own
};

double maxdiff(const std::vector<float>& a, const std::vector<float>& b) {
  double md = 0;
  if (a.size() != b.size()) return 1e30;
  for (size_t i = 0; i < a.size(); ++i) {
    const double x = std::fabs((double)a[i] - (double)b[i]);
    if (x != x) return 1e30;
    md = std::max(md, x);
  }
  return md;
}
size_t bytediff(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
  if (a.size() != b.size()) return (size_t)-1;
  size_t n = 0;
  for (size_t i = 0; i < a.size(); ++i) n += a[i] != b[i];
  return n;
}
double stddev(const std::vector<float>& a) {
  double s = 0, s2 = 0;
  for (float v : a) s += v, s2 += (double)v * v;
  const double m = s / a.size();
  return std::sqrt(std::max(0.0, s2 / a.size() - m * m));
}
int argmax(const std::vector<float>& a) { return (int)(std::max_element(a.begin(), a.end()) - a.begin()); }

void state(Dsv4Model& M, int pos, std::vector<uint8_t>& b) {
  b.assign(M.state_size(pos), 0);
  M.state_export(pos, b.data());
}

// the engine's prefill loop over the case's spans, then a draft and G teacher-forced decode steps
Out run(Dsv4Model& M, const std::vector<int32_t>& p, const std::vector<int32_t>& gen, const Case& cs,
        bool* mid_incomplete = nullptr) {
  const int V = M.vocab(), P = cs.cuts.back();
  Out o;
  o.end.assign(V, 0.f);
  uint64_t f0, r0, k0;
  M.reset();
  M.row_stats(&f0, &r0, &k0);
  int pos = 0;
  for (int end : cs.cuts) {
    if (cs.spans) M.prefill_span(pos, end, end == P ? 1 : 0);
    while (pos < end) {
      const int n = std::min(cs.chunk, end - pos);
      const bool last = pos + n == P;
      M.forward(p.data() + pos, n, pos, last ? o.end.data() : nullptr, 1);
      if (M.has_drafter()) M.drafter_ingest(pos, n);
      pos += n;
      if (mid_incomplete && pos < end && !M.state_complete()) *mid_incomplete = true;
    }
    XENO_CHECK(M.state_complete(), "state incomplete at the end of a span");
  }
  M.row_stats(&o.fed, &o.run, &o.kv);
  o.fed -= f0, o.run -= r0, o.kv -= k0;
  state(M, P, o.st0);
  if (M.has_drafter()) {
    M.draft_keep_logits = true;
    DraftResult d = M.draft(argmax(o.end), P - 1, 0.f, 1);
    o.draft = std::move(d.logits);
  }
  for (size_t i = 0; i < gen.size(); ++i) {
    o.dec.emplace_back(V);
    M.forward(&gen[i], 1, P + (int)i, o.dec.back().data(), 1);
    if (M.has_drafter()) M.drafter_ingest(P + (int)i, 1);
  }
  state(M, P + (int)gen.size(), o.st1);
  return o;
}

struct Cmp {
  double end = 0, dec = 0, draft = 0;
  size_t st0 = 0, st1 = 0;
  int flips = 0;  // decode steps (and the prompt's end) whose argmax differs
  bool exact() const { return end == 0 && dec == 0 && draft == 0 && st0 == 0 && st1 == 0; }
};
Cmp compare(const Out& a, const Out& b) {
  Cmp c;
  c.end = maxdiff(a.end, b.end);
  c.flips += argmax(a.end) != argmax(b.end);
  for (size_t i = 0; i < a.dec.size(); ++i) {
    c.dec = std::max(c.dec, maxdiff(a.dec[i], b.dec[i]));
    c.flips += argmax(a.dec[i]) != argmax(b.dec[i]);
  }
  c.draft = maxdiff(a.draft, b.draft);
  c.st0 = bytediff(a.st0, b.st0);
  c.st1 = bytediff(a.st1, b.st1);
  return c;
}

// token-layers the plan runs whole for the case (Dsv4Model plan_rows, written out again; keep = 0: exact mode).
// The logits are read from the last row of the last span only.
uint64_t expect_run(const Case& cs, int n_layers, int dec0, int W, int min_t, long keep = 0) {
  uint64_t run = 0;
  int begin = 0;
  const int P = cs.cuts.back();
  for (int end : cs.cuts) {
    for (int pos = begin; pos < end;) {
      const int T = std::min(cs.chunk, end - pos);
      const int64_t P0 = cs.spans ? begin : pos, P1 = cs.spans ? end : pos + T, ra = P1 - (pos + T);
      const int64_t N = keep > 0 && P1 - P0 > std::max<long>(keep, W) ? std::max<long>(keep, W) : INT64_MAX / 4;
      const int64_t e_last = P1 == P ? 1 : 0;
      for (int l = 0; l < n_layers; ++l) {
        int64_t no = T;
        if (l >= dec0 && T >= min_t) {
          const int last = n_layers - 1;
          const int64_t ek = std::max<int64_t>(e_last, 1) + (int64_t)(W - 1) * (last - l + 1),
                        e = l == last ? e_last : ek - (W - 1);
          no = std::clamp<int64_t>(std::min(N, e) - ra, 0, T);
          int64_t nk = l == dec0 ? T : std::clamp<int64_t>(std::min(N, ek) - ra, 0, T);
          if (nk > 0 && nk < min_t) nk = min_t;
          if (no > 0 && no < min_t) no = std::min<int64_t>(min_t, nk);
          if (nk > no && nk - no < min_t) no = nk;
        }
        run += (uint64_t)no;
      }
      pos += T;
    }
    begin = end;
  }
  return run;
}

std::string name(const Case& cs) {
  std::string s = "P";
  for (size_t i = 0; i < cs.cuts.size(); ++i)
    s += (i ? "+" : " ") + std::to_string(cs.cuts[i] - (i ? cs.cuts[i - 1] : 0));
  return s + " chunk " + std::to_string(cs.chunk) + (cs.spans ? " spans" : " no span");
}
Dsv4Options::Hooks* g_hooks =
    nullptr;  // the hooks of the model under test (model part: M's; engine part: the engine's)

bool model_part(const EngineOptions& eo, int C, const std::vector<int>& yard_chunks) {
  Dsv4Options o;
  o.gpu_experts = eo.gpu_experts;
  o.hooks = eo.hooks;
  o.max_seq = eo.max_seq;
  o.max_chunk = C;
  o.ceepuq_dir = eo.ceepuq_dir;
  o.ceepuq_tables = eo.ceepuq_tables;
  o.ceepuq_plan = eo.ceepuq_plan;
  o.drafter = eo.drafter;
  Pack pack(eo.pack_dir, eo.load, dsv4_ceepuq_pack_skip(o));
  ThreadPool pool(topology());
  Dsv4Model M(pack, pool, o);
  g_hooks = &M.hooks();
  const Dsv4Config& c = M.config();
  const int dec0 = M.decoder_first_layer(), nl = c.n_layers, W = c.window;
  if (dec0 < 0) {
    printf("this model has no decoder row windows (DSV4.1 with every layer from the last kv source up)\n");
    return true;
  }
  const int reach = 1 + (W - 1) * (nl - 1 - dec0);  // rows of a span's end that layer dec0 runs
  printf("decoder layers %d-%d, window %d: a span's last %d rows run layer %d, 1 runs layer %d\n", dec0, nl - 1, W,
         reach, dec0, nl - 1);
  const int far = reach + W + 40;  // a span longer than every layer's reach
  const int P2 = far + 700;
  XENO_CHECK(P2 + 16 < M.max_seq() && far + 37 + reach / 2 + 16 < M.max_seq(), "max_seq {}: the test's prompts need {}",
             M.max_seq(), std::max(P2, far + 37 + reach / 2) + 16);
  std::mt19937 r(11);
  std::vector<int32_t> p((size_t)std::max(P2, far + 37 + reach / 2) + 400), gen(12);
  for (auto& t : p) t = 1000 + r() % 100000;
  for (auto& t : gen) t = 1000 + r() % 100000;
  bool ok = true;
  auto pair = [&](const Case& cs, bool* mid = nullptr) {
    g_hooks->row_windows = 0;
    Out off = run(M, p, gen, cs);
    g_hooks->row_windows = 1;
    Out on = run(M, p, gen, cs, mid);
    const Cmp d = compare(on, off);
    return std::tuple<Cmp, Out, Out>(d, std::move(on), std::move(off));
  };

  // ---- Part 1: exact kernels
  printf("Part 1: decode-path chunks (row_window_min_rows 1), judged bit for bit\n");
  g_hooks->row_window_min_rows = 1;
  M.set_prefill_keep(0);
  const std::vector<Case> exact = {
      {{100}, kDecodeMaxT, true},  // shorter than a window: only the last layer has rows to leave
      {{W + 1}, kDecodeMaxT, true},
      {{reach - 5}, kDecodeMaxT, true},                   // the reach of dec0 ends inside the first chunk
      {{far}, kDecodeMaxT, true},                         // early chunks run no decoder layer at all
      {{far + 333}, 13, true},                            // a chunk size that divides nothing
      {{far}, kDecodeMaxT, false},                        // no span: each forward its own (the last layer's rows)
      {{far - 3, far}, kDecodeMaxT, true},                // the engine's chat prefill: a cut 3 rows before the end
      {{200, 200 + far}, kDecodeMaxT, true},              // a second span that starts from a whole state
      {{far, far + 37, far + 37 + reach / 2}, 16, true},  // three spans, the last shorter than dec0's reach
  };
  for (const Case& cs : exact) {
    bool mid = false;
    auto [d, on, off] = pair(cs, &mid);
    const uint64_t want = expect_run(cs, nl, dec0, W, 1);
    const bool work = on.run == want && off.run == off.fed && on.fed == off.fed;
    // a span that leaves rows to its later forwards must say so in between
    const bool said = !cs.spans || on.run == on.fed || mid || cs.cuts.back() <= cs.chunk;
    const bool good = d.exact() && work && said;
    ok &= good;
    printf(
        "  %-34s run %6llu / %6llu token-layers (expected %6llu), kv-only %5llu | logits %g, decode %g, draft %g, "
        "state "
        "bytes %zu / %zu%s%s%s\n",
        name(cs).c_str(), (unsigned long long)on.run, (unsigned long long)on.fed, (unsigned long long)want,
        (unsigned long long)on.kv, d.end, d.dec, d.draft, d.st0, d.st1, d.exact() ? "" : "  DIFFERS",
        work ? "" : "  WORK?", said ? "" : "  state_complete() never false");
  }
  {  // the snapshot at a span's end is the every-row state too: restore it and feed another tail
    const int k = far - 3, P = far + 20;
    std::vector<int32_t> tail(p.begin() + far, p.begin() + far + (P - k));
    std::vector<float> la(M.vocab()), lb(M.vocab());
    auto feed = [&](bool yoco, std::vector<float>& lg, std::vector<uint8_t>& sb, std::vector<uint8_t>& sk) {
      g_hooks->row_windows = yoco;
      M.reset();
      M.prefill_span(0, k, 0);
      for (int pos = 0; pos < k;) {
        const int n = std::min<int>(kDecodeMaxT, k - pos);
        M.forward(p.data() + pos, n, pos, nullptr, 0);
        if (M.has_drafter()) M.drafter_ingest(pos, n);
        pos += n;
      }
      state(M, k, sk);  // a span that reads no logits leaves a whole state as well
      M.snapshot_save(k);
      M.prefill_span(k, far);
      M.forward(p.data() + k, far - k, k, lg.data(), 1);
      if (M.has_drafter()) M.drafter_ingest(k, far - k);
      for (int i = 0; i < 5; ++i) {
        M.forward(&gen[i], 1, far + i, lg.data(), 1);
        if (M.has_drafter()) M.drafter_ingest(far + i, 1);
      }
      XENO_CHECK(M.snapshot_restore(k), "snapshot_restore({})", k);
      M.prefill_span(k, P);
      for (int pos = k; pos < P;) {
        const int n = std::min<int>(kDecodeMaxT, P - pos);
        M.forward(tail.data() + (pos - k), n, pos, pos + n == P ? lg.data() : nullptr, 1);
        if (M.has_drafter()) M.drafter_ingest(pos, n);
        pos += n;
      }
      state(M, P, sb);
    };
    std::vector<uint8_t> sa, sb, ka, kb;
    feed(false, lb, sb, kb);
    feed(true, la, sa, ka);
    const double md = maxdiff(la, lb);
    const size_t bd = bytediff(sa, sb), kd = bytediff(ka, kb);
    ok &= md == 0 && bd == 0 && kd == 0;
    printf("  snapshot at %d (state bytes %zu), decode, restore, another tail to %d: logits %g, state bytes %zu%s\n", k,
           kd, P, md, bd, md == 0 && bd == 0 && kd == 0 ? "" : "  DIFFERS");
  }
  {  // a span left unfinished (a cancelled request) and continued to a later end: the state of feeding that prompt
     // whole; a span that would end earlier is refused (span_continues), the forwards before it left it rows
    const int stop = (far / 2 / kDecodeMaxT) * kDecodeMaxT, P = far + 90;
    auto feed = [&](bool yoco, std::vector<float>& lg, std::vector<uint8_t>& sb, bool* refused) {
      g_hooks->row_windows = yoco;
      M.reset();
      M.prefill_span(0, far);
      int pos = 0;
      for (; pos < stop;) {
        M.forward(p.data() + pos, kDecodeMaxT, pos, nullptr, 0);
        if (M.has_drafter()) M.drafter_ingest(pos, kDecodeMaxT);
        pos += kDecodeMaxT;
      }
      if (refused) *refused = !M.state_complete() && !M.span_continues(pos, far - 50, 1) && M.span_continues(pos, P, 1);
      M.prefill_span(pos, P);
      for (; pos < P;) {
        const int n = std::min<int>(kDecodeMaxT, P - pos);
        M.forward(p.data() + pos, n, pos, pos + n == P ? lg.data() : nullptr, 1);
        if (M.has_drafter()) M.drafter_ingest(pos, n);
        pos += n;
      }
      state(M, P, sb);
    };
    std::vector<float> la(M.vocab()), lb(M.vocab());
    std::vector<uint8_t> sa, sb;
    bool refused = false;
    feed(false, lb, sb, nullptr);
    feed(true, la, sa, &refused);
    const double md = maxdiff(la, lb);
    const size_t bd = bytediff(sa, sb);
    ok &= md == 0 && bd == 0 && refused;
    printf("  span to %d stopped at %d, continued to %d: logits %g, state bytes %zu; an earlier end %s%s\n", far, stop,
           P, md, bd, refused ? "is refused" : "is NOT refused", md == 0 && bd == 0 && refused ? "" : "  FAIL");
  }

  // ---- Part 2: the prefill kernels
  printf("Part 2: prefill-path chunks of up to %d (default row_window_min_rows), against the chunking yardstick\n", C);
  const int MT = Dsv4Options::Hooks{}.row_window_min_rows;  // the default (RowWindows::kYocoMinT)
  g_hooks->row_window_min_rows = MT;
  const int C2 = std::max(MT, C * 3 / 4), C3 = std::max(MT, std::min(100, C / 2)), C4 = std::max(MT, C / 4);
  double yard = 0;
  int yard_flips = 0;
  {  // the yardstick: every-row prefills that differ only in their chunk size, over the batch sizes a row plan uses
     // (row_window_min_rows = 32 rows ... the chunk). 0 when no kernel of the configuration depends on the rows per
     // call: the CPU's, and the GPU's for an expert every row uses; not for routed experts on the GPU (one that gets
     // fewer than GpuMoe::kBigTok rows of a submit takes other kernels)
    g_hooks->row_windows = 0;
    const Out a = run(M, p, gen, {{P2}, C, true});
    std::string sizes;
    // sizes whose last chunk is no smaller batch than a row plan makes (a last chunk of <= kDecodeMaxT rows takes
    // the decode path, one of < 32 the GPU's GEMV kernels: the yardstick would measure those, not the chunk size)
    std::vector<int> ys = {C2, C3, 2 * MT, MT};
    for (int& cc : ys)
      while (cc < C && P2 % cc && P2 % cc < MT) ++cc;
    if (!yard_chunks.empty()) ys = yard_chunks;  // --yard: other chunk sizes, as given
    for (int cc : ys) {
      const Cmp d = compare(a, run(M, p, gen, {{P2}, cc, true}));
      yard = std::max({yard, d.end, d.dec});
      yard_flips = std::max(yard_flips, d.flips);
      char b[64];
      snprintf(b, sizeof b, "%s%d: %.3g", sizes.empty() ? "" : ", ", cc, std::max(d.end, d.dec));
      sizes += b;
    }
    printf(
        "  yardstick (every row, chunk %d against chunk %s): logits move by up to %.3g (std of the logits %.3g), %d of "
        "%zu argmax flips%s\n",
        C, sizes.c_str(), yard, stddev(a.end), yard_flips, gen.size() + 1,
        yard == 0 ? ": the row plan must match bit for bit" : ": the row plan must stay within it");
  }
  const std::vector<Case> pre = {
      {{P2}, C, true},  {{P2}, C3, true},        {{P2}, C4, true},
      {{P2}, C, false}, {{P2 - 3, P2}, C, true}, {{300, P2}, std::max(MT, C / 2), true},
  };
  for (const Case& cs : pre) {
    auto [d, on, off] = pair(cs);
    const uint64_t want = expect_run(cs, nl, dec0, W, MT);
    const double md = std::max(d.end, d.dec);
    // kernels that do not depend on the rows per call: the every-row prefill's bits; else its rounding class (the
    // plan changes the batch of a few layers, the yardstick's small chunk that of every layer)
    const bool same = yard == 0 ? d.exact() : md <= 1.5 * yard && d.flips <= yard_flips + 1;
    const bool good = on.run == want && same;
    ok &= good;
    printf(
        "  %-34s run %6llu / %6llu token-layers (%.0f %%; expected %6llu) | logits %.3g, decode %.3g, draft %.3g, "
        "state "
        "bytes %zu / %zu, %d argmax flips%s\n",
        name(cs).c_str(), (unsigned long long)on.run, (unsigned long long)on.fed,
        100.0 * (double)on.run / (double)on.fed, (unsigned long long)want, d.end, d.dec, d.draft, d.st0, d.st1, d.flips,
        good ? "" : "  FAIL");
  }

  // ---- Part 3: the approximate mode
  printf("Part 3: prefill_keep (approximate; distances printed, not judged)\n");
  {
    g_hooks->row_windows = 1;
    const Case cs{{P2}, C, true};
    M.set_prefill_keep(0);
    const Out ex = run(M, p, gen, cs);
    M.set_prefill_keep((int)P2 + 5);  // the span is not longer than the kept rows: nothing is cut
    const Out same = run(M, p, gen, cs);
    const bool id = compare(same, ex).exact() && same.run == ex.run;
    ok &= id;
    printf("  keep %d >= the span: %s the exact mode\n", P2 + 5, id ? "identical to" : "DIFFERS from");
    for (long keep : {140L, 256L, (long)W}) {
      M.set_prefill_keep((int)keep);
      const Out ap = run(M, p, gen, cs);
      const Cmp d = compare(ap, ex);
      const uint64_t want = expect_run(cs, nl, dec0, W, 32, keep);
      bool fin = true;
      for (float v : ap.end) fin &= std::isfinite(v);
      for (const auto& x : ap.dec)
        for (float v : x) fin &= std::isfinite(v);
      const bool good = fin && ap.run == want;
      ok &= good;
      printf(
          "  keep %4ld: run %6llu / %6llu token-layers (%.0f %%; expected %6llu) | vs exact: logits %.3g (std %.3g), "
          "decode "
          "%.3g, %d of %zu argmax flips%s\n",
          keep, (unsigned long long)ap.run, (unsigned long long)ap.fed, 100.0 * (double)ap.run / (double)ap.fed,
          (unsigned long long)want, d.end, stddev(ex.end), d.dec, d.flips, gen.size() + 1, good ? "" : "  FAIL");
    }
    M.set_prefill_keep(0);
  }
  return ok;
}

// ---- Part 4: the engine
struct Reply {
  std::vector<int32_t> toks;
  GenStats st;
};
Reply ask(Engine& e, const std::vector<int32_t>& prompt, int snapshot_at, int chunk,
          const std::atomic<bool>* cancel = nullptr) {
  GenRequest rq;
  rq.prompt = prompt;
  rq.snapshot_at = snapshot_at;
  rq.max_tokens = 16;
  rq.sampling.temperature = 0;
  rq.chunk = chunk;
  rq.cancel = cancel;
  Reply r;
  r.st = e.generate(rq, [&](const std::string&, int32_t t) {
    if (t >= 0) r.toks.push_back(t);
    return true;
  });
  XENO_CHECK(r.st.error.empty(), "{}", r.st.error);
  return r;
}

bool engine_part(EngineOptions eo, int C) {
  printf("Part 4: the engine (spans to the snapshot cut and to the end; chunks of %d)\n", C);
  eo.max_chunk = C;
  eo.park_gb = 0;
  bool ok = true;
  {  // the engine's --prefill-keep is the model's setting
    EngineOptions ek = eo;
    ek.prefill_keep = 140;
    Engine k(ek);
    const bool reached = k.model().prefill_keep() == 140;
    ok &= reached;
    printf("  --prefill-keep 140: the model keeps %d rows%s\n", k.model().prefill_keep(), reached ? "" : "  FAIL");
  }
  Engine e(eo);
  g_hooks = &e.model().dsv4()->hooks();
  Dsv4Config c;
  {  // the pack's model shape (a mapping of its own: the engine does not show its pack)
    Pack pk(eo.pack_dir, LoadMode::Mmap);
    c = Dsv4Config::from_hf(pk.config()["hf_config"]);
  }
  int dec0 = -1;
  for (int l = 0; l < c.n_layers; ++l)
    if (c.is_kv_source(l)) dec0 = l;
  const int reach = 1 + (c.window - 1) * (c.n_layers - 1 - dec0), P = reach + c.window + 740;
  std::mt19937 r(23);
  std::vector<int32_t> p((size_t)P), more(40), other(300);
  for (auto* v : {&p, &more, &other})
    for (auto& t : *v) t = 1000 + r() % 100000;
  // a first turn, and a second that extends the cache: on and off
  std::vector<int32_t> ref1, ref2;
  {  // times of this pack's shapes, for orientation only (two warm runs each, alternating; the first run is not timed)
    double t[2] = {1e30, 1e30};
    ask(e, p, P - 3, C);
    for (int i = 0; i < 4; ++i) {
      g_hooks->row_windows = i & 1;
      e.reset_cache();
      t[i & 1] = std::min(t[i & 1], ask(e, p, P - 3, C).st.prefill_s);
    }
    printf(
        "  prefill of %d tokens: %.3f s every row, %.3f s with row windows (%.2fx on this pack: %d of its %d layers "
        "are "
        "after the last kv source)\n",
        P, t[0], t[1], t[0] / t[1], c.n_layers - 1 - dec0, c.n_layers);
  }
  for (int yoco : {0, 1}) {
    g_hooks->row_windows = yoco;
    e.reset_cache();
    const Reply a = ask(e, p, P - 3, C);
    std::vector<int32_t> p2 = p;
    p2.insert(p2.end(), a.toks.begin(), a.toks.end());
    p2.insert(p2.end(), more.begin(), more.end());
    const Reply b = ask(e, p2, (int)p2.size() - 3, C);
    if (!yoco)
      ref1 = a.toks, ref2 = b.toks;
    else {
      const bool same = a.toks == ref1 && b.toks == ref2;
      ok &= same && b.st.reused_tokens > 0;
      printf("  first turn of %d tokens, second turn (%d reused): replies %s the every-row engine's\n", P,
             b.st.reused_tokens, same ? "identical to" : "DIFFER from");
    }
  }
  // cancelled inside the prefill: at about half of the time the prefill took
  g_hooks->row_windows = 1;
  e.reset_cache();
  const Reply whole = ask(e, p, P - 3, C);
  std::vector<int32_t> shorter(p.begin(),
                               p.begin() + P - 400);  // extends a prefix cut in the middle, ends earlier than its span
  std::vector<int32_t> fork(p.begin(), p.begin() + P / 3);  // leaves the prefix
  fork.insert(fork.end(), other.begin(), other.end());
  e.reset_cache();
  const Reply ref_short = ask(e, shorter, -1, C);
  e.reset_cache();
  const Reply ref_fork = ask(e, fork, -1, C);
  int hit = 0;
  for (int kind = 0; kind < 3; ++kind) {
    Reply cut;
    for (double frac : {0.5, 0.35, 0.65}) {  // (a cancel that lands outside the prefill is tried again)
      e.reset_cache();
      std::atomic<bool> stop{false};
      std::thread t([&] {
        std::this_thread::sleep_for(std::chrono::duration<double>(whole.st.prefill_s * frac));
        stop.store(true);
      });
      cut = ask(e, p, P - 3, C, &stop);
      t.join();
      if (cut.st.cancelled && cut.toks.empty()) break;
    }
    if (!(cut.st.cancelled && cut.toks.empty())) {
      printf("  no cancel landed inside the prefill (%.3f s): not judged\n", whole.st.prefill_s);
      continue;
    }
    const Reply next = kind == 0 ? ask(e, p, P - 3, C) : kind == 1 ? ask(e, shorter, -1, C) : ask(e, fork, -1, C);
    const std::vector<int32_t>& want = kind == 0 ? whole.toks : kind == 1 ? ref_short.toks : ref_fork.toks;
    // the retry continues the span (some of the prompt reused); the two others cannot and start over
    const bool reuse_ok = kind == 0 ? next.st.reused_tokens > 0 : next.st.reused_tokens == 0;
    const bool good = next.toks == want && reuse_ok;
    ok &= good;
    hit += kind == 0 && next.st.reused_tokens > 0;
    printf("  cancelled in the prefill, then %s: %d of %d prompt tokens reused, reply %s%s\n",
           kind == 0   ? "the same request"
           : kind == 1 ? "a prompt that ends before the span did"
                       : "a prompt that leaves the prefix",
           next.st.reused_tokens, next.st.prompt_tokens, next.toks == want ? "identical" : "DIFFERS",
           good ? "" : "  FAIL");
  }
  (void)hit;
  return ok;
}
}  // namespace

int main(int argc, char** argv) {
  const TestFlags flags = take_test_flags(argc, argv);
  XENO_CHECK(
      argc >= 2,
      "usage: test_yoco <pack> [--prefill-chunk N] [--part model|engine] [--yard N,N,...] "
      "[--context N] [--load mmap|direct] [--ceepuq DIR --ceepuq-tables FILE --ceepuq-plan FILE] [--no-drafter]");
  place_process_start();
  EngineOptions o;
  flags.apply(o);
  o.pack_dir = argv[1];
  o.load = LoadMode::Mmap;
  o.max_seq = 4096;
  int chunk = 256;
  std::string part;
  std::vector<int> yard;
  for (int i = 2; i < argc; ++i) {
    const std::string s = argv[i];
    auto next = [&] {
      XENO_CHECK(i + 1 < argc, "{} needs a value", s);
      return std::string(argv[++i]);
    };
    if (s == "--prefill-chunk")
      chunk = std::stoi(next());
    else if (s == "--part")
      part = next();
    else if (s == "--yard") {
      const std::string v = next();
      for (const char* q = v.c_str(); *q;) {
        char* end;
        yard.push_back(std::max(1, (int)strtol(q, &end, 10)));
        q = *end ? end + 1 : end;
      }
    } else if (s == "--ceepuq")
      o.ceepuq_dir = next();
    else if (s == "--ceepuq-tables")
      o.ceepuq_tables = next();
    else if (s == "--ceepuq-plan")
      o.ceepuq_plan = next();
    else if (s == "--context")
      o.max_seq = std::stoi(next());
    else if (s == "--load")
      o.load = next() == "direct" ? LoadMode::Direct : LoadMode::Mmap;
    else if (s == "--no-drafter")
      o.drafter = false;
    else
      fatal("test_yoco: unknown argument {}", s);
  }
  bool ok = true;
  if (part != "engine") ok &= model_part(o, chunk, yard);
  if (part != "model") ok &= engine_part(o, std::min(chunk, 64));
  printf("%s\n", ok ? "YOCO OK" : "YOCO MISMATCH");
  return ok ? 0 : 1;
}
