// Decode attention partials (kernels/cpu/attn.h) on DSV4.1 window entries (mqa_partial, K = V, D 512). Needs AVX-512;
// the bf16 back-end needs the AMX brgemm (the target, or `sde64 -spr`).
//  * record layout: acc[D] at the record start (64-byte aligned with attn_rec_ld), m at [D], l at [D + 1];
//  * KV groups (AttnScratch::kv_group = G: one online-softmax rescale and one P·V brgemm with K = G·64 per G blocks of
//    64 entries) against the per-block path G = 1, on full and tail groups (n not a multiple of G·64): m bit-identical,
//    l rel ≤ 1e-5, acc and the normalised output within one bf16 rounding (2^-8) of the head's max. P is rounded to
//    bf16 against a different running max, so a dominant probability may round differently. The fp32 back-end
//    ignores G;
//  * every G against an fp64 softmax over the decoded rows, bound 2e-2 · max(1, q scale) (bf16 q and P);
//  * prints a hash of the G = 1 records (m, l, acc per head) to compare kernel builds with.
//   build/tests/test_attn_group      ends with "ATTN GROUP OK"
//   build/tests/test_attn_group one H n      a single mqa_partial (H heads, n entries) for instruction counts:
//                                            sde64 -spr -mix (TILELOADD / TILESTORED / TDPBF16PS)
#include <fmt/format.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

#include "core/common.h"
#include "kernels/cpu/attn.h"
#include "kernels/cpu/kv41.h"

using namespace xeno;

namespace {
struct Records {
  std::vector<float> buf;
  float* p = nullptr;
  void alloc(size_t n) {
    buf.assign(n + 16, NAN);
    p = (float*)(((uintptr_t)buf.data() + 63) & ~(uintptr_t)63);
  }
};

uint64_t fnv(uint64_t h, float v) {
  uint32_t u;
  memcpy(&u, &v, 4);
  for (int i = 0; i < 4; ++i) h = (h ^ ((u >> (8 * i)) & 0xff)) * 0x100000001b3ull;
  return h;
}

struct Case {
  int H, n, D;
  float qs;
};
}  // namespace

int main(int argc, char** argv) {
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.f, 1.f);
  if (argc == 4 && !strcmp(argv[1], "one")) {
    const int H = atoi(argv[2]), n = atoi(argv[3]), D = 512, ld = attn_rec_ld(D);
    std::vector<uint8_t> ebuf((size_t)n * 640);
    std::vector<const uint8_t*> ents;
    std::vector<float> x(D), q((size_t)H * D);
    for (auto& v : q) v = nd(rng);
    for (int j = 0; j < n; ++j) {
      for (auto& v : x) v = nd(rng);
      kv41w_pack_ref(x.data(), D, ebuf.data() + (size_t)j * 640);
      ents.push_back(ebuf.data() + (size_t)j * 640);
    }
    Records rec;
    rec.alloc((size_t)H * ld);
    AttnScratch scr;
    mqa_partial(q.data(), H, ents.data(), n, D, 1.f / std::sqrt((float)D), rec.p, ld, scr, false);
    fmt::print("one call: H {}, n {}, m[0] {:.6g}\n", H, n, attn_rec_m(rec.p, D));
    return 0;
  }
  bool ok = true;
  uint64_t hash = 0xcbf29ce484222325ull;
  int nrun = 0;
  std::vector<Case> cases;
  for (int H : {8, 64, 128})
    for (int n : {1, 63, 64, 65, 200, 256, 257, 777, 1031}) cases.push_back({H, n, 512, n % 2 ? 1.5f : 0.3f});
  double worst_ref = 0;
  double worst_acc = 0, worst_o = 0, worst_l = 0;
  for (const Case& cs : cases) {
    const int H = cs.H, n = cs.n, D = cs.D, ld = attn_rec_ld(D);
    std::vector<float> q((size_t)H * D);
    for (auto& v : q) v = nd(rng) * cs.qs;
    std::vector<float> krows((size_t)n * D), vrows((size_t)n * D);  // the entries as the kernels decode them
    // entries: a few with a large score late in the list, so the running max jumps inside a group
    auto hot = [&](int j) { return j > 0 && j % 97 == 0; };
    std::vector<uint8_t> ebuf;
    std::vector<const uint8_t*> ents;
    std::vector<float> x(D);
    {
      ebuf.resize((size_t)n * 640);
      for (int j = 0; j < n; ++j) {
        for (int i = 0; i < D; ++i) x[i] = nd(rng) + (hot(j) ? 0.5f * q[i] : 0.f);
        uint8_t* e = ebuf.data() + (size_t)j * 640;
        kv41w_pack_ref(x.data(), D, e);
        kv41w_unpack_ref(e, D, krows.data() + (size_t)j * D);
        ents.push_back(e);
      }
      vrows = krows;
    }
    const float scale = 1.f / std::sqrt((float)D);
    auto run = [&](int G, Records& rec) {
      rec.alloc((size_t)H * ld);
      AttnScratch scr;
      scr.kv_group = G;
      mqa_partial(q.data(), H, ents.data(), n, D, scale, rec.p, ld, scr, false);
    };
    Records r1;
    run(1, r1);
    ++nrun;
    for (int h = 0; h < H; ++h) {
      const float* r = r1.p + (size_t)h * ld;
      hash = fnv(fnv(hash, attn_rec_m(r, D)), attn_rec_l(r, D));
      for (int i = 0; i < D; ++i) hash = fnv(hash, r[i]);
    }
    // fp64 reference over the decoded rows (q unrounded: covers the bf16 back-end's q / P rounding)
    std::vector<double> oref((size_t)H * D);
    for (int h = 0; h < H; ++h) {
      std::vector<double> s(n), o(D, 0.0);
      double m = -INFINITY, l = 0;
      for (int j = 0; j < n; ++j) {
        double d = 0;
        for (int i = 0; i < D; ++i) d += (double)q[(size_t)h * D + i] * krows[(size_t)j * D + i];
        s[j] = d * scale;
        m = std::max(m, s[j]);
      }
      for (int j = 0; j < n; ++j) {
        const double p = std::exp(s[j] - m);
        l += p;
        for (int i = 0; i < D; ++i) o[i] += p * vrows[(size_t)j * D + i];
      }
      for (int i = 0; i < D; ++i) oref[(size_t)h * D + i] = o[i] / l;
    }
    auto ref_err = [&](const Records& rec) {
      for (int h = 0; h < H; ++h) {
        const float* r = rec.p + (size_t)h * ld;
        for (int i = 0; i < D; ++i)
          worst_ref =
              std::max(worst_ref, std::fabs(r[i] / attn_rec_l(r, D) - oref[(size_t)h * D + i]) / std::max(1.f, cs.qs));
      }
    };
    ref_err(r1);
    for (int G : {2, 3, 4, 16}) {
      Records rg;
      run(G, rg);
      ref_err(rg);
      for (int h = 0; h < H; ++h) {
        const float* a = r1.p + (size_t)h * ld;
        const float* b = rg.p + (size_t)h * ld;
        if (((uintptr_t)b & 63) != 0) ok = false;
        if (memcmp(&a[D], &b[D], 4)) {
          if (ok) fmt::print("H {} n {} G {} head {}: m {:.9g} != {:.9g} (G = 1)\n", H, n, G, h, b[D], a[D]);
          ok = false;
        }
        worst_l = std::max(worst_l, (double)std::fabs(b[D + 1] - a[D + 1]) / a[D + 1]);
        float amax = 0, omax = 0;
        for (int i = 0; i < D; ++i)
          amax = std::max(amax, std::fabs(a[i])), omax = std::max(omax, std::fabs(a[i] / a[D + 1]));
        for (int i = 0; i < D; ++i) {
          worst_acc = std::max(worst_acc, (double)std::fabs(b[i] - a[i]) / amax);
          worst_o = std::max(worst_o, (double)std::fabs(b[i] / b[D + 1] - a[i] / a[D + 1]) / omax);
        }
      }
    }
  }
  fmt::print(
      "attention partials: {} cases, G = 1 record hash {:016x}; fp64 reference max |o − ref| / max(1, q scale) "
      "{:.3g}\n",
      nrun, hash, worst_ref);
  if (!(worst_ref <= 2e-2)) ok = false;
  fmt::print("G ∈ {{2,3,4,16}} vs G = 1: max rel |Δl| {:.3g}, max |Δacc| / max|acc| {:.3g}, max |Δo| / max|o| {:.3g}\n",
             worst_l, worst_acc, worst_o);
  if (!(worst_l <= 1e-5 && worst_acc <= 0x1p-8 && worst_o <= 0x1p-8)) ok = false;
  fmt::print("{}\n", ok ? "ATTN GROUP OK" : "ATTN GROUP FAILED");
  return ok ? 0 : 1;
}
