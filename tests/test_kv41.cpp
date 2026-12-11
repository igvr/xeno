// DSV4.1 KV entries (kernels/cpu/kv41.h formats) on the AVX-512 kernels — needs AVX-512 (dev host / target / SDE):
//  * kv41w_pack / kv41c_pack == kv41w_pack_ref / kv41c_pack_ref bit for bit (entry bytes and quantised x; incl. e2m1
//    ties at the grid midpoints), every decoder (fp32 / bf16, window and compressed) == the scalar decode of the
//    reference entry;
//  * mqa_partial over one list of window + tagged compressed entries (attn.h), fp32 and (where the AMX
//    brgemm is available) bf16 back-ends, against a scalar softmax over the reference-decoded rows.
//   build/tests/test_kv41      ends with "KV41 OK"
#include <fmt/format.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "core/common.h"
#include "kernels/cpu/attn.h"
#include "kernels/cpu/kv41.h"
#include "kernels/cpu/ops.h"
using namespace xeno;

int main() {
  std::mt19937 rng(41);
  std::normal_distribution<float> nd(0.f, 1.f);
  const int D = 512;
  long bad_pack = 0, bad_cpack = 0, bad_dec = 0;
  // ---- packers / decoders
  for (int it = 0; it < 20000; ++it) {
    std::vector<float> x(D);
    const int mode = it % 6;
    const float sc = std::ldexp(1.f, (int)(rng() % 40) - 25);
    for (int i = 0; i < D; ++i) {
      float v = nd(rng) * sc;
      if (mode == 1) v = (rng() % 3 == 0) ? 0.f : v;                            // sparse, exact zeros
      if (mode == 2) v = std::ldexp((float)(int)(rng() % 33) - 16.f, -3) * sc;  // e4m3 / e2m1 rounding ties
      if (mode == 3) v = (rng() % 2 ? -0.f : 448.f * sc);                       // -0, saturation
      if (mode == 4) v *= (i % 32 == 0) ? 1e4f : 1.f;                           // one large value per block
      if (mode ==
          5) {  // kv41c e2m1 ties: group scale s0 (e4m3) from a ±6·s0 element, the rest on the grid / its midpoints
        static const float gm[15] = {0.f, .25f, .5f, .75f, 1.f, 1.25f, 1.5f, 1.75f,
                                     2.f, 2.5f, 3.f, 3.5f, 4.f, 5.f,   6.f};
        const float s0 = kv41::e4m3_value((uint8_t)(8 + (i / 16 * 37 + it) % 100));
        v = (rng() % 2 ? -1.f : 1.f) * s0 * (i % 16 == 0 ? 6.f : gm[rng() % 15]);
      }
      x[i] = v;
    }
    std::vector<float> a = x, b = x, u(D), ru(D);
    alignas(64) uint8_t ea[640], eb[640], ec[kKv41CompBytes];
    kv41w_pack(a.data(), D, ea);
    kv41w_pack_ref(b.data(), D, eb);
    if (memcmp(ea, eb, kKv41WinBytes) || memcmp(a.data(), b.data(), (size_t)D * 4)) {
      if (!bad_pack) fmt::print("kv41w_pack != kv41w_pack_ref (it {}, mode {})\n", it, mode);
      ++bad_pack;
    }
    kv41w_unpack_ref(eb, D, ru.data());
    kv41w_unpack(eb, D, u.data());
    bad_dec += memcmp(u.data(), ru.data(), (size_t)D * 4) != 0;
    alignas(64) uint16_t h[512];
    kv41w_unpack_bf16(eb, D, h);
    for (int i = 0; i < D; ++i) bad_dec += bf16_to_f32(h[i]) != ru[i];
    std::vector<float> cx = x, vx = x;
    alignas(64) uint8_t ev[kKv41CompBytes];
    kv41c_pack_ref(cx.data(), D, ec);
    kv41c_pack(vx.data(), D, ev);
    if (memcmp(ec, ev, kKv41CompBytes) || memcmp(cx.data(), vx.data(), (size_t)D * 4)) {
      if (!bad_cpack) fmt::print("kv41c_pack != kv41c_pack_ref (it {}, mode {})\n", it, mode);
      ++bad_cpack;
    }
    kv41c_unpack_ref(ec, D, ru.data());
    kv41c_unpack(ec, D, u.data());
    for (int i = 0; i < D; ++i) bad_dec += u[i] != ru[i] || ru[i] != cx[i];
    kv41c_unpack_bf16(ec, D, h);
    for (int i = 0; i < D; ++i) bad_dec += bf16_to_f32(h[i]) != ru[i];
  }
  fmt::print(
      "kv41 packers: {} (window) / {} (compressed) of 20000 vectorised entries differ from the scalar definition; "
      "decoders: {} values differ\n",
      bad_pack, bad_cpack, bad_dec);
  // ---- attention over a mixed list (window entries untagged, compressed entries tagged)
  bool ok_attn = true;
  for (int it = 0; it < 6; ++it) {
    const int H = it % 2 ? 64 : 8, nw = 1 + (int)(rng() % 128), nc = (int)(rng() % 600);
    std::vector<uint8_t> wbuf((size_t)nw * 640), cbuf((size_t)nc * kKv41CompBytes + 64);
    std::vector<const uint8_t*> ents;
    std::vector<float> rows;  // reference-decoded rows, same order
    std::vector<float> x(D), r(D);
    std::vector<uint8_t> is_comp(nw + nc, 0);  // interleaved, as the owner split may leave them
    std::fill(is_comp.begin() + nw, is_comp.end(), 1);
    std::shuffle(is_comp.begin(), is_comp.end(), rng);
    int kw = 0, kc = 0;
    for (int j = 0; j < nw + nc; ++j) {
      for (auto& v : x) v = nd(rng);
      if (is_comp[j]) {
        uint8_t* e = cbuf.data() + (size_t)kc++ * kKv41CompBytes;
        kv41c_pack_ref(x.data(), D, e);
        kv41c_unpack_ref(e, D, r.data());
        ents.push_back(kv41_comp_tag(e));
      } else {
        uint8_t* e = wbuf.data() + (size_t)kw++ * 640;
        kv41w_pack_ref(x.data(), D, e);
        kv41w_unpack_ref(e, D, r.data());
        ents.push_back(e);
      }
      rows.insert(rows.end(), r.begin(), r.end());
    }
    const int n = (int)ents.size();
    std::vector<float> q((size_t)H * D);
    for (auto& v : q) v = nd(rng) * 0.2f;
    const float scale = 1.f / std::sqrt((float)D);
    for (int fp32 = 1; fp32 >= 0; --fp32) {
      const int ld = attn_rec_ld(D);
      std::vector<float> buf((size_t)H * ld + 16);
      float* part = (float*)(((uintptr_t)buf.data() + 63) & ~(uintptr_t)63);  // bf16 back-end: records on cache lines
      AttnScratch scr;
      mqa_partial(q.data(), H, ents.data(), n, D, scale, part, ld, scr, fp32 != 0);
      double worst = 0;
      for (int hh = 0; hh < H; ++hh) {
        std::vector<double> s(n);
        double m = -INFINITY;
        for (int j = 0; j < n; ++j) {
          double d = 0;
          for (int i = 0; i < D; ++i) d += (double)q[(size_t)hh * D + i] * rows[(size_t)j * D + i];
          s[j] = d * scale;
          m = std::max(m, s[j]);
        }
        double l = 0;
        std::vector<double> o(D, 0.0);
        for (int j = 0; j < n; ++j) {
          const double p = std::exp(s[j] - m);
          l += p;
          for (int i = 0; i < D; ++i) o[i] += p * rows[(size_t)j * D + i];
        }
        const float* pp = part + (size_t)hh * ld;
        const double f = std::exp((double)attn_rec_m(pp, D) - m);
        for (int i = 0; i < D; ++i) worst = std::max(worst, std::fabs(pp[i] * f / (attn_rec_l(pp, D) * f) - o[i] / l));
      }
      // fp32: summation order only; bf16 back-end (AMX hosts): q and probabilities rounded to bf16
      const double tol = fp32 ? 1e-4 : 2e-2;
      if (!(worst <= tol)) {
        fmt::print("mqa_partial V41 ({}, H {}, {} entries): max |o − ref| {:.3g} > {:.3g}\n",
                   fp32 ? "fp32" : "bf16 when available", H, n, worst, tol);
        ok_attn = false;
      }
    }
  }
  const bool ok = !bad_pack && !bad_cpack && !bad_dec && ok_attn;
  fmt::print("{}\n", ok ? "KV41 OK" : "KV41 FAILED");
  return ok ? 0 : 1;
}
