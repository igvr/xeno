// The indexer's key cache (grouped layout) and its scoring kernels (VNNI int8; bf16 brgemm on AMX) against float64,
// the sliding rope window against the full table, top-k selection against a stable sort, exp512 against libm.
//   build/tests/test_kv      ends with "KV OK"
#include <fmt/format.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#include "core/common.h"
#include "kernels/cpu/brgemm.h"
#include "kernels/cpu/index_bf16.h"
#include "kernels/cpu/ops.h"
using namespace xeno;
int main() {
  std::mt19937 rng(1);
  std::normal_distribution<float> nd(0.f, 1.f);
  bool ok = true;
  // VNNI indexer scoring vs float64 reference on the grouped cache
  {
    const int IH = 64, ID = 128, NE = 77;  // partial last group
    const int NG = (NE + kIdxGroup - 1) / kIdxGroup;
    std::vector<uint8_t> grp((size_t)NG * kIdxGroupBytes, 0);
    std::vector<float> kref((size_t)NE * ID), q((size_t)IH * ID), wts(IH), sq(IH * 4);
    std::vector<int8_t> q8((size_t)IH * ID);
    std::vector<int32_t> qs(IH * 4);
    for (int j = 0; j < NE; ++j) {
      float* x = kref.data() + (size_t)j * ID;
      for (int i = 0; i < ID; ++i) x[i] = nd(rng) * std::ldexp(1.f, (int)(rng() % 9) - 4);
      idx_store_grouped(x, ID, grp.data() + (size_t)(j / kIdxGroup) * kIdxGroupBytes, j % kIdxGroup);
      std::vector<float> back(ID);
      idx_load_grouped(grp.data() + (size_t)(j / kIdxGroup) * kIdxGroupBytes, j % kIdxGroup, ID, back.data());
      for (int i = 0; i < ID; ++i) ok &= back[i] == x[i];
    }
    for (int h = 0; h < IH; ++h) {
      for (int i = 0; i < ID; ++i) q[(size_t)h * ID + i] = nd(rng);
      fp4_quant_sim(q.data() + (size_t)h * ID, ID, 32);
      fp4_to_i8(q.data() + (size_t)h * ID, ID, q8.data() + (size_t)h * ID, sq.data() + h * 4, qs.data() + h * 4);
      wts[h] = 0.1f + 0.01f * h;
    }
    std::vector<float> out((size_t)NG * kIdxGroup);
    idx_scores_vnni(q8.data(), sq.data(), qs.data(), wts.data(), IH, grp.data(), 0, NG, out.data());
    double maxrel = 0;
    for (int j = 0; j < NE; ++j) {
      double ref = 0;
      for (int h = 0; h < IH; ++h) {
        double d = 0;
        for (int i = 0; i < ID; ++i) d += (double)q[(size_t)h * ID + i] * kref[(size_t)j * ID + i];
        if (d > 0) ref += d * wts[h];
      }
      maxrel = std::max(maxrel, std::fabs(out[j] - ref) / std::max(1e-6, std::fabs(ref)));
    }
    fmt::print("indexer VNNI scores: max rel err {:.2e}\n", maxrel);
    ok &= maxrel < 1e-5;
    // bf16 brgemm path (AMX): packed key blocks + bf16 queries, 3 tokens per call (same query
    // repeated, different weights), entries past NE zero-padded
    if (brgemm_available()) {
      const int nblk = (NG + 3) / 4, TB = 3;
      std::vector<uint16_t> kp((size_t)nblk * kIdxKeyBlkElems), qa((size_t)TB * IH * ID);
      idx_pack_keys_bf16(grp.data(), 0, NG, nblk, kp.data());
      std::vector<float> qrep((size_t)TB * IH * ID), w3((size_t)TB * IH);
      for (int t = 0; t < TB; ++t)
        for (int h = 0; h < IH; ++h) {
          memcpy(qrep.data() + ((size_t)t * IH + h) * ID, q.data() + (size_t)h * ID, ID * 4);
          w3[(size_t)t * IH + h] = wts[h] * (float)(t + 1);
        }
      idx_queries_bf16(qrep.data(), TB * IH, qa.data());
      std::vector<float> sc3((size_t)TB * nblk * kIdxKeyBlk), cb((size_t)TB * IH * kIdxKeyBlk);
      bool okb = true;
      for (int k = 0; k < nblk; ++k)
        okb &= idx_scores_bf16(qa.data(), TB, IH, kp.data() + (size_t)k * kIdxKeyBlkElems, w3.data(),
                               sc3.data() + (size_t)k * kIdxKeyBlk, (int64_t)nblk * kIdxKeyBlk, cb.data());
      double mr = 0, pad = 0;
      for (int t = 0; t < TB; ++t)
        for (int j = 0; j < nblk * kIdxKeyBlk; ++j) {
          const float v = sc3[(size_t)t * nblk * kIdxKeyBlk + j];
          if (j >= NE) {
            pad = std::max(pad, (double)std::fabs(v));
            continue;
          }
          double ref = 0;
          for (int h = 0; h < IH; ++h) {
            double d = 0;
            for (int i = 0; i < ID; ++i) d += (double)q[(size_t)h * ID + i] * kref[(size_t)j * ID + i];
            if (d > 0) ref += d * wts[h] * (t + 1);
          }
          mr = std::max(mr, std::fabs(v - ref) / std::max(1e-6, std::fabs(ref)));
        }
      fmt::print("indexer bf16 (AMX brgemm) scores: max rel err {:.2e}, padding {:.1e}\n", mr, pad);
      ok &= okb && mr < 1e-5 && pad == 0;
    }
  }
  // sliding rope window == full table (DSV4 YaRN parameters), across window moves forwards and backwards
  {
    const int dim = 64;
    const int64_t maxp = 70000;
    std::vector<float> full = rope_table(dim, maxp, 160000, 65536, 16, 32, 1);
    RopeWindow rw;
    rw.init(dim, 160000, 65536, 16, 32, 1, 4096);
    std::mt19937 rng(7);
    int64_t pos = 0, bad = 0;
    for (int it = 0; it < 4000; ++it) {
      int T = 1 + (int)(rng() % 512);
      if (rng() % 50 == 0) pos = rng() % (maxp - 1024);  // snapshot restore / new request
      if (pos + T + 8 > maxp) pos = 0;
      rw.ensure(pos - 256, pos + T + 8);
      for (int64_t p = std::max<int64_t>(0, pos - 255); p < pos + T + 8; p += 7)
        bad += memcmp(rw.at(p), full.data() + (size_t)p * dim, dim * 4) != 0;
      pos += T;
    }
    fmt::print("rope window vs table: {} mismatching positions (window {:.1f} MB, table {:.1f} MB)\n", bad,
               rw.bytes() / 1e6, full.size() * 4 / 1e6);
    ok &= bad == 0;
  }
  // top-k selection == full sort by (score desc, index asc), with many ties
  {
    std::mt19937 rng(11);
    int bad = 0;
    for (int it = 0; it < 300; ++it) {
      const int n = 1 + (int)(rng() % 20000), k = 1 + (int)(rng() % std::min(n, it % 3 ? 600 : 20000));
      std::vector<float> v(n);
      for (auto& x : v) x = (float)(rng() % (it % 2 ? 50 : 1000000)) * 0.01f;
      std::vector<int32_t> ref(n), got(k);
      std::iota(ref.begin(), ref.end(), 0);
      std::stable_sort(ref.begin(), ref.end(), [&](int32_t a, int32_t b) { return v[a] > v[b]; });
      topk_indices(v.data(), n, k, got.data());
      bad += memcmp(ref.data(), got.data(), (size_t)k * 4) != 0;
    }
    fmt::print("top-k vs stable sort: {} mismatches\n", bad);
    ok &= bad == 0;
  }
  // vector exp vs libm
  {
    double maxrel = 0;
    for (int i = 0; i < 200000; ++i) {
      alignas(64) float x[16], y[16];
      for (int k = 0; k < 16; ++k) x[k] = -87.f + 97.f * (float)(i * 16 + k) / (200000.f * 16);
      _mm512_store_ps(y, exp512(_mm512_load_ps(x)));
      for (int k = 0; k < 16; ++k)
        maxrel = std::max(maxrel, std::fabs((double)y[k] - std::exp((double)x[k])) / std::exp((double)x[k]));
    }
    fmt::print("exp512: max rel err {:.2e} on [-87, 10]\n", maxrel);
    ok &= maxrel < 5e-7;
  }
  fmt::print("{}\n", ok ? "KV OK" : "KV FAIL");
  return ok ? 0 : 1;
}
