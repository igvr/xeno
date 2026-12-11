// Correctness of the CPU GEMV kernels of the panel formats (F4, E8S, BF16, F32; the GGUF types: test_gguf_quants)
// against a float64 reference, the fp8 decode tables, AVX-512 / AMX / scalar fp8 GEMVs bit for bit, act_prepare_cols.
//   build/tests/test_gemv [--threads N --nodes LIST]      ends with "ALL OK"
#include <fmt/format.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

#include "kernels/cpu/e8_decode.h"
#include "kernels/cpu/gemm_amx.h"
#include "kernels/cpu/gemv.h"
#include "test_flags.h"

using namespace xeno;

struct TestMat {
  std::vector<uint8_t> buf;
  PackedMat m;
};

static TestMat make(WFmt fmt, int64_t N, int64_t K, std::mt19937& rng) {
  TestMat t;
  t.buf.resize(packed_bytes(fmt, N, K) + 64);
  uint8_t* dst = (uint8_t*)(((uintptr_t)t.buf.data() + 63) & ~uintptr_t(63));
  std::normal_distribution<float> nd(0.f, 0.02f);
  std::uniform_int_distribution<int> u8(0, 255);
  if (fmt == WFmt::F4) {
    std::vector<uint8_t> codes(N * K / 2), sc(N * K / 32);
    for (auto& c : codes) c = (uint8_t)u8(rng);
    for (auto& s : sc) s = (uint8_t)(118 + u8(rng) % 8);
    pack_f4(dst, codes.data(), sc.data(), N, K);
  } else if (fmt == WFmt::E8S) {  // 32x32 e8m0 blocks (DSV4.1); every 7th block all zero with an out-of-range scale
    std::vector<uint8_t> w(N * K);
    for (auto& b : w) {
      do b = (uint8_t)u8(rng);
      while ((b & 0x7f) == 0x7f);
    }
    const int64_t nbc = ceil_div<int64_t>(K, 32);
    std::vector<uint8_t> bs(ceil_div<int64_t>(N, 32) * nbc);
    for (size_t i = 0; i < bs.size(); ++i) {
      bs[i] = (uint8_t)(117 + u8(rng) % 8);
      if (i % 7 == 3) {
        bs[i] = 0;
        for (int64_t r = (int64_t)(i / nbc) * 32; r < std::min<int64_t>(N, (int64_t)(i / nbc) * 32 + 32); ++r)
          for (int64_t k = (int64_t)(i % nbc) * 32; k < std::min<int64_t>(K, (int64_t)(i % nbc) * 32 + 32); ++k)
            w[r * K + k] = (r & 1) << 7;
      }
    }
    pack_e8s(dst, w.data(), bs.data(), N, K, 32, 32);
  } else if (fmt == WFmt::BF16) {
    std::vector<uint16_t> w(N * K);
    for (auto& x : w) x = f32_to_bf16(nd(rng));
    pack_bf16(dst, w.data(), N, K);
  } else {
    std::vector<float> w(N * K);
    for (auto& x : w) x = nd(rng);
    pack_f32(dst, w.data(), N, K);
  }
  t.m.fmt = fmt;
  t.m.N = N;
  t.m.K = K;
  t.m.Np = round_up<int64_t>(N, 16);
  t.m.Kp = round_up<int64_t>(K, 128);
  t.m.data = dst;
  t.m.bytes = packed_bytes(fmt, N, K);
  return t;
}

static bool check(WFmt fmt, int64_t N, int64_t K, int M, std::mt19937& rng) {
  TestMat t = make(fmt, N, K, rng);
  std::vector<float> x(M * K);
  std::normal_distribution<float> nd(0.f, 1.f);
  for (auto& v : x) v = nd(rng);
  std::vector<uint8_t> scratch(act_scratch_bytes(M, K) + 64);
  Act a;
  act_bind(a, (void*)(((uintptr_t)scratch.data() + 63) & ~uintptr_t(63)), M, K);
  act_prepare(a, x.data(), K, fmt);
  std::vector<float> y(M * N, -1.f), yr(M * N);
  gemv(t.m, a, y.data(), N, 0, t.m.npanels());
  gemv_ref(t.m, a, yr.data(), N);
  double maxrel = 0, num = 0, den = 0;
  for (int64_t i = 0; i < M * N; ++i) {
    double d = y[i] - yr[i];
    num += d * d;
    den += (double)yr[i] * yr[i];
  }
  maxrel = std::sqrt(num / (den + 1e-30));
  bool ok = maxrel < 2e-5;
  fmt::print("  {:<4} N={:<5} K={:<5} M={}  rel_err={:.3g} {}\n", wfmt_name(fmt), N, K, M, maxrel, ok ? "ok" : "FAIL");
  return ok;
}

// FP8 decode (e8_decode.h): the byte tables are the e4m3 values, the affine maps equal the tables on every code they
// claim, and the test byte flags exactly the 18 codes they do not (±0, 14 denormals, 2 NaN).
static bool check_e8_decode() {
  bool ok = true;
  for (int v = 0; v < 128; ++v) {
    const uint16_t ref = f32_to_bf16(fp8e4m3_to_f32((uint8_t)v));
    ok &= kE8Bytes.hi[v] == (ref >> 8) && kE8Bytes.lo[v] == (ref & 0xff);
  }
  int odd = 0, bad = 0;
  for (int code = 0; code < 256; ++code) {
    const bool want_odd = ((code >> 3) & 15) == 0 || (code & 0x7f) == 0x7f;
    for (int scaled = 0; scaled < 2; ++scaled) {  // sub-block scale 2^0 / 2^-6
      const __m512i w = _mm512_set1_epi8((char)code), delta = e8s_delta((uint8_t)(scaled ? 121 : 127));
      __m512i fa, fb, ta, tb, pa, pb;
      const bool is_odd = e8_any_odd(e8_pairs_fast(w, delta, fa, fb));
      e8_pairs_tables(w, delta, ta, tb), e8_pairs(w, delta, pa, pb);
      alignas(64) uint16_t f[32], t[32], q[32];
      _mm512_store_si512((void*)f, fa), _mm512_store_si512((void*)t, ta), _mm512_store_si512((void*)q, pa);
      uint16_t ref = f32_to_bf16(fp8e4m3_to_f32((uint8_t)code));
      if (scaled && (ref & 0x7fff)) ref = (uint16_t)(ref + ((121 - 127) << 7));  // × 2^-6, zeros stay zeros
      bad += is_odd != want_odd;
      bad += t[0] != ref || t[1] != ref || q[0] != ref;  // tables / the dispatching decode: every code
      bad += !want_odd && (f[0] != ref || f[1] != ref);  // affine: the codes it covers
      bad += _mm512_cmpneq_epi16_mask(fb, fa) != 0 || _mm512_cmpneq_epi16_mask(tb, ta) != 0;
      odd += is_odd && !scaled;
    }
  }
  ok &= bad == 0 && odd == 18;
  fmt::print("  fp8 decode: tables == e4m3 values, affine maps == tables on the {} codes they cover, {} flagged: {}\n",
             256 - odd, odd, ok ? "ok" : "FAIL");
  return ok;
}

// fp8 GEMV == a scalar model of its arithmetic, bit for bit, on the AVX-512 kernel and (where the CPU has AMX) on the
// AMX kernel: per 32-K sub-block and row fe / fo = fma chains from +0 over the even / odd K, y += (fe + fo) with the
// sub-block scale in the weights. Every row count 1..16 and beyond, panel counts with every remainder, chunk splits
// with accumulate, codes with a real share of zeros / denormals, zero and tiny activations.
static bool check_e8_exact(std::mt19937& rng) {
  const int keep_large = g_amx_min_m, keep_e8 = g_e8_amx_min_m;
  g_amx_min_m = 1 << 30;  // every M on the GEMVs (not the large-M GEMM)
  size_t bad_avx = 0, bad_amx = 0, total = 0;
  std::normal_distribution<float> nd(0.f, 1.f);
  std::uniform_int_distribution<int> u8(0, 255);
  int cfg = 0;
  for (auto [N, K] :
       std::vector<std::pair<int64_t, int64_t>>{{16, 128}, {50, 256}, {33, 384}, {100, 640}, {112, 1024}, {80, 2048}})
    for (int M : {1, 2, 3, 4, 5, 7, 8, 9, 13, 16, 17, 21}) {
      ++cfg;
      // source codes: mostly normal, ~3 % zeros / denormals in runs (so some vectors and sub-blocks stay clean)
      std::vector<uint8_t> w(N * K);
      for (int64_t i = 0; i < N * K; ++i) {
        do w[i] = (uint8_t)u8(rng);
        while ((w[i] & 0x7f) == 0x7f || ((w[i] >> 3) & 15) == 0);
        if ((i / 97 + cfg) % 5 == 0 && rng() % 8 == 0) w[i] = (uint8_t)(rng() & 0x87);
      }
      const int64_t Np = round_up<int64_t>(N, 16), Kp = round_up<int64_t>(K, 128);
      TestMat t;
      t.buf.resize(packed_bytes(WFmt::E8S, N, K) + 64);
      uint8_t* dst = (uint8_t*)(((uintptr_t)t.buf.data() + 63) & ~uintptr_t(63));
      std::vector<uint8_t> es(ceil_div<int64_t>(N, 32) * ceil_div<int64_t>(K, 32));
      for (auto& v : es) v = (uint8_t)(113 + rng() % 12);
      pack_e8s(dst, w.data(), es.data(), N, K, 32, 32);
      t.m.fmt = WFmt::E8S;
      t.m.N = N, t.m.K = K, t.m.Np = Np, t.m.Kp = Kp, t.m.data = dst, t.m.bytes = packed_bytes(t.m.fmt, N, K);
      const PackedMat& W = t.m;
      std::vector<float> x(M * K);
      for (int64_t i = 0; i < M * K; ++i) {
        x[i] = nd(rng) * (1 + (rng() % 4) * 10.f);
        if (rng() % 16 == 0) x[i] = 0.f;
        if (cfg % 7 == 0 && rng() % 4 == 0) x[i] *= 1e-30f;  // tiny products: both kernels flush the same way
      }
      std::vector<uint8_t> scratch(act_scratch_bytes(M, K) + 64);
      Act a;
      act_bind(a, (void*)(((uintptr_t)scratch.data() + 63) & ~uintptr_t(63)), M, K);
      act_prepare(a, x.data(), K, W.fmt);
      const int nch = W.nchunks(), cs = nch > 2 ? 1 + (int)(rng() % (nch - 1)) : nch;  // split the chunks at cs
      std::vector<float> y0(M * N, -1.f), y1(M * N, -2.f), ym(M * N);
      for (int amx = 0; amx < 2; ++amx) {
        if (amx && !amx_available()) continue;
        g_e8_amx_min_m = amx;  // 0: AVX-512 for every row count, 1: AMX
        float* y = amx ? y1.data() : y0.data();
        gemv(W, a, y, N, 0, W.npanels(), false, 0, cs);
        if (cs < nch) gemv(W, a, y, N, 0, W.npanels(), true, cs, nch);
      }
      const bool model = cfg % 7 != 0;  // the scalar model runs without flush-to-zero: not on the tiny-product cases
      if (model)
        for (int m = 0; m < M; ++m)
          for (int64_t row = 0; row < N; ++row) {
            float acc = 0, part = 0;
            for (int c = 0; c < nch; ++c) {
              if (c == cs) part = acc, acc = 0;
              for (int b = 0; b < 4; ++b) {
                float fe = 0, fo = 0;
                for (int64_t k = (int64_t)c * 128 + b * 32; k < (int64_t)c * 128 + b * 32 + 32; ++k) {
                  float wv = k < K ? fp8e4m3_to_f32(w[row * K + k]) : 0.f;
                  if (wv != 0.f)
                    wv = std::ldexp(
                        wv,
                        (int)dst[W.panel_bytes() * (row / 16) + wfmt_chunk_bytes(WFmt::E8S) * nch + c * 4 + b] - 127);
                  const float xv = bf16_to_f32(a.h[(int64_t)m * a.Kp + k]);
                  if (k & 1)
                    fo = std::fma(wv, xv, fo);
                  else
                    fe = std::fma(wv, xv, fe);
                }
                acc = acc + (fe + fo);
              }
            }
            ym[m * N + row] = cs < nch ? part + acc : acc;
          }
      for (int64_t i = 0; i < M * N; ++i) {
        if (model) bad_avx += memcmp(&y0[i], &ym[i], 4) != 0;
        if (amx_available()) bad_amx += memcmp(&y0[i], &y1[i], 4) != 0;
      }
      total += M * N;
    }
  g_amx_min_m = keep_large;
  g_e8_amx_min_m = keep_e8;
  const bool ok = bad_avx == 0 && bad_amx == 0;
  fmt::print("  fp8 GEMV bit-exact: AVX-512 vs the scalar model {} differ, AMX vs AVX-512 {} differ{}, of {}: {}\n",
             bad_avx, bad_amx, amx_available() ? "" : " (no AMX on this CPU: not run)", total, ok ? "ok" : "FAIL");
  return ok;
}

// act_prepare_cols over any column split (32-aligned, ragged K, the K padding inside the last range) must write the
// bytes act_prepare writes: scratch filled with garbage first, so a missed padding byte shows up too.
static bool check_prepare_cols(std::mt19937& rng) {
  bool ok = true;
  std::normal_distribution<float> nd(0.f, 1.f);
  for (WFmt f : {WFmt::F4, WFmt::Q8B, WFmt::E8S, WFmt::BF16})
    for (int64_t K : {33, 50, 100, 320, 640, 4096}) {
      const int M = 3;
      const size_t bytes = act_scratch_bytes(M, K);
      std::vector<uint8_t> s0(bytes + 64, 0xAB), s1(bytes + 64, 0xAB);
      auto al = [](std::vector<uint8_t>& v) { return (void*)(((uintptr_t)v.data() + 63) & ~uintptr_t(63)); };
      Act a0, a1;
      act_bind(a0, al(s0), M, K);
      act_bind(a1, al(s1), M, K);
      std::vector<float> x(M * K);
      for (auto& v : x) v = nd(rng) * (1 + (rng() % 4) * 30.f);
      act_prepare(a0, x.data(), K, f);
      for (int m = 0; m < M; ++m) {  // random 32-aligned cut points, ranges prepared in reverse order
        std::vector<int64_t> cuts{0, a1.Kp};
        for (int i = 0; i < 3; ++i) cuts.push_back((int64_t)(rng() % (a1.Kp / 32 + 1)) * 32);
        std::sort(cuts.begin(), cuts.end());
        for (size_t i = cuts.size() - 1; i > 0; --i)
          act_prepare_cols(a1, x.data(), K, f, m, m + 1, cuts[i - 1], cuts[i], M);
      }
      const bool same = memcmp(al(s0), al(s1), bytes) == 0 && a0.kinds == a1.kinds;
      if (!same) fmt::print("  act_prepare_cols {} K={}: bytes differ from act_prepare  FAIL\n", wfmt_name(f), K);
      ok &= same;
    }
  fmt::print("  act_prepare_cols == act_prepare (int8 / int16 / bf16 / fp32 rows, ragged K): {}\n", ok ? "ok" : "FAIL");
  return ok;
}

int main(int argc, char** argv) {
  take_test_flags(argc, argv);  // --threads / --nodes
  std::mt19937 rng(1234);
  bool ok = true;
  fmt::print("correctness:\n");
  for (WFmt f : {WFmt::F4, WFmt::E8S, WFmt::BF16, WFmt::F32})
    for (int M : {1, 2, 3, 4, 5, 8})
      for (auto [N, K] :
           std::vector<std::pair<int64_t, int64_t>>{{16, 128}, {50, 256}, {256, 4096}, {100, 640}, {64, 320}}) {
        if ((f == WFmt::F4 || f == WFmt::E8S) && K % 32) continue;
        ok &= check(f, N, K, M, rng);
      }
  ok &= check_prepare_cols(rng);
  ok &= check_e8_decode();
  ok &= check_e8_exact(rng);
  fmt::print("{}\n", ok ? "ALL OK" : "FAILURES");
  return ok ? 0 : 1;
}
