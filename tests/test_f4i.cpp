// F4I (in-band block scales) against F4 of the same MXFP4 matrix: round trip, GEMV outputs bit-identical (all token
// counts, panel / chunk sub-ranges, accumulate), AMX B-panel dequant identical, F4I -> F4 transcode, wide panels and
// escapes; optionally real expert matrices (raw MXFP4 dumps: <prefix>.weight.u8 codes [N][K/2], <prefix>.scale.u8 e8m0
// scales [N][K/32]) with single-thread timing.
//   build/tests/test_f4i [prefix N K]...      ends with "all ok"
#include <fmt/format.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "kernels/cpu/f4i.h"
#include "kernels/cpu/gemm_amx.h"
#include "kernels/cpu/gemv.h"

using namespace xeno;

struct Mats {
  std::vector<uint8_t> b4, bi;
  PackedMat f4, fi;
  F4iStats st;
};

static uint8_t* al64(std::vector<uint8_t>& v) { return (uint8_t*)(((uintptr_t)v.data() + 63) & ~uintptr_t(63)); }

static PackedMat mat(WFmt f, int64_t N, int64_t K, const uint8_t* d) {
  PackedMat m;
  m.fmt = f, m.N = N, m.K = K, m.Np = round_up<int64_t>(N, 16), m.Kp = round_up<int64_t>(K, 128);
  m.data = d, m.bytes = packed_bytes(f, N, K);
  return m;
}

static void build(Mats& m, const std::vector<uint8_t>& codes, const std::vector<uint8_t>& sc, int64_t N, int64_t K) {
  m.b4.resize(packed_bytes(WFmt::F4, N, K) + 64);
  pack_f4(al64(m.b4), codes.data(), sc.data(), N, K);
  m.f4 = mat(WFmt::F4, N, K, al64(m.b4));
  const std::vector<uint8_t> v = pack_f4i(codes.data(), sc.data(), N, K, &m.st);
  m.bi.resize(v.size() + 64);
  memcpy(al64(m.bi), v.data(), v.size());
  m.fi = mat(WFmt::F4I, N, K, al64(m.bi));
  m.fi.bytes = v.size();
}

static int code(const std::vector<uint8_t>& c, int64_t K, int64_t r, int64_t k) {
  return k & 1 ? c[r * (K / 2) + k / 2] >> 4 : c[r * (K / 2) + k / 2] & 15;
}

// codes equal up to the sign of zeros; scales equal on blocks with a non-zero code
static bool same_matrix(const std::vector<uint8_t>& c0, const std::vector<uint8_t>& s0, const std::vector<uint8_t>& c1,
                        const std::vector<uint8_t>& s1, int64_t N, int64_t K) {
  for (int64_t r = 0; r < N; ++r)
    for (int64_t b = 0; b < K / 32; ++b) {
      bool live = false;
      for (int64_t k = b * 32; k < b * 32 + 32; ++k) {
        const int a = code(c0, K, r, k), d = code(c1, K, r, k);
        if ((a & 7 ? a : 0) != (d & 7 ? d : 0)) return false;
        live |= (a & 7) != 0;
      }
      if (live && s0[r * (K / 32) + b] != s1[r * (K / 32) + b]) return false;
    }
  return true;
}

static bool check_gemv(const Mats& m, std::mt19937& rng, const char* tag) {
  bool ok = true;
  const int64_t N = m.f4.N, K = m.f4.K;
  std::normal_distribution<float> nd;
  for (int M : {1, 2, 3, 4, 5, 8}) {
    std::vector<float> x((size_t)M * K);
    for (auto& v : x) v = nd(rng) * (1 + (rng() % 4) * 10.f);
    std::vector<uint8_t> scratch(act_scratch_bytes(M, K) + 64);
    Act a;
    act_bind(a, al64(scratch), M, K);
    act_prepare(a, x.data(), K, WFmt::F4);
    const int np = m.f4.npanels(), nch = m.f4.nchunks();
    // whole matrix, then random panel and chunk sub-ranges accumulated over a non-zero start
    std::vector<float> y0((size_t)M * N, 0.f), y1((size_t)M * N, 0.f);
    gemv(m.f4, a, y0.data(), N, 0, np);
    gemv(m.fi, a, y1.data(), N, 0, np);
    bool same = !memcmp(y0.data(), y1.data(), y0.size() * 4) && a.f4t;
    {  // int8 rows without the activation's tables (e.g. filled by act_quant_i8g): the kernel builds them per call
      Act b = a;
      b.f4t = nullptr;
      std::vector<float> y2((size_t)M * N, 0.f);
      gemv(m.fi, b, y2.data(), N, 0, np);
      same &= !memcmp(y0.data(), y2.data(), y0.size() * 4);
    }
    for (int t = 0; t < 3 && same; ++t) {
      const int p0 = rng() % np, p1 = p0 + 1 + rng() % (np - p0), ca = rng() % nch, cb = ca + 1 + rng() % (nch - ca);
      gemv(m.f4, a, y0.data(), N, p0, p1, true, ca, cb);
      gemv(m.fi, a, y1.data(), N, p0, p1, true, ca, cb);
      same = !memcmp(y0.data(), y1.data(), y0.size() * 4);
    }
    if (!same) fmt::print("  {} M={}: gemv F4I != F4  FAIL\n", tag, M);
    ok &= same;
  }
  // AMX B-panel dequant (bf16 tile layout): identical up to the sign of zeros
  const size_t nde = (size_t)m.f4.Kp * 16;
  std::vector<uint8_t> b0(nde * 2 + 64), b1(nde * 2 + 64);
  uint16_t *d0 = (uint16_t*)al64(b0), *d1 = (uint16_t*)al64(b1);
  bool same = true;
  for (int p = 0; p < m.f4.npanels() && same; ++p) {
    amx_dequant_panel(m.f4, p, d0);
    amx_dequant_panel(m.fi, p, d1);
    for (size_t i = 0; i < nde && same; ++i) same = d0[i] == d1[i] || ((d0[i] | d1[i]) & 0x7fff) == 0;
  }
  if (!same) fmt::print("  {}: amx_dequant_panel F4I != F4  FAIL\n", tag);
  return ok && same;
}

// F4I of (codes, sc): round trip to MXFP4, transcode to F4, GEMV / dequant identical to F4
static bool verify(Mats& m, const std::vector<uint8_t>& codes, const std::vector<uint8_t>& sc, int64_t N, int64_t K,
                   std::mt19937& rng, const char* tag) {
  build(m, codes, sc, N, K);
  std::vector<uint8_t> c1(codes.size()), s1(sc.size()), c4(codes.size()), s4(sc.size());
  f4i_to_mxfp4(m.fi, c1.data(), s1.data());
  bool ok = m.fi.bytes >= packed_bytes(WFmt::F4I, N, K) && same_matrix(codes, sc, c1, s1, N, K);
  std::vector<uint8_t> t = f4i_to_f4(m.fi);
  PackedMat tm = mat(WFmt::F4, N, K, t.data());
  f4_to_mxfp4(tm, c4.data(), s4.data());
  ok &= same_matrix(codes, sc, c4, s4, N, K);
  if (!ok) fmt::print("  {}: round trip  FAIL\n", tag);
  return check_gemv(m, rng, tag) && ok;
}

static bool check_random(int64_t N, int64_t K, std::mt19937& rng) {
  std::uniform_int_distribution<int> u8(0, 255);
  std::vector<uint8_t> codes((size_t)N * K / 2), sc((size_t)N * K / 32);
  for (auto& c : codes) c = (uint8_t)u8(rng);
  for (int64_t r = 0; r < N; ++r) {
    const int base = 112 + (int)((r / 16) * 7 % 11);  // per-panel base: the matrix spans more than 4 values
    for (int64_t b = 0; b < K / 32; ++b) sc[r * (K / 32) + b] = (uint8_t)(base + u8(rng) % 4);
  }
  if (N > 16) sc[(N - 1) * (K / 32) + K / 64] += 5;  // the last panel spans 9 exponents: wide
  Mats m;
  const std::string tag = fmt::format("random {}x{}", N, K);
  const bool ok = verify(m, codes, sc, N, K, rng, tag.c_str()) && m.st.wide == (N > 16);
  fmt::print("  {:<22} escapes {:5.2f} % of lanes, {} of {} panels wide  {}\n", tag,
             100.0 * m.st.escaped / std::max<int64_t>(1, m.st.lanes), m.st.wide, m.st.panels, ok ? "ok" : "FAIL");
  return ok;
}

static bool check_cases(std::mt19937& rng) {
  const int64_t N = 32, K = 256;
  std::uniform_int_distribution<int> u8(0, 255);
  std::vector<uint8_t> codes((size_t)N * K / 2), sc((size_t)N * K / 32, 120);
  for (auto& c : codes) c = (uint8_t)u8(rng);
  sc[5] = 124;  // span 5 in panel 0: wide
  Mats m;
  bool ok = verify(m, codes, sc, N, K, rng, "span 5") && m.st.wide == 1;
  // the wide block holds only ±0 codes: it does not count
  for (int k = 5 * 32; k < 6 * 32; k += 2) codes[k / 2] = (uint8_t)(rng() & 1 ? 0x80 : 0x08) | (rng() & 1 ? 0 : 0x88);
  ok &= verify(m, codes, sc, N, K, rng, "±0 block") && m.st.wide == 0;
  // no zero codes at all: every lane escapes
  sc[5] = 120;
  for (auto& c : codes) c = (uint8_t)(0x11 * (1 + rng() % 7));
  ok &= verify(m, codes, sc, N, K, rng, "no zeros") && m.st.escaped > m.st.lanes * 9 / 10;
  fmt::print("  wide panel (span > 4 exponents), ±0-only blocks exempt, every lane escaped: {}\n", ok ? "ok" : "FAIL");
  return ok;
}

template <class F>
static double best_ns(F&& f, int reps) {
  double best = 1e30;
  for (int r = 0; r < 5; ++r) {
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) f();
    best =
        std::min(best, std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / reps);
  }
  return best;
}

static bool check_real(const char* pre, int64_t N, int64_t K, std::mt19937& rng) {
  auto load = [](const std::string& p, size_t n) {
    std::vector<uint8_t> v(n);
    FILE* f = fopen(p.c_str(), "rb");
    bool ok = f && fread(v.data(), 1, n, f) == n;
    if (f) fclose(f);
    if (!ok) v.clear();
    return v;
  };
  auto codes = load(std::string(pre) + ".weight.u8", N * K / 2), sc = load(std::string(pre) + ".scale.u8", N * K / 32);
  if (codes.empty() || sc.empty()) {
    fmt::print("  {}: not found, skipped\n", pre);
    return true;
  }
  Mats m;
  auto t0 = std::chrono::steady_clock::now();
  build(m, codes, sc, N, K);
  const double enc = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  bool ok = check_gemv(m, rng, pre);
  fmt::print(
      "  {} {}x{}: escapes {:.2f} % of lanes, {} wide panels, {:.4f} bit/w (F4 {:.4f}), encode {:.2f} s, gemv/dequant "
      "vs F4: {}\n",
      pre, N, K, 100.0 * m.st.escaped / m.st.lanes, m.st.wide, 8.0 * m.fi.bytes / (N * K), 8.0 * m.f4.bytes / (N * K),
      enc, ok ? "bit-identical" : "DIFFER");
  std::vector<float> x(4 * K, 0.5f), y(4 * N);
  for (auto& v : x) v = (float)(rng() % 1000) / 500.f - 1.f;
  std::vector<uint8_t> scratch(act_scratch_bytes(4, K) + 64);
  for (int M : {1, 2, 4}) {
    Act a;
    act_bind(a, al64(scratch), M, K);
    act_prepare(a, x.data(), K, WFmt::F4);
    const double t4 = best_ns([&] { gemv(m.f4, a, y.data(), N, 0, m.f4.npanels()); }, 200);
    const double ti = best_ns([&] { gemv(m.fi, a, y.data(), N, 0, m.fi.npanels()); }, 200);
    fmt::print("    M={} single thread in cache: F4 {:.3f}  F4I {:.3f} ns/kweight  (F4I / F4 {:.3f})\n", M,
               t4 / (N * K) * 1e3, ti / (N * K) * 1e3, ti / t4);
    // one thread's slice of a decode split (9 panels): tables from the activation vs built per call
    Act b = a;
    b.f4t = nullptr;
    const double ts = best_ns([&] { gemv(m.fi, a, y.data(), N, 0, 9); }, 2000);
    const double tn = best_ns([&] { gemv(m.fi, b, y.data(), N, 0, 9); }, 2000);
    fmt::print(
        "    M={} 9-panel slice: F4I {:.0f} ns with per-token tables, {:.0f} ns building them per call ({:.1f} % "
        "saved)\n",
        M, ts, tn, 100 * (tn - ts) / tn);
  }
  return ok;
}

int main(int argc, char** argv) {
  std::mt19937 rng(42);
  bool ok = true;
  for (auto [N, K] :
       std::vector<std::pair<int64_t, int64_t>>{{16, 128}, {50, 256}, {100, 640}, {64, 320}, {256, 4096}, {48, 2304}})
    ok &= check_random(N, K, rng);
  ok &= check_cases(rng);
  for (int i = 1; i + 2 < argc; i += 3) ok &= check_real(argv[i], atoll(argv[i + 1]), atoll(argv[i + 2]), rng);
  fmt::print("{}\n", ok ? "all ok" : "FAILURES");
  return ok ? 0 : 1;
}
