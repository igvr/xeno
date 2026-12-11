// The GGUF panel formats (kernels/cpu/gguf_quants.h): repack round trip, the kernels against the scalar reference,
// and bit-identity of a row whatever the call's row count, sub-range or kernel (AVX-512 / AMX-INT8).
//   build/tests/test_gguf_quants [--errors]      the checks (no pack, no model), ends with "all checks passed";
//                                                --errors also prints each kernel's rms error against fp32
//   test_gguf_quants bench [N K]                 core cycles per weight of every format at 1..64 rows, one pinned core
//   test_gguf_quants bench_rows N K <fmt> <copies>   the bf16 kernel at 16..512 rows (fmt i8:<fmt>: AMX-INT8)
//   test_gguf_quants dump <gguf> <tensor> <row0> <rows> <out.f32>   rows of a real tensor as this build dequantises
//                                                them (raw float32, to compare with gguf-py's dequantize)
#include <fmt/format.h>
#include <linux/perf_event.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "core/check.h"
#include "io/gguf.h"
#include "kernels/cpu/gemm_amx.h"
#include "kernels/cpu/gemv.h"
#include "kernels/cpu/gguf_quants.h"
#include "test_util.h"

using namespace xeno;

namespace {

bool g_errors = false;  // --errors: print the kernels' rms error against the file's weights

// A random matrix of a GGUF type: every code and sign pattern, scales a kernel can meet (finite, mixed magnitudes).
std::vector<uint8_t> random_rows(uint32_t t, int64_t N, int64_t K, std::mt19937& rng) {
  const size_t stride = gg_bytes(t, K), bb = gg_block_bytes(t);
  std::vector<uint8_t> rows((size_t)N * stride);
  for (auto& b : rows) b = (uint8_t)rng();
  std::uniform_real_distribution<float> ud(0.002f, 0.05f);
  for (int64_t r = 0; r < N; ++r)
    for (size_t o = 0; o < stride; o += bb) {
      uint8_t* blk = rows.data() + (size_t)r * stride + o;
      const uint16_t d = f32_to_fp16(ud(rng) * (rng() % 7 == 0 ? 0.01f : 1.f));
      // d (and dmin) where the type keeps them: Q2_K after its scales and codes, Q6_K at the block's end
      const size_t od = t == GG_Q2_K ? 80 : t == GG_Q6_K ? 208 : 0;
      memcpy(blk + od, &d, 2);
      if (t == GG_Q5_K || t == GG_Q2_K) {
        const uint16_t dm = f32_to_fp16(ud(rng));
        memcpy(blk + od + 2, &dm, 2);
      }
    }
  return rows;
}

struct Mat {
  PackedMat m;
  uint8_t* mem = nullptr;
  ~Mat() { free(mem); }
};
void make(Mat& o, WFmt fmt, const std::vector<uint8_t>& rows, int64_t N, int64_t K) {
  const size_t bytes = packed_bytes(fmt, N, K);
  o.mem = (uint8_t*)aligned_alloc(4096, (bytes + 8191) & ~size_t(4095));
  pack_gguf(fmt, o.mem, rows.data(), gg_bytes(wfmt_gguf_type(fmt), K), N, K);
  o.m.fmt = fmt, o.m.N = N, o.m.K = K, o.m.Np = round_up<int64_t>(N, 16), o.m.Kp = round_up<int64_t>(K, 128);
  o.m.data = o.mem, o.m.bytes = bytes;
}

struct ActBuf {
  Act a;
  void* mem = nullptr;
  ~ActBuf() { free(mem); }
};
void make_act(ActBuf& o, WFmt fmt, const std::vector<float>& x, int M, int64_t K) {
  o.mem = aligned_alloc(64, (act_scratch_bytes(M, K) + 127) & ~size_t(63));
  act_bind(o.a, o.mem, M, K);
  act_prepare(o.a, x.data(), K, fmt);
  o.a.large = false;  // the GEMV kernels at every row count
}

bool same(const float* a, const float* b, size_t n) { return memcmp(a, b, n * 4) == 0; }

void check_format(WFmt fmt, int64_t N, int64_t K, std::mt19937& rng) {
  const uint32_t t = wfmt_gguf_type(fmt);
  const size_t stride = gg_bytes(t, K);
  const std::vector<uint8_t> rows = random_rows(t, N, K, rng);
  Mat W;
  make(W, fmt, rows, N, K);
  const PackedMat& m = W.m;
  // round trip
  std::vector<uint8_t> back(rows.size());
  unpack_gguf_rows(m, back.data(), stride);
  TEST_CHECK(back == rows, "{} {}x{}: the panels do not unpack to the rows they were packed from", wfmt_name(fmt), N,
             K);
  TEST_CHECK(std::abs(wfmt_bits(fmt) - gg_block_bytes(t) * 8.0 / gg_block_weights(t)) < 1e-9,
             "{}: {:.4f} bit/weight, ggml {:.4f}", wfmt_name(fmt), wfmt_bits(fmt),
             gg_block_bytes(t) * 8.0 / gg_block_weights(t));
  const bool iq = wfmt_is_iq(fmt), amx = iq && amx_int8_available();
  const int np = m.npanels(), nc = m.nchunks();
  std::normal_distribution<float> nd(0, 1);
  // the one-row results of every row: the definition the other row counts must reproduce
  const int MX = 41;
  std::vector<float> x((size_t)MX * K);
  for (auto& v : x) v = nd(rng) * (rng() % 5 == 0 ? 8.f : 1.f);
  ActBuf A;
  make_act(A, fmt, x, MX, K);
  const int saved = g_iq_amx_min_m;
  g_iq_amx_min_m = 0;
  std::vector<float> one((size_t)MX * N, 0.f);
  for (int r = 0; r < MX; ++r) gemv(m, act_rows(A.a, r, 1), one.data() + (size_t)r * N, N, 0, np, false);
  // against the reference (double precision over the dequantised matrix and the same activations)
  {
    std::vector<float> ref((size_t)MX * N);
    gemv_ref(m, A.a, ref.data(), N);
    double err = 0, mag = 0;
    for (size_t i = 0; i < ref.size(); ++i)
      err = std::max(err, (double)std::abs(ref[i] - one[i])), mag = std::max(mag, (double)std::abs(ref[i]));
    TEST_CHECK(err <= 2e-5 * mag, "{} {}x{}: max error {:.3g} against the reference (magnitude {:.3g})", wfmt_name(fmt),
               N, K, err, mag);
  }
  for (int kern = 0; kern < (amx ? 2 : 1); ++kern) {
    g_iq_amx_min_m = kern ? -1 : 0;
    for (int M : {1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 33, 41}) {
      std::vector<float> y((size_t)M * N, 3.f);
      gemv(m, act_rows(A.a, 0, M), y.data(), N, 0, np, false);
      TEST_CHECK(same(y.data(), one.data(), (size_t)M * N), "{} {}x{} {}: {} rows differ from the rows one by one",
                 wfmt_name(fmt), N, K, kern ? "amx" : "avx512", M);
      // accumulate: the same sums added to what is there
      std::vector<float> z((size_t)M * N, 0.25f);
      gemv(m, act_rows(A.a, 0, M), z.data(), N, 0, np, true);
      bool ok = true;
      for (size_t i = 0; i < z.size(); ++i) ok &= z[i] == one[i] + 0.25f;
      TEST_CHECK(ok, "{} {}: accumulate at {} rows", wfmt_name(fmt), kern ? "amx" : "avx512", M);
      // a panel range writes its rows only
      if (np >= 3) {
        std::vector<float> w((size_t)M * N, 7.f);
        gemv(m, act_rows(A.a, 0, M), w.data(), N, 1, np - 1, false);
        ok = true;
        for (int r = 0; r < M; ++r)
          for (int64_t i = 0; i < N; ++i) {
            const bool in = i >= 16 && i < (int64_t)(np - 1) * 16;
            ok &= w[(size_t)r * N + i] == (in ? one[(size_t)r * N + i] : 7.f);
          }
        TEST_CHECK(ok, "{} {}: panel range at {} rows", wfmt_name(fmt), kern ? "amx" : "avx512", M);
      }
      // chunk ranges: the same partial sums from either kernel and any row count (compared with the one-row AVX-512)
      if (nc >= 3) {
        std::vector<float> part((size_t)M * N), want((size_t)M * N);
        gemv(m, act_rows(A.a, 0, M), part.data(), N, 0, np, false, 1, nc - 1);
        g_iq_amx_min_m = 0;
        for (int r = 0; r < M; ++r)
          gemv(m, act_rows(A.a, r, 1), want.data() + (size_t)r * N, N, 0, np, false, 1, nc - 1);
        g_iq_amx_min_m = kern ? -1 : 0;
        TEST_CHECK(same(part.data(), want.data(), part.size()), "{} {}: chunk range at {} rows", wfmt_name(fmt),
                   kern ? "amx" : "avx512", M);
      }
    }
  }
  g_iq_amx_min_m = saved;
  if (iq && amx_available()) {  // the bf16 kernel: its weights are the file's values rounded to bf16, its sums fp32
    std::vector<float> dense((size_t)N * K);
    unpack_to_f32(m, dense.data());
    Vec64<uint16_t> im((size_t)16 * m.Kp);
    std::vector<float> wb((size_t)N * K);
    bool ok = true;
    for (int p = 0; p < np; ++p) {
      gemm_iq_bf16_image(m, p, im.data());
      for (int n = 0; n < 16; ++n)
        for (int64_t k = 0; k < m.Kp; ++k) {
          const int64_t row = (int64_t)p * 16 + n;
          const float v = row < N && k < K ? dense[(size_t)row * K + k] : 0.f;
          const uint16_t got = im[(size_t)n * m.Kp + k];
          ok &= got == f32_to_bf16(v) || (v == 0.f && (got & 0x7fff) == 0);
          if (row < N && k < K) wb[(size_t)row * K + k] = bf16_to_f32(got);
        }
    }
    TEST_CHECK(ok, "{} {}x{}: the bf16 kernel's weights differ from the rounded values", wfmt_name(fmt), N, K);
    act_prepare(A.a, x.data(), K, WFmt::E8S);  // (the bf16 rows)
    const uint16_t* h = A.a.h;
    const int64_t Kp = A.a.Kp;
    std::vector<float> all((size_t)MX * N, 3.f);
    gemm_iq_bf16(m, h, Kp, MX, all.data(), N, 0, np, false);
    double worst = 0;
    for (int r = 0; r < MX; ++r)
      for (int64_t n = 0; n < N; ++n) {
        double acc = 0, sa = 0;
        for (int64_t k = 0; k < K; ++k) {
          const double t = (double)wb[(size_t)n * K + k] * bf16_to_f32(h[(int64_t)r * Kp + k]);
          acc += t, sa += std::abs(t);
        }
        worst = std::max(worst, std::abs(acc - all[(size_t)r * N + n]) / std::max(sa, 1e-30));
      }
    TEST_CHECK(worst <= 2e-5, "{} {}x{} bf16: error {:.3g} of the sum of magnitudes against fp64", wfmt_name(fmt), N, K,
               worst);
    if (g_errors) {  // both kernels against the file's weights times the fp32 activations
      double e8 = 0, eb = 0, mg = 0;
      for (int r = 0; r < MX; ++r)
        for (int64_t n = 0; n < N; ++n) {
          double acc = 0;
          for (int64_t k = 0; k < K; ++k) acc += (double)dense[(size_t)n * K + k] * x[(size_t)r * K + k];
          const double a8 = one[(size_t)r * N + n] - acc, ab = all[(size_t)r * N + n] - acc;
          e8 += a8 * a8, eb += ab * ab, mg += acc * acc;
        }
      fmt::print("  {} {}x{} relative rms error: int8 rows {:.3e}, bf16 {:.3e}\n", wfmt_name(fmt), N, K,
                 std::sqrt(e8 / mg), std::sqrt(eb / mg));
    }
    for (int M : {1, 2, 15, 16, 17, 33, 40}) {
      const int r0 = MX - M > 3 ? 3 : 0;  // a row's bits do not depend on the call's rows
      std::vector<float> y((size_t)M * N, 3.f);
      gemm_iq_bf16(m, h + (int64_t)r0 * Kp, Kp, M, y.data(), N, 0, np, false);
      {  // gate + up on the same rows: the pair entry's second matrix (here the same one) gives the single call's sums
        std::vector<float> y1((size_t)M * N, 5.f), y3((size_t)M * N, 6.f);
        gemm_iq_bf16_pair(m, m, h + (int64_t)r0 * Kp, Kp, M, y1.data(), y3.data(), N, 0, np);
        TEST_CHECK(same(y1.data(), y.data(), y.size()) && same(y3.data(), y.data(), y.size()),
                   "{}: gemm_iq_bf16_pair at {} rows", wfmt_name(fmt), M);
      }
      TEST_CHECK(same(y.data(), all.data() + (size_t)r0 * N, (size_t)M * N),
                 "{} {}x{} bf16: {} rows differ from the rows of the full call", wfmt_name(fmt), N, K, M);
      std::vector<float> z((size_t)M * N, 0.25f);
      gemm_iq_bf16(m, h + (int64_t)r0 * Kp, Kp, M, z.data(), N, 0, np, true);
      ok = true;
      for (size_t i = 0; i < z.size(); ++i) ok &= z[i] == all[(size_t)r0 * N + i] + 0.25f;
      TEST_CHECK(ok, "{} bf16: accumulate at {} rows", wfmt_name(fmt), M);
      if (np >= 3) {
        std::vector<float> w((size_t)M * N, 7.f);
        gemm_iq_bf16(m, h + (int64_t)r0 * Kp, Kp, M, w.data(), N, 1, np - 1, false);
        ok = true;
        for (int r = 0; r < M; ++r)
          for (int64_t i = 0; i < N; ++i) {
            const bool in = i >= 16 && i < (int64_t)(np - 1) * 16;
            ok &= w[(size_t)r * N + i] == (in ? all[(size_t)(r0 + r) * N + i] : 7.f);
          }
        TEST_CHECK(ok, "{} bf16: panel range at {} rows", wfmt_name(fmt), M);
      }
    }
  }
  if (!iq && g_errors) {  // the GEMV (its activation kind) against the file's weights times the fp32 activations
    std::vector<float> dense((size_t)N * K);
    unpack_to_f32(m, dense.data());
    double e = 0, mg = 0;
    for (int r = 0; r < MX; ++r)
      for (int64_t n = 0; n < N; ++n) {
        double acc = 0;
        for (int64_t k = 0; k < K; ++k) acc += (double)dense[(size_t)n * K + k] * x[(size_t)r * K + k];
        const double d = one[(size_t)r * N + n] - acc;
        e += d * d, mg += acc * acc;
      }
    fmt::print("  {} {}x{} relative rms error: {} rows {:.3e}\n", wfmt_name(fmt), N, K,
               act_kind(fmt) == ActKind::I16 ? "int16" : "int8", std::sqrt(e / mg));
  }
  if (!iq) {  // the large-M GEMM's bf16 copy of a panel
    // ggml's values rounded to bf16, at pair row k / 2, word 2 n + k % 2
    std::vector<float> dense((size_t)N * K);
    unpack_to_f32(m, dense.data());
    Vec64<uint16_t> B((size_t)(m.Kp / 2) * 32);
    bool ok = true;
    for (int p = 0; p < np; ++p) {
      amx_dequant_panel(m, p, B.data());
      for (int64_t k = 0; k < m.Kp; ++k)
        for (int n = 0; n < 16; ++n) {
          const int64_t row = (int64_t)p * 16 + n;
          const float v = row < N && k < K ? dense[(size_t)row * K + k] : 0.f;
          ok &= B[(size_t)(k / 2) * 32 + 2 * n + (k & 1)] == f32_to_bf16(v) ||
                (v == 0.f && (B[(size_t)(k / 2) * 32 + 2 * n + (k & 1)] & 0x7fff) == 0);
        }
    }
    TEST_CHECK(ok, "{} {}x{}: the bf16 panel copy differs from the rounded values", wfmt_name(fmt), N, K);
  }
  fmt::print("{:<7} {:4} x {:<5} {}{}\n", wfmt_name(fmt), N, K, amx ? "avx512 + amx" : "avx512",
             iq || amx_int8_available() ? "" : " (no AMX-INT8 here)");
}

// The bf16 kernel past 64 rows (passes that reuse the first pass's panel images, row tables): every row the bits of a
// call of at most 64 rows
void check_bf16_rows(WFmt fmt, int64_t N, int64_t K, std::mt19937& rng) {
  if (!amx_available()) return;
  Mat W;
  make(W, fmt, random_rows(wfmt_gguf_type(fmt), N, K, rng), N, K);
  const PackedMat& m = W.m;
  const int np = m.npanels(), MB = 300;
  std::normal_distribution<float> nd(0, 1);
  std::vector<float> x((size_t)MB * K);
  for (auto& v : x) v = nd(rng) * (rng() % 5 == 0 ? 8.f : 1.f);
  ActBuf A;
  make_act(A, WFmt::E8S, x, MB, K);
  const uint16_t* h = A.a.h;
  const int64_t Kp = A.a.Kp;
  std::vector<float> ref((size_t)MB * N);
  for (int r0 = 0; r0 < MB; r0 += 64)
    gemm_iq_bf16(m, h + (int64_t)r0 * Kp, Kp, std::min(64, MB - r0), ref.data() + (size_t)r0 * N, N, 0, np, false);
  std::vector<int> perm(MB);
  for (int i = 0; i < MB; ++i) perm[i] = (int)((i * 7919LL + 13) % MB);
  std::vector<const uint16_t*> tab(MB);
  for (int i = 0; i < MB; ++i) tab[i] = h + (int64_t)perm[i] * Kp;
  for (int M : {64, 65, 100, 128, 129, 192, 257, 297}) {
    const int r0 = 3;
    std::vector<float> y((size_t)M * N, 3.f);
    gemm_iq_bf16(m, h + (int64_t)r0 * Kp, Kp, M, y.data(), N, 0, np, false);
    TEST_CHECK(same(y.data(), ref.data() + (size_t)r0 * N, y.size()), "{} {}x{} bf16: {} rows differ from calls of 64",
               wfmt_name(fmt), N, K, M);
    std::vector<float> z((size_t)M * N, 0.25f);
    gemm_iq_bf16(m, h + (int64_t)r0 * Kp, Kp, M, z.data(), N, 0, np, true);
    bool ok = true;
    for (size_t i = 0; i < z.size(); ++i) ok &= z[i] == ref[(size_t)r0 * N + i] + 0.25f;
    TEST_CHECK(ok, "{} bf16: accumulate at {} rows", wfmt_name(fmt), M);
    if (np >= 3) {
      std::vector<float> w((size_t)M * N, 7.f);
      gemm_iq_bf16(m, h + (int64_t)r0 * Kp, Kp, M, w.data(), N, 1, np - 1, false);
      ok = true;
      for (int r = 0; r < M; ++r)
        for (int64_t i = 0; i < N; ++i)
          ok &= w[(size_t)r * N + i] == (i >= 16 && i < (int64_t)(np - 1) * 16 ? ref[(size_t)(r0 + r) * N + i] : 7.f);
      TEST_CHECK(ok, "{} bf16: panel range at {} rows", wfmt_name(fmt), M);
    }
    std::vector<float> y1((size_t)M * N, 5.f), y3((size_t)M * N, 6.f);
    gemm_iq_bf16_pair(m, m, h + (int64_t)r0 * Kp, Kp, M, y1.data(), y3.data(), N, 0, np);
    TEST_CHECK(same(y1.data(), y.data(), y.size()) && same(y3.data(), y.data(), y.size()), "{} bf16: pair at {} rows",
               wfmt_name(fmt), M);
    // rows from a table, in another order: row i is row perm[i]'s
    std::fill(y1.begin(), y1.end(), 5.f), std::fill(y3.begin(), y3.end(), 6.f);
    gemm_iq_bf16_pair_rows(m, m, tab.data(), Kp, M, y1.data(), y3.data(), N, 0, np);
    ok = true;
    for (int r = 0; r < M; ++r)
      ok &= same(y1.data() + (size_t)r * N, ref.data() + (size_t)perm[r] * N, N) &&
            same(y3.data() + (size_t)r * N, ref.data() + (size_t)perm[r] * N, N);
    TEST_CHECK(ok, "{} bf16: pair from a row table at {} rows", wfmt_name(fmt), M);
  }
  fmt::print("{:<7} {:4} x {:<5} bf16 past 64 rows\n", wfmt_name(fmt), N, K);
}

void check_mxfp4(std::mt19937& rng) {
  const int64_t N = 37, K = 256;
  const size_t stride = gg_bytes(GG_MXFP4, K);
  std::vector<uint8_t> rows((size_t)N * stride);
  for (auto& b : rows) b = (uint8_t)rng();
  for (int64_t r = 0; r < N; ++r)
    for (int64_t g = 0; g < K / 32; ++g) rows[(size_t)r * stride + g * 17] = (uint8_t)(110 + rng() % 12);
  std::vector<uint8_t> codes((size_t)N * K / 2), sc((size_t)N * K / 32);
  gguf_mxfp4_to_codes(rows.data(), stride, N, K, codes.data(), sc.data());
  std::vector<uint8_t> w(packed_bytes(WFmt::F4, N, K));
  pack_f4(w.data(), codes.data(), sc.data(), N, K);
  PackedMat m;
  m.fmt = WFmt::F4, m.N = N, m.K = K, m.Np = round_up<int64_t>(N, 16), m.Kp = round_up<int64_t>(K, 128),
  m.data = w.data(), m.bytes = w.size();
  std::vector<float> got((size_t)N * K), want(K);
  unpack_to_f32(m, got.data());
  bool ok = true;
  for (int64_t r = 0; r < N; ++r) {
    gguf_dequant_row(GG_MXFP4, rows.data() + (size_t)r * stride, K, want.data());
    for (int64_t k = 0; k < K; ++k) ok &= want[k] == got[(size_t)r * K + k];  // the same numbers (a zero's sign aside)
  }
  TEST_CHECK(ok, "MXFP4 rows through the F4 packer do not give ggml's values");
  fmt::print("mxfp4 -> f4 {}\n", ok ? "exact" : "DIFFERS");
}

int perf_fd() {
  perf_event_attr pa{};
  pa.type = PERF_TYPE_HARDWARE, pa.size = sizeof(pa), pa.config = PERF_COUNT_HW_CPU_CYCLES, pa.exclude_kernel = 1,
  pa.exclude_hv = 1;
  return (int)syscall(SYS_perf_event_open, &pa, 0, -1, -1, 0);
}
uint64_t cyc(int fd) {
  uint64_t v = 0;
  return read(fd, &v, 8) == 8 ? v : 0;
}

int bench(int64_t N, int64_t K, const char* only) {
  const int fd = perf_fd();
  if (fd < 0) {
    perror("perf_event_open");
    return 1;
  }
  std::mt19937 rng(11);
  std::normal_distribution<float> nd(0, 1);
  fmt::print("cycles per weight, N = {}, K = {} ({})\n{:<7} {:>5} {:>9} {:>9} {:>9}\n", N, K,
             amx_int8_available() ? "AMX-INT8" : "no AMX-INT8", "format", "rows", "avx512", "amx", "amx bf16");
  for (WFmt fmt :
       {WFmt::IQ2XXS, WFmt::IQ2XS, WFmt::IQ2S, WFmt::IQ3XXS, WFmt::IQ1S, WFmt::Q5K, WFmt::Q8B, WFmt::Q2K, WFmt::Q6K}) {
    if (only && strcmp(only, wfmt_name(fmt))) continue;
    Mat W;
    make(W, fmt, random_rows(wfmt_gguf_type(fmt), N, K, rng), N, K);
    const double weights = (double)W.m.Np * W.m.Kp;
    const bool amx = wfmt_is_iq(fmt) && amx_int8_available();
    for (int M : {1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 32, 48, 64, 128}) {
      std::vector<float> x((size_t)M * K);
      for (auto& v : x) v = nd(rng);
      ActBuf A;
      make_act(A, fmt, x, M, K);
      std::vector<float> y((size_t)M * N);
      double t[3] = {0, 0, 0};
      if (amx) {
        act_prepare(A.a, x.data(), K, WFmt::E8S);  // (the bf16 rows)
        const long iters = std::max<long>(3, (long)(4e8 / (weights * (1 + M / 16))));
        double best = 1e30;
        for (int rep = 0; rep < 5; ++rep) {
          const uint64_t c0 = cyc(fd);
          for (long i = 0; i < iters; ++i) gemm_iq_bf16(W.m, A.a.h, A.a.Kp, M, y.data(), N, 0, W.m.npanels(), false);
          best = std::min(best, (double)(cyc(fd) - c0) / iters);
        }
        t[2] = best / weights;
      }
      for (int kern = 0; kern < (only ? 0 : amx ? 2 : 1); ++kern) {
        g_iq_amx_min_m = kern ? -1 : 0;
        const long iters = std::max<long>(3, (long)(4e8 / (weights * (kern ? 1 + M / 16 : M))));
        double best = 1e30;
        for (int rep = 0; rep < 5; ++rep) {
          const uint64_t c0 = cyc(fd);
          for (long i = 0; i < iters; ++i) gemv(W.m, A.a, y.data(), N, 0, W.m.npanels(), false);
          best = std::min(best, (double)(cyc(fd) - c0) / iters);
        }
        t[kern] = best / weights;
      }
      if (amx)
        fmt::print("{:<7} {:5} {:9.4f} {:9.4f} {:9.4f}\n", wfmt_name(fmt), M, t[0], t[1], t[2]);
      else
        fmt::print("{:<7} {:5} {:9.4f} {:>9}\n", wfmt_name(fmt), M, t[0], "-");
    }
  }
  return 0;
}

// The bf16 (or AMX-INT8) i-quant kernel at 16..512 rows: core cycles per weight and per (weight, 64 rows)
// (the weights of `copies` matrices in turn: copies x N x K past the caches models a prefill's weight stream)
int bench_rows(int64_t N, int64_t K, const char* fmtname, int copies) {
  const int fd = perf_fd();
  if (!amx_available()) return fmt::print("no AMX-BF16\n"), 1;
  const bool i8 = !strncmp(fmtname, "i8:", 3);  // the AMX-INT8 kernel (gemm_iq_amx) instead
  if (i8) fmtname += 3;
  if (fd < 0) {
    perror("perf_event_open");
    return 1;
  }
  WFmt fmt = WFmt::IQ2XXS;
  for (WFmt f : {WFmt::IQ2XXS, WFmt::IQ2XS, WFmt::IQ2S, WFmt::IQ3XXS, WFmt::IQ1S})
    if (!strcmp(fmtname, wfmt_name(f))) fmt = f;
  std::mt19937 rng(11);
  std::normal_distribution<float> nd(0, 1);
  std::vector<Mat> W(copies);
  for (auto& w : W) make(w, fmt, random_rows(wfmt_gguf_type(fmt), N, K, rng), N, K);
  const double weights = (double)W[0].m.Np * W[0].m.Kp;
  fmt::print("{} kernel, {} N = {}, K = {}, {} matrices: cycles per weight (per weight and 64 rows)\n{:>5}",
             i8 ? "AMX-INT8" : "bf16", wfmt_name(fmt), N, K, copies, "rows");
  fmt::print("\n");
  for (int M : {16, 32, 64, 96, 128, 192, 256, 384, 512}) {
    std::vector<float> x((size_t)M * K);
    for (auto& v : x) v = nd(rng);
    ActBuf A;
    make_act(A, i8 ? fmt : WFmt::E8S, x, M, K);
    std::vector<float> y((size_t)M * N);
    fmt::print("{:5}", M);
    const long iters = std::max<long>(copies, (long)(2e8 / (weights * (1 + M / 16))));
    double best = 1e30;
    for (int rep = 0; rep < 5; ++rep) {
      const uint64_t c0 = cyc(fd);
      for (long i = 0; i < iters; ++i)
        if (i8)
          gemm_iq_amx(W[i % copies].m, A.a, y.data(), N, 0, W[0].m.npanels(), false, 0, -1);
        else
          gemm_iq_bf16(W[i % copies].m, A.a.h, A.a.Kp, M, y.data(), N, 0, W[0].m.npanels(), false);
      best = std::min(best, (double)(cyc(fd) - c0) / iters);
    }
    fmt::print("  {:7.4f} ({:6.4f})\n", best / weights, best / weights / ((M + 63) / 64));
  }
  return 0;
}

int dump(const char* path, const char* name, int64_t row0, int64_t nrows, const char* out) {
  Gguf g;
  g.add(path);
  const GgufTensor* t = g.find(name);
  XENO_CHECK(t, "{}: no tensor {}", path, name);
  const int64_t K = t->dims[0], rows = t->elements() / K;
  XENO_CHECK(row0 >= 0 && row0 + nrows <= rows, "{} has {} rows of {}", name, rows, K);
  const size_t stride = gg_bytes(t->type, K);
  std::vector<uint8_t> raw((size_t)nrows * stride);
  g.read(*t, (uint64_t)row0 * stride, raw.data(), raw.size());
  std::vector<float> f((size_t)nrows * K);
  for (int64_t r = 0; r < nrows; ++r)
    gguf_dequant_row(t->type, raw.data() + (size_t)r * stride, K, f.data() + (size_t)r * K);
  WFmt fmt;
  if (gguf_wfmt(t->type, fmt)) {  // the same rows through the panels
    Mat W;
    make(W, fmt, raw, nrows, K);
    std::vector<float> p(f.size());
    unpack_to_f32(W.m, p.data());
    XENO_CHECK(same(p.data(), f.data(), f.size()), "{}: the panels' values differ from the rows'", name);
  }
  FILE* fo = fopen(out, "wb");
  XENO_CHECK(fo && fwrite(f.data(), 4, f.size(), fo) == f.size() && fclose(fo) == 0, "write {}", out);
  fmt::print("{} [{}, {} x {}]: rows {}..{} -> {}\n", name, gg_type_name(t->type), rows, K, row0, (row0 + nrows - 1),
             out);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc >= 2 && !strcmp(argv[1], "bench"))
    return bench(argc > 3 ? atoll(argv[2]) : 64, argc > 3 ? atoll(argv[3]) : 2304, argc > 4 ? argv[4] : nullptr);
  if (argc >= 6 && !strcmp(argv[1], "bench_rows"))
    return bench_rows(atoll(argv[2]), atoll(argv[3]), argv[4], atoi(argv[5]));
  if (argc == 7 && !strcmp(argv[1], "dump")) return dump(argv[2], argv[3], atoll(argv[4]), atoll(argv[5]), argv[6]);
  g_errors = argc == 2 && !strcmp(argv[1], "--errors");
  std::mt19937 rng(3);
  for (WFmt fmt :
       {WFmt::IQ2XXS, WFmt::IQ2XS, WFmt::IQ2S, WFmt::IQ3XXS, WFmt::IQ1S, WFmt::Q5K, WFmt::Q8B, WFmt::Q2K, WFmt::Q6K}) {
    check_format(fmt, 64, 512, rng);
    check_format(fmt, 37, 1024, rng);  // a last panel of 5 rows, 3 panels
    check_format(fmt, 16, 256, rng);
  }
  check_format(WFmt::Q8B, 24, 96, rng);  // K padded to the chunk
  for (WFmt fmt : {WFmt::IQ2XXS, WFmt::IQ2XS, WFmt::IQ2S, WFmt::IQ3XXS, WFmt::IQ1S}) {
    check_bf16_rows(fmt, 37, 1024, rng);
    check_bf16_rows(fmt, 48, 2304, rng);  // 4 passes of 64 rows per super pass: 257 rows and more take two
    check_bf16_rows(fmt, 16, 5120, rng);  // 2 per super pass: from 129 rows two, from 257 three
  }
  check_mxfp4(rng);
  return test_finish("all checks passed");
}
