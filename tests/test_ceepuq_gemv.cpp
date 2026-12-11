// CEEPUQ engine MAC (kernels/cpu/ceepuq_gemv.h) on random format-v4 records (every region rate K2 = 4..8, half rates
// mixing K inside a 128-column block), unpaired (v3 layout) and paired (kMatPaired: ring pairs' strips interleaved,
// ceepuq.h):
//  1. decode_only's AMX B layout == ceepuq::decode_tile (+128) for every tile;
//  2. gemm_avx512 == the exact scalar reference (ceepuq::decode_tile codes, int32 sums, the kernel's float epilogue),
//     bit-identical, for M = 1..5, 16, 17, 33, 130 and row-strip sub-ranges, plain and accumulate, scales / block sums
//     block-major with a non-trivial stride (lds = M + 1), also with the tiles read from a framed copy at another
//     alignment (the kernels' `tiles` pointer); quantize_x == its scalar definition (per-128-block absmax scale,
//     round-to-nearest-even, the phase permutation, block sums);
//  3. gemm_amx and the large-M gemm_amx_lm == the same, bit-identical (AMX hosts; on others run under Intel SDE:
//     sde64 -spr -- build/tests/test_ceepuq_gemv --no-bench);
//  4. sanity: the result vs the float product W'·x (decode_matrix) — the int8 activation quantisation error only;
//  5. bench rows: core cycles per weight per region rate and path, and the break-even clock at the target's HBM
//     share per core (9480: 575/56 = 10.3 to 707/56 = 12.6 GB/s; --gbps LO[,HI] for other shares).
//   build/tests/test_ceepuq_gemv [--no-bench] [--gbps LO[,HI]]      ends with "all ok"
#include <fmt/format.h>
#include <linux/perf_event.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "core/common.h"
#include "kernels/cpu/ceepuq_gemv.h"
#include "kernels/cpu/gemm_amx.h"

using namespace xeno;

namespace {

struct Record {
  std::vector<uint8_t> buf;  // 64 B-aligned storage
  uint8_t* rec = nullptr;
  int N = 0, Kd = 0;
  bool paired = false;
  // codes (ceepuq::decode_tile, sequence order) of tile (rt, ct): strip layout, or the pair blobs of a paired record
  // (ceepuq::pair_tile_get, the ring partner through the blob)
  void tile_codes(const ceepuq::Tables& tb, int rt, int ct, int16_t* codes) const {
    const int ncb = Kd / 128, ns = paired ? 2 : 1;
    const uint8_t* kmap = rec + sizeof(ceepuq::MatHeader);
    const uint8_t* tp = rec + ceepuq::mat_header_bytes(N, Kd);
    for (int r = 0; r < rt - rt % ns; r += ns)
      for (int cb = 0; cb < ncb; ++cb) tp += 128 * (size_t)ns * kmap[(r / 8) * ncb + cb];
    for (int c = 0; c < ct; ++c) {
      const uint8_t K2 = kmap[(rt / 8) * ncb + c / 8];
      tp += paired ? 32 * (size_t)K2 : ceepuq::tile_bytes(ceepuq::tile_K(K2, rt, c));
    }
    const uint8_t K2 = kmap[(rt / 8) * ncb + ct / 8];
    const int K = ceepuq::tile_K(K2, rt, ct), pr = ceepuq::ring_partner(paired, K2, rt, N / 16);
    if (!paired) return ceepuq::decode_tile(tp, K, tb.table[K].data(), codes, nullptr, tb.s256);
    uint8_t own[128], prev[128];
    ceepuq::pair_tile_get(tp, K2, rt, ct, own);
    ceepuq::pair_tile_get(tp, K2, pr, ct, prev);
    ceepuq::decode_tile(own, K, tb.table[K].data(), codes, pr != rt ? prev : nullptr, tb.s256);
  }
};

Record make_record(int N, int Kd, std::mt19937& rng, int variant, bool paired = false) {
  Record R;
  R.N = N, R.Kd = Kd, R.paired = paired;
  const int nrb = N / 128, ncb = Kd / 128;
  std::vector<uint8_t> kmap((size_t)nrb * ncb);
  for (size_t i = 0; i < kmap.size(); ++i) kmap[i] = (uint8_t)(variant == 0 ? 4 + (i % 5) : 4 + rng() % 5);
  const size_t bytes = ceepuq::mat_record_bytes(N, Kd, kmap.data());
  R.buf.assign(bytes + 128, 0);
  R.rec = R.buf.data() + (64 - ((uintptr_t)R.buf.data() & 63));
  for (size_t i = 0; i < bytes; ++i) R.rec[i] = (uint8_t)rng();
  memset(R.rec + bytes - ceepuq::kRecTail, 0, ceepuq::kRecTail);
  ceepuq::MatHeader mh;
  mh.N = N, mh.Kd = Kd, mh.flags = paired ? ceepuq::kMatPaired : 0;
  memcpy(R.rec, &mh, sizeof mh);
  memcpy(R.rec + sizeof mh, kmap.data(), kmap.size());
  uint16_t* rs = (uint16_t*)(R.rec + sizeof mh + kmap.size());
  uint16_t* cs = rs + N;
  for (int i = 0; i < N; ++i) rs[i] = (uint16_t)(0x3C00 | (rng() & 0x3FF));
  for (int i = 0; i < ncb; ++i) cs[i] = (uint16_t)(0x3800 | (rng() & 0x3FF));
  return R;
}

// exact reference: Y[m][row] over strips [rt0, rt1) with the kernels' arithmetic
void reference(const Record& R, const ceepuq::Tables& tb, const int8_t* q, const float* s, const int32_t* bsum, int lds,
               int M, float* Y, int64_t ldy, int rt0, int rt1, bool accumulate) {
  const int N = R.N, Kd = R.Kd, ncb = Kd / 128;
  const uint8_t* kmap = R.rec + sizeof(ceepuq::MatHeader);
  const uint16_t* rs = (const uint16_t*)(kmap + (size_t)(N / 128) * ncb);
  const uint16_t* cs = rs + N;
  // integer weights in the permuted column order of q (s256 tables: units of scale[3], K = 2, 4 codes × 4;
  // ceepuq_gemv.h)
  std::vector<int16_t> W((size_t)N * Kd);
  for (int rt = 0; rt < N / 16; ++rt)
    for (int ct = 0; ct < Kd / 16; ++ct) {
      const int K = ceepuq::tile_K(kmap[(rt / 8) * ncb + ct / 8], rt, ct);
      int16_t codes[ceepuq::kT];
      R.tile_codes(tb, rt, ct, codes);
      for (int t = 0; t < ceepuq::kT; ++t) {
        int r, c;
        ceepuq::seq_rc(K, t, r, c);
        W[(size_t)(rt * 16 + r) * Kd + ct * 16 + 4 * (c & 3) + (c >> 2)] =
            (int16_t)(tb.s256 && K != 3 ? 4 * codes[t] : codes[t]);  // natural col c → permuted
      }
    }
  for (int m = 0; m < M; ++m)
    for (int row = rt0 * 16; row < rt1 * 16; ++row) {
      float acc = 0;
      for (int cb = 0; cb < ncb; ++cb) {
        int32_t d = 0;
        for (int k = cb * 128; k < cb * 128 + 128; ++k) d += (int32_t)W[(size_t)row * Kd + k] * q[(size_t)m * Kd + k];
        (void)bsum;
        const float f = (tb.s256 ? tb.scale[3] : tb.scale[2]) * fp16_to_f32(cs[cb]);
        acc = std::fma((float)d, f * s[(size_t)cb * lds + m], acc);
      }
      float& y = Y[(int64_t)m * ldy + row];
      const float rsr = fp16_to_f32(rs[row]);
      y = accumulate ? std::fma(acc, rsr, y) : acc * rsr;
    }
}

// quantize_x's definition, scalar: per 128-block amax, q = nearbyint(x · (127 / amax)) in the phase-permuted order.
// Returns the number of mismatching q / s / bsum entries.
int check_quantize(const float* x, int M, int Kd, const int8_t* q, const float* s, const int32_t* bsum, int lds) {
  const int nb = Kd / 128;
  int bad = 0;
  for (int m = 0; m < M; ++m)
    for (int b = 0; b < nb; ++b) {
      const float* xb = x + (size_t)m * Kd + 128 * b;
      float amax = 0;
      for (int k = 0; k < 128; ++k) amax = std::max(amax, std::fabs(xb[k]));
      const float inv = amax > 0 ? 127.f / amax : 0.f;
      if (s[(size_t)b * lds + m] != amax / 127.f) ++bad;
      int32_t sum[2] = {0, 0};  // over the even / odd column tiles
      for (int ct = 0; ct < 8; ++ct)
        for (int ph = 0; ph < 4; ++ph)
          for (int i = 0; i < 4; ++i) {
            const float v = std::nearbyint(xb[16 * ct + 4 * i + ph] * inv);
            if (!(std::fabs(v) <= 127.f)) ++bad;  // the kernel's saturating pack must never engage
            const int8_t e = (int8_t)v;
            if (q[(size_t)m * Kd + 128 * b + 16 * ct + 4 * ph + i] != e) ++bad;
            sum[ct & 1] += e;
          }
      if (bsum[(size_t)b * lds + m] != ceepuq::bsum_pack(sum[0], sum[1])) ++bad;
      if (ceepuq::bsum_even(bsum[(size_t)b * lds + m]) != sum[0] ||
          ceepuq::bsum_odd(bsum[(size_t)b * lds + m]) != sum[1])
        ++bad;
    }
  return bad;
}

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

}  // namespace

int main(int argc, char** argv) {
  bool bench = true;
  double bw_lo = 575.0 / 56, bw_hi = 707.0 / 56;  // GB/s of weights per core
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--no-bench") {
      bench = false;
    } else if (a == "--gbps" && i + 1 < argc) {
      const std::string v = argv[++i];
      bw_lo = atof(v.c_str());
      bw_hi = v.find(',') != std::string::npos ? atof(v.c_str() + v.find(',') + 1) : std::max(bw_lo, bw_hi);
    } else {
      fmt::print(stderr, "usage: test_ceepuq_gemv [--no-bench] [--gbps LO[,HI]]\n");
      return 2;
    }
  }
  std::mt19937 rng(3);
  ceepuq::Tables tb;
  for (int K = ceepuq::kMinK; K <= ceepuq::kMaxK; ++K) {
    tb.table[K].resize(ceepuq::table_size(K));
    for (auto& v : tb.table[K]) v = (int8_t)((int)(rng() % 255) - 127);
    tb.scale[K] = 0.0271f;
  }
  ceepuq::DecodeConsts C;
  ceepuq::make_decode_consts(tb, C);
  const bool amx = amx_int8_available();
  int bad = 0;
  // every check with the v4 tables and with the same tables as s256 (ceepuq.h: K = 3 in quarter units)
  ceepuq::Tables tbs = tb;
  tbs.s256 = true, tbs.scale[3] = tb.scale[2] / 4;
  for (int mode = 0; mode < 2; ++mode) {
    const ceepuq::Tables& tbm = mode ? tbs : tb;
    ceepuq::DecodeConsts Cm;
    ceepuq::make_decode_consts(tbm, Cm);
    const char* tn = mode ? " s256" : "";
    const int shapes[][2] = {{256, 640}, {512, 1024}};
    for (int pv = 0; pv < 4; ++pv)
      for (auto& sh : shapes) {
        const int N = sh[0], Kd = sh[1], v = pv & 1;
        const bool paired = pv >> 1;
        Record R = make_record(N, Kd, rng, v, paired);
        // 1. decode layout
        {
          alignas(64) uint8_t sink[4096];
          const int ncb = Kd / 128;
          const uint8_t* kmap = R.rec + sizeof(ceepuq::MatHeader);
          bool ok = true;
          for (int rt = 0; rt < N / 16 && ok; ++rt) {
            // sink: the strip's last 8 tiles (paired records: one ring pair; strip rt at + 2048·(rt & 1))
            const bool pair = paired && !(rt & 1);
            ceepuq::decode_only(R.rec, Cm, rt, rt + 1 + pair, sink);
            for (int r16 = rt; r16 <= rt + pair; ++r16)
              for (int ct = Kd / 16 - 8; ct < Kd / 16; ++ct) {
                const int K = ceepuq::tile_K(kmap[(r16 / 8) * ncb + ct / 8], r16, ct);
                int16_t codes[ceepuq::kT];
                R.tile_codes(tb, r16, ct, codes);  // u8 codes (s256: the same table lookup)
                for (int t = 0; t < ceepuq::kT; ++t) {
                  int r, c;
                  ceepuq::seq_rc(K, t, r, c);
                  const int ph = c & 3, m = 4 * r + (c >> 2);
                  if (sink[2048 * (paired && (r16 & 1)) + ((ct & 7) * 4 + ph) * 64 + m] != (uint8_t)(codes[t] + 128))
                    ok = false;
                }
              }
          }
          fmt::print("N={} Kd={} {}{}{}: decode_only layout == decode_tile: {}\n", N, Kd, v ? "random K2" : "K2 cycle",
                     paired ? " paired" : "", tn, ok ? "exact" : "MISMATCH");
          bad += !ok;
        }
        // 2-4. MAC paths
        for (int M : {1, 2, 3, 4, 5, 16, 17, 33, 130}) {
          std::vector<float> x((size_t)M * Kd);
          std::normal_distribution<float> nd;
          for (auto& e : x) e = nd(rng);
          if (M >= 2) std::fill(x.begin() + Kd, x.begin() + Kd + 128, 0.f);  // an all-zero block (s = 0, q = 0)
          if (M >= 3) x[(size_t)2 * Kd + 77] = -12.f;                        // a lone extreme at an odd position
          const int lds = M + 1;  // block-major with padding: the stride must be honoured everywhere
          std::vector<int8_t> q((size_t)M * Kd);
          std::vector<float> s((size_t)lds * (Kd / 128), -7.f);
          std::vector<int32_t> bsum((size_t)lds * (Kd / 128), -7);
          ceepuq::quantize_x(x.data(), M, Kd, q.data(), s.data(), bsum.data(), lds);
          if (const int nq = check_quantize(x.data(), M, Kd, q.data(), s.data(), bsum.data(), lds)) {
            ++bad;
            fmt::print("N={} Kd={} M={}: quantize_x vs scalar definition: {} mismatches\n", N, Kd, M, nq);
          }
          // whole record; a lone odd first strip; a lone even last strip (paired records decode ring pairs together)
          const int ranges[][2] = {{0, N / 16}, {3, N / 16 - 2}, {2, N / 16 - 1}};
          for (auto& rg : ranges)
            for (int accum = 0; accum < 2; ++accum) {
              const int64_t ldy = N + 16;
              std::vector<float> Y0((size_t)M * ldy), Y1, Y2;
              for (auto& e : Y0) e = nd(rng);
              Y1 = Y0, Y2 = Y0;
              std::vector<float> Yr = Y0;
              reference(R, tbm, q.data(), s.data(), bsum.data(), lds, M, Yr.data(), ldy, rg[0], rg[1], accum);
              ceepuq::gemm_avx512(R.rec, Cm, q.data(), s.data(), bsum.data(), lds, M, Y1.data(), ldy, rg[0], rg[1],
                                  accum);
              const bool ok1 = !memcmp(Yr.data(), Y1.data(), Yr.size() * 4);
              bool ok2 = true;
              if (amx) {
                ceepuq::gemm_amx(R.rec, Cm, q.data(), s.data(), bsum.data(), lds, M, Y2.data(), ldy, rg[0], rg[1],
                                 accum);
                ok2 = !memcmp(Yr.data(), Y2.data(), Yr.size() * 4);
              }
              // the tiles from a copy (ceepuq_gemv.h `tiles`): the strips' bytes (ring pairs whole) framed by kRecTail
              // bytes of the record on either side, 5 B past a cache line, poison beyond the frame
              const int ncb = Kd / 128, a0 = paired ? rg[0] & ~1 : rg[0];
              const int b0 = paired ? std::min(N / 16, (rg[1] + 1) & ~1) : rg[1];
              const uint8_t* kmap = R.rec + sizeof(ceepuq::MatHeader);
              const size_t o0 = ceepuq::strip_offset(kmap, ncb, 0, a0),
                           tb = ceepuq::strip_offset(kmap, ncb, 0, b0) - o0;
              const size_t fr = ceepuq::kRecTail;
              std::vector<uint8_t> cp(tb + 2 * fr + 192, 0xa5);
              uint8_t* c0 = cp.data() + (64 - ((uintptr_t)cp.data() & 63)) + 5;
              memcpy(c0, R.rec + ceepuq::mat_header_bytes(N, Kd) + o0 - fr, tb + 2 * fr);
              std::vector<float> Y3 = Y0, Y4 = Y0;
              ceepuq::gemm_avx512(R.rec, Cm, q.data(), s.data(), bsum.data(), lds, M, Y3.data(), ldy, rg[0], rg[1],
                                  accum, c0 + fr);
              const bool ok3 = !memcmp(Yr.data(), Y3.data(), Yr.size() * 4);
              bool ok4 = true;
              if (amx) {
                ceepuq::gemm_amx(R.rec, Cm, q.data(), s.data(), bsum.data(), lds, M, Y4.data(), ldy, rg[0], rg[1],
                                 accum, c0 + fr);
                ok4 = !memcmp(Yr.data(), Y4.data(), Yr.size() * 4);
              }
              // the large-M AMX kernel (one decode per block for all the tokens): from the record and from the copy;
              // q ends at row M, so the last group of 16 goes through the kernel's padded copy
              bool ok5 = true, ok6 = true;
              if (amx) {
                std::vector<float> Y5 = Y0, Y6 = Y0;
                ceepuq::gemm_amx_lm(R.rec, Cm, q.data(), s.data(), bsum.data(), lds, M, Y5.data(), ldy, rg[0], rg[1],
                                    accum);
                ceepuq::gemm_amx_lm(R.rec, Cm, q.data(), s.data(), bsum.data(), lds, M, Y6.data(), ldy, rg[0], rg[1],
                                    accum, c0 + fr);
                ok5 = !memcmp(Yr.data(), Y5.data(), Yr.size() * 4), ok6 = !memcmp(Yr.data(), Y6.data(), Yr.size() * 4);
                if (!ok5 || !ok6)
                  fmt::print("N={} Kd={} M={} strips {}-{} accum {}: gemm_amx_lm {}, from the tiles copy {}\n", N, Kd,
                             M, rg[0], rg[1], accum, ok5 ? "exact" : "DIFFER", ok6 ? "exact" : "DIFFER");
              }
              if (!ok1 || !ok2 || !ok3 || !ok4 || !ok5 || !ok6) {
                ++bad;
                fmt::print("N={} Kd={} M={} strips {}-{} accum {}: avx512 {}, amx {}; tiles copy: avx512 {}, amx {}\n",
                           N, Kd, M, rg[0], rg[1], accum, ok1 ? "exact" : "DIFFER",
                           amx ? (ok2 ? "exact" : "DIFFER") : "n/a", ok3 ? "exact" : "DIFFER",
                           amx ? (ok4 ? "exact" : "DIFFER") : "n/a");
              }
            }
          if (M == 3) {  // 4. vs the float product (decode_matrix; columns natural)
            std::vector<float> W((size_t)N * Kd), Y((size_t)M * N);
            ceepuq::decode_matrix(R.rec, tbm, W.data());
            ceepuq::gemm_avx512(R.rec, Cm, q.data(), s.data(), bsum.data(), lds, M, Y.data(), N, 0, N / 16, false);
            double e2 = 0, r2 = 0;
            for (int m = 0; m < M; ++m)
              for (int r = 0; r < N; ++r) {
                double ref = 0;
                for (int k = 0; k < Kd; ++k) ref += (double)W[(size_t)r * Kd + k] * x[(size_t)m * Kd + k];
                e2 += (Y[(size_t)m * N + r] - ref) * (Y[(size_t)m * N + r] - ref);
                r2 += ref * ref;
              }
            fmt::print("N={} Kd={}: int8-activation result vs float W'x: rel err {:.2e}\n", N, Kd, std::sqrt(e2 / r2));
            if (!(std::sqrt(e2 / r2) < 0.02)) ++bad;
          }
        }
        fmt::print("N={} Kd={} {}{}{}: gemm_avx512 == reference{}: {}\n", N, Kd, v ? "random K2" : "K2 cycle",
                   paired ? " paired" : "", tn, amx ? ", gemm_amx == reference" : " (no AMX: amx path not run)",
                   bad ? "FAIL" : "bit-exact");
      }
  }
  // 5. timing: core cycles (perf_event) per weight of one 2048 × 2048 record per region rate, and
  // the clock at which one core keeps up with its share of the socket's HBM: f_be = cyc/w · 8 · BW_core / bpw (GHz).
  // 9480: 56 cores share the socket's ~575 (McCalpin) – 707 (MLC SNC4) GB/s, BW_core = 10.3 – 12.6 GB/s (the socket
  // is at its HBM ceiling, not at the per-core 20 GB/s). L2/L3-resident (1-2 MB): compute-bound by construction.
  if (bench) {
    perf_event_attr pa{};
    pa.type = PERF_TYPE_HARDWARE, pa.size = sizeof(pa), pa.config = PERF_COUNT_HW_CPU_CYCLES;
    pa.exclude_kernel = 1, pa.exclude_hv = 1;
    const int pfd = (int)syscall(SYS_perf_event_open, &pa, 0, -1, -1, 0);
    auto cycles = [&]() -> uint64_t {
      uint64_t v = 0;
      if (pfd < 0 || read(pfd, &v, 8) != 8) return 0;
      return v;
    };
    fmt::print("break-even clocks at {:.2f}-{:.2f} GB/s of weights per core\n", bw_lo, bw_hi);
    const int N = 2048, Kd = 2048;
    ceepuq::DecodeConsts Cs;  // s256 rows: the regions with K = 3 tiles (K2 5..7)
    ceepuq::make_decode_consts(tbs, Cs);
    for (int K2 = 4; K2 <= 8; ++K2)
      for (int pi = 0; pi < 2; ++pi) {
        const bool paired = pi == 1;
        Record R = make_record(N, Kd, rng, 0, paired);
        memset(R.rec + sizeof(ceepuq::MatHeader), K2, (size_t)(N / 128) * (Kd / 128));
        const int MX = 16;
        std::vector<float> x((size_t)MX * Kd), s((size_t)MX * (Kd / 128)), Y((size_t)MX * N);
        std::normal_distribution<float> nd;
        for (auto& e : x) e = nd(rng);
        std::vector<int8_t> q((size_t)MX * Kd);
        std::vector<int32_t> bsum((size_t)MX * (Kd / 128));
        ceepuq::quantize_x(x.data(), MX, Kd, q.data(), s.data(), bsum.data(), MX);
        alignas(64) uint8_t sink[4096];
        auto t = [&](const char* name, int T, auto f) {
          double best = 1e30;
          for (int r = 0; r < 7; ++r) {
            const uint64_t c0 = cycles();
            const double t0 = now();
            f();
            const double dt = now() - t0;
            const uint64_t c1 = cycles();
            best = std::min(best, pfd >= 0 ? (double)(c1 - c0) : dt * 1e9);
          }
          const double cw = best / ((double)N * Kd), bpw = K2 / 2.0;
          fmt::print("bench {:<12} K={:.1f}{} T={:<2} {} {:.4f} /weight  {:.2f} /tile  {:.4f} /(weight*token){}", name,
                     bpw, paired ? " paired" : "       ", T, pfd >= 0 ? "cyc" : "ns ", cw, cw * 256, cw / T,
                     pfd >= 0 ? "" : "\n");
          if (pfd >= 0) fmt::print("  break-even {:.2f}-{:.2f} GHz\n", cw * 8 * bw_lo / bpw, cw * 8 * bw_hi / bpw);
        };
        t("decode_only", 1, [&] { ceepuq::decode_only(R.rec, C, 0, N / 16, sink); });
        const bool s3 = K2 >= 5 && K2 <= 7;
        for (int T : {1, 4}) {
          t("gemm_avx512", T, [&] {
            ceepuq::gemm_avx512(R.rec, C, q.data(), s.data(), bsum.data(), MX, T, Y.data(), N, 0, N / 16, false);
          });
          if (s3)
            t("avx512 s256", T, [&] {
              ceepuq::gemm_avx512(R.rec, Cs, q.data(), s.data(), bsum.data(), MX, T, Y.data(), N, 0, N / 16, false);
            });
        }
        if (amx)
          for (int T : {1, 4, 16}) {
            t("gemm_amx", T, [&] {
              ceepuq::gemm_amx(R.rec, C, q.data(), s.data(), bsum.data(), MX, T, Y.data(), N, 0, N / 16, false);
            });
            if (s3)
              t("amx s256", T, [&] {
                ceepuq::gemm_amx(R.rec, Cs, q.data(), s.data(), bsum.data(), MX, T, Y.data(), N, 0, N / 16, false);
              });
          }
      }
    if (pfd >= 0) close(pfd);
  }
  fmt::print("{}\n", bad ? "FAILURES" : "all ok");
  return bad ? 1 : 0;
}
