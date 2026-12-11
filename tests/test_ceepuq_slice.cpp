// CEEPUQ node slices (kernels/cpu/ceepuq.h slice_record, row phase): a standalone record of strips [rt0, rt1) of a
// matrix record decodes (decode_matrix) to exactly rows [16 rt0, 16 rt1) of the source's decode, bit for bit, for
// random records — every region rate K2 = 4..8 (half rates mix K inside a 128-column block), unpaired and paired
// (kMatPaired ring pairs), v4 and s256 tables, random tile bytes (every bit pattern is a valid trellis code), random
// kmap / row / column scales — over:
//   * every even strip range of a small record, and every range of an unpaired one (odd phases);
//   * the engine's node splits (model/dsv4_ceepuq.cpp load_ceepuq): w1 / w3 rows by ring pairs over 1..8 nodes for
//     I = 2048 and 2304 (DSV4.1: 18 strips per node, phases 0 / 2 / 4 / 6); w2 rows on the canonical 16-row panel
//     split, 128-row aligned (D = 4096 over 1, 2, 4, 8 nodes, 5120 also over 5);
//   * slices of slices (the phase composes).
// Also: decode_matrix's byte count == slice_record's == mat_record_bytes(N, Kd, kmap, ph), and the slice's tiles are
// one contiguous range of the source's (strip_offset).
// Portable (no intrinsics): runs on any host, e.g. natively on arm64.
//   build/tests/test_ceepuq_slice      ends with "test_ceepuq_slice: N slices checked, PASS"
#include <fmt/format.h>

#include <cmath>
#include <cstring>
#include <random>
#include <vector>

#include "core/common.h"
#include "kernels/cpu/ceepuq.h"

using namespace xeno;

namespace {

int g_fail = 0;
void fail(const char* what, int a, int b) {
  if (g_fail++ < 20) fmt::print("FAIL {} ({}, {})\n", what, a, b);
}

ceepuq::Tables make_tables(std::mt19937& rng, bool s256) {
  ceepuq::Tables tb;
  tb.s256 = s256;
  for (int K = ceepuq::kMinK; K <= ceepuq::kMaxK; ++K) {
    tb.table[K].resize(ceepuq::table_size(K));
    for (auto& v : tb.table[K]) v = (int8_t)(rng() % 255 - 127);
    tb.scale[K] = 0.0123f;
  }
  if (s256) tb.scale[3] = tb.scale[2] / 4;
  return tb;
}

struct Rec {
  std::vector<uint8_t> buf;
  uint8_t* rec = nullptr;
  size_t bytes = 0;
};
Rec make_record(int N, int Kd, bool paired, std::mt19937& rng) {
  Rec R;
  const int ncb = Kd / 128;
  std::vector<uint8_t> kmap((size_t)(N / 128) * ncb);
  for (auto& k : kmap) k = (uint8_t)(4 + rng() % 5);
  R.bytes = ceepuq::mat_record_bytes(N, Kd, kmap.data());
  R.buf.assign(R.bytes + 64, 0);
  R.rec = R.buf.data() + (64 - ((uintptr_t)R.buf.data() & 63));
  for (size_t i = 0; i < R.bytes; ++i) R.rec[i] = (uint8_t)rng();
  memset(R.rec + R.bytes - ceepuq::kRecTail, 0, ceepuq::kRecTail);
  ceepuq::MatHeader mh;
  mh.N = N, mh.Kd = (uint16_t)Kd, mh.flags = paired ? ceepuq::kMatPaired : 0;
  memcpy(R.rec, &mh, sizeof mh);
  memcpy(R.rec + sizeof mh, kmap.data(), kmap.size());
  uint16_t* rs = (uint16_t*)(R.rec + sizeof mh + kmap.size());
  for (int i = 0; i < N + ncb; ++i) rs[i] = (uint16_t)(0x3800 | (rng() & 0x7FF));  // row then col scales, 0.5 .. 2
  memset(R.rec + sizeof mh + kmap.size() + 2 * (size_t)(N + ncb), 0,
         ceepuq::mat_header_bytes(N, Kd) - (sizeof mh + kmap.size() + 2 * (size_t)(N + ncb)));
  return R;
}

Rec slice(const uint8_t* rec, int rt0, int rt1) {
  Rec S;
  S.bytes = ceepuq::slice_record(rec, rt0, rt1, nullptr);
  S.buf.assign(S.bytes + 64, 0xCD);
  S.rec = S.buf.data() + (64 - ((uintptr_t)S.buf.data() & 63));
  const size_t b = ceepuq::slice_record(rec, rt0, rt1, S.rec);
  if (b != S.bytes) fail("slice_record size", (int)b, (int)S.bytes);
  return S;
}

// slice [rt0, rt1) of `src` (decoded: W, N rows) against W's rows; returns the slice for nesting
Rec check_slice(const uint8_t* src, const std::vector<float>& W, int Kd, const ceepuq::Tables& tb, int rt0, int rt1) {
  Rec S = slice(src, rt0, rt1);
  ceepuq::MatHeader mh;
  memcpy(&mh, S.rec, sizeof mh);
  const int n = rt1 - rt0, ph = ceepuq::mat_phase(mh.flags);
  if (mh.N != 16 * n || mh.Kd != Kd) fail("slice header", mh.N, mh.Kd);
  const size_t rb = ceepuq::mat_record_bytes(mh.N, Kd, S.rec + sizeof mh, ph);
  if (rb != S.bytes) fail("mat_record_bytes(slice)", (int)rb, (int)S.bytes);
  std::vector<float> Ws((size_t)mh.N * Kd, NAN);
  const size_t used = ceepuq::decode_matrix(S.rec, tb, Ws.data());
  if (used != S.bytes) fail("decode_matrix size of the slice", (int)used, (int)S.bytes);
  if (memcmp(Ws.data(), W.data() + (size_t)16 * rt0 * Kd, Ws.size() * 4)) fail("slice rows differ", rt0, rt1);
  // the slice's tiles are the source's bytes [strip_offset(rt0), strip_offset(rt1))
  ceepuq::MatHeader sh;
  memcpy(&sh, src, sizeof sh);
  const int sph = ceepuq::mat_phase(sh.flags), ncb = Kd / 128;
  const uint8_t* skm = src + sizeof sh;
  const uint8_t* st = src + ceepuq::mat_header_bytes(sh.N, Kd, sph);
  const size_t t0 = ceepuq::strip_offset(skm, ncb, sph, rt0), t1 = ceepuq::strip_offset(skm, ncb, sph, rt1);
  if (memcmp(S.rec + ceepuq::mat_header_bytes(mh.N, Kd, ph), st + t0, t1 - t0)) fail("slice tiles", rt0, rt1);
  return S;
}

}  // namespace

int main() {
  std::mt19937 rng(7);
  int nslices = 0;
  for (int s256 = 0; s256 < 2; ++s256) {
    const ceepuq::Tables tb = make_tables(rng, s256);
    for (int paired = 0; paired < 2; ++paired) {
      // small record: every admissible strip range
      {
        const int N = 384, Kd = 256;
        Rec R = make_record(N, Kd, paired, rng);
        std::vector<float> W((size_t)N * Kd);
        const size_t used = ceepuq::decode_matrix(R.rec, tb, W.data());
        if (used != R.bytes) fail("decode_matrix size", (int)used, (int)R.bytes);
        const int nrt = N / 16, step = paired ? 2 : 1;
        for (int a = 0; a < nrt; a += step)
          for (int b = a + step; b <= nrt; b += step, ++nslices) {
            Rec S = check_slice(R.rec, W, Kd, tb, a, b);
            // slices of the slice: the phase composes (every admissible sub-range of a few)
            if ((a * 7 + b) % 11 == 0) {
              std::vector<float> Ws(W.begin() + (size_t)16 * a * Kd, W.begin() + (size_t)16 * b * Kd);
              for (int c = 0; c < b - a; c += step)
                for (int d = c + step; d <= b - a; d += step, ++nslices) check_slice(S.rec, Ws, Kd, tb, c, d);
            }
          }
      }
      // the engine's node splits: w1 / w3 (I × D) by ring pairs, w2 (D × I) by 16-row panels (128-row aligned)
      for (int I : {2048, 2304}) {
        const int Kd = 512;  // D: the column count does not change the row geometry
        Rec R = make_record(I, Kd, paired, rng);
        std::vector<float> W((size_t)I * Kd);
        ceepuq::decode_matrix(R.rec, tb, W.data());
        for (int nn = 1; nn <= 8; ++nn) {
          const int P = I / 32;  // ring pairs
          for (int n = 0; n < nn; ++n, ++nslices) {
            const int p0 = P * n / nn, p1 = P * (n + 1) / nn;
            if (p1 > p0) check_slice(R.rec, W, Kd, tb, 2 * p0, 2 * p1);
          }
        }
      }
      for (int D : {4096, 5120}) {
        const int Kd = 256;
        Rec R = make_record(D, Kd, paired, rng);
        std::vector<float> W((size_t)D * Kd);
        ceepuq::decode_matrix(R.rec, tb, W.data());
        for (int nn : {1, 2, 4, 5, 8}) {
          const int P2 = D / 16;
          if ((P2 * 1 / nn) % 8) continue;  // the engine refuses this split (load_ceepuq): 4096 rows over 5 nodes
          for (int n = 0; n < nn; ++n, ++nslices) {
            const int p0 = P2 * n / nn, p1 = P2 * (n + 1) / nn;
            if (p0 % 8) fail("w2 node split not 128-row aligned", D, nn);
            check_slice(R.rec, W, Kd, tb, p0, p1);
          }
        }
      }
    }
  }
  fmt::print("test_ceepuq_slice: {} slices checked, {}\n", nslices, g_fail ? "FAIL" : "PASS");
  return g_fail ? 1 : 0;
}
