// CEEPUQ format v4 code definition (kernels/cpu/ceepuq.h), CPU only:
//  1. the bit-level decoder ceepuq::decode_tile == a naive bit-by-bit model of the definition (the windows of
//     ceepuq.h), on random tile bytes at K = 2, 3, 4;
//  2. the encoder's label view agrees with it: unpack_states → labels, table[value_index(label)] == decode_tile,
//     pack_symbols(labels) == the bytes, and every ring transition is a trellis edge
//     (pred_state(label_t) == survivor(label_{t-1}));
//  3. seq_pos / seq_rc are inverse bijections of a tile;
//  4. viterbi_ref (tail-biting) returns a ring path whose decode reproduces cb[state] and its squared error;
//  5. a random matrix record (every region rate K2 = 4..8): decode_matrix == per-tile decode × scales, record size;
//  6. paired rings (v4): decode_tile / unpack_states with the partner == a bit model of the 512-symbol ring (the two
//     tiles' streams back to back, wrapped), seam transitions are trellis edges, viterbi_ref at T = 512 decodes back,
//     and a paired record (integer and half-rate regions) through decode_matrix == the bit model read straight from
//     the pair blobs' contiguous ring streams; pair_tile_get / put round trip.
//   build/tests/test_ceepuq_code      ends with "all ok"
#include <fmt/format.h>

#include <cmath>
#include <cstring>
#include <random>
#include <vector>

#include "core/common.h"
#include "kernels/cpu/ceepuq.h"

using namespace xeno;

// Product byte (A ⊗ B / lo ⊗ hi before the table mask) of position t of a 256-symbol ring.
static unsigned naive_product(const uint8_t* tb, int K, int t) {
  auto bit = [&](int base, int nbits, int i) {
    i = ((i % nbits) + nbits) % nbits;
    return (tb[base + (i >> 3)] >> (i & 7)) & 1;
  };
  unsigned lo = 0, hi = 0;
  if (K == 3) {  // A: 8 bits of the 2-bit plane ending at bit 2t + 2, B: 8 bits of the 1-bit plane ending at bit t + 1
    for (int i = 0; i < 8; ++i)
      lo |= (unsigned)bit(0, 512, 2 * t + 2 - 8 + i) << i, hi |= (unsigned)bit(64, 256, t + 1 - 8 + i) << i;
  } else {
    unsigned w = 0;
    for (int i = 0; i < 16; ++i) w |= (unsigned)bit(0, 256 * K, (t + 1) * K - 16 + i) << i;
    lo = w & 255, hi = w >> 8;
  }
  return ceepuq::gf256_mul((uint8_t)lo, (uint8_t)hi);
}
static int8_t naive_code(const uint8_t* tb, int K, const int8_t* table, int t) {
  return table[naive_product(tb, K, t) & (ceepuq::table_size(K) - 1)];
}

// The same definition on a pair ring: tile `which` (0 / 1) of the ring A || B, stream bits wrapping over both tiles.
static int8_t naive_pair_code(const uint8_t* const tb[2], int which, int K, const int8_t* table, int t) {
  auto bit = [&](int base, int nbits, int i) {  // bit i of the ring stream made of each tile's plane at `base`
    i = ((i % (2 * nbits)) + 2 * nbits) % (2 * nbits);
    const uint8_t* p = tb[i / nbits];
    i %= nbits;
    return (p[base + (i >> 3)] >> (i & 7)) & 1;
  };
  unsigned lo = 0, hi = 0;
  const int g = which * ceepuq::kT + t;
  if (K == 3) {
    for (int i = 0; i < 8; ++i)
      lo |= (unsigned)bit(0, 512, 2 * g + 2 - 8 + i) << i, hi |= (unsigned)bit(64, 256, g + 1 - 8 + i) << i;
  } else {
    unsigned w = 0;
    for (int i = 0; i < 16; ++i) w |= (unsigned)bit(0, 256 * K, (g + 1) * K - 16 + i) << i;
    lo = w & 255, hi = w >> 8;
  }
  return table[ceepuq::gf256_mul((uint8_t)lo, (uint8_t)hi) & (ceepuq::table_size(K) - 1)];
}

// The definition on a ring stored as its contiguous streams of n symbols (a paired record's blob, ceepuq.h): s0 = the
// K-bit stream (K = 3: the 2-bit plane stream, 2n bits), s1 = the K = 3 1-bit plane stream (n bits); position g.
static int8_t naive_stream_code(const uint8_t* s0, const uint8_t* s1, int n, int K, const int8_t* table, int g) {
  auto bit = [&](const uint8_t* p, int nbits, int i) {
    i = ((i % nbits) + nbits) % nbits;
    return (p[i >> 3] >> (i & 7)) & 1;
  };
  unsigned lo = 0, hi = 0;
  if (K == 3) {
    for (int i = 0; i < 8; ++i)
      lo |= (unsigned)bit(s0, 2 * n, 2 * g + 2 - 8 + i) << i, hi |= (unsigned)bit(s1, n, g + 1 - 8 + i) << i;
  } else {
    unsigned w = 0;
    for (int i = 0; i < 16; ++i) w |= (unsigned)bit(s0, n * K, (g + 1) * K - 16 + i) << i;
    lo = w & 255, hi = w >> 8;
  }
  return table[ceepuq::gf256_mul((uint8_t)lo, (uint8_t)hi) & (ceepuq::table_size(K) - 1)];
}

int main() {
  std::mt19937 rng(7);
  int bad = 0;
  auto fail = [&](const char* what, int K, int i) {
    if (bad++ < 20) fmt::print("FAIL {} K={} at {}\n", what, K, i);
  };
  {  // s256 (ceepuq.h): K = 3 value 4·table[p & 63] + p − 128 of the product byte p; codebook, decoder, tables file
    std::vector<int8_t> table(64);
    for (auto& v : table) v = (int8_t)(rng() & 255);
    table[0] = -128, table[1] = 127;  // the value range ends
    const auto cb = ceepuq::state_codebook(table.data(), 3, true);
    int vmin = 0, vmax = 0;
    for (int tile = 0; tile < 200; ++tile) {
      uint32_t w[24];
      for (auto& x : w) x = rng();
      const uint8_t* tb = (const uint8_t*)w;
      int16_t codes[ceepuq::kT];
      uint16_t st[ceepuq::kT];
      ceepuq::decode_tile(tb, 3, table.data(), codes, nullptr, true);
      ceepuq::unpack_states(w, 3, st);
      for (int t = 0; t < ceepuq::kT; ++t) {
        const unsigned p = naive_product(tb, 3, t);
        if (codes[t] != 4 * table[p & 63] + (int)p - 128) fail("s256 decode_tile vs 4 t[p & 63] + p - 128", 3, t);
        if (codes[t] != cb[st[t]]) fail("s256 decode_tile vs cb[label]", 3, t);
        vmin = std::min(vmin, (int)codes[t]), vmax = std::max(vmax, (int)codes[t]);
      }
    }
    for (uint32_t s = 0; s < (1u << ceepuq::kL); ++s)
      vmin = std::min(vmin, (int)cb[s]), vmax = std::max(vmax, (int)cb[s]);
    int emin = 1 << 20, emax = -emin;  // every product byte is some label's
    for (int p = 0; p < 256; ++p)
      emin = std::min(emin, 4 * table[p & 63] + p - 128), emax = std::max(emax, 4 * table[p & 63] + p - 128);
    if (vmin != emin || vmax != emax || emin < -640) fail("s256 codebook range", 3, vmin);
    // tables file: K | kTabS256 for K = 3, scale[3] = scale[2] / 4
    const std::string path = "/tmp/xeno_test_s256_tables.bin";
    FILE* f = fopen(path.c_str(), "wb");
    for (int K = ceepuq::kMinK; K <= ceepuq::kMaxK; ++K) {
      const int32_t hdr[2] = {K | (K == 3 ? ceepuq::kTabS256 : 0), ceepuq::table_size(K)};
      const float sc = K == 3 ? 0.25f * 0.03f : 0.03f;
      std::vector<int8_t> t(ceepuq::table_size(K), (int8_t)K);
      if (K == 3) t = table;
      fwrite(hdr, 4, 2, f), fwrite(&sc, 4, 1, f), fwrite(t.data(), 1, t.size(), f);
    }
    fclose(f);
    ceepuq::Tables tbs;
    tbs.load(path);
    remove(path.c_str());
    if (!tbs.s256 || memcmp(tbs.cb[3].data(), cb.data(), cb.size() * 2) || tbs.cb[2][0] != 2)
      fail("s256 tables load", 3, 0);
    fmt::print("s256 K=3: decode_tile == 4 t[p & 63] + p - 128 == cb[label], range [{}, {}], tables file: {}\n", vmin,
               vmax, bad ? "FAIL" : "ok");
  }
  if (ceepuq::gf256_mul(0x57, 0x83) != 0xC1) fail("gf256_mul (FIPS-197 example)", 0, 0);
  for (int K = ceepuq::kMinK; K <= ceepuq::kMaxK; ++K) {
    std::vector<int8_t> table(ceepuq::table_size(K));
    for (auto& v : table) v = (int8_t)(rng() & 255);
    const auto cb = ceepuq::state_codebook(table.data(), K);
    const uint32_t surv = (1u << (ceepuq::kL - K)) - 1;
    for (int tile = 0; tile < 200; ++tile) {
      uint32_t w[32];
      for (int i = 0; i < K * 8; ++i) w[i] = rng();
      if (tile == 0) memset(w, 0, sizeof w);
      if (tile == 1) memset(w, 0xFF, sizeof w);
      const uint8_t* tb = (const uint8_t*)w;
      int16_t codes[ceepuq::kT];
      uint16_t st[ceepuq::kT];
      uint32_t w2[32];
      ceepuq::decode_tile(tb, K, table.data(), codes);
      ceepuq::unpack_states(w, K, st);
      ceepuq::pack_symbols(st, K, w2);
      if (memcmp(w, w2, K * 32)) fail("pack(unpack) != bytes", K, tile);
      for (int t = 0; t < ceepuq::kT; ++t) {
        if (codes[t] != naive_code(tb, K, table.data(), t)) fail("decode_tile vs naive model", K, t);
        if (codes[t] != cb[st[t]]) fail("decode_tile vs cb[label]", K, t);
        if (ceepuq::pred_state(st[t], K) != (st[(t + ceepuq::kT - 1) & (ceepuq::kT - 1)] & surv))
          fail("ring transition", K, t);
      }
    }
    // every label's predecessors: the 2^K labels p + j << (16 - K) of one survivor map to 2^K distinct predecessors
    std::vector<int> seen(surv + 1, 0);
    for (uint32_t s = 0; s < (1u << ceepuq::kL); ++s) seen[ceepuq::pred_state(s, K)]++;
    for (uint32_t p = 0; p <= surv; ++p)
      if (seen[p] != (1 << K)) {
        fail("pred_state not 2^K-to-1", K, (int)p);
        break;
      }
    // 3. sequence order
    std::vector<int> hit(ceepuq::kT, 0);
    for (int t = 0; t < ceepuq::kT; ++t) {
      int r, c;
      ceepuq::seq_rc(K, t, r, c);
      if (r < 0 || r > 15 || c < 0 || c > 15 || ceepuq::seq_pos(K, r, c) != t) fail("seq_pos(seq_rc(t)) != t", K, t);
      hit[16 * r + c]++;
    }
    for (int i = 0; i < ceepuq::kT; ++i)
      if (hit[i] != 1) fail("seq_rc not a bijection", K, i);
    // 4. viterbi_ref ring path
    std::normal_distribution<float> nd(0.f, 40.f);
    for (int tile = 0; tile < 2; ++tile) {
      float x[ceepuq::kT];
      for (auto& v : x) v = nd(rng);
      uint16_t st[ceepuq::kT];
      const double e = ceepuq::viterbi_ref(x, cb.data(), K, true, st);
      uint32_t w[32];
      int16_t codes[ceepuq::kT];
      ceepuq::pack_symbols(st, K, w);
      ceepuq::decode_tile((const uint8_t*)w, K, table.data(), codes);
      double e2 = 0;
      for (int t = 0; t < ceepuq::kT; ++t) {
        if (codes[t] != cb[st[t]]) fail("viterbi ring path decode", K, t);
        e2 += ((double)codes[t] - x[t]) * ((double)codes[t] - x[t]);
      }
      if (std::fabs(e - e2) > 1e-6 * e2) fail("viterbi error", K, tile);
    }
    // 6. paired rings
    for (int pair = 0; pair < 100; ++pair) {
      uint32_t w[2][32];
      for (int h = 0; h < 2; ++h)
        for (int i = 0; i < K * 8; ++i) w[h][i] = rng();
      const uint8_t* tbp[2] = {(const uint8_t*)w[0], (const uint8_t*)w[1]};
      uint16_t st[2][ceepuq::kT];
      for (int h = 0; h < 2; ++h) {
        int16_t codes[ceepuq::kT];
        uint32_t w2[32];
        ceepuq::decode_tile(tbp[h], K, table.data(), codes, tbp[h ^ 1]);
        ceepuq::unpack_states(w[h], K, st[h], w[h ^ 1]);
        ceepuq::pack_symbols(st[h], K, w2);
        if (memcmp(w[h], w2, K * 32)) fail("pair pack(unpack) != bytes", K, pair);
        for (int t = 0; t < ceepuq::kT; ++t) {
          if (codes[t] != naive_pair_code(tbp, h, K, table.data(), t)) fail("pair decode_tile vs ring model", K, t);
          if (codes[t] != cb[st[h][t]]) fail("pair decode_tile vs cb[label]", K, t);
        }
      }
      for (int g = 0; g < 2 * ceepuq::kT; ++g) {  // ring transitions across both seams
        const int gp = (g + 2 * ceepuq::kT - 1) % (2 * ceepuq::kT);
        if (ceepuq::pred_state(st[g / ceepuq::kT][g % ceepuq::kT], K) != (st[gp / ceepuq::kT][gp % ceepuq::kT] & surv))
          fail("pair ring transition", K, g);
      }
    }
    {  // viterbi_ref on a 512-symbol ring, decoded through the partners
      float x[2 * ceepuq::kT];
      for (auto& v : x) v = nd(rng);
      uint16_t st[2 * ceepuq::kT];
      const double e = ceepuq::viterbi_ref(x, cb.data(), K, true, st, 2 * ceepuq::kT);
      uint32_t w[2][32];
      for (int h = 0; h < 2; ++h) ceepuq::pack_symbols(st + h * ceepuq::kT, K, w[h]);
      double e2 = 0;
      for (int h = 0; h < 2; ++h) {
        int16_t codes[ceepuq::kT];
        ceepuq::decode_tile((const uint8_t*)w[h], K, table.data(), codes, (const uint8_t*)w[h ^ 1]);
        for (int t = 0; t < ceepuq::kT; ++t) {
          if (codes[t] != cb[st[h * ceepuq::kT + t]]) fail("pair viterbi path decode", K, t);
          e2 += ((double)codes[t] - x[h * ceepuq::kT + t]) * ((double)codes[t] - x[h * ceepuq::kT + t]);
        }
      }
      if (std::fabs(e - e2) > 1e-6 * e2) fail("pair viterbi error", K, 0);
    }
    fmt::print(
        "K={}: decode_tile == bit model == cb[label], pack/unpack, ring transitions, seq order, viterbi ring, "
        "paired rings: {}\n",
        K, bad ? "FAIL" : "ok");
  }
  // 5. a random record: every K2 = 4..8 region; 6. the same record paired
  for (int paired = 0; paired < 2; ++paired) {
    ceepuq::Tables tb;
    for (int K = ceepuq::kMinK; K <= ceepuq::kMaxK; ++K) {
      tb.table[K].resize(ceepuq::table_size(K));
      for (auto& v : tb.table[K]) v = (int8_t)(rng() & 255);
      tb.scale[K] = 0.01f * K;
    }
    const int N = 256, Kd = 640, nrb = N / 128, ncb = Kd / 128;
    std::vector<uint8_t> kmap(nrb * ncb);
    for (size_t i = 0; i < kmap.size(); ++i) kmap[i] = (uint8_t)(4 + i % 5);
    const size_t bytes = ceepuq::mat_record_bytes(N, Kd, kmap.data());
    std::vector<uint8_t> rec(bytes);
    for (auto& v : rec) v = (uint8_t)rng();
    ceepuq::MatHeader mh;
    mh.N = N, mh.Kd = Kd, mh.flags = paired ? ceepuq::kMatPaired : 0;
    memcpy(rec.data(), &mh, sizeof mh);
    memcpy(rec.data() + sizeof mh, kmap.data(), kmap.size());
    uint16_t* rs = (uint16_t*)(rec.data() + sizeof mh + kmap.size());
    uint16_t* cs = rs + N;
    for (int i = 0; i < N; ++i) rs[i] = (uint16_t)(0x3C00 | (rng() & 0x3FF));
    for (int i = 0; i < ncb; ++i) cs[i] = (uint16_t)(0x3800 | (rng() & 0x3FF));
    std::vector<float> W((size_t)N * Kd);
    const size_t used = ceepuq::decode_matrix(rec.data(), tb, W.data());
    if (used != bytes) fail("decode_matrix size", 0, (int)used);
    if (ceepuq::mat_header_bytes(N, Kd) % 64) fail("header not 64 B-aligned", 0, 0);
    // tile streams by the layout's statement (ceepuq.h): strips in order, or (paired) pair blobs of 32·K2 bytes per
    // column tile holding tile (2i, ct) then (2i + 1, ct), a ring pair as its contiguous streams
    const uint8_t* tp = rec.data() + ceepuq::mat_header_bytes(N, Kd);
    const int ns = paired ? 2 : 1;
    for (int rt = 0; rt < N / 16; rt += ns)
      for (int ct = 0; ct < Kd / 16; ++ct) {
        const uint8_t K2 = kmap[(rt / 8) * ncb + ct / 8];
        for (int h = 0; h < ns; ++h) {
          const int r16 = rt + h, K = ceepuq::tile_K(K2, r16, ct);
          const bool ring = ceepuq::ring_partner(paired, K2, r16, N / 16) != r16;
          if (ring != (paired && (K2 == 6 || K2 == 8))) fail("ring_partner", K, r16);
          const uint8_t* s0 = ring ? tp : tp + (h ? 32 * ceepuq::tile_K(K2, rt, ct) : 0);
          const uint8_t* s1 = ring ? tp + 128 : s0 + 64;
          int16_t codes[ceepuq::kT];
          for (int t = 0; t < ceepuq::kT; ++t) {
            int r, c;
            ceepuq::seq_rc(K, t, r, c);
            codes[t] = naive_stream_code(s0, s1, ring ? 512 : 256, K, tb.table[K].data(), ring ? 256 * h + t : t);
            const float sc = tb.scale[K] * fp16_to_f32(cs[ct / 8]) * fp16_to_f32(rs[r16 * 16 + r]);
            const float v = (float)codes[t] * sc;
            if (memcmp(&v, &W[(size_t)(r16 * 16 + r) * Kd + ct * 16 + c], 4)) {
              fail("decode_matrix value", K, t);
              break;
            }
          }
          if (paired) {  // pair_tile_get / put round trip, and decode_tile through the partner == the stream model
            uint8_t own[128], prev[128], blob[256];
            ceepuq::pair_tile_get(tp, K2, r16, ct, own);
            ceepuq::pair_tile_get(tp, K2, r16 ^ 1, ct, prev);
            int16_t c2[ceepuq::kT];
            ceepuq::decode_tile(own, K, tb.table[K].data(), c2, ring ? prev : nullptr);
            if (memcmp(codes, c2, sizeof codes)) fail("pair_tile_get + decode_tile vs stream model", K, r16);
            memset(blob, 0, sizeof blob);
            ceepuq::pair_tile_put(blob, K2, rt, ct, h ? prev : own);
            ceepuq::pair_tile_put(blob, K2, rt + 1, ct, h ? own : prev);
            if (memcmp(blob, tp, 32 * K2)) fail("pair_tile_put(get) != blob", K, r16);
          }
        }
        tp += paired ? 32 * (size_t)K2 : ceepuq::tile_bytes(ceepuq::tile_K(K2, rt, ct));
      }
    fmt::print("record N={} Kd={} (K2 4..8){}: decode_matrix == bit model x scales, {} B: {}\n", N, Kd,
               paired ? " paired" : "", bytes, bad ? "FAIL" : "ok");
  }
  fmt::print("{}\n", bad ? "FAILURES" : "all ok");
  return bad ? 1 : 0;
}
