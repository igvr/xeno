// CEEPUQ AVX-512 VNNI MAC path (ceepuq_gemv.h): decode constants, activation quantisation, the per-call metadata
// gather and the strip kernels of 1..4 token rows, plus the decode-only kernel the benchmarks time.
#include "kernels/cpu/ceepuq_gemv.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "core/check.h"
#include "core/common.h"
#include "core/trace.h"

namespace xeno::ceepuq {

void make_decode_consts(const Tables& tb, DecodeConsts& c) {
  c.s256 = tb.s256;
  for (int K = kMinK; K <= kMaxK; ++K) {
    const float want = tb.s256 && K == 3 ? tb.scale[kMinK] / 4 : tb.scale[kMinK];  // s256: K = 3 in quarter units
    XENO_CHECK(tb.scale[K] == want, "CEEPUQ tables: one table scale for every K (format v3; K={} {} vs {})", K,
               tb.scale[K], want);
    const int n = (int)tb.table[K].size();
    for (int i = 0; i < 128; ++i) c.tab[K][i] = (uint8_t)(tb.table[K][i & (n - 1)] + 128);
  }
  c.tscale = tb.s256 ? tb.scale[3] : tb.scale[kMinK];
  for (int m = 0; m < 64; ++m) c.rot1[m] = (uint8_t)((m - 1) & 63);
  for (int q = 0; q < 8; ++q)
    for (int b = 0; b < 8; ++b) {
      c.idxr[8 * q + b] = (uint8_t)((4 * q - 1 + b) & 31);
      c.idxe[8 * q + b] = (uint8_t)((4 * q - 1 + b) & 63);
      c.idxo[8 * q + b] = (uint8_t)((32 + 4 * q - 1 + b) & 63);  // bytes ≥ 64 (q = 7, b > 4): not read by the shifts
    }
  for (int j = 0; j < 4; ++j)
    for (int q = 0; q < 8; ++q)
      for (int l = 0; l < 8; ++l) c.cb3[j][8 * q + l] = (uint8_t)(4 * l + j + 1);
}

void quantize_x(const float* x, int M, int Kd, int8_t* q, float* s, int32_t* bsum, int lds) {
  XENO_CHECK(Kd % kBlk == 0 && lds >= M, "quantize_x: Kd {} (multiple of {}), lds {} >= M {}", Kd, kBlk, lds, M);
  const int nb = Kd / kBlk;
  for (int m = 0; m < M; ++m)
    for (int b = 0; b < nb; ++b)
      quantize_block(x + (size_t)m * Kd + (size_t)b * kBlk, q + (size_t)m * Kd + (size_t)b * kBlk, s + (size_t)b * lds + m,
                     bsum + (size_t)b * lds + m);
}

namespace {

// Record view: header fields and the byte offset of each row strip (a 128-column region of rate K2 holds 8 tiles per
// strip, half of them floor(K2/2), half ceil: 128·K2 bytes). A paired record interleaves the strips of each ring pair
// (2i, 2i + 1) by column tile (ceepuq.h): the pair decodes block by block from one stream (decode_block L = 1, 2).
// ph: the row phase of a node slice (ceepuq.h slice_record): strip rt reads kmap row (rt + ph) / 8 and the half-rate
// parity of rt + ph; rows, row scales and outputs stay local (ph is even in a paired record, so the pair and
// layout parities of rt are its source's).
struct RecView {
  int N, Kd, ncb, ph;
  bool paired;
  const uint8_t* kmap;
  const uint16_t* rs;
  const uint16_t* cs;
  const uint8_t* tiles;
  explicit RecView(const uint8_t* rec) {
    MatHeader mh;
    memcpy(&mh, rec, sizeof(mh));
    N = mh.N, Kd = mh.Kd, ncb = Kd / kBlk, ph = mat_phase(mh.flags), paired = mh.flags & kMatPaired;
    XENO_CHECK(!paired || ph % 2 == 0, "CEEPUQ record: odd row phase {} in a paired record", ph);
    kmap = rec + sizeof(MatHeader);
    rs = (const uint16_t*)(kmap + (size_t)mat_kmap_rows(N, ph) * ncb);
    cs = rs + N;
    tiles = rec + mat_header_bytes(N, Kd, ph);
  }
  uint8_t k2(int rt, int cb) const { return kmap[(size_t)((rt + ph) >> 3) * ncb + cb]; }
  // byte offset of strip rt's first tile (paired: of its ring pair), and of the end of strips up to rt1 (paired: ring
  // pairs whole)
  size_t off(int rt) const { return strip_offset(kmap, ncb, ph, paired ? rt & ~1 : rt); }
  size_t end_off(int rt1) const { return strip_offset(kmap, ncb, ph, paired ? std::min(N / 16, (rt1 + 1) & ~1) : rt1); }
  const uint8_t* strip(int rt) const { return tiles + off(rt); }
  // decode_block layout of strip rt and the strips decoded together from rt (rt < rt1): a ring pair, or one strip
  int layout(int rt) const { return paired ? 1 + (rt & 1) : 0; }
  int group(int rt, int rt1) const { return paired && !(rt & 1) && rt + 1 < rt1 ? 2 : 1; }
};

// Runtime layout dispatch of decode_block (the layout is fixed per strip; the switch sits outside the tile code).
// decode_only's: the windows of the AMX paths (ceepuq_simd.h W).
template <class F>
CEEPUQ_INLINE const uint8_t* decode_block_l(int L, const uint8_t* tp, int KA, int KB, const DecodeRegs& R, F&& sink) {
  if (L == 0) return decode_block<0, false, true>(tp, (const char*)tp, KA, KB, R, sink);
  if (L == 1) return decode_block<1, false, true>(tp, (const char*)tp, KA, KB, R, sink);
  return decode_block<2, false, true>(tp, (const char*)tp, KA, KB, R, sink);
}

// Dense per-call metadata (ceepuq_gemv.h): g[cb·M + m] = (tscale·cs[cb])·s[m][cb], nb128 / nbe / nbo [cb·M + m] = 128 ×
// the total / even half / odd half of the block sums of (m, cb).
struct Gathered {
  static constexpr int kMax = kGemmMetaMax;  // (Kd / 128) · M entries
  alignas(64) float g[kMax];
  alignas(64) int32_t nb128[kMax];
  alignas(64) int32_t nbe[kMax], nbo[kMax];
};
void gather(const uint16_t* cs, int nb, float tscale, const float* s, const int32_t* bsum, int lds, int M, Gathered& G) {
  XENO_CHECK(nb * M <= Gathered::kMax, "ceepuq gemm: {} blocks × {} rows exceed the metadata table", nb, M);
  for (int c0 = 0; c0 < nb; c0 += 16) {
    const int n = std::min(16, nb - c0);
    alignas(64) float f[16];
    _mm512_store_ps(f, col_scales16(cs + c0, n, tscale));
    for (int j = 0; j < n; ++j) {
      const int cb = c0 + j;
      for (int m = 0; m < M; ++m) {
        const int32_t b = bsum[(size_t)cb * lds + m];
        G.g[cb * M + m] = f[j] * s[(size_t)cb * lds + m];
        G.nb128[cb * M + m] = 128 * bsum_all(b), G.nbe[cb * M + m] = 128 * bsum_even(b), G.nbo[cb * M + m] = 128 * bsum_odd(b);
      }
    }
  }
}

// One strip rt from tp (layout L); g / nb128: rows m0.. of the dense table, stride M (entry (m, cb) at cb·M + m).
// Returns the pointer past the strip's blocks (L = 1, 2: past its pair's).
// PS (s256 tables): the K = 3 tiles' product bytes into a second accumulator, D = 4 (C − 128 Σx) + (Cp − 128 Σx₃)
// (nbe / nbo: Gathered).
template <int MT, int L, bool PS>
const uint8_t* strip_avx512(const RecView& V, const DecodeRegs& R, int rt, const uint8_t* tp, const uint8_t* end, size_t dist,
                            const int8_t* q, const float* g, const int32_t* nb128, const int32_t* nbe, const int32_t* nbo,
                            int M, float* Y, int64_t ldy, bool accumulate) {
  const int nb = V.Kd / 128;
  __m512 accf[MT];
  for (int m = 0; m < MT; ++m) accf[m] = _mm512_setzero_ps();
  for (int cb = 0; cb < nb; ++cb) {
    const uint8_t K2 = V.k2(rt, cb);
    const char* pf = stream_pf_block(tp, (size_t)(L == 0 ? 128 : 256) * K2, end, dist);
    __m512i acc[4][MT];  // one chain per phase (VPDPBUSD latency)
    __m512i accp[2][MT];  // PS: product bytes, two chains
    for (int ph = 0; ph < 4; ++ph)
      for (int m = 0; m < MT; ++m) acc[ph][m] = _mm512_setzero_si512();
    if constexpr (PS)
      for (int j = 0; j < 2; ++j)
        for (int m = 0; m < MT; ++m) accp[j][m] = _mm512_setzero_si512();
    const int8_t* qb = q + 128 * cb;
    const int KA = tile_K(K2, rt + V.ph, 8 * cb), KB = tile_K(K2, rt + V.ph, 8 * cb + 1);
    auto mac = [&](int c8, const __m512i(&v)[4]) __attribute__((always_inline)) {
      for (int ph = 0; ph < 4; ++ph)
        for (int m = 0; m < MT; ++m)
          acc[ph][m] = _mm512_dpbusd_epi32(acc[ph][m], v[ph], _mm512_set1_epi32(*(const int32_t*)(qb + (size_t)m * V.Kd + 16 * c8 + 4 * ph)));
    };
    if constexpr (PS)
      tp = decode_block<L, true>(tp, pf, KA, KB, R, [&](int c8, const __m512i(&v)[4], const __m512i* p) __attribute__((always_inline)) {
        mac(c8, v);
        if (p)
          for (int ph = 0; ph < 4; ++ph)
            for (int m = 0; m < MT; ++m)
              accp[ph & 1][m] = _mm512_dpbusd_epi32(accp[ph & 1][m], p[ph], _mm512_set1_epi32(*(const int32_t*)(qb + (size_t)m * V.Kd + 16 * c8 + 4 * ph)));
      });
    else
      tp = decode_block<L>(tp, pf, KA, KB, R, mac);
    for (int m = 0; m < MT; ++m) {
      const __m512i S = _mm512_add_epi32(_mm512_add_epi32(acc[0][m], acc[1][m]), _mm512_add_epi32(acc[2][m], acc[3][m]));
      __m512i D = _mm512_sub_epi32(S, _mm512_set1_epi32(nb128[cb * M + m]));
      if constexpr (PS)
        D = _mm512_add_epi32(_mm512_slli_epi32(D, 2),
                             _mm512_sub_epi32(_mm512_add_epi32(accp[0][m], accp[1][m]),
                                              _mm512_set1_epi32(nb3(KA, KB, nb128[cb * M + m], nbe[cb * M + m], nbo[cb * M + m]))));
      accf[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(D), _mm512_set1_ps(g[cb * M + m]), accf[m]);
    }
  }
  // rs[row] once per strip (explicit FMA when accumulating: both paths and the reference must round alike)
  const __m512 rsv = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(V.rs + rt * 16)));
  for (int m = 0; m < MT; ++m) {
    float* y = Y + (int64_t)m * ldy + rt * 16;
    _mm512_storeu_ps(y, accumulate ? _mm512_fmadd_ps(accf[m], rsv, _mm512_loadu_ps(y)) : _mm512_mul_ps(accf[m], rsv));
  }
  return tp;
}

// A ring pair's strips rt, rt + 1 (paired record, tp = the pair), tile by tile (decode_pair_block). VPDPBUSD chains per
// strip: one per phase at MT ≤ 2, two at MT = 3, 4 (phases 0, 2 / 1, 3: 4·MT accumulators live, like the single
// strip's); integer sums, so the result is bit-identical in any grouping. The float block sums live in L1 (touched
// once per 16 tiles; in registers the second strip's MT zmm push the decode constants out of the tile loop: 300 spill
// reloads at MT = 4). Returns the pointer past the pair.
template <int MT, bool PS>
const uint8_t* pair_avx512(const RecView& V, const DecodeRegs& R, int rt, const uint8_t* tp, const uint8_t* end, size_t dist,
                           const int8_t* q, const float* g, const int32_t* nb128, const int32_t* nbe, const int32_t* nbo,
                           int M, float* Y, int64_t ldy, bool accumulate) {
  const int nb = V.Kd / 128;
  constexpr int NC = MT <= 2 ? 4 : 2;  // VPDPBUSD chains per strip
  alignas(64) float accm[2][MT][16] = {};
  for (int cb = 0; cb < nb; ++cb) {
    const uint8_t K2 = V.k2(rt, cb);
    const char* pf = stream_pf_block(tp, (size_t)256 * K2, end, dist);
    __m512i acc[2][NC][MT];
    __m512i accp[2][MT];  // PS: product bytes, one chain per strip
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < NC; ++j)
        for (int m = 0; m < MT; ++m) acc[i][j][m] = _mm512_setzero_si512();
    if constexpr (PS)
      for (int i = 0; i < 2; ++i)
        for (int m = 0; m < MT; ++m) accp[i][m] = _mm512_setzero_si512();
    const int8_t* qb = q + 128 * cb;
    const int KA = tile_K(K2, rt + V.ph, 8 * cb), KB = tile_K(K2, rt + V.ph, 8 * cb + 1);
    auto mac = [&](int i, int c8, const __m512i(&v)[4]) __attribute__((always_inline)) {
      // both strips multiply the same activations: an opaque pointer per strip keeps gcc from keeping the 32·MT
      // broadcasts live from one strip's tile to the other's (CSE across the strips: 600 zmm spills at MT = 4)
      const int8_t* qs = qb;
      asm("" : "+r"(qs));
      for (int ph = 0; ph < 4; ++ph)
        for (int m = 0; m < MT; ++m)
          acc[i][ph % NC][m] = _mm512_dpbusd_epi32(acc[i][ph % NC][m], v[ph], _mm512_set1_epi32(*(const int32_t*)(qs + (size_t)m * V.Kd + 16 * c8 + 4 * ph)));
    };
    if constexpr (PS)
      tp = decode_pair_block<true>(tp, pf, KA, KB, R, [&](int i, int c8, const __m512i(&v)[4], const __m512i* p) __attribute__((always_inline)) {
        mac(i, c8, v);
        if (p) {
          const int8_t* qs = qb;
          asm("" : "+r"(qs));
          for (int ph = 0; ph < 4; ++ph)
            for (int m = 0; m < MT; ++m)
              accp[i][m] = _mm512_dpbusd_epi32(accp[i][m], p[ph], _mm512_set1_epi32(*(const int32_t*)(qs + (size_t)m * V.Kd + 16 * c8 + 4 * ph)));
        }
      });
    else
      tp = decode_pair_block(tp, pf, KA, KB, R, mac);
    for (int i = 0; i < 2; ++i)
      for (int m = 0; m < MT; ++m) {
        __m512i S = _mm512_add_epi32(acc[i][0][m], acc[i][1][m]);
        if constexpr (NC == 4) S = _mm512_add_epi32(S, _mm512_add_epi32(acc[i][2][m], acc[i][3][m]));
        __m512i D = _mm512_sub_epi32(S, _mm512_set1_epi32(nb128[cb * M + m]));
        if constexpr (PS) {  // strip i's rates: the odd strip's are swapped
          const int ka = i ? KB : KA, kb = i ? KA : KB;
          D = _mm512_add_epi32(_mm512_slli_epi32(D, 2),
                               _mm512_sub_epi32(accp[i][m], _mm512_set1_epi32(nb3(ka, kb, nb128[cb * M + m], nbe[cb * M + m], nbo[cb * M + m]))));
        }
        float* a = accm[i][m];
        asm("" : "+r"(a));  // no register promotion of the L1 sums across the block loop
        _mm512_store_ps(a, _mm512_fmadd_ps(_mm512_cvtepi32_ps(D), _mm512_set1_ps(g[cb * M + m]), _mm512_load_ps(a)));
      }
  }
  for (int i = 0; i < 2; ++i) {
    const __m512 rsv = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(V.rs + (rt + i) * 16)));
    for (int m = 0; m < MT; ++m) {
      float* y = Y + (int64_t)m * ldy + (rt + i) * 16;
      const __m512 a = _mm512_load_ps(accm[i][m]);
      _mm512_storeu_ps(y, accumulate ? _mm512_fmadd_ps(a, rsv, _mm512_loadu_ps(y)) : _mm512_mul_ps(a, rsv));
    }
  }
  return tp;
}

}  // namespace

void gemm_avx512(const uint8_t* rec, const DecodeConsts& C, const int8_t* q, const float* s, const int32_t* bsum, int lds,
                 int M, float* Y, int64_t ldy, int rt0, int rt1, bool accumulate, const uint8_t* tiles) {
  ZoneScoped;
  ZoneValue(M);
  XENO_CHECK(lds >= M, "gemm_avx512: lds {} < M {}", lds, M);
  if (rt1 <= rt0 || M <= 0) return;
  const RecView V(rec);
  const DecodeRegs R(C);
  Gathered G;
  gather(V.cs, V.ncb, C.tscale, s, bsum, lds, M, G);
  const size_t o0 = V.off(rt0);
  const uint8_t* tp = tiles ? tiles : V.tiles + o0;  // the strips are read in order from here (ceepuq_gemv.h)
  const size_t pf_dist = kStreamPrefetch;
  const uint8_t* const pf_end = stream_pf_start(tp, tp + (V.end_off(rt1) - o0), pf_dist);
  for (int rt = rt0; rt < rt1;) {
    const int L = V.layout(rt), ns = V.group(rt, rt1);
    const uint8_t* end = tp;
    for (int m0 = 0; m0 < M; m0 += 4) {
      const int mt = std::min(4, M - m0);
      const int8_t* qm = q + (size_t)m0 * V.Kd;
      const float* gm = G.g + m0;  // rows m0.. of every block are at + m0 (stride M)
      const int32_t *nm = G.nb128 + m0, *ne = G.nbe + m0, *no = G.nbo + m0;
      float* ym = Y + (int64_t)m0 * ldy;
      auto run = [&]<int MT, bool PS>() {
        if (ns == 2) end = pair_avx512<MT, PS>(V, R, rt, tp, pf_end, pf_dist, qm, gm, nm, ne, no, M, ym, ldy, accumulate);
        else if (L == 0) end = strip_avx512<MT, 0, PS>(V, R, rt, tp, pf_end, pf_dist, qm, gm, nm, ne, no, M, ym, ldy, accumulate);
        else if (L == 1) end = strip_avx512<MT, 1, PS>(V, R, rt, tp, pf_end, pf_dist, qm, gm, nm, ne, no, M, ym, ldy, accumulate);
        else end = strip_avx512<MT, 2, PS>(V, R, rt, tp, pf_end, pf_dist, qm, gm, nm, ne, no, M, ym, ldy, accumulate);
      };
      auto run_mt = [&]<bool PS>() {
        switch (mt) {
          case 1: run.template operator()<1, PS>(); break;
          case 2: run.template operator()<2, PS>(); break;
          case 3: run.template operator()<3, PS>(); break;
          default: run.template operator()<4, PS>(); break;
        }
      };
      if (C.s256) run_mt.template operator()<true>();
      else run_mt.template operator()<false>();
    }
    tp = end, rt += ns;  // a lone even strip of a pair (ns = 1, L = 1) is the range's last
  }
}

void decode_only(const uint8_t* rec, const DecodeConsts& C, int rt0, int rt1, uint8_t* sink) {
  const RecView V(rec);
  const DecodeRegs R(C);
  auto store = [&](int i, int c8, const __m512i(&v)[4]) __attribute__((always_inline)) {
    for (int ph = 0; ph < 4; ++ph) _mm512_store_si512(sink + 2048 * i + (c8 * 4 + ph) * 64, v[ph]);
  };
  const uint8_t* tp = V.strip(rt0);
  for (int rt = rt0; rt < rt1;) {
    const int L = V.layout(rt), ns = V.group(rt, rt1);
    for (int cb = 0; cb < V.ncb; ++cb) {
      const uint8_t K2 = V.k2(rt, cb);
      if (ns == 2)
        tp = decode_pair_block<false, true>(tp, (const char*)tp, tile_K(K2, rt + V.ph, 8 * cb), tile_K(K2, rt + V.ph, 8 * cb + 1), R, store);
      else
        tp = decode_block_l(L, tp, tile_K(K2, rt + V.ph, 8 * cb), tile_K(K2, rt + V.ph, 8 * cb + 1), R, [&](int c8, const __m512i(&v)[4]) __attribute__((always_inline)) { store(L >> 1, c8, v); });
    }
    rt += ns;
  }
}

}  // namespace xeno::ceepuq
