// CEEPUQ AMX MAC path (ceepuq_gemv.h; compiled with -mamx-tile -mamx-int8). Per (row strip, 128-column block): the 8
// tiles decode into a 2 KB L1 buffer = two AMX B tiles (16 VNNI rows × 64 B: tile c8 of the block, phase ph → row
// 4 (c8 & 3) + ph of B tile c8 >> 2), then C = A_lo·B_lo + A_hi·B_hi (TDPBSUD: signed x × u8 codes) for ≤ 16 tokens
// and the shared epilogue of the AVX-512 path (bit-identical results).
// Software pipeline: tile registers are not renamed and a TDPBSUD has ~50 cycles of latency, so block b uses the
// parity-b tile set (C, A, B_lo, B_hi = tmm p, 2 + p, 4 + 2p, 5 + 2p) and decode buffer, and its TILESTORED +
// epilogue are issued only after block b + 1's decode and products: the TMUL chain of one block runs under the next
// block's decode (≈ 60-100 cycles on p0/p5) instead of in series with it. A paired record's ring pair decodes both
// strips' block tile by tile (16 tiles), strip i into tile set i: each block's TMUL chains run under the next block's
// 16-tile decode.
// s256 tables (ceepuq_gemv.h): per parity tmm P = C (codes), 2 + P = Cp (product bytes), 4 + P = A, 6 + P = B (reloaded
// per product, as in Intel's GEMM example 20-14: B code lo, B p lo, B code hi, B p hi); the products decode into a
// second 2 KB buffer (zeros in the non-K = 3 tiles' slots of a half-rate block; blocks without K = 3 tiles skip Cp).
#include <algorithm>
#include <cstring>
#include <vector>

#include "core/check.h"
#include "core/common.h"
#include "core/trace.h"
#include "kernels/cpu/ceepuq_gemv.h"
#include "kernels/cpu/gemm_amx.h"

namespace xeno::ceepuq {

namespace {

struct alignas(64) TileCfg {
  uint8_t palette = 1, start_row = 0;
  uint8_t reserved[14] = {0};
  uint16_t colsb[16] = {0};
  uint8_t rows[16] = {0};
};

// GCC < 16 defines _tile_zero / _tile_loadd / _tile_dpbsud as macros that paste their tile argument into the asm
// text ("%%tmm" #dst), so a template parameter (tile set by parity P) does not assemble ("bad register name %tmmP");
// GCC 16 (the dev host) and clang take constant expressions. There: the same instructions with the tile number as an
// "i" operand (%c: no '$'); the loads clobber memory, since the B tiles come from a decode buffer written just before.
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ < 16
template <int T> inline void tile_zero() { __asm__ volatile("tilezero %%tmm%c0" ::"i"(T)); }
template <int T> inline void tile_loadd(const void* p, int64_t stride) {
  __asm__ volatile("tileloadd (%0,%1,1), %%tmm%c2" ::"r"(p), "r"(stride), "i"(T) : "memory");
}
template <int C, int A, int B> inline void tile_dpbsud() {
  __asm__ volatile("tdpbsud %%tmm%c0, %%tmm%c1, %%tmm%c2" ::"i"(B), "i"(A), "i"(C));
}
template <int T> inline void tile_stored(void* p, int64_t stride) {
  __asm__ volatile("tilestored %%tmm%c2, (%0,%1,1)" ::"r"(p), "r"(stride), "i"(T) : "memory");
}
#define CEEPUQ_TILE_ZERO(t) tile_zero<t>()
#define CEEPUQ_TILE_LOADD(t, p, s) tile_loadd<t>(p, s)
#define CEEPUQ_TILE_DPBSUD(c, a, b) tile_dpbsud<c, a, b>()
#define CEEPUQ_TILE_STORED(t, p, s) tile_stored<t>(p, s)
#else
#define CEEPUQ_TILE_ZERO(t) _tile_zero(t)
#define CEEPUQ_TILE_LOADD(t, p, s) _tile_loadd(t, p, s)
#define CEEPUQ_TILE_DPBSUD(c, a, b) _tile_dpbsud(c, a, b)
#define CEEPUQ_TILE_STORED(t, p, s) _tile_stored(t, p, s)
#endif

// parity p: tmm p = C (mr × 16 int32), 2 + p = A (mr × 64 int8), 4 + 2p / 5 + 2p = B_lo / B_hi (16 × 64 u8);
// s256: p = C, 2 + p = Cp, 4 + p = A (mr rows), 6 + p = B (16 rows)
void config(int mr, bool s256) {
  TileCfg cfg;
  for (int t = 0; t < 8; ++t) cfg.colsb[t] = 64, cfg.rows[t] = (uint8_t)(t < (s256 ? 6 : 4) ? mr : 16);
  amx_config(&cfg);
}

// tile numbers must be immediates
template <int P>
inline void block_products(const int8_t* a, int64_t lda, const uint8_t* b) {
  CEEPUQ_TILE_ZERO(P);
  CEEPUQ_TILE_LOADD(4 + 2 * P, b, 64);
  CEEPUQ_TILE_LOADD(5 + 2 * P, b + 1024, 64);
  CEEPUQ_TILE_LOADD(2 + P, a, lda);
  CEEPUQ_TILE_DPBSUD(P, 2 + P, 4 + 2 * P);
  CEEPUQ_TILE_LOADD(2 + P, a + 64, lda);
  CEEPUQ_TILE_DPBSUD(P, 2 + P, 5 + 2 * P);
}

// s256, k half h of a block: C += A_h·B_code_h, Cp += A_h·B_p_h (h = 0 first zeroes them); k3: the block has K = 3
// tiles (else Cp is not used)
template <int P>
inline void half_products_s256(const int8_t* a, int64_t lda, const uint8_t* b, const uint8_t* bp, bool k3, int h) {
  if (h == 0) {
    CEEPUQ_TILE_ZERO(P);
    if (k3) CEEPUQ_TILE_ZERO(2 + P);
  }
  CEEPUQ_TILE_LOADD(4 + P, a + 64 * h, lda);
  CEEPUQ_TILE_LOADD(6 + P, b + 1024 * h, 64);
  CEEPUQ_TILE_DPBSUD(P, 4 + P, 6 + P);
  if (k3) {
    CEEPUQ_TILE_LOADD(6 + P, bp + 1024 * h, 64);
    CEEPUQ_TILE_DPBSUD(2 + P, 4 + P, 6 + P);
  }
}

template <bool PS>
void gemm_amx_impl(const uint8_t* rec, const DecodeConsts& C, const int8_t* q, const float* s, const int32_t* bsum,
                   int lds, int M, float* Y, int64_t ldy, int rt0, int rt1, bool accumulate, const uint8_t* tiles_in);

}  // namespace

void gemm_amx(const uint8_t* rec, const DecodeConsts& C, const int8_t* q, const float* s, const int32_t* bsum, int lds,
              int M, float* Y, int64_t ldy, int rt0, int rt1, bool accumulate, const uint8_t* tiles) {
  ZoneScoped;
  ZoneValue(M);
  if (rt1 <= rt0 || M <= 0) return;
  XENO_CHECK(lds >= M, "gemm_amx: lds {} < M {}", lds, M);
  if (C.s256) gemm_amx_impl<true>(rec, C, q, s, bsum, lds, M, Y, ldy, rt0, rt1, accumulate, tiles);
  else gemm_amx_impl<false>(rec, C, q, s, bsum, lds, M, Y, ldy, rt0, rt1, accumulate, tiles);
}

namespace {

template <bool PS>
void gemm_amx_impl(const uint8_t* rec, const DecodeConsts& C, const int8_t* q, const float* s, const int32_t* bsum,
                   int lds, int M, float* Y, int64_t ldy, int rt0, int rt1, bool accumulate, const uint8_t* tiles_in) {
  MatHeader mh;
  memcpy(&mh, rec, sizeof(mh));
  const int N = mh.N, Kd = mh.Kd, ncb = Kd / kBlk;
  const bool paired = mh.flags & kMatPaired;
  // ph: row phase of a node slice (ceepuq.h slice_record): strip rt reads kmap row (rt + ph) / 8 and the half-rate
  // parity of rt + ph (even in a paired record); rows, row scales and outputs are local
  const int ph = mat_phase(mh.flags);
  XENO_CHECK(!paired || ph % 2 == 0, "CEEPUQ record: odd row phase {} in a paired record", ph);
  const uint8_t* kmap = rec + sizeof(MatHeader);
  const uint16_t* rs = (const uint16_t*)(kmap + (size_t)mat_kmap_rows(N, ph) * ncb);
  const uint16_t* cs = rs + N;
  const uint8_t* tiles = rec + mat_header_bytes(N, Kd, ph);
  auto k2 = [&](int rt, int cb) { return kmap[(size_t)((rt + ph) >> 3) * ncb + cb]; };
  // first tile byte of strip rt0 (paired records: of its ring pair, whose strips interleave by column tile: ceepuq.h);
  // tiles_in: the same bytes from a copy (ceepuq_gemv.h)
  const size_t o0 = strip_offset(kmap, ncb, ph, paired ? rt0 & ~1 : rt0);
  tiles = tiles_in ? tiles_in : tiles + o0;
  // the strips' last tile byte + 1 (paired: ring pairs whole)
  const uint8_t* const tiles_end = tiles + (strip_offset(kmap, ncb, ph, paired ? std::min(N / 16, (rt1 + 1) & ~1) : rt1) - o0);
  const DecodeRegs R(C);
  // dense per-call metadata (ceepuq_gemv.h): g[cb·M + m] = (tscale·cs[cb])·s[m][cb], nb128 / nbe / nbo = 128 × the
  // total / even half / odd half of the block sums of (m, cb)
  constexpr int kMax = kGemmMetaMax;
  XENO_CHECK(ncb * M <= kMax, "ceepuq gemm_amx: {} blocks × {} rows exceed the metadata table", ncb, M);
  alignas(64) float g[kMax];
  alignas(64) int32_t nb128[kMax];
  static thread_local int32_t nbe[kMax], nbo[kMax];
  for (int c0 = 0; c0 < ncb; c0 += 16) {
    const int n = std::min(16, ncb - c0);
    alignas(64) float f[16];
    _mm512_store_ps(f, col_scales16(cs + c0, n, C.tscale));
    for (int j = 0; j < n; ++j) {
      const int cb = c0 + j;
      for (int m = 0; m < M; ++m) {
        const int32_t b = bsum[(size_t)cb * lds + m];
        g[cb * M + m] = f[j] * s[(size_t)cb * lds + m];
        nb128[cb * M + m] = 128 * bsum_all(b);
        if constexpr (PS) nbe[cb * M + m] = 128 * bsum_even(b), nbo[cb * M + m] = 128 * bsum_odd(b);
      }
    }
  }
  alignas(64) uint8_t bbuf[2][2048];
  alignas(64) uint8_t pbuf[PS ? 2 : 1][PS ? 2048 : 64];
  alignas(64) int32_t cbuf[16 * 16], cpbuf[PS ? 16 * 16 : 16];
  // s256 block rates of strip r, block cb
  auto rates = [&](int r, int cb, int& ka, int& kb) {
    const uint8_t K2 = k2(r, cb);
    ka = tile_K(K2, r + ph, 8 * cb), kb = tile_K(K2, r + ph, 8 * cb + 1);
  };
  // tokens in chunks of ≤ 16 (one A tile); M > 16 (prefill) decodes each strip once per chunk
  for (int m0 = 0; m0 < M; m0 += 16) {
    const int mr = std::min(16, M - m0);
    config(mr, PS);
    const int8_t* qm = q + (size_t)m0 * Kd;
    const uint8_t* tp = tiles;
    const size_t pf_dist = kStreamPrefetch;
    const uint8_t* const pf_end = stream_pf_start(tp, tiles_end, pf_dist);
    for (int rt = rt0; rt < rt1;) {
      // strips decoded together: a ring pair of a paired record (tile by tile from one stream), else one strip;
      // L = decode_block layout of strip rt
      const int ns = paired && !(rt & 1) && rt + 1 < rt1 ? 2 : 1, L = paired ? 1 + (rt & 1) : 0;
      __m512 accf[2][16];
      for (int i = 0; i < 2; ++i)
        for (int r = 0; r < 16; ++r) accf[i][r] = _mm512_setzero_ps();
      // epilogue of block cb of strip rt + i from tile set p: C → cbuf,
      // accf[i][r] += float(C − 128·Σx) · (tscale·cs)·s[r][cb]   (s256: D = 4 (C − 128·Σx) + (Cp − nb3))
      auto flush = [&](int p, int cb, int i) {
        if (p & 1) _tile_stored(1, cbuf, 64);
        else _tile_stored(0, cbuf, 64);
        int ka = 0, kb = 0;
        if constexpr (PS) {
          rates(rt + i, cb, ka, kb);
          if (ka == 3 || kb == 3) {
            if (p & 1) _tile_stored(3, cpbuf, 64);
            else _tile_stored(2, cpbuf, 64);
          }
        }
        const bool k3 = ka == 3 || kb == 3;
        for (int r = 0; r < mr; ++r) {
          const int e = cb * M + m0 + r;
          __m512i D;
          if (PS && k3)  // D = 4 (C − 128·Σx) + (Cp − nb3)
            D = _mm512_sub_epi32(_mm512_add_epi32(_mm512_slli_epi32(_mm512_load_si512(cbuf + 16 * r), 2), _mm512_load_si512(cpbuf + 16 * r)),
                                 _mm512_set1_epi32(4 * nb128[e] + nb3(ka, kb, nb128[e], nbe[e], nbo[e])));
          else {
            D = _mm512_sub_epi32(_mm512_load_si512(cbuf + 16 * r), _mm512_set1_epi32(nb128[e]));
            if constexpr (PS) D = _mm512_slli_epi32(D, 2);
          }
          accf[i][r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(D), _mm512_set1_ps(g[e]), accf[i][r]);
        }
      };
      // products of block cb (codes in b) into tile set P
      auto products = [&]<int P>(int cb, const uint8_t* b) { block_products<P>(qm + (size_t)cb * 128, Kd, b); };
      // s256, mr ≤ 4 tokens: issued inside the decode — the previous block's epilogues after tile 1, the lo half's
      // products once its B rows are complete (tile 3), the hi half's after 7; more tokens: one burst after the decode
      // (the cheaper order on either side of 4 tokens by the SPR model)
      const bool il = mr <= 4;
      auto half = [&](int P, int cb, int h, const uint8_t* b, const uint8_t* bp, bool k3) __attribute__((always_inline)) {
        if (P) half_products_s256<1>(qm + (size_t)cb * 128, Kd, b, bp, k3, h);
        else half_products_s256<0>(qm + (size_t)cb * 128, Kd, b, bp, k3, h);
      };
      // s256 sink: the product bytes of a K = 3 tile, zeros in the other tiles' slots when the block has K = 3 tiles
      auto psink = [&](uint8_t* pb, int c8, const __m512i* pp, bool k3) __attribute__((always_inline)) {
        if (pp)
          for (int ph = 0; ph < 4; ++ph) _mm512_store_si512(pb + c8 * 256 + 64 * ph, pp[ph]);
        else if (k3)
          for (int ph = 0; ph < 4; ++ph) _mm512_store_si512(pb + c8 * 256 + 64 * ph, _mm512_setzero_si512());
      };
      if (ns == 2) {
        // ring pair, tile by tile (decode_pair_block): strip i decodes into buffer i and uses tile set i; block cb's
        // products are issued after block cb − 1's epilogues, so its TMUL chains run under block cb + 1's decode
        for (int cb = 0; cb < ncb; ++cb) {
          const uint8_t K2 = k2(rt, cb);
          const char* pf = stream_pf_block(tp, (size_t)256 * K2, pf_end, pf_dist);
          const int KA = tile_K(K2, rt + ph, 8 * cb), KB = tile_K(K2, rt + ph, 8 * cb + 1);
          if constexpr (PS) {
            const bool k3 = KA == 3 || KB == 3;
            tp = decode_pair_block<true, true>(tp, pf, KA, KB, R, [&](int i, int c8, const __m512i(&v)[4], const __m512i* pp) __attribute__((always_inline)) {
              for (int ph = 0; ph < 4; ++ph) _mm512_store_si512(bbuf[i] + c8 * 256 + 64 * ph, v[ph]);
              psink(pbuf[i], c8, pp, k3);
              if (il && i == 1) {  // both strips' tile c8 stored
                if (c8 == 1 && cb) flush(0, cb - 1, 0), flush(1, cb - 1, 1);
                if (c8 == 3 || c8 == 7)
                  half(0, cb, c8 >> 2, bbuf[0], pbuf[0], k3), half(1, cb, c8 >> 2, bbuf[1], pbuf[PS ? 1 : 0], k3);
              }
            });
            if (!il) {
              if (cb) flush(0, cb - 1, 0), flush(1, cb - 1, 1);
              for (int h = 0; h < 2; ++h) half(0, cb, h, bbuf[0], pbuf[0], k3), half(1, cb, h, bbuf[1], pbuf[PS ? 1 : 0], k3);
            }
          } else {
            tp = decode_pair_block<false, true>(tp, pf, KA, KB, R, [&](int i, int c8, const __m512i(&v)[4]) __attribute__((always_inline)) {
              for (int ph = 0; ph < 4; ++ph) _mm512_store_si512(bbuf[i] + c8 * 256 + 64 * ph, v[ph]);
            });
            if (cb) flush(0, cb - 1, 0), flush(1, cb - 1, 1);
            products.template operator()<0>(cb, bbuf[0]);
            products.template operator()<1>(cb, bbuf[1]);
          }
        }
        flush(0, ncb - 1, 0), flush(1, ncb - 1, 1);
      } else {
        for (int cb = 0; cb < ncb; ++cb) {
          const uint8_t K2 = k2(rt, cb);
          const char* pf = stream_pf_block(tp, (size_t)(L == 0 ? 128 : 256) * K2, pf_end, pf_dist);
          uint8_t* bb = bbuf[cb & 1];
          uint8_t* pb = pbuf[PS ? cb & 1 : 0];
          auto sink = [&](int c8, const __m512i(&v)[4]) __attribute__((always_inline)) {
            // B_lo = c8 0..3, B_hi = 4..7
            for (int ph = 0; ph < 4; ++ph) _mm512_store_si512(bb + c8 * 256 + 64 * ph, v[ph]);
          };
          const int KA = tile_K(K2, rt + ph, 8 * cb), KB = tile_K(K2, rt + ph, 8 * cb + 1);
          if constexpr (PS) {
            const bool k3 = KA == 3 || KB == 3;
            auto sinkp = [&](int c8, const __m512i(&v)[4], const __m512i* pp) __attribute__((always_inline)) {
              sink(c8, v);
              psink(pb, c8, pp, k3);
              if (il && c8 == 1 && cb) flush(cb - 1, cb - 1, 0);
              if (il && (c8 == 3 || c8 == 7)) half(cb & 1, cb, c8 >> 2, bb, pb, k3);
            };
            tp = L == 0 ? decode_block<0, true, true>(tp, pf, KA, KB, R, sinkp)
                 : L == 1 ? decode_block<1, true, true>(tp, pf, KA, KB, R, sinkp) : decode_block<2, true, true>(tp, pf, KA, KB, R, sinkp);
            if (!il) {  // more tokens: products, then the previous block's epilogue
              half(cb & 1, cb, 0, bb, pb, k3), half(cb & 1, cb, 1, bb, pb, k3);
              if (cb) flush(cb - 1, cb - 1, 0);
            }
          } else {
            tp = L == 0 ? decode_block<0, false, true>(tp, pf, KA, KB, R, sink)
                 : L == 1 ? decode_block<1, false, true>(tp, pf, KA, KB, R, sink) : decode_block<2, false, true>(tp, pf, KA, KB, R, sink);
            if (cb & 1) products.template operator()<1>(cb, bb);
            else products.template operator()<0>(cb, bb);
            if (cb) flush(cb - 1, cb - 1, 0);
          }
        }
        flush(ncb - 1, ncb - 1, 0);
      }
      for (int i = 0; i < ns; ++i) {
        const __m512 rsv = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(rs + (rt + i) * 16)));
        for (int r = 0; r < mr; ++r) {
          float* y = Y + (int64_t)(m0 + r) * ldy + (rt + i) * 16;
          _mm512_storeu_ps(y, accumulate ? _mm512_fmadd_ps(accf[i][r], rsv, _mm512_loadu_ps(y)) : _mm512_mul_ps(accf[i][r], rsv));
        }
      }
      rt += ns;  // a lone even strip of a pair is the range's last
    }
  }
}

}  // namespace

// ---- large M (prefill; ceepuq_gemv.h gemm_amx_lm)
// Sapphire Rapids, by micro-benchmark:
//  * a TDPBSUD takes 16 cycles of the one TMUL unit whatever the tile rows (latency = throughput); a TILELOADD is 16
//    64 B loads (8.8 cycles of both 512-bit load ports), a TILESTORED 16 stores (17 cycles of the store port, 13
//    behind a product, never under one);
//  * 512-bit vector work runs under a product but shares the load / store ports with the tile loads and stores: the
//    per-unit budget is ports, not TMUL time alone;
//  * tile registers are not renamed: a tile instruction that conflicts with an unfinished older one holds up
//    allocation, and every instruction behind it — vector work goes between a unit's products and its stores;
//  * a TILELOADD does not forward from vector stores (B rows loaded right after their decode: +54 cycles a pair).
// gemm_amx above decodes a block again for every 16-token group; here a (strip, block, 16-token group) is a "unit".
// Layout, per ring pair (or lone strip) and 128-column block:
//  * the block is decoded ONCE, one block ahead of its products (its stores are in L1 when the tile loads read
//    them), into block-parity buffers: codes 2 KB + product bytes 2 KB per strip;
//  * token groups outermost: the A tiles (the block's columns 0..63 / 64..127 for 16 tokens) load once per group and
//    serve both strips;
//  * blocks without product bytes (K = 2; every block without s256): the strips' four B tiles stay in tmm4..7 for
//    the block, A = tmm2 / tmm3, strip i: C = tmm i ← two products, then the epilogue of the strip's previous
//    group, then its store;
//  * blocks with product bytes (s256 K = 3): A = tmm4 / tmm5, strip i: C = tmm i, Cp = tmm 2 + i, the B tiles
//    through tmm6 / tmm7, four products with a quarter of the previous unit's epilogue after each, two stores;
//  * epilogue = int32 → float, fma into the (strip, token) accumulator in memory, from the result buffers of
//    parity i (written by strip i's previous unit, read before its next store);
//  * every tile has 16 rows (one configuration per call: LDTILECFG zeroes the tiles); a last group of fewer tokens
//    reads rows that are not written out — from the caller's buffer when it says they are readable (q_rows), else
//    from a zero-padded copy of the group;
//  * tokens in super-groups of kLmTokens (the accumulators stay in L1), one decode each.
// The integer block sums, the fma order per (strip row, token) and the final row scale are those of gemm_amx:
// bit-identical results (tests/test_ceepuq_gemv).
namespace {

constexpr int kLmTokens = 128;

struct LmScratch {
  std::vector<float> acc, g;
  std::vector<int32_t> bias;
  std::vector<int8_t> pad;
};
// a stored unit whose epilogue is due: rows [row, rows) of strip i, group gi, block cb, bias variant var
struct LmUnit {
  int gi = 0, cb = 0, var = 0, row = 0, rows = 0;
  bool k3 = false;
};

template <bool PS>
void gemm_amx_lm_impl(const uint8_t* rec, const DecodeConsts& C, const int8_t* q, const float* s, const int32_t* bsum,
                      int lds, int M, int q_rows, float* Y, int64_t ldy, int rt0, int rt1, bool accumulate,
                      const uint8_t* tiles_in) {
  MatHeader mh;
  memcpy(&mh, rec, sizeof(mh));
  const int N = mh.N, Kd = mh.Kd, ncb = Kd / kBlk;
  const bool paired = mh.flags & kMatPaired;
  const int ph = mat_phase(mh.flags);
  XENO_CHECK(!paired || ph % 2 == 0, "CEEPUQ record: odd row phase {} in a paired record", ph);
  const uint8_t* kmap = rec + sizeof(MatHeader);
  const int kmr = mat_kmap_rows(N, ph);
  const uint16_t* rs = (const uint16_t*)(kmap + (size_t)kmr * ncb);
  const uint16_t* cs = rs + N;
  const uint8_t* tiles = rec + mat_header_bytes(N, Kd, ph);
  auto k2 = [&](int rt, int cb) { return kmap[(size_t)((rt + ph) >> 3) * ncb + cb]; };
  const size_t o0 = strip_offset(kmap, ncb, ph, paired ? rt0 & ~1 : rt0);
  tiles = tiles_in ? tiles_in : tiles + o0;
  const uint8_t* const tiles_end = tiles + (strip_offset(kmap, ncb, ph, paired ? std::min(N / 16, (rt1 + 1) & ~1) : rt1) - o0);
  const DecodeRegs R(C);
  // half rates (K alternates by tile) take the block sums' halves for the Cp bias (ceepuq_gemv.h nb3); integer rates
  // their total alone
  bool half = false;
  if constexpr (PS)
    for (int i = 0; i < kmr * ncb && !half; ++i) half = kmap[i] & 1;
  static thread_local LmScratch S;
  alignas(64) uint8_t bbuf[2][2][2048];  // [block parity][strip]
  alignas(64) uint8_t pbuf[PS ? 2 : 1][2][PS ? 2048 : 64];
  alignas(64) int32_t cbuf[2][256], cpbuf[2][256];  // [strip]
  TileCfg cfg;
  for (int t = 0; t < 8; ++t) cfg.colsb[t] = 64, cfg.rows[t] = 16;
  amx_config(&cfg);
  for (int m0 = 0; m0 < M; m0 += kLmTokens) {
    const int mc = std::min(kLmTokens, M - m0), G = (mc + 15) / 16, mp = G * 16;
    // tables of this super-group, [cb][m]: g = (tscale·cs[cb])·s[m][cb]; bias — PS: variants of 4·128·bsum + nb3
    // (0: no K = 3 tile, 1: all, 2: the even column tiles, 3: the odd ones; 2, 3 with half rates only), else 128·bsum
    const int nvar = PS ? (half ? 4 : 2) : 1;
    S.g.resize((size_t)ncb * mp);
    S.bias.resize((size_t)nvar * ncb * mp);
    S.acc.resize((size_t)2 * mp * 16 + 16);
    float* gt = S.g.data();
    int32_t* bt = S.bias.data();
    const size_t vs = (size_t)ncb * mp;
    for (int cb = 0; cb < ncb; ++cb) {
      const float f = C.tscale * fp16_to_f32(cs[cb]);
      const __m512 fv = _mm512_set1_ps(f);
      const float* sp = s + (size_t)cb * lds + m0;
      const int32_t* bp = bsum + (size_t)cb * lds + m0;
      for (int m = 0; m < mc; m += 16) {
        const __mmask16 k = (__mmask16)(mc - m >= 16 ? 0xffff : (1u << (mc - m)) - 1);
        const size_t e = (size_t)cb * mp + m;
        _mm512_storeu_ps(gt + e, _mm512_mul_ps(fv, _mm512_maskz_loadu_ps(k, sp + m)));
        const __m512i bw = _mm512_maskz_loadu_epi32(k, bp + m);
        const __m512i be = _mm512_srai_epi32(bw, 16), bo = _mm512_srai_epi32(_mm512_slli_epi32(bw, 16), 16);
        const __m512i nb128 = _mm512_slli_epi32(_mm512_add_epi32(be, bo), 7);
        if constexpr (PS) {
          const __m512i nb4 = _mm512_slli_epi32(nb128, 2);
          _mm512_storeu_si512(bt + e, nb4);
          _mm512_storeu_si512(bt + vs + e, _mm512_add_epi32(nb4, nb128));
          if (half) {
            _mm512_storeu_si512(bt + 2 * vs + e, _mm512_add_epi32(nb4, _mm512_slli_epi32(be, 7)));
            _mm512_storeu_si512(bt + 3 * vs + e, _mm512_add_epi32(nb4, _mm512_slli_epi32(bo, 7)));
          }
        } else {
          _mm512_storeu_si512(bt + e, nb128);
        }
      }
    }
    // the last group's A rows when the caller's buffer ends before 16 rows
    const int8_t* qm = q + (size_t)m0 * Kd;
    const int8_t* qlast = qm + (size_t)(G - 1) * 16 * Kd;
    if (m0 + mp > q_rows) {
      S.pad.resize((size_t)16 * Kd + 64);
      int8_t* pd = (int8_t*)(((uintptr_t)S.pad.data() + 63) & ~uintptr_t(63));
      const int have = mc - (G - 1) * 16;
      memcpy(pd, qlast, (size_t)have * Kd);
      memset(pd + (size_t)have * Kd, 0, (size_t)(16 - have) * Kd);
      qlast = pd;
    }
    auto arows = [&](int gi, int cb) __attribute__((always_inline)) {
      return (gi == G - 1 ? qlast : qm + (size_t)gi * 16 * Kd) + (size_t)cb * 128;
    };
    // rows of group gi + 1 (the next block's first group after the last) into L1
    auto aprefetch = [&](int gi, int cb) __attribute__((always_inline)) {
      const int8_t* nx = gi + 1 < G ? arows(gi + 1, cb) : cb + 1 < ncb ? arows(0, cb + 1) : nullptr;
      if (!nx) return;
      for (int r = 0; r < 16; ++r) {
        _mm_prefetch((const char*)nx + (size_t)r * Kd, _MM_HINT_T0);
        _mm_prefetch((const char*)nx + (size_t)r * Kd + 64, _MM_HINT_T0);
      }
    };
    float* acc = (float*)(((uintptr_t)S.acc.data() + 63) & ~uintptr_t(63));
    const uint8_t* tp = tiles;
    const size_t pf_dist = M > 16 ? 0 : kStreamPrefetch;
    const uint8_t* const pf_end = stream_pf_start(tp, tiles_end, pf_dist);
    for (int rt = rt0; rt < rt1;) {
      const int ns = paired && !(rt & 1) && rt + 1 < rt1 ? 2 : 1, L = paired ? 1 + (rt & 1) : 0;
      memset(acc, 0, (size_t)2 * mp * 16 * sizeof(float));
      LmUnit pend[2];  // per strip: its stored unit
      // rows [u.row, min(u.rows, u.row + n)) of strip i's pending epilogue
      auto epi = [&](int i, int n) __attribute__((always_inline)) {
        LmUnit& u = pend[i];
        const int r1 = std::min(u.rows, u.row + n);
        if (u.row >= r1) return;
        const int32_t* c = cbuf[i];
        const int32_t* cp = cpbuf[i];
        const float* gg = gt + (size_t)u.cb * mp + u.gi * 16;
        const int32_t* bb = bt + (size_t)u.var * vs + (size_t)u.cb * mp + u.gi * 16;
        float* a = acc + ((size_t)i * mp + u.gi * 16) * 16;
        const bool k3 = u.k3;
        for (int r = u.row; r < r1; ++r) {
          __m512i D = _mm512_load_si512(c + 16 * r);
          if constexpr (PS) {
            D = _mm512_slli_epi32(D, 2);
            if (k3) D = _mm512_add_epi32(D, _mm512_load_si512(cp + 16 * r));
          }
          // bias and gain through separate broadcasts (an embedded-broadcast fma operand is slower)
          const int32_t b = bb[r];
          uint32_t gbits;
          memcpy(&gbits, gg + r, 4);
          D = _mm512_sub_epi32(D, _mm512_set1_epi32(b));
          _mm512_store_ps(a + 16 * r, _mm512_fmadd_ps(_mm512_cvtepi32_ps(D), _mm512_castsi512_ps(_mm512_set1_epi32((int)gbits)),
                                                      _mm512_load_ps(a + 16 * r)));
        }
        u.row = r1;
      };
      // decode of block cb (both strips of a pair) into its parity buffers
      struct Blk {
        bool k3 = false;
        int var[2] = {0, 0};
      };
      auto decode = [&](int cb, Blk& blk) __attribute__((always_inline)) {
        const uint8_t K2 = k2(rt, cb);
        const char* pf = stream_pf_block(tp, (size_t)(L == 0 ? 128 : 256) * K2, pf_end, pf_dist);
        const int KA = tile_K(K2, rt + ph, 8 * cb), KB = tile_K(K2, rt + ph, 8 * cb + 1);
        const bool k3 = PS && (KA == 3 || KB == 3);
        uint8_t(*bb)[2048] = bbuf[cb & 1];
        auto* pb = pbuf[PS ? cb & 1 : 0];
        blk.k3 = k3;
        for (int i = 0; i < ns; ++i) {
          const int ka = tile_K(K2, rt + i + ph, 8 * cb), kb = tile_K(K2, rt + i + ph, 8 * cb + 1);
          blk.var[i] = PS ? (ka == 3 ? (kb == 3 ? 1 : 2) : kb == 3 ? 3 : 0) : 0;
        }
        if constexpr (PS) {
          auto psink = [&](uint8_t* p, int c8, const __m512i* pp) __attribute__((always_inline)) {
            if (pp)
              for (int j = 0; j < 4; ++j) _mm512_store_si512(p + c8 * 256 + 64 * j, pp[j]);
            else if (k3)
              for (int j = 0; j < 4; ++j) _mm512_store_si512(p + c8 * 256 + 64 * j, _mm512_setzero_si512());
          };
          if (ns == 2) {
            tp = decode_pair_block<true, true>(tp, pf, KA, KB, R, [&](int i, int c8, const __m512i(&v)[4], const __m512i* pp) __attribute__((always_inline)) {
              for (int j = 0; j < 4; ++j) _mm512_store_si512(bb[i] + c8 * 256 + 64 * j, v[j]);
              psink(pb[i], c8, pp);
            });
          } else {
            auto sink = [&](int c8, const __m512i(&v)[4], const __m512i* pp) __attribute__((always_inline)) {
              for (int j = 0; j < 4; ++j) _mm512_store_si512(bb[0] + c8 * 256 + 64 * j, v[j]);
              psink(pb[0], c8, pp);
            };
            tp = L == 0 ? decode_block<0, true, true>(tp, pf, KA, KB, R, sink)
                 : L == 1 ? decode_block<1, true, true>(tp, pf, KA, KB, R, sink) : decode_block<2, true, true>(tp, pf, KA, KB, R, sink);
          }
        } else {
          if (ns == 2) {
            tp = decode_pair_block<false, true>(tp, pf, KA, KB, R, [&](int i, int c8, const __m512i(&v)[4]) __attribute__((always_inline)) {
              for (int j = 0; j < 4; ++j) _mm512_store_si512(bb[i] + c8 * 256 + 64 * j, v[j]);
            });
          } else {
            auto sink = [&](int c8, const __m512i(&v)[4]) __attribute__((always_inline)) {
              for (int j = 0; j < 4; ++j) _mm512_store_si512(bb[0] + c8 * 256 + 64 * j, v[j]);
            };
            tp = L == 0 ? decode_block<0, false, true>(tp, pf, KA, KB, R, sink)
                 : L == 1 ? decode_block<1, false, true>(tp, pf, KA, KB, R, sink) : decode_block<2, false, true>(tp, pf, KA, KB, R, sink);
          }
        }
      };
      Blk cur, next;
      decode(0, next);
      for (int cb = 0; cb < ncb; ++cb) {
        cur = next;
        if (cb + 1 < ncb) decode(cb + 1, next);
        const uint8_t(*bb)[2048] = bbuf[cb & 1];
        const auto* pb = pbuf[PS ? cb & 1 : 0];
        if (!cur.k3) {
          // no product bytes: the strips' B tiles stay loaded for the block
          CEEPUQ_TILE_LOADD(4, bb[0], 64);
          CEEPUQ_TILE_LOADD(5, bb[0] + 1024, 64);
          if (ns == 2) {
            CEEPUQ_TILE_LOADD(6, bb[1], 64);
            CEEPUQ_TILE_LOADD(7, bb[1] + 1024, 64);
          }
          for (int gi = 0; gi < G; ++gi) {
            const int8_t* a = arows(gi, cb);
            const int rows = std::min(16, mc - gi * 16);
            CEEPUQ_TILE_LOADD(2, a, Kd);
            CEEPUQ_TILE_LOADD(3, a + 64, Kd);
            aprefetch(gi, cb);
            CEEPUQ_TILE_ZERO(0);
            CEEPUQ_TILE_DPBSUD(0, 2, 4);
            CEEPUQ_TILE_DPBSUD(0, 3, 5);
            epi(0, 16);
            CEEPUQ_TILE_STORED(0, cbuf[0], 64);
            pend[0] = {gi, cb, cur.var[0], 0, rows, false};
            if (ns == 2) {
              CEEPUQ_TILE_ZERO(1);
              CEEPUQ_TILE_DPBSUD(1, 2, 6);
              CEEPUQ_TILE_DPBSUD(1, 3, 7);
              epi(1, 16);
              CEEPUQ_TILE_STORED(1, cbuf[1], 64);
              pend[1] = {gi, cb, cur.var[1], 0, rows, false};
            }
          }
        } else {
          for (int gi = 0; gi < G; ++gi) {
            const int8_t* a = arows(gi, cb);
            const int rows = std::min(16, mc - gi * 16);
            CEEPUQ_TILE_LOADD(4, a, Kd);
            CEEPUQ_TILE_LOADD(5, a + 64, Kd);
            // strip 0: quarters of the other strip's pending epilogue (a lone strip: its own) under the products
            const int e0 = ns == 2 ? 1 : 0;
            CEEPUQ_TILE_ZERO(0);
            CEEPUQ_TILE_LOADD(6, bb[0], 64);
            CEEPUQ_TILE_DPBSUD(0, 4, 6);
            epi(e0, 4);
            CEEPUQ_TILE_LOADD(7, bb[0] + 1024, 64);
            CEEPUQ_TILE_DPBSUD(0, 5, 7);
            epi(e0, 4);
            CEEPUQ_TILE_ZERO(2);
            CEEPUQ_TILE_LOADD(6, pb[0], 64);
            CEEPUQ_TILE_DPBSUD(2, 4, 6);
            epi(e0, 4);
            CEEPUQ_TILE_LOADD(7, pb[0] + 1024, 64);
            CEEPUQ_TILE_DPBSUD(2, 5, 7);
            epi(e0, 16);
            epi(0, 16);  // whatever of strip 0's previous unit is left, before its buffers are stored again
            CEEPUQ_TILE_STORED(0, cbuf[0], 64);
            CEEPUQ_TILE_STORED(2, cpbuf[0], 64);
            pend[0] = {gi, cb, cur.var[0], 0, rows, true};
            if (ns == 2) {
              CEEPUQ_TILE_ZERO(1);
              CEEPUQ_TILE_LOADD(6, bb[1], 64);
              CEEPUQ_TILE_DPBSUD(1, 4, 6);
              epi(0, 4);
              CEEPUQ_TILE_LOADD(7, bb[1] + 1024, 64);
              CEEPUQ_TILE_DPBSUD(1, 5, 7);
              epi(0, 4);
              CEEPUQ_TILE_ZERO(3);
              CEEPUQ_TILE_LOADD(6, pb[1], 64);
              CEEPUQ_TILE_DPBSUD(3, 4, 6);
              epi(0, 4);
              CEEPUQ_TILE_LOADD(7, pb[1] + 1024, 64);
              CEEPUQ_TILE_DPBSUD(3, 5, 7);
              epi(0, 16);
              epi(1, 16);
              CEEPUQ_TILE_STORED(1, cbuf[1], 64);
              CEEPUQ_TILE_STORED(3, cpbuf[1], 64);
              pend[1] = {gi, cb, cur.var[1], 0, rows, true};
            }
          }
        }
      }
      epi(0, 16);
      epi(1, 16);
      for (int i = 0; i < ns; ++i) {
        const __m512 rsv = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(rs + (rt + i) * 16)));
        const float* a = acc + (size_t)i * mp * 16;
        for (int m = 0; m < mc; ++m) {
          float* y = Y + (int64_t)(m0 + m) * ldy + (rt + i) * 16;
          const __m512 v = _mm512_load_ps(a + 16 * m);
          _mm512_storeu_ps(y, accumulate ? _mm512_fmadd_ps(v, rsv, _mm512_loadu_ps(y)) : _mm512_mul_ps(v, rsv));
        }
      }
      rt += ns;
    }
  }
}

}  // namespace

void gemm_amx_lm(const uint8_t* rec, const DecodeConsts& C, const int8_t* q, const float* s, const int32_t* bsum, int lds,
                 int M, float* Y, int64_t ldy, int rt0, int rt1, bool accumulate, const uint8_t* tiles, int q_rows) {
  ZoneScoped;
  ZoneValue(M);
  if (rt1 <= rt0 || M <= 0) return;
  XENO_CHECK(lds >= M, "gemm_amx_lm: lds {} < M {}", lds, M);
  if (C.s256) gemm_amx_lm_impl<true>(rec, C, q, s, bsum, lds, M, std::max(q_rows, M), Y, ldy, rt0, rt1, accumulate, tiles);
  else gemm_amx_lm_impl<false>(rec, C, q, s, bsum, lds, M, std::max(q_rows, M), Y, ldy, rt0, rt1, accumulate, tiles);
}

}  // namespace xeno::ceepuq
