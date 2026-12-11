// F4 / F4I (MXFP4) over any number of activation rows on AMX-INT8, the weights decoded once per chunk for all of
// them (compiled with -mamx-tile -mamx-int8). gemv_avx512.cpp holds the arithmetic's definition: integer sums per
// (row, 32-K block), then acc = fma(float(sum), scale, acc) with the blocks ascending — this kernel gives the same
// bits for every row count, so a prefill expert, a verify step and a single-token decode step compute a token alike.
//
// Layout (Sapphire Rapids):
//   * one TDPBSSD = 16 rows x one 32-K block x one 16-row panel. The activations carry a scale per 32 K, so a block
//     is the largest product whose int32 sums are final: A = 16 rows x 32 B straight from the rows' int8 bytes (tile
//     stride = the row stride: no staging), B = 8 lines x 64 B of decoded codes, C = 16 x 16 sums that are complete
//     after the one product. The TMUL unit takes 16 cycles for it whatever the K depth (9 at <= 8 rows): the floor is
//     0.25 cycles per 64 weight bytes and row; what is left to pay is uops around it (TILESTORED 43, a B load 8).
//   * F4I: the 2-bit block offset of a row is folded into its codes — the lookup index is code | offset << 4 into
//     2 * e2m1 << offset (|value| <= 96) — so the tile holds sum * 2^o and the epilogue is one fma with the row's
//     activation scale: float(sum * 2^o) * (s / 2) is the same real product as float(sum) * (2^o * s / 2). The
//     syndrome must be known before the codes are looked up: a chunk's 16 vectors are loaded once, folded, then
//     looked up from the registers. Wide panels (plain e8m0 scales) and F4 keep a scale vector per block.
//   * the four A tiles of a (16 rows, chunk) stay loaded for the pass's panels (tmm4..7); B and C alternate between
//     two tiles each (tile registers are not renamed: a load into the tile a product is reading waits for it).
//   * a chunk's images are decoded one chunk ahead of its products (a tile load takes nothing from the store
//     buffer) into fixed 2 KB slots of a page-aligned buffer, [chunk parity][panel]: 16 KB that stay in L1 (slots
//     placed by the weights' page offset would wander over 48 KB and every decode store would miss).
//   * rows beyond a multiple of 16: the last group starts 16 rows before the end and its epilogue skips the rows
//     the group before has done — one tile configuration per call, no row read that the caller does not own.
//   * rows in super-groups (accumulators in L1 / L2), one decode each.
#include <immintrin.h>

#include <algorithm>
#include <cstdlib>
#include <vector>

#include "core/check.h"
#include "core/common.h"
#include "kernels/cpu/f4i.h"
#include "kernels/cpu/gemm_amx.h"
#include "kernels/cpu/gemv.h"

namespace xeno {

namespace {

struct alignas(64) TileCfg {
  uint8_t palette = 1, start_row = 0;
  uint8_t reserved[14] = {0};
  uint16_t colsb[16] = {0};
  uint8_t rows[16] = {0};
};

constexpr int kNP = 2;  // panels per pass: they share the A tiles (four: their images and accumulators fill L1)
// rows per super-group: the accumulators of a pass are kNP x rows x 64 B
constexpr int kTok = 128;
// weight stream: the chunk this many chunks ahead of the one being looked up, per panel.
// A pass reads its panels as slow interleaved streams (1 KB per panel and chunk, a chunk every few hundred to a few
// thousand cycles): not a pattern the hardware prefetchers hold, and a lookup that misses holds up the retirement of
// every product behind it.
constexpr int kWpf = 2;

struct Consts {
  __m512i T, T64, key, win, rep, m0f, m30;
  Consts() {
    static const int8_t lut[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};  // 2 * e2m1
    alignas(64) int8_t t[64], t64[64], r[64];
    for (int i = 0; i < 64; ++i) t[i] = lut[i & 15], t64[i] = (int8_t)(lut[i & 15] * (1 << (i >> 4))), r[i] = (int8_t)((i & 15) & ~3);
    T = _mm512_load_si512((const void*)t), T64 = _mm512_load_si512((const void*)t64), rep = _mm512_load_si512((const void*)r);
    key = _mm512_load_si512((const void*)kF4iKey);
    win = _mm512_set_epi8(-1, -1, -1, 8, -1, -1, -1, 7, -1, -1, -1, 6, -1, -1, -1, 5, -1, -1, -1, 8, -1, -1, -1, 7, -1, -1,
                          -1, 6, -1, -1, -1, 5, -1, -1, -1, 8, -1, -1, -1, 7, -1, -1, -1, 6, -1, -1, -1, 5, -1, -1, -1, 8,
                          -1, -1, -1, 7, -1, -1, -1, 6, -1, -1, -1, 5);
    m0f = _mm512_set1_epi8(0x0f), m30 = _mm512_set1_epi8(0x30);
  }
};

inline __m512 e8m0_scales16(const uint8_t* p) {
  return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)p)), 23));
}

// One chunk of one panel → its four block images (block b at img + 512 b: line 2 j = vector j's low nibbles, the
// K 8 j .. 8 j + 3 of the 16 rows, line 2 j + 1 its high nibbles).
// F4I with in-band scales: every code is looked up shifted by its row's block offset (the syndrome, escapes applied).
inline __attribute__((always_inline)) void decode_fold(const uint8_t* ch, const Consts& K, F4iPanel& pc, int c, uint8_t* img) {
  __m512i w[16];
#pragma GCC unroll 16
  for (int v = 0; v < 16; ++v) w[v] = _mm512_load_si512((const void*)(ch + 64 * v));
  // fold (f4i.h): vector j of a block rotated by kF4iRot[j] (j = 0 as it is), 64-bit for the vectors of kF4iMs
  __m512i f[16];
#pragma GCC unroll 16
  for (int v = 0; v < 16; ++v) {
    const int b = v >> 2, j = v & 3;
    f[v] = j == 0 ? w[v] : f4i_ms(b, j) ? (j == 1 ? _mm512_ror_epi64(w[v], 3) : j == 2 ? _mm512_ror_epi64(w[v], 2) : _mm512_ror_epi64(w[v], 4))
                                         : (j == 1 ? _mm512_ror_epi32(w[v], 3) : j == 2 ? _mm512_ror_epi32(w[v], 2) : _mm512_ror_epi32(w[v], 4));
  }
  __m512i X = _mm512_ternarylogic_epi32(f[0], f[1], f[2], 0x96);
  X = _mm512_ternarylogic_epi32(X, f[3], f[4], 0x96), X = _mm512_ternarylogic_epi32(X, f[5], f[6], 0x96);
  X = _mm512_ternarylogic_epi32(X, f[7], f[8], 0x96), X = _mm512_ternarylogic_epi32(X, f[9], f[10], 0x96);
  X = _mm512_ternarylogic_epi32(X, f[11], f[12], 0x96), X = _mm512_ternarylogic_epi32(X, f[13], f[14], 0x96);
  X = _mm512_xor_si512(X, f[15]);
  const __m512i P = _mm512_xor_si512(_mm512_clmulepi64_epi128(X, K.key, 0x00), _mm512_clmulepi64_epi128(X, K.key, 0x11));
  // S: byte 0 of dword r = row r's offsets o0 | o1 << 2 | o2 << 4 | o3 << 6; S4: the same in all four bytes
  const __m512i S = f4i_apply_escapes(_mm512_shuffle_epi8(P, K.win), pc, c);
  const __m512i S4 = _mm512_shuffle_epi8(S, K.rep);
  const __m512i ob[4] = {_mm512_and_si512(_mm512_slli_epi16(S4, 4), K.m30), _mm512_and_si512(_mm512_slli_epi16(S4, 2), K.m30),
                         _mm512_and_si512(S4, K.m30), _mm512_and_si512(_mm512_srli_epi16(S4, 2), K.m30)};
#pragma GCC unroll 16
  for (int v = 0; v < 16; ++v) {
    const int b = v >> 2, j = v & 3;
    const __m512i lo = _mm512_ternarylogic_epi32(w[v], K.m0f, ob[b], 0xEA);                        // (w & 15) | o << 4
    const __m512i hi = _mm512_ternarylogic_epi32(_mm512_srli_epi16(w[v], 4), K.m0f, ob[b], 0xEA);
    _mm512_store_si512((void*)(img + 512 * b + 128 * j), _mm512_permutexvar_epi8(lo, K.T64));
    _mm512_store_si512((void*)(img + 512 * b + 128 * j + 64), _mm512_permutexvar_epi8(hi, K.T64));
  }
}
// plain codes (F4, and F4I panels with plain scales: their zero-code signs carry nothing)
inline __attribute__((always_inline)) void decode_plain(const uint8_t* ch, const Consts& K, uint8_t* img) {
#pragma GCC unroll 16
  for (int v = 0; v < 16; ++v) {
    const int b = v >> 2, j = v & 3;
    const __m512i w = _mm512_load_si512((const void*)(ch + 64 * v));
    _mm512_store_si512((void*)(img + 512 * b + 128 * j), _mm512_permutexvar_epi8(w, K.T));
    _mm512_store_si512((void*)(img + 512 * b + 128 * j + 64), _mm512_permutexvar_epi8(_mm512_srli_epi16(w, 4), K.T));
  }
}

struct Scratch {
  std::vector<uint8_t> mem;
  std::vector<float> accv;
  std::vector<float> shv;   // s / 2 of a super-group's rows: [chunk][row][block]
  uint8_t* img = nullptr;   // [2 chunk slots][kNP]: 2 KB each
  int32_t* cb = nullptr;    // the stored C tiles: [panel visit parity][block][16 x 16], two pages
  Scratch() {
    mem.resize(4096 * (size_t)(kNP + 2 + 1));
    uint8_t* p = (uint8_t*)(((uintptr_t)mem.data() + 4095) & ~uintptr_t(4095));
    img = p, cb = (int32_t*)(p + 4096 * (size_t)kNP);
  }
};

// A panel visit = one panel under one group of 16 rows in one chunk: four units (blocks), whose stores and float
// epilogue trail the products (below). What the trailing parts need of it:
struct Visit {
  float* ap;         // accumulators of the group's first tile row
  const float* hs;   // [16][4]: s / 2 of the group's rows for the chunk's blocks
  const __m512* f;   // the panel's four scale vectors (not folded), else null
  int r0, r1;        // tile rows that are this group's to add (the last group overlaps the one before)
  bool fast;         // folded, all 16 rows
};

#define XENO_F4LM_ROW(r)                                                                                             \
  {                                                                                                                  \
    __m512 a = _mm512_load_ps(v.ap + 16 * (r));                                                                      \
    a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(cb + 16 * (r))), _mm512_set1_ps(v.hs[4 * (r)]), a);         \
    a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(cb + 256 + 16 * (r))), _mm512_set1_ps(v.hs[4 * (r) + 1]), a); \
    a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(cb + 512 + 16 * (r))), _mm512_set1_ps(v.hs[4 * (r) + 2]), a); \
    a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(cb + 768 + 16 * (r))), _mm512_set1_ps(v.hs[4 * (r) + 3]), a); \
    _mm512_store_ps(v.ap + 16 * (r), a);                                                                             \
  }
// rows [4 QD, 4 QD + 4) of a visit's epilogue: acc = fma(float(sum), scale, acc), blocks ascending; cb: the visit's
// stored tiles [block][16 x 16]
template <int QD>
inline __attribute__((always_inline)) void epilogue(const Visit& v, const int32_t* cb) {
  if (__builtin_expect(v.fast, 1)) {
    XENO_F4LM_ROW(4 * QD) XENO_F4LM_ROW(4 * QD + 1) XENO_F4LM_ROW(4 * QD + 2) XENO_F4LM_ROW(4 * QD + 3)
    return;
  }
  const int ra = std::max(4 * QD, v.r0), rb = std::min(4 * QD + 4, v.r1);
  for (int r = ra; r < rb; ++r) {
    const float* h = v.hs + 4 * r;
    __m512 a = _mm512_load_ps(v.ap + 16 * r);
    if (v.f) {
      a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(cb + 16 * r)), _mm512_mul_ps(v.f[0], _mm512_set1_ps(h[0])), a);
      a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(cb + 256 + 16 * r)), _mm512_mul_ps(v.f[1], _mm512_set1_ps(h[1])), a);
      a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(cb + 512 + 16 * r)), _mm512_mul_ps(v.f[2], _mm512_set1_ps(h[2])), a);
      a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(cb + 768 + 16 * r)), _mm512_mul_ps(v.f[3], _mm512_set1_ps(h[3])), a);
    } else {
      a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(cb + 16 * r)), _mm512_set1_ps(h[0]), a);
      a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(cb + 256 + 16 * r)), _mm512_set1_ps(h[1]), a);
      a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(cb + 512 + 16 * r)), _mm512_set1_ps(h[2]), a);
      a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(cb + 768 + 16 * r)), _mm512_set1_ps(h[3]), a);
    }
    _mm512_store_ps(v.ap + 16 * r, a);
  }
}
#undef XENO_F4LM_ROW

// The unit pipeline of a pass. Visit V, unit b (block b):
//   A[b & 1] = the rows' block b, B[b & 1] = the panel's image of block b     (tile loads: nothing waits on them)
//   a quarter (4 rows) of an earlier visit's epilogue: units 0, 1 → visit V - 2's rows 8..15, units 2, 3 → visit
//     V - 1's rows 0..7 — the float work of two visits ago and of the last, spread evenly beside the products
//   store C[(b + 2) & 3] = the sums of the unit two back (units 0, 1: visit V - 1's blocks 2, 3): a TILESTORED keeps
//     its tile for ~41 cycles after the product and tile registers are not renamed, so four C tiles rotate and a
//     tile is stored two units before its next zero
//   zero C[b], C[b] = A . B
// A visit's stored tiles go to the buffer of its parity (cs = this visit's, co = the other); visit V + 2 overwrites
// them after V's epilogue has read them. v1 / v2: the visits one and two back (empty at the start of a pass: their
// row range is empty; FIRST: no tiles to store yet).
template <bool FIRST>
inline __attribute__((always_inline)) void visit(const int8_t* qa, int64_t Kp, const uint8_t* im, const Visit& v1, const Visit& v2,
                                                 int32_t* cs, int32_t* co) {
  _tile_loadd(4, qa, Kp);
  _tile_loadd(6, im, 64);
  epilogue<2>(v2, cs);
  if constexpr (!FIRST) _tile_stored(2, co + 512, 64);
  _tile_zero(0);
  _tile_dpbssd(0, 4, 6);
  _tile_loadd(5, qa + 32, Kp);
  _tile_loadd(7, im + 512, 64);
  epilogue<3>(v2, cs);
  if constexpr (!FIRST) _tile_stored(3, co + 768, 64);
  _tile_zero(1);
  _tile_dpbssd(1, 5, 7);
  _tile_loadd(4, qa + 64, Kp);
  _tile_loadd(6, im + 1024, 64);
  epilogue<0>(v1, co);
  _tile_stored(0, cs, 64);
  _tile_zero(2);
  _tile_dpbssd(2, 4, 6);
  _tile_loadd(5, qa + 96, Kp);
  _tile_loadd(7, im + 1536, 64);
  epilogue<1>(v1, co);
  _tile_stored(1, cs + 256, 64);
  _tile_zero(3);
  _tile_dpbssd(3, 5, 7);
}
// after the last visit (v1; v2 the one before; cs / co as its successor would see them): what trails
inline __attribute__((always_inline)) void drain(const Visit& v1, const Visit& v2, int32_t* cs, int32_t* co) {
  epilogue<2>(v2, cs);
  epilogue<3>(v2, cs);
  _tile_stored(2, co + 512, 64);
  _tile_stored(3, co + 768, 64);
  epilogue<0>(v1, co);
  epilogue<1>(v1, co);
  epilogue<2>(v1, co);
  epilogue<3>(v1, co);
}

template <bool F4I>
void kernel(const PackedMat& W, const Act& a, float* y, int64_t ldy, int p0, int p1, bool acc_out, int c0, int c1) {
  static const Consts K;
  static thread_local Scratch st;
  const int M = a.M, R = std::min(M, 16);
  const int64_t Kp = a.Kp, nbk = Kp / 32;
  const size_t pbytes = W.panel_bytes(), cbytes = wfmt_chunk_bytes(W.fmt);
  const uint8_t* meta = F4I ? W.aux_data() : nullptr;
  TileCfg cfg;
  for (int t = 0; t < 4; ++t) cfg.colsb[t] = 64, cfg.rows[t] = (uint8_t)R;      // C
  for (int t = 4; t < 6; ++t) cfg.colsb[t] = 32, cfg.rows[t] = (uint8_t)R;      // A: a 32-K block of R rows
  for (int t = 6; t < 8; ++t) cfg.colsb[t] = 64, cfg.rows[t] = 8;               // B: 8 lines of 16 rows x 4 K
  amx_config(&cfg);
  const __m128 half = _mm_set1_ps(0.5f);
  alignas(64) __m512 fsc[4][kNP][4];    // per chunk (ring): scale vectors of the panels that are not folded
  for (int m0 = 0; m0 < M;) {
    int mc = M - m0;
    if (mc >= kTok + 16) mc = kTok;  // the tail joins the last super-group: none is shorter than a tile
    const int G = (mc + 15) / 16;
    const int8_t* q = a.q + (int64_t)m0 * Kp;
    const float* s = a.s + (int64_t)m0 * nbk;
    if (st.accv.size() < (size_t)kNP * mc * 16 + 16) st.accv.resize((size_t)kNP * mc * 16 + 16);
    float* const acc = (float*)(((uintptr_t)st.accv.data() + 63) & ~uintptr_t(63));
    // s / 2 of the super-group's rows, once for every pass over its panels
    if (st.shv.size() < (size_t)(c1 - c0) * mc * 4) st.shv.resize((size_t)(c1 - c0) * mc * 4);
    float* const sh = st.shv.data();
    for (int c = c0; c < c1; ++c)
      for (int r = 0; r < mc; ++r) _mm_storeu_ps(sh + ((size_t)(c - c0) * mc + r) * 4, _mm_mul_ps(_mm_loadu_ps(s + (int64_t)r * nbk + 4 * c), half));
    for (int p = p0; p < p1; p += kNP) {
      const int np = std::min(kNP, p1 - p);
      memset(acc, 0, (size_t)np * mc * 64);
      F4iPanel pc[kNP];
      const uint8_t* pan[kNP];
      bool fold[kNP];
      for (int i = 0; i < np; ++i) {
        pan[i] = W.data + pbytes * (size_t)(p + i);
        fold[i] = false;
        if constexpr (F4I) pc[i].init(meta, p + i, c0), fold[i] = !pc[i].wide;
      }
      auto wprefetch = [&](int c) __attribute__((always_inline)) {
        if (c >= c1) return;
        for (int i = 0; i < np; ++i) {
          const char* ch = (const char*)pan[i] + (size_t)c * cbytes;
          for (size_t o = 0; o < cbytes; o += 64) _mm_prefetch(ch + o, _MM_HINT_T0);
        }
      };
      auto decode = [&](int c) __attribute__((always_inline)) {
        wprefetch(c + kWpf);
        for (int i = 0; i < np; ++i) {
          const uint8_t* ch = pan[i] + (size_t)c * cbytes;
          uint8_t* im = st.img + 2048 * (size_t)(((c - c0) & 1) * kNP + i);
          if (fold[i]) {
            decode_fold(ch, K, pc[i], c, im);
          } else {
            decode_plain(ch, K, im);
            const uint8_t* sc = F4I ? pc[i].scales(c) : ch + 16 * 64;
            for (int b = 0; b < 4; ++b) fsc[(c - c0) & 3][i][b] = e8m0_scales16(sc + 16 * b);
          }
        }
      };
      Visit v1{acc, sh, nullptr, 0, 0, false}, v2 = v1;  // no rows
      int32_t *cs = st.cb, *co = st.cb + 1024;
      bool first = true;
      for (int k = 0; k < kWpf; ++k) wprefetch(c0 + k);
      decode(c0);
      for (int c = c0; c < c1; ++c) {
        if (c + 1 < c1) decode(c + 1);
        const uint8_t* const imc = st.img + 2048 * (size_t)(((c - c0) & 1) * kNP);
        for (int g = 0; g < G; ++g) {
          const int start = mc >= 16 ? std::min(g * 16, mc - 16) : 0, r0 = g * 16 - start;
          const int8_t* qa = q + (int64_t)start * Kp + (int64_t)c * 128;
          if (g + 1 < G || c + 1 < c1) {  // the next group's rows of this chunk, or the first group's of the next
            const int ns = g + 1 < G ? std::min((g + 1) * 16, mc - 16) : 0;
            const char* nx = (const char*)q + (int64_t)ns * Kp + (int64_t)(g + 1 < G ? c : c + 1) * 128;
            for (int r = 0; r < R; ++r) _mm_prefetch(nx + (int64_t)r * Kp, _MM_HINT_T0), _mm_prefetch(nx + (int64_t)r * Kp + 64, _MM_HINT_T0);
          }
          const float* hs = sh + ((size_t)(c - c0) * mc + start) * 4;
          for (int i = 0; i < np; ++i) {
            const Visit cur{acc + ((size_t)i * mc + start) * 16, hs, fold[i] ? nullptr : fsc[(c - c0) & 3][i], r0, R, fold[i] && r0 == 0 && R == 16};
            if (__builtin_expect(first, 0)) visit<true>(qa, Kp, imc + 2048 * i, v1, v2, cs, co), first = false;
            else visit<false>(qa, Kp, imc + 2048 * i, v1, v2, cs, co);
            v2 = v1, v1 = cur;
            std::swap(cs, co);
          }
        }
      }
      drain(v1, v2, cs, co);
      for (int i = 0; i < np; ++i) {
        const int pi = p + i;
        const int64_t rows = std::min<int64_t>(16, W.N - (int64_t)pi * 16);
        const __mmask16 mk = rows >= 16 ? 0xffff : (__mmask16)((1u << rows) - 1);
        const __m512 ps = _mm512_castsi512_ps(_mm512_set1_epi32((F4I ? pc[i].base : 127) << 23));  // 2^(base - 127)
        for (int m = 0; m < mc; ++m) {
          float* yp = y + (int64_t)(m0 + m) * ldy + (int64_t)pi * 16;
          __m512 v = _mm512_load_ps(acc + ((size_t)i * mc + m) * 16);
          if constexpr (F4I) v = _mm512_mul_ps(v, ps);
          if (acc_out) v = _mm512_add_ps(v, _mm512_maskz_loadu_ps(mk, yp));
          _mm512_mask_storeu_ps(yp, mk, v);
        }
      }
    }
    m0 += mc;
  }
}

}  // namespace

void gemm_f4_amx(const PackedMat& W, const Act& a, float* y, int64_t ldy, int p0, int p1, bool accumulate, int c0, int c1) {
  XENO_CHECK(a.M >= 1 && (W.fmt == WFmt::F4 || W.fmt == WFmt::F4I) && a.q && a.s, "gemm_f4_amx: {} rows of {}", a.M,
             wfmt_name(W.fmt));
  if (c1 < 0) c1 = W.nchunks();
  if (W.fmt == WFmt::F4I) kernel<true>(W, a, y, ldy, p0, p1, accumulate, c0, c1);
  else kernel<false>(W, a, y, ldy, p0, p1, accumulate, c0, c1);
}

}  // namespace xeno
