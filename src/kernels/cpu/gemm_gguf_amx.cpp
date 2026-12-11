// The GGUF i-quants (IQ2XXS, IQ2XS, IQ2S, IQ3XXS, IQ1S) over any number of activation rows on AMX-INT8, the weights
// looked up once per chunk for all of them (compiled with -mamx-tile -mamx-int8). gemv_gguf.cpp holds the
// arithmetic's definition: integer sums per (row, scale group), then acc = fma(float(sum), scale · s_x, acc) with the
// groups ascending — this kernel gives the same bits for every row count.
//
// The tile pipeline is gemm_f4_amx.cpp's (its header has the reasons for the order): A = 16 rows of int8 activations
// straight from their bytes, B = the lines of a chunk's decoded image, four C tiles in rotation with the stores and
// the float epilogue of a product trailing two units behind it. What differs:
//   * a unit is a scale group: 32 K (IQ2XXS, IQ3XXS: 8 B lines) or 16 K (IQ2XS, IQ2S: 4 lines), so a chunk is one
//     or two spans of four units;
//   * the image holds the signed weights: a block's gathered magnitudes (8 rows x 8 K per vector), negated under
//     their sign masks, the two panel halves interleaved into lines of 16 rows x 4 K;
//   * every unit has a scale vector (16 rows), multiplied by the row's activation scale in the epilogue.
#include <immintrin.h>

#include <algorithm>
#include <vector>

#include "core/check.h"
#include "core/common.h"
#include "kernels/cpu/gemm_amx.h"
#include "kernels/cpu/gemv.h"
#include "kernels/cpu/gguf_iq.h"

namespace xeno {

namespace {

struct alignas(64) TileCfg {
  uint8_t palette = 1, start_row = 0;
  uint8_t reserved[14] = {0};
  uint16_t colsb[16] = {0};
  uint8_t rows[16] = {0};
};

constexpr int kNP = 2;     // panels per pass: they share the A tiles (four: their images and accumulators crowd L1)
constexpr int kTok = 128;  // rows per super-group: the accumulators of a pass are kNP x rows x 64 B
constexpr int kWpf = 2;    // weight stream: chunks ahead of the one being looked up

struct Scratch {
  std::vector<uint8_t> mem;
  std::vector<float> accv;
  uint8_t* img = nullptr;  // [2 chunk slots][kNP]: 2 KB each
  int32_t* cb = nullptr;   // the stored C tiles: [visit parity][unit][16 x 16], two pages
  Scratch() {
    mem.resize(4096 * (size_t)(kNP + 2 + 1));
    uint8_t* p = (uint8_t*)(((uintptr_t)mem.data() + 4095) & ~uintptr_t(4095));
    img = p, cb = (int32_t*)(p + 4096 * (size_t)kNP);
  }
};

// A panel visit = one panel under one group of 16 rows in one span: four units.
struct Visit {
  float* ap;        // accumulators of the group's first tile row
  const float* hs;  // s_x of the group's first row for the span's first unit (row r at hs + ld r)
  int64_t ld;
  const __m512* f;  // the panel's four scale vectors of the span
  int r0, r1;       // tile rows that are this group's to add (the last group overlaps the one before)
};

// rows [4 QD, 4 QD + 4) of a visit's epilogue; cb: the visit's stored tiles [unit][16 x 16]; NS = 2: two units per
// activation scale
template <int QD, int NS>
inline __attribute__((always_inline)) void epilogue(const Visit& v, const int32_t* cb) {
  const int ra = std::max(4 * QD, v.r0), rb = std::min(4 * QD + 4, v.r1);
  constexpr int u1 = 1 / NS, u2 = 2 / NS, u3 = 3 / NS;
  for (int r = ra; r < rb; ++r) {
    const float* h = v.hs + v.ld * r;
    __m512 a = _mm512_load_ps(v.ap + 16 * r);
    a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(cb + 16 * r)), _mm512_mul_ps(v.f[0], _mm512_set1_ps(h[0])), a);
    a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(cb + 256 + 16 * r)), _mm512_mul_ps(v.f[1], _mm512_set1_ps(h[u1])), a);
    a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(cb + 512 + 16 * r)), _mm512_mul_ps(v.f[2], _mm512_set1_ps(h[u2])), a);
    a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(cb + 768 + 16 * r)), _mm512_mul_ps(v.f[3], _mm512_set1_ps(h[u3])), a);
    _mm512_store_ps(v.ap + 16 * r, a);
  }
}

// One visit: UA = activation bytes per unit, UB = image bytes per unit. v1 / v2: the visits one and two back, whose
// stores and epilogues run beside this one's products (cs = this visit's tile buffer, co = the other).
template <bool FIRST, int UA, int UB>
inline __attribute__((always_inline)) void visit(const int8_t* qa, int64_t Kp, const uint8_t* im, const Visit& v1, const Visit& v2,
                                                 int32_t* cs, int32_t* co) {
  _tile_loadd(4, qa, Kp);
  _tile_loadd(6, im, 64);
  epilogue<2, 32 / UA>(v2, cs);
  if constexpr (!FIRST) _tile_stored(2, co + 512, 64);
  _tile_zero(0);
  _tile_dpbssd(0, 4, 6);
  _tile_loadd(5, qa + UA, Kp);
  _tile_loadd(7, im + UB, 64);
  epilogue<3, 32 / UA>(v2, cs);
  if constexpr (!FIRST) _tile_stored(3, co + 768, 64);
  _tile_zero(1);
  _tile_dpbssd(1, 5, 7);
  _tile_loadd(4, qa + 2 * UA, Kp);
  _tile_loadd(6, im + 2 * UB, 64);
  epilogue<0, 32 / UA>(v1, co);
  _tile_stored(0, cs, 64);
  _tile_zero(2);
  _tile_dpbssd(2, 4, 6);
  _tile_loadd(5, qa + 3 * UA, Kp);
  _tile_loadd(7, im + 3 * UB, 64);
  epilogue<1, 32 / UA>(v1, co);
  _tile_stored(1, cs + 256, 64);
  _tile_zero(3);
  _tile_dpbssd(3, 5, 7);
}
template <int UA>
inline __attribute__((always_inline)) void drain(const Visit& v1, const Visit& v2, int32_t* cs, int32_t* co) {
  epilogue<2, 32 / UA>(v2, cs);
  epilogue<3, 32 / UA>(v2, cs);
  _tile_stored(2, co + 512, 64);
  _tile_stored(3, co + 768, 64);
  epilogue<0, 32 / UA>(v1, co);
  epilogue<1, 32 / UA>(v1, co);
  epilogue<2, 32 / UA>(v1, co);
  epilogue<3, 32 / UA>(v1, co);
}

template <class F>
void kernel(const PackedMat& W, const Act& a, float* y, int64_t ldy, int p0, int p1, bool acc_out, int c0, int c1) {
  constexpr int NS = F::NS, UA = 32 / NS, UB = 512 / NS, SPAN = 128 / NS;
  const IqConsts& C = iq_consts();
  static thread_local Scratch st;
  const int M = a.M, R = std::min(M, 16);
  const int64_t Kp = a.Kp, nbk = Kp / 32;
  const size_t pbytes = W.panel_bytes(), cbytes = wfmt_chunk_bytes(F::fmt);
  const int nch = W.nchunks();
  TileCfg cfg;
  for (int t = 0; t < 4; ++t) cfg.colsb[t] = 64, cfg.rows[t] = (uint8_t)R;       // C
  for (int t = 4; t < 6; ++t) cfg.colsb[t] = UA, cfg.rows[t] = (uint8_t)R;       // A: a unit of R rows
  for (int t = 6; t < 8; ++t) cfg.colsb[t] = 64, cfg.rows[t] = (uint8_t)(UA / 4);  // B: lines of 16 rows x 4 K
  amx_config(&cfg);
  const __m512i odd = _mm512_add_epi32(C.even, _mm512_set1_epi32(1));
  const __m256 unit = _mm256_set1_ps(F::unit);
  alignas(64) __m512 fsc[4][kNP][4 * NS];  // per chunk (ring): the panels' scale vectors
  for (int m0 = 0; m0 < M;) {
    int mc = M - m0;
    if (mc >= kTok + 16) mc = kTok;  // the tail joins the last super-group: none is shorter than a tile
    const int G = (mc + 15) / 16;
    const int8_t* q = a.q + (int64_t)m0 * Kp;
    const float* s = a.s + (int64_t)m0 * nbk;
    if (st.accv.size() < (size_t)kNP * mc * 16 + 16) st.accv.resize((size_t)kNP * mc * 16 + 16);
    float* const acc = (float*)(((uintptr_t)st.accv.data() + 63) & ~uintptr_t(63));
    for (int p = p0; p < p1; p += kNP) {
      const int np = std::min(kNP, p1 - p);
      memset(acc, 0, (size_t)np * mc * 64);
      const uint8_t* pan[kNP];
      for (int i = 0; i < np; ++i) pan[i] = W.data + pbytes * (size_t)(p + i);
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
          const uint8_t* dp = pan[i] + cbytes * (size_t)nch + (size_t)(c >> 1) * 32;
          const __m256 du0 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_load_si128((const __m128i*)dp)), unit);
          const __m256 du1 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_load_si128((const __m128i*)(dp + 16))), unit);
          uint8_t* im = st.img + 2048 * (size_t)(((c - c0) & 1) * kNP + i);
          __m512* fs = fsc[(c - c0) & 3][i];
          for (int b = 0; b < 4; ++b) {
            IqBlock B0, B1;
            F::decode(ch, b, 0, du0, C, B0);
            F::decode(ch, b, 1, du1, C, B1);
#pragma GCC unroll 4
            for (int j = 0; j < 4; ++j) {
              const __m512i w0 = iq_signed<F>(B0, j), w1 = iq_signed<F>(B1, j);
              _mm512_store_si512((void*)(im + 512 * b + 128 * j), _mm512_permutex2var_epi32(w0, C.even, w1));
              _mm512_store_si512((void*)(im + 512 * b + 128 * j + 64), _mm512_permutex2var_epi32(w0, odd, w1));
            }
            for (int e = 0; e < NS; ++e) fs[b * NS + e] = _mm512_insertf32x8(_mm512_castps256_ps512(B0.sc[e]), B1.sc[e], 1);
          }
        }
      };
      Visit v1{acc, a.s, nbk, fsc[0][0], 0, 0}, v2 = v1;  // no rows
      int32_t *cs = st.cb, *co = st.cb + 1024;
      bool first = true;
      for (int k = 0; k < kWpf; ++k) wprefetch(c0 + k);
      decode(c0);
      for (int c = c0; c < c1; ++c) {
        if (c + 1 < c1) decode(c + 1);
        const uint8_t* const imc = st.img + 2048 * (size_t)(((c - c0) & 1) * kNP);
        for (int sp = 0; sp < NS; ++sp) {
          for (int g = 0; g < G; ++g) {
            const int start = mc >= 16 ? std::min(g * 16, mc - 16) : 0, r0 = g * 16 - start;
            const int8_t* qa = q + (int64_t)start * Kp + (int64_t)c * 128 + sp * SPAN;
            if (g + 1 < G || sp + 1 < NS || c + 1 < c1) {  // the rows the next group visit reads
              const int ns = g + 1 < G ? std::min((g + 1) * 16, mc - 16) : 0;
              const char* nx = (const char*)q + (int64_t)ns * Kp + (int64_t)c * 128 + (g + 1 < G ? sp * SPAN : (sp + 1) * SPAN);
              for (int r = 0; r < R; ++r) {
                _mm_prefetch(nx + (int64_t)r * Kp, _MM_HINT_T0);
                if (SPAN > 64) _mm_prefetch(nx + (int64_t)r * Kp + 64, _MM_HINT_T0);
              }
            }
            const float* hs = s + (int64_t)start * nbk + 4 * c + 2 * sp;  // (NS = 2: span sp = blocks 2 sp, 2 sp + 1)
            for (int i = 0; i < np; ++i) {
              const Visit cur{acc + ((size_t)i * mc + start) * 16, hs, nbk, fsc[(c - c0) & 3][i] + 4 * sp, r0, R};
              const uint8_t* im = imc + 2048 * (size_t)i + 4 * UB * sp;
              if (__builtin_expect(first, 0)) visit<true, UA, UB>(qa, Kp, im, v1, v2, cs, co), first = false;
              else visit<false, UA, UB>(qa, Kp, im, v1, v2, cs, co);
              v2 = v1, v1 = cur;
              std::swap(cs, co);
            }
          }
        }
      }
      drain<UA>(v1, v2, cs, co);
      for (int i = 0; i < np; ++i) {
        const int pi = p + i;
        const int64_t rows = std::min<int64_t>(16, W.N - (int64_t)pi * 16);
        const __mmask16 mk = rows >= 16 ? 0xffff : (__mmask16)((1u << rows) - 1);
        for (int m = 0; m < mc; ++m) {
          float* yp = y + (int64_t)(m0 + m) * ldy + (int64_t)pi * 16;
          __m512 v = _mm512_load_ps(acc + ((size_t)i * mc + m) * 16);
          if (acc_out) v = _mm512_add_ps(v, _mm512_maskz_loadu_ps(mk, yp));
          _mm512_mask_storeu_ps(yp, mk, v);
        }
      }
    }
    m0 += mc;
  }
}

}  // namespace

void gemm_iq_amx(const PackedMat& W, const Act& a, float* y, int64_t ldy, int p0, int p1, bool accumulate, int c0, int c1) {
  XENO_CHECK(a.M >= 1 && wfmt_is_iq(W.fmt) && a.q && a.s, "gemm_iq_amx: {} rows of {}", a.M, wfmt_name(W.fmt));
  if (c1 < 0) c1 = W.nchunks();
  if (p1 <= p0 || c1 <= c0) return;
  switch (W.fmt) {
    case WFmt::IQ2XXS: return kernel<FmtIq2xxs>(W, a, y, ldy, p0, p1, accumulate, c0, c1);
    case WFmt::IQ2XS: return kernel<FmtIq2xs>(W, a, y, ldy, p0, p1, accumulate, c0, c1);
    case WFmt::IQ2S: return kernel<FmtIq2s>(W, a, y, ldy, p0, p1, accumulate, c0, c1);
    case WFmt::IQ1S: return kernel<FmtIq1s>(W, a, y, ldy, p0, p1, accumulate, c0, c1);
    default: return kernel<FmtIq3xxs>(W, a, y, ldy, p0, p1, accumulate, c0, c1);
  }
}

}  // namespace xeno
