// The lightning indexer's bf16 key packing and brgemm scoring (index_bf16.h).
#include "kernels/cpu/index_bf16.h"

#include <immintrin.h>

#include <cstring>
#include <vector>

#include "core/common.h"
#include "core/trace.h"
#include "kernels/cpu/brgemm.h"
#include "kernels/cpu/gemm_amx.h"
#include "kernels/cpu/ops.h"

namespace xeno {

bool idx_bf16_enabled() {
  static int v = -1;
  if (v < 0) v = amx_available() && brgemm_available();
  return v == 1;
}

namespace {
// e2m1 code → bf16 bits of the unscaled value (codes 0..7 positive, 8..15 negative), as a 32-word vpermw table
inline __m512i fp4_bf16_table() {
  alignas(64) uint16_t t[32];
  for (int i = 0; i < 32; ++i) t[i] = f32_to_bf16(kFp4Values[i & 15]);
  return _mm512_load_si512(t);
}

// one 16-key group of the grouped cache → columns [col0, col0 + 16) of a pack32 block with ld columns per pair row
// ([64 dim pairs][ld][2] bf16)
struct GroupPacker {
  __m512i lut, dup0, dup1, shv, m0f, mabs;
  GroupPacker() {
    lut = fp4_bf16_table();
    // word i of the zero-extended 32-byte row holds byte i: byte 2l = codes of dims (4u, 4u+1), byte 2l+1 =
    // (4u+2, 4u+3) of lane l. dup0/dup1 put lane l's byte 0 / byte 1 into words 2l and 2l+1; shifts pick the low /
    // high nibble.
    alignas(64) uint16_t d0[32], d1[32], sh[32];
    for (int l = 0; l < 16; ++l) {
      d0[2 * l] = d0[2 * l + 1] = (uint16_t)(2 * l);
      d1[2 * l] = d1[2 * l + 1] = (uint16_t)(2 * l + 1);
      sh[2 * l] = 0;
      sh[2 * l + 1] = 4;
    }
    dup0 = _mm512_load_si512(d0);
    dup1 = _mm512_load_si512(d1);
    shv = _mm512_load_si512(sh);
    m0f = _mm512_set1_epi16(0x000f);
    mabs = _mm512_set1_epi16(0x7fff);
  }
  void zero(uint16_t* ob, int ld, int col0) const {
    for (int pr = 0; pr < 64; ++pr) _mm512_storeu_si512(ob + ((size_t)pr * ld + col0) * 2, _mm512_setzero_si512());
  }
  void pack(const uint8_t* grp, uint16_t* ob, int ld, int col0) const {
    const int8_t* ex = (const int8_t*)(grp + 4 * 8 * 16 * 2);
    alignas(64) uint16_t e2[32];
    for (int b = 0; b < 4; ++b) {
      for (int l = 0; l < 16; ++l) e2[2 * l] = e2[2 * l + 1] = (uint16_t)((int16_t)ex[b * 16 + l] << 7);
      const __m512i ev = _mm512_load_si512(e2);
      for (int u = 0; u < 8; ++u) {
        const __m512i wv = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(grp + (size_t)(b * 8 + u) * 32)));
        for (int half = 0; half < 2; ++half) {
          const __m512i x = _mm512_permutexvar_epi16(half ? dup1 : dup0, wv);
          const __m512i code = _mm512_and_si512(_mm512_srlv_epi16(x, shv), m0f);
          __m512i bits = _mm512_permutexvar_epi16(code, lut);
          // × 2^e: add e to the bf16 exponent field of non-zero values (exact for the cache's scale range)
          const __mmask32 nz = _mm512_test_epi16_mask(bits, mabs);
          bits = _mm512_mask_add_epi16(bits, nz, bits, ev);
          const int pr = b * 16 + 2 * u + half;  // dims (b·32 + 4u + 2·half, +1)
          _mm512_storeu_si512(ob + ((size_t)pr * ld + col0) * 2, bits);
        }
      }
    }
  }
};
}  // namespace

void idx_pack_keys_bf16(const uint8_t* groups, int g0, int g_end, int nblk, uint16_t* out) {
  static const GroupPacker gp;
  for (int bk = 0; bk < nblk; ++bk) {
    uint16_t* ob = out + (size_t)bk * kIdxKeyBlkElems;
    for (int gi = 0; gi < 4; ++gi) {
      const int g = g0 + bk * 4 + gi;
      if (g >= g_end) gp.zero(ob, kIdxKeyBlk, 16 * gi);  // zero columns 16·gi .. 16·gi+15 of every pair row
      else gp.pack(groups + (size_t)g * kIdxGroupBytes, ob, kIdxKeyBlk, 16 * gi);
    }
  }
}

void idx_pack_span_bf16(const uint8_t* groups, int g, int ng, uint16_t* out) {
  static const GroupPacker gp;
  for (int gi = 0; gi < ng; ++gi) gp.pack(groups + (size_t)(g + gi) * kIdxGroupBytes, out, kIdxGroup * ng, kIdxGroup * gi);
}

void idx_queries_bf16(const float* q, int rows, uint16_t* out) {
  const size_t n = (size_t)rows * 128;
  for (size_t i = 0; i < n; i += 32)
    _mm512_storeu_si512(out + i, (__m512i)_mm512_cvtne2ps_pbh(_mm512_loadu_ps(q + i + 16), _mm512_loadu_ps(q + i)));
}

bool idx_scores_bf16(const uint16_t* A, int tb, int heads, const uint16_t* kblk, const float* w, float* out, int64_t ldo,
                     float* cbuf) {
  const int M = tb * heads;
  const BrgemmKernel* k = brgemm_bf16(M, kIdxKeyBlk, 128, 128, kIdxKeyBlk, false);
  if (!k) return false;
  brgemm_exec(k, A, kblk, cbuf);
  for (int t = 0; t < tb; ++t) {
    __m512 s0 = _mm512_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    const __m512 z = _mm512_setzero_ps();
    for (int h = 0; h < heads; ++h) {
      const float* c = cbuf + ((size_t)t * heads + h) * kIdxKeyBlk;
      const __m512 wh = _mm512_set1_ps(w[(size_t)t * heads + h]);
      s0 = _mm512_fmadd_ps(_mm512_max_ps(_mm512_loadu_ps(c), z), wh, s0);
      s1 = _mm512_fmadd_ps(_mm512_max_ps(_mm512_loadu_ps(c + 16), z), wh, s1);
      s2 = _mm512_fmadd_ps(_mm512_max_ps(_mm512_loadu_ps(c + 32), z), wh, s2);
      s3 = _mm512_fmadd_ps(_mm512_max_ps(_mm512_loadu_ps(c + 48), z), wh, s3);
    }
    float* o = out + (size_t)t * ldo;
    _mm512_storeu_ps(o, s0);
    _mm512_storeu_ps(o + 16, s1);
    _mm512_storeu_ps(o + 32, s2);
    _mm512_storeu_ps(o + 48, s3);
  }
  return true;
}

bool idx_scores_bf16_span(const uint16_t* A, int heads, const uint16_t* kspan, int ng, const float* w, float* out,
                          float* cbuf) {
  if (ng == 4) return idx_scores_bf16(A, 1, heads, kspan, w, out, kIdxKeyBlk, cbuf);
  const int N = kIdxGroup * ng;
  const BrgemmKernel* k = brgemm_bf16(heads, N, 128, 128, N, false);
  if (!k) return false;
  brgemm_exec(k, A, kspan, cbuf);
  const __m512 z = _mm512_setzero_ps();
  for (int g = 0; g < ng; ++g) {  // per 16 columns: the head order and FMA chain of idx_scores_bf16's
    __m512 s0 = _mm512_setzero_ps();
    for (int h = 0; h < heads; ++h)
      s0 = _mm512_fmadd_ps(_mm512_max_ps(_mm512_loadu_ps(cbuf + (size_t)h * N + g * kIdxGroup), z), _mm512_set1_ps(w[h]), s0);
    _mm512_storeu_ps(out + g * kIdxGroup, s0);
  }
  return true;
}

bool idx_bf16_span_check() {
  static int v = -1;
  if (v >= 0) return v == 1;
  ZoneScoped;
  // 8 key blocks of random fp4 · 2^e keys (the cache's value set), 32 heads of random bf16 queries / weights
  constexpr int IH = 32, ngrp = 32;
  std::vector<uint8_t> keys((size_t)ngrp * kIdxGroupBytes);
  uint32_t x = 0x9e3779b9u;
  auto rnd = [&] { x ^= x << 13, x ^= x >> 17, x ^= x << 5; return x; };
  for (size_t i = 0; i < keys.size(); ++i) keys[i] = (uint8_t)rnd();
  for (int g = 0; g < ngrp; ++g) {  // exponents within the cache's range (int8 per 32 dims and entry)
    int8_t* ex = (int8_t*)(keys.data() + (size_t)g * kIdxGroupBytes + 4 * 8 * 16 * 2);
    for (int i = 0; i < 4 * 16; ++i) ex[i] = (int8_t)((int)(rnd() % 13) - 6);
  }
  std::vector<float> q((size_t)IH * 128), w(IH);
  for (auto& f : q) f = (float)((int)(rnd() % 2001) - 1000) / 256.f;
  for (auto& f : w) f = (float)((int)(rnd() % 2001) - 1000) / 512.f;
  Vec64<uint16_t> A((size_t)IH * 128), kb(kIdxKeyBlkElems), ks(kIdxKeyBlkElems);  // brgemm operands: cache-line aligned
  idx_queries_bf16(q.data(), IH, A.data());
  Vec64<float> cbuf((size_t)IH * kIdxKeyBlk);
  std::vector<float> o64(kIdxKeyBlk), os(kIdxKeyBlk);
  bool ok = true;
  for (int b = 0; b < ngrp / 4 && ok; ++b) {
    idx_pack_keys_bf16(keys.data(), b * 4, ngrp, 1, kb.data());
    ok &= idx_scores_bf16(A.data(), 1, IH, kb.data(), w.data(), o64.data(), kIdxKeyBlk, cbuf.data());
    for (int g0 = 0; g0 < 4 && ok; ++g0)
      for (int ng = 1; g0 + ng <= 4 && ok; ++ng) {
        idx_pack_span_bf16(keys.data(), b * 4 + g0, ng, ks.data());
        ok &= idx_scores_bf16_span(A.data(), IH, ks.data(), ng, w.data(), os.data(), cbuf.data()) &&
              memcmp(os.data(), o64.data() + g0 * kIdxGroup, (size_t)ng * kIdxGroup * 4) == 0;
      }
  }
  v = ok;
  return ok;
}

}  // namespace xeno
