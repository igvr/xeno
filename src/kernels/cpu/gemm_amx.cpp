// AMX availability, the per-thread tile configuration (amx_config) and amx_dequant_panel: a P16 panel dequantised into
// the bf16 B-tile / brgemm layout ("pack32": row j of a tile = bf16 pairs (k = 2j, 2j + 1) of 16 output rows) for the
// large-M GEMM (gemm_large.cpp), which keeps a block of them in L2 for all token rows.
#include "kernels/cpu/gemm_amx.h"

#include <cpuid.h>
#include <immintrin.h>

#include <vector>

#include "core/common.h"
#include "kernels/cpu/e8_decode.h"
#include "kernels/cpu/f4i.h"
#include "kernels/cpu/gguf_iq.h"
#include "platform/numa.h"
#include "platform/wait.h"

namespace xeno {

bool amx_available() {
  static int ok = -1;
  if (ok < 0) {
    unsigned a, b, c, d;
    bool cpu = __get_cpuid_count(7, 0, &a, &b, &c, &d) && ((d >> 22) & 1) && ((d >> 24) & 1);
    ok = cpu && enable_amx();
  }
  return ok == 1;
}

alignas(64) static __thread uint8_t t_amx_cfg[64];
void amx_config(const void* cfg) {
  const __m512i c = _mm512_loadu_si512(cfg);
  if (t_amx_held && !_mm512_cmpneq_epi64_mask(c, _mm512_load_si512((const void*)t_amx_cfg))) return;
  _tile_loadconfig(cfg);
  _mm512_store_si512((void*)t_amx_cfg, c);
  t_amx_held = true;
}

bool amx_int8_available() {
  static int ok = -1;
  if (ok < 0) {
    unsigned a, b, c, d;
    ok = amx_available() && __get_cpuid_count(7, 0, &a, &b, &c, &d) && ((d >> 25) & 1);
  }
  return ok == 1;
}

namespace {

// bf16 bits of the 16 e2m1 codes
alignas(64) const uint16_t kF4Bf16[32] = {0x0000, 0x3F00, 0x3F80, 0x3FC0, 0x4000, 0x4040, 0x4080, 0x40C0,
                                          0x8000, 0xBF00, 0xBF80, 0xBFC0, 0xC000, 0xC040, 0xC080, 0xC0C0,
                                          0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};

// add (e-127) to the exponent of non-zero bf16 words (exact power-of-two scaling)
inline __m512i bf16_scale_pow2(__m512i v, __m512i delta) {
  __mmask32 nz = _mm512_test_epi16_mask(v, _mm512_set1_epi16(0x7FFF));
  return _mm512_mask_add_epi16(v, nz, v, delta);
}

// Output layout ("pack32" / AMX B-tile VNNI): element (k, n) of the panel at out[((k/2)*ldb + n0 + n)*2 + k%2].
void dequant_f4(const PackedMat& W, int p, uint16_t* out, int ldb, int n0) {
  const int nch = W.nchunks();
  const size_t cb = wfmt_chunk_bytes(WFmt::F4);
  const uint8_t* pan = W.panel(p);
  const __m512i lut = _mm512_load_si512((const void*)kF4Bf16);
  const __m512i m0f = _mm512_set1_epi8(0x0F);
  // per 128-bit lane: dword d → words (byte 4d, byte 4d+1) / (byte 4d+2, byte 4d+3)
  const __m512i sh01 = _mm512_set4_epi32((int)0x800d800c, (int)0x80098008, (int)0x80058004, (int)0x80018000);
  const __m512i sh23 = _mm512_set4_epi32((int)0x800f800e, (int)0x800b800a, (int)0x80078006, (int)0x80038002);
  for (int c = 0; c < nch; ++c) {
    const uint8_t* ch = pan + (size_t)c * cb;
    for (int b = 0; b < 4; ++b) {
      // per-row exponent delta (e - 127) << 7 replicated into both words of the lane
      __m512i e = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(ch + 16 * 64 + b * 16)));
      __m512i d = _mm512_slli_epi32(_mm512_sub_epi32(e, _mm512_set1_epi32(127)), 7);
      d = _mm512_or_si512(_mm512_and_si512(d, _mm512_set1_epi32(0xFFFF)), _mm512_slli_epi32(d, 16));
      const size_t pr0 = (size_t)(c * 4 + b) * 16;  // first pair-row (K/2) of this 32-K block
      auto row = [&](int pr) { return out + ((pr0 + pr) * ldb + n0) * 2; };
      for (int jj = 0; jj < 4; ++jj) {
        const __m512i v = _mm512_load_si512((const void*)(ch + (b * 4 + jj) * 64));
        const __m512i lo = _mm512_and_si512(v, m0f);
        const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(v, 4), m0f);
        // tile rows (pairs) 4jj+0..3: (lo bytes 0,1) (lo 2,3) (hi 0,1) (hi 2,3)
        __m512i r0 = _mm512_permutexvar_epi16(_mm512_shuffle_epi8(lo, sh01), lut);
        __m512i r1 = _mm512_permutexvar_epi16(_mm512_shuffle_epi8(lo, sh23), lut);
        __m512i r2 = _mm512_permutexvar_epi16(_mm512_shuffle_epi8(hi, sh01), lut);
        __m512i r3 = _mm512_permutexvar_epi16(_mm512_shuffle_epi8(hi, sh23), lut);
        _mm512_store_si512((void*)row(4 * jj + 0), bf16_scale_pow2(r0, d));
        _mm512_store_si512((void*)row(4 * jj + 1), bf16_scale_pow2(r1, d));
        _mm512_store_si512((void*)row(4 * jj + 2), bf16_scale_pow2(r2, d));
        _mm512_store_si512((void*)row(4 * jj + 3), bf16_scale_pow2(r3, d));
      }
    }
  }
}

// F4I: dequant_f4 with each chunk's exponents from its syndrome (f4i.h)
void dequant_f4i(const PackedMat& W, int p, uint16_t* out, int ldb, int n0) {
  const int nch = W.nchunks();
  const uint8_t* pan = W.panel(p);
  F4iPanel pc;
  pc.init(W.aux_data(), p, 0);
  const __m512i lut = _mm512_load_si512((const void*)kF4Bf16);
  const __m512i m0f = _mm512_set1_epi8(0x0F);
  const __m512i sh01 = _mm512_set4_epi32((int)0x800d800c, (int)0x80098008, (int)0x80058004, (int)0x80018000);
  const __m512i sh23 = _mm512_set4_epi32((int)0x800f800e, (int)0x800b800a, (int)0x80078006, (int)0x80038002);
  const __m512i base = _mm512_set1_epi32(pc.base - 127);
  for (int c = 0; c < nch; ++c) {
    const uint8_t* ch = pan + (size_t)c * 1024;
    const __m512i S = pc.wide ? _mm512_setzero_si512() : f4i_apply_escapes(f4i_syndrome16(ch), pc, c);
    for (int b = 0; b < 4; ++b) {
      __m512i e = pc.wide ? _mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(pc.scales(c) + 16 * b))),
                                             _mm512_set1_epi32(127))
                          : _mm512_add_epi32(_mm512_and_si512(_mm512_srli_epi32(S, 2 * b), _mm512_set1_epi32(3)), base);
      __m512i d = _mm512_slli_epi32(e, 7);
      d = _mm512_or_si512(_mm512_and_si512(d, _mm512_set1_epi32(0xFFFF)), _mm512_slli_epi32(d, 16));
      const size_t pr0 = (size_t)(c * 4 + b) * 16;
      auto row = [&](int pr) { return out + ((pr0 + pr) * ldb + n0) * 2; };
      for (int jj = 0; jj < 4; ++jj) {
        const __m512i v = _mm512_load_si512((const void*)(ch + (b * 4 + jj) * 64));
        const __m512i lo = _mm512_and_si512(v, m0f);
        const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(v, 4), m0f);
        __m512i r0 = _mm512_permutexvar_epi16(_mm512_shuffle_epi8(lo, sh01), lut);
        __m512i r1 = _mm512_permutexvar_epi16(_mm512_shuffle_epi8(lo, sh23), lut);
        __m512i r2 = _mm512_permutexvar_epi16(_mm512_shuffle_epi8(hi, sh01), lut);
        __m512i r3 = _mm512_permutexvar_epi16(_mm512_shuffle_epi8(hi, sh23), lut);
        _mm512_store_si512((void*)row(4 * jj + 0), bf16_scale_pow2(r0, d));
        _mm512_store_si512((void*)row(4 * jj + 1), bf16_scale_pow2(r1, d));
        _mm512_store_si512((void*)row(4 * jj + 2), bf16_scale_pow2(r2, d));
        _mm512_store_si512((void*)row(4 * jj + 3), bf16_scale_pow2(r3, d));
      }
    }
  }
}

// E8S: an e8m0 scale per 32-K sub-block = per 8 vectors
void dequant_e8s(const PackedMat& W, int p, uint16_t* out, int ldb, int n0) {
  const int nch = W.nchunks();
  const size_t cb = wfmt_chunk_bytes(WFmt::E8S);
  const uint8_t* pan = W.panel(p);
  const uint8_t* tail = pan + cb * nch;
  const __m512i hi0 = _mm512_load_si512(kE8Bytes.hi), hi1 = _mm512_load_si512(kE8Bytes.hi + 64);
  const __m512i lo0 = _mm512_load_si512(kE8Bytes.lo), lo1 = _mm512_load_si512(kE8Bytes.lo + 64);
  const __m512i m7f = _mm512_set1_epi8(0x7f), m80 = _mm512_set1_epi8((char)0x80);
  for (int c = 0; c < nch; ++c) {
    // the sub-block's e8m0 byte is added to the exponents (pack_e8s keeps fp8 · 2^e inside the bf16 normal range)
    const uint8_t* sub_e = tail + c * 4;
    __m512i delta = _mm512_setzero_si512();
    const uint8_t* ch = pan + (size_t)c * cb;
    for (int v = 0; v < 32; ++v) {
      if (v % 8 == 0) delta = _mm512_set1_epi16((short)(((int)sub_e[v / 8] - 127) << 7));
      const __m512i w = _mm512_load_si512((const void*)(ch + v * 64));
      const __m512i mag = _mm512_and_si512(w, m7f);
      __m512i hb = _mm512_permutex2var_epi8(hi0, mag, hi1);
      const __m512i lb = _mm512_permutex2var_epi8(lo0, mag, lo1);
      hb = _mm512_ternarylogic_epi32(hb, w, m80, 0xF8);
      // vector v covers K 4v..4v+3 → pair rows 2v (k0,k1) and 2v+1 (k2,k3) of the 128-K chunk
      const size_t pr = (size_t)c * 64 + v * 2;  // pair row (K/2 index) of K = 128c + 4v
      _mm512_store_si512((void*)(out + (pr * ldb + n0) * 2), bf16_scale_pow2(_mm512_unpacklo_epi8(lb, hb), delta));
      _mm512_store_si512((void*)(out + ((pr + 1) * ldb + n0) * 2), bf16_scale_pow2(_mm512_unpackhi_epi8(lb, hb), delta));
    }
  }
}

// The GGUF k-quants: the values are exact in fp32 and rounded to bf16 with round-to-nearest-even (vcvtne2ps2bf16) —
// bit-identical to f32_to_bf16 of the reference unpacker (no denormals: |value| >= 2^-24 or 0). Word w of an output
// pair row holds row n = w / 2 (k parity w % 2).

// per 128-bit lane: dword d → words (byte 4d, byte 4d+1) / (byte 4d+2, byte 4d+3), zero-extended
inline __m512i shuf_pair01() { return _mm512_set4_epi32((int)0x800d800c, (int)0x80098008, (int)0x80058004, (int)0x80018000); }
inline __m512i shuf_pair23() { return _mm512_set4_epi32((int)0x800f800e, (int)0x800b800a, (int)0x80078006, (int)0x80038002); }

// Q8B (GGUF Q8_0): per chunk 32 vectors (lane r: K 4v..4v+3 as u8 = q + 128) with an fp16 scale per (row, 32 K).
void dequant_q8b(const PackedMat& W, int p, uint16_t* out, int ldb, int n0) {
  const int nch = W.nchunks();
  const size_t cb = wfmt_chunk_bytes(WFmt::Q8B);
  const uint8_t* pan = W.panel(p);
  const __m512i sh01 = shuf_pair01(), sh23 = shuf_pair23(), k128 = _mm512_set1_epi16(128);
  const __m512i ilo = _mm512_set_epi32(7, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 0, 0);
  const __m512i ihi = _mm512_add_epi32(ilo, _mm512_set1_epi32(8));
  for (int c = 0; c < nch; ++c) {
    const uint8_t* ch = pan + (size_t)c * cb;
    for (int b = 0; b < 4; ++b) {
      const __m512 s = _mm512_cvtph_ps(_mm256_load_si256((const __m256i*)(ch + 2048 + 32 * b)));
      const __m512 slo = _mm512_permutexvar_ps(ilo, s), shi = _mm512_permutexvar_ps(ihi, s);
      for (int v = b * 8; v < b * 8 + 8; ++v) {
        const __m512i x = _mm512_load_si512((const void*)(ch + (size_t)v * 64));
        for (int h = 0; h < 2; ++h) {
          const __m512i q = _mm512_sub_epi16(_mm512_shuffle_epi8(x, h ? sh23 : sh01), k128);
          const __m512 f0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(q))), slo);
          const __m512 f1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(q, 1))), shi);
          const size_t pr = (size_t)c * 64 + 2 * v + h;
          _mm512_store_si512((void*)(out + (pr * ldb + n0) * 2), (__m512i)_mm512_cvtne2ps_pbh(f1, f0));
        }
      }
    }
  }
}

// Q5K (GGUF Q5_K): ggml's value d · sc · u − dmin · m (the product is exact in fp32: one rounding, as ggml's) → bf16.
void dequant_q5k(const PackedMat& W, int p, uint16_t* out, int ldb, int n0) {
  const int nch = W.nchunks();
  const size_t cb = wfmt_chunk_bytes(WFmt::Q5K);
  const uint8_t* pan = W.panel(p);
  const uint8_t* tail = pan + cb * nch;
  const __m512i sh01 = shuf_pair01(), sh23 = shuf_pair23();
  const __m512i ilo = _mm512_set_epi32(7, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 0, 0);
  const __m512i ihi = _mm512_add_epi32(ilo, _mm512_set1_epi32(8));
  for (int c = 0; c < nch; ++c) {
    const uint8_t* ch = pan + (size_t)c * cb;
    for (int b = 0; b < 4; ++b) {
      __m512i u[8];
      q5k_codes(ch, b, u);
      const Q5kScales S = q5k_scales(tail + (size_t)(c >> 1) * 256, (c & 1) * 4 + b);
      const __m512 alo = _mm512_permutexvar_ps(ilo, S.a), ahi = _mm512_permutexvar_ps(ihi, S.a);
      const __m512 blo = _mm512_permutexvar_ps(ilo, S.b), bhi = _mm512_permutexvar_ps(ihi, S.b);
      for (int j = 0; j < 8; ++j)
        for (int h = 0; h < 2; ++h) {
          const __m512i q = _mm512_shuffle_epi8(u[j], h ? sh23 : sh01);
          const __m512 f0 = _mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(q))), alo, blo);
          const __m512 f1 = _mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(q, 1))), ahi, bhi);
          const size_t pr = (size_t)c * 64 + 2 * (8 * b + j) + h;
          _mm512_store_si512((void*)(out + (pr * ldb + n0) * 2), (__m512i)_mm512_cvtne2ps_pbh(f1, f0));
        }
    }
  }
}

// Q2K (GGUF Q2_K): ggml's value (d · sc) · q − dmin · m (one rounding: the product is exact) → bf16
void dequant_q2k(const PackedMat& W, int p, uint16_t* out, int ldb, int n0) {
  const int nch = W.nchunks();
  const size_t cb = wfmt_chunk_bytes(WFmt::Q2K);
  const uint8_t* pan = W.panel(p);
  const uint8_t* tail = pan + cb * nch;
  const __m512i sh01 = shuf_pair01(), sh23 = shuf_pair23();
  const __m512i ilo = _mm512_set_epi32(7, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 0, 0);
  const __m512i ihi = _mm512_add_epi32(ilo, _mm512_set1_epi32(8));
  const __m128i m0f = _mm_set1_epi8(15);
  for (int c = 0; c < nch; ++c) {
    const uint8_t* ch = pan + (size_t)c * cb;
    const uint8_t* te = tail + (size_t)(c >> 1) * 64;
    const __m512 d = _mm512_cvtph_ps(_mm256_load_si256((const __m256i*)te)), dmin = _mm512_cvtph_ps(_mm256_load_si256((const __m256i*)(te + 32)));
    __m512i v8[8];
    for (int v = 0; v < 8; ++v) v8[v] = _mm512_load_si512((const void*)(ch + 64 * v));
    for (int b = 0; b < 4; ++b) {
      __m512i u[8];
      q2k_codes(v8, b, u);
      for (int e = 0; e < 2; ++e) {
        const __m128i sb = _mm_load_si128((const __m128i*)(ch + 512 + 16 * (2 * b + e)));
        const __m512 A = _mm512_mul_ps(d, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(sb, m0f))));
        const __m512 B = _mm512_mul_ps(dmin, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(sb, 4), m0f))));
        const __m512 alo = _mm512_permutexvar_ps(ilo, A), ahi = _mm512_permutexvar_ps(ihi, A);
        const __m512 blo = _mm512_permutexvar_ps(ilo, B), bhi = _mm512_permutexvar_ps(ihi, B);
        for (int j = 4 * e; j < 4 * e + 4; ++j)
          for (int h = 0; h < 2; ++h) {
            const __m512i q = _mm512_shuffle_epi8(u[j], h ? sh23 : sh01);
            const __m512 f0 = _mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(q))), alo, blo);
            const __m512 f1 = _mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(q, 1))), ahi, bhi);
            const size_t pr = (size_t)c * 64 + 2 * (8 * b + j) + h;
            _mm512_store_si512((void*)(out + (pr * ldb + n0) * 2), (__m512i)_mm512_cvtne2ps_pbh(f1, f0));
          }
      }
    }
  }
}

// Q6K (GGUF Q6_K): ggml's value (d · sc) · (q − 32), exact in fp32 → bf16
void dequant_q6k(const PackedMat& W, int p, uint16_t* out, int ldb, int n0) {
  const int nch = W.nchunks();
  const size_t cb = wfmt_chunk_bytes(WFmt::Q6K);
  const uint8_t* pan = W.panel(p);
  const uint8_t* tail = pan + cb * nch;
  const __m512i sh01 = shuf_pair01(), sh23 = shuf_pair23(), k32 = _mm512_set1_epi16(32);
  const __m512i ilo = _mm512_set_epi32(7, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 0, 0);
  const __m512i ihi = _mm512_add_epi32(ilo, _mm512_set1_epi32(8));
  for (int c = 0; c < nch; ++c) {
    const uint8_t* ch = pan + (size_t)c * cb;
    const __m512 d = _mm512_cvtph_ps(_mm256_load_si256((const __m256i*)(tail + (size_t)(c >> 1) * 32)));
    for (int b = 0; b < 4; ++b) {
      __m512i u[8];
      q6k_codes(ch, b, u);
      for (int e = 0; e < 2; ++e) {
        const __m512 A = _mm512_mul_ps(d, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(ch + 1536 + 16 * (2 * b + e))))));
        const __m512 alo = _mm512_permutexvar_ps(ilo, A), ahi = _mm512_permutexvar_ps(ihi, A);
        for (int j = 4 * e; j < 4 * e + 4; ++j)
          for (int h = 0; h < 2; ++h) {
            const __m512i q = _mm512_sub_epi16(_mm512_shuffle_epi8(u[j], h ? sh23 : sh01), k32);
            const __m512 f0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(q))), alo);
            const __m512 f1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(q, 1))), ahi);
            const size_t pr = (size_t)c * 64 + 2 * (8 * b + j) + h;
            _mm512_store_si512((void*)(out + (pr * ldb + n0) * 2), (__m512i)_mm512_cvtne2ps_pbh(f1, f0));
          }
      }
    }
  }
}

// generic path through the reference unpacker (other formats): float → bf16 tile layout
void dequant_generic(const PackedMat& W, int p, uint16_t* out, int ldb, int n0) {
  PackedMat one = W;
  one.data = W.panel(p);
  one.N = std::min<int64_t>(16, W.N - (int64_t)p * 16);
  one.Np = 16;
  std::vector<float> f((size_t)one.N * W.Kp, 0.f);
  one.K = W.Kp;  // the full padded width: the padding holds zero codes / scales and decodes to zero
  unpack_to_f32(one, f.data());
  int ntile = (int)(W.Kp / 32);
  for (int t = 0; t < ntile; ++t)
    for (int j = 0; j < 16; ++j)
      for (int n = 0; n < 16; ++n)
        for (int q = 0; q < 2; ++q) {
          int64_t k = (int64_t)t * 32 + 2 * j + q;
          float v = n < one.N ? f[(size_t)n * W.Kp + k] : 0.f;
          out[(((size_t)t * 16 + j) * ldb + n0 + n) * 2 + q] = f32_to_bf16(v);
        }
}

}  // namespace

void amx_dequant_panel(const PackedMat& W, int p, uint16_t* out, int ldb, int n0) {
  switch (W.fmt) {
    case WFmt::F4: dequant_f4(W, p, out, ldb, n0); break;
    case WFmt::F4I: dequant_f4i(W, p, out, ldb, n0); break;
    case WFmt::E8S: dequant_e8s(W, p, out, ldb, n0); break;
    case WFmt::Q8B: dequant_q8b(W, p, out, ldb, n0); break;
    case WFmt::Q5K: dequant_q5k(W, p, out, ldb, n0); break;
    case WFmt::Q2K: dequant_q2k(W, p, out, ldb, n0); break;
    case WFmt::Q6K: dequant_q6k(W, p, out, ldb, n0); break;
    case WFmt::BF16: {
      // already in tile layout: chunk = 64 vectors × 64 B = 4 tiles of (16 pair-rows × 64 B)
      if (ldb == 16 && n0 == 0) {
        memcpy(out, W.panel(p), (size_t)W.nchunks() * wfmt_chunk_bytes(WFmt::BF16));
      } else {
        const uint8_t* src = W.panel(p);
        for (size_t pr = 0; pr < (size_t)W.Kp / 2; ++pr)
          memcpy(out + (pr * ldb + n0) * 2, src + pr * 64, 64);
      }
      break;
    }
    default: dequant_generic(W, p, out, ldb, n0); break;
  }
}

}  // namespace xeno
