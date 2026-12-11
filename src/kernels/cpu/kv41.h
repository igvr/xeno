// DeepSeek-V4.1 (Flash-1017) KV-cache entries: the scalar definitions, portable (no intrinsics: the native tests on a
// host without AVX-512 include this header alone). The AVX-512 packers / decoders the engine runs are in ops.h
// (kv41w_pack / kv41w_unpack / kv41c_unpack ...) and must equal these bit for bit.
//
// model.py (1017) simulates two quantisations of the attention KV and attends to the dequantised values (bf16 tensors;
// every value below is exact in bf16, so storing the codes loses nothing):
//  * window KV (Attention._window_kv, DSparkAttention): act_quant(kv, 32, "ue8m0") over the WHOLE post-RoPE vector —
//    rope dims included (DSV4 kept them in bf16 and quantised the rest per 64):
//      s = 2^ceil(log2(max(amax, 1e-4) / 448)),  y = e4m3_rne(clamp(x / s, ±448)),  x' = y · s
//    entry (kKv41WinBytes = D + D/32): [0, D) e4m3 codes | [D, D + D/32) int8 exponents log2 s
//  * compressed KV (Attention._compress_kv on kv sources): fp4_act_quant(latent, 16, scale_dtype=e4m3) after the
//    latent's RoPE — groups of 16 with an e4m3 (not power-of-two) scale, so x / s is a true division:
//      s = e4m3_rne(max(amax, 6·2^-9) / 6),  q = e2m1_rne(clamp(x / s, ±6)),  x' = q · s
//    entry (kKv41CompBytes = D/2 + D/16): [0, D/2) e2m1 codes, element 2i in the low nibble | [D/2, D/2 + D/16) e4m3
//    scale codes. e2m1 × e4m3 has ≤ 6 significant bits: exact in fp32 / bf16.
// The index keys and queries (fp4_act_quant(x, 32), power-of-two scales) keep DSV4's quantiser and grouped layout
// (ops.h fp4_quant_sim, idx_store_grouped): their scale 2^ceil(log2(amax · fl(1/6))) equals the reference's
// 2^ceil(log2(amax / 6)) for every amax — both roundings cross each power of two at amax = nextafter(6·2^k).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace xeno {

constexpr int kKv41WinBytes = 512 + 512 / 32;      // 528 (D = 512; 1.03 B / element), in DSV4's 640-B window slots
constexpr int kKv41CompBytes = 512 / 2 + 512 / 16;  // 288 (0.56 B / element; DSV4's compressed entries: 640)

namespace kv41 {

inline uint32_t fbits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
inline float bitsf(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
// 2^ceil(log2 v) by exponent bits (tests/reference/kernel.py _pow2_ceil; v normal and positive)
inline float pow2_ceil(float v) {
  const uint32_t b = fbits(v);
  const int e = (int)((b >> 23) & 0xff) - 127 + ((b & 0x7fffff) ? 1 : 0);
  return bitsf((uint32_t)(e + 127) << 23);
}
inline int pow2_log(float s) { return (int)((fbits(s) >> 23) & 0xff) - 127; }  // s an exact power of two
inline float pow2(int e) { return bitsf((uint32_t)(e + 127) << 23); }          // e in [-126, 127]
// e4m3fn round to nearest even with saturation to ±448 (torch's float → float8_e4m3fn for |x| ≤ 448; the callers clamp)
inline float e4m3_round(float x) {
  const float a = std::fabs(x);
  if (std::isnan(x)) return x;
  if (a >= 448.f) return std::copysign(448.f, x);
  float r;
  if (a < 0x1p-6f) {
    r = std::nearbyint(a * 512.f) / 512.f;  // subnormal grid 2^-9
  } else {
    uint32_t u = fbits(a);
    u = (u + 0x7FFFF + ((u >> 20) & 1)) & ~0xFFFFFu;  // RNE at mantissa bit 20
    r = std::min(bitsf(u), 448.f);
  }
  return std::copysign(r, x);
}
inline uint8_t e4m3_code(float r) {  // code of an e4m3-representable value (the result of e4m3_round)
  const uint8_t s = std::signbit(r) ? 0x80 : 0;
  const float a = std::fabs(r);
  if (a == 0) return s;
  if (a < 0x1p-6f) return s | (uint8_t)std::lrint(a * 512.f);
  const uint32_t u = fbits(a);
  return s | (uint8_t)((((u >> 23) & 0xff) - 120) << 3) | (uint8_t)((u >> 20) & 7);
}
inline float e4m3_value(uint8_t c) {
  const int e = (c >> 3) & 15, m = c & 7;
  const float a = e ? std::ldexp(1.f + m / 8.f, e - 7) : std::ldexp((float)m, -9);
  return (c & 0x80) ? -a : a;
}
inline float e2m1_value(uint8_t code) {
  static const float v[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
  return v[code & 15];
}
// e2m1 round to nearest, ties to the even code (tests/reference/kernel.py _fp4_round), |x| ≤ 6; sign in bit 3
// (-0 → 8)
inline uint8_t e2m1_code(float x) {
  static const float g[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  const float a = std::fabs(x);
  const uint8_t s = std::signbit(x) ? 8 : 0;
  int lo = 0;
  while (lo < 7 && g[lo + 1] <= a) ++lo;
  if (lo == 7) return s | 7;
  const float d0 = a - g[lo], d1 = g[lo + 1] - a;
  return s | (uint8_t)(d0 < d1 ? lo : d1 < d0 ? lo + 1 : (lo & 1) ? lo + 1 : lo);
}

}  // namespace kv41

// window entry: quantise x[0, D) in place (x' above) and write its entry
inline void kv41w_pack_ref(float* x, int D, uint8_t* entry) {
  int8_t* ex = (int8_t*)(entry + D);
  for (int b = 0; b < D; b += 32) {
    float amax = 0;
    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[b + i]));
    const float s = kv41::pow2_ceil(std::max(amax, 1e-4f) / 448.f);
    for (int i = 0; i < 32; ++i) {
      const float y = kv41::e4m3_round(std::clamp(x[b + i] / s, -448.f, 448.f));  // / s: exact (power of two)
      entry[b + i] = kv41::e4m3_code(y);
      x[b + i] = y * s;
    }
    ex[b / 32] = (int8_t)kv41::pow2_log(s);
  }
}
inline void kv41w_unpack_ref(const uint8_t* entry, int D, float* x) {
  const int8_t* ex = (const int8_t*)(entry + D);
  for (int i = 0; i < D; ++i) x[i] = kv41::e4m3_value(entry[i]) * kv41::pow2(ex[i / 32]);
}

// compressed entry: quantise x[0, D) in place and write its entry (once per compressed position on a kv source)
inline void kv41c_pack_ref(float* x, int D, uint8_t* entry) {
  uint8_t* sc = entry + D / 2;
  memset(entry, 0, (size_t)D / 2);
  for (int b = 0; b < D; b += 16) {
    float amax = 0;
    for (int i = 0; i < 16; ++i) amax = std::max(amax, std::fabs(x[b + i]));
    const float s = kv41::e4m3_round(std::max(amax, 6.f * 0x1p-9f) / 6.f);  // ≥ 2^-9: never 0
    for (int i = 0; i < 16; ++i) {
      const uint8_t q = kv41::e2m1_code(std::clamp(x[b + i] / s, -6.f, 6.f));
      entry[(b + i) / 2] |= (uint8_t)((b + i) & 1 ? q << 4 : q);
      x[b + i] = kv41::e2m1_value(q) * s;
    }
    sc[b / 16] = kv41::e4m3_code(s);
  }
}
inline void kv41c_unpack_ref(const uint8_t* entry, int D, float* x) {
  const uint8_t* sc = entry + D / 2;
  for (int i = 0; i < D; ++i)
    x[i] = kv41::e2m1_value((uint8_t)(entry[i / 2] >> (i & 1 ? 4 : 0))) * kv41::e4m3_value(sc[i / 16]);
}

}  // namespace xeno
