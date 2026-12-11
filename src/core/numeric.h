// Scalar conversions between fp32 and the narrow number formats of the weights and activations: bf16, fp16, OCP FP8
// e4m3fn, e8m0 scales and e2m1 (fp4) codes. The vector kernels have their own; these serve setup, conversion and tests.
#pragma once
#include <cstdint>
#include <cstring>

namespace xeno {

inline float bf16_to_f32(uint16_t h) {
  uint32_t u = (uint32_t)h << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}
// Round to nearest even; NaN stays a (quiet) NaN.
inline uint16_t f32_to_bf16(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  if ((u & 0x7fffffff) > 0x7f800000) return (uint16_t)((u >> 16) | 0x40);
  u += 0x7fff + ((u >> 16) & 1);
  return (uint16_t)(u >> 16);
}

float fp16_to_f32(uint16_t h);
uint16_t f32_to_fp16(float f);  // round to nearest even (F16C)

// OCP FP8 e4m3fn: no infinities, NaN = 0x7f / 0xff.
float fp8e4m3_to_f32(uint8_t v);
uint8_t f32_to_fp8e4m3(float f);  // round to nearest even, saturating to +-448; a search over the codes (offline use)

// E2M1 (fp4) values by 4-bit code, sign in bit 3.
extern const float kFp4Values[16];

// E8M0 scale 2^(e - 127); code 0 is 2^-127 (not zero).
inline float e8m0_to_f32(uint8_t e) {
  uint32_t u = (uint32_t)e << 23;
  float f;
  memcpy(&f, &u, 4);
  return e ? f : 0x1p-127f;
}

}  // namespace xeno
