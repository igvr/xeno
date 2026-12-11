#include "core/numeric.h"

#include <immintrin.h>

#include <cmath>

namespace xeno {

float fp16_to_f32(uint16_t h) {
  const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
  float v;
  if (e == 0)
    v = std::ldexp((float)m, -24);
  else if (e == 31)
    v = m ? NAN : INFINITY;
  else
    v = std::ldexp((float)(m | 0x400), (int)e - 25);
  return s ? -v : v;
}

uint16_t f32_to_fp16(float f) { return _cvtss_sh(f, 0); }

float fp8e4m3_to_f32(uint8_t v) {
  const uint32_t s = v >> 7, e = (v >> 3) & 0xf, m = v & 7;
  float r;
  if (e == 15 && m == 7)
    r = NAN;
  else if (e == 0)
    r = std::ldexp((float)m, -9);
  else
    r = std::ldexp((float)(m | 8), (int)e - 10);
  return s ? -r : r;
}

uint8_t f32_to_fp8e4m3(float f) {
  if (std::isnan(f)) return 0x7f;
  const uint8_t sign = std::signbit(f) ? 0x80 : 0;
  const float a = std::fabs(f);
  if (a >= 448.f) return sign | 0x7e;
  int best = 0;
  float bd = INFINITY;
  for (int c = 0; c < 0x7f; ++c) {  // nearest code; a tie goes to the even code
    const float d = std::fabs(fp8e4m3_to_f32((uint8_t)c) - a);
    if (d < bd || (d == bd && !(c & 1))) {
      bd = d;
      best = c;
    }
  }
  return sign | (uint8_t)best;
}

const float kFp4Values[16] = {0.f,  0.5f,  1.f,  1.5f,  2.f,  3.f,  4.f,  6.f,
                              -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

}  // namespace xeno
