// Engram row decoding: e4m3 values with an e8m0 scale per 32 → bf16, exactly the reference's
// bf16(float(e4m3) · 2^(e8m0 - 127)) including subnormals, NaN and inf (integer arithmetic only, so FTZ / DAZ cannot
// change it); GGUF IQ4_NL tables through ggml's dequantisation.
#include "model/engram.h"
#include "core/check.h"
#include "core/trace.h"
#include "io/gguf.h"
#include "kernels/cpu/gguf_quants.h"
#include <type_traits>

namespace xeno {

namespace {

// e4m3fn code → fp32 bits (exact; NaN codes → 0x7fc00000 with the sign) and whether adding k << 23 to the bits
// multiplies the value by 2^k (non-zero, non-NaN: every e4m3 value is a normal fp32)
struct E4m3Lut {
  uint32_t bits[256], addable[256];
  E4m3Lut() {
    for (int v = 0; v < 256; ++v) {
      const uint32_t sign = (uint32_t)(v >> 7) << 31;
      const int e = (v >> 3) & 15, mm = v & 7;
      addable[v] = 0;
      if (e == 15 && mm == 7) {
        bits[v] = sign | 0x7fc00000u;
        continue;
      }
      const int M = e ? 8 + mm : mm, X = e ? e - 10 : -9;  // value = M · 2^X
      if (!M) {
        bits[v] = sign;
        continue;
      }
      const int p = 31 - __builtin_clz((unsigned)M);
      bits[v] = sign | (uint32_t)(X + p + 127) << 23 | (((uint32_t)M << (23 - p)) & 0x7fffffu);
      addable[v] = ~0u;
    }
  }
};
const E4m3Lut g_e4m3;

// fp32 bits of e4m3(v) · 2^(s - 127) for any scale code s, exact (subnormal results built by integer arithmetic)
uint32_t scaled_bits(uint8_t v, uint8_t s) {
  const uint32_t sign = (uint32_t)(v >> 7) << 31;
  const int e = (v >> 3) & 15, mm = v & 7;
  if ((e == 15 && mm == 7) || s == 255) return sign | 0x7fc00000u;  // NaN · x, x · NaN (e8m0 0xff)
  const int M = e ? 8 + mm : mm;
  if (!M) return sign;
  const int X = (e ? e - 10 : -9) + (int)s - 127, p = 31 - __builtin_clz((unsigned)M), ef = X + p;
  if (ef > 127) return sign | 0x7f800000u;
  if (ef >= -126) return sign | (uint32_t)(ef + 127) << 23 | (((uint32_t)M << (23 - p)) & 0x7fffffu);
  return sign | ((uint32_t)M << (X + 149));  // X + 149 >= -136 + 149 > 0; the result is < 2^-126 so it fits 23 bits
}

uint16_t bits_to_bf16(uint32_t u) {  // RNE on the bit pattern (subnormals included), NaN kept quiet
  if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40);
  u += 0x7fffu + ((u >> 16) & 1);
  return (uint16_t)(u >> 16);
}

// one row → bf16 bits (Out = uint16_t) or the same values as fp32 (Out = float: bf16 bits << 16)
template <class Out> void dequant_row_t(const uint8_t* row, int dim, Out* out) {
  const uint8_t* sc = row + dim;
  for (int g = 0; g < dim / 32; ++g) {
    const int s = sc[g];
    const uint8_t* v = row + g * 32;
    Out* o = out + g * 32;
    auto put = [](Out* d, uint32_t bf) {
      if constexpr (std::is_same_v<Out, float>) {
        const uint32_t u = bf << 16;
        memcpy(d, &u, 4);
      } else {
        *d = (uint16_t)bf;
      }
    };
    if (s >= 10 && s <= 246) {
      // every e4m3 magnitude is a normal fp32 with exponent in [-9, 8]: scaling by 2^(s-127) stays normal and finite,
      // so it is an exponent add, and the 3-bit mantissa makes the bf16 truncation exact
      const uint32_t delta = (uint32_t)(s - 127) << 23;
      for (int k = 0; k < 32; ++k) put(o + k, (g_e4m3.bits[v[k]] + (delta & g_e4m3.addable[v[k]])) >> 16);
    } else {
      for (int k = 0; k < 32; ++k) put(o + k, bits_to_bf16(scaled_bits(v[k], (uint8_t)s)));
    }
  }
}
}  // namespace

void EngramRows::dequant_row_bf16(const uint8_t* row, int dim, uint16_t* out) { dequant_row_t(row, dim, out); }
void EngramRows::dequant_row(const uint8_t* row, int dim, float* out) { dequant_row_t(row, dim, out); }
void EngramRows::row_f32(int li, const uint8_t* row, float* out) const {
  if (t_[li].format == EngramTableDesc::IQ4NL) gguf_dequant_row(GG_IQ4_NL, row, t_[li].dim, out);
  else dequant_row(row, t_[li].dim, out);
}

void EngramRows::dequant(int li, int t0, int t1, float* out) const {
  ZoneScopedN("engram dequant");
  ZoneValue(t1 - t0);
  XENO_CHECK(on(li) && cur_ && cur_->pending[li].load(std::memory_order_acquire) == 0 && t0 >= 0 && t1 <= cur_->n,
             "Engram dequant layer {} tokens {}..{} (batch not begun or rows pending)", li, t0, t1);
  const int C = m_.n_cols(), dim = t_[li].dim;
  const size_t rb = t_[li].row_bytes;
  for (int t = t0; t < t1; ++t)
    for (int c = 0; c < C; ++c)
      row_f32(li, cur_->raw[li] + ((size_t)t * C + c) * rb, out + ((size_t)(t - t0) * C + c) * dim);
}

}  // namespace xeno
