// GGUF block types: ggml's reference dequantisation and the exact repack into panels (gguf_quants.h).
#include "kernels/cpu/gguf_quants.h"

#include <vector>

#include "core/check.h"
#include "core/trace.h"
#include "io/gguf.h"

namespace xeno {

// ggml kvalues_iq4nl
alignas(16) const int8_t k_iq4nl_values[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

namespace {

// ggml ksigns_iq2xs[i]: the 7 stored sign bits and, as bit 7, their parity (an even number of flips per 8 weights)
inline uint8_t ksign(int i) { return (uint8_t)(i | ((__builtin_popcount(i) & 1) << 7)); }

inline uint16_t rd16(const uint8_t* p) { uint16_t v; memcpy(&v, p, 2); return v; }
inline uint32_t rd32(const uint8_t* p) { uint32_t v; memcpy(&v, p, 4); return v; }

// ggml_e8m0_to_fp32_half
inline float e8m0_half(uint8_t x) {
  const uint32_t bits = x < 2 ? 0x00200000u << x : (uint32_t)(x - 1) << 23;
  float f;
  memcpy(&f, &bits, 4);
  return f;
}

}  // namespace

bool gguf_wfmt(uint32_t t, WFmt& fmt) {
  switch (t) {
    case GG_IQ2_XXS: fmt = WFmt::IQ2XXS; return true;
    case GG_IQ2_XS: fmt = WFmt::IQ2XS; return true;
    case GG_IQ2_S: fmt = WFmt::IQ2S; return true;
    case GG_IQ3_XXS: fmt = WFmt::IQ3XXS; return true;
    case GG_Q5_K: fmt = WFmt::Q5K; return true;
    case GG_Q8_0: fmt = WFmt::Q8B; return true;
    case GG_IQ1_S: fmt = WFmt::IQ1S; return true;
    case GG_Q2_K: fmt = WFmt::Q2K; return true;
    case GG_Q6_K: fmt = WFmt::Q6K; return true;
  }
  return false;
}
uint32_t wfmt_gguf_type(WFmt f) {
  switch (f) {
    case WFmt::IQ2XXS: return GG_IQ2_XXS;
    case WFmt::IQ2XS: return GG_IQ2_XS;
    case WFmt::IQ2S: return GG_IQ2_S;
    case WFmt::IQ3XXS: return GG_IQ3_XXS;
    case WFmt::Q5K: return GG_Q5_K;
    case WFmt::Q8B: return GG_Q8_0;
    case WFmt::IQ1S: return GG_IQ1_S;
    case WFmt::Q2K: return GG_Q2_K;
    case WFmt::Q6K: return GG_Q6_K;
    default: return ~0u;
  }
}

// ggml-quants.c dequantize_row_*: the same float operations in the same order
void gguf_dequant_row(uint32_t t, const uint8_t* x, int64_t K, float* y) {
  const int bw = gg_block_weights(t);
  XENO_CHECK(bw > 0 && K % bw == 0, "gguf_dequant_row: {} weights of {}", K, gg_type_name(t));
  const size_t bb = gg_block_bytes(t);
  const int64_t nb = K / bw;
  switch (t) {
    case GG_F32: memcpy(y, x, (size_t)K * 4); return;
    case GG_F16:
      for (int64_t k = 0; k < K; ++k) y[k] = fp16_to_f32(rd16(x + 2 * k));
      return;
    case GG_BF16:
      for (int64_t k = 0; k < K; ++k) y[k] = bf16_to_f32(rd16(x + 2 * k));
      return;
    case GG_Q8_0:
      for (int64_t i = 0; i < nb; ++i, x += bb, y += 32) {
        const float d = fp16_to_f32(rd16(x));
        for (int j = 0; j < 32; ++j) y[j] = (int8_t)x[2 + j] * d;
      }
      return;
    case GG_MXFP4: {
      static const int8_t kv[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
      for (int64_t i = 0; i < nb; ++i, x += bb, y += 32) {
        const float d = e8m0_half(x[0]);
        for (int j = 0; j < 16; ++j) y[j] = kv[x[1 + j] & 0x0F] * d, y[j + 16] = kv[x[1 + j] >> 4] * d;
      }
      return;
    }
    case GG_IQ4_NL:
      for (int64_t i = 0; i < nb; ++i, x += bb, y += 32) {
        const float d = fp16_to_f32(rd16(x));
        for (int j = 0; j < 16; ++j) y[j] = d * k_iq4nl_values[x[2 + j] & 0xf], y[j + 16] = d * k_iq4nl_values[x[2 + j] >> 4];
      }
      return;
    case GG_Q5_K:
      for (int64_t i = 0; i < nb; ++i, x += bb) {
        const float d = fp16_to_f32(rd16(x)), min = fp16_to_f32(rd16(x + 2));
        const uint8_t *sc = x + 4, *qh = x + 16, *ql = x + 48;
        for (int ib = 0; ib < 8; ++ib) {
          int m;
          const int s = q5k_scale_min(sc, ib, m);
          const float d1 = d * s, m1 = min * m;
          const uint8_t* q = ql + 32 * (ib >> 1);
          for (int l = 0; l < 32; ++l) {
            const int lo = ib & 1 ? q[l] >> 4 : q[l] & 0xF;
            *y++ = d1 * (lo + ((qh[l] >> ib) & 1 ? 16 : 0)) - m1;
          }
        }
      }
      return;
    case GG_IQ2_XXS:
      for (int64_t i = 0; i < nb; ++i, x += bb) {
        const float d = fp16_to_f32(rd16(x));
        for (int ib = 0; ib < 8; ++ib) {
          const uint8_t* a8 = x + 2 + 8 * ib;
          const uint32_t a1 = rd32(a8 + 4);
          const float db = d * (0.5f + (a1 >> 28)) * 0.25f;
          for (int l = 0; l < 4; ++l) {
            const uint8_t* grid = (const uint8_t*)(k_iq2xxs_grid + a8[l]);
            const uint8_t signs = ksign((a1 >> 7 * l) & 127);
            for (int j = 0; j < 8; ++j) y[j] = db * grid[j] * (signs & (1 << j) ? -1.f : 1.f);
            y += 8;
          }
        }
      }
      return;
    case GG_IQ2_XS:
      for (int64_t i = 0; i < nb; ++i, x += bb) {
        const float d = fp16_to_f32(rd16(x));
        const uint8_t* scales = x + 2 + 64;
        for (int ib = 0; ib < 8; ++ib) {
          const float db[2] = {d * (0.5f + (scales[ib] & 0xf)) * 0.25f, d * (0.5f + (scales[ib] >> 4)) * 0.25f};
          for (int l = 0; l < 4; ++l) {
            const uint16_t q = rd16(x + 2 + 2 * (4 * ib + l));
            const uint8_t* grid = (const uint8_t*)(k_iq2xs_grid + (q & 511));
            const uint8_t signs = ksign(q >> 9);
            for (int j = 0; j < 8; ++j) y[j] = db[l / 2] * grid[j] * (signs & (1 << j) ? -1.f : 1.f);
            y += 8;
          }
        }
      }
      return;
    case GG_IQ2_S:
      for (int64_t i = 0; i < nb; ++i, x += bb) {
        const float d = fp16_to_f32(rd16(x));
        const uint8_t *qs = x + 2, *signs = qs + 32, *qh = x + 2 + 64, *scales = qh + 8;
        for (int ib = 0; ib < 8; ++ib) {
          const float db[2] = {d * (0.5f + (scales[ib] & 0xf)) * 0.25f, d * (0.5f + (scales[ib] >> 4)) * 0.25f};
          for (int l = 0; l < 4; ++l) {
            const float dl = db[l / 2];
            const uint8_t* grid = (const uint8_t*)(k_iq2s_grid + (qs[4 * ib + l] | (qh[ib] << (8 - 2 * l) & 0x300)));
            const uint8_t sg = signs[4 * ib + l];
            for (int j = 0; j < 8; ++j) y[j] = dl * grid[j] * (sg & (1 << j) ? -1.f : 1.f);
            y += 8;
          }
        }
      }
      return;
    case GG_IQ3_XXS:
      for (int64_t i = 0; i < nb; ++i, x += bb) {
        const float d = fp16_to_f32(rd16(x));
        const uint8_t *qs = x + 2, *sas = qs + 64;
        for (int ib = 0; ib < 8; ++ib) {
          const uint32_t a = rd32(sas + 4 * ib);
          const float db = d * (0.5f + (a >> 28)) * 0.5f;
          for (int l = 0; l < 4; ++l) {
            const uint8_t signs = ksign((a >> 7 * l) & 127);
            const uint8_t* g1 = (const uint8_t*)(k_iq3xxs_grid + qs[8 * ib + 2 * l]);
            const uint8_t* g2 = (const uint8_t*)(k_iq3xxs_grid + qs[8 * ib + 2 * l + 1]);
            for (int j = 0; j < 4; ++j) {
              y[j] = db * g1[j] * (signs & (1 << j) ? -1.f : 1.f);
              y[j + 4] = db * g2[j] * (signs & (1 << (j + 4)) ? -1.f : 1.f);
            }
            y += 8;
          }
        }
      }
      return;
    case GG_IQ1_S:
      for (int64_t i = 0; i < nb; ++i, x += bb) {
        const float d = fp16_to_f32(rd16(x));
        const uint8_t* qs = x + 2;
        for (int ib = 0; ib < 8; ++ib, qs += 4) {
          const uint16_t qh = rd16(x + 34 + 2 * ib);
          const float dl = d * (2 * ((qh >> 12) & 7) + 1);
          const float delta = qh & 0x8000 ? -0.125f : 0.125f;
          for (int l = 0; l < 4; ++l) {
            const int8_t* grid = (const int8_t*)(k_iq1s_grid + (qs[l] | (((qh >> 3 * l) & 7) << 8)));
            for (int j = 0; j < 8; ++j) y[j] = dl * (grid[j] + delta);
            y += 8;
          }
        }
      }
      return;
    case GG_Q2_K:
      for (int64_t i = 0; i < nb; ++i, x += bb) {
        const float d = fp16_to_f32(rd16(x + 80)), min = fp16_to_f32(rd16(x + 82));
        const uint8_t *sc = x, *q = x + 16;
        int is = 0;
        for (int n = 0; n < 256; n += 128, q += 32)
          for (int j = 0, shift = 0; j < 4; ++j, shift += 2)
            for (int h = 0; h < 2; ++h) {
              const uint8_t s = sc[is++];
              const float dl = d * (s & 0xF), ml = min * (s >> 4);
              for (int l = 0; l < 16; ++l) *y++ = dl * ((int8_t)((q[l + 16 * h] >> shift) & 3)) - ml;
            }
      }
      return;
    case GG_Q6_K:
      for (int64_t i = 0; i < nb; ++i, x += bb) {
        const float d = fp16_to_f32(rd16(x + 208));
        const uint8_t *ql = x, *qh = x + 128;
        const int8_t* sc = (const int8_t*)(x + 192);
        for (int n = 0; n < 256; n += 128, y += 128, ql += 64, qh += 32, sc += 8)
          for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int8_t q1 = (int8_t)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int8_t q3 = (int8_t)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[l] = d * sc[is] * q1;
            y[l + 32] = d * sc[is + 2] * q2;
            y[l + 64] = d * sc[is + 4] * q3;
            y[l + 96] = d * sc[is + 6] * q4;
          }
      }
      return;
    default: fatal("gguf_dequant_row: ggml type {} ({}) is not read", gg_type_name(t), t);
  }
}

namespace {

// n bytes between a (the panel) and b (the ggml block): FWD b → a, else a → b
template <bool FWD> inline void mv(uint8_t* a, uint8_t* b, size_t n) {
  if (FWD) memcpy(a, b, n);
  else memcpy(b, a, n);
}

// One row's ggml block of 256 K ↔ its fields in the panel (pan), row r, superblock S (FWD: block → panel)
template <bool FWD> void xfer_iq(WFmt fmt, uint8_t* pan, uint8_t* tail, int r, int64_t S, uint8_t* blk) {
  const size_t cb = wfmt_chunk_bytes(fmt);
  const int h = r >> 3, rr = r & 7;
  mv<FWD>(tail + S * 32 + 2 * r, blk, 2);  // d
  for (int ib = 0; ib < 8; ++ib) {
    uint8_t* ch = pan + (size_t)(2 * S + (ib >> 2)) * cb;
    const int b = ib & 3;
    if (fmt == WFmt::IQ2XXS) {
      uint8_t* u = ch + 128 * b + 64 * h;
      uint8_t* src = blk + 2 + 8 * ib;
      for (int j = 0; j < 4; ++j) mv<FWD>(u + 8 * j + rr, src + j, 1);
      mv<FWD>(u + 32 + 4 * rr, src + 4, 4);
    } else if (fmt == WFmt::IQ2XS) {
      uint8_t* u = ch + 128 * b + 64 * h;
      for (int j = 0; j < 4; ++j) mv<FWD>(u + 2 * (8 * j + rr), blk + 2 + 2 * (4 * ib + j), 2);
      mv<FWD>(ch + 512 + 16 * b + r, blk + 2 + 64 + ib, 1);
    } else if (fmt == WFmt::IQ2S) {
      for (int j = 0; j < 4; ++j) {
        mv<FWD>(ch + 64 * b + 32 * h + 8 * j + rr, blk + 2 + 4 * ib + j, 1);
        mv<FWD>(ch + 256 + 64 * b + 32 * h + 8 * j + rr, blk + 2 + 32 + 4 * ib + j, 1);
      }
      mv<FWD>(ch + 512 + 16 * b + r, blk + 2 + 64 + ib, 1);
      mv<FWD>(ch + 576 + 16 * b + r, blk + 2 + 72 + ib, 1);
    } else if (fmt == WFmt::IQ1S) {
      for (int j = 0; j < 4; ++j) mv<FWD>(ch + 64 * b + 32 * h + 8 * j + rr, blk + 2 + 4 * ib + j, 1);
      mv<FWD>(ch + 256 + 32 * b + 16 * h + 2 * rr, blk + 34 + 2 * ib, 2);
    } else {  // IQ3XXS
      uint8_t* u = ch + 128 * b + 64 * h;
      for (int j = 0; j < 4; ++j) mv<FWD>(u + 16 * j + 2 * rr, blk + 2 + 8 * ib + 2 * j, 2);
      mv<FWD>(ch + 512 + 64 * b + 32 * h + 4 * rr, blk + 2 + 64 + 4 * ib, 4);
    }
  }
}

void pack_q5k_block(uint8_t* pan, uint8_t* tail, int r, int64_t S, const uint8_t* blk) {
  const size_t cb = wfmt_chunk_bytes(WFmt::Q5K);
  uint8_t* t = tail + S * 256;
  memcpy(t + 2 * r, blk, 2);
  memcpy(t + 32 + 2 * r, blk + 2, 2);
  for (int i = 0; i < 12; ++i) t[64 + 16 * i + r] = blk[4 + i];
  const uint8_t *qh = blk + 16, *ql = blk + 48;
  for (int P = 0; P < 4; ++P) {
    uint8_t* ch = pan + (size_t)(2 * S + (P >> 1)) * cb;
    const int p = P & 1;
    for (int j = 0; j < 8; ++j) memcpy(ch + 64 * (8 * p + j) + 4 * r, ql + 32 * P + 4 * j, 4);
  }
  for (int ib = 0; ib < 8; ++ib) {
    uint8_t* ch = pan + (size_t)(2 * S + (ib >> 2)) * cb;
    const int b = ib & 3;
    for (int j = 0; j < 8; ++j) {
      uint64_t m;
      memcpy(&m, ch + 1024 + 8 * (8 * b + j), 8);
      for (int i = 0; i < 4; ++i) m |= (uint64_t)((qh[4 * j + i] >> ib) & 1) << (4 * r + i);
      memcpy(ch + 1024 + 8 * (8 * b + j), &m, 8);
    }
  }
}
void unpack_q5k_block(const uint8_t* pan, const uint8_t* tail, int r, int64_t S, uint8_t* blk) {
  const size_t cb = wfmt_chunk_bytes(WFmt::Q5K);
  const uint8_t* t = tail + S * 256;
  memcpy(blk, t + 2 * r, 2);
  memcpy(blk + 2, t + 32 + 2 * r, 2);
  for (int i = 0; i < 12; ++i) blk[4 + i] = t[64 + 16 * i + r];
  uint8_t *qh = blk + 16, *ql = blk + 48;
  memset(qh, 0, 32);
  for (int P = 0; P < 4; ++P) {
    const uint8_t* ch = pan + (size_t)(2 * S + (P >> 1)) * cb;
    const int p = P & 1;
    for (int j = 0; j < 8; ++j) memcpy(ql + 32 * P + 4 * j, ch + 64 * (8 * p + j) + 4 * r, 4);
  }
  for (int ib = 0; ib < 8; ++ib) {
    const uint8_t* ch = pan + (size_t)(2 * S + (ib >> 2)) * cb;
    const int b = ib & 3;
    for (int j = 0; j < 8; ++j) {
      uint64_t m;
      memcpy(&m, ch + 1024 + 8 * (8 * b + j), 8);
      for (int i = 0; i < 4; ++i) qh[4 * j + i] |= (uint8_t)(((m >> (4 * r + i)) & 1) << ib);
    }
  }
}

// Q2K / Q6K: one row's ggml block of 256 K ↔ its fields in the two chunks of superblock S (fwd: block → panel)
template <bool FWD> void xfer_k16(WFmt fmt, uint8_t* pan, uint8_t* tail, int r, int64_t S, uint8_t* blk) {
  const size_t cb = wfmt_chunk_bytes(fmt);
  if (fmt == WFmt::Q2K) {
    mv<FWD>(tail + S * 64 + 2 * r, blk + 80, 2);       // d
    mv<FWD>(tail + S * 64 + 32 + 2 * r, blk + 82, 2);  // dmin
    for (int n = 0; n < 2; ++n) {
      uint8_t* ch = pan + (size_t)(2 * S + n) * cb;
      for (int v = 0; v < 8; ++v) mv<FWD>(ch + 64 * v + 4 * r, blk + 16 + 32 * n + 4 * v, 4);
      for (int g = 0; g < 8; ++g) mv<FWD>(ch + 512 + 16 * g + r, blk + 8 * n + g, 1);
    }
    return;
  }
  mv<FWD>(tail + S * 32 + 2 * r, blk + 208, 2);  // Q6K: d
  for (int n = 0; n < 2; ++n) {
    uint8_t* ch = pan + (size_t)(2 * S + n) * cb;
    for (int p = 0; p < 2; ++p)
      for (int j = 0; j < 8; ++j) mv<FWD>(ch + 64 * (8 * p + j) + 4 * r, blk + 64 * n + 32 * p + 4 * j, 4);
    for (int j = 0; j < 8; ++j) mv<FWD>(ch + 1024 + 64 * j + 4 * r, blk + 128 + 32 * n + 4 * j, 4);
    for (int g = 0; g < 8; ++g) mv<FWD>(ch + 1536 + 16 * g + r, blk + 192 + 8 * n + g, 1);
  }
}

void check_shape(WFmt fmt, int64_t N, int64_t K) {
  XENO_CHECK(wfmt_is_gguf(fmt) && N > 0 && K > 0 && K % (fmt == WFmt::Q8B ? 32 : 256) == 0, "{} panels of {} x {}",
             wfmt_name(fmt), N, K);
}

}  // namespace

void pack_gguf(WFmt fmt, uint8_t* dst, const uint8_t* rows, size_t stride, int64_t N, int64_t K, int p0, int p1) {
  ZoneScoped;
  check_shape(fmt, N, K);
  const int64_t Kp = round_up<int64_t>(K, kChunk);
  const int nch = (int)(Kp / kChunk), np = (int)((N + 15) / 16);
  const size_t cb = wfmt_chunk_bytes(fmt), pb = cb * nch + wfmt_panel_tail_bytes(fmt, nch);
  const size_t bb = gg_block_bytes(wfmt_gguf_type(fmt));
  if (p1 < 0) p1 = np;
  for (int p = p0; p < p1; ++p) {
    uint8_t* pan = dst + pb * (size_t)p;
    uint8_t* tail = pan + cb * nch;
    memset(pan, 0, pb);
    for (int r = 0; r < 16; ++r) {
      const int64_t row = (int64_t)p * 16 + r;
      if (row >= N) {
        // an empty row: zero scales; Q8B's zero weight is the byte 128
        if (fmt == WFmt::Q8B)
          for (int c = 0; c < nch; ++c)
            for (int v = 0; v < 32; ++v) memset(pan + cb * c + 64 * v + 4 * r, 128, 4);
        continue;
      }
      const uint8_t* src = rows + (size_t)row * stride;
      if (fmt == WFmt::Q8B) {
        for (int64_t g = 0; g < Kp / 32; ++g) {
          uint8_t* ch = pan + cb * (size_t)(g >> 2);
          const int b = (int)(g & 3);
          if (g >= K / 32) {
            for (int j = 0; j < 8; ++j) memset(ch + 64 * (8 * b + j) + 4 * r, 128, 4);
            continue;
          }
          const uint8_t* blk = src + (size_t)g * bb;
          memcpy(ch + 2048 + 2 * (16 * b + r), blk, 2);
          for (int j = 0; j < 8; ++j)
            for (int i = 0; i < 4; ++i) ch[64 * (8 * b + j) + 4 * r + i] = (uint8_t)(blk[2 + 4 * j + i] ^ 0x80);
        }
      } else if (fmt == WFmt::Q5K) {
        for (int64_t S = 0; S < K / 256; ++S) pack_q5k_block(pan, tail, r, S, src + (size_t)S * bb);
      } else if (wfmt_is_k16(fmt)) {
        for (int64_t S = 0; S < K / 256; ++S) xfer_k16<true>(fmt, pan, tail, r, S, const_cast<uint8_t*>(src + (size_t)S * bb));
      } else {
        for (int64_t S = 0; S < K / 256; ++S) xfer_iq<true>(fmt, pan, tail, r, S, const_cast<uint8_t*>(src + (size_t)S * bb));
      }
    }
  }
}

void unpack_gguf_rows(const PackedMat& m, uint8_t* rows, size_t stride) {
  check_shape(m.fmt, m.N, m.K);
  const int nch = m.nchunks();
  const size_t cb = wfmt_chunk_bytes(m.fmt), bb = gg_block_bytes(wfmt_gguf_type(m.fmt));
  for (int64_t row = 0; row < m.N; ++row) {
    const uint8_t* pan = m.panel((int)(row / 16));
    const uint8_t* tail = pan + cb * nch;
    const int r = (int)(row & 15);
    uint8_t* dst = rows + (size_t)row * stride;
    if (m.fmt == WFmt::Q8B) {
      for (int64_t g = 0; g < m.K / 32; ++g) {
        const uint8_t* ch = pan + cb * (size_t)(g >> 2);
        const int b = (int)(g & 3);
        uint8_t* blk = dst + (size_t)g * bb;
        memcpy(blk, ch + 2048 + 2 * (16 * b + r), 2);
        for (int j = 0; j < 8; ++j)
          for (int i = 0; i < 4; ++i) blk[2 + 4 * j + i] = (uint8_t)(ch[64 * (8 * b + j) + 4 * r + i] ^ 0x80);
      }
    } else if (m.fmt == WFmt::Q5K) {
      for (int64_t S = 0; S < m.K / 256; ++S) unpack_q5k_block(pan, tail, r, S, dst + (size_t)S * bb);
    } else if (wfmt_is_k16(m.fmt)) {
      for (int64_t S = 0; S < m.K / 256; ++S)
        xfer_k16<false>(m.fmt, const_cast<uint8_t*>(pan), const_cast<uint8_t*>(tail), r, S, dst + (size_t)S * bb);
    } else {
      for (int64_t S = 0; S < m.K / 256; ++S)
        xfer_iq<false>(m.fmt, const_cast<uint8_t*>(pan), const_cast<uint8_t*>(tail), r, S, dst + (size_t)S * bb);
    }
  }
}

void unpack_gguf_to_f32(const PackedMat& m, float* out) {
  const uint32_t t = wfmt_gguf_type(m.fmt);
  const size_t stride = gg_bytes(t, m.K);
  std::vector<uint8_t> rows((size_t)m.N * stride);
  unpack_gguf_rows(m, rows.data(), stride);
  for (int64_t r = 0; r < m.N; ++r) gguf_dequant_row(t, rows.data() + (size_t)r * stride, m.K, out + r * m.K);
}

void gguf_mxfp4_to_codes(const uint8_t* rows, size_t stride, int64_t N, int64_t K, uint8_t* codes, uint8_t* scales) {
  XENO_CHECK(K % 32 == 0, "MXFP4 rows of {} weights", K);
  for (int64_t r = 0; r < N; ++r) {
    const uint8_t* src = rows + (size_t)r * stride;
    for (int64_t g = 0; g < K / 32; ++g, src += 17) {
      XENO_CHECK(src[0] >= 2 && src[0] < 255,
                 "MXFP4 block scale byte {} (row {}, block {}): outside the range the F4 kernels build", src[0], r, g);
      // ggml: 2 · e2m1 · 2^(e − 128); the F4 formats: e2m1 · 2^(e − 127)
      scales[r * (K / 32) + g] = src[0];
      uint8_t* c = codes + r * (K / 2) + g * 16;
      memset(c, 0, 16);
      for (int j = 0; j < 16; ++j) {
        // weights j (low nibble) and j + 16 (high nibble) of the block → 2 per byte along K
        const int k0 = j, k1 = j + 16;
        const uint8_t v0 = src[1 + j] & 0x0F, v1 = src[1 + j] >> 4;
        c[k0 >> 1] = (uint8_t)(k0 & 1 ? (c[k0 >> 1] & 0x0F) | (v0 << 4) : (c[k0 >> 1] & 0xF0) | v0);
        c[k1 >> 1] = (uint8_t)(k1 & 1 ? (c[k1 >> 1] & 0x0F) | (v1 << 4) : (c[k1 >> 1] & 0xF0) | v1);
      }
    }
  }
}

}  // namespace xeno
