// Weight format names and sizes, the scalar packers of the P16 formats (F4, E8S, BF16, F32) and the reference
// dequantisation the tests compare the kernels against.
#include "kernels/cpu/formats.h"

#include <algorithm>
#include <vector>

#include "core/check.h"
#include "kernels/cpu/f4i.h"
#include "kernels/cpu/gguf_quants.h"

namespace xeno {

const char* wfmt_name(WFmt f) {
  switch (f) {
    case WFmt::F4: return "f4";
    case WFmt::BF16: return "bf16";
    case WFmt::F32: return "f32";
    case WFmt::F4I: return "f4i";
    case WFmt::E8S: return "e8s";
    case WFmt::CEEPUQ: return "ceepuq";
    case WFmt::IQ2XXS: return "iq2xxs";
    case WFmt::IQ2XS: return "iq2xs";
    case WFmt::IQ2S: return "iq2s";
    case WFmt::IQ3XXS: return "iq3xxs";
    case WFmt::Q5K: return "q5k";
    case WFmt::Q8B: return "q8b";
    case WFmt::IQ1S: return "iq1s";
    case WFmt::Q2K: return "q2k";
    case WFmt::Q6K: return "q6k";
  }
  return "?";
}
WFmt wfmt_from_name(const std::string& s) {
  for (WFmt f : kWFmts)
    if (s == wfmt_name(f)) return f;
  fatal("unknown weight format {}", s);
}

size_t packed_bytes(WFmt f, int64_t N, int64_t K) {
  int64_t Np = round_up<int64_t>(N, kPanel), Kp = round_up<int64_t>(K, kChunk);
  int nch = (int)(Kp / kChunk);
  const size_t b = (size_t)(Np / kPanel) * (wfmt_chunk_bytes(f) * nch + wfmt_panel_tail_bytes(f, nch));
  return f == WFmt::F4I ? b + kF4iPanelEntry * (size_t)(Np / kPanel) : b;
}
double wfmt_bits(WFmt f) {
  return (wfmt_chunk_bytes(f) + (wfmt_is_gguf(f) ? wfmt_panel_tail_bytes(f, 2) / 2.0 : 0.0)) * 8.0 / (kPanel * kChunk);
}

static inline uint8_t f4_code(const uint8_t* codes, int64_t K, int64_t r, int64_t k) {
  uint8_t b = codes[r * (K / 2) + k / 2];
  return (k & 1) ? (b >> 4) : (b & 15);
}

void pack_f4(uint8_t* dst, const uint8_t* codes, const uint8_t* scales, int64_t N, int64_t K) {
  XENO_CHECK(K % 32 == 0, "F4: K {} is not a multiple of 32", K);
  int64_t Np = round_up<int64_t>(N, kPanel), Kp = round_up<int64_t>(K, kChunk);
  int nch = (int)(Kp / kChunk);
  size_t cb = wfmt_chunk_bytes(WFmt::F4);
  for (int64_t p = 0; p < Np / kPanel; ++p) {
    for (int c = 0; c < nch; ++c) {
      uint8_t* out = dst + ((size_t)p * nch + c) * cb;
      memset(out, 0, cb);
      for (int b = 0; b < 4; ++b) {
        for (int j = 0; j < 4; ++j) {
          uint8_t* v = out + (b * 4 + j) * 64;
          for (int r = 0; r < 16; ++r) {
            int64_t row = p * 16 + r;
            for (int q = 0; q < 4; ++q) {
              int64_t k = (int64_t)c * 128 + b * 32 + j * 8 + q;
              uint8_t lo = 0, hi = 0;
              if (row < N && k < K) lo = f4_code(codes, K, row, k);
              if (row < N && k + 4 < K) hi = f4_code(codes, K, row, k + 4);
              v[4 * r + q] = (uint8_t)(lo | (hi << 4));
            }
          }
        }
        uint8_t* sc = out + 16 * 64 + b * 16;
        for (int r = 0; r < 16; ++r) {
          int64_t row = p * 16 + r, blk = (int64_t)c * 4 + b;
          sc[r] = (row < N && blk * 32 < K) ? scales[row * (K / 32) + blk] : 0;
        }
      }
    }
  }
}

// E8S byte position of (row r in panel, k offset 0..3 within a 4-K vector)
static inline int e8_pos(int r, int q) { return 16 * (r / 4) + ((q >> 1) * 8) + 2 * (r % 4) + (q & 1); }

// E8S: per chunk 32 vectors of e4m3 bytes in unpack order (e8_pos); the tail holds per chunk the e8m0 scales of its
// four 32-K sub-blocks.
void pack_e8s(uint8_t* dst, const uint8_t* w, const uint8_t* block_scales, int64_t N, int64_t K, int64_t sb_rows,
              int64_t sb_cols, int64_t row0) {
  int64_t Np = round_up<int64_t>(N, kPanel), Kp = round_up<int64_t>(K, kChunk);
  int nch = (int)(Kp / kChunk);
  XENO_CHECK(sb_rows % 16 == 0 && sb_cols % 32 == 0 && row0 % 16 == 0,
             "E8S needs scale blocks aligned to 16x32 (got {}x{}, row0 {})", sb_rows, sb_cols, row0);
  int64_t sbc = ceil_div<int64_t>(K, sb_cols);
  size_t cb = wfmt_chunk_bytes(WFmt::E8S);
  size_t pb = cb * nch + wfmt_panel_tail_bytes(WFmt::E8S, nch);
  for (int64_t p = 0; p < Np / kPanel; ++p) {
    uint8_t* pan = dst + pb * p;
    memset(pan, 0, pb);
    uint8_t* tail = pan + cb * nch;
    for (int c = 0; c < nch; ++c) {
      uint8_t* out = pan + (size_t)c * cb;
      for (int v = 0; v < 32; ++v) {
        uint8_t* vec = out + v * 64;
        for (int r = 0; r < 16; ++r) {
          int64_t row = p * 16 + r;
          for (int q = 0; q < 4; ++q) {
            int64_t k = (int64_t)c * 128 + v * 4 + q;
            vec[e8_pos(r, q)] = (row < N && k < K) ? w[row * K + k] : 0;
          }
        }
      }
      for (int b = 0; b < 4; ++b) {
        const int64_t k0 = (int64_t)c * 128 + b * 32;
        bool live = false;  // a non-zero weight in the panel's rows of this sub-block (e4m3 ±0 = 0x00 / 0x80)
        for (int64_t row = p * 16; row < std::min<int64_t>(N, p * 16 + 16); ++row)
          for (int64_t k = k0; k < std::min<int64_t>(K, k0 + 32); ++k) live |= (w[row * K + k] & 0x7f) != 0;
        uint8_t e = 127;
        if (live) {
          e = block_scales[((row0 + p * 16) / sb_rows) * sbc + k0 / sb_cols];
          XENO_CHECK(e >= kE8sMinScale && e <= kE8sMaxScale,
                     "E8S: block scale 2^{} of rows {}.. cols {}.. outside the exact range", (int)e - 127, row0 + p * 16, k0);
        }
        tail[c * 4 + b] = e;
      }
    }
  }
}

void pack_bf16(uint8_t* dst, const uint16_t* w, int64_t N, int64_t K) {
  int64_t Np = round_up<int64_t>(N, kPanel), Kp = round_up<int64_t>(K, kChunk);
  int nch = (int)(Kp / kChunk);
  size_t cb = wfmt_chunk_bytes(WFmt::BF16);
  for (int64_t p = 0; p < Np / kPanel; ++p)
    for (int c = 0; c < nch; ++c) {
      uint16_t* out = (uint16_t*)(dst + ((size_t)p * nch + c) * cb);
      for (int v = 0; v < 64; ++v)
        for (int r = 0; r < 16; ++r)
          for (int q = 0; q < 2; ++q) {
            int64_t row = p * 16 + r, k = (int64_t)c * 128 + v * 2 + q;
            out[v * 32 + r * 2 + q] = (row < N && k < K) ? w[row * K + k] : 0;
          }
    }
}

void pack_f32(uint8_t* dst, const float* w, int64_t N, int64_t K) {
  int64_t Np = round_up<int64_t>(N, kPanel), Kp = round_up<int64_t>(K, kChunk);
  int nch = (int)(Kp / kChunk);
  size_t cb = wfmt_chunk_bytes(WFmt::F32);
  for (int64_t p = 0; p < Np / kPanel; ++p)
    for (int c = 0; c < nch; ++c) {
      float* out = (float*)(dst + ((size_t)p * nch + c) * cb);
      for (int v = 0; v < 128; ++v)
        for (int r = 0; r < 16; ++r) {
          int64_t row = p * 16 + r, k = (int64_t)c * 128 + v;
          out[v * 16 + r] = (row < N && k < K) ? w[row * K + k] : 0.f;
        }
    }
}

void unpack_to_f32(const PackedMat& m, float* out) {
  int nch = m.nchunks();
  if (wfmt_is_gguf(m.fmt)) return unpack_gguf_to_f32(m, out);
  if (m.fmt == WFmt::F4I) {
    std::vector<uint8_t> codes((size_t)m.N * m.K / 2), sc((size_t)m.N * m.K / 32);
    f4i_to_mxfp4(m, codes.data(), sc.data());
    for (int64_t r = 0; r < m.N; ++r)
      for (int64_t k = 0; k < m.K; ++k)
        out[r * m.K + k] = kFp4Values[f4_code(codes.data(), m.K, r, k)] * e8m0_to_f32(sc[r * (m.K / 32) + k / 32]);
    return;
  }
  size_t cb = wfmt_chunk_bytes(m.fmt);
  for (int p = 0; p < m.npanels(); ++p) {
    const uint8_t* pan = m.panel(p);
    for (int c = 0; c < nch; ++c) {
      const uint8_t* ch = pan + (size_t)c * cb;
      for (int r = 0; r < 16; ++r) {
        int64_t row = (int64_t)p * 16 + r;
        if (row >= m.N) continue;
        for (int kk = 0; kk < 128; ++kk) {
          int64_t k = (int64_t)c * 128 + kk;
          if (k >= m.K) continue;
          float v = 0;
          switch (m.fmt) {
            case WFmt::F4: {
              int b = kk / 32, j = (kk % 32) / 8, q = kk % 8;
              uint8_t byte = ch[(b * 4 + j) * 64 + 4 * r + (q % 4)];
              uint8_t code = q < 4 ? (byte & 15) : (byte >> 4);
              v = kFp4Values[code] * e8m0_to_f32(ch[16 * 64 + b * 16 + r]);
              break;
            }
            case WFmt::E8S: {
              uint8_t b = ch[(kk / 4) * 64 + e8_pos(r, kk % 4)];
              v = fp8e4m3_to_f32(b) * e8m0_to_f32(pan[cb * nch + c * 4 + kk / 32]);
              break;
            }
            case WFmt::BF16: {
              const uint16_t* w = (const uint16_t*)ch;
              v = bf16_to_f32(w[(kk / 2) * 32 + r * 2 + kk % 2]);
              break;
            }
            case WFmt::F32: {
              const float* w = (const float*)ch;
              v = w[kk * 16 + r];
              break;
            }
            default: fatal("unpack: unsupported format {}", wfmt_name(m.fmt));
          }
          out[row * m.K + k] = v;
        }
      }
    }
  }
}

}  // namespace xeno
