// Random weight bytes with sane scales for the streaming benchmarks.
// Random bytes in the scale fields are random e8m0 / fp16 / bf16 exponents: most products are denormals, infinities or
// NaNs, and the GEMV then runs on microcode FP assists, several times slower than on real data wherever the bytes sit.
// Codes stay random; every scale becomes 1.0 and every float exponent sane.
#pragma once
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>
#include <algorithm>
#include "kernels/cpu/formats.h"

namespace xeno {
inline void fill_random_weights(WFmt f, uint8_t* p, size_t bytes, int64_t N, int64_t K, uint32_t seed = 1) {
  std::mt19937 r(seed);
  for (size_t i = 0; i < bytes; ++i) p[i] = (uint8_t)r();
  const size_t cb = wfmt_chunk_bytes(f);
  if (cb == 0) return;  // CEEPUQ: variable records, not a streaming-benchmark format
  const int nch = (int)(K / kChunk);
  const size_t tail = wfmt_panel_tail_bytes(f, nch), pb = cb * nch + tail;
  // FP8 codes with the statistics of real weights: uniformly random bytes make 6 % of the codes zeros / denormals
  // (e = 0), 60x their share under a block absmax scale, and the fp8 kernels' decode of those is not the common path
  std::vector<uint8_t> e4m3;
  if (f == WFmt::E8S) {
    std::normal_distribution<float> nd(0.f, 448.f / 4.5f);
    e4m3.resize(1 << 16);
    for (auto& c : e4m3) c = f32_to_fp8e4m3(std::clamp(nd(r), -448.f, 448.f));
  }
  for (int64_t pi = 0; pi < N / kPanel && (size_t)(pi + 1) * pb <= bytes; ++pi) {
    uint8_t* pan = p + pi * pb;
    for (int c = 0; c < nch; ++c) {
      uint8_t* ch = pan + c * cb;
      switch (f) {
        case WFmt::F4: memset(ch + 16 * 64, 127, 64); break;  // e8m0 1.0
        case WFmt::BF16:
          for (size_t i = 1; i < cb; i += 2) ch[i] = (ch[i] & 0x80) | 0x3F;  // exponent 127: |w| in [1, 2)
          break;
        case WFmt::F32:
          for (size_t i = 0; i < cb; i += 4) ch[i + 3] = (ch[i + 3] & 0x80) | 0x3F, ch[i + 2] |= 0x80;
          break;
        case WFmt::E8S:  // Gaussian weights under a block absmax scale (the maximum at 4.5 sigma = 448), nearest code
          for (size_t i = 0; i < cb; ++i) ch[i] = e4m3[(size_t)(r() >> 8) % e4m3.size()];
          break;
        default: break;  // F4I, the GGUF types: scales live in their own structures; left random
      }
    }
    uint8_t* t = pan + cb * nch;
    if (f == WFmt::E8S) memset(t, 127, (size_t)nch * 4);
  }
}
}  // namespace xeno
