// Bits per weight above the Gaussian rate-distortion bound for ggml / ik_llama.cpp quant types: 512 x 4096 iid N(0, 1)
// weights through each type's own quantizer (best of no imatrix and a uniform imatrix), dequantized by its to_float.
//   D = MSE / variance, bits above = bpw - 1/2 log2(1 / D). The metric of the EXL3 / CEEPUQ code comparison.
//   gauss_rd <type> ...
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>
#include "ggml.h"
int main(int argc, char** argv) {
  { ggml_init_params p = {1 << 20, nullptr, false}; ggml_free(ggml_init(p)); }  // fills the fp16 tables
  const int R = 512, C = 4096;
  std::vector<float> w((size_t)R * C), y(C), ones(C, 1.f);
  std::mt19937 rng(42);
  std::normal_distribution<float> nd;
  for (auto& v : w) v = nd(rng);
  double var = 0;
  for (float v : w) var += (double)v * v;
  var /= w.size();
  for (int a = 1; a < argc; ++a) {
    ggml_type type = GGML_TYPE_COUNT;
    for (int t = 0; t < GGML_TYPE_COUNT; ++t)
      if (ggml_type_name((ggml_type)t) && std::string(argv[a]) == ggml_type_name((ggml_type)t)) type = (ggml_type)t;
    if (type == GGML_TYPE_COUNT) { printf("{\"type\": \"%s\", \"error\": \"unknown\"}\n", argv[a]); continue; }
    const size_t rb = ggml_row_size(type, C);
    std::vector<uint8_t> q(rb * R);
    auto tr = ggml_internal_get_type_traits(type);
    double best = 1e30;
    for (int im = 0; im < 2; ++im) {
      if (im == 0 && ggml_quantize_requires_imatrix(type)) continue;
      ggml_quantize_chunk(type, w.data(), q.data(), 0, R, C, im ? ones.data() : nullptr, nullptr);
      double se = 0;
      for (int r = 0; r < R; ++r) {
        tr.to_float(q.data() + rb * r, y.data(), C);
        for (int c = 0; c < C; ++c) { const double d = y[c] - w[(size_t)r * C + c]; se += d * d; }
      }
      best = std::min(best, se / w.size());
    }
    const double bpw = 8.0 * rb / C, D = best / var;
    printf("{\"type\": \"%s\", \"bpw\": %.4f, \"D\": %.5f, \"bits_above\": %.4f}\n", argv[a], bpw, D, bpw - 0.5 * std::log2(1 / D));
    fflush(stdout);
  }
}
