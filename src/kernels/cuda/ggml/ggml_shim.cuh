// What ggml_cuda_quants.cuh (vendored from llama.cpp, MIT) needs of the rest of ggml: its common header with the
// block types and codebooks, a few constants of ggml-cuda/common.cuh and the types used. Values as in llama.cpp.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "kernels/cuda/ggml/ggml-common.h"

#define WARP_SIZE 32
#define GGML_CUDA_CC_PASCAL 600
#define GGML_CUDA_CC_DP4A 610
#define GGML_CUDA_CC_AMPERE 800
#define GGML_CUDA_RESTRICT __restrict__
#define GGML_ASSERT(x) \
  do {                 \
    if (!(x)) abort(); \
  } while (0)

enum ggml_type {  // the types used here (include/ggml.h)
  GGML_TYPE_Q8_0 = 8,
  GGML_TYPE_Q2_K = 10,
  GGML_TYPE_Q5_K = 13,
  GGML_TYPE_Q6_K = 14,
  GGML_TYPE_IQ2_XXS = 16,
  GGML_TYPE_IQ2_XS = 17,
  GGML_TYPE_IQ3_XXS = 18,
  GGML_TYPE_IQ1_S = 19,
  GGML_TYPE_IQ2_S = 22,
};
template <ggml_type type>
struct ggml_cuda_type_traits;
