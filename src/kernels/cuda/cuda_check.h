// Checks of CUDA runtime, driver and cuBLAS calls: a failure is fatal (XENO_CHECK's report: file, line, the call and
// the library's message). For calls whose failure is an expected outcome (out of memory), test the result instead.
#pragma once
#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include "core/check.h"

namespace xeno::detail {
inline const char* cu_error_string(CUresult r) {
  const char* m = nullptr;
  cuGetErrorString(r, &m);
  return m ? m : "unknown driver error";
}
}  // namespace xeno::detail

#define XENO_CUDA_CHECK(call)                                                               \
  do {                                                                                      \
    const cudaError_t xeno_e_ = (call);                                                     \
    if (XENO_UNLIKELY(xeno_e_ != cudaSuccess))                                              \
      ::xeno::detail::check_failed(__FILE__, __LINE__, #call, cudaGetErrorString(xeno_e_)); \
  } while (0)

#define XENO_CU_CHECK(call)                                                                              \
  do {                                                                                                   \
    const CUresult xeno_r_ = (call);                                                                     \
    if (XENO_UNLIKELY(xeno_r_ != CUDA_SUCCESS))                                                          \
      ::xeno::detail::check_failed(__FILE__, __LINE__, #call, ::xeno::detail::cu_error_string(xeno_r_)); \
  } while (0)

#define XENO_CUBLAS_CHECK(call)                                                                \
  do {                                                                                         \
    const cublasStatus_t xeno_s_ = (call);                                                     \
    if (XENO_UNLIKELY(xeno_s_ != CUBLAS_STATUS_SUCCESS))                                       \
      ::xeno::detail::check_failed(__FILE__, __LINE__, #call, cublasGetStatusString(xeno_s_)); \
  } while (0)
