// Device and pinned host memory of the CUDA components, traced in Tracy's memory pools (trace::kMemGpu,
// trace::kMemPinned). The functions return what CUDA returns: running out of memory is an outcome the callers handle.
#pragma once
#include <cuda_runtime.h>

#include <cstddef>

#include "core/trace.h"

namespace xeno::cuda_mem {

template <class T>
cudaError_t device_alloc(T** p, size_t bytes) {
  const cudaError_t e = cudaMalloc((void**)p, bytes);
  if (e == cudaSuccess) trace::alloc(*p, bytes, trace::kMemGpu);
  return e;
}
inline void device_free(const void* p) {
  if (!p) return;
  trace::free(p, trace::kMemGpu);
  cudaFree(const_cast<void*>(p));
}

template <class T>
cudaError_t pinned_alloc(T** p, size_t bytes, unsigned flags) {
  const cudaError_t e = cudaHostAlloc((void**)p, bytes, flags);
  if (e == cudaSuccess) trace::alloc((const void*)*p, bytes, trace::kMemPinned);
  return e;
}
inline void pinned_free(const volatile void* p) {
  if (!p) return;
  trace::free(const_cast<const void*>(p), trace::kMemPinned);
  cudaFreeHost(const_cast<void*>(p));
}

// Caller memory pinned (and with cudaHostRegisterMapped mapped) for the device. cudaErrorHostMemoryAlreadyRegistered:
// someone else pinned it; it is not traced or unregistered here then.
inline cudaError_t host_register(void* p, size_t bytes, unsigned flags) {
  const cudaError_t e = cudaHostRegister(p, bytes, flags);
  if (e == cudaSuccess) trace::alloc(p, bytes, trace::kMemPinned);
  return e;
}
inline void host_unregister(void* p) {
  if (!p) return;
  trace::free(p, trace::kMemPinned);
  cudaHostUnregister(p);
}

}  // namespace xeno::cuda_mem
