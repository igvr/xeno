// Small utilities every module uses: branch hints, aligned vectors, timers, file helpers. Number formats are in
// core/numeric.h (included here).
#pragma once
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <vector>

#include "core/numeric.h"

#define XENO_LIKELY(x) __builtin_expect(!!(x), 1)
#define XENO_UNLIKELY(x) __builtin_expect(!!(x), 0)
#define XENO_INLINE inline __attribute__((always_inline))
#define XENO_NOINLINE __attribute__((noinline))
#define XENO_ALIGN(n) __attribute__((aligned(n)))

namespace xeno {

// Whether the process runs without address space randomisation (release builds re-exec themselves before main, see
// common.cpp), so that heap, stacks and mappings land at the same addresses in every run.
bool address_space_fixed();

// std::vector whose storage starts on a cache line. For buffers that AMX tile loads / stores walk in 64-byte rows: a
// plain vector's data() is 16 bytes into its allocation, so every tile row splits a cache line (brgemm on such
// operands is several times slower).
template <class T>
struct Align64Alloc {
  using value_type = T;
  Align64Alloc() = default;
  template <class U>
  Align64Alloc(const Align64Alloc<U>&) {}
  T* allocate(size_t n) { return (T*)::operator new(n * sizeof(T), std::align_val_t(64)); }
  void deallocate(T* p, size_t) { ::operator delete(p, std::align_val_t(64)); }
  template <class U>
  bool operator==(const Align64Alloc<U>&) const {
    return true;
  }
  template <class U>
  bool operator!=(const Align64Alloc<U>&) const {
    return false;
  }
};
template <class T>
using Vec64 = std::vector<T, Align64Alloc<T>>;

inline double now_sec() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline uint64_t rdtsc() { return __builtin_ia32_rdtsc(); }
// CLDEMOTE the lines of [p, p + n): rows other cores read next come from the LLC instead of a snoop into the writer's
// L2. A hint: a NOP on CPUs without it.
inline void cache_demote(const void* p, size_t n) {
  const uintptr_t e = (uintptr_t)p + n;
  for (uintptr_t a = (uintptr_t)p & ~uintptr_t(63); a < e; a += 64) asm volatile("cldemote %0" ::"m"(*(const char*)a));
}

template <class T>
constexpr T ceil_div(T a, T b) {
  return (a + b - 1) / b;
}
template <class T>
constexpr T round_up(T a, T b) {
  return ceil_div(a, b) * b;
}

size_t file_size(const std::string& path);
std::string read_file(const std::string& path);
bool file_exists(const std::string& path);
std::string human_bytes(double b);  // "1.50 GiB"

}  // namespace xeno
