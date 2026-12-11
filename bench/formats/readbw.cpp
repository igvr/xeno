// Read-bandwidth roofline: each OpenMP thread streams its own first-touched slice with 512-bit loads.
//   readbw <threads> <MB total> <passes>
#include <immintrin.h>
#include <omp.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <vector>
int main(int argc, char** argv) {
  const int nt = atoi(argv[1]); const size_t mb = atoi(argv[2]); const int passes = atoi(argv[3]);
  const size_t per = (mb << 20) / nt / 64 * 64;
  std::vector<char*> b(nt);
  double best = 1e30; std::vector<long long> sk(nt * 8);
#pragma omp parallel num_threads(nt)
  { int t = omp_get_thread_num(); b[t] = (char*)aligned_alloc(4096, per); for (size_t i = 0; i < per; i += 64) _mm512_store_si512(b[t] + i, _mm512_set1_epi32((int)i)); }
  for (int p = 0; p < passes; ++p) {
    auto t0 = std::chrono::steady_clock::now();
#pragma omp parallel num_threads(nt)
    { int t = omp_get_thread_num(); __m512i a0 = _mm512_setzero_si512(), a1 = a0, a2 = a0, a3 = a0; const char* q = b[t];
      for (size_t i = 0; i < per; i += 256) { a0 = _mm512_xor_si512(a0, _mm512_load_si512(q + i)); a1 = _mm512_xor_si512(a1, _mm512_load_si512(q + i + 64));
        a2 = _mm512_xor_si512(a2, _mm512_load_si512(q + i + 128)); a3 = _mm512_xor_si512(a3, _mm512_load_si512(q + i + 192)); }
      sk[t * 8] += _mm512_reduce_add_epi64(_mm512_xor_si512(_mm512_xor_si512(a0, a1), _mm512_xor_si512(a2, a3))); }
    best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  }
  printf("{\"fmt\": \"read\", \"threads\": %d, \"MB\": %zu, \"gbps\": %.2f, \"sink\": %d}\n", nt, mb, (double)per * nt / best / 1e9, (int)(sk[0] & 1));
}
