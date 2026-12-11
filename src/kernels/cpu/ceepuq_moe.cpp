// Block-128 basis changes and quantisations around the CEEPUQ GEMMs (ceepuq_moe.h).
#include "kernels/cpu/ceepuq_moe.h"

#include "kernels/cpu/ops.h"

namespace xeno::ceepuq {

void rotate_quantize_block(const float* x, const float* s, int8_t* q, float* sc, int32_t* bsum) {
  alignas(64) float r[kBlk];
  for (int i = 0; i < kBlk; i += 16) _mm512_store_ps(r + i, _mm512_mul_ps(_mm512_loadu_ps(x + i), _mm512_loadu_ps(s + i)));
  hadamard(r, kBlk, kHadScale);
  quantize_block(r, q, sc, bsum);
}

void swiglu_rotate_quantize_block(const float* g, const float* u, const float* s, float limit, float w, int8_t* q,
                                  float* sc, int32_t* bsum) {
  alignas(64) float a[kBlk], b[kBlk];
  for (int i = 0; i < kBlk; i += 16) {
    _mm512_store_ps(a + i, _mm512_loadu_ps(g + i));
    _mm512_store_ps(b + i, _mm512_loadu_ps(u + i));
  }
  hadamard(a, kBlk, kHadScale);
  hadamard(b, kBlk, kHadScale);
  const __m512 L = _mm512_set1_ps(limit), nL = _mm512_set1_ps(-limit);
  for (int i = 0; i < kBlk; i += 16) {
    const __m512 sv = _mm512_loadu_ps(s + i);
    __m512 gv = _mm512_mul_ps(_mm512_load_ps(a + i), sv), uv = _mm512_mul_ps(_mm512_load_ps(b + i), sv);
    if (limit > 0) {
      gv = _mm512_min_ps(gv, L);
      uv = _mm512_max_ps(_mm512_min_ps(uv, L), nL);
    }
    _mm512_store_ps(a + i, _mm512_mul_ps(_mm512_mul_ps(silu512(gv), uv), sv));
  }
  hadamard(a, kBlk, kHadScale);
  quantize_block(a, q, sc, bsum);
  *sc *= w;
}

void unrotate_block(const float* yr, const float* s, float* y, bool accumulate) {
  alignas(64) float a[kBlk];
  for (int i = 0; i < kBlk; i += 16) _mm512_store_ps(a + i, _mm512_loadu_ps(yr + i));
  hadamard(a, kBlk, kHadScale);
  for (int i = 0; i < kBlk; i += 16) {
    const __m512 v = _mm512_mul_ps(_mm512_load_ps(a + i), _mm512_loadu_ps(s + i));
    _mm512_storeu_ps(y + i, accumulate ? _mm512_add_ps(_mm512_loadu_ps(y + i), v) : v);
  }
}

}  // namespace xeno::ceepuq
