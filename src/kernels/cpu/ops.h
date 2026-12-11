// Elementwise / small numeric ops shared by the CPU model implementations.
#pragma once
#include "core/common.h"
#include <cmath>
#include <immintrin.h>

namespace xeno {

// ---- scalar exact conversions (fast) ----
// e4m3 round-to-nearest-even with saturation to ±448 (OCP fp8 e4m3fn). Returns the dequantised float.
float fp8e4m3_round(float x);
// e2m1 (fp4) RNE. Returns code (sign bit 3) and value.
uint8_t fp4_encode(float x);
// power-of-two scale: 2^ceil(log2(v)) (IEEE bit trick like the reference kernels)
float pow2_ceil(float v);

// In-place quantise→dequantise of blocks with power-of-2 (ue8m0) scales, matching
// act_quant(..., scale_fmt="ue8m0", inplace)
void fp8_quant_sim(float* x, int n, int block);            // e4m3, amax floor 1e-4
void fp8_quant_sim_ref(float* x, int n, int block);        // the scalar definition (fp8_quant_sim: same bits)

// ---- KV entries: the window ring's slot size (a kv41w entry, kKv41WinBytes, in a 640-B slot)
constexpr int kKvEntryBytes = 640;
// ---- DSV4.1 KV entries (formats and scalar definitions: kv41.h). Window: e4m3 per 32 with ue8m0 scales, rope dims
// included (kKv41WinBytes, in kKvEntryBytes slots); compressed: e2m1 per 16 with e4m3 scales (kKv41CompBytes).
// kv41w_pack = kv41w_pack_ref bit for bit (AVX-512: once per token and layer on the state-update thread); kv41c_pack
// = kv41c_pack_ref bit for bit (AVX-512, one zmm per 16-group: once per compressed position on the 4 kv sources).
// Decoders: fp32 and bf16 rows (both formats are exact in bf16).
void kv41w_pack(float* x, int D, uint8_t* entry);
void kv41c_pack(float* x, int D, uint8_t* entry);
void kv41w_unpack(const uint8_t* entry, int D, float* x);
void kv41w_unpack_bf16(const uint8_t* entry, int D, uint16_t* x);
void kv41c_unpack(const uint8_t* entry, int D, float* x);
void kv41c_unpack_bf16(const uint8_t* entry, int D, uint16_t* x);
// ---- lightning-indexer cache in a transposed group layout for int8 VNNI scoring (n = 128):
// group of 16 entries = [block b(4)][sub u(8)][entry(16)][2 B: 4 e2m1 codes] + [block(4)][entry(16)] int8 exponents.
// q and k are fp4 values with power-of-two scales per 32, so 2q, 2k are exact int8 and block dot products are exact.
constexpr int kIdxGroup = 16, kIdxGroupBytes = 4 * 8 * 16 * 2 + 4 * 16;  // 1088 B = 68 B / entry
void idx_store_grouped(float* x, int n, uint8_t* group, int lane);  // fp4 quant-sim x in place, store as entry `lane`
void idx_load_grouped(const uint8_t* group, int lane, int n, float* x);
// query heads → int8 (2·fp4), per-32 scales (s/2) and block sums; x holds fp4-quantised values
void fp4_to_i8(const float* x, int n, int8_t* q, float* s, int32_t* qsum);
// scores for entries [16·g0, 16·g1): out[j] = Σ_h w[h]·relu(Σ_b sq[h][b]·sk[j][b]·Σ_{i∈b} q[h][i]·k[j][i])
void idx_scores_vnni(const int8_t* q, const float* sq, const int32_t* qsum, const float* w, int heads, const uint8_t* groups,
                     int g0, int g1, float* out);
void fp4_quant_sim(float* x, int n, int block);            // e2m1, amax floor 6*2^-126
void fp4_quant_sim_ref(float* x, int n, int block);        // the scalar definition (fp4_quant_sim: same bits)

// RMSNorm: y = x * rsqrt(mean(x^2)+eps) * w   (w may be null). in-place allowed.
void rmsnorm(const float* x, const float* w, float* y, int n, float eps);
// rmsnorm in two parts, for a row split over threads: every thread computes the scale of the whole row (the same
// sum order as rmsnorm) and applies it to its elements [i0, i1) — bit-identical to rmsnorm.
float rms_scale(const float* x, int n, float eps);
float rms_scale_ss(float ss, int n, float eps);  // rms_scale of a row whose sum_sq is ss
void rms_apply(const float* x, const float* w, float* y, float r, int i0, int i1);
float sum_sq(const float* x, int n);

// Rotary embedding on interleaved pairs (x0,x1),(x2,x3)...  cs: [n/2] cos,sin pairs. inverse = conjugate.
void rope_interleaved(float* x, const float* cs, int n, bool inverse);

// In-place fast Walsh–Hadamard transform (natural order), scaled by `scale`. n power of two.
void hadamard(float* x, int n, float scale);

// e^x for 16 floats, |rel err| ≲ 2 ulp (Cephes expf: x = n·ln2 + r, degree-6 polynomial, 2^n via vscalefps);
// x < -104 → 0. For softmax loops (std::exp is a scalar libm call per element).
inline __m512 exp512(__m512 x) {
  x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-104.f)), _mm512_set1_ps(88.7f));
  const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504088896341f)),
                                        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693359375f), x);
  r = _mm512_fnmadd_ps(n, _mm512_set1_ps(-2.12194440e-4f), r);
  __m512 p = _mm512_set1_ps(1.9875691500e-4f);
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507e-3f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1f));
  p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), _mm512_add_ps(r, _mm512_set1_ps(1.f)));
  return _mm512_scalef_ps(p, n);
}

inline float silu(float x) { return x / (1.f + std::exp(-x)); }
inline float sigmoidf(float x) { return 1.f / (1.f + std::exp(-x)); }
// 16-wide SiLU on exp512 (rel. error ~2e-7 vs libm)
inline __m512 silu512(__m512 x) {
  const __m512 one = _mm512_set1_ps(1.f);
  return _mm512_div_ps(x, _mm512_add_ps(one, exp512(_mm512_sub_ps(_mm512_setzero_ps(), x))));
}
inline float softplus(float x) { return x > 20.f ? x : std::log1p(std::exp(x)); }

// YaRN / plain rope frequency table: returns [max_pos][dim/2] (cos, sin) pairs (float).
std::vector<float> rope_table(int dim, int64_t max_pos, double base, int64_t original_seq_len, double factor, double beta_fast,
                              double beta_slow);
// The rotary inverse frequencies [dim/2] of rope_table / RopeWindow (YaRN-corrected when original_seq_len > 0)
void rope_freqs(int dim, double base, int64_t original_seq_len, double factor, double beta_fast, double beta_slow,
                std::vector<float>& inv_freq);

// Rotary (cos, sin) pairs for a sliding window of positions. A full [max_pos] table costs dim*4 B per position
// (DSV4's two tables: 512 MB at 1M context, all on node 0); entries here are identical to rope_table's (same float32
// formula). ensure() runs single-threaded before a step; at() is read-only, so workers can call it concurrently.
// Rows are made as steps need them, an eighth of the window ahead.
class RopeWindow {
 public:
  void init(int dim, double base, int64_t original_seq_len = 0, double factor = 1, double beta_fast = 32,
            double beta_slow = 1, int64_t cap = 16384);
  void ensure(int64_t lo, int64_t hi);  // make positions [lo, hi) resident
  void clear() {  // no position resident (the table freed); the frequencies stay
    std::vector<float>().swap(t_);
    lo_ = hi_ = end_ = 0;
  }
  const float* at(int64_t pos) const {
    if (pos < lo_ || pos >= hi_) rope_window_miss(pos, lo_, hi_);
    return t_.data() + (size_t)(pos - lo_) * dim_;  // [dim/2][2]
  }
  size_t bytes() const { return t_.size() * sizeof(float); }
  int64_t hi() const { return hi_; }  // the first position past the resident rows

 private:
  [[noreturn]] static void rope_window_miss(int64_t pos, int64_t lo, int64_t hi);
  void append(std::vector<float>& t, int64_t p0, int64_t p1) const;  // the rows of positions [p0, p1)
  int dim_ = 0;
  int64_t cap_ = 0, lo_ = 0, hi_ = 0;
  int64_t end_ = 0;  // rows up to here go behind the resident ones; past it the window moves
  std::vector<float> f_, t_;
};

// top-k indices of v[0..n) (descending, ties → lower index). k <= n.
void topk_indices(const float* v, int n, int k, int32_t* out);

// dot products
float dot_f32(const float* a, const float* b, int n);
// y[t·ldy + i] = dot_f32(W row i as fp32, x + t·ldx, D) for rows i < rows, vectors t < n: W is bf16 [rows][D] (D a
// multiple of 16), read once per 8 vectors; bit-identical to dot_f32 on the fp32 rows (bf16 → fp32 is exact; the same
// FMA chain and reduction per output). The DSV4.1 index-key projection wk (128 x 512, bf16 in the checkpoint).
void matvec_bf16_rows(const uint16_t* W, int rows, int D, const float* x, int64_t ldx, int n, float* y, int64_t ldy);
void axpy(float a, const float* x, float* y, int n);  // y += a*x

}  // namespace xeno
