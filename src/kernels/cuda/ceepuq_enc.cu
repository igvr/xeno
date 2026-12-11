#include "kernels/cuda/ceepuq_enc.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x)                                                                                    \
  do {                                                                                           \
    cudaError_t e_ = (x);                                                                        \
    if (e_ != cudaSuccess) {                                                                     \
      fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); \
      abort();                                                                                   \
    }                                                                                            \
  } while (0)

namespace xeno {

namespace {

constexpr int kL = 16, kT = 256, kMaxRing = 2, kMaxT = kT * kMaxRing, kThreads = 1024;

// Thread tid owns PPT entries p of M_t, i.e. the states s = p + (j << (L-K)) (j < 2^K): 64 states per thread, their
// int8 code values held packed in 16 registers for the whole run (no spills at the 64-register cap; 512 threads × 128
// states is slower). Ownership, in runs of R = 4 consecutive p (one float4 / u16x4 store, conflict-free across the
// warp):
//   K = 2: p = g·4096 + tid·4 + r  (i = 4g + r): the run shares q = p >> 2 = g·1024 + tid, so each thread loads 4 × 4
//          M values per step, consecutive across the warp;
//   K ≥ 3: p = tid·PPT + i: every p of the thread shares q (K = 3: q = tid; K = 4: q = tid >> 2).
// W: bytes per code value — 1 (int8 tables) or 2 (int16: s256 K = 3 values, ceepuq.h; twice the code registers).
template <int K, int W = 1>
struct Cfg {
  static constexpr int NP = 1 << (kL - K), NJ = 1 << K, PPT = NP / kThreads;
  static constexpr int NW = PPT * NJ * W / 4;  // u32 words of code values per thread
  static constexpr int CPW = 4 / W;            // code values per word
  static constexpr int NB = (PPT * K + 31) / 32;  // u32 backpointer words per thread per step
  static constexpr int RQ = K == 2 ? 4 : (PPT < NJ ? PPT : NJ);  // consecutive i sharing one q
  __host__ __device__ static constexpr int p_of(int tid, int i) {
    return K == 2 ? (i >> 2) * (4 * kThreads) + tid * 4 + (i & 3) : tid * PPT + i;
  }
  __host__ __device__ static constexpr int tid_of(int p) { return K == 2 ? (p & (4 * kThreads - 1)) >> 2 : p / PPT; }
  __host__ __device__ static constexpr int i_of(int p) { return K == 2 ? ((p / (4 * kThreads)) << 2) | (p & 3) : p % PPT; }
  // survivor index of the predecessor of label s (ceepuq::pred_state): K = 2, 4 the shift register s >> K; K = 3 (two
  // planes) a bit permutation that keeps the 8 states of a thread (p = 8 tid + i) on one predecessor group, read
  // conflict-free across a warp (lane bits 0..4 → address bits 0, 1, 3, 4, 2)
  __host__ __device__ static constexpr uint32_t pred(uint32_t s) {
    return K != 3 ? s >> K
                  : ((s >> 3) & 3) | ((s >> 7) & 1) << 2 | ((s >> 5) & 3) << 3 | ((s >> 13) & 3) << 5 |
                        ((s >> 8) & 31) << 7 | ((s >> 15) & 1) << 12;
  }
};

// Signed 8·W-bit field at bit offset sh of w → float. Opaque to NVVM (asm volatile): hoisted out of the step loop,
// the 64-128 converted code values per thread exceed the register file and spill to L2.
template <int W>
__device__ __forceinline__ float code_value(uint32_t w, int sh) {
  float f;
  asm volatile("{\n\t.reg .s32 b;\n\tbfe.s32 b, %1, %2, %3;\n\tcvt.rn.f32.s32 %0, b;\n\t}"
               : "=f"(f) : "r"(w), "r"(sh), "n"(8 * W));
  return f;
}

// Per-thread code words of the state codebook: word w of thread tid at cbw[w·kThreads + tid], field c % CPW of word
// c / CPW = cb[p_of(tid, i) + (j << (L-K))] with c = i·NJ + j.
template <int K, int W>
void pack_code_words(const int16_t* cb, uint32_t* cbw) {
  using C = Cfg<K, W>;
  for (int tid = 0; tid < kThreads; ++tid)
    for (int i = 0; i < C::PPT; ++i)
      for (int j = 0; j < C::NJ; ++j) {
        const int c = i * C::NJ + j;
        uint32_t& w = cbw[(c / C::CPW) * kThreads + tid];
        if (c % C::CPW == 0) w = 0;
        w |= ((uint32_t)cb[C::p_of(tid, i) + (j << (kL - K))] & ((1u << 8 * W) - 1)) << ((c % C::CPW) * 8 * W);
      }
}

// One pass over a ring of T = 256 R positions (R tiles back to back, ceepuq.h rings). init_p < 0: free start; else
// M_{-1} = 0 only at p = init_p.
// bp: store the backpointers of steps 0..T-2 (one u32 per thread per step, field i at bits [iK, iK + K)).
// s_out: the free-end best state (lowest p on ties) → smem.
// tags (pass 1 of the tail-biting encode): xs is read rotated by T/2 and every survivor carries the state it had at
// rotated step T/2 - 1 (= original step T-1), so the free-end winner yields the ring junction state chosen with
// context on both sides of the wrap (s_out = that tag instead of the end state).
template <int K, int W>
__device__ __forceinline__ void pass(const float* xs, int T, float* M, uint16_t* tags, const uint32_t (&cw)[Cfg<K, W>::NW],
                                     int init_p, uint32_t* bp, uint32_t* s_out, float* red_v, int* red_s) {
  using C = Cfg<K, W>;
  const int tid = threadIdx.x;
  const bool tag = tags != nullptr;
  for (int p = tid; p < C::NP; p += kThreads) M[p] = (init_p < 0 || p == init_p) ? 0.f : 1e30f;
  __syncthreads();
  float nm[C::PPT];
  uint32_t ntag[C::PPT / 2];  // two u16 tags per register
  uint32_t jw[C::NB];
  for (int t = 0; t < T; ++t) {
    const float xt = tag ? xs[(t + T / 2) & (T - 1)] : xs[t];
#pragma unroll
    for (int w = 0; w < C::NB; ++w) jw[w] = 0;
    float mv[C::NJ];
#pragma unroll
    for (int i = 0; i < C::PPT; ++i) {
      const int p = C::p_of(tid, i);
      if (i % C::RQ == 0) {
#pragma unroll
        for (int j = 0; j < C::NJ; ++j) mv[j] = M[C::pred(p + (j << (kL - K)))];
      }
      float best = 0.f;
      int bj = 0;
#pragma unroll
      for (int j = 0; j < C::NJ; ++j) {
        const int c = i * C::NJ + j;
        const float cv = code_value<W>(cw[c / C::CPW], (c % C::CPW) * 8 * W);
        const float d = cv - xt;
        const float e = fmaf(d, d, mv[j]);
        if (j == 0 || e < best) best = e, bj = j;
      }
      nm[i] = best;
      {
        const int bit = i * K;  // fields may straddle words (K = 3)
        jw[bit >> 5] |= (uint32_t)bj << (bit & 31);
        if ((bit & 31) + K > 32) jw[(bit >> 5) + 1] |= (uint32_t)bj >> (32 - (bit & 31));
      }
      if (tag) {
        const uint32_t sb = (uint32_t)(p + (bj << (kL - K)));
        const uint32_t tg = t == T / 2 - 1 ? sb : tags[C::pred(sb)];
        ntag[i >> 1] = (i & 1) ? ntag[i >> 1] | tg << 16 : tg;
      }
    }
    __syncthreads();
#pragma unroll
    for (int g = 0; g < C::PPT / 4; ++g) {
      const int p0 = C::p_of(tid, 4 * g);
      *(float4*)&M[p0] = make_float4(nm[4 * g], nm[4 * g + 1], nm[4 * g + 2], nm[4 * g + 3]);
      if (tag)
        *(uint2*)&tags[p0] = make_uint2(ntag[2 * g], ntag[2 * g + 1]);
    }
    if (bp && t < T - 1)
#pragma unroll
      for (int w = 0; w < C::NB; ++w) bp[((size_t)t * C::NB + w) * kThreads + tid] = jw[w];
    __syncthreads();
  }
  if (!s_out) return;
  // free end: argmin_p M_{T-1}[p] (lowest p on ties; p_of is increasing in i), s* = p + J_{T-1}[p] << (L-K)
  float bv = nm[0];
  int bi = 0;
#pragma unroll
  for (int i = 1; i < C::PPT; ++i)
    if (nm[i] < bv) bv = nm[i], bi = i;
  int bs = 0;
#pragma unroll
  for (int i = 0; i < C::PPT; ++i)
    if (i == bi) {
      const int bit = i * K;
      uint64_t w = jw[bit >> 5];
      if ((bit >> 5) + 1 < C::NB) w |= (uint64_t)jw[(bit >> 5) + 1] << 32;
      bs = C::p_of(tid, i) + ((int)((w >> (bit & 31)) & (C::NJ - 1)) << (kL - K));
    }
  for (int o = 16; o; o >>= 1) {
    const float ov = __shfl_down_sync(0xffffffff, bv, o);
    const int os = __shfl_down_sync(0xffffffff, bs, o);
    if (ov < bv || (ov == bv && (os & (C::NP - 1)) < (bs & (C::NP - 1)))) bv = ov, bs = os;
  }
  if ((tid & 31) == 0) red_v[tid >> 5] = bv, red_s[tid >> 5] = bs;
  __syncthreads();
  if (tid == 0) {
    float v = red_v[0];
    int s = red_s[0];
    for (int w = 1; w < kThreads / 32; ++w)
      if (red_v[w] < v || (red_v[w] == v && (red_s[w] & (C::NP - 1)) < (s & (C::NP - 1)))) v = red_v[w], s = red_s[w];
    if (tag) s = tags[s & (C::NP - 1)];  // tags[p] after the last step: the winning path's junction state
    *s_out = (uint32_t)s;
  }
  __syncthreads();
}

template <int K, int W>
__global__ void __launch_bounds__(kThreads, 1)
    k_encode(const float* __restrict__ x, int n, int T, const uint32_t* __restrict__ cbw, int tailbite,
             uint32_t* __restrict__ bp, uint32_t* __restrict__ s_end) {
  using C = Cfg<K, W>;
  extern __shared__ float M[];  // [NP] floats, then [NP] u16 tags
  uint16_t* tags = (uint16_t*)(M + C::NP);
  __shared__ float xs[kMaxT];
  __shared__ float red_v[32];
  __shared__ int red_s[32];
  __shared__ uint32_t s_star;
  const int tid = threadIdx.x;
  uint32_t cw[C::NW];
#pragma unroll
  for (int w = 0; w < C::NW; ++w) cw[w] = cbw[w * kThreads + tid];
  for (int tile = blockIdx.x; tile < n; tile += gridDim.x) {  // tile = one ring
    for (int t = tid; t < T; t += kThreads) xs[t] = x[(size_t)tile * T + t];
    __syncthreads();
    uint32_t* tbp = bp + (size_t)tile * (T - 1) * C::NB * kThreads;
    if (!tailbite) {
      pass<K, W>(xs, T, M, nullptr, cw, -1, tbp, &s_star, red_v, red_s);
    } else {
      pass<K, W>(xs, T, M, tags, cw, -1, nullptr, &s_star, red_v, red_s);
      const uint32_t s1 = s_star;
      pass<K, W>(xs, T, M, nullptr, cw, (int)(s1 & (C::NP - 1)), tbp, nullptr, red_v, red_s);
      if (tid == 0) s_star = s1;
    }
    if (tid == 0) s_end[tile] = s_star;
    __syncthreads();
  }
}

// One thread per tile: p = pred(s_t), s_{t-1} = p + J_{t-1}[p] << (L-K).
template <int K>
__global__ void k_traceback(const float* __restrict__ x, int n, int T, const int16_t* __restrict__ cb,
                            const uint32_t* __restrict__ bp, const uint32_t* __restrict__ s_end,
                            uint16_t* __restrict__ states, float* __restrict__ err) {
  using C = Cfg<K>;
  const int tile = blockIdx.x * blockDim.x + threadIdx.x;
  if (tile >= n) return;
  const uint32_t* tbp = bp + (size_t)tile * (T - 1) * C::NB * kThreads;
  uint32_t s = s_end[tile];
  float e = 0.f;
  for (int t = T - 1; t >= 0; --t) {
    states[(size_t)tile * T + t] = (uint16_t)s;
    const float d = (float)cb[s] - x[(size_t)tile * T + t];
    e = fmaf(d, d, e);
    const uint32_t p = C::pred(s);
    if (t) {
      const int bit = C::i_of(p) * K, wi = bit >> 5;
      const uint32_t* row = tbp + (size_t)(t - 1) * C::NB * kThreads + C::tid_of(p);
      uint64_t w = row[(size_t)wi * kThreads];
      if (wi + 1 < C::NB) w |= (uint64_t)row[(size_t)(wi + 1) * kThreads] << 32;
      s = p + ((uint32_t)((w >> (bit & 31)) & (C::NJ - 1)) << (kL - K));
    }
  }
  err[tile] = e;
}

template <int K, int W>
void launch_w(int nsm, const float* x, int n, int T, const uint32_t* cbw, const int16_t* cb, bool tailbite,
              uint32_t* bp, uint32_t* s_end, uint16_t* states, float* err) {
  const size_t smem = Cfg<K>::NP * (sizeof(float) + sizeof(uint16_t));
  static bool attr = false;
  if (!attr) {
    CK(cudaFuncSetAttribute(k_encode<K, W>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    attr = true;
  }
  k_encode<K, W><<<n < nsm ? n : nsm, kThreads, smem>>>(x, n, T, cbw, tailbite, bp, s_end);
  CK(cudaGetLastError());
  k_traceback<K><<<(n + 63) / 64, 64>>>(x, n, T, cb, bp, s_end, states, err);
  CK(cudaGetLastError());
}
// wide: the codebook needs int16 code words (some |value| > 127)
template <int K>
void launch(bool wide, int nsm, const float* x, int n, int T, const uint32_t* cbw, const int16_t* cb, bool tailbite,
            uint32_t* bp, uint32_t* s_end, uint16_t* states, float* err) {
  if (wide) launch_w<K, 2>(nsm, x, n, T, cbw, cb, tailbite, bp, s_end, states, err);
  else launch_w<K, 1>(nsm, x, n, T, cbw, cb, tailbite, bp, s_end, states, err);
}
// Code words of cb for K; returns wide.
bool code_words(int K, const int16_t* cb, std::vector<uint32_t>& cbw) {
  bool wide = false;
  for (int s = 0; s < (1 << kL); ++s) wide |= cb[s] < -128 || cb[s] > 127;
  cbw.assign((1 << kL) / 4 * (wide ? 2 : 1), 0);
  switch (K * 2 + wide) {
    case 4: pack_code_words<2, 1>(cb, cbw.data()); break;
    case 5: pack_code_words<2, 2>(cb, cbw.data()); break;
    case 6: pack_code_words<3, 1>(cb, cbw.data()); break;
    case 7: pack_code_words<3, 2>(cb, cbw.data()); break;
    case 8: pack_code_words<4, 1>(cb, cbw.data()); break;
    case 9: pack_code_words<4, 2>(cb, cbw.data()); break;
    default: fprintf(stderr, "TrellisEncoder: unsupported K=%d\n", K); abort();
  }
  return wide;
}

}  // namespace

// d_send_ entries per max_tiles: encode_dev fills the backpointer buffer (sized for 2 words per thread and step, the
// kernels write Cfg::NB = 1), i.e. up to 2 x 256 / 255 rings per max_tiles
constexpr int kSendMul = 3;

int TrellisEncoder::max_rings(int K, int ring) const {
  const int nb = K == 2 ? Cfg<2>::NB : K == 3 ? Cfg<3>::NB : Cfg<4>::NB;
  const size_t words = (size_t)max_tiles_ * kT * 2;  // d_bp_ in rows of kThreads u32
  size_t r = words / ((size_t)(kT * ring - 1) * nb);
  r = r < (size_t)max_tiles_ * kSendMul ? r : (size_t)max_tiles_ * kSendMul;
  if (r > (size_t)nsm_) r -= r % nsm_;
  return (int)r;
}

bool TrellisEncoder::available() {
  int n = 0;
  return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

TrellisEncoder::TrellisEncoder(int max_tiles, int device) : max_tiles_(max_tiles), device_(device) {
  CK(cudaSetDevice(device_));
  CK(cudaMalloc(&d_x_, (size_t)max_tiles_ * kT * sizeof(float)));
  CK(cudaMalloc(&d_cb_, 2 << kL));   // int16 codebook
  CK(cudaMalloc(&d_cbw_, 2 << kL));  // code words, ≤ 2 bytes per state
  CK(cudaMalloc(&d_bp_, (size_t)max_tiles_ * kT * 2 * kThreads * sizeof(uint32_t)));  // NB <= 2; rings of R tiles
  CK(cudaMalloc(&d_send_, (size_t)max_tiles_ * kSendMul * sizeof(uint32_t)));
  CK(cudaDeviceGetAttribute(&nsm_, cudaDevAttrMultiProcessorCount, device_));
  CK(cudaMalloc(&d_states_, (size_t)max_tiles_ * kT * sizeof(uint16_t)));
  CK(cudaMalloc(&d_err_, (size_t)max_tiles_ * sizeof(float)));
}

TrellisEncoder::~TrellisEncoder() {
  cudaFree(d_x_);
  cudaFree(d_cb_);
  cudaFree(d_cbw_);
  cudaFree(d_bp_);
  cudaFree(d_send_);
  cudaFree(d_states_);
  cudaFree(d_err_);
  for (int K = 0; K < 5; ++K) cudaFree(d_cbk_[K]), cudaFree(d_cbwk_[K]);
}

void TrellisEncoder::encode(const float* x, int n, int K, const int16_t* cb, bool tailbite, uint16_t* states,
                            float* err, int ring) {
  if (ring < 1 || ring > kMaxRing || n % ring) {
    fprintf(stderr, "TrellisEncoder: ring %d (1..%d) must divide n = %d\n", ring, kMaxRing, n);
    abort();
  }
  const int T = kT * ring, nr = n / ring, max_r = max_tiles_ / ring;
  CK(cudaSetDevice(device_));
  int nsm = 0;
  CK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, device_));
  // never cache by host pointer (reused addresses)
  CK(cudaMemcpy(d_cb_, cb, 2 << kL, cudaMemcpyHostToDevice));
  std::vector<uint32_t> cbw;
  const bool wide = code_words(K, cb, cbw);
  CK(cudaMemcpy(d_cbw_, cbw.data(), cbw.size() * 4, cudaMemcpyHostToDevice));
  for (int b = 0; b < nr; b += max_r) {
    const int m = nr - b < max_r ? nr - b : max_r;
    CK(cudaMemcpy(d_x_, x + (size_t)b * T, (size_t)m * T * sizeof(float), cudaMemcpyHostToDevice));
    switch (K) {
      case 2: launch<2>(wide, nsm, d_x_, m, T, d_cbw_, d_cb_, tailbite, d_bp_, d_send_, d_states_, d_err_); break;
      case 3: launch<3>(wide, nsm, d_x_, m, T, d_cbw_, d_cb_, tailbite, d_bp_, d_send_, d_states_, d_err_); break;
      case 4: launch<4>(wide, nsm, d_x_, m, T, d_cbw_, d_cb_, tailbite, d_bp_, d_send_, d_states_, d_err_); break;
    }
    CK(cudaMemcpy(states + (size_t)b * T, d_states_, (size_t)m * T * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(err + b, d_err_, (size_t)m * sizeof(float), cudaMemcpyDeviceToHost));
  }
}

void TrellisEncoder::set_codebook(int K, const int16_t* cb) {
  CK(cudaSetDevice(device_));
  if (!d_cbk_[K]) {
    CK(cudaMalloc(&d_cbk_[K], 2 << kL));
    CK(cudaMalloc(&d_cbwk_[K], 2 << kL));
  }
  CK(cudaMemcpy(d_cbk_[K], cb, 2 << kL, cudaMemcpyHostToDevice));
  std::vector<uint32_t> cbw;
  wide_[K] = code_words(K, cb, cbw);
  CK(cudaMemcpy(d_cbwk_[K], cbw.data(), cbw.size() * 4, cudaMemcpyHostToDevice));
}

void TrellisEncoder::encode_dev(const float* d_x, int n, int K, bool tailbite, uint16_t* d_states, float* d_err,
                                int ring, bool sync) {
  CK(cudaSetDevice(device_));
  if (ring < 1 || ring > kMaxRing || n % ring) {
    fprintf(stderr, "TrellisEncoder: ring %d (1..%d) must divide n = %d\n", ring, kMaxRing, n);
    abort();
  }
  if (K < 2 || K > 4 || !d_cbk_[K]) {
    fprintf(stderr, "TrellisEncoder: no codebook for K=%d\n", K);
    abort();
  }
  const int T = kT * ring, nr = n / ring, max_r = max_rings(K, ring), nsm = nsm_;
  for (int b = 0; b < nr; b += max_r) {
    const int m = nr - b < max_r ? nr - b : max_r;
    const float* x = d_x + (size_t)b * T;
    uint16_t* st = d_states + (size_t)b * T;
    switch (K) {
      case 2: launch<2>(wide_[K], nsm, x, m, T, d_cbwk_[K], d_cbk_[K], tailbite, d_bp_, d_send_, st, d_err + b); break;
      case 3: launch<3>(wide_[K], nsm, x, m, T, d_cbwk_[K], d_cbk_[K], tailbite, d_bp_, d_send_, st, d_err + b); break;
      case 4: launch<4>(wide_[K], nsm, x, m, T, d_cbwk_[K], d_cbk_[K], tailbite, d_bp_, d_send_, st, d_err + b); break;
    }
  }
  if (sync) CK(cudaDeviceSynchronize());
}

}  // namespace xeno
