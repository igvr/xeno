#include "kernels/cpu/ceepuq_viterbi.h"

#include <immintrin.h>
#include <numaif.h>
#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "kernels/cpu/ceepuq.h"

namespace xeno::ceepuq {

namespace {

constexpr int kMaxT = 2 * kT;  // a ring of two tiles

// Survivor layout. A survivor is the low 16 − K bits p of a label. K = 2, 4: the layout index is p (pred = s >> K:
// the predecessors of the 16·2^K states p = m·2^K + sym, m in a run of 16, are M[j·2^(16−2K) + m]). K = 3: the label
// keeps the 2-bit plane's window A' and the 1-bit plane's B' interleaved (ceepuq.h); the layout index is
// (B' & 127) << 6 | (A' & 63), in which the new state (Amid << 2 | a, Bmid << 1 | b) has the predecessors
// (jA << 4 | Amid, jB << 6 | Bmid): for one Bmid, 16 Amid values are a contiguous vector at every j, and the new
// states of one b are 64 consecutive floats (Amid, a).
inline uint32_t lay_of_p(int K, uint32_t p) {
  if (K != 3) return p;
  const uint32_t A6 = (p & 3) | ((p >> 3) & 15) << 2, B7 = ((p >> 2) & 1) | ((p >> 7) & 63) << 1;
  return B7 << 6 | A6;
}
inline uint32_t p_of_lay(int K, uint32_t n) {
  if (K != 3) return n;
  const uint32_t A6 = n & 63, B7 = n >> 6;
  return (A6 & 3) | (B7 & 1) << 2 | (A6 >> 2) << 3 | (B7 >> 1) << 7;
}

// Step geometry of K. A block = 16·2^K new states that share 2^K predecessor vectors; a state vector sv = (block, sb,
// si) holds the states at layout index block·BLK + sb·16·NI + lane·NI + si: si is interleaved lane-wise (KI bits of
// the symbol), sb selects one of the block's NB runs of 16·NI floats.
template <int K>
struct Geo {
  static constexpr int NP = 1 << (kL - K), NJ = 1 << K;
  static constexpr int KI = K == 3 ? 2 : K, NI = 1 << KI, NB = NJ / NI;
  static constexpr int BLK = 16 * NJ, NBLK = NP / BLK, NSV = NP / 16;
  static constexpr int ROW = NSV * K;  // u16 backpointer words per step
};
inline void sv_of_lay(int K, uint32_t n, uint32_t& sv, uint32_t& lane) {
  const uint32_t NJ = 1u << K, NI = K == 3 ? 4 : NJ, BLK = 16 * NJ;
  const uint32_t blk = n / BLK, w = n % BLK;
  sv = blk * NJ + (w / (16 * NI)) * NI + (w & (NI - 1));
  lane = (w / NI) & 15;
}
inline uint32_t lay_of_sv(int K, uint32_t sv, uint32_t lane) {
  const uint32_t NJ = 1u << K, NI = K == 3 ? 4 : NJ, BLK = 16 * NJ;
  const uint32_t blk = sv / NJ, r = sv % NJ;
  return blk * BLK + (r / NI) * 16 * NI + lane * NI + (r % NI);
}

struct Tab {
  float* c = nullptr;         // [65536]: (sv, j, lane) -> code value of label p_of_lay(lay_of_sv(sv, lane)) | j << (16−K)
  int32_t roff[1024] = {};    // [block·NJ + j]: layout index of the predecessor vector
  int16_t cb[1 << kL] = {};   // label codebook (traceback error)
  bool set = false;
  ~Tab() { free(c); }
};

void build_tab(int K, const int16_t* cb, Tab& tb) {
  const uint32_t NP = 1u << (kL - K), NJ = 1u << K, NSV = NP / 16;
  if (!tb.c) tb.c = (float*)aligned_alloc(64, sizeof(float) << kL);
  memcpy(tb.cb, cb, sizeof(tb.cb));
  for (uint32_t n = 0; n < NP; ++n)
    if (lay_of_p(K, p_of_lay(K, n)) != n) {
      fprintf(stderr, "ceepuq_viterbi: layout maps are not inverse (K=%d)\n", K);
      abort();
    }
  for (uint32_t sv = 0; sv < NSV; ++sv)
    for (uint32_t j = 0; j < NJ; ++j) {
      const uint32_t s0 = p_of_lay(K, lay_of_sv(K, sv, 0)) | j << (kL - K);
      const uint32_t r0 = lay_of_p(K, pred_state(s0, K));
      int32_t& ro = tb.roff[(sv / NJ) * NJ + j];
      if (sv % NJ == 0) ro = (int32_t)r0;
      for (uint32_t lane = 0; lane < 16; ++lane) {
        const uint32_t s = p_of_lay(K, lay_of_sv(K, sv, lane)) | j << (kL - K);
        // the step's premise: the predecessors of a block are 2^K contiguous vectors, the same for all its states
        if (lay_of_p(K, pred_state(s, K)) != (uint32_t)ro + lane || (r0 & 15)) {
          fprintf(stderr, "ceepuq_viterbi: K=%d layout does not match pred_state\n", K);
          abort();
        }
        tb.c[((size_t)sv * NJ + j) * 16 + lane] = (float)cb[s];
      }
    }
  tb.set = true;
}

// 2^KI vectors v[0], v[stride], ... -> out[]: element (lane, i) at position lane·N + i of the concatenation.
alignas(64) const int32_t kZipLo[16] = {0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23};
alignas(64) const int32_t kZipHi[16] = {8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31};
template <int N>
__attribute__((always_inline)) inline void interleave(const __m512* v, int stride, __m512* out, __m512i zlo,
                                                      __m512i zhi) {
  if constexpr (N == 1) {
    out[0] = v[0];
  } else {
    __m512 a[N / 2], b[N / 2];
    interleave<N / 2>(v, 2 * stride, a, zlo, zhi);
    interleave<N / 2>(v + stride, 2 * stride, b, zlo, zhi);
#pragma GCC unroll 8
    for (int k = 0; k < N / 2; ++k) {
      out[2 * k] = _mm512_permutex2var_ps(a[k], zlo, b[k]);
      out[2 * k + 1] = _mm512_permutex2var_ps(a[k], zhi, b[k]);
    }
  }
}

// min over j of e[0..NJ) and, BP, the index of the lowest j that attains it (viterbi_ref: j ascending, strict <) as K
// mask words bp[l] = bit l of that j over the 16 lanes. A tree of mins (node = min of its two children); the winner
// leaves a node through its even child iff that child equals the minimum (ties keep the lower j), so bit l is
// (even child at level l of the winner's node != best), the even children picked by the bits already known.
// Written out per K: GCC keeps the generic loops as loops over stack arrays.
#define XMIN(a, b) _mm512_min_ps(a, b)
#define XSEL(k, a, b) _mm512_mask_blend_ps(k, a, b)
#define XNEQ(a, b) _mm512_cmp_ps_mask(a, b, _CMP_NEQ_UQ)
template <bool BP>
__attribute__((always_inline)) inline __m512 select2(const __m512* e, uint16_t* bp) {
  const __m512 a0 = XMIN(e[0], e[1]), a1 = XMIN(e[2], e[3]), best = XMIN(a0, a1);
  if constexpr (BP) {
    const __mmask16 k1 = XNEQ(a0, best);
    const __mmask16 k0 = XNEQ(XSEL(k1, e[0], e[2]), best);
    bp[0] = (uint16_t)k0, bp[1] = (uint16_t)k1;
  }
  return best;
}
template <bool BP>
__attribute__((always_inline)) inline __m512 select3(const __m512* e, uint16_t* bp) {
  const __m512 a0 = XMIN(e[0], e[1]), a1 = XMIN(e[2], e[3]), a2 = XMIN(e[4], e[5]), a3 = XMIN(e[6], e[7]);
  const __m512 b0 = XMIN(a0, a1), b1 = XMIN(a2, a3), best = XMIN(b0, b1);
  if constexpr (BP) {
    const __mmask16 k2 = XNEQ(b0, best);
    const __mmask16 k1 = XNEQ(XSEL(k2, a0, a2), best);
    const __mmask16 k0 = XNEQ(XSEL(k2, XSEL(k1, e[0], e[2]), XSEL(k1, e[4], e[6])), best);
    bp[0] = (uint16_t)k0, bp[1] = (uint16_t)k1, bp[2] = (uint16_t)k2;
  }
  return best;
}
template <bool BP>
__attribute__((always_inline)) inline __m512 select4(const __m512* e, uint16_t* bp) {
  const __m512 a0 = XMIN(e[0], e[1]), a1 = XMIN(e[2], e[3]), a2 = XMIN(e[4], e[5]), a3 = XMIN(e[6], e[7]);
  const __m512 a4 = XMIN(e[8], e[9]), a5 = XMIN(e[10], e[11]), a6 = XMIN(e[12], e[13]), a7 = XMIN(e[14], e[15]);
  const __m512 b0 = XMIN(a0, a1), b1 = XMIN(a2, a3), b2 = XMIN(a4, a5), b3 = XMIN(a6, a7);
  const __m512 c0 = XMIN(b0, b1), c1 = XMIN(b2, b3), best = XMIN(c0, c1);
  if constexpr (BP) {
    const __mmask16 k3 = XNEQ(c0, best);
    const __mmask16 k2 = XNEQ(XSEL(k3, b0, b2), best);
    const __mmask16 k1 = XNEQ(XSEL(k3, XSEL(k2, a0, a2), XSEL(k2, a4, a6)), best);
    const __m512 w0 = XSEL(k2, XSEL(k1, e[0], e[2]), XSEL(k1, e[4], e[6]));
    const __m512 w1 = XSEL(k2, XSEL(k1, e[8], e[10]), XSEL(k1, e[12], e[14]));
    const __mmask16 k0 = XNEQ(XSEL(k3, w0, w1), best);
    bp[0] = (uint16_t)k0, bp[1] = (uint16_t)k1, bp[2] = (uint16_t)k2, bp[3] = (uint16_t)k3;
  }
  return best;
}
#undef XMIN
#undef XSEL
#undef XNEQ
template <int K, bool BP>
__attribute__((always_inline)) inline __m512 select(const __m512* e, uint16_t* bp) {
  if constexpr (K == 2) return select2<BP>(e, bp);
  else if constexpr (K == 3) return select3<BP>(e, bp);
  else return select4<BP>(e, bp);
}

template <int K, bool BP>
__attribute__((noinline)) void step(const Tab& tb, const float* Mo, float* Mn, float xt, uint16_t* bp) {
  using G = Geo<K>;
  const __m512 x = _mm512_set1_ps(xt);
  const __m512i zlo = _mm512_load_si512(kZipLo), zhi = _mm512_load_si512(kZipHi);
  const float* c = tb.c;
  const int32_t* ro = tb.roff;
  for (int blk = 0; blk < G::NBLK; ++blk, ro += G::NJ) {
    __m512 m[G::NJ];
#pragma GCC unroll 16
    for (int j = 0; j < G::NJ; ++j) m[j] = _mm512_load_ps(Mo + ro[j]);
#pragma GCC unroll 2
    for (int sb = 0; sb < G::NB; ++sb) {
      __m512 v[G::NI], o[G::NI];
#pragma GCC unroll 16
      for (int si = 0; si < G::NI; ++si) {
        __m512 e[G::NJ];
#pragma GCC unroll 16
        for (int j = 0; j < G::NJ; ++j) {
          const __m512 d = _mm512_sub_ps(x, _mm512_load_ps(c + 16 * j));  // (x − c)^2 = (c − x)^2 exactly
          e[j] = _mm512_fmadd_ps(d, d, m[j]);
        }
        c += 16 * G::NJ;
        v[si] = select<K, BP>(e, bp);
        if constexpr (BP) bp += K;
      }
      interleave<G::NI>(v, 1, o, zlo, zhi);
#pragma GCC unroll 16
      for (int i = 0; i < G::NI; ++i) _mm512_store_ps(Mn + 16 * i, o[i]);
      Mn += 16 * G::NI;
    }
  }
}

struct Scratch {
  float* M[2];
  uint16_t* bp;
  Scratch() {
    M[0] = (float*)aligned_alloc(64, sizeof(float) << (kL - kMinK));
    M[1] = (float*)aligned_alloc(64, sizeof(float) << (kL - kMinK));
    bp = (uint16_t*)aligned_alloc(64, (size_t)kMaxT * Geo<2>::ROW * sizeof(uint16_t));  // K = 2 has the widest rows
    memset(M[0], 0, sizeof(float) << (kL - kMinK));
    memset(M[1], 0, sizeof(float) << (kL - kMinK));
    memset(bp, 0, (size_t)kMaxT * Geo<2>::ROW * sizeof(uint16_t));
  }
  ~Scratch() {
    free(M[0]);
    free(M[1]);
    free(bp);
  }
};

// Steps 0..T-1 on x read rotated by rot; init_lay < 0: free start, else M_{-1} = 0 only there. Backpointers of the
// steps [bp_lo, bp_hi) -> s.bp rows. The final metrics are in s.M[0].
template <int K>
void forward(const Tab& tb, const float* x, int T, int rot, int init_lay, int bp_lo, int bp_hi, Scratch& s) {
  using G = Geo<K>;
  float *Mo = s.M[0], *Mn = s.M[1];
  if (init_lay < 0) {
    memset(Mo, 0, sizeof(float) * G::NP);
  } else {
    for (int p = 0; p < G::NP; ++p) Mo[p] = 1e30f;
    Mo[init_lay] = 0.f;
  }
  for (int t = 0; t < T; ++t) {
    const float xt = x[(t + rot) & (T - 1)];
    if (t >= bp_lo && t < bp_hi) step<K, true>(tb, Mo, Mn, xt, s.bp + (size_t)t * G::ROW);
    else step<K, false>(tb, Mo, Mn, xt, nullptr);
    std::swap(Mo, Mn);
  }
  if (Mo != s.M[0]) std::swap(s.M[0], s.M[1]);
}

// The label survivor p with the least metric, the lowest p on ties.
template <int K>
uint32_t argmin_p(const float* M) {
  using G = Geo<K>;
  __m512 mn = _mm512_load_ps(M);
  for (int n = 16; n < G::NP; n += 16) mn = _mm512_min_ps(mn, _mm512_load_ps(M + n));
  const __m512 v = _mm512_set1_ps(_mm512_reduce_min_ps(mn));
  uint32_t best = ~0u;
  for (int n = 0; n < G::NP; n += 16) {
    uint32_t k = _mm512_cmp_ps_mask(_mm512_load_ps(M + n), v, _CMP_EQ_OQ);
    for (; k; k &= k - 1) best = std::min(best, p_of_lay(K, (uint32_t)n + (uint32_t)__builtin_ctz(k)));
  }
  return best;
}

template <int K>
void encode_ring(const Tab& tb, const float* x, int T, bool tailbite, uint16_t* states, float* err, Scratch& s) {
  using G = Geo<K>;
  const auto J = [&](int t, uint32_t p) -> uint32_t {  // backpointer of survivor p at step t
    uint32_t sv, lane;
    sv_of_lay(K, lay_of_p(K, p), sv, lane);
    const uint16_t* w = s.bp + (size_t)t * G::ROW + (size_t)sv * K;
    uint32_t j = 0;
    for (int l = 0; l < K; ++l) j |= ((w[l] >> lane) & 1u) << l;
    return j;
  };
  uint32_t st;
  if (tailbite) {
    // pass 1: free Viterbi on the ring rotated by T/2; its state at rotated step T/2 − 1 (original T − 1) is the junction
    forward<K>(tb, x, T, T / 2, -1, T / 2 - 1, T, s);
    const uint32_t p = argmin_p<K>(s.M[0]);
    st = p + (J(T - 1, p) << (kL - K));
    for (int t = T - 1; t > T / 2 - 1; --t) {
      const uint32_t q = pred_state(st, K);
      st = q + (J(t - 1, q) << (kL - K));
    }
    // pass 2: from the junction's survivor, forced to end in the junction
    forward<K>(tb, x, T, 0, (int)lay_of_p(K, st & (G::NP - 1)), 0, T - 1, s);
  } else {
    forward<K>(tb, x, T, 0, -1, 0, T, s);
    const uint32_t p = argmin_p<K>(s.M[0]);
    st = p + (J(T - 1, p) << (kL - K));
  }
  float e = 0.f;
  for (int t = T - 1; t >= 0; --t) {
    states[t] = (uint16_t)st;
    const float d = (float)tb.cb[st] - x[t];
    e = __builtin_fmaf(d, d, e);
    if (t) {
      const uint32_t q = pred_state(st, K);
      st = q + (J(t - 1, q) << (kL - K));
    }
  }
  *err = e;
}

void encode_ring_k(int K, const Tab& tb, const float* x, int T, bool tailbite, uint16_t* states, float* err,
                   Scratch& s) {
  switch (K) {
    case 2: encode_ring<2>(tb, x, T, tailbite, states, err, s); break;
    case 3: encode_ring<3>(tb, x, T, tailbite, states, err, s); break;
    case 4: encode_ring<4>(tb, x, T, tailbite, states, err, s); break;
    default: fprintf(stderr, "ceepuq_viterbi: unsupported K=%d\n", K); abort();
  }
}

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// The first hardware thread of every core the process may run on, `want` of them: the cores left out are the first
// ones of each package in turn (the unpinned threads of the process find room there).
std::vector<int> pick_cores(int want) {
  cpu_set_t aff;
  CPU_ZERO(&aff);
  sched_getaffinity(0, sizeof(aff), &aff);
  std::map<int, std::vector<int>> pkg;  // package -> cpus (one per core)
  for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
    if (!CPU_ISSET(cpu, &aff)) continue;
    char path[128];
    int first = -1, pk = 0;
    snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", cpu);
    if (FILE* f = fopen(path, "r")) {
      if (fscanf(f, "%d", &first) != 1) first = -1;
      fclose(f);
    }
    if (first != cpu) continue;
    snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/physical_package_id", cpu);
    if (FILE* f = fopen(path, "r")) {
      if (fscanf(f, "%d", &pk) != 1) pk = 0;
      fclose(f);
    }
    pkg[pk].push_back(cpu);
  }
  size_t total = 0;
  for (auto& [k, v] : pkg) total += v.size();
  std::vector<int> out;
  if (!total) return out;
  size_t drop = total > (size_t)want ? total - (size_t)want : 0;
  std::map<int, size_t> skip;
  while (drop) {
    bool any = false;
    for (auto& [k, v] : pkg)
      if (drop && skip[k] < v.size()) ++skip[k], --drop, any = true;
    if (!any) break;
  }
  for (auto& [k, v] : pkg)
    for (size_t i = skip[k]; i < v.size(); ++i) out.push_back(v[i]);
  return out;
}

struct Job {
  const float* x;
  int n, K, T;
  bool tailbite;
  uint16_t* states;
  float* err;
  double t0 = 0;
  std::atomic<int> next{0}, left{0};
  std::atomic<double> t_end{0};
};

}  // namespace

struct ViterbiCpu::Impl {
  Tab tab[kMaxK + 1];
  std::vector<std::thread> th;
  std::mutex mu;
  std::condition_variable cv, cv_done;
  std::shared_ptr<Job> job;
  uint64_t gen = 0;
  bool stop = false;
  std::unique_ptr<Scratch> own;  // threads = 0

  void run(Job& j, Scratch& s) {
    for (int i; (i = j.next.fetch_add(1, std::memory_order_relaxed)) < j.n;) {
      encode_ring_k(j.K, tab[j.K], j.x + (size_t)i * j.T, j.T, j.tailbite, j.states + (size_t)i * j.T, j.err + i, s);
      if (j.left.fetch_sub(1) == 1) {
        j.t_end.store(now());
        std::lock_guard<std::mutex> lk(mu);
        cv_done.notify_all();
      }
    }
  }

  void worker(int cpu) {
    if (cpu >= 0) {
      cpu_set_t set;
      CPU_ZERO(&set);
      CPU_SET(cpu, &set);
      pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    }
    // the scratch on this core's own node whatever the process policy is (numactl --interleave in the pipelines)
    set_mempolicy(MPOL_PREFERRED, nullptr, 0);
    Scratch s;
    uint64_t seen = 0;
    for (;;) {
      std::shared_ptr<Job> j;
      {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return stop || gen != seen; });
        if (stop) return;
        seen = gen;
        j = job;
      }
      if (j) run(*j, s);
    }
  }
};

bool ViterbiCpu::supported() { return __builtin_cpu_supports("avx512f"); }

ViterbiCpu::ViterbiCpu(int threads) : p_(new Impl) {
  if (!supported()) {
    fprintf(stderr, "ceepuq_viterbi: needs AVX-512\n");
    abort();
  }
  if (threads <= 0) {
    p_->own = std::make_unique<Scratch>();
    return;
  }
  const std::vector<int> cores = pick_cores(threads);
  for (int i = 0; i < threads; ++i)
    p_->th.emplace_back([this, cpu = cores.empty() ? -1 : cores[i % cores.size()]] { p_->worker(cpu); });
}

ViterbiCpu::~ViterbiCpu() {
  {
    std::lock_guard<std::mutex> lk(p_->mu);
    p_->stop = true;
  }
  p_->cv.notify_all();
  for (auto& t : p_->th) t.join();
  delete p_;
}

int ViterbiCpu::threads() const { return (int)p_->th.size(); }

void ViterbiCpu::set_codebook(int K, const int16_t* cb) {
  if (K < kMinK || K > kMaxK) {
    fprintf(stderr, "ceepuq_viterbi: unsupported K=%d\n", K);
    abort();
  }
  build_tab(K, cb, p_->tab[K]);
}

void ViterbiCpu::start(const float* x, int n_rings, int K, bool tailbite, uint16_t* states, float* err, int ring) {
  if (K < kMinK || K > kMaxK || !p_->tab[K].set || ring < 1 || ring * kT > kMaxT) {
    fprintf(stderr, "ceepuq_viterbi: K=%d ring=%d: no codebook / unsupported\n", K, ring);
    abort();
  }
  auto j = std::make_shared<Job>();
  j->x = x, j->n = n_rings, j->K = K, j->T = kT * ring, j->tailbite = tailbite, j->states = states, j->err = err;
  j->left.store(n_rings);
  j->t0 = now();
  j->t_end.store(j->t0);
  if (p_->th.empty()) {
    p_->job = j;
    if (n_rings > 0) p_->run(*j, *p_->own);
    return;
  }
  {
    std::lock_guard<std::mutex> lk(p_->mu);
    p_->job = j;
    ++p_->gen;
  }
  p_->cv.notify_all();
}

double ViterbiCpu::wait() {
  std::shared_ptr<Job> j;
  {
    std::unique_lock<std::mutex> lk(p_->mu);
    j = p_->job;
    if (!j) return 0;
    p_->cv_done.wait(lk, [&] { return j->left.load() <= 0; });
    p_->job.reset();
  }
  return j->t_end.load() - j->t0;
}

}  // namespace xeno::ceepuq
