// C ABI of the CEEPUQ encoder for the Python quantization recipe (recipe/ceepuq_quant.py, ctypes):
// the GPU Viterbi on device pointers handed over from torch, the trained tables, and the tile packer. Built into
// build/libceepuq_py.so (CMake target ceepuq_py).
#include "kernels/cpu/ceepuq.h"
#include "kernels/cpu/ceepuq_viterbi.h"
#include "kernels/cuda/ceepuq_enc.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

using namespace xeno;

namespace {

#define CKC(x)                                                                                        \
  do {                                                                                                \
    cudaError_t e_ = (x);                                                                             \
    if (e_ != cudaSuccess) {                                                                          \
      fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); \
      abort();                                                                                        \
    }                                                                                                 \
  } while (0)

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// The GPU encoder plus, opt-in ($CEEPUQ_CPU_THREADS = workers, or ceepuq_set_cpu), the host Viterbi on the idle cores
// (kernels/cpu/ceepuq_viterbi.h: the same states and err bit for bit, so a ring may go to either). Every ceepuq_encode call
// is split so that both finish together: the GPU takes whole rounds (one ring per SM), the cores the rest, from the
// measured seconds per GPU round and per round of the workers (per K and ring length, running averages).
struct Handle {
  TrellisEncoder enc;
  ceepuq::Tables tb;
  bool tables = false;
  std::unique_ptr<ceepuq::ViterbiCpu> cpu;
  int mode = 0;                        // 0: GPU only; 1: split; 2: host only (tests)
  int verbose = 0;
  float* hx = nullptr;                 // pinned: the host share's x, states, err
  uint16_t* hst = nullptr;
  float* herr = nullptr;
  size_t hcap = 0;                     // symbols
  double tg[5][3] = {}, tc[5][3] = {};  // [K][ring]: seconds per GPU round / per round of the workers
  uint64_t calls[5][3] = {}, rings_gpu = 0, rings_cpu = 0;
  double t_enc = 0, t_last = 0;        // seconds inside ceepuq_encode
  Handle(int max_tiles, int device) : enc(max_tiles, device) {}
  ~Handle() {
    cudaFreeHost(hx);
    cudaFreeHost(hst);
    cudaFreeHost(herr);
  }
  void set_cpu(int threads) {
    mode = threads > 0 ? 1 : threads < 0 ? 2 : 0;
    const int n = threads < 0 ? -threads : threads;
    if (!n || !ceepuq::ViterbiCpu::supported()) {
      mode = 0;
      return;
    }
    if (!cpu || cpu->threads() != n) {
      cpu = std::make_unique<ceepuq::ViterbiCpu>(n);
      if (tables)
        for (int K = ceepuq::kMinK; K <= ceepuq::kMaxK; ++K) cpu->set_codebook(K, tb.cb[K].data());
    }
  }
  void host_reserve(size_t symbols) {
    if (symbols <= hcap) return;
    cudaFreeHost(hx);
    cudaFreeHost(hst);
    cudaFreeHost(herr);
    hcap = symbols + symbols / 4;
    CKC(cudaMallocHost(&hx, hcap * sizeof(float)));
    CKC(cudaMallocHost(&hst, hcap * sizeof(uint16_t)));
    CKC(cudaMallocHost(&herr, hcap / ceepuq::kT * sizeof(float)));
  }
};

// GPU rounds of nr rings: launches of max_r rings (a multiple of the round), each ceil(m / R) ring times.
int gpu_rounds(int nr, int max_r, int R) {
  int g = 0;
  for (int b = 0; b < nr; b += max_r) g += (std::min(nr - b, max_r) + R - 1) / R;
  return g;
}

}  // namespace

extern "C" {

void* ceepuq_create(int max_tiles, int device) {
  Handle* h = new Handle(max_tiles, device);
  if (const char* v = getenv("CEEPUQ_CPU_VERBOSE")) h->verbose = atoi(v);
  if (const char* v = getenv("CEEPUQ_CPU_THREADS")) h->set_cpu(atoi(v));
  return h;
}

void ceepuq_destroy(void* h) { delete (Handle*)h; }

// threads > 0: split every encode between the GPU and that many host workers; 0: GPU only; < 0: host only.
void ceepuq_set_cpu(void* hp, int threads) { ((Handle*)hp)->set_cpu(threads); }

// rings encoded on the GPU / on the host, seconds inside ceepuq_encode since ceepuq_create.
void ceepuq_stats(void* hp, uint64_t* gpu, uint64_t* cpu, double* seconds) {
  Handle* h = (Handle*)hp;
  *gpu = h->rings_gpu, *cpu = h->rings_cpu, *seconds = h->t_enc;
}

// Loads a tables file (recipe/tables/), uploads every K's state codebook. scales: float[5],
// scales[K] = table units -> N(0, 1) units.
void ceepuq_load_tables(void* hp, const char* path, float* scales) {
  Handle* h = (Handle*)hp;
  h->tb.load(path);
  h->tables = true;
  for (int K = ceepuq::kMinK; K <= ceepuq::kMaxK; ++K) {
    h->enc.set_codebook(K, h->tb.cb[K].data());
    if (h->cpu) h->cpu->set_codebook(K, h->tb.cb[K].data());
    scales[K] = h->tb.scale[K];
  }
}

// The 65536-entry state codebook of K (int16 code values per state label, ceepuq::state_codebook).
void ceepuq_codebook(void* hp, int K, int16_t* out) {
  Handle* h = (Handle*)hp;
  memcpy(out, h->tb.cb[K].data(), 2 << ceepuq::kL);
}

// 1: the tables' K = 3 values are s256 (ceepuq.h).
int ceepuq_s256(void* hp) { return ((Handle*)hp)->tb.s256; }

// d_x: [n][256] fp32 in table units (device), d_states [n][256] u16, d_err [n / ring] f32 (device). ring = 2: tiles
// (2i, 2i + 1) are one paired ring (ceepuq.h).
void ceepuq_encode(void* hp, const float* d_x, int n, int K, int tailbite, uint16_t* d_states, float* d_err, int ring) {
  Handle* h = (Handle*)hp;
  const double t_in = now();
  if (!h->mode || !h->cpu || ring < 1 || ring > 2 || n % ring || K < ceepuq::kMinK || K > ceepuq::kMaxK) {
    h->enc.encode_dev(d_x, n, K, tailbite != 0, d_states, d_err, ring);
    h->rings_gpu += n / (ring > 0 ? ring : 1);
    h->t_enc += now() - t_in;
    return;
  }
  const int nr = n / ring, T = ceepuq::kT * ring;
  const int W = h->cpu->threads(), R = h->enc.rings_per_round(), max_r = h->enc.max_rings(K, ring);
  double &tg = h->tg[K][ring], &tc = h->tc[K][ring];
  int n_gpu = nr;
  if (h->mode == 2) {
    n_gpu = 0;
  } else if (tg <= 0 || tc <= 0) {
    if (nr >= 2 * W) n_gpu = nr - W;  // one round of the workers: the first measurement
  } else {
    double best = 1e300;
    for (int g = 0;; ++g) {  // g whole GPU rounds (or all rings), the workers take the rest
      const int ng = std::min(nr, g * R), nc = nr - ng;
      const double t = std::max(gpu_rounds(ng, max_r, R) * tg, (nc + W - 1) / W * tc);
      if (t < best) best = t, n_gpu = ng;
      if (ng == nr) break;
    }
  }
  const int n_cpu = nr - n_gpu;
  if (n_cpu) {
    h->host_reserve((size_t)n_cpu * T);
    CKC(cudaMemcpy(h->hx, d_x + (size_t)n_gpu * T, (size_t)n_cpu * T * sizeof(float), cudaMemcpyDeviceToHost));
    h->cpu->start(h->hx, n_cpu, K, tailbite != 0, h->hst, h->herr, ring);
  }
  const double t0 = now();
  double t_gpu = 0, t_cpu = 0;
  if (n_gpu) {
    h->enc.encode_dev(d_x, n_gpu * ring, K, tailbite != 0, d_states, d_err, ring);  // synchronised
    t_gpu = now() - t0;
    const double v = t_gpu / gpu_rounds(n_gpu, max_r, R);
    tg = tg > 0 ? 0.75 * tg + 0.25 * v : v;
  }
  if (n_cpu) {
    t_cpu = h->cpu->wait();
    const double v = t_cpu / ((n_cpu + W - 1) / W);
    tc = tc > 0 ? 0.75 * tc + 0.25 * v : v;
    CKC(cudaMemcpy(d_states + (size_t)n_gpu * T, h->hst, (size_t)n_cpu * T * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CKC(cudaMemcpy(d_err + n_gpu, h->herr, (size_t)n_cpu * sizeof(float), cudaMemcpyHostToDevice));
  }
  h->rings_gpu += n_gpu, h->rings_cpu += n_cpu;
  const double t_out = now();
  h->t_enc += t_out - t_in;
  const uint64_t c = ++h->calls[K][ring];
  if (h->verbose && (c <= 4 || t_out - h->t_last > h->verbose)) {
    h->t_last = t_out;
    fprintf(stderr, "ceepuq_encode K=%d ring=%d: %d rings = GPU %d (%.1f ms, %.2f ms/round) + %d workers %d (%.1f ms, "
            "%.2f ms/round), call %.1f ms; total %.0f s in the encoder, host share %.1f %%\n",
            K, ring, nr, n_gpu, t_gpu * 1e3, tg * 1e3, W, n_cpu, t_cpu * 1e3, tc * 1e3, (t_out - t_in) * 1e3, h->t_enc,
            100.0 * h->rings_cpu / (double)(h->rings_cpu + h->rings_gpu));
  }
}

// Host: states [n][256] -> tile bytes [n][32 K] (pack_symbols).
void ceepuq_pack(const uint16_t* states, int64_t n, int K, uint8_t* out) {
  const size_t tb = ceepuq::tile_bytes(K);
  for (int64_t i = 0; i < n; ++i) ceepuq::pack_symbols(states + i * ceepuq::kT, K, (uint32_t*)(out + i * tb));
}

// Host: tile bytes -> states (round-trip checks). ring = 2: tiles (2i, 2i + 1) are paired rings.
void ceepuq_unpack(const uint8_t* in, int64_t n, int K, uint16_t* states, int ring) {
  const size_t tb = ceepuq::tile_bytes(K);
  for (int64_t i = 0; i < n; ++i) {
    const int64_t p = ring == 2 ? (i ^ 1) : i;
    ceepuq::unpack_states((const uint32_t*)(in + i * tb), K, states + i * ceepuq::kT, (const uint32_t*)(in + p * tb));
  }
}

// Host reference decoder (format definition, independent of the labels): tile bytes -> int16 codes in sequence order.
void ceepuq_decode_tiles(void* hp, const uint8_t* in, int64_t n, int K, int16_t* codes, int ring) {
  Handle* h = (Handle*)hp;
  const size_t tb = ceepuq::tile_bytes(K);
  for (int64_t i = 0; i < n; ++i) {
    const int64_t p = ring == 2 ? (i ^ 1) : i;
    ceepuq::decode_tile(in + i * tb, K, h->tb.table[K].data(), codes + i * ceepuq::kT, in + p * tb, h->tb.s256);
  }
}

}  // extern "C"
