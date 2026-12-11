// GpuMoe::Impl: the device buffers, step graphs, streamed-expert staging and driver state, and the functions the
// host-code files of GpuMoe share (gpu_moe*.cu). Kernels are launched only from the file that includes their header:
// a kernel's attributes and a __constant__'s values belong to one translation unit.
#pragma once
#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

#include "kernels/cuda/cuda_check.h"
#include "kernels/cuda/gpu_moe.h"
#include "kernels/cuda/gpu_moe_types.cuh"

namespace xeno {

namespace moe_cuda {
constexpr int kBigTile = 512;                 // token rows per GEMM tile of the large-M path
constexpr size_t kBlasWs = size_t(32) << 20;  // cuBLAS workspace (NVIDIA recommends 32 MiB for Hopper, 4 MiB before)
// A step graph's job slots per token group: the smallest class that holds the step's largest group (the blocks of the
// slots beyond a group's jobs only exit, but each one is scheduled)
constexpr int kJobClasses = 4;
constexpr int kJobClass[kJobClasses] = {8, 16, 32, kMaxJobs};
inline int job_class(int njobs) {
  int b = 0;
  while (b + 1 < kJobClasses && njobs > kJobClass[b]) ++b;
  return b;
}
// The device buffers of the decode kernels hold kMaxJobs job slots; the kernels' job 0 is slot j0. A step in two
// parts runs its first part (one job) in the last slot, the second part's jobs from slot 0.
constexpr int kPreJob = kMaxJobs - 1;
constexpr int kWhole = 0, kPre = 1, kRest = 2;  // what a job enqueues: a whole submit, or a part of a two-part step
}  // namespace moe_cuda

struct GpuMoe::Impl {
  Config c;
  int dev = 0;
  cudaDeviceProp prop{};
  cudaStream_t stream = nullptr;
  // resident experts: jobs[eidx[layer·n_slots + slot]] (-1 = not resident). A flat index, not a map: submit looks up
  // every job's expert, and with the caches cold from the weight stream a tree walk costs microseconds per decode step
  std::vector<int32_t> eidx;
  std::vector<moe_cuda::Job> ejobs;  // weights + format (tok fields unused)
  std::vector<int> maxtok;           // per token group, reused by submit
  const moe_cuda::Job* expert(int layer, int slot) const {
    const size_t k = (size_t)layer * c.n_slots + slot;
    return k < eidx.size() && eidx[k] >= 0 ? &ejobs[eidx[k]] : nullptr;
  }
  std::vector<void*> allocs;
  size_t bytes = 0;
  // staging: [Params x ngroups][x]
  uint8_t* h_stage = nullptr;
  // A step's staging (one token group: its Params, its rows) is a buffer of its own, mapped for the device: the step
  // graphs read it there (stage_in). v_stage / v_stage2: h_step / h_stage2 (the second part's Params) as the device
  // sees them. The submits of more groups keep h_stage, which is not mapped (a prefill is slower with it mapped).
  uint8_t* h_step = nullptr;
  size_t step_bytes = 0;  // h_step's
  uint8_t *v_stage = nullptr, *v_stage2 = nullptr;
  uint8_t* d_stage = nullptr;
  float* d_part = nullptr;
  float* d_h = nullptr;
  // Config::gguf: d_ypart, d_h and d_part are one block. Its first spare_cap bytes (d_part's as far as d_ysh) are idle
  // in a prefill submit without GEMV-path jobs: more room for streamed panels (stage_at) until a job writes there.
  uint8_t* d_spare = nullptr;
  size_t spare_cap = 0;
  block_q8_1* d_xq = nullptr;  // Config::gguf: the input rows as q8_1 (both parts of a split step read them)
  block_q8_1* d_hq[2] = {nullptr, nullptr};  // and the h rows (per stream: the quantiser covers every job slot)
  float* d_ypart = nullptr;
  size_t ypart_rows = 0;
  float* h_y = nullptr;   // mapped pinned
  float* d_y = nullptr;   // device alias of h_y
  float* h_y2 = nullptr;  // add_mirror: the caller's memory, registered + mapped; d_y2 its device alias
  float* d_y2 = nullptr;
  bool mirrored = false;  // the last submit wrote h_y2 (set by enqueue, read after ready())
  volatile unsigned int* h_flag = nullptr;
  unsigned int* d_flag = nullptr;
  unsigned int* d_counter = nullptr;  // moe_combine's finished-block counter (zero between launches)
  unsigned int* d_upcnt = nullptr;  // the up kernels' tickets: decode [kMaxJobs][column blocks], prefill [kFlatMax][..]
  unsigned int seq = 0;
  bool pending = false;
  // CUDA graphs for decode / verify submits (T = 1..kMaxExactTok: one or two token groups): one cudaGraphLaunch
  // instead of a memcpy and 5 launches per group
  cudaGraphExec_t graph[moe_cuda::kJobClasses][kMaxExactTok + 1] = {};  // [job class (of the step's largest group)][T]
  // a step in two parts (submit_pre, then submit): the first part's graph, and the second's like `graph`
  cudaGraphExec_t graph_pre[kMaxExactTok + 1] = {}, graph_rest[moe_cuda::kJobClasses][kMaxExactTok + 1] = {};
  // The second part runs beside the first, on its own stream and its own copy of the Params; it reads the rows the
  // first part staged and quantised (the same rows: submit checks it) once ev_rows is reached, and its combine waits
  // for the first part (ev_pre: recorded behind the first part's work). Group g's first-part job is in slot
  // kPreJob - g.
  uint8_t *h_stage2 = nullptr, *d_stage2 = nullptr;
  cudaStream_t stream2 = nullptr;
  cudaEvent_t ev_pre = nullptr, ev_rows = nullptr;
  int pre_layer = -1, pre_slot = 0, pre_T = 0;  // the first part in flight (pre_layer < 0: none)
  const float* pre_x = nullptr;
  bool use_graphs = true;  // Config::graphs
  bool graphs_new = true;  // false once a graph did not fit in device memory
  bool big_ok = false;     // the large-M path (GpuMoe::kBigTok) is set up
  cublasHandle_t blas = nullptr;
  __nv_bfloat16 *b_w13 = nullptr, *b_w2 = nullptr, *b_x = nullptr, *b_h = nullptr;
  float *b_gu = nullptr, *b_y = nullptr, *b_sum = nullptr;
  int* b_tok = nullptr;   // device token lists of the big experts (+ weights after them)
  int* h_btok = nullptr;  // pinned staging
  size_t big_cap = 0;     // entries of b_tok / h_btok (tokens; weights follow)
  void* big_mem = nullptr;
  // ---- streamed experts (set_ceepuq / set_panel_stream, submit with a stream list)
  bool ceepuq_ok = false;
  uint8_t* d_gf = nullptr;         // GF(2^8) log [256] and exp [510] tables (kGfBytes)
  std::vector<float*> d_sh, d_si;  // per layer signs (device; null: no CEEPUQ experts)
  uint8_t* d_rstage = nullptr;     // node slices (CEEPUQ, F4I) or GGUF panels (panel_ok) of the streamed experts
  // the exact CEEPUQ path (ceepuq_exact_expert): a submit's x' rows [max_tokens][dim] and scales [max_tokens][dim /
  // 128], the row scales (w1, w3, w2) and column-block scales of the expert being computed, a test's token / weight
  // lists
  bool ceepuq_s256 = false;
  float ceepuq_tscale = 0.f;
  int nsm = 1;  // the device's SMs (k_xmm's tile choice)
  int8_t* d_tq = nullptr;
  float *d_tqs = nullptr, *d_trs = nullptr, *d_tcs = nullptr, *d_twt = nullptr;
  // the exact F4 path (f4_mats / f4_tile; allocated with the large-M path): a submit's int8 x rows [max_tokens][dim]
  // and their s / 2 [max_tokens][dim / 32], the plain-scale strips (w1, w3, w2) and their e8m0 bytes (rows: d_trs)
  int8_t* d_fq = nullptr;
  float* d_fqs = nullptr;
  uint8_t *d_ffw = nullptr, *d_ffe = nullptr;
  int* d_ttok = nullptr;
  float* h_xrows = nullptr;  // set_exact_rows: the exactly computed streamed experts' rows (registered host memory)
  // y' tiles of the exact path, alternating: the down GEMM writes one while ystream copies the other to the host
  float* d_ty[2] = {nullptr, nullptr};
  cudaEvent_t ev_ty[2] = {}, ev_tyc[2] = {};  // the tile written (stream) / copied (ystream)
  unsigned ty_n = 0;
  cudaStream_t ystream = nullptr;
  size_t xrows_cap = 0;
  volatile unsigned int* h_xflag = nullptr;  // the submit whose rows are there (mapped, the line after h_flag)
  unsigned int* d_xflag = nullptr;
  bool panel_ok = false;  // set_panel_stream
  size_t rstage_cap = 0;
  // Prefill reuse between submits (the pipelined prefill's two micro-chunks submit each layer back to back).
  // b_w13 / b_w2 hold the bf16 weights of (bw_layer, bw_slot) (bw_layer < 0: none).
  int bw_layer = -1, bw_slot = -1;
  // d_rstage holds the panels / records of the experts streamed last, each in [off, off + bytes) (layer < 0: a free
  // entry). Offsets from rstage_cap on are in d_spare (no entry lies across).
  // pos: the place of the expert in the submit being planned (-1: not in it), tok: its rows when it was last used.
  // ev_load[i] is recorded behind entry i's upload, ev_free[i] behind the last decode that read it; the uploads go
  // to cstream, ahead of the decodes.
  struct REnt {
    int layer = -1, slot = -1, pos = -1, tok = 0;
    size_t off = 0, bytes = 0;
  };
  static constexpr int kREnt = 16;
  REnt rent[kREnt];
  cudaEvent_t ev_load[kREnt] = {}, ev_free[kREnt] = {};
  cudaStream_t cstream = nullptr;
  cudaEvent_t ev_x = nullptr;  // behind a multi-group submit's uploads of its staging
  void rstage_clear() {
    for (REnt& e : rent) e.layer = -1;
  }
  uint8_t* stage_at(size_t off) const { return off < rstage_cap ? d_rstage + off : d_spare + (off - rstage_cap); }
  // the block's buffers are about to be written: the panels there are gone
  void spare_clear() {
    for (REnt& e : rent)
      if (e.off >= rstage_cap) e.layer = -1;
  }
  // the large-M path's sums of one expert for up to ysh_rows rows: what a prefill submit leaves free of d_part (GGUF)
  // or of d_ypart, whose starts it uses
  float* d_ysh = nullptr;
  size_t ysh_rows = 0;
  std::vector<GpuMoe::ReuseStats> rstats;  // Config::reuse_stats
  std::vector<GpuMoe::StreamExpert> sx;    // the stream list of the submit being enqueued
  std::vector<void*> rec_regs;
  // pin / unpin: registered host ranges, page-aligned and disjoint, each with the number of pins holding it (records
  // of neighbouring experts share pages: a pin registers the gaps between the ranges already there)
  struct PinR {
    uintptr_t end;
    int refs;
  };
  std::map<uintptr_t, PinR> pins;
  std::mutex pin_mu;
  size_t pin_bytes = 0;
  // the first range that ends after a (pin_mu held)
  std::map<uintptr_t, PinR>::iterator pin_at(uintptr_t a) {
    auto it = pins.upper_bound(a);
    if (it != pins.begin() && std::prev(it)->second.end > a) --it;
    return it;
  }
  void pin_unref(uintptr_t k);  // (pin_mu held; nothing in flight reads the range)
  // a host → device copy of [src, src + n) in pieces that each lie in one pinned range (else one pageable copy)
  void copy_in(uint8_t* dst, const uint8_t* src, size_t n, cudaStream_t st) {
    std::lock_guard<std::mutex> lk(pin_mu);
    uintptr_t a = (uintptr_t)src;
    const uintptr_t e = a + n;
    for (auto it = pin_at(a); a < e && it != pins.end() && it->first <= a; ++it) {
      const uintptr_t b = std::min(e, it->second.end);
      XENO_CUDA_CHECK(cudaMemcpyAsync(dst + (a - (uintptr_t)src), (const void*)a, b - a, cudaMemcpyHostToDevice, st));
      a = b;
    }
    if (a < e)
      XENO_CUDA_CHECK(cudaMemcpyAsync(dst + (a - (uintptr_t)src), (const void*)a, e - a, cudaMemcpyHostToDevice, st));
  }
  // registered input ranges (register_input: the pipelined prefill's two streams, the decode steps' buffer sets);
  // reg_own: registered here (not by another user of the same memory, e.g. GpuAttn); reg_dv: the range as the device
  // sees it (null: not mapped)
  static constexpr int kRegMax = 4;
  const uint8_t *reg_lo[kRegMax] = {}, *reg_hi[kRegMax] = {};
  const uint8_t* reg_dv[kRegMax] = {};
  bool reg_own[kRegMax] = {};
  int reg_of(const void* x, size_t b) const {
    for (int i = 0; i < kRegMax; ++i)
      if (reg_lo[i] && (const uint8_t*)x >= reg_lo[i] && (const uint8_t*)x + b <= reg_hi[i]) return i;
    return -1;
  }
  bool registered(const void* x, size_t b) const { return reg_of(x, b) >= 0; }
  const uint8_t* dev_view(const void* x, size_t b) const {  // x in a registered, mapped range: its device address
    const int i = reg_of(x, b);
    return i >= 0 && reg_dv[i] ? reg_dv[i] + ((const uint8_t*)x - reg_lo[i]) : nullptr;
  }
  // The stage_in node of each step graph that stages rows, with its arguments: a step whose rows are in registered
  // mapped memory has the graph read them there (stage_rows), else from h_step.
  struct StageNode {
    cudaGraph_t g = nullptr;  // (the node belongs to it)
    cudaGraphNode_t node = nullptr;
    dim3 grid, block;
    const uint4* src = nullptr;
    const uint4* xs = nullptr;
    uint4* dst = nullptr;
    int n0 = 0, o1 = 0, n1 = 0, o2 = 0, n2 = 0;
    // stage_quant (a GGUF step): the rows quantised from xs in the blocks after the first nb
    bool quant = false;
    block_q8_1* q = nullptr;
    int nb = 0, K = 0, nq = 0;
  };
  std::map<cudaGraphExec_t, StageNode> stage_nodes;
  std::vector<uint64_t> jmask;  // [group][slot word]: the slots of a group's jobs (build_params)
  std::vector<int> jrank;       // [group][slot word]: the group's jobs in the words before
  // a multi-group GGUF submit's expert-major jobs (build_ejobs): staged in h_ej, read at d_part's start (the other
  // formats' batch up partials' place; GGUF submits make none); ej_rows: the rows h_ej holds
  uint8_t* h_ej = nullptr;
  size_t ej_rows = 0;
  std::vector<int> e_at;
  std::vector<uint8_t> e_seen;
  // ---- the driver thread: the caller hands over a copy of the job and returns. Prefill submits always go there
  // (they are many API calls); a spinning driver takes decode submits too — a decode-step graph launch is slow on the
  // routing thread, whose caches are cold from the weight stream — and the driver spins between jobs (pause loop, then
  // sleeps after ~2 ms without work) so the handoff stays cheap.
  std::thread drv;
  std::mutex mu;
  std::condition_variable cv;
  std::atomic<bool> stop{false};
  bool drv_spin = false;              // set from Config::decode_driver
  std::atomic<unsigned> jseq{0};      // sequence number of the job handed over
  std::atomic<int> drv_asleep{0};     // driver blocked on cv: the producer must notify
  std::atomic<unsigned> enq_done{0};  // last sequence number fully enqueued
  std::atomic<unsigned> tail_req{0};  // two-part steps that ended with their first part: Config::tail is owed
  unsigned tail_seen = 0;
  int jl = 0, jT = 0, jkind = 0;  // jkind: kWhole / kPre / kRest
  const float* jx = nullptr;
  // the assignment list of the job with sequence number s: set s & 1 (a submit fills the next job's set while the
  // driver may still read the one before)
  std::vector<int32_t> jtok[2], jslot[2];
  std::vector<float> jwt[2];
  int jn[2] = {0, 0};
  int job_list(unsigned s, int n) {  // set s & 1, room for n entries
    const int b = (int)(s & 1);
    if ((int)jtok[b].size() < n) jtok[b].resize(n), jslot[b].resize(n), jwt[b].resize(n);
    return b;
  }
  void driver_main();
};

namespace moe_cuda {
// ---- gpu_moe_step.cu: decode / verify steps
// Every step graph, each launched once without work (the constructor: see there).
void make_step_graphs(GpuMoe::Impl& p);
// The Params of a submit's token groups (PP [ceil(T / kMaxTok)]) and p.maxtok.
void build_params(GpuMoe::Impl& p, Params* PP, int layer, int T, const int32_t* tok, const int32_t* slot,
                  const float* wt, int n, unsigned seq);
// A whole submit of at most kMaxExactTok rows; the two parts of a two-part step.
void enqueue_step(GpuMoe::Impl& p, int layer, const float* x, int T, const int32_t* tok, const int32_t* slot,
                  const float* wt, int n, unsigned seq);
void enqueue_pre(GpuMoe::Impl& p, int layer, const float* x, int T, const int32_t* tok, const int32_t* slot,
                 const float* wt, int n, unsigned seq);
void enqueue_rest(GpuMoe::Impl& p, int layer, const float* x, int T, const int32_t* tok, const int32_t* slot,
                  const float* wt, int n, unsigned seq);

// ---- gpu_moe_prefill.cu: submits of more than kMaxExactTok rows (prefill chunks)
void enqueue_prefill(GpuMoe::Impl& p, int layer, const float* x, int T, const int32_t* tok, const int32_t* slot,
                     const float* wt, int n, unsigned seq);

// ---- gpu_moe_stream.cu: streamed CEEPUQ / F4I experts and resident F4 experts computed as the CPU computes them
void init_exact_path(GpuMoe::Impl& p);  // kernel attributes, the SM count
// A streamed expert's three matrices from its slices at base (one after the other, 256-aligned: d_rstage entries)
void ceepuq_mats(GpuMoe::Impl& p, int layer, const GpuMoe::StreamExpert& e, const uint8_t* base, CeepuqMatD (&Mt)[3]);
void f4i_mats(GpuMoe::Impl& p, const GpuMoe::StreamExpert& e, const uint8_t* base, CeepuqMatD (&Mt)[3]);
// x' (CEEPUQ: p.d_tq / d_tqs) and int8 (F4I: p.d_fq / d_fqs) rows of a submit's rows dx
void ceepuq_exact_x(GpuMoe::Impl& p, int layer, const float* dx, int T, cudaStream_t st);
void f4_exact_x(GpuMoe::Impl& p, const float* dx, int T, cudaStream_t st);
// One streamed expert: its M rows of the submit (tok: rows of the exact x; wt: routing weights; device lists) → its
// down outputs [M][dim] at out (host memory), copied on ystream (CEEPUQ: rotated, y')
void ceepuq_exact_expert(GpuMoe::Impl& p, int layer, const CeepuqMatD (&Mt)[3], const int* tok, const float* wt, int M,
                         float* out, cudaStream_t st);
void f4i_exact_expert(GpuMoe::Impl& p, const CeepuqMatD (&Mt)[3], const int* tok, const float* wt, int M, float* out,
                      cudaStream_t st);
// An F4 expert's codes (F4I node slices, or PLAIN a resident expert's F4 panels) in b_w13 / b_w2 and their scale data,
// then tiles of at most kBigTile of its rows → y [M][dim] (device)
void f4_mats(GpuMoe::Impl& p, const CeepuqMatD (&Mt)[3], bool plain, cudaStream_t st, XmmMat (&X)[3]);
void f4_tile(GpuMoe::Impl& p, XmmMat (&X)[3], const int* tok, const float* wt, int M, float* y, cudaStream_t st);

}  // namespace moe_cuda

}  // namespace xeno
