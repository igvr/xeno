// GpuAttn::Impl: the device buffers, layer and conversation state, step graphs and driver state, and what the host-code
// files of GpuAttn share (gpu_attn*.cu). Every kernel is launched from gpu_attn_enqueue.cu, the one file that includes
// the kernel headers (a kernel's attributes and a __constant__'s values belong to one translation unit).
#pragma once
#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <map>
#include <mutex>
#include <thread>
#include <tuple>
#include <vector>

#include "core/trace.h"
#include "kernels/cuda/cuda_check.h"
#include "kernels/cuda/cuda_mem.h"
#include "kernels/cuda/gpu_attn.h"
#include "kernels/cuda/gpu_attn_types.cuh"

namespace xeno {

namespace attn_cuda {

struct DMat {
  uint8_t* d = nullptr;
  int N = 0, K = 0;
  int wf = kWE8S;
  size_t bytes = 0;
  int wi = 0;  // its place in DynLayer::w
  explicit operator bool() const { return d != nullptr; }
};
struct SnapCounts {
  int v[GpuAttn::kMaxSnap] = {};
};
struct DLayer {
  bool present = false;
  int ratio = 0, kv_src = -1, idx_src = -1;
  bool kv_source = false, idx_source = false, cand_source = false, uses_cand = false;
  int kind = -1;  // its step graphs' (GpuAttn::Impl::layer_kind)
  DynLayer lw{};  // its weights' addresses, the launch values' part of them
  DMat wq_a, wkv, c_wkv, c_wgate, i_wproj, wq_b, i_wq_b, wo_b;
  std::vector<DMat> wo_a;
  float *q_norm = nullptr, *kv_norm = nullptr, *c_norm = nullptr, *i_k_norm = nullptr, *sink = nullptr;
  __nv_bfloat16* wk = nullptr;
  std::vector<void*> allocs;  // the weights' and every slot's state
};

// One conversation's state of a layer (GpuAttn::set_slot; GpuAttn::Impl::ls[slot][layer])
struct LayerSlot {
  uint8_t* ring = nullptr;
  uint8_t *comp = nullptr, *icomp = nullptr;
  float *st_kv = nullptr, *st_sc = nullptr;
  int n_comp = 0;
  // snapshot / record
  uint8_t* snap_ring = nullptr;                  // [n_snap][W][640]
  float *snap_kv = nullptr, *snap_sc = nullptr;  // [n_snap][ratio * D]
  SnapCounts snap_n;
  uint8_t* rec_ring = nullptr;                   // [min(kGemvMaxT, W)][640] old slots
  float *rec_kv = nullptr, *rec_sc = nullptr;    // carried rows before the step
  float *rec_ckv = nullptr, *rec_csc = nullptr;  // [max_T][D] the step's compressor rows
  int64_t cap = 0;                               // compressed entries the caches hold
};

// A device array that grows: address space for the longest context, device memory mapped from its start in chunks
// (CUDA virtual memory management; a chunk is one allocation handle — a part of a larger one cannot be mapped).
struct Grow {
  CUdeviceptr va = 0;
  size_t va_bytes = 0, mapped = 0;
  std::vector<CUmemGenericAllocationHandle> chunks;  // in address order
};
// The compressed entries a kv source needs mapped to hold `positions` positions: what the positions complete, the
// entry the next row's block lands in, and the blocks a step graph's grid spans past the step's own.
inline int64_t ctx_entries(int64_t positions, int ratio) { return positions / ratio + 2 + GpuAttn::kGemvMaxT; }
inline size_t ctx_icomp_bytes(int64_t entries) {
  return (size_t)((entries + kIdxGroup - 1) / kIdxGroup) * kIdxGroupBytes;
}

// The scratch of a forward's rows: the selections of its index sources, the candidate masks, the RoPE rows.
struct FwdScratch {
  // the positions whose rows the two RoPE tables hold (begin_forward: a position's rows are the same in every forward)
  int64_t rope_dlo = 0;
  int rope_dn = 0;
  int32_t *dsel = nullptr, *dnsel = nullptr;
  uint32_t* dcmask = nullptr;
  uint8_t* dcall = nullptr;
  int32_t* dclist = nullptr;  // candidate lists [rows][cand_topk]: step scratch only (null in the long forwards')
  float* drope[2] = {nullptr, nullptr};
  int64_t rope_cap = 0;
  int rows = 0;
};

// ---- gpu_attn_enqueue.cu
void init_kernels(GpuAttn::Impl& p);  // kernel attributes and __constant__ tables (the constructor)

}  // namespace attn_cuda

using namespace attn_cuda;  // (GpuAttn's own files only)

struct GpuAttn::Impl {
  Config c;
  cudaStream_t st = nullptr;
  cublasHandle_t blas = nullptr;
  std::vector<DLayer> L;
  size_t dev_bytes = 0;
  // per-step scratch (max_T rows). Views into another buffer (the constructor's layout): dX into dQ; dO, dol, dOL and
  // dout into dqf; dB, dattn and diqf into dsc.
  __nv_bfloat16 *dX = nullptr, *dQR = nullptr, *dQ = nullptr, *dIQ = nullptr, *dO = nullptr, *dOL = nullptr,
                *dB = nullptr;
  float *dqa = nullptr, *dkv = nullptr, *dckv = nullptr, *dcsc = nullptr, *diw = nullptr, *dqf = nullptr,
        *diqf = nullptr;
  float *dol = nullptr, *dout = nullptr, *dpart = nullptr, *dattn = nullptr, *dsc = nullptr, *dbm = nullptr;
  size_t part_floats = 0, sc_floats = 0;
  uint8_t* dkve = nullptr;
  int32_t *dsel = nullptr, *dnsel = nullptr;
  uint32_t* dcmask = nullptr;
  uint8_t* dcall = nullptr;
  int32_t* dclist = nullptr;
  int64_t cm_words = 0;
  float* drope[2] = {nullptr, nullptr};
  int64_t rope_cap = 0;
  // forward
  int f_pos = 0, f_T = 0, f_dec0 = -1;
  int64_t f_rope_lo = 0, f_win_lo = -1;
  bool f_rec = false;
  struct Rec {
    bool valid = false;
    int pos = 0, T = 0, n_comp0 = 0;
  };
  std::vector<Rec> rec;
  unsigned snap_mask = 0;  // the snapshot indices that hold a state
  int64_t seq_res = 0;     // positions the current slot's context memory holds (reserve)
  int fwd_cap = 0;         // rows the current forward's scratch holds
  // forwards of up to kGemvMaxT rows (decode / verify steps: their graphs keep the addresses) use their slot's own
  // scratch, longer ones the one long scratch
  FwdScratch fbig;
  std::vector<FwdScratch> fsmall;  // [slot]
  bool f_big = false;              // the current slot's forward is in fbig
  int big_slot = -1;               // the slot whose forward fbig holds
  void use_scratch(const FwdScratch& z) {
    dsel = z.dsel, dnsel = z.dnsel, dcmask = z.dcmask, dcall = z.dcall, dclist = z.dclist, drope[0] = z.drope[0],
    drope[1] = z.drope[1];
    rope_cap = z.rope_cap, fwd_cap = z.rows;
  }
  // ---- context memory (reserve): the kv sources' compressed caches [0] and index keys [1] of every slot
  CUcontext cuctx = nullptr;
  size_t ctx_chunk = 0, ctx_used = 0;
  std::vector<CUmemGenericAllocationHandle> ctx_free;  // the budget's chunks no slot has mapped (device memory, held)
  size_t ctx_lent = 0;  // chunks of the budget given back to the device (context_hold); reserve() takes them again
  size_t ctx_budget() const { return ctx_used + (ctx_free.size() + ctx_lent) * ctx_chunk; }
  // the held chunks become n, out of the device's memory or back into it; false: the device has no more
  bool ctx_hold(size_t n);
  // a chunk of device memory for the context (traced); false: the device has none
  bool ctx_create(CUmemGenericAllocationHandle& h) const;
  void ctx_release(CUmemGenericAllocationHandle h) const;
  CUmemAllocationProp ctx_prop() const {
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = c.device;
    return prop;
  }
  std::vector<std::vector<std::array<Grow, 2>>> grow;  // [slot][layer]
  std::vector<size_t> slot_bytes;                      // [slot] mapped
  void ctx_current() {
    CUcontext now = nullptr;
    if (cuCtxGetCurrent(&now) != CUDA_SUCCESS || now != cuctx) XENO_CU_CHECK(cuCtxSetCurrent(cuctx));
  }
  bool grow_to(int s, Grow& g, size_t bytes);
  void grow_release(int s, Grow& g);
  int64_t slot_reserved(int s) const;
  // ---- conversation slots (set_slot): the current one's forward is in the fields above, the others' are kept here;
  // every slot's layer state is in ls, the current one's is S(l)
  struct FwdSlot {
    int f_pos = 0, f_T = 0, f_dec0 = -1;
    int64_t f_rope_lo = 0, f_win_lo = -1, seq_res = 0;
    bool f_rec = false, f_big = false;
    unsigned snap_mask = 0;
    std::vector<Rec> rec;
  };
  int cur = 0;
  std::vector<FwdSlot> fs;                       // [slot]
  std::vector<std::vector<LayerSlot>> ls;        // [slot][layer]
  LayerSlot& S(size_t l) { return ls[cur][l]; }  // the current slot's state of layer l
  const LayerSlot& S(size_t l) const { return ls[cur][l]; }
  std::vector<void*> slot_allocs;  // the slots' scratch
  void slot_save(int s);
  void slot_load(int s);
  // completion
  volatile unsigned* h_flag = nullptr;
  unsigned* d_flag = nullptr;
  unsigned seq = 0;
  // the o path shared with the CPUs: the o buffers by output buffer, the flag of the o rows written, the groups the
  // current call runs (side_read)
  struct OBuf {
    const float* out;
    uint16_t* o;
    int rows;
  };
  std::vector<OBuf> obufs;
  volatile unsigned* h_oflag = nullptr;  // the o rows of a call are in the host's memory
  unsigned* d_oflag = nullptr;
  int call_gg = 0;
  __nv_bfloat16* call_oh =
      nullptr;  // the current call's host o rows as the device sees them (null: a copy brings them)
  // the o rows of a call of T rows into out (row stride ldo): those of its rows in the o buffer of the output buffer
  // they lie in (null: none)
  uint16_t* obuf_of(const float* out, int T, int64_t ldo) const {
    for (const OBuf& b : obufs) {
      const intptr_t d = (intptr_t)out - (intptr_t)b.out, row = (intptr_t)ldo * 4;
      if (d >= 0 && d % row == 0 && d / row + T <= b.rows) return b.o + (size_t)(d / row) * c.n_heads * c.head_dim;
    }
    return nullptr;
  }
  int groups_of(int l, int T, bool kv_only, float* const* out, int n_out, int64_t ldo) const {
    return T <= (c.o_cpu_rows > 0 ? std::min(c.o_cpu_rows, kGemvMaxT) : kGemvMaxT) && !kv_only && c.o_cpu_groups > 0 &&
                   n_out > 0 && obuf_of(out[0], T, ldo)
               ? c.o_groups - c.o_cpu_groups
               : c.o_groups;
  }
  unsigned* d_counter = nullptr;  // gemv_reduce's block count (the flag in the reduce); [1]: attn_merge's
  __nv_bfloat16* o_view(int T, float* const* out, int n_out, int64_t ldo) const {
    if (call_gg == c.o_groups || n_out < 1) return nullptr;
    return (__nv_bfloat16*)dev_view((const float*)obuf_of(out[0], T, ldo), (size_t)T * c.n_heads * c.head_dim * 2);
  }
  unsigned* d_sink = nullptr;                // preload_k's (never written)
  RbLayer *h_rb = nullptr, *d_rb = nullptr;  // rollback's layer table (pinned: one per slot / device)
  unsigned* d_started = nullptr;             // the number of the last step call let go (wait_go)
  cudaStream_t st_pre = nullptr;             // preload()'s own stream
  // Between its input and its output projections a step call's kernels (queries, entries, compressor, indexer,
  // attention) read state of a few megabytes: the device's memory is free to bring the output matrices into the
  // cache meanwhile, as much of them as the cache keeps. side_read launches that read on a stream of its own behind a
  // one-thread kernel that waits until the call is let go (d_started: wait_go's word) — a branch of the step graph
  // would start tens of microseconds late, kernels of two streams run together. d_phase[0], [1], [2]: the number of
  // the last call whose queries are written (q_post, or the first kernel behind wq_b's GEMV when it wrote them) /
  // qnorm_rows / first output reduce has started (side_read_k's gates).
  // d_phase[3]: the last call whose last output projection has read its matrix: what set_side_extra named for the
  // layer follows the output matrices into the cache from there on.
  cudaStream_t st_side = nullptr;
  unsigned* d_phase = nullptr;
  std::vector<std::pair<const uint8_t*, size_t>> side_extra;  // [layer]
  void side_read(int l, int T, bool wait_go_first);
  struct Reg {
    const uint8_t *lo, *hi;
    uint8_t* dev;
  };
  std::vector<Reg> maps;  // registered host ranges and their device views
  float* dev_view(const float* h, size_t bytes) const {
    for (const Reg& r : maps)
      if ((const uint8_t*)h >= r.lo && (const uint8_t*)h + bytes <= r.hi)
        return (float*)(r.dev + ((const uint8_t*)h - r.lo));
    return nullptr;
  }
  std::vector<void*> regs;  // host ranges registered here
  // decode / verify graphs (run_layer; Config::graphs false: plain launches)
  bool graphs = true;
  std::mutex capture_mu;  // held through a graph capture on st; the waiters' stream queries only try it (a query
                          // of a capturing stream invalidates the capture)
  // A graph launch's values: d_dyn[i] is section i's (a run_multi call has one per conversation). The host writes
  // them into the next block of a ring of mapped pinned blocks, and the graph's first kernel (wait_go) copies that
  // block into d_dyn — in stream order, so calls of several slots may be in flight; the ring is far longer than the
  // calls in flight at once. dyn_taken: the blocks the graphs launched so far took, = *d_dyn_i once they have started.
  Dyn* h_dyn = nullptr;          // [kDynRing][kMultiMax]
  const Dyn* dyn_dev = nullptr;  // h_dyn's device view
  Dyn* d_dyn = nullptr;          // [kMultiMax]
  unsigned* d_dyn_i = nullptr;
  unsigned dyn_taken = 0;
  Dyn dyn_of(int l, int pos) const;  // the current slot's values for a call of layer l at pos
  // ---- the driver thread (Config::driver). A step call's launch is tens of microseconds of CUDA calls with the
  // caller's caches cold, while every other worker waits behind it: the caller hands the call over and goes on. The
  // calls run in the order they were handed over, and nothing else touches the object's state meanwhile: every other
  // entry point first waits until the driver has none left (drain).
  // A call launched ahead (prelaunch): its graph waits in wait_go until the host writes the call's number to the go
  // word — run_layer with the same arguments does only that. seq_post: the calls handed over so far, the caller's
  // count of seq (a call's number is known when it is handed over).
  volatile unsigned* h_go = nullptr;
  unsigned* d_go = nullptr;
  unsigned seq_post = 0;
  struct Job {
    bool multi = false, park = false, valid = false;
    unsigned seq = 0;
    int l = 0, pos = 0, T = 0, n = 0, n_out = 0;
    const void* x = nullptr;
    int64_t ldx = 0, ldo = 0;
    bool x_bf16 = false, kv_only = false;
    float* out[2] = {nullptr, nullptr};
    Call cs[kMultiMax];
  };
  Job parked;  // the call launched ahead, until run_layer releases it
  static constexpr unsigned kJobRing = 8;
  Job jobs[kJobRing];
  std::atomic<unsigned> j_put{0}, j_done{0};
  std::thread drv;
  std::mutex drv_mu;
  std::condition_variable drv_cv;
  std::atomic<int> drv_asleep{0};
  std::atomic<bool> drv_stop{false};
  void driver_main();
  bool to_driver(int T, bool kv_only) const { return drv.joinable() && T <= kGemvMaxT && !kv_only && f_T <= kGemvMaxT; }
  void post(const Job& j) {
    const unsigned at = j_put.load(std::memory_order_relaxed);
    while (at - j_done.load(std::memory_order_acquire) >= kJobRing) __builtin_ia32_pause();
    jobs[at % kJobRing] = j;
    j_put.store(at + 1, std::memory_order_seq_cst);
    if (drv_asleep.load(std::memory_order_seq_cst)) {
      std::lock_guard<std::mutex> lk(drv_mu);
      drv_cv.notify_one();
    }
  }
  void drain() const {
    if (j_done.load(std::memory_order_acquire) == j_put.load(std::memory_order_relaxed)) return;
    ZoneScopedN("wait: gpu attn driver");
    while (j_done.load(std::memory_order_acquire) != j_put.load(std::memory_order_relaxed)) __builtin_ia32_pause();
  }
  void run_layer_now(int l, int pos, int T, const void* x, int64_t ldx, bool x_bf16, bool kv_only, float* const* out,
                     int n_out, int64_t ldo, unsigned seq, bool park);
  void run_multi_now(int l, const Call* cs, int n, const void* x, int64_t ldx, bool x_bf16, float* const* out,
                     int n_out, int64_t ldo, unsigned seq, bool park);
  // the go word moves forward only: the driver's write for an earlier call may land after the caller let a later one go
  void go_to(unsigned s) {
    unsigned g = __atomic_load_n(h_go, __ATOMIC_RELAXED);
    while ((int)(g - s) < 0 && !__atomic_compare_exchange_n(h_go, &g, s, true, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED)) {
    }
  }
  void use_slot(int s);
  // The layers' kinds: layers whose calls launch the same kernels with the same grids (the shapes and formats of the
  // matrices, the cache ratio, the sources' roles) share their step graphs, which take the weights from Dyn.
  std::vector<std::vector<int64_t>> kinds;
  int layer_kind(const DLayer& d);
  // a recorded forward's rows that its earlier calls put in layer l's record (after account(); 0: the call is its
  // first)
  int rec_rows(int l, int pos) const { return f_rec && rec[l].valid ? pos - rec[l].pos : 0; }
  struct GKey {
    int slot, kind, T;
    bool rec, xb;
    const void* x;
    int64_t ldx;
    int n_out;
    const float *o0, *o1;
    int64_t ldo;
    uint64_t multi = 0;  // run_multi: its conversations' slots and rows (slot = -1)
    bool operator<(const GKey& o) const {
      return std::tie(slot, kind, T, rec, xb, x, ldx, n_out, o0, o1, ldo, multi) <
             std::tie(o.slot, o.kind, o.T, o.rec, o.xb, o.x, o.ldx, o.n_out, o.o0, o.o1, o.ldo, o.multi);
    }
  };
  // The step graphs: one per key, the least recently launched ones destroyed when their number passes graph_max (a
  // graph holds device memory: what a conversation's steps capture must not grow into the context budget).
  struct GEntry {
    cudaGraphExec_t ge = nullptr;
    uint64_t tick = 0;
  };
  std::map<GKey, GEntry> gexec;
  uint64_t gtick = 0;
  size_t graph_max = 4096;
  void graphs_evict(size_t keep);
  template <class F>
  cudaGraphExec_t graph_for(const GKey& k, F&& capture);  // capture(): the call's launches, run on a miss only
  void enqueue(int l, int pos, int T, const void* x, int64_t ldx, bool x_bf16, bool kv_only, float* const* out,
               int n_out, int64_t ldo, const Dyn* dyn);
  void enq_in(int l, int T, const void* x, int64_t ldx, bool x_bf16, bool kv_only, const Dyn* dyn, int qpos = -1);
  bool q_fused = false;  // the last enq_in's wq_b GEMV wrote the queries (dQ): enq_state has no q_post
  // A one-row call's state kernels (record, window entries, compressor) read the first input projections only: they
  // run on st_br, a branch from ev_fork (enq_in, behind those projections) beside wq_b's GEMV, which reads the
  // device's memory, joined (ev_join) before the indexer and the attention. (A call of more rows keeps them in line:
  // its GEMV is bound by the SMs, and a branch's blocks hold it back more than they save.) br: the last enq_in forked
  cudaStream_t st_br = nullptr;
  cudaEvent_t ev_fork = nullptr, ev_join = nullptr;
  bool br = false;
  void enq_state(int l, int pos, int T, int r0, bool kv_only, const Dyn* dyn, bool o_last = true);
  void enq_out(int l, int T, float* const* out, int n_out, int64_t ldo, const Dyn* dyn);
  // a run_multi call's kernels: its conversations' rows cs[0 .. n) (Ttot in all); graph: captured with launch values
  void enqueue_multi(int l, const Call* cs, int n, int Ttot, const void* x, int64_t ldx, bool x_bf16, float* const* out,
                     int n_out, int64_t ldo, bool graph);
  void account(int l, int pos, int T);

  void* dalloc(size_t b, std::vector<void*>* list = nullptr) {
    void* p = nullptr;
    if (cuda_mem::device_alloc(&p, std::max<size_t>(b, 256)) != cudaSuccess) {
      cudaGetLastError();
      return nullptr;
    }
    dev_bytes += b;
    if (list) list->push_back(p);
    return p;
  }
  void dfree_list(std::vector<void*>& v) {
    for (void* p : v) cuda_mem::device_free(p);
    v.clear();
  }
  bool alloc_slots(int l, DLayer& d);

  // ---- projections (gpu_attn_enqueue.cu)
  // the splits of K of a step GEMV: one per 8 chunks of 128 K (GpuAttn::gemv_splits)
  static int ks_of(int K) { return std::max(1, K / 128 / 8); }
  void linear_gemm(const DMat& m, const __nv_bfloat16* x, int64_t ldx, int T, float* y, int64_t ldy);
  void dequant(const DMat& m, __nv_bfloat16* out);
  // several matrices of one GEMV launch: jobs (w, x fp32 rows or xb bf16 rows, y / yb / host rows yh, ldy)
  struct LJob {
    const DMat* m;
    const float* x;
    int64_t ldx;
    float* y;
    int64_t ldy;
    const __nv_bfloat16* xb = nullptr;
    __nv_bfloat16* yb = nullptr;
    float* yh[2] = {nullptr, nullptr};
    int64_t ldh = 0;
    int kc = 0;  // the first kc 128-K chunks of the matrix only (0: all): the partial sum over those columns
  };
  // a matrix whose K is one split writes its rows directly unless the reduce has something else to do
  static bool direct(const LJob& j) { return ks_of(j.m->K) == 1 && !j.yb && !j.yh[0]; }
  // dyn (graphs): the weights, the flag's and phase's value from the launch values. phase: written by the reduce, or
  // behind the GEMV by a kernel of its own when every matrix writes its rows directly
  void linear_gemv(const LJob* jobs, int nj, int T, volatile unsigned* flag = nullptr, const Dyn* dyn = nullptr,
                   unsigned* phase = nullptr, const QEpi* qe = nullptr);

  // weights to the device (gpu_attn.cu): false when it is out of memory
  bool upload(DMat& d, const Mat& m, std::vector<void*>& list);
  template <class T>
  bool upload_v(T*& d, const T* h, size_t n, std::vector<void*>& list) {
    if (!h) return true;
    d = (T*)dalloc(n * sizeof(T), &list);
    if (!d) return false;
    XENO_CUDA_CHECK(cudaMemcpy(d, h, n * sizeof(T), cudaMemcpyHostToDevice));
    return true;
  }
};

}  // namespace xeno
