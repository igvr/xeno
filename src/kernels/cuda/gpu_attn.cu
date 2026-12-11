// GpuAttn: construction, the per-step scratch, the layers' weights and state on the device, registered host memory.
//
// Numerics. The quantisers of the KV entries, index keys / queries and the attention output (kv41w, kv41c, the fp4
// index groups, fp8 / fp4 quant-sim) are the CPU's scalar definitions (kv41.h, ops.cpp *_ref), true divisions where
// those divide; the RMSNorms and the index-key projection sum like the CPU's AVX-512 loops (16 fma lanes, then
// _mm512_reduce_add_ps's tree), so given the same inputs these give the same bits. Projections (bf16 x bf16, fp32
// sums), attention and the indexer's dot products round in the GPU's own order. The kernels are compiled with
// --use_fast_math: every place where IEEE rounding matters uses the _rn intrinsics.
// The other files: gpu_attn_enqueue.cu (every kernel launch), gpu_attn_calls.cu (calls, step graphs, driver thread),
// gpu_attn_context.cu (context memory, conversation slots, snapshots and state copies).
#include <spdlog/spdlog.h>

#include <cstring>

#include "core/trace.h"
#include "kernels/cuda/cuda_trace.h"
#include "kernels/cuda/gpu_attn_impl.cuh"

namespace xeno {

namespace {

// The per-step scratch (max_T rows) and the GEMV / attention partials; views into one buffer where their lifetimes
// allow (see the comments).
void alloc_step_scratch(GpuAttn::Impl& p) {
  const GpuAttn::Config& c = p.c;
  const int T = c.max_T, D = c.head_dim, H = c.n_heads;
  const size_t qk = (size_t)H * D;
  auto A = [&](size_t b) {
    void* q = p.dalloc(b);
    if (!q) fatal("GpuAttn: out of device memory for the step scratch ({} bytes)", b);
    return q;
  };
  p.dqa = (float*)A((size_t)T * c.q_lora * 4);
  p.dkv = (float*)A((size_t)T * D * 4);
  p.dckv = (float*)A((size_t)T * D * 4);
  p.dcsc = (float*)A((size_t)T * D * 4);
  p.diw = (float*)A((size_t)T * std::max(1, c.index_heads) * 4);
  p.dQR = (__nv_bfloat16*)A((size_t)T * c.q_lora * 2);
  // The queries' fp32 rows (wq_b's output) also hold the call's o rows (bf16, [T][H * D] from the start), then its
  // o_lora rows (fp32) and their bf16 copy. q_post reads a conversation's query rows before its attention writes
  // their o rows, the rows of a call's conversations come in row order, and o row t's bytes lie inside query rows <= t:
  // no o row lands on a query row not yet read. The o_lora rows are written by the output projections, after every
  // query row has been read. The output rows (dout, fp32) take the place of the o and the fp32 o_lora rows: wo_b writes
  // them and reads the bf16 copy, behind them, and nothing reads the others any more. A call's fp32 input passes
  // through dout too, before its queries are made.
  {
    const size_t OL = (size_t)c.o_groups * c.o_lora, ob = (size_t)T * qk * 2, olb = (size_t)T * OL * 4;
    const size_t olo = std::max(ob + olb, (size_t)T * c.dim * 4);  // the bf16 copy's place
    p.dqf = (float*)A(std::max((size_t)T * qk * 4, olo + (size_t)T * OL * 2));
    p.dO = (__nv_bfloat16*)p.dqf;
    p.dol = (float*)((uint8_t*)p.dqf + ob);
    p.dOL = (__nv_bfloat16*)((uint8_t*)p.dqf + olo);
    p.dout = p.dqf;
  }
  // the queries; before them, the call's bf16 input rows: the input projections are their last readers, and the
  // queries are written behind those
  p.dQ = (__nv_bfloat16*)A((size_t)T * std::max(qk, (size_t)c.dim) * 2);
  p.dX = p.dQ;
  p.dIQ = (__nv_bfloat16*)A((size_t)T * std::max(1, c.index_heads * c.index_dim) * 2);
  p.dkve = (uint8_t*)A((size_t)T * kSlot);
  // candidate masks: blocks of cand_block over the compressed positions of the longest context
  p.cm_words = c.cand_block > 0 ? ((int64_t)c.max_seq / c.cand_block + 2 + 31) / 32 : 1;
  // GEMV partials: ks * T * N, summed over the matrices of one launch
  {
    auto kp = [&](int N, int K) { return (size_t)GpuAttn::Impl::ks_of(K) * GpuAttn::kGemvMaxT * N; };
    size_t in = kp(c.q_lora, c.dim) + 3 * kp(D, c.dim) + kp(std::max(16, c.index_heads), c.dim);
    size_t qb = kp((int)qk, c.q_lora) + kp(c.index_heads * c.index_dim, c.q_lora);
    size_t oa = (size_t)c.o_groups * kp(c.o_lora, (int)(qk / std::max(1, c.o_groups)));
    size_t ob = kp(c.dim, c.o_groups * c.o_lora);
    p.part_floats = std::max({in, qb, oa, ob});
    p.dpart = (float*)A(p.part_floats * 4);
  }
  // The index scores of a row group (up to 32 M floats) share their buffer with the GEMV path's attention partials,
  // written after the call's last select has read the scores, and the GEMM path's dequantised matrix (the largest
  // one; wo_a's groups side by side), which only the projections use. The index queries (fp32) lie behind whatever is
  // written there between i_wq_b and iq_post, their last reader: i_wq_b's own dequantised matrix and, in a step of
  // several conversations, the scores and the partials of the conversations before. (A long call's scores run over
  // them, after its iq_post.)
  {
    const int chunks = (c.window + c.index_topk + kAttnChunk - 1) / kAttnChunk + 1;
    const size_t attn = (size_t)GpuAttn::kGemvMaxT * H * chunks * (D + 4) * 4;  // [T][chunks][H][D + 4] (16-byte rows)
    const size_t mx = std::max({(size_t)qk * c.q_lora, (size_t)c.dim * c.o_groups * c.o_lora, (size_t)c.q_lora * c.dim,
                                (size_t)qk * c.o_lora, (size_t)c.index_heads * c.index_dim * c.q_lora});
    p.sc_floats = (size_t)32 << 20;
    const size_t step_ld = ((size_t)c.max_seq + 1 + 63) / 64 * 64;  // the widest score row (enq_state)
    const size_t step_sc = std::min(p.sc_floats, (size_t)GpuAttn::kGemvMaxT * step_ld) * 4;
    const size_t iqo =
        (std::max({step_sc, attn, (size_t)c.index_heads * c.index_dim * c.q_lora * 2}) + 255) / 256 * 256;
    const size_t iqb = (size_t)T * std::max(1, c.index_heads * c.index_dim) * 4;
    p.dsc = (float*)A(std::max({p.sc_floats * 4, attn, mx * 2, iqo + iqb}));
    p.diqf = (float*)((uint8_t*)p.dsc + iqo);
    p.dattn = p.dsc;
    p.dB = (__nv_bfloat16*)p.dsc;
  }
  p.dbm = (float*)A(p.sc_floats / std::max(1, c.cand_block) * 4 + 1024);
  XENO_CUDA_CHECK(cuda_mem::pinned_alloc(&p.h_dyn, sizeof(Dyn) * kDynRing * GpuAttn::kMultiMax, cudaHostAllocMapped));
  XENO_CUDA_CHECK(cudaHostGetDevicePointer((void**)&p.dyn_dev, p.h_dyn, 0));
  p.d_counter = (unsigned*)A(64);
  p.d_sink = (unsigned*)A(64);
  XENO_CUDA_CHECK(
      cuda_mem::pinned_alloc(&p.h_rb, sizeof(RbLayer) * c.n_layers * std::max(1, c.n_slots), cudaHostAllocDefault));
  p.d_rb = (RbLayer*)A(sizeof(RbLayer) * c.n_layers);
  p.d_started = (unsigned*)A(64);
  XENO_CUDA_CHECK(cudaMemset(p.d_started, 0, 64));
  p.d_phase = (unsigned*)A(64);
  XENO_CUDA_CHECK(cudaMemset(p.d_phase, 0, 64));
  XENO_CUDA_CHECK(cudaMemsetAsync(p.d_counter, 0, 64, p.st));
  p.d_dyn = (Dyn*)A(sizeof(Dyn) * GpuAttn::kMultiMax);
  p.d_dyn_i = (unsigned*)A(64);
  XENO_CUDA_CHECK(cudaMemset(p.d_dyn_i, 0, 64));
}

// The forward scratch: one of max_fwd rows for the long forwards, one of kGemvMaxT rows per slot; the slots' forward
// context; their layer state comes with add_layer.
void alloc_slots_scratch(GpuAttn::Impl& p) {
  const GpuAttn::Config& c = p.c;
  const int ns = std::max(1, c.n_slots);
  auto SA = [&](size_t b) {
    void* q = p.dalloc(b);
    if (!q) fatal("GpuAttn: out of device memory for the slots' scratch ({} bytes)", b);
    p.slot_allocs.push_back(q);
    return q;
  };
  auto scratch = [&](int rows) {
    FwdScratch z;
    z.rows = rows;
    z.dsel = (int32_t*)SA((size_t)rows * c.index_topk * 4);  // forward rows (row0 + t)
    z.dnsel = (int32_t*)SA((size_t)rows * 4);
    z.dcmask = (uint32_t*)SA((size_t)rows * p.cm_words * 4);
    z.dcall = (uint8_t*)SA((size_t)rows);
    XENO_CUDA_CHECK(cudaMemsetAsync(z.dcall, 1, rows, p.st));
    if (rows <= GpuAttn::kGemvMaxT && c.cand_topk > 0) z.dclist = (int32_t*)SA((size_t)rows * c.cand_topk * 4);
    z.rope_cap = rows + 1024;
    for (int i = 0; i < 2; ++i) z.drope[i] = (float*)SA((size_t)z.rope_cap * c.rope_dim * 4);
    return z;
  };
  if (c.max_fwd > GpuAttn::kGemvMaxT) p.fbig = scratch(c.max_fwd);
  p.fs.resize(ns);
  p.fsmall.resize(ns);
  p.ls.resize(ns);
  p.grow.resize(ns);
  for (int s = 0; s < ns; ++s) p.ls[s].resize(c.n_layers), p.grow[s].resize(c.n_layers);
  p.slot_bytes.assign(ns, 0);
  for (int s = 0; s < ns; ++s) {
    p.fsmall[s] = scratch(GpuAttn::kGemvMaxT);
    if (s > 0) p.fs[s].rec.resize(c.n_layers);
  }
  p.use_scratch(p.fsmall[0]);
}

// a mapped pinned word (completion flag, go word) and its device address
void host_flag(volatile unsigned*& h, unsigned*& d) {
  XENO_CUDA_CHECK(cuda_mem::pinned_alloc(&h, 64, cudaHostAllocMapped));
  *h = 0;
  XENO_CUDA_CHECK(cudaHostGetDevicePointer((void**)&d, (void*)h, 0));
}

}  // namespace

bool GpuAttn::available() {
  int n = 0;
  return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

GpuAttn::GpuAttn(const Config& cfg) : p_(new Impl) {
  ZoneScopedN("GpuAttn init");
  Impl& p = *p_;
  p.c = cfg;
  if (p.c.max_fwd < p.c.max_T) p.c.max_fwd = p.c.max_T;
  const Config& c = p.c;
  XENO_CHECK(
      c.head_dim == kAD && c.n_heads % 16 == 0 && (c.n_heads / 16 == 1 || c.n_heads / 16 == 2 || c.n_heads / 16 == 4),
      "GpuAttn: head dim {} / {} heads: the attention kernel takes D = 512 and 16, 32 or 64 heads", c.head_dim,
      c.n_heads);
  if (const int m = c.o_cpu_groups; m < 0 || m >= c.o_groups || (m > 0 && (c.o_groups - m) * c.o_lora % 128))
    fatal("GpuAttn: o_cpu_groups {} of {} groups of {} (the GPU's columns of wo_b: whole 128-K chunks)", m, c.o_groups,
          c.o_lora);
  XENO_CUDA_CHECK(cudaSetDevice(c.device));
  trace::gpu_trace_init();
  XENO_CUDA_CHECK(cudaStreamCreateWithFlags(&p.st, cudaStreamNonBlocking));
  XENO_CUDA_CHECK(cudaStreamCreateWithFlags(&p.st_pre, cudaStreamNonBlocking));
  XENO_CUDA_CHECK(cudaStreamCreateWithFlags(&p.st_side, cudaStreamNonBlocking));
  XENO_CUDA_CHECK(cudaStreamCreateWithFlags(&p.st_br, cudaStreamNonBlocking));
  XENO_CUDA_CHECK(cudaEventCreateWithFlags(&p.ev_fork, cudaEventDisableTiming));
  XENO_CUDA_CHECK(cudaEventCreateWithFlags(&p.ev_join, cudaEventDisableTiming));
  XENO_CUBLAS_CHECK(cublasCreate(&p.blas));
  XENO_CUBLAS_CHECK(cublasSetStream(p.blas, p.st));
  XENO_CUBLAS_CHECK(cublasSetMathMode(p.blas, CUBLAS_DEFAULT_MATH));
  init_kernels(p);
  p.L.resize(c.n_layers);
  p.rec.resize(c.n_layers);
  {  // context memory: the device's allocation granule is the chunk
    XENO_CU_CHECK(cuCtxGetCurrent(&p.cuctx));
    if (!p.cuctx) {  // no runtime call has made the primary context current on this thread yet
      XENO_CUDA_CHECK(cudaFree(nullptr));
      XENO_CU_CHECK(cuCtxGetCurrent(&p.cuctx));
    }
    const CUmemAllocationProp prop = p.ctx_prop();
    XENO_CU_CHECK(cuMemGetAllocationGranularity(&p.ctx_chunk, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
  }
  alloc_step_scratch(p);
  p.graphs = c.graphs;
  alloc_slots_scratch(p);
  host_flag(p.h_flag, p.d_flag);
  host_flag(p.h_oflag, p.d_oflag);
  host_flag(p.h_go, p.d_go);
  XENO_CUDA_CHECK(cudaStreamSynchronize(p.st));
  if (c.driver) p.drv = std::thread([&p] { p.driver_main(); });
}

GpuAttn::~GpuAttn() {
  if (!p_) return;
  Impl& p = *p_;
  if (p.drv.joinable()) {
    p.drain();
    {
      std::lock_guard<std::mutex> lk(p.drv_mu);
      p.drv_stop.store(true);
    }
    p.drv_cv.notify_one();
    p.drv.join();
  }
  cudaStreamSynchronize(p.st);
  for (auto& [k, e] : p.gexec)
    if (e.ge) cudaGraphExecDestroy(e.ge);
  p.ctx_current();
  for (size_t sl = 0; sl < p.grow.size(); ++sl)
    for (auto& gl : p.grow[sl])
      for (Grow& g : gl) {
        p.grow_release((int)sl, g);
        if (g.va) cuMemAddressFree(g.va, g.va_bytes);
      }
  for (CUmemGenericAllocationHandle h : p.ctx_free) p.ctx_release(h);
  for (void* q : p.slot_allocs) cuda_mem::device_free(q);
  for (void* r : p.regs) cuda_mem::host_unregister(r);
  for (DLayer& l : p.L) p.dfree_list(l.allocs);
  // the scratch was allocated without a list: freed by name
  for (const void* q : {(const void*)p.dqa,    (const void*)p.dkv,   (const void*)p.dckv,      (const void*)p.dcsc,
                        (const void*)p.diw,    (const void*)p.dQR,   (const void*)p.dqf,       (const void*)p.dQ,
                        (const void*)p.dIQ,    (const void*)p.dkve,  (const void*)p.dpart,     (const void*)p.dsc,
                        (const void*)p.dbm,    (const void*)p.d_dyn, (const void*)p.d_dyn_i,   (const void*)p.d_counter,
                        (const void*)p.d_sink, (const void*)p.d_rb,  (const void*)p.d_started, (const void*)p.d_phase})
    cuda_mem::device_free(q);
  cuda_mem::pinned_free(p.h_rb);
  cuda_mem::pinned_free(p.h_dyn);
  cuda_mem::pinned_free(p.h_flag);
  cuda_mem::pinned_free(p.h_oflag);
  cuda_mem::pinned_free(p.h_go);
  cublasDestroy(p.blas);
  cudaEventDestroy(p.ev_fork);
  cudaEventDestroy(p.ev_join);
  cudaStreamDestroy(p.st_br);
  cudaStreamDestroy(p.st_side);
  cudaStreamDestroy(p.st_pre);
  cudaStreamDestroy(p.st);
  delete p_;
}

size_t GpuAttn::fixed_bytes() const { return p_->dev_bytes; }
size_t GpuAttn::device_bytes() const { return p_->dev_bytes; }
size_t GpuAttn::free_device_bytes() const {
  size_t f = 0, t = 0;
  cudaMemGetInfo(&f, &t);
  return f;
}
bool GpuAttn::has_layer(int l) const { return l >= 0 && l < (int)p_->L.size() && p_->L[l].present; }

bool GpuAttn::Impl::upload(DMat& d, const Mat& m, std::vector<void*>& list) {
  if (!m.data) return true;
  d.N = m.N;
  d.K = m.K;
  d.wf = m.gguf == 1 ? kWQ5K : m.gguf == 2 ? kWQ8B : m.gguf == 3 ? kWQ6K : m.bf16 ? kWBF16 : kWE8S;
  if (m.K % 128 || m.N % 16 || ((d.wf == kWQ5K || d.wf == kWQ6K) && m.K % 256)) {
    spdlog::error("GpuAttn: matrix {} x {} is not P16 / 128-K", m.N, m.K);
    return false;
  }
  d.bytes = p16_panel_bytes(d.wf, m.K / 128) * (m.N / 16);
  d.d = (uint8_t*)dalloc(d.bytes, &list);
  if (!d.d) return false;
  XENO_CUDA_CHECK(cudaMemcpy(d.d, m.data, d.bytes, cudaMemcpyHostToDevice));
  return true;
}

bool GpuAttn::add_layer(int l, const Layer& w) {
  ZoneScopedN("GpuAttn upload layer");
  ZoneValue(l);
  Impl& p = *p_;
  const Config& c = p.c;
  DLayer& d = p.L[l];
  std::vector<void*>& A = d.allocs;
  d.ratio = w.ratio;
  d.kv_src = w.kv_src;
  d.idx_src = w.idx_src;
  d.kv_source = w.kv_source;
  d.idx_source = w.idx_source;
  d.cand_source = w.cand_source;
  d.uses_cand = w.uses_cand;
  bool ok = p.upload(d.wq_a, w.wq_a, A) && p.upload(d.wkv, w.wkv, A) && p.upload(d.c_wkv, w.c_wkv, A) &&
            p.upload(d.c_wgate, w.c_wgate, A) && p.upload(d.i_wproj, w.i_wproj, A) && p.upload(d.wq_b, w.wq_b, A) &&
            p.upload(d.i_wq_b, w.i_wq_b, A) && p.upload(d.wo_b, w.wo_b, A);
  d.wo_a.assign(w.wo_a.size(), DMat{});
  for (size_t g = 0; ok && g < w.wo_a.size(); ++g) ok = p.upload(d.wo_a[g], w.wo_a[g], A);
  if (ok) {  // the matrices' places in the launch values (DynLayer::w)
    std::vector<DMat*> ms = {&d.wq_a, &d.wkv, &d.c_wkv, &d.c_wgate, &d.i_wproj, &d.wq_b, &d.i_wq_b, &d.wo_b};
    for (DMat& m : d.wo_a) ms.push_back(&m);
    if (ms.size() > (size_t)kDynMats) {
      spdlog::error("GpuAttn: layer {} has {} matrices (at most {})", l, ms.size(), kDynMats);
      ok = false;
    }
    for (size_t i = 0; ok && i < ms.size(); ++i) ms[i]->wi = (int)i, d.lw.w[i] = ms[i]->d;
  }
  const int D = c.head_dim;
  ok = ok && p.upload_v(d.q_norm, w.q_norm, c.q_lora, A) && p.upload_v(d.kv_norm, w.kv_norm, D, A) &&
       p.upload_v(d.c_norm, w.c_norm, D, A) && p.upload_v(d.i_k_norm, w.i_k_norm, c.index_dim, A) &&
       p.upload_v(d.sink, w.sink, c.n_heads, A) &&
       p.upload_v(d.wk, reinterpret_cast<const __nv_bfloat16*>(w.i_wk16), (size_t)c.index_dim * D, A);
  d.lw.q_norm = d.q_norm, d.lw.kv_norm = d.kv_norm, d.lw.c_norm = d.c_norm, d.lw.k_norm = d.i_k_norm,
  d.lw.sink = d.sink, d.lw.wk = d.wk;
  if (!ok || !p.alloc_slots(l, d)) {
    p.dfree_list(A);
    d = DLayer{};
    for (auto& v : p.ls) v[l] = LayerSlot{};
    return false;
  }
  d.kind = p.layer_kind(d);
  d.present = true;
  return true;
}

// every conversation slot's state of layer l (d: its description; the allocations join d.allocs)
bool GpuAttn::Impl::alloc_slots(int l, DLayer& d) {
  Impl& p = *this;
  std::vector<void*>& A = d.allocs;
  const int D = c.head_dim;
  // the compressed cache and the index keys of every slot: address ranges for max_seq positions (reserve() maps them)
  auto ranges = [&](int sl, uint8_t*& comp, uint8_t*& icomp) {
    const int64_t e = ctx_entries(c.max_seq, std::max(1, d.ratio));
    const size_t want[2] = {(size_t)e * kCompBytes, ctx_icomp_bytes(e)};
    p.ctx_current();
    for (int i = 0; i < 2; ++i) {
      Grow& g = p.grow[sl][l][i];
      if (!g.va) {
        g.va_bytes = (want[i] + p.ctx_chunk - 1) / p.ctx_chunk * p.ctx_chunk;
        XENO_CU_CHECK(cuMemAddressReserve(&g.va, g.va_bytes, 0, 0, 0));
      }
      (i ? icomp : comp) = (uint8_t*)g.va;
    }
  };
  bool ok = true;
  for (size_t sl = 0; ok && sl < p.fs.size(); ++sl) {
    LayerSlot& z = p.ls[sl][l];
    z = LayerSlot{};
    z.ring = (uint8_t*)p.dalloc((size_t)c.window * kSlot, &A);
    z.rec_ring = (uint8_t*)p.dalloc((size_t)std::min(kGemvMaxT, c.window) * kSlot, &A);  // (account: a record's rows)
    z.snap_ring = (uint8_t*)p.dalloc((size_t)c.n_snap * c.window * kSlot, &A);
    ok = z.ring && z.rec_ring && z.snap_ring;
    if (ok && d.kv_source) {
      ranges((int)sl, z.comp, z.icomp);
      const size_t sf = (size_t)std::max(1, d.ratio) * D;
      z.st_kv = (float*)p.dalloc(sf * 4, &A);
      z.st_sc = (float*)p.dalloc(sf * 4, &A);
      z.rec_kv = (float*)p.dalloc(sf * 4, &A);
      z.rec_sc = (float*)p.dalloc(sf * 4, &A);
      z.rec_ckv = (float*)p.dalloc((size_t)kGemvMaxT * D * 4, &A);
      z.rec_csc = (float*)p.dalloc((size_t)kGemvMaxT * D * 4, &A);
      z.snap_kv = (float*)p.dalloc(c.n_snap * sf * 4, &A);
      z.snap_sc = (float*)p.dalloc(c.n_snap * sf * 4, &A);
      ok = z.st_kv && z.st_sc && z.rec_kv && z.rec_sc && z.rec_ckv && z.rec_csc && z.snap_kv && z.snap_sc;
    }
  }
  return ok;
}

int GpuAttn::Impl::layer_kind(const DLayer& d) {
  std::vector<int64_t> k = {d.ratio,     d.kv_src >= 0, d.kv_source,           d.idx_source, d.cand_source,
                            d.uses_cand, !!d.q_norm,    !!d.kv_norm,           !!d.c_norm,   !!d.i_k_norm,
                            !!d.sink,    !!d.wk,        (int64_t)d.wo_a.size()};
  for (const DMat* m : {&d.wq_a, &d.wkv, &d.c_wkv, &d.c_wgate, &d.i_wproj, &d.wq_b, &d.i_wq_b, &d.wo_b})
    k.insert(k.end(), {!!*m, m->N, m->K, m->wf});
  for (const DMat& m : d.wo_a) k.insert(k.end(), {!!m, m.N, m.K, m.wf});
  const auto it = std::find(kinds.begin(), kinds.end(), k);
  if (it != kinds.end()) return (int)(it - kinds.begin());
  kinds.push_back(std::move(k));
  return (int)kinds.size() - 1;
}

bool GpuAttn::register_host(void* q, size_t bytes) {
  p_->drain();
  const cudaError_t e = cuda_mem::host_register(q, bytes, cudaHostRegisterPortable | cudaHostRegisterMapped);
  if (e != cudaSuccess) {
    cudaGetLastError();
    return e == cudaErrorHostMemoryAlreadyRegistered;
  }
  p_->regs.push_back(q);
  void* dv = nullptr;
  if (cudaHostGetDevicePointer(&dv, q, 0) == cudaSuccess && dv)
    p_->maps.push_back({(const uint8_t*)q, (const uint8_t*)q + bytes, (uint8_t*)dv});
  else
    cudaGetLastError();
  return true;
}

}  // namespace xeno
