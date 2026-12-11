// GpuMoe: construction, the resident experts' device memory, registered host memory.
//
// Weight layouts (P16, kernels/cpu/formats.h): 16 output rows per panel, K in chunks of 128.
//  F4 chunk = 16 vectors x 64 B + 64 B scales. Vector v = 4*b + j covers K = 32b + 8j + {0..7} of the chunk:
//     row r owns bytes [4r, 4r+4); byte q holds K = 32b+8j+q (low nibble) and +4 (high nibble). Scales [b][r] e8m0.
//  E8S chunk = 32 vectors x 64 B, vector v covers K = 4v + {0..3}; byte of (row r, q) at 16(r/4) + 8(q/2) + 2(r%4) +
//     q%2. 4 e8m0 bytes per (panel, chunk) after the last chunk: the scale of 32-K sub-block b = vectors 8b..8b+7.
//  GGUF experts: ggml's rows as the file has them (add_expert), or the CPU's panels turned into those rows here.
// The other files: gpu_moe_step.cu (decode / verify steps, their graphs), gpu_moe_prefill.cu (prefill submits, the
// tensor-core path), gpu_moe_stream.cu (streamed experts computed exactly), gpu_moe_submit.cu (submit, driver thread).
#include <cuda.h>
#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <cstdlib>
#include <cstring>

#include "core/trace.h"
#include "kernels/cuda/cuda_mem.h"
#include "kernels/cuda/cuda_trace.h"
#include "kernels/cuda/gpu_moe_impl.cuh"
#include "kernels/cuda/gpu_moe_panels.cuh"

namespace xeno {

using namespace moe_cuda;
using cuda_mem::device_alloc;
using cuda_mem::device_free;
using cuda_mem::host_register;
using cuda_mem::host_unregister;
using cuda_mem::pinned_alloc;
using cuda_mem::pinned_free;

namespace {

// The staging buffers, the decode / prefill partials and h rows, the result rows and the completion flags.
void alloc_step_buffers(GpuMoe::Impl& p) {
  const GpuMoe::Config& c = p.c;
  const int ng = (c.max_tokens + kMaxTok - 1) / kMaxTok;
  const size_t stage = sizeof(Params) * ng + (size_t)c.max_tokens * c.dim * 4 + (size_t)ng * kMaxJobs * sizeof(Ref) +
                       (2 * ng + 2) * 4 + 256;
  XENO_CUDA_CHECK(pinned_alloc(&p.h_stage, stage, cudaHostAllocDefault));
  XENO_CUDA_CHECK(device_alloc(&p.d_stage, stage));
  constexpr int kStepGroups = kMaxExactTok / kMaxTok;
  p.step_bytes = sizeof(Params) * kStepGroups + (size_t)kMaxExactTok * c.dim * 4;
  XENO_CUDA_CHECK(pinned_alloc(&p.h_step, p.step_bytes, cudaHostAllocMapped));
  XENO_CUDA_CHECK(cudaHostGetDevicePointer((void**)&p.v_stage, p.h_step, 0));
  XENO_CUDA_CHECK(pinned_alloc(&p.h_stage2, sizeof(Params) * kStepGroups, cudaHostAllocMapped));
  XENO_CUDA_CHECK(cudaHostGetDevicePointer((void**)&p.v_stage2, p.h_stage2, 0));
  XENO_CUDA_CHECK(device_alloc(&p.d_stage2, sizeof(Params) * kStepGroups));
  const size_t part_bytes = (size_t)kMaxJobs * 8 * 2 * kMaxTok * c.inter * 4;
  const size_t h_bytes = (size_t)std::max(kMaxJobs, kFlatMax) * kMaxTok * c.inter * 4;
  // decode partials [ks_down = 4][kMaxJobs] (moe_down), prefill batches [kGroupsMax][4] (moe_down_b), GGUF prefill sums
  // [max_tokens] (gg_down_e)
  p.ypart_rows = (size_t)std::max(4 * kMaxJobs, kGroupsMax * 4) * kMaxTok;
  if (c.gguf) p.ypart_rows = std::max(p.ypart_rows, (size_t)(c.max_tokens + kMaxTok - 1) / kMaxTok * kMaxTok);
  const size_t yp_bytes = p.ypart_rows * c.dim * 4;
  if (c.gguf) {
    XENO_CUDA_CHECK(device_alloc(&p.d_spare, yp_bytes + h_bytes + part_bytes));
    p.d_ypart = (float*)p.d_spare, p.d_h = p.d_ypart + yp_bytes / 4, p.d_part = p.d_h + h_bytes / 4;
    // the prefill batches' up partials take [kFlatMax][2][kMaxTok][inter] at d_part's start
    const size_t used = (size_t)kFlatMax * 2 * kMaxTok * c.inter * 4;
    p.d_ysh = p.d_part + used / 4;
    p.spare_cap = yp_bytes + h_bytes + std::min(used, part_bytes);
    p.ysh_rows = part_bytes > used ? (part_bytes - used) / ((size_t)c.dim * 4) : 0;
    if (c.max_tokens > kMaxTok) {  // expert-major jobs: up to 16 rows per token
      p.ej_rows = (size_t)c.max_tokens * 16;
      const size_t eb = ej_bytes(c.n_slots, p.ej_rows);
      XENO_CHECK(eb <= used, "the expert-major jobs ({} bytes) exceed their device place ({})", eb, used);
      XENO_CUDA_CHECK(pinned_alloc(&p.h_ej, eb, cudaHostAllocDefault));
    }
    XENO_CUDA_CHECK(
        device_alloc(&p.d_xq, (size_t)std::max(c.max_tokens, kMaxTok) * (c.dim / QK8_1) * sizeof(block_q8_1)));
    for (int i = 0; i < 2; ++i)
      XENO_CUDA_CHECK(device_alloc(
          &p.d_hq[i], (size_t)std::max(kMaxJobs, kFlatMax) * kMaxTok * (c.inter / QK8_1) * sizeof(block_q8_1)));
  } else {
    XENO_CUDA_CHECK(device_alloc(&p.d_part, part_bytes));
    XENO_CUDA_CHECK(device_alloc(&p.d_h, h_bytes));
    XENO_CUDA_CHECK(device_alloc(&p.d_ypart, yp_bytes));
    // a prefill batch's partials take [kGroupsMax][4][kMaxTok] rows at its start, the rest is free there
    const size_t used = (size_t)kGroupsMax * 4 * kMaxTok;
    p.d_ysh = p.d_ypart + used * c.dim;
    p.ysh_rows = p.ypart_rows - used;
  }
  if (c.result_host) {
    XENO_CUDA_CHECK(host_register(c.result_host, (size_t)c.max_tokens * c.dim * 4, cudaHostRegisterMapped));
    p.h_y = (float*)c.result_host;
  } else {
    XENO_CUDA_CHECK(pinned_alloc(&p.h_y, (size_t)c.max_tokens * c.dim * 4, cudaHostAllocMapped));
  }
  XENO_CUDA_CHECK(cudaHostGetDevicePointer((void**)&p.d_y, p.h_y, 0));
  unsigned int* hf = nullptr;  // [0]: the submits' flag, [16]: the exact rows' (a line of their own)
  XENO_CUDA_CHECK(pinned_alloc(&hf, 128, cudaHostAllocMapped));
  hf[0] = hf[16] = 0;
  p.h_flag = hf;
  XENO_CUDA_CHECK(cudaHostGetDevicePointer((void**)&p.d_flag, hf, 0));
  p.h_xflag = hf + 16;
  p.d_xflag = p.d_flag + 16;
  XENO_CUDA_CHECK(device_alloc(&p.d_counter, 256));
  XENO_CUDA_CHECK(cudaMemset(p.d_counter, 0, 256));
  const size_t n = (size_t)(kMaxJobs + kFlatMax) * ((c.inter / 16 + kWarps - 1) / kWarps) * sizeof(unsigned int);
  XENO_CUDA_CHECK(device_alloc(&p.d_upcnt, n));
  XENO_CUDA_CHECK(cudaMemset(p.d_upcnt, 0, n));
}

// The large-M path's scratch, before the experts take the memory: bf16 w1|w3 and w2 of one expert, one tile of
// activations, the large experts' output sums for max_tokens rows; with it the exact F4 path's buffers.
void alloc_large_m(GpuMoe::Impl& p) {
  const GpuMoe::Config& c = p.c;
  if (c.max_tokens <= kMaxTok || cublasCreate(&p.blas) != CUBLAS_STATUS_SUCCESS) return;
  const size_t tile = std::min(c.max_tokens, kBigTile);
  p.big_cap = (size_t)c.max_tokens * 16;
  // [w13 | w2 | x | h | gu | y | sum | cuBLAS workspace] — without its own workspace cuBLAS allocates and frees one
  // per GEMM, and cudaFree synchronises with the device (on node 0's routing thread, every prefill layer)
  const size_t parts[8] = {(size_t)2 * c.inter * c.dim * 2,
                           (size_t)c.dim * c.inter * 2,
                           tile * c.dim * 2,
                           tile * c.inter * 2,
                           tile * 2 * c.inter * 4,
                           tile * c.dim * 4,
                           (size_t)c.max_tokens * c.dim * 4,
                           kBlasWs};
  size_t tot = p.big_cap * 8 + 256;
  for (size_t b : parts) tot += (b + 255) / 256 * 256;
  if (device_alloc(&p.big_mem, tot) != cudaSuccess ||
      pinned_alloc(&p.h_btok, p.big_cap * 8, cudaHostAllocDefault) != cudaSuccess) {
    cudaGetLastError();
    device_free(p.big_mem);
    p.big_mem = nullptr;
    spdlog::warn("GpuMoe: no memory for the large-M (tensor-core) path; prefill uses the GEMV kernels");
    return;
  }
  uint8_t* q = (uint8_t*)p.big_mem;
  void* ws = nullptr;
  void** dst[8] = {(void**)&p.b_w13, (void**)&p.b_w2, (void**)&p.b_x,   (void**)&p.b_h,
                   (void**)&p.b_gu,  (void**)&p.b_y,  (void**)&p.b_sum, &ws};
  for (int i = 0; i < 8; ++i) {
    *dst[i] = q;
    q += (parts[i] + 255) / 256 * 256;
  }
  p.b_tok = (int*)q;
  p.big_ok = cublasSetStream(p.blas, p.stream) == CUBLAS_STATUS_SUCCESS &&
             cublasSetWorkspace(p.blas, ws, kBlasWs) == CUBLAS_STATUS_SUCCESS;
  if (!p.big_ok || c.gguf) return;
  // the exact F4 path (resident F4 experts, streamed F4I ones): int8 x rows, rows' and plain-scale data
  const size_t D = c.dim, I = c.inter, T = c.max_tokens;
  p.big_ok = device_alloc(&p.d_fq, T * D) == cudaSuccess && device_alloc(&p.d_fqs, T * (D / 32) * 4) == cudaSuccess &&
             device_alloc(&p.d_trs, (2 * I + D) * 4) == cudaSuccess &&
             device_alloc(&p.d_ffw, (2 * I + D) / 16) == cudaSuccess &&
             device_alloc(&p.d_ffe, 3 * I * (D / 32)) == cudaSuccess;
  if (!p.big_ok) {
    cudaGetLastError();
    spdlog::warn("GpuMoe: no memory for the exact F4 path; prefill uses the GEMV kernels");
  }
  init_exact_path(p);
}

size_t expert_bytes(const GpuMoe::Config& c, const Job& j) {
  return panel_bytes(j.fmt, c.dim / 128) * (c.inter / 16) + panel_bytes(j.fmt3, c.dim / 128) * (c.inter / 16) +
         panel_bytes(j.fmt2, c.inter / 128) * (c.dim / 16);
}

void set_expert(GpuMoe::Impl& p, int layer, int slot, const Job& j) {
  const size_t key = (size_t)layer * p.c.n_slots + slot;
  if (p.eidx.size() <= key) p.eidx.resize(std::max(key + 1, (size_t)p.c.n_layers * p.c.n_slots), -1);
  p.eidx[key] = (int32_t)p.ejobs.size();
  p.ejobs.push_back(j);
}

// bytes of a panel-slice expert's three matrices as rows (false: not GGUF panels of the size of their rows, or a panel
// plus one row does not fit in the shared memory of k_gguf_panels_to_rows)
bool panel_expert_bytes(const GpuMoe::Impl& p, const GpuMoe::StreamExpert& e, size_t* bm, size_t& tot) {
  const GpuMoe::Config& c = p.c;
  if (!c.gguf) return false;
  tot = 0;
  for (int m = 0; m < 3; ++m) {
    if (!fmt_gg(e.fmt[m]) || e.n[m] <= 0) return false;
    const int N = m < 2 ? c.inter : c.dim, K = m < 2 ? c.dim : c.inter;
    const size_t pb = gguf_panel_bytes(e.fmt[m], K / 128);
    bm[m] = pb * (N / 16);
    if (bm[m] != (size_t)N * gg_row_bytes(e.fmt[m], K) || !gg_conv_rows(pb, p.prop.sharedMemPerBlockOptin))
      return false;
    tot += bm[m];
  }
  return true;
}
// the slices to d, where they become rows: queued on the submits' stream
void queue_panels(GpuMoe::Impl& p, const GpuMoe::StreamExpert& e, const size_t* bm, uint8_t* d) {
  const GpuMoe::Config& c = p.c;
  size_t done = 0;
  for (int m = 0; m < 3; ++m) {
    const int N = m < 2 ? c.inter : c.dim, K = m < 2 ? c.dim : c.inter, nch = K / 128, f = e.fmt[m];
    const size_t pb = gguf_panel_bytes(f, nch);
    for (int k = 0; k < e.n[m]; ++k)
      XENO_CUDA_CHECK(cudaMemcpyAsync(d + done + pb * (size_t)e.r[m][k].strip0, e.r[m][k].rec, e.r[m][k].bytes,
                                      cudaMemcpyHostToDevice, p.stream));
    const int rp = gg_conv_rows(pb, p.prop.sharedMemPerBlockOptin);
    k_gguf_panels_to_rows<<<N / 16, 256, gg_conv_smem(pb, rp), p.stream>>>(d + done, f, nch, pb, rp);
    done += bm[m];
  }
}
Job panel_job(const GpuMoe::StreamExpert& e, const size_t* bm, uint8_t* d) {
  Job j{};
  j.w1 = d, j.w3 = d + bm[0], j.w2 = d + bm[0] + bm[1];
  j.fmt = e.fmt[0], j.fmt3 = e.fmt[1], j.fmt2 = e.fmt[2];
  return j;
}

}  // namespace

bool GpuMoe::available() {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess) return false;
  return n > 0;
}

GpuMoe::GpuMoe(const Config& c) : p_(new Impl) {
  ZoneScopedN("GpuMoe init");
  Impl& p = *p_;
  p.c = c;
  p.dev = c.device;
  p.use_graphs = c.graphs;
  cudaSetDeviceFlags(cudaDeviceScheduleSpin |
                     cudaDeviceMapHost);  // may fail if the context exists; mapping works with UVA
  cudaGetLastError();
  XENO_CUDA_CHECK(cudaSetDevice(p.dev));
  trace::gpu_trace_init();
  XENO_CUDA_CHECK(cudaGetDeviceProperties(&p.prop, p.dev));
  XENO_CUDA_CHECK(cudaStreamCreateWithFlags(&p.stream, cudaStreamNonBlocking));
  XENO_CUDA_CHECK(cudaStreamCreateWithFlags(&p.stream2, cudaStreamNonBlocking));
  XENO_CUDA_CHECK(cudaStreamCreateWithFlags(&p.cstream, cudaStreamNonBlocking));
  XENO_CUDA_CHECK(cudaStreamCreateWithFlags(&p.ystream, cudaStreamNonBlocking));
  XENO_CUDA_CHECK(cudaEventCreateWithFlags(&p.ev_pre, cudaEventDisableTiming));
  XENO_CUDA_CHECK(cudaEventCreateWithFlags(&p.ev_rows, cudaEventDisableTiming));
  XENO_CUDA_CHECK(cudaEventCreateWithFlags(&p.ev_x, cudaEventDisableTiming));
  for (int i = 0; i < 2; ++i) {
    XENO_CUDA_CHECK(cudaEventCreateWithFlags(&p.ev_ty[i], cudaEventDisableTiming));
    XENO_CUDA_CHECK(cudaEventCreateWithFlags(&p.ev_tyc[i], cudaEventDisableTiming));
  }
  for (int i = 0; i < Impl::kREnt; ++i) {
    XENO_CUDA_CHECK(cudaEventCreateWithFlags(&p.ev_load[i], cudaEventDisableTiming));
    XENO_CUDA_CHECK(cudaEventCreateWithFlags(&p.ev_free[i], cudaEventDisableTiming));
  }
  alloc_step_buffers(p);
  if (c.gguf)  // (add_expert_panels: a panel in shared memory)
    XENO_CUDA_CHECK(cudaFuncSetAttribute(k_gguf_panels_to_rows, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         (int)p.prop.sharedMemPerBlockOptin));
  if (c.reuse_stats) p.rstats.assign(c.n_layers, {});
  alloc_large_m(p);
  if (p.use_graphs) make_step_graphs(p);
  p.graphs_new = false;
  p.drv_spin = c.decode_driver;
  if (c.max_tokens > kMaxTok || p.drv_spin) p.drv = std::thread([&p] { p.driver_main(); });
}

GpuMoe::~GpuMoe() {
  if (!p_) return;
  Impl& p = *p_;
  if (p.pending) wait();
  if (p.drv.joinable()) {
    {
      std::lock_guard<std::mutex> lk(p.mu);
      p.stop.store(true);
    }
    p.cv.notify_one();
    p.drv.join();
  }
  for (int t = 0; t <= kMaxExactTok; ++t) {
    if (p.graph_pre[t]) cudaGraphExecDestroy(p.graph_pre[t]);
    for (int b = 0; b < kJobClasses; ++b) {
      if (p.graph[b][t]) cudaGraphExecDestroy(p.graph[b][t]);
      if (p.graph_rest[b][t]) cudaGraphExecDestroy(p.graph_rest[b][t]);
    }
  }
  for (auto& [ge, sn] : p.stage_nodes) cudaGraphDestroy(sn.g);
  for (void* a : p.allocs) device_free(a);
  if (p.d_spare)
    device_free(p.d_spare);
  else
    device_free(p.d_part), device_free(p.d_h), device_free(p.d_ypart);
  for (const void* q :
       {(const void*)p.d_stage, (const void*)p.d_stage2,  (const void*)p.d_xq,    (const void*)p.d_hq[0],
        (const void*)p.d_hq[1], (const void*)p.d_counter, (const void*)p.d_upcnt, (const void*)p.big_mem,
        (const void*)p.d_gf,    (const void*)p.d_rstage,  (const void*)p.d_tq,    (const void*)p.d_tqs,
        (const void*)p.d_trs,   (const void*)p.d_tcs,     (const void*)p.d_twt,   (const void*)p.d_ttok,
        (const void*)p.d_fq,    (const void*)p.d_fqs,     (const void*)p.d_ffw,   (const void*)p.d_ffe,
        (const void*)p.d_ty[0], (const void*)p.d_ty[1]})
    device_free(q);
  for (float* q : p.d_sh) device_free(q);
  for (float* q : p.d_si) device_free(q);
  pinned_free(p.h_stage);
  pinned_free(p.h_step);
  pinned_free(p.h_stage2);
  pinned_free(p.h_ej);
  pinned_free(p.h_btok);
  pinned_free(p.h_flag);
  if (p.c.result_host)
    host_unregister(p.h_y);
  else
    pinned_free(p.h_y);
  host_unregister(p.h_y2);
  host_unregister(p.h_xrows);
  for (int i = 0; i < Impl::kRegMax; ++i)
    if (p.reg_lo[i] && p.reg_own[i]) host_unregister((void*)p.reg_lo[i]);
  for (void* r : p.rec_regs) host_unregister(r);
  for (const auto& [k, r] : p.pins) host_unregister((void*)k);
  if (p.blas) cublasDestroy(p.blas);
  cudaEventDestroy(p.ev_pre);
  cudaEventDestroy(p.ev_rows);
  cudaEventDestroy(p.ev_x);
  for (int i = 0; i < Impl::kREnt; ++i) cudaEventDestroy(p.ev_load[i]), cudaEventDestroy(p.ev_free[i]);
  for (int i = 0; i < 2; ++i) cudaEventDestroy(p.ev_ty[i]), cudaEventDestroy(p.ev_tyc[i]);
  cudaStreamDestroy(p.cstream);
  cudaStreamDestroy(p.ystream);
  cudaStreamDestroy(p.stream2);
  cudaStreamDestroy(p.stream);
  delete p_;
}

const char* GpuMoe::device_name() const { return p_->prop.name; }
size_t GpuMoe::step_reserve_bytes() {
  static const size_t reserve = [] {
    int watchdog = 0;
    cudaDeviceGetAttribute(&watchdog, cudaDevAttrKernelExecTimeout, 0);  // display watchdog (not set on every desktop)
    const bool display = watchdog || getenv("DISPLAY") || getenv("WAYLAND_DISPLAY");
    return display ? size_t(1024) << 20 : size_t(160) << 20;
  }();
  return reserve;
}
size_t GpuMoe::device_bytes() const { return p_->bytes; }
void GpuMoe::set_keep_free(size_t bytes) { p_->c.keep_free = bytes; }
size_t GpuMoe::device_granule() const {
  CUmemAllocationProp prop = {};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = p_->dev;
  size_t g = 0;
  if (cuMemGetAllocationGranularity(&g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || !g)
    fatal("GpuMoe: the device does not report its allocation granularity");
  return g;
}
size_t GpuMoe::free_device_bytes() const {
  size_t fr = 0, tot = 0;
  cudaMemGetInfo(&fr, &tot);
  return fr;
}

bool GpuMoe::add_expert(int layer, int slot, int fmt, const void* w1, const void* w3, const void* w2, int fmt2,
                        int fmt3) {
  ZoneScopedN("GpuMoe upload expert");
  ZoneValue(layer);
  Impl& p = *p_;
  const Config& c = p.c;
  if (fmt2 < 0) fmt2 = fmt;
  if (fmt3 < 0) fmt3 = fmt;
  if ((fmt2 != fmt || fmt3 != fmt) && !(c.gguf && fmt_gg(fmt2) && fmt_gg(fmt3)))
    fatal("GpuMoe::add_expert l{}.{}: formats w1 {}, w3 {}, w2 {}", layer, slot, fmt, fmt3, fmt2);
  if (fmt_gg(fmt) != c.gguf || (!c.gguf && fmt != kF4 && fmt != kE8S))
    fatal(
        "GpuMoe::add_expert l{}.{}: weight format {} has no GPU kernel here (F4 / E8S; with Config::gguf the GGUF "
        "types' rows only)",
        layer, slot, fmt);
  const size_t b1 = panel_bytes(fmt, c.dim / 128) * (c.inter / 16),
               b3 = panel_bytes(fmt3, c.dim / 128) * (c.inter / 16);
  const size_t b2 = panel_bytes(fmt2, c.inter / 128) * (c.dim / 16);
  size_t fr = 0, tot = 0;
  if (cudaMemGetInfo(&fr, &tot) == cudaSuccess && fr < b1 + b3 + b2 + c.keep_free) return false;
  uint8_t* d = nullptr;
  if (device_alloc(&d, b1 + b3 + b2) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  XENO_CUDA_CHECK(cudaMemcpy(d, w1, b1, cudaMemcpyHostToDevice));
  XENO_CUDA_CHECK(cudaMemcpy(d + b1, w3, b3, cudaMemcpyHostToDevice));
  XENO_CUDA_CHECK(cudaMemcpy(d + b1 + b3, w2, b2, cudaMemcpyHostToDevice));
  p.allocs.push_back(d);
  p.bytes += b1 + b3 + b2;
  Job j{};
  j.w1 = d;
  j.w3 = d + b1;
  j.w2 = d + b1 + b3;
  j.fmt = fmt;
  j.fmt2 = fmt2;
  j.fmt3 = fmt3;
  set_expert(p, layer, slot, j);
  return true;
}

bool GpuMoe::expert_range(int layer, int slot, const void*& w, size_t& bytes) const {
  const Impl& p = *p_;
  const Config& c = p.c;
  const size_t key = (size_t)layer * c.n_slots + slot;
  if (layer < 0 || slot < 0 || key >= p.eidx.size() || p.eidx[key] < 0) return false;
  const Job& j = p.ejobs[p.eidx[key]];
  const size_t b1 = panel_bytes(j.fmt, c.dim / 128) * (c.inter / 16),
               b3 = panel_bytes(j.fmt3, c.dim / 128) * (c.inter / 16);
  if (!j.w1 || (const uint8_t*)j.w3 != (const uint8_t*)j.w1 + b1 || (const uint8_t*)j.w2 != (const uint8_t*)j.w3 + b3)
    return false;
  w = j.w1;
  bytes = expert_bytes(c, j);
  return true;
}

bool GpuMoe::register_input(const void* x, size_t bytes) {
  Impl& p = *p_;
  int k = 0;
  while (k < Impl::kRegMax && p.reg_lo[k]) ++k;
  if (k == Impl::kRegMax || !x || !bytes) return false;
  const cudaError_t e = host_register((void*)x, bytes, cudaHostRegisterMapped);
  if (e != cudaSuccess) {
    cudaGetLastError();
    if (e != cudaErrorHostMemoryAlreadyRegistered) return false;
  }
  void* dv = nullptr;
  if (cudaHostGetDevicePointer(&dv, (void*)x, 0) != cudaSuccess) cudaGetLastError(), dv = nullptr;
  p.reg_own[k] = e == cudaSuccess;
  p.reg_lo[k] = (const uint8_t*)x;
  p.reg_hi[k] = p.reg_lo[k] + bytes;
  p.reg_dv[k] = (const uint8_t*)dv;
  return true;
}

bool GpuMoe::add_mirror(void* mem, size_t bytes) {
  Impl& p = *p_;
  if (p.h_y2 || !mem || bytes < (size_t)p.c.max_tokens * p.c.dim * 4) return false;
  if (p.pending) wait();
  if (host_register(mem, bytes, cudaHostRegisterMapped) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  void* d = nullptr;
  if (cudaHostGetDevicePointer(&d, mem, 0) != cudaSuccess || !d) {
    cudaGetLastError();
    host_unregister(mem);
    return false;
  }
  p.h_y2 = (float*)mem;
  p.d_y2 = (float*)d;
  return true;
}

bool GpuMoe::add_expert_panels(int layer, const StreamExpert& e, bool reserve) {
  ZoneScopedN("GpuMoe upload expert panels");
  ZoneValue(layer);
  Impl& p = *p_;
  const Config& c = p.c;
  size_t bm[3], tot = 0;
  if (!panel_expert_bytes(p, e, bm, tot)) return false;
  size_t fr = 0, all = 0;
  if (reserve && cudaMemGetInfo(&fr, &all) == cudaSuccess && fr < tot + c.keep_free) return false;
  uint8_t* d = nullptr;
  if (device_alloc(&d, tot) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  queue_panels(p, e, bm, d);
  p.allocs.push_back(d);
  p.bytes += tot;
  set_expert(p, layer, e.slot, panel_job(e, bm, d));
  return true;
}

bool GpuMoe::replace_expert_panels(int layer_out, int slot_out, int layer, const StreamExpert& e) {
  ZoneScopedN("GpuMoe replace expert panels");
  ZoneValue(layer);
  Impl& p = *p_;
  const Config& c = p.c;
  size_t bm[3], tot = 0;
  if (!panel_expert_bytes(p, e, bm, tot)) return false;
  const size_t ko = (size_t)layer_out * c.n_slots + slot_out, key = (size_t)layer * c.n_slots + e.slot;
  if (ko >= p.eidx.size() || p.eidx[ko] < 0 || key >= p.eidx.size() || p.eidx[key] >= 0) return false;
  const int idx = p.eidx[ko];
  const Job& o = p.ejobs[idx];
  if (expert_bytes(c, o) != tot) return false;
  uint8_t* d = (uint8_t*)o.w1;
  queue_panels(p, e, bm, d);
  p.ejobs[idx] = panel_job(e, bm, d);
  p.eidx[ko] = -1;
  p.eidx[key] = idx;
  return true;
}

void GpuMoe::sync() {
  ZoneScopedN("wait: gpu moe uploads");
  XENO_CUDA_CHECK(cudaStreamSynchronize(p_->stream));
}

uint64_t GpuMoe::weights_hash() const {
  ZoneScoped;
  const Impl& p = *p_;
  XENO_CUDA_CHECK(cudaStreamSynchronize(p.stream));
  uint64_t h = 1469598103934665603ull;
  std::vector<uint8_t> b;
  for (size_t k = 0; k < p.eidx.size(); ++k) {
    if (p.eidx[k] < 0) continue;
    const Job& j = p.ejobs[p.eidx[k]];
    b.resize(expert_bytes(p.c, j));
    XENO_CUDA_CHECK(cudaMemcpy(b.data(), j.w1, b.size(), cudaMemcpyDeviceToHost));
    for (uint8_t v : b) h = (h ^ v) * 1099511628211ull;
  }
  return h;
}
bool GpuMoe::panel_stream() const { return p_->panel_ok && p_->d_rstage; }

bool GpuMoe::remove_expert(int layer, int slot) {
  Impl& p = *p_;
  const Config& c = p.c;
  const size_t key = (size_t)layer * c.n_slots + slot;
  if (key >= p.eidx.size() || p.eidx[key] < 0) return false;
  Job& j = p.ejobs[p.eidx[key]];
  uint8_t* d = (uint8_t*)j.w1;
  for (size_t i = 0; i < p.allocs.size(); ++i)
    if (p.allocs[i] == d) {
      p.allocs[i] = p.allocs.back();
      p.allocs.pop_back();
      break;
    }
  trace::free(d, trace::kMemGpu);
  XENO_CUDA_CHECK(cudaFree(d));
  p.bytes -= expert_bytes(c, j);
  j.w1 = j.w3 = j.w2 = nullptr;
  p.eidx[key] = -1;
  return true;
}

bool GpuMoe::resident(int layer, int slot) const { return p_->expert(layer, slot) != nullptr; }

// ---- registered host memory of the streamed experts' records

void GpuMoe::Impl::pin_unref(uintptr_t k) {
  auto it = pins.find(k);
  if (--it->second.refs > 0) return;
  host_unregister((void*)k);
  pin_bytes -= it->second.end - k;
  pins.erase(it);
}

bool GpuMoe::register_records(void* q, size_t bytes) {
  const cudaError_t e = host_register(q, bytes, cudaHostRegisterPortable);
  if (e != cudaSuccess) {
    cudaGetLastError();
    return e == cudaErrorHostMemoryAlreadyRegistered;
  }
  p_->rec_regs.push_back(q);
  return true;
}

bool GpuMoe::pin(const void* q, size_t bytes) {
  ZoneScopedN("GpuMoe pin");
  Impl& p = *p_;
  std::lock_guard<std::mutex> lk(p.pin_mu);
  const uintptr_t s = (uintptr_t)q & ~(uintptr_t)4095, e = ((uintptr_t)q + bytes + 4095) & ~(uintptr_t)4095;
  std::vector<uintptr_t> held;
  uintptr_t a = s;
  for (auto it = p.pin_at(s); a < e;) {
    if (it != p.pins.end() && it->first <= a) {  // a range already there
      it->second.refs++;
      held.push_back(it->first);
      a = it->second.end;
      ++it;
      continue;
    }
    const uintptr_t b = it == p.pins.end() ? e : std::min(e, it->first);  // the gap before the next range
    if (host_register((void*)a, b - a, cudaHostRegisterPortable) != cudaSuccess) {
      cudaGetLastError();
      for (uintptr_t k : held) p.pin_unref(k);
      return false;
    }
    it = std::next(p.pins.emplace(a, Impl::PinR{b, 1}).first);
    held.push_back(a);
    p.pin_bytes += b - a;
    a = b;
  }
  return true;
}

void GpuMoe::unpin(const void* q, size_t bytes) {
  ZoneScopedN("GpuMoe unpin");
  Impl& p = *p_;
  if (p.pending) wait();  // (no copy from the range in flight)
  {
    ZoneScopedN("wait: gpu moe copies");
    XENO_CUDA_CHECK(cudaStreamSynchronize(p.cstream));
    XENO_CUDA_CHECK(cudaStreamSynchronize(p.stream));
  }
  std::lock_guard<std::mutex> lk(p.pin_mu);
  const uintptr_t s = (uintptr_t)q & ~(uintptr_t)4095, e = ((uintptr_t)q + bytes + 4095) & ~(uintptr_t)4095;
  std::vector<uintptr_t> keys;
  for (auto it = p.pin_at(s); it != p.pins.end() && it->first < e; ++it) keys.push_back(it->first);
  for (uintptr_t k : keys) p.pin_unref(k);
}
size_t GpuMoe::pinned_bytes() const { return p_->pin_bytes; }
size_t GpuMoe::pinned_ranges() const { return p_->pins.size(); }

}  // namespace xeno
