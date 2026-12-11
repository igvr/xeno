// GpuMoe: decode / verify steps (at most kMaxExactTok rows: one or two token groups of kMaxTok). Their kernels run
// with a fixed split (ks_up 8, ks_down 4) and jobs in slot order, so a token's result is the same whatever other
// tokens share its step. The steps are CUDA graphs, made in the constructor for every (job class, T).
#include <spdlog/spdlog.h>

#include <cstddef>
#include <cstring>

#include "core/trace.h"
#include "kernels/cuda/gpu_moe_impl.cuh"
#include "kernels/cuda/gpu_moe_step.cuh"

namespace xeno::moe_cuda {

namespace {

template <int NT>
void launch(GpuMoe::Impl& p, int njobs, int ks_up, int ks_down, const Params* dP, const float* dx, int j0,
            cudaStream_t st) {
  const GpuMoe::Config& c = p.c;
  float* part = p.d_part + (size_t)j0 * ks_up * 2 * kMaxTok * c.inter;
  float* h = p.d_h + (size_t)j0 * kMaxTok * c.inter;
  float* ypart = p.d_ypart + (size_t)j0 * kMaxTok * c.dim;
  dim3 gu((c.inter / 16 + kWarps - 1) / kWarps, ks_up, njobs);
  const int per_up = (c.dim / 128 + ks_up - 1) / ks_up, per_down = (c.inter / 128 + ks_down - 1) / ks_down;
  dim3 gd((c.dim / 16 + kWarps - 1) / kWarps, ks_down, njobs);
  const int si = st == p.stream2 ? 1 : 0;  // the h rows: one buffer per stream
  if (c.gguf) {                            // the input rows are in d_xq (gg_quantize at the call site)
    block_q8_1* hq = p.d_hq[si] + (size_t)j0 * kMaxTok * (c.inter / QK8_1);
    gg_up<NT><<<gu, 32 * kWarps, 0, st>>>(dP, p.d_xq, h, c.dim, c.inter, c.swiglu_limit);
    gg_quantize_h<<<dim3((c.inter + 255) / 256, kMaxTok, njobs), 256, 0, st>>>(dP, h, hq, c.inter);
    gg_down<NT><<<gd, 32 * kWarps, 0, st>>>(dP, hq, ypart, c.dim, c.inter);
  } else {
    moe_up<NT><<<gu, 32 * kWarps, stage_bytes(NT, per_up), st>>>(dP, dx, part, h, c.dim, c.inter, c.swiglu_limit,
                                                                 p.d_upcnt + (size_t)j0 * gu.x);
    moe_down<NT><<<gd, 32 * kWarps, stage_bytes(NT, per_down), st>>>(dP, h, ypart, c.dim, c.inter);
  }
}
// decode-group combine + host flag
void launch_combine(GpuMoe::Impl& p, const Params* dP, int j0 = 0, cudaStream_t st = nullptr) {
  const GpuMoe::Config& c = p.c;
  dim3 gc((c.dim / 4 + kCombineThreads - 1) / kCombineThreads, kMaxTok);
  moe_combine<<<gc, kCombineThreads, 0, st ? st : p.stream>>>(dP, p.d_ypart + (size_t)j0 * kMaxTok * c.dim, p.d_y,
                                                              c.dim, p.d_counter, p.d_flag);
}

void launch_nt(GpuMoe::Impl& p, int nt, int njobs, int ks_up, int ks_down, const Params* dP, const float* dx,
               int j0 = 0, cudaStream_t st = nullptr) {
  if (!st) st = p.stream;
  if (nt <= 1)
    launch<1>(p, njobs, ks_up, ks_down, dP, dx, j0, st);
  else if (nt <= 2)
    launch<2>(p, njobs, ks_up, ks_down, dP, dx, j0, st);
  else if (nt <= 4)
    launch<4>(p, njobs, ks_up, ks_down, dP, dx, j0, st);
  else
    launch<8>(p, njobs, ks_up, ks_down, dP, dx, j0, st);
}

// The kernels of a decode / verify step (T rows: one or two token groups, Params dPP [group]) behind its staged and
// quantised rows dx, on st, the split fixed (ks 8 / 4):
//   kWhole: per group its jobs (slots from 0), then its combine;
//   kPre: per group its one job (slot kPreJob - g), then the groups' combines;
//   kRest: per group its jobs (slots from 0) and its combine, the first one behind the first part's (ev_pre); the
//   groups share the slots, so a second group's jobs follow the first's combine. A lone group's combine only with
//   comb1 (a graph of one group leaves it to enqueue_rest).
// graph: captured with `jobs` job slots per group (blocks beyond a group's njobs exit early); else launched with the
// host Params PP's job counts.
void step_kernels(GpuMoe::Impl& p, int kind, int T, const Params* PP, const Params* dPP, const float* dx, int jobs,
                  cudaStream_t st, bool graph, bool comb1) {
  const int ng = (T + kMaxTok - 1) / kMaxTok;
  for (int g = 0; g < ng; ++g) {
    const int Tg = std::min(kMaxTok, T - g * kMaxTok), nj = kind == kPre ? 1 : graph ? jobs : PP[g].njobs;
    if (nj > 0) launch_nt(p, Tg, nj, 8, 4, dPP + g, dx, kind == kPre ? kPreJob - g : 0, st);
    if (kind == kWhole) launch_combine(p, dPP + g, 0, st);
    if (kind == kRest && (ng > 1 || comb1)) {
      if (g == 0) XENO_CUDA_CHECK(cudaStreamWaitEvent(st, p.ev_pre, graph ? cudaEventWaitExternal : 0));
      launch_combine(p, dPP + g, 0, st);
    }
  }
  if (kind == kPre)
    for (int g = 0; g < ng; ++g) launch_combine(p, dPP + g, kPreJob - g, st);
}

// Graph for a decode / verify step of T rows: maximal grids (blocks beyond njobs / ks exit early; Params are read on
// device). kind: a whole submit; the first part of a two-part step; or the second part's jobs on its stream (one
// group: without the combine, which enqueue_rest launches behind the first part).
cudaGraphExec_t make_graph(GpuMoe::Impl& p, int kind, int T, int max_jobs) {
  ZoneScopedN("GpuMoe graph capture");
  ZoneValue(T);
  const GpuMoe::Config& c = p.c;
  const bool rest = kind == kRest;
  const int ng = (T + kMaxTok - 1) / kMaxTok;
  const size_t px = sizeof(Params) * ng;
  uint8_t* ds = rest ? p.d_stage2 : p.d_stage;
  const cudaStream_t st = rest ? p.stream2 : p.stream;
  const float* dx = (const float*)(p.d_stage + px);  // the second part reads the first part's rows
  cudaGraph_t g;
  GpuMoe::Impl::StageNode sn;
  XENO_CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
  {  // [Params x ng][rows]: each group's Params up to the graph's job slots; the rows from h_step until stage_rows
    const size_t pb = offsetof(Params, jobs) + (size_t)max_jobs * sizeof(Job);
    sn.n0 = (int)((pb + 15) / 16), sn.o1 = (int)(sizeof(Params) / 16), sn.n1 = ng > 1 ? sn.n0 : 0;
    sn.o2 = (int)(px / 16), sn.n2 = rest ? 0 : (int)((size_t)T * c.dim * 4 / 16);
    sn.src = (const uint4*)(rest ? p.v_stage2 : p.v_stage), sn.xs = sn.src + sn.o2, sn.dst = (uint4*)ds;
    sn.quant = c.gguf && !rest;
    if (sn.quant) {
      sn.q = p.d_xq, sn.K = c.dim, sn.nq = (c.dim + 255) / 256, sn.nb = (sn.n0 + sn.n1 + 255) / 256;
      sn.grid = dim3(sn.nb + sn.nq * T), sn.block = dim3(256);
      stage_quant<<<sn.grid, sn.block, 0, st>>>(sn.src, (const float*)sn.xs, sn.dst, sn.n0, sn.o1, sn.n1, sn.nb, sn.K,
                                                sn.nq, sn.q);
    } else {
      sn.grid = dim3((sn.n0 + sn.n1 + sn.n2 + 255) / 256), sn.block = dim3(256);
      stage_in<<<sn.grid, sn.block, 0, st>>>(sn.src, sn.xs, sn.dst, sn.n0, sn.o1, sn.n1, sn.o2, sn.n2);
    }
  }
  if (c.gguf && !rest && !sn.quant) gg_quantize(dx, T, c.dim, c.dim, p.d_xq, st);
  if (kind == kPre) XENO_CUDA_CHECK(cudaEventRecordWithFlags(p.ev_rows, st, cudaEventRecordExternal));
  step_kernels(p, kind, T, nullptr, (const Params*)ds, dx, max_jobs, st, true, false);
  XENO_CUDA_CHECK(cudaStreamEndCapture(st, &g));
  cudaGraphExec_t e = nullptr;
  const cudaError_t r = [&] {
    ZoneScopedN("GpuMoe graph instantiate");
    return cudaGraphInstantiate(&e, g, 0);
  }();
  if (r == cudaSuccess && !rest) {  // stage_in is the graph's one root
    size_t nr = 1;
    XENO_CUDA_CHECK(cudaGraphGetRootNodes(g, &sn.node, &nr));
    XENO_CHECK(nr == 1, "GpuMoe: a step graph with {} roots", nr);
    sn.g = g;
    p.stage_nodes[e] = sn;
  } else {
    XENO_CUDA_CHECK(cudaGraphDestroy(g));
  }
  if (r != cudaSuccess) {  // out of device memory: the graphs so far stay, the other steps launch plainly
    cudaGetLastError();
    p.graphs_new = false;
    spdlog::warn("GpuMoe: no memory for another step graph ({}): the other steps launch their kernels one by one",
                 cudaGetErrorString(r));
    return nullptr;
  }
  return e;
}

// A step graph's rows from xs (device address of mapped host memory: the caller's registered rows, or h_step's)
void stage_rows(GpuMoe::Impl& p, cudaGraphExec_t ge, const void* xs) {
  const auto it = p.stage_nodes.find(ge);
  if (it == p.stage_nodes.end() || it->second.xs == (const uint4*)xs) return;
  GpuMoe::Impl::StageNode& s = it->second;
  s.xs = (const uint4*)xs;
  void* args[] = {(void*)&s.src, (void*)&s.xs, (void*)&s.dst, &s.n0, &s.o1, &s.n1, &s.o2, &s.n2};
  void* qargs[] = {(void*)&s.src, (void*)&s.xs, (void*)&s.dst, &s.n0, &s.o1, &s.n1, &s.nb, &s.K, &s.nq, (void*)&s.q};
  cudaKernelNodeParams kp{};
  kp.func = s.quant ? (void*)stage_quant : (void*)stage_in, kp.gridDim = s.grid, kp.blockDim = s.block;
  kp.kernelParams = s.quant ? qargs : args;
  XENO_CUDA_CHECK(cudaGraphExecKernelNodeSetParams(ge, s.node, &kp));
}

}  // namespace

// Every step graph now, each launched once without work. A graph cannot be instantiated, nor run its kernels for the
// first time, while another one waits on the device — GpuAttn's calls launched ahead of their rows do, until the
// step's FFN is through — so a step that needed a new graph later would wait for itself.
void make_step_graphs(GpuMoe::Impl& p) {
  ZoneScopedN("GpuMoe step graphs");
  constexpr int kStepGroups = kMaxExactTok / kMaxTok;
  const int Tg = std::min(kMaxExactTok, p.c.max_tokens);  // (the staging buffers hold max_tokens rows)
  memset(p.h_step, 0, p.step_bytes);
  memset(p.h_stage2, 0, sizeof(Params) * kStepGroups);
  for (int g = 0; g < kStepGroups; ++g) ((Params*)p.h_step)[g].jtail = ((Params*)p.h_stage2)[g].jtail = -1;
  for (int T = 1; T <= Tg; ++T) {
    if (p.graphs_new) p.graph_pre[T] = make_graph(p, kPre, T, 1);
    for (int b = 0; b < kJobClasses; ++b) {
      if (p.graphs_new) p.graph[b][T] = make_graph(p, kWhole, T, kJobClass[b]);
      if (p.graphs_new) p.graph_rest[b][T] = make_graph(p, kRest, T, kJobClass[b]);
    }
  }
  // (a second part of two groups runs its combines: on the first part's stream here, as moe_combine's block counter
  // allows one combine at a time)
  for (int T = 1; T <= Tg; ++T) {
    if (p.graph_pre[T]) XENO_CUDA_CHECK(cudaGraphLaunch(p.graph_pre[T], p.stream));
    for (int b = 0; b < kJobClasses; ++b) {
      if (p.graph[b][T]) XENO_CUDA_CHECK(cudaGraphLaunch(p.graph[b][T], p.stream));
      if (p.graph_rest[b][T]) XENO_CUDA_CHECK(cudaGraphLaunch(p.graph_rest[b][T], T > kMaxTok ? p.stream : p.stream2));
    }
  }
  {
    ZoneScopedN("wait: gpu moe graphs' first launch");
    XENO_CUDA_CHECK(cudaStreamSynchronize(p.stream));
    XENO_CUDA_CHECK(cudaStreamSynchronize(p.stream2));
  }
}

void build_params(GpuMoe::Impl& p, Params* PP, int layer, int T, const int32_t* tok, const int32_t* slot,
                  const float* wt, int n, unsigned seq) {
  const GpuMoe::Config& c = p.c;
  const int ng = (T + kMaxTok - 1) / kMaxTok;
  std::vector<int>& maxtok = p.maxtok;
  maxtok.assign(ng, 0);
  for (int g = 0; g < ng; ++g) {
    PP[g].t0 = g * kMaxTok;
    PP[g].T = std::min(kMaxTok, T - g * kMaxTok);
    PP[g].njobs = 0;
    PP[g].jtail = -1;
  }
  // Jobs in increasing slot order: moe_down sums every token's experts in job order, so a token's result is then the
  // same whatever other tokens share its group — the step size of a decode / verify step must not change any token's
  // result (speculative decoding's exactness rule; test_step_size).
  // A group's slots as bits: its jobs are the set bits in order, a slot's job the bits below it.
  const int W = (c.n_slots + 63) >> 6;
  p.jmask.assign((size_t)ng * W, 0);
  p.jrank.resize((size_t)ng * W);
  for (int i = 0; i < n; ++i) p.jmask[(size_t)(tok[i] / kMaxTok) * W + (slot[i] >> 6)] |= 1ull << (slot[i] & 63);
  for (int g = 0; g < ng; ++g) {
    Params& P = PP[g];
    for (int w = 0; w < W; ++w) {
      p.jrank[(size_t)g * W + w] = P.njobs;
      for (uint64_t bits = p.jmask[(size_t)g * W + w]; bits; bits &= bits - 1) {
        const int sl = w * 64 + __builtin_ctzll(bits);
        XENO_CHECK(P.njobs < kMaxJobs, "GpuMoe: more than {} experts in one token group", kMaxJobs);
        const Job* e = p.expert(layer, sl);
        XENO_CHECK(e, "GpuMoe: expert ({},{}) not resident", layer, sl);
        Job& J = P.jobs[P.njobs++];  // (the expert's weights and formats; tok / wt are written below up to ntok)
        J.w1 = e->w1, J.w3 = e->w3, J.w2 = e->w2;
        J.fmt = e->fmt, J.fmt2 = e->fmt2, J.fmt3 = e->fmt3;
        J.ntok = 0;
        for (int t = 0; t < kMaxTok; ++t) J.pos[t] = -1;
      }
    }
  }
  for (int i = 0; i < n; ++i) {
    const int g = tok[i] / kMaxTok;
    const size_t k = (size_t)g * W + (slot[i] >> 6);
    Params& P = PP[g];
    Job& J = P.jobs[p.jrank[k] + __builtin_popcountll(p.jmask[k] & ((1ull << (slot[i] & 63)) - 1))];
    J.pos[tok[i] - P.t0] = J.ntok;
    J.tok[J.ntok] = tok[i];
    J.wt[J.ntok] = wt[i];
    J.ntok++;
    maxtok[g] = std::max(maxtok[g], J.ntok);
  }
  for (int g = 0; g < ng; ++g) {
    PP[g].ks_up =
        c.gguf ? 1 : 8;  // fixed split-K (a job-count dependent one makes the partial sums depend on the step size)
    PP[g].ks_down = c.gguf ? 1 : 4;  // GGUF jobs: no K split, the grid's warps share the rows
    PP[g].seq = seq;
  }
}

void enqueue_step(GpuMoe::Impl& p, int layer, const float* x, int T, const int32_t* tok, const int32_t* slot,
                  const float* wt, int n, unsigned seq) {
  ZoneScopedN("GpuMoe submit: step");
  ZoneValue(layer);
  const GpuMoe::Config& c = p.c;
  p.mirrored = false;
  const int ng = (T + kMaxTok - 1) / kMaxTok;
  p.spare_clear();
  uint8_t* const hs = p.h_step;
  Params* PP = (Params*)hs;
  build_params(p, PP, layer, T, tok, slot, wt, n, seq);
  // A verify step of two token groups: only the last group's combine publishes the submit's sequence number, the
  // first re-publishes the previous submit's (the flag's value while this one runs), so ready() cannot see a
  // half-written result.
  if (ng > 1) PP[0].seq = seq - 1;
  std::vector<int>& maxtok = p.maxtok;
  float* hx = (float*)(hs + sizeof(Params) * ng);
  const size_t xbytes = (size_t)T * c.dim * 4;
  cudaGraphExec_t ge = nullptr;
  if ((ng > 1 || PP[0].njobs > 0) && p.use_graphs) {  // decode / verification: one graph launch
    const int b = job_class(std::max(PP[0].njobs, ng > 1 ? PP[1].njobs : 0));
    if (!p.graph[b][T] && p.graphs_new) p.graph[b][T] = make_graph(p, kWhole, T, kJobClass[b]);
    ge = p.graph[b][T];
  }
  // Registered input: a step graph reads the rows where they are (mapped), the other paths DMA them from there (a
  // single row is copied: cheaper than a second DMA call)
  const uint8_t* xv = ge ? p.dev_view(x, xbytes) : nullptr;
  const bool dma_x = !ge && T > 1 && p.registered(x, xbytes);
  if (!xv && !dma_x) memcpy(hx, x, xbytes);
  if (ge) {
    stage_rows(p, ge, xv ? (const void*)xv : (const void*)(p.v_stage + sizeof(Params) * ng));
    XENO_CUDA_CHECK(cudaGraphLaunch(ge, p.stream));
    return;
  }
  // without a graph: the staging, then the kernels
  const size_t px = sizeof(Params) * ng;
  if (dma_x) {
    XENO_CUDA_CHECK(cudaMemcpyAsync(p.d_stage, hs, px, cudaMemcpyHostToDevice, p.stream));
    XENO_CUDA_CHECK(cudaMemcpyAsync(p.d_stage + px, x, xbytes, cudaMemcpyHostToDevice, p.stream));
  } else {
    XENO_CUDA_CHECK(cudaMemcpyAsync(p.d_stage, hs, px + xbytes, cudaMemcpyHostToDevice, p.stream));
  }
  const Params* dPP = (const Params*)p.d_stage;
  const float* dx = (const float*)(p.d_stage + px);
  if (c.gguf) gg_quantize(dx, T, c.dim, c.dim, p.d_xq, p.stream);
  if (ng == 1) {
    if (PP[0].njobs > 0)
      launch_nt(p, std::max(maxtok[0], T), PP[0].njobs, PP[0].ks_up, PP[0].ks_down, dPP, dx, 0, nullptr);
    launch_combine(p, dPP);  // njobs = 0: the combine writes zeros
  } else {
    // A verify step of two token groups (9 .. 16 tokens: the engine verifies up to 15 drafts in one forward). Each
    // group goes through the decode kernels with the decode split, one after the other on the stream — the arithmetic
    // of a one-group step, so a token's result is the same whether it was verified among 15 others or decoded alone.
    step_kernels(p, kWhole, T, PP, dPP, dx, 0, p.stream, false, true);
  }
  XENO_CUDA_CHECK(cudaGetLastError());
}

// The first part of a two-part step: per token group g one job (the group's rows, weight 1) in slot kPreJob - g, the
// rows uploaded, and its sums published as the step's result — the whole result when the second part has nothing to
// add.
void enqueue_pre(GpuMoe::Impl& p, int layer, const float* x, int T, const int32_t* tok, const int32_t* slot,
                 const float* wt, int n, unsigned seq) {
  ZoneScopedN("GpuMoe submit: step part 1");
  ZoneValue(layer);
  const GpuMoe::Config& c = p.c;
  p.mirrored = false;
  p.spare_clear();
  const int ng = (T + kMaxTok - 1) / kMaxTok;
  const size_t px = sizeof(Params) * ng;
  Params* PP = (Params*)p.h_step;
  build_params(p, PP, layer, T, tok, slot, wt, n, seq);
  if (ng > 1) PP[0].seq = seq - 1;  // (as enqueue_step's steps of two groups)
  const size_t xbytes = (size_t)T * c.dim * 4;
  const cudaGraphExec_t ge = !p.use_graphs ? nullptr : p.graph_pre[T];
  const uint8_t* xv = ge ? p.dev_view(x, xbytes) : nullptr;  // (as enqueue_step's)
  const bool dma_x = !ge && T > 1 && p.registered(x, xbytes);
  if (!xv && !dma_x) memcpy(p.h_step + px, x, xbytes);
  if (ge) {
    stage_rows(p, ge, xv ? (const void*)xv : (const void*)(p.v_stage + px));
    XENO_CUDA_CHECK(cudaGraphLaunch(ge, p.stream));
    XENO_CUDA_CHECK(cudaEventRecord(p.ev_pre, p.stream));
    return;
  }
  if (dma_x) {
    XENO_CUDA_CHECK(cudaMemcpyAsync(p.d_stage, p.h_step, px, cudaMemcpyHostToDevice, p.stream));
    XENO_CUDA_CHECK(cudaMemcpyAsync(p.d_stage + px, x, xbytes, cudaMemcpyHostToDevice, p.stream));
  } else {
    XENO_CUDA_CHECK(cudaMemcpyAsync(p.d_stage, p.h_step, px + xbytes, cudaMemcpyHostToDevice, p.stream));
  }
  const float* dx = (const float*)(p.d_stage + px);
  if (c.gguf) gg_quantize(dx, T, c.dim, c.dim, p.d_xq, p.stream);
  XENO_CUDA_CHECK(cudaEventRecord(p.ev_rows, p.stream));
  step_kernels(p, kPre, T, PP, (const Params*)p.d_stage, dx, 1, p.stream, false, true);
  XENO_CUDA_CHECK(cudaEventRecord(p.ev_pre, p.stream));
  XENO_CUDA_CHECK(cudaGetLastError());
}

// The second part: the step's other jobs from slot 0, beside the first part (its own stream and upload). A group's
// combine runs when both parts' sums are there and adds the first part's job last, the place that job has in a
// one-part step (the highest slot: submit_pre). Its rows are the first part's (submit checked that they are these).
void enqueue_rest(GpuMoe::Impl& p, int layer, const float*, int T, const int32_t* tok, const int32_t* slot,
                  const float* wt, int n, unsigned seq) {
  ZoneScopedN("GpuMoe submit: step part 2");
  ZoneValue(layer);
  const int ng = (T + kMaxTok - 1) / kMaxTok;
  const size_t px = sizeof(Params) * ng;
  Params* PP = (Params*)p.h_stage2;
  build_params(p, PP, layer, T, tok, slot, wt, n, seq);
  int mj = 0;
  for (int g = 0; g < ng; ++g) {  // (every group's jobs stay below the first part's slots)
    XENO_CHECK(PP[g].njobs <= kPreJob + 1 - ng, "GpuMoe: {} experts in one two-part step's group", PP[g].njobs);
    PP[g].jtail = kPreJob - g;
    mj = std::max(mj, PP[g].njobs);
  }
  if (ng > 1) PP[0].seq = seq - 1;
  const Params* dP = (const Params*)p.d_stage2;
  const float* dx = (const float*)(p.d_stage + px);
  const int b = job_class(mj);
  if (p.use_graphs && !p.graph_rest[b][T] && p.graphs_new) p.graph_rest[b][T] = make_graph(p, kRest, T, kJobClass[b]);
  XENO_CUDA_CHECK(cudaStreamWaitEvent(p.stream2, p.ev_rows, 0));
  if (p.use_graphs && p.graph_rest[b][T]) {
    XENO_CUDA_CHECK(cudaGraphLaunch(p.graph_rest[b][T], p.stream2));
    if (ng == 1) {
      XENO_CUDA_CHECK(cudaStreamWaitEvent(p.stream2, p.ev_pre, 0));
      launch_combine(p, dP, 0, p.stream2);
    }
  } else {
    XENO_CUDA_CHECK(cudaMemcpyAsync(p.d_stage2, p.h_stage2, px, cudaMemcpyHostToDevice, p.stream2));
    step_kernels(p, kRest, T, PP, dP, dx, 0, p.stream2, false, true);
  }
  XENO_CUDA_CHECK(cudaGetLastError());
}

}  // namespace xeno::moe_cuda
