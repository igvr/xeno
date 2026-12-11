// GpuAttn: every kernel launch. A layer's call is three parts: enq_in (the input rows and projections of all its
// rows), enq_state (one conversation's rows: queries, window entries, compressor, indexer, attention) and enq_out (the
// output projections, the output rows and the completion flag). The same code runs plainly or under graph capture: with
// launch values (dyn) the kernels read the position, the call's number and the addresses from device memory, and the
// grids that depend on the position are fixed at their largest.
#include <spdlog/spdlog.h>

#include <cmath>

#include "core/trace.h"
#include "kernels/cuda/gpu_attn_attend.cuh"
#include "kernels/cuda/gpu_attn_control.cuh"
#include "kernels/cuda/gpu_attn_impl.cuh"
#include "kernels/cuda/gpu_attn_index.cuh"
#include "kernels/cuda/gpu_attn_linear.cuh"
#include "kernels/cuda/gpu_attn_state.cuh"

namespace xeno {

namespace attn_cuda {

void init_kernels(GpuAttn::Impl&) {
  const float v[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
  XENO_CUDA_CHECK(cudaMemcpyToSymbol(c_e2m1, v, sizeof v));
  for (auto f : {attn_kernel<1, true>, attn_kernel<2, true>, attn_kernel<4, true>, attn_kernel<1, false, 2>,
                 attn_kernel<2, false, 1>})
    XENO_CUDA_CHECK(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024));
  gemv_kernels([](auto f) {
    XENO_CUDA_CHECK(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024));
    XENO_CUDA_CHECK(
        cudaFuncSetAttribute(f, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
  });
  // One split of an SM's L1 / shared memory for every kernel here (all of it shared memory: the attention kernels
  // need that much): a kernel that asks for another split than the kernels running on an SM waits until they have
  // ended, so a call's side read (and the next layer's preload) would hold the call's kernels back instead of running
  // beside them.
  const void* fs[] = {(const void*)attn_kernel<1, true>,
                      (const void*)attn_kernel<2, true>,
                      (const void*)attn_kernel<4, true>,
                      (const void*)attn_kernel<1, false, 2>,
                      (const void*)attn_kernel<2, false, 1>,
                      (const void*)gemv_reduce,
                      (const void*)qnorm_rows,
                      (const void*)q_post,
                      (const void*)iq_post,
                      (const void*)kv_entries,
                      (const void*)ring_commit,
                      (const void*)ring_record,
                      (const void*)comp_blocks,
                      (const void*)comp_tail,
                      (const void*)attn_merge,
                      (const void*)idx_scores,
                      (const void*)idx_select,
                      (const void*)idx_cand,
                      (const void*)rec_state_k,
                      (const void*)round_rows_k,
                      (const void*)wait_go,
                      (const void*)wait_phase,
                      (const void*)preload_k,
                      (const void*)side_read_k,
                      (const void*)rows_in,
                      (const void*)flag_kernel,
                      (const void*)dequant_e8s,
                      (const void*)dequant_bf16p,
                      (const void*)dequant_q5k,
                      (const void*)dequant_q8b,
                      (const void*)dequant_q6k,
                      (const void*)rollback_k,
                      (const void*)idx_scores_rows<8>,
                      (const void*)idx_scores_rows<16>};
  for (const void* f : fs)
    XENO_CUDA_CHECK(
        cudaFuncSetAttribute(f, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
  for (const void* f : {(const void*)idx_scores_rows<8>, (const void*)idx_scores_rows<16>})
    XENO_CUDA_CHECK(
        cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)idx_rows_smem(kIdxRowsCta)));
}

}  // namespace attn_cuda

namespace {
__global__ void bf16_to_f32_k(const __nv_bfloat16* __restrict__ x, float* __restrict__ y, size_t n) {
  const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) y[i] = __bfloat162float(x[i]);
}
}  // namespace

// ---- projections

void GpuAttn::Impl::linear_gemm(const DMat& m, const __nv_bfloat16* x, int64_t ldx, int T, float* y, int64_t ldy) {
  dequant(m, dB);
  const float one = 1.f, zero = 0.f;
  XENO_CUBLAS_CHECK(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, m.N, T, m.K, &one, dB, CUDA_R_16BF, m.K, x,
                                 CUDA_R_16BF, (int)ldx, &zero, y, CUDA_R_32F, (int)ldy, CUBLAS_COMPUTE_32F,
                                 CUBLAS_GEMM_DEFAULT));
}
void GpuAttn::Impl::dequant(const DMat& m, __nv_bfloat16* out) {
  if (m.wf == kWBF16)
    dequant_bf16p<<<1360, 256, 0, st>>>(m.d, m.N, m.K, out);
  else if (m.wf == kWQ5K)
    dequant_q5k<<<1360, 256, 0, st>>>(m.d, m.N, m.K, out);
  else if (m.wf == kWQ8B)
    dequant_q8b<<<1360, 256, 0, st>>>(m.d, m.N, m.K, out);
  else if (m.wf == kWQ6K)
    dequant_q6k<<<1360, 256, 0, st>>>(m.d, m.N, m.K, out);
  else
    dequant_e8s<<<1360, 256, 0, st>>>(m.d, m.N, m.K, out);
}
void GpuAttn::Impl::linear_gemv(const LJob* jobs, int nj, int T, volatile unsigned* flag, const Dyn* dyn,
                                unsigned* phase, const QEpi* qe) {
  GJobs gj{};
  RJobs rj{};
  if (qe) gj.q = *qe;
  size_t off = 0;
  int maxk = 0, nr = 0, maxn = 0, nb = 0;
  bool gguf = false;
  bool q5k = false, kq = false;
  for (int i = 0; i < nj; ++i) {
    const int wf = jobs[i].m->wf;
    gguf |= wf == kWQ5K || wf == kWQ8B || wf == kWQ6K, q5k |= wf == kWQ5K, kq |= wf == kWQ5K || wf == kWQ6K;
  }
  const int rows = kGemvRows, warps = gemv_warps(std::min(rows, T), gguf);
  for (int i = 0; i < nj; ++i) {
    const DMat& m = *jobs[i].m;
    const int kc = jobs[i].kc > 0 && jobs[i].kc < m.K / 128 ? jobs[i].kc : 0, ke = kc ? kc * 128 : m.K;
    const int ks = ks_of(ke), bp = (m.N / 16 + warps - 1) / warps;
    const bool dir = ks == 1 && !jobs[i].yb && !jobs[i].yh[0];
    // the kernel writes the rows (direct), or its partials (one for ks = 1) for the reduce
    gj.j[i] = {m.d,
               jobs[i].x,
               jobs[i].xb,
               dpart + off,
               dir ? jobs[i].y : dpart + off,
               m.N,
               m.K,
               ks,
               (int)jobs[i].ldx,
               dir ? (int)jobs[i].ldy : m.N,
               m.wf,
               nb,
               bp,
               kc,
               m.wi};
    nb += ks * bp;
    if (!dir) {
      rj.j[nr++] = {dpart + off, jobs[i].y, jobs[i].yb,       {jobs[i].yh[0], jobs[i].yh[1]},
                    m.N,         ks,        (int)jobs[i].ldy, (int)jobs[i].ldh};
      maxn = std::max(maxn, m.N);
      off += (size_t)ks * T * m.N;
    }
    maxk = std::max(maxk, (ke / 128 + ks - 1) / ks * 128);
  }
  XENO_CHECK(off <= part_floats, "GpuAttn: GEMV partials {} floats > {}", off, part_floats);
  gj.n = nj;
  gj.dyn = dyn;
  rj.n = nr;
  for (int t0 = 0; t0 < T; t0 += rows) {
    const int nt = std::min(rows, T - t0);
    // Q5K / Q6K: the warps' scales after the rows, then (Q5K) the rows' sums of 4 K if the block still fits twice on
    // an SM
    size_t sm = (size_t)nt * maxk * 4;
    gj.kq_sw = kq ? (int)(sm / 4) : 0;
    if (kq) sm += (size_t)warps * 128 * 4;
    gj.q5k_sum = q5k && sm + (size_t)nt * maxk <= kGemvSmemTwo ? (int)(sm / 4) : 0;
    if (gj.q5k_sum) sm += (size_t)nt * maxk;
    gemv_launch(nt, warps, nb, sm, st, gj, T, t0);
  }
  if (!nr) {
    if (phase) flag_kernel<<<1, 1, 0, st>>>(phase, seq, dyn);
    return;
  }
  rj.counter = flag ? d_counter : nullptr;
  rj.flag = flag;
  rj.seq = seq;
  rj.dyn = dyn;
  rj.phase = phase;
  gemv_reduce<<<dim3((maxn + 255) / 256, T, nr), 256, 0, st>>>(rj, T);
}

// ---- a call's three parts

void GpuAttn::Impl::enq_in(int l, int T, const void* x, int64_t ldx, bool x_bf16, bool kv_only, const Dyn* dyn,
                           int qpos) {
  Impl& p = *this;
  const Config& c = p.c;
  DLayer& d = p.L[l];
  const int D = c.head_dim, H = c.n_heads;
  cudaStream_t st = p.st;
  const bool gemv = T <= kGemvMaxT, graph = dyn != nullptr;
  {
    const size_t es = x_bf16 ? 2 : 4, rb = (size_t)c.dim * es, sb = (size_t)ldx * es;
    void* dst = x_bf16 ? (void*)p.dX : (void*)p.dout;  // fp32 rows: through the output rows' scratch
    const uint8_t* xv = graph ? (const uint8_t*)p.dev_view((const float*)x, (size_t)(T - 1) * sb + rb) : nullptr;
    if (xv && rb % 16 == 0 && sb % 16 == 0 && (uintptr_t)xv % 16 == 0) {
      const int n = (int)(rb / 16);
      rows_in<<<dim3((n + 255) / 256, T), 256, 0, st>>>((const uint4*)xv, (int64_t)(sb / 16), (uint4*)dst, n);
    } else {
      XENO_CUDA_CHECK(cudaMemcpy2DAsync(dst, rb, x, sb, rb, T, cudaMemcpyHostToDevice, st));
    }
    if (!x_bf16) round_rows(p.dout, p.dX, nullptr, (size_t)T * c.dim, st);
  }
  // ---- input projections
  {
    Impl::LJob jobs[5];
    int nj = 0;
    auto add = [&](const DMat& m, float* y) {
      if (m) jobs[nj++] = {&m, nullptr, c.dim, y, m.N, p.dX};
    };
    if (!kv_only) add(d.wq_a, p.dqa);
    add(d.wkv, p.dkv);
    add(d.c_wkv, p.dckv);
    add(d.c_wgate, p.dcsc);
    if (!kv_only) add(d.i_wproj, p.diw);
    if (gemv)
      p.linear_gemv(jobs, nj, T, nullptr, dyn);
    else
      for (int i = 0; i < nj; ++i) p.linear_gemm(*jobs[i].m, p.dX, c.dim, T, jobs[i].y, jobs[i].ldy);
  }
  p.br = T == 1 && !kv_only;
  if (p.br) XENO_CUDA_CHECK(cudaEventRecord(p.ev_fork, st));
  p.q_fused = false;
  if (!kv_only) {
    qnorm_rows<<<T, 256, 0, st>>>(p.dqa, c.q_lora, d.q_norm, c.q_lora, c.eps, p.dQR, nullptr,
                                  gemv ? p.d_phase + 1 : nullptr, p.seq, dyn);
    if (gemv) {
      Impl::LJob jobs[2];
      int nj = 0;
      jobs[nj++] = {&d.wq_b, nullptr, c.q_lora, p.dqf, (int64_t)H * D, p.dQR};
      if (d.i_wq_b) jobs[nj++] = {&d.i_wq_b, nullptr, c.q_lora, p.diqf, (int64_t)c.index_heads * c.index_dim, p.dQR};
      // one conversation's rows: the GEMV writes the queries (its rows' positions are known), no q_post
      p.q_fused = qpos >= 0 && direct(jobs[0]);
      const QEpi qe{p.dQ, p.drope[d.ratio ? 1 : 0], p.f_rope_lo, 0, qpos, D, c.rope_dim, dyn};
      p.linear_gemv(jobs, nj, T, nullptr, dyn, nullptr, p.q_fused ? &qe : nullptr);
    } else {
      p.linear_gemm(d.wq_b, p.dQR, c.q_lora, T, p.dqf, (int64_t)H * D);
      if (d.i_wq_b) p.linear_gemm(d.i_wq_b, p.dQR, c.q_lora, T, p.diqf, (int64_t)c.index_heads * c.index_dim);
    }
  }
}

namespace {

// The indexer of an index source's call: the scores of the visible compressed positions and their top-k selection
// (+ the candidate blocks at the candidate source), in row groups that fit the score buffer.
void enq_indexer(GpuAttn::Impl& p, const DLayer& d, int pos, int T, int row0, const __nv_bfloat16* dIQ,
                 const float* diw, const Dyn* dyn) {
  const GpuAttn::Config& c = p.c;
  const LayerSlot& kss = p.S(d.kv_src);
  const cudaStream_t st = p.st;
  const bool g = dyn != nullptr;
  const int r = d.ratio;
  const int64_t nvis_max = ((int64_t)pos + T) / r;
  if (!g && nvis_max <= c.index_topk && !d.cand_source) {  // every row sees <= K keys: all selected
    SelArgs sa{pos,      r,       c.index_topk, row0,         0,     p.dsc,  0, p.dsel, p.dnsel,
               p.dcmask, p.dcall, p.cm_words,   c.cand_block, false, nullptr};
    idx_select<<<T, kSelThreads, 0, st>>>(sa);
    return;
  }
  // graphs: rows of the longest context (one score row group), keys per CTA from the step's visible keys
  const int64_t nv_cap = g ? (int64_t)c.max_seq / r + 1 : nvis_max;
  const int64_t ld = (nv_cap + 63) / 64 * 64;
  const int rows = (int)std::max<int64_t>(1, std::min<int64_t>(T, (int64_t)p.sc_floats / ld));
  XENO_CHECK(c.index_dim == 128 && c.index_heads <= 32, "idx_scores: index_dim {} (128), index_heads {} (<= 32)",
             c.index_dim, c.index_heads);
  for (int t0 = 0; t0 < T; t0 += rows) {
    const int nr = std::min(rows, T - t0);
    // rows that score the same keys share a CTA's loads of them (idx_scores_rows); a masked layer's rows with
    // candidate lists score their own keys
    const bool share = !(d.uses_cand && p.dclist);
    const int rc = share ? std::min(nr, kIdxRowsCta) : 1, nx = (nr + rc - 1) / rc;
    // keys per CTA: about 512 CTAs in all (decode: many CTAs over one row's keys), 64 .. 1024 keys each
    const int64_t per_row = std::max<int64_t>(1, 512 / nx);
    const int kpc = g ? 0 : (int)std::clamp<int64_t>((nvis_max + per_row - 1) / per_row + 63, 64, 1024) / 64 * 64;
    const unsigned gy = g ? (unsigned)per_row : (unsigned)((nvis_max + kpc - 1) / kpc);
    const int64_t ld_b = (ld + c.cand_block - 1) / c.cand_block + 1;
    const bool bm = d.cand_source && r == 1 && c.cand_block == 8;  // a block of the maxima = an n-tile of the scores
    IdxArgs ia{
        T,   pos, r,   c.index_heads, c.index_dim, dIQ,  diw,          kss.icomp,   p.dsc,       ld,
        t0,  kpc, dyn, p.dclist,      p.dcall,     row0, c.cand_block, c.cand_topk, d.uses_cand, bm ? p.dbm : nullptr,
        ld_b};
    ia.nr = nr;
    if (share && T <= GpuAttn::kGemvMaxT)
      idx_scores_rows<8><<<dim3(nx, gy), 32 * 8, idx_rows_smem(rc), st>>>(ia, rc);
    else if (share)
      idx_scores_rows<16><<<dim3(nx, gy), 32 * 16, idx_rows_smem(rc), st>>>(ia, rc);
    else
      idx_scores<<<dim3(nr, gy), 128, 0, st>>>(ia);
    SelArgs sa{pos,      r,       c.index_topk, row0,         t0,          p.dsc, ld,       p.dsel,     p.dnsel,
               p.dcmask, p.dcall, p.cm_words,   c.cand_block, d.uses_cand, dyn,   p.dclist, c.cand_topk};
    if (d.cand_source) idx_cand<<<nr, kSelThreads, 0, st>>>(sa, c.cand_topk, p.dbm, ld_b, p.dcmask, p.dcall, bm);
    idx_select<<<nr, kSelThreads, 0, st>>>(sa);
  }
}

}  // namespace

void GpuAttn::Impl::enq_state(int l, int pos, int T, int r0, bool kv_only, const Dyn* dyn, bool o_last) {
  Impl& p = *this;
  const Config& c = p.c;
  const DLayer& d = p.L[l];
  const LayerSlot& s = p.S(l);
  const int D = c.head_dim, H = c.n_heads, R = c.rope_dim, W = c.window;
  // the call's first row within the forward: its rows of the selection scratch, which the layers of a forward share (a
  // candidate source's masks, read by the layers after it). A graph holds row 0 and takes the rows from its launch
  // values (dyn_of), so it serves whichever of a step's rows a call holds.
  const int row0 = dyn ? 0 : pos - p.f_pos;
  cudaStream_t st = p.st;
  const bool g = dyn != nullptr;
  const float* rope = p.drope[d.ratio ? 1 : 0];
  const bool gemv = T <= kGemvMaxT;
  const size_t qk = (size_t)H * D, ik = (size_t)std::max(1, c.index_heads * c.index_dim);
  // The side read's gate after the second input projections: q_post, or the attention kernel in an index source's
  // call of several rows — such a call is bound by its kernels' arithmetic, and a read beside the indexer takes SM
  // time from it; a one-row call is bound by the device's memory, which the read keeps busy.
  const bool side_late = d.idx_source && T > 1;
  float *dqf = p.dqf + r0 * qk, *diqf = p.diqf + r0 * ik, *diw = p.diw + (size_t)r0 * std::max(1, c.index_heads);
  float *dkv = p.dkv + (size_t)r0 * D, *dckv = p.dckv + (size_t)r0 * D, *dcsc = p.dcsc + (size_t)r0 * D;
  __nv_bfloat16 *dQ = p.dQ + r0 * qk, *dIQ = p.dIQ + r0 * ik, *dO = p.dO + r0 * qk;
  uint8_t* dkve = p.dkve + (size_t)r0 * kSlot;
  // (the gate's word: q_post's; when wq_b's GEMV wrote the queries, the next kernel's behind it: kv_entries', or with
  // the state kernels on the branch iq_post's or the attention's)
  unsigned* q_phase = !kv_only && r0 == 0 && gemv && !side_late ? p.d_phase : nullptr;
  const bool br = p.br && !kv_only;
  unsigned* q_phase_late = p.q_fused && br ? q_phase : nullptr;
  if (!kv_only) {
    if (!p.q_fused) q_post<<<dim3(T, H), 64, 0, st>>>(dqf, H, D, R, rope, p.f_rope_lo, pos, dQ, dyn, q_phase, p.seq);
    if (d.i_wq_b) {
      const float ws = (1.f / std::sqrt((float)c.index_dim)) * (1.f / std::sqrt((float)c.index_heads));
      iq_post<<<T, 128, 0, st>>>(diqf, c.index_heads, c.index_dim, R, rope, p.f_rope_lo, pos, dIQ, diw, ws, dyn,
                                 q_phase_late, p.seq);
    }
  }
  // the state kernels on the branch beside wq_b's GEMV (enq_in forked)
  cudaStream_t ss = br ? p.st_br : st;
  if (br) XENO_CUDA_CHECK(cudaStreamWaitEvent(p.st_br, p.ev_fork, 0));
  // ---- state: record, window entries, compressor
  if (p.f_rec) {  // the slots, carried rows and compressor rows a rollback restores / replays
    const int t0 = std::max(0, T - W);
    const int rr = g ? 0 : p.rec_rows(l, pos);  // (graphs: in the launch values, dyn_of)
    ring_record<<<T - t0, 64, 0, ss>>>(s.ring, s.rec_ring + (size_t)rr * kSlot, W, pos, t0, T, dyn);
    if (d.kv_source) {
      const size_t sf = (size_t)std::max(1, d.ratio) * D;
      if (g) {
        const int n = (int)std::max(sf, (size_t)T * D);
        rec_state_k<<<(n + 255) / 256, 256, 0, ss>>>(dyn, dckv, dcsc, (int)sf, T * D);
      } else {
        if (!rr) {
          XENO_CUDA_CHECK(cudaMemcpyAsync(s.rec_kv, s.st_kv, sf * 4, cudaMemcpyDeviceToDevice, ss));
          XENO_CUDA_CHECK(cudaMemcpyAsync(s.rec_sc, s.st_sc, sf * 4, cudaMemcpyDeviceToDevice, ss));
        }
        XENO_CUDA_CHECK(
            cudaMemcpyAsync(s.rec_ckv + (size_t)rr * D, dckv, (size_t)T * D * 4, cudaMemcpyDeviceToDevice, ss));
        XENO_CUDA_CHECK(
            cudaMemcpyAsync(s.rec_csc + (size_t)rr * D, dcsc, (size_t)T * D * 4, cudaMemcpyDeviceToDevice, ss));
      }
    }
  }
  kv_entries<<<T, 128, 0, ss>>>(dkv, D, R, d.kv_norm, c.eps, rope, p.f_rope_lo, pos, dkve, dyn,
                                p.q_fused && !br ? q_phase : nullptr, p.seq);
  if (d.kv_source) {
    const int r = d.ratio;
    const int64_t b0 = pos / r, b1 = ((int64_t)pos + T) / r;
    const unsigned nb = g ? (unsigned)(T / r + 1) : (unsigned)(b1 - b0);  // graphs: the most a step completes
    if (nb > 0) {
      CompArgs a{dckv,    dcsc, s.st_kv, s.st_sc,     d.c_norm, d.i_k_norm, d.wk, p.drope[1], p.f_rope_lo, s.comp,
                 s.icomp, D,    R,       c.index_dim, r,        pos,        b0,   c.eps,      dyn,         T};
      comp_blocks<<<nb, std::max(D, 128), 0, ss>>>(a);
    }
    if (r > 1) comp_tail<<<std::min(T, r), 256, 0, ss>>>(dckv, dcsc, s.st_kv, s.st_sc, D, r, pos, T, dyn);
  }
  if (br) {
    XENO_CUDA_CHECK(cudaEventRecord(p.ev_join, p.st_br));
    XENO_CUDA_CHECK(cudaStreamWaitEvent(st, p.ev_join, 0));
  }
  if (kv_only) {
    const int t0 = std::max(0, T - W);
    ring_commit<<<T - t0, 64, 0, st>>>(dkve, s.ring, W, pos, t0, T, dyn);
    return;
  }
  // ---- indexer
  if (d.idx_source) enq_indexer(p, d, pos, T, row0, dIQ, diw, dyn);
  // ---- attention
  {
    const LayerSlot& kss = d.ratio ? p.S(d.kv_src) : s;
    AttnArgs a{};
    a.T = T;
    a.pos = pos;
    a.row0 = row0;
    a.H = H;
    a.D = D;
    a.R = R;
    a.W = W;
    a.K = c.index_topk;
    a.q = dQ;
    a.ring = s.ring;
    a.kve = dkve;
    a.comp = d.ratio ? kss.comp : nullptr;
    a.sel = d.ratio ? p.dsel : nullptr;
    a.nsel = d.ratio ? p.dnsel : nullptr;
    a.win_lo = (p.f_win_lo >= 0 && l > p.f_dec0) ? p.f_win_lo : -1;
    a.sink = d.sink;
    a.rope = rope;
    a.rope_lo = p.f_rope_lo;
    a.scale = 1.f / std::sqrt((float)D);
    a.oq = c.o_act_quant;
    a.o = dO;
    a.dyn = dyn;
    a.phase = r0 == 0 && gemv && side_late ? p.d_phase : d.i_wq_b ? nullptr : q_phase_late;
    a.seq = p.seq;
    const size_t sm = attn_smem_final(H);
    const int HB = H / 16;
    if (gemv) {
      a.part = p.dattn;
      a.chunks = (c.window + c.index_topk + kAttnChunk - 1) / kAttnChunk + 1;
      if (p.call_oh) {  // the CPUs' groups of the o rows go where the CPUs read them; the call's last rows publish
        a.oh = p.call_oh + r0 * qk;
        a.h_host = p.call_gg * (H / c.o_groups);
        if (o_last) a.ocount = p.d_counter + 1, a.oflag = p.d_oflag;
      }
      // one CTA per (row, chunk, 16 heads) with two warps per dim half: a one-row step spreads over the SMs, and
      // its CTAs hide their latencies; more rows: 32 heads per CTA, which decode a tile of entries half as often
      // (two warps per dim half there take longer: the SMs are full)
      if (HB == 4 && T >= 2)
        attn_kernel<2, false, 1><<<dim3(T, a.chunks, 2), 128, attn_smem(32), st>>>(a);
      else
        attn_kernel<1, false, 2><<<dim3(T, a.chunks, HB), 128, attn_smem(16), st>>>(a);
      attn_merge<<<dim3(T, H), 128, 0, st>>>(a);
    } else {
      if (HB == 4)
        attn_kernel<4, true><<<T, 256, sm, st>>>(a);
      else if (HB == 2)
        attn_kernel<2, true><<<T, 128, sm, st>>>(a);
      else
        attn_kernel<1, true><<<T, 64, sm, st>>>(a);
    }
  }
  if (!gemv) {  // (decode / verify: attn_merge commits)
    const int t0 = std::max(0, T - W);
    ring_commit<<<T - t0, 64, 0, st>>>(dkve, s.ring, W, pos, t0, T, dyn);
  }
}

void GpuAttn::Impl::enq_out(int l, int T, float* const* out, int n_out, int64_t ldo, const Dyn* dyn) {
  Impl& p = *this;
  const Config& c = p.c;
  DLayer& d = p.L[l];
  const int D = c.head_dim, H = c.n_heads;
  cudaStream_t st = p.st;
  const bool gemv = T <= kGemvMaxT;
  // ---- o path
  const int G = c.o_groups, HG = H / G, KG = HG * D, OL = G * c.o_lora;
  // the o path shared with the CPUs: the last groups' o rows to the host first, then the GPU's groups
  const int Gg = p.groups_of(l, T, false, out, n_out, ldo);
  uint16_t* ob = Gg < G ? p.obuf_of(out[0], T, ldo) : nullptr;
  if (ob && !p.call_oh) {
    XENO_CUDA_CHECK(cudaMemcpy2DAsync(ob + (size_t)Gg * KG, (size_t)H * D * 2, p.dO + (size_t)Gg * KG,
                                      (size_t)H * D * 2, (size_t)(G - Gg) * KG * 2, T, cudaMemcpyDeviceToHost, st));
    flag_kernel<<<1, 1, 0, st>>>(p.d_oflag, p.seq, dyn);
  }
  if (gemv) {  // wo_a per group, its sums rounded to the bf16 rows wo_b reads in the reduce
    std::vector<Impl::LJob> jobs;
    for (int gi = 0; gi < Gg; ++gi) {
      Impl::LJob j{&d.wo_a[gi], nullptr, (int64_t)H * D, nullptr, OL, p.dO + (size_t)gi * KG};
      j.yb = p.dOL + (size_t)gi * c.o_lora;
      jobs.push_back(j);
    }
    for (size_t i = 0; i < jobs.size(); i += kMaxJobs)
      p.linear_gemv(jobs.data() + i, (int)std::min<size_t>(kMaxJobs, jobs.size() - i), T, nullptr, dyn,
                    i + kMaxJobs >= jobs.size() ? p.d_phase + 2 : nullptr);
  } else {
    // wo_a per group: one strided-batched GEMM over the groups
    const DMat& m0 = d.wo_a[0];
    for (int g = 0; g < G; ++g) {
      const DMat& m = d.wo_a[g];
      p.dequant(m, p.dB + (size_t)g * m.N * m.K);
    }
    const float one = 1.f, zero = 0.f;
    XENO_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
        p.blas, CUBLAS_OP_T, CUBLAS_OP_N, m0.N, T, m0.K, &one, p.dB, CUDA_R_16BF, m0.K, (long long)m0.N * m0.K, p.dO,
        CUDA_R_16BF, H * D, KG, &zero, p.dol, CUDA_R_32F, OL, c.o_lora, G, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  }
  if (gemv) {
    // wo_b's reduce writes the output rows into the host's memory (its device view) and then the completion flag; rows
    // in unregistered memory go through dout and copies
    Impl::LJob j{&d.wo_b, nullptr, OL, p.dout, c.dim, p.dOL};
    if (Gg < G) j.kc = Gg * c.o_lora / 128;  // the GPU's groups' columns
    bool mapped = n_out > 0;
    for (int i = 0; i < n_out && i < 2; ++i) {
      j.yh[i] = p.dev_view(out[i], ((size_t)(T - 1) * ldo + c.dim) * 4);
      mapped &= j.yh[i] != nullptr;
    }
    if (mapped && n_out <= 2) {
      j.y = nullptr;
      j.ldh = ldo;
      p.linear_gemv(&j, 1, T, p.d_flag, dyn, p.d_phase + 3);
      XENO_CUDA_CHECK(cudaGetLastError());
      return;
    }
    j.yh[0] = j.yh[1] = nullptr;
    p.linear_gemv(&j, 1, T, nullptr, dyn, p.d_phase + 3);
  } else {
    round_rows(p.dol, p.dOL, nullptr, (size_t)T * OL, st);
    p.linear_gemm(d.wo_b, p.dOL, OL, T, p.dout, c.dim);
  }
  for (int i = 0; i < n_out; ++i)
    XENO_CUDA_CHECK(cudaMemcpy2DAsync(out[i], (size_t)ldo * 4, p.dout, (size_t)c.dim * 4, (size_t)c.dim * 4, T,
                                      cudaMemcpyDeviceToHost, st));
  flag_kernel<<<1, 1, 0, st>>>(p.d_flag, p.seq, dyn);
  XENO_CUDA_CHECK(cudaGetLastError());
}

void GpuAttn::Impl::enqueue(int l, int pos, int T, const void* x, int64_t ldx, bool x_bf16, bool kv_only,
                            float* const* out, int n_out, int64_t ldo, const Dyn* dyn) {
  if (dyn) wait_go<<<1, 32, 0, st>>>(d_go, const_cast<Dyn*>(dyn), d_started, dyn_dev, d_dyn_i, 1);
  enq_in(l, T, x, ldx, x_bf16, kv_only, dyn, pos);
  enq_state(l, pos, T, 0, kv_only, dyn);
  if (kv_only) {
    flag_kernel<<<1, 1, 0, st>>>(d_flag, seq, dyn);
    XENO_CUDA_CHECK(cudaGetLastError());
    return;
  }
  enq_out(l, T, out, n_out, ldo, dyn);
}

void GpuAttn::Impl::enqueue_multi(int l, const Call* cs, int n, int Ttot, const void* x, int64_t ldx, bool x_bf16,
                                  float* const* out, int n_out, int64_t ldo, bool graph) {
  if (graph) wait_go<<<1, 32, 0, st>>>(d_go, d_dyn, d_started, dyn_dev, d_dyn_i, n);
  enq_in(l, Ttot, x, ldx, x_bf16, false, graph ? d_dyn : nullptr);
  for (int i = 0, r0 = 0; i < n; r0 += cs[i].T, ++i) {
    use_slot(cs[i].slot);
    enq_state(l, cs[i].pos, cs[i].T, r0, false, graph ? d_dyn + i : nullptr, i == n - 1);
  }
  use_slot(cs[0].slot);  // (section 0's values carry the call's sequence number)
  enq_out(l, Ttot, out, n_out, ldo, graph ? d_dyn : nullptr);
}

// ---- reads into the device's cache

void GpuAttn::Impl::side_read(int l, int T, bool wait_go_first) {
  const size_t cap = kSideCap;
  const DLayer& d = L[l];
  SideArgs a{};
  size_t out_bytes = 0;
  auto add = [&](const DMat& m) {
    if (!m || a.nr == kPreRanges) return;
    a.w[a.nr] = (const uint4*)m.d;
    a.n[a.nr++] = (uint32_t)(m.bytes / 16);
    out_bytes += m.bytes / 16 * 16;
  };
  // a matrix the call reads the first kc 128-K chunks of: those of every panel, and the panels' tails
  auto add_cols = [&](const DMat& m, int kc) {
    const int nch = m.K / 128;
    if (!m || kc <= 0 || kc >= nch) return add(m);
    const size_t pb = p16_panel_bytes(m.wf, nch), body = p16_chunk_bytes(m.wf) * nch;
    auto pieces = [&](size_t off, size_t bytes) {
      if (!bytes || a.nr == kPreRanges) return;
      a.w[a.nr] = (const uint4*)(m.d + off);
      a.piece[a.nr] = (uint32_t)(bytes / 16);
      a.stride[a.nr] = (uint32_t)(pb / 16);
      a.n[a.nr++] = (uint32_t)(bytes / 16 * (size_t)(m.N / 16));
      out_bytes += bytes / 16 * 16 * (size_t)(m.N / 16);
    };
    pieces(0, p16_chunk_bytes(m.wf) * kc);
    pieces(body, pb - body);
  };
  for (int g = 0; g < (int)d.wo_a.size() && g < call_gg; ++g) add(d.wo_a[g]);
  add_cols(d.wo_b, call_gg < c.o_groups ? call_gg * c.o_lora / 128 : 0);
  if (!a.nr) return;
  const size_t o_bytes = out_bytes;
  if (l < (int)side_extra.size() && side_extra[l].second >= 16 && a.nr < kPreRanges) {
    a.w[a.nr] = (const uint4*)side_extra[l].first;
    a.n[a.nr++] = (uint32_t)(side_extra[l].second / 16);
  }
  // The cache holds the input matrices when the call starts (the preload behind the layer before it) and gives them
  // up as the projections read them: the output matrices may take what is left of it.
  const size_t second = d.wq_b.bytes + d.i_wq_b.bytes;
  const size_t in = d.wq_a.bytes + d.wkv.bytes + d.c_wkv.bytes + d.c_wgate.bytes + d.i_wproj.bytes + second;
  const size_t g0 = cap > in ? cap - in : 0, g1 = std::max(g0, cap > second ? cap - second : 0);
  a.gate[0] = (uint32_t)(std::min(g0, o_bytes) / 16);
  a.gate[1] = (uint32_t)(std::min(g1, o_bytes) / 16);
  a.gate[2] = (uint32_t)(std::min(cap, o_bytes) / 16);
  a.gate[3] = (uint32_t)(o_bytes / 16);
  a.phase = d_phase;
  a.seq = seq;
  a.sink = d_sink;
  // a step graph of one conversation starts with wait_go and may be launched ahead: the read waits for its word
  if (wait_go_first) wait_phase<<<1, 1, 0, st_side>>>(d_started, seq);
  // few large blocks: the SMs without one take the call's own large blocks (the indexer's selects), and a multi-row
  // call's kernels are bound by their arithmetic, which every reading block takes SM time from
  side_read_k<<<T == 1 ? 20 : 16, 1024, 0, st_side>>>(a);
}

void GpuAttn::preload(int l, size_t bytes, void* stream) {
  Impl& p = *p_;
  if (l < 0 || l >= p.c.n_layers || !p.L[l].present) return;
  const DLayer& d = p.L[l];
  PreArgs a{};
  auto add = [&](const DMat& m) {
    if (!m || a.nr == kPreRanges) return;
    const size_t b = std::min(bytes, m.bytes) / 16;
    if (!b) return;
    a.w[a.nr] = (const uint4*)m.d;
    a.n[a.nr++] = (uint32_t)b;
    bytes -= b * 16;
  };
  add(d.wq_a), add(d.wkv), add(d.c_wkv), add(d.c_wgate), add(d.i_wproj), add(d.i_wq_b), add(d.wq_b);
  // (the groups the device runs)
  for (int g = 0; g < (int)d.wo_a.size() && g < p.c.o_groups - p.c.o_cpu_groups; ++g) add(d.wo_a[g]);
  add(d.wo_b);
  if (!a.nr) return;
  a.sink = p.d_sink;
  a.started = p.d_started;
  preload_k<<<320, 256, 0, stream ? (cudaStream_t)stream : p.st_pre>>>(a);
}

// ---- rollback

void GpuAttn::rollback(int keep) {
  ZoneScopedN("GpuAttn rollback");
  p_->drain();
  Impl& p = *p_;
  // the slot's own table: the conversations of a step roll back one after another, and the copy of the one before may
  // still be queued. A slot's table is free again when it fills it next: a forward of the slot, whose results the host
  // has waited for, came behind the copy on the stream.
  RbLayer* rb = p.h_rb + (size_t)p.cur * p.c.n_layers;
  int n = 0;
  for (size_t l = 0; l < p.L.size(); ++l) {
    Impl::Rec& rc = p.rec[l];
    const DLayer& d = p.L[l];
    LayerSlot& s = p.S(l);
    if (!rc.valid || !d.present) continue;
    rc.valid = false;
    if (keep >= rc.T) continue;  // every row stays
    const bool kv = d.kv_source;
    rb[n++] = {s.ring,    s.rec_ring, s.st_kv, s.st_sc, s.rec_kv, s.rec_sc,
               s.rec_ckv, s.rec_csc,  rc.pos,  rc.T,    d.ratio,  kv};
    if (kv) s.n_comp = (rc.pos + keep) / d.ratio;
  }
  if (!n) return;
  XENO_CUDA_CHECK(cudaMemcpyAsync(p.d_rb, rb, sizeof(RbLayer) * n, cudaMemcpyHostToDevice, p.st));
  rollback_k<<<n, 256, 0, p.st>>>(p.d_rb, keep, p.c.window, p.c.head_dim);
  XENO_CUDA_CHECK(cudaGetLastError());
}

// ---- tests

bool GpuAttn::test_linear(const Mat& m, const float* x, int T, float* y, int mode) {
  Impl& p = *p_;
  const size_t dev0 = p.dev_bytes;
  std::vector<void*> list;
  DMat d;
  bool ok = p.upload(d, m, list) && d;
  XENO_CUDA_CHECK(cudaDeviceSynchronize());  // (upload's copy from pageable memory may still be in flight; p.st does
                                             // not wait for it)
  if (ok) {
    const size_t nx = (size_t)T * m.K, ny = mode == 2 ? (size_t)m.N * m.K : (size_t)T * m.N;
    float* dx = (float*)p.dalloc(nx * 4, &list);
    float* dy = (float*)p.dalloc(ny * 4, &list);
    __nv_bfloat16* dxb = (__nv_bfloat16*)p.dalloc(nx * 2, &list);
    ok = dx && dy && dxb;
    if (ok) {
      XENO_CUDA_CHECK(cudaMemcpyAsync(dx, x, nx * 4, cudaMemcpyHostToDevice, p.st));
      if (mode == 0) {
        Impl::LJob j{&d, dx, m.K, dy, m.N};
        p.linear_gemv(&j, 1, T);
      } else if (mode == 1) {
        round_rows(dx, dxb, nullptr, nx, p.st);
        p.linear_gemm(d, dxb, m.K, T, dy, m.N);
      } else {
        p.dequant(d, p.dB);
        bf16_to_f32_k<<<(unsigned)((ny + 255) / 256), 256, 0, p.st>>>(p.dB, dy, ny);
      }
      XENO_CUDA_CHECK(cudaMemcpyAsync(y, dy, ny * 4, cudaMemcpyDeviceToHost, p.st));
      XENO_CUDA_CHECK(cudaStreamSynchronize(p.st));
    }
  }
  p.dfree_list(list);
  p.dev_bytes = dev0;
  return ok;
}

}  // namespace xeno
