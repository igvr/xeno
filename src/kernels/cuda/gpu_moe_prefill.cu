// GpuMoe: submits of more than kMaxExactTok rows (prefill chunks). Experts with many rows (GpuMoe::kBigTok) and the
// streamed ones go to the large-M path (bf16 weights, cuBLAS tensor-core GEMMs; streamed CEEPUQ / F4I experts and
// resident F4 ones computed exactly, gpu_moe_stream.cu); the others to the GEMV kernels in batches of token groups
// (P16 formats) or as expert-major jobs (GGUF formats). Weights and panels the submit before left on the device are
// reused: the pipelined prefill's two micro-chunks submit each layer back to back.
#include <spdlog/spdlog.h>

#include <cstring>

#include "core/trace.h"
#include "kernels/cuda/gpu_moe_batch.cuh"
#include "kernels/cuda/gpu_moe_bf16.cuh"
#include "kernels/cuda/gpu_moe_impl.cuh"

namespace xeno::moe_cuda {

namespace {

struct BigE {
  int slot, off, n, sx;  // sx: index in p.sx of a streamed expert, else -1
};

// where a large-M expert's weights come from: rows on the device (resident, or a streamed one the device holds), GGUF
// panels to upload (or still there: a hit), node slices of an expert computed exactly (CEEPUQ records, F4I)
enum { kRows, kPanels, kExact };
struct BigSrc {
  int src = kRows;
  bool f4i = false;  // kExact: F4I slices, else CEEPUQ records
  const Job* J = nullptr;
  size_t sb[3] = {0, 0, 0}, bytes = 0, off = 0;  // panels / records: per matrix (256-aligned), in all; d_rstage offset
  int ent = -1, dep = -1;  // its d_rstage entry; the last place in the order whose decode its upload waits for
  bool hit = false;
  int wait[GpuMoe::Impl::kREnt], nwait = 0;     // the entries its upload overwrites
  bool staged() const { return src != kRows; }  // panels or records: a d_rstage entry
};

// The order of a submit's large-M experts and the d_rstage places of their uploads.
struct BigPlan {
  std::vector<BigSrc> bp;
  std::vector<int> ord;
  int dfr = -1, kept = -1;
  bool last_rows = false;  // the last expert holds every row in order: its sums stay in d_ysh for the combine
};

std::vector<BigSrc> big_sources(GpuMoe::Impl& p, int layer, const std::vector<BigE>& bigs) {
  const GpuMoe::Config& c = p.c;
  const int nb = (int)bigs.size();
  std::vector<BigSrc> bp(nb);
  for (int i = 0; i < nb; ++i) {
    const BigE& b = bigs[i];
    BigSrc& q = bp[i];
    if (b.sx >= 0 && p.sx[b.sx].fmt[0] >= 0 && p.sx[b.sx].fmt[0] != kF4I) {
      // a streamed GGUF expert the device already holds (a followed one): its rows there give the same bf16 weights
      // as its panels would, without the upload
      q.J = p.expert(layer, b.slot);
      if (q.J && !fmt_gg(q.J->fmt)) q.J = nullptr;
      if (!q.J) {
        const GpuMoe::StreamExpert& e = p.sx[b.sx];
        q.src = kPanels;
        for (int m = 0; m < 3; ++m) {
          const int N = m < 2 ? c.inter : c.dim, K = m < 2 ? c.dim : c.inter;
          q.sb[m] = (gguf_panel_bytes(e.fmt[m], K / 128) * (N / 16) + 255) & ~(size_t)255;
          q.bytes += q.sb[m];
        }
        XENO_CHECK(q.bytes <= p.rstage_cap, "GpuMoe: panels of expert {} exceed the staging ({} bytes)", e.slot,
                   p.rstage_cap);
      }
    } else if (b.sx >= 0) {
      q.src = kExact;
      const GpuMoe::StreamExpert& e = p.sx[b.sx];
      q.f4i = e.fmt[0] == kF4I;
      for (int m = 0; m < 3; ++m) {
        for (int k = 0; k < e.n[m]; ++k) q.sb[m] += (e.r[m][k].bytes + 255) & ~(size_t)255;
        q.bytes += q.sb[m];
      }
      XENO_CHECK(q.bytes <= p.rstage_cap, "GpuMoe: node slices of expert {} exceed the staging ({} bytes)", e.slot,
                 p.rstage_cap);
    } else {
      q.J = p.expert(layer, b.slot);
    }
  }
  return bp;
}

// The order: dfr first, then the exact experts, then the others in slot order. One expert (dfr) may run first, its
// sums kept in d_ysh until its place in the slot order comes: the one whose weights are still there, or, while
// panels / records are uploaded on the copy stream, the one with the most rows (the uploads run beside its GEMMs). The
// first one's weights are kept when they are the tagged ones (b_w13 / b_w2 hold them). The panel entries of the
// experts that upload (misses) are placed in d_rstage in that order: a miss takes the place that costs the fewest
// panels the next submit of the layer could still use (the most rows first), never an entry this submit reads later;
// when no place is left (the hits fill d_rstage), the hits are given up.
// spare: no job of the submit writes the spare block, its room holds panels too.
void plan_bigs(GpuMoe::Impl& p, int layer, int T, const std::vector<BigE>& bigs, bool spare, BigPlan& pl) {
  using REnt = GpuMoe::Impl::REnt;
  constexpr int kREnt = GpuMoe::Impl::kREnt;
  std::vector<BigSrc>& bp = pl.bp;
  const int nb = (int)bigs.size(), L = nb - 1;
  auto ident = [&](const BigE& b) {  // its rows are 0 .. T-1 in order
    if (b.n != T) return false;
    for (int i = 0; i < T; ++i)
      if (p.h_btok[b.off + i] != i) return false;
    return true;
  };
  pl.last_rows = (size_t)T <= p.ysh_rows && bp[L].src != kExact && ident(bigs[L]);
  auto tagged = [&](int i) { return bp[i].src != kExact && p.bw_layer == layer && p.bw_slot == bigs[i].slot; };
  int tag = -1;
  for (int i = 0; i < nb; ++i)
    if (tagged(i)) tag = i;
  const size_t lim = p.rstage_cap + (spare ? p.spare_cap : 0);
  int& dfr = pl.dfr;
  int& kept = pl.kept;
  std::vector<int>& ord = pl.ord;
  for (int attempt = 0;; ++attempt) {
    const bool hits = attempt == 0;
    if (attempt) p.rstage_clear();
    for (REnt& e : p.rent) e.pos = -1;
    for (BigSrc& q : bp) q.hit = false, q.ent = -1, q.dep = -1, q.nwait = 0, q.off = 0;
    if (hits)
      for (int i = 0; i < nb; ++i)
        for (int k = 0; k < kREnt && bp[i].staged(); ++k)
          if (p.rent[k].layer == layer && p.rent[k].slot == bigs[i].slot && p.rent[k].bytes == bp[i].bytes)
            bp[i].hit = true, bp[i].ent = k;
    {
      bool miss = false;  // (the tagged expert's panels are not needed when it goes first)
      int most = -1;
      for (int i = 0; i < nb; ++i) {
        miss |= bp[i].staged() && !bp[i].hit && i != tag;
        if (bp[i].src != kExact && (!bp[i].staged() || bp[i].hit) && (most < 0 || bigs[i].n >= bigs[most].n)) most = i;
      }
      dfr = miss ? most : tag;
      const size_t rows = dfr < 0 ? 0 : (size_t)bigs[dfr].n + (pl.last_rows && dfr != L ? T : 0);
      if (dfr <= 0 || rows > p.ysh_rows) dfr = -1;  // (the first in slot order needs no room)
    }
    ord.clear();
    if (dfr >= 0) ord.push_back(dfr);
    for (int i = 0; i < nb; ++i)
      if (bp[i].src == kExact) ord.push_back(i);
    for (int i = 0; i < nb; ++i)
      if (i != dfr && bp[i].src != kExact) ord.push_back(i);
    kept = tag >= 0 && ord[0] == tag ? tag : -1;
    for (int k = 0; k < nb; ++k) {
      BigSrc& q = bp[ord[k]];
      if (ord[k] == kept) q.hit = false, q.ent = -1;  // (no panels read)
      if (!q.hit) continue;
      REnt& e = p.rent[q.ent];
      e.pos = k, e.tok = bigs[ord[k]].n;
      q.off = e.off;
    }
    bool placed = true;
    for (int k = 0; k < nb; ++k) {
      BigSrc& q = bp[ord[k]];
      if (!q.staged() || q.hit || ord[k] == kept) continue;
      size_t best = 0;
      long best_cost = -1;
      for (int s = -2; s < kREnt; ++s) {  // starts: each area's and the end of every entry
        if (s >= 0 && p.rent[s].layer < 0) continue;
        const size_t o = s == -2 ? p.rstage_cap : s < 0 ? 0 : p.rent[s].off + p.rent[s].bytes;
        if (o + q.bytes > (o < p.rstage_cap ? p.rstage_cap : lim)) continue;
        long cost = 0;
        for (const REnt& e : p.rent) {
          if (e.layer < 0 || e.off >= o + q.bytes || e.off + e.bytes <= o) continue;
          if (e.pos > k) {  // read later in this submit
            cost = -1;
            break;
          }
          cost += e.layer == layer ? 1 + e.tok : 0;
        }
        if (cost >= 0 && (best_cost < 0 || cost < best_cost || (cost == best_cost && o < best)))
          best = o, best_cost = cost;
      }
      int ne = -1;
      if (best_cost >= 0) {
        auto give_up = [&](int j) {  // entry j ends: the upload waits for the decodes that read it
          REnt& e = p.rent[j];
          q.wait[q.nwait++] = j;
          q.dep = std::max(q.dep, e.pos);
          e.layer = -1;
        };
        for (int j = 0; j < kREnt; ++j) {
          const REnt& e = p.rent[j];
          if (e.layer >= 0 && e.off < best + q.bytes && e.off + e.bytes > best) give_up(j);
        }
        for (int j = 0; j < kREnt && ne < 0; ++j)
          if (p.rent[j].layer < 0) ne = j;
        if (ne < 0) {
          // the place overlaps no entry and every entry is in use (experts far smaller than the staging): the entry
          // that costs the least, of those this submit does not read later, gives its number
          long least = -1;
          for (int j = 0; j < kREnt; ++j) {
            const REnt& e = p.rent[j];
            if (e.pos > k) continue;
            const long cj = e.layer == layer ? 1 + e.tok : 0;
            if (ne < 0 || cj < least) ne = j, least = cj;
          }
          if (ne >= 0) give_up(ne);
        }
      }
      if (ne < 0) {
        placed = false;
        break;
      }
      REnt& e = p.rent[ne];
      e.layer = layer, e.slot = bigs[ord[k]].slot, e.pos = k, e.tok = bigs[ord[k]].n, e.off = best, e.bytes = q.bytes;
      q.ent = ne, q.off = best;
    }
    if (placed || !hits) break;
  }
}

// A streamed expert's panels / records to its d_rstage entry, on the copy stream, behind the decodes that read the
// entries it overwrites
void upload_big(GpuMoe::Impl& p, const BigSrc& q, const GpuMoe::StreamExpert& e) {
  const GpuMoe::Config& c = p.c;
  const cudaStream_t st = p.cstream;
  for (int w = 0; w < q.nwait; ++w) XENO_CUDA_CHECK(cudaStreamWaitEvent(st, p.ev_free[q.wait[w]], 0));
  size_t off = q.off;
  for (int m = 0; m < 3; ++m) {
    if (q.src == kExact) {  // slices one after the other, 256-aligned (the decode's CeepuqMatD)
      size_t o = off;
      for (int k = 0; k < e.n[m]; ++k) {
        const GpuMoe::CeepuqRec& r = e.r[m][k];
        p.copy_in(p.stage_at(o), r.rec, r.bytes, st);
        o += (r.bytes + 255) & ~(size_t)255;
      }
    } else {
      const size_t pb = gguf_panel_bytes(e.fmt[m], (m < 2 ? c.dim : c.inter) / 128);
      for (int k = 0; k < e.n[m]; ++k) {  // slices at their panels' place: the whole matrix's panels in order
        const GpuMoe::CeepuqRec& r = e.r[m][k];
        XENO_CUDA_CHECK(
            cudaMemcpyAsync(p.stage_at(off) + pb * (size_t)r.strip0, r.rec, r.bytes, cudaMemcpyHostToDevice, st));
      }
    }
    off += q.sb[m];
  }
  XENO_CUDA_CHECK(cudaEventRecord(p.ev_load[q.ent], st));
}

// An expert's bf16 weights into b_w13 / b_w2: from its panel slices (in d_rstage by now), or its resident rows
void big_weights_bf16(GpuMoe::Impl& p, const BigSrc& q, const GpuMoe::StreamExpert* e) {
  const GpuMoe::Config& c = p.c;
  const int nch1 = c.dim / 128, nch2 = c.inter / 128;
  if (q.src == kPanels) {
    XENO_CUDA_CHECK(cudaStreamWaitEvent(p.stream, p.ev_load[q.ent], 0));
    __nv_bfloat16* outs[3] = {p.b_w13, p.b_w13 + (size_t)c.inter * c.dim, p.b_w2};
    size_t off = q.off;
    for (int m = 0; m < 3; ++m) {
      const int N = m < 2 ? c.inter : c.dim, nch = (m < 2 ? c.dim : c.inter) / 128;
      k_gguf_panels_to_bf16<<<dim3(N / 16, nch), 256, 0, p.stream>>>(p.stage_at(off), e->fmt[m], nch, N, outs[m]);
      off += q.sb[m];
    }
    if (q.ent >= 0) XENO_CUDA_CHECK(cudaEventRecord(p.ev_free[q.ent], p.stream));
  } else if (fmt_gg(q.J->fmt)) {
    gg_to_bf16(q.J->w1, q.J->fmt, c.inter, c.dim, p.b_w13, p.stream);
    gg_to_bf16(q.J->w3, q.J->fmt3, c.inter, c.dim, p.b_w13 + (size_t)c.inter * c.dim, p.stream);
    gg_to_bf16(q.J->w2, q.J->fmt2, c.dim, c.inter, p.b_w2, p.stream);
  } else {
    k_p16_to_bf16<<<dim3(c.inter / 16, nch1), 256, 0, p.stream>>>(q.J->w1, q.J->fmt, nch1, c.inter, p.b_w13);
    k_p16_to_bf16<<<dim3(c.inter / 16, nch1), 256, 0, p.stream>>>(q.J->w3, q.J->fmt, nch1, c.inter,
                                                                  p.b_w13 + (size_t)c.inter * c.dim);
    k_p16_to_bf16<<<dim3(c.dim / 16, nch2), 256, 0, p.stream>>>(q.J->w2, q.J->fmt, nch2, c.dim, p.b_w2);
  }
}

// M rows of an expert with bf16 weights (b_w13 / b_w2): gathered, GU = X · W13ᵀ, h = act(GU) · wt, y = h · W2ᵀ
void big_tile_bf16(GpuMoe::Impl& p, const float* dx, const int* dt, const float* dw, int M, float* y) {
  const GpuMoe::Config& c = p.c;
  const float one = 1.f, zero = 0.f;
  k_gather_bf16<<<M, 256, 0, p.stream>>>(dx, dt, M, c.dim, p.b_x);
  // row-major GU[M][2·inter] = X · W13ᵀ  ≡  column-major GUᵀ = W13ᵀᵀ · Xᵀ
  cublasStatus_t st =
      cublasGemmEx(p.blas, CUBLAS_OP_T, CUBLAS_OP_N, 2 * c.inter, M, c.dim, &one, p.b_w13, CUDA_R_16BF, c.dim, p.b_x,
                   CUDA_R_16BF, c.dim, &zero, p.b_gu, CUDA_R_32F, 2 * c.inter, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
  k_act_bf16<<<M, 256, 0, p.stream>>>(p.b_gu, M, c.inter, c.swiglu_limit, dw, p.b_h);
  if (st == CUBLAS_STATUS_SUCCESS)
    st = cublasGemmEx(p.blas, CUBLAS_OP_T, CUBLAS_OP_N, c.dim, M, c.inter, &one, p.b_w2, CUDA_R_16BF, c.inter, p.b_h,
                      CUDA_R_16BF, c.inter, &zero, y, CUDA_R_32F, c.dim, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
  XENO_CHECK(st == CUBLAS_STATUS_SUCCESS, "GpuMoe: cublasGemmEx failed: {}", cublasGetStatusString(st));
}

// The tensor-core path of a multi-group submit: each large expert's bf16 weights (b_w13 / b_w2), tiles of its rows,
// its sums added into b_sum in slot order, in plan_bigs' order. The last expert, when it holds every row in order (the
// shared expert), leaves its sums in d_ysh for the combine to add (base2). base: b_sum, or null when no expert adds
// into it. Streamed CEEPUQ / F4I experts are computed exactly (ceepuq_exact_expert, f4i_exact_expert) right after dfr,
// their outputs to the host rows (set_exact_rows) for the CPU's sum, not into b_sum; the exact rows flag takes seq
// behind the last of them.
void run_bigs(GpuMoe::Impl& p, int layer, int T, const float* dx, const std::vector<BigE>& bigs, const float*& base,
              const float*& base2, unsigned seq, bool spare) {
  ZoneScopedN("GpuMoe large-M experts");
  const GpuMoe::Config& c = p.c;
  const int nb = (int)bigs.size(), L = nb - 1;
  {
    const int nt = bigs.back().off + bigs.back().n;
    XENO_CUDA_CHECK(cudaMemcpyAsync(p.b_tok, p.h_btok, (size_t)nt * 4, cudaMemcpyHostToDevice, p.stream));
    XENO_CUDA_CHECK(
        cudaMemcpyAsync(p.b_tok + p.big_cap, p.h_btok + p.big_cap, (size_t)nt * 4, cudaMemcpyHostToDevice, p.stream));
  }
  BigPlan pl;
  pl.bp = big_sources(p, layer, bigs);
  plan_bigs(p, layer, T, bigs, spare, pl);
  const std::vector<BigSrc>& bp = pl.bp;
  const std::vector<int>& ord = pl.ord;
  const int dfr = pl.dfr, kept = pl.kept;
  const bool last_rows = pl.last_rows;
  if (!p.rstats.empty()) {
    GpuMoe::ReuseStats& rs = p.rstats[layer];
    rs.bigs += nb;
    rs.bf16_kept += kept >= 0;
    for (int i = 0; i < nb; ++i)
      if (bp[i].staged()) {
        rs.streamed++;
        if (i == kept || bp[i].hit)
          rs.stream_hits++, rs.hit_bytes += (double)bp[i].bytes;
        else
          rs.up_bytes += (double)bp[i].bytes;
      }
  }
  // uploads: on the copy stream behind the staging, each as soon as the decodes of the entries it overwrites are queued
  std::vector<int> miss;
  for (int k = 0; k < nb; ++k)
    if (bp[ord[k]].staged() && !bp[ord[k]].hit && ord[k] != kept) miss.push_back(ord[k]);
  size_t nu = 0;
  auto pump = [&](int queued) {  // the decodes of the places before `queued` are queued
    while (nu < miss.size() && bp[miss[nu]].dep < queued) {
      upload_big(p, bp[miss[nu]], p.sx[bigs[miss[nu]].sx]);
      ++nu;
    }
  };
  if (!miss.empty()) {
    XENO_CUDA_CHECK(cudaStreamWaitEvent(p.cstream, p.ev_x, 0));
    pump(0);
  }
  bool any_add = false;  // an expert adds into b_sum
  int last_x = -1;       // the last exact expert in the order
  bool any_ceepuq = false, any_f4i = false;
  // a resident F4 expert: computed as the CPU computes it (f4_tile), into the GPU's sum like the others
  auto f4r = [&](int i) {
    const Job* J = bp[i].J;
    return bp[i].src == kRows && J && J->fmt == kF4 && J->fmt2 == kF4 && J->fmt3 == kF4;
  };
  for (int i = 0; i < nb; ++i) any_f4i |= f4r(i);
  std::vector<size_t> hrow(nb, 0);  // an exact expert's first host row (stream-list order = slot order)
  size_t nrows = 0;
  for (int i = 0; i < nb; ++i) {
    any_add |= bp[i].src != kExact && !(i == L && last_rows);
    if (bp[i].src == kExact) hrow[i] = nrows, nrows += bigs[i].n, (bp[i].f4i ? any_f4i : any_ceepuq) = true;
  }
  for (int k = 0; k < nb; ++k)
    if (bp[ord[k]].src == kExact) last_x = k;
  if (last_x >= 0) {
    XENO_CHECK(p.h_xrows && nrows <= p.xrows_cap,
               "GpuMoe: {} rows of exactly computed streamed experts, host rows for {}", nrows,
               p.h_xrows ? p.xrows_cap : 0);
    if (any_ceepuq) ceepuq_exact_x(p, layer, dx, T, p.stream);
  }
  if (any_f4i) f4_exact_x(p, dx, T, p.stream);
  if (any_add) XENO_CUDA_CHECK(cudaMemsetAsync(p.b_sum, 0, (size_t)T * c.dim * 4, p.stream));
  float* const ydfr = dfr < 0 ? nullptr : p.d_ysh + (last_rows && dfr != L ? (size_t)T * c.dim : 0);
  bool dfr_added = false;
  auto add_dfr = [&] {
    k_scatter_add<<<bigs[dfr].n, 256, 0, p.stream>>>(ydfr, p.b_tok + bigs[dfr].off, bigs[dfr].n, c.dim, p.b_sum);
    dfr_added = true;
  };
  for (int k = 0; k < nb; ++k) {
    const int i = ord[k];
    const BigE& b = bigs[i];
    const BigSrc& q = bp[i];
    if (dfr >= 0 && !dfr_added && i != dfr && q.src != kExact && b.slot > bigs[dfr].slot) add_dfr();
    if (q.src == kExact) {  // exactly, from its slices (in d_rstage by now), to the host rows
      XENO_CUDA_CHECK(cudaStreamWaitEvent(p.stream, p.ev_load[q.ent], 0));
      CeepuqMatD Mt[3];
      const int* tk = p.b_tok + b.off;
      const float* wk = (const float*)(p.b_tok + p.big_cap) + b.off;
      float* const out = p.h_xrows + hrow[i] * c.dim;
      if (q.f4i) {
        f4i_mats(p, p.sx[b.sx], p.stage_at(q.off), Mt);
        f4i_exact_expert(p, Mt, tk, wk, b.n, out, p.stream);
      } else {
        ceepuq_mats(p, layer, p.sx[b.sx], p.stage_at(q.off), Mt);
        ceepuq_exact_expert(p, layer, Mt, tk, wk, b.n, out, p.stream);
      }
      XENO_CUDA_CHECK(cudaEventRecord(p.ev_free[q.ent], p.stream));
      if (k == last_x) moe_flag<<<1, 1, 0, p.ystream>>>(p.d_xflag, seq);  // (behind the copies)
      pump(k + 1);
      continue;
    }
    XmmMat X4[3];
    if (f4r(i)) {
      CeepuqMatD Mt[3];
      for (int m = 0; m < 3; ++m) {
        const bool up = m < 2;
        Mt[m].ns = 1, Mt[m].N = up ? c.inter : c.dim, Mt[m].Kd = up ? c.dim : c.inter;
        Mt[m].s[0] = {m == 0 ? q.J->w1 : m == 1 ? q.J->w3 : q.J->w2, 0, Mt[m].N / 16};
      }
      f4_mats(p, Mt, true, p.stream, X4);
    } else if (i != kept) {
      p.bw_layer = layer, p.bw_slot = b.slot;
      big_weights_bf16(p, q, b.sx >= 0 ? &p.sx[b.sx] : nullptr);
    }
    pump(k + 1);
    // its sums: into b_y and from there into b_sum, or kept in d_ysh (dfr; the last one's for the combine)
    float* const yk = i == dfr ? ydfr : i == L && last_rows ? p.d_ysh : nullptr;
    for (int m0 = 0; m0 < b.n; m0 += kBigTile) {
      const int M = std::min(kBigTile, b.n - m0);
      const int* dt = p.b_tok + b.off + m0;
      const float* dw = (const float*)(p.b_tok + p.big_cap) + b.off + m0;
      float* const y = yk ? yk + (size_t)m0 * c.dim : p.b_y;
      if (f4r(i))
        f4_tile(p, X4, dt, dw, M, y, p.stream);
      else
        big_tile_bf16(p, dx, dt, dw, M, y);
      if (!yk) k_scatter_add<<<M, 256, 0, p.stream>>>(p.b_y, dt, M, c.dim, p.b_sum);
    }
  }
  if (dfr >= 0 && !dfr_added && !(dfr == L && last_rows)) add_dfr();
  base = any_add ? p.b_sum : nullptr;
  base2 = last_rows ? p.d_ysh : nullptr;
}

// The GEMV-path rows of a multi-group GGUF submit as expert-major jobs, staged in h_ej as [jobs][tok][wt][first]:
// rows in slot order (the input's order within a slot), each token's first row marked, the jobs cut where a launch's
// rows end (kRowsE: what d_h and d_hq hold). Returns the staged bytes; ls: the launches.
struct ELaunch {
  int j0, nj, h0, nh;
};
size_t build_ejobs(GpuMoe::Impl& p, int layer, int T, const int32_t* tok, const int32_t* slot, const float* wt, int n,
                   std::vector<ELaunch>& ls, size_t& o_tok, size_t& o_wt, size_t& o_first) {
  const GpuMoe::Config& c = p.c;
  std::vector<int>& at = p.e_at;
  at.assign(c.n_slots + 1, 0);
  for (int i = 0; i < n; ++i) at[slot[i] + 1]++;
  for (int s = 0; s < c.n_slots; ++s) at[s + 1] += at[s];
  o_tok = ej_job_bytes(c.n_slots, n);
  o_wt = o_tok + (size_t)n * 4;
  o_first = o_wt + (size_t)n * 4;
  int* rt = (int*)(p.h_ej + o_tok);
  float* rw = (float*)(p.h_ej + o_wt);
  uint8_t* rf = p.h_ej + o_first;
  {
    std::vector<int> pos(at.begin(), at.end() - 1);
    for (int i = 0; i < n; ++i) {
      const int a = pos[slot[i]]++;
      rt[a] = tok[i];
      rw[a] = wt[i];
    }
  }
  p.e_seen.assign(T, 0);
  for (int a = 0; a < n; ++a) rf[a] = !p.e_seen[rt[a]], p.e_seen[rt[a]] = 1;
  EJob* J = (EJob*)p.h_ej;
  int k = 0;
  ls.clear();
  for (int s = 0; s < c.n_slots; ++s)
    for (int a = at[s]; a < at[s + 1];) {
      const int lb = a / kRowsE, e = std::min(at[s + 1], (lb + 1) * kRowsE);
      if ((int)ls.size() <= lb) ls.push_back({k, 0, lb * kRowsE, std::min(n, (lb + 1) * kRowsE) - lb * kRowsE});
      const Job* x = p.expert(layer, s);
      J[k++] = {x->w1, x->w3, x->w2, x->fmt, x->fmt2, x->fmt3, a - lb * kRowsE, e - a};
      ls.back().nj++;
      a = e;
    }
  return o_first + n;
}

// Large-M experts (bigs): those with at least kBigTok assignments and the streamed ones. Their assignments go to
// h_btok (tokens, then weights), and the lists tok / slot / wt are cut to the rest (into the vectors given).
void split_bigs(GpuMoe::Impl& p, const int32_t*& tok, const int32_t*& slot, const float*& wt, int& n,
                std::vector<BigE>& bigs, std::vector<int32_t>& tok2, std::vector<int32_t>& slot2,
                std::vector<float>& wt2) {
  const GpuMoe::Config& c = p.c;
  std::vector<int> cnt(c.n_slots, 0), sxi(c.n_slots, -1);
  for (size_t k = 0; k < p.sx.size(); ++k) sxi[p.sx[k].slot] = (int)k;
  for (int i = 0; i < n; ++i) cnt[slot[i]]++;
  for (int sl = 0; sl < c.n_slots; ++sl)
    if (cnt[sl] >= GpuMoe::kBigTok || (sxi[sl] >= 0 && cnt[sl] > 0)) bigs.push_back({sl, 0, 0, sxi[sl]});
  for (int sl = 0; sl < c.n_slots; ++sl)
    if (sxi[sl] >= 0 && cnt[sl] < GpuMoe::kBigTok) cnt[sl] = GpuMoe::kBigTok;  // never the GEMV path
  if (bigs.empty()) return;
  float* hw = (float*)(p.h_btok + p.big_cap);
  int off = 0;
  for (BigE& b : bigs) {
    b.off = off;
    for (int i = 0; i < n; ++i)
      if (slot[i] == b.slot) {
        p.h_btok[off] = tok[i];
        hw[off] = wt[i];
        ++off;
      }
    b.n = off - b.off;
  }
  for (int i = 0; i < n; ++i)
    if (cnt[slot[i]] < GpuMoe::kBigTok) {
      tok2.push_back(tok[i]);
      slot2.push_back(slot[i]);
      wt2.push_back(wt[i]);
    }
  tok = tok2.data();
  slot = slot2.data();
  wt = wt2.data();
  n = (int)tok2.size();
}

}  // namespace

void enqueue_prefill(GpuMoe::Impl& p, int layer, const float* x, int T, const int32_t* tok, const int32_t* slot,
                     const float* wt, int n, unsigned seq) {
  ZoneScopedN("GpuMoe submit: prefill");
  ZoneValue(layer);
  const GpuMoe::Config& c = p.c;
  // large-M experts: their assignments go to the tensor-core path, the rest to the GEMV kernels
  std::vector<BigE> bigs;
  std::vector<int32_t> tok2, slot2;
  std::vector<float> wt2;
  const bool stream = !p.sx.empty();
  if (p.big_ok && (stream || n >= GpuMoe::kBigTok) && n <= (int)p.big_cap)
    split_bigs(p, tok, slot, wt, n, bigs, tok2, slot2, wt2);
  const int ng = (T + kMaxTok - 1) / kMaxTok;
  if (n > 0) p.spare_clear();
  Params* PP = (Params*)p.h_stage;
  build_params(p, PP, layer, T, tok, slot, wt, n, seq);
  const size_t xbytes = (size_t)T * c.dim * 4;
  const bool dma_x = p.registered(x, xbytes);  // registered input: DMA the rows from there
  if (!dma_x) memcpy(p.h_stage + sizeof(Params) * ng, x, xbytes);
  // flatten (group, job) pairs and launch each phase once per batch of groups
  p.mirrored = p.d_y2 != nullptr;
  for (int g = 0; g < ng; ++g) PP[g].ks_up = c.gguf ? 1 : 4;
  Ref* refs = (Ref*)(p.h_stage + sizeof(Params) * ng + xbytes);
  int nf = 0;
  std::vector<int> fbase(ng + 1);
  for (int g = 0; g < ng; ++g) {
    fbase[g] = nf;
    for (int j = 0; j < PP[g].njobs; ++j) refs[nf++] = {g, j};
  }
  fbase[ng] = nf;
  int32_t* gb = (int32_t*)(refs + nf);  // per batch: [ngroups+1] flat bases relative to the batch (filled below)
  struct B {
    int g0, g1;
  };
  std::vector<B> batches;
  for (int g = 0; g < ng;) {
    int g1 = g;
    while (g1 < ng && g1 - g < kGroupsMax && fbase[g1 + 1] - fbase[g] <= kFlatMax) ++g1;
    if (g1 == g) ++g1;  // a single group always fits (≤ kMaxJobs ≤ kFlatMax)
    batches.push_back({g, g1});
    g = g1;
  }
  std::vector<int> gb_off(batches.size());
  int w = 0;
  for (size_t b = 0; b < batches.size(); ++b) {
    gb_off[b] = w;
    for (int g = batches[b].g0; g <= batches[b].g1; ++g) gb[w++] = fbase[g] - fbase[batches[b].g0];
  }
  const size_t bytes = (const uint8_t*)(gb + w) - p.h_stage;
  if (dma_x) {  // [Params × ng] [x from the registered rows] [refs, group bases]
    const size_t px = sizeof(Params) * ng, rx = px + xbytes;
    XENO_CUDA_CHECK(cudaMemcpyAsync(p.d_stage, p.h_stage, px, cudaMemcpyHostToDevice, p.stream));
    XENO_CUDA_CHECK(cudaMemcpyAsync(p.d_stage + px, x, xbytes, cudaMemcpyHostToDevice, p.stream));
    XENO_CUDA_CHECK(cudaMemcpyAsync(p.d_stage + rx, p.h_stage + rx, bytes - rx, cudaMemcpyHostToDevice, p.stream));
  } else {
    XENO_CUDA_CHECK(cudaMemcpyAsync(p.d_stage, p.h_stage, bytes, cudaMemcpyHostToDevice, p.stream));
  }
  XENO_CUDA_CHECK(cudaEventRecord(p.ev_x, p.stream));
  const Params* dPP = (const Params*)p.d_stage;
  const float* dx = (const float*)(p.d_stage + sizeof(Params) * ng);
  if (c.gguf && nf > 0) gg_quantize(dx, T, c.dim, c.dim, p.d_xq, p.stream);  // (the GEMV-path jobs' input)
  const float *base = nullptr, *base2 = nullptr;
  if (!p.rstats.empty() && !bigs.empty()) p.rstats[layer].submits++, p.rstats[layer].no_gemv += nf == 0;
  const Ref* drefs = (const Ref*)(p.d_stage + ((const uint8_t*)refs - p.h_stage));
  const int32_t* dgb = (const int32_t*)(p.d_stage + ((const uint8_t*)gb - p.h_stage));
  // GGUF: the GEMV-path jobs expert-major (build_ejobs) before the large-M experts, while their panels are uploaded
  // ahead (they need none); every token's sum at its own row of d_ypart; the combines after the large-M experts.
  // Other formats: per batch of token groups, each group's partials at the batch's rows of d_ypart (every batch at its
  // start: the first batch's GEMV-path jobs run before the large-M experts, beside the first uploads).
  const int gsk = c.gguf ? 1 : 4;
  auto gemv = [&](size_t b) {
    const int g0 = batches[b].g0, gn = batches[b].g1 - g0, f0 = fbase[g0], nfb = fbase[batches[b].g1] - f0;
    dim3 gd((c.dim / 16 + kWarps - 1) / kWarps, 4, gn);
    if (nfb > 0) {
      dim3 gu((c.inter / 16 + kWarps - 1) / kWarps, 4, nfb);
      moe_up_b<kMaxTok><<<gu, 32 * kWarps, stage_bytes(kMaxTok, (c.dim / 128 + 3) / 4), p.stream>>>(
          dPP, drefs + f0, nfb, dx, p.d_part, p.d_h, c.dim, c.inter, c.swiglu_limit,
          p.d_upcnt + (size_t)kMaxJobs * gu.x);
      moe_down_b<kMaxTok><<<gd, 32 * kWarps, stage_bytes(kMaxTok, (c.inter / 128 + 3) / 4), p.stream>>>(
          dPP, g0, dgb + gb_off[b], p.d_h, p.d_ypart, c.dim, c.inter);
    }
  };
  auto combine = [&](size_t b) {
    const int g0 = batches[b].g0, gn = batches[b].g1 - g0;
    float* const yp = p.d_ypart + (c.gguf ? (size_t)g0 * kMaxTok * c.dim : 0);
    moe_combine_b<<<gn, 1024, 0, p.stream>>>(dPP, g0, yp, p.d_y, c.dim, base, base2, p.d_y2, gsk);
  };
  if (c.gguf && nf > 0) {
    XENO_CHECK((size_t)n <= p.ej_rows, "GpuMoe: {} GEMV-path rows in one submit (room for {})", n, p.ej_rows);
    std::vector<ELaunch> ls;
    size_t o_tok, o_wt, o_first;
    const size_t eb = build_ejobs(p, layer, T, tok, slot, wt, n, ls, o_tok, o_wt, o_first);
    uint8_t* const d = (uint8_t*)p.d_part;
    XENO_CUDA_CHECK(cudaMemcpyAsync(d, p.h_ej, eb, cudaMemcpyHostToDevice, p.stream));
    const EJob* dj = (const EJob*)d;
    const int* dt = (const int*)(d + o_tok);
    const float* dw = (const float*)(d + o_wt);
    const uint8_t* df = d + o_first;
    for (const ELaunch& e : ls) {
      gg_up_e<<<dim3((c.inter / 16 + kWarps - 1) / kWarps, 4, e.nj), 32 * kWarps, 0, p.stream>>>(
          dj + e.j0, dt + e.h0, dw + e.h0, p.d_xq, p.d_h, c.dim, c.inter, c.swiglu_limit);
      gg_quantize(p.d_h, e.nh, c.inter, c.inter, p.d_hq[0], p.stream);
      gg_down_e<<<(c.dim + kWarps - 1) / kWarps, 32 * kWarps, 0, p.stream>>>(dj + e.j0, e.nj, dt + e.h0, df + e.h0,
                                                                             p.d_hq[0], p.d_ypart, c.dim, c.inter);
    }
  }
  const bool g0first = !c.gguf && !bigs.empty() && !batches.empty();
  if (g0first) gemv(0);
  if (!bigs.empty()) run_bigs(p, layer, T, dx, bigs, base, base2, seq, nf == 0);
  for (size_t b = 0; b < batches.size(); ++b) {
    if (!c.gguf && !(g0first && b == 0)) gemv(b);
    combine(b);
  }
  moe_flag<<<1, 1, 0, p.stream>>>(p.d_flag, seq);
  XENO_CUDA_CHECK(cudaGetLastError());
}

}  // namespace xeno::moe_cuda
