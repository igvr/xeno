// GpuMoe: experts streamed into prefill submits from the CPU's node slices and computed exactly as the CPU computes
// them (CEEPUQ records: ceepuq_gemm and ceepuq_moe.cpp's activation side; F4I slices and resident F4 experts:
// gemm_f4_amx, act_prepare, swiglu_row). Their down outputs go to host rows for the CPU's sum (set_exact_rows).
#include <spdlog/spdlog.h>

#include <cstring>

#include "core/trace.h"
#include "kernels/cuda/cuda_mem.h"
#include "kernels/cuda/gpu_moe_ceepuq.cuh"
#include "kernels/cuda/gpu_moe_impl.cuh"

namespace xeno {

using namespace moe_cuda;
using cuda_mem::device_alloc;
using cuda_mem::device_free;

namespace moe_cuda {

void init_exact_path(GpuMoe::Impl& p) {
  xmm_attrs();
  XENO_CUDA_CHECK(cudaDeviceGetAttribute(&p.nsm, cudaDevAttrMultiProcessorCount, p.dev));
}

void ceepuq_mats(GpuMoe::Impl& p, int, const GpuMoe::StreamExpert& e, const uint8_t* base, CeepuqMatD (&Mt)[3]) {
  const GpuMoe::Config& c = p.c;
  size_t off = 0;
  for (int m = 0; m < 3; ++m) {
    Mt[m].ns = e.n[m];
    for (int s = 0; s < e.n[m]; ++s) {
      const GpuMoe::CeepuqRec& r = e.r[m][s];
      Mt[m].s[s] = {base + off, r.strip0, *reinterpret_cast<const int32_t*>(r.rec) / 16};
      off += (r.bytes + 255) & ~(size_t)255;
    }
  }
  Mt[0].N = Mt[1].N = c.inter, Mt[0].Kd = Mt[1].Kd = c.dim;
  Mt[2].N = c.dim, Mt[2].Kd = c.inter;
}

void ceepuq_exact_x(GpuMoe::Impl& p, int layer, const float* dx, int T, cudaStream_t st) {
  const int nu = T * (p.c.dim / 128);
  k_ceepuq_rotq<<<(nu + 7) / 8, 256, 0, st>>>(dx, T, p.c.dim, p.d_sh[layer], p.d_tq, p.d_tqs);
}

// k_ceepuq_codes / k_xmm / k_ceepuq_swiglu_q: the integer weights take b_w13 / b_w2 (their bf16 tag is dropped), g' /
// u' b_gu, h' b_h, y' the d_ty tiles in turn (ystream's later work comes after the copy), in tiles of kBigTile rows.
void ceepuq_exact_expert(GpuMoe::Impl& p, int layer, const CeepuqMatD (&Mt)[3], const int* tok, const float* wt, int M,
                         float* out, cudaStream_t st) {
  const GpuMoe::Config& c = p.c;
  const size_t D = c.dim, I = c.inter, nw = D * I;
  int8_t* const w13 = reinterpret_cast<int8_t*>(p.b_w13);
  int8_t* const w2 = reinterpret_cast<int8_t*>(p.b_w2);
  int8_t* const P1[3] = {w13, w13 + 2 * nw, w2};
  int8_t* P2[3] = {nullptr, nullptr, nullptr};
  if (p.ceepuq_s256) P2[0] = w13 + nw, P2[1] = w13 + 3 * nw, P2[2] = w2 + nw;
  float* const rsf[3] = {p.d_trs, p.d_trs + I, p.d_trs + 2 * I};
  const size_t c13 = (I / 16) * (D / 128);
  float* const csf[3] = {p.d_tcs, p.d_tcs + c13, p.d_tcs + 2 * c13};
  for (int m = 0; m < 3; ++m)
    k_ceepuq_codes<<<dim3(Mt[m].N / 128, Mt[m].Kd / 128), 256, 0, st>>>(Mt[m], p.d_gf, p.ceepuq_tscale, P1[m], P2[m],
                                                                        rsf[m], csf[m]);
  p.bw_layer = -1;
  const int tile = std::min(c.max_tokens, kBigTile);  // (the rows b_gu / b_h / b_y hold)
  int8_t* const qh = reinterpret_cast<int8_t*>(p.b_h);
  float* const qhs = reinterpret_cast<float*>(qh + (size_t)tile * I);
  XmmMat X[3] = {{P1[0], P2[0], rsf[0], csf[0], nullptr, nullptr, p.b_gu},
                 {P1[1], P2[1], rsf[1], csf[1], nullptr, nullptr, p.b_gu + I},
                 {P1[2], P2[2], rsf[2], csf[2], nullptr, nullptr, nullptr}};
  for (int m0 = 0; m0 < M; m0 += tile) {
    const int mc = std::min(tile, M - m0);
    xmm_launch<false>(p.nsm, (int)(I / 128), 2, st, X[0], X[1], (int)I, (int)D, p.d_tq, p.d_tqs, tok + m0, mc,
                      2 * (int)I);
    k_ceepuq_swiglu_q<<<(mc * (int)(I / 128) + 7) / 8, 256, 0, st>>>(p.b_gu, mc, (int)I, p.d_si[layer], c.swiglu_limit,
                                                                     wt + m0, qh, qhs);
    const int b = p.ty_n++ & 1;
    X[2].Y = p.d_ty[b];
    XENO_CUDA_CHECK(cudaStreamWaitEvent(st, p.ev_tyc[b], 0));  // (its last copy is done)
    xmm_launch<false>(p.nsm, (int)(D / 128), 1, st, X[2], X[2], (int)D, (int)I, qh, qhs, nullptr, mc, (int)D);
    XENO_CUDA_CHECK(cudaEventRecord(p.ev_ty[b], st));
    XENO_CUDA_CHECK(cudaStreamWaitEvent(p.ystream, p.ev_ty[b], 0));
    XENO_CUDA_CHECK(
        cudaMemcpyAsync(out + (size_t)m0 * D, p.d_ty[b], (size_t)mc * D * 4, cudaMemcpyDeviceToHost, p.ystream));
    XENO_CUDA_CHECK(cudaEventRecord(p.ev_tyc[b], p.ystream));
  }
}

void f4i_mats(GpuMoe::Impl& p, const GpuMoe::StreamExpert& e, const uint8_t* base, CeepuqMatD (&Mt)[3]) {
  const GpuMoe::Config& c = p.c;
  size_t off = 0;
  for (int m = 0; m < 3; ++m) {
    Mt[m].ns = e.n[m];
    for (int s = 0; s < e.n[m]; ++s) {
      const GpuMoe::CeepuqRec& r = e.r[m][s];
      Mt[m].s[s] = {base + off, r.strip0, r.strips};
      off += (r.bytes + 255) & ~(size_t)255;
    }
  }
  Mt[0].N = Mt[1].N = c.inter, Mt[0].Kd = Mt[1].Kd = c.dim;
  Mt[2].N = c.dim, Mt[2].Kd = c.inter;
}

void f4_exact_x(GpuMoe::Impl& p, const float* dx, int T, cudaStream_t st) {
  const int nu = T * (p.c.dim / 128);
  k_f4_xq<<<(nu + 7) / 8, 256, 0, st>>>(dx, T, p.c.dim, p.d_fq, p.d_fqs);
}

// k_f4i_codes: the codes in b_w13 / b_w2, the row and plain-scale data in d_trs / d_ffw / d_ffe (their bf16 tag is
// dropped)
void f4_mats(GpuMoe::Impl& p, const CeepuqMatD (&Mt)[3], bool plain, cudaStream_t st, XmmMat (&X)[3]) {
  const GpuMoe::Config& c = p.c;
  const size_t D = c.dim, I = c.inter, nw = D * I;
  int8_t* const w13 = reinterpret_cast<int8_t*>(p.b_w13);
  int8_t* const P1[3] = {w13, w13 + nw, reinterpret_cast<int8_t*>(p.b_w2)};
  float* const rsf[3] = {p.d_trs, p.d_trs + I, p.d_trs + 2 * I};
  uint8_t* const fw[3] = {p.d_ffw, p.d_ffw + I / 16, p.d_ffw + 2 * (I / 16)};
  uint8_t* const fe[3] = {p.d_ffe, p.d_ffe + nw / 32, p.d_ffe + 2 * (nw / 32)};
  for (int m = 0; m < 3; ++m) {
    if (plain)
      k_f4i_codes<true><<<Mt[m].N / 16, 256, 0, st>>>(Mt[m], P1[m], rsf[m], fw[m], fe[m]);
    else
      k_f4i_codes<false><<<Mt[m].N / 16, 256, 0, st>>>(Mt[m], P1[m], rsf[m], fw[m], fe[m]);
  }
  p.bw_layer = -1;
  X[0] = {P1[0], nullptr, rsf[0], nullptr, fw[0], fe[0], p.b_gu};
  X[1] = {P1[1], nullptr, rsf[1], nullptr, fw[1], fe[1], p.b_gu + I};
  X[2] = {P1[2], nullptr, rsf[2], nullptr, fw[2], fe[2], nullptr};
}

// k_xmm / k_f4_swiglu_q: tok / wt the rows of d_fq and their routing weights (device lists)
void f4_tile(GpuMoe::Impl& p, XmmMat (&X)[3], const int* tok, const float* wt, int M, float* y, cudaStream_t st) {
  const GpuMoe::Config& c = p.c;
  const size_t D = c.dim, I = c.inter;
  const int tile = std::min(c.max_tokens, kBigTile);  // (the rows b_gu / b_h hold)
  int8_t* const qh = reinterpret_cast<int8_t*>(p.b_h);
  float* const qhs = reinterpret_cast<float*>(qh + (size_t)tile * I);
  xmm_launch<true>(p.nsm, (int)(I / 128), 2, st, X[0], X[1], (int)I, (int)D, p.d_fq, p.d_fqs, tok, M, 2 * (int)I);
  k_f4_swiglu_q<<<(M * (int)(I / 128) + 7) / 8, 256, 0, st>>>(p.b_gu, M, (int)I, c.swiglu_limit, wt, qh, qhs);
  X[2].Y = y;
  xmm_launch<true>(p.nsm, (int)(D / 128), 1, st, X[2], X[2], (int)D, (int)I, qh, qhs, nullptr, M, (int)D);
}

void f4i_exact_expert(GpuMoe::Impl& p, const CeepuqMatD (&Mt)[3], const int* tok, const float* wt, int M, float* out,
                      cudaStream_t st) {
  const size_t D = p.c.dim;
  XmmMat X[3];
  f4_mats(p, Mt, false, st, X);
  const int tile = std::min(p.c.max_tokens, kBigTile);
  for (int m0 = 0; m0 < M; m0 += tile) {
    const int mc = std::min(tile, M - m0), b = p.ty_n++ & 1;
    XENO_CUDA_CHECK(cudaStreamWaitEvent(st, p.ev_tyc[b], 0));  // (its last copy is done)
    f4_tile(p, X, tok + m0, wt + m0, mc, p.d_ty[b], st);
    XENO_CUDA_CHECK(cudaEventRecord(p.ev_ty[b], st));
    XENO_CUDA_CHECK(cudaStreamWaitEvent(p.ystream, p.ev_ty[b], 0));
    XENO_CUDA_CHECK(
        cudaMemcpyAsync(out + (size_t)m0 * D, p.d_ty[b], (size_t)mc * D * 4, cudaMemcpyDeviceToHost, p.ystream));
    XENO_CUDA_CHECK(cudaEventRecord(p.ev_tyc[b], p.ystream));
  }
}

}  // namespace moe_cuda

namespace {
// d_rstage of at least cap bytes (what it held is dropped)
bool rstage_reserve(GpuMoe::Impl& p, size_t cap) {
  p.rstage_clear();
  if (cap <= p.rstage_cap) return true;
  device_free(p.d_rstage);
  p.d_rstage = nullptr;
  p.rstage_cap = 0;
  if (device_alloc(&p.d_rstage, cap) != cudaSuccess) return cudaGetLastError(), false;
  p.rstage_cap = cap;
  return true;
}
}  // namespace

bool GpuMoe::set_ceepuq(const CeepuqTables& t, const std::vector<const float*>& sh,
                        const std::vector<const float*>& si) {
  ZoneScoped;
  Impl& p = *p_;
  if (!p.big_ok) {
    spdlog::warn("GpuMoe::set_ceepuq: no tensor-core path (max_tokens {})", p.c.max_tokens);
    return false;
  }
  int8_t tab[5][128] = {};
  for (int K = 2; K <= 4; ++K) {
    if (!t.table[K] || t.size[K] > 128) {
      spdlog::warn("GpuMoe::set_ceepuq: table K={} ({} entries)", K, t.size[K]);
      return false;
    }
    memcpy(tab[K], t.table[K], t.size[K]);
  }
  const int s256 = t.s256 ? 1 : 0;
  XENO_CUDA_CHECK(cudaMemcpyToSymbol(c_ceepuq_tab, tab, sizeof tab));
  XENO_CUDA_CHECK(cudaMemcpyToSymbol(c_ceepuq_s256, &s256, sizeof s256));
  // GF(2^8) with the AES polynomial (ceepuq.cpp gf_mul): log / exp tables of the generator 3, exp doubled (no mod 255)
  std::vector<uint8_t> gf(kGfBytes, 0);
  for (int i = 0, x = 1; i < 255; ++i) {
    gf[256 + i] = gf[256 + 255 + i] = (uint8_t)x, gf[x] = (uint8_t)i;
    x ^= (x << 1) ^ ((x & 0x80) ? 0x11B : 0);  // x · 3
  }
  if (!p.d_gf && device_alloc(&p.d_gf, kGfBytes) != cudaSuccess) return cudaGetLastError(), false;
  XENO_CUDA_CHECK(cudaMemcpy(p.d_gf, gf.data(), kGfBytes, cudaMemcpyHostToDevice));
  const size_t L = std::max(sh.size(), si.size());
  p.d_sh.assign(L, nullptr);
  p.d_si.assign(L, nullptr);
  for (size_t l = 0; l < L; ++l) {
    if (l >= sh.size() || l >= si.size() || !sh[l] || !si[l]) continue;
    if (device_alloc(&p.d_sh[l], (size_t)p.c.dim * 4) != cudaSuccess ||
        device_alloc(&p.d_si[l], (size_t)p.c.inter * 4) != cudaSuccess)
      return cudaGetLastError(), false;
    XENO_CUDA_CHECK(cudaMemcpy(p.d_sh[l], sh[l], (size_t)p.c.dim * 4, cudaMemcpyHostToDevice));
    XENO_CUDA_CHECK(cudaMemcpy(p.d_si[l], si[l], (size_t)p.c.inter * 4, cudaMemcpyHostToDevice));
  }
  // three experts' records: 3 matrices of dim x inter at <= 4 bits each, headers and alignment
  if (!rstage_reserve(p, (size_t)3 * 3 * p.c.dim * p.c.inter / 2 + ((size_t)4 << 20))) return false;
  p.ceepuq_s256 = t.s256, p.ceepuq_tscale = t.s256 ? t.scale[3] : t.scale[2];  // (ceepuq_gemv.cpp make_decode_consts)
  {
    const size_t D = p.c.dim, I = p.c.inter, T = p.c.max_tokens;
    if (!p.d_tq &&
        (device_alloc(&p.d_tq, T * D) != cudaSuccess || device_alloc(&p.d_tqs, T * (D / 128) * 4) != cudaSuccess ||
         device_alloc(&p.d_tcs, (2 * (I / 16) * (D / 128) + (D / 16) * (I / 128)) * 4) != cudaSuccess ||
         device_alloc(&p.d_twt, T * 4) != cudaSuccess || device_alloc(&p.d_ttok, T * 4) != cudaSuccess ||
         device_alloc(&p.d_ty[0], std::min<size_t>(T, kBigTile) * D * 4) != cudaSuccess ||
         device_alloc(&p.d_ty[1], std::min<size_t>(T, kBigTile) * D * 4) != cudaSuccess))
      return cudaGetLastError(), false;
  }
  p.ceepuq_ok = true;
  return true;
}
bool GpuMoe::ceepuq_ready() const { return p_->ceepuq_ok; }

bool GpuMoe::set_panel_stream() {
  Impl& p = *p_;
  if (!p.big_ok) return false;
  // the largest expert: three matrices of dim x inter weights, at most Q8B's 2176 B per 2048 weights
  if (!rstage_reserve(p, (size_t)3 * p.c.dim * p.c.inter / 2048 * 2176 + ((size_t)4 << 20))) return false;
  p.panel_ok = true;
  return true;
}

bool GpuMoe::set_exact_rows(float* rows, size_t nrows) {
  Impl& p = *p_;
  cuda_mem::host_unregister(p.h_xrows);
  p.h_xrows = nullptr, p.xrows_cap = 0;
  if (!rows || cuda_mem::host_register(rows, nrows * p.c.dim * 4, cudaHostRegisterPortable) != cudaSuccess)
    return cudaGetLastError(), false;
  p.h_xrows = rows, p.xrows_cap = nrows;
  return true;
}
bool GpuMoe::exact_rows_ready(unsigned seq) const { return *p_->h_xflag == seq; }
unsigned GpuMoe::last_seq() const { return p_->seq; }

bool GpuMoe::ceepuq_exact(int layer, const StreamExpert& e, const float* x, int T, const int* tok, const float* wt,
                          int M, float* y, float* gu, int8_t* qh, float* qhs) {
  ZoneScoped;
  Impl& p = *p_;
  const int tile = std::min(p.c.max_tokens, kBigTile);
  if (!p.ceepuq_ok || M > tile || T > p.c.max_tokens) return false;
  if (p.pending) wait();
  p.rstage_clear();
  const Config& c = p.c;
  size_t off = 0;
  for (int m = 0; m < 3; ++m)
    for (int k = 0; k < e.n[m]; ++k) {
      XENO_CUDA_CHECK(cudaMemcpy(p.d_rstage + off, e.r[m][k].rec, e.r[m][k].bytes, cudaMemcpyHostToDevice));
      off += (e.r[m][k].bytes + 255) & ~(size_t)255;
    }
  const bool f4i = e.fmt[0] == kF4I;
  CeepuqMatD Mt[3];
  if (f4i)
    f4i_mats(p, e, p.d_rstage, Mt);
  else
    ceepuq_mats(p, layer, e, p.d_rstage, Mt);
  float* dx = nullptr;
  XENO_CUDA_CHECK(device_alloc(&dx, (size_t)T * c.dim * 4));
  XENO_CUDA_CHECK(cudaMemcpy(dx, x, (size_t)T * c.dim * 4, cudaMemcpyHostToDevice));
  XENO_CUDA_CHECK(cudaMemcpy(p.d_ttok, tok, (size_t)M * 4, cudaMemcpyHostToDevice));
  XENO_CUDA_CHECK(cudaMemcpy(p.d_twt, wt, (size_t)M * 4, cudaMemcpyHostToDevice));
  if (f4i) {
    f4_exact_x(p, dx, T, p.stream);
    f4i_exact_expert(p, Mt, p.d_ttok, p.d_twt, M, y, p.stream);
  } else {
    ceepuq_exact_x(p, layer, dx, T, p.stream);
    ceepuq_exact_expert(p, layer, Mt, p.d_ttok, p.d_twt, M, y, p.stream);
  }
  XENO_CUDA_CHECK(cudaStreamSynchronize(p.stream));
  XENO_CUDA_CHECK(cudaStreamSynchronize(p.ystream));
  XENO_CUDA_CHECK(cudaGetLastError());
  if (gu) XENO_CUDA_CHECK(cudaMemcpy(gu, p.b_gu, (size_t)M * 2 * c.inter * 4, cudaMemcpyDeviceToHost));
  if (qh) XENO_CUDA_CHECK(cudaMemcpy(qh, p.b_h, (size_t)M * c.inter, cudaMemcpyDeviceToHost));
  if (qhs)
    XENO_CUDA_CHECK(cudaMemcpy(qhs, reinterpret_cast<int8_t*>(p.b_h) + (size_t)tile * c.inter,
                               (size_t)M * (c.inter / (f4i ? 32 : 128)) * 4, cudaMemcpyDeviceToHost));
  device_free(dx);
  return true;
}

}  // namespace xeno
