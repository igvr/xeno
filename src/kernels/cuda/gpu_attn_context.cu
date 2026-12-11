// GpuAttn: the conversations' context memory (compressed caches and index keys mapped into their address ranges in
// chunks, all slots drawing on one budget), conversation slots, snapshots and the state blob's copies.
#include <spdlog/spdlog.h>

#include <cmath>

#include "core/trace.h"
#include "kernels/cuda/gpu_attn_impl.cuh"

namespace xeno {

// ---- context memory

bool GpuAttn::Impl::ctx_create(CUmemGenericAllocationHandle& h) const {
  const CUmemAllocationProp prop = ctx_prop();
  if (cuMemCreate(&h, ctx_chunk, &prop, 0) != CUDA_SUCCESS) return false;
  trace::alloc((const void*)(uintptr_t)h, ctx_chunk, trace::kMemGpu);
  return true;
}
void GpuAttn::Impl::ctx_release(CUmemGenericAllocationHandle h) const {
  trace::free((const void*)(uintptr_t)h, trace::kMemGpu);
  XENO_CU_CHECK(cuMemRelease(h));
}

bool GpuAttn::Impl::ctx_hold(size_t n) {
  while (ctx_free.size() < n && ctx_lent) {
    CUmemGenericAllocationHandle h;
    if (!ctx_create(h)) return false;
    ctx_free.push_back(h), --ctx_lent;
  }
  while (ctx_free.size() > n) {
    ctx_release(ctx_free.back());
    ctx_free.pop_back(), ++ctx_lent;
  }
  return ctx_free.size() >= n;
}

bool GpuAttn::Impl::grow_to(int s, Grow& g, size_t bytes) {
  if (g.mapped >= bytes) return true;
  ZoneScopedN("GpuAttn context map");
  CUmemAccessDesc acc = {};
  acc.location = ctx_prop().location;
  acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  while (g.mapped < bytes) {
    if (g.mapped + ctx_chunk > g.va_bytes || ctx_free.empty()) return false;
    const CUmemGenericAllocationHandle h = ctx_free.back();
    ctx_free.pop_back();
    XENO_CU_CHECK(cuMemMap(g.va + g.mapped, ctx_chunk, 0, h, 0));
    XENO_CU_CHECK(cuMemSetAccess(g.va + g.mapped, ctx_chunk, &acc, 1));
    XENO_CUDA_CHECK(cudaMemsetAsync((void*)(g.va + g.mapped), 0, ctx_chunk, st));
    g.chunks.push_back(h);
    g.mapped += ctx_chunk;
    ctx_used += ctx_chunk;
    slot_bytes[s] += ctx_chunk;
  }
  TracyPlot("gpu context bytes", (int64_t)ctx_used);
  return true;
}
void GpuAttn::Impl::grow_release(int s, Grow& g) {
  if (g.chunks.empty()) return;
  ZoneScopedN("GpuAttn context unmap");
  for (size_t i = 0; i < g.chunks.size(); ++i) {
    XENO_CU_CHECK(cuMemUnmap(g.va + i * ctx_chunk, ctx_chunk));
    ctx_free.push_back(g.chunks[i]);
  }
  ctx_used -= g.mapped;
  slot_bytes[s] -= g.mapped;
  g.chunks.clear();
  g.mapped = 0;
  TracyPlot("gpu context bytes", (int64_t)ctx_used);
}
int64_t GpuAttn::Impl::slot_reserved(int s) const {
  int64_t pos = c.max_seq;
  for (size_t l = 0; l < L.size(); ++l) {
    const DLayer& d = L[l];
    if (!d.present || !d.kv_source) continue;
    const auto& g = grow[s][l];
    const int64_t e =
        std::min<int64_t>((int64_t)(g[0].mapped / kCompBytes), (int64_t)(g[1].mapped / kIdxGroupBytes) * kIdxGroup);
    const int64_t fixed = 2 + kGemvMaxT;  // ctx_entries' constant part: the largest n with ctx_entries(n) <= e
    pos = std::min(pos, e < fixed ? (int64_t)0 : (e - fixed) * d.ratio + d.ratio - 1);
  }
  return pos;
}
void GpuAttn::set_context_budget(size_t bytes) {
  ZoneScopedN("GpuAttn context budget");
  p_->drain();
  Impl& p = *p_;
  p.ctx_current();
  const size_t want = bytes / p.ctx_chunk;
  p.ctx_hold(p.ctx_free.size() + p.ctx_lent);  // (a budget is set with every chunk of it held)
  while (p.ctx_budget() / p.ctx_chunk < want) {
    CUmemGenericAllocationHandle h;
    if (!p.ctx_create(h)) break;  // the device has no more: context_budget() says
    p.ctx_free.push_back(h);
  }
  while (p.ctx_budget() / p.ctx_chunk > want && !p.ctx_free.empty()) {
    p.ctx_release(p.ctx_free.back());
    p.ctx_free.pop_back();
  }
}
size_t GpuAttn::context_hold(size_t bytes) {
  ZoneScopedN("GpuAttn context hold");
  p_->drain();
  Impl& p = *p_;
  p.ctx_current();
  p.ctx_hold(std::min((bytes + p.ctx_chunk - 1) / p.ctx_chunk, p.ctx_free.size() + p.ctx_lent));
  return p.ctx_free.size() * p.ctx_chunk;
}
size_t GpuAttn::context_held_bytes() const { return p_->ctx_free.size() * p_->ctx_chunk; }
size_t GpuAttn::context_budget() const { return p_->ctx_budget(); }
size_t GpuAttn::context_bytes() const { return p_->ctx_used; }
size_t GpuAttn::slot_context_bytes() const { return p_->slot_bytes[p_->cur]; }
size_t GpuAttn::context_chunk_bytes() const { return p_->ctx_chunk; }
int64_t GpuAttn::reserved() const { return p_->seq_res; }
double GpuAttn::context_bytes_per_position() const {
  double b = 0;
  for (const DLayer& d : p_->L)
    if (d.present && d.kv_source) b += (double)(kCompBytes + kIdxGroupBytes / kIdxGroup) / d.ratio;
  return b;
}
size_t GpuAttn::context_bytes_for(int64_t positions) const {
  const Impl& p = *p_;
  size_t b = 0;
  for (const DLayer& d : p.L) {
    if (!d.present || !d.kv_source) continue;
    const int64_t e = ctx_entries(positions, d.ratio);
    for (size_t want : {(size_t)e * kCompBytes, ctx_icomp_bytes(e)})
      b += (want + p.ctx_chunk - 1) / p.ctx_chunk * p.ctx_chunk;
  }
  return b;
}
bool GpuAttn::reserve(int64_t positions) {
  p_->drain();
  Impl& p = *p_;
  if (positions <= p.seq_res) return true;
  if (positions > p.c.max_seq) return false;
  ZoneScopedN("GpuAttn reserve");
  auto up = [&](size_t b) { return (b + p.ctx_chunk - 1) / p.ctx_chunk * p.ctx_chunk; };
  size_t need = 0;
  for (size_t l = 0; l < p.L.size(); ++l) {
    const DLayer& d = p.L[l];
    if (!d.present || !d.kv_source) continue;
    const int64_t e = ctx_entries(positions, d.ratio);
    const size_t want[2] = {up((size_t)e * kCompBytes), up(ctx_icomp_bytes(e))};
    for (int i = 0; i < 2; ++i) need += want[i] > p.grow[p.cur][l][i].mapped ? want[i] - p.grow[p.cur][l][i].mapped : 0;
  }
  if (need > (p.ctx_free.size() + p.ctx_lent) * p.ctx_chunk) return false;
  p.ctx_current();
  // lent chunks come back from the device: when it has none to give, the caller frees what it placed there
  if (need > p.ctx_free.size() * p.ctx_chunk && !p.ctx_hold(need / p.ctx_chunk)) return false;
  bool ok = true;
  for (size_t l = 0; ok && l < p.L.size(); ++l) {
    const DLayer& d = p.L[l];
    if (!d.present || !d.kv_source) continue;
    const int64_t e = ctx_entries(positions, d.ratio);
    ok = p.grow_to(p.cur, p.grow[p.cur][l][0], (size_t)e * kCompBytes) &&
         p.grow_to(p.cur, p.grow[p.cur][l][1], ctx_icomp_bytes(e));
    p.S(l).cap = (int64_t)(p.grow[p.cur][l][0].mapped / kCompBytes);
  }
  p.seq_res = p.slot_reserved(p.cur);
  return ok;
}

// ---- conversation slots

void GpuAttn::Impl::slot_save(int s) {
  FwdSlot& f = fs[s];
  f.f_pos = f_pos, f.f_T = f_T, f.f_dec0 = f_dec0, f.f_rope_lo = f_rope_lo, f.f_win_lo = f_win_lo, f.f_rec = f_rec;
  f.snap_mask = snap_mask, f.seq_res = seq_res, f.f_big = f_big;
  f.rec.swap(rec);
}
void GpuAttn::Impl::slot_load(int s) {
  FwdSlot& f = fs[s];
  f_pos = f.f_pos, f_T = f.f_T, f_dec0 = f.f_dec0, f_rope_lo = f.f_rope_lo, f_win_lo = f.f_win_lo, f_rec = f.f_rec;
  snap_mask = f.snap_mask, seq_res = f.seq_res, f_big = f.f_big;
  rec.swap(f.rec);
  use_scratch(f_big ? fbig : fsmall[s]);
}
void GpuAttn::Impl::use_slot(int s) {
  Impl& p = *this;
  if (s == p.cur) return;
  XENO_CHECK(s >= 0 && s < (int)p.fs.size(), "GpuAttn: slot {} of {}", s, p.fs.size());
  p.slot_save(p.cur);
  p.slot_load(s);
  p.cur = s;
}

int GpuAttn::slots() const { return (int)p_->fs.size(); }
int GpuAttn::slot() const {
  p_->drain();
  return p_->cur;
}
void GpuAttn::set_slot(int s) {
  p_->drain();
  p_->use_slot(s);
}

// ---- state

void GpuAttn::reset() {
  ZoneScopedN("GpuAttn reset slot");
  p_->drain();
  Impl& p = *p_;
  const int D = p.c.head_dim;
  for (size_t l = 0; l < p.L.size(); ++l) {
    const DLayer& d = p.L[l];
    LayerSlot& s = p.S(l);
    if (!d.present) continue;
    s.n_comp = 0;
    XENO_CUDA_CHECK(cudaMemsetAsync(s.ring, 0, (size_t)p.c.window * kSlot, p.st));
    // (a kv source's memory goes back below; a chunk is zeroed when it is mapped, as the CPU's reset zeroes its
    // caches: the blob's partial last index group holds zero lanes)
    if (d.kv_source) s.cap = 0;
    if (s.st_kv) {
      const size_t sf = (size_t)std::max(1, d.ratio) * D;
      XENO_CUDA_CHECK(cudaMemsetAsync(s.st_kv, 0, sf * 4, p.st));
      std::vector<float> ninf(sf, -INFINITY);
      XENO_CUDA_CHECK(cudaMemcpyAsync(s.st_sc, ninf.data(), sf * 4, cudaMemcpyHostToDevice, p.st));
      XENO_CUDA_CHECK(cudaStreamSynchronize(p.st));
    }
  }
  for (auto& r : p.rec) r.valid = false;
  p.snap_mask = 0;
  XENO_CUDA_CHECK(cudaStreamSynchronize(p.st));
  p.ctx_current();
  for (auto& gl : p.grow[p.cur])
    for (Grow& g : gl) p.grow_release(p.cur, g);
  p.seq_res = p.slot_reserved(p.cur);
}

void GpuAttn::selection(int pos, int T, int32_t* sel, int32_t* nsel, int ld) {
  p_->drain();
  XENO_CHECK(!p_->parked.valid, "GpuAttn: selection() while layer {}'s call launched ahead waits", p_->parked.l);
  Impl& p = *p_;
  const int row0 = pos - p.f_pos;
  XENO_CUDA_CHECK(cudaMemcpy2DAsync(sel, (size_t)ld * 4, p.dsel + (size_t)row0 * p.c.index_topk,
                                    (size_t)p.c.index_topk * 4, (size_t)std::min(ld, p.c.index_topk) * 4, T,
                                    cudaMemcpyDeviceToHost, p.st));
  XENO_CUDA_CHECK(cudaMemcpyAsync(nsel, p.dnsel + row0, (size_t)T * 4, cudaMemcpyDeviceToHost, p.st));
  XENO_CUDA_CHECK(cudaStreamSynchronize(p.st));
}

void GpuAttn::snapshot_save(int i) {
  ZoneScopedN("GpuAttn snapshot save");
  p_->drain();
  Impl& p = *p_;
  XENO_CHECK(i >= 0 && i < p.c.n_snap, "GpuAttn: snapshot {} of {}", i, p.c.n_snap);
  const int D = p.c.head_dim;
  const size_t rb = (size_t)p.c.window * kSlot;
  for (size_t l = 0; l < p.L.size(); ++l) {
    const DLayer& d = p.L[l];
    LayerSlot& s = p.S(l);
    if (!d.present) continue;
    XENO_CUDA_CHECK(cudaMemcpyAsync(s.snap_ring + i * rb, s.ring, rb, cudaMemcpyDeviceToDevice, p.st));
    if (d.kv_source) {
      const size_t sf = (size_t)std::max(1, d.ratio) * D;
      XENO_CUDA_CHECK(cudaMemcpyAsync(s.snap_kv + i * sf, s.st_kv, sf * 4, cudaMemcpyDeviceToDevice, p.st));
      XENO_CUDA_CHECK(cudaMemcpyAsync(s.snap_sc + i * sf, s.st_sc, sf * 4, cudaMemcpyDeviceToDevice, p.st));
    }
    s.snap_n.v[i] = s.n_comp;
  }
  p.snap_mask |= 1u << i;
  XENO_CUDA_CHECK(cudaStreamSynchronize(p.st));
}
void GpuAttn::snapshot_restore(int i) {
  ZoneScopedN("GpuAttn snapshot restore");
  p_->drain();
  Impl& p = *p_;
  XENO_CHECK(i >= 0 && i < p.c.n_snap, "GpuAttn: snapshot {} of {}", i, p.c.n_snap);
  const int D = p.c.head_dim;
  const size_t rb = (size_t)p.c.window * kSlot;
  if (!(p.snap_mask >> i & 1)) return;
  for (size_t l = 0; l < p.L.size(); ++l) {
    const DLayer& d = p.L[l];
    LayerSlot& s = p.S(l);
    if (!d.present) continue;
    XENO_CUDA_CHECK(cudaMemcpyAsync(s.ring, s.snap_ring + i * rb, rb, cudaMemcpyDeviceToDevice, p.st));
    if (d.kv_source) {
      const size_t sf = (size_t)std::max(1, d.ratio) * D;
      XENO_CUDA_CHECK(cudaMemcpyAsync(s.st_kv, s.snap_kv + i * sf, sf * 4, cudaMemcpyDeviceToDevice, p.st));
      XENO_CUDA_CHECK(cudaMemcpyAsync(s.st_sc, s.snap_sc + i * sf, sf * 4, cudaMemcpyDeviceToDevice, p.st));
    }
    s.n_comp = s.snap_n.v[i];
  }
  for (auto& r : p.rec) r.valid = false;
  XENO_CUDA_CHECK(cudaStreamSynchronize(p.st));
}

int GpuAttn::n_comp(int l) const {
  p_->drain();
  return p_->S(l).n_comp;
}
void GpuAttn::set_n_comp(int l, int n) {
  p_->drain();
  p_->S(l).n_comp = n;
}

void GpuAttn::state_copy(int l, int k, void* host, size_t n, bool to_host, size_t off) {
  ZoneScopedN("GpuAttn state copy");
  p_->drain();
  Impl& p = *p_;
  const LayerSlot& s = p.S(l);
  if (!n) return;
  void* dev[5] = {s.ring, s.st_kv, s.st_sc, s.comp, s.icomp};
  XENO_CHECK(k >= 0 && k <= 4 && dev[k], "GpuAttn: layer {} has no state segment {} ({} bytes)", l, k, n);
  XENO_CHECK(k < 3 || off + n <= p.grow[p.cur][l][k - 3].mapped,
             "GpuAttn: layer {} state segment {} bytes [{}, {}), {} mapped (reserve the positions first)", l, k, off,
             off + n, p.grow[p.cur][l][k - 3].mapped);
  uint8_t* dp = (uint8_t*)dev[k] + off;
  if (to_host)
    XENO_CUDA_CHECK(cudaMemcpyAsync(host, dp, n, cudaMemcpyDeviceToHost, p.st));
  else
    XENO_CUDA_CHECK(cudaMemcpyAsync(dp, host, n, cudaMemcpyHostToDevice, p.st));
  {
    ZoneScopedN("wait: gpu attn state copy");
    XENO_CUDA_CHECK(cudaStreamSynchronize(p.st));
  }
  if (!to_host) p.rec[l].valid = false;
}

}  // namespace xeno
