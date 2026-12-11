// GpuAttn: forwards and their calls. A decode / verify step call is a CUDA graph per (layer kind, rows, recording,
// host rows), captured on first use and launched with its launch values (Dyn) in a ring of mapped host blocks; it may
// be handed to the driver thread, or launched ahead of its input rows (prelaunch) and let go by the go word.
#include <spdlog/spdlog.h>

#include "core/trace.h"
#include "kernels/cuda/gpu_attn_impl.cuh"

namespace xeno {

void GpuAttn::begin_forward(int pos, int T, const float* rope_win, const float* rope_comp, int64_t rope_lo, int rope_n,
                            int64_t win_lo, int dec0, bool recording, int rope_avail) {
  p_->drain();
  XENO_CHECK(!p_->parked.valid, "GpuAttn: a forward begins while layer {}'s call launched ahead waits", p_->parked.l);
  Impl& p = *p_;
  p.f_big = T > kGemvMaxT;
  if (p.f_big) {
    XENO_CHECK(T <= p.fbig.rows, "GpuAttn: a forward of {} rows (at most {})", T, p.fbig.rows);
    p.big_slot = p.cur;
  }
  p.use_scratch(p.f_big ? p.fbig : p.fsmall[p.cur]);
  XENO_CHECK(rope_n <= p.rope_cap, "GpuAttn: {} RoPE rows > {}", rope_n, p.rope_cap);
  p.f_pos = pos;
  p.f_T = T;
  p.f_win_lo = win_lo;
  p.f_dec0 = dec0;
  p.f_rec = recording;
  // The RoPE rows: a position's are the same in every forward, so the tables keep what an earlier forward uploaded
  // and a forward inside those positions uploads nothing. One that is not uploads as far ahead as the host has rows
  // and the tables hold: the steps after it are inside.
  FwdScratch& z = p.f_big ? p.fbig : p.fsmall[p.cur];
  if (rope_lo >= z.rope_dlo && rope_lo + rope_n <= z.rope_dlo + z.rope_dn) {
    p.f_rope_lo = z.rope_dlo;
  } else {
    const int n =
        (int)std::min<int64_t>(p.f_big ? rope_n : std::max(rope_n, rope_avail), p.rope_cap);  // (a chunk: its own rows)
    const size_t b = (size_t)n * p.c.rope_dim * 4;
    XENO_CUDA_CHECK(cudaMemcpyAsync(p.drope[0], rope_win, b, cudaMemcpyHostToDevice, p.st));
    XENO_CUDA_CHECK(cudaMemcpyAsync(p.drope[1], rope_comp, b, cudaMemcpyHostToDevice, p.st));
    z.rope_dlo = rope_lo, z.rope_dn = n;
    p.f_rope_lo = rope_lo;
  }
  if (recording)
    for (auto& r : p.rec) r.valid = false;
}

// A call's checks and the host's state of it in the current slot: its rollback record, the compressed positions it
// completes.
void GpuAttn::Impl::account(int l, int pos, int T) {
  Impl& p = *this;
  const DLayer& d = p.L[l];
  LayerSlot& s = p.S(l);
  XENO_CHECK(
      T <= c.max_T && !(p.f_rec && T > kGemvMaxT) && pos + T <= p.seq_res && pos - p.f_pos + T <= p.fwd_cap &&
          !(p.f_big && p.big_slot != p.cur),
      "GpuAttn: {} rows at {} in slot {} (at most {} per call, {} recorded, {} rows in this forward; {} positions "
      "reserved; the long forward scratch is slot {}'s)",
      T, pos, p.cur, c.max_T, kGemvMaxT, p.fwd_cap, p.seq_res, p.big_slot);
  if (p.f_rec) {
    Impl::Rec& rc = p.rec[l];
    if (rc.valid && rc.pos + rc.T == pos) {  // the forward's next rows in a call of their own: one record (rec_rows)
      rc.T += T;
      XENO_CHECK(rc.T <= std::min(kGemvMaxT, c.window),
                 "GpuAttn: {} recorded rows of one forward in layer {} (at most {})", rc.T, l,
                 std::min(kGemvMaxT, c.window));
    } else {
      rc.valid = true;
      rc.pos = pos;
      rc.T = T;
      rc.n_comp0 = s.n_comp;
    }
  }
  if (d.kv_source) {
    const int64_t b0 = pos / d.ratio, b1 = ((int64_t)pos + T) / d.ratio;
    XENO_CHECK(s.n_comp == b0, "GpuAttn: layer {} holds {} compressed positions at position {} (ratio {})", l, s.n_comp,
               pos, d.ratio);
    s.n_comp = (int)b1;
  }
}

// ---- step graphs

Dyn GpuAttn::Impl::dyn_of(int l, int pos) const {
  const DLayer& d = L[l];
  const LayerSlot& s = S(l);
  const LayerSlot* kss = d.ratio && d.kv_src >= 0 ? &S(d.kv_src) : nullptr;
  Dyn y{};
  y.pos = pos;
  y.rope_lo = f_rope_lo;
  y.seq = seq;
  y.ring = s.ring, y.rec_ring = s.rec_ring, y.comp = s.comp, y.icomp = s.icomp;
  y.ks_comp = kss ? kss->comp : nullptr, y.ks_icomp = kss ? kss->icomp : nullptr;
  y.st_kv = s.st_kv, y.st_sc = s.st_sc, y.rec_kv = s.rec_kv, y.rec_sc = s.rec_sc, y.rec_ckv = s.rec_ckv,
  y.rec_csc = s.rec_csc;
  if (const int rr = rec_rows(l, pos)) {
    // a later call of a recorded forward: its slots and compressor rows behind the earlier calls'; the carried rows
    // before the forward are the first call's (the record kernel then copies the state onto itself)
    y.rec_ring += (size_t)rr * kSlot;
    if (y.rec_ckv) y.rec_ckv += (size_t)rr * c.head_dim, y.rec_csc += (size_t)rr * c.head_dim;
    y.rec_kv = y.st_kv, y.rec_sc = y.st_sc;
  }
  y.rope = drope[d.ratio ? 1 : 0], y.rope_c = drope[1];
  const size_t fr = (size_t)(pos - f_pos);  // the call's first row within the forward
  y.sel = dsel + fr * c.index_topk, y.nsel = dnsel + fr, y.cmask = dcmask + fr * cm_words, y.call = dcall + fr;
  y.clist = dclist ? dclist + fr * std::max(1, c.cand_topk) : nullptr;
  y.lw = d.lw;
  return y;
}
void GpuAttn::Impl::graphs_evict(size_t keep) {
  if (gexec.size() <= keep) return;
  ZoneScopedN("GpuAttn graphs evict");
  std::vector<uint64_t> ticks;
  for (auto& [k, e] : gexec) ticks.push_back(e.tick);
  std::nth_element(ticks.begin(), ticks.begin() + (long)(ticks.size() - keep), ticks.end());
  const uint64_t cutoff = ticks[ticks.size() - keep];  // the keep most recently launched stay
  XENO_CUDA_CHECK(cudaStreamSynchronize(st));          // none of them in flight
  for (auto it = gexec.begin(); it != gexec.end();)
    if (it->second.tick < cutoff) {
      if (it->second.ge) cudaGraphExecDestroy(it->second.ge);
      it = gexec.erase(it);
    } else {
      ++it;
    }
}
template <class F>
cudaGraphExec_t GpuAttn::Impl::graph_for(const GKey& k, F&& capture) {
  auto it = gexec.find(k);
  if (it == gexec.end()) {
    ZoneScopedN("GpuAttn graph capture");
    if (gexec.size() >= graph_max) graphs_evict(graph_max - graph_max / 4);
    cudaGraphExec_t ge = nullptr;
    for (int attempt = 0; attempt < 2 && !ge; ++attempt) {
      cudaGraph_t gr;
      cudaError_t e;
      {
        std::lock_guard<std::mutex> lk(capture_mu);
        XENO_CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        capture();
        XENO_CUDA_CHECK(cudaStreamEndCapture(st, &gr));
        {
          ZoneScopedN("GpuAttn graph instantiate");
          e = cudaGraphInstantiate(&ge, gr, 0);
        }
        XENO_CUDA_CHECK(cudaGraphDestroy(gr));
      }
      if (e == cudaSuccess) break;
      // out of device memory: the older half of the graphs goes, and no more than what then fits are kept from now on
      cudaGetLastError();
      ge = nullptr;
      if (attempt == 0 && gexec.size() >= 2) {
        graphs_evict(gexec.size() / 2);
        graph_max = std::max<size_t>(64, gexec.size() * 2);
      } else if (attempt == 1 || gexec.empty()) {
        static bool said = false;
        if (!said)
          spdlog::warn("GpuAttn: no device memory for a step graph ({}): such steps launch their kernels one by one",
                       cudaGetErrorString(e));
        said = true;
        return nullptr;
      }
    }
    if (!ge) return nullptr;
    it = gexec.emplace(k, GEntry{ge, 0}).first;
    TracyPlot("gpu attn step graphs", (int64_t)gexec.size());
  }
  it->second.tick = ++gtick;
  return it->second.ge;
}
size_t GpuAttn::step_graphs() const { return p_->gexec.size(); }
void GpuAttn::set_graph_limit(size_t n) { p_->graph_max = std::max<size_t>(64, n); }

// ---- calls

void GpuAttn::run_layer(int l, int pos, int T, const void* x, int64_t ldx, bool x_bf16, bool kv_only, float* const* out,
                        int n_out, int64_t ldo) {
  Impl& p = *p_;
  if (p.parked.valid) {  // launched ahead: let it go
    const Impl::Job& k = p.parked;
    XENO_CHECK(k.l == l && k.pos == pos && k.T == T && k.x == x && k.ldx == ldx && k.x_bf16 == x_bf16 && !kv_only &&
                   k.n_out == n_out && k.ldo == ldo && (n_out <= 0 || k.out[0] == out[0]) &&
                   (n_out <= 1 || k.out[1] == out[1]),
               "GpuAttn: layer {}, {} rows at {} is not the call launched ahead (layer {}, {} rows at {})", l, T, pos,
               k.l, k.T, k.pos);
    XENO_CHECK(!k.multi, "GpuAttn: layer {}, {} rows at {} while a multi call is launched ahead (layer {})", l, T, pos,
               k.l);
    p.parked.valid = false;
    p.go_to(k.seq);
    return;
  }
  Impl::Job j;
  j.seq = ++p.seq_post;
  j.l = l, j.pos = pos, j.T = T, j.x = x, j.ldx = ldx, j.x_bf16 = x_bf16, j.kv_only = kv_only, j.n_out = n_out,
  j.ldo = ldo;
  if (p.to_driver(T, kv_only) && n_out <= 2) {
    for (int i = 0; i < n_out; ++i) j.out[i] = out[i];
    p.post(j);
    return;
  }
  p.drain();
  p.run_layer_now(l, pos, T, x, ldx, x_bf16, kv_only, out, n_out, ldo, j.seq, false);
}

bool GpuAttn::prelaunch(int l, int pos, int T, const void* x, int64_t ldx, bool x_bf16, float* const* out, int n_out,
                        int64_t ldo) {
  Impl& p = *p_;
  if (!p.to_driver(T, false) || !p.graphs || n_out > 2 || p.parked.valid) return false;
  Impl::Job& j = p.parked;
  j = Impl::Job{};
  j.valid = j.park = true;
  j.seq = ++p.seq_post;
  j.l = l, j.pos = pos, j.T = T, j.x = x, j.ldx = ldx, j.x_bf16 = x_bf16, j.n_out = n_out, j.ldo = ldo;
  for (int i = 0; i < n_out; ++i) j.out[i] = out[i];
  p.post(j);
  return true;
}

void GpuAttn::Impl::run_layer_now(int l, int pos, int T, const void* x, int64_t ldx, bool x_bf16, bool kv_only,
                                  float* const* out, int n_out, int64_t ldo, unsigned seq_want, bool park) {
  ZoneScopedN("GpuAttn call");
  ZoneValue(l);
  Impl& p = *this;
  XENO_CHECK(p.L[l].present, "GpuAttn: layer {} not resident", l);
  p.account(l, pos, T);
  p.call_gg = p.groups_of(l, T, kv_only, out, n_out, ldo);
  p.call_oh = p.o_view(T, out, n_out, ldo);
  ++p.seq;
  XENO_CHECK(p.seq == seq_want, "GpuAttn: call {} handed over as {}", p.seq, seq_want);
  // Config::row_invariant (validation): a call of more than kGemvMaxT rows runs as windows of kGemvMaxT rows on the
  // GEMV kernels, so a row's result does not depend on how the prompt was cut into calls. A window before the last
  // publishes the previous call's number again (already complete): only the last one ends the call.
  if (T > kGemvMaxT && p.c.row_invariant) {
    const size_t xb = x_bf16 ? 2 : 4;
    std::vector<float*> o(std::max(0, n_out));
    for (int t0 = 0; t0 < T; t0 += kGemvMaxT) {
      const int nt = std::min(kGemvMaxT, T - t0);
      const bool last = t0 + nt == T;
      for (int i = 0; i < n_out; ++i) o[i] = out[i] + (size_t)t0 * ldo;
      if (!last) --p.seq;
      p.enqueue(l, pos + t0, nt, (const uint8_t*)x + (size_t)t0 * ldx * xb, ldx, x_bf16, kv_only, o.data(), n_out, ldo,
                nullptr);
      if (!last) ++p.seq;
    }
    return;
  }
  // decode / verify steps: one CUDA graph per (layer kind, rows, recording, host rows), captured on first use; a call
  // that is a row window of a longer forward (row offset, the approximate window cut) launches plainly
  const bool cut = p.f_win_lo >= 0 && l > p.f_dec0;
  if (T <= kGemvMaxT && !kv_only && p.graphs && (pos == p.f_pos || p.f_T <= kGemvMaxT) && !cut && !p.f_big) {
    // (no slot and no layer in the key: a graph reads the conversation's and the layer's addresses from its launch
    // values)
    Impl::GKey k{
        0,  p.L[l].kind, T, p.f_rec, x_bf16, x, ldx, n_out, n_out > 0 ? out[0] : nullptr, n_out > 1 ? out[1] : nullptr,
        ldo};
    const cudaGraphExec_t ge =
        p.graph_for(k, [&] { p.enqueue(l, pos, T, x, ldx, x_bf16, kv_only, out, n_out, ldo, p.d_dyn); });
    if (ge) {
      p.h_dyn[(size_t)(p.dyn_taken++ % kDynRing) * kMultiMax] = p.dyn_of(l, pos);
      if (!park) p.go_to(p.seq);  // (launched ahead: run_layer writes it)
      XENO_CUDA_CHECK(cudaGraphLaunch(ge, p.st));
      p.side_read(l, T, true);
      return;
    }
  }
  // no graph for a call launched ahead (no device memory for another one): it waits here for its rows
  while (park && (int)(*p.h_go - p.seq) < 0) __builtin_ia32_pause();
  p.enqueue(l, pos, T, x, ldx, x_bf16, kv_only, out, n_out, ldo, nullptr);
  if (T <= kGemvMaxT && !kv_only) p.side_read(l, T, false);
}

bool GpuAttn::prelaunch_multi(int l, const Call* cs, int n, const void* x, int64_t ldx, bool x_bf16, float* const* out,
                              int n_out, int64_t ldo) {
  Impl& p = *p_;
  if (!p.to_driver(1, false) || !p.graphs || n < 1 || n > kMultiMax || n_out > 2 || p.parked.valid) return false;
  Impl::Job& j = p.parked;
  j = Impl::Job{};
  j.valid = j.park = j.multi = true;
  j.seq = ++p.seq_post;
  j.l = l, j.n = n, j.x = x, j.ldx = ldx, j.x_bf16 = x_bf16, j.n_out = n_out, j.ldo = ldo;
  for (int i = 0; i < n; ++i) j.cs[i] = cs[i];
  for (int i = 0; i < n_out; ++i) j.out[i] = out[i];
  p.post(j);
  return true;
}

void GpuAttn::run_multi(int l, const Call* cs, int n, const void* x, int64_t ldx, bool x_bf16, float* const* out,
                        int n_out, int64_t ldo) {
  Impl& p = *p_;
  if (p.parked.valid) {  // launched ahead: let it go
    const Impl::Job& k = p.parked;
    bool same = k.multi && k.l == l && k.n == n && k.x == x && k.ldx == ldx && k.x_bf16 == x_bf16 && k.n_out == n_out &&
                k.ldo == ldo;
    for (int i = 0; same && i < n; ++i)
      same = k.cs[i].slot == cs[i].slot && k.cs[i].pos == cs[i].pos && k.cs[i].T == cs[i].T;
    for (int i = 0; same && i < n_out; ++i) same = k.out[i] == out[i];
    XENO_CHECK(same, "GpuAttn: run_multi of layer {} ({} conversations) is not the call launched ahead (layer {}, {})",
               l, n, k.l, k.multi ? "multi" : "one conversation");
    p.parked.valid = false;
    p.go_to(k.seq);
    return;
  }
  Impl::Job j;
  j.seq = ++p.seq_post;
  if (p.to_driver(1, false) && n >= 1 && n <= kMultiMax && n_out <= 2) {
    j.multi = true;
    j.l = l, j.n = n, j.x = x, j.ldx = ldx, j.x_bf16 = x_bf16, j.n_out = n_out, j.ldo = ldo;
    for (int i = 0; i < n; ++i) j.cs[i] = cs[i];
    for (int i = 0; i < n_out; ++i) j.out[i] = out[i];
    p.post(j);
    return;
  }
  p.drain();
  p.run_multi_now(l, cs, n, x, ldx, x_bf16, out, n_out, ldo, j.seq, false);
}

void GpuAttn::Impl::run_multi_now(int l, const Call* cs, int n, const void* x, int64_t ldx, bool x_bf16,
                                  float* const* out, int n_out, int64_t ldo, unsigned seq_want, bool park) {
  ZoneScopedN("GpuAttn multi call");
  ZoneValue(l);
  Impl& p = *this;
  XENO_CHECK(p.L[l].present && n >= 1 && n <= kMultiMax,
             "GpuAttn: run_multi of {} conversations (1 .. {}) in layer {} (resident: {})", n, kMultiMax, l,
             p.L[l].present);
  int Ttot = 0;
  uint64_t code = (uint64_t)n;
  bool plain = !p.graphs, rec = false;
  for (int i = 0; i < n; ++i) {
    use_slot(cs[i].slot);
    p.account(l, cs[i].pos, cs[i].T);
    plain |= cs[i].pos != p.f_pos || (p.f_win_lo >= 0 && l > p.f_dec0) || p.f_big;
    rec = p.f_rec;
    code =
        code << 5 | (uint64_t)cs[i].T;  // (the rows per conversation, not which slots: the graph reads their addresses)
    Ttot += cs[i].T;
  }
  XENO_CHECK(Ttot <= kGemvMaxT, "GpuAttn: run_multi of {} rows (at most {})", Ttot, kGemvMaxT);
  ++p.seq;
  XENO_CHECK(p.seq == seq_want, "GpuAttn: call {} handed over as {}", p.seq, seq_want);
  p.call_gg = p.groups_of(l, Ttot, false, out, n_out, ldo);
  p.call_oh = p.o_view(Ttot, out, n_out, ldo);
  if (!plain) {
    Impl::GKey k{
        -1,  p.L[l].kind, Ttot, rec, x_bf16, x, ldx, n_out, n_out > 0 ? out[0] : nullptr, n_out > 1 ? out[1] : nullptr,
        ldo, code};
    const cudaGraphExec_t ge =
        p.graph_for(k, [&] { p.enqueue_multi(l, cs, n, Ttot, x, ldx, x_bf16, out, n_out, ldo, true); });
    if (ge) {
      Dyn* h = p.h_dyn + (size_t)(p.dyn_taken++ % kDynRing) * kMultiMax;
      for (int i = n - 1; i >= 0; --i) {  // (ends on cs[0]'s slot, as the plain path does)
        use_slot(cs[i].slot);
        h[i] = p.dyn_of(l, cs[i].pos);
      }
      if (!park) p.go_to(p.seq);  // (launched ahead: run_multi writes it)
      XENO_CUDA_CHECK(cudaGraphLaunch(ge, p.st));
      p.side_read(l, Ttot, true);
      return;
    }
  }
  // no graph for a call launched ahead: it waits here for its rows
  while (park && (int)(*p.h_go - p.seq) < 0) __builtin_ia32_pause();
  p.enqueue_multi(l, cs, n, Ttot, x, ldx, x_bf16, out, n_out, ldo, false);
  p.side_read(l, Ttot, false);
}

void GpuAttn::Impl::driver_main() {
  if (c.driver_init) c.driver_init();
  trace::name_thread("gpu attn driver");
  XENO_CUDA_CHECK(cudaSetDevice(c.device));
  for (unsigned done = 0;;) {
    for (int spins = 0; j_put.load(std::memory_order_acquire) == done;) {
      if (drv_stop.load(std::memory_order_relaxed)) return;
      if (++spins < (1 << 16)) {
        __builtin_ia32_pause();
        continue;
      }
      std::unique_lock<std::mutex> lk(drv_mu);
      drv_asleep.store(1, std::memory_order_seq_cst);
      drv_cv.wait(lk, [&] { return drv_stop.load() || j_put.load(std::memory_order_seq_cst) != done; });
      drv_asleep.store(0, std::memory_order_relaxed);
      spins = 0;
    }
    const Job& j = jobs[done % kJobRing];
    if (j.multi)
      run_multi_now(j.l, j.cs, j.n, j.x, j.ldx, j.x_bf16, j.out, j.n_out, j.ldo, j.seq, j.park);
    else
      run_layer_now(j.l, j.pos, j.T, j.x, j.ldx, j.x_bf16, j.kv_only, j.out, j.n_out, j.ldo, j.seq, j.park);
    j_done.store(++done, std::memory_order_release);
  }
}

// ---- completion and the o path shared with the CPUs

bool GpuAttn::done(uint64_t n) const {
  if ((int32_t)(*p_->h_flag - (unsigned)n) >= 0) return true;
  // a failed kernel never writes the flag: look at the stream now and then instead of waiting forever
  static thread_local unsigned polls = 0;
  if ((++polls & 0xffff) == 0 && p_->capture_mu.try_lock()) {
    const cudaError_t e = cudaStreamQuery(p_->st);
    p_->capture_mu.unlock();
    if (e != cudaSuccess && e != cudaErrorNotReady) fatal("GpuAttn: {}", cudaGetErrorString(e));
  }
  return false;
}
void GpuAttn::wait() {
  ZoneScopedN("wait: gpu attn");
  p_->drain();
  Impl& p = *p_;
  XENO_CUDA_CHECK(cudaStreamSynchronize(p.st));
}
void GpuAttn::set_side_extra(int l, const void* w, size_t bytes) {
  Impl& p = *p_;
  if (l < 0) return;
  if ((int)p.side_extra.size() <= l) p.side_extra.resize(l + 1, {nullptr, 0});
  p.side_extra[l] = {(const uint8_t*)w, w ? bytes : 0};
}
void GpuAttn::set_o_buffer(const float* out, uint16_t* o, int rows) {
  for (Impl::OBuf& b : p_->obufs)
    if (b.out == out) {
      b.o = o, b.rows = rows;
      return;
    }
  p_->obufs.push_back({out, o, rows});
}
int GpuAttn::gemv_splits(int K) { return Impl::ks_of(K); }
bool GpuAttn::o_ready(uint64_t n) const { return (int32_t)(*p_->h_oflag - (unsigned)n) >= 0; }
bool GpuAttn::o_shared(int l, int T, const float* out, int64_t ldo) const {
  float* const o[1] = {const_cast<float*>(out)};
  return p_->groups_of(l, T, false, o, 1, ldo) != p_->c.o_groups;
}

}  // namespace xeno
