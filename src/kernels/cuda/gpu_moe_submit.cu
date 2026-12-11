// GpuMoe: submits and their completion. A submit is enqueued on the calling thread, or handed to the driver thread
// (prefill submits; decode submits too with Config::decode_driver); the device publishes the submit's sequence number
// in mapped host memory when its result rows are written.
#include <spdlog/spdlog.h>

#include "core/common.h"
#include "core/trace.h"
#include "kernels/cuda/gpu_moe_impl.cuh"

namespace xeno {

using namespace moe_cuda;

namespace {

inline void cpu_pause() {
#if defined(__x86_64__)
  __builtin_ia32_pause();
#endif
}

void run_job(GpuMoe::Impl& p, int kind, int layer, const float* x, int T, const int32_t* tok, const int32_t* slot,
             const float* wt, int n, unsigned seq) {
  if (kind == kPre)
    enqueue_pre(p, layer, x, T, tok, slot, wt, n, seq);
  else if (kind == kRest)
    enqueue_rest(p, layer, x, T, tok, slot, wt, n, seq);
  else if (T <= GpuMoe::kMaxExactTok)
    enqueue_step(p, layer, x, T, tok, slot, wt, n, seq);
  else
    enqueue_prefill(p, layer, x, T, tok, slot, wt, n, seq);
  if (p.c.tail && T <= GpuMoe::kMaxExactTok && kind != kPre) p.c.tail(kind == kRest ? p.stream2 : p.stream);
}

}  // namespace

bool GpuMoe::submit_pre(int layer, const float* x, int T, int slot) {
  Impl& p = *p_;
  if (T < 1 || T > std::min(kMaxExactTok, p.c.max_tokens) || !p.expert(layer, slot)) return false;
  if (p.pending) wait();
  p.sx.clear();
  p.pre_layer = layer, p.pre_slot = slot, p.pre_T = T, p.pre_x = x;
  const int b = p.job_list(p.seq + 1, T);
  for (int t = 0; t < T; ++t) p.jtok[b][t] = t, p.jslot[b][t] = slot, p.jwt[b][t] = 1.f;
  submit_impl(layer, x, T, p.jtok[b].data(), p.jslot[b].data(), p.jwt[b].data(), T, kPre);
  return true;
}

void GpuMoe::submit(int layer, const float* x, int T, const int32_t* tok, const int32_t* slot, const float* wt, int n) {
  Impl& p = *p_;
  if (p.pre_layer >= 0) {  // the second part of the step submit_pre began: everything but its slot
    // (into the next job's list set: the driver may still read the first part's)
    const int b = p.job_list(p.seq + 1, n);
    std::vector<int32_t>& tok2 = p.jtok[b];
    std::vector<int32_t>& slot2 = p.jslot[b];
    std::vector<float>& wt2 = p.jwt[b];
    int npre = 0, n2 = 0;
    bool same = layer == p.pre_layer && T == p.pre_T && x == p.pre_x;
    for (int i = 0; i < n; ++i) {
      if (slot[i] == p.pre_slot) {
        same &= wt[i] == 1.f;
        ++npre;
        continue;
      }
      same &= slot[i] < p.pre_slot;
      tok2[n2] = tok[i];
      slot2[n2] = slot[i];
      wt2[n2] = wt[i];
      ++n2;
    }
    XENO_CHECK(same && npre == T, "GpuMoe::submit: not the step submit_pre began (layer {}, {} rows)", p.pre_layer,
               p.pre_T);
    p.pre_layer = -1;
    if (n2 == 0) {  // the first part's result is the step's
      if (p.c.tail) {
        if (p.drv.joinable() && p.drv_spin)
          p.tail_req.fetch_add(1, std::memory_order_release);  // (the thread that launched it)
        else
          p.c.tail(p.stream);
      }
      return;
    }
    while (p.enq_done.load(std::memory_order_acquire) != p.seq)
      cpu_pause();  // the driver still holds the first part's job
    submit_impl(layer, x, T, tok2.data(), slot2.data(), wt2.data(), n2, kRest);
    return;
  }
  if (p.pending) wait();
  p.sx.clear();
  submit_impl(layer, x, T, tok, slot, wt, n, kWhole);
}

void GpuMoe::submit_impl(int layer, const float* x, int T, const int32_t* tok, const int32_t* slot, const float* wt,
                         int n, int kind) {
  Impl& p = *p_;
  XENO_CHECK(T <= p.c.max_tokens, "GpuMoe::submit: {} rows > max_tokens {}", T, p.c.max_tokens);
  const unsigned seq = ++p.seq;
  p.pending = true;
  if (p.drv.joinable() && (T > kMaxTok || p.drv_spin)) {  // the driver thread builds and enqueues the job
    p.jkind = kind;
    p.jl = layer;
    p.jx = x;
    p.jT = T;
    const int b = p.job_list(seq, n);
    if (tok != p.jtok[b].data()) {  // (submit_pre and a second part fill the job's set themselves)
      std::copy(tok, tok + n, p.jtok[b].begin());
      std::copy(slot, slot + n, p.jslot[b].begin());
      std::copy(wt, wt + n, p.jwt[b].begin());
    }
    p.jn[b] = n;
    p.jseq.store(seq, std::memory_order_seq_cst);
    if (p.drv_asleep.load(std::memory_order_seq_cst)) {
      std::lock_guard<std::mutex> lk(p.mu);
      p.cv.notify_one();
    }
    return;
  }
  run_job(p, kind, layer, x, T, tok, slot, wt, n, seq);
  p.enq_done.store(seq, std::memory_order_release);
}

void GpuMoe::submit(int layer, const float* x, int T, const int32_t* tok, const int32_t* slot, const float* wt, int n,
                    const StreamExpert* sx, int nsx) {
  Impl& p = *p_;
  if (nsx <= 0 && p.pre_layer >= 0) return submit(layer, x, T, tok, slot, wt, n);
  if (p.pending) wait();  // (after it the driver thread does not read p.sx)
  bool ok = p.big_ok && T > kMaxExactTok;
  for (int i = 0; i < nsx; ++i) ok &= sx[i].fmt[0] >= 0 && sx[i].fmt[0] != kF4I ? p.panel_ok : p.ceepuq_ok;
  XENO_CHECK(
      ok,
      "GpuMoe: streamed experts without set_ceepuq / set_panel_stream / the tensor-core path, or in a step of {} rows",
      T);
  p.sx.assign(sx, sx + std::max(0, nsx));
  submit_impl(layer, x, T, tok, slot, wt, n, kWhole);
}

void GpuMoe::Impl::driver_main() {
  if (c.driver_init) c.driver_init();
  trace::name_thread("gpu moe driver");
  cudaSetDevice(dev);
  unsigned done = 0;
  for (;;) {
    unsigned s;
    // spin (decode handoffs) for a while, then sleep until notified; drv_asleep is set before the predicate check so a
    // producer that publishes afterwards sees it and notifies
    for (int spins = 0; (s = jseq.load(std::memory_order_acquire)) == done;) {
      if (stop.load(std::memory_order_relaxed)) return;
      if (const unsigned r = tail_req.load(std::memory_order_acquire); r != tail_seen) {
        tail_seen = r;
        c.tail(stream);
      }
      if (drv_spin && ++spins < (1 << 16)) {
        cpu_pause();
        continue;
      }
      std::unique_lock<std::mutex> lk(mu);
      drv_asleep.store(1, std::memory_order_seq_cst);
      cv.wait(lk, [&] { return stop.load() || jseq.load(std::memory_order_seq_cst) != done; });
      drv_asleep.store(0, std::memory_order_relaxed);
      spins = 0;
    }
    run_job(*this, jkind, jl, jx, jT, jtok[s & 1].data(), jslot[s & 1].data(), jwt[s & 1].data(), jn[s & 1], s);
    done = s;
    enq_done.store(s, std::memory_order_release);
  }
}

bool GpuMoe::ready() const {
  return !p_->pending || (*p_->h_flag == p_->seq && p_->enq_done.load(std::memory_order_acquire) == p_->seq);
}
const float* GpuMoe::result() const { return p_->h_y; }
std::vector<GpuMoe::ReuseStats> GpuMoe::reuse_stats() const { return p_->rstats; }
void GpuMoe::reuse_stats_clear() {
  for (ReuseStats& r : p_->rstats) r = ReuseStats{};
}
const float* GpuMoe::result_mirror() const { return p_->mirrored ? p_->h_y2 : nullptr; }

const float* GpuMoe::wait() {
  Impl& p = *p_;
  if (p.pending) {
    ZoneScopedN("wait: gpu moe");
    for (uint64_t spins = 1; *p.h_flag != p.seq || p.enq_done.load(std::memory_order_acquire) != p.seq; ++spins) {
      cpu_pause();
      // ~every few ms (once the job is fully enqueued): surface asynchronous kernel faults instead of spinning forever
      if ((spins & 0xfffff) == 0 && p.enq_done.load(std::memory_order_acquire) == p.seq) {
        cudaError_t e = cudaStreamQuery(p.stream);
        if (e == cudaSuccess) e = cudaStreamQuery(p.stream2);
        if (e != cudaSuccess && e != cudaErrorNotReady) fatal("GpuMoe: kernel failure: {}", cudaGetErrorString(e));
        XENO_CHECK(e != cudaSuccess || *p.h_flag == p.seq,
                   "GpuMoe: stream idle but completion flag not set (seq {}, flag {})", p.seq, (unsigned)*p.h_flag);
      }
    }
    p.pending = false;
  }
  return p.h_y;
}

}  // namespace xeno
