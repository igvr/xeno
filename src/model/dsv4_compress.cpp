// DSV4: compressors and the layer state update (dsv4_kv.h): window entries, compressed positions, index keys.
#include "model/dsv4_impl.h"

namespace xeno {

// fp32 with the vector exp (the pooled entry is quantised afterwards). Row-major passes (max, then exp-sums) stream
// each row once; per lane the operations and their order are those of a column-major loop.
void softmax_pool(const float* const* kvp, const float* const* scp, int n, int d, float* out) {
  alignas(64) float mb[512], db[512], nb[512];
  const __m512 ninf = _mm512_set1_ps(-INFINITY), zero = _mm512_setzero_ps();
  for (int i = 0; i < d; i += 16) {
    _mm512_store_ps(mb + i, ninf);
    _mm512_store_ps(db + i, zero);
    _mm512_store_ps(nb + i, zero);
  }
  auto sc = [&](int j, int i) { return _mm512_loadu_ps(scp[j] + i); };
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < d; i += 16) _mm512_store_ps(mb + i, _mm512_max_ps(_mm512_load_ps(mb + i), sc(j, i)));
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < d; i += 16) {
      const __m512 e = exp512(_mm512_sub_ps(sc(j, i), _mm512_load_ps(mb + i)));
      _mm512_store_ps(db + i, _mm512_add_ps(_mm512_load_ps(db + i), e));
      _mm512_store_ps(nb + i, _mm512_fmadd_ps(e, _mm512_loadu_ps(kvp[j] + i), _mm512_load_ps(nb + i)));
    }
  for (int i = 0; i < d; i += 16)
    _mm512_storeu_ps(out + i, _mm512_div_ps(_mm512_load_ps(nb + i), _mm512_load_ps(db + i)));
}

// One token of a compressor (sequential): its projections kv / score [d] into the state; true and `out` [d] filled
// when its block completes.
bool Dsv4Model::Impl::comp_step(CompState& st, const float* kv, const float* score, int pos, float* out) {
  const int r = st.ratio, d = st.d;
  const float* kvp[256];
  const float* scp[256];
  XENO_CHECK(r <= 128 && d % 16 == 0, "compressor ratio {} / dim {}", r, d);
  const int slot = pos % r;
  memcpy(st.kv + (size_t)slot * d, kv, (size_t)d * 4);
  memcpy(st.score + (size_t)slot * d, score, (size_t)d * 4);
  if ((pos + 1) % r) return false;
  for (int j = 0; j < r; ++j) {
    kvp[j] = st.kv + (size_t)j * d;
    scp[j] = st.score + (size_t)j * d;
  }
  softmax_pool(kvp, scp, r, d, out);
  return true;
}

// the batch's entries: with the state node's workers projecting the key rows (Comp41Coop), or alone
void Dsv4Model::Impl::comp41_flush(int l, Comp41Pending& pend) {
  if (!pend.n) return;
  ZoneScopedN("compressed entries");
  LayerState& st = S[l];
  const LayerW& lw = L[l];
  if (c41co.parts > 0) {
    const int D = c.head_dim, ID = c.index_dim, parts = c41co.parts;
    for (int t = 0; t < pend.n; ++t)
      rmsnorm(pend.lat + (size_t)t * D, lw.c_norm[st_node], pend.lat + (size_t)t * D, D, c.norm_eps);
    c41co.lat = pend.lat;
    c41co.n = pend.n;
    c41co.ready.store(1, std::memory_order_release);
    {
      ZoneScopedN("wait: key rows");
      wait_until(c41co.done, [&] { return c41co.done.load(std::memory_order_acquire) >= parts; });
    }
    for (int p = 0; p < parts; ++p) {  // gather the slots: k[t][b + i] = slot[t][i]
      int b, e;
      WorkerCtx::split_range(ID, p, parts, b, e);
      const float* sl = c41co.slot(p, parts, ID);
      for (int t = 0; t < pend.n && e > b; ++t)
        memcpy(c41co.k + (size_t)t * ID + b, sl + (size_t)t * (e - b), (size_t)(e - b) * 4);
    }
    comp41_finish(lw, st, st_node, pend.B0, pend.n, pend.lat, c41co.k);
    c41co.done.store(0, std::memory_order_relaxed);  // read again only after the step's "q ready" barrier
    c41co.ready.store(0, std::memory_order_relaxed);
    c41co.parts = 0;  // one batch per step (kDecodeMaxT ≤ kComp41Batch)
  } else {
    comp41_entries(lw, st, st_node, pend.B0, pend.n, pend.lat);
  }
  st.n_comp = st.n_icomp = (int)(pend.B0 + pend.n);
  pend.n = 0;
}

// Serial path (the state thread, rollback's replay): the token at absolute position p. A completed position's pooled
// latent goes to `pend` (flushed by comp41_flush); pend == nullptr (the replay of kept tokens, whose positions are in
// the cache already) only advances the state.
void Dsv4Model::Impl::compress_token41(int l, int64_t p, const float* ckv, const float* csc, Comp41Pending* pend) {
  LayerW& w = L[l];
  LayerState& st = S[l];
  const int D = c.head_dim;
  alignas(64) float tmp[512];
  float* lat = pend ? pend->lat + (size_t)pend->n * D : tmp;
  if (w.ratio == 1) {
    if (pend) memcpy(lat, ckv, (size_t)D * 4);
  } else if (!comp_step(st.cstate, ckv, csc, (int)p, lat)) {
    return;
  }
  const int64_t B = p / w.ratio;
  if (!pend) {  // replay: the position is in the cache already
    st.n_comp = st.n_icomp = (int)B + 1;
    return;
  }
  XENO_CHECK(B == st.n_comp + pend->n, "DSV4.1 layer {}: compressed position {}, cache holds {} (+{} pending)", l,
             (long long)B, st.n_comp, pend->n);
  if (!pend->n) pend->B0 = B;
  if (++pend->n == kComp41Batch) comp41_flush(l, *pend);
}

// The serial state work of one layer-step (one thread): records for rollback, the window entries of positions
// pos .. pos + T − 1 into bufs.kve (window_commit puts them in the ring), the compressors and the index keys.
void Dsv4Model::Impl::layer_state_update(int l, int pos, int T) {
  ZoneScopedN("state update");
  LayerW& w = L[l];
  LayerState& st = S[l];
  const int D = c.head_dim, R = c.rope_dim;
  LayerRecord* rc = (recording && !w.dspark) ? &rec[l] : nullptr;
  const float* const ckv = ckv_rows(l, T);
  const float* const csc = csc_rows(l, T);
  if (rc) {
    rc->valid = true;
    rc->pos = pos;
    rc->T = T;
    rc->cstate0.save(st.cstate, pos, T);
    rc->n_comp0 = st.n_comp;
    rc->n_icomp0 = st.n_icomp;
    if (owns_comp(l) && ckv == bufs.ckv) {  // cache readers have no compressor (their source records it)
      if (rc->ckv.size() < (size_t)T * D) rc->ckv.resize((size_t)T * D), rc->csc.resize((size_t)T * D);
      memcpy(rc->ckv.data(), bufs.ckv, (size_t)T * D * 4);
      memcpy(rc->csc.data(), bufs.csc, (size_t)T * D * 4);
    }
  }
  const bool v41c = owns_comp(l);  // kv source: positions batched (comp41_entries)
  Comp41Pending* pend = v41c ? &comp41_pend : nullptr;
  for (int t = 0; t < T; ++t) {
    int64_t p = pos + t;
    float* kv = bufs.kv + (size_t)t * D;
    rmsnorm(kv, w.kv_norm[st_node], kv, D, c.norm_eps);
    rope_interleaved(kv + D - R, rope_at(w, p), R, false);
    kv_finish(kv, bufs.kve + (size_t)t * kKvEntryBytes);
    if (v41c) compress_token41(l, p, ckv + (size_t)t * D, csc + (size_t)t * D, pend);
  }
  if (v41c) {
    comp41_flush(l, *pend);
    XENO_CHECK(!c41co.parts, "DSV4.1 layer {}: no compressed position at {} + {} for the state node's key rows", l, pos,
               T);
  }
  (void)st;
}

// Prefill chunks (not recording): the state update over all workers. Window entries are per token; a compressor
// block's entry depends only on its rows, so the blocks completed in the chunk are pooled in parallel, and the last
// worker pools the blocks that read carried rows, then stores the rows the next chunk needs (as the serial path leaves
// them). Block B's entry index is B (n_comp == pos / ratio before the chunk). The same arithmetic as the serial path.
void Dsv4Model::Impl::state_update_par(WorkerCtx& w, int l, int pos, int T) {
  ZoneScopedN("state update (parallel)");
  LayerW& lw = L[l];
  LayerState& st = S[l];
  const int D = c.head_dim, R = c.rope_dim;
  const bool last = w.tid == w.nthreads - 1;
  {  // kv finalisation, tokens split over all workers
    int b, e;
    w.split(T, b, e);
    for (int t = b; t < e; ++t) {
      float* kv = bufs.kv + (size_t)t * D;
      rmsnorm(kv, lw.kv_norm[w.node], kv, D, c.norm_eps);
      rope_interleaved(kv + D - R, rope_at(lw, pos + t), R, false);
      kv_finish(kv, bufs.kve + (size_t)t * kKvEntryBytes);
    }
  }
  if (!owns_comp(l)) return;
  const int r = lw.ratio;
  {  // blocks completed in this chunk by comp41_entries, ratio 1 without a state
    const int64_t b0 = pos / r, b1 = (pos + T) / r;
    const int64_t m0 =
        r == 1 ? b0 : std::min<int64_t>(b1, (pos + r - 1) / r);  // first block with every row in the chunk
    auto entries = [&](int64_t Bb, int64_t Be) {                 // [Bb, Be) in batches of kComp41Batch
      alignas(64) float lat[kComp41Batch * 512];
      for (int64_t B0 = Bb; B0 < Be; B0 += kComp41Batch) {
        const int n = (int)std::min<int64_t>(kComp41Batch, Be - B0);
        for (int i = 0; i < n; ++i) {
          const int64_t B = B0 + i;
          if (r == 1)
            memcpy(lat + (size_t)i * D, bufs.ckv + (size_t)(B - pos) * D, (size_t)D * 4);
          else
            comp_pool_block(st.cstate, bufs.ckv, bufs.csc, pos, B, lat + (size_t)i * D);
        }
        comp41_entries(lw, st, w.node, B0, n, lat);
      }
    };
    const int nw = std::max(1, w.nthreads - 1), k = last && w.nthreads > 1 ? -1 : w.tid;
    if (k >= 0) {
      int64_t b, e;
      WorkerCtx::split_range<int64_t>(b1 - m0, k, nw, b, e);
      entries(m0 + b, m0 + e);
    }
    if (!last) return;
    XENO_CHECK(st.n_comp == pos / r && st.n_icomp == st.n_comp,
               "DSV4.1 layer {}: compressed counts {} / {} at position {}", l, st.n_comp, st.n_icomp, pos);
    entries(b0, m0);
    if (r > 1) comp_store_tail(st.cstate, bufs.ckv, bufs.csc, pos, T);
    st.n_comp = st.n_icomp = (int)((pos + T) / r);
  }
}

}  // namespace xeno
