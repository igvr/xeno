// Inline helpers of Dsv4Model::Impl for a layer's sub-layers: compressed-KV entries, the CPU attention's entry lists,
// GPU attention calls and the o share, the Engram gate, and the GPU experts streamed in prefill. Included by
// dsv4_impl.h.
#pragma once

namespace xeno {

// ---- compressed positions (dsv4_kv.h)
// positions B0 .. B0 + n − 1 (n <= kComp41Batch) from their pooled latents lat[n][D] (normalised and quantised in
// place). Work per position: the wk matvec 128 × 512 over 128 KB of bf16 weights, read once per batch
// (matvec_bf16_rows: each key's dot product as one dot_f32 per row and position).
inline void Dsv4Model::Impl::comp41_entries(const LayerW& lw, LayerState& st, int node, int64_t B0, int n, float* lat) {
  const int D = c.head_dim, ID = c.index_dim;
  alignas(64) float k[kComp41Batch * 128];
  for (int t = 0; t < n; ++t) rmsnorm(lat + (size_t)t * D, lw.c_norm[node], lat + (size_t)t * D, D, c.norm_eps);
  matvec_bf16_rows(lw.i_wk16[node], ID, D, lat, D, n, k, ID);  // [ID][D] bf16, node replica
  comp41_finish(lw, st, node, B0, n, lat, k);
}

// the rest of an entry from its normalised latent and raw index key k = wk · latent
inline void Dsv4Model::Impl::comp41_finish(const LayerW& lw, LayerState& st, int node, int64_t B0, int n, float* lat,
                                           float* k) {
  const int D = c.head_dim, R = c.rope_dim, ID = c.index_dim;
  for (int t = 0; t < n; ++t) {
    const int64_t B = B0 + t;
    float* kt = k + (size_t)t * ID;
    float* lt = lat + (size_t)t * D;
    const float* cs = rope_at(lw, B * lw.ratio);
    rmsnorm(kt, lw.i_k_norm[node], kt, ID, c.norm_eps);
    rope_interleaved(kt + ID - R, cs, R, false);
    idx_store_grouped(kt, ID, st.icomp.data() + (size_t)(B / kIdxGroup) * kIdxGroupBytes, (int)(B % kIdxGroup));
    rope_interleaved(lt + D - R, cs, R, false);
    kv41c_pack(lt, D, st.comp.data() + (size_t)B * kKv41CompBytes);
  }
}

// a participant's key rows (index `part` of `parts` on the state node): waits for the published latents
inline void Dsv4Model::Impl::comp41_coop_rows(int l, int part, int parts) {
  const int D = c.head_dim, ID = c.index_dim;
  wait_until(c41co.ready, [&] { return c41co.ready.load(std::memory_order_acquire) != 0; });
  int b, e;
  WorkerCtx::split_range(ID, part, parts, b, e);
  if (e > b)
    matvec_bf16_rows(L[l].i_wk16[st_node] + (size_t)b * D, e - b, D, c41co.lat, D, c41co.n, c41co.slot(part, parts, ID),
                     e - b);
  c41co.done.fetch_add(1, std::memory_order_release);
}

// ---- CPU attention
// Blocks [0, nblk) of a striped cache (stripes of `stripe` bytes, blocks of `unit` bytes) that this thread works on:
// the blocks its node holds, split over the node's threads (reads stay node-local); a plain split over all threads
// while the used part is small
inline void Dsv4Model::Impl::owned_blocks(WorkerCtx& w, int nblk, size_t stripe, size_t unit, std::vector<int>& out) {
  out.clear();
  if ((size_t)nblk < 2 * (size_t)nn * std::max<size_t>(1, stripe / unit)) {
    int b, e;
    w.split(nblk, b, e);
    for (int i = b; i < e; ++i) out.push_back(i);
    return;
  }
  striped_thread_blocks(nblk, stripe, unit, nn, w.node, w.ltid, w.lthreads, out);
}

// The KV entries visible to token t (window ring / current chunk / compressed / DSpark draft block): entries [b, e) of
// the list, where range(n, b, e) picks them from its length n (a thread's share of a split row)
template <class Range>
inline void Dsv4Model::Impl::attention_entries(int l, int pos, int T, int t, int node,
                                               std::vector<const uint8_t*>& ents, Range&& range) {
  LayerW& lw = L[l];
  LayerState& st = S[l];
  const uint8_t* win = st.win[node];
  const int W = c.window;
  const int max_sel = c.window + std::max<int>(c.index_topk, (int)(max_seq / 128) + 2);
  const int64_t q = pos + t;
  ents.clear();
  int b, e;
  if (lw.dspark) {
    const int nwin = (int)std::min<int64_t>(W, (int64_t)drafter.pos + 1);
    range(nwin + T, b, e);
    for (int j = b; j < std::min(e, nwin); ++j) ents.push_back(win + (size_t)j * kKvEntryBytes);
    for (int j = std::max(b, nwin); j < e; ++j) ents.push_back(bufs.kve + (size_t)(j - nwin) * kKvEntryBytes);
    return;
  }
  int64_t p0 = std::max<int64_t>(0, q - W + 1);
  // prefill_keep (approximate): the rows before the cut left no entry in the layers after dec0
  if (rowwin.win_lo > p0 && q >= rowwin.win_lo && l > rowwin.dec0) p0 = rowwin.win_lo;
  const int nw = (int)(q - p0 + 1), nsel = lw.ratio ? bufs.nsel[t] : 0;
  range(nw + nsel, b, e);
  for (int64_t p = p0 + b, pe = p0 + std::min(e, nw); p < pe; ++p) {
    if (p >= pos)
      ents.push_back(bufs.kve + (size_t)(p - pos) * kKvEntryBytes);
    else
      ents.push_back(win + (size_t)(p % W) * kKvEntryBytes);
  }
  if (nsel) {  // the top-k of the layer's index source, in the cache of its kv source (tagged kv41c)
    const uint8_t* comp = S[lw.kv_src].comp.data();
    const int32_t* sel = bufs.sel + (size_t)t * max_sel;
    for (int j = std::max(b, nw) - nw; j < e - nw; ++j)
      ents.push_back(kv41_comp_tag(comp + (size_t)sel[j] * kKv41CompBytes));
  }
}

// this node's heads for tokens [b, e)
inline void Dsv4Model::Impl::attention_rows(WorkerCtx& w, int l, int pos, int T, int b, int e) {
  LayerW& lw = L[l];
  NodeScratch& s = ns[w.node];
  const int D = c.head_dim, R = c.rope_dim;
  thread_local std::vector<const uint8_t*> ents;
  thread_local AttnScratch scr;
  for (int t = b; t < e; ++t) {
    attention_entries(l, pos, T, t, w.node, ents);
    float* o = s.o_grp + (size_t)t * hpn * D;
    mqa_attend(bufs.q + ((size_t)t * c.n_heads + (size_t)w.node * hpn) * D, hpn, ents.data(), (int)ents.size(), D,
               lw.attn_sink[w.node] + w.node * hpn, 1.f / std::sqrt((float)D), o, scr, lw.dspark);
    for (int hl = 0; hl < hpn; ++hl) rope_interleaved(o + (size_t)hl * D + D - R, rope_at(lw, pos + t), R, true);
  }
}

// a prefill chunk's attention output path runs as a dataflow (dsv4_oflow.h); the same answer on every worker. Fewer
// than four row blocks leave nothing for a later stage to start on before the stage before it has ended.
inline bool Dsv4Model::Impl::oflow_on(const LayerW& lw, int T) const {
  if (!hc.own || T < 4 * OFlow::kRows || !act_large_m(T) || (int)of.node.size() != nn) return false;
  if (!lw.wo_a.present || !lw.wo_b.present) return false;
  for (int n = 0; n < nn; ++n)
    if (!lw.wo_a.part[n].data || lw.wo_a.part[n].N == 0 || !lw.wo_b.part[n].data || lw.wo_b.part[n].N == 0)
      return false;
  return true;
}

// ---- GPU attention calls
inline void Dsv4Model::Impl::gattn_ahead(int l, int pos, int T, bool other) {
  if (hc.own || !gattn_on(l)) return;
  const NodeScratch& s = ns[0];
  const Act& a = other ? s.act_x2 : s.act_x;
  float* outs[1] = {dec_out(0, other)};
  const bool bf = a.h && (L[l].f_attn.kinds() & (1u << (int)ActKind::BF16));
  const void* x = bf ? (const void*)a.h : (const void*)(other ? s.xn2 : s.xn);
  gattn.dev->prelaunch(l, pos, T, x, bf ? a.Kp : c.dim, bf, outs, 1, c.dim);
}

inline void Dsv4Model::Impl::gattn_ahead_multi(int l, const GpuAttn::Call* cs, int n, bool other) {
  if (hc.own || !gattn_on(l)) return;
  const NodeScratch& s = ns[0];
  const Act& a = other ? s.act_x2 : s.act_x;
  float* outs[1] = {dec_out(0, other)};
  const bool bf = a.h && (L[l].f_attn.kinds() & (1u << (int)ActKind::BF16));
  const void* x = bf ? (const void*)a.h : (const void*)(other ? s.xn2 : s.xn);
  gattn.dev->prelaunch_multi(l, cs, n, x, bf ? a.Kp : c.dim, bf, outs, 1, c.dim);
}

// one call for the step rows of several conversations (forward_multi's row batch: cs[i]'s rows follow cs[i - 1]'s)
inline uint64_t Dsv4Model::Impl::gattn_submit_multi(WorkerCtx& w, int l, const GpuAttn::Call* cs, int n) {
  if (w.tid == 0) {
    const Act& a = ax(w);
    float* outs[1] = {dec_out(w.node)};
    const bool bf = a.h && (a.kinds & (1u << (int)ActKind::BF16));
    gattn.dev->run_multi(l, cs, n, bf ? (const void*)a.h : (const void*)xnp(w), bf ? a.Kp : c.dim, bf, outs, 1, c.dim);
  }
  return ++gattn.cnt[w.tid];
}

// ---- the o share
// this thread's static share of the node's panels (each matrix's panels over all the node's threads: its phase ends
// with the slowest thread of the phase)
inline OShareSplit Dsv4Model::Impl::o_share(const WorkerCtx& w, const LayerW& lw) const {
  OShareSplit o;
  int na = 0;
  for (int g = c.o_groups - oshare.cpu; g < c.o_groups; ++g) na += lw.wo_a_g[g].part[w.node].npanels();
  const PackedMat& pb = o_wo_b(lw).part[w.node];
  WorkerCtx::split_range(na, w.ltid, w.lthreads, o.a0, o.a1);
  WorkerCtx::split_range(pb.N ? pb.npanels() : 0, w.ltid, w.lthreads, o.b0, o.b1);
  return o;
}

// the call's partial output rows (the GPU's groups) + the CPUs' (cpart): the rows of this thread's wo_b panels.
// o_dev: the CPUs' splits one after the other, as the device's reduce adds them behind its own.
inline void Dsv4Model::Impl::o_add(WorkerCtx& w, int l, int T, const OShareSplit& os) {
  const LayerW& lw = L[l];
  XENO_CHECK(!out_split(), "o path: decode rows in per-socket copies");
  const int b0 = os.b0, b1 = os.b1;
  const int64_t r0 = o_wo_b(lw).row0[w.node], n = o_wo_b(lw).part[w.node].N;
  float* out = out_buf(w);
  for (int t = 0; t < T; ++t)
    for (int p = b0; p < b1; ++p) {
      const int64_t k = r0 + (int64_t)p * 16, m = std::min<int64_t>(16, r0 + n - k);
      const __mmask16 mk = m >= 16 ? 0xffff : (__mmask16)((1u << m) - 1);
      float* y = out + (size_t)t * c.dim + k;
      __m512 v = _mm512_maskz_loadu_ps(mk, y);
      for (int i = 0, ni = oshare.dev ? oshare.dev_splits : 1; i < ni; ++i)
        v = _mm512_add_ps(v, _mm512_maskz_loadu_ps(mk, oshare.cpart + (size_t)(oshare.dev ? i : t) * c.dim + k));
      _mm512_mask_storeu_ps(y, mk, v);
    }
}

// ---- Engram
// model.py Engram.forward's gate of one (token, hc copy): rstd per copy over dim from h and from the key (not jointly
// over the copies), dot = Σ h · (q_weight · k_weight) · key · rstd · dim^-½, gate = sigmoid(signed sqrt(max(|dot|,
// 1e-6))). One pass, three 16-lane accumulators, fp32. qk: LayerW::e_qk.
inline float Dsv4Model::Impl::engram_gate(const float* h, const float* key, const float* qk, int D) const {
  __m512 sh = _mm512_setzero_ps(), sk = _mm512_setzero_ps(), sd = _mm512_setzero_ps();
  for (int d = 0; d < D; d += 16) {
    const __m512 hv = _mm512_loadu_ps(h + d), kv = _mm512_loadu_ps(key + d);
    const __m512 wv = _mm512_loadu_ps(qk + d);
    sh = _mm512_fmadd_ps(hv, hv, sh);
    sk = _mm512_fmadd_ps(kv, kv, sk);
    sd = _mm512_fmadd_ps(_mm512_mul_ps(hv, wv), kv, sd);
  }
  const float ms_h = _mm512_reduce_add_ps(sh) / D, ms_k = _mm512_reduce_add_ps(sk) / D;
  const float rstd = (1.f / std::sqrt(ms_h + c.norm_eps)) * (1.f / std::sqrt(ms_k + c.norm_eps));
  const float dot = _mm512_reduce_add_ps(sd) * rstd * (1.f / std::sqrt((float)D));
  return sigmoidf(std::copysign(std::sqrt(std::max(std::fabs(dot), 1e-6f)), dot));
}

// ---- experts streamed to the GPU in prefill (dsv4_gpu_experts.h)
// an F4I expert the GPU can compute from its node slices: every slice F4I, its panels and metadata in one piece
inline bool Dsv4Model::Impl::f4i_streamable(const LayerW& lw, int e) const {
  if (!lw.w1[e].present) return false;
  for (const ColLinear* cl : {&lw.w1[e], &lw.w3[e], &lw.w2[e]})
    for (int n = 0; n < nn; ++n) {
      const PackedMat& pm = cl->part[n];
      if (!pm.data || !pm.N) continue;
      if (pm.fmt != WFmt::F4I || pm.aux_data() != pm.data + pm.panel_bytes() * (size_t)pm.npanels() || pm.N % 16)
        return false;
    }
  return true;
}

// f(data, bytes) for the expert's slices in order, until it returns false
template <class F>
inline bool Dsv4Model::Impl::each_slice(int l, int e, F&& f) const {
  const LayerW& lw = L[l];
  for (const ColLinear* cl : {&lw.w1[e], &lw.w3[e], &lw.w2[e]})
    for (int n = 0; n < nn; ++n)
      if (cl->part[n].data && cl->part[n].N && !f(cl->part[n].data, cl->part[n].bytes)) return false;
  return true;
}

inline HostSlices Dsv4Model::Impl::stream_slices(int l, int e) const {
  HostSlices v;
  each_slice(l, e, [&](const uint8_t* q, size_t b) { return v.push_back({q, b}), true; });
  return v;
}

// the expert's slices are the ones pinned (a tier move gives it others)
inline bool Dsv4Model::Impl::xpinned(int l, int e) const {
  if (!gpu.pin[l][e]) return false;
  const HostSlices& s = gpu.pin_s[l][e];
  size_t k = 0;
  const bool same = each_slice(l, e, [&](const uint8_t* q, size_t b) {
    if (k == s.size() || s[k].first != q || s[k].second != b) return false;
    ++k;
    return true;
  });
  return same && k == s.size();
}

}  // namespace xeno
