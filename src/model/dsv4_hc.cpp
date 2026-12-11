// DSV4: hyper-connections (dsv4_hc.h): the residual stream's mixes, pre-mix, norm and update.
#include "model/dsv4_impl.h"

namespace xeno {

// Every worker's split (HcSplit). The free blocks [fb, fe) make slice chunks + free blocks come out even: thread i's
// blocks end at B (i + 1) / L of the row's B = dim / 64 (an even split of the free blocks alone would put both
// remainders on the node's first threads, which already carry the node's serial items). Assignment only.
void Dsv4Model::Impl::hc_free_init() {
  hc.tab.assign(pool.nthreads(), HcDims{});
  hc.min_node_threads = INT32_MAX;
  for (int n = 0; n < nn; ++n) hc.min_node_threads = std::min(hc.min_node_threads, pool.node_threads(n));
  const int ds = c.hc_mult * c.dim / nn, F = (c.dim - ds) / 64, B = c.dim / 64;
  for (int n = 0, tid = 0; n < pool.nnodes(); ++n) {
    const int L = pool.node_threads(n);
    int prev = 0;
    for (int i = 0; i < L; ++i, ++tid) {
      HcSplit& h = hc.tab[tid].h;
      h.ds = ds;
      h.dlo = (int)((int64_t)n * ds % c.dim);
      WorkerCtx::split_range(ds / 128, i, L, h.qb, h.qe);  // the slice chunks of threads 0 .. i: qe, 2 blocks each
      const int end = i + 1 == L ? F : std::clamp((int)((int64_t)B * (i + 1) / L) - 2 * h.qe, prev, F);
      h.fb = prev;
      h.fe = end;
      prev = end;
      hc.tab[tid].nr = h.runs(hc.tab[tid].r);
    }
  }
}

// hc_pre's partial mixes over this node's K-slice of hc_fn (threads split its 128-dim chunks: HcSplit), and each
// thread's sum of squares over its chunks, into its partial records
void Dsv4Model::Impl::hc_partial(WorkerCtx& w, const std::vector<PackedMat>& fn, int T) {
  ZoneScopedN("hc partial");
  NodeScratch& s = ns[w.node];
  const PackedMat& pm = fn[w.node];
  const HcSplit& h = hc_split(w);
  const int b = h.qb, e = h.qe;
  XENO_CHECK(T <= kDecodeMaxT, "hc_partial: {} rows (a stream of more is owned by token: hc_pre_own)", T);
  float* part = hc_part(w.tid, 0);
  const size_t pt = hc_part_t();
  // fp32 activations: a view of this node's x_hc replica — the packed slice covers columns [col0, col0 + K/nn) and the
  // kernels index rows by a.Kp, so Kp = the full row stride (hc·dim, a multiple of 128; no copy needed)
  int64_t col0 = (int64_t)w.node * (c.hc_mult * c.dim / nn);
  Act v;
  v.M = T;
  v.K = pm.K;
  v.Kp = (int64_t)c.hc_mult * c.dim;
  v.f = s.x_hc + col0;
  // one call for all rows (a row's sums do not depend on the rows beside it: hc_pre_own's call)
  if (e > b) gemv(pm, v, part, (int64_t)pt, 0, pm.npanels(), false, b, e);
  for (int t = 0; t < T; ++t) {
    float* out = part + (size_t)t * pt;
    if (e <= b)
      for (int i = 0; i < hc.mix; ++i) out[i] = 0.f;
    // sum of squares over this thread's chunk range
    float ss = 0;
    if (e > b) {
      const float* xr = s.x_hc + (size_t)t * c.hc_mult * c.dim + col0;
      ss = sum_sq(xr + (int64_t)b * 128, (e - b) * 128);
    }
    out[hc.mix] = ss;
  }
}

// a token's mixes: reduce every worker's partials (worker order), sinkhorn -> pre, post, comb
// p0, pstride: worker k's partials of the token (mix sums + the sum of squares) at p0 + k * pstride
void Dsv4Model::Impl::hc_mix(const float* p0, size_t pstride, const float* base, const float* scale, float* pre,
                             float* post, float* comb) const {
  const int H = c.hc_mult, D = c.dim;
  const int nt = pool.nthreads();
  double acc[64] = {0};
  double ss = 0;
  for (int k = 0; k < nt; ++k) {
    const float* p = p0 + (size_t)k * pstride;
    for (int i = 0; i < hc.mix; ++i) acc[i] += p[i];
    ss += p[hc.mix];
  }
  float rs = 1.f / std::sqrt((float)(ss / (H * D)) + c.norm_eps);
  float mx[64];
  for (int i = 0; i < hc.mix; ++i) mx[i] = (float)acc[i] * rs;
  for (int j = 0; j < H; ++j) pre[j] = sigmoidf(mx[j] * scale[0] + base[j]) + c.hc_eps;
  for (int j = 0; j < H; ++j) post[j] = 2.f * sigmoidf(mx[j + H] * scale[1] + base[j + H]);
  for (int j = 0; j < H; ++j)
    for (int k = 0; k < H; ++k) comb[j * H + k] = mx[2 * H + j * H + k] * scale[2] + base[2 * H + j * H + k];
  // per row j: softmax over k, + eps
  for (int j = 0; j < H; ++j) {
    float m = -INFINITY;
    for (int k = 0; k < H; ++k) m = std::max(m, comb[j * H + k]);
    float sum = 0;
    for (int k = 0; k < H; ++k) {
      comb[j * H + k] = std::exp(comb[j * H + k] - m);
      sum += comb[j * H + k];
    }
    for (int k = 0; k < H; ++k) comb[j * H + k] = comb[j * H + k] / sum + c.hc_eps;
  }
  hc_sinkhorn(comb, H, c.hc_sinkhorn_iters, c.hc_eps);  // column, then (iters - 1) x (row, column) normalisations
}

// Reduce the partials, sinkhorn, pre-mix, rmsnorm(weight) -> s.xn and its activations of `kinds` in s.act_x
// (node-redundant; a node barrier before s.act_x is read). Two splits with identical arithmetic:
//  * tokens (chunks, larger steps): each thread mixes, norms and prepares its own rows, no barrier inside;
//  * dims (hc_rowsplit): every thread pre-mixes the dims it owns (HcSplit: the dims its hc_post wrote, still in its
//    cache) into s.hraw; after the node's norm scales (norm_barrier) it normalises and prepares its dims.
// The input is collapsed with the carried pre-mix (model.py Block.forward) in s.pre (seeded one-hot for layer 0);
// this sub-layer's pre-mix replaces it as the carry and s.pin keeps the one the input was collapsed with. Row split:
// every thread reads the carry before the node barrier, node thread 0 writes the new mixes after it.
// premixed (row split only): s.hraw already holds the pre-mix (made by the hc_post that last updated x_hc, published
// by the global barrier before this call), so no node barrier is needed before the norm.
// mixes = false (row split only): the caller's hc_mixes makes the mixes later, on one thread of the node, before
// anything reads them; the sub-layer's input does not depend on them.
// gpu_in: the input of a GPU attention sub-layer. Its one reader is the call, which takes the rows of worker 0's node
// (gattn_submit): the other nodes make their mixes and nothing else.
void Dsv4Model::Impl::hc_finish(WorkerCtx& w, const float* base, const float* scale, const float* norm_w, int T,
                                const Fmts& fmts, bool premixed, bool mixes, bool gpu_in) {
  ZoneScopedN("hc finish");
  const Fmts kinds = fmts;
  NodeScratch& s = ns[w.node];
  const int H = c.hc_mult, D = c.dim;
  const bool dead = gpu_in && w.node != 0;
  XENO_CHECK(!premixed || hc_rowsplit(w, T), "hc_finish: a pre-mix made ahead needs the row split");
  XENO_CHECK(mixes || hc_rowsplit(w, T), "hc_finish: mixes made apart need the row split");
  if (!hc_rowsplit(w, T)) {
    int b, e;
    node_split(w, T, b, e);
    for (int t = b; t < e; ++t) {
      float* pre = s.pre + t * H;
      memcpy(s.pin + t * H, pre, (size_t)H * 4);  // the carry in, before this sub-layer's mixes replace it
      hc_mix(hc_part(0, t), hc_part_k(), base, scale, pre, s.post + t * H, s.comb + t * H * H);
      if (dead) continue;
      hc_premix_norm(s.x_hc + (size_t)t * H * D, s.pin + t * H, norm_w, s.xn + (size_t)t * D);
    }
    if (!dead) prep_tok(w, s.act_x, s.xn, D, T, kinds);
    return;
  }
  if (dead) {  // (no thread of the node reads the carry here: its mixes need no barrier before them)
    if (mixes && w.ltid == 0) hc_mixes(w, base, scale, T);
    return;
  }
  const HcDims& hd = hc_dims(w);
  const int nr = hd.nr;
  const auto& r = hd.r;
  if (!premixed) {
    for (int t = 0; t < T; ++t) {
      const float* P = s.pre + t * H;  // the carried pre-mix: nobody writes s.pre before the barrier below
      for (int i = 0; i < nr; ++i) hc_premix(s.x_hc + (size_t)t * H * D, P, s.hraw + (size_t)t * D, r[i][0], r[i][1]);
    }
    norm_barrier(w, T, false);
  }
  if (mixes && w.ltid == 0)
    hc_mixes(w, base, scale, T);  // every thread has read the carry: the new mixes, the carry out
  for (int t = 0; t < T; ++t) {
    const float* x = s.hraw + (size_t)t * D;
    const float rs = s.hrs[t];
    for (int i = 0; i < nr; ++i) {
      rms_apply(x, norm_w, s.xn + (size_t)t * D, rs, r[i][0], r[i][1]);
      act_prepare_cols(s.act_x, s.xn, D, kinds.begin(), kinds.n, t, t + 1, r[i][0], r[i][1], T);
    }
  }
  prep_done(w, s.act_x, s.xn, D, T, kinds, nr > 0);
}

// ---- the residual owned by token (HcSock): the sockets' streams of a forward of T rows
void Dsv4Model::Impl::hc_own_init(int T) {
  hc.sock.clear();
  hc.of_node.assign(nn, -1);
  hc.node_bytes.assign(nn, 0);
  hc.own_last.reset(new PadU64[pool.nthreads()]);
  hc.tk.resize(pool.nthreads());
  const int ds = c.hc_mult * c.dim / nn;
  for (int n = 0, tid = 0; n < nn; ++n)
    for (int i = 0, Ln = pool.node_threads(n); i < Ln; ++i, ++tid) {
      int qb, qe;
      WorkerCtx::split_range(ds / 128, i, Ln, qb, qe);  // hc_split's node_split
      hc.tk[tid] = {n, qb, qe};
    }
  if (T <= kDecodeMaxT) return;  // every forward fits the replicas
  const Topology& t = topology();
  for (int n = 0; n < nn; ++n) {  // one stream per run of consecutive nodes of a socket
    const int sk = n < (int)t.nodes.size() ? t.nodes[n].socket : 0;
    if (hc.sock.empty() || hc.sock.back().socket != sk) {
      hc.sock.emplace_back();
      hc.sock.back().socket = sk;
      hc.sock.back().w0 = pool.node_first_tid(n);
    }
    hc.sock.back().nodes.push_back(n);
    hc.sock.back().nw += pool.node_threads(n);
    hc.of_node[n] = (int)hc.sock.size() - 1;
  }
  const size_t H = c.hc_mult;
  for (HcSock& h : hc.sock) {
    XENO_CHECK(h.nw > 0, "the residual stream of socket {}: no workers on its nodes", h.socket);
    // 2 MiB stripes over the socket's nodes in turn: a layer of a row window runs a suffix of the chunk's rows, and
    // rows in one run per node would put every worker of the socket on the last node's memory there
    std::vector<size_t> nb(h.nodes.size());
    h.x_hc = (float*)nodes_striped_alloc((size_t)T * H * c.dim * 4, h.nodes.data(), (int)h.nodes.size(), &h.map_bytes,
                                         nb.data(), "prefill residual stream");
    for (size_t i = 0; i < h.nodes.size(); ++i) hc.node_bytes[h.nodes[i]] = nb[i];
    if (nn > (int)h.nodes.size()) {  // more than one socket: its own copy of the output rows (out_buf)
      std::vector<size_t> ob(h.nodes.size());
      h.out = (float*)nodes_striped_alloc((size_t)T * c.dim * 4, h.nodes.data(), (int)h.nodes.size(), &h.out_map,
                                          ob.data(), "prefill output rows");
      for (size_t i = 0; i < h.nodes.size(); ++i) hc.node_bytes[h.nodes[i]] += ob[i];
    }
    {  // the sub-layer input rows and their activations, once per socket (hc_pre_own writes them)
      std::vector<size_t> xb(h.nodes.size()), ab(h.nodes.size());
      h.xn = (float*)nodes_striped_alloc((size_t)T * c.dim * 4, h.nodes.data(), (int)h.nodes.size(), &h.xn_map,
                                         xb.data(), "prefill sub-layer input");
      h.act_mem = nodes_striped_alloc(act_scratch_bytes(T, c.dim, hc.x_kinds, 0), h.nodes.data(), (int)h.nodes.size(),
                                      &h.act_map, ab.data(), "prefill sub-layer activations");
      act_bind(h.act_x, h.act_mem, T, c.dim, hc.x_kinds, 0);
      if (hc.x_alias) h.act_x.f = h.xn;
      for (size_t i = 0; i < h.nodes.size(); ++i) hc.node_bytes[h.nodes[i]] += xb[i] + ab[i];
    }
    NodeArena& ar = ns[h.nodes[0]].arena;  // the mixes (a few floats per row), on the socket
    h.pre = (float*)ar.alloc((size_t)T * H * 4, 64);
    h.pin = (float*)ar.alloc((size_t)T * H * 4, 64);
    h.post = (float*)ar.alloc((size_t)T * H * 4, 64);
    h.comb = (float*)ar.alloc((size_t)T * H * H * 4, 64);
  }
  spdlog::info(
      "prefill residual owned by token: {} streams (one per socket) of {:.1f} MiB for forwards of more than {} rows",
      hc.sock.size(), (double)T * H * c.dim * 4 / 1048576.0, kDecodeMaxT);
}

// where a stream of `rows` rows lives (before the pool job): the sockets' streams, or the nodes' replicas for the
// rows of a decode / verify step
void Dsv4Model::Impl::hc_stream_mode(int rows) {
  const bool own = rows > kDecodeMaxT;
  XENO_CHECK(!own || !hc.sock.empty(), "a stream of {} rows: the model was loaded for chunks of {}", rows, T_max);
  XENO_CHECK(rowwin.row_base == 0, "hc_stream_mode: the stream is rebased (row {})", rowwin.row_base);
  hc.own = own;
  for (int n = 0; n < nn; ++n) {
    NodeScratch& s = ns[n];
    const HcSock* h = own ? &hc.sock[hc.of_node[n]] : nullptr;
    float* x = h ? h->x_hc : s.x_hc_rep;
    if (s.x_hc == x) continue;
    s.x_hc = x;
    s.pre = h ? h->pre : s.pre_rep;
    s.pin = h ? h->pin : s.pin_rep;
    s.post = h ? h->post : s.post_rep;
    s.comb = h ? h->comb : s.comb_rep;
  }
}

// rows [b, e) of columns [c0, c0 + cols) of this socket's output rows into the other sockets' copies (streaming
// stores when whole lines)
void Dsv4Model::Impl::out_mirror_rows(WorkerCtx& w, int b, int e, int64_t c0, int64_t cols) {
  if (!out_split() || cols <= 0) return;
  ZoneScopedN("out mirror");
  const int me = hc.of_node[w.node];
  const float* src = hc.sock[me].out;
  const bool nt = (((size_t)c0 | (size_t)cols) & 15) == 0;  // whole cache lines
  for (size_t k = 0; k < hc.sock.size(); ++k) {
    if ((int)k == me) continue;
    float* dst = hc.sock[k].out;
    for (int t = b; t < e; ++t) {
      const float* sp = src + (size_t)t * c.dim + c0;
      float* dp = dst + (size_t)t * c.dim + c0;
      if (nt)
        for (int64_t i = 0; i < cols; i += 16) _mm512_stream_ps(dp + i, _mm512_loadu_ps(sp + i));
      else
        memcpy(dp, sp, (size_t)cols * 4);
    }
  }
  if (nt) _mm_sfence();
}

// hc_partial + hc_finish for the tokens this worker owns: partial mixes, mixes, pre-mix, norm -> the row of the
// socket's xn and act_x (one copy, read by its nodes through ax / xnp); the caller's next global barrier publishes
// them. The partials are hc_partial's: thread k's chunks [qb, qe) of its node's slice through the same gemv call, its
// sum of squares over the same range, reduced in thread order by hc_mix.
// [rb, re): the tokens to do instead of the worker's own (any worker of the socket may do any of its tokens)
// gpu_in: as hc_finish's — the call reads the rows of worker 0's socket, the other one makes its mixes only
// premixed: the rows' pre-mix is in the socket's xn already (hc_post's premix on the same rows, just before)
void Dsv4Model::Impl::hc_pre_own(WorkerCtx& w, const std::vector<PackedMat>& fn, const float* base, const float* scale,
                                 const float* norm_w, int T, const Fmts& fmts, int rb, int re, bool gpu_in,
                                 bool premixed) {
  ZoneScopedN("hc pre (owned)");
  const Fmts kinds = fmts;
  NodeScratch& s = ns[w.node];
  HcSock& hs = hc.sock[hc.of_node[w.node]];
  const bool dead = gpu_in && hc.of_node[w.node] != hc.of_node[0];
  const int H = c.hc_mult, D = c.dim, nt = pool.nthreads();
  const int64_t Kp = (int64_t)H * D, ds = Kp / nn;
  std::atomic<uint64_t>& last = hc.own_last[w.tid].v;
  // another split wrote these rows last (a layer of other rows, the rows that only publish KV) and no global
  // barrier has passed since: its writers first. Every worker holds the same value.
  const uint64_t lt = last.load(std::memory_order_relaxed);
  if (lt != (uint64_t)T && lt != HcStreams::kOwnSynced) w.barrier_all();
  last.store((uint64_t)T, std::memory_order_relaxed);
  int b = rb, e = re;
  if (rb < 0) hc_rows(w, T, b, e);
  // slice-major over the worker's tokens: a (node, thread) range of hc_fn stays in L1 for all of them
  static thread_local std::vector<float> part;
  const size_t ps = (size_t)hc.mix + 1, pt = (size_t)nt * ps;  // per thread range, per token
  if (part.size() < (size_t)std::max(e - b, 1) * pt) part.resize((size_t)std::max(e - b, 1) * pt);
  for (int k = 0; k < nt; ++k) {
    const HcTk& tk = hc.tk[k];
    if (tk.qe <= tk.qb) {
      for (int t = b; t < e; ++t) {
        float* out = part.data() + (size_t)(t - b) * pt + (size_t)k * ps;
        for (int i = 0; i <= hc.mix; ++i) out[i] = 0.f;
      }
      continue;
    }
    const PackedMat& pm = fn[tk.node];
    Act v;
    v.M = T;
    v.K = pm.K;
    v.Kp = Kp;
    v.f = s.x_hc + (int64_t)tk.node * ds;
    // one call for the worker's rows: the GEMV takes them four at a time over the range's weights (a row's sums do
    // not depend on the rows beside it)
    if (e > b)
      gemv(pm, act_rows(v, b, e - b), part.data() + (size_t)k * ps, (int64_t)pt, 0, pm.npanels(), false, tk.qb, tk.qe);
    for (int t = b; t < e; ++t)
      part[(size_t)(t - b) * pt + (size_t)k * ps + hc.mix] =
          sum_sq(s.x_hc + (size_t)t * Kp + (int64_t)tk.node * ds + (int64_t)tk.qb * 128, (tk.qe - tk.qb) * 128);
  }
  for (int t = b; t < e; ++t) {
    float* pre = s.pre + t * H;
    memcpy(s.pin + t * H, pre, (size_t)H * 4);  // the carry in, before this sub-layer's mixes replace it
    hc_mix(part.data() + (size_t)(t - b) * pt, ps, base, scale, pre, s.post + t * H, s.comb + t * H * H);
    if (dead) continue;
    float* y = hs.xn + (size_t)t * D;
    if (premixed)
      rms_apply(y, norm_w, y, rms_scale(y, D, c.norm_eps), 0, D);
    else
      hc_premix_norm(s.x_hc + (size_t)t * Kp, s.pin + t * H, norm_w, y);
    act_prepare_set(hs.act_x, hs.xn, D, kinds.begin(), kinds.n, t, t + 1, T);
  }
  if (dead) return;
  if (b >= e)  // the Act's flags from every worker, as prep_done
    act_prepare_cols(hs.act_x, hs.xn, D, kinds.begin(), kinds.n, 0, 0, 0, 0, T);
  if (w.tid == hs.w0 && hs.act_x.M != T) hs.act_x.M = T;
}

// x_hc[k] = post[k]·(out + out2) + Σ_j comb[j][k]·x_hc[j] (node-redundant; per element, so the split is free: each
// thread takes the dims its next hc_partial reads plus a share of the rest — HcSplit — over all tokens).
// premix (steps whose hc_finish splits by dims, or a stream owned by token): also the next sub-layer's pre-mix of the
// updated streams with the carried mix (s.pre: this sub-layer's), in the same pass, into s.hraw — the row
// hc_finish(…, premixed) normalises; owned by token into the socket's xn, for hc_pre_own(…, premixed). The same thread
// owns the same dims (rows) in both, so the row it normalises is the one it just wrote.
void Dsv4Model::Impl::hc_post(WorkerCtx& w, const float* out, int T, const float* out2, bool premix, int rb, int re) {
  ZoneScopedN("hc post");
  NodeScratch& s = ns[w.node];
  const int H = c.hc_mult, D = c.dim;
  if (hc.own) {  // the rows this worker owns (or [rb, re) of its socket's), whole (the same per-element sums)
    float* const xn = hc.sock[hc.of_node[w.node]].xn;
    int b = rb, e = re;
    if (rb < 0) hc_rows(w, T, b, e);
    for (int t = b; t < e; ++t) {
      float* xh = s.x_hc + (size_t)t * H * D;
      const float* o2 = out2 ? out2 + (size_t)t * D : nullptr;
      if (premix)
        hc_post_premix_dims(xh, D, H, s.post + t * H, s.comb + t * H * H, out + (size_t)t * D, o2, s.pre + t * H,
                            xn + (size_t)t * D, 0, D);
      else
        hc_post_dims(xh, D, H, s.post + t * H, s.comb + t * H * H, out + (size_t)t * D, o2, 0, D);
    }
    hc.own_last[w.tid].v.store((uint64_t)T, std::memory_order_relaxed);
    return;
  }
  const HcDims& hd = hc_dims(w);
  const int nr = hd.nr;
  const auto& r = hd.r;  // this thread's dims: its slice chunks, then its free blocks
  float* y = premix ? s.hraw : nullptr;
  XENO_CHECK(!premix || hc_rowsplit(w, T), "hc_post: a pre-mix made ahead needs the row split");
  for (int t = 0; t < T; ++t)
    for (int i = 0; i < nr; ++i) {
      float* xh = s.x_hc + (size_t)t * H * D;
      const float* o2 = out2 ? out2 + (size_t)t * D : nullptr;
      if (y)
        hc_post_premix_dims(xh, D, H, s.post + t * H, s.comb + t * H * H, out + (size_t)t * D, o2, s.pre + t * H,
                            y + (size_t)t * D, r[i][0], r[i][1]);
      else
        hc_post_dims(xh, D, H, s.post + t * H, s.comb + t * H * H, out + (size_t)t * D, o2, r[i][0], r[i][1]);
    }
}

}  // namespace xeno
