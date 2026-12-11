// Inline helpers of Dsv4Model::Impl that run inside the pool job on every layer: activation preparation, colpar
// hints, the residual stream's splits and barriers, the decode buffer sets, the prefill pipeline's streams and the
// row windows' rebasing. Included by dsv4_impl.h.
#pragma once

namespace xeno {

// node split without the last worker when `excl` (decode / verify steps: the q path while that worker updates the
// layer state — taking its share too would delay the "q ready" barrier by the whole update)
inline void Dsv4Model::Impl::node_split_x(WorkerCtx& w, int n, int& b, int& e, bool excl) {
  if (excl && w.node == w.nnodes - 1 && w.lthreads > 1) {  // the last worker = the last node's last thread
    if (w.ltid == w.lthreads - 1)
      b = e = 0;
    else
      WorkerCtx::split_range(n, w.ltid, w.lthreads - 1, b, e);
    return;
  }
  node_split(w, n, b, e);
}

// Node-local activations from node-local float rows (the caller barriers before they are read). The node's threads
// split (token, 128-column) items (act_split.h): a decode row is prepared by all of them, not one.
// quant_block > 0: fp8 (e4m3, ue8m0 per quant_block) quant-sim of x's columns in place before preparing them; blocks
// never straddle an item's columns, so the thread that prepares a chunk is the only one that writes it.
inline void Dsv4Model::Impl::prep(WorkerCtx& w, Act& a, const float* x, int64_t ldx, int T, const Fmts& fmts, bool excl,
                                  int quant_block) {
  const Fmts kinds = fmts;
  int b, e;
  node_split_x(w, prep_items(T, a.Kp), b, e, excl);
  XENO_CHECK(quant_block <= 0 || (kPrepCols % quant_block == 0 && a.K == a.Kp),
             "prep: quant block {} vs {}-column items (K {})", quant_block, (int)kPrepCols, (long long)a.K);
  for_item_cols(b, e, a.Kp, [&](int t, int64_t c0, int64_t c1) {
    if (quant_block > 0) fp8_quant_sim(const_cast<float*>(x) + (size_t)t * ldx + c0, (int)(c1 - c0), quant_block);
    act_prepare_cols(a, x, ldx, kinds.begin(), kinds.n, t, t + 1, c0, c1, T);  // T, not the shared a.M
  });
  prep_done(w, a, x, ldx, T, kinds, b < e);
}

// the flags of a.kinds / a.large from every thread (as act_prepare over an empty range sets them), a.M from one writer
// (the callers barrier before reading it); kinds: the list the caller prepared
inline void Dsv4Model::Impl::prep_done(WorkerCtx& w, Act& a, const float* x, int64_t ldx, int T, const Fmts& kinds,
                                       bool any) {
  if (!any) act_prepare_cols(a, x, ldx, kinds.begin(), kinds.n, 0, 0, 0, 0, T);
  if (w.ltid == 0 && a.M != T) a.M = T;  // no store of the value it holds: the line is read by the whole node
}

// the rows a thread computed itself (node threads split tokens): no barrier between the two
inline void Dsv4Model::Impl::prep_tok(WorkerCtx& w, Act& a, const float* x, int64_t ldx, int T, const Fmts& fmts) {
  const Fmts kinds = fmts;
  int b, e;
  node_split(w, T, b, e);
  act_prepare_cols(a, x, ldx, kinds.begin(), kinds.n, b, e, 0, a.Kp, T);
  if (w.ltid == 0 && a.M != T) a.M = T;
}

// y = rmsnorm(x, nw) and its activations, split by the items of prep: each thread normalises the columns it prepares
// and computes the scale of every row it touches whole (rms_scale / rms_apply: the arithmetic of rmsnorm)
inline void Dsv4Model::Impl::norm_prep(WorkerCtx& w, Act& a, const float* x, const float* nw, float* y, int64_t ld,
                                       int T, const Fmts& fmts, bool excl) {
  const Fmts kinds = fmts;
  int b, e;
  node_split_x(w, prep_items(T, a.Kp), b, e, excl);
  for_item_cols(b, e, a.Kp, [&](int t, int64_t c0, int64_t c1) {
    const float* xr = x + (size_t)t * ld;
    rms_apply(xr, nw, y + (size_t)t * ld, rms_scale(xr, (int)a.K, c.norm_eps), (int)c0,
              (int)std::min<int64_t>(c1, a.K));
    act_prepare_cols(a, y, ld, kinds.begin(), kinds.n, t, t + 1, c0, c1, T);
  });
  prep_done(w, a, y, ld, T, kinds, b < e);
}

// Barrier prefetch hint (threadpool.h WorkerCtx::prefetch_hint): this thread's panels of the colpar(lin, …, excl)
// after the next barrier(s), with colpar's split. The barrier spins pull them into L2 while the memory pipe would
// otherwise idle. Advisory. `more`: queue behind the ranges hinted before.
inline void Dsv4Model::Impl::colpar_hint(WorkerCtx& w, const ColLinear& lin, bool excl, bool more, int M) {
  if (!lin.present) return;
  const PackedMat& pm = lin.part[w.node];
  if (pm.N == 0 || !pm.data) return;
  int b, e;
  node_split_x(w, pm.npanels(), b, e, excl);
  if (e <= b) return;
  const uint8_t* ptr = pm.panel(b);
  const size_t bytes = pm.panel_bytes() * (size_t)(e - b);
  if (more)
    w.prefetch_hint_add(ptr, bytes);
  else
    w.prefetch_hint(ptr, bytes);
}

// the global rows this thread's colpar(lin, …) writes (r1 <= r0: none)
inline void Dsv4Model::Impl::colpar_rows(WorkerCtx& w, const ColLinear& lin, int64_t& r0, int64_t& r1, int M) {
  r0 = r1 = 0;
  if (!lin.present) return;
  const PackedMat& pm = lin.part[w.node];
  if (pm.N == 0 || !pm.data) return;
  int b, e;
  node_split(w, pm.npanels(), b, e);
  if (e <= b) return;
  r0 = lin.row0[w.node] + (int64_t)b * kPanel;
  r1 = lin.row0[w.node] + std::min<int64_t>((int64_t)e * kPanel, pm.N);
}

// a whole row's pre-mix and norm into y, its sum of squares taken as the pre-mix is made (raw: the row before the norm)
inline void Dsv4Model::Impl::hc_premix_norm(const float* xh, const float* pre, const float* norm_w, float* y,
                                            float* raw) const {
  const float ss = hc_premix_sum_sq(xh, c.dim, c.hc_mult, pre, y);
  if (raw) memcpy(raw, y, (size_t)c.dim * 4);
  rms_apply(y, norm_w, y, rms_scale_ss(ss, c.dim, c.norm_eps), 0, c.dim);
}

// The row split's norm scales (rms_scale of each pre-mixed row s.hraw) are made once per node into s.hrs, inside the
// barrier that completes the rows: one or two rows by the node's first worker once the node has arrived (in a global
// barrier while it waits for the other nodes), more by one thread per row between a node barrier and that barrier.
inline void Dsv4Model::Impl::norm_barrier(WorkerCtx& w, int T, bool global) {
  NodeScratch& s = ns[w.node];
  auto scale = [&](int t) { s.hrs[t] = rms_scale(s.hraw + (size_t)t * c.dim, c.dim, c.norm_eps); };
  if (T <= 2) {
    auto all = [&] {
      for (int t = 0; t < T; ++t) scale(t);
    };
    return global ? w.barrier_all_then(all) : w.barrier_node_then(all);
  }
  w.barrier_node();
  for (int t = w.ltid; t < T; t += w.lthreads) scale(t);
  if (global)
    w.barrier_all();
  else
    w.barrier_node();
}

// the global barrier before hc_finish(w, ..., T, ..., premixed, ..., gpu_in), behind the writers of its pre-mix
inline void Dsv4Model::Impl::hc_in_barrier(WorkerCtx& w, int T, bool premixed, bool gpu_in) {
  if (!premixed || hc.own || !hc_rowsplit(w, T) || (gpu_in && w.node != 0)) return w.barrier_all();
  norm_barrier(w, T, true);
}

// hc_finish's mixes of the node's rows, on the calling thread: the carry in kept (s.pin), then this sub-layer's
// pre / post / comb from every worker's partials (complete: a global barrier behind hc_partial)
inline void Dsv4Model::Impl::hc_mixes(WorkerCtx& w, const float* base, const float* scale, int T) {
  NodeScratch& s = ns[w.node];
  const int H = c.hc_mult;
  for (int t = 0; t < T; ++t) {
    memcpy(s.pin + t * H, s.pre + t * H, (size_t)H * 4);
    hc_mix(hc_part(0, t), hc_part_k(), base, scale, s.pre + t * H, s.post + t * H, s.comb + t * H * H);
  }
}

// rows of the stream: a node's threads split n items of their replica, or a socket's workers those of its stream
inline void Dsv4Model::Impl::hc_rows(const WorkerCtx& w, int n, int& b, int& e) const {
  if (hc.own) {
    const HcSock& h = hc.sock[hc.of_node[w.node]];
    WorkerCtx::split_range(n, w.tid - h.w0, h.nw, b, e);
  } else {
    WorkerCtx::split_range(n, w.ltid, w.lthreads, b, e);
  }
}

// behind it the stream is complete for every reader: the node's replica, or the socket's stream (rows written by the
// other nodes' workers)
inline void Dsv4Model::Impl::hc_sync(WorkerCtx& w) {
  if (!hc.own) return w.barrier_node();
  w.barrier_all();
  hc.own_last[w.tid].v.store(HcStreams::kOwnSynced, std::memory_order_relaxed);
}

// forward / draft start: the layer-0 carry is one-hot on copy 0, or the caller's (Dsv4Model::pre_mix_input); node
// threads split the tokens (a node barrier follows)
inline void Dsv4Model::Impl::hc_carry_init(WorkerCtx& w, int T, const float* in) {
  NodeScratch& s = ns[w.node];
  const int H = c.hc_mult;
  int b, e;
  hc_rows(w, T, b, e);
  for (int t = b; t < e; ++t)
    for (int j = 0; j < H; ++j) s.pre[t * H + j] = in ? in[(size_t)t * H + j] : (j == 0 ? 1.f : 0.f);
}

// columns [c0, c0 + cols) of rows [0, T), complete in this node's socket's copy (a node barrier before): the node's
// threads split the rows and store them past the caches into the other sockets' copies. The caller's global barrier
// publishes them.
inline void Dsv4Model::Impl::out_mirror(WorkerCtx& w, int T, int64_t c0, int64_t cols) {
  int b, e;
  node_split(w, T, b, e);
  out_mirror_rows(w, b, e, c0, cols);
}

// ---- the decode path's two buffer sets (forward_multi, forward_split): a node's second set is swapped in per node.
// The set in place outside those forwards is always the first.
inline void Dsv4Model::Impl::dec_swap_node(int n) {
  XENO_CHECK(!hc.own && rowwin.row_base == 0, "dec_swap: a stream owned by token or rebased");
  NodeScratch& s = ns[n];
  std::swap(s.x_hc_rep, s.x_hc_rep2);
  std::swap(s.pre_rep, s.pre_rep2);
  std::swap(s.pin_rep, s.pin_rep2);
  std::swap(s.post_rep, s.post_rep2);
  std::swap(s.comb_rep, s.comb_rep2);
  std::swap(s.xn, s.xn2);
  std::swap(s.act_x, s.act_x2);
  s.x_hc = s.x_hc_rep, s.pre = s.pre_rep, s.pin = s.pin_rep, s.post = s.post_rep, s.comb = s.comb_rep;
  s.set ^= 1;
}

// A split or group step's switch to row batch g's set, on every worker. A node's set pointers are read by its own
// workers only (the GPU calls take node 0's rows on worker 0, as values): the switch is a node barrier with the
// node's swap inside. glob: a global barrier first, where the phase behind the switch writes what other nodes may
// still read in the phase before it.
inline void Dsv4Model::Impl::dec_use(WorkerCtx& w, int& cur, int g, bool glob) {
  if (cur == g) return;
  if (glob) w.barrier_all();
  w.barrier_node_then([&] { dec_swap_node(w.node); });
  cur = g;
}

// ---- the prefill pipeline's two micro-chunks (forward_pipe)
// the nodes' stream views at row `base` of the streams in hc.sock (what hc_stream_mode + rebase leave)
inline void Dsv4Model::Impl::pipe_point(int base) {
  const size_t H = c.hc_mult;
  for (int n = 0; n < nn; ++n) {
    NodeScratch& s = ns[n];
    const HcSock& h = hc.sock[hc.of_node[n]];
    s.x_hc = h.x_hc + (size_t)base * H * c.dim;
    s.pre = h.pre + (size_t)base * H;
    s.pin = h.pin;
    s.post = h.post;
    s.comb = h.comb;
  }
}

// every worker: micro-chunk c's streams in place (between two global barriers), its row base restored
inline void Dsv4Model::Impl::pipe_use(WorkerCtx& w, int& cur, int c, const int* base) {
  if (cur == c) return;
  w.barrier_all();
  if (w.tid == 0) {
    std::swap(hc.sock, hc.sock2);
    pipe_point(base[c]);
    rebase_shared(base[c] - rowwin.row_base);
    hc.pipe_cur = c;
  }
  w.barrier_all();
  hc.own_last[w.tid].v.store(HcStreams::kOwnSynced, std::memory_order_relaxed);
  cur = c;
}

// ---- the row windows' base (RowWindows::row_base)
inline void Dsv4Model::Impl::rebase_shared(ptrdiff_t d) {
  if (bufs.sel) {
    bufs.sel += d * max_sel();
    bufs.nsel += d;
  }
  if (indexer.cmask) {
    indexer.cmask += d * indexer.cm_words;
    indexer.call += d;
  }
  rowwin.row_base += (int)d;
}

inline void Dsv4Model::Impl::rebase_node(int node, ptrdiff_t d) {
  NodeScratch& s = ns[node];
  s.x_hc += d * c.hc_mult * c.dim;
  s.pre += d * c.hc_mult;
}

// every worker, with its own view of the base (all make the same moves); true: it went through the barriers
inline bool Dsv4Model::Impl::rebase(WorkerCtx& w, int& base, int nb) {
  if (nb == base) return false;
  w.barrier_all();  // nothing reads or writes the rows at the old base any more
  const ptrdiff_t d = nb - base;
  if (w.ltid == 0) rebase_node(w.node, d);
  if (w.tid == 0) rebase_shared(d);
  w.barrier_all();
  hc.own_last[w.tid].v.store(HcStreams::kOwnSynced,
                             std::memory_order_relaxed);  // hc_pre_own: nobody is writing the stream
  base = nb;
  return true;
}

}  // namespace xeno
