// DSV4: the embedding, the output head (dsv4_head.h), the drafter's hidden-state tap, the DSV4.1 attention checks.
#include "model/dsv4_impl.h"

namespace xeno {

void Dsv4Model::Impl::embed_index() {
  embedding.segs.clear();
  for (int n = 0; n < nn && !embedding.file; ++n) {
    if (!pack.has("embed", n)) continue;
    const PackTensorInfo& ti = pack.info("embed", n);
    EmbedSlice e;
    e.r0 = ti.meta.get_int("row0", 0), e.r1 = ti.meta.get_int("row1", 0);
    e.gguf = ti.dtype.rfind("gguf:", 0) == 0;
    if (e.gguf)
      e.gt = gg_type_from_name(ti.dtype.substr(5)), e.rb = gg_bytes(e.gt, c.dim);
    else
      e.rb = (size_t)c.dim * 2;
    e.base = pack.raw_as<uint8_t>("embed", n);
    embedding.segs.push_back(e);
  }
  // the drafter's noise token fills every block but its first row (draft): its row decoded once per node
  for (NodeScratch& s : ns) {
    if (accounting || (!embedding.file && embedding.segs.empty()))
      s.noise_row = nullptr;  // (no embedding rows to read)
    if (s.noise_row) embed_row(c.dspark_noise_token, s.noise_row);
  }
}

void Dsv4Model::Impl::embed_row(int tok, float* out) {
  const int Dm = c.dim;
  if (embedding.file) {
    embedding.file->get_bf16(tok, out, Dm);
    return;
  }
  for (const EmbedSlice& e : embedding.segs) {
    if (tok < e.r0 || tok >= e.r1) continue;
    const uint8_t* row = e.base + (size_t)(tok - e.r0) * e.rb;
    if (e.gguf) return gguf_dequant_row(e.gt, row, Dm, out);
    for (int d = 0; d < Dm; ++d) out[d] = bf16_to_f32(((const uint16_t*)row)[d]);
    return;
  }
  XENO_CHECK(false, "token {} out of vocab", tok);
}

// embedding lookup (node-redundant): x_hc[t][h] = embed[token]; x_input: the caller's stream rows instead
void Dsv4Model::Impl::embed_tokens(WorkerCtx& w, const int32_t* tokens, int T, const float* x_input) {
  ZoneScopedN("embed");
  NodeScratch& s = ns[w.node];
  const int H = c.hc_mult, Dm = c.dim;
  int b, e;
  hc_rows(w, T, b, e);
  if (hc.own) hc.own_last[w.tid].v.store((uint64_t)T, std::memory_order_relaxed);
  for (int t = b; t < e; ++t) {
    float* xh = s.x_hc + (size_t)t * H * Dm;
    if (x_input) {
      memcpy(xh, x_input + (size_t)t * H * Dm, (size_t)H * Dm * 4);
      continue;
    }
    if (s.noise_row && tokens[t] == c.dspark_noise_token)
      memcpy(xh, s.noise_row, (size_t)Dm * 4);
    else
      embed_row(tokens[t], xh);
    for (int h = 1; h < H; ++h) memcpy(xh + h * Dm, xh, Dm * 4);
  }
}

// the head input of the rows of hr[0 .. nh), one after the other: the copies collapsed with the carried pre-mix of the
// last sub-layer (Transformer.forward's hc_pre; DSparkBlock.forward_head likewise), rmsnorm(norm_w) -> s.xn rows
// [0, n), raw (optional, node 0): the rows before the norm. The node's threads split the rows.
void Dsv4Model::Impl::head_norm(WorkerCtx& w, const HeadRows* hr, int nh, const float* norm_w, float* raw) {
  NodeScratch& s = ns[w.node];
  const int H = c.hc_mult, Dm = c.dim;
  int n = 0;
  for (int k = 0; k < nh; ++k) n += hr[k].n;
  int b, e;
  node_split(w, n, b, e);
  for (int k = 0, i0 = 0; k < nh; i0 += hr[k].n, ++k)
    for (int i = std::max(b, i0); i < std::min(e, i0 + hr[k].n); ++i)
      hc_premix_norm(hr[k].x + (size_t)(i - i0) * H * Dm, hr[k].pre + (size_t)(i - i0) * H, norm_w,
                     s.xn + (size_t)i * Dm, raw && w.node == 0 ? raw + (size_t)i * Dm : nullptr);
}

// The head's int8 copy, behind the fit check and the o-share copies: made if every node has the room for it beside what
// they counted — never the cause of a refused load, nor of experts moved to the DDR tier.
void Dsv4Model::Impl::head_q8_fit() {
  ZoneScoped;
  head.q8 = ColLinear{};
  head.q8_mem.clear();
  head.q8_norm.assign(nn, HeadQ8Norms{});
  head.q8_bytes.assign(nn, 0.0);
  head.q8_held = false;
  if (!head_q8_wanted()) return;
  std::vector<size_t> qbs(nn, 0);
  for (int n = 0; n < nn; ++n) {
    const PackedMat& b = head.w.part[n];
    if (b.N == 0 || !b.data) continue;
    const size_t qb = (head_q8_bytes(b.N, b.K) + 63) & ~(size_t)63, nb = (size_t)b.Np * 3 * sizeof(float);
    XENO_CHECK(qb + nb == dsv4_head_q8_bytes(b.N, b.K), "head int8 copy: {} B, the fit counts {}", qb + nb,
               dsv4_head_q8_bytes(b.N, b.K));
    head.q8_bytes[n] = (double)(qb + nb);
    qbs[n] = qb;
  }
  if (accounting) return;  // (the memory table counts it)
  fit_build(false);
  if (!fit.violations().empty()) {
    double tot = 0;
    for (double b : head.q8_bytes) tot += b;
    spdlog::warn(
        "head int8 copy not made: {} over {} nodes do not fit beside the model (greedy head passes take the bf16 "
        "head)",
        human_bytes(tot), nn);
    head.q8_bytes.assign(nn, 0.0);
    fit_build(false);
    return;
  }
  head.q8.N = head.w.N, head.q8.K = head.w.K, head.q8.row0 = head.w.row0;
  head.q8.part.assign(nn, PackedMat{});
  head.q8_mem.resize(nn);
  std::vector<std::thread> th;
  for (int n = 0; n < nn; ++n) {
    if (!head.q8_bytes[n]) continue;
    const size_t qb = qbs[n];
    head.q8_mem[n] = node_alloc(n, (size_t)head.q8_bytes[n], /*allow_1g=*/false);
    uint8_t* base = (uint8_t*)head.q8_mem[n].ptr;
    head.q8_norm[n] = HeadQ8Norms((float*)(base + qb), head.w.part[n].Np);
    th.emplace_back([this, n, base] {
      trace::name_thread("head q8 build");
      head_q8_build(head.w.part[n], base, head.q8_norm[n], head.q8.part[n]);
    });
  }
  for (std::thread& t : th) t.join();
  head.q8.present = true;
  head.q8_held = true;
  fit_build(false);
  head.q8_slot.assign((size_t)kDecodeMaxT * pool.nthreads(), 0.f);
  double tot = 0;
  for (double b : head.q8_bytes) tot += b;
  spdlog::info("head int8 copy (greedy-only head passes, the drafter's head): {} over {} nodes", human_bytes(tot), nn);
}

// A greedy-only head pass's rows (head_q8.h): the approximate logits of the int8 copy are in `logits` (complete behind
// the node barrier); every thread takes its static panels of the node's rows (colpar_rows' split, which head_argmax
// scans), finds its rows' largest lower bound per output row and its panels' largest upper bounds (head_q8_scan), and
// — after the global maximum — recomputes with the bf16 kernel the panels whose upper bound reaches it; the other rows
// get −inf. A non-finite approximate logit or bound makes the bound −inf for that output row: every panel is
// recomputed (the full pass's values).
void Dsv4Model::Impl::head_greedy_rows(WorkerCtx& w, int n, float* logits) {
  ZoneScopedN("head (greedy rows)");
  NodeScratch& s = ns[w.node];
  const int64_t V = c.vocab;
  for (int i = w.ltid; i < n; i += w.lthreads) s.hq_act[i] = head_q8_act(s.act_x, s.xn + (size_t)i * c.dim, i);
  w.barrier_node();
  const PackedMat& pq = head.q8.part[w.node];
  const PackedMat& pb = head.w.part[w.node];
  const int nt = pool.nthreads();
  int b = 0, e = 0;
  if (pq.N > 0 && pq.data) node_split(w, pq.npanels(), b, e);
  const int64_t row0 = head.w.row0[w.node];
  const int64_t r0 = (int64_t)b * kPanel, r1 = std::min<int64_t>((int64_t)e * kPanel, pq.N);  // node-local rows
  const int np = r1 > r0 ? (int)((r1 - r0 + kPanel - 1) / kPanel) : 0;
  thread_local std::vector<float> ub;  // [output row][panel] the panels' largest upper bounds
  if (ub.size() < (size_t)n * np) ub.resize((size_t)n * np);
  for (int t = 0; t < n; ++t)
    head.q8_slot[(size_t)t * nt + w.tid] =
        np ? head_q8_scan(logits + (size_t)t * V + row0, head.q8_norm[w.node], r0, r1, head_q8_coef(s.hq_act[t], pq.Kp),
                          ub.data() + (size_t)t * np)
           : -INFINITY;
  w.barrier_all();
  float LB[kDecodeMaxT];
  for (int t = 0; t < n; ++t) {
    float m = -INFINITY;
    for (int k = 0; k < nt; ++k) {
      const float v = head.q8_slot[(size_t)t * nt + k];
      if (v != v) {
        m = -INFINITY;
        break;
      }
      m = std::max(m, v);
    }
    LB[t] = m;
  }
  for (int i = 0; i < np; ++i) {
    const int p = b + i;
    bool cand = false;
    for (int t = 0; t < n && !cand; ++t) cand = !(ub[(size_t)t * np + i] < LB[t]);
    if (cand) {
      gemv(pb, s.act_x, logits + row0, V, p, p + 1);
      continue;
    }
    const int64_t q0 = (int64_t)p * kPanel, q1 = std::min<int64_t>(q0 + kPanel, pq.N);
    for (int t = 0; t < n; ++t)
      for (int64_t r = q0; r < q1; ++r) logits[(size_t)t * V + row0 + r] = -INFINITY;
  }
}

// The model's head on these rows: input, activations, logits [n][vocab] (complete behind the caller's next barrier).
// The input as hc_finish makes a sub-layer's, in its two splits: by rows, or (few rows of the nodes' replicas) by
// dims, every thread the dims its last hc_post wrote.
void Dsv4Model::Impl::head_pass(WorkerCtx& w, const HeadRows* hr, int nh, float* logits) {
  ZoneScopedN("head");
  NodeScratch& s = ns[w.node];
  const int H = c.hc_mult, Dm = c.dim;
  const float* norm_w = head.norm[w.node];
  int n = 0;
  for (int k = 0; k < nh; ++k) n += hr[k].n;
  const bool q8 = head_q8_pass(n);
  const Fmts kinds = q8 ? Fmts{head_fmt(), WFmt::Q8B} : Fmts{head_fmt()};
  colpar_hint(w,
              q8 ? head.q8 : head.w);  // the first kBarrierPrefetchBytes of this thread's rows behind the node barriers
  if (!hc.own && hc_rowsplit(w, n)) {
    const HcDims& hd = hc_dims(w);
    for (int k = 0, i = 0; k < nh; ++k)
      for (int t = 0; t < hr[k].n; ++t, ++i)
        for (int j = 0; j < hd.nr; ++j)
          hc_premix(hr[k].x + (size_t)t * H * Dm, hr[k].pre + (size_t)t * H, s.hraw + (size_t)i * Dm, hd.r[j][0],
                    hd.r[j][1]);
    norm_barrier(w, n, false);
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < hd.nr; ++j) {
        rms_apply(s.hraw + (size_t)i * Dm, norm_w, s.xn + (size_t)i * Dm, s.hrs[i], hd.r[j][0], hd.r[j][1]);
        act_prepare_cols(s.act_x, s.xn, Dm, kinds.begin(), kinds.n, i, i + 1, hd.r[j][0], hd.r[j][1], n);
      }
    prep_done(w, s.act_x, s.xn, Dm, n, kinds, n > 0 && hd.nr > 0);
  } else {
    head_norm(w, hr, nh, norm_w, nullptr);
    w.barrier_node();
    prep(w, s.act_x, s.xn, Dm, n, kinds);
  }
  w.barrier_node();
  if (!q8) {
    colpar(w, head.w, s.act_x, logits, c.vocab);
    return;
  }
  colpar(w, head.q8, s.act_x, logits, c.vocab);
  w.barrier_node();
  head_greedy_rows(w, n, logits);
}

// DSpark main hidden of target layer l: the mean over the hc copies of node 0's x_hc (a target layer's input, after
// Engram), split by (token, column) items over node 0's threads. base: the chunk row at x_hc's index 0 (decoder row
// windows; the kept rows lie at or after it)
void Dsv4Model::Impl::capture_main_hidden(WorkerCtx& w, int l, int T, int base) {
  if (w.node != 0) return;
  NodeScratch& s = ns[0];
  const int H = c.hc_mult, Dm = c.dim, ntar = (int)c.dspark_target_layers.size();
  // the rows the forward keeps (drafter.mainh): [mh_t0, T) of the chunk — its last mh_rows, fewer under a row plan
  const int n = T - drafter.mh_t0, t0 = drafter.mh_t0 - base;
  XENO_CHECK(t0 >= 0 && n <= drafter.mh_rows,
             "DSpark main hidden of layer {}: rows {} .. {} of the chunk, stream from row {}", l, drafter.mh_t0, T,
             base);
  int b, e;
  node_split(w, prep_items(n, Dm), b, e);
  for_item_cols(b, e, Dm, [&](int i, int64_t d0, int64_t d1) {
    const float* xh = s.x_hc + (size_t)(t0 + i) * H * Dm;
    float* mh = drafter.mainh + ((size_t)i * ntar + drafter.target_slot[l]) * Dm;
    for (int64_t d = d0; d < d1; ++d) {
      float v = 0;
      for (int h = 0; h < H; ++h) v += xh[h * Dm + d];
      mh[d] = v / H;
    }
  });
}

// DSV4.1 attention: what the kernels and splits assume, checked once at load (fatal with the reason otherwise); the
// first layer of the decoder row windows
void Dsv4Model::Impl::v41_setup() {
  {  // Comp41Coop: one slot per worker of the largest node
    int mx = 1;
    for (int n = 0; n < pool.nnodes(); ++n) mx = std::max(mx, pool.node_threads(n));
    c41co.reserve(mx, c.index_dim);
  }
  const int ihpn = c.index_heads / nn;
  XENO_CHECK(c.index_heads % nn == 0, "DSV4.1: {} indexer heads over {} nodes", c.index_heads, nn);
  for (int l = lo; l <= hi; ++l) {
    const LayerW& lw = L[l];
    if (!lw.ratio) continue;
    // the compressed caches of kv sources: kv41c over head_dim, index keys in the 128-dim grouped layout
    XENO_CHECK(c.head_dim == 512 && c.index_dim == 128 && c.rope_dim % 16 == 0 && lw.kv_src >= lo &&
                   L[lw.kv_src].ratio == lw.ratio,
               "DSV4.1 layer {}: head_dim {} / index_dim {} / rope {}, kv source {} (ratio {})", l, c.head_dim,
               c.index_dim, c.rope_dim, lw.kv_src, lw.kv_src >= 0 ? L[lw.kv_src].ratio : -1);
    if (!has_indexer(l)) continue;
    // run_layer post-processes node n's indexer heads [n·ihpn, (n+1)·ihpn) after a node barrier: its wq_b rows
    for (int n = 0; n < nn; ++n)
      XENO_CHECK(
          lw.i_wq_b.row0[n] == (int64_t)n * ihpn * c.index_dim && lw.i_wq_b.part[n].N == (int64_t)ihpn * c.index_dim,
          "DSV4.1 layer {}: indexer wq_b rows of node {} start at {} ({} rows), expected {} heads per node", l, n,
          (long long)lw.i_wq_b.row0[n], (long long)lw.i_wq_b.part[n].N, ihpn);
  }
  {  // decoder row windows: the last kv source, when the model runs to its last layer and the layers after the
     // source only read (no compressor, no Engram: checked, not assumed)
    int ks = -1;
    for (int l = lo; l <= hi; ++l)
      if (owns_comp(l)) ks = l;
    bool ok = ks >= 0 && ks < hi && hi == c.n_layers - 1;
    for (int l = std::max(ks, 0); ok && l <= hi; ++l)
      ok = !L[l].engram && (l == ks || !L[l].ratio || L[l].kv_src == ks);
    rowwin.dec0 = ok ? ks : -1;
    if (rowwin.dec0 >= 0) {
      int64_t e = 1, sum = 0;
      for (int l = hi; l > rowwin.dec0; --l, e += c.window - 1) sum += e;
      const long keep = rowwin.prefill_keep;
      spdlog::info(
          "DSV4.1 decoder row windows: layers {}-{} run the last {} (layer {}) .. 1 (layer {}) rows of a prefill, "
          "{} token-layers at most{}",
          rowwin.dec0, hi, (long long)e, rowwin.dec0, hi, (long long)(sum + e),
          keep > 0
              ? fmt::format("; prefill-keep {}: APPROXIMATE, the layers after {} on a prefill's last {} rows only, "
                            "their windows cut there",
                            keep, rowwin.dec0, std::max<long>(keep, c.window))
                    .c_str()
              : "");
    }
  }
  const int cs = c.candidate_source_layer;
  if (cs >= lo && cs <= hi) {
    const int CB = c.candidate_block_size, CK = c.candidate_topk_blocks;
    // blocks of CB keys never straddle a 16-key group (VNNI scoring skips groups) nor a thread's 64-key blocks; a
    // token over the budget has ≥ (CK − 1)·CB + 1 candidate keys (CK − 1 full blocks + the pinned newest one), which
    // must cover index_topk — else model.py's topk fills up with arbitrary non-candidate (−inf) keys and keeps them;
    // it also makes a token that sees ≤ index_topk keys keep every one (no mask: indexer_select_v41's fast path)
    XENO_CHECK(CB > 0 && CK > 0 && kIdxGroup % CB == 0 && (int64_t)(CK - 1) * CB + 1 >= c.index_topk,
               "DSV4.1 candidates: {} blocks of {} keys (need a block size dividing {} and (blocks - 1) x size + 1 >= "
               "index_topk {})",
               CK, CB, kIdxGroup, c.index_topk);
    for (int l = cs + 1; l <= hi; ++l)
      if (c.uses_candidates(l))  // the mask indexes the candidate source's compressed positions
        XENO_CHECK(
            L[l].kv_src == L[cs].kv_src && L[l].ratio == L[cs].ratio,
            "DSV4.1 layer {}: masked by the candidates of layer {} but reads kv source {} (ratio {}) vs {} (ratio {})",
            l, cs, L[l].kv_src, L[l].ratio, L[cs].kv_src, L[cs].ratio);
    // bf16 masked layers score spans of N = 16 … 64 keys: their per-key scores must be the 64-key call's (decode ==
    // verify == chunked); checked on this CPU, not assumed
    if (indexer.bf16)
      XENO_CHECK(idx_bf16_span_check(),
                 "DSV4.1: bf16 indexer brgemm scores of 16/32/48-key spans differ from the 64-key "
                 "call on this CPU (or a shape is missing)");
  }
}

// the greedy choice of a logits row the last forward wrote: the first index of the row's maximum, from the head
// pass's per-thread slots (-1: another buffer, a NaN in the row, nothing above -inf)
int32_t Dsv4Model::Impl::logits_argmax(const float* lg) const {
  if (!head.am_rows || lg < head.am_lg || lg >= head.am_lg + (size_t)head.am_rows * c.vocab ||
      (lg - head.am_lg) % c.vocab)
    return -1;
  const int row = (int)((lg - head.am_lg) / c.vocab), nt = pool.nthreads();
  const ArgmaxSlot* o = head.am_slot.data() + (size_t)row * nt;
  float mx = -INFINITY;
  int32_t best = -1;
  for (int k = 0; k < nt; ++k) {
    if (o[k].idx == -2) return -1;
    if (o[k].idx < 0) continue;
    if (o[k].mx > mx || (o[k].mx == mx && best >= 0 && o[k].idx < best)) mx = o[k].mx, best = o[k].idx;
  }
  return mx > -INFINITY ? best : -1;
}

}  // namespace xeno
