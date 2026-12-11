// DSV4: forward passes: a forward, the pipelined prefill (two micro-chunks), a decode step in two row batches,
// several conversations' steps together.
#include "model/dsv4_impl.h"

namespace xeno {

// DSpark main hidden of forward rows [max(mh_t0, f0), f1) from stream row t - off (capture_main_hidden for a part)
void Dsv4Model::Impl::capture_rows(WorkerCtx& w, int l, int f0, int f1, int off) {
  if (w.node != 0) return;
  NodeScratch& s = ns[0];
  const int H = c.hc_mult, Dm = c.dim, ntar = (int)c.dspark_target_layers.size();
  const int t0 = std::max(drafter.mh_t0, f0), n = f1 - t0;
  if (n <= 0) return;
  int b, e;
  node_split(w, prep_items(n, Dm), b, e);
  for_item_cols(b, e, Dm, [&](int i, int64_t d0, int64_t d1) {
    const float* xh = s.x_hc + (size_t)(t0 + i - off) * H * Dm;
    float* mh = drafter.mainh + ((size_t)(t0 + i - drafter.mh_t0) * ntar + drafter.target_slot[l]) * Dm;
    for (int64_t d = d0; d < d1; ++d) {
      float v = 0;
      for (int h = 0; h < H; ++h) v += xh[h * Dm + d];
      mh[d] = v / H;
    }
  });
}

// The greedy choice of each logits row of a decode / verify step, from the head pass's job: after the node barrier
// behind the head (work stealing may have written a thread's static rows), every thread its static rows' first maximum
// (logits_argmax combines a row's). A row with a NaN or nothing above -inf has none (the sampler decides those).
void Dsv4Model::Impl::head_argmax(WorkerCtx& w, const float* lg, int row0, int n) {
  w.barrier_node();
  ZoneScopedN("head argmax");
  int64_t r0, r1;
  colpar_rows(w, head.w, r0, r1, n);
  const int nt = pool.nthreads();
  for (int t = 0; t < n; ++t) {
    ArgmaxSlot& o = head.am_slot[(size_t)(row0 + t) * nt + w.tid];
    if (r1 <= r0) {
      o.idx = -1;
      continue;
    }
    const float* x = lg + (size_t)t * c.vocab + r0;
    const int len = (int)(r1 - r0);
    const int i = argmax_f32(x, len);
    __mmask16 nan = 0;
    int k = 0;
    for (; k + 16 <= len; k += 16) {
      const __m512 v = _mm512_loadu_ps(x + k);
      nan |= _mm512_cmp_ps_mask(v, v, _CMP_UNORD_Q);
    }
    for (; k < len; ++k) nan |= x[k] != x[k];
    o.mx = x[i];
    o.idx = nan ? -2 : (int32_t)(r0 + i);
  }
}

// A prefill forward as two micro-chunks a = rows [0, Ta), b = [Ta, T) with their own streams. Layers before the row
// windows (dec0; all of them without a row plan) interleave:
//   submit(l, a) submit(l, b) | finish(l, a) submit(l + 1, a) | finish(l, b) submit(l + 1, b) | ...
// submit = Engram / DSpark tap + the attention input (hc_pre) + the GPU call; finish = its completion, the residual
// update, the FFN. The GPU runs the calls in submit order (a's KV of a layer before b's attention reads it) while the
// CPU runs the other micro-chunk's FFN. The layers from dec0 on run each micro-chunk's row-window rows in turn with
// the GPU call inline (run_layer). Every row's computation is the one a forward of its micro-chunk alone makes.
void Dsv4Model::Impl::forward_pipe(const int32_t* tokens, int T, int pos, float* logits, int n_out, bool want_logits) {
  ZoneScopedN("forward (pipelined)");
  const int Ta = T / 2;
  const int c0[2] = {0, Ta}, cn[2] = {Ta, T - Ta};
  const int nv = hi - lo + 1;
  const int ip = rowwin.plan.on ? rowwin.dec0 - lo : nv;  // the layers lo + [0, ip) interleaved
  XENO_CHECK(hc.pipe_cur == 0 && rowwin.row_base == 0, "forward_pipe: streams of micro-chunk {} at row {}", hc.pipe_cur,
             rowwin.row_base);
  pool.run([&](WorkerCtx& w) {
    NodeScratch& s = ns[w.node];
    int cur = 0, base[2] = {0, 0};
    uint64_t want[2] = {0, 0};
    for (int k = 0; k < 2; ++k) {
      pipe_use(w, cur, k, base);
      embed_tokens(w, tokens + c0[k], cn[k], nullptr);
      hc_carry_init(w, cn[k], nullptr);
      hc_sync(w);
    }
    auto tap_of = [&](int l) { return n_draft && tslot(l) >= 0; };
    auto submit = [&](int i, int k) {
      pipe_use(w, cur, k, base);
      const int l = lo + i;
      LayerW& lw = L[l];
      bool synced = i == 0;
      if (lw.engram) {
        if (!synced) run_layer_end(w);
        engram(w, l, cn[k], c0[k]);
        synced = true;
      }
      if (tap_of(l)) {
        if (!synced) run_layer_end(w);
        capture_rows(w, l, c0[k], c0[k] + cn[k], c0[k] + base[k]);
      }
      colpar_hint(w, lw.gate, false, false, cn[k]);
      hc_pre_own(w, lw.hc_attn_fn, lw.hc_attn_base[w.node], lw.hc_attn_scale[w.node], lw.attn_norm[w.node], cn[k],
                 lw.f_attn, -1, -1, gattn_on(l));
      w.barrier_all();
      want[k] = gattn_submit(w, l, pos + c0[k], cn[k], false);
    };
    auto finish = [&](int i, int k) {
      pipe_use(w, cur, k, base);
      gattn_finish(w, lo + i, pos + c0[k], cn[k], want[k], false, false);
    };
    if (ip > 0) {
      submit(0, 0);
      submit(0, 1);
      for (int i = 0; i < ip; ++i)
        for (int k = 0; k < 2; ++k) {
          finish(i, k);
          if (i + 1 < ip) submit(i + 1, k);
        }
    }
    // the row-window layers: each micro-chunk's rows of the plan in turn, the GPU inline
    for (int i = ip; i < nv; ++i)
      for (int k = 0; k < 2; ++k) {
        pipe_use(w, cur, k, base);
        const int l = lo + i;
        const int P0 = pos + c0[k];
        const int kc = std::clamp(T - rowwin.plan.nk[l] - c0[k], 0, cn[k]),
                  oc = std::clamp(T - rowwin.plan.no[l] - c0[k], 0, cn[k]);
        if (kc >= cn[k]) continue;  // no row of this micro-chunk reaches the layer
        const bool synced = rebase(w, base[k], kc);
        if (tap_of(l)) {
          if (!synced) run_layer_end(w);
          capture_rows(w, l, c0[k] + kc, c0[k] + cn[k], c0[k] + base[k]);
        }
        if (oc > kc) run_layer(w, l, P0 + kc, oc - kc, false, false, true);
        if (oc >= cn[k]) continue;
        rebase(w, base[k], oc);
        run_layer(w, l, P0 + oc, cn[k] - oc);
      }
    // the head: the forward's last n_out rows, micro-chunk a's part of them first (logits in row order)
    for (int k = 0; k < 2; ++k) {
      const int f0 = std::max(c0[k], T - n_out), n = c0[k] + cn[k] - f0;
      if (!want_logits || n <= 0) continue;
      pipe_use(w, cur, k, base);
      run_layer_end(w);
      const HeadRows hr = head_rows(s, f0 - c0[k] - base[k], n);
      head_pass(w, &hr, 1, logits + (size_t)(f0 - (T - n_out)) * c.vocab);
    }
    pipe_use(w, cur, 1, base);
    run_layer_end(w);
  });
  // both micro-chunks' streams back at row 0, micro-chunk a's in hc.sock (what the next forward expects)
  if (hc.pipe_cur) std::swap(hc.sock, hc.sock2), hc.pipe_cur = 0;
  pipe_point(0);
  if (rowwin.row_base) rebase_shared(-rowwin.row_base);
  if (cks.on) {
    const size_t rw = (size_t)c.hc_mult * c.dim;
    cks.add(hc.sock[hc.of_node[0]].x_hc, (size_t)cn[0] * rw);
    cks.add(hc.sock2[hc.of_node[0]].x_hc, (size_t)cn[1] * rw);
  }
}

// One decode / verify step of several conversations: the conversations in two row batches (the decode path's two
// buffer sets) whose layers interleave as forward_pipe's micro-chunks do, one GPU attention call per batch with each
// conversation's slot and rows.
void Dsv4Model::Impl::forward_multi(const Dsv4Model::ConvStep* q, int n) {
  ZoneScopedN("forward (conversations)");
  ZoneValue(n);
  ingest_flush();
  head.am_rows = 0;
  head.greedy_now = head.greedy;  // (set_greedy_only: for this forward only)
  head.greedy = false;
  XENO_CHECK(!accounting, "Dsv4Options::accounting: a model loaded for its memory table only cannot run");
  XENO_CHECK(gattn.dev && lo == 0 && !m->on_layer && !m->on_layer_mix && !m->layer_input && !m->x_hc_input &&
                 !m->pre_mix_input && !m->on_topk,
             "forward_multi needs the attention on the GPU, the whole layer range, no hooks");
  XENO_CHECK(ns[0].xn2, "forward_multi: the second decode buffer set is missing");
  XENO_CHECK(n >= 2 && n <= (int)conv.all.size(), "forward_multi: {} conversations in a step (2 .. {})", n,
             conv.all.size());
  for (int k = 0; k < n; ++k)
    for (int j = 0; j < k; ++j) XENO_CHECK(q[j].conv != q[k].conv, "forward_multi: conversation {} twice", q[k].conv);
  // The conversations in two row batches (the decode path's two buffer sets), the first half of them in batch 0.
  // k0[g] .. k0[g + 1]: the batch's conversations; ok[k]: a conversation's first row in its batch; c0[k]: in the
  // step (the Engram row ids, the rows kept for the drafter).
  const int Td = std::min(T_max, kDecodeMaxT);
  const int k0[3] = {0, (n + 1) / 2, n};
  int Ts[2] = {0, 0}, sbase[2] = {0, 0}, Ttot = 0;
  std::vector<int> ok(n), c0(n), cn(n);
  std::vector<GpuAttn::Call> calls(n);
  std::vector<int32_t> toks[2];
  for (int g = 0; g < 2; ++g) {
    sbase[g] = Ttot;
    for (int k = k0[g]; k < k0[g + 1]; ++k) {
      XENO_CHECK(q[k].T >= 1 && q[k].n_out >= 0 && q[k].n_out <= q[k].T, "forward_multi: {} rows, {} out", q[k].T,
                 q[k].n_out);
      XENO_CHECK(q[k].tokens, "forward_multi: conversation {} without token ids", q[k].conv);
      ok[k] = Ts[g], c0[k] = Ttot, cn[k] = q[k].T, Ts[g] += q[k].T, Ttot += q[k].T;
      calls[k] = {q[k].conv, q[k].pos, q[k].T};
      toks[g].insert(toks[g].end(), q[k].tokens, q[k].tokens + q[k].T);
    }
    XENO_CHECK(Ts[g] <= Td && k0[g + 1] - k0[g] <= GpuAttn::kMultiMax,
               "forward_multi: {} rows of {} conversations in a batch (at most {} rows, {} conversations)", Ts[g],
               k0[g + 1] - k0[g], Td, GpuAttn::kMultiMax);
  }
  XENO_CHECK(Ttot <= std::max(drafter.mh_rows, 1), "forward_multi: {} rows, {} kept for the drafter", Ttot,
             drafter.mh_rows);
  // per conversation: its checks, RoPE rows, Engram row ids (rows c0[k].. of the step), its GPU slot's forward
  const size_t eng_stride = eng.meta ? (size_t)eng.meta->n_layers * eng.meta->n_cols() : 0;
  const int was = conv.cur;
  gpu_follow_multi_begin(q, n);
  bool rec_any = false;
  for (int k = 0; k < n; ++k) {
    set_conv(q[k].conv);
    XENO_CHECK(!rowwin.owed && !rowwin.span.active(), "forward_multi: conversation {} is inside a prefill span",
               q[k].conv);
    XENO_CHECK(q[k].pos + q[k].T <= max_seq, "conversation {}: position {} + {} rows beyond max_seq {}", q[k].conv,
               q[k].pos, q[k].T, (long long)max_seq);
    XENO_CHECK(reserve(q[k].pos + q[k].T),
               "conversation {}: no GPU context memory for position {} (Dsv4Model::reserve)", q[k].conv,
               q[k].pos + q[k].T);
    XENO_CHECK(k == 0 || rec_any == recording, "forward_multi: every conversation records its step or none does");
    rec_any = recording;
    rope_ensure(q[k].pos, q[k].T);
    if (eng.rows) {
      eng.hash->hash(q[k].tokens, q[k].T, q[k].pos, eng.ids.data() + (size_t)c0[k] * eng_stride);
      eng.rec = {recording, q[k].pos, q[k].T};
      eng.next.clear();
    }
    drafter.mh_row0 = c0[k];
    const int64_t rlo = std::max<int64_t>(0, (int64_t)q[k].pos - 256), rhi = (int64_t)q[k].pos + q[k].T + 8;
    gattn.dev->begin_forward(q[k].pos, q[k].T, rope_win.at(rlo), rope_comp.at(rlo), rlo, (int)(rhi - rlo), -1, -1,
                             recording, (int)std::min<int64_t>(std::min(rope_win.hi(), rope_comp.hi()) - rlo, 1 << 20));
  }
  gpu_follow_multi_record(Ttot, Ts[0]);
  // (a prefill of another conversation may wait between two of its forwards: its lookahead stays)
  if (eng.rows) eng.rows->begin(eng.ids.data(), Ttot, eng.ahead_conv >= 0);
  rowwin.plan.on = false;
  rowwin.win_lo = -1;
  drafter.mh_planned = false;
  drafter.mh_t0 = 0;
  hc_stream_mode(1);  // the decode path: node replicas of the stream
  XENO_CHECK(ns[0].set == 0 && rowwin.row_base == 0, "forward_multi: buffer set {}, row {}", ns[0].set,
             rowwin.row_base);
  // one head pass for the step, with the rows' greedy choices: every conversation wants all its rows, their logits are
  // one block, and the rows fit a decode buffer set
  bool one = head.w.present && Ts[1] > 0 && Ttot <= Td;
  for (int k = 0; k < n; ++k)
    one = one && q[k].logits && q[k].n_out == cn[k] &&
          (k == 0 || q[k].logits == q[k - 1].logits + (size_t)cn[k - 1] * c.vocab);
  if (one && head.am_slot.empty()) head.am_slot.resize((size_t)kDecodeMaxT * pool.nthreads());
  gattn_ahead_multi(lo, calls.data(), k0[1], false);  // the step's first call: launched while the workers start
  // Each batch runs forward()'s decode path (run_layer's attention input, gattn_finish) in its own buffer set: one
  // pass over its rows for everything on the CPU, one GPU attention call per conversation (its slot, its rows). The
  // layers interleave as forward_pipe's micro-chunks do:
  //   submit(l, a) submit(l, b) | finish(l, a) submit(l + 1, a) | finish(l, b) submit(l + 1, b) | ...
  // A layer's pre-mix made by finish(l, g) is read by submit(l + 1, g) right after it (no swap between).
  pool.run([&](WorkerCtx& w) {
    NodeScratch& s = ns[w.node];
    int cur = 0;
    uint64_t want[2] = {0, 0};
    auto use = [&](int g, bool glob = false) { dec_use(w, cur, g, glob); };
    const int ng = Ts[1] ? 2 : 1;
    for (int g = 0; g < ng; ++g) {
      use(g);
      embed_tokens(w, toks[g].data(), Ts[g], nullptr);
      hc_carry_init(w, Ts[g], nullptr);
      hc_sync(w);
    }
    const int nv = hi - lo + 1;
    auto tap_of = [&](int l) { return n_draft && tslot(l) >= 0; };
    auto premixed = [&](int i) { return i > 0 && !L[lo + i].engram; };
    auto submit = [&](int i, int g) {
      use(g, i == 0);
      const int l = lo + i;
      LayerW& lw = L[l];
      bool synced = i == 0;
      if (lw.engram) {
        if (!synced) run_layer_end(w);
        engram(w, l, Ts[g], sbase[g]);
        synced = true;
      }
      if (tap_of(l)) {
        if (!synced) run_layer_end(w);
        capture_rows(w, l, sbase[g], sbase[g] + Ts[g], sbase[g]);
      }
      const bool pre_in = premixed(i) && hc_rowsplit(w, Ts[g]);
      const bool late = !hc.own && gattn_on(l) && ahead_rowsplit(Ts[g]);  // the mixes behind the call (run_layer)
      if (!late) hc_partial(w, lw.hc_attn_fn, Ts[g]);
      hc_in_barrier(w, Ts[g], pre_in, gattn_on(l));
      hc_finish(w, lw.hc_attn_base[w.node], lw.hc_attn_scale[w.node], lw.attn_norm[w.node], Ts[g], lw.f_attn, pre_in,
                !late, gattn_on(l));
      w.barrier_node();
      want[g] = gattn_submit_multi(w, l, calls.data() + k0[g], k0[g + 1] - k0[g]);
      // the GPU's next call: the other batch's, of this layer (b) or the next (a)
      if (const int in = g == 0 ? i : i + 1; ng == 2 && in < nv && gattn_on(lo + in))
        gattn_ahead_multi(w, lo + in, calls.data() + k0[1 - g], k0[2 - g] - k0[1 - g], true);
      if (late) attn_mixes_late(w, lw, Ts[g]);
    };
    auto finish = [&](int i, int g) {
      use(g);
      const bool fuse = hc_rowsplit(w, Ts[g]);
      gattn_finish(w, lo + i, q[k0[g]].pos, Ts[g], want[g], fuse, fuse && i + 1 < nv && premixed(i + 1));
      if (i + 1 == nv) run_layer_end(w);
    };
    for (int g = 0; g < ng; ++g) submit(0, g);
    for (int i = 0; i < nv; ++i)
      for (int g = 0; g < ng; ++g) {
        finish(i, g);
        if (i + 1 < nv) submit(i + 1, g);
      }
    if (!head.w.present) return;
    if (one) {  // both batches' rows, batch 1's set in place (batch 0's stream: the node's other set)
      use(1);
      const HeadRows hr[2] = {{s.x_hc_rep2, s.pre_rep2, Ts[0]}, head_rows(s, 0, Ts[1])};
      head_pass(w, hr, 2, q[0].logits);
      head_argmax(w, q[0].logits, 0, Ttot);
      return;
    }
    for (int g = 0; g < ng; ++g) {
      // one head pass over the batch when every conversation wants all its rows and their logits are one block
      bool whole = true;
      for (int k = k0[g]; k < k0[g + 1]; ++k)
        whole = whole && q[k].logits && q[k].n_out == cn[k] &&
                (k == k0[g] || q[k].logits == q[k - 1].logits + (size_t)cn[k - 1] * c.vocab);
      for (int k = k0[g]; k < k0[g + 1]; ++k) {
        const int nk = whole ? Ts[g] : q[k].n_out;
        if (!q[k].logits || nk <= 0) continue;
        use(g);
        const HeadRows hr = head_rows(s, whole ? 0 : ok[k] + cn[k] - nk, nk);
        head_pass(w, &hr, 1, q[k].logits);
        if (whole) break;
      }
    }
  });
  if (one) head.am_lg = q[0].logits, head.am_rows = Ttot;
  for (int n = 0; n < nn; ++n)
    if (ns[n].set) dec_swap_node(n);
  if (cks.on) {
    const size_t rw = (size_t)c.hc_mult * c.dim;
    cks.add(ns[0].x_hc, (size_t)Ts[0] * rw);
    cks.add(ns[0].x_hc_rep2, (size_t)Ts[1] * rw);
  }
  gpu_follow_multi_end(q, n, c0.data());
  gattn.dev->set_slot(conv.cur);
  set_conv(was);
}

// A decode / verify step in two row batches a = [0, Ta), b = [Ta, T), each in a buffer set of the decode path:
//   submit(l, a) submit(l, b) | finish(l, a) submit(l + 1, a) | finish(l, b) submit(l + 1, b) | ...
// The GPU runs the calls in submit order — a's entries of a layer are in its state before b's rows attend — beside
// the CPUs' FFN of the other batch.
void Dsv4Model::Impl::forward_split(const int32_t* tokens, int T, int pos, float* logits, int n_out, bool want_logits) {
  ZoneScopedN("forward (split step)");
  const int c0[2] = {0, (T + 1) / 2}, cn[2] = {(T + 1) / 2, T / 2};
  XENO_CHECK(ns[0].set == 0 && rowwin.row_base == 0, "forward_split: buffer set {}, row {}", ns[0].set,
             rowwin.row_base);
  gattn_ahead(lo, pos + c0[0], cn[0]);  // the step's first call: launched while the workers start
  pool.run([&](WorkerCtx& w) {
    NodeScratch& s = ns[w.node];
    int cur = 0;
    uint64_t want[2] = {0, 0};
    auto use = [&](int g, bool glob = false) { dec_use(w, cur, g, glob); };
    for (int g = 0; g < 2; ++g) {
      use(g);
      embed_tokens(w, tokens + c0[g], cn[g], nullptr);
      hc_carry_init(w, cn[g], nullptr);
      hc_sync(w);
    }
    const int nv = hi - lo + 1;
    auto tap_of = [&](int l) { return n_draft && tslot(l) >= 0; };
    auto premixed = [&](int i) { return i > 0 && !L[lo + i].engram; };
    auto submit = [&](int i, int g) {
      use(g, i == 0);
      const int l = lo + i;
      LayerW& lw = L[l];
      bool synced = i == 0;
      if (lw.engram) {
        if (!synced) run_layer_end(w);
        engram(w, l, cn[g], c0[g]);
        synced = true;
      }
      if (tap_of(l)) {
        if (!synced) run_layer_end(w);
        capture_rows(w, l, c0[g], c0[g] + cn[g], c0[g]);
      }
      const bool pre_in = premixed(i) && hc_rowsplit(w, cn[g]);
      const bool late = !hc.own && gattn_on(l) && ahead_rowsplit(cn[g]);  // the mixes behind the call (run_layer)
      if (!late) hc_partial(w, lw.hc_attn_fn, cn[g]);
      hc_in_barrier(w, cn[g], pre_in, gattn_on(l));
      hc_finish(w, lw.hc_attn_base[w.node], lw.hc_attn_scale[w.node], lw.attn_norm[w.node], cn[g], lw.f_attn, pre_in,
                !late, gattn_on(l));
      w.barrier_node();
      want[g] = gattn_submit(w, l, pos + c0[g], cn[g], false);
      // the GPU's next call: the other batch's, of this layer (b) or the next (a)
      if (const int in = g == 0 ? i : i + 1; in < nv) gattn_ahead(w, lo + in, pos + c0[1 - g], cn[1 - g], true);
      if (late) attn_mixes_late(w, lw, cn[g]);
    };
    auto finish = [&](int i, int g) {
      use(g);
      const bool fuse = hc_rowsplit(w, cn[g]);
      gattn_finish(w, lo + i, pos + c0[g], cn[g], want[g], fuse, fuse && i + 1 < nv && premixed(i + 1));
      if (i + 1 == nv) run_layer_end(w);
    };
    for (int g = 0; g < 2; ++g) submit(0, g);
    for (int i = 0; i < nv; ++i)
      for (int g = 0; g < 2; ++g) {
        finish(i, g);
        if (i + 1 < nv) submit(i + 1, g);
      }
    // the head: the step's last n_out rows in one pass (a decode step's: at most kDecodeMaxT), batch a's part of them
    // first (logits in row order); batch b's set in place, batch a's stream: the node's other set
    if (want_logits && n_out > 0) {
      use(1);
      const int f0 = T - n_out, na = std::max(0, cn[0] - f0), nb = n_out - na;
      const HeadRows a = {s.x_hc_rep2 + (size_t)f0 * c.hc_mult * c.dim, s.pre_rep2 + (size_t)f0 * c.hc_mult, na};
      const HeadRows hr[2] = {a, head_rows(s, cn[1] - nb, nb)};
      head_pass(w, hr + (na ? 0 : 1), na ? 2 : 1, logits);
      if (head.am_want) head_argmax(w, logits, 0, n_out);
    }
    use(0);
  });
  XENO_CHECK(ns[0].set == 0, "forward_split: buffer set {} at its end", ns[0].set);
  if (cks.on) {
    const size_t rw = (size_t)c.hc_mult * c.dim;
    cks.add(ns[0].x_hc, (size_t)cn[0] * rw);
    cks.add(ns[0].x_hc_rep2, (size_t)cn[1] * rw);
  }
}

void Dsv4Model::Impl::forward(const int32_t* tokens, int T, int pos, float* logits, int n_out) {
  ZoneScopedN("forward");
  ZoneValue(T);
  ingest_flush();
  XENO_CHECK(!accounting, "Dsv4Options::accounting: a model loaded for its memory table only cannot run");
  drafter.mh_row0 = 0;
  XENO_CHECK(T <= T_max || (T <= f_max && pipe_ok()), "chunk {} > max_chunk {}", T, T_max);
  gpu_follow_step(T, pos);
  XENO_CHECK(pos + T <= max_seq, "sequence exceeds max_seq ({} positions)", (long long)max_seq);
  XENO_CHECK(reserve(pos + T),
             "conversation {}: no GPU context memory for position {} ({} of {} in use; Dsv4Model::reserve)", conv.cur,
             pos + T, human_bytes((double)gattn.dev->context_bytes()),
             human_bytes((double)gattn.dev->context_budget()));
  v41_check_implemented(lo, hi);
  // the layer-0 carry is one-hot; a sub-range that starts later (or runs only the head) needs the caller's
  XENO_CHECK(lo == 0 || m->pre_mix_input,
             "DSV4.1 layer range {}-{}: the HC pre-mix carried into layer {} is needed (Dsv4Model::pre_mix_input, from "
             "on_layer_mix of the run before)",
             lo, hi, lo);
  rope_ensure(pos, T);
  const bool want_logits = logits && !m->opt_.skip_head && head.w.present;
  head.am_rows = 0;
  head.am_want = want_logits && n_out <= kDecodeMaxT && T <= kDecodeMaxT;
  head.greedy_now = head.greedy;  // (set_greedy_only: for this forward only)
  head.greedy = false;
  if (head.am_want && head.am_slot.empty()) head.am_slot.resize((size_t)kDecodeMaxT * pool.nthreads());
  // the rows each decoder layer runs (rowwin.plan, win_lo), and the rows whose main hidden this forward keeps for
  // drafter_ingest (mh_t0): its last mh_rows — also when the layer range holds no target layer and nothing is
  // captured: the ingest then reads rows no forward wrote — or fewer under a row plan
  plan_rows(pos, T, want_logits ? n_out : 0);
  if (eng.rows) {  // hash the chunk and issue its Engram row reads: the I/O overlaps the earlier layers
    ZoneScopedN("engram hash");
    XENO_CHECK(tokens, "DSV4.1 Engram hashes the token ids: forward() needs them (also with x_hc_input)");
    // known: the previous forward's lookahead hashed exactly these tokens from this look-back, so its ids are these
    EngramAhead& ah = eng.ahead;
    const bool known = ah.conv == conv.cur && (int)ah.tok.size() == T && ah.ctx.pos == pos && eng.hash->pos() == pos &&
                       !memcmp(tokens, ah.tok.data(), (size_t)T * sizeof(int32_t)) && [&] {
                         const EngramCtx c = eng.hash->save(pos);
                         return !memcmp(&c, &ah.ctx, sizeof c);
                       }();
    // pos < hasher position: a rewind (fatal beyond its depth)
    if (known)
      eng.hash->hash(tokens, T, pos, nullptr), eng.ids.swap(eng.ids_next);
    else
      eng.hash->hash(tokens, T, pos, eng.ids.data());
    // adopt this conversation's lookahead reads if the ids match; another conversation's lookahead (a prefill that
    // waits while this one steps) stays for its next forward
    const bool foreign = eng.ahead_conv >= 0 && eng.ahead_conv != conv.cur;
    eng.rows->begin(eng.ids.data(), T, foreign, known ? ah.ticket : 0);
    if (!foreign) eng.ahead_conv = -1;
    if (ah.conv == conv.cur) ah.conv = -1;
    eng.rec = {recording, pos, T};
    const int nn = (int)eng.next.size();
    if (nn && pos + T + nn <= max_seq) {  // the caller's next chunk: its look-back is this chunk's end
      ah.ctx = eng.hash->save(pos + T);
      eng.look->restore(ah.ctx);
      eng.look->hash(eng.next.data(), nn, pos + T, eng.ids_next.data());
      ah.ticket = eng.rows->prefetch(eng.ids_next.data(), nn);
      ah.conv = conv.cur;
      ah.tok.swap(eng.next);
      eng.ahead_conv = conv.cur;
    }
    eng.next.clear();
  }
  hc_stream_mode(T);  // a chunk's stream is owned by token, one per socket
  if (gattn.dev) {    // the RoPE rows of the step's positions and its compressed blocks, the row windows' cut
    const int64_t rlo = std::max<int64_t>(0, (int64_t)pos - 256), rhi = (int64_t)pos + T + 8;
    gattn.dev->begin_forward(pos, T, rope_win.at(rlo), rope_comp.at(rlo), rlo, (int)(rhi - rlo), rowwin.win_lo,
                             rowwin.dec0, recording,
                             (int)std::min<int64_t>(std::min(rope_win.hi(), rope_comp.hi()) - rlo, 1 << 20));
  }
  const bool piped = pipe_forward(T), split = !piped && split_forward(T);
  XENO_CHECK(piped || T <= T_max, "a forward of {} rows outside the prefill pipeline (buffers hold {})", T, T_max);
  if (piped)
    forward_pipe(tokens, T, pos, logits, n_out, want_logits);
  else if (split)
    forward_split(tokens, T, pos, logits, n_out, want_logits);
  else
    gattn.chain = gattn.dev && T <= kDecodeMaxT && !rowwin.plan.on && !m->on_topk;  // (on_topk reads between calls)
  if (!piped && !split && gattn.chain)
    gattn_ahead(lo, pos, T);  // the step's first call: launched while the workers start
  if (!piped && !split)
    pool.run([&](WorkerCtx& w) {
      NodeScratch& s = ns[w.node];
      embed_tokens(w, tokens, T, m->x_hc_input);
      hc_carry_init(w, T, m->pre_mix_input);
      hc_sync(w);
      const bool hook = m->on_layer || m->on_layer_mix;
      // layer l's attention pre-mix is made by layer l - 1's last hc_post (run_layer pre_in / pre_out) unless something
      // changes x_hc or the carry between the two (Engram, a teacher-forced layer input) or the rows change (row
      // windows)
      const int nv = hi - lo + 1;
      auto premixed = [&](int i) {
        const int l = lo + i;
        return i > 0 && !L[l].engram && !(hook && m->layer_input) && !rp_win(l);
      };
      int base = 0;  // this worker's view of row_base (every worker makes the same moves)
      for (int i = 0; i < nv; ++i) {
        const int l = lo + i;
        const bool tap = n_draft && tslot(l) >= 0;
        if (rp_win(l)) {  // decoder row windows (plan_rows: no hooks here, no Engram from dec0 up)
          const int k0 = T - rowwin.plan.nk[l], o0 = T - rowwin.plan.no[l];
          if (k0 == T) break;  // no row of this chunk reaches the layer, nor any layer after it
          // the stream holds the rows from k0 on: the layer before ran them (at dec0: every row), or they are rows that
          // only widen the batch (plan_rows), whatever the stream last held of them
          const bool synced = rebase(w, base, k0);
          if (tap) {  // a target layer's input, before the layer (x_hc complete on node 0)
            if (!synced) run_layer_end(w);
            capture_main_hidden(w, l, T, base);
          }
          if (o0 > k0) run_layer(w, l, pos + k0, o0 - k0, false, false, true);
          if (o0 == T) continue;  // the layers after this one have no rows either (their nk = this no = 0)
          rebase(w, base, o0);
          run_layer(w, l, pos + o0, T - o0);
          if (i + 1 == nv) run_layer_end(w);
          continue;
        }
        if (i > 0 && hook && m->layer_input) {  // validation (teacher forcing): the previous layer ended on barrier_all
          const float* xi = nullptr;
          const float* pi = nullptr;
          if (m->layer_input(l, T, &xi, &pi)) {
            XENO_CHECK(xi && pi, "layer_input: layer {} without its stream / pre-mix", l);
            embed_tokens(w, tokens, T, xi);
            hc_carry_init(w, T, pi);
            hc_sync(w);  // rows split by token here, by dims in hc_partial / engram
          }
        }
        bool synced = i == 0;
        if (L[l].engram) {
          if (!synced) run_layer_end(w);
          engram(w, l, T);
          synced = true;
        }
        if (tap) {
          if (!synced) run_layer_end(w);
          capture_main_hidden(w, l, T);
        }
        run_layer(w, l, pos, T, premixed(i), i + 1 < nv && premixed(i + 1));
        if (i + 1 == nv || hook) run_layer_end(w);
        if (m->on_layer && w.tid == 0) m->on_layer(l, s.x_hc, T);
        if (m->on_layer_mix && w.tid == 0) m->on_layer_mix(l, s.pre, T);  // node 0: the FFN pre-mix (carry out)
        if (hook) w.barrier_all();
      }
      if (!want_logits) return;
      // (a row plan keeps at least the n_out rows in the last layer: plan_rows)
      const HeadRows hr = head_rows(s, T - n_out - base, n_out);
      head_pass(w, &hr, 1, logits);
      if (head.am_want) head_argmax(w, logits, 0, n_out);
    });
  gattn.chain = false;
  if (head.am_want && !piped) head.am_lg = logits, head.am_rows = n_out;
  // the stream back at the chunk's row 0; the checksum covers the rows the last layer that ran left in it
  const int end_base = rowwin.row_base;
  if (end_base) {
    for (int n = 0; n < nn; ++n) rebase_node(n, -end_base);
    rebase_shared(-end_base);
  }
  if (cks.on && !piped && !split)
    cks.add(ns[0].x_hc + (size_t)end_base * c.hc_mult * c.dim, (size_t)(T - end_base) * c.hc_mult * c.dim);
  for (int l = lo; l <= hi; ++l) {
    const bool win = rp_win(l);
    const uint64_t run = (uint64_t)(win ? rowwin.plan.no[l] : T),
                   kv = (uint64_t)(win ? rowwin.plan.nk[l] - rowwin.plan.no[l] : 0);
    rowwin.fed += (uint64_t)T, rowwin.run += run, rowwin.kv += kv;
    if (rowwin.plan.on) rowwin.plan_fed += (uint64_t)T, rowwin.plan_run += run, rowwin.plan_kv += kv;
  }
  if (rowwin.plan.on) rowwin.plan_rows_in += (uint64_t)T;
  span_advance(pos, T);
}

bool Dsv4Model::Impl::pipe_forward(int T) const {
  // A forward of more than max_chunk rows fits the buffers only as a pipelined pair of halves.
  const int pmin = m->opt_.hooks.pipe_min_rows > 0 ? m->opt_.hooks.pipe_min_rows : GpuAttnSide::kPipeMinRows;
  const int min_rows = std::max(2 * (kDecodeMaxT + 1), std::min(pmin, T_max + 1));
  return pipe_ok() && T >= min_rows && hc.own && lo == 0 &&
         !recording && !m->on_layer && !m->on_layer_mix && !m->layer_input && !m->x_hc_input && !m->pre_mix_input;
}

// A decode / verify step of T rows makes the GPU and the CPUs wait for each other, layer by layer. Its rows as two
// batches interleave as forward_multi's conversations do (forward_split); a row's result does not depend on the rows
// of its step, so the logits are those of the one-batch step.
bool Dsv4Model::Impl::split_forward(int T) const {
  if (T < kStepSplitRows || T > kDecodeMaxT || !gattn.dev || lo != 0 || rowwin.plan.on || m->on_layer ||
      m->on_layer_mix || m->layer_input || m->x_hc_input || m->pre_mix_input || m->on_topk || m->on_route ||
      m->on_gate || m->route_input)
    return false;
  return ns[0].xn2 != nullptr;
}

}  // namespace xeno
