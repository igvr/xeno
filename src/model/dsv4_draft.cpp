// DSV4: the DSpark drafter (dsv4_draft.h): ingesting the main model's hidden rows, drafting a block.
#include "model/dsv4_impl.h"

namespace xeno {

void Dsv4Model::Impl::drafter_ingest(int pos0, int n) {
  if (!n_draft || n <= 0) return;
  const int ntar = (int)c.dspark_target_layers.size();
  // Rows [r0, n) of the ingest, m of them: all n up to mh_rows, else the last mh_rows — the rows before them never
  // reach the ring (its entries are the last W tokens', mh_rows >= W), and a row's projection does not depend on the
  // rows beside it. The rows must be the ones the last forward kept (drafter.mainh: its last mh_rows, from mh_t0).
  // Under a row plan (decoder row windows) the forward kept only the rows the target layers' inputs exist for: the
  // rows before them are not ingested — their ring slots keep older entries until the span's later forwards, whose
  // last `window` rows are always kept, overwrite them (no draft is made inside a span).
  const int r0 = std::max(std::max(0, n - drafter.mh_rows), drafter.mh_planned ? drafter.mh_t0 : 0), m = n - r0;
  if (m <= 0) return;
  XENO_CHECK(r0 >= drafter.mh_t0 && n - drafter.mh_t0 <= drafter.mh_rows,
             "drafter_ingest({}, {}): rows [{}, {}) of the forward, whose main hidden is kept from row {} ({} rows; a "
             "forward of more than {} rows is ingested whole)",
             pos0, n, r0, n, drafter.mh_t0, drafter.mh_rows, drafter.mh_rows);
  DraftIngest g;
  g.conv = conv.cur, g.pos0 = pos0, g.n = n, g.r0 = r0, g.m = m;
  g.mhid = drafter.mainh + (size_t)(r0 - drafter.mh_t0 + drafter.mh_row0) * ntar * c.dim;
  if (n <= kDecodeMaxT) {
    // (the pending ones are other conversations', in the order of their rows: ingest_call reads them by it)
    for (const DraftIngest& p : drafter.ing_pend)
      if (p.conv == g.conv || g.mhid < p.mhid + (size_t)p.m * ntar * c.dim) {
        ingest_flush();
        break;
      }
    drafter.ing_pend.push_back(g);
    return;
  }
  ingest_flush();
  ingest_begin(&g, 1);
  pool.run([&](WorkerCtx& w) { ingest_run(w, (int)drafter.ing_rows.size()); });  // (one call: a prefill chunk's GEMMs)
  ingest_check();
}

// the rows of these ingests (drafter.ing_rows), each with its conversation's states and RoPE rows
void Dsv4Model::Impl::ingest_begin(const DraftIngest* g, int n) {
  const size_t ld = c.dspark_target_layers.size() * (size_t)c.dim;
  drafter.ing_rows.clear();
  for (int k = 0; k < n; ++k) {
    const DraftIngest& q = g[k];
    const bool cur = q.conv == conv.cur;  // (another conversation's state is in conv.all: conv_exchange)
    RopeWindow &rwin = cur ? rope_win : conv.all[q.conv].rope_win,
               &rcomp = cur ? rope_comp : conv.all[q.conv].rope_comp;
    rope_ensure(rwin, rcomp, q.pos0, q.n);
    LayerState* st = cur ? &S[c.n_layers] : conv.all[q.conv].S.data();
    for (int i = 0; i < q.m; ++i)
      drafter.ing_rows.push_back(
          {q.mhid + (size_t)i * ld, q.pos0 + q.r0 + i, q.r0 + i >= q.n - c.window, st, &rwin, &rcomp});
  }
}

void Dsv4Model::Impl::ingest_run(WorkerCtx& w, int per, bool i8_after) {
  const int n = (int)drafter.ing_rows.size();
  for (int b = 0; b < n; b += per)
    ingest_call(w, drafter.ing_rows.data() + b, std::min(per, n - b), i8_after && b + per >= n);
}

// Every worker: m rows of ingests. No barrier at the end (the other nodes' last ring copies: a next call's first write
// of replica 0 comes behind barriers they take part in). The projections read the activations g_q8_hp selects,
// wherever the ingest is made; i8_after (a draft job's ingest): worker 0 turns g_q8_hp off behind the last
// projection's barrier — nothing reads it before the next barrier, every later reader (the draft's blocks) sees it off.
void Dsv4Model::Impl::ingest_call(WorkerCtx& w, const DraftIngestRow* r, int m, bool i8_after) {
  ZoneScopedN("drafter ingest");
  const int ntar = (int)c.dspark_target_layers.size();
  const int D = c.head_dim, R = c.rope_dim, W = c.window;
  NodeScratch& s = ns[w.node];
  // main_x = main_norm(main_proj(main_hidden)); row t of these buffers = r[t]. prep, with rows that need not follow
  // each other in drafter.mainh (a conversation's rejected drafts lie between; ascending, so r[t].mh is not before
  // row t)
  {
    const int64_t ld = (int64_t)ntar * c.dim;
    int b, e;
    node_split(w, prep_items(m, s.act_mh.Kp), b, e);
    for_item_cols(b, e, s.act_mh.Kp, [&](int t, int64_t c0, int64_t c1) {
      act_prepare_cols(s.act_mh, r[t].mh - (size_t)t * ld, ld, drafter.f_mh.begin(), drafter.f_mh.n, t, t + 1, c0, c1,
                       m);
    });
    prep_done(w, s.act_mh, r[0].mh, ld, m, drafter.f_mh, b < e);
  }
  w.barrier_node();
  colpar(w, drafter.main_proj, s.act_mh, bufs.out, c.dim);
  w.barrier_all();
  norm_prep(w, s.act_x, bufs.out, drafter.main_norm[w.node], s.xn, c.dim, m, drafter.f_mx);
  w.barrier_node();
  for (int d = 0; d < n_draft; ++d) {
    LayerW& lw = L[c.n_layers + d];
    colpar(w, lw.wkv, s.act_x, bufs.kv, D);
    w.barrier_all();
    if (i8_after && d + 1 == n_draft && w.tid == 0) g_q8_hp = false;
    {  // kv_norm + RoPE + window entry (model.py DSparkAttention's main_kv) of the tokens that stay in the ring — an
       // ingest's last W (an earlier one's slot is taken by the token W later) — split over all workers
      int b, e;
      w.split(m, b, e);
      for (int t = b; t < e; ++t) {
        if (!r[t].ring) continue;
        float* kv = bufs.kv + (size_t)t * D;
        rmsnorm(kv, lw.kv_norm[w.node], kv, D, c.norm_eps);
        rope_interleaved(kv + D - R, (lw.ratio ? r[t].comp : r[t].win)->at(r[t].pos), R, false);
        kv_finish(kv, r[t].st[d].win[0] + (size_t)(r[t].pos % W) * kKvEntryBytes);
      }
    }
    w.barrier_all();
    // the other nodes copy the new entries into their replicas (nothing writes replica 0 before the next ingest)
    if (w.ltid == 0 && w.node > 0)
      for (int t = 0; t < m; ++t) {
        if (!r[t].ring) continue;
        const LayerState& st = r[t].st[d];
        const size_t o = (size_t)(r[t].pos % W) * kKvEntryBytes;
        memcpy(st.win[w.node] + o, st.win[0] + o, kKvEntryBytes);
      }
  }
}

DraftResult Dsv4Model::Impl::draft(int32_t tok, int pos, float temperature, uint64_t seed,
                                   const std::function<bool(float)>* early, std::vector<float>* dist_reuse,
                                   const std::function<bool(float)>* more) {
  ZoneScopedN("draft");
  DraftResult r;
  if (!n_draft) return r;
  engram_hint(tok, pos + 1);
  const int B = c.dspark_block, Dm = c.dim;
  const bool early_ask = early && *early && drafter.conf;
  const bool more_ask = more && *more && drafter.conf && temperature <= 0.f;
  std::vector<int32_t> ids(B, c.dspark_noise_token);
  ids[0] = tok;
  // One pool job for the whole call (the Markov loop in the pool): the pending ingests, the blocks, the early
  // decision on worker 0 (the caller's thread), the head pass and the Markov loop, a global barrier between the
  // phases that read other workers' rows instead of a job's end and the next dispatch.
  const bool ingests = !drafter.ing_pend.empty();
  // The blocks read int8 activations where the model reads int16 ones; an ingest keeps the model's wherever it is
  // made — the job's own turns them off behind it (ingest_call i8_after), not here
  struct Int8Acts {  // (the pool runs nothing else while a draft is made)
    const bool on, was;
    Int8Acts(bool o, bool now) : on(o), was(g_q8_hp) {
      if (on && now) g_q8_hp = false;
    }
    ~Int8Acts() {
      if (on) g_q8_hp = was;
    }
  } int8_acts(drafter.i8, !ingests);
  drafter.pos = pos;
  rope_ensure(pos + 1, B);  // (this conversation's ingest behind it: a step's rows, beside the draft's)
  if (ingests) ingest_begin(drafter.ing_pend.data(), (int)drafter.ing_pend.size());
  drafter.ing_pend.clear();
  hc_stream_mode(B);
  // Markov head: sequential refinement of each position's logits by the previous draft token. Per position every
  // thread computes its vocabulary rows of the bias (column-parallel markov_w2), adds them to its rows of the logits
  // and takes part in the argmax / softmax draw (vocab_par.h).
  const int V = c.vocab, MR = c.dspark_markov_rank;
  std::mt19937_64 rng(seed ? seed : 0x9e3779b97f4a7c15ull);
  std::uniform_real_distribution<double> u(0, 1);
  r.n = B;
  r.tokens.assign(B, 0);
  r.probs.assign(B, 1.f);
  r.confidence.assign(B, 0.f);
  std::vector<double> draws(B, 0.0);
  if (temperature > 0.f) {
    for (int i = 0; i < B; ++i) draws[i] = u(rng);  // one uniform per position, in order
    if (dist_reuse) r.dist.swap(*dist_reuse);  // the caller's buffer: sized already after the first call (every entry
    r.dist.resize((size_t)B * V);              // is written below: each thread its vocabulary rows of each position)
    r.dist_tot.assign(B, 1.0);
  }
  if (m->draft_keep_logits) r.logits.resize((size_t)B * V);
  // markov_w1 rows (node slices covering the vocabulary: drafter_check)
  auto w1_row = [&](int32_t t) -> const uint16_t* {
    for (const MarkovW1Slice& p : drafter.w1)
      if (t >= p.r0 && t < p.r1) return p.p + (size_t)(t - p.r0) * MR;
    XENO_CHECK(false, "markov token {} outside the vocabulary", t);
    return nullptr;
  };
  // the first draft's confidence, exactly as the Markov loop computes it for position 0 (proj · [x_0, W1[tok]])
  auto first_conf = [&] {
    const uint16_t* row = w1_row(tok);
    std::vector<float> emb0(MR);
    for (int k = 0; k < MR; ++k) emb0[k] = bf16_to_f32(row[k]);
    return dot_f32(drafter.conf[0], drafter.dx, Dm) + dot_f32(drafter.conf[0] + Dm, emb0.data(), MR);
  };
  int made =
      B;  // the drafts the call makes (fewer: `more` ended it; worker 0's, read behind a position's last barrier)
  auto markov = [&](WorkerCtx& w) {
    ZoneScopedN("draft markov");
    thread_local std::vector<uint8_t> scr;
    if (scr.size() < act_scratch_bytes(1, MR) + 64) scr.resize(act_scratch_bytes(1, MR) + 64);
    Act a;
    act_bind(a, (void*)(((uintptr_t)scr.data() + 63) & ~uintptr_t(63)), 1, MR);
    thread_local std::vector<float> emb;  // (every element written before it is read)
    if ((int)emb.size() < MR) emb.resize(MR);
    int32_t prev = tok;  // identical on every thread: the pick is computed redundantly from the shared slots
    for (int i = 0; i < B; ++i) {
      const uint16_t* row = w1_row(prev);
      for (int k = 0; k < MR; ++k) emb[k] = bf16_to_f32(row[k]);
      act_prepare(a, emb.data(), MR, drafter.markov_fmt);  // BF16 (bf16 rows kept exact): fp32 activations, as model.py
      colpar(w, drafter.markov_w2, a, drafter.bias, V, false,
             true);  // this thread's (static) rows of bias = markov_w2 · emb
      int64_t r0, r1;
      colpar_rows(w, drafter.markov_w2, r0, r1);
      float* lg = drafter.logits + (size_t)i * V;
      if (r1 > r0) {
        axpy(1.f, drafter.bias + r0, lg + r0, (int)(r1 - r0));
        if (m->draft_keep_logits) memcpy(r.logits.data() + (size_t)i * V + r0, lg + r0, (size_t)(r1 - r0) * 4);
      }
      drafter.vpar.local_max(w, lg, r0, r1);
      w.barrier_all();
      float mx;
      int32_t pick = drafter.vpar.global_argmax(&mx);
      float q = 1.f;
      if (temperature > 0.f) {
        float* di = r.dist.data() + (size_t)i * V;
        drafter.vpar.local_exp_to(w, lg, di, mx, 1.f / temperature);  // the weights straight into the row
        w.barrier_all();
        const double tot = drafter.vpar.total();
        pick = drafter.vpar.draw(di, draws[i] * tot);
        q = (float)((double)di[pick] / tot);
        if (w.tid == 0) r.dist_tot[i] = tot;
      }
      if (w.tid == 0) {
        // confidence = proj · [x_i, emb_i]
        float conf = 0;
        if (drafter.conf)
          conf = dot_f32(drafter.conf[w.node], drafter.dx + (size_t)i * Dm, Dm) +
                 dot_f32(drafter.conf[w.node] + Dm, emb.data(), MR);
        r.tokens[i] = pick;
        r.probs[i] = q;
        r.confidence[i] = conf;
        if (more_ask && i + 1 < B && !(*more)(conf)) made = i + 1;
      }
      prev = pick;
      w.barrier_all();  // slots and drafter.bias are reused by the next position
      if (more_ask && made <= i + 1) break;
    }
  };
  bool stop_early = false;
  pool.run([&](WorkerCtx& w) {
    NodeScratch& s = ns[w.node];
    // the pending ingests: no barrier behind them — the blocks' first global barrier (behind hc_partial, which reads
    // nothing they write) comes before their attention reads a ring; ring replica 0 is complete behind their last one
    if (ingests) {
      ingest_run(w, ingest_step_rows(), int8_acts.on);
      if (w.tid == 0) ingest_check();
    }
    embed_tokens(w, ids.data(), B, nullptr);
    hc_carry_init(w, B, nullptr);  // forward_spec: make_identity_pre_mix, chained through the stages
    w.barrier_node();
    // the stages follow each other directly: each makes the next one's pre-mix
    {
      ZoneScopedN("draft blocks");
      for (int d = 0; d < n_draft; ++d) run_layer(w, c.n_layers + d, pos + 1, B, d > 0, d + 1 < n_draft);
      run_layer_end(w);
    }
    const ColLinear& dh = head.q8.present ? head.q8 : head.w;  // drafts are verified: the int8 copy serves them
    colpar_hint(w, dh);
    hc_head_norm(w, 0, B, drafter.norm[w.node], drafter.dx);
    w.barrier_node();
    if (early_ask) {
      if (w.tid == 0) stop_early = !(*early)(first_conf());  // (drafter.dx: node 0's rows, complete behind its barrier)
      w.barrier_all();
      if (stop_early) return;
    }
    {
      ZoneScopedN("draft head");
      prep(w, s.act_x, s.xn, Dm, B, {head.q8.present ? WFmt::Q8B : head_fmt()});
      w.barrier_node();
      colpar(w, dh, s.act_x, drafter.logits, c.vocab);
    }
    w.barrier_all();  // the Markov loop takes other rows of the logits than the head pass wrote on this thread
    markov(w);
  });
  auto ended_early = [&] {
    drafter.pos = -1;
    if (temperature > 0.f && dist_reuse) r.dist.swap(*dist_reuse);  // the caller's buffer back, unused
    return DraftResult{};                                           // n = 0: no drafts
  };
  drafter.pos = -1;
  if (stop_early) return ended_early();
  if (made < B) {
    r.n = made;
    r.tokens.resize(made), r.probs.resize(made), r.confidence.resize(made);
    if (m->draft_keep_logits) r.logits.resize((size_t)made * V);
  }
  return r;
}

// the pending ingests, before anything that reads or writes what they touch
void Dsv4Model::Impl::ingest_flush() {
  if (drafter.ing_pend.empty()) return;
  ZoneScopedN("drafter ingest (pending)");
  ingest_begin(drafter.ing_pend.data(), (int)drafter.ing_pend.size());
  drafter.ing_pend.clear();
  pool.run([&](WorkerCtx& w) { ingest_run(w, ingest_step_rows()); });
  ingest_check();
}

void Dsv4Model::Impl::ingest_check() {
  if (!cks.on) return;
  for (size_t i = 0; i < drafter.ing_rows.size(); ++i) {
    if (i && drafter.ing_rows[i].st == drafter.ing_rows[i - 1].st) continue;  // (the next row of the same ingest)
    for (int d = 0; d < n_draft; ++d)
      cks.add_drafter(drafter.ing_rows[i].st[d].win[0], (size_t)c.window * kKvEntryBytes);
    ++cks.dn;
  }
}

// The drafter's tensors, checked once at load: a missing one would be a null norm weight or a colpar that silently
// skips (absent ColLinear) — wrong drafts with no error. Stage 0 alone owns main_proj / main_norm, the last stage
// alone norm / Markov head / confidence head (DSparkBlock.__init__).
void Dsv4Model::Impl::drafter_check(const std::string& last) {
  const int Dm = c.dim, MR = c.dspark_markov_rank, V = c.vocab, ntar = (int)c.dspark_target_layers.size();
  // model.py concatenates the target layers' hidden rows in layer order (Transformer.forward appends while walking the
  // layers) and main_proj's columns follow it; the engine's slot is the list index (target_slot): equal when ascending
  XENO_CHECK(ntar > 0, "DSpark: the config has no dspark_target_layer_ids");
  for (int i = 0; i < ntar; ++i)
    XENO_CHECK(c.dspark_target_layers[i] >= 0 && c.dspark_target_layers[i] < c.n_layers &&
                   (i == 0 || c.dspark_target_layers[i] > c.dspark_target_layers[i - 1]),
               "DSpark: dspark_target_layer_ids must be ascending main layers (entry {} = {})", i,
               c.dspark_target_layers[i]);
  auto f32_elems = [&](const std::string& n) -> int64_t {  // replicated fp32 tensor: element count, -1 absent
    if (!pack.has(n)) return -1;
    const PackTensorInfo& ti = pack.info(n);
    if (ti.packed || ti.dtype != "f32") return -2;
    int64_t e = 1;
    for (int64_t s : ti.shape) e *= s;
    return e;
  };
  auto bf16_act = [&](const ColLinear& cl, const char* what, int d) {  // main hidden / main_x: f_mh / f_mx's kinds
    for (const PackedMat& pm : cl.part)
      XENO_CHECK(pm.N == 0 || pm.fmt == WFmt::E8S || pm.fmt == WFmt::Q8B || pm.fmt == WFmt::Q5K || pm.fmt == WFmt::Q6K,
                 "DSpark d{}.{}: format {} (an FP8 E8S matrix or a GGUF Q8_0 / Q5_K / Q6_K one expected)", d, what,
                 wfmt_name(pm.fmt));
  };
  XENO_CHECK(drafter.main_proj.present && drafter.main_proj.N == Dm && drafter.main_proj.K == (int64_t)ntar * Dm,
             "DSpark d0.main_proj: {} [{}][{}], expected [{}][{}]", drafter.main_proj.present ? "" : "missing,",
             (long long)drafter.main_proj.N, (long long)drafter.main_proj.K, Dm, ntar * Dm);
  bf16_act(drafter.main_proj, "main_proj", 0);
  for (int d = 0; d < n_draft; ++d) bf16_act(L[c.n_layers + d].wkv, "attn.wkv", d);  // drafter_ingest: wkv(main_x)
  // (the ingest runs inside and outside draft(): the lists keep the kinds of either setting apart)
  drafter.f_mh = Fmts::of({}, {&drafter.main_proj});
  for (int d = 0; d < n_draft; ++d) drafter.f_mx = Fmts::of(drafter.f_mx, {&L[c.n_layers + d].wkv});
  XENO_CHECK(f32_elems("d0.main_norm") == Dm, "DSpark d0.main_norm: {} elements, expected {}",
             (long long)f32_elems("d0.main_norm"), Dm);
  XENO_CHECK(f32_elems(last + "norm") == Dm, "DSpark {}norm: {} elements, expected {}", last,
             (long long)f32_elems(last + "norm"), Dm);
  // the confidence head (DraftResult::confidence)
  const int64_t ce = f32_elems(last + "confidence_head.proj");
  XENO_CHECK(ce == Dm + MR, "DSpark {}confidence_head.proj: {} elements, expected {} (dim + markov rank)", last,
             (long long)ce, Dm + MR);
  XENO_CHECK(drafter.markov_w2.present && drafter.markov_w2.N == V && drafter.markov_w2.K == MR,
             "DSpark {}markov_head.markov_w2 (DSV4.1: markov_head.head): {} [{}][{}], expected [{}][{}]", last,
             drafter.markov_w2.present ? "" : "missing,", (long long)drafter.markov_w2.N,
             (long long)drafter.markov_w2.K, V, MR);
  bool fmt_set = false;
  for (const PackedMat& pm : drafter.markov_w2.part) {
    if (pm.N == 0) continue;
    XENO_CHECK(!fmt_set || pm.fmt == drafter.markov_fmt, "DSpark markov_w2: node slices in {} and {}",
               wfmt_name(drafter.markov_fmt), wfmt_name(pm.fmt));
    drafter.markov_fmt = pm.fmt, fmt_set = true;
  }
  const std::string w1 = last + "markov_head.markov_w1";
  drafter.w1.clear();
  for (int n = 0; n < nn; ++n) {
    if (!pack.has(w1, n)) continue;
    const PackTensorInfo& ti = pack.info(w1, n);
    const int64_t r0 = ti.meta.get_int("row0", -1), r1 = ti.meta.get_int("row1", -1);
    XENO_CHECK(
        !ti.packed && ti.dtype == "bf16" && ti.shape.size() == 2 && ti.shape[1] == MR && r0 >= 0 &&
            r1 - r0 == ti.shape[0],
        "DSpark {} node {}: {} {}, rows {}-{} (expected raw bf16 [rows][{}])", w1, n, ti.dtype,
        ti.shape.size() == 2 ? fmt::format("[{}][{}]", (long long)ti.shape[0], (long long)ti.shape[1]).c_str() : "?",
        (long long)r0, (long long)r1, MR);
    if (r1 > r0) drafter.w1.push_back({r0, r1, pack.raw_as<uint16_t>(w1, n)});
  }
  std::sort(drafter.w1.begin(), drafter.w1.end(),
            [](const MarkovW1Slice& a, const MarkovW1Slice& b) { return a.r0 < b.r0; });
  int64_t next = 0;
  for (const MarkovW1Slice& s : drafter.w1) {
    XENO_CHECK(s.r0 == next, "DSpark {}: rows {}-{} follow row {}", w1, (long long)s.r0, (long long)s.r1,
               (long long)next);
    next = s.r1;
  }
  XENO_CHECK(next == V, "DSpark {}: rows 0-{} of {} (vocab)", w1, (long long)next, V);
  // stage 0 alone owns main_proj / main_norm, the last stage alone norm / Markov head / confidence head
  auto any = [&](const std::string& n) {
    for (int k = -1; k < nn; ++k)
      if (pack.has(n, k < 0 ? kSegCommon : k)) return true;
    return false;
  };
  for (int d = 0; d < n_draft; ++d) {
    const std::string p = "d" + std::to_string(d) + ".";
    for (const char* t : {"main_proj", "main_norm"})
      XENO_CHECK(any(p + t) == (d == 0), "DSV4.1 DSpark {}{}: {} on stage {} of {}", p, t,
                 d == 0 ? "missing" : "present", d, n_draft);
    for (const char* t : {"norm", "markov_head.markov_w1", "markov_head.markov_w2", "confidence_head.proj"})
      XENO_CHECK(any(p + t) == (d == n_draft - 1), "DSV4.1 DSpark {}{}: {} on stage {} of {}", p, t,
                 d == n_draft - 1 ? "missing" : "present", d, n_draft);
  }
}

}  // namespace xeno
