// DSV4: GPU attention calls (dsv4_gpu_attn.h) and the CPUs' share of their o path.
#include "model/dsv4_impl.h"

namespace xeno {

// the o groups the CPUs compute: a pack with per-group wo_a slices and the CPUs' columns of wo_b on every layer
int Dsv4Model::Impl::o_cpu_wanted() const {
  if (!gattn.want) return 0;
  for (int l : active_layers()) {
    const LayerW& lw = L[l];
    if (!lw.dspark &&
        ((int)lw.wo_a_g.size() != c.o_groups || !(lw.wo_b_c.present || (lw.wo_b.present && !lw.wo_b.gfull.data))))
      return 0;
  }
  return o_cpu_groups(oshare.dev ? oshare.n : kOCpuGroups);
}

// worker 0 enqueues the layer; every worker returns the call's number (gattn_wait's argument)
// (r0: the call's first row in the input and output buffers — forward_multi's conversations share a step's rows)
uint64_t Dsv4Model::Impl::gattn_submit(WorkerCtx& w, int l, int pos, int T, bool kv_only, int r0) {
  if (w.tid == 0) {
    ZoneScopedN("gpu attention submit");
    const Act& a = ax(w);
    float* outs[2];
    int no = 0;
    if (!kv_only) {
      if (out_split())
        for (const HcSock& hs : hc.sock) outs[no++] = hs.out + (size_t)r0 * c.dim;
      else
        outs[no++] = dec_out(w.node) + (size_t)r0 * c.dim;
    }
    const bool bf = a.h && (a.kinds & (1u << (int)ActKind::BF16));
    const void* x = bf ? (const void*)(a.h + (size_t)r0 * a.Kp) : (const void*)(xnp(w) + (size_t)r0 * c.dim);
    gattn.dev->run_layer(l, pos, T, x, bf ? a.Kp : c.dim, bf, kv_only, outs, no, c.dim);
  }
  return ++gattn.cnt[w.tid];
}

// every worker: the call's completion, reading what route_ahead / the barrier hints left meanwhile
void Dsv4Model::Impl::gattn_wait(WorkerCtx& w, int l, int pos, int T, bool kv_only, uint64_t want, bool loads) {
  ZoneScopedN("wait: gpu attention");
  AheadReads* ap = ahead.pf.empty() ? nullptr : &ahead.pf[w.tid];
  if (!gattn.dev->done(want)) amx_release();
  while (!gattn.dev->done(want)) {
    if (ahead_step(ap, loads)) {  // route_ahead's ranges: 16 lines, then look again
      if (!loads) cpu_relax();
    } else if (w.pf_left) {
      w.pf_step(), cpu_relax();  // (what was hinted: the wait is the longest idle time of a step)
    } else {
      wait_cycles(2000);
    }
  }
  if (ap) ap->n = ap->i = 0;  // (what is left the step reads itself)
  std::atomic_thread_fence(std::memory_order_acquire);
  if (!kv_only && m->on_topk && has_indexer(l)) {  // validation hook: the selection rows
    if (w.tid == 0) {
      gattn.topk_sel.resize((size_t)T * max_sel()), gattn.topk_nsel.resize(T);
      gattn.dev->selection(pos, T, gattn.topk_sel.data(), gattn.topk_nsel.data(), max_sel());
      m->on_topk(l, gattn.topk_sel.data(), gattn.topk_nsel.data(), max_sel(), T);
    }
    w.barrier_all();
  }
}

// The matrices of a pack that has them in the device's file only (Dsv4Options::o_share): o_share_slices cuts the
// CPUs' groups into per-node views of the mapped file, o_share_copy copies the views into node memory (o_share_fit).
void Dsv4Model::Impl::o_share_slices() {
  const int G = c.o_groups, oc = o_cpu_groups(oshare.n);
  if (oshare.n <= 0 || !gattn.want || oc <= 0) return;
  // the device's splits of wo_b's K, in chunks: the CPUs' columns have to be whole splits (o_dev_part adds them in
  // the device's order)
  const int nch = (int)((int64_t)G * c.o_lora / kChunk), ks = GpuAttn::gemv_splits(nch * (int)kChunk),
            per = (nch + ks - 1) / ks;
  for (int l : active_layers()) {
    LayerW& lw = L[l];
    if (lw.dspark || !lw.wo_a_g.empty()) continue;
    const PackedMat &fa = lw.wo_a.gfull, &fb = lw.wo_b.gfull;
    if (!fa.data || !fb.data) continue;
    XENO_CHECK(
        (int64_t)(G - oc) * c.o_lora % ((int64_t)per * kChunk) == 0 && oc * (c.o_lora / kChunk) / per <= kDecodeMaxT,
        "o-share {}: the device adds wo_b's columns in splits of {} chunks", oc, per);
    XENO_CHECK(
        fa.fmt == WFmt::E8S && fb.fmt == WFmt::E8S && fa.N == (int64_t)G * c.o_lora && c.o_lora % kPanel == 0 &&
            fb.N % kPanel == 0,
        "o-share: layer {}'s output projections are {} / {} (FP8 ones expected; a GGUF pack: xeno-gguf --o-split)", l,
        wfmt_name(fa.fmt), wfmt_name(fb.fmt));
    lw.wo_a_g.resize(G);
    for (int g = G - oc; g < G; ++g) {
      PackedMat v = fa;
      v.data = fa.panel((int)((int64_t)g * c.o_lora / kPanel));
      v.N = v.Np = c.o_lora;
      v.bytes = fa.panel_bytes() * (size_t)(c.o_lora / kPanel);
      lw.wo_a_g[g] = split_view(v, true);
      for (int64_t& r : lw.wo_a_g[g].row0) r += (int64_t)g * c.o_lora;
    }
    lw.wo_b_c = split_view(fb, true);  // (its columns: o_share_copy)
    layer_lists(lw);
    oshare.dev = true, oshare.dev_splits = oc * (int)(c.o_lora / kChunk) / per;
  }
  if (!oshare.dev)
    spdlog::info("o-share {} not used: the pack has no attention matrices of the device's alone", oshare.n);
}

// what o_share_copy takes of node n's memory
size_t Dsv4Model::Impl::o_share_bytes(int n) const {
  const int G = c.o_groups, oc = o_cpu_groups(oshare.n);
  const int64_t Kb = (int64_t)oc * c.o_lora;
  auto up = [](size_t b) { return (b + 63) / 64 * 64; };
  size_t bytes = 0;
  for (int l : active_layers()) {
    const LayerW& lw = L[l];
    if (lw.dspark || !lw.wo_b_c.present) continue;
    for (int g = G - oc; g < G; ++g) bytes += up(lw.wo_a_g[g].part[n].bytes);
    PackedMat m = lw.wo_b_c.part[n];
    const int nb = m.N ? m.npanels() : 0;
    m.K = m.Kp = Kb;
    bytes += up(m.panel_bytes() * (size_t)nb);
  }
  return bytes;
}

// Behind the fit check: the copies, if every node has the room for them beside what the check counted. A share that
// does not fit is left out (never the cause of a refused load, nor of experts moved to the DDR tier).
void Dsv4Model::Impl::o_share_fit() {
  if (!oshare.dev) return;
  oshare.plan.resize(nn);
  for (int n = 0; n < nn; ++n) oshare.plan[n] = (double)o_share_bytes(n);
  fit_build(false);
  const bool fits = fit.violations().empty();
  const double per_node = oshare.plan[0];
  oshare.plan.clear();
  if (fits) {
    o_share_copy();
  } else {
    spdlog::warn("o-share {} not used: its copies ({} per node) do not fit the nodes' memory beside the model",
                 oshare.n, human_bytes(per_node));
    for (int l : active_layers()) {
      LayerW& lw = L[l];
      if (!lw.wo_b_c.present) continue;
      lw.wo_a_g.clear();
      lw.wo_b_c = ColLinear{};
      layer_lists(lw);
    }
    oshare.dev = false, oshare.dev_splits = 0;
  }
  fit_build(false);
}

void Dsv4Model::Impl::o_share_copy() {
  ZoneScoped;
  const int G = c.o_groups, oc = o_cpu_wanted();
  if (oc <= 0) return;
  const int64_t cb = (int64_t)(G - oc) * c.o_lora, Kb = (int64_t)G * c.o_lora - cb;
  size_t bytes = 0;
  auto take = [&](int n, size_t b) {
    if (n == 0) bytes += b;
    return (uint8_t*)ns[n].arena.alloc(b, 64);
  };
  struct Cp {
    uint8_t* d;
    const uint8_t* s;
    size_t n;
  };
  std::vector<std::vector<Cp>> cps(nn);
  for (int l : active_layers()) {
    LayerW& lw = L[l];
    if (lw.dspark) continue;
    if (lw.wo_b_c.present) {
      for (int g = G - oc; g < G; ++g)
        for (int n = 0; n < nn; ++n) {
          PackedMat& m = lw.wo_a_g[g].part[n];
          if (!m.N) continue;
          uint8_t* d = take(n, m.bytes);
          cps[n].push_back({d, m.data, m.bytes});
          m.data = d;
        }
      lw.wo_b_c.K = Kb;
      for (int n = 0; n < nn; ++n) {
        PackedMat& m = lw.wo_b_c.part[n];
        if (!m.N) continue;
        const PackedMat f = m;  // whole rows; the copy keeps the chunks from bc0 on and their scales
        const int bc0 = (int)(cb / kChunk), np = f.npanels();
        const size_t cbb = wfmt_chunk_bytes(f.fmt);
        m.K = m.Kp = Kb;
        m.bytes = m.panel_bytes() * (size_t)np;
        uint8_t* d = take(n, m.bytes);
        const size_t body = cbb * (size_t)m.nchunks();
        memset(d, 0, m.bytes);
        for (int p = 0; p < np; ++p) {
          const uint8_t* sp = f.panel(p);
          uint8_t* dp = d + m.panel_bytes() * (size_t)p;
          cps[n].push_back({dp, sp + cbb * bc0, body});
          cps[n].push_back({dp + body, sp + cbb * f.nchunks() + (size_t)bc0 * 4, (size_t)m.nchunks() * 4});
        }
        m.data = d;
      }
    }
  }
  pool.run([&](WorkerCtx& w) {
    if (w.ltid == 0)
      for (const Cp& x : cps[w.node]) memcpy(x.d, x.s, x.n);
  });
  if (bytes)
    spdlog::info("GPU attention: the CPUs' share of the output projections: {} per node", human_bytes((double)bytes));
}

// From the o rows of those groups (the call hands them over before its own o path): their wo_a into bufs.ol, then
// wo_b over their columns into oshare.cpart (each node its rows of wo_b). A row's sums do not depend on the other rows.
void Dsv4Model::Impl::o_cpu_part(WorkerCtx& w, int l, int T, uint64_t want, const OShareSplit& os) {
  ZoneScopedN("o share (cpu)");
  LayerW& lw = L[l];
  NodeScratch& s = ns[w.node];
  const int G = c.o_groups, Gg = G - oshare.cpu, D = c.head_dim, KG = c.n_heads / G * D, HD = c.n_heads * D;
  const int64_t OL = (int64_t)G * c.o_lora, cb = (int64_t)Gg * c.o_lora;
  XENO_CHECK(cb % kChunk == 0, "o path: the CPUs' columns of wo_b start at {}", (long long)cb);
  const uint16_t* ob = oshare.obuf[s.set];
  const PackedMat& pb = lw.wo_b.part[w.node];
  const int bc0 = (int)(cb / kChunk), bc1 = pb.N ? pb.nchunks() : 0;
  const int a0 = os.a0, a1 = os.a1, b0 = os.b0, b1 = os.b1;
  // the thread's panels into its L2 while the GPU computes: wo_a's whole, wo_b's chunks [bc0, bc1) and scale tail.
  // Loads, not prefetches: a core drops the prefetches it has no request buffer for, and a waiting thread issues
  // them faster than memory answers.
  struct R {
    const uint8_t* p;
    size_t n;
  };
  R rs[24];
  int nr = 0;
  for (int g = Gg, q = 0; g < G && nr < 12 && q < a1; ++g) {
    const PackedMat& pm = lw.wo_a_g[g].part[w.node];
    const int np = pm.npanels(), p1 = std::min(a1 - q, np);
    const size_t pnb = pm.panel_bytes();
    for (int p = std::max(a0 - q, 0); p < p1 && nr < 12; ++p) rs[nr++] = {pm.data + pnb * (size_t)p, pnb};
    q += np;
  }
  if (pb.N) {
    const size_t cbb = wfmt_chunk_bytes(pb.fmt), pnb = pb.panel_bytes(), body = cbb * (size_t)bc1;
    for (int p = b0; p < b1 && nr < 22; ++p) {
      const uint8_t* pan = pb.data + pnb * (size_t)p;
      rs[nr++] = {pan + cbb * bc0, cbb * (size_t)(bc1 - bc0)};
      if (pnb > body) rs[nr++] = {pan + body, pnb - body};
    }
  }
  int ri = 0;
  size_t off = 0;
  while (!gattn.dev->o_ready(want)) {
    if (ri < nr) {
      const size_t n = std::min<size_t>(rs[ri].n - off, 16 * 64);
      for (size_t o = 0; o < n; o += 64) (void)*(const volatile uint8_t*)(rs[ri].p + off + o);
      if ((off += n) >= rs[ri].n) ++ri, off = 0;
    } else {
      wait_cycles(1000);
    }
  }
  std::atomic_thread_fence(std::memory_order_acquire);
  // the groups' o rows: bf16 -> fp32 [group][T][KG] and their activations, per (group, row, 128 columns). The call's
  // merge has quant-simmed them (o_act_quant): fixed points of fp8_quant_sim (test_hc_ops), nothing to do again
  {
    const Fmts kinds = lw.f_og;
    const int nc = (KG + (int)kPrepCols - 1) / (int)kPrepCols, n = oshare.cpu * T * nc;
    int b, e;
    node_split(w, n, b, e);
    for (int i = b; i < e; ++i) {
      const int gi = i / (T * nc), t = i / nc % T;
      const int64_t c0 = (int64_t)(i % nc) * kPrepCols, c1 = std::min<int64_t>(c0 + kPrepCols, KG);
      const uint16_t* src = ob + (size_t)t * HD + (size_t)(Gg + gi) * KG;
      float* x = s.o_cg + (size_t)gi * T * KG;
      float* dst = x + (size_t)t * KG;
      for (int64_t k = c0; k < c1; k += 16)
        _mm512_storeu_ps(dst + k, _mm512_castsi512_ps(_mm512_slli_epi32(
                                      _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(src + k))), 16)));
      act_prepare_cols(s.act_og[gi], x, KG, kinds.begin(), kinds.n, t, t + 1, c0, c1, T);
    }
    for (int gi = 0; gi < oshare.cpu; ++gi)
      prep_done(w, s.act_og[gi], s.o_cg + (size_t)gi * T * KG, KG, T, kinds, b < e);
  }
  w.barrier_node();
  // wo_a: this thread's panels of the groups
  for (int gr = Gg, q = 0; gr < G; ++gr) {
    const PackedMat& pm = lw.wo_a_g[gr].part[w.node];
    const int np = pm.npanels(), p0 = std::max(a0 - q, 0), p1 = std::min(a1 - q, np);
    if (p1 > p0) gemv(pm, s.act_og[gr - Gg], bufs.ol + lw.wo_a_g[gr].row0[w.node], OL, p0, p1);
    q += np;
  }
  w.barrier_all();
  {  // the CPUs' columns of o_lora (the GPU's hold whatever the step left there)
    const Fmts kinds = lw.f_olc;
    const int64_t nc = (s.act_ol.Kp - cb + kPrepCols - 1) / kPrepCols;
    int b, e;
    node_split(w, (int)(T * nc), b, e);
    for (int i = b; i < e; ++i) {
      const int t = (int)(i / nc);
      const int64_t c0 = cb + i % nc * kPrepCols, c1 = std::min<int64_t>(c0 + kPrepCols, s.act_ol.Kp);
      act_prepare_cols(s.act_ol, bufs.ol, OL, kinds.begin(), kinds.n, t, t + 1, c0, c1, T);
    }
    prep_done(w, s.act_ol, bufs.ol, OL, T, kinds, b < e);
  }
  w.barrier_node();
  if (b1 > b0) gemv(pb, s.act_ol, oshare.cpart + lw.wo_b.row0[w.node], c.dim, b0, b1, false, bc0, bc1);
}

// The share of a pack whose matrices are the device's (o_dev), in a one-row step: the device's sums of these groups
// and columns repeated bit for bit (kernels/cpu/gemv_dev.h), so the row's result is the one the device alone gives —
// in a step of more rows, which it computes alone. wo_a of the groups from their o rows, rounded to bf16 into bufs.ol
// as the device's reduce rounds them; then wo_b's splits of their columns, each into its own row of oshare.cpart (o_add
// adds them behind the device's partial sum, in the reduce's order).
void Dsv4Model::Impl::o_dev_part(WorkerCtx& w, int l, uint64_t want, const OShareSplit& os) {
  ZoneScopedN("o share (device sums)");
  LayerW& lw = L[l];
  NodeScratch& s = ns[w.node];
  const int G = c.o_groups, Gg = G - oshare.cpu, KG = c.n_heads / G * c.head_dim;
  const int64_t OL = (int64_t)G * c.o_lora, cb = (int64_t)Gg * c.o_lora;
  const uint16_t* ob = oshare.obuf[s.set];
  const PackedMat& pb = lw.wo_b_c.part[w.node];
  const int a0 = os.a0, a1 = os.a1, b0 = os.b0, b1 = os.b1;
  // what the thread will read into its L2 while the GPU computes (loads: o_cpu_part), then the experts' ranges
  struct Rg {
    const uint8_t* p;
    size_t n;
  };
  Rg rs[24];
  int nr = 0;
  for (int g = Gg, q = 0; g < G && nr < 12 && q < a1; ++g) {
    const PackedMat& pm = lw.wo_a_g[g].part[w.node];
    const int np = pm.npanels(), p1 = std::min(a1 - q, np);
    const size_t pnb = pm.panel_bytes();
    for (int p = std::max(a0 - q, 0); p < p1 && nr < 12; ++p) rs[nr++] = {pm.data + pnb * (size_t)p, pnb};
    q += np;
  }
  if (pb.N && b1 > b0) rs[nr++] = {pb.data + pb.panel_bytes() * (size_t)b0, pb.panel_bytes() * (size_t)(b1 - b0)};
  AheadReads* ap = ahead.pf.empty() ? nullptr : &ahead.pf[w.tid];
  int ri = 0;
  size_t off = 0;
  auto wait_read = [&](auto&& ready) {
    while (!ready()) {
      if (ri < nr) {
        const size_t n = std::min<size_t>(rs[ri].n - off, 16 * 64);
        for (size_t o = 0; o < n; o += 64) (void)*(const volatile uint8_t*)(rs[ri].p + off + o);
        if ((off += n) >= rs[ri].n) ++ri, off = 0;
      } else if (!ahead_step(ap, true)) {
        wait_cycles(1000);
      }
    }
    std::atomic_thread_fence(std::memory_order_acquire);
  };
  wait_read([&] { return gattn.dev->o_ready(want); });
  float* x = s.o_cg + (size_t)w.ltid * oshare.dev_xn;  // a row in fp32 (bf16 values)
  // wo_a: this thread's panels of the groups, from the group's o row
  for (int gr = Gg, q = 0; gr < G; ++gr) {
    const PackedMat& pm = lw.wo_a_g[gr].part[w.node];
    const int np = pm.npanels(), p0 = std::max(a0 - q, 0), p1 = std::min(a1 - q, np);
    if (p1 > p0) {
      const int nch = pm.nchunks(), ks = GpuAttn::gemv_splits((int)pm.K);
      bf16_to_ps(ob + (size_t)gr * KG, x, KG);
      for (int p = p0; p < p1; ++p) {
        const __m512 y = e8s_gemv_dev(pm.panel(p), nch, ks, x);
        _mm512_storeu_ps(bufs.ol + lw.wo_a_g[gr].row0[w.node] + p * 16, bf16_rne_ps(y));
      }
    }
    q += np;
  }
  // (what the thread has not read yet: hinted from the barrier)
  for (int i = ri; i < nr; ++i)
    i == ri ? w.prefetch_hint(rs[i].p + off, rs[i].n - off) : w.prefetch_hint_add(rs[i].p, rs[i].n);
  w.barrier_all();
  w.prefetch_clear();
  // wo_b: the splits of the groups' columns, from the thread's copy of the groups' rounded rows (other nodes' lines)
  if (b1 > b0) {
    const int nch = pb.nchunks(), per = nch / oshare.dev_splits;
    memcpy(x, bufs.ol + cb, (size_t)(OL - cb) * 4);
    for (int p = b0; p < b1; ++p)
      for (int i = 0; i < oshare.dev_splits; ++i)
        _mm512_storeu_ps(oshare.cpart + (size_t)i * c.dim + lw.wo_b_c.row0[w.node] + p * 16,
                         e8s_dot_dev(pb.panel(p), nch, i * per, (i + 1) * per, x + (size_t)i * per * kChunk));
  }
}

// a GPU attention call's completion and the sub-layer's tail: the residual update with its output rows, the FFN's
// input, the FFN
void Dsv4Model::Impl::gattn_finish(WorkerCtx& w, int l, int pos, int T, uint64_t want, bool fuse, bool pre_out) {
  LayerW& lw = L[l];
  MoeCpuArgs ma;  // the layer-step's, for the routing ahead and the FFN
  moe_args(w, l, T, ma);
  {
    if (route_ahead_on(l, T)) route_ahead(w, l, T, ma);
    const bool osh = o_shared(w, l, T);
    const OShareSplit os = osh ? o_share(w, lw) : OShareSplit{};
    if (osh) oshare.dev ? o_dev_part(w, l, want, os) : o_cpu_part(w, l, T, want, os);
    // the FFN mix weights this thread reads next and the gate's panels are read while the GPU computes, not in the
    // barrier after (behind route_ahead's ranges)
    w.prefetch_hint(nullptr, 0);  // a new set
    if (const HcSplit& h = hc_split(w); !hc.own) {
      const PackedMat& pm = lw.hc_ffn_fn[w.node];
      const size_t cb = wfmt_chunk_bytes(pm.fmt);
      for (int p = 0; p < pm.npanels(); ++p) w.prefetch_hint_add(pm.panel(p) + cb * h.qb, cb * (h.qe - h.qb));
    }
    colpar_hint(w, lw.gate, false, true, T);
    gattn_wait(w, l, pos, T, false, want, osh && oshare.dev);
    if (osh) o_add(w, l, T, os);
    w.barrier_all();
    hc_post(w, out_buf(w), T, nullptr, fuse || hc.own);  // (owned by token: hc_pre_own below takes the same rows)
    if (!hc.own) hc_partial(w, lw.hc_ffn_fn, T);
    if (w.tid == 0 && !tiers.node.empty()) tiers.node[0]->sync_flags();
    if (!hc.own) hc_in_barrier(w, T, fuse, false);
    const Fmts ffn_f = ffn_fmts(lw, T);
    // the FFN's mixes are read by its residual update only: made inside the FFN, by a thread that waits for the
    // routing there (moe), instead of here by the thread that routes
    const bool mix_late = fuse && !hc.own && moe_flow_step(T) && w.lthreads > 1;
    if (hc.own)
      hc_pre_own(w, lw.hc_ffn_fn, lw.hc_ffn_base[w.node], lw.hc_ffn_scale[w.node], lw.ffn_norm[w.node], T, ffn_f, -1,
                 -1, false, true);
    else
      hc_finish(w, lw.hc_ffn_base[w.node], lw.hc_ffn_scale[w.node], lw.ffn_norm[w.node], T, ffn_f, fuse, !mix_late);
    run_ffn(w, l, pos, T, false, pre_out, mix_late, &ma);
  }
}

}  // namespace xeno
