// DSV4: Engram (dsv4_engram.h): setup, the rows of a layer and their gated add to the residual stream.
#include "model/dsv4_impl.h"

namespace xeno {

// ---- DSV4.1 Engram
// After load_weights: which Engram layers this range runs, their wkv format and width (every slice the same format:
// one activation representation per node serves both layers).
void Dsv4Model::Impl::engram_layers() {
  for (int l = lo; l <= hi; ++l) {
    const LayerW& lw = L[l];
    if (!lw.engram) continue;
    const int li = c.engram_index(l);
    XENO_CHECK(li >= 0 && li < 32, "Engram layer {}: index {}", l, li);
    bool first = true;
    for (int n = 0; n < nn; ++n) {
      const PackedMat& pm = lw.e_wkv.part[n];
      if (!pm.data || pm.N == 0) continue;
      XENO_CHECK((first && !eng.mask) || pm.fmt == eng.fmt,
                 "Engram wkv slices in {} and {}: one activation format per node", wfmt_name(pm.fmt),
                 wfmt_name(eng.fmt));
      eng.fmt = pm.fmt;
      first = false;
    }
    XENO_CHECK(!first, "Engram layer {}: wkv has no node slice", l);
    XENO_CHECK(lw.e_wkv.K % 256 == 0 && (!eng.K || eng.K == lw.e_wkv.K), "Engram layer {}: wkv input {}", l,
               (long long)lw.e_wkv.K);
    XENO_CHECK(c.dim % 16 == 0, "Engram gate: dim {} in 16-lane steps", c.dim);
    eng.K = lw.e_wkv.K;
    eng.mask |= 1u << li;
  }
}

// After alloc_buffers: the sidecar metadata (the tokenizer-derived token map + hash multipliers), the row reader over
// the pack's tables (config engram_tables) and the hasher. A DSV4.1 pack without them is fatal: the block would
// silently lose its n-gram memory.
void Dsv4Model::Impl::engram_setup(const Dsv4Options& o) {
  ZoneScoped;
  if (!eng.mask) {
    if (!o.engram_meta.empty())
      spdlog::warn("Engram metadata {} not used: no Engram layer in the layer range", o.engram_meta);
    return;
  }
  std::string mp = o.engram_meta;
  if (mp.empty()) mp = pack.dir() + "/engram_meta.bin";
  XENO_CHECK(
      file_exists(mp),
      "DSV4.1 Engram: {} is missing. It holds the tokenizer's compressed token map and the hash multipliers (from "
      "the checkpoint's engram.py), which xeno-convert cannot derive; put it in the pack directory or point "
      "--engram-meta / Dsv4Options::engram_meta at a copy",
      mp);
  eng.meta = std::make_unique<EngramMeta>(EngramMeta::load(mp));
  eng.meta->check(c);
  for (int l = lo; l <= hi; ++l)
    if (L[l].engram)
      XENO_CHECK(
          eng.meta->layer_index(l) == c.engram_index(l) && (int64_t)eng.meta->n_cols() * eng.meta->head_dim == eng.K,
          "Engram layer {}: metadata index {} (config {}), {} columns x {} vs wkv input {}", l,
          eng.meta->layer_index(l), c.engram_index(l), eng.meta->n_cols(), eng.meta->head_dim, (long long)eng.K);
  // Row cache: direct-mapped raw rows per table in DDR (interleaved: every node's workers read the batch's rows).
  EngramRows::Options ro;
  ro.cache_rows = o.engram_cache_rows;
  ro.queue_depth = EngramState::kQueueDepth;
  ro.inline_small = false;
  ro.alloc_fn = ddr_bound_alloc;  // bound per DDR node, populated + pinned (platform/numa.h)
  ro.free_fn = ddr_bound_free;
  ro.layers = eng.mask;  // a sub-range opens / caches / reads only its Engram layers' tables
  const std::vector<EngramTableDesc> etabs =
      EngramRows::tables_from_config(pack.config()["engram_tables"], pack.dir(), *eng.meta, eng.mask);
  eng.cache_bytes = 0;  // the row caches of the range's tables (DDR: the fit check counts them)
  for (int li = 0; li < eng.meta->n_layers; ++li)
    if (eng.mask >> c.engram_index(eng.meta->layer_ids[li]) & 1) eng.cache_bytes += ro.cache_rows * etabs[li].row_bytes;
  // The I/O thread sleeps in the kernel between completions. It goes on an SMT sibling, never a worker's own core, on
  // the node of the tables' drives (file_numa_node: their PCIe root), so doorbells and completions stay off UPI: that
  // node's last worker's sibling, or the one before it on node 0, whose last sibling the GPU driver thread takes.
  // Drives of unknown or mixed nodes: node 1's last sibling (node 0's on one node). Without SMT it is left unpinned
  // (it takes worker time slices; the exit counters report its CPU time and involuntary context switches).
  {
    std::set<int> dev_os;
    for (const EngramTableDesc& d : etabs)
      if (!d.path.empty()) dev_os.insert(file_numa_node(d.path));
    const int dev_node = dev_os.size() == 1 ? pool.topo().node_of_os(*dev_os.begin()) : -1;
    // housekeeping CPUs set: on them (unpin_thread), with the drives' completion interrupts (cpu-guard.sh)
    const bool hk = !housekeeping_cpus().empty();
    int cpu = hk              ? -1
              : dev_node >= 0 ? pool.aux_cpu(dev_node, dev_node == 0 ? 1 : 0)
                              : pool.aux_cpu(pool.nnodes() > 1 ? 1 : 0);
    spdlog::info("Engram I/O thread: {} (tables' drives on kernel node {}, xeno node {})",
                 cpu >= 0 ? fmt::format("CPU {}", cpu).c_str()
                 : hk     ? "housekeeping CPUs"
                          : "unpinned",
                 dev_os.size() == 1 ? std::to_string(*dev_os.begin()).c_str() : "mixed", dev_node);
    if (cpu < 0 && !hk) spdlog::warn("Engram I/O thread unpinned (no SMT sibling free): it shares the workers' cores");
    ro.io_init = [cpu] { cpu >= 0 ? pin_thread_to_cpu(cpu) : unpin_thread(); };
  }
  eng.rows = std::make_unique<EngramRows>(*eng.meta, etabs, f_max, ro);
  eng.buf_bytes = eng.rows->buffer_bytes();
  eng.cache_bytes += eng.rows->batch_bytes();  // the batch slots' rows: with the row caches (alloc_fn)
  // rewind depth = the largest forward: a rejected verification chunk is forgotten (rollback); snapshots, parked
  // conversations and reset carry / clear the look-back themselves
  eng.hash = std::make_unique<EngramHasher>(*eng.meta, f_max);
  eng.look = std::make_unique<EngramHasher>(*eng.meta, f_max);
  eng.ids.resize((size_t)f_max * eng.meta->n_layers * eng.meta->n_cols());
  eng.ids_next.resize(eng.ids.size());
}

// Engram of layer l on x_hc (model.py Engram.forward; the chunk's rows were issued by forward(); r0: the call's first
// row of them). Entered by every worker with x_hc complete on every node, leaves it complete. Phases:
//  1. worker 0 waits for the layer's rows — the only blocking I/O point; a global barrier publishes them;
//  2. every node dequantises the chunk's rows itself (node threads split the (token, column) rows) and prepares the
//     activation columns of each row it wrote — no barrier between. model.py's wkv is an fp8 Linear: its input goes
//     through act_quant(…, 32, ue8m0) first, which on these rows is the identity for every block with amax >= 1e-4
//     (e4m3 values shifted up stay exact) and changes only blocks under the kernel's 1e-4 amax floor — those get the
//     simulation (fp8_quant_sim), so the GEMM sees exactly the reference's activation;
//  3. wkv column-parallel -> eng.kv, a global barrier;
//  4. node threads split the (token, copy) items: gate from this node's replica + its key, then h += gate · value on
//     the same thread (the gate reads only its own copy's row: no barrier between).
void Dsv4Model::Impl::engram(WorkerCtx& w, int l, int T, int r0) {
  ZoneScopedN("engram");
  const LayerW& lw = L[l];
  NodeScratch& s = ns[w.node];
  const int li = c.engram_index(l), H = c.hc_mult, Dm = c.dim, C = eng.meta->n_cols(), ED = eng.meta->head_dim;
  const int64_t K = eng.K, ldk = (int64_t)(H + 1) * Dm;
  colpar_hint(w, lw.e_wkv);  // behind the rows-ready global barrier and the dequant node barrier
  if (w.tid == 0) {
    ZoneScopedN("wait: engram rows");
    eng.rows->wait(li);
  }
  w.barrier_all();
  {
    const size_t rb = eng.rows->row_bytes(li);
    const bool e4m3 = eng.rows->format(li) == EngramTableDesc::E4M3;
    const uint8_t* raw = eng.rows->raw(li) + (size_t)r0 * C * rb;
    const Fmts ek = Fmts{eng.fmt};
    int b, e;
    node_split(w, T * C, b, e);
    for (int i = b; i < e; ++i) {
      const int t = i / C, col = i - t * C;
      float* r = s.erow + (size_t)i * ED;
      eng.rows->row_f32(li, raw + (size_t)i * rb, r);
      for (int g = 0; e4m3 && g < ED; g += 32) {  // (an IQ4_NL table's rows are the file's values as they are)
        // the block's max |x|, NaN skipped (max(|x|, am) yields am for a NaN, as std::max(am, NaN))
        const __m512i abs_m = _mm512_set1_epi32(0x7fffffff);
        __m512 am = _mm512_setzero_ps();
        for (int k = 0; k < 32; k += 16)
          am = _mm512_max_ps(
              _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(r + g + k)), abs_m)), am);
        if (_mm512_reduce_max_ps(am) < 1e-4f) fp8_quant_sim(r + g, 32, 32);
      }
      act_prepare_cols(s.act_e, s.erow, K, ek.begin(), ek.n, t, t + 1, (int64_t)col * ED, (int64_t)(col + 1) * ED, T);
    }
    prep_done(w, s.act_e, s.erow, K, T, ek, b < e);
  }
  w.barrier_node();
  colpar(w, lw.e_wkv, s.act_e, eng.kv, ldk);
  w.barrier_all();
  {
    int b, e;
    hc_rows(w, T * H, b, e);  // the stream's (token, copy) rows
    for (int i = b; i < e; ++i) {
      const int t = i / H, k = i - t * H;
      float* h = s.x_hc + ((size_t)t * H + k) * Dm;
      const float* kv = eng.kv + (size_t)t * ldk;
      const float g = engram_gate(h, kv + (size_t)k * Dm, lw.e_qk[w.node] + (size_t)k * Dm, Dm);
      const float* val = kv + (size_t)H * Dm;
      for (int d = 0; d < Dm; ++d) h[d] += g * val[d];
    }
  }
  hc_sync(w);
}

// the Engram rows of the next step's first token, read while the drafter runs (unless a prefill's lookahead is out)
void Dsv4Model::Impl::engram_hint(int32_t tok, int pos) {
  if (!eng.rows || eng.ahead.conv >= 0 || eng.ahead_conv >= 0 || eng.hash->pos() != pos || pos >= max_seq) return;
  eng.look->restore(eng.hash->save(pos));
  eng.look->hash(&tok, 1, pos, eng.ids_next.data());
  eng.rows->prefetch(eng.ids_next.data(), 1);  // (a step of more rows drops the batch: its rows are in the cache then)
}

// the row reader's counters (engram.h Stats): timing-free plan counts, then the lead / wait picture
void Dsv4Model::Impl::eng_report() const {
  const EngramRows::Stats s = eng.rows->stats();
  std::string w = fmt::format(
      "; {} inline batches (decode / verify: {} waits, {} blocked, {:.1f} rows outstanding per "
      "wait), {} hints skipped; I/O thread on CPU {}: {:.3f} s CPU, {} involuntary switches",
      (unsigned long long)s.inline_batches, (unsigned long long)s.inline_waits, (unsigned long long)s.inline_blocked,
      s.inline_waits ? (double)s.inline_wait_rows / s.inline_waits : 0.0, (unsigned long long)s.skipped, s.io_cpu,
      s.io_cpu_ns / 1e9, (unsigned long long)s.io_nivcsw);
  for (int li = 0; li < eng.meta->n_layers && li < EngramRows::kStatLayers; ++li)
    if (s.waits[li])
      w += fmt::format("; layer {}: {} waits, {} blocked, {:.1f} rows outstanding per wait", eng.meta->layer_ids[li],
                       (unsigned long long)s.waits[li], (unsigned long long)s.blocked[li],
                       (double)s.wait_rows[li] / s.waits[li]);
  spdlog::info(
      "Engram rows: {} lookups, {} dedup, {} cache hits, {} reads ({:.1f} MB), {} cancelled; {} batches, "
      "{} prefetched ({} adopted, {} dropped), {} reads issued a forward ahead, {} reaps{}",
      (unsigned long long)s.lookups, (unsigned long long)s.dedup, (unsigned long long)s.hits,
      (unsigned long long)s.reads, s.read_bytes / 1e6, (unsigned long long)s.cancelled, (unsigned long long)s.batches,
      (unsigned long long)s.prefetched, (unsigned long long)s.adopted, (unsigned long long)s.dropped,
      (unsigned long long)s.lead_reads, (unsigned long long)s.reaps, w);
}

}  // namespace xeno
