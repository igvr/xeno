// DeepSeek-V4.1 forward on the CPUs with NUMA tensor parallelism, the GPU beside it.
//
// Execution model (one ThreadPool job per forward call, one pinned worker per physical core grouped by node):
//  * the residual stream is replicated per node and updated identically by every node (or owned by token per
//    socket for long forwards: dsv4_hc.h);
//  * column-parallel linears write their node's rows of shared output buffers; a global barrier then makes the whole
//    vector visible (dsv4_bufs.h);
//  * attention heads are split by node (one wo_a group per node); MoE experts' intermediate rows are split by node,
//    their w2 output rows likewise;
//  * the sequential layer state update (KV append, compressors) runs on one thread while the others compute q.
//
// Impl's state is grouped in components (one header each, see the includes); its methods are in dsv4_*.cpp by topic.
// Hot helpers stay inline: short ones here, longer ones in dsv4_impl_stream.h and dsv4_impl_layer.h.
#pragma once
#include "core/trace.h"
#include "kernels/cpu/gemv_dev.h"
#include "model/dsv4_bufs.h"
#include "model/dsv4_ceepuq.h"
#include "model/dsv4_checksum.h"
#include "model/dsv4_colpar.h"
#include "model/dsv4_conv.h"
#include "model/dsv4_draft.h"
#include "model/dsv4_engram.h"
#include "model/dsv4_gpu_attn.h"
#include "model/dsv4_gpu_experts.h"
#include "model/dsv4_hc.h"
#include "model/dsv4_head.h"
#include "model/dsv4_kv.h"
#include "model/dsv4_oflow.h"
#include "model/dsv4_parts.h"
#include "model/dsv4_row_windows.h"
#include "model/dsv4_tiers.h"

namespace xeno {

struct Dsv4Model::Impl {
  Dsv4Model* m;
  const Dsv4Config& c;
  const Pack& pack;
  ThreadPool& pool;
  int nn;
  int T_max;           // rows of a forward (max_chunk)
  int f_max = 0;       // rows of a forward call: T_max, or 2 T_max with the prefill pipeline
  int hpn;             // attention heads per node
  int lo = 0, hi = 0;  // the main layers this model runs
  int n_draft = 0;     // DSpark blocks loaded (layer indices n_layers .. n_layers + n_draft - 1)
  int64_t max_seq;
  bool kv_checked = false;
  bool accounting = false;  // Dsv4Options::accounting: loaded for its memory table only (forward refuses)
  bool any_f4i = false;     // an F4I matrix in the pack (else the Acts get no storage for its tables)
  bool ffn_i16 = false;     // some main-layer expert reads int16 activations (the FFN input is prepared for them too)
  std::vector<double> node_w;  // expert row split weights per node (pack config "node_weights"; empty = balanced)
  std::vector<LayerW> L;
  std::vector<LayerState> S;
  // The compressor states live on the node of the last worker, which runs the serial state update
  int st_node = 0;
  std::vector<LayerRecord> rec;  // what a recorded (verification) forward changed, for rollback
  bool recording = false;
  std::vector<NodeScratch> ns;
  MoeFlowShared moe_flow_sh;  // the nodes' completion epochs of the decode dataflow (moe_flow.h)
  SharedBufs bufs;
  HcStreams hc;
  NodeClaims claims;
  IndexerScratch indexer;
  Comp41Pending comp41_pend;       // the state-update thread's batch of completed positions
  Comp41Coop c41co;                // decode / verify steps: the state node's workers project the index keys
  RopeWindow rope_win, rope_comp;  // (cos, sin) per layer kind over a sliding window of positions (rope_ensure)
  RowWindows rowwin;
  EngramState eng;
  DrafterState drafter;
  HeadState head;
  Embedding embedding;
  GpuExperts gpu;
  GpuFollow follow;
  GpuAttnSide gattn;
  OShareState oshare;
  RouteAhead ahead;
  ExpertTiers tiers;  // (after L: its entries point at the layers' ColLinears)
  CeepuqState cq;
  Conversations conv;
  OFlowState of;
  StateChecksum cks;
  MemFit fit;              // the memory fit (dsv4_fit.h): checked before the large late allocations, logged after
  double fit_huge = 0;     // hugetlb bytes credited to the capacities at the check (the CEEPUQ blocks' share)
  std::string fit_parked;  // the note on free pages parked on per-CPU lists at the check
  std::array<PackedMat, 3> empty_full_{};

  // Decode / verify steps (<= kParTok rows) take the split attention path (attention_split). The prefill attention
  // (mqa_attend) rounds differently, so a verify step on it would compute its tokens unlike plain decoding.
  static constexpr int kParTok = kDecodeMaxT;
  bool par_select = true;  // Dsv4Options::Hooks::par_select
  // DeepSeek-V4.1 rounds the attention output o to e4m3 with ue8m0 scales per 32 before wo_a (the checkpoint's
  // model.py, Attention and DSparkAttention). o rows are whole heads, so the 32-blocks never straddle heads.
  const bool o_act_quant = true;
  // decode / verify steps of at least this many rows run as two row batches (forward_split)
  static constexpr int kStepSplitRows = 8;

  Impl(Dsv4Model* mm, const Pack& p, ThreadPool& pl, const Dsv4Options& o);
  ~Impl();

  // ---- load (dsv4_load.cpp, dsv4_buffers.cpp, dsv4_load_fit.cpp)
  void load_weights(const Dsv4Options& o);
  void load_layer(LayerW& w, const std::string& p, int l, int ratio);
  ColLinear col(const std::string& name, bool gpu_view = false);
  NodeRep<float> f32(const std::string& name) { return rep_common<float>(pack, name); }  // one copy per node
  ColLinear split_view(const PackedMat& full, bool balanced = false);
  void layer_lists(LayerW& lw) const;
  void alloc_buffers();
  int64_t auto_max_seq();
  void reset();
  void fit_build(bool caps);
  bool fit_shed(std::string& tried);
  void fit_check(const Dsv4Options& o);
  void fit_report();
  std::vector<int> active_layers() const {
    std::vector<int> v;
    for (int l = lo; l <= hi; ++l) v.push_back(l);
    for (int d = 0; d < n_draft; ++d) v.push_back(c.n_layers + d);
    return v;
  }
  // the layer holds a compressed KV cache + compressor state: the kv sources only (the others read the source's)
  bool owns_comp(int l) const { return L[l].ratio && c.is_kv_source(l); }
  bool has_indexer(int l) const { return L[l].i_wq_b.present; }  // the index sources
  int max_sel() const { return c.window + std::max<int>(c.index_topk, (int)(max_seq / 128) + 2); }

  // ---- forwards (dsv4_forward.cpp, dsv4_row_windows.cpp)
  void forward(const int32_t* tokens, int T, int pos, float* logits, int n_out);
  void forward_pipe(const int32_t* tokens, int T, int pos, float* logits, int n_out, bool want_logits);
  void forward_split(const int32_t* tokens, int T, int pos, float* logits, int n_out, bool want_logits);
  void forward_multi(const Dsv4Model::ConvStep* q, int n);
  bool pipe_forward(int T) const;
  bool split_forward(int T) const;
  bool pipe_ok() const { return gattn.pipe && gattn.dev && !hc.sock2.empty(); }
  void plan_rows(int pos, int T, int need_out);
  void span_set(int begin, int end, int n_out);
  bool span_continues(int begin, int end, int n_out) const;
  void span_advance(int pos, int T);
  void span_drop();
  void rows_report();
  bool rp_win(int l) const {
    return rowwin.plan.on && l >= rowwin.dec0;
  }  // the layer is one of the row windows' under a plan
  void rebase_shared(ptrdiff_t d);
  void rebase_node(int node, ptrdiff_t d);
  bool rebase(WorkerCtx& w, int& base, int nb);

  // ---- a layer (dsv4_layer.cpp)
  void run_layer(WorkerCtx& w, int l, int pos, int T, bool pre_in = false, bool pre_out = false, bool kv_only = false);
  void run_ffn(WorkerCtx& w, int l, int pos, int T, bool oflow_step, bool pre_out, bool mix_late = false,
               MoeCpuArgs* pre = nullptr);
  void attn_mixes_late(WorkerCtx& w, LayerW& lw, int T);
  void run_layer_end(WorkerCtx& w) { hc_sync(w); }  // before anything but the next run_layer reads x_hc
  // the FFN input's kinds for T rows: a prefill chunk's experts take the kernel of their row count, a step's the
  // layer's list
  Fmts ffn_fmts(const LayerW& lw, int T) const {
    if (T <= kDecodeMaxT && lw.f_ffn.n) return lw.f_ffn;
    return ffn_i16 ? Fmts{WFmt::F4, WFmt::E8S, WFmt::BF16, WFmt::Q8B} : Fmts{WFmt::F4, WFmt::E8S, WFmt::BF16};
  }

  // ---- activations and column-parallel linears (dsv4_linear.cpp, dsv4_impl_stream.h)
  static void node_split(WorkerCtx& w, int n, int& b, int& e) { WorkerCtx::split_range(n, w.ltid, w.lthreads, b, e); }
  static void node_split_x(WorkerCtx& w, int n, int& b, int& e, bool excl);
  void prep(WorkerCtx& w, Act& a, const float* x, int64_t ldx, int T, const Fmts& fmts, bool excl = false,
            int quant_block = 0);
  static void prep_done(WorkerCtx& w, Act& a, const float* x, int64_t ldx, int T, const Fmts& kinds, bool any);
  void prep_tok(WorkerCtx& w, Act& a, const float* x, int64_t ldx, int T, const Fmts& fmts);
  void norm_prep(WorkerCtx& w, Act& a, const float* x, const float* nw, float* y, int64_t ld, int T, const Fmts& fmts,
                 bool excl = false);
  void colpar(WorkerCtx& w, const ColLinear& lin, const Act& a, float* y, int64_t ldy, bool excl = false,
              bool static_rows = false);
  void colpar_set(WorkerCtx& w, const ColJob* jobs, int nj, const Act& a);
  void colpar_hint(WorkerCtx& w, const ColLinear& lin, bool excl = false, bool more = false, int M = 1);
  void colpar_rows(WorkerCtx& w, const ColLinear& lin, int64_t& r0, int64_t& r1, int M = 1);
  static int colpar_tok_min() { return std::max(16, act_large_min_m()); }

  // ---- hyper-connections (dsv4_hc.cpp, dsv4_impl_stream.h)
  void hc_free_init();
  void hc_own_init(int T);
  void hc_stream_mode(int rows);
  void hc_partial(WorkerCtx& w, const std::vector<PackedMat>& fn, int T);
  void hc_mix(const float* p0, size_t pstride, const float* base, const float* scale, float* pre, float* post,
              float* comb) const;
  void hc_finish(WorkerCtx& w, const float* base, const float* scale, const float* norm_w, int T, const Fmts& fmts,
                 bool premixed = false, bool mixes = true, bool gpu_in = false);
  void hc_pre_own(WorkerCtx& w, const std::vector<PackedMat>& fn, const float* base, const float* scale,
                  const float* norm_w, int T, const Fmts& fmts, int rb = -1, int re = -1, bool gpu_in = false,
                  bool premixed = false);
  void hc_post(WorkerCtx& w, const float* out, int T, const float* out2 = nullptr, bool premix = false, int rb = -1,
               int re = -1);
  void out_mirror_rows(WorkerCtx& w, int b, int e, int64_t c0, int64_t cols);
  const HcSplit& hc_split(const WorkerCtx& w) const { return hc.tab[w.tid].h; }
  const HcDims& hc_dims(const WorkerCtx& w) const { return hc.tab[w.tid]; }
  float* hc_part(int k, int t) const { return hc.part + ((size_t)t * pool.nthreads() + k) * hc.part_ld; }
  size_t hc_part_k() const { return (size_t)hc.part_ld; }                    // thread to thread
  size_t hc_part_t() const { return (size_t)pool.nthreads() * hc.part_ld; }  // token to token
  // y[d] = Σ_h pre_h x_h[d] for d in [d0, d1) (one function for both splits: the same rounding)
  void hc_premix(const float* xh, const float* pre, float* y, int d0, int d1) const {
    hc_premix_dims(xh, c.dim, c.hc_mult, pre, y, d0, d1);
  }
  void hc_premix_norm(const float* xh, const float* pre, const float* norm_w, float* y, float* raw = nullptr) const;
  // Decode / verify steps of at most lthreads / 2 rows split hc_finish by dims instead of by tokens
  bool hc_rowsplit(const WorkerCtx& w, int T) const {
    return T <= kDecodeMaxT && w.lthreads >= 2 && 2 * T <= w.lthreads;
  }
  void norm_barrier(WorkerCtx& w, int T, bool global);
  void hc_in_barrier(WorkerCtx& w, int T, bool premixed, bool gpu_in);
  void hc_mixes(WorkerCtx& w, const float* base, const float* scale, int T);
  void hc_rows(const WorkerCtx& w, int n, int& b, int& e) const;
  void hc_sync(WorkerCtx& w);
  void hc_carry_init(WorkerCtx& w, int T, const float* in);
  // The output rows of a sub-layer: while a stream is owned by token each socket has its own copy on its own nodes
  // (out_mirror copies a node's columns into the other sockets'), else the decode buffer set's rows
  bool out_split() const { return hc.own && hc.sock.size() > 1 && hc.sock[0].out; }
  float* out_buf(const WorkerCtx& w) const { return out_split() ? hc.sock[hc.of_node[w.node]].out : dec_out(w.node); }
  void out_mirror(WorkerCtx& w, int T, int64_t c0, int64_t cols);
  // the sub-layer input of the rows in flight and its activations: the socket's while a stream is owned by token
  Act& ax(const WorkerCtx& w) { return hc.own ? hc.sock[hc.of_node[w.node]].act_x : ns[w.node].act_x; }
  float* xnp(const WorkerCtx& w) { return hc.own ? hc.sock[hc.of_node[w.node]].xn : ns[w.node].xn; }
  // forward_multi / forward_split: the decode path's second buffer set (replicas, input, output rows) per node
  float* dec_out(int node, bool other = false) const { return (ns[node].set ^ (int)other) ? bufs.out2 : bufs.out; }
  void dec_alloc();
  void dec_swap_node(int n);
  void dec_use(WorkerCtx& w, int& cur, int g, bool glob);
  void pipe_point(int base);
  void pipe_use(WorkerCtx& w, int& cur, int c, const int* base);

  // ---- KV, compressors, indexer, CPU attention (dsv4_compress.cpp, dsv4_attention.cpp, dsv4_impl_layer.h)
  const float* rope_at(const LayerW& w, int64_t pos) const { return (w.ratio ? rope_comp : rope_win).at(pos); }
  // positions a step touches: its tokens [pos, pos+T) and the compressor blocks ending in them
  void rope_ensure(int64_t pos, int T) { rope_ensure(rope_win, rope_comp, pos, T); }
  static void rope_ensure(RopeWindow& win, RopeWindow& comp, int64_t pos, int T) {
    win.ensure(pos - 256, pos + T + 8);
    comp.ensure(pos - 256, pos + T + 8);
  }
  bool comp_step(CompState& st, const float* kv, const float* score, int pos, float* out);
  void comp41_entries(const LayerW& lw, LayerState& st, int node, int64_t B0, int n, float* lat);
  void comp41_finish(const LayerW& lw, LayerState& st, int node, int64_t B0, int n, float* lat, float* k);
  void comp41_flush(int l, Comp41Pending& pend);
  void comp41_coop_rows(int l, int part, int parts);
  void compress_token41(int l, int64_t p, const float* ckv, const float* csc, Comp41Pending* pend);
  void kv_finish(float* kv, uint8_t* entry) const { kv41w_pack(kv, c.head_dim, entry); }  // x quantised in place
  // A recording step of a kv source writes its compressor projections straight into the layer's rollback record
  // when the record has room for the step's rows; every other step into the shared rows. Only the state thread grows
  // a record, after the projecting workers have decided alike.
  bool comp_in_rec(int l, int T) const {
    return recording && owns_comp(l) && rec[l].ckv.size() >= (size_t)T * c.head_dim;
  }
  float* ckv_rows(int l, int T) { return comp_in_rec(l, T) ? rec[l].ckv.data() : bufs.ckv; }
  float* csc_rows(int l, int T) { return comp_in_rec(l, T) ? rec[l].csc.data() : bufs.csc; }
  void layer_state_update(int l, int pos, int T);
  void state_update_par(WorkerCtx& w, int l, int pos, int T);
  void window_commit(int l, int pos, int T, int node);
  void indexer_select(WorkerCtx& w, int l, int pos, int T) { indexer_select_v41(w, l, pos, T, max_sel()); }
  void indexer_select_v41(WorkerCtx& w, int l, int pos, int T, int max_sel);
  void owned_blocks(WorkerCtx& w, int nblk, size_t stripe, size_t unit, std::vector<int>& out);
  template <class Range>
  void attention_entries(int l, int pos, int T, int t, int node, std::vector<const uint8_t*>& ents, Range&& range);
  void attention_entries(int l, int pos, int T, int t, int node, std::vector<const uint8_t*>& ents) {
    attention_entries(l, pos, T, t, node, ents, [](int n, int& b, int& e) { b = 0, e = n; });
  }
  void attention_rows(WorkerCtx& w, int l, int pos, int T, int b, int e);
  void attention_split(WorkerCtx& w, int l, int pos, int T);
  void attention(WorkerCtx& w, int l, int pos, int T);
  bool oflow_on(const LayerW& lw, int T) const;
  void oflow_reset(WorkerCtx& w, const LayerW& lw, int T);
  void oflow_run(WorkerCtx& w, int l, int pos, int T);
  void v41_setup();

  // ---- MoE (dsv4_moe.cpp, dsv4_route.cpp)
  // decode / verify steps run the FFN sub-layer as a dataflow (moe_flow.h MoeFlow), the same on every thread
  bool moe_flow_step(int T) const { return T <= kMoeDecodeT && !ns.empty() && ns[0].moe_flow; }
  void moe_args(WorkerCtx& w, int l, int T, MoeCpuArgs& ma);
  void moe(WorkerCtx& w, int l, int T, MoeCpuArgs& ma, bool flow = false, bool mix_late = false);
  // route ahead (dsv4_gpu_attn.h): a node's own decision, so every node must allow it (the fewest workers decide)
  bool ahead_rowsplit(int T) const {
    return T <= kDecodeMaxT && hc.min_node_threads >= 2 && 2 * T <= hc.min_node_threads;
  }
  bool route_ahead_on(int l, int T) const {  // the same answer on every worker: route_ahead has global barriers
    return gattn.chain && T <= kRouteAheadRows && !hc.own && ahead_rowsplit(T) && !L[l].dspark &&
           L[l].n_act <= kRpTop && moe_flow_step(T) && ahead.gate && !ahead.pf.empty();
  }
  void route_ahead(WorkerCtx& w, int l, int T, const MoeCpuArgs& ma);

  // ---- GPU experts (dsv4_gpu_setup.cpp, dsv4_gpu_experts.cpp)
  void setup_gpu(const std::string& spec);
  void setup_gpu_panel_stream();
  void setup_gpu_ceepuq();
  std::vector<uint8_t> gather_full(const ColLinear& lin);
  std::vector<uint8_t> gguf_rows_full(const ColLinear& lin);
  bool expert_slices(int l, int e, GpuMoe::StreamExpert& sx) const;
  static WFmt lin_fmt(const ColLinear& lin) {  // the format of a matrix's row slices (the first non-empty one's)
    for (const PackedMat& pm : lin.part)
      if (pm.data && pm.N) return pm.fmt;
    return WFmt::F32;
  }
  static bool exact_rows_ready(const void* im);
  size_t gpu_keep_free() const {
    return GpuMoe::step_reserve_bytes() + (!gattn.dev ? 0 : gattn.ctx_want ? gattn.ctx_want : size_t(64) << 20);
  }
  bool f4i_streamable(const LayerW& lw, int e) const;
  bool streamable(const LayerW& lw, int l, int e) const { return ceepuq_replaces(l, e) || f4i_streamable(lw, e); }
  template <class F>
  bool each_slice(int l, int e, F&& f) const;
  HostSlices stream_slices(int l, int e) const;
  bool xpinned(int l, int e) const;
  bool xpin_set(int l, int e, bool on);
  void xpin_update();
  void gpu_commit();
  int step_limit() const;
  void gpu_follow_settle(int64_t pos);
  void gpu_follow_step(int T, int64_t pos);
  void gpu_follow_multi_begin(const Dsv4Model::ConvStep* q, int n);
  void gpu_follow_multi_record(int rows, int r1);
  void gpu_follow_multi_end(const Dsv4Model::ConvStep* q, int n, const int* row0);
  void pend_alloc() {
    if (follow.pend.empty()) follow.pend.assign(L.size() * GpuFollow::kPendRows * GpuFollow::kPendA, -1);
  }
  size_t follow_ebytes(int l, int e) const;
  bool follow_evict(size_t bytes);
  void gpu_follow(int64_t pos, int64_t gap);
  void gpu_report();

  // ---- GPU attention (dsv4_gpu_setup.cpp, dsv4_gpu_attn.cpp)
  void gpu_attn_formats();
  void setup_gpu_attn();
  void setup_gpu_context(const Dsv4Options& o);
  void setup_gpu_graphs();
  bool gattn_on(int l) const { return gattn.dev && !L[l].dspark && gattn.dev->has_layer(l); }
  // Worker 0 hands the GPU the layer's input rows (behind the barrier that completed them); every worker waits for
  // the call's completion (output rows written; kv_only: entries published).
  void gattn_sublayer(WorkerCtx& w, int l, int pos, int T, bool kv_only) {
    gattn_wait(w, l, pos, T, kv_only, gattn_submit(w, l, pos, T, kv_only));
  }
  uint64_t gattn_submit(WorkerCtx& w, int l, int pos, int T, bool kv_only, int r0 = 0);
  uint64_t gattn_submit_multi(WorkerCtx& w, int l, const GpuAttn::Call* cs, int n);
  void gattn_wait(WorkerCtx& w, int l, int pos, int T, bool kv_only, uint64_t want, bool loads = false);
  // Worker 0 launches the step's next call ahead of its rows (GpuAttn::prelaunch), in the decode buffer set in place
  // or (other) the other one; the second form is for the pool's thread before the workers start
  void gattn_ahead(WorkerCtx& w, int l, int pos, int T, bool other = false) {
    if (w.tid == 0) gattn_ahead(l, pos, T, other);
  }
  void gattn_ahead(int l, int pos, int T, bool other = false);
  void gattn_ahead_multi(WorkerCtx& w, int l, const GpuAttn::Call* cs, int n, bool other) {
    if (w.tid == 0) gattn_ahead_multi(l, cs, n, other);
  }
  void gattn_ahead_multi(int l, const GpuAttn::Call* cs, int n, bool other);
  void gattn_finish(WorkerCtx& w, int l, int pos, int T, uint64_t want, bool fuse, bool pre_out);
  // the o share (dsv4_gpu_attn.h OShareState)
  int o_cpu_wanted() const;
  int o_cpu_groups(int n) const {
    const int oc = std::clamp(n, 1, c.o_groups - 1);
    return (int64_t)(c.o_groups - oc) * c.o_lora % kChunk == 0 ? oc : 0;  // (the GPU's columns of wo_b: whole chunks)
  }
  const ColLinear& o_wo_b(const LayerW& lw) const { return lw.wo_b_c.present ? lw.wo_b_c : lw.wo_b; }
  // the step's rows are in the decode rows, the call shares (a prefill call of few rows writes per-socket rows)
  bool o_shared(const WorkerCtx& w, int l, int T) const {
    return oshare.cpu > 0 && T <= kDecodeMaxT &&
           gattn.dev->o_shared(l, T, out_split() ? hc.sock[0].out : dec_out(w.node), c.dim);
  }
  OShareSplit o_share(const WorkerCtx& w, const LayerW& lw) const;
  void o_cpu_part(WorkerCtx& w, int l, int T, uint64_t want, const OShareSplit& os);
  void o_dev_part(WorkerCtx& w, int l, uint64_t want, const OShareSplit& os);
  void o_add(WorkerCtx& w, int l, int T, const OShareSplit& os);
  void o_share_slices();
  size_t o_share_bytes(int n) const;
  void o_share_fit();
  void o_share_copy();

  // ---- CEEPUQ experts and the expert tiers (dsv4_ceepuq.cpp, dsv4_tiers.cpp)
  void load_ceepuq(const Dsv4Options& o);
  void ceepuq_sizes();
  void place_ceepuq();
  size_t place_ceepuq_layer(const CeepuqLayerSizes& p, size_t& waste);
  void check_dropped_replaced() const;
  size_t ceepuq_node_pending(int n) const;
  bool ceepuq_replaces(int l, int e) const {
    if (l < (int)cq.at.size() && cq.at[l] >= 0) return cq.plan[cq.at[l]].keep[e];
    return l < (int)cq.acct.size() && cq.acct[l];
  }
  bool tier_wanted() const {
    return !topology().ddr_nodes.empty() && (cq.any ? tiers.ceepuq_option && !cq.pl.ddr.empty() : tiers.pack_tiered);
  }
  // main-layer routed experts of the pack with rows on node n: fn(layer, expert)
  template <class Fn>
  void pack_experts(int n, Fn fn) const {
    for (int l = lo; l <= hi && l < c.n_layers; ++l)
      for (int e = 0; e < L[l].n_exp; ++e) {
        const LayerW& lw = L[l];
        if (!lw.w1[e].present || !lw.w3[e].present || !lw.w2[e].present) continue;
        if (lw.w1[e].part[n].fmt == WFmt::CEEPUQ || !lw.w1[e].part[n].bytes || !lw.w3[e].part[n].bytes ||
            !lw.w2[e].part[n].bytes)
          continue;
        fn(l, e);
      }
  }
  std::vector<std::array<size_t, 3>> tier_sizes(int n, std::vector<size_t>* caps = nullptr) const;
  size_t tier_spare_bytes(int n) const;
  std::array<size_t, 3> ceepuq_sig(const CeepuqLayerSizes& p, int e) const;
  void tier_state_load(const Dsv4Options& o, const std::string& pp, int& n_ddr);
  void tier_state_save();
  void tier_state_save_due();
  void build_tiers();
  void tier_report();
  void tier_reset();

  // ---- Engram (dsv4_engram.cpp)
  void engram_layers();
  void engram_setup(const Dsv4Options& o);
  void engram(WorkerCtx& w, int l, int T, int r0 = 0);
  float engram_gate(const float* h, const float* key, const float* qk, int D) const;
  void engram_hint(int32_t tok, int pos);
  void eng_report() const;
  // an Engram layer in the range has its rows: never a silent Engram-less block on DSV4.1 weights
  void v41_check_implemented(int l0, int l1) const {
    for (int l = l0; l <= l1; ++l)
      XENO_CHECK(!L[l].engram || (eng.rows && (eng.mask >> c.engram_index(l) & 1)),
                 "DSV4.1 layer {}: Engram rows not set up", l);
  }

  // ---- embedding and head (dsv4_head.cpp)
  void embed_index();
  void embed_row(int tok, float* out);
  void embed_tokens(WorkerCtx& w, const int32_t* tokens, int T, const float* x_input);
  HeadRows head_rows(const NodeScratch& s, int t0, int n) const {
    return {s.x_hc + (size_t)t0 * c.hc_mult * c.dim, s.pre + (size_t)t0 * c.hc_mult, n};
  }
  void head_norm(WorkerCtx& w, const HeadRows* hr, int nh, const float* norm_w, float* raw);
  void hc_head_norm(WorkerCtx& w, int t0, int n, const float* norm_w, float* raw) {
    const HeadRows hr = head_rows(ns[w.node], t0, n);
    head_norm(w, &hr, 1, norm_w, raw);
  }
  void head_pass(WorkerCtx& w, const HeadRows* hr, int nh, float* logits);
  void head_argmax(WorkerCtx& w, const float* lg, int row0, int n);
  int32_t logits_argmax(const float* lg) const;
  void head_q8_fit();
  void head_greedy_rows(WorkerCtx& w, int n, float* logits);
  bool head_q8_wanted() const {
    return head.w.present && head_fmt() == WFmt::BF16 && head.w.K % 32 == 0;
  }
  bool head_q8_pass(int n) const { return head.greedy_now && head.q8.present && n > 0 && n <= kDecodeMaxT && g_q8_hp; }
  WFmt head_fmt() const {
    for (const PackedMat& p : head.w.part)
      if (p.N > 0) return p.fmt;
    return WFmt::BF16;
  }

  // ---- DSpark drafter (dsv4_draft.cpp)
  int tslot(int l) const {
    return l < (int)drafter.target_slot.size() ? drafter.target_slot[l] : -1;
  }  // target slot of layer l's input
  void drafter_check(const std::string& last);
  void capture_main_hidden(WorkerCtx& w, int l, int T, int base = 0);
  void capture_rows(WorkerCtx& w, int l, int f0, int f1, int off);
  void drafter_ingest(int pos0, int n);
  void ingest_flush();
  void ingest_begin(const DraftIngest* g, int n);
  void ingest_run(WorkerCtx& w, int per, bool i8_after = false);
  void ingest_call(WorkerCtx& w, const DraftIngestRow* r, int m, bool i8_after);
  void ingest_check();
  int ingest_step_rows() const {
    return std::min(kDecodeMaxT, drafter.mh_rows);
  }  // a step's rows (GEMVs: rows independent)
  DraftResult draft(int32_t tok, int pos, float temperature, uint64_t seed, const std::function<bool(float)>* early,
                    std::vector<float>* dist_reuse, const std::function<bool(float)>* more);

  // ---- conversations, snapshots, state blobs, rollback (dsv4_conv.cpp, dsv4_state.cpp)
  void conv_alloc();   // at load, before the fit check
  void conv_attach();  // at load, after the GPU setup
  void conv_exchange(ConvState& z);
  void set_conv(int k);
  bool reserve(int64_t positions);
  void win_broadcast(int l);
  void snapshot_save(int pos);
  bool snapshot_restore(int pos);
  int n_comp_of(int l) const { return gattn_on(l) ? gattn.dev->n_comp(l) : S[l].n_comp; }
  std::vector<int> state_ids() const { return active_layers(); }  // the layers with state, in the blob's order
  void layer_segments(int l, int nc, std::vector<StateSeg>& v);
  void state_segments(std::vector<StateSeg>& v);
  void seg_copy(const StateSeg& s, size_t off, size_t n, uint8_t* host, bool to_host);
  size_t state_eng_off() const { return 16 + 8 * state_ids().size(); }
  size_t state_header_bytes() const { return state_eng_off() + (eng.hash ? sizeof(EngramCtx) : 0); }
  uint32_t state_version() const { return eng.hash ? 2u : 1u; }
  size_t delta_header_bytes() const { return 8 + state_header_bytes(); }
  size_t state_size(int pos);
  void state_header(int pos, uint8_t* dst);
  void state_export(int pos, uint8_t* dst);
  bool import_header(int pos, const uint8_t* src, size_t bytes, EngramCtx& ec);
  void import_done(const EngramCtx& ec);
  bool state_import(int pos, const uint8_t* src, size_t bytes);
  bool delta_base(int pos, const uint8_t* base, size_t base_head, std::vector<uint32_t>& nc0, int* base_pos) const;
  size_t state_delta_size(int pos, const uint8_t* base, size_t base_head);
  void state_export_delta(int pos, const uint8_t* base, size_t base_head, uint8_t* dst);
  bool state_import_delta(int pos, const uint8_t* base, size_t base_bytes, const uint8_t* delta, size_t bytes);
  void rollback(int keep);
};

}  // namespace xeno

// the inline methods: the stream helpers, then the layer helpers that use them
#include "model/dsv4_impl_stream.h"
// (a separate include block, so clang-format keeps the layer helpers after the stream ones)
#include "model/dsv4_impl_layer.h"
