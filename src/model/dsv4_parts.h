// The pieces of the DeepSeek-V4.1 model (dsv4_impl.h): per-node scratch buffers, per-layer weights and states, the
// activation-format lists, and the shared includes of the model's sources.
#pragma once
#include <spdlog/spdlog.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <thread>

#include "core/check.h"
#include "core/json.h"
#include "io/gguf.h"
#include "io/rowfile.h"
#include "io/split.h"
#include "kernels/cpu/attn.h"
#include "kernels/cpu/ceepuq.h"
#include "kernels/cpu/ceepuq_gemv.h"
#include "kernels/cpu/f4i.h"
#include "kernels/cpu/gemm_amx.h"
#include "kernels/cpu/gguf_quants.h"
#include "kernels/cpu/hc_ops.h"
#include "kernels/cpu/head_q8.h"
#include "kernels/cpu/index_bf16.h"
#include "kernels/cpu/kv41.h"
#include "kernels/cpu/ops.h"
#include "kernels/cpu/route.h"
#include "kernels/cpu/vocab.h"
#include "kernels/cuda/gpu_attn.h"
#include "kernels/cuda/gpu_moe.h"
#include "model/act_split.h"
#include "model/ceepuq_place.h"
#include "model/dsv4.h"
#include "model/dsv41_select.h"
#include "model/dsv4_fit.h"
#include "model/engram.h"
#include "model/node_rep.h"
#include "model/vocab_par.h"
#include "platform/wait.h"

namespace xeno {

// dsv4_fit.h counts the KV caches with its own copies of the entry sizes (it is portable: no kernels headers)
static_assert(kFitKv41Comp == kKv41CompBytes && kFitIdxGroup == kIdxGroup && kFitIdxGroupBytes == kIdxGroupBytes,
              "dsv4_fit.h KV entry sizes");

// The o groups the CPUs compute of a GPU attention call (Impl::o_cpu_groups). The per-group wo_a slices of the groups
// before them have no reader (dsv4_ceepuq_pack_skip).
constexpr int kOCpuGroups = 3;

// The activation representations an Act is prepared in for its consumer matrices: one format per ActKind (the first
// seen), in insertion order. A GGUF int8 consumer adds the int8 kind to an Act the FP8 (E8S) matrices read in bf16;
// with E8S / bf16 consumers only, a list is the fixed one (same kinds, same order: same instruction stream).
struct Fmts {
  WFmt f[4] = {};
  int n = 0;
  Fmts() = default;
  Fmts(std::initializer_list<WFmt> l) {
    for (WFmt x : l) add(x);
  }
  void add(WFmt x) {
    for (int i = 0; i < n; ++i)
      if (act_kind(f[i]) == act_kind(x)) return;
    XENO_CHECK(n < 4, "Fmts: more than 4 activation kinds");
    f[n++] = x;
  }
  // base + the formats of every present node slice of the consumers
  static Fmts of(Fmts base, std::initializer_list<const ColLinear*> ms) {
    for (const ColLinear* m : ms)
      if (m->present)
        for (const PackedMat& pm : m->part)
          if (pm.N > 0) base.add(pm.fmt);
    return base;
  }
  unsigned kinds() const {
    unsigned k = 0;
    for (int i = 0; i < n; ++i) k |= 1u << (int)act_kind(f[i]);
    return k;
  }
  const WFmt* begin() const { return f; }
  const WFmt* end() const { return f + n; }
};

// Buffers of the phases of a layer step — 0 attention, 1 MoE, 2 Engram — that share memory: a phase's buffers are
// written and read inside the phase, and every phase ends on a barrier of the buffers' scope (node buffers: a node
// barrier; shared ones: a global barrier) before the next one begins, so no two phases' buffers are live together and
// one block of the largest phase holds them all. Pure address assignment: nothing a kernel computes changes.
struct PhaseBufs {
  static constexpr int kPhases = 3;
  struct Item {
    int ph;
    size_t bytes;
    std::function<void(void*)> bind;
  };
  std::vector<Item> items;
  void add(int ph, size_t bytes, std::function<void(void*)> bind) {
    items.push_back({ph, round_up<size_t>(bytes, 64), std::move(bind)});
  }
  template <class T>
  void arr(int ph, size_t n, T*& p) {
    add(ph, n * sizeof(T), [&p](void* m) { p = (T*)m; });
  }
  size_t bytes(int ph) const {
    size_t b = 0;
    for (const Item& it : items) b += it.ph == ph ? it.bytes : 0;
    return b;
  }
  void place(NodeArena& a) {
    char* base[kPhases] = {};
    size_t mx = 0;
    for (int ph = 0; ph < kPhases; ++ph) mx = std::max(mx, bytes(ph));
    char* blk = mx ? (char*)a.alloc(mx, 64) : nullptr;
    for (int ph = 0; ph < kPhases; ++ph) base[ph] = blk;
    for (const Item& it : items) {
      it.bind(base[it.ph]);
      base[it.ph] += it.bytes;
    }
    items.clear();
  }
};

// A node's scratch buffers, in its own memory; rows are max_chunk unless noted.
struct NodeScratch {
  NodeArena arena;
  HeadQ8Act hq_act[kDecodeMaxT];  // the head's activation rows' norms (head_q8.h) of a greedy-only head pass
  Act act_x;                      // input to layer linears (xn, K = dim)
  Act act_qr;                     // q_norm output (K = q_lora)
  Act act_o;                      // attention output of this node's group (K = n_heads/o_groups * head_dim)
  Act act_ol;                     // o_lora gathered (K = o_groups * o_lora)
  // expert intermediate (K = moe_inter), rows = T * (n_active + 1). act_hp: a prefill chunk's, one per socket in its
  // first node's scratch over the socket's nodes' memory (act_h then holds a decode / verify step's rows)
  Act act_h, act_hp;
  void* act_hp_mem = nullptr;
  size_t act_hp_map = 0;
  Act act_mh;                 // DSpark main hidden (K = n_target*dim)
  Act act_e;                  // Engram rows of the chunk (K = n_cols · head_dim; Engram layers in range only)
  float* att_part = nullptr;  // [lthreads][kParTok][hpn][attn_rec_ld(head_dim)] split-K attention partials (acc, m, l)
  float* xn = nullptr;        // [T][dim] node-local normalised sublayer input
  float* x_hc = nullptr;      // [T][hc][dim] node-local residual replica
  float* qr = nullptr;        // [T][q_lora]
  float* mixes = nullptr;     // [T][mix]  (reduced)
  float* pre = nullptr;       // [T][hc]  the pre-mix the last hc_finish computed: the carry into the next one
  float* pin = nullptr;       // [T][hc]  the pre-mix the last hc_finish collapsed its input with
  float* post = nullptr;      // [T][hc]
  float* comb = nullptr;      // [T][hc][hc]
  float* hraw = nullptr;      // [kDecodeMaxT][dim] pre-mixed rows before the norm (hc_finish's row split, head_pass)
  float* ra_ss = nullptr;  // [node threads][kDecodeMaxT] route_ahead: a thread's sum of squares over its dims of a row
  float* noise_row = nullptr;  // [dim] the embedding row of the drafter's noise token (embed_index; null: no drafter)
  float* hrs = nullptr;        // [kDecodeMaxT] the norm scales of hraw's rows, made once for the node (norm_barrier)
  // the node's own replicas of x_hc / pre / pin / post / comb: the pointers above are these, or the socket's shared
  // stream while a long forward owns the residual by token (Impl::hc_stream_mode)
  float *x_hc_rep = nullptr, *pre_rep = nullptr, *pin_rep = nullptr, *post_rep = nullptr, *comb_rep = nullptr;
  // the decode path's second buffer set: replicas, sub-layer input and activations (kDecodeMaxT rows; dec_swap_node)
  float *x_hc_rep2 = nullptr, *pre_rep2 = nullptr, *pin_rep2 = nullptr, *post_rep2 = nullptr, *comb_rep2 = nullptr;
  float* xn2 = nullptr;
  Act act_x2;
  int set = 0;             // the decode buffer set in place on this node (dec_swap_node)
  float* o_grp = nullptr;  // [T][heads_per_node*head_dim]
  // the CPUs' share of a GPU attention call's o path (o_cpu groups): their o rows [group][T][heads_per_group*head_dim]
  // and activations (o_dev: a group's row per node thread, no activations)
  float* o_cg = nullptr;
  std::vector<Act> act_og;
  // routing (node-redundant)
  int32_t* topi = nullptr;  // [T][n_active]
  float* topw = nullptr;    // [T][n_active]
  // expert grouping: per (expert slot) list of tokens
  std::vector<std::vector<int>> exp_tokens;  // [n_experts+1]
  std::vector<int> active_experts;
  std::vector<int> used_experts;      // the experts whose exp_tokens the last routing filled (cleared by the next one)
  std::vector<int> gpu_stream;        // prefill: the routed experts streamed to the GPU this sub-layer (ascending)
  std::vector<int> gpu_stream_r0;     // their first rows of GpuExperts::xrows (CEEPUQ / F4I: exact, merged by the CPU)
  std::vector<int> moe_off;           // prefill: first act_h row of each active expert (moe_cpu.h)
  std::unique_ptr<MoeDyn> moe_dyn;    // prefill: the node's task cursors (moe_cpu.h; zeroed by the routing thread)
  std::unique_ptr<MoeFlow> moe_flow;  // decode / verify steps: the FFN sub-layer's dataflow state (moe_flow.h MoeFlow)
  // CEEPUQ experts (moe_cpu.h): x' of the chunk, the down inputs h', the rotated down output y' of this node's dim rows
  CeepuqAct ceepuq_x, ceepuq_h;
  float* ceepuq_y = nullptr;  // [T][R]: the node's w2 rows only (MoeCpuArgs::ceepuq_ld = MoeDyn::R)
  int ceepuq_ld = 0;
  float* erow = nullptr;  // [T][n_cols · head_dim] Engram rows dequantised (node-local: act_e's source)
};

struct LayerW {
  int ratio = 0;
  bool dspark = false;       // DSpark drafter block (window-only attention over main-model KV + draft block)
  int n_exp = 0, n_act = 0;  // routed experts / per token (Dsv4Config::experts_of / active_of)
  // attention sharing (Dsv4Config::kv_source_of / index_source_of; -1 for ratio-0 layers): the layer whose compressed
  // KV + index keys this one reads, the one whose top-k it uses (itself when a source)
  int kv_src = -1, idx_src = -1;
  NodeRep<float> attn_norm;
  NodeRep<float> ffn_norm;
  std::vector<PackedMat> hc_attn_fn, hc_ffn_fn;  // per node K-slice
  NodeRep<float> hc_attn_base;
  NodeRep<float> hc_attn_scale;
  NodeRep<float> hc_ffn_base;
  NodeRep<float> hc_ffn_scale;
  ColLinear wq_a, wq_b, wkv, wo_a, wo_b;
  std::vector<ColLinear>
      wo_a_g;        // per o group, its rows across the nodes (xeno-gguf --o-split, o_share_slices; empty: none)
  ColLinear wo_b_c;  // o_share_slices: wo_b's columns of the CPUs' groups (absent: those of wo_b's slices)
  // activation formats of the attention input (wq_a, wkv, compressor, indexer weights), q_norm output (wq_b, indexer
  // wq_b), o (wo_a) and o_lora (wo_b): Fmts::of their matrices at load
  Fmts f_attn{WFmt::E8S, WFmt::BF16}, f_qr{WFmt::E8S}, f_o{WFmt::E8S}, f_ol{WFmt::E8S};
  Fmts f_gate;  // of the gate alone (the routing predicted ahead reads nothing else)
  // decode / verify steps (Impl::layer_lists): the FFN input's kinds = what the gate and the experts on the nodes
  // read; the shared o path's = its groups' wo_a slices' and wo_b's
  Fmts f_ffn, f_og, f_olc;
  bool w2_one = false;  // every expert's w2 has one format on all nodes (a row prepared on one node is read on another)
  NodeRep<float> q_norm;
  NodeRep<float> kv_norm;
  NodeRep<float> attn_sink;
  // compressor
  ColLinear c_wkv, c_wgate;
  NodeRep<float> c_norm;
  // indexer (index sources)
  ColLinear i_wq_b, i_wproj;
  // kv sources: index keys = k_norm(wk(latent)) from the compressor's RoPE-free latent (wk [index_dim][head_dim] bf16
  // in the checkpoint, fp32 replicated in the pack; k_norm [index_dim]). i_wk16: wk back in bf16 per node (every value
  // checked exact at load), what comp41_entries streams.
  NodeRep<float> i_wk, i_k_norm;
  NodeRep<uint16_t> i_wk16;
  // Engram (before the block): wkv E8S [dim·(hc+1)][(ngram-1)·heads·head_dim] column-parallel, q_weight / k_weight
  // [hc][dim] fp32 replicated; the n-gram tables are the pack's row files (config engram_tables)
  bool engram = false;
  ColLinear e_wkv;
  NodeRep<float> e_q, e_k;
  NodeRep<float> e_qk;  // q_weight · k_weight per element, per node (alloc_buffers): what the gate reads
  // moe
  ColLinear gate;
  NodeRep<float> gate_bias;
  std::vector<ColLinear> w1, w2, w3;  // [n_experts + 1] (last = shared)
  std::vector<std::array<PackedMat, 3>>
      gpu_only;                   // [n_experts + 1] full matrices stored in gpu.bin (data == null: none)
  std::vector<MoeCeepuq> ceepuq;  // [nnodes] the layer's CEEPUQ bases (load_ceepuq; empty: no CEEPUQ experts)
};

// Compressor state. Only the layer state update touches it (the last worker; rollback: the caller), so it lives in the
// memory of the last worker's node.
struct CompState {
  int ratio = 0, d = 0;    // d = output head dim
  float* kv = nullptr;     // [ratio][d]
  float* score = nullptr;  // [ratio][d]
  size_t n = 0;            // floats per array
  void init(NodeArena& a, int r, int dd) {
    ratio = r;
    d = dd;
    const size_t n2 = (size_t)r * d;
    if (!kv || n != n2) {
      n = n2;
      kv = (float*)a.alloc(n * 4, 64);
      score = (float*)a.alloc(n * 4, 64);
    }
    std::fill(kv, kv + n, 0.f);
    std::fill(score, score + n, -INFINITY);
  }
};

// A copy of a compressor state's values (snapshots, rollback records).
struct CompVals {
  std::vector<float> kv, score;
  void save(const CompState& s) {
    kv.assign(s.kv, s.kv + s.n);
    score.assign(s.score, s.score + s.n);
  }
  void load(CompState& s) const {
    if (!s.n) return;
    memcpy(s.kv, kv.data(), s.n * 4);
    memcpy(s.score, score.data(), s.n * 4);
  }
};

// The rows of a compressor state a verification step may overwrite (rollback restores them): the step's T rows, not
// the whole state (512 KB for ratio 128).
struct CompSave {
  std::vector<int> rows;
  std::vector<float> kv, sc;
  void save(const CompState& s, int pos, int T) {
    rows.clear();
    kv.clear();
    sc.clear();
    if (!s.ratio) return;
    const int r = s.ratio, d = s.d;
    for (int t = 0; t < std::min(T, r); ++t) {
      const int row = (pos + t) % r;
      rows.push_back(row);
      kv.insert(kv.end(), s.kv + (size_t)row * d, s.kv + (size_t)(row + 1) * d);
      sc.insert(sc.end(), s.score + (size_t)row * d, s.score + (size_t)(row + 1) * d);
    }
  }
  void restore(CompState& s) const {
    const int d = s.d;
    for (size_t k = 0; k < rows.size(); ++k) {
      memcpy(s.kv + (size_t)rows[k] * d, kv.data() + k * d, (size_t)d * 4);
      memcpy(s.score + (size_t)rows[k] * d, sc.data() + k * d, (size_t)d * 4);
    }
  }
};

struct LayerRecord {  // per-layer data recorded during a verification forward (for rollback)
  bool valid = false;
  int pos = 0, T = 0;
  std::vector<float> ckv, csc;    // raw compressor projections [T][..]
  std::vector<uint8_t> ring_old;  // ring entries (pos..pos+T-1) before window_commit
  CompSave cstate0;
  int n_comp0 = 0, n_icomp0 = 0;
};

struct LayerState {
  // KV cache (kv41.h): window entries kv41w (528 B in 640-B slots); compressed entries kv41c (288 B) and the index keys
  // exist on the kv sources only — comp / icomp / cstate stay empty on every other layer, which reads its source's
  // (LayerW::kv_src); n_icomp == n_comp (one index key per compressed position).
  // The window ring has one replica per node in its own memory: every node reads the whole ring in each attention
  // step, one entry per token is written (each node's thread 0 commits its replica: window_commit). Empty: a main
  // layer whose attention the GPU runs.
  std::vector<uint8_t*> win;   // per node: [window][kKvEntryBytes]
  StripedArray<uint8_t> comp;  // [max_comp][kKv41CompBytes], striped over nodes in runs of 64 entries (owner known)
  int n_comp = 0;
  CompState cstate;
  // index keys: fp4 entries
  StripedArray<uint8_t> icomp;  // grouped indexer cache, striped in whole 64-entry key blocks (4 groups)
  int n_icomp = 0;
};

// Dsv4Options::ceepuq_layers ("3,5-9"; "" = none listed) -> layer list (load_ceepuq and dsv4_ceepuq_pack_skip)
inline std::vector<int> parse_ceepuq_layers(const std::string& s) {
  std::vector<int> want;
  for (const char* p = s.c_str(); *p;) {
    char* end;
    const int a = (int)strtol(p, &end, 10);
    XENO_CHECK(end != p, "ceepuq_layers '{}': expected e.g. 3,5-9", s);
    int b = a;
    p = end;
    if (*p == '-') {
      b = (int)strtol(p + 1, &end, 10);
      XENO_CHECK(end != p + 1, "ceepuq_layers '{}': expected e.g. 3,5-9", s);
      p = end;
    }
    for (int l = a; l <= b; ++l) want.push_back(l);
    if (*p == ',')
      ++p;
    else
      XENO_CHECK(!*p, "ceepuq_layers '{}': expected e.g. 3,5-9", s);
  }
  return want;
}

}  // namespace xeno
