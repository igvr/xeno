// CPU experts of a NUMA tensor-parallel MoE sub-layer (DeepSeek-V4.1-Flash). The experts' intermediate rows are split
// by node: the w1 / w3 node slices write their columns of h into a shared buffer, h is all-gathered through shared
// memory, and the w2 node slices write their rows of the output. Token codes: t·(A+1) + k (k < A: routed slot k of
// token t, k = A: the shared expert).
//
// Decode / verify steps (T <= kMoeDecodeT) are bandwidth-bound GEMVs: (expert, panel) tasks split by bytes (DDR-tier
// experts weighted by the DDR / HBM bandwidth ratio), each thread gathers its experts' activation rows; or the decode
// dataflow (moe_flow.h). Prefill chunks are compute-bound (the AMX brgemm from g_amx_min_m tokens per expert):
//  * the up projections' (expert, panel) sequence is split by estimated work (dequantisation per panel + tokens ×
//    panel GEMM), not bytes: routing is skewed, so a byte split leaves threads with hot experts behind;
//  * only the activation representation each expert's kernel reads is gathered (bf16 for brgemm, else the format's);
//  * h is prepared once per node in expert-major order straight from the fp32 rows, so the down projections read
//    contiguous rows instead of every thread re-gathering every expert's rows;
//  * with MoeCpuArgs::dyn both projections are task lists claimed through node-local cursors (moe_prefill_dyn.h).
// Every path computes every output with the same kernels on the same activation values: bit-identical results.
//
// CEEPUQ experts (WFmt::CEEPUQ parts: a node's row slice of a routed expert as a standalone trellis-coded record,
// kernels/cpu/ceepuq.h slice_record) live in the rotated basis of their layer (kernels/cpu/ceepuq_moe.h):
//  * input: x' = H·(s_h ∘ x) once per token and layer, int8 with a scale per (token, 128-block) (moe_cpu_ceepuq_x);
//  * up: (expert, strip) units in the same cost-balanced split as the panels; raw g' / u' rows into g_h / g_u (the
//    w1 / w3 node slices are cut at ring pairs, not 128-row blocks, so the block transforms wait for the all-gather);
//  * prep_h: per (128-block, 16 rows) unit g = s_i ∘ H g', u likewise, the SwiGLU, h' = H·(s_i ∘ h), int8 with the
//    routing weight in the block scale, expert-major;
//  * down: the canonical w2 row split; rows accumulate in a node-local rotated buffer and are un-rotated
//    (y = s_h ∘ H y', once per token and block) into g_out after a node barrier. A node's w2 rows are whole 128-row
//    blocks (checked at load).
// Their byte-split and prefetch ranges are byte ranges of their strips (ring pairs whole). A token's result does not
// depend on T: per-(token, block) activation scales, integer block sums and a per-row epilogue in both GEMMs, the same
// expert order per token.
#pragma once
#include "kernels/cpu/gemv.h"
#include "model/ceepuq_place.h"
#include "model/moe_flow.h"
#include "model/moe_tier.h"
#include "platform/dsa.h"
#include "platform/threadpool.h"
#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <vector>

namespace xeno {

namespace ceepuq { struct DecodeConsts; }

// Column-parallel linear: one row-slice per node.
struct ColLinear {
  int64_t N = 0, K = 0;
  std::vector<PackedMat> part;   // per node (N may be 0 for some nodes)
  std::vector<int64_t> row0;     // per node first row
  bool present = false;
  bool ddr = false;              // the slices live in the DDR tier
  PackedMat gfull;               // the full matrix in the pack's GPU segment (the slices are views of it), else empty
};

constexpr int kMoeDecodeT = kDecodeMaxT;  // chunks up to this many tokens take the decode path (GEMVs only)

// CEEPUQ experts of a layer, the node's view (node-local copies)
struct MoeCeepuq {
  const ceepuq::DecodeConsts* C = nullptr;  // decode constants of the model's tables
  const float* sh = nullptr;             // [dim] hidden-side signs of the layer (basis_signs side 0)
  const float* si = nullptr;             // [I] intermediate-side signs (side 1, every expert's P_e order)
};
// int8 activations of the CEEPUQ GEMMs (ceepuq_gemv.h): q [rows][K] (phase-permuted per 128-block), scales / block sums
// block-major: entry (row, cb) at cb·lds + row, lds a multiple of 16 (64 B-aligned arrays: a unit of 16 rows × one
// block owns whole cache lines). sb (x' only): the same scales / block sums row-major, [row][block], for the gathers
// of an expert's tokens and the one-row calls (a row's in K / 16 contiguous bytes, not a line per block and array).
struct CeepuqSB {
  float s;
  int32_t bsum;
};
struct CeepuqAct {
  int8_t* q = nullptr;
  float* s = nullptr;
  int32_t* bsum = nullptr;
  CeepuqSB* sb = nullptr;
  int lds = 0;
  int64_t K = 0;
};
constexpr int kCeepuqActPad = 16;  // rows of q readable past the last one (never written: whole 16-row groups are read)
size_t ceepuq_act_bytes(int rows, int64_t K, bool row_sb = false);
void ceepuq_act_bind(CeepuqAct& a, void* mem, int rows, int64_t K, bool row_sb = false);  // mem: 64 B-aligned, ceepuq_act_bytes
// The GEMM the CEEPUQ experts use: AMX when the CPU has AMX-INT8, else the AVX-512 VNNI path (bit-identical). Tests
// switch it (false: AVX-512; true: AMX at every M, needs amx_int8_available()).
void moe_ceepuq_set_amx(bool on);
// ColLinear of CEEPUQ node slices (WFmt::CEEPUQ parts): rows [16 s[n], 16 s[n + 1]) of an N × K matrix as the
// standalone record rec[n] of bytes[n] bytes (ceepuq::slice_record; null / 0 for a node without rows). The node strip
// ranges and the slice sizes / DDR-tier plan come from model/ceepuq_place.h.
ColLinear ceepuq_col(int64_t N, int64_t K, const std::vector<int>& s, const std::vector<const uint8_t*>& rec,
                  const std::vector<size_t>& bytes);

// A prefill expert phase's tasks (moe_prefill_dyn.h moe_tasks): (active expert, panel range of its node slice, cost)
struct MoeTask {
  int ai, pb, pe;
  double cost;
};
struct MoeTasks {
  std::vector<MoeTask> list[2];  // 0: node memory, 1: DDR tier
  double cost[2] = {0, 0};
  int ddr_threads(int L) const;  // threads that take the DDR list first
};

// Claim cursors of a node's prefill expert phases (MoeCpuArgs::dyn): the node's threads take (expert, panel range)
// tasks from lists, largest first, that the first of them to need a list makes for all. One node thread zeroes the
// cursors and the lists' states before the node barrier that precedes moe_cpu_up.
struct MoeDyn {
  alignas(64) std::atomic<int> up_mem{0};  // next task of the node-memory experts
  alignas(64) std::atomic<int> up_ddr{0};  // next task of the DDR-tier experts
  alignas(64) std::atomic<int> down_mem{0};
  alignas(64) std::atomic<int> down_ddr{0};
  // the phases' lists; state 0: not made, 1: being made, 2: ready
  alignas(64) std::atomic<int> up_state{0};
  alignas(64) std::atomic<int> down_state{0};
  MoeTasks up_tasks, down_tasks;
  // down projections (expert-major): the kernels' output rows dy [drow[ai] + i][R] (R = the node's w2 rows, whole
  // panels) for token i of active expert ai; code_row / code_ai [token code] = that row and ai (-1: not computed by
  // this node's CPU threads). The tables are written by node thread 0 in moe_cpu_prep_h before its first barrier.
  float* dy = nullptr;  // node-local, [max_chunk · (A + 1)][R] (the model allocates it; null: row-split down)
  int R = 0;
  std::vector<int> drow, code_row, code_ai;
  // [token code]: its row of MoeCpuArgs::gx_rows (-1: not a GPU-computed expert's) and that expert
  std::vector<int> code_g, code_gx;
  void reset() {
    up_mem.store(0, std::memory_order_relaxed);
    up_ddr.store(0, std::memory_order_relaxed);
    down_mem.store(0, std::memory_order_relaxed);
    down_ddr.store(0, std::memory_order_relaxed);
    up_state.store(0, std::memory_order_relaxed);
    down_state.store(0, std::memory_order_relaxed);
  }
};

// One MoE sub-layer on one node.
struct MoeCpuArgs {
  int T = 0, A = 0, I = 0, dim = 0;
  float swiglu_limit = 0;  // > 0: gate = min(gate, L), up = clamp(up, -L, L) (DeepSeek-V4)
  const ColLinear* w1 = nullptr;  // [slots] (index = expert id, last = shared)
  const ColLinear* w3 = nullptr;
  const ColLinear* w2 = nullptr;
  const std::vector<std::vector<int>>* tokens = nullptr;  // [slots] token codes per expert
  const std::vector<int>* active = nullptr;               // experts this node's CPU threads compute, in order
  const float* topw = nullptr;   // [T][A] routing weights
  const float* sgate = nullptr;  // [T] shared expert weight (nullptr = 1)
  const Act* act_x = nullptr;    // node-local, T rows: every kind the experts' formats read (+ bf16 for large M)
  Act* act_h = nullptr;          // node-local scratch, T·(A+1) rows
  // a prefill chunk's h rows of the pack experts prepared once per socket instead of by every node (null: act_h): the
  // socket's nodes read act_hp, and this thread is hp_tid of the hp_threads that prepare its rows
  Act* act_hp = nullptr;
  int hp_tid = 0, hp_threads = 1;
  float* g_h = nullptr;          // [T][A+1][I] shared: each node writes its I-slice
  float* g_out = nullptr;        // [T][dim] shared: each node writes its dim-slice
  // the same rows for the other socket's readers (nullptr: none): the prefill merge stores each block it completes
  // there too, past the caches, and sets far_done; a path that does not leaves the copy to the caller
  float* g_out_far = nullptr;
  mutable bool far_done = false;
  std::vector<int>* off = nullptr;  // node-local: first act_h row of each active expert (prefill layout)
  MoeDyn* dyn = nullptr;            // node-local: prefill phases claim their tasks dynamically (null: static splits)
  MoeFlow* flow = nullptr;          // node-local: the decode dataflow's state (moe_flow_*; null: the phased path)
  bool shared_cpu = true;           // the shared expert is computed by the CPU threads (false: the GPU has it; the
                                    // dataflow then has no pre tasks for it)
  MoeTier* tier = nullptr;          // node-local: the adaptive tiers of the CEEPUQ experts (null: the plan's tiers)
  int layer = 0;                    // the layer's index (the tier's key)
  bool tier_tick = true;            // the step's rows count for the tier's clock (a forward's first layer: once per token)
  // CEEPUQ experts (WFmt::CEEPUQ parts; all null when the layer has none)
  const MoeCeepuq* ceepuq = nullptr;      // the node's view of the layer's bases
  float* g_u = nullptr;             // [T][A+1][I] shared: their rotated up rows u' (their g' rows go to g_h)
  const CeepuqAct* ceepuq_x = nullptr;    // node-local, T rows × dim: x' (moe_cpu_ceepuq_x)
  const CeepuqAct* ceepuq_h = nullptr;    // node-local, ≥ T·A rows × I: their down inputs h', expert-major (moe_cpu_prep_h)
  // [nnodes] every node's ceepuq_h (one geometry), or null. Set, a prefill chunk's h' is prepared once for all the
  // nodes instead of once per node (moe_cpu_ceepuq_h_shared): node n prepares its nnodes-th of the (128-column block,
  // 16-row group) units in block-major order (the columns its own up projections wrote) into its own ceepuq_h, and a
  // node's down GEMMs gather their rows from the nodes that hold them. The same bytes as each node preparing every row.
  // Needs the same active experts and token lists on every node; moe_cpu_prep_h's first barrier is then barrier_all.
  const CeepuqAct* const* ceepuq_hn = nullptr;
  float* ceepuq_y = nullptr;           // [T][ceepuq_ld] node-local: their rotated down output y' of the node's w2 rows
                                    // only (entry of row r at r − the node's first row)
  int64_t ceepuq_ld = 0;               // its row stride, >= the node's w2 rows
  // prefill: routed experts computed on the GPU exactly as here (GpuMoe::set_exact_rows), not in `active`: *gx
  // ascending (the node's list, written by its routing thread), their down outputs in gx_rows (CEEPUQ: rotated, y'; row
  // stride dim; expert j's rows from (*gx_r0)[j] in its token order). The merge adds them into g_out / ceepuq_y at
  // their place in expert order, the order and the bits of computing them here, once gx_ready(gx_ctx) holds.
  const std::vector<int>* gx = nullptr;
  const std::vector<int>* gx_r0 = nullptr;
  const float* gx_rows = nullptr;
  bool (*gx_ready)(const void*) = nullptr;
  const void* gx_ctx = nullptr;
  int gxn() const { return gx ? (int)gx->size() : 0; }
};

// CEEPUQ layers: x' = H·(s_h ∘ x) of the T rows of x (stride dim) → out, int8 per (token, 128-block). Units of (block,
// 16 tokens) split over the node threads ltid >= t0 (the others return at once); no barrier: the caller's next node
// barrier publishes it, before moe_cpu_up.
void moe_cpu_ceepuq_x(WorkerCtx& w, const MoeCeepuq& t, const float* x, int T, int dim, const CeepuqAct& out, int t0);

// up projections of the node's I-slice → g_h (no barrier at the end)
void moe_cpu_up(WorkerCtx& w, const MoeCpuArgs& a);
// h rows of the active experts → act_h (CEEPUQ experts: h' → ceepuq_h), after the all-gather barrier; ends with a
// node barrier
void moe_cpu_prep_h(WorkerCtx& w, const MoeCpuArgs& a);
// a's CEEPUQ down inputs are prepared once for all nodes (MoeCpuArgs::ceepuq_hn set, a prefill chunk)
bool moe_cpu_ceepuq_h_shared(const MoeCpuArgs& a);
// down projections of the node's dim-slice → g_out (no barrier at the end; with active CEEPUQ experts one node barrier
// inside, which every thread of the node reaches)
void moe_cpu_down(WorkerCtx& w, const MoeCpuArgs& a);

}  // namespace xeno
