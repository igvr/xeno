// Decode dataflow of the MoE sub-layer (MoeCpuArgs::flow; decode / verify steps, prefill chunks take the phased path).
// The phased path runs gate -> barrier_all -> routing -> barrier_node -> up -> barrier_all -> prep_h -> barrier_node
// -> down -> barrier_node -> un-rotation -> barrier_all: every phase waits for the slowest thread of the node or of the
// machine. Here the sub-layer is one task graph per node, from the node barrier that publishes the FFN input to the
// global barrier that ends it:
//  * gate: the static panel split; a node's completion is an epoch the routing threads of every node wait for;
//  * the shared expert's up projections do not depend on the routing: the node's threads claim its panel-range tasks
//    while thread 0 waits for the gate and routes (pre tasks);
//  * routed experts' up projections: each expert is pieces of a few panels behind a cursor, in active order; the last
//    `stage_threads` threads take the DDR-tier experts first, so the DDR channels stream beside the HBM for the whole
//    sub-layer. A node's completion of an expert is an epoch;
//  * an expert whose up projections are complete on every node is prepared (one thread per node: its h rows, or the
//    CEEPUQ block transforms h') and multiplied by w2 in (expert, chunk) units of the node's output rows, in any
//    order: a unit's rows wait in MoeFlow::part until the chunk's last unit is computed, and that thread adds the
//    experts' rows in active order — every output row sums the experts in the order of the static loop;
//  * CEEPUQ layers: a 128-row block is un-rotated into g_out by the thread that completes its last chunk.
// Assignment only: the same kernels on the same values in the same order per output element, bit-identical to the
// phased path. Epochs: a node counts its flow steps (MoeFlow::epoch) and every node runs the same sequence of steps,
// so "node n finished X of this step" is "its epoch for X equals mine": nothing is reset across nodes.
#pragma once
#include "model/moe_tier.h"
#include "platform/threadpool.h"
#include <atomic>
#include <cstdint>
#include <memory>
#include <vector>

namespace xeno {

struct MoeCpuArgs;

struct MoeFlowShared {  // one per model
  // 64-bit epochs: a slot of `up` is rewritten only by steps with that many active experts, so a stale entry must
  // never compare as reached; a 32-bit count of sub-layer steps wraps in days of generation
  struct alignas(64) Epoch { std::atomic<uint64_t> v{0}; };
  struct alignas(64) Line { std::atomic<uint64_t> v[8]; };
  int nnodes = 0, lines = 0;
  std::vector<Epoch> gate, shared;  // [nnodes] the node's gate rows / shared-expert up rows are complete
  std::vector<Line> up;             // [nnodes][lines]: entry ai = the node's up rows of active expert ai are complete
  void init(int nn, int slots) {
    nnodes = nn, lines = (slots + 7) / 8;
    gate = std::vector<Epoch>(nn);
    shared = std::vector<Epoch>(nn);
    up = std::vector<Line>((size_t)nn * lines);
    for (Line& l : up)
      for (auto& e : l.v) e.store(0, std::memory_order_relaxed);
  }
  std::atomic<uint64_t>& at(int n, int ai) { return up[(size_t)n * lines + (ai >> 3)].v[ai & 7]; }
};

struct MoeFlow {  // node-local
  struct alignas(64) Count { std::atomic<int> v{0}; };
  MoeFlowShared* sh = nullptr;
  int slots = 0, max_chunks = 0;
  // written by node thread 0 before the node's threads read them (moe_flow_pre: before the node barrier that publishes
  // the FFN input; moe_flow_routed: before it stores `routed`)
  uint64_t epoch = 0;
  int nact = 0, nchunks = 0;
  bool ceepuq = false, ceepuq_layer = false;
  // the shared expert's up tasks: task i = panels [i pre_pp, min(pre_np, (i + 1) pre_pp)) of its node slice
  int pre_n = 0, pre_pp = 1, pre_np = 0;
  std::vector<int> toff;               // first ceepuq_h row of each active expert
  std::vector<int> hoff;  // [nact + 1] first act_h row of each active expert (the step's rows are expert-major)
  std::vector<std::vector<int>> pre_tokens;  // [expert slots]: the shared slot's token codes of this step (the
                                             // routing thread rebuilds the real lists while the pre tasks run)
  // the step's state
  Count pre_cur, pre_left, gate_left, x_left, chunks_left;
  alignas(64) std::atomic<uint64_t> x_ready{0};
  alignas(64) std::atomic<uint64_t> routed{0};
  std::unique_ptr<std::atomic<int>[]> up_left;      // [slots] the expert's up pieces not finished on this node
  std::unique_ptr<std::atomic<uint8_t>[]> prep;     // [slots] 0, 1 = being prepared, 2 = this node's rows ready
  std::unique_ptr<Count[]> pb_cur, pb_left;         // [slots] a CEEPUQ expert's 128-column blocks: next / not prepared
  std::unique_ptr<std::atomic<int>[]> blk_left;     // [chunks] chunks of a 128-row block not finished (CEEPUQ)
  // The down projections are (expert, chunk) units in any order: a ready expert's chunks are claimed through its
  // cursor, DDR experts first by the threads that took the DDR up pieces first, so the DDR channels stream beside the
  // HBM in the down projections too (a row split would make every thread hit the DDR tier at once). A unit's rows wait
  // in `part` ([token code][part_ld], node-local) until the chunk's last unit is computed; that thread then adds the
  // experts' rows in active order (the static loop's order per output element) and un-rotates a finished CEEPUQ block.
  float* part = nullptr;  // the model allocates it: [kMoeDecodeT · (A + 1)][part_ld]
  int64_t part_ld = 0;
  std::unique_ptr<Count[]> dn_cur;                  // [slots] next chunk of the active expert's w2
  std::unique_ptr<std::atomic<int>[]> chunk_left;   // [chunks] units of the chunk not computed
  // Up side: every active expert's up projections are `up_n` pieces of `up_pp` panels behind a cursor, claimable once
  // `up_open` is set: at once for node-memory and plain DDR experts, once its w1 / w3 copies are complete for an
  // expert the node's threads promote into node memory (MoeTier). kind: 0 node memory, 1 DDR tier read in place,
  // 2 promoted this step by the node's threads, 3 the shared expert's pre tasks.
  std::vector<uint8_t> kind;                        // [slots]
  std::vector<int> up_n, up_pp;                     // [slots]
  std::unique_ptr<Count[]> up_cur;                  // [slots]
  // Read-ahead of the experts a step is expected to route (moe_flow_predict, moe_flow_ahead_ranges): the expert and
  // the node thread that read its first up piece / down chunk; piece j is thread (base + j) % threads' own. The step
  // gives a thread its own pieces first (what it read is in its cache, nowhere else); every piece is still claimed
  // once, by its owner or through the cursors (a bit per piece in up_mask / dn_mask).
  static constexpr int kAhead = 40, kMaskW = 4;
  int ahead_n = 0;
  int ahead_ex[kAhead] = {}, ahead_up[kAhead] = {}, ahead_dn[kAhead] = {};
  std::vector<int> up_own, dn_own;                              // [slots] the active expert's bases this step, or -1
  std::unique_ptr<std::atomic<uint64_t>[]> up_mask, dn_mask;    // [slots][kMaskW]
  // Up pieces computed ahead of the routing (moe_flow_spec): while node thread 0 routes, every other thread computes
  // its own pieces (the ones it read ahead) of the predicted experts for the rows they were predicted for: raw gate /
  // up rows (before SwiGLU: the routing weight is not known yet) into spec_g / spec_u. The predicted row of rank i (of
  // spec_rows[k]'s rows, ascending) of prediction k is at (k·kSpecRows + i)·spec_ld, columns from the node slice's
  // first. The step takes a piece through its own claim (flow_up_piece): rows computed ahead are copied (CEEPUQ) or
  // finished with SwiGLU (pack experts), the others computed as usual. A row's sums do not depend on the rows beside
  // it in a call: the same bits. A piece's state: 0 not started, 1 being computed, 2 done, 3 claimed by the step first.
  static constexpr int kSpecRows = 8, kSpecPieces = 32;
  std::atomic<int> spec_n{0};                       // predicted experts with pieces to compute ahead (0: none)
  uint32_t spec_rows[kAhead] = {};                  // [prediction] the rows it is predicted for (bit t)
  std::unique_ptr<std::atomic<uint8_t>[]> spec_st;  // [kAhead][kSpecPieces]
  float* spec_g = nullptr;                          // the model allocates them: [kAhead][kSpecRows][spec_ld]
  float* spec_u = nullptr;
  int64_t spec_ld = 0;
  std::vector<int> spec_k;                          // [slots] the active expert's prediction this step, or -1
  std::unique_ptr<std::atomic<uint8_t>[]> up_open;  // [slots]
  std::unique_ptr<std::atomic<uint8_t>[]> w2_ok;    // [slots] the expert's w2 may be read (staged: its copy is complete)
  struct Stage {                                    // an expert's records being copied to the other tier (MoeTier)
    int ai = 0;
    PackedMat* pm[3] = {nullptr, nullptr, nullptr};  // the parts that point at the copy once it is complete
    const uint8_t* src[3] = {nullptr, nullptr, nullptr};
    uint8_t* dst[3] = {nullptr, nullptr, nullptr};
    size_t bytes[3] = {0, 0, 0};
    int nch[3] = {0, 0, 0};                         // copy chunks per record
  };
  std::vector<Stage> stage;                         // [nstage]
  int nstage = 0;
  std::unique_ptr<Count[]> c1_cur, c1_left, c2_cur, c2_left;  // [slots, by stage index] w1 + w3 chunks / w2 chunks
  int stage_threads = 0;                            // the node's last threads that take DDR pieces and copy units first
  // the step's demotions by the node's threads: node-memory records into free DDR slots (streaming stores), all three
  // records behind one cursor; nothing waits for them but the end of the sub-layer
  std::vector<Stage> move;                          // [kMoeTierMoves]
  int nmove = 0;
  std::unique_ptr<Count[]> mv_cur, mv_left;         // [kMoeTierMoves]
  Count moves_left;                                 // moves not complete
  void init(MoeFlowShared* s, int nslots, int expert_slots, int node_panels);
};
// w2 panels per down unit: two CEEPUQ ring pairs, 2 units per 128-row block. A unit's fixed work (the scan, the
// readiness check, the gather, a copy and an atomic) against ~10 units per expert and node to balance 14 threads.
constexpr int kMoeFlowChunk = 4;
static_assert(8 % kMoeFlowChunk == 0 && kMoeFlowChunk % 2 == 0, "whole ring pairs; a CEEPUQ block un-rotates when its last unit lands");

struct MoeRange {
  const uint8_t* p;
  size_t n;
};

// `shared` = the shared expert's slot (always active, its up projections independent of the routing). Call order on a
// node:
//   thread 0, before the node barrier that publishes the FFN input:   moe_flow_pre
//   every thread after that barrier: its gate panels, moe_flow_gate_done; its x' share (CEEPUQ), moe_flow_x_done;
//     then thread 0: moe_flow_gate_wait, the routing, moe_flow_routed; the others: moe_flow_pre_up
//   every thread: moe_flow_wait (left-over pre tasks, the predicted experts' up pieces until the routing is published,
//     then the routing and x'), moe_flow_up, moe_flow_down
// moe_flow_down returns when the node's rows of g_out are complete; the caller's global barrier ends the sub-layer.
void moe_flow_pre(WorkerCtx& w, const MoeCpuArgs& a, int shared);
void moe_flow_gate_done(WorkerCtx& w, MoeFlow& f);
void moe_flow_x_done(WorkerCtx& w, MoeFlow& f);
void moe_flow_gate_wait(WorkerCtx& w, MoeFlow& f);
void moe_flow_pre_up(WorkerCtx& w, const MoeCpuArgs& a, int shared);
void moe_flow_routed(WorkerCtx& w, const MoeCpuArgs& a, int shared);
void moe_flow_wait(WorkerCtx& w, const MoeCpuArgs& a, int shared);
// (moe_flow_wait's) the predicted experts' up pieces ahead of the routing (MoeFlow::spec_*)
void moe_flow_spec(WorkerCtx& w, const MoeCpuArgs& a);
// Read-ahead. moe_flow_predict (node thread 0, then a node barrier): the experts the node's next step is expected to
// route, best first; CPU experts only, those without rows on the node are dropped. rows (null: every row of the step):
// bit t set = the expert is predicted for row t (moe_flow_spec's rows). moe_flow_ahead_ranges (every thread after that
// barrier): the byte ranges of this thread's own pieces of their records on its node (w1 / w3 pieces, then w2 chunks
// unless !down), at most `max`; returns their number. The step's moe_flow_routed takes the prediction.
void moe_flow_predict(WorkerCtx& w, const MoeCpuArgs& a, const int32_t* ex, const uint32_t* rows, int n);
int moe_flow_ahead_ranges(const WorkerCtx& w, const MoeCpuArgs& a, MoeRange* out, int max, bool down = true);
void moe_flow_up(WorkerCtx& w, const MoeCpuArgs& a);
void moe_flow_down(WorkerCtx& w, const MoeCpuArgs& a, int shared);

}  // namespace xeno
