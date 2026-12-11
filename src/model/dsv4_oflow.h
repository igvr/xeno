// Prefill chunks: attention -> wo_a -> wo_b -> residual update as one dataflow per node (oflow_run). The rows of the
// chunk go through the stages in blocks of OFlow::kRows, and a stage takes a row block as soon as the stage before it
// has finished that block:
//   attention + the o activations (a token)              needs nothing
//   wo_a (a B block of the node's panels x a row block)  this node's attention of the block
//   the o_lora activations (a token)                     wo_a of the block on every node (ol's whole rows)
//   wo_b (B block x row block)                           this node's o_lora activations of the block
//   the copy to the other sockets' output rows           this node's wo_b of the block
//   hc_post + hc_pre_own (tokens of the socket's stream) the block in this socket's output rows from every node
// A thread first claims attention tokens while its node has any, then takes the first of the other stages, from the
// last one back, that has work for it — so it stays on a stage (and on the B block it has dequantised: GemmLargeKeep)
// while that has ready rows. One global barrier follows. Assignment only: the same kernels on the same values, every
// output element summed in the same order.
#pragma once
#include "model/dsv4_colpar.h"

namespace xeno {

struct OFlow {
  enum { kAtt, kWa, kPol, kWb, kMir, kStages };
  static constexpr int kRows = 64;
  PadI32 pol_cur, mir_cur;                            // next token of the token stages
  alignas(64) std::atomic<int> front[kStages];        // row blocks finished from block 0 on, per stage
  std::unique_ptr<PadI32[]> wa_cur, wb_cur;           // [B block] its next row block
  std::unique_ptr<std::atomic<int>[]> done[kStages];  // [row block] tokens (blocks, for wo_a / wo_b) finished
  std::vector<std::pair<int, int>> ba, bb;            // panel ranges of the B blocks of wo_a / wo_b
  int cap_rows = 0, cap_a = 0, cap_b = 0;
  int T = 0, NB = 0;

  static int tok(int r, int NB, int T) { return r >= NB ? T : r * kRows; }
  // the B blocks of the large-M GEMM over a matrix's panels (its last group takes the tail panels)
  static void blocks(const PackedMat& pm, std::vector<std::pair<int, int>>& v) {
    v.clear();
    const int P = pm.npanels(), gp = gemm_large_group_panels(pm.Kp), tail = gemm_large_tail_panels(pm.Kp);
    for (int pg = 0, np; pg < P; pg += np) {
      np = P - pg <= gp + tail ? P - pg : gp;
      v.emplace_back(pg, pg + np);
    }
  }
};

struct OFlowState {
  std::vector<std::unique_ptr<OFlow>> node;             // [node]
  std::unique_ptr<PadI32[]> hc;                         // [socket stream] the next token of its residual update
  const uint64_t keep_owner = gemm_large_keep_owner();  // this model's kept B blocks (GemmLargeKeep)
};

}  // namespace xeno
