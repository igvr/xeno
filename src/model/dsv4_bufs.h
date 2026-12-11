// The shared (global) row buffers of a layer step, read by every node. Column-parallel linears write their node's
// columns, a global barrier then makes the whole rows visible ("all-gather by shared memory"). The arena interleaves
// its pages over the nodes: every node's threads read and write these rows, and on one node they would leave that
// node with less room than the others for the experts (which are split evenly). Rows are T_max unless noted; with the
// attention on the GPU the attention rows are the few the CPUs compute and the compressor / indexer ones are absent.
#pragma once
#include "model/dsv4_parts.h"

namespace xeno {

struct SharedBufs {
  NodeArena arena{0, size_t(8) << 20};
  float* qa = nullptr;       // [T][q_lora]
  float* kv = nullptr;       // [T][head_dim]
  uint8_t* kve = nullptr;    // [T][kKvEntryBytes] compact window entries of the chunk's kv (what attention reads)
  float* ckv = nullptr;      // [T][head_dim] compressor projections (main layers)
  float* csc = nullptr;      // [T][head_dim] compressor gate scores (main layers)
  float* iw = nullptr;       // [T][index_heads] indexer head weights (main layers)
  float* q = nullptr;        // [T][n_heads][head_dim]
  float* iq = nullptr;       // [T][index_heads][index_dim]
  int8_t* iq8 = nullptr;     // [T][index_heads][index_dim] 2·fp4 query values (exact int8; VNNI indexer)
  float* iqs = nullptr;      // [T][index_heads][index_dim/32] their scales
  int32_t* iqsum = nullptr;  // [T][index_heads][index_dim/32] block sums (u8-offset correction)
  uint16_t* iq16 = nullptr;  // [T][index_heads][index_dim] bf16 indexer queries (bf16 indexer), written per node's
                             // heads in run_layer's q post, read by every node after the q-ready barrier
  float* ol = nullptr;       // [T][o_groups * o_lora]
  float* out = nullptr;      // [T][dim] sub-layer output rows (decode buffer set 0)
  float* out2 = nullptr;     // [kDecodeMaxT][dim] the same of decode buffer set 1 (forward_multi / forward_split)
  float* gate = nullptr;     // [T][n_experts]
  float* h = nullptr;        // [T][n_active + 1][moe_inter]
  float* u = nullptr;        // [T][n_active + 1][moe_inter] CEEPUQ experts' rotated up rows (CEEPUQ layers only)
  int32_t* sel = nullptr;    // [T][max_sel] selected compressed indices (absolute), main layers
  int32_t* nsel = nullptr;   // [T]
  // a prefill chunk's h rows, one copy per socket in its first node's act_hp (MoeCpuArgs::act_hp): per node that
  // first node, the socket's first worker and its worker count
  std::vector<int> hp_node0, hp_tid0, hp_nthr;
};

}  // namespace xeno
