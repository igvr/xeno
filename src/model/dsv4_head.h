// The output head (final norm + LM head, its int8 copy, the greedy choice per row) and the token embedding.
#pragma once
#include "model/dsv4_parts.h"

namespace xeno {

// n rows of a node's stream and of its carried pre-mix (the head's input)
struct HeadRows {
  const float* x;    // [n][hc][dim]
  const float* pre;  // [n][hc]
  int n;
};

// a worker's first maximum over its static rows of one logits row (head_argmax)
struct ArgmaxSlot {
  float mx;
  int32_t idx;  // -1: no rows on this thread, -2: a NaN among them
};

struct HeadState {
  // The head's int8 copy (kernels/cpu/head_q8.h): Q8B panels of every node's bf16 rows in node memory, their row
  // norms. A greedy-only head pass takes it for its approximate logits and recomputes the rows whose bound reaches the
  // largest; the drafter's head pass takes it alone (drafts are verified).
  ColLinear w;          // the LM head (BF16 = the checkpoint's values)
  NodeRep<float> norm;  // the final norm
  ColLinear q8;
  std::vector<NodeAlloc> q8_mem;     // [node] panels + norms
  std::vector<HeadQ8Norms> q8_norm;  // [node] its rows' norms
  std::vector<double> q8_bytes;      // [node] bytes held (the fit's embed / head item)
  bool q8_held = false;              // the copy is allocated
  std::vector<float> q8_slot;        // [row < kDecodeMaxT][worker] largest lower bound of the worker's rows
  bool greedy = false;               // set_greedy_only, for the next forward
  bool greedy_now = false;           // the forward in progress
  // The greedy choice of each logits row of a decode / verify step, from the head pass's job: every worker its static
  // rows' first maximum, combined on the caller's thread (logits_argmax) when the sampler would pass over the row.
  std::vector<ArgmaxSlot> am_slot;  // [row < kDecodeMaxT][worker]
  const float* am_lg = nullptr;     // the logits the last forward wrote with them, am_rows rows
  int am_rows = 0;
  bool am_want = false;  // this forward makes them
};

// a node's slice of the embedding rows (embed_index): a token's row is found without the pack's tensor map
struct EmbedSlice {
  int64_t r0 = 0, r1 = 0;
  const uint8_t* base = nullptr;
  uint32_t gt = 0;  // the GGUF type of a GGUF-backed pack's rows (ggml's values)
  size_t rb = 0;    // bytes per row
  bool gguf = false;
};

// token embedding rows: the nodes' slices of the pack, or embed.bin through an HBM row cache
struct Embedding {
  std::unique_ptr<RowFile> file;
  std::vector<EmbedSlice> segs;
};

}  // namespace xeno
