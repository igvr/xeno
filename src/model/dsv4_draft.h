// The DSpark drafter's state (model.py DSparkBlock). DSV4.1's markov_head.{embed,head} are stored as markov_w1 /
// markov_w2: stage 0 holds main_proj [dim][n_target·dim] + main_norm [dim]; the last stage the norm [dim], the Markov
// embedding markov_w1 [vocab][rank] (raw bf16 row slices, one per node), the Markov head markov_w2 [vocab][rank] and
// the confidence proj [1][dim + rank] (drafter_check verifies all of them at load).
#pragma once
#include "model/dsv4_parts.h"

namespace xeno {

struct MarkovW1Slice {
  int64_t r0, r1;
  const uint16_t* p;
};

// A drafter ingest: rows [r0, n) of the last forward's kept main hidden (mhid: row r0) at positions pos0 + row of
// conversation conv. A decode step's ingests are kept pending, one per conversation of the step in the order of their
// rows, and made in one job at the head of the next draft call; every other call that reads or writes what they
// touch makes them first (ingest_flush).
struct DraftIngest {
  int conv = 0, pos0 = 0, n = 0, r0 = 0, m = 0;
  const float* mhid = nullptr;
};

// a row of the ingests a job makes: its main hidden, its position, its conversation's drafter states (by stage) and
// RoPE rows; ring: its entry stays in the ring (the last `window` rows of its ingest)
struct DraftIngestRow {
  const float* mh;
  int pos;
  bool ring;
  LayerState* st;
  const RopeWindow *win, *comp;
};

struct DrafterState {
  ColLinear main_proj, markov_w2;
  NodeRep<float> main_norm, norm, conf;
  std::vector<MarkovW1Slice> w1;  // markov_w1 node slices, ascending, covering [0, vocab)
  WFmt markov_fmt = WFmt::BF16;   // markov_w2's format (the Markov embedding is prepared for it)
  Fmts f_mh, f_mx;                // activation formats of main_proj's input / main_x (the stages' wkv)
  // a draft's blocks and head pass read int8 activations where the model reads int16 ones (drafts are verified)
  bool i8 = false;
  // [mh_rows][n_target · dim] main hidden (mean over the hc copies) at the target layers: the last mh_rows rows of a
  // forward (row t at t − mh_t0). Of an ingest only the last `window` rows survive in the ring, so a prefill chunk
  // keeps window rows, not T.
  float* mainh = nullptr;
  int mh_rows = 0, mh_t0 = 0;
  bool mh_planned = false;       // the last forward kept fewer rows than its last mh_rows (decoder row windows)
  int mh_row0 = 0;               // forward_multi: the current conversation's first row of the step
  std::vector<int> target_slot;  // [main layer] its index among dspark_target_layers (-1: none)
  float* dx = nullptr;           // [dspark_block][dim] the head norm's raw input (confidence input)
  float* logits = nullptr;       // [dspark_block][vocab]
  float* bias = nullptr;         // [vocab] Markov-head bias of one draft position
  VocabPar vpar;                 // parallel argmax / softmax over the logits
  int pos = -1;                  // >= 0 while the drafter's blocks run: the committed position
  std::vector<DraftIngest> ing_pend;
  std::vector<DraftIngestRow> ing_rows;
};

}  // namespace xeno
