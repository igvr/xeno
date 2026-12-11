// Decoder row windows of a prefill (the reference engine calls these layers "YOCO consumers"). The layers after the
// last kv source (dec0) read one compressed cache — the source's, made from its input for every position — and add
// nothing to it, so what a position leaves behind in such a layer is its window entry alone. From the end of a prefill
// backwards: the last layer runs the rows whose logits are read; layer l runs the last e(l) = e(l + 1) + window − 1
// rows, and the window − 1 rows before those run it only as far as their window entry (run_layer's kv_only). The same
// function as running every row, in other row batches: bit-identical wherever a row's result does not depend on the
// rows it is computed with. After a forward (or a span of them) every ring and cache holds what an every-row prefill
// leaves, in every byte a later step reads.
//  * No batch has fewer than kYocoMinT rows: the decode path's GEMVs (<= kDecodeMaxT rows), colpar's token split
//    (2 x 16 rows) and the GPU's tensor-core expert path (32 rows) round differently from a whole chunk's kernels, so
//    a layer's row sets are widened to it with rows nothing reads.
//  * prefill_keep = N (APPROXIMATE, off by default): the layers after dec0 run only the last N rows of a prefill
//    (N >= window), their windows cut there (win_lo); dec0 keeps exact windows.
#pragma once
#include "model/dsv4_parts.h"

namespace xeno {

// The positions the next forwards feed in order (Dsv4Model::prefill_span); a forward outside one is its own span.
struct PrefillSpan {
  int begin = -1, end = -1, next = -1, n_out = 0;
  bool active() const { return end > 0; }
};

// The rows of the current forward per layer (plan_rows; meaningful from dec0 up when `on`): the last no[l] rows of
// the chunk run layer l, the last nk[l] >= no[l] publish their window entry there; need[l] <= no[l] are the rows whose
// output in l is the model's (the rest only keep the batch on the prefill kernels).
struct RowPlan {
  bool on = false;
  std::vector<int> no, nk, need;
};

struct RowWindows {
  // the default of Dsv4Options::Hooks::row_window_min_rows
  static constexpr int kYocoMinT = 32;
  static_assert(kYocoMinT > kDecodeMaxT, "a row plan's batches stay on the prefill path");
  static_assert(kYocoMinT == Dsv4Options::Hooks{}.row_window_min_rows);
  int prefill_keep = 0;  // Dsv4Options::prefill_keep
  int dec0 = -1;         // the last kv source when the layers after it qualify (v41_setup), else -1: no row windows
  // what the forwards ran since the load (Dsv4Model::row_stats): token-layers fed, of them run whole, and rows that
  // only published their window entry; plan_*: the same over the forwards a row plan cut since the last report
  uint64_t fed = 0, run = 0, kv = 0;
  uint64_t plan_fed = 0, plan_run = 0, plan_kv = 0, plan_rows_in = 0;
  PrefillSpan span;
  bool owed = false;  // forwards of the span left rows to its later ones: the state is whole only at the span's end
  RowPlan plan;
  int64_t win_lo = -1;  // approximate mode: window positions below it are invisible in the layers after dec0
  // The chunk row at index 0 of the buffers that carry rows from layer to layer — x_hc, the carried pre-mix, the
  // index sources' selections (sel / nsel) and the candidate masks: a layer that runs the rows from `base` on sees
  // them as rows 0 .. T − base of a shorter chunk at pos + base. Moved inside the pool job between two global
  // barriers (rebase), back to 0 after it.
  int row_base = 0;
};

}  // namespace xeno
