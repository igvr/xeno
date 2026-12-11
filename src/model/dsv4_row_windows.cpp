// DSV4.1: decoder row windows of a prefill (dsv4_row_windows.h): the row plan of a forward and the prefill span.
#include "model/dsv4_impl.h"

namespace xeno {

// The row plan of a forward. The forward feeds rows [pos, pos + T) of a span [P0, P1): the announced one
// (prefill_span) when it continues it, else itself; ra rows of the span follow it. Layer l runs the rows within e(l)
// of the span's end, e(last) = the rows whose logits are read (0 for a span that ends in a snapshot: its last layer
// only publishes), e(l) = e(l + 1) + window − 1; the rows within e(l) + window − 1 publish their window entry in l; at
// dec0 every row does. Approximate mode (prefill_keep): both capped at the span's last N rows, the windows of the
// layers after dec0 cut there (win_lo).
// No batch below mb = Hooks::row_window_min_rows rows: the rows that run a layer are widened into the rows that only
// publish (their entry is the same either way; their output there is not the model's and nothing reads it), the
// publishing rows into the rows before them (entries at positions no row attends: every reader starts window − 1 rows
// later), and fewer than mb publishing rows run the layer with the others.
void Dsv4Model::Impl::plan_rows(int pos, int T, int need_out) {
  rowwin.plan.on = false;
  rowwin.win_lo = -1;
  drafter.mh_planned = false;
  drafter.mh_t0 = T - std::min(T, drafter.mh_rows);
  if (rowwin.span.active() && (pos != rowwin.span.next || pos + T > rowwin.span.end)) {
    XENO_CHECK(!rowwin.owed,
               "forward of {} rows at {} inside the prefill span [{}, {}) fed up to {}: its rows were planned for "
               "forwards in order up to its end (Dsv4Model::prefill_span)",
               T, pos, rowwin.span.begin, rowwin.span.end, rowwin.span.next);
    rowwin.span = PrefillSpan{};
  }
  // validation hooks and teacher-forced inputs see every row of every layer; a recorded (verify) forward keeps its rows
  // for the rollback. A span that already left rows to its later forwards is finished by its plan whatever the hook
  // says now (it may change between requests; a cancelled one's retry may follow)
  const bool eligible = (m->opt_.hooks.row_windows || rowwin.owed) && rowwin.dec0 >= 0 && !recording && !m->on_layer &&
                        !m->on_layer_mix && !m->layer_input && !m->on_topk && !m->on_route && !m->on_gate &&
                        !m->route_input && !m->x_hc_input && !m->pre_mix_input;
  if (!eligible) {
    XENO_CHECK(!rowwin.owed,
               "prefill span [{}, {}): a forward that runs every row (hooks / recording) after forwards that did not",
               rowwin.span.begin, rowwin.span.end);
    return;
  }
  const int W = c.window;
  const int64_t P0 = rowwin.span.active() ? rowwin.span.begin : pos,
                P1 = rowwin.span.active() ? rowwin.span.end : (int64_t)pos + T;
  const int64_t ra = P1 - ((int64_t)pos + T);
  const int64_t e_last = std::max(0, rowwin.span.active() ? rowwin.span.n_out : need_out);
  int64_t N = INT64_MAX / 4;
  if (const long keep = rowwin.prefill_keep; keep > 0 && P1 - P0 > std::max<long>(keep, W)) {
    N = std::max<long>(keep, W);
    rowwin.win_lo = P1 - N;
  }
  const int mb = std::max(1, m->opt_.hooks.row_window_min_rows);
  if (T < mb) return;  // every row through every layer (a cut of the approximate mode stays: win_lo)
  rowwin.plan.no.assign(L.size(), T);
  rowwin.plan.nk.assign(L.size(), T);
  rowwin.plan.need.assign(L.size(), T);
  const int nv = hi - lo + 1;
  for (int i = nv - 1; i >= rowwin.dec0 - lo; --i) {
    const int l = lo + i;
    // a span that reads no logits runs no row in the last layer, and is counted back from one row all the same:
    // the last `window` rows publish there and reach the drafter (a whole ring at the span's end, not one whose
    // oldest entry waits to be overwritten by the next row)
    const int64_t ek = std::max<int64_t>(e_last, 1) + (int64_t)(W - 1) * (nv - i),
                  e = i == nv - 1 ? e_last : ek - (W - 1);
    int no = (int)std::clamp<int64_t>(std::min(N, e) - ra, 0, T);
    int nk = l == rowwin.dec0 ? T : (int)std::clamp<int64_t>(std::min(N, ek) - ra, 0, T);
    rowwin.plan.need[l] = no;
    if (nk > 0 && nk < mb) nk = mb;
    if (no > 0 && no < mb) no = std::min(mb, nk);
    if (nk > no && nk - no < mb) no = nk;
    rowwin.plan.no[l] = no;
    rowwin.plan.nk[l] = nk;
    rowwin.plan.on |= no < T;
  }
  XENO_CHECK(need_out <= rowwin.plan.need[hi],
             "forward of {} rows at {}: logits of {} rows, but the prefill span [{}, {}) reads {} "
             "at its end (Dsv4Model::prefill_span's n_out)",
             T, pos, need_out, rowwin.span.begin, rowwin.span.end, rowwin.span.n_out);
  if (!rowwin.plan.on) return;
  // DSpark main hidden = the target layers' inputs: the rows whose output of the layer before is the model's
  int mh_n = std::min(T, drafter.mh_rows);
  for (int l : c.dspark_target_layers)
    if (l > rowwin.dec0 && l < c.n_layers) mh_n = std::min(mh_n, rowwin.plan.need[l - 1]);
  drafter.mh_planned = mh_n < std::min(T, drafter.mh_rows);
  drafter.mh_t0 = T - mh_n;
}

void Dsv4Model::Impl::span_set(int begin, int end, int n_out) {
  if (rowwin.owed) {
    XENO_CHECK(span_continues(begin, end, n_out),
               "prefill_span({}, {}, {}) while the span [{}, {}) (logits of {} rows) is fed "
               "only up to {}: it can be continued from there to an end no earlier, or dropped by reset()",
               begin, end, n_out, rowwin.span.begin, rowwin.span.end, rowwin.span.n_out, rowwin.span.next);
    rowwin.span.end = end;  // begin stays: the rows before `begin` were planned from it (prefill_keep's cut)
    rowwin.span.n_out = n_out;
    return;
  }
  rowwin.span = PrefillSpan{};
  if (end <= begin) return;
  rowwin.span.begin = rowwin.span.next = begin;
  rowwin.span.end = end;
  rowwin.span.n_out = n_out;
}

// after a forward: the span's cursor, and whether the state waits for the span's later forwards
void Dsv4Model::Impl::span_advance(int pos, int T) {
  if (!rowwin.span.active()) return;
  rowwin.span.next = pos + T;
  if (rowwin.span.next >= rowwin.span.end) {
    rowwin.span = PrefillSpan{};
    rowwin.owed = false;
  } else if (rowwin.plan.on) {
    rowwin.owed = true;
  }
}

// An unfinished span may only be continued, from where it stands, to an end no earlier than the one it was planned
// for (counted without the rows whose logits are read: every layer's rows are counted back from there). The rows such
// a span needs of the positions already fed are then among the rows the first plan ran — what a request cancelled
// inside its prefill leaves for its retry, or for any prompt that extends the same tokens further.
bool Dsv4Model::Impl::span_continues(int begin, int end, int n_out) const {
  return rowwin.owed && begin == rowwin.span.next &&
         end - std::max(0, n_out) >= rowwin.span.end - std::max(0, rowwin.span.n_out);
}

// the state changed under the plan (reset, a restored snapshot, an imported conversation): no span, nothing owed
void Dsv4Model::Impl::span_drop() {
  rowwin.span = PrefillSpan{};
  rowwin.owed = false;
}

void Dsv4Model::Impl::rows_report() {
  if (!rowwin.plan_fed) return;
  spdlog::debug(
      "decoder row windows: {} prompt rows in the forwards they cut, {} of {} token-layers run ({:.1f} %), + {} "
      "rows of window KV only",
      (unsigned long long)rowwin.plan_rows_in, (unsigned long long)rowwin.plan_run, (unsigned long long)rowwin.plan_fed,
      100.0 * (double)rowwin.plan_run / (double)rowwin.plan_fed, (unsigned long long)rowwin.plan_kv);
  rowwin.plan_fed = rowwin.plan_run = rowwin.plan_kv = rowwin.plan_rows_in = 0;
}

}  // namespace xeno
