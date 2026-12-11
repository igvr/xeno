// DSV4: column-parallel linears: every node multiplies its row slice, its threads split the slice's panels.
#include "model/dsv4_impl.h"

namespace xeno {

// y[:, row0[node] ..] = lin's node slice · a. Decode: every node thread first streams its own static share of the
// panels (the share colpar_hint prefetched for it), then claims panels from the shares of its node's other threads
// that have not been reached yet (NodeClaims) — the static split alone makes the node's first threads, which also
// carry the narrow projections and the split remainders, the stragglers of every layer. Assignment only: the result is
// the static split's. excl: the last worker stays out (it updates the layer state); static_rows: the caller
// post-processes "its" rows (colpar_rows), so no claims.
void Dsv4Model::Impl::colpar(WorkerCtx& w, const ColLinear& lin, const Act& a, float* y, int64_t ldy, bool excl,
                             bool static_rows) {
  ZoneScopedN("colpar");
  w.prefetch_clear();  // the phase a barrier hint (colpar_hint) was set for has begun
  if (!lin.present) return;
  const PackedMat& pm = lin.part[w.node];
  if (pm.N == 0 || !pm.data) return;
  const bool chunk_rows = a.M > kDecodeMaxT;
  if (!excl && !static_rows && pm.npanels() >= w.lthreads && (!chunk_rows || a.large)) {
    // claims of panels. Decode: a quarter of the thread's share. Prefill chunks: the GEMM's B block, counted from
    // the share's first panel, so the kernel runs the shapes of the static split and a panel is dequantised once.
    const int P = pm.npanels();
    const int chunk = chunk_rows ? gemm_large_group_panels(pm.Kp) : std::max(1, (P + w.lthreads - 1) / w.lthreads / 4);
    float* yn = y + lin.row0[w.node];
    const int tail = chunk_rows ? gemm_large_tail_panels(pm.Kp) : 0;  // a share's last panels go with its last block
    claims.claim(
        w, P, chunk_rows, [&](int from, int e) { return e - from <= chunk + tail ? e : from + chunk; },
        [&](int p0, int p1) { gemv(pm, a, yn, ldy, p0, p1); });
    return;
  }
  // Prefill chunks, narrow slices (the router gate, wkv, the compressor and indexer projections, wq_a) have fewer
  // panels than the node has threads: a token split instead — every thread takes all the panels for its share of the
  // rows. The large-M GEMM computes each (token, row) from the same values with the same kernel whatever the rows per
  // call; each share keeps >= colpar_tok_min() rows, so it stays on the large-M path.
  if (a.large && !excl && !static_rows && a.M > kDecodeMaxT && pm.npanels() < w.lthreads &&
      a.M >= 2 * colpar_tok_min()) {
    const int parts = std::min(w.lthreads, a.M / colpar_tok_min());
    if (w.ltid >= parts) return;
    int t0, t1;
    WorkerCtx::split_range(a.M, w.ltid, parts, t0, t1);
    if (t1 > t0) gemv(pm, act_rows(a, t0, t1 - t0), y + lin.row0[w.node] + (int64_t)t0 * ldy, ldy, 0, pm.npanels());
    return;
  }
  int b, e;
  node_split_x(w, pm.npanels(), b, e, excl);
  if (e <= b) return;
  gemv(pm, a, y + lin.row0[w.node], ldy, b, e);
}

// Several narrow slices of a prefill chunk that read the same activations (q_a, kv and the compressor's; the router
// gate): colpar's token split of all of them as one set of claims, so a late thread does not hold the phase with its
// whole share. Assignment only (each output element is the same sum whoever computes it).
void Dsv4Model::Impl::colpar_set(WorkerCtx& w, const ColJob* jobs, int nj, const Act& a) {
  ZoneScopedN("colpar set");
  if (!(a.large && a.M > kDecodeMaxT && gemm_large_m_available())) {
    for (int j = 0; j < nj; ++j)
      if (jobs[j].lin) colpar(w, *jobs[j].lin, a, jobs[j].y, jobs[j].ldy);
    return;
  }
  w.prefetch_clear();
  struct Blk {
    int job, p0, p1;
  };
  thread_local std::vector<Blk> blk;
  thread_local std::vector<std::pair<int, int>> pr;
  blk.clear();
  for (int j = 0; j < nj; ++j) {
    if (!jobs[j].lin || !jobs[j].lin->present) continue;
    const PackedMat& pm = jobs[j].lin->part[w.node];
    if (pm.N == 0 || !pm.data) continue;
    OFlow::blocks(pm, pr);
    for (auto& x : pr) blk.push_back({j, x.first, x.second});
  }
  if (blk.empty()) return;
  // items (row part, B block), row-part-major: with a part per thread a thread's own share is its rows through
  // every block (the rows stay in its L2), and what a late thread has left is taken a block at a time
  const int parts = std::clamp(a.M / colpar_tok_min(), 1, w.lthreads), nb = (int)blk.size();
  claims.claim(
      w, parts * nb, true, [](int from, int) { return from + 1; },
      [&](int i0, int i1) {
        for (int i = i0; i < i1; ++i) {
          const Blk& b = blk[i % nb];
          int t0, t1;
          WorkerCtx::split_range(a.M, i / nb, parts, t0, t1);
          const ColLinear& lin = *jobs[b.job].lin;
          gemv(lin.part[w.node], act_rows(a, t0, t1 - t0),
               jobs[b.job].y + lin.row0[w.node] + (int64_t)t0 * jobs[b.job].ldy, jobs[b.job].ldy, b.p0, b.p1);
        }
      });
}

}  // namespace xeno
