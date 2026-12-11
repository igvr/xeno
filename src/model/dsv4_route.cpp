// DSV4: the FFN's routing predicted while the GPU computes the attention (dsv4_gpu_attn.h RouteAhead).
#include "model/dsv4_impl.h"

namespace xeno {

// Every worker: the FFN's input as the attention's residual update will leave it, short of the attention's output, in
// the second decode buffer set; the gate on it; the predicted experts handed to the dataflow (moe_flow_predict); each
// worker's ranges of their records to read while it waits (ahead.pf).
void Dsv4Model::Impl::route_ahead(WorkerCtx& w, int l, int T, const MoeCpuArgs& ma) {
  ZoneScopedN("route ahead");
  LayerW& lw = L[l];
  NodeScratch& s = ns[w.node];
  const int H = c.hc_mult, D = c.dim;
  // the rows' expected experts (K per row, best first), without the GPU's: every node the same list, as the routing
  // itself; and the rows each is expected for (the first A of a row's list). Rank by rank over the rows (every row's
  // first choice, then every row's second, ...): the waiting threads read the list from its head, the GPU's answer
  // ends a step of several rows' reading well before the list ends (a third read at 3 rows, a seventh at 6), and a
  // prediction holds the less often the lower its rank (a row's first choice 97 % of the time, its sixth 49 %).
  auto predict = [&](const int32_t* idx, int ld, int K) {
    int32_t ex[MoeFlow::kAhead];
    uint32_t rows[MoeFlow::kAhead];
    int n = 0;
    for (int k = 0; k < K; ++k)
      for (int t = 0; t < T; ++t) {
        const int e = idx[(size_t)t * ld + k];
        if (!gpu.on.empty() && gpu.on[l][e]) continue;
        int j = 0;
        while (j < n && ex[j] != e) ++j;
        if (j == n) {
          if (n == MoeFlow::kAhead) continue;
          ex[n] = e, rows[n++] = 0;
        }
        if (k < lw.n_act && t < 32) rows[j] |= 1u << t;
      }
    moe_flow_predict(w, ma, ex, rows, n);
  };
  auto ranges = [&] {  // the thread's pieces of them (a node barrier: the list is complete)
    w.barrier_node();
    AheadReads& ap = ahead.pf[w.tid];
    ap.n = moe_flow_ahead_ranges(w, ma, ap.r, (int)(sizeof(ap.r) / sizeof(ap.r[0])), true);
    ap.i = 0, ap.off = 0;
  };
  static const std::vector<float> zeros(8192, 0.f);
  XENO_CHECK(D <= (int)zeros.size() && s.x_hc == s.x_hc_rep, "route_ahead: dim {}, decode set {}", D, s.set);
  const HcDims& hd = hc_dims(w);
  const int nr = hd.nr;
  const auto& r = hd.r;
  // this thread's dims of the FFN's pre-mix as the attention's residual update will leave the streams, short of its
  // output (the streams themselves stay), and the squares of those dims: the row's norm scale is the node's sum of
  // them (other bits than the real norm's in the last place, which a prediction can afford)
  float* ss = s.ra_ss + (size_t)w.ltid * kDecodeMaxT;
  for (int t = 0; t < T; ++t) {
    float q = 0.f;
    for (int i = 0; i < nr; ++i) {
      hc_post_premix_peek_dims(s.x_hc + (size_t)t * H * D, D, H, s.post + t * H, s.comb + t * H * H, zeros.data(),
                               nullptr, s.pre + t * H, s.hraw + (size_t)t * D, r[i][0], r[i][1]);
      q += sum_sq(s.hraw + (size_t)t * D + r[i][0], r[i][1] - r[i][0]);
    }
    ss[t] = q;
  }
  w.barrier_node();
  const Fmts kinds = lw.f_gate;  // the gate is the prediction's one reader
  for (int t = 0; t < T; ++t) {
    const float* x = s.hraw + (size_t)t * D;
    float q = 0.f;
    for (int k = 0; k < w.lthreads; ++k) q += s.ra_ss[(size_t)k * kDecodeMaxT + t];
    const float rs = 1.f / std::sqrt(q / D + c.norm_eps);
    for (int i = 0; i < nr; ++i) {
      rms_apply(x, lw.ffn_norm[w.node], s.xn2 + (size_t)t * D, rs, r[i][0], r[i][1]);
      act_prepare_cols(s.act_x2, s.xn2, D, kinds.begin(), kinds.n, t, t + 1, r[i][0], r[i][1], T);
    }
  }
  prep_done(w, s.act_x2, s.xn2, D, T, kinds, nr > 0);
  w.barrier_node();
  {
    const ColJob gj{&lw.gate, ahead.gate, c.n_experts};
    colpar_set(w, &gj, 1, s.act_x2);
  }
  w.barrier_all();
  if (w.ltid == 0) {
    int32_t idx[kDecodeMaxT][kRpTop];
    float sc[kRpTop];
    const int K = std::min(kRpTop, std::max<int>(lw.n_act, kRouteAhead));
    for (int t = 0; t < T; ++t)
      route_topk(ahead.gate + (size_t)t * c.n_experts, lw.gate_bias ? lw.gate_bias[w.node] : nullptr, lw.n_exp, K,
                 c.gate_temp, idx[t], sc);
    predict(idx[0], kRpTop, K);
  }
  ranges();
}

}  // namespace xeno
