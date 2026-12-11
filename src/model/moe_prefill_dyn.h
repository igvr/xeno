// Prefill expert phases with dynamic claiming (MoeCpuArgs::dyn), used by moe_cpu.cpp.
// A static split waits at the barrier behind the busiest thread (a cost estimate cannot know the DDR channels' load or
// the cache state of an expert's tokens), and a static down split makes every thread visit every expert for a few
// panels, each visit paying its set-up and moving the expert's h' rows into another core's cache. Here both phases are
// lists of (expert, panel range) tasks that the node's threads claim through atomic cursors:
//  * two lists per phase, node-memory experts and DDR-tier experts, each largest first. The last nd threads take DDR
//    tasks first, the others node-memory tasks first, nd = the DDR share of the node's estimated work: the DDR channels
//    run for the whole phase with few readers instead of being oversubscribed at its start;
//  * a task is an expert's whole node slice unless that exceeds a quarter of a thread's share (hot experts, the shared
//    expert): those are cut at multiples of 4 panels (ring pairs, GEMV groups and gate / up groups stay whole);
//  * every thread derives the same lists (same inputs, stable sort), so only the cursors are shared.
// Assignment only: each task writes rows of its own with the kernels of the static paths, and the down phase merges
// them in the static loop's order (down_prefill_dyn): bit-identical results.
#pragma once
#include "model/moe_cpu_impl.h"

namespace xeno {

// cost of a DDR-tier expert's panels relative to node memory in the prefill task lists
constexpr double g_ddr_weight_prefill = 1.5;
inline double dyn_pack_cost(bool up, WFmt fmt, int64_t K, int np, int M) {
  // F4 / F4I on AMX-INT8 (gemm_f4_amx): the kernel's shape (a lookup per chunk worth ~12 rows, then per row), scaled
  // to the real pack's profile
  if (f4_gemm(fmt, M)) return np * (double)K * (up ? 2.0 * (7.8e-4 + 6.6e-5 * M) : 6.9e-4 + 5.9e-5 * M);
  if (wfmt_is_iq(fmt) && large_m(fmt, M))  // gemm_iq_bf16: a lookup per super pass, a product per 16 rows
    return np * (double)K * (up ? 2.0 : 1.0) * ((fmt == WFmt::IQ2XXS ? 1.1e-3 : 2.0e-3) * gemm_iq_bf16_lookups(round_up<int64_t>(K, 128), M) + 4.6e-4 * ((M + 15) / 16));
  const bool lm = large_m(fmt, M);
  if (up) return np * (lm ? 4.3e-3 * (double)K + 1.29e-4 * (double)K * M : 2.35e-3 * (double)K * ((M + 3) / 4));
  return np * (lm ? 4.1e-3 * (double)K + 3.3e-5 * (double)K * M : 1.2e-3 * (double)K * ((M + 3) / 4));
}
inline double dyn_ceepuq_cost(double bytes, int M) {
  return 2.9e-4 * bytes * (ceepuq_lm(M) ? 0.45 + 0.55 * (double)((M + 15) / 16) : 1.0);
}
// tasks of n experts for L threads: slice(ai, np, cost, ddr) gives expert ai's panels and estimated cost (np = 0: none)
template <class Slice>
void moe_tasks(size_t n, int L, Slice&& slice, MoeTasks& t) {
  thread_local std::vector<double> ecost;
  thread_local std::vector<int> enp;
  thread_local std::vector<uint8_t> eddr;
  ecost.assign(n, 0.0);
  enp.assign(n, 0);
  eddr.assign(n, 0);
  for (auto& l : t.list) l.clear();
  t.cost[0] = t.cost[1] = 0;
  double C = 0;
  for (size_t ai = 0; ai < n; ++ai) {
    bool ddr = false;
    slice((int)ai, enp[ai], ecost[ai], ddr);
    if (enp[ai] <= 0) continue;
    if (ddr) ecost[ai] *= g_ddr_weight_prefill;
    eddr[ai] = ddr;
    C += ecost[ai];
  }
  // a task is at most a quarter of a thread's share, cut into eighths
  const double big = C / (4.0 * L), piece = C / (8.0 * L);
  for (size_t ai = 0; ai < n; ++ai) {
    const int np = enp[ai];
    const double ce = ecost[ai];
    if (np <= 0 || ce <= 0) continue;
    const int parts = ce > big ? std::max(1, std::min((int)std::ceil(ce / piece), (np + 3) / 4)) : 1;
    t.cost[eddr[ai]] += ce;
    int pb = 0;
    for (int i = 1; i <= parts; ++i) {
      const int pe = i == parts ? np : (int)((int64_t)np * i / parts) & ~3;
      if (pe <= pb) continue;
      t.list[eddr[ai]].push_back({(int)ai, pb, pe, ce * (pe - pb) / np});
      pb = pe;
    }
  }
  for (auto& l : t.list)
    std::stable_sort(l.begin(), l.end(), [](const MoeTask& x, const MoeTask& y) { return x.cost > y.cost; });
}
// The node's list of a phase, made by the first of its threads to get here (state: MoeDyn::up_state / down_state);
// wait = false: return at once when another thread has it (false), else the list is ready on return
template <class Make>
bool moe_tasks_once(std::atomic<int>& state, Make&& make, bool wait = true) {
  int s = 0;
  if (state.compare_exchange_strong(s, 1, std::memory_order_acq_rel)) {
    make();
    state.store(2, std::memory_order_release);
    return true;
  }
  if (!wait) return false;
  ZoneScopedN("wait: moe task list");
  wait_until(state, [&] { return state.load(std::memory_order_acquire) == 2; });
  return true;
}
// this thread's share: tasks of its preferred list, then of the other one, until both cursors run out
template <class Run>
void moe_claim(const WorkerCtx& w, const MoeTasks& t, std::atomic<int>& cur_mem, std::atomic<int>& cur_ddr, Run&& run) {
  std::atomic<int>* cur[2] = {&cur_mem, &cur_ddr};
  const int first = w.ltid >= w.lthreads - t.ddr_threads(w.lthreads) ? 1 : 0;
  for (int pass = 0; pass < 2; ++pass) {
    const int k = pass == 0 ? first : 1 - first;
    const int n = (int)t.list[k].size();
    while (cur[k]->load(std::memory_order_relaxed) < n) {
      const int i = cur[k]->fetch_add(1, std::memory_order_relaxed);
      if (i >= n) break;
      run(t.list[k][i]);
    }
  }
}
// gate / up of panels [pb, pe) of one expert's node slice: the bodies of moe_cpu_up's static loop
inline void up_expert_prefill(const MoeCpuArgs& a, int node, int ex, int pb, int pe, std::vector<uint8_t>& scratch,
                       std::vector<float>& gbuf, std::vector<float>& ubuf) {
  const PackedMat& W1 = a.w1[ex].part[node];
  const PackedMat& W3 = a.w3[ex].part[node];
  if (is_ceepuq(W1)) {
    up_expert_ceepuq(a, node, ex, pb, pe, scratch, gbuf, ubuf);
    return;
  }
  const std::vector<int>& toks = (*a.tokens)[ex];
  const int M = (int)toks.size();
  const bool lm = large_m_up(W1.fmt, W3.fmt, M);
  const unsigned kinds = kinds_up(W1.fmt, W3.fmt, M);
  const bool direct = up_iq_direct(a, W1.fmt, W3.fmt, lm);
  Act ga;
  if (!direct) {
    ga = gather(*a.act_x, M, a.dim, kinds, lm, !lm && gemv_wants_f4t(W1.fmt, M), scratch,
                [&](int i) { return toks[i] / (a.A + 1); });
  }
  if (lm && !wfmt_is_iq(W1.fmt) && W1.N == W3.N && W1.Kp == W3.Kp) {
    GateUpCtx ctx{&a, &toks, a.w1[ex].row0[node]};
    gemm_large_m_gateup(W1, W3, ga.h, ga.Kp, M, pb, pe, gateup_epi, &ctx);
    return;
  }
  const int rows = (pe - pb) * 16;
  gbuf.resize((size_t)M * rows);
  ubuf.resize((size_t)M * rows);
  if (direct) {
    up_iq_rows(a, W1, W3, toks, gbuf.data() - (int64_t)pb * 16, ubuf.data() - (int64_t)pb * 16, rows, pb, pe);
  } else {
    gemv_pair(W1, W3, ga, gbuf.data() - (int64_t)pb * 16, ubuf.data() - (int64_t)pb * 16, rows, pb, pe);
  }
  write_h(a, toks, M, gbuf.data(), ubuf.data(), rows, a.w1[ex].row0[node] + (int64_t)pb * 16, W1.N - (int64_t)pb * 16);
}
// the down phase's list of this node (down_prefill_dyn)
inline void down_tasks_make(const WorkerCtx& w, const MoeCpuArgs& a) {
  const std::vector<int>& act = *a.active;
  const int node = w.node;
  const int64_t P2 = (a.dim + 15) / 16;
  const int NP = (int)(P2 * (node + 1) / w.nnodes - P2 * node / w.nnodes);
  moe_tasks(act.size(), w.lthreads, [&](int ai, int& np, double& cost, bool& ddr) {
    const int ex = act[ai];
    const PackedMat& W2 = a.w2[ex].part[node];
    const int M = (int)(*a.tokens)[ex].size();
    np = M > 0 && W2.npanels() > 0 ? NP : 0;
    if (np == 0) return;
    cost = is_ceepuq(W2) ? dyn_ceepuq_cost((double)panels_bytes(W2, 0, NP), M) : dyn_pack_cost(false, W2.fmt, W2.K, NP, M);
    ddr = a.w2[ex].ddr;
  }, a.dyn->down_tasks);
}
inline void up_prefill_dyn(WorkerCtx& w, const MoeCpuArgs& a) {
  const std::vector<int>& act = *a.active;
  const int node = w.node;
  MoeDyn& d = *a.dyn;
  thread_local std::vector<float> gbuf, ubuf;
  thread_local std::vector<uint8_t> scratch;
  moe_tasks_once(d.up_state, [&] {
    moe_tasks(act.size(), w.lthreads, [&](int ai, int& np, double& cost, bool& ddr) {
      const int ex = act[ai];
      const PackedMat& W1 = a.w1[ex].part[node];
      const int M = (int)(*a.tokens)[ex].size();
      np = W1.npanels();
      if (np == 0) return;
      cost = is_ceepuq(W1) ? dyn_ceepuq_cost((double)(panels_bytes(W1, 0, np) + panels_bytes(a.w3[ex].part[node], 0, np)), M)
                          : dyn_pack_cost(true, W1.fmt, W1.K, np, M);
      ddr = a.w1[ex].ddr;
    }, d.up_tasks);
  });
  moe_claim(w, d.up_tasks, d.up_mem, d.up_ddr,
            [&](const MoeTask& t) { up_expert_prefill(a, node, act[t.ai], t.pb, t.pe, scratch, gbuf, ubuf); });
  // the first thread out of tasks makes the down phase's list while the others finish theirs
  if (d.dy) moe_tasks_once(d.down_state, [&] { down_tasks_make(w, a); }, false);
}

// ---- prefill down projections, expert-major (MoeDyn::dy)
// node thread 0, before the first node barrier of moe_cpu_prep_h: the row tables of this call
inline void down_dyn_tables(const MoeCpuArgs& a) {
  MoeDyn& d = *a.dyn;
  const std::vector<int>& act = *a.active;
  const int nc = a.T * (a.A + 1);
  d.drow.resize(act.size() + 1);
  d.code_row.assign(nc, -1);
  d.code_ai.assign(nc, -1);
  d.code_g.assign(a.gxn() ? nc : 0, -1);
  d.code_gx.resize(d.code_g.size());
  for (int j = 0, nj = a.gxn(); j < nj; ++j) {
    const std::vector<int>& toks = (*a.tokens)[(*a.gx)[j]];
    for (size_t i = 0; i < toks.size(); ++i) d.code_g[toks[i]] = (*a.gx_r0)[j] + (int)i, d.code_gx[toks[i]] = (*a.gx)[j];
  }
  d.drow[0] = 0;
  for (size_t ai = 0; ai < act.size(); ++ai) {
    const std::vector<int>& toks = (*a.tokens)[act[ai]];
    for (size_t i = 0; i < toks.size(); ++i) {
      d.code_row[toks[i]] = d.drow[ai] + (int)i;
      d.code_ai[toks[i]] = (int)ai;
    }
    d.drow[ai + 1] = d.drow[ai] + (int)toks.size();
  }
}
// The kernels write expert ai's rows into dy [drow[ai] + i][R] (token i of the expert); after one node barrier the
// threads merge per (token, 128-row block) in ascending active order — the order and the operations of the row-split
// loop (0 + y_a + y_b ...; CEEPUQ experts into ceepuq_y, un-rotated onto g_out in the same unit).
inline void down_prefill_dyn(WorkerCtx& w, const MoeCpuArgs& a) {
  const std::vector<int>& act = *a.active;
  const MoeDyn& d = *a.dyn;
  const int node = w.node, nn = w.nnodes, R = d.R;
  const int64_t P2 = (a.dim + 15) / 16;
  const int64_t np0 = P2 * node / nn, np1 = P2 * (node + 1) / nn;
  const int NP = (int)(np1 - np0);
  XENO_CHECK(R >= NP * 16, "MoeDyn::dy holds {} rows per expert row, the node has {}", R, NP * 16);
  thread_local std::vector<int> toff;
  const bool ceepuq_cpu = ceepuq_offsets(a, node, toff), ceepuq = ceepuq_cpu || gx_ceepuq(a, node);
  XENO_CHECK(!ceepuq || (a.ceepuq && a.ceepuq_y && a.ceepuq_ld >= (np1 - np0) * 16 && (!ceepuq_cpu || a.ceepuq_h)),
             "CEEPUQ experts active without MoeCpuArgs::ceepuq / ceepuq_h / ceepuq_y (ceepuq_ld {} for the node's {} rows)",
             a.ceepuq_ld, (np1 - np0) * 16);
  XENO_CHECK(!ceepuq || (a.dim % ceepuq::kBlk == 0 && np0 % 8 == 0 && np1 % 8 == 0),
             "CEEPUQ down: node {}'s w2 rows [{}, {}) are not whole 128-row blocks", node, np0 * 16,
         np1 * 16);
  moe_tasks_once(a.dyn->down_state, [&] { down_tasks_make(w, a); });  // (normally made during the up phase)
  moe_claim(w, a.dyn->down_tasks, a.dyn->down_mem, a.dyn->down_ddr, [&](const MoeTask& t) {
    const int ex = act[t.ai];
    const PackedMat& W2 = a.w2[ex].part[node];
    const int M = (int)(*a.tokens)[ex].size();
    float* Y = d.dy + (size_t)d.drow[t.ai] * R;
    if (is_ceepuq(W2)) {
      const int mmax = ceepuq::kGemmMetaMax / (a.I / ceepuq::kBlk);
      for (int m0 = 0; m0 < M; m0 += mmax) {
        const int mc = std::min(mmax, M - m0);
        const CeepuqRows h = ceepuq_h_rows(a, nn, toff.back(), toff[t.ai] + m0, mc);
        ceepuq_gemm(W2.data, *a.ceepuq->C, h.q, h.s, h.bsum, h.lds, mc, Y + (size_t)m0 * R, R, t.pb, t.pe, h.q_rows);
      }
    } else {
      Act ga = act_rows(a.act_hp ? *a.act_hp : *a.act_h, (*a.off)[t.ai], M);
      ga.kinds = (uint8_t)kinds_for(W2.fmt, M);
      ga.large = large_m(W2.fmt, M);
      gemv(W2, ga, Y, R, t.pb, t.pe);
    }
  });
  w.barrier_node();
  ZoneScopedN("moe down merge");
  const int ngx = a.gxn();
  if (ngx) {
    ZoneScopedN("wait: gpu experts");
    while (!a.gx_ready(a.gx_ctx)) _mm_pause();
  }
  const int nbk = (NP + 7) / 8;
  const int64_t rvalid = std::min<int64_t>((int64_t)NP * 16, a.dim - np0 * 16);
  int ub, ue;
  WorkerCtx::split_range(nbk * a.T, w.ltid, w.lthreads, ub, ue);
  int tprev = -1, nk = 0;
  int kex[64];  // the token's experts, ascending; their rows of this node (dy, or the GPU's rows) and kind
  const float* krow[64];
  bool kceepuq[64];
  for (int u = ub; u < ue; ++u) {
    const int t = u / nbk, bk = u % nbk;
    if (t != tprev) {  // the token's experts and their rows, ascending (the active order, the GPU's experts in it)
      tprev = t;
      nk = 0;
      for (int k = 0; k <= a.A; ++k) {
        const int code = t * (a.A + 1) + k, ai = d.code_ai[code], gr = ngx ? d.code_g[code] : -1;
        if (ai < 0 && gr < 0) continue;
        const int key = ai >= 0 ? act[ai] : d.code_gx[code];
        const float* row = ai >= 0 ? d.dy + (size_t)d.code_row[code] * R : a.gx_rows + (size_t)gr * a.dim + np0 * 16;
        const bool tq = is_ceepuq(a.w2[key].part[node]);
        int j = nk++;
        for (; j > 0 && kex[j - 1] > key; --j) kex[j] = kex[j - 1], krow[j] = krow[j - 1], kceepuq[j] = kceepuq[j - 1];
        kex[j] = key, krow[j] = row, kceepuq[j] = tq;
      }
    }
    const int64_t r0 = (int64_t)bk * 128, n = std::min<int64_t>(128, rvalid - r0);
    if (n <= 0) continue;
    float* go = a.g_out + (size_t)t * a.dim + np0 * 16 + r0;
    float* ty = ceepuq ? ceepuq_yp(a, np0 * 16, t, np0 * 16 + r0) : nullptr;
    memset(go, 0, (size_t)n * 4);
    if (ty) memset(ty, 0, (size_t)n * 4);
    for (int j = 0; j < nk; ++j) {
      const float* yi = krow[j] + r0;
      float* dst = kceepuq[j] ? ty : go;
      for (int64_t r = 0; r < n; ++r) dst[r] += yi[r];
    }
    if (ceepuq) ceepuq::unrotate_block(ty, a.ceepuq->sh + (size_t)(np0 / 8 + bk) * ceepuq::kBlk, go, true);
    if (a.g_out_far) {  // the block is in L1: the other socket's copy of it
      float* fo = a.g_out_far + (size_t)t * a.dim + np0 * 16 + r0;
      if (n == 128 && ((uintptr_t)fo & 63) == 0)
        for (int i = 0; i < 128; i += 16) _mm512_stream_ps(fo + i, _mm512_loadu_ps(go + i));
      else memcpy(fo, go, (size_t)n * 4);
    }
  }
  if (a.g_out_far) {
    _mm_sfence();
    a.far_done = true;
  }
}

}  // namespace xeno
