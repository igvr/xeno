// DSV4: experts that follow free device memory, experts streamed in prefill.
#include "model/dsv4_impl.h"

namespace xeno {

// an expert's slices as few ranges: by address, a range absorbing the next slice within 64 KB of its end (a
// registration costs the driver ~25 KB of slab beside ~12 MB per GB: fewer, longer ones)
static HostSlices merge_slices(HostSlices v) {
  std::sort(v.begin(), v.end());
  HostSlices r;
  for (const auto& [q, b] : v)
    if (!r.empty() && q <= r.back().first + r.back().second + (64 << 10))
      r.back().second = std::max<size_t>(r.back().second, (size_t)(q + b - r.back().first));
    else
      r.push_back({q, b});
  return r;
}

bool Dsv4Model::Impl::exact_rows_ready(const void* im) {
  const Impl* p = (const Impl*)im;
  return p->gpu.moe->exact_rows_ready(p->gpu.xrows_seq.load(std::memory_order_acquire));
}

// the last step's rows that stayed count (before the next forward, and before a choice)
void Dsv4Model::Impl::gpu_commit() {
  if (follow.pend_T <= 0) return;
  const int keep = std::min(follow.pend_keep, follow.pend_T);
  for (int l = lo; l <= hi; ++l) {
    const int A = L[l].n_act;
    if (L[l].dspark || follow.heat[l].empty() || A > GpuFollow::kPendA) continue;
    const int32_t* ti = follow.pend.data() + (size_t)l * GpuFollow::kPendRows * GpuFollow::kPendA;
    for (int i = 0; i < keep * A; ++i)
      if (ti[i] >= 0 && ti[i] < c.n_experts) follow.heat[l][ti[i]] += GpuFollow::kGen;
  }
  follow.n += keep;
  follow.pend_T = 0;
}

// rows the next step may have: it ends where the set is chosen again
int Dsv4Model::Impl::step_limit() const {
  if (!follow.next || follow.heat.empty()) return INT_MAX;
  const int64_t room = follow.next - (follow.n + (follow.pend_T > 0 ? std::min(follow.pend_keep, follow.pend_T) : 0));
  return room > 0 ? (int)std::min<int64_t>(room, INT_MAX) : INT_MAX;
}

// the current conversation's step starts: the step before is settled; at a choice's position the set follows what
// was generated
void Dsv4Model::Impl::gpu_follow_settle(int64_t pos) {
  gpu_commit();
  if (follow.next && follow.n >= follow.next) {
    follow.next *= 2;
    gpu_follow(pos, follow.next - follow.n);
  }
}

// a forward's start: a decode / verify step's T rows are the conversation's pending routing
void Dsv4Model::Impl::gpu_follow_step(int T, int64_t pos) {
  follow.pend_dst = nullptr;
  if (follow.heat.empty()) return;
  gpu_follow_settle(pos);
  if (T <= kDecodeMaxT) {
    pend_alloc();
    follow.pend_T = follow.pend_keep = T;
    follow.pend_dst = follow.pend.data(), follow.pend_rows = T,
    follow.pend_r1 = (T + 1) / 2;  // (forward_split's row batches)
  }
}

// the device bytes an expert takes, in the device's allocation units
size_t Dsv4Model::Impl::follow_ebytes(int l, int e) const {
  size_t b = 0;
  for (const ColLinear* m : {&L[l].w1[e], &L[l].w3[e], &L[l].w2[e]})
    for (const PackedMat& pm : m->part) b += pm.N ? pm.panel_bytes() * (size_t)pm.npanels() : 0;
  if (!follow.gran) follow.gran = gpu.moe->device_granule();
  return (b + follow.gran - 1) / follow.gran * follow.gran;
}

// the device's memory after a request, when it has changed: the conversations' context memory, the step graphs
void Dsv4Model::Impl::gpu_report() {
  if (!gattn.dev) return;
  const size_t used = gattn.dev->context_bytes(), g = gattn.dev->step_graphs();
  if (used == gattn.rep_ctx && g < gattn.rep_graphs + 64 && g + 64 > gattn.rep_graphs) return;
  gattn.rep_ctx = used, gattn.rep_graphs = g;
  spdlog::info("GPU: context memory {} of {} in use, {} step graphs, {} of the device free", human_bytes((double)used),
               human_bytes((double)gattn.dev->context_budget()), g,
               human_bytes((double)gattn.dev->free_device_bytes()));
}

// A conversation needs context chunks the device does not have: followed experts leave until that many bytes are
// free, the smallest shares first. False: none is left to leave.
bool Dsv4Model::Impl::follow_evict(size_t bytes) {
  if (!gpu.moe || !follow.cap || gpu.dyn.empty()) return false;
  std::vector<FollowCand> res;
  for (int l = lo; l <= hi; ++l) {
    uint64_t lsum = 0;
    for (int e = 0; e < c.n_experts; ++e) lsum += follow.heat[l][e];
    for (int e = 0; e < c.n_experts; ++e)
      if (gpu.dyn[l][e]) res.push_back({lsum ? (double)follow.heat[l][e] / (double)lsum : 0.0, l, e});
  }
  std::sort(res.begin(), res.end(), [](const FollowCand& a, const FollowCand& b) {
    return a.heat != b.heat ? a.heat < b.heat : a.l != b.l ? a.l < b.l : a.e < b.e;
  });
  size_t freed = 0;
  int n = 0;
  for (const FollowCand& x : res) {
    if (freed >= bytes) break;
    gpu.moe->remove_expert(x.l, x.e);
    gpu.dyn[x.l][x.e] = 0, gpu.on[x.l][x.e] = 0;
    freed += follow_ebytes(x.l, x.e), ++n;
  }
  if (n)
    spdlog::info("GPU experts: {} followed experts ({}) left the device for a conversation's context memory", n,
                 human_bytes((double)freed));
  return n > 0;
}

// pos: the conversation's position at the choice; gap: the tokens it generates before the next one
void Dsv4Model::Impl::gpu_follow(int64_t pos, int64_t gap) {
  ZoneScopedN("gpu follow");
  if (!gpu.moe || follow.heat.empty()) return;
  const int E = c.n_experts;
  const double t0 = now_sec();
  auto ebytes = [&](int l, int e) { return follow_ebytes(l, e); };
  using Cand = FollowCand;
  // the context memory the conversation holds until the next choice (a function of its position), beside the other
  // conversations' as it is: what the cap leaves is the experts'
  size_t ctx_slot = 0, ctx_others = 0, ctx_hold = 0;
  if (gattn.dev) {
    const size_t mapped = gattn.dev->slot_context_bytes();
    // (the engine reserves a step's start + 1 + kDecodeMaxT rows before the step: the last one before the next choice)
    ctx_slot = std::max(mapped, gattn.dev->context_bytes_for(std::min<int64_t>(max_seq, pos + gap + 1 + kDecodeMaxT)));
    ctx_others = gattn.dev->context_bytes() - mapped;
    ctx_slot = std::min(ctx_slot, gattn.dev->context_budget() - ctx_others);
    ctx_hold = ctx_slot - mapped;
  }
  std::vector<Cand> cand;
  size_t held = 0;
  uint64_t pairs = 0;
  for (int l = lo; l <= hi; ++l) {
    const LayerW& lw = L[l];
    if (lw.dspark || follow.heat[l].empty()) continue;
    uint64_t lsum = 0;
    for (int e = 0; e < E; ++e) lsum += follow.heat[l][e];
    if (lsum) pairs += 1;
    for (int e = 0; e < E; ++e) {
      if (gpu.dyn[l][e]) held += ebytes(l, e);
      const bool own = lw.gpu_only.size() > (size_t)e && lw.gpu_only[e][0].data;
      if (own || !lw.w1[e].present || !follow.heat[l][e]) continue;
      if (!wfmt_is_gguf(lin_fmt(lw.w1[e])) || !wfmt_is_gguf(lin_fmt(lw.w3[e])) || !wfmt_is_gguf(lin_fmt(lw.w2[e])))
        continue;
      cand.push_back({(double)follow.heat[l][e] / (double)lsum, l, e});
    }
  }
  if (cand.empty()) return;
  std::sort(cand.begin(), cand.end(), [](const Cand& a, const Cand& b) {
    return a.heat != b.heat ? a.heat > b.heat : a.l != b.l ? a.l < b.l : a.e < b.e;
  });
  // the device memory these experts may take: what the first choice could place (the device decides), fixed from
  // then on, so that later choices do not depend on what the device has handed out since
  const bool first = follow.cap == 0;
  const size_t ctx_now = ctx_slot + ctx_others;
  const size_t budget = first ? ~size_t(0) : follow.cap > ctx_now ? follow.cap - ctx_now : 0;
  // the set the counts ask for: best shares first while the device takes them
  std::vector<std::vector<uint8_t>> want(L.size(), std::vector<uint8_t>(E, 0));
  size_t used = 0;
  std::vector<Cand> ins;
  for (const Cand& x : cand) {
    const size_t b = ebytes(x.l, x.e);
    if (used + b > budget) break;
    used += b;
    want[x.l][x.e] = 1;
    if (!gpu.dyn[x.l][x.e]) ins.push_back(x);
  }
  // residents it does not ask for, the smallest share first: one leaves only for a newcomer well above it
  std::vector<Cand> outs;
  for (int l = lo; l <= hi; ++l) {
    uint64_t lsum = 0;
    for (int e = 0; e < E; ++e) lsum += follow.heat[l][e];
    for (int e = 0; e < E; ++e)
      if (gpu.dyn[l][e] && !want[l][e]) outs.push_back({lsum ? (double)follow.heat[l][e] / (double)lsum : 0.0, l, e});
  }
  std::sort(outs.begin(), outs.end(), [](const Cand& a, const Cand& b) {
    return a.heat != b.heat ? a.heat < b.heat : a.l != b.l ? a.l < b.l : a.e < b.e;
  });
  size_t oi = 0;
  int removed = 0, added = 0;
  // the slices go to the device as they are and become rows there; without the panel path the rows are unpacked here
  auto place = [&](int l, int e, bool reserve) {
    const LayerW& lw = L[l];
    GpuMoe::StreamExpert sx;
    if (expert_slices(l, e, sx) && gpu.moe->panel_stream()) return gpu.moe->add_expert_panels(l, sx, reserve);
    const std::vector<uint8_t> r1 = gguf_rows_full(lw.w1[e]), r3 = gguf_rows_full(lw.w3[e]),
                               r2 = gguf_rows_full(lw.w2[e]);
    return gpu.moe->add_expert(l, e, (int)lin_fmt(lw.w1[e]), r1.data(), r3.data(), r2.data(), (int)lin_fmt(lw.w2[e]),
                               (int)lin_fmt(lw.w3[e]));
  };
  auto put = [&](const Cand& x) { gpu.dyn[x.l][x.e] = 1, gpu.on[x.l][x.e] = 1, ++added; };
  auto gone = [&](const Cand& o) { gpu.dyn[o.l][o.e] = 0, gpu.on[o.l][o.e] = 0, ++removed; };
  bool refused = false;
  if (first) {  // as many as the device takes, with the context chunks nobody needs before the next choice
    if (gattn.dev) gattn.dev->context_hold(ctx_hold);
    for (const Cand& x : ins) {
      if (!place(x.l, x.e, true)) {
        refused = true;
        break;
      }
      put(x);
    }
  } else {
    // who leaves and who comes, by the counts and the memory's accounting alone: a conversation's first choice is
    // the set its counts ask for, whatever an earlier conversation left; after it a resident leaves only for a
    // newcomer well above it
    std::vector<Cand> drops, adds;
    const double swap = follow.fresh ? 0.0 : GpuFollow::kSwap;
    // the conversations' context grew into the experts' share: the residents beyond it leave first (the set asked
    // for fits the budget, so the others cover it)
    size_t held_now = held;
    for (; oi < outs.size() && (follow.fresh || held_now > budget); ++oi)
      drops.push_back(outs[oi]), held_now -= ebytes(outs[oi].l, outs[oi].e);
    size_t avail = budget > held_now ? budget - held_now : 0;
    for (const Cand& x : ins) {
      const size_t need = ebytes(x.l, x.e);
      size_t gain = avail, oj = oi;
      while (gain < need && oj < outs.size() && x.heat > swap * outs[oj].heat)
        gain += ebytes(outs[oj].l, outs[oj].e), ++oj;
      if (gain < need) break;
      for (; oi < oj; ++oi) drops.push_back(outs[oi]);
      avail = gain - need;
      adds.push_back(x);
    }
    // on the device a newcomer takes the memory of a leaver of its size (the same three formats) as it is: nothing is
    // freed or allocated for the pair; the others' memory is freed first, then what is left placed in it
    auto fkey = [&](int l, int e) {
      return ((int)lin_fmt(L[l].w1[e]) << 16) | ((int)lin_fmt(L[l].w3[e]) << 8) | (int)lin_fmt(L[l].w2[e]);
    };
    std::vector<uint8_t> dused(drops.size(), 0), aused(adds.size(), 0);
    for (size_t a = 0; a < adds.size(); ++a) {
      GpuMoe::StreamExpert sx;
      if (!expert_slices(adds[a].l, adds[a].e, sx) || !gpu.moe->panel_stream()) continue;
      const int k = fkey(adds[a].l, adds[a].e);
      for (size_t d = 0; d < drops.size(); ++d) {
        if (dused[d] || fkey(drops[d].l, drops[d].e) != k) continue;
        if (gpu.moe->replace_expert_panels(drops[d].l, drops[d].e, adds[a].l, sx)) {
          dused[d] = aused[a] = 1;
          gone(drops[d]), put(adds[a]);
        }
        break;
      }
    }
    for (size_t d = 0; d < drops.size(); ++d)
      if (!dused[d]) gpu.moe->remove_expert(drops[d].l, drops[d].e), gone(drops[d]);
    // the context's chunks first (out of what the leavers freed, or back to the device for the newcomers)
    if (gattn.dev && gattn.dev->context_hold(ctx_hold) < ctx_hold)
      spdlog::warn("GPU context memory: the device gave {} of the {} a conversation needs before the next choice",
                   human_bytes((double)gattn.dev->context_held_bytes()), human_bytes((double)ctx_hold));
    for (size_t a = 0; a < adds.size(); ++a) {
      if (aused[a]) continue;
      if (place(adds[a].l, adds[a].e, false))
        put(adds[a]);
      else
        spdlog::warn("GPU experts: l{}.e{} does not fit the memory freed for it", adds[a].l, adds[a].e);
    }
  }
  follow.fresh = false;
  gpu.moe->sync();
  if (first) {
    follow.cap = 1 + ctx_now;  // (never 0 again)
    for (int l = lo; l <= hi; ++l)
      for (int e = 0; e < E; ++e)
        if (gpu.dyn[l][e]) follow.cap += ebytes(l, e);
    // the candidates ended before the device's memory did: the rest of it counts too
    const size_t fr = gpu.moe->free_device_bytes(), keep = gpu_keep_free();
    if (!refused && fr > keep) follow.cap += (fr - keep) / follow.gran * follow.gran;
  }
  double got = 0;
  for (const Cand& x : cand) got += gpu.dyn[x.l][x.e] ? x.heat : 0.0;
  int resident = 0;
  for (int l = lo; l <= hi; ++l) {
    for (int e = 0; e < E; ++e) resident += gpu.dyn[l][e];
  }
  if (added || removed)
    spdlog::info(
        "GPU experts follow the prompt: {} of its routed experts resident ({} uploaded, {} dropped) in {:.2f}s, {:.1f} "
        "% of the prefills' "
        "routed selections (mean over the layers); {:.2f} GB of the device free, {:.2f} GB of it context memory lent "
        "to them",
        resident, added, removed, now_sec() - t0, 100.0 * got / (double)std::max<uint64_t>(pairs, 1),
        gpu.moe->free_device_bytes() / 1e9,
        gattn.dev ? (gattn.dev->context_budget() - gattn.dev->context_bytes() - gattn.dev->context_held_bytes()) / 1e9
                  : 0.0);
}

// forward_multi's start: each conversation of the step settles its previous step (gpu_follow_settle)
void Dsv4Model::Impl::gpu_follow_multi_begin(const Dsv4Model::ConvStep* q, int n) {
  if (follow.heat.empty()) return;
  for (int k = 0; k < n; ++k) {
    set_conv(q[k].conv);
    gpu_follow_settle(q[k].pos);
  }
}

void Dsv4Model::Impl::gpu_follow_multi_record(int rows, int r1) {
  follow.pend_dst = nullptr;
  if (follow.heat.empty()) return;
  if (follow.pend_multi.empty()) follow.pend_multi.assign(L.size() * GpuFollow::kPendRows * GpuFollow::kPendA, -1);
  follow.pend_dst = follow.pend_multi.data(), follow.pend_rows = rows, follow.pend_r1 = r1;
}

void Dsv4Model::Impl::gpu_follow_multi_end(const Dsv4Model::ConvStep* q, int n, const int* row0) {
  if (follow.heat.empty()) return;
  follow.pend_dst = nullptr;
  for (int k = 0; k < n; ++k) {
    set_conv(q[k].conv);
    pend_alloc();
    for (int l = lo; l <= hi; ++l) {
      const int A = L[l].n_act;
      if (L[l].dspark || A > GpuFollow::kPendA) continue;
      const size_t base = (size_t)l * GpuFollow::kPendRows * GpuFollow::kPendA;
      memcpy(follow.pend.data() + base, follow.pend_multi.data() + base + (size_t)row0[k] * A,
             (size_t)q[k].T * A * sizeof(int32_t));
    }
    follow.pend_T = follow.pend_keep = q[k].T;
  }
}

// false: a slice could not be pinned (the expert stays unpinned)
bool Dsv4Model::Impl::xpin_set(int l, int e, bool on) {
  HostSlices& r = gpu.pin_r[l][e];
  if (!on) {
    for (const auto& [q, b] : r) gpu.moe->unpin(q, b);
    r.clear(), gpu.pin_s[l][e].clear();
  } else {
    gpu.pin_s[l][e] = stream_slices(l, e);
    r = merge_slices(gpu.pin_s[l][e]);
    for (size_t i = 0; i < r.size(); ++i)
      if (!gpu.moe->pin(r[i].first, r[i].second)) {
        while (i-- > 0) gpu.moe->unpin(r[i].first, r[i].second);
        r.clear(), gpu.pin_s[l][e].clear();
        return false;
      }
  }
  gpu.pin[l][e] = on;
  gpu.pin_n += on ? 1 : -1;
  return true;
}

void Dsv4Model::Impl::xpin_update() {
  if (!gpu.exact_stream || gpu.pin.empty()) return;
  SpreadPolicyScope spread;  // (the driver's page arrays of the pinned ranges)
  std::vector<std::tuple<float, int, int>> h;
  for (int l = lo; l <= hi; ++l)
    for (int e = 0; e < (int)gpu.pin_heat[l].size(); ++e)
      if (gpu.pin_heat[l][e] > 0.f || gpu.pin[l][e]) h.push_back({-gpu.pin_heat[l][e], l, e});
  const size_t k = std::min<size_t>(h.size(), (size_t)GpuExperts::kPinMax);
  std::partial_sort(h.begin(), h.begin() + k, h.end());
  for (size_t i = 0; i < h.size(); ++i) {  // out: past the first k, or moved by a tier since it was pinned
    const int l = std::get<1>(h[i]), e = std::get<2>(h[i]);
    if (gpu.pin[l][e] && (i >= k || !xpinned(l, e))) xpin_set(l, e, false);
  }
  for (size_t i = 0; i < k; ++i)
    if (std::get<0>(h[i]) < 0.f && !gpu.pin[std::get<1>(h[i])][std::get<2>(h[i])])
      xpin_set(std::get<1>(h[i]), std::get<2>(h[i]), true);
  for (auto& v : gpu.pin_heat)
    for (float& x : v) x *= 0.5f;
  spdlog::debug(
      "GPU stream pins: {} experts, {:.2f} GB in {} ranges; the prefill's picks: {} of {} pinned; {} experts with heat",
      gpu.pin_n, gpu.moe->pinned_bytes() / 1e9, gpu.moe->pinned_ranges(), gpu.picks_pinned, gpu.picks, h.size());
  gpu.picks = gpu.picks_pinned = 0;
}

void Dsv4Model::Impl::setup_gpu_panel_stream() {
  ZoneScoped;
  if (!gpu.moe || cq.any) return;
  bool any = false;
  for (int l = lo; l <= hi && !any; ++l)
    if (!L[l].dspark)
      for (int e = 0; e < c.n_experts && !any; ++e) any = L[l].w1[e].present && wfmt_is_gguf(lin_fmt(L[l].w1[e]));
  if (!any || !gpu.moe->set_panel_stream()) return;
  const double t0 = now_sec();
  size_t reg = 0, failed = 0;
  auto regb = [&](void* q, size_t b) {
    if (!q || !b) return;
    if (gpu.moe->register_records(q, b))
      reg += b;
    else
      failed += b;
  };
  for (const auto& [q, b] : pack.host_regions()) regb(q, b);
  for (int n = 0; n < nn; ++n)
    if (n < (int)tiers.node.size() && tiers.node[n]) regb(tiers.node[n]->spare_mem.ptr, tiers.node[n]->spare_mem.size);
  gpu.panel_stream = true;
  spdlog::info(
      "GPU: GGUF experts streamed in prefill (up to {} per layer and chunk), {:.1f} GB of panels pinned in {:.1f}s{}",
      GpuExperts::kGgufStream, reg / 1e9, now_sec() - t0,
      failed ? fmt::format(", {:.1f} GB not (copied through staging)", failed / 1e9).c_str() : "");
}

void Dsv4Model::Impl::setup_gpu_ceepuq() {
  ZoneScoped;
  if (!gpu.moe || !cq.any) return;
  std::vector<const float*> sh(L.size(), nullptr), si(L.size(), nullptr);
  for (int l = lo; l <= hi; ++l)
    if (!L[l].ceepuq.empty() && !L[l].dspark) sh[l] = L[l].ceepuq[0].sh, si[l] = L[l].ceepuq[0].si;
  GpuMoe::CeepuqTables t;
  for (int K = 2; K <= 4; ++K)
    t.table[K] = cq.tb.table[K].data(), t.size[K] = (int)cq.tb.table[K].size(), t.scale[K] = cq.tb.scale[K];
  t.s256 = cq.tb.s256;
  if (!gpu.moe->set_ceepuq(t, sh, si)) {
    spdlog::warn("GPU: no CEEPUQ expert streaming (the GPU's tensor-core path is off)");
    return;
  }
  {
    std::vector<int> s0;
    for (int n = 0; n < nn; ++n)
      if (gpu.node_sock[n] == 0) s0.push_back(n);
    gpu.xrows = (float*)nodes_striped_alloc((size_t)T_max * c.dim * 4, s0.data(), (int)s0.size(), &gpu.xrows_map,
                                            nullptr, "streamed CEEPUQ experts' rows");
    if (!gpu.moe->set_exact_rows(gpu.xrows, (size_t)T_max)) {
      spdlog::warn("GPU: no CEEPUQ expert streaming (the host rows could not be registered)");
      return;
    }
  }
  gpu.exact_stream = true;
  gpu.pin.assign(L.size(), {});
  gpu.pin_heat.assign(L.size(), {});
  gpu.pin_r.assign(L.size(), {});
  gpu.pin_s.assign(L.size(), {});
  for (int l = lo; l <= hi; ++l)
    if (!L[l].dspark)
      gpu.pin[l].assign(c.n_experts, 0), gpu.pin_heat[l].assign(c.n_experts, 0.f), gpu.pin_r[l].assign(c.n_experts, {}),
          gpu.pin_s[l].assign(c.n_experts, {});
  spdlog::info(
      "GPU: CEEPUQ / F4I experts streamed in prefill (up to {} per layer and chunk; the {} hottest pinned, chosen "
      "after each prefill)",
      GpuExperts::kExactStream, GpuExperts::kPinMax);
}

}  // namespace xeno
