// DSV4: conversations (dsv4_conv.h): their CPU state, the decode path's second buffer set, context memory.
#include "model/dsv4_impl.h"

namespace xeno {

// At load, before the fit check: the conversations' CPU state — the drafter layers' rings of conversations 1..,
// the second decode buffer set (dec_alloc) — in the node arenas, which the fit counts; their Engram look-back on the
// heap.
void Dsv4Model::Impl::conv_alloc() {
  ZoneScoped;
  if (!gattn.want) return;
  const int n = Dsv4Model::kConversations;
  for (int l : active_layers())
    if (L[l].dspark) {
      XENO_CHECK(!owns_comp(l), "drafter layer {} owns a compressed cache: per-conversation state not supported", l);
      conv.dlayers.push_back(l);
    }
  conv.all.resize(n);
  conv.all[0].S.resize(conv.dlayers.size());
  conv.all[0].rec.resize(conv.dlayers.size());
  const size_t ring = (size_t)c.window * kKvEntryBytes;
  for (int k = 1; k < n; ++k) {
    ConvState& z = conv.all[k];
    z.S.resize(conv.dlayers.size());
    z.rec.resize(conv.dlayers.size());
    for (LayerState& st : z.S) {
      st.win.resize(nn);
      for (int nd = 0; nd < nn; ++nd) {
        st.win[nd] = (uint8_t*)ns[nd].arena.alloc(ring, 64);
        memset(st.win[nd], 0, ring);
      }
    }
    if (eng.meta) z.eng_hash = std::make_unique<EngramHasher>(*eng.meta, f_max);
  }
  dec_alloc();
}

// After the GPU setup: the conversations' RoPE windows and their counts of the GPU's followed experts
void Dsv4Model::Impl::conv_attach() {
  if (conv.all.empty()) return;
  XENO_CHECK(gattn.dev && gattn.dev->slots() == (int)conv.all.size(),
             "conversations: {} prepared, the GPU attention has {} slots", conv.all.size(),
             gattn.dev ? gattn.dev->slots() : 0);
  for (size_t k = 1; k < conv.all.size(); ++k) {
    ConvState& z = conv.all[k];
    z.rope_win = rope_win, z.rope_comp = rope_comp;
    z.rope_win.clear(), z.rope_comp.clear();
    z.follow.heat.resize(follow.heat.size());
    for (size_t l = 0; l < follow.heat.size(); ++l) z.follow.heat[l].assign(follow.heat[l].size(), 0u);
  }
  spdlog::info("{} conversations: drafter rings and Engram look-back each", conv.all.size());
}

// the decode path's second buffer set (forward_multi, forward_split): every node's replicas, input and activations
// for kDecodeMaxT rows, the output rows, the predicted gate rows, the waiting workers' read ranges
void Dsv4Model::Impl::dec_alloc() {
  const int Td = std::min(T_max, kDecodeMaxT), H = c.hc_mult, D = c.dim;
  for (int n = 0; n < nn; ++n) {
    NodeScratch& s = ns[n];
    auto F = [&](size_t k) { return (float*)s.arena.alloc(k * 4, 64); };
    s.x_hc_rep2 = F((size_t)Td * H * D);
    s.pre_rep2 = F((size_t)Td * H);
    s.pin_rep2 = F((size_t)Td * H);
    s.post_rep2 = F((size_t)Td * H);
    s.comb_rep2 = F((size_t)Td * H * H);
    s.xn2 = F((size_t)Td * D);
    const int tabs = any_f4i ? Td : 0;
    act_bind(s.act_x2, s.arena.alloc(act_scratch_bytes(Td, D, hc.x_kinds, tabs), 64), Td, D, hc.x_kinds, tabs);
    if (hc.x_alias) s.act_x2.f = s.xn2;
  }
  bufs.out2 = (float*)bufs.arena.alloc((size_t)Td * D * 4, 64);
  ahead.gate = (float*)bufs.arena.alloc((size_t)Td * c.n_experts * 4, 64);
  ahead.pf = std::vector<AheadReads>(pool.nthreads());
}

// Context chunks lent to the followed GPU experts (gpu_follow) come back from the device as a conversation grows
// into them; when the device would give them out of what the step graphs need, experts leave first.
bool Dsv4Model::Impl::reserve(int64_t positions) {
  if (!gattn.dev) return positions <= max_seq;
  if (positions <= gattn.dev->reserved()) return gattn.dev->reserve(positions);
  if (positions > max_seq) return false;
  const size_t want = gattn.dev->context_bytes_for(positions), mapped = gattn.dev->slot_context_bytes();
  const size_t need = want > mapped ? want - mapped : 0, held = gattn.dev->context_held_bytes();
  if (need > gattn.dev->context_budget() - gattn.dev->context_bytes())
    return false;  // the budget is short: the caller's to free
  if (need > held && gpu.moe && follow.cap) {
    const size_t back = need - held, fr = gpu.moe->free_device_bytes(), keep = gpu_keep_free();
    if (fr < back + keep) follow_evict(back + keep - fr);
  }
  while (!gattn.dev->reserve(positions))
    if (!follow_evict(1)) return false;  // (one more expert)
  return true;
}

// the current conversation's CPU state <-> z (ConvState)
void Dsv4Model::Impl::conv_exchange(ConvState& z) {
  for (size_t i = 0; i < conv.dlayers.size(); ++i)
    std::swap(S[conv.dlayers[i]], z.S[i]), std::swap(rec[conv.dlayers[i]], z.rec[i]);
  std::swap(eng.hash, z.eng_hash);
  std::swap(eng.next, z.eng_next);
  std::swap(eng.rec, z.eng_rec);
  std::swap(conv.snaps, z.snaps);
  std::swap(rowwin.span, z.span);
  std::swap(rope_win, z.rope_win);
  std::swap(rope_comp, z.rope_comp);
  std::swap(rowwin.owed, z.owed);
  std::swap(recording, z.recording);
  std::swap(drafter.mh_row0, z.mh_row0);
  std::swap(static_cast<FollowConv&>(follow), z.follow);
  follow.pend_dst = nullptr;  // (it may point into the conversation's pending rows)
}

void Dsv4Model::Impl::set_conv(int k) {  // (a pending ingest names its conversation: drafter.ing_pend)
  if (k == conv.cur) return;
  XENO_CHECK(!conv.all.empty(), "several conversations need the attention on the GPU");
  XENO_CHECK(k >= 0 && k < (int)conv.all.size(), "conversation {} of {}", k, conv.all.size());
  conv_exchange(conv.all[conv.cur]);
  conv_exchange(conv.all[k]);
  conv.cur = k;
  gattn.dev->set_slot(k);
}

// window ring replica 0 -> the other nodes' replicas (after a restore / import wrote replica 0)
void Dsv4Model::Impl::win_broadcast(int l) {
  if (gattn_on(l)) return;  // the device holds this layer's ring: the nodes' copies have no reader
  const size_t n = (size_t)c.window * kKvEntryBytes;
  for (int k = 1; k < nn; ++k) memcpy(S[l].win[k], S[l].win[0], n);
}

}  // namespace xeno
