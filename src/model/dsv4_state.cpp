// DSV4: prefix snapshots, the state blob (export / import, deltas), rollback.
#include "model/dsv4_impl.h"

namespace xeno {

// layer l's segments with nc compressed entries
void Dsv4Model::Impl::layer_segments(int l, int nc, std::vector<StateSeg>& v) {
  LayerState& st = S[l];
  const int g = gattn_on(l) ? l : -1;
  v.push_back(
      {g >= 0 ? nullptr : st.win[0], (size_t)c.window * kKvEntryBytes, g, 0});  // replica 0 (import broadcasts it)
  v.push_back({(uint8_t*)st.cstate.kv, st.cstate.n * 4, g, 1});
  v.push_back({(uint8_t*)st.cstate.score, st.cstate.n * 4, g, 2});
  if (owns_comp(l)) {  // (the GPU's caches when g >= 0: st.comp is then empty)
    v.push_back({st.comp.data(), (size_t)nc * kKv41CompBytes, g, 3});
    v.push_back({st.icomp.data(), (size_t)((nc + kIdxGroup - 1) / kIdxGroup) * kIdxGroupBytes, g, 4});
  }
}

void Dsv4Model::Impl::state_segments(std::vector<StateSeg>& v) {
  for (int l : state_ids()) layer_segments(l, n_comp_of(l), v);
}

// a segment's bytes [off, off + n) out of the model (to_host) or into it
void Dsv4Model::Impl::seg_copy(const StateSeg& s, size_t off, size_t n, uint8_t* host, bool to_host) {
  if (!n) return;
  if (s.l >= 0)
    gattn.dev->state_copy(s.l, s.k, host, n, to_host, off);
  else if (to_host)
    pool_memcpy(pool, host, s.p + off, n);
  else
    pool_memcpy(pool, s.p + off, host, n);
}

size_t Dsv4Model::Impl::state_size(int) {
  std::vector<StateSeg> v;
  state_segments(v);
  size_t n = state_header_bytes();
  for (auto& s2 : v) n += s2.n;
  return n;
}

void Dsv4Model::Impl::state_export(int pos, uint8_t* dst) {
  ZoneScopedN("state export");
  ingest_flush();
  XENO_CHECK(!rowwin.owed, "state_export({}) inside the prefill span [{}, {}): the state is whole at its end", pos,
             rowwin.span.begin, rowwin.span.end);
  state_header(pos, dst);
  size_t off = state_header_bytes();
  std::vector<StateSeg> v;
  state_segments(v);
  for (auto& s2 : v) {
    seg_copy(s2, 0, s2.n, dst + off, true);
    off += s2.n;
  }
}

void Dsv4Model::Impl::import_done(const EngramCtx& ec) {
  for (int l : active_layers()) {
    win_broadcast(l);
    rec[l].valid = false;
  }
  if (eng.hash) eng.hash->restore(ec);
  eng.rec.valid = false;
  conv.snaps.clear();
  span_drop();
}

// the base's compressed counts per active layer (false: not a header of this configuration at or before pos)
bool Dsv4Model::Impl::delta_base(int pos, const uint8_t* base, size_t base_head, std::vector<uint32_t>& nc0,
                                 int* base_pos) const {
  const size_t nl = state_ids().size();
  const uint32_t* h = (const uint32_t*)base;
  if (base_head < state_header_bytes() || h[0] != kStateMagic || h[1] != state_version() || (int)h[2] > pos ||
      h[3] != nl)
    return false;
  nc0.resize(nl);
  for (size_t i = 0; i < nl; ++i) nc0[i] = h[4 + 2 * i];
  *base_pos = (int)h[2];
  return true;
}

void Dsv4Model::Impl::snapshot_save(int pos) {
  ZoneScopedN("snapshot save");
  ingest_flush();
  XENO_CHECK(!rowwin.owed, "snapshot_save({}) inside the prefill span [{}, {}): the state is whole at its end", pos,
             rowwin.span.begin, rowwin.span.end);
  while (!conv.snaps.empty() && conv.snaps.back().pos >= pos)
    conv.snaps.pop_back();  // (of a sequence this one replaced)
  if ((int)conv.snaps.size() == Conversations::kSnapshots) conv.snaps.erase(conv.snaps.begin());
  unsigned used = 0;
  for (const StateSnapshot& s : conv.snaps) used |= 1u << s.gslot;
  conv.snaps.emplace_back();
  StateSnapshot& snap = conv.snaps.back();
  while (used >> snap.gslot & 1) ++snap.gslot;
  snap.win.assign(L.size(), {});
  snap.n_comp.assign(L.size(), 0);
  snap.n_icomp.assign(L.size(), 0);
  snap.cstate.assign(L.size(), {});
  for (int l : active_layers()) {
    const LayerState& st = S[l];
    if (!gattn_on(l)) snap.win[l].assign(st.win[0], st.win[0] + (size_t)c.window * kKvEntryBytes);
    snap.n_comp[l] = st.n_comp;
    snap.n_icomp[l] = st.n_icomp;
    snap.cstate[l].save(st.cstate);
  }
  if (eng.hash) snap.eng = eng.hash->save(pos);
  if (gattn.dev) gattn.dev->snapshot_save(snap.gslot);
  snap.pos = pos;
}

bool Dsv4Model::Impl::snapshot_restore(int pos) {
  ZoneScopedN("snapshot restore");
  ingest_flush();
  size_t i = 0;
  while (i < conv.snaps.size() && conv.snaps[i].pos != pos) ++i;
  if (i == conv.snaps.size()) return false;
  conv.snaps.resize(i + 1);
  StateSnapshot& snap = conv.snaps[i];
  for (int l : active_layers()) {
    LayerState& st = S[l];
    if (!snap.win[l].empty())
      for (uint8_t* wr : st.win) memcpy(wr, snap.win[l].data(), snap.win[l].size());
    st.n_comp = snap.n_comp[l];
    st.n_icomp = snap.n_icomp[l];
    snap.cstate[l].load(st.cstate);
    rec[l].valid = false;
  }
  if (gattn.dev) gattn.dev->snapshot_restore(snap.gslot);
  if (eng.hash) eng.hash->restore(snap.eng);
  eng.rec.valid = false;
  span_drop();
  return true;
}

void Dsv4Model::Impl::state_header(int pos, uint8_t* dst) {
  const std::vector<int> al = state_ids();
  uint32_t* h = (uint32_t*)dst;
  h[0] = kStateMagic;
  h[1] = state_version();
  h[2] = (uint32_t)pos;
  h[3] = (uint32_t)al.size();
  for (size_t i = 0; i < al.size(); ++i) {
    h[4 + 2 * i] = (uint32_t)n_comp_of(al[i]);
    h[5 + 2 * i] = (uint32_t)(gattn_on(al[i]) ? gattn.dev->n_comp(al[i]) : S[al[i]].n_icomp);
  }
  if (eng.hash) {
    const EngramCtx ec = eng.hash->save(pos);
    memcpy(dst + state_eng_off(), &ec, sizeof ec);
  }
}

// A header's counts into the model (false: a blob of another configuration or position, or no context memory)
bool Dsv4Model::Impl::import_header(int pos, const uint8_t* src, size_t bytes, EngramCtx& ec) {
  const std::vector<int> al = state_ids();
  const uint32_t* h = (const uint32_t*)src;
  if (bytes < state_header_bytes() || h[0] != kStateMagic || h[1] != state_version() || (int)h[2] != pos ||
      h[3] != al.size())
    return false;
  ec = EngramCtx{};
  if (eng.hash) {
    memcpy(&ec, src + state_eng_off(), sizeof ec);
    if (ec.pos != pos) return false;
  }
  const int64_t gcap = max_seq;
  if (pos + 1 >= gcap || !reserve(pos + 1)) return false;  // (no context memory: the caller frees some and asks again)
  for (size_t i = 0; i < al.size(); ++i) {
    const LayerState& st = S[al[i]];
    // capacity: the GPU slot's (gpu_attn.cu add_layer: positions / ratio + 1 entries) or the CPU caches'
    const size_t cap =
        gattn_on(al[i]) && owns_comp(al[i]) ? (size_t)(gcap / L[al[i]].ratio + 1) * kKv41CompBytes : st.comp.size();
    const size_t icap = gattn_on(al[i]) && owns_comp(al[i])
                            ? (size_t)((gcap / L[al[i]].ratio + 1 + kIdxGroup - 1) / kIdxGroup) * kIdxGroupBytes
                            : st.icomp.size();
    if ((size_t)h[4 + 2 * i] * kKv41CompBytes > cap ||
        (size_t)(h[5 + 2 * i] + kIdxGroup - 1) / kIdxGroup * kIdxGroupBytes > icap)
      return false;  // parked with a larger KV capacity
  }
  for (size_t i = 0; i < al.size(); ++i) {
    S[al[i]].n_comp = (int)h[4 + 2 * i];
    S[al[i]].n_icomp = (int)h[5 + 2 * i];
    if (gattn_on(al[i])) gattn.dev->set_n_comp(al[i], (int)h[4 + 2 * i]);
  }
  return true;
}

bool Dsv4Model::Impl::state_import(int pos, const uint8_t* src, size_t bytes) {
  ZoneScopedN("state import");
  ingest_flush();
  EngramCtx ec;
  if (!import_header(pos, src, bytes, ec)) return false;
  std::vector<StateSeg> v;
  state_segments(v);
  size_t off = state_header_bytes();
  for (auto& s2 : v) off += s2.n;
  if (off != bytes) return false;
  off = state_header_bytes();
  for (auto& s2 : v) {
    seg_copy(s2, 0, s2.n, (uint8_t*)src + off, false);
    off += s2.n;
  }
  import_done(ec);
  return true;
}

// where segment s's bytes in a delta on a base of nc0 compressed entries start (the rolling segments: whole)
static size_t delta_from(const StateSeg& s, uint32_t nc0, size_t comp_bytes) {
  if (s.k == 3) return (size_t)nc0 * comp_bytes;
  if (s.k == 4) return (size_t)(nc0 / kIdxGroup) * kIdxGroupBytes;
  return 0;
}

size_t Dsv4Model::Impl::state_delta_size(int pos, const uint8_t* base, size_t base_head) {
  ingest_flush();
  std::vector<uint32_t> nc0;
  int bpos;
  if (rowwin.owed || !delta_base(pos, base, base_head, nc0, &bpos)) return 0;
  const std::vector<int> al = state_ids();
  size_t n = delta_header_bytes();
  std::vector<StateSeg> v;
  for (size_t i = 0; i < al.size(); ++i) {
    if ((int)nc0[i] > n_comp_of(al[i])) return 0;
    v.clear();
    layer_segments(al[i], n_comp_of(al[i]), v);
    for (auto& s2 : v) n += s2.n - delta_from(s2, nc0[i], kKv41CompBytes);
  }
  return n;
}

void Dsv4Model::Impl::state_export_delta(int pos, const uint8_t* base, size_t base_head, uint8_t* dst) {
  ZoneScopedN("state export (delta)");
  ingest_flush();
  XENO_CHECK(!rowwin.owed, "state_export_delta({}) inside the prefill span [{}, {}): the state is whole at its end",
             pos, rowwin.span.begin, rowwin.span.end);
  std::vector<uint32_t> nc0;
  int bpos;
  XENO_CHECK(delta_base(pos, base, base_head, nc0, &bpos), "state_export_delta({}): not a base of this state", pos);
  const uint32_t dh[2] = {kDeltaMagic, (uint32_t)bpos};
  memcpy(dst, dh, 8);
  state_header(pos, dst + 8);
  const std::vector<int> al = state_ids();
  size_t off = delta_header_bytes();
  std::vector<StateSeg> v;
  for (size_t i = 0; i < al.size(); ++i) {
    v.clear();
    layer_segments(al[i], n_comp_of(al[i]), v);
    for (auto& s2 : v) {
      const size_t f = delta_from(s2, nc0[i], kKv41CompBytes);
      seg_copy(s2, f, s2.n - f, dst + off, true);
      off += s2.n - f;
    }
  }
}

bool Dsv4Model::Impl::state_import_delta(int pos, const uint8_t* base, size_t base_bytes, const uint8_t* delta,
                                         size_t bytes) {
  ZoneScopedN("state import (delta)");
  ingest_flush();
  std::vector<uint32_t> nc0;
  int bpos;
  uint32_t dh[2];
  if (bytes < delta_header_bytes() || base_bytes < state_header_bytes()) return false;
  memcpy(dh, delta, 8);
  if (dh[0] != kDeltaMagic || !delta_base(pos, base, base_bytes, nc0, &bpos) || (int)dh[1] != bpos) return false;
  if (eng.hash) {  // (the base's own look-back position: a header of its position)
    EngramCtx bc;
    memcpy(&bc, base + state_eng_off(), sizeof bc);
    if (bc.pos != bpos) return false;
  }
  const std::vector<int> al = state_ids();
  const uint32_t* h = (const uint32_t*)(delta + 8);
  if (h[3] != al.size()) return false;
  for (size_t i = 0; i < al.size(); ++i)
    if (h[4 + 2 * i] < nc0[i]) return false;
  // the sizes: the base's segments with its counts, the delta's with the state's
  size_t boff = state_header_bytes();
  std::vector<StateSeg> v;
  for (size_t i = 0; i < al.size(); ++i) {
    v.clear();
    layer_segments(al[i], (int)nc0[i], v);
    for (auto& s2 : v) boff += s2.n;
  }
  if (boff != base_bytes) return false;
  EngramCtx ec;
  if (!import_header(pos, delta + 8, bytes - 8, ec)) return false;
  size_t doff = delta_header_bytes();
  boff = state_header_bytes();
  std::vector<StateSeg> vb;
  for (size_t i = 0; i < al.size(); ++i) {
    v.clear(), vb.clear();
    layer_segments(al[i], n_comp_of(al[i]), v);
    layer_segments(al[i], (int)nc0[i], vb);
    for (size_t s = 0; s < v.size(); ++s) {
      const size_t f = delta_from(v[s], nc0[i], kKv41CompBytes);
      doff += v[s].n - f;
      if (doff > bytes) return false;
    }
  }
  if (doff != bytes) return false;
  doff = delta_header_bytes();
  for (size_t i = 0; i < al.size(); ++i) {
    v.clear(), vb.clear();
    layer_segments(al[i], n_comp_of(al[i]), v);
    layer_segments(al[i], (int)nc0[i], vb);
    for (size_t s = 0; s < v.size(); ++s) {
      const size_t f = delta_from(v[s], nc0[i], kKv41CompBytes);
      seg_copy(v[s], 0, f, (uint8_t*)base + boff, false);  // the base's rows below its counts
      seg_copy(v[s], f, v[s].n - f, (uint8_t*)delta + doff, false);
      boff += vb[s].n;
      doff += v[s].n - f;
    }
  }
  import_done(ec);
  return true;
}

// restore the state recorded by the last verification forward, keeping only its first `keep` tokens (a pending
// drafter ingest stays pending: nothing it reads or writes is touched)
void Dsv4Model::Impl::rollback(int keep) {
  ZoneScopedN("rollback");
  if (follow.pend_T > 0) follow.pend_keep = std::min(follow.pend_keep, std::max(keep, 0));
  const int D = c.head_dim, W = c.window;
  if (gattn.dev) gattn.dev->rollback(keep);
  if (eng.rec.valid) {  // the n-gram look-back forgets the rejected tokens (within the hasher's rewind depth T_max)
    if (keep < eng.rec.T) eng.hash->truncate(eng.rec.pos + keep);
    eng.rec.valid = false;
  }
  for (int l = lo; l <= hi; ++l) {
    LayerRecord& rc = rec[l];
    if (!rc.valid) continue;
    LayerState& st = S[l];
    LayerW& w = L[l];
    const int T = rc.T, t0 = std::max(0, T - W);
    for (int t = std::max(keep, t0); t < T; ++t)
      for (uint8_t* wr : st.win)
        memcpy(wr + (size_t)((rc.pos + t) % W) * kKvEntryBytes, rc.ring_old.data() + (size_t)(t - t0) * kKvEntryBytes,
               kKvEntryBytes);
    if (owns_comp(l) && keep < T) {
      rc.cstate0.restore(st.cstate);
      st.n_comp = rc.n_comp0;
      st.n_icomp = rc.n_icomp0;
      // the kept tokens' positions are in the cache (written from these rows): advance the state only
      for (int t = 0; t < keep; ++t)
        compress_token41(l, rc.pos + t, rc.ckv.data() + (size_t)t * D, rc.csc.data() + (size_t)t * D, nullptr);
      st.n_comp = st.n_icomp = (int)((rc.pos + keep) / w.ratio);
    }
    rc.valid = false;
  }
}

}  // namespace xeno
