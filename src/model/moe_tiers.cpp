// CEEPUQ expert tiers (moe_tier.h): experts move between node memory and the DDR tier by use.
#include "model/moe_cpu_impl.h"
#include "model/ceepuq_place.h"
#include <unordered_map>

namespace xeno {

// n bytes to memory that is not read soon (a demotion's DDR slot): streaming stores, no read for ownership on the
// DIMM. d and s 64 B-aligned (CEEPUQ records are), any n.
void copy_stream(uint8_t* d, const uint8_t* s, size_t n) {
  size_t i = 0;
  if (!(((uintptr_t)d | (uintptr_t)s) & 63))
    for (; i + 64 <= n; i += 64) _mm512_stream_si512((__m512i*)(d + i), _mm512_load_si512((const __m512i*)(s + i)));
  if (i < n) memcpy(d + i, s + i, n - i);
  _mm_sfence();
}

MoeTier::~MoeTier() {
  if (spare_mem.ptr) node_free(spare_mem);
}
void MoeTier::init(int node_, int layers, double half_life_steps, int dmax_) {
  node = node_;
  index.assign((size_t)layers * kKey, -1);
  lambda = half_life_steps > 0 ? std::log(2.0) / half_life_steps : 0.0;
  dmax = std::max(1, dmax_);
}
void MoeTier::add(int layer, int expert, ColLinear* w1, ColLinear* w3, ColLinear* w2, size_t cap) {
  XENO_CHECK(expert < kKey && (size_t)layer * kKey + expert < index.size(), "MoeTier: layer {} expert {}", layer, expert);
  Ent e;
  ColLinear* cl[3] = {w1, w3, w2};
  for (int i = 0; i < 3; ++i) {
    e.cl[i] = cl[i];
    e.pm[i] = &cl[i]->part[node];
    e.home.rec[i] = const_cast<uint8_t*>(e.pm[i]->data);
    e.b[i] = e.pm[i]->bytes;
  }
  if (!e.b[0] || !e.b[1] || !e.b[2]) return;  // no rows of the expert on this node
  const size_t own = slot_bytes({e.b[0], e.b[1], e.b[2]});
  XENO_CHECK(!cap || cap >= own, "MoeTier: layer {} expert {}: a {} B slot for {} B of records", layer, expert, cap, own);
  e.cap = e.home.cap = cap ? cap : own;
  e.layer = layer;
  e.expert = expert;
  e.ddr = e.home_ddr = w1->ddr ? 1 : 0;
  index[(size_t)layer * kKey + expert] = (int)ents.size();
  ents.push_back(e);
}
MoeTier::Classes MoeTier::classify(const std::vector<std::array<size_t, 3>>& sz, const std::vector<size_t>& caps,
                                    int spare_slots) {
  ZoneScopedN("moe tier classify");
  XENO_CHECK(caps.size() == sz.size(), "MoeTier::classify: {} capacities for {} experts", caps.size(), sz.size());
  Classes r;
  r.of.resize(sz.size());
  std::vector<std::array<size_t, 3>> d;  // distinct sizes, in first-seen order
  for (size_t i = 0; i < sz.size(); ++i) {
    const size_t c = (size_t)(std::find(d.begin(), d.end(), sz[i]) - d.begin());
    if (c == d.size()) d.push_back(sz[i]);
    r.of[i] = (int)c;
  }
  bool padded = false;  // ceepuq_tier_pad's classes (every node's): their capacities, whatever this node's sizes
  for (size_t i = 0; i < sz.size() && !padded; ++i) padded = caps[i] != slot_bytes(sz[i]);
  if ((int)d.size() <= kExactClasses && !padded) {
    r.b = d;
    for (const auto& b : d) r.cap.push_back(slot_bytes(b)), r.spare.push_back(spare_slots);
    return r;
  }
  r.exact = false;
  const std::vector<size_t>& t = caps;
  std::vector<size_t> u = t;  // the classes: the distinct capacities, ascending
  std::sort(u.begin(), u.end());
  u.erase(std::unique(u.begin(), u.end()), u.end());
  XENO_CHECK(u.size() <= 250, "MoeTier: {} distinct slot capacities ({} .. {} B): more than the 250 size classes", u.size(),
             u.front(), u.back());
  std::vector<long> cnt(u.size(), 0);
  r.b.assign(u.size(), {0, 0, 0});
  r.cap = u;
  for (size_t i = 0; i < sz.size(); ++i) {
    const int c = (int)(std::lower_bound(u.begin(), u.end(), t[i]) - u.begin());
    if (!cnt[c]++) r.b[c] = sz[i];
    r.of[i] = c;
  }
  for (size_t c = 0; c < u.size(); ++c) r.spare.push_back(ceepuq_tier_spares(cnt[c], (long)sz.size(), spare_slots));
  return r;
}
size_t MoeTier::spare_bytes(const std::vector<std::array<size_t, 3>>& sizes, const std::vector<size_t>& caps,
                            int spare_slots) {
  const Classes k = classify(sizes, caps, spare_slots);
  size_t t = 0;
  for (size_t c = 0; c < k.cap.size(); ++c) t += (size_t)k.spare[c] * k.cap[c];
  return t;
}
bool MoeTier::finish(int spare_slots) {
  spare = spare_slots;
  std::vector<std::array<size_t, 3>> sz;
  std::vector<size_t> caps;
  for (const Ent& e : ents) sz.push_back({e.b[0], e.b[1], e.b[2]}), caps.push_back(e.home.cap);
  const Classes k = classify(sz, caps, spare_slots);
  exact = k.exact;
  cls.assign(k.b.size(), {});
  for (size_t c = 0; c < cls.size(); ++c)
    for (int i = 0; i < 3; ++i) cls[c].b[i] = k.b[c][i];
  for (size_t id = 0; id < ents.size(); ++id) {
    Ent& e = ents[id];
    Class& C = cls[k.of[id]];
    if (!exact)  // a slot's records lie back to back (fit)
      XENO_CHECK(e.home.rec[1] == e.home.rec[0] + ((e.b[0] + 63) & ~size_t(63)) &&
                 e.home.rec[2] == e.home.rec[1] + ((e.b[1] + 63) & ~size_t(63)),
                 "MoeTier: layer {} expert {}'s records on node {} are not back to back (variable size classes)", e.layer,
                 e.expert, node);
    e.cls = (uint8_t)k.of[id];
    e.mi = (int)C.ent.size();
    C.ent.push_back((int)id);
    C.hkey.push_back(e.ddr ? kInf : e.key);
  }
  size_t total = 0;
  for (size_t c = 0; c < cls.size(); ++c) total += (size_t)k.spare[c] * k.cap[c];
  if (!total) return true;
  spare_mem = ddr_alloc(node, total);
  if (!spare_mem.ptr) return false;
  memset(spare_mem.ptr, 0, total);  // resident now, not by the first demotions of a step
  uint8_t* p = (uint8_t*)spare_mem.ptr;
  for (size_t c = 0; c < cls.size(); ++c)
    for (int j = 0; j < k.spare[c]; ++j) {
      Slot s;
      s.cap = k.cap[c];
      s.rec[0] = p;
      for (int i = 1; i < 3; ++i) s.rec[i] = s.rec[i - 1] + ((cls[c].b[i - 1] + 63) & ~size_t(63));
      p += s.cap;
      cls[c].free_ddr.push_back(s);
    }
  return true;
}
MoeTier::Slot MoeTier::fit(const Slot& s, const Ent& e) const {
  if (exact) return s;
  Slot t = s;
  for (int i = 1; i < 3; ++i) t.rec[i] = t.rec[i - 1] + ((e.b[i - 1] + 63) & ~size_t(63));
  return t;
}
void MoeTier::use(Ent& e, double count, uint64_t epoch) {
  // score' = score · 2^(-(t - t_last) / half) + count, kept as key = ln(score) + lambda · t
  const double lt = lambda * clock, s = e.key > kNever / 2 ? std::exp(e.key - lt) : 0.0;
  e.key = std::log(s + count) + lt;
  e.pin = epoch;
  if (!e.ddr && !e.busy) cls[e.cls].hkey[e.mi] = e.key;
}
bool MoeTier::promote(Ent& e, Slot& to) {
  Class& C = cls[e.cls];
  if (e.busy || C.free_hbm.empty() || !(e.key > C.minkey)) return false;
  if (step_dsa) {  // within the step's DSA budget (the first move always)
    const size_t sz = e.b[0] + e.b[1] + e.b[2];
    if ((int)moves.size() >= max_jobs || (step_bytes && step_bytes + sz > step_budget)) return false;
    step_bytes += sz;
  }
  ZoneScopedN("moe tier promote");
  ZoneValue(e.b[0] + e.b[1] + e.b[2]);
  to = fit(C.free_hbm.back(), e);
  C.free_hbm.pop_back();
  Move m;
  m.ent = (int)(&e - ents.data());
  for (int i = 0; i < 3; ++i) m.from.rec[i] = const_cast<uint8_t*>(e.pm[i]->data);
  m.from.cap = e.cap;
  m.to = to;
  moves.push_back(m);
  e.busy = 1;
  hash = hash * 0x9E3779B97F4A7C15ull + (uint64_t)m.ent * 2 + 1;
  ++n_promo;
  return true;
}
int MoeTier::coldest(int c, uint64_t epoch) {
  Class& C = cls[c];
  for (int pass = 0; pass < 2; ++pass) {
    while (!C.cold.empty()) {
      const auto [k, id] = C.cold.back();
      const Ent& e = ents[id];
      if (e.ddr || e.busy || e.key != k) {  // moved, or used since the scan
        C.cold.pop_back();
        continue;
      }
      if (e.pin == epoch) break;  // cannot happen (a use changes the key); a new scan skips the step's experts
      C.cold.pop_back();
      C.minkey = k;
      return id;
    }
    if (pass) break;
    // the kCold coldest of the class that the running step does not use, in descending key order
    C.cold.clear();
    const double* k = C.hkey.data();
    const size_t n = C.hkey.size();
    double lim = kInf;  // the largest key in a full list
    for (size_t i = 0; i < n; ++i) {
      if (!(k[i] < lim) || ents[C.ent[i]].pin == epoch) continue;
      auto it = C.cold.begin();
      while (it != C.cold.end() && it->first > k[i]) ++it;  // before its equals: the first found of a tie is taken first
      C.cold.insert(it, {k[i], C.ent[i]});
      if ((int)C.cold.size() > kCold) C.cold.erase(C.cold.begin());
      if ((int)C.cold.size() == kCold) lim = C.cold.front().first;
    }
  }
  return -1;
}
int MoeTier::demote(int nd, uint64_t epoch, Move* out, int room) {
  int n = 0;
  for (size_t c = 0; c < cls.size(); ++c) {
    Class& C = cls[c];
    // worker copies: a quiet step refills the free node-memory slots, a step that reads the DDR tier only when none
    // is left. DSA: every step, within its budget (the copies run after the step's DDR reads).
    const size_t sz = C.b[0] + C.b[1] + C.b[2];
    for (int k = 0; n < room && !C.free_ddr.empty(); ++k) {
      if (step_dsa) {
        if (k >= 2 || (int)moves.size() >= max_jobs || (step_bytes && step_bytes + sz > step_budget)) break;
      } else if (k >= (nd == 0 ? dmax : 1) || !(nd == 0 || C.free_hbm.empty())) {
        break;
      }
      ZoneScopedN("moe tier demote");
      const int v = coldest((int)c, epoch);
      if (v < 0) break;
      Ent& e = ents[v];
      ZoneValue(e.b[0] + e.b[1] + e.b[2]);
      Move m;
      m.ent = v;
      m.demote = true;
      for (int i = 0; i < 3; ++i) m.from.rec[i] = const_cast<uint8_t*>(e.pm[i]->data);
      m.from.cap = e.cap;
      m.to = fit(C.free_ddr.back(), e);
      C.free_ddr.pop_back();
      e.busy = 1;
      C.hkey[e.mi] = kInf;
      moves.push_back(m);
      step_bytes += e.b[0] + e.b[1] + e.b[2];
      if (out) out[n] = m;
      ++n;
      hash = hash * 0x9E3779B97F4A7C15ull + (uint64_t)v * 2;
      ++n_demo;
    }
  }
  return n;
}
void MoeTier::book(const Move& m) {
  Ent& e = ents[m.ent];
  Class& C = cls[e.cls];
  displaced += (m.from.rec[0] == e.home.rec[0] ? 1 : 0) - (m.to.rec[0] == e.home.rec[0] ? 1 : 0);
  e.busy = 0;
  e.ddr = m.demote ? 1 : 0;
  e.cap = m.to.cap;
  C.hkey[e.mi] = e.ddr ? kInf : e.key;
  (m.demote ? C.free_hbm : C.free_ddr).push_back(m.from);
  if (!e.ddr && !C.cold.empty() && e.key < C.cold.front().first) {  // a promoted expert among the coldest
    auto it = C.cold.begin();
    while (it != C.cold.end() && it->first >= e.key) ++it;
    C.cold.insert(it, {e.key, m.ent});
    if ((int)C.cold.size() > kCold) C.cold.erase(C.cold.begin());
  }
  if (node == 0) flag_pending.push_back(m.ent);
}
void MoeTier::reap() {
  for (const Move& m : moves) book(m);
  moves.clear();
}
bool MoeTier::open_dsa() {
  dsa = std::make_unique<DsaQueue>();
  if (!dsa->open_for_node(node)) {
    dsa.reset();
    return false;
  }
  jobs.reset(new Job[kJobs]);
  max_jobs = std::min(kJobs, dsa->credit_cap() / 3);
  size_t rec_max = 0;  // a record is one descriptor
  for (const Ent& e : ents) rec_max = std::max({rec_max, e.b[0], e.b[1], e.b[2]});
  if (max_jobs < 1 || (dsa->info() && dsa->info()->max_transfer < rec_max)) {
    dsa.reset();
    return false;
  }
  return true;
}
void MoeTier::begin_step() {
  XENO_CHECK(moves.empty(), "MoeTier: node {} starts a step with {} moves of the last one neither booked nor submitted", node, moves.size());
  settle();
  step_dsa = dsa != nullptr;
  step_bytes = 0;
}
void MoeTier::end_step(uint64_t epoch) {
  if (!step_dsa) return reap();
  // the demotions, planned here: this thread's part of the sub-layer is done and the others' is not
  demote(0, epoch, nullptr, kMoeTierMoves);
}
void MoeTier::submit() {
  if (!step_dsa) return;
  ZoneScopedN("moe tier dsa submit");
  ZoneValue(step_bytes);
  for (const Move& m : moves) {
    XENO_CHECK(njobs < kJobs, "MoeTier: {} moves in flight on node {}", njobs, node);
    Job& j = jobs[njobs++];
    j.m = m;
    const Ent& e = ents[m.ent];
    for (int i = 0; i < 3; ++i) j.sub[i] = dsa->memmove(m.from.rec[i], m.to.rec[i], (uint32_t)e.b[i], &j.rec[i], false);
  }
  moves.clear();
  step_dsa = false;
}
void MoeTier::settle() {
  if (njobs == 0) return;
  ZoneScopedN("wait: moe tier dsa");
  for (int k = 0; k < njobs; ++k) {
    Job& j = jobs[k];
    Ent& e = ents[j.m.ent];
    bool waited = false;
    for (int i = 0; i < 3; ++i) {
      if (!j.sub[i]) {  // the queue was full: this thread copies
        if (j.m.demote) copy_stream(j.m.to.rec[i], j.m.from.rec[i], e.b[i]);
        else memcpy(j.m.to.rec[i], j.m.from.rec[i], e.b[i]);
        ++n_soft;
      } else {
        const bool pending = !j.rec[i].done();
        const uint64_t t0 = pending ? __rdtsc() : 0;
        if (!dsa->wait(&j.rec[i], j.m.from.rec[i], j.m.to.rec[i], (uint32_t)e.b[i])) ++n_soft;
        if (pending) wait_tsc += __rdtsc() - t0, waited = true;
      }
      e.pm[i]->data = j.m.to.rec[i];
    }
    n_wait += waited;
    book(j.m);
  }
  njobs = 0;
}
void MoeTier::sync_flags() {
  for (int i : flag_pending)
    for (ColLinear* c : ents[i].cl) c->ddr = ents[i].ddr != 0;
  flag_pending.clear();
}
void MoeTier::restore() {
  XENO_CHECK(moves.empty(), "MoeTier::restore inside a step");
  ZoneScopedN("moe tier restore");
  ZoneValue(displaced);
  settle();
  if (displaced) {
    std::unordered_map<const uint8_t*, int> owner;  // plan slot -> its expert
    for (size_t i = 0; i < ents.size(); ++i) owner[ents[i].home.rec[0]] = (int)i;
    struct Free {
      Slot s;
      bool ddr;
    };
    for (int c0 = 0; c0 < (int)cls.size(); ++c0) {  // a class at a time: its slots never leave it
      const int sc[1] = {c0};
      std::vector<Free> fr;
      std::vector<int> away;
      for (int c : sc) {
        for (const Slot& s : cls[c].free_hbm) fr.push_back({s, false});
        for (const Slot& s : cls[c].free_ddr) fr.push_back({s, true});
        for (int id : cls[c].ent)
          if (ents[id].pm[0]->data != ents[id].home.rec[0]) away.push_back(id);
      }
      XENO_CHECK(away.empty() || !fr.empty(), "MoeTier::restore: no free slot on node {}", node);
      // the expert into free slot f; f becomes the slot it left
      auto put = [&](Ent& e, Free& f) {
        Free from;
        from.ddr = e.ddr != 0;
        from.s.cap = e.cap;
        const Slot to = fit(f.s, e);
        for (int i = 0; i < 3; ++i) {
          from.s.rec[i] = const_cast<uint8_t*>(e.pm[i]->data);
          if (f.ddr) copy_stream(to.rec[i], from.s.rec[i], e.b[i]);
          else memcpy(to.rec[i], from.s.rec[i], e.b[i]);
          e.pm[i]->data = to.rec[i];
        }
        e.ddr = f.ddr ? 1 : 0;
        e.cap = f.s.cap;
        f = from;
      };
      size_t left = away.size();
      while (left) {
        bool progress = false;
        for (Free& f : fr)
          for (;;) {  // a free plan slot: its expert goes home, the slot it leaves is examined next
            const auto it = owner.find(f.s.rec[0]);
            if (it == owner.end()) break;  // a spare slot
            put(ents[it->second], f);
            --left;
            progress = true;
          }
        if (!left) break;
        if (!progress) {  // every free slot is a spare: the experts not at home sit in each other's slots — one steps aside
          int id = -1;
          for (int a2 : away)
            if (ents[a2].pm[0]->data != ents[a2].home.rec[0] && owner.count(ents[a2].pm[0]->data)) {
              id = a2;
              break;
            }
          XENO_CHECK(id >= 0, "MoeTier::restore: {} experts away on node {} and no slot to free", left, node);
          put(ents[id], fr[0]);
        }
      }
      for (int c : sc) cls[c].free_hbm.clear(), cls[c].free_ddr.clear();
      for (const Free& f : fr) (f.ddr ? cls[c0].free_ddr : cls[c0].free_hbm).push_back(f.s);
      for (int c : sc) {
        Class& C = cls[c];
        for (int id : C.ent) {
          Ent& e = ents[id];
          XENO_CHECK(e.pm[0]->data == e.home.rec[0] && e.ddr == e.home_ddr, "MoeTier::restore: an expert is not home on node {}", node);
          C.hkey[e.mi] = e.ddr ? kInf : e.key;
        }
        C.minkey = kNever;
        C.cold.clear();
      }
    }
    displaced = 0;
  }
  if (node == 0) {
    flag_pending.clear();
    for (Ent& e : ents)
      for (ColLinear* c : e.cl) c->ddr = e.ddr != 0;
  }
}
void MoeTier::forget() {
  XENO_CHECK(moves.empty() && njobs == 0, "MoeTier::forget with moves in flight");
  clock = 0;
  hash = 0;
  for (Ent& e : ents) e.key = e.key0, e.pin = 0;
  for (Class& C : cls) {
    for (int id : C.ent) C.hkey[ents[id].mi] = ents[id].ddr ? kInf : ents[id].key;
    C.minkey = kNever;
    C.cold.clear();
  }
}
void MoeTier::set_key(int layer, int expert, double ln_score) {
  Ent* e = find(layer, expert);
  if (!e) return;
  e->key = e->key0 = ln_score;
  if (!e->ddr) cls[e->cls].hkey[e->mi] = e->key;
}
void moe_tier_observe(MoeTier& t, int layer, const std::vector<int>& used, const std::vector<std::vector<int>>& tokens, int ticks) {
  t.tick(ticks);
  for (int ex : used)
    if (MoeTier::Ent* e = t.find(layer, ex)) t.use(*e, (double)tokens[ex].size(), 0);
}

}  // namespace xeno
