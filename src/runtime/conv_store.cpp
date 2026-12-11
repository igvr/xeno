#include "runtime/conv_store.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <random>

#include "core/common.h"
#include "core/trace.h"
#include "platform/numa.h"
#include "runtime/language_model.h"

namespace xeno {

namespace {
std::string delta_note(bool delta, size_t base_len) {
  return delta ? fmt::format(", a delta on {}", base_len) : std::string();
}
}  // namespace

ConvStore::~ConvStore() {
  for (auto& p : parked_) ddr_interleaved_free(p.blob, p.bytes);
}

void ConvStore::configure(double ddr_gb, const std::string& dir, double disk_gb, uint64_t fingerprint) {
  cap_ = (size_t)(std::max(0.0, ddr_gb) * 1e9);
  if (cap_)
    spdlog::info("conversation store: up to {} of parked conversations ({})", human_bytes((double)cap_),
                 topology().ddr_nodes.empty() ? "no DDR: in node memory" : "DDR");
  disk_.reset();
  if (!dir.empty()) {
    disk_ = std::make_unique<ParkDisk>(dir, disk_gb, fingerprint);
    if (!disk_->cap_bytes()) disk_.reset();
  }
}

// ids name a state across both tiers and across restarts (the disk tier keeps them)
uint64_t ConvStore::new_id() {
  if (!ids_) {
    std::random_device rd;
    ids_ = ((uint64_t)rd() << 32 | rd()) ^ (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count();
  }
  uint64_t x = ids_ += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  x ^= x >> 31;
  return x ? x : 1;
}

int ConvStore::find_id(uint64_t id) const {
  for (size_t i = 0; i < parked_.size(); ++i)
    if (parked_[i].id == id) return (int)i;
  return -1;
}

void ConvStore::drop(size_t i) {
  const uint64_t id = parked_[i].id;
  const bool whole = !parked_[i].base;
  used_ -= parked_[i].bytes;
  ddr_interleaved_free(parked_[i].blob, parked_[i].bytes);
  parked_.erase(parked_.begin() + (std::ptrdiff_t)i);
  if (whole)
    for (size_t k = parked_.size(); k-- > 0;)
      if (parked_[k].base == id) drop(k);
}

bool ConvStore::make_room(size_t bytes, uint64_t keep) {
  while (used_ + bytes > cap_) {  // least recently used out (the disk tier has it)
    int lru = -1;
    for (size_t i = 0; i < parked_.size(); ++i)
      if ((!keep || parked_[i].id != keep) && (lru < 0 || parked_[i].used < parked_[(size_t)lru].used)) lru = (int)i;
    if (lru < 0) return false;
    drop((size_t)lru);
  }
  return true;
}

void ConvStore::keep(const std::vector<int32_t>& tokens, uint8_t* blob, size_t bytes, bool shared, uint64_t id,
                     uint64_t base) {
  Parked p;
  p.tokens = tokens;
  p.bytes = bytes;
  p.blob = blob;
  p.used = ++clock_;
  p.shared = shared;
  p.id = id;
  p.base = base;
  used_ += bytes;
  parked_.push_back(std::move(p));
}

ConvStore::Base ConvStore::put(LanguageModel& m, const std::vector<int32_t>& key, bool shared, Base base) {
  if (!on() || key.empty()) return base;
  ZoneScopedN("store put");
  const int pos = (int)key.size();
  if (shared) {
    for (const Parked& p : parked_)
      if (p.tokens == key) return base;
    if (disk_ && disk_->contains(key)) return base;
  }
  const size_t whole = m.state_size(pos);
  if (!whole) return base;
  // a delta on the conversation's base: each tier that takes this state holds the base (DDR: unless it would not
  // take the whole state either), and the delta is at most half of the whole
  size_t dbytes = 0;
  std::vector<uint8_t> head;
  if (!shared && base.id && base.len < key.size()) {
    const int bi = find_id(base.id);
    const int bk = disk_ ? disk_->find_id(base.id) : -1;
    if (bi >= 0 && !parked_[(size_t)bi].base)
      head.assign(parked_[(size_t)bi].blob,
                  parked_[(size_t)bi].blob + std::min(parked_[(size_t)bi].bytes, ParkDisk::kHeadBytes));
    else if (bk >= 0)
      head = disk_->entry(bk).head;
    const bool ddr_ok = bi >= 0 || whole > cap_, disk_ok = !disk_ || bk >= 0;
    if (!head.empty() && ddr_ok && disk_ok) {
      dbytes = m.state_delta_size(pos, head.data(), head.size());
      if (dbytes * 2 > whole) dbytes = 0;
    }
  }
  const bool delta = dbytes > 0;
  const uint64_t keep_id = delta ? base.id : 0;
  const size_t bytes = delta ? dbytes : whole;
  bool on_disk = false;
  if (!shared) {
    // superseded entries: prefixes of this conversation's state (on disk the equal one stays: it is this state); the
    // deltas first, then the whole ones no delta is on
    for (size_t i = parked_.size(); i-- > 0;)
      if (i < parked_.size() && parked_[i].base && !parked_[i].shared && parked_[i].tokens.size() <= key.size() &&
          std::equal(parked_[i].tokens.begin(), parked_[i].tokens.end(), key.begin()))
        drop(i);
    for (size_t i = parked_.size(); i-- > 0;) {
      const Parked& p = parked_[i];
      if (p.base || p.shared || p.id == keep_id || p.tokens.size() > key.size() ||
          !std::equal(p.tokens.begin(), p.tokens.end(), key.begin()))
        continue;
      bool held = false;
      for (const Parked& d : parked_) held |= d.base == p.id;
      if (!held) drop(i);
    }
    on_disk = disk_ && disk_->contains(key);  // e.g. resumed from disk and left without a new token
    if (disk_) disk_->drop_prefixes(key, true, keep_id);
  }
  bool to_ddr = bytes <= cap_ && (!delta || find_id(base.id) >= 0);
  const bool to_disk = disk_ && !on_disk;
  if (to_ddr) to_ddr = make_room(bytes, keep_id);
  if (!to_ddr && !to_disk) return base;
  const uint64_t id = new_id();
  const double t0 = now_sec();
  uint8_t* blob = (uint8_t*)ddr_interleaved_alloc(bytes);  // without a DDR tier: the disk write's staging buffer
  if (delta)
    m.state_export_delta(pos, head.data(), head.size(), blob);
  else
    m.state_export(pos, blob);
  const double t1 = now_sec();
  if (to_disk && !disk_->put(key, blob, bytes, shared, id, keep_id) && delta) {
    // (the disk could not take it beside its base: whole, as the base it then is)
    ddr_interleaved_free(blob, bytes);
    return put(m, key, shared, Base{});
  }
  if (to_ddr)
    keep(key, blob, bytes, shared, id, keep_id);
  else
    ddr_interleaved_free(blob, bytes);
  if (delta) {  // the base is as recently used as its delta
    if (const int bi = find_id(base.id); bi >= 0) parked_[(size_t)bi].used = ++clock_;
  }
  if (shared)
    spdlog::info("conversation store: shared prefix of {} tokens ({}) stored in {:.0f} ms", pos,
                 human_bytes((double)bytes), (now_sec() - t0) * 1e3);
  else if (to_ddr)
    spdlog::info("conversation store: parked {} tokens ({}{}) in {:.0f} ms; {} parked, {}", pos,
                 human_bytes((double)bytes), delta_note(delta, base.len), (t1 - t0) * 1e3, parked_.size(),
                 human_bytes((double)used_));
  TracyPlot("store bytes", (int64_t)used_);
  return delta ? base : Base{id, key.size()};
}

size_t ConvStore::longest(const std::vector<int32_t>& prompt) const {
  size_t best = 0;
  for (const Parked& p : parked_)
    if (p.tokens.size() < prompt.size() && p.tokens.size() > best &&
        std::equal(p.tokens.begin(), p.tokens.end(), prompt.begin()))
      best = p.tokens.size();
  if (disk_)
    if (const int di = disk_->find(prompt, best); di >= 0) best = disk_->entry(di).tokens.size();
  return best;
}

size_t ConvStore::fork_point(const std::vector<int32_t>& prompt) const {
  size_t best = 0;
  for (const Parked& p : parked_) {
    const size_t n = std::min(p.tokens.size(), prompt.size());
    size_t k = 0;
    while (k < n && p.tokens[k] == prompt[k]) ++k;
    if (k < p.tokens.size() && k < prompt.size()) best = std::max(best, k);
  }
  if (disk_) best = std::max(best, disk_->fork_point(prompt));
  return best;
}

namespace {
// No reset before an import: it overwrites every piece of state the model reads (caches only up to their counts).
// A refused state leaves the model reset.
bool import_state(LanguageModel& m, const std::vector<int32_t>& t, const uint8_t* blob, size_t bytes,
                  const uint8_t* bblob, size_t bbytes) {
  if (bblob ? m.state_import_delta((int)t.size(), bblob, bbytes, blob, bytes)
            : m.state_import((int)t.size(), blob, bytes))
    return true;
  m.reset();
  return false;
}
}  // namespace

// The longest entry of the disk tier longer than min_len that the prompt extends, imported (and promoted to DDR
// with its base when they fit); entries that cannot be read or imported are deleted on the way
bool ConvStore::resume_disk(LanguageModel& m, const std::vector<int32_t>& prompt, size_t min_len,
                            std::vector<int32_t>* tokens, Base* base) {
  for (int di; (di = disk_->find(prompt, min_len)) >= 0;) {
    const ParkDisk::Entry& de = disk_->entry(di);
    const std::vector<int32_t> t = de.tokens;
    const size_t bytes = de.bytes;
    const bool shared = de.shared;
    const uint64_t id = de.id, bid = de.base;
    const double t0 = now_sec();
    // a delta's base: from DDR, else read from disk (and promoted when it fits)
    const uint8_t* bblob = nullptr;
    uint8_t* bown = nullptr;
    size_t bbytes = 0, blen = 0;
    if (bid) {
      const int bk = disk_->find_id(bid);
      if (bk < 0) {  // (not left behind by the rules; a deleted file)
        disk_->drop(di);
        continue;
      }
      blen = disk_->entry(bk).tokens.size();
      if (const int bi = find_id(bid); bi >= 0) {
        bblob = parked_[(size_t)bi].blob, bbytes = parked_[(size_t)bi].bytes;
        parked_[(size_t)bi].used = ++clock_;
      } else {
        bbytes = disk_->entry(bk).bytes;
        bown = (uint8_t*)ddr_interleaved_alloc(bbytes);
        if (!disk_->get(bk, bown)) {  // deleted, and its deltas with it: try the next best
          ddr_interleaved_free(bown, bbytes);
          continue;
        }
        bblob = bown;
        di = disk_->find_id(id);
      }
    }
    uint8_t* blob = (uint8_t*)ddr_interleaved_alloc(bytes);
    if (!disk_->get(di, blob)) {  // deleted: try the next best
      ddr_interleaved_free(blob, bytes);
      if (bown) ddr_interleaved_free(bown, bbytes);
      continue;
    }
    if (!import_state(m, t, blob, bytes, bblob, bbytes)) {
      spdlog::warn(
          "conversation store: the model refused the parked state of {} tokens (another KV capacity?): deleted",
          t.size());
      if (const int k = disk_->find_id(id); k >= 0) disk_->drop(k);
      ddr_interleaved_free(blob, bytes);
      if (bown) ddr_interleaved_free(bown, bbytes);
      continue;
    }
    // promoted: the next switch back to it is a DDR resume (a delta when its base is in DDR)
    if (bown) {
      if (bbytes <= cap_ && make_room(bbytes, 0)) {
        const ParkDisk::Entry& be = disk_->entry(disk_->find_id(bid));
        keep(be.tokens, bown, bbytes, be.shared, bid, 0);
      } else {
        ddr_interleaved_free(bown, bbytes);
      }
    }
    if (bytes <= cap_ && (!bid || find_id(bid) >= 0) && make_room(bytes, bid)) {
      keep(t, blob, bytes, shared, id, bid);
    } else {
      ddr_interleaved_free(blob, bytes);
    }
    spdlog::info("conversation store: resumed {} tokens ({}{}) from disk in {:.0f} ms", t.size(),
                 human_bytes((double)bytes), delta_note(bid != 0, blen), (now_sec() - t0) * 1e3);
    *tokens = t;
    if (base) *base = bid ? Base{bid, blen} : Base{id, t.size()};
    return true;
  }
  return false;
}

bool ConvStore::resume(LanguageModel& m, const std::vector<int32_t>& prompt, std::vector<int32_t>* tokens, Base* base) {
  ZoneScopedN("store resume");
  size_t best = parked_.size();
  for (size_t i = 0; i < parked_.size(); ++i) {
    const auto& t = parked_[i].tokens;
    if (t.size() < prompt.size() && !t.empty() && std::equal(t.begin(), t.end(), prompt.begin()) &&
        (best == parked_.size() || t.size() > parked_[best].tokens.size()))
      best = i;
  }
  const size_t ddr_len = best < parked_.size() ? parked_[best].tokens.size() : 0;
  // the disk tier when it holds a longer prefix than DDR (a DDR entry is on disk as well, unless its write failed)
  if (disk_ && resume_disk(m, prompt, ddr_len, tokens, base)) return true;
  if (best == parked_.size()) return false;
  const double t0 = now_sec();
  const Parked& p = parked_[best];
  const std::vector<int32_t> t = p.tokens;
  const uint64_t id = p.id, bid = p.base;
  const int bi = bid ? find_id(bid) : -1;
  if (bid && bi < 0) {
    drop(best);
    return false;
  }
  const Parked* bp = bid ? &parked_[(size_t)bi] : nullptr;
  if (!import_state(m, t, p.blob, p.bytes, bp ? bp->blob : nullptr, bp ? bp->bytes : 0)) {
    drop(best);
    return false;
  }
  parked_[best].used = ++clock_;
  if (bp) parked_[(size_t)bi].used = clock_;
  spdlog::info("conversation store: resumed {} tokens ({}{}) in {:.0f} ms", t.size(),
               human_bytes((double)parked_[best].bytes), delta_note(bp != nullptr, bp ? bp->tokens.size() : 0),
               (now_sec() - t0) * 1e3);
  if (base) *base = bp ? Base{bid, bp->tokens.size()} : Base{id, t.size()};
  *tokens = t;
  return true;
}

}  // namespace xeno
