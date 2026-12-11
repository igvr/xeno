// Conversation store: model states (LanguageModel::state_export) keyed by the tokens they cover, in DDR (LRU within
// a byte cap) and written through to a disk tier (runtime/park_disk.h, LRU within its own cap). An entry is a parked
// conversation, or a prefix several conversations start with (shared: a longer state does not supersede it). A
// prompt resumes from the longest entry it extends, from whichever tier holds it (DDR first; a disk read is promoted
// into DDR when it fits).
// Deltas: a conversation resumed from a whole entry (or stored as one) holds that entry's cache rows; parked again it
// stores what changed since — the rolling state and the rows past the entry's counts (LanguageModel::state_export_
// delta) — as an entry on that base, while the delta is at most half of the whole state and each tier that takes it
// holds the base. A base stays while a delta is on it; dropping it drops its deltas.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "runtime/park_disk.h"

namespace xeno {

class LanguageModel;

class ConvStore {
 public:
  // A whole entry whose cache rows a conversation holds exactly (id 0: none): it was resumed from it or stored as it
  // and has only grown since (Engine::Conv::base). len: the entry's tokens.
  struct Base {
    uint64_t id = 0;
    size_t len = 0;
  };
  ConvStore() = default;
  ~ConvStore();
  ConvStore(const ConvStore&) = delete;
  ConvStore& operator=(const ConvStore&) = delete;
  // DDR tier of ddr_gb (0 = none), disk tier in `dir` ("" = none) of disk_gb (< 0 = auto); `fingerprint` identifies
  // what decides the state's bits (ParkDisk)
  void configure(double ddr_gb, const std::string& dir, double disk_gb, uint64_t fingerprint);
  bool on() const { return cap_ || disk_; }
  // The model's state after `key` (its current conversation holds exactly these tokens, whole) into the store, as a
  // delta on `base` when it can be one. Not shared: the entries that are prefixes of key are superseded. Shared: kept
  // beside them; no-op when stored. Returns the conversation's base from here on.
  Base put(LanguageModel& m, const std::vector<int32_t>& key, bool shared, Base base);
  // The longest entry `prompt` extends (a proper prefix of it) imported into the model's current conversation: its
  // tokens in *tokens, the conversation's base in *base, true. false: none (the model was reset if an import failed on
  // the way).
  bool resume(LanguageModel& m, const std::vector<int32_t>& prompt, std::vector<int32_t>* tokens, Base* base = nullptr);
  // that entry's length without touching the model (0: none)
  size_t longest(const std::vector<int32_t>& prompt) const;
  // the longest common prefix of `prompt` with an entry that goes on differently (0: none): where the prompt forks
  // off a stored conversation
  size_t fork_point(const std::vector<int32_t>& prompt) const;
  size_t count() const { return parked_.size(); }
  size_t bytes() const { return used_; }
  size_t disk_count() const { return disk_ ? disk_->count() : 0; }
  size_t disk_bytes() const { return disk_ ? disk_->used_bytes() : 0; }

 private:
  struct Parked {
    std::vector<int32_t> tokens;
    uint8_t* blob = nullptr;
    size_t bytes = 0;
    uint64_t used = 0;
    bool shared = false;
    uint64_t id = 0, base = 0;  // base != 0: a delta on the whole entry of that id (ParkDisk::Entry)
  };
  int find_id(uint64_t id) const;
  bool resume_disk(LanguageModel& m, const std::vector<int32_t>& prompt, size_t min_len, std::vector<int32_t>* tokens,
                   Base* base);
  void drop(size_t i);                          // (a whole entry: and the deltas on it)
  bool make_room(size_t bytes, uint64_t keep);  // LRU out until bytes fit, never `keep`; false: they do not
  void keep(const std::vector<int32_t>& tokens, uint8_t* blob, size_t bytes, bool shared, uint64_t id, uint64_t base);
  uint64_t new_id();
  std::unique_ptr<ParkDisk> disk_;
  std::vector<Parked> parked_;
  size_t cap_ = 0, used_ = 0;
  uint64_t clock_ = 0, ids_ = 0;
};

}  // namespace xeno
