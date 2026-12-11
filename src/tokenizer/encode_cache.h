// The prompts a server tokenized last, so that a chat's next turn tokenizes only its new part.
#pragma once
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "core/trace.h"
#include "tokenizer/bpe.h"

namespace xeno {

// The prompts encoded last, by their text. A text that starts like one of them takes that one's ids up to the last
// added token inside the common start and encodes only the rest (BpeTokenizer::encode_after): a chat's next turn
// starts with the turn before it. Any thread may call it.
class EncodeCache {
 public:
  struct Entry {
    std::string text;
    std::vector<int32_t> ids;
    std::vector<BpeTokenizer::AddedMark> marks;
    size_t bytes() const {
      return text.size() + ids.size() * sizeof(int32_t) + marks.size() * sizeof(BpeTokenizer::AddedMark);
    }
  };
  EncodeCache(const BpeTokenizer& tok, size_t max_bytes) : tok_(tok), max_bytes_(max_bytes) {}
  // tok.encode(text) with its marks; the entry stays for the texts that come later
  std::shared_ptr<const Entry> encode(std::string text);
  size_t entries() const;

 private:
  static constexpr size_t kMaxEntries = 32;
  static constexpr size_t kTurnTail = 256;  // bytes of a prompt after its history: the generation header
  const BpeTokenizer& tok_;
  const size_t max_bytes_;
  mutable TracyLockable(std::mutex, mu_);
  struct Slot {
    std::shared_ptr<const Entry> e;
    uint64_t used;
  };
  std::vector<Slot> slots_;
  uint64_t clock_ = 0;
};

}  // namespace xeno
