#include "tokenizer/encode_cache.h"

#include <algorithm>

#include "core/trace.h"

namespace xeno {

std::shared_ptr<const EncodeCache::Entry> EncodeCache::encode(std::string text) {
  ZoneScopedN("tokenize (cached)");
  // the entry that shares the longest start with the text
  std::shared_ptr<const Entry> base;
  size_t same = 0;
  {
    std::lock_guard<LockableBase(std::mutex)> lk(mu_);
    for (Slot& sl : slots_) {
      const std::string& t = sl.e->text;
      const size_t n = std::min(t.size(), text.size());
      const size_t k =
          (size_t)(std::mismatch(t.begin(), t.begin() + (std::ptrdiff_t)n, text.begin()).first - t.begin());
      if (k == t.size() && k == text.size()) {
        sl.used = ++clock_;
        return sl.e;
      }
      if (k > same) same = k, base = sl.e;
    }
  }
  auto e = std::make_shared<Entry>();
  if (base)
    e->ids = tok_.encode_after(text, base->text, base->ids, base->marks, &e->marks);
  else
    e->ids = tok_.encode(text, true, &e->marks);
  e->text = std::move(text);
  if (e->bytes() > max_bytes_) return e;
  std::lock_guard<LockableBase(std::mutex)> lk(mu_);
  // a text that goes on where an entry ends (but for the turn's last header) is that conversation's next prompt
  for (size_t i = slots_.size(); i-- > 0;)
    if (slots_[i].e == base && same + kTurnTail >= base->text.size()) slots_.erase(slots_.begin() + (std::ptrdiff_t)i);
  slots_.push_back({e, ++clock_});
  size_t total = 0;
  for (const Slot& sl : slots_) total += sl.e->bytes();
  while (total > max_bytes_ || slots_.size() > kMaxEntries) {  // least recently used out
    size_t lru = 0;
    for (size_t i = 1; i < slots_.size(); ++i)
      if (slots_[i].used < slots_[lru].used) lru = i;
    total -= slots_[lru].e->bytes();
    slots_.erase(slots_.begin() + (std::ptrdiff_t)lru);
  }
  return e;
}

size_t EncodeCache::entries() const {
  std::lock_guard<LockableBase(std::mutex)> lk(mu_);
  return slots_.size();
}

}  // namespace xeno
