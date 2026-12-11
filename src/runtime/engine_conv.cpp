// Engine: the model's conversations (which one a prompt runs in, snapshots, parking in the conversation store,
// context memory) and the chat prompts with their snapshot points.
#include <spdlog/spdlog.h>

#include <algorithm>

#include "core/check.h"
#include "core/trace.h"
#include "runtime/engine_impl.h"

namespace xeno {

// ---- conversations

void Engine::use_conv(int k) {
  XENO_CHECK(k >= 0 && k < (int)convs_.size(), "conversation {} of {}", k, convs_.size());
  if (k == cur_) return;
  cur_ = k;
  model_->set_conv(k);
}

void Engine::conv_save(int pos, bool history) {
  const int slots = model_->snapshot_slots();
  if (slots <= 0) return;
  Conv& c = cv();
  if (history) c.floor = pos;
  model_->snapshot_save(pos);
  while (!c.saves.empty() && c.saves.back() >= pos) c.saves.pop_back();
  if ((int)c.saves.size() == slots) c.saves.erase(c.saves.begin());
  c.saves.push_back(pos);
}

bool Engine::conv_restore(int pos) {
  Conv& c = cv();
  if (!model_->snapshot_restore(pos)) {
    c.saves.erase(std::remove(c.saves.begin(), c.saves.end(), pos), c.saves.end());
    return false;
  }
  c.tokens.resize((size_t)pos);
  while (!c.saves.empty() && c.saves.back() > pos) c.saves.pop_back();
  c.partial = false;
  c.floor = std::min(c.floor, pos);           // (back before it: the conversation goes on from here)
  if ((size_t)pos < c.base.len) c.base = {};  // (the rows after pos are made anew)
  return true;
}

void Engine::conv_reset() {
  Conv& c = cv();
  model_->reset();
  c.tokens.clear();
  c.saves.clear();
  c.partial = false;
  c.floor = -1;
  c.used = ++conv_clock_;
  c.base = {};
}

void Engine::reset_cache() { conv_reset(); }

void Engine::park_current() {
  ZoneScopedN("park conversation");
  Conv& c = cv();
  if (!store_.on() || c.tokens.empty()) return;
  if (!c.saves.empty() && c.saves.back() < (int)c.tokens.size()) {
    if (!conv_restore(c.saves.back())) return;
  } else if (c.partial) {
    return;
  }
  c.base = store_.put(*model_, c.tokens, false, c.base);
}

void Engine::park_flush() {
  ZoneScopedN("park all");
  const int was = cur_;
  for (int k = 0; k < (int)convs_.size(); ++k) {
    use_conv(k);
    park_current();
  }
  use_conv(was);
}

int Engine::pick_conv(const std::vector<int32_t>& prompt, bool free_only) {
  const int P = (int)prompt.size();
  if (P + 1 >= model_->max_seq()) return -1;
  // A prompt continues a conversation when it extends it, or goes back to a snapshot from the end of its last
  // turn's history on (Conv::floor: its next turn, a regenerated reply). Going back further is a new conversation
  // that starts like this one — a rephrased message, or another client with the same beginning: it takes this
  // one's place only when this one can go to the store first, and that saves a prefill worth a store entry over
  // what the store would give the prompt.
  const size_t worth = store_.on()
                           ? store_.longest(prompt) +
                                 (size_t)(tune.prefix_share_min > 0 ? tune.prefix_share_min : Tuning().prefix_share_min)
                           : SIZE_MAX;
  int cont = -1, fresh = -1;
  size_t cont_len = 0;
  for (int k = 0; k < (int)convs_.size(); ++k) {
    const Conv& c = convs_[k];
    if (free_only && c.busy) continue;
    size_t common = 0;
    while (common < c.tokens.size() && common < prompt.size() && c.tokens[common] == prompt[common]) ++common;
    size_t len = 0;
    if (common == c.tokens.size())
      len = common;
    else
      for (int s : c.saves)
        if ((size_t)s <= common && s < P && ((c.floor >= 0 && s >= c.floor) || (size_t)s >= worth)) len = (size_t)s;
    if (len > cont_len) cont = k, cont_len = len;
    // among the others: an empty one first, then the least recently used
    if (fresh < 0 ||
        (c.tokens.empty() != convs_[fresh].tokens.empty() ? c.tokens.empty() : c.used < convs_[fresh].used))
      fresh = k;
  }
  return cont >= 0 ? cont : fresh;
}

bool Engine::make_room(int positions) {
  if (model_->reserve(positions)) return true;
  ZoneScopedN("make room");
  if (positions > model_->max_seq()) return false;
  const int was = cur_;
  for (;;) {
    int lru = -1;
    for (int k = 0; k < (int)convs_.size(); ++k)
      if (k != was && !convs_[k].busy && !convs_[k].tokens.empty() && (lru < 0 || convs_[k].used < convs_[lru].used))
        lru = k;
    if (lru < 0) return false;
    if (bg_ && bg_->conv == lru) retire_background();
    use_conv(lru);
    const size_t held = cv().tokens.size();
    park_current();
    conv_reset();
    use_conv(was);
    size_t budget = 0, used = 0;
    model_->context_memory(&budget, &used);
    spdlog::info(
        "context memory: an idle conversation of {} tokens left the device for one that grows to {} ({} of {} in use)",
        held, positions, human_bytes((double)used), human_bytes((double)budget));
    if (model_->reserve(positions)) return true;
  }
}

// ---- chat prompts

namespace {
// The ids of a text that starts like an encoded prompt (BpeTokenizer::encode_tail): the prompt's [0, n), then rest
struct TailIds {
  const std::vector<int32_t>& base;
  size_t n = 0;
  std::vector<int32_t> rest;
  TailIds(const BpeTokenizer& tok, const EncodeCache::Entry& e, size_t cut, std::string_view tail)
      : base(e.ids), rest(tok.encode_tail(e.text, cut, tail, e.marks, &n)) {}
  size_t size() const { return n + rest.size(); }
  int32_t operator[](size_t j) const { return j < n ? base[j] : rest[j - n]; }
  // the common prefix with the prompt's ids, of the first `len` (whole: SIZE_MAX)
  size_t common(size_t len = SIZE_MAX) const {
    size_t k = std::min(n, len);
    while (k < len && k < size() && k < base.size() && (*this)[k] == base[k]) ++k;
    return k;
  }
};
}  // namespace

void Engine::chat_request(GenRequest& rq, const std::vector<ChatMessage>& msgs, const ChatOptions& co) const {
  ZoneScopedN("chat prompt");
  // One format of the conversation, encoded from where it leaves the prompts encoded before it (EncodeCache: the
  // turn before this one, as a rule). The history, the probes of the last message's start and the system part are
  // texts that start like it (byte offsets of it): their ids are the prompt's up to the last added token inside the
  // common start, then their own rest (TailIds)
  ChatText ct = format_chat_text(msgs, co);
  const std::shared_ptr<const EncodeCache::Entry> enc = enc_->encode(std::move(ct.text));
  const std::string& text = enc->text;
  // (room for the generated tokens: the prompt becomes the request's history, Engine::to_decode)
  rq.prompt.reserve(enc->ids.size() + 4096);
  rq.prompt.assign(enc->ids.begin(), enc->ids.end());
  const size_t P = rq.prompt.size();
  const size_t k = TailIds(*tok_, *enc, ct.history, {}).common();
  rq.snapshot_at = k > 0 && k < P ? (int)k : -1;
  // where the last message's text starts — what next_turn_prefix gave when the turn before ended: two prompts that
  // differ from that text's first character on (one token back: the last common one may merge with what follows)
  rq.turn_at = -1;
  if (!msgs.empty() && (msgs.back().role == "user" || msgs.back().role == "tool")) {
    XENO_CHECK(ct.last_begin <= ct.last_end && ct.last_end <= text.size(),
               "chat_request: the last message's text is not in the prompt");
    std::string tail = "A";
    tail.append(text, ct.last_end, std::string::npos);
    const TailIds a(*tok_, *enc, ct.last_begin, tail);
    tail[0] = '0';
    const TailIds b(*tok_, *enc, ct.last_begin, tail);
    size_t t = std::min(a.n, b.n);
    while (t < a.size() && t < b.size() && a[t] == b[t]) ++t;
    if (t > 0) --t;
    t = a.common(t);
    if (t > 0 && (rq.snapshot_at < 0 || (int)t < rq.snapshot_at) && t < P) rq.turn_at = (int)t;
  }
  // what other conversations share: the leading system messages (with the tool definitions the template puts there)
  size_t ns = 0;
  while (ns < msgs.size() && msgs[ns].role == "system") ++ns;
  rq.share_at = -1;
  if (ns > 0 && ns < msgs.size()) {
    const size_t s = TailIds(*tok_, *enc, ct.system, {}).common();
    // (a token before the divergence may still be a merge across the boundary: one back)
    if (s > 1 && s < P) rq.share_at = (int)s - 1;
  }
}

std::vector<int32_t> Engine::next_turn_prefix(const std::vector<ChatMessage>& msgs_with_reply, const ChatOptions& co,
                                              const std::string& next_role) const {
  ZoneScopedN("next turn prefix");
  // two prompts that differ from the next message's first character on: what they share is certain
  ChatMessage n;
  n.role = next_role;
  n.content = "A";
  const std::vector<ChatMessage>& m = msgs_with_reply;
  if (next_role == "tool" && !m.empty() && m.back().tool_calls.is_array() && !m.back().tool_calls.arr().empty())
    n.tool_call_id = m.back().tool_calls.arr()[0].get_str("id", "");
  ChatText ct = format_chat_text(m, co, &n);
  // (the first one stays in the cache: the turn that comes starts like it)
  const std::shared_ptr<const EncodeCache::Entry> enc = enc_->encode(std::move(ct.text));
  const std::string& text = enc->text;
  XENO_CHECK(ct.last_begin <= ct.last_end && ct.last_end <= text.size(),
             "next_turn_prefix: the next message's text is not in the prompt");
  std::string tail = "0";
  tail.append(text, ct.last_end, std::string::npos);
  size_t k = TailIds(*tok_, *enc, ct.last_begin, tail).common();
  if (k > 0) --k;  // (the last common token may merge differently with a longer message)
  return std::vector<int32_t>(enc->ids.begin(), enc->ids.begin() + (std::ptrdiff_t)k);
}

}  // namespace xeno
