// The SSE frames of a streaming chat completion, one piece of generated text at a time: reasoning
// (before </think>) as reasoning_content deltas, then content deltas. With tools in the request the content deltas
// stop where the tool-call block opens (a tail that could be the start of its marker is held back); the block is kept
// and parsed when the completion ends. A delta frame is the request's fixed JSON around the escaped text, built
// without a DOM.
#pragma once
#include <algorithm>
#include <optional>
#include <string>
#include <string_view>

#include "core/json.h"
#include "runtime/chat.h"

namespace xeno {

class ChatStream {
 public:
  ChatStream(const std::string& id, int64_t created, const std::string& model, bool thinking, bool has_tools)
      : in_reasoning_(thinking), thinking_(thinking), has_tools_(has_tools), tc_mark_(tool_calls_marker()) {
    head_ = "data: {\"id\":";
    Json::append_quoted(head_, id);
    head_ += ",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) + ",\"model\":";
    Json::append_quoted(head_, model);
    head_ += ",\"choices\":[{\"index\":0,\"delta\":";
  }
  // the frame of a delta object (its JSON text)
  std::string frame(std::string_view delta_json) const {
    std::string f;
    f.reserve(head_.size() + delta_json.size() + sizeof kTail);
    f += head_;
    f += delta_json;
    f += kTail;
    return f;
  }
  std::string role_frame() const { return frame("{\"role\":\"assistant\",\"content\":\"\"}"); }
  // The frames of one piece, each through write (false: the client is gone; the piece's other frames are not made)
  template <class W>
  bool piece(std::string_view p, W&& write) {
    all_ += p;
    if (!in_reasoning_) return content(p, write);
    pending_ += p;
    const size_t k = pending_.find(kThinkEnd);
    if (k == std::string::npos) {  // keep only a tail that could be the start of the tag: the cut then sits on a
      // character boundary ('<' is ASCII), where a fixed-length hold would split UTF-8 sequences across two SSE deltas
      const size_t keep = held(pending_, kThinkEnd);
      const bool ok = delta("reasoning_content", std::string_view(pending_).substr(0, pending_.size() - keep), write);
      pending_.erase(0, pending_.size() - keep);
      return ok;
    }
    in_reasoning_ = false;
    const bool ok = delta("reasoning_content", std::string_view(pending_).substr(0, k), write);
    const std::string rest = pending_.substr(k + kThinkEnd.size());
    pending_.clear();
    return ok && content(rest, write);
  }
  // the end of the text: what is still held back, the tool calls (with ids, `calls` gets them; empty: none)
  template <class W>
  void finish(const std::string& id, Json& calls, W&& write) {
    if (in_reasoning_) delta("reasoning_content", pending_, write);
    calls = Json::array();
    if (!has_tools_) return;
    calls = with_ids(completion().tool_calls, id, true);
    if (calls.arr().empty()) {  // no call parsed: what was held back is content after all
      delta("content", cpend_, write);
    } else {
      Json d = Json::object();
      d["tool_calls"] = calls;
      write(frame(d.dump()));
    }
  }
  const std::string& text() const { return all_; }
  // the whole text parsed, once (after its last piece)
  const ParsedCompletion& completion() {
    if (!parsed_) parsed_ = parse_completion(all_, thinking_);
    return *parsed_;
  }

  // a parsed completion's tool calls with ids (clients answer by tool_call_id) and, for a stream delta, indices
  static Json with_ids(const Json& calls, const std::string& id, bool index) {
    Json out = Json::array();
    int64_t i = 0;
    if (calls.is_array())
      for (auto& t : calls.arr()) {
        Json tc = t;
        if (!tc.has("id")) tc["id"] = "call_" + id.substr(9) + "_" + std::to_string(i);
        if (index) tc["index"] = i;
        out.push_back(tc);
        ++i;
      }
    return out;
  }

 private:
  static constexpr char kTail[] = ",\"finish_reason\":null}]}\n\n";
  static constexpr std::string_view kThinkEnd = "</think>";
  // the bytes at the end of s that could be the start of `tag`
  static size_t held(const std::string& s, std::string_view tag) {
    size_t keep = std::min(s.size(), tag.size() - 1);
    while (keep > 0 && tag.compare(0, keep, std::string_view(s).substr(s.size() - keep, keep)) != 0) --keep;
    return keep;
  }
  template <class W>
  bool delta(const char* key, std::string_view text, W& write) {
    if (text.empty()) return true;
    std::string f;
    f.reserve(head_.size() + text.size() + text.size() / 8 + 64);
    f += head_;
    f += "{\"";
    f += key;
    f += "\":";
    Json::append_quoted(f, text);
    f += '}';
    f += kTail;
    return write(f);
  }
  template <class W>
  bool content(std::string_view p, W& write) {
    if (!has_tools_) return delta("content", p, write);
    cpend_ += p;
    if (in_tools_) return true;
    const size_t k = cpend_.find(tc_mark_);
    if (k != std::string::npos) {
      in_tools_ = true;
      const bool ok = delta("content", std::string_view(cpend_).substr(0, k), write);
      cpend_.erase(0, k);
      return ok;
    }
    const size_t keep = held(cpend_, tc_mark_);
    const bool ok = delta("content", std::string_view(cpend_).substr(0, cpend_.size() - keep), write);
    cpend_.erase(0, cpend_.size() - keep);
    return ok;
  }

  std::string head_;
  bool in_reasoning_, thinking_, has_tools_;
  bool in_tools_ = false;
  const std::string tc_mark_;
  std::string all_, pending_, cpend_;
  std::optional<ParsedCompletion> parsed_;
};

}  // namespace xeno
