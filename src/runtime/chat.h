// Chat prompt formatting + completion parsing for DeepSeek-V4.1-Flash (the checkpoint's encoding/encoding.py).
#pragma once
#include <string>
#include <vector>

#include "core/json.h"

namespace xeno {

struct ChatMessage {
  std::string role;  // system | user | assistant | tool | developer
  std::string content;
  std::string reasoning_content;  // assistant (optional)
  Json tool_calls;                // assistant: OpenAI-format array
  std::string tool_call_id;       // tool
};

struct ChatOptions {
  bool thinking = true;       // thinking mode
  int reasoning_effort = 75;  // the budget of the effort line, in [1, 100] (set_reasoning_effort)
  Json tools;                 // OpenAI-format tools array (or null)
  bool add_generation_prompt = true;
};

// A request's reasoning effort into co: the checkpoint's low / high / max (50 / 75 / 100) or an integer (a JSON number
// or a string of digits) clamped to [1, 100]; OpenAI's minimal / medium / xhigh take the nearest budget (50 / 75 / 100)
// and none turns thinking off. Null or "" keeps the default (high). False, with err, for anything else.
bool set_reasoning_effort(const Json& v, ChatOptions& co, std::string& err);

// False, with err naming the message, when a message's role is not one format_chat takes: system, user, assistant,
// tool, developer (a mid-conversation system message).
bool chat_roles_ok(const std::vector<ChatMessage>& msgs, std::string& err);

// DSML tag names with a leading space (" calls", " invoke", " parameter"), a numeric reasoning-effort line behind
// <｜System｜> in thinking mode, mid-conversation system messages.
std::string format_chat(const std::vector<ChatMessage>& msgs, const ChatOptions& opt);

// format_chat's text and where the texts of other formats of the conversation leave it (byte offsets into text)
struct ChatText {
  std::string text;
  size_t history = 0;  // text[0, history): the format with add_generation_prompt = false
  size_t system = 0;   // text[0, system): that of the leading system messages alone (0: none leads)
  // the last message's content: text with [last_begin, last_end) replaced is the format with that content instead
  size_t last_begin = std::string::npos, last_end = std::string::npos;
};
// msgs, then `extra` when given (as if pushed back)
ChatText format_chat_text(const std::vector<ChatMessage>& msgs, const ChatOptions& opt,
                          const ChatMessage* extra = nullptr);

struct ParsedCompletion {
  std::string reasoning, content;
  Json tool_calls = Json::array();  // OpenAI format
  bool ok = true;
};
ParsedCompletion parse_completion(const std::string& text, bool thinking);
// the text that opens the tool-call block of a completion (a streaming server stops its content deltas there)
std::string tool_calls_marker();
// the block's own opening and closing texts, without what surrounds them
std::string tool_calls_open();
std::string tool_calls_close();

}  // namespace xeno
