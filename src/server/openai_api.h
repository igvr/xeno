// The OpenAI API's JSON for the server: a request body into messages, chat options and a GenRequest; a generation's
// result into the completion objects. No HTTP and no engine state here.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "core/json.h"
#include "runtime/chat.h"
#include "runtime/request.h"

namespace xeno::server {

// The model name every endpoint reports
inline constexpr char kModelName[] = "deepseek-v4.1-flash";

// A chat completion request's messages and chat options (the strings move out of the request's DOM: its text is held
// once). False, with err, when the request cannot be served.
//   "thinking": true | false | {"type": "enabled" | "disabled"}; without it model "deepseek-chat" means off;
//   chat_template_kwargs.enable_thinking wins over both. "reasoning_effort": set_reasoning_effort (runtime/chat.h).
bool parse_chat(Json& body, std::vector<ChatMessage>& msgs, ChatOptions& co, std::string& err);

// OpenAI content: a string or [{type: text, text}]; a string is moved out of the DOM
std::string take_text(Json& content);

// The sampling and stop settings of a request body; temperature and top_p it leaves out take the server's defaults.
// No max_tokens: up to the end of the context (agent clients send none and write tool calls longer than any fixed cap).
void apply_sampling(const Json& body, int max_seq, double temperature, double top_p, GenRequest& rq);

// "tool_calls", "length" or "stop"
const char* finish_reason(const GenStats& st, int max_tokens, bool tool_calls);

Json usage(const GenStats& st);
std::string error_json(const std::string& message);  // an OpenAI-style error body
std::string sse(const Json& j);                      // one server-sent event: "data: <json>\n\n"
std::string models_json();

// The response object of a chat completion that is not streamed (the tool calls with their ids: ChatStream::with_ids)
Json chat_completion(const std::string& id, int64_t created, const ParsedCompletion& pc, const GenStats& st,
                     int max_tokens);
// A stream's last chunk: the finish reason and the usage
Json chat_final_chunk(const std::string& id, int64_t created, const GenStats& st, int max_tokens, bool tool_calls);
// The response of /v1/completions
Json text_completion(const std::string& text, const GenStats& st, int max_tokens);

}  // namespace xeno::server
