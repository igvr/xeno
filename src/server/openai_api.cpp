#include "server/openai_api.h"

#include "core/trace.h"

namespace xeno::server {

std::string take_text(Json& content) {
  if (content.is_array()) {
    std::string s;
    for (auto& p : content.arr())
      if (p.is_object() && p.get_str("type", "text") == "text") s += p.get_str("text", "");
    return s;
  }
  return content.is_null() ? std::string() : std::move(content.str());
}

bool parse_chat(Json& j, std::vector<ChatMessage>& msgs, ChatOptions& co, std::string& err) {
  ZoneScopedN("parse chat request");
  Json& jm = j["messages"];
  msgs.reserve(jm.size());
  auto take = [](Json& o, const char* k) {
    return o.has(k) && o[k].is_string() ? std::move(o[k].str()) : std::string();
  };
  for (auto& m : jm.arr()) {
    ChatMessage cm;
    cm.role = m.get_str("role", "user");
    cm.content = take_text(m["content"]);
    cm.reasoning_content = take(m, "reasoning_content");
    if (m["tool_calls"].is_array()) cm.tool_calls = std::move(m["tool_calls"]);
    cm.tool_call_id = take(m, "tool_call_id");
    msgs.push_back(std::move(cm));
  }
  if (!chat_roles_ok(msgs, err)) return false;
  co.thinking = j.get_str("model", "") != "deepseek-chat";
  if (j.has("thinking")) {
    const Json& t = j["thinking"];
    if (t.is_bool())
      co.thinking = t.boolean();
    else if (t.is_object())
      co.thinking = t.get_str("type", "enabled") != "disabled";
  }
  if (j["chat_template_kwargs"].is_object() && j["chat_template_kwargs"].has("enable_thinking"))
    co.thinking = j["chat_template_kwargs"]["enable_thinking"].boolean();
  if (!set_reasoning_effort(j["reasoning_effort"], co, err)) return false;
  if (j["tools"].is_array()) co.tools = std::move(j["tools"]);
  return true;
}

void apply_sampling(const Json& j, int max_seq, double temperature, double top_p, GenRequest& rq) {
  rq.max_tokens = (int)j.get_int("max_completion_tokens", j.get_int("max_tokens", max_seq));
  rq.sampling.temperature = (float)j.get_num("temperature", temperature);
  rq.sampling.top_p = (float)j.get_num("top_p", top_p);
  rq.sampling.top_k = (int)j.get_int("top_k", 0);
  rq.sampling.min_p = (float)j.get_num("min_p", 0.0);
  if (j.has("seed")) rq.sampling.seed = (uint64_t)j["seed"].i64();
  if (j["stop"].is_array())
    for (auto& s : j["stop"].arr()) rq.stop_strings.push_back(s.str());
  else if (j.has("stop") && !j["stop"].is_null())
    rq.stop_strings.push_back(j["stop"].str());
}

const char* finish_reason(const GenStats& st, int max_tokens, bool tool_calls) {
  if (tool_calls) return "tool_calls";
  return st.gen_tokens >= max_tokens || st.context_full ? "length" : "stop";
}

Json usage(const GenStats& st) {
  Json u = Json::object();
  u["prompt_tokens"] = (int64_t)st.prompt_tokens;
  u["completion_tokens"] = (int64_t)st.gen_tokens;
  u["total_tokens"] = (int64_t)(st.prompt_tokens + st.gen_tokens);
  return u;
}

std::string error_json(const std::string& message) {
  Json e = Json::object(), d = Json::object();
  d["message"] = message;
  d["type"] = "invalid_request_error";
  e["error"] = d;
  return e.dump();
}

std::string sse(const Json& j) { return "data: " + j.dump() + "\n\n"; }

std::string models_json() {
  Json m = Json::object(), d = Json::array(), e = Json::object();
  e["id"] = kModelName;
  e["object"] = "model";
  e["owned_by"] = "xeno";
  d.push_back(e);
  m["object"] = "list";
  m["data"] = d;
  return m.dump();
}

Json chat_completion(const std::string& id, int64_t created, const ParsedCompletion& parsed, const GenStats& st,
                     int max_tokens) {
  const Json& calls = parsed.tool_calls;
  const bool has_calls = calls.is_array() && !calls.arr().empty();
  Json msg = Json::object();
  msg["role"] = "assistant";
  msg["content"] = parsed.content;
  if (!parsed.reasoning.empty()) msg["reasoning_content"] = parsed.reasoning;
  if (has_calls) msg["tool_calls"] = calls;
  Json ch = Json::object(), chs = Json::array(), r = Json::object();
  ch["index"] = (int64_t)0;
  ch["message"] = msg;
  ch["finish_reason"] = finish_reason(st, max_tokens, has_calls);
  chs.push_back(ch);
  r["id"] = id;
  r["object"] = "chat.completion";
  r["created"] = created;
  r["model"] = kModelName;
  r["choices"] = chs;
  r["usage"] = usage(st);
  return r;
}

Json chat_final_chunk(const std::string& id, int64_t created, const GenStats& st, int max_tokens, bool tool_calls) {
  Json ch = Json::object(), chs = Json::array(), r = Json::object();
  ch["index"] = (int64_t)0;
  ch["delta"] = Json::object();
  ch["finish_reason"] = finish_reason(st, max_tokens, tool_calls);
  chs.push_back(ch);
  r["id"] = id;
  r["object"] = "chat.completion.chunk";
  r["created"] = created;
  r["model"] = kModelName;
  r["choices"] = chs;
  r["usage"] = usage(st);
  return r;
}

Json text_completion(const std::string& text, const GenStats& st, int max_tokens) {
  Json ch = Json::object(), chs = Json::array(), r = Json::object();
  ch["index"] = (int64_t)0;
  ch["text"] = text;
  ch["finish_reason"] = finish_reason(st, max_tokens, false);
  chs.push_back(ch);
  r["object"] = "text_completion";
  r["model"] = kModelName;
  r["choices"] = chs;
  r["usage"] = usage(st);
  return r;
}

}  // namespace xeno::server
