#include "runtime/chat.h"

#include <algorithm>
#include <cmath>
#include <regex>
#include <string_view>

#include "core/check.h"
#include "core/trace.h"

namespace xeno {

namespace {

// ---------------------------------------------------------------- DeepSeek-V4
const std::string kBos = "<｜begin▁of▁sentence｜>";
const std::string kEos = "<｜end▁of▁sentence｜>";
const std::string kThinkStart = "<think>";
const std::string kThinkEnd = "</think>";
const std::string kDsml = "｜DSML｜";
const std::string kUser = "<｜User｜>";
const std::string kAssistant = "<｜Assistant｜>";
const std::string kSystem = "<｜System｜>";  // V4.1

// DSML tag names (leading space in V4.1)
struct DsTags {
  std::string block, invoke, param;
};
const DsTags kTags = {" calls", " invoke", " parameter"};

// "Reasoning Effort: N (range 1-100, ...)" at the head of every thinking-mode prompt (the checkpoint's encoder)
std::string effort_prompt_v41(int n) {
  return "Reasoning Effort: " + std::to_string(std::clamp(n, 1, 100)) +
         " (range 1-100, the higher the value, the more thorough the reasoning)\n\n";
}

// Python json.dumps default separators are ", " and ": "
std::string py_json(const Json& j) {
  std::string s = j.dump(-1);
  // insert spaces after separators outside strings
  std::string o;
  bool in_str = false, esc = false;
  for (char c : s) {
    o += c;
    if (in_str) {
      if (esc)
        esc = false;
      else if (c == '\\')
        esc = true;
      else if (c == '"')
        in_str = false;
      continue;
    }
    if (c == '"')
      in_str = true;
    else if (c == ',' || c == ':')
      o += ' ';
  }
  return o;
}

std::string render_tools_dsv4(const Json& tools, const DsTags& tg) {
  std::string schemas;
  for (size_t i = 0; i < tools.size(); ++i) {
    const Json& t = tools[i];
    const Json& fn = t.has("function") ? t["function"] : t;
    if (i) schemas += "\n";
    schemas += py_json(fn);
  }
  const std::string B = kDsml + tg.block, I = kDsml + tg.invoke, P = kDsml + tg.param;
  std::string T =
      "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by "
      "writing a "
      "\"<" +
      B + ">\" block like the following:\n\n<" + B + ">\n<" + I + " name=\"$TOOL_NAME\">\n<" + P +
      " name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</" + P + ">\n...\n</" + I + ">\n<" + I +
      " name=\"$TOOL_NAME2\">\n...\n</" + I + ">\n</" + B +
      ">\n\nString parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, "
      "booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\nIf thinking_mode is "
      "enabled "
      "(triggered by " +
      kThinkStart + "), you MUST output your complete reasoning inside " + kThinkStart + "..." + kThinkEnd +
      " BEFORE any tool calls or final response.\n\nOtherwise, output directly after " + kThinkEnd +
      " with tool calls or final response.\n\n### Available Tool Schemas\n\n" + schemas +
      "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";
  return T;
}

std::string dsml_args(const Json& tc, const DsTags& tg) {
  // tc: {"name", "arguments" (JSON string)}
  Json args;
  std::string a = tc.get_str("arguments", "");
  try {
    args = Json::parse(a.empty() ? "{}" : a);
  } catch (...) {
    args = Json::object();
  }
  std::string out;
  bool first = true;
  if (args.is_object())
    for (auto& [k, v] : args.obj()) {
      if (!first) out += "\n";
      first = false;
      bool is_str = v.is_string();
      out += "<" + kDsml + tg.param + " name=\"" + k + "\" string=\"" + (is_str ? "true" : "false") + "\">" +
             (is_str ? v.str() : py_json(v)) + "</" + kDsml + tg.param + ">";
    }
  return out;
}

// a message as the encoding sees it, in views of the caller's messages (tool results merged into a user message)
struct DsBlock {
  bool tool = false;  // a tool_result block, else text
  std::string_view text, id;
  bool last = false;  // the last message's content
};
struct DsMsg {
  std::string_view role, content, reasoning;
  const Json* tool_calls = nullptr;
  std::vector<DsBlock> blocks;  // a user message's text and tool_result blocks
  bool has_blocks = false;
  bool last = false;  // content is the last message's
};

// the V4.1 encoding (encoding.py of DeepSeek-V4.1-Flash) of in[0, n) followed by `extra` (if not null)
ChatText format_dsv41(const ChatMessage* in, size_t n, const ChatMessage* extra, const ChatOptions& opt) {
  const DsTags& tg = kTags;
  const size_t nin = n + (extra ? 1 : 0);
  auto at = [&](size_t i) -> const ChatMessage& { return i < n ? in[i] : *extra; };
  size_t nsys = 0;  // the leading system messages
  while (nsys < nin && at(nsys).role == "system") ++nsys;
  // merge tool messages into user content blocks
  std::vector<DsMsg> msgs;
  msgs.reserve(nin + 1);
  size_t bytes = 0;
  for (size_t i = 0; i < nin; ++i) {
    const ChatMessage& m = at(i);
    const bool last = i + 1 == nin;
    bytes += m.content.size() + m.reasoning_content.size() + 64;
    if (m.role == "tool" || m.role == "user") {
      const bool tool = m.role == "tool";
      const DsBlock b{tool, m.content, tool ? std::string_view(m.tool_call_id) : std::string_view(), last};
      if (!msgs.empty() && msgs.back().role == "user" && msgs.back().has_blocks) {
        msgs.back().blocks.push_back(b);
      } else {
        DsMsg d;
        d.role = "user";
        if (!tool) d.content = m.content;
        d.has_blocks = true;
        d.blocks.push_back(b);
        msgs.push_back(std::move(d));
      }
    } else {
      DsMsg d;
      d.role = m.role == "developer" ? std::string_view("system")
                                     : std::string_view(m.role);  // mid-conversation system messages
      d.content = m.content;
      d.reasoning = m.reasoning_content;
      d.tool_calls = &m.tool_calls;
      d.last = last;
      if (m.tool_calls.is_array()) bytes += 512 * m.tool_calls.size();
      msgs.push_back(std::move(d));
    }
  }
  auto has_calls = [](const DsMsg& m) { return m.tool_calls && m.tool_calls->is_array() && m.tool_calls->size(); };
  {  // a user message's tool results in the order of the preceding assistant's tool calls (stable)
    std::vector<std::pair<std::string, int>> order;
    for (auto& m : msgs) {
      if (m.role == "assistant" && has_calls(m)) {
        order.clear();
        for (size_t i = 0; i < m.tool_calls->size(); ++i) {
          const std::string id = (*m.tool_calls)[i].get_str("id", "");
          if (!id.empty()) order.push_back({id, (int)i});
        }
      } else if (m.role == "user" && m.has_blocks && !order.empty()) {
        std::vector<size_t> pos;
        for (size_t b = 0; b < m.blocks.size(); ++b)
          if (m.blocks[b].tool) pos.push_back(b);
        if (pos.size() < 2) continue;
        auto rank = [&](size_t b) {
          for (auto& o : order)
            if (o.first == m.blocks[b].id) return o.second;
          return 0;
        };
        std::vector<size_t> sorted = pos;
        std::stable_sort(sorted.begin(), sorted.end(), [&](size_t a, size_t b) { return rank(a) < rank(b); });
        const std::vector<DsBlock> blocks = m.blocks;
        for (size_t k = 0; k < pos.size(); ++k) m.blocks[pos[k]] = blocks[sorted[k]];
      }
    }
  }
  bool thinking = opt.thinking;
  bool drop_thinking = !(opt.tools.is_array() && opt.tools.size() > 0);
  // the message that opens the last turn: the last user message with text (one of tool results only does not start a
  // turn) or mid-conversation system message
  auto find_last_user = [&](const std::vector<DsMsg>& v) {
    for (int i = (int)v.size() - 1; i >= 0; --i) {
      const DsMsg& m = v[i];
      if (m.role == "system" && i > 0) return i;
      if (m.role != "user") continue;
      bool text = !m.has_blocks;
      for (auto& b : m.blocks) text |= !b.tool;
      if (text) return i;
    }
    return -1;
  };
  int last_user = find_last_user(msgs);
  if (thinking && drop_thinking) {
    size_t w = 0;  // (in place: the messages kept, in order)
    for (int i = 0; i < (int)msgs.size(); ++i) {
      const std::string_view r = msgs[i].role;
      const bool keep = r == "user" || r == "system" || r == "tool" || r == "latest_reminder" || i >= last_user;
      if (!keep && r != "assistant") continue;
      if (!keep) msgs[i].reasoning = {};
      if (w != (size_t)i) msgs[w] = std::move(msgs[i]);
      ++w;
    }
    msgs.resize(w);
    last_user = find_last_user(msgs);
  }
  ChatText r;
  std::string& prompt = r.text;
  prompt.reserve(bytes + 4096);
  prompt = kBos;
  // tools: rendered into the system message (OpenAI-style top-level tools are attached to the first system message,
  // or a synthetic one)
  bool tools_done = !(opt.tools.is_array() && opt.tools.size() > 0);
  if (!tools_done && (msgs.empty() || msgs[0].role != "system")) {
    DsMsg sys;
    sys.role = "system";
    msgs.insert(msgs.begin(), std::move(sys));
    ++last_user;
  }
  auto content = [&](std::string_view s, bool last) {
    if (last) r.last_begin = prompt.size();
    prompt += s;
    if (last) r.last_end = prompt.size();
  };
  for (int idx = 0; idx < (int)msgs.size(); ++idx) {
    const DsMsg& m = msgs[idx];
    {  // <｜System｜> leads the conversation when it starts with the effort line or a system message
      const std::string effort = idx == 0 && thinking ? effort_prompt_v41(opt.reasoning_effort) : std::string();
      if (idx == 0 && (!effort.empty() || m.role == "system")) prompt += kSystem;
      prompt += effort;
      if (m.role == "system" && idx > 0) prompt += kSystem;  // mid-conversation system message
    }
    if (m.role == "system") {
      content(m.content, m.last);
      if (!tools_done) {
        prompt += "\n\n" + render_tools_dsv4(opt.tools, tg);
        tools_done = true;
      }
    } else if (m.role == "developer") {
      prompt += kUser;
      content(m.content, m.last);
    } else if (m.role == "user") {
      prompt += kUser;
      if (m.has_blocks) {
        for (size_t b = 0; b < m.blocks.size(); ++b) {
          if (b) prompt += "\n\n";
          if (!m.blocks[b].tool) {
            content(m.blocks[b].text, m.blocks[b].last);
          } else {
            prompt += "<tool_result>";
            content(m.blocks[b].text, m.blocks[b].last);
            prompt += "</tool_result>";
          }
        }
      } else {
        content(m.content, m.last);
      }
    } else if (m.role == "assistant") {
      if (thinking && (!drop_thinking || idx > last_user)) {
        prompt += m.reasoning;
        prompt += kThinkEnd;
      }
      content(m.content, m.last);
      if (has_calls(m)) {
        prompt += "\n\n<" + kDsml + tg.block + ">\n";
        for (size_t i = 0; i < m.tool_calls->size(); ++i) {
          const Json& t = (*m.tool_calls)[i];
          const Json& fn = t.has("function") ? t["function"] : t;
          if (i) prompt += "\n";
          prompt += "<" + kDsml + tg.invoke + " name=\"" + fn.get_str("name", "") + "\">\n" + dsml_args(fn, tg) +
                    "\n</" + kDsml + tg.invoke + ">";
        }
        prompt += "\n</" + kDsml + tg.block + ">";
      }
      prompt += kEos;
    } else {
      fatal("dsv4.1: unsupported role {}", m.role);
    }
    // (the format without the generation prompt ends here; of the leading system messages alone, after the last one)
    r.history = prompt.size();
    if (idx + 1 == (int)nsys) r.system = prompt.size();
    // transition
    bool next_is_turn =
        idx + 1 < (int)msgs.size() && msgs[idx + 1].role != "assistant" && msgs[idx + 1].role != "latest_reminder";
    bool is_last = idx + 1 == (int)msgs.size();
    const bool opens = m.role == "user" || m.role == "developer" || (m.role == "system" && idx > 0);
    if (!next_is_turn && opens && (!is_last || opt.add_generation_prompt)) {
      prompt += kAssistant;
      if (thinking && (!drop_thinking || idx >= last_user))
        prompt += kThinkStart;
      else
        prompt += kThinkEnd;
    }
  }
  if (msgs.empty()) r.history = prompt.size();
  return r;
}

}  // namespace

bool chat_roles_ok(const std::vector<ChatMessage>& msgs, std::string& err) {
  for (size_t i = 0; i < msgs.size(); ++i) {
    const std::string& r = msgs[i].role;
    if (r == "system" || r == "user" || r == "assistant" || r == "tool" || r == "developer") continue;
    err = "messages[" + std::to_string(i) + "]: role \"" + r +
          "\" is not supported (system, user, assistant, tool, developer)";
    return false;
  }
  return true;
}

bool set_reasoning_effort(const Json& v, ChatOptions& co, std::string& err) {
  const auto bad = [&] {
    err = "reasoning_effort must be low, high, max, minimal, medium, xhigh, none or an integer (1-100), not " +
          v.dump(-1);
    return false;
  };
  if (v.is_null()) return true;
  if (v.is_number()) {
    const double d = v.num();
    if (!std::isfinite(d) || d != std::floor(d)) return bad();
    co.reasoning_effort = (int)std::clamp(d, 1.0, 100.0);
    return true;
  }
  if (!v.is_string()) return bad();
  const std::string& s = v.str();
  if (s.empty()) return true;
  if (s == "none") {
    co.thinking = false;
    return true;
  }
  static const std::pair<const char*, int> names[] = {{"low", 50},     {"high", 75},   {"max", 100},
                                                      {"minimal", 50}, {"medium", 75}, {"xhigh", 100}};
  for (const auto& [name, n] : names)
    if (s == name) {
      co.reasoning_effort = n;
      return true;
    }
  const size_t d0 = s[0] == '-' || s[0] == '+';
  if (d0 == s.size() || s.find_first_not_of("0123456789", d0) != std::string::npos) return bad();
  int n = 0;  // saturates: only [1, 100] matters
  for (size_t i = d0; i < s.size(); ++i) n = std::min(n * 10 + (s[i] - '0'), 1000);
  co.reasoning_effort = s[0] == '-' ? 1 : std::clamp(n, 1, 100);
  return true;
}

std::string format_chat(const std::vector<ChatMessage>& msgs, const ChatOptions& opt) {
  return format_dsv41(msgs.data(), msgs.size(), nullptr, opt).text;
}
ChatText format_chat_text(const std::vector<ChatMessage>& msgs, const ChatOptions& opt, const ChatMessage* extra) {
  ZoneScopedN("chat format");
  return format_dsv41(msgs.data(), msgs.size(), extra, opt);
}

std::string tool_calls_open() { return "<" + kDsml + kTags.block; }
std::string tool_calls_close() { return "</" + kDsml + kTags.block + ">"; }
std::string tool_calls_marker() { return "\n\n" + tool_calls_open(); }

ParsedCompletion parse_completion(const std::string& text_in, bool thinking) {
  ZoneScopedN("parse completion");
  ParsedCompletion r;
  std::string text = text_in;
  {
    const DsTags& tg = kTags;
    for (const std::string& t : {kEos}) {
      auto p = text.find(t);
      if (p != std::string::npos) text = text.substr(0, p);
    }
    size_t idx = 0;
    if (thinking) {
      auto p = text.find(kThinkEnd);
      if (p == std::string::npos) {
        r.reasoning = text;
        return r;
      }
      r.reasoning = text.substr(0, p);
      idx = p + kThinkEnd.size();
    }
    std::string rest = text.substr(idx);
    std::string tc_start = "\n\n<" + kDsml + tg.block;
    auto tp = rest.find(tc_start);
    r.content = tp == std::string::npos ? rest : rest.substr(0, tp);
    if (tp != std::string::npos) {
      std::string calls = rest.substr(tp);
      std::regex inv("<" + kDsml + tg.invoke + " name=\"(.*?)\">\\n([\\s\\S]*?)</" + kDsml + tg.invoke + ">");
      std::regex par("<" + kDsml + tg.param + " name=\"(.*?)\" string=\"(true|false)\">([\\s\\S]*?)</" + kDsml +
                     tg.param + ">");
      for (std::sregex_iterator it(calls.begin(), calls.end(), inv), end; it != end; ++it) {
        std::string name = (*it)[1], body = (*it)[2];
        Json args = Json::object();
        for (std::sregex_iterator pi(body.begin(), body.end(), par); pi != end; ++pi) {
          std::string k = (*pi)[1], s = (*pi)[2], v = (*pi)[3];
          if (s == "true")
            args[k] = v;
          else {
            try {
              args[k] = Json::parse(v);
            } catch (...) {
              args[k] = v;
            }
          }
        }
        Json tc = Json::object();
        tc["type"] = "function";
        tc["function"]["name"] = name;
        tc["function"]["arguments"] = args.dump(-1);
        r.tool_calls.push_back(tc);
      }
    }
  }
  return r;
}

}  // namespace xeno
