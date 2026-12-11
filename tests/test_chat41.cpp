// DeepSeek-V4.1 prompt encoding and completion parsing against the checkpoint's own encoder (encoding/encoding.py):
// gold prompts and parsed messages produced by that encoder for requests as the server receives them (OpenAI
// messages, top-level tools, thinking, reasoning effort), plus reasoning_effort values and message roles.
//   build/tests/test_chat41 [tests/data/chat/cases.json]      ends with "CHAT41 OK: n of n cases"
#include <fmt/format.h>

#include <string_view>

#include "core/check.h"
#include "core/common.h"
#include "runtime/chat.h"

using namespace xeno;
static std::vector<ChatMessage> to_msgs(const Json& arr) {
  std::vector<ChatMessage> v;
  for (auto& m : arr.arr()) {
    ChatMessage c;
    c.role = m.get_str("role", "");
    c.content = m.get_str("content", "");
    c.reasoning_content = m.get_str("reasoning_content", "");
    c.tool_calls = m["tool_calls"];
    c.tool_call_id = m.get_str("tool_call_id", "");
    v.push_back(c);
  }
  return v;
}
int main(int argc, char** argv) {
  const std::string path = argc > 1 ? argv[1] : "tests/data/chat/cases.json";
  const Json all = Json::parse(read_file(path));
  int fails = 0, n = 0;
  for (auto& c : all["format"].arr()) {
    ChatOptions o;
    o.thinking = c["thinking"].boolean();
    if (std::string err; !set_reasoning_effort(c["effort"], o, err)) fatal("case {}: {}", c["name"].str(), err);
    o.tools = c["tools"];
    o.add_generation_prompt = c["add_generation_prompt"].boolean();
    const std::string p = format_chat(to_msgs(c["messages"]), o), gold = c["gold"].str();
    const bool ok = p == gold;
    ++n;
    fmt::print("format {:<28} {}\n", c["name"].str(), ok ? "PASS" : "FAIL");
    if (!ok) {
      size_t i = 0;
      while (i < p.size() && i < gold.size() && p[i] == gold[i]) ++i;
      const size_t b = i > 40 ? i - 40 : 0;
      fmt::print("  diverges at {} of {} / {}:\n  got : {}\n  gold: {}\n", i, p.size(), gold.size(),
                 std::string_view(p).substr(b, 160), std::string_view(gold).substr(b, 160));
      ++fails;
    }
  }
  for (auto& c : all["parse"].arr()) {
    const ParsedCompletion pc = parse_completion(c["text"].str(), c["thinking"].boolean());
    bool ok = pc.content == c["content"].str() && pc.reasoning == c["reasoning"].str() &&
              pc.tool_calls.size() == c["tool_calls"].size();
    for (size_t i = 0; ok && i < pc.tool_calls.size(); ++i) {
      const Json& got = pc.tool_calls[i]["function"];
      const Json& want = c["tool_calls"][i];
      ok = got.get_str("name", "") == want.get_str("name", "?") &&
           Json::parse(got.get_str("arguments", "{}")).dump(-1) == want["arguments"].dump(-1);
    }
    ++n;
    fmt::print("parse  {:<28} {}\n", c["name"].str(), ok ? "PASS" : "FAIL");
    if (!ok) {
      fmt::print("  content '{}' reasoning '{}' calls {}\n", pc.content, pc.reasoning, pc.tool_calls.dump(-1));
      ++fails;
    }
    // the streaming server's cut: content deltas end where the marker starts
    const std::string mark = tool_calls_marker();
    const bool has = c["text"].str().find(mark) != std::string::npos;
    if (has != (c["tool_calls"].size() > 0)) {
      fmt::print("  marker mismatch\n");
      ++fails;
    }
  }
  // reasoning_effort as requests carry it: JSON numbers and strings, names the checkpoint does not know, bad values
  struct Eff {
    Json v;
    bool ok, thinking;
    int budget;
  };
  // clang-format off
  const Eff effs[] = {
      {Json(), true, true, 75},          {Json(""), true, true, 75},       {Json("low"), true, true, 50},
      {Json("high"), true, true, 75},    {Json("max"), true, true, 100},   {Json("minimal"), true, true, 50},
      {Json("medium"), true, true, 75},  {Json("xhigh"), true, true, 100}, {Json("none"), true, false, 75},
      {Json(30), true, true, 30},        {Json(30.0), true, true, 30},     {Json(0), true, true, 1},
      {Json(1000), true, true, 100},     {Json(-5), true, true, 1},        {Json(1e300), true, true, 100},
      {Json("30"), true, true, 30},      {Json("0"), true, true, 1},       {Json("1000"), true, true, 100},
      {Json("99999999999999999999"), true, true, 100},                     {Json("-5"), true, true, 1},
      {Json("+42"), true, true, 42},     {Json(30.5), false, true, 75},    {Json("abc"), false, true, 75},
      {Json("-"), false, true, 75},      {Json("High"), false, true, 75},  {Json(" 30"), false, true, 75},
      {Json(true), false, true, 75},     {Json::object(), false, true, 75},
  };
  // clang-format on
  for (const Eff& e : effs) {
    ChatOptions o;
    std::string err;
    const bool ok = set_reasoning_effort(e.v, o, err);
    const bool pass = ok == e.ok && o.thinking == e.thinking && o.reasoning_effort == e.budget && ok == err.empty();
    ++n;
    fmt::print("effort {:<28} {}\n", e.v.dump(-1), pass ? "PASS" : "FAIL");
    if (!pass) {
      fmt::print("  ok {} thinking {} budget {} err '{}'\n", ok, o.thinking, o.reasoning_effort, err);
      ++fails;
    }
  }
  // roles: the ones format_chat takes pass; any other is named with its message's index
  struct Roles {
    std::vector<const char*> roles;
    const char* err;
  };
  const Roles rolecases[] = {
      {{"system", "user", "assistant", "tool", "developer"}, ""},
      {{"user", "assistant", "function"}, "messages[2]: role \"function\""},
      {{"system", "latest_reminder", "user"}, "messages[1]: role \"latest_reminder\""},
      {{"user", ""}, "messages[1]: role \"\""},
  };
  for (const Roles& rc : rolecases) {
    std::vector<ChatMessage> m;
    for (const char* r : rc.roles) m.push_back(ChatMessage{r, "x", "", Json(), ""});
    std::string err;
    const bool ok = chat_roles_ok(m, err);
    const bool pass = ok == !*rc.err && err.rfind(rc.err, 0) == 0;
    ++n;
    fmt::print("roles  {:<28} {}\n", rc.roles.back(), pass ? "PASS" : "FAIL");
    if (!pass) {
      fmt::print("  ok {} err '{}'\n", ok, err);
      ++fails;
    }
  }
  fmt::print("{}: {} of {} cases\n", fails ? "CHAT41 FAIL" : "CHAT41 OK", n - fails, n);
  return fails != 0;
}
