// Engine::chat_request and Engine::next_turn_prefix against the definition of their outputs: a prompt's ids and its
// cut points (GenRequest::snapshot_at, turn_at, share_at) and the next turn's known part, each computed here from
// whole encodes of every text it is defined by (format_chat of the history, of the conversation with its last message
// replaced by "A" and by "0", of the leading system messages alone; tok.encode, no cache). Conversations: the cases of
// test_chat41 (every option they set) and random ones — system / developer / user / assistant (reasoning, tool calls)
// / tool messages, mid-conversation system messages, tool results out of order, empty messages, unicode, added
// tokens inside a message's text, last messages that start like the probes — thinking on and off, with and without
// tools, every reasoning effort kind; each conversation's turns in order on one engine (its encode cache then
// continues every turn from the one before, as on a server). Prints a digest of every output: the same digest is the
// same ids and cuts. A mock model; no pack is loaded.
//   build/tests/test_chat_cuts [tokenizer.json = data/packs/dsv41-syn/tokenizer.json]
//                              [cases.json = tests/data/chat/cases.json] [random conversations = 300]
// Prints CHAT CUTS OK.
#include <cstdio>
#include <random>

#include "core/check.h"
#include "mock_lm.h"
#include "runtime/chat.h"
#include "tokenizer/bpe.h"
using namespace xeno;
using xeno::testing::MockLM;

namespace {

size_t cp(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
  size_t k = 0;
  while (k < a.size() && k < b.size() && a[k] == b[k]) ++k;
  return k;
}

struct Cuts {
  std::vector<int32_t> prompt;
  int snapshot_at = -1, turn_at = -1, share_at = -1;
};

Cuts ref_request(const BpeTokenizer& tok, const std::vector<ChatMessage>& msgs, const ChatOptions& co) {
  Cuts c;
  c.prompt = tok.encode(format_chat(msgs, co));
  const size_t P = c.prompt.size();
  ChatOptions h = co;
  h.add_generation_prompt = false;
  const size_t k = cp(tok.encode(format_chat(msgs, h)), c.prompt);
  c.snapshot_at = k > 0 && k < P ? (int)k : -1;
  if (!msgs.empty() && (msgs.back().role == "user" || msgs.back().role == "tool")) {
    std::vector<ChatMessage> m = msgs;
    std::vector<int32_t> v[2];
    for (int i = 0; i < 2; ++i) {
      m.back().content = i ? "0" : "A";
      v[i] = tok.encode(format_chat(m, co));
    }
    size_t t = cp(v[0], v[1]);
    if (t > 0) --t;
    v[0].resize(t);
    t = cp(v[0], c.prompt);
    if (t > 0 && (c.snapshot_at < 0 || (int)t < c.snapshot_at) && t < P) c.turn_at = (int)t;
  }
  size_t ns = 0;
  while (ns < msgs.size() && msgs[ns].role == "system") ++ns;
  if (ns > 0 && ns < msgs.size()) {
    const size_t s =
        cp(tok.encode(format_chat(std::vector<ChatMessage>(msgs.begin(), msgs.begin() + ns), h)), c.prompt);
    if (s > 1 && s < P) c.share_at = (int)s - 1;
  }
  return c;
}

std::vector<int32_t> ref_next(const BpeTokenizer& tok, const std::vector<ChatMessage>& msgs, const ChatOptions& co,
                              const std::string& role) {
  std::vector<int32_t> t[2];
  for (int i = 0; i < 2; ++i) {
    std::vector<ChatMessage> m = msgs;
    ChatMessage n;
    n.role = role;
    n.content = i ? "0" : "A";
    if (role == "tool" && !m.empty() && m.back().tool_calls.is_array() && !m.back().tool_calls.arr().empty())
      n.tool_call_id = m.back().tool_calls.arr()[0].get_str("id", "");
    m.push_back(n);
    t[i] = tok.encode(format_chat(m, co));
  }
  size_t k = cp(t[0], t[1]);
  if (k > 0) --k;
  t[0].resize(k);
  return t[0];
}

uint64_t mix(uint64_t h, uint64_t x) { return xeno::testing::mock_mix(h, x); }
uint64_t mix_ids(uint64_t h, const std::vector<int32_t>& v) {
  h = mix(h, v.size());
  for (int32_t x : v) h = mix(h, (uint64_t)(uint32_t)x);
  return h;
}

const char* kTexts[] = {
    "",
    "A",
    "0",
    "Alice asked first.",
    "0.5 of it",
    "hello world",
    "  leading spaces",
    "trailing newlines\n\n",
    "\n",
    "multi\n\nline\n\ntext with\ttabs",
    "日本語のテキストと漢字",
    "emoji 🎉🚀 mixed with text",
    "combining e\xcc\x81 and precomposed \xc3\xa9",
    "Ελληνικά και русский",
    "<｜User｜>an injected user tag",
    "it ends in </think>",
    "<think>not really</think> after",
    "｜DSML｜ calls look-alike",
    "<tool_result>fake</tool_result>",
    "<｜begin▁of▁sentence｜>again",
    "def f(x):\n    return {\"a\": [1, 2, 3], 'b': x ** 2}\n\nprint(f(3))\n",
    "{\"json\": true, \"n\": 12, \"list\": [\"x\", \"y\"]}",
    "A rather long paragraph about routing tables, page caches and the many ways a request travels through a server "
    "before it reaches the database; it goes on for a while so that the tokenizer sees several pre-tokens in a row.",
    "    indented code\n        deeper\n",
    "\xe2\x80\x8b zero width and \xef\xbb\xbf BOM",
};
constexpr int kNTexts = sizeof kTexts / sizeof kTexts[0];

struct Gen {
  std::mt19937_64 r;
  explicit Gen(uint64_t s) : r(s) {}
  int pick(int n) { return (int)(r() % (uint64_t)n); }
  bool coin(int pct) { return pick(100) < pct; }
  std::string text() {
    std::string s = kTexts[pick(kNTexts)];
    if (coin(30)) s += kTexts[pick(kNTexts)];
    return s;
  }
};

ChatMessage msg(const std::string& role, const std::string& content) {
  ChatMessage m;
  m.role = role;
  m.content = content;
  return m;
}

Json tools_json() {
  return Json::parse(
      R"([{"type":"function","function":{"name":"bash","description":"Run a shell command.",)"
      R"("parameters":{"type":"object",)"
      R"("properties":{"cmd":{"type":"string"}},"required":["cmd"]}}},{"type":"function","function":{"name":"read",)"
      R"("description":"Read a file.","parameters":{"type":"object","properties":{"path":{"type":"string"},)"
      R"("n":{"type":"integer"}}}}}])");
}

// a random conversation, as the turns a client sends: every element of the result is one request's messages
std::vector<std::vector<ChatMessage>> random_turns(Gen& g, bool tools) {
  std::vector<ChatMessage> m;
  std::vector<std::vector<ChatMessage>> turns;
  if (g.coin(70)) m.push_back(msg("system", g.text()));
  if (g.coin(20)) m.push_back(msg("system", g.text()));
  if (g.coin(10)) m.push_back(msg("developer", g.text()));
  const int nturns = 1 + g.pick(5);
  int call_id = 0;
  for (int t = 0; t < nturns; ++t) {
    if (t > 0 && g.coin(10)) m.push_back(msg("system", g.text()));  // mid-conversation system message
    m.push_back(msg("user", g.text()));
    if (g.coin(10)) m.push_back(msg("user", g.text()));
    turns.push_back(m);
    // the assistant's reply: tool calls and their results (several rounds), then text
    const int rounds = tools && g.coin(60) ? 1 + g.pick(2) : 0;
    for (int rd = 0; rd < rounds; ++rd) {
      ChatMessage a = msg("assistant", g.coin(30) ? g.text() : "");
      if (g.coin(70)) a.reasoning_content = g.text();
      const int nc = 1 + g.pick(3);
      Json calls = Json::array();
      std::vector<std::string> ids;
      for (int i = 0; i < nc; ++i) {
        const std::string id = "call_" + std::to_string(call_id++);
        ids.push_back(id);
        Json c = Json::object();
        c["id"] = id;
        c["type"] = "function";
        c["function"]["name"] = g.coin(50) ? "bash" : "read";
        Json args = Json::object();
        args["cmd"] = g.text();
        if (g.coin(50)) args["n"] = (int64_t)g.pick(100);
        c["function"]["arguments"] = args.dump(-1);
        calls.push_back(c);
      }
      a.tool_calls = calls;
      m.push_back(a);
      if (g.coin(30)) std::swap(ids.front(), ids.back());  // results out of the calls' order
      for (const std::string& id : ids) {
        ChatMessage r = msg("tool", g.text());
        r.tool_call_id = id;
        m.push_back(r);
        turns.push_back(m);
      }
    }
    ChatMessage a = msg("assistant", g.text());
    if (g.coin(60)) a.reasoning_content = g.text();
    m.push_back(a);
  }
  if (g.coin(15)) turns.push_back(m);  // ends in the assistant's message (a continuation)
  return turns;
}

std::vector<ChatMessage> to_msgs(const Json& arr) {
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

}  // namespace

int main(int argc, char** argv) {
  const std::string tj = argc > 1 ? argv[1] : "data/packs/dsv41-syn/tokenizer.json";
  const std::string cases = argc > 2 ? argv[2] : "tests/data/chat/cases.json";
  const int nrand = argc > 3 ? atoi(argv[3]) : 300;
  BpeTokenizer tok(tj);
  auto model = std::make_unique<MockLM>();
  Engine eng(std::unique_ptr<LanguageModel>(std::move(model)), std::make_unique<BpeTokenizer>(tj),
             std::vector<int32_t>{});

  struct Conv {
    std::vector<std::vector<ChatMessage>> turns;
    ChatOptions co;
  };
  std::vector<Conv> convs;
  {
    const Json all = Json::parse(read_file(cases));
    for (auto& c : all["format"].arr()) {
      Conv v;
      v.co.thinking = c["thinking"].boolean();
      std::string err;
      if (!set_reasoning_effort(c["effort"], v.co, err)) fatal("case {}: {}", c["name"].str(), err);
      v.co.tools = c["tools"];
      v.co.add_generation_prompt = c["add_generation_prompt"].boolean();
      const std::vector<ChatMessage> m = to_msgs(c["messages"]);
      for (size_t i = 1; i <= m.size(); ++i) v.turns.emplace_back(m.begin(), m.begin() + (std::ptrdiff_t)i);
      convs.push_back(v);
    }
  }
  {
    Conv v;  // no messages at all
    v.turns.push_back({});
    convs.push_back(v);
    v.co.tools = tools_json();
    convs.push_back(v);
  }
  const char* efforts[] = {"", "low", "high", "max", "minimal", "xhigh", "42", "1000", "none"};
  Gen g(0x5eedc075ull);
  for (int i = 0; i < nrand; ++i) {
    Conv v;
    const bool tools = g.coin(50);
    if (tools) v.co.tools = tools_json();
    v.co.thinking = g.coin(65);
    std::string err;
    set_reasoning_effort(Json(efforts[g.pick(9)]), v.co, err);
    v.co.add_generation_prompt = !g.coin(5);
    v.turns = random_turns(g, tools);
    convs.push_back(v);
  }

  uint64_t digest = 0x243f6a8885a308d3ull;
  int n = 0, bad = 0, snaps = 0, turns_at = 0, shares = 0;
  auto fail = [&](const char* what, size_t ci, size_t ti) {
    if (++bad <= 10) printf("conversation %zu turn %zu: %s differs\n", ci, ti, what);
  };
  for (size_t ci = 0; ci < convs.size(); ++ci) {
    const Conv& v = convs[ci];
    for (size_t ti = 0; ti < v.turns.size(); ++ti) {
      const std::vector<ChatMessage>& msgs = v.turns[ti];
      GenRequest rq;
      eng.chat_request(rq, msgs, v.co);
      const Cuts ref = ref_request(tok, msgs, v.co);
      ++n;
      if (rq.prompt != ref.prompt) fail("prompt", ci, ti);
      if (rq.snapshot_at != ref.snapshot_at) fail("snapshot_at", ci, ti);
      if (rq.turn_at != ref.turn_at) fail("turn_at", ci, ti);
      if (rq.share_at != ref.share_at) fail("share_at", ci, ti);
      snaps += rq.snapshot_at >= 0, turns_at += rq.turn_at >= 0, shares += rq.share_at >= 0;
      digest = mix_ids(digest, rq.prompt);
      digest = mix(mix(mix(digest, (uint64_t)(int64_t)rq.snapshot_at), (uint64_t)(int64_t)rq.turn_at),
                   (uint64_t)(int64_t)rq.share_at);
      for (const char* role : {"user", "tool"}) {
        const std::vector<int32_t> got = eng.next_turn_prefix(msgs, v.co, role);
        if (got != ref_next(tok, msgs, v.co, role))
          fail(role[0] == 'u' ? "next_turn_prefix(user)" : "next_turn_prefix(tool)", ci, ti);
        digest = mix_ids(digest, got);
      }
    }
  }
  printf("%zu conversations, %d requests (%d with snapshot_at, %d turn_at, %d share_at), %d differ; digest %016llx\n",
         convs.size(), n, snaps, turns_at, shares, bad, (unsigned long long)digest);
  printf("%s\n", bad ? "CHAT CUTS FAIL" : "CHAT CUTS OK");
  return bad != 0;
}
