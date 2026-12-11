// The chat snapshot cut (Engine::chat_request: GenRequest::snapshot_at) against the prompts a client sends next. A
// turn's prompt is the history plus the generation header; its prefill saves a snapshot at the end of the history, and
// the next prompt that diverges from the cache restores it. The cut must be where the turn's continuations still
// agree with it:
//   reply      the turn's reply, then a user message (the normal next turn)
//   tool       the reply's tool call, then its result
// Each case: one engine, the first turn's request cancelled after a few tokens, then the continuation. PASS when the
// continuation reuses all but at most two tokens (the boundary token and the cut's margin) of what it shares with the
// first prompt up to the end of the first turn's history (the generation header after it is the turn's own), its
// tokens equal a fresh engine's, and the cut chat_request derives from one encode equals the one from an encode of
// every text. Then, on the same engine, what a client does with a turn besides continuing it:
//   prepared   the next turn's known part fed as a background request (Engine::next_turn_prefix) ends exactly at
//              the next request's GenRequest::turn_at, and that request reuses all of it
//   rephrased  the same turn with another last message, after its reply came and the turn after it was prepared:
//              back to the snapshot at turn_at, not to the start
//   again      the same prompt once more (a regenerated reply): back to the snapshot at the history's end
//   fresh      GenRequest::fresh (the server's --no-reuse): nothing reused, and no snapshot left for the request after
// Then BpeTokenizer::encode_after against encode on texts that leave a chat prompt anywhere. A mock model
// (tests/mock_lm.h) with exact snapshots (truncation of its token hash; two per conversation, as the model's
// default) and the real DSV4.1 tokenizer and template; no pack is loaded.
//   build/tests/test_snapshot_cut [tokenizer.json = data/packs/dsv41-syn/tokenizer.json]
// Prints SNAPSHOT CUT OK.
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <random>

#include "core/check.h"
#include "mock_lm.h"
#include "runtime/chat.h"
#include "tokenizer/bpe.h"
using namespace xeno;
using xeno::testing::MockLM;

namespace {
struct SnapLM : MockLM {
  int slots = 2;
  std::vector<int> saves;
  int snapshot_slots() const override { return slots; }
  void snapshot_save(int pos) override {
    while (!saves.empty() && saves.back() >= pos) saves.pop_back();
    if ((int)saves.size() == slots) saves.erase(saves.begin());
    saves.push_back(pos);
  }
  bool snapshot_restore(int pos) override {
    const auto it = std::find(saves.begin(), saves.end(), pos);
    if (it == saves.end() || (int)hist.size() < pos) return false;
    saves.erase(it + 1, saves.end());
    hist.resize(pos);
    h.resize(pos);
    return true;
  }
  void reset() override {
    MockLM::reset();
    saves.clear();
  }
};

std::unique_ptr<Engine> make_engine(const std::string& tj) {
  auto m = std::make_unique<SnapLM>();
  m->base_us = 0, m->per_tok_us = 0, m->per_draft_us = 0;
  return std::make_unique<Engine>(std::unique_ptr<LanguageModel>(std::move(m)), std::make_unique<BpeTokenizer>(tj),
                                  std::vector<int32_t>{});
}

struct Out {
  GenStats st;
  std::vector<int32_t> toks, prompt;
  int snapshot_at = -1, turn_at = -1;
};
// cancel_after > 0: the client goes away after that many tokens
Out run(Engine& e, const std::vector<ChatMessage>& msgs, const ChatOptions& co, int cancel_after, bool fresh = false) {
  Out o;
  GenRequest rq;
  e.chat_request(rq, msgs, co);
  rq.fresh = fresh;
  rq.max_tokens = 16;
  rq.sampling.temperature = 0;
  std::atomic<bool> gone{false};
  rq.cancel = &gone;
  o.prompt = rq.prompt;
  o.snapshot_at = rq.snapshot_at;
  o.turn_at = rq.turn_at;
  o.st = e.generate(rq, [&](const std::string&, int32_t tok) {
    o.toks.push_back(tok);
    if (cancel_after > 0 && (int)o.toks.size() >= cancel_after) gone.store(true);
    return true;
  });
  XENO_CHECK(o.st.error.empty(), "{}", o.st.error);
  return o;
}

// Engine::chat_request's snapshot cut computed with an encode of every text
int ref_cut(const BpeTokenizer& tok, const std::vector<ChatMessage>& msgs, const ChatOptions& co) {
  const std::vector<int32_t> prompt = tok.encode(format_chat(msgs, co));
  ChatOptions h = co;
  h.add_generation_prompt = false;
  const std::vector<int32_t> hist = tok.encode(format_chat(msgs, h));
  size_t k = 0;
  while (k < hist.size() && k < prompt.size() && hist[k] == prompt[k]) ++k;
  return k > 0 && k < prompt.size() ? (int)k : -1;
}

ChatMessage msg(const std::string& role, const std::string& content) {
  ChatMessage m;
  m.role = role;
  m.content = content;
  return m;
}
}  // namespace

int main(int argc, char** argv) {
  const std::string tj = argc > 1 ? argv[1] : "data/packs/dsv41-syn/tokenizer.json";
  BpeTokenizer tok(tj);
  const Json tools = Json::parse(
      R"([{"type":"function","function":{"name":"bash","description":"Run a shell command and return its output.",)"
      R"("parameters":{"type":"object","properties":{"cmd":{"type":"string"}},"required":["cmd"]}}}])");
  ChatMessage call = msg("assistant", "");
  call.reasoning_content = "The route id comes from the admin page; query it.";
  call.tool_calls = Json::parse(
      R"([{"id":"call_1","type":"function","function":{"name":"bash",)"
      R"("arguments":"{\"cmd\":\"curl -s https://example.org/api/routes/999\"}"}}])");
  ChatMessage result = msg("tool",
                           "=== GET /api/routes/999 (nonexistent) ===\n404 | {    \"message\": \"No query results for "
                           "model [Routes\\\\Route].\"}\n");
  result.tool_call_id = "call_1";
  const std::string sys = "You are a coding agent. Use the bash tool to inspect the system before you answer.";
  const std::string ask = "Why does the courier route page return 404 for route 999?";
  ChatMessage reply = msg("assistant", "Route 999 does not exist in the routes table.");
  reply.reasoning_content = "The 404 is the model binding failing.";
  ChatMessage call2 = msg("assistant", "");
  call2.reasoning_content = "Check the table.";
  call2.tool_calls = Json::parse(
      R"([{"id":"call_2","type":"function","function":{"name":"bash","arguments":"{\"cmd\":\"echo hi\"}"}}])");
  ChatMessage result2 = msg("tool", "hi\n");
  result2.tool_call_id = "call_2";

  struct Case {
    const char* name;
    bool thinking, with_tools;
    std::vector<ChatMessage> first, next;
  };
  const std::vector<ChatMessage> loop = {msg("system", sys), msg("user", ask), call, result};  // ends in a tool result
  const std::vector<ChatMessage> plain = {msg("system", sys), msg("user", ask)};               // ends in a user message
  auto plus = [](std::vector<ChatMessage> v, std::initializer_list<ChatMessage> more) {
    v.insert(v.end(), more);
    return v;
  };
  std::vector<Case> cases = {
      {"tool loop, reply", true, true, loop, plus(loop, {reply, msg("user", "Thanks. Now fix it.")})},
      {"tool loop, tool", true, true, loop, plus(loop, {call2, result2})},
      {"tool loop, tool, no think", false, true, loop, plus(loop, {call2, result2})},
      {"user turn, reply", true, true, plain, plus(plain, {reply, msg("user", "Thanks.")})},
      {"no tools, reply", true, false, {msg("user", ask)}, {msg("user", ask), reply, msg("user", "Thanks.")}},
  };
  int fails = 0;
  for (const Case& c : cases) {
    ChatOptions co;
    co.thinking = c.thinking;
    if (c.with_tools) co.tools = tools;
    auto e = make_engine(tj);
    const Out a = run(*e, c.first, co, 4);
    const Out b = run(*e, c.next, co, 0);
    auto f = make_engine(tj);
    const Out want = run(*f, c.next, co, 0);
    size_t cp = 0;
    while (cp < a.prompt.size() && cp < b.prompt.size() && a.prompt[cp] == b.prompt[cp]) ++cp;
    // the most a restore can give: what the prompts share, up to the end of the first turn's history
    ChatOptions hco = co;
    hco.add_generation_prompt = false;
    const std::vector<int32_t> hist = tok.encode(format_chat(c.first, hco));
    size_t hl = 0;
    while (hl < hist.size() && hl < a.prompt.size() && hist[hl] == a.prompt[hl]) ++hl;
    const int target = (int)std::min(cp, hl);
    // the cut and the shared prefix chat_request derives from one encode: the same as from whole encodes
    const int want_cut = ref_cut(tok, c.first, co);
    const bool cut_ok = a.snapshot_at == want_cut;
    if (!cut_ok) printf("    cut %d, from whole encodes %d\n", a.snapshot_at, want_cut);
    const bool reuse_ok = b.st.reused_tokens + 2 >= target && cut_ok, same = b.toks == want.toks;
    const bool ok = reuse_ok && same;
    fails += !ok;
    printf(
        "%-32s %s  first %zu tokens (cut %d, cancelled %d), next %zu: shares %zu (history %zu), reused %d; tokens %s\n",
        c.name, ok ? "PASS" : "FAIL", a.prompt.size(), a.snapshot_at, (int)a.st.cancelled, b.prompt.size(), cp, hl,
        b.st.reused_tokens, same ? "IDENTICAL" : "DIFFER");
    if (!reuse_ok && a.snapshot_at > 0) {  // where the cut sits against the continuation
      const int s = a.snapshot_at;
      auto show = [&](const std::vector<int32_t>& p) {
        std::string r;
        for (int i = std::max(0, s - 3); i < std::min((int)p.size(), s + 2); ++i)
          r += (i == s ? " | " : " ") + std::to_string(p[i]) + "'" + tok.decode({p[i]}) + "'";
        return r;
      };
      printf("    at the cut, first:%s\n    at the cut, next :%s\n", show(a.prompt).c_str(), show(b.prompt).c_str());
    }
  }
  // ---- a turn prepared, rephrased, asked again
  for (const Case& c : cases) {
    ChatOptions co;
    co.thinking = c.thinking;
    if (c.with_tools) co.tools = tools;
    auto e = make_engine(tj);
    const Out a = run(*e, c.first, co, 4);
    // the server's idle prepare: the conversation with the reply up to where the next message's text starts
    const std::vector<ChatMessage> with_reply(c.next.begin(), c.next.end() - 1);
    GenRequest bg;
    bg.prompt = e->next_turn_prefix(with_reply, co, c.next.back().role);
    bg.prefill_only = bg.background = true;
    bg.conv = a.st.conv;
    bg.conv_gen = a.st.conv_gen;
    const GenStats pst = e->generate(bg, nullptr);
    const Out b = run(*e, c.next, co, 4);
    const bool prepared =
        !pst.cancelled && pst.error.empty() && b.turn_at == (int)bg.prompt.size() && b.st.reused_tokens == b.turn_at;
    // a background request for a conversation that has moved on does nothing
    const GenStats stale = e->generate(bg, nullptr);
    const bool stale_ok = stale.prefill_s == 0 && stale.error.empty();
    {  // the reply to it, and the turn after that prepared
      std::vector<ChatMessage> on = c.next;
      on.push_back(reply);
      GenRequest bg2;
      bg2.prompt = e->next_turn_prefix(on, co, "user");
      bg2.prefill_only = bg2.background = true;
      bg2.conv = b.st.conv;
      bg2.conv_gen = b.st.conv_gen;
      const GenStats s2 = e->generate(bg2, nullptr);
      XENO_CHECK(!s2.cancelled && s2.prefill_s > 0, "the second prepare did not run");
    }
    std::vector<ChatMessage> other = c.next;
    other.back().content = "Something else entirely, said in other words.";
    const Out r = run(*e, other, co, 4);
    auto f = make_engine(tj);
    const Out rw = run(*f, other, co, 4);
    const bool rephrased = r.st.reused_tokens == b.turn_at && r.turn_at == b.turn_at && r.toks == rw.toks;
    const Out g = run(*e, other, co, 4);
    const bool again = g.st.reused_tokens == r.snapshot_at && g.toks == rw.toks;
    const Out n1 = run(*e, other, co, 4, true), n2 = run(*e, other, co, 4);
    const bool fresh = n1.st.reused_tokens == 0 && n1.toks == rw.toks && n2.st.reused_tokens == 0 && n2.toks == rw.toks;
    const bool ok = prepared && stale_ok && rephrased && again && fresh;
    fails += !ok;
    printf(
        "%-32s %s  prepared %zu tokens (turn_at %d, reused %d) %s; stale prepare %s; rephrased: reused %d %s; again: "
        "reused %d "
        "(history %d) %s; fresh: reused %d, then %d %s\n",
        c.name, ok ? "PASS" : "FAIL", bg.prompt.size(), b.turn_at, b.st.reused_tokens, prepared ? "ok" : "FAIL",
        stale_ok ? "skipped" : "RAN", r.st.reused_tokens, rephrased ? "ok" : "FAIL", g.st.reused_tokens, r.snapshot_at,
        again ? "ok" : "FAIL", n1.st.reused_tokens, n2.st.reused_tokens, fresh ? "ok" : "FAIL");
  }
  // ---- BpeTokenizer::encode_after (what chat_request derives the history's, the probe's and the system part's ids
  // with) against encode: texts that leave a chat prompt at every kind of place — inside text, at and inside added
  // tokens, at the very start — by truncation, insertion, replacement
  {
    ChatOptions co;
    co.tools = tools;
    const std::string base = format_chat(cases[0].next, co);
    std::vector<BpeTokenizer::AddedMark> marks;
    const std::vector<int32_t> ids = tok.encode(base, true, &marks);
    std::mt19937 rng(7);
    const std::string bits[] = {"A",       "\n\n",    ">", "<｜User｜>", "<｜", "｜>",
                                "<think>", "</think", " ", "é",          "999", "\xe2"};
    int n = 0, bad = 0;
    std::vector<size_t> at = {0, 1, base.size()};
    for (const auto& mk : marks)
      for (size_t d : {0, 1, 2, 3})
        at.push_back(std::min(base.size(), mk.begin + d)), at.push_back(std::min(base.size(), mk.end + d));
    for (int r = 0; r < 200; ++r) at.push_back(rng() % (base.size() + 1));
    for (size_t p : at)
      for (int how = 0; how < 3; ++how) {
        const std::string& b = bits[rng() % (sizeof bits / sizeof bits[0])];
        std::string t = how == 0   ? base.substr(0, p)
                        : how == 1 ? base.substr(0, p) + b + base.substr(p)
                                   : base.substr(0, p) + b + base.substr(std::min(base.size(), p + b.size()));
        ++n;
        if (tok.encode_after(t, base, ids, marks) != tok.encode(t)) {
          if (++bad <= 3) printf("encode_after differs: cut at %zu, edit %d '%s'\n", p, how, b.c_str());
        }
      }
    printf("encode_after vs encode: %d texts, %d differ  %s\n", n, bad, bad ? "FAIL" : "PASS");
    fails += bad > 0;
  }
  printf(fails ? "SNAPSHOT CUT FAIL (%d)\n" : "SNAPSHOT CUT OK\n", fails);
  return fails ? 1 : 0;
}
