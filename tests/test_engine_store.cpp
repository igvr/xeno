// Conversation store through the engine: conversation A (turn 1), conversation B (parks A in the store), A's turn 2
// (resumes A from the store instead of re-prefilling it): the generated tokens must equal a fresh engine's for the
// same turn-2 prompt. Greedy decoding (speculative where the pack has a drafter: it is exact). Then shared prefixes (a
// system prompt, a common message start) stored once and resumed, and deltas (a conversation parked again stores what
// changed since the state it was resumed from).
//   build/tests/test_engine_store <pack> [layers lo-hi] [test flags]
// Run with --amx-min-m 1000000 (every matrix on the GEMV path): the comparisons are between prompts cut into different
// chunks, and only there a row's result does not depend on the cut. Test flags: tests/test_flags.h.
// Prints ENGINE STORE OK.
#include <cstdio>

#include "core/check.h"
#include "runtime/engine.h"
#include "test_flags.h"

using namespace xeno;

static std::vector<int32_t> run(Engine& e, const std::vector<ChatMessage>& msgs, GenStats* out = nullptr,
                                std::string* text = nullptr) {
  GenRequest rq;
  ChatOptions co;
  co.thinking = false;
  e.chat_request(rq, msgs, co);
  rq.max_tokens = 12;
  rq.sampling.temperature = 0;
  std::vector<int32_t> toks;
  std::string t;
  GenStats st = e.generate(rq, [&](const std::string& piece, int32_t tok) {
    toks.push_back(tok);
    t += piece;
    return true;
  });
  XENO_CHECK(st.error.empty(), "{}", st.error);
  if (out) *out = st;
  if (text) *text = t;
  return toks;
}

int main(int argc, char** argv) {
  const TestFlags flags = take_test_flags(argc, argv);
  XENO_CHECK(argc >= 2, "usage: test_engine_store <pack> [lo-hi]");
  // the comparisons are between prompts with different tails (a resumed turn's against a whole prompt's): every engine
  // runs Tuning::tail_exact 0, one kind of forward for all of them
  EngineOptions o;
  flags.apply(o);
  o.pack_dir = argv[1];
  o.load = LoadMode::Mmap;
  o.max_seq = 4096;
  if (argc > 2) sscanf(argv[2], "%d-%d", &o.layer_lo, &o.layer_hi);
  o.park_gb = 1;
  Engine e(o);
  e.tune.tail_exact = 0;
  const std::string a1 = "Write a short poem about the sea and the wind, in four lines.";
  const std::string b1 = "List three prime numbers larger than one hundred and explain why each is prime.";
  const std::string a2 = "Now make it rhyme and add a title.";
  std::string ra1;
  run(e, {{"user", a1}}, nullptr, &ra1);
  run(e, {{"user", b1}});
  GenStats st2;
  std::vector<ChatMessage> turn2 = {{"user", a1}, {"assistant", ra1}, {"user", a2}};
  std::vector<int32_t> got = run(e, turn2, &st2);
  printf("turn 2 of A: %d prompt tokens, %d reused, %d resumed from the store (%zu parked, %s)\n", st2.prompt_tokens,
         st2.reused_tokens, st2.resumed_tokens, e.parked_count(), human_bytes((double)e.parked_bytes()).c_str());
  o.park_gb = 0;
  Engine f(o);
  f.tune.tail_exact = 0;
  GenStats sf;
  std::vector<int32_t> want = run(f, turn2, &sf);
  bool ok = st2.resumed_tokens > 0 && got == want;
  printf("fresh engine: %d reused; tokens %s\n", sf.reused_tokens, got == want ? "IDENTICAL" : "DIFFER");
  // ---- shared prefixes: three conversations with one system prompt, then three that share the start of their first
  // message. The system prompt's state is stored by the first conversation (the request names the cut), the fork
  // point's by the second of the other three (it is where its prompt leaves the first one's); what resumes from them
  // must generate a fresh engine's tokens. (The system prompt's conversations go on from the first one's snapshot at
  // its message's start, in place, a little after the stored cut: they count as reused, not resumed.)
  std::string sys = "You are a careful assistant.";
  for (int i = 0; i < 12; ++i)
    sys += " Rule " + std::to_string(i + 1) + ": answer briefly, name your sources, and never guess a number.";
  const std::string q[3] = {"What is the tallest mountain in Europe?", "Name two rivers that cross Paris or Vienna.",
                            "Which metal melts at the lowest temperature?"};
  o.park_gb = 1;
  Engine g(o);
  g.tune.tail_exact = 0;
  g.tune.prefix_share_min = 48;
  GenStats sg[3];
  std::vector<int32_t> gt[3];
  for (int i = 0; i < 3; ++i) gt[i] = run(g, {{"system", sys}, {"user", q[i]}}, &sg[i]);
  std::string pre = "Here are my notes.";
  for (int i = 0; i < 12; ++i)
    pre += " Note " + std::to_string(i + 1) + ": the meeting moved, the budget is unchanged, the report is late.";
  GenStats sp[3];
  std::vector<int32_t> pt[3];
  for (int i = 0; i < 3; ++i) pt[i] = run(g, {{"user", pre + " " + q[i]}}, &sp[i]);
  // references with the same chunk boundaries (a cut is a chunk boundary, and chunks of different sizes round
  // differently): a fresh engine makes the system prompt's cut itself; the fork's cut after the neighbour's prompt
  bool same = true;
  for (int i = 0; i < 3; ++i) {
    Engine r(o);
    r.tune.tail_exact = 0;
    r.tune.prefix_share_min = 48;
    same &= run(r, {{"system", sys}, {"user", q[i]}}) == gt[i];
    if (i > 0) {
      run(r, {{"user", pre + " " + q[i - 1]}});
      same &= run(r, {{"user", pre + " " + q[i]}}) == pt[i];
    }
  }
  printf(
      "one system prompt: %d / %d / %d of %d prompt tokens reused; one message start: %d / %d / %d of %d resumed; "
      "tokens %s\n",
      sg[0].reused_tokens, sg[1].reused_tokens, sg[2].reused_tokens, sg[2].prompt_tokens, sp[0].resumed_tokens,
      sp[1].resumed_tokens, sp[2].resumed_tokens, sp[2].prompt_tokens, same ? "IDENTICAL" : "DIFFER");
  ok = ok && same && sg[1].reused_tokens >= 48 && sg[2].reused_tokens >= 48 && sp[2].resumed_tokens >= 48;
  // ---- deltas: a long conversation A (its caches outweigh the rolling state), B, A's turn 2 (resumed), B again
  // (parks A: a delta on what A was resumed from, the base kept beside it), A's turn 3 (resumed from base + delta) —
  // the same tokens as A's three turns one after another with no other conversation in between (each turn goes on
  // from the snapshot the park would have stored: the same chunks)
  {
    std::string longa = "Read these notes and summarise them.";
    for (int i = 0; i < 110; ++i)
      longa += " Note " + std::to_string(i + 1) + ": the shipment of crate " + std::to_string(17 * i + 3) +
               " left the harbour late, and the invoice was paid twice.";
    std::vector<int32_t> toks[2];
    size_t parked = 0;
    int resumed = 0, prompt = 0;
    for (int d = 0; d < 2; ++d) {  // d = 0: the reference, d = 1: with B in between
      Engine h(o);
      h.tune.tail_exact = 0;
      std::string r1, r2;
      std::vector<ChatMessage> m = {{"user", longa}};
      run(h, m, nullptr, &r1);
      if (d) run(h, {{"user", b1}});
      m.push_back({"assistant", r1});
      m.push_back({"user", "Which crates were late?"});
      run(h, m, nullptr, &r2);
      if (d) run(h, {{"user", b1}});
      if (d) parked = h.parked_count();
      m.push_back({"assistant", r2});
      m.push_back({"user", "And which invoices were paid twice?"});
      GenStats s3;
      toks[d] = run(h, m, &s3);
      if (d) resumed = s3.resumed_tokens, prompt = s3.prompt_tokens;
    }
    const bool dok = toks[0] == toks[1] && resumed > 0 && parked == 3;
    printf(
        "deltas: turn 3 of %d prompt tokens, %d resumed from base + delta (%zu parked: A's base and delta, B); tokens "
        "%s\n",
        prompt, resumed, parked, toks[0] == toks[1] ? "IDENTICAL" : "DIFFER");
    ok = ok && dok;
  }
  printf("%s\n", ok ? "ENGINE STORE OK" : "ENGINE STORE FAILED");
  return ok ? 0 : 1;
}
