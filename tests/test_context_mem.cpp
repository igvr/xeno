// The conversations' shared context memory through the engine (Engine make_room; GPU attention): with memory for two
// conversations, a third prompt makes the least recently used idle one leave the device (parked in the conversation
// store), and that conversation's next turn resumes from the store with the tokens a fresh engine generates for it.
// Also: a conversation parked from one slot resumes in another; in a group, a request the running members leave no
// memory for waits for one of them.
//   build/tests/test_context_mem <GPU-attention pack> [layers lo-hi] --amx-min-m 1000000 [test flags]
// Needs a CUDA device. Test flags: tests/test_flags.h. Prints CONTEXT MEM OK.
#include <unistd.h>

#include <cstdio>
#include <filesystem>

#include "core/check.h"
#include "runtime/engine.h"
#include "test_flags.h"

using namespace xeno;

static GenRequest chat(Engine& e, const std::vector<ChatMessage>& msgs, int max_tokens = 12) {
  GenRequest rq;
  ChatOptions co;
  co.thinking = false;
  e.chat_request(rq, msgs, co);
  rq.max_tokens = max_tokens;
  rq.sampling.temperature = 0;
  rq.speculative = 0;
  // every forward a step (LanguageModel::forward): a row's result then does not depend on where a resumed turn's
  // rows start, so a resumed conversation must generate a fresh engine's tokens
  rq.chunk = 16;
  return rq;
}
// a request that comes alone, in the conversation the engine's loop would give it
static std::vector<int32_t> ask(Engine& e, const std::vector<ChatMessage>& msgs, GenStats* st = nullptr,
                                std::string* text = nullptr) {
  GenRequest rq = chat(e, msgs);
  rq.conv = std::max(0, e.pick_conv(rq.prompt));
  std::vector<int32_t> out;
  const GenStats s = e.generate(rq, [&](const std::string& p, int32_t t) {
    if (t >= 0) out.push_back(t);
    if (text) *text += p;
    return true;
  });
  if (st) *st = s;
  return out;
}

int main(int argc, char** argv) {
  const TestFlags flags = take_test_flags(argc, argv);
  XENO_CHECK(argc >= 2, "usage: test_context_mem <pack> [lo-hi]");

  EngineOptions o;
  flags.apply(o);
  o.pack_dir = argv[1];
  o.load = LoadMode::Mmap;
  o.max_seq = 4096;
  if (argc > 2) sscanf(argv[2], "%d-%d", &o.layer_lo, &o.layer_hi);
  const std::string q[3] = {"Write a short poem about the sea and the wind, in four lines.",
                            "List three prime numbers larger than one hundred and explain why each is prime.",
                            "Name two rivers that cross Paris or Vienna."};
  // what one conversation of this size takes, and conversation 0's second turn from a fresh engine
  size_t per = 0;
  std::vector<int32_t> want2;
  std::string reply1;
  {
    Engine e(o);
    XENO_CHECK(e.conversations() >= 3, "conversations: {} (a GPU-attention pack and a CUDA device needed)",
               e.conversations());
    ask(e, {{"user", q[0]}}, nullptr, &reply1);
    size_t budget = 0;
    e.model().context_memory(&budget, &per);
    e.reset_cache();
    want2 = ask(e, {{"user", q[0]}, {"assistant", reply1}, {"user", "And one more line."}});
  }
  XENO_CHECK(per > 0, "no context memory in use after a request");
  bool ok = true;
  {  // a conversation parked from one slot and resumed in another, with memory to spare: no eviction involved
    EngineOptions o2 = o;
    o2.park_gb = 1;
    Engine e(o2);
    std::string r1;
    ask(e, {{"user", q[0]}}, nullptr, &r1);
    e.park_flush();
    e.reset_cache();
    GenRequest rq = chat(e, {{"user", q[0]}, {"assistant", r1}, {"user", "And one more line."}});
    rq.conv = 3;
    std::vector<int32_t> got;
    const GenStats st = e.generate(rq, [&](const std::string&, int32_t t) {
      if (t >= 0) got.push_back(t);
      return true;
    });
    printf("parked from conversation 0, resumed in conversation 3: %d tokens resumed, tokens %s\n", st.resumed_tokens,
           got == want2 ? "IDENTICAL" : "DIFFER");
    ok &= st.resumed_tokens > 0 && got == want2;
  }
  {  // the same prompt from scratch in another slot (no store)
    EngineOptions o2 = o;
    o2.park_gb = 0;
    Engine e(o2);
    GenRequest rq = chat(e, {{"user", q[0]}, {"assistant", reply1}, {"user", "And one more line."}});
    std::vector<int32_t> g3, g0;
    rq.conv = 3;
    e.generate(rq, [&](const std::string&, int32_t t) {
      if (t >= 0) g3.push_back(t);
      return true;
    });
    rq.conv = 0;
    e.generate(rq, [&](const std::string&, int32_t t) {
      if (t >= 0) g0.push_back(t);
      return true;
    });
    printf("from scratch, no store: conversation 3 %s, conversation 0 %s\n", g3 == want2 ? "IDENTICAL" : "DIFFER",
           g0 == want2 ? "IDENTICAL" : "DIFFER");
    ok &= g3 == want2 && g0 == want2;
  }
  const std::string dir = std::filesystem::temp_directory_path().string() + "/xeno_ctxmem_" + std::to_string(getpid());
  std::filesystem::remove_all(dir);
  {
    o.gpu_context_mb = 2.0 * (double)per / 1048576.0;  // two conversations of this size, not three
    o.park_gb = 0;
    o.park_dir = dir;
    o.park_disk_gb = 1;
    Engine e(o);
    size_t budget = 0, used = 0;
    GenStats st[4];
    std::string r1;
    ask(e, {{"user", q[0]}}, &st[0], &r1);
    ask(e, {{"user", q[1]}}, &st[1]);
    e.model().context_memory(&budget, &used);
    const bool two = used == 2 * per && budget == 2 * per;
    ask(e, {{"user", q[2]}}, &st[2]);  // conversation 0 (the least recently used) leaves the device
    e.model().context_memory(&budget, &used);
    const bool third = st[2].error.empty() && used <= budget && e.parked_disk_count() >= 1;
    const std::vector<int32_t> got2 =
        ask(e, {{"user", q[0]}, {"assistant", r1}, {"user", "And one more line."}}, &st[3]);
    const bool resumed = st[3].resumed_tokens > 0 && got2 == want2 && r1 == reply1;
    printf(
        "two conversations hold %zu of %zu bytes: %s; a third runs after one left the device (%zu in the store): %s; "
        "that one's next turn resumed %d of %d prompt tokens from the store, %zu tokens %s\n",
        used, budget, two ? "ok" : "FAIL", e.parked_disk_count(), third ? "ok" : "FAIL", st[3].resumed_tokens,
        st[3].prompt_tokens, got2.size(), resumed ? "IDENTICAL to a fresh engine's" : "DIFFER / not resumed");
    if (!resumed) {
      size_t d = 0;
      while (d < got2.size() && d < want2.size() && got2[d] == want2[d]) ++d;
      printf("  turn 1 text %s; turn 2: first difference at token %zu of %zu / %zu\n",
             r1 == reply1 ? "same" : "DIFFERS", d, got2.size(), want2.size());
    }
    ok &= two && third && resumed;
    for (int i = 0; i < 4; ++i) ok &= st[i].error.empty();
    // a group of three with memory for two: the third waits for a member to finish, then runs; nobody is rejected
    Engine::Task m[3];
    std::vector<int32_t> got[3];
    int done = 0, order[3] = {-1, -1, -1};
    for (int i = 0; i < 3; ++i) {
      m[i].req = chat(e, {{"user", q[i] + " Answer briefly."}}, i == 0 ? 6 : 14);
      m[i].on_text = [&, i](const std::string&, int32_t t) {
        if (t >= 0) got[i].push_back(t);
        return true;
      };
      m[i].on_done = [&, i] { order[done++] = i; };
    }
    e.run({&m[0], &m[1], &m[2]});
    bool grp = done == 3;
    for (int i = 0; i < 3; ++i) grp &= m[i].st.error.empty() && !got[i].empty();
    e.model().context_memory(&budget, &used);
    printf(
        "a group of three in memory for two: finished in the order %d %d %d, %zu + %zu + %zu tokens, %zu of %zu bytes "
        "at the end: %s\n",
        order[0], order[1], order[2], got[0].size(), got[1].size(), got[2].size(), used, budget,
        grp && used <= budget ? "ok" : "FAIL");
    ok &= grp && used <= budget;
  }
  std::filesystem::remove_all(dir);
  printf("%s\n", ok ? "CONTEXT MEM OK" : "CONTEXT MEM FAIL");
  return ok ? 0 : 1;
}
