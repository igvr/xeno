// Several requests through the engine's loop (Engine::run, conversations on the GPU): three chat requests, two from
// the start and the third admitted between steps, must each generate the tokens generate() gives it alone (greedy).
// A request that starts alone and is joined by a second one after its 4th token. Last, a long prompt that joins two
// decoding requests: its prefill is fed in slices between their steps (Engine::Tuning::prefill_slice; the decoders
// have tokens to show for the time it takes) and all three generate the tokens they generate alone.
//   build/tests/test_engine_group <GPU-attention pack> [layers lo-hi] [test flags]
// Needs a CUDA device. Test flags: tests/test_flags.h (tests/CMakeLists.txt: --amx-min-m 1000000, and --gpu-experts /
// --o-share for the o-share rows). Prints ENGINE GROUP OK.
// Known failure: a GGUF pack with GPU experts (--gpu-experts, e.g. gguf-syn-native) differs. The GPU's followed
// experts are one set for all conversations, and a GGUF expert on the GPU rounds unlike the CPU's kernel, so a
// request's tokens depend on which conversation chose the set last.
#include <fmt/format.h>

#include <cstdio>
#include <cstdlib>

#include "core/check.h"
#include "runtime/engine.h"
#include "test_flags.h"

using namespace xeno;

static GenRequest chat(Engine& e, const std::vector<ChatMessage>& msgs) {
  GenRequest rq;
  ChatOptions co;
  co.thinking = false;
  e.chat_request(rq, msgs, co);
  rq.max_tokens = 16;
  rq.sampling.temperature = 0;  // drafts as the engine makes them: both lanes alone, the model drafter's in a group
  return rq;
}

int main(int argc, char** argv) {
  const TestFlags flags = take_test_flags(argc, argv);
  XENO_CHECK(argc >= 2, "usage: test_engine_group <pack> [lo-hi]");
  EngineOptions o;
  flags.apply(o);
  o.pack_dir = argv[1];
  o.load = LoadMode::Mmap;
  o.max_seq = 4096;
  if (argc > 2) sscanf(argv[2], "%d-%d", &o.layer_lo, &o.layer_hi);
  Engine e(o);
  XENO_CHECK(e.conversations() >= 3, "conversations: {} (a GPU-attention pack and a CUDA device needed)",
             e.conversations());
  const std::string q[3] = {"Write a short poem about the sea and the wind, in four lines.",
                            "List three prime numbers larger than one hundred and explain why each is prime.",
                            "Name two rivers that cross Paris or Vienna."};
  // alone
  std::vector<int32_t> want[3];
  for (int i = 0; i < 3; ++i) {
    e.reset_cache();
    GenRequest rq = chat(e, {{"user", q[i]}});
    e.generate(rq, [&](const std::string&, int32_t t) {
      want[i].push_back(t);
      return true;
    });
  }
  // together: 0 and 1 from the start, 2 admitted after the first step
  Engine::Task m[3];
  std::vector<int32_t> got[3];
  int done = 0;
  for (int i = 0; i < 3; ++i) {
    m[i].req = chat(e, {{"user", q[i]}});
    m[i].on_text = [&, i](const std::string&, int32_t t) {
      if (t >= 0) got[i].push_back(t);
      return true;
    };
    m[i].on_done = [&] { ++done; };
  }
  bool admitted = false;
  e.run({&m[0], &m[1]}, [&]() -> Engine::Task* {
    if (admitted) return nullptr;
    admitted = true;
    return &m[2];
  });
  bool ok = done == 3;
  for (int i = 0; i < 3; ++i) {
    const bool same = got[i] == want[i];
    printf("request %d: %zu tokens together, %zu alone, %s; %d reused, %d resumed; %d drafts verified, %d accepted\n",
           i, got[i].size(), want[i].size(), same ? "IDENTICAL" : "DIFFER", m[i].st.reused_tokens,
           m[i].st.resumed_tokens, m[i].st.spec_drafted, m[i].st.spec_accepted);
    ok &= same && m[i].st.error.empty();
  }
  // a request that starts alone and is joined by a second one after its 4th token
  {
    e.reset_cache();
    Engine::Task a, b;
    std::vector<int32_t> ga, gb;
    int fin = 0;
    a.req = chat(e, {{"user", q[0]}});
    b.req = chat(e, {{"user", q[1]}});
    a.on_text = [&](const std::string&, int32_t t) {
      if (t >= 0) ga.push_back(t);
      return true;
    };
    b.on_text = [&](const std::string&, int32_t t) {
      if (t >= 0) gb.push_back(t);
      return true;
    };
    a.on_done = b.on_done = [&] { ++fin; };
    size_t at = 0;
    bool in = false;
    e.run({&a}, [&]() -> Engine::Task* {
      if (in || ga.size() < 4) return nullptr;
      in = true;
      at = ga.size();
      return &b;
    });
    const bool joined = in && at >= 4 && at < want[0].size();
    const bool same = ga == want[0] && gb == want[1];
    printf("alone, then joined at token %zu: %zu + %zu tokens, %s\n", at, ga.size(), gb.size(),
           same ? "IDENTICAL" : "DIFFER");
    ok &= joined && same && fin == 2;
  }
  {
    std::string lq;
    for (int i = 0; i < 120; ++i)
      lq += fmt::format("Item {}: the river {} crosses the city. ", i, i % 2 ? "Seine" : "Danube");
    lq += "Which rivers were named?";
    const std::string* text[3] = {&q[0], &q[1], &lq};
    const int n_max[3] = {96, 96, 16};
    auto reset_all = [&] {
      for (int k = 0; k < e.conversations(); ++k) e.use_conv(k), e.reset_cache();
      e.use_conv(0);
    };
    std::vector<int32_t> w[3], g[3];
    Engine::Task mm[3];
    int fin = 0;
    size_t at_first = 0;  // tokens the first decoder has when the long prompt's first token comes
    for (int i = 0; i < 3; ++i) {
      mm[i].req = chat(e, {{"user", *text[i]}});
      mm[i].req.max_tokens = n_max[i];
      reset_all();
      e.generate(mm[i].req, [&](const std::string&, int32_t t) {
        if (t >= 0) w[i].push_back(t);
        return true;
      });
      mm[i].on_text = [&, i](const std::string&, int32_t t) {
        if (t >= 0) g[i].push_back(t);
        if (i == 2 && g[2].size() == 1) at_first = g[0].size();
        return true;
      };
      mm[i].on_done = [&] { ++fin; };
    }
    // whole chunks (0: the forwards it runs alone, with the decoders' steps between them), then slices of 128 rows:
    // the forwards of the same request with a chunk of 128
    for (const char* slice : {"0", "128"}) {
      if (atoi(slice)) {
        GenRequest rq = mm[2].req;
        rq.chunk = atoi(slice);
        reset_all();
        w[2].clear();
        e.generate(rq, [&](const std::string&, int32_t t) {
          if (t >= 0) w[2].push_back(t);
          return true;
        });
      }
      reset_all();
      e.tune.prefill_slice = atoi(slice);
      for (int i = 0; i < 3; ++i) g[i].clear();
      fin = 0, at_first = 0;
      int calls = 0;
      size_t at_admit = 0;
      bool in = false;
      e.run({&mm[0], &mm[1]}, [&]() -> Engine::Task* {
        if (in || ++calls < 8) return nullptr;
        in = true;
        at_admit = g[0].size();
        return &mm[2];
      });
      const bool same = g[0] == w[0] && g[1] == w[1] && g[2] == w[2];
      const bool shared = at_first >= at_admit + (atoi(slice) ? 6 : 1);
      printf(
          "a %d-token prompt joins two decoders at their token %zu, slices of %s rows: its first token when they are "
          "at %zu "
          "(%s), ready in %.3f s with %.3f s of its own forwards; %zu + %zu + %zu tokens, %s %s %s\n",
          mm[2].st.prompt_tokens, at_admit, slice, at_first,
          shared ? "they decoded beside its prefill" : "THEY WAITED FOR ITS PREFILL", mm[2].st.ready_s,
          mm[2].st.prefill_s, g[0].size(), g[1].size(), g[2].size(), g[0] == w[0] ? "IDENTICAL" : "DIFFER",
          g[1] == w[1] ? "IDENTICAL" : "DIFFER", g[2] == w[2] ? "IDENTICAL" : "DIFFER");
      ok &= same && shared && fin == 3;
    }
  }
  printf("%s\n", ok ? "ENGINE GROUP OK" : "ENGINE GROUP FAIL");
  if (!ok)
    printf(
        "(expected on a GGUF pack with GPU experts: the GPU's followed experts are shared by the conversations and "
        "round unlike the CPU's kernels, a known issue; any other pack: a real failure)\n");
  return ok ? 0 : 1;
}
