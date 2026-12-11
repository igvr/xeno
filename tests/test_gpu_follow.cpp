// The GPU's followed routed experts on context memory lent to them (model/dsv4_gpu_experts.cpp): the set is bounded by
// the device and by what the conversations' context memory lends.
//   * a short conversation, generated plain and with drafts: the same tokens (the set changes at the same positions
//     whatever the step sizes were);
//   * the device is then filled up to the experts' margin, and a long conversation's prefill grows the context into
//     the lent chunks: experts leave for it (the log line "left the device"), and again plain and drafted give the
//     same tokens; the device keeps the step graphs' margin;
//   * the short one again: the tokens of its first run (the set is a function of the conversation alone).
//   build/tests/test_gpu_follow <pack with GPU attention, GPU experts and routed experts in node memory> [test flags]
// Needs a CUDA device. Test flags: tests/test_flags.h. Prints GPU FOLLOW OK.
#include <cstdio>
#include <string>
#include <vector>

#include "core/check.h"
#include "core/common.h"
#include "kernels/cuda/gpu_moe.h"
#include "runtime/engine.h"
#include "test_flags.h"

using namespace xeno;

#ifdef XENO_HAVE_CUDA
#include <cuda_runtime.h>

static std::vector<int32_t> gen(Engine& e, const std::string& text, int spec, size_t* prompt_tokens) {
  e.reset_cache();
  GenRequest rq;
  ChatOptions co;
  co.thinking = false;
  e.chat_request(rq, {{"user", text}}, co);
  rq.max_tokens = 200;  // (past the first choice inside a turn, at 128 generated tokens)
  rq.sampling.temperature = 0;
  rq.speculative = spec;
  rq.fresh = true;
  *prompt_tokens = rq.prompt.size();
  std::vector<int32_t> out;
  e.generate(rq, [&](const std::string&, int32_t t) {
    if (t >= 0) out.push_back(t);
    return true;
  });
  return out;
}
static size_t device_free() {
  size_t fr = 0, tot = 0;
  cudaMemGetInfo(&fr, &tot);
  return fr;
}

int main(int argc, char** argv) {
  const TestFlags flags = take_test_flags(argc, argv);
  XENO_CHECK(argc >= 2, "usage: test_gpu_follow <pack> [test flags]");
  EngineOptions o;
  flags.apply(o);
  o.pack_dir = argv[1];
  o.load = LoadMode::Mmap;
  o.max_seq = 32768;
  Engine e(o);
  XENO_CHECK(e.conversations() >= 2, "conversations: {} (a GPU-attention pack and a CUDA device needed)",
             e.conversations());
  std::string s_short, s_long;
  for (int i = 0; i < 40; ++i) s_short += "The quick brown fox jumps over the lazy dog near the river bank. ";
  for (int i = 0; i < 2000; ++i)
    s_long += "Count " + std::to_string(i * 7919 % 10007) +
              " ships that cross the northern sea before the winter storms arrive. ";
  size_t n_short = 0, n_long = 0;
  bool ok = true;
  auto pair = [&](const char* name, const std::string& text, size_t* n, std::vector<int32_t>* keep_plain) {
    const std::vector<int32_t> plain = gen(e, text, 0, n), drafted = gen(e, text, -1, n);
    const bool same = plain == drafted && !plain.empty();
    printf("%s: %zu prompt tokens, %zu generated plain, %zu with drafts: %s; %zu MiB of the device free\n", name, *n,
           plain.size(), drafted.size(), same ? "IDENTICAL" : "DIFFER", device_free() >> 20);
    ok &= same;
    if (keep_plain) *keep_plain = plain;
    return plain;
  };
  std::vector<int32_t> a;
  pair("short", s_short, &n_short, &a);
  // the device filled up to the experts' margin: the context chunks the first choice lent are no longer the device's
  // to give (experts of the real model's size would hold them; the synthetic model's are a few hundred kB each)
  const size_t keep = GpuMoe::step_reserve_bytes() + (size_t(64) << 20);
  const size_t fr0 = device_free();
  std::vector<void*> ballast;
  for (size_t left = fr0 > keep ? fr0 - keep : 0, piece = size_t(1) << 30; left >= (size_t(2) << 20);) {
    void* p = nullptr;
    const size_t b = std::min(left, piece);
    if (cudaMalloc(&p, b) != cudaSuccess) {
      cudaGetLastError();
      if (piece <= (size_t(2) << 20)) break;
      piece >>= 1;
      continue;
    }
    ballast.push_back(p);
    left -= b;
  }
  const size_t fr1 = device_free();
  printf("device: %zu MiB free after the short conversation, %zu MiB after the ballast\n", fr0 >> 20, fr1 >> 20);
  pair("long", s_long, &n_long, nullptr);
  // the long conversation's context came out of memory the experts gave up, not out of the step graphs' margin (the
  // synthetic experts free less than their 2 MiB of accounting: the context's own growth is allowed for)
  const size_t fr2 = device_free(), grew = (size_t)n_long * 1024;
  const bool margin = fr2 + grew + (size_t(48) << 20) >= keep;
  printf("margin after the long conversation: %zu MiB free, %zu MiB kept for the step graphs: %s\n", fr2 >> 20,
         keep >> 20, margin ? "ok" : "FAIL");
  ok &= margin;
  const std::vector<int32_t> a2 = pair("short again", s_short, &n_short, nullptr);
  const bool again = a2 == a;
  printf("short again against its first run: %s\n", again ? "IDENTICAL" : "DIFFER");
  ok &= again;
  for (void* p : ballast) cudaFree(p);
  printf("%s\n", ok ? "GPU FOLLOW OK" : "GPU FOLLOW FAIL");
  return ok ? 0 : 1;
}
#else
int main() {
  printf("GPU FOLLOW SKIPPED (no CUDA in this build)\n");
  return 0;
}
#endif
