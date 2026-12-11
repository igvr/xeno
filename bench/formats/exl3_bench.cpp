// EXL3 CPU MoE throughput: exllamav3's own AVX-512 mul1 kernels (exllamav3_ext/cpu, upstream 896a4f1) driven through
// its forward_layer_raw (the path exllamav3's --moe_cpu_offload runs), on a layer of E random-code experts.
// Every call routes all T rows to the same top-k experts (one read of each expert per call); consecutive calls take
// disjoint expert groups, so with E * expert bytes >> LLC every call streams its weights from memory.
// Random trellis words: the mul1 decode has no data-dependent branch, so its cost does not depend on the codes
// (exllamav3's own exl3_moe_cpu_benchmark_tiers does the same).
#include <torch/extension.h>

#include "moe_mul1.h"
#include "moe_mul1_common.h"
#include "moe_mul1_pool.h"

#include <linux/perf_event.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

using namespace exl3_moe_cpu;

static int perf_fd() {
  perf_event_attr pa{};
  pa.type = PERF_TYPE_HARDWARE, pa.size = sizeof(pa), pa.config = PERF_COUNT_HW_CPU_CYCLES;
  pa.exclude_kernel = 1, pa.exclude_hv = 1, pa.inherit = 0;
  return (int)syscall(SYS_perf_event_open, &pa, 0, -1, -1, 0);
}
static uint64_t rd(int fd) {
  uint64_t v = 0;
  if (fd < 0 || read(fd, &v, 8) != 8) return 0;
  return v;
}

// returns {median s/call, min s/call, median core cycles/call (caller thread; meaningful at threads = 1),
//          weights/call, bytes/call}
std::vector<double> exl3_bench(std::string tier, int64_t threads, int64_t H, int64_t I, double K, int64_t E,
                               int64_t topk, int64_t T, int64_t iters) {
  Isa isa;
  TORCH_CHECK(parse_isa_name(tier, isa), "bad tier");
  TORCH_CHECK(tier_is_allowed(isa), "tier not allowed on this CPU");
  g_isa = isa;
  int bits = (int)std::floor(K);
  const bool hb = std::fabs(K - (bits + 0.5)) < 1e-6;
  const TierDesc& td = tier_desc(isa);
  const int grp = td.swizzle_group(K, g_fractional_swizzle);
  const int ps = tile_u16(bits, hb);
  const size_t mat_u16 = (size_t)(H / 16) * (I / 16) * ps;
  const size_t exp_u16 = 3 * mat_u16;
  const size_t total = (size_t)E * exp_u16;
  uint16_t* buf = (uint16_t*)aligned_alloc(64, ((total * 2 + 4095) / 4096) * 4096);
  {
    uint64_t s = 0x9e3779b97f4a7c15ull;
    uint64_t* p = (uint64_t*)buf;
    for (size_t i = 0; i < total / 4; ++i) {
      s ^= s >> 12, s ^= s << 25, s ^= s >> 27;
      p[i] = s * 2685821657736338717ull;
    }
  }
  std::vector<at::Half> suh_h(H), svh_h(H), suh_i(I), svh_i(I);
  for (int i = 0; i < H; ++i) suh_h[i] = (at::Half)((i & 1) ? -0.015f : 0.015f), svh_h[i] = (at::Half)((i & 1) ? -1.f : 1.f);
  for (int i = 0; i < I; ++i) suh_i[i] = (at::Half)((i & 1) ? -0.015f : 0.015f), svh_i[i] = (at::Half)((i & 1) ? -1.f : 1.f);
  MoeCpuLayer L;
  L.num_experts = (int)E, L.hidden_size = (int)H, L.interm_size = (int)I, L.activation = 0, L.act_limit = 0,
  L.act_limit2 = 0;
  L.gates.resize(E), L.ups.resize(E), L.downs.resize(E);
  const int swz = grp ? 1 : 0;
  for (int e = 0; e < E; ++e) {
    const uint16_t* b = buf + (size_t)e * exp_u16;
    L.gates[e] = {b, suh_h.data(), svh_i.data(), nullptr, (int)H, (int)I, bits, hb ? 1 : 0, swz};
    L.ups[e] = {b + mat_u16, suh_h.data(), svh_i.data(), nullptr, (int)H, (int)I, bits, hb ? 1 : 0, swz};
    L.downs[e] = {b + 2 * mat_u16, suh_i.data(), svh_h.data(), nullptr, (int)I, (int)H, bits, hb ? 1 : 0, swz};
  }
  std::vector<at::Half> x((size_t)T * H);
  std::mt19937 rng(1);
  std::uniform_real_distribution<float> ud(-1.f, 1.f);
  for (auto& v : x) v = (at::Half)ud(rng);
  std::vector<at::Half> w((size_t)T * topk, (at::Half)(1.f / topk));
  const int nsets = (int)(E / topk);
  std::vector<std::vector<int32_t>> sel(nsets, std::vector<int32_t>((size_t)T * topk));
  for (int s = 0; s < nsets; ++s)
    for (int r = 0; r < T; ++r)
      for (int j = 0; j < topk; ++j) sel[s][(size_t)r * topk + j] = s * (int)topk + j;
  std::vector<float> out((size_t)T * H);
  int cur = 0;
  for (int i = 0; i < 2 * nsets + 8; ++i)
    forward_layer_raw(&L, x.data(), sel[cur++ % nsets].data(), w.data(), out.data(), (int)T, (int)topk, (int)threads,
                      false);
  const int fd = perf_fd();
  std::vector<double> ts, cs;
  for (int it = 0; it < iters; ++it) {
    const uint64_t c0 = rd(fd);
    const auto t0 = std::chrono::steady_clock::now();
    forward_layer_raw(&L, x.data(), sel[cur++ % nsets].data(), w.data(), out.data(), (int)T, (int)topk, (int)threads,
                      false);
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    ts.push_back(dt), cs.push_back((double)(rd(fd) - c0));
  }
  if (fd >= 0) close(fd);
  free(buf);
  std::sort(ts.begin(), ts.end()), std::sort(cs.begin(), cs.end());
  const double wpc = (double)topk * 3 * H * I;
  return {ts[ts.size() / 2], ts[0], cs[cs.size() / 2], wpc, (double)topk * exp_u16 * 2};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("bench", &exl3_bench);
  m.def("tiers", &exl3_moe_cpu_supported_tiers);
  m.def("benchmark_tiers", &exl3_moe_cpu_benchmark_tiers);  // exllamav3's own tier pick (H, I, K)
}
