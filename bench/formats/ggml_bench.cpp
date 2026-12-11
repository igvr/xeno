// GGUF CPU MoE throughput: llama.cpp's ggml-cpu kernels (libggml of /home/i/llama.cpp, GGML_NATIVE build), the MoE FFN
// exactly as llama.cpp builds it: mul_mat_id(gate), mul_mat_id(up), swiglu, mul_mat_id(down), routing weights.
// Weights in the CPU_REPACK extra buffer (llama.cpp's default for CPU weights: Q2_K / Q4_K take their repacked 8x8
// kernels) or the plain CPU buffer. Every call routes all T rows to the same top-k experts; consecutive calls take
// disjoint expert groups. Codes: one expert quantized from Gaussian weights (imatrix of ones where the type needs one),
// copied to every expert.
//   ggml_bench <type> <threads> <H> <I> <E> <topk> <T> <iters> <repack 0|1>
#include <linux/perf_event.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

static int perf_fd() {
  perf_event_attr pa{};
  pa.type = PERF_TYPE_HARDWARE, pa.size = sizeof(pa), pa.config = PERF_COUNT_HW_CPU_CYCLES;
  pa.exclude_kernel = 1, pa.exclude_hv = 1;
  return (int)syscall(SYS_perf_event_open, &pa, 0, -1, -1, 0);
}
static uint64_t rd(int fd) {
  uint64_t v = 0;
  if (fd < 0 || read(fd, &v, 8) != 8) return 0;
  return v;
}

int main(int argc, char** argv) {
  if (argc < 10) return fprintf(stderr, "usage: ggml_bench type threads H I E topk T iters repack\n"), 2;
  const std::string tname = argv[1];
  const int threads = atoi(argv[2]), H = atoi(argv[3]), I = atoi(argv[4]), E = atoi(argv[5]), topk = atoi(argv[6]),
            T = atoi(argv[7]), iters = atoi(argv[8]), repack = atoi(argv[9]);
  ggml_type type = GGML_TYPE_COUNT;
  for (int t = 0; t < GGML_TYPE_COUNT; ++t)
    if (ggml_type_name((ggml_type)t) && tname == ggml_type_name((ggml_type)t)) type = (ggml_type)t;
  if (type == GGML_TYPE_COUNT) return fprintf(stderr, "bad type\n"), 2;
  ggml_cpu_init();
  ggml_backend_t be = ggml_backend_cpu_init();
  ggml_backend_cpu_set_n_threads(be, threads);
  ggml_backend_dev_t dev = ggml_backend_get_device(be);
  ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
  auto get_extra = (ggml_backend_dev_get_extra_bufts_t)ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
  ggml_backend_buffer_type_t wbuft = ggml_backend_cpu_buffer_type();
  if (repack && get_extra)
    for (ggml_backend_buffer_type_t* b = get_extra(dev); b && *b; ++b)
      if (std::string(ggml_backend_buft_name(*b)) == "CPU_REPACK") wbuft = *b;
  // ---- weights
  ggml_init_params wp = {ggml_tensor_overhead() * 8, nullptr, true};
  ggml_context* cw = ggml_init(wp);
  ggml_tensor* wg = ggml_new_tensor_3d(cw, type, H, I, E);
  ggml_tensor* wu = ggml_new_tensor_3d(cw, type, H, I, E);
  ggml_tensor* wd = ggml_new_tensor_3d(cw, type, I, H, E);
  ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors_from_buft(cw, wbuft);
  ggml_backend_buffer_set_usage(bw, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  std::mt19937 rng(1);
  std::normal_distribution<float> nd;
  std::vector<float> imat(std::max(H, I), 1.f);
  for (ggml_tensor* t : {wg, wu, wd}) {
    const int k = (int)t->ne[0], n = (int)t->ne[1];
    std::vector<float> f((size_t)k * n);
    for (auto& v : f) v = nd(rng) * 0.02f;
    const size_t eb = t->nb[2];
    std::vector<uint8_t> q(eb * E);
    ggml_quantize_chunk(type, f.data(), q.data(), 0, n, k, ggml_quantize_requires_imatrix(type) ? imat.data() : nullptr);
    for (int e = 1; e < E; ++e) memcpy(q.data() + eb * e, q.data(), eb);
    ggml_backend_tensor_set(t, q.data(), 0, q.size());
  }
  // ---- inputs
  ggml_init_params ip = {ggml_tensor_overhead() * 8, nullptr, true};
  ggml_context* ci = ggml_init(ip);
  ggml_tensor* x = ggml_new_tensor_3d(ci, GGML_TYPE_F32, H, 1, T);
  ggml_tensor* ids = ggml_new_tensor_2d(ci, GGML_TYPE_I32, topk, T);
  ggml_tensor* wts = ggml_new_tensor_3d(ci, GGML_TYPE_F32, 1, topk, T);
  ggml_backend_buffer_t bi = ggml_backend_alloc_ctx_tensors(ci, be);
  {
    std::vector<float> xv((size_t)H * T), wv((size_t)topk * T, 1.f / topk);
    for (auto& v : xv) v = nd(rng);
    ggml_backend_tensor_set(x, xv.data(), 0, xv.size() * 4);
    ggml_backend_tensor_set(wts, wv.data(), 0, wv.size() * 4);
  }
  // ---- graph: llama.cpp's build_moe_ffn (swiglu, weights after down)
  ggml_init_params gp = {ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true};
  ggml_context* cg = ggml_init(gp);
  ggml_tensor* g = ggml_mul_mat_id(cg, wg, x, ids);
  ggml_tensor* u = ggml_mul_mat_id(cg, wu, x, ids);
  ggml_tensor* a = ggml_swiglu_split(cg, g, u);
  ggml_tensor* d = ggml_mul_mat_id(cg, wd, a, ids);
  ggml_tensor* o = ggml_mul(cg, d, wts);
  ggml_cgraph* gf = ggml_new_graph(cg);
  ggml_build_forward_expand(gf, o);
  ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
  if (!ggml_gallocr_alloc_graph(ga, gf)) return fprintf(stderr, "alloc failed\n"), 1;
  const int nsets = E / topk;
  std::vector<std::vector<int32_t>> sel(nsets, std::vector<int32_t>((size_t)topk * T));
  for (int s = 0; s < nsets; ++s)
    for (int r = 0; r < T; ++r)
      for (int j = 0; j < topk; ++j) sel[s][(size_t)r * topk + j] = s * topk + j;
  int cur = 0;
  auto run = [&] {
    ggml_backend_tensor_set(ids, sel[cur++ % nsets].data(), 0, (size_t)topk * T * 4);
    ggml_backend_graph_compute(be, gf);
  };
  for (int i = 0; i < 2 * nsets + 8; ++i) run();
  const int fd = perf_fd();
  std::vector<double> ts, cs;
  for (int it = 0; it < iters; ++it) {
    const uint64_t c0 = rd(fd);
    const auto t0 = std::chrono::steady_clock::now();
    run();
    ts.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    cs.push_back((double)(rd(fd) - c0));
  }
  std::sort(ts.begin(), ts.end()), std::sort(cs.begin(), cs.end());
  const double wpc = (double)topk * 3 * H * I, med = ts[ts.size() / 2];
  const double bytes = (double)topk * (wg->nb[2] + wu->nb[2] + wd->nb[2]);
  printf("{\"fmt\": \"gguf-%s%s\", \"threads\": %d, \"H\": %d, \"I\": %d, \"bpw\": %.4f, \"E\": %d, \"topk\": %d, "
         "\"T\": %d, \"us\": %.3f, \"us_min\": %.3f, \"cyc_per_w\": %.5f, \"gbps\": %.3f, \"gw_s\": %.3f, \"buft\": \"%s\"}\n",
         tname.c_str(), repack ? "-repack" : "", threads, H, I, bytes * 8 / wpc, E, topk, T, med * 1e6, ts[0] * 1e6,
         cs[cs.size() / 2] / wpc, bytes / med / 1e9, wpc / med / 1e9, ggml_backend_buft_name(wbuft));
  return 0;
}
