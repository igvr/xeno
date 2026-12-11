// The flags the tests take beside their own arguments (tests/CMakeLists.txt): the machine shape, the large-M GEMM
// threshold and the model's options and test hooks. take_test_flags removes them from argv wherever they stand and
// applies the process-wide ones at once (call it first in main, before anything builds the topology); apply() puts
// the rest into the options the test builds its model or engine with.
//   --threads N  --nodes LIST                         platform TopologyOptions (configure_topology)
//   --amx-min-m M                                     set_amx_min_m (1000000: GEMVs only)
//   --gpu-experts SPEC  --o-share N                   Dsv4Options::gpu_experts / o_share
//   --gpu-attn -1|0|1  --no-row-windows  --row-window-min-rows N  --no-par-select  --gpu-row-invariant
//   --pipe-min-rows N                                 Dsv4Options::Hooks
//   --checksum  --no-cuda-graphs                      Dsv4Options::checksum / cuda_graphs
#pragma once
#include <cstdlib>
#include <cstring>
#include <string>

#include "core/check.h"
#include "kernels/cpu/gemv.h"
#include "model/dsv4_options.h"
#include "platform/numa.h"
#include "runtime/engine.h"

namespace xeno {

struct TestFlags {
  std::string gpu_experts;  // "": the options' own
  int o_share = -1;         // < 0: the options' own
  bool checksum = false, no_cuda_graphs = false;
  Dsv4Options::Hooks hooks;

  void apply(Dsv4Options& o) const {
    if (!gpu_experts.empty()) o.gpu_experts = gpu_experts;
    if (o_share >= 0) o.o_share = o_share;
    o.checksum |= checksum;
    o.cuda_graphs &= !no_cuda_graphs;
    o.hooks = hooks;
  }
  void apply(EngineOptions& o) const {
    if (!gpu_experts.empty()) o.gpu_experts = gpu_experts;
    if (o_share >= 0) o.o_share = o_share;
    o.checksum |= checksum;
    o.cuda_graphs &= !no_cuda_graphs;
    o.hooks = hooks;
  }
};

inline TestFlags take_test_flags(int& argc, char** argv) {
  TestFlags f;
  TopologyOptions topo;
  int out = 1;
  for (int i = 1; i < argc; ++i) {
    const char* a = argv[i];
    auto value = [&]() -> const char* {
      XENO_CHECK(i + 1 < argc, "{} needs a value", a);
      return argv[++i];
    };
    if (!strcmp(a, "--threads"))
      topo.threads = atoi(value());
    else if (!strcmp(a, "--nodes"))
      topo.nodes = value();
    else if (!strcmp(a, "--amx-min-m"))
      set_amx_min_m(atoi(value()));
    else if (!strcmp(a, "--gpu-experts"))
      f.gpu_experts = value();
    else if (!strcmp(a, "--o-share"))
      f.o_share = atoi(value());
    else if (!strcmp(a, "--gpu-attn"))
      f.hooks.gpu_attn = atoi(value());
    else if (!strcmp(a, "--no-row-windows"))
      f.hooks.row_windows = false;
    else if (!strcmp(a, "--row-window-min-rows"))
      f.hooks.row_window_min_rows = atoi(value());
    else if (!strcmp(a, "--no-par-select"))
      f.hooks.par_select = false;
    else if (!strcmp(a, "--gpu-row-invariant"))
      f.hooks.gpu_row_invariant = true;
    else if (!strcmp(a, "--pipe-min-rows"))
      f.hooks.pipe_min_rows = atoi(value());
    else if (!strcmp(a, "--checksum"))
      f.checksum = true;
    else if (!strcmp(a, "--no-cuda-graphs"))
      f.no_cuda_graphs = true;
    else
      argv[out++] = argv[i];
  }
  argc = out;
  argv[argc] = nullptr;
  configure_topology(topo);
  return f;
}

}  // namespace xeno
