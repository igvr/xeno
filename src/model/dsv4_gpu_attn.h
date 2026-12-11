// The main layers' attention sub-layer on the GPU (kernels/cuda/gpu_attn.h): the GPU holds the projections and the KV
// state, the CPUs' hc_pre hands it the input rows and their hc_post reads the output rows. Around a call:
//  * the o share: the CPUs compute the last few o groups of a decode / verify step's output projections from the o
//    rows the call hands over first, the GPU the others at the same time;
//  * route ahead: while the GPU computes, the FFN's routing is predicted from its input without the attention's output
//    and every worker reads its pieces of the predicted experts into its cache. Reads only: no result changes.
#pragma once
#include "model/dsv4_parts.h"

namespace xeno {

struct GpuAttnSide {
  // Prefill forwards of fewer rows run as one chunk, not a pipelined pair (unless they exceed max_chunk): one chunk is
  // faster up to ~1000 rows, the pipelined pair at 2048.
  static constexpr int kPipeMinRows = 1024;
  std::unique_ptr<GpuAttn> dev;
  std::unique_ptr<std::atomic<uint64_t>[]> cnt;  // [tid] the calls the worker has waited for
  bool want = false;                             // decided at load, before the device exists
  // Prefill pipeline: a forward of up to 2 x max_chunk rows runs as two micro-chunks whose layers interleave — the
  // GPU's attention of one under the CPUs' FFN of the other. Each has its own residual streams (HcStreams::sock2).
  bool pipe = false;
  bool chain = false;  // a decode / verify step in one batch: layer l + 1's rows are layer l's (calls launched ahead)
  std::vector<int32_t> topk_sel, topk_nsel;  // a call's selections for the on_topk hook alone
  // Device memory the experts leave: the step graphs' reserve and the conversations' context memory — the amount
  // asked for, else at least one conversation of 64k positions
  size_t ctx_want = 0;
  size_t rep_ctx = ~size_t(0), rep_graphs = 0;  // the context memory and step graphs gpu_report last logged
};

// The o groups the CPUs compute of a GPU attention call. Decode / verify steps of a pack with per-group wo_a node
// slices (xeno-gguf --o-split): the last `cpu` groups' wo_a and their part of wo_b on the CPUs' kernels (one count for
// every step size: a row's result must not depend on its step's). A pack with the matrices in the device's file only
// (Dsv4Options::o_share): node copies of the device's own panels, the CPUs repeating the device's sums bit for bit
// (o_dev_part), in one-row steps only (a step of more rows is bound by the CPUs' experts).
struct OShareState {
  static constexpr int kDevRows = 1;
  int cpu = 0;         // groups the CPUs compute (0: none)
  int n = 0;           // Dsv4Options::o_share
  bool dev = false;    // the device's panels, the device's sums
  int dev_splits = 0;  // the splits of wo_b's K that are the CPUs' columns
  size_t dev_xn = 0;   // a thread's row in fp32 (NodeScratch::o_cg): a group's o row, or the CPUs' columns of wo_b's
  // the copies' bytes per node while the fit check counts them (o_share_fit), before they exist
  std::vector<double> plan;
  uint16_t* obuf[2] = {nullptr, nullptr};  // the o rows a call hands over, per decode buffer set
  float* cpart = nullptr;                  // the CPUs' partial output rows [kDecodeMaxT][dim]
};

// a worker's static share of the node's panels: of the CPU groups' wo_a (in group order) and of wo_b (static, so the
// worker reads its panels while it waits for the o rows and adds the rows it computed)
struct OShareSplit {
  int a0, a1, b0, b1;
};

// Route ahead: decode steps in one batch of at most kRouteAheadRows rows predict at least kRouteAhead experts per row
// (at most kRpTop) from rmsnorm(a) for the real rmsnorm(a + b * out) (a and b known before the GPU answers), in the
// second decode buffer set; the step's dataflow then gives a thread the pieces it read first (moe_cpu.h MoeFlow).
constexpr int kRouteAhead = 6, kRouteAheadRows = 7, kRpTop = 12;

// a waiting worker's ranges to read
struct alignas(64) AheadReads {
  MoeRange r[256];
  int n = 0, i = 0;
  size_t off = 0;
};

// A waiting thread's next 16 lines of ranges r[i .. n), from byte off of r[i] (false: none left), loaded, not hinted:
// a core drops the hints it has no fill buffer for, while the list would count them as read, and a thread with little
// time to wait has to find in its cache what the list passed over (with hints, every layer of a 2 .. 6 row step took
// 4 .. 7 us longer).
inline bool read_step(const MoeRange* r, int n, int& i, size_t& off) {
  if (i >= n) return false;
  const size_t nb = std::min<size_t>(r[i].n - off, 16 * 64);
  for (size_t o = 0; o < nb; o += 64) (void)*(const volatile uint8_t*)(r[i].p + off + o);
  if ((off += nb) >= r[i].n) ++i, off = 0;
  return true;
}
inline bool ahead_step(AheadReads* ap) { return ap && read_step(ap->r, ap->n, ap->i, ap->off); }

struct RouteAhead {
  float* gate = nullptr;       // [kDecodeMaxT][n_experts] the predicted gate rows
  std::vector<AheadReads> pf;  // [worker]
};

}  // namespace xeno
