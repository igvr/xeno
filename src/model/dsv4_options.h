// Dsv4Options: what a DeepSeek-V4.1 model is loaded with (model/dsv4.h Dsv4Model). The engine's EngineOptions carry
// the debug aids and test hooks through to it.
#pragma once
#include <cstddef>
#include <string>

namespace xeno {

struct Dsv4Options {
  // Positions a conversation can reach. CPU attention: KV caches are sized for it in node memory (<= 0: the largest
  // that fits). GPU attention: address space only (<= 0: the model's limit); memory is taken as conversations grow
  // (gpu_context_bytes, reserve()).
  int max_seq = 65536;
  int max_chunk = 256;  // max tokens per forward call (prefill chunk)
  // APPROXIMATE prefill (the decoder row windows): > 0 = a prefill of more new tokens runs the layers after the last
  // kv source on its last N rows only, their windows cut there; 0 = exact (Dsv4Model::set_prefill_keep changes it)
  int prefill_keep = 0;
  bool fp32_logits_all = false;
  int layer_lo = 0, layer_hi = -1;  // run a sub-range (validation packs)
  bool skip_head = false;
  bool drafter = true;  // load + use the DSpark drafter if the pack has it
  // The pack's own routed experts may move between node memory and the DDR tier by use (a pack that holds them in
  // both: xeno-gguf). They move inside the pack's segments, so only when this model is the Pack's one user — the
  // engine's case; a second model on the same Pack would read slots the first has overwritten.
  bool pack_tiers = false;
  // The CEEPUQ routed experts move between node memory and the DDR tier by use (MoeTier); false: each stays where the
  // placement plan put it (no spare slots are allocated).
  bool ceepuq_tiers = true;
  // GPU-resident MoE experts (computed on the GPU concurrently with the CPU experts):
  //   ""                       none
  //   "shared"                 every main-layer shared expert
  //   "shared+hot:<calib.json>:<N>"  shared experts + the N most frequently routed experts of a calibration run
  //   "plan:<plan.json>"       the "gpu" list of a placement plan ("l<L>.e<E>" / "l<L>.shared")
  std::string gpu_experts;
  // CEEPUQ routed experts: the layer files L<l>.ceepuq (the CEEPUQ encoder, a separate project) in ceepuq_dir replace
  // the routed experts of those main layers on the CPU (WFmt::CEEPUQ node slices in node memory, the CEEPUQ GEMMs of
  // model/moe_cpu.h); ceepuq_tables: the tables file they were encoded with (required); ceepuq_layers: "" = every layer
  // of the range with a file, else a list like "3,5-9" (each must have one). The shared experts and the DSpark drafter
  // keep the pack's formats; experts only in the pack's GPU segment keep it. The pack's own node copies of the replaced
  // experts are never loaded when the Pack is built with dsv4_ceepuq_pack_skip (the engine does); without it they stay
  // resident under --load direct (logged).
  std::string ceepuq_dir, ceepuq_tables, ceepuq_layers;
  // CEEPUQ placement plan (model/ceepuq_place.h, made by the placement planner from routing counts): its "ddr" experts
  // go to the DDR tier (the DDR node of each slice's node's socket), the rest to node memory. "": <ceepuq_dir>/
  // placement.json when it exists, else every CEEPUQ expert in node memory. The load checks the whole model's fit
  // (model/dsv4_fit.h) against the free node / DDR memory before placing the experts: fatal, with the table, when it
  // does not hold.
  std::string ceepuq_plan;
  // Where the CEEPUQ experts' tiers are kept across restarts (model/moe_tier.h MoeTier): the engine moves experts
  // between node memory and the DDR tier as a conversation uses them, and a restart should not go back to the plan's
  // guess. "" = not kept (tests, benches: every process starts from the plan), "auto" = <the plan's path>.tiers, else
  // a path ("0" / "off" = not kept). Read at load — the file's residency replaces the plan's "ddr" list when it fits
  // it (same plan, the same number of DDR experts per record size) — and written at exit and at most once a minute
  // at the end of a request.
  std::string tier_state;
  // Engram metadata (the tokenizer's compressed token map + the hash multipliers, from the checkpoint's engram.py);
  // "" = <pack>/engram_meta.bin. Required when an Engram layer is in the range.
  std::string engram_meta;
  // rows per Engram table kept in a direct-mapped DDR cache (a power of two, 0 = none; 2^16 = 16.5 MiB per table)
  size_t engram_cache_rows = size_t(1) << 16;
  // Accounting only (a dry-run pack's memory table on a host that is not the target): the fit check warns instead of
  // failing; with ceepuq_layers (and no ceepuq_dir) those layers' routed experts count as CEEPUQ-replaced without layer
  // files — the Pack built with dsv4_ceepuq_pack_skip for them, the CEEPUQ activation buffers allocated, no CEEPUQ
  // slices placed, no KV caches allocated (counted). forward() refuses such a model.
  bool accounting = false;
  // GPU attention: the device memory the conversations' KV state may take together (kernels/cuda/gpu_attn.h "context
  // memory": 890 B per position, mapped as a conversation grows, returned when it is reset). 0 = all that is left once
  // the attention weights and every GPU expert of the pack are resident, less the step graphs' reserve. The model
  // holds kConversations conversations (set_conv); none has a size of its own.
  size_t gpu_context_bytes = 0;
  // GPU attention of a pack whose attention matrices are in gpu.bin only (FP8): the CPUs compute the last o_share
  // groups of a one-row step's output projections, from copies on the nodes (about 1.2 MB per group, node and layer)
  // and with the device's own sums: the output is the same bits with and without. 0: none. (A pack with node slices of
  // its own, xeno-gguf --o-split, shares in every step, with the CPUs' kernels.)
  int o_share = 0;

  // Debug aids (the tools' Debug options)
  // a hash of every forward's last residual rows and of the drafter's window rings, printed to stderr at reset and
  // exit: the bit-identity check of an A/B (--checksum)
  bool checksum = false;
  // false: the GPU's decode / verify steps launch their kernels one by one instead of as CUDA graphs, so nsys / ncu
  // see each launch (--no-cuda-graphs)
  bool cuda_graphs = true;

  // Test hooks: switches that force the path a test compares against. Serving leaves them at their defaults.
  struct Hooks {
    // main layers' attention on the GPU: -1 = for a pack with the attention weights in gpu.bin, 0 = never (CPU
    // attention from the mapped file), 1 = also for other packs. Read at load.
    int gpu_attn = -1;
    // decoder row windows (dsv4_row_windows.h): the layers after the last kv source run only the rows a prefill's end
    // needs (exact); false = every row through every layer, the tests' reference. May change between forwards.
    bool row_windows = true;
    // row-plan batches are widened to this many rows to stay on the prefill kernels (1: no widening; the decode-path
    // tests). May change between forwards.
    int row_window_min_rows = 32;
    // CPU attention: decode / verify steps take the split path; false = the prefill's row path (other rounding; the
    // chunking tests). Read at load.
    bool par_select = true;
    // GPU attention: calls of more than kDecodeMaxT rows run as windows of the step kernels (GpuAttn::Config::
    // row_invariant), so a row's result does not depend on how the prompt was cut into calls. Read at load.
    bool gpu_row_invariant = false;
    // GPU-attention prefill pipeline: forwards of at least this many rows run as a pipelined pair (0: the tuned
    // GpuAttnSide::kPipeMinRows; tests pass small values to pipeline small chunks). May change between forwards.
    int pipe_min_rows = 0;
    std::string describe() const;  // the hooks not at their defaults, "" when none
  } hooks;
};

}  // namespace xeno
