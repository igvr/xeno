// Experts on the GPU (kernels/cuda/gpu_moe.h), computed beside the CPUs' experts:
//  * resident: the pack's GPU segment and a GPU spec's picks (setup_gpu), plus the routed experts that follow the
//    prompts' routing into free device memory (GpuFollow);
//  * streamed in prefill: per layer and chunk the routed experts with the most tokens are computed on the GPU from
//    their node slices (CEEPUQ / F4I exactly, GGUF from their panels); every node makes the same choice from its
//    identical routing and the CPUs' expert lists leave them out.
#pragma once
#include "model/dsv4_parts.h"

namespace xeno {

using HostSlices = std::vector<std::pair<const uint8_t*, size_t>>;

struct GpuExperts {
  // decode steps: bytes of the next layer's attention matrices the GPU reads into its L2 behind the FFN's GPU experts
  static constexpr size_t kAttnPreloadBytes = size_t(64) << 20;
  // prefill streaming: at most kExactStream CEEPUQ / F4I experts of at least kExactStreamMin tokens per layer and
  // chunk (past about 6 the GPU is the wait); GGUF experts: kGgufStream of at least kGgufStreamMin tokens (bf16 tensor
  // cores: not bit-identical to the CPU)
  static constexpr long kExactStream = 6, kExactStreamMin = 64;
  static constexpr long kGgufStream = 18, kGgufStreamMin = 32;
  // The streamed experts' node slices are pinned for the copies a few at a time (the driver takes ~12 MB per GB pinned
  // of the calling thread's nodes, outside the fit): the kPinMax experts with the most heat (their prefill tokens in
  // the picks they would have; halved at every choice), chosen again after each prefill. An expert is streamed only
  // while the slices it has now are the ones pinned (a tier move gives it others).
  static constexpr int kPinMax = 512;

  std::unique_ptr<GpuMoe> moe;
  std::vector<std::vector<uint8_t>> on;   // [layer][slot] resident
  std::vector<std::vector<uint8_t>> dyn;  // [layer][expert] resident by following (uploaded from the nodes' slices)
  bool job = false;                       // the current MoE sub-layer has a GPU job in flight (node 0's routing thread)
  std::atomic<int> tail_layer{-1};        // the layer whose matrices follow the current FFN's GPU experts (-1: none)
  void* res[2] = {nullptr, nullptr};      // the GPU's result rows, one copy per socket ([1]: GpuMoe::add_mirror)
  size_t res_map[2] = {0, 0};
  std::vector<int> node_sock;  // [node] index of its socket's copy
  // the streamed CEEPUQ / F4I experts' down outputs (GpuMoe::set_exact_rows): T_max rows on the first socket's nodes,
  // and the sequence number of the submit that writes them (node 0's routing thread, before the MoE barriers)
  float* xrows = nullptr;
  size_t xrows_map = 0;
  std::atomic<unsigned> xrows_seq{0};
  // a submit's lists (node 0's routing thread): token, slot, weight per (token, expert) pair; the streamed experts
  std::vector<int32_t> tok, slot;
  std::vector<float> wt;
  std::vector<GpuMoe::StreamExpert> sx;
  bool panel_stream = false;                 // prefill streams GGUF experts from their panels (setup_gpu_panel_stream)
  bool exact_stream = false;                 // prefill streams CEEPUQ / F4I experts (setup_gpu_ceepuq)
  std::vector<std::vector<uint8_t>> pin;     // [layer][expert] its slices are pinned
  std::vector<std::vector<float>> pin_heat;  // [layer][expert]
  std::vector<std::vector<HostSlices>> pin_s;  // the slices pinned
  std::vector<std::vector<HostSlices>> pin_r;  // the ranges pinned for them (merged)
  int pin_n = 0;
  long picks = 0, picks_pinned = 0;  // a prefill's stream picks (wanted, pinned): the pin set's hit rate
};

// The current conversation's following of the GPU's routed experts (ConvState holds the others'). After a prefill
// the routed experts with the most (token, expert) pairs in the conversation's prefills, as many as the device memory
// takes, are the GPU's; the choice is a function of the conversation's prompts alone. A decode / verify step's routing
// counts once its rows are known to stay (the next forward, after a rollback), and the set is chosen again at fixed
// numbers of generated tokens (128, 256, 512, ...; step_limit ends a step there).
struct FollowConv {
  std::vector<std::vector<uint32_t>> heat;  // [layer][expert] (token, expert) pairs of the prefills
  std::vector<int32_t> pend;                // [layer][kPendRows][kPendA] the last step's routing
  int pend_T = 0, pend_keep = 0;
  int64_t n = 0, next = 0;  // generated tokens since the prefill; the next choice (0: none)
  bool fresh = true;        // no choice yet in this conversation
};

struct GpuFollow : FollowConv {
  static constexpr uint32_t kGen = 16;  // a generated row counts as this many prompt rows
  static constexpr double kSwap = 1.5;  // an expert takes a resident's place when its share is kSwap times larger
  static constexpr int kPendA = 8;      // routed experts per row at most
  static constexpr int kPendRows = 2 * kDecodeMaxT;  // a step's rows at most (a group step: two row batches)
  // where the running forward's MoE writes its decode rows' routing, laid out as `pend`: pend_rows rows, the second
  // row batch's from pend_r1 (null: not recorded). forward_multi records into pend_multi, then gives each
  // conversation its own rows.
  int32_t* pend_dst = nullptr;
  int pend_rows = 0, pend_r1 = 0;
  std::vector<int32_t> pend_multi;
  // device bytes the followed experts and the conversations' context memory have together (set at the first
  // choice): context chunks no conversation needs before the next choice are lent to the experts
  // (GpuAttn::context_hold), which leave when a conversation grows into them (reserve)
  size_t cap = 0;
  mutable size_t gran = 0;  // the device's allocation unit (asked once)
};

struct FollowCand {
  double heat;  // the expert's share of its layer's pairs (the layers see different numbers of rows)
  int l, e;
};

}  // namespace xeno
