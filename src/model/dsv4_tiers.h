// The adaptive tiers of the routed experts (moe_cpu.h MoeTier, one per node): CEEPUQ experts, or the pack's own when it
// holds them in both node memory and DDR, move between the two by use. Every node takes the same decisions.
// The residency survives a restart (Dsv4Options::tier_state): the file names the plan it belongs to (path, a hash of
// its "ddr" list), the experts in the DDR tier and every used expert's decayed use count (ln, relative to the moment
// of the save). It replaces the plan's "ddr" list at the next load when it fits it — same plan, known experts, and per
// record size class as many DDR experts as the plan has. It is saved normalised to the plan: the node-memory slots
// free at the save, and as many as this load's fit shed from the class, go to the hottest DDR experts of their class.
#pragma once
#include "model/dsv4_parts.h"

namespace xeno {

struct ExpertTiers {
  static constexpr int kSpare = MoeTier::kSpare;  // free DDR slots the swaps go through (MoeTier::classify)
  static constexpr double kHalf = 64.0;           // half-life of the experts' use counts, tokens
  static constexpr int kDemoteMax = 1;            // demotions per class in a step without DDR reads
  // [node]; built after place_ceepuq, declared after the layers (its entries point at their ColLinears)
  std::vector<std::unique_ptr<MoeTier>> node;
  bool pack_tiered = false;   // the pack's routed experts are in both tiers and no layer is CEEPUQ
  bool ceepuq_option = true;  // Dsv4Options::ceepuq_tiers
  std::string state_path;     // "" = not kept
  std::map<std::pair<int, int>, double> state_key;  // a loaded state's use counts (applied by build_tiers)
  uint64_t saved_hash = 0, plan_hash = 0;
  double saved_at = 0;
  bool state_loaded = false;
  mutable std::map<std::array<size_t, 3>, std::array<size_t, 3>> sig0;  // node 0's record sizes -> size class
  static uint64_t ddr_list_hash(const std::set<std::pair<int, int>>& ddr) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (const auto& [l, e] : ddr) h = (h ^ (uint64_t)((uint64_t)l << 20 | (uint64_t)e)) * 0x100000001b3ull;
    return h;
  }
};

}  // namespace xeno
