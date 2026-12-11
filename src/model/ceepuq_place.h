// Placement of CEEPUQ routed experts: the node split of a layer's records, the exact byte size of every node slice
// before anything is allocated, and the HBM / DDR tier of each expert from a placement plan. Shared by the engine's
// loader, the planner and the tests, so the planner's bytes are the loader's bytes. Portable (no intrinsics).
//
// Tiers: a CEEPUQ expert lives in node memory (HBM) or in the DDR tier, where its node slices sit in the DDR node of
// each slice's node's socket (node memory on hosts without DDR) and are streamed by the node's own threads exactly as
// the HBM slices (moe_cpu.h). Which experts go to DDR is decided offline by routing frequency: the coldest (fewest
// selections per token on a calibration set) until every node fits, which minimises DDR selections per token. The plan
// file is the decision; the engine checks the fit again with the machine's real free memory (dsv4_fit.h) and moves
// more of a short node's coldest experts to the DDR tier by the same rule; it refuses to start only when the DDR has
// no room for them either.
#pragma once
#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace xeno {

// Node strip ranges [s[n], s[n + 1]) of a CEEPUQ layer's records: w1 / w3 rows at ring pairs split by the node weights
// w (empty: even; io/split.h panel_bound), w2 rows on moe_cpu_down's canonical 16-row panel split, which must give
// whole 128-row blocks per node (fatal otherwise: the summed output is un-rotated per block; dim 4096 over 1, 2, 4, 8
// nodes, 5120 also over 5).
void ceepuq_node_strips(int I, int dim, int nn, const std::vector<double>& w, std::vector<int>& s13, std::vector<int>& s2);

// w1 / w3 strip cuts s[0..nn] of one expert from its two records (file records, phase 0): at ring pairs, every node's
// share of the two records' tile bytes as close as the pairs allow to its share of the node weights w (empty: equal).
// Records with the same tile bytes in every ring pair (one rate over the rows) take `even` (ceepuq_node_strips) as is;
// per-region rates sorted by channel importance would otherwise put the high-rate rows, and with them the bytes and
// the decode work, on the first nodes.
void ceepuq_expert_strips(const uint8_t* rec1, const uint8_t* rec3, int nn, const std::vector<double>& w,
                       const std::vector<int>& even, int* s);

// Read-only map of a layer file (willneed: the whole file is read next; else only headers, offsets and kmaps). The
// destructor drops the file's page cache (each file is read once).
struct CeepuqFileMap {
  int fd = -1;
  const uint8_t* p = nullptr;
  size_t size = 0;
  CeepuqFileMap(const std::string& path, bool willneed);
  ~CeepuqFileMap();
  CeepuqFileMap(const CeepuqFileMap&) = delete;
  CeepuqFileMap& operator=(const CeepuqFileMap&) = delete;
};

// One layer file, validated and sized (pass 1 of the loader; only headers, offsets and kmaps are touched).
struct CeepuqLayerSizes {
  int l = 0, E = 0, nn = 0;
  std::string path;
  size_t fsize = 0;
  uint64_t seed = 0;
  std::vector<size_t> sz;     // [E][3][nn] slice bytes (0: no rows on the node / expert not replaced)
  std::vector<uint8_t> keep;  // [E] replaced by CEEPUQ
  std::vector<size_t> pad;    // [E][nn] bytes after the expert's records on node n (ceepuq_tier_pad; empty: none)
  std::vector<int> s13;       // [E][nn + 1] w1 / w3 strip cuts of each expert (ceepuq_expert_strips; the layer's even
                              // split for experts not replaced and modelled layers)
  std::vector<int> strips13(int e) const { return {s13.begin() + (size_t)e * (nn + 1), s13.begin() + (size_t)(e + 1) * (nn + 1)}; }
  // bytes expert e occupies on node n as placed (every slice 64 B-aligned, ceepuq::align_up; + its pad)
  size_t node_bytes(int e, int n) const;
  size_t node_pad(int e, int n) const { return pad.empty() ? 0 : pad[(size_t)e * nn + n]; }
};
// Spare DDR slots of a CEEPUQ tier size class with `members` of a node's `total` tiered experts (moe_tier.h
// MoeTier::classify): one, and `spare_slots` spread over the classes by their members.
inline int ceepuq_tier_spares(long members, long total, int spare_slots) { return 1 + (int)((long)spare_slots * members / total); }

// Padding for the CEEPUQ tiers (MoeTier: every slot of a size class holds the same bytes, so any member moves into any
// free slot of its class). A node whose experts come in at most `exact_classes` record sizes gets no padding (a class
// per record size). Otherwise (per-region rates, byte-balanced cuts) its experts' totals within a ratio form one class
// and each expert is padded to its class's largest; the ratio, from 1 (a class per total) to 1.05, is chosen per node
// for the fewest bytes of padding plus spare slots. Sets every layer's pad.
void ceepuq_tier_pad(std::vector<CeepuqLayerSizes>& layers, int nn, int spare_slots, int exact_classes);

// One layer file sized. keep: [E] experts to replace (empty: all); the file must match layer l, E experts, dim D,
// moe_inter I (fatal with the file's values otherwise), every record of a kept expert must be in bounds.
// s13: the layer's even / weighted w1 / w3 split (ceepuq_node_strips), w its node weights (ceepuq_expert_strips).
CeepuqLayerSizes ceepuq_layer_sizes(int l, const std::string& path, int E, int D, int I, const std::vector<int>& s13,
                              const std::vector<int>& s2, const std::vector<uint8_t>& keep,
                              const std::vector<double>& w = {});

// [E] 1: expert e has records in the layer file, 0: none (its offsets are 0: an expert kept exact by the quantisation
// recipe, which the pack holds in gpu.bin or as F4I in its node segments). Empty if the file does not exist. Header and
// offset table only.
std::vector<uint8_t> ceepuq_layer_records(const std::string& path);

// A modelled layer (planning before the layer files exist): every kept expert's three records with the tile rate `bpw`
// (bits per weight of the tiles; the recipe's budget, e.g. 2.70) spread over the 128×128 regions as half-bit rates
// K2 = floor(2·bpw) or one more, by error diffusion in (expert, matrix, region) order, and sized by the same
// slice_record as real records (header, kmap rows, row / column scales, kRecTail). Real records vary the rate per
// expert and region; at the same average rate the layer's total matches up to the kmap rounding, and every node gets
// the same strips.
CeepuqLayerSizes ceepuq_layer_sizes_model(int l, int E, int D, int I, const std::vector<int>& s13, const std::vector<int>& s2,
                                    const std::vector<uint8_t>& keep, double bpw);
// The same with one rate per expert (the allocation's K per expert before the layer files exist): rate[e]
// in [kMinK, kMaxK] bits per weight, 0 = the expert is not CEEPUQ (not kept). No error diffusion across experts.
CeepuqLayerSizes ceepuq_layer_sizes_model(int l, int E, int D, int I, const std::vector<int>& s13, const std::vector<int>& s2,
                                    const std::vector<double>& rate);

// Bytes of a CEEPUQ layer's bases in node memory: the hidden- and intermediate-side sign vectors (fp32 [D + I], one
// copy per node and layer, ceepuq::align_up'ed).
size_t ceepuq_basis_bytes(int D, int I);

// A placement plan: {"kind": "ceepuq_placement", "nodes": nn, "node_weights": [...], "ddr": ["l3.e17", ...], ...}. Only
// "ddr" and the runtime reserves drive the loader; the rest documents the decision (counts source, budgets, fit table).
struct CeepuqPlacement {
  std::string path;              // "" = no plan: every CEEPUQ expert in node memory
  int nodes = 0;
  std::vector<double> node_weights;
  std::set<std::pair<int, int>> ddr;  // (layer, expert)
  // the plan's runtime reserves (summary.runtime_gb / ddr_reserve_gb / chunk; may be absent): the engine adds them to
  // its fit table (dsv4_fit.h kFitRuntime, MemFit::ddr_reserve)
  std::vector<double> runtime;        // [node] bytes
  std::map<int, double> ddr_reserve;  // [DDR group] bytes
  int chunk = 0;                      // the prefill chunk the runtime reserve was measured for (0: not given)
  bool in_ddr(int l, int e) const { return ddr.count({l, e}) > 0; }
};
CeepuqPlacement ceepuq_placement_load(const std::string& path);
// The plan the engine uses: `opt` (Dsv4Options::ceepuq_plan), else <ceepuq_dir>/placement.json when it
// exists, else "" (no plan).
std::string ceepuq_placement_path(const std::string& opt, const std::string& ceepuq_dir);

}  // namespace xeno
