// Memory fit of DeepSeek-V4.1-Flash on the target: where every byte of a loaded model lives — per node the node
// memory (HBM in flat mode) by kind (attention, shared experts, router, the pack's routed experts, Engram wkv,
// embedding / head, DSpark drafter, the replicated common segment, CEEPUQ experts, compressed KV, activations), per
// DDR node the DDR tier (the pack's DDR segments, CEEPUQ experts placed there, the Engram row cache interleaved over
// the DDR nodes) — against what the machine (engine: free memory at load) or the target (a placement planner's node
// and DDR budgets) has. The same accounting serves the loader's check (fatal before anything large is placed, with
// the table in the message), its report after loading, and the placement planner. fit_ceepuq_ddr_coldest moves the
// coldest CEEPUQ experts to DDR until every node fits, for the planner and for a node that is short of the plan at
// load. The routed experts exceed the nodes' memory, so the split is the whole question.
// Portable (no intrinsics, no pack / NUMA dependency): the planner logic runs and is tested natively on any host.
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace xeno {

struct Dsv4Config;
class Json;

// KV entry sizes (dsv4_parts.h static_asserts them against the kernels' layouts)
constexpr int kFitKv41Comp = 288, kFitIdxGroup = 16, kFitIdxGroupBytes = 1088;
// Compressed KV + index keys of layers [lo, hi] at max_seq, all nodes together (the caches are striped over the
// nodes): exactly what Dsv4Model's reset allocates — the kv sources only, 288 B entries + their index keys.
size_t dsv4_comp_kv_bytes(const Dsv4Config& c, int lo, int hi, int64_t max_seq);

enum FitItem {
  kFitAttn,       // l<L>.attn* (incl. compressor / indexer)
  kFitShared,     // l<L>.ffn.shared_experts.*
  kFitRouter,     // l<L>.ffn.gate*
  kFitRouted,     // l<L>.e<E>.w1/2/3 still in the pack (non-CEEPUQ layers)
  kFitEngram,     // l<L>.engram.* (wkv + gate vectors)
  kFitEmbedHead,  // embedding, head, final norm, everything outside the layers
  kFitDrafter,    // d<k>.* (DSpark blocks, Markov / confidence heads)
  kFitLayerMisc,  // other l<L>.* (norms, hc_*)
  kFitPad,        // segment alignment padding
  kFitCeepuq,     // CEEPUQ expert slices + layer bases + decode constants in node memory
  kFitKv,         // compressed KV + index keys (the node's stripe)
  kFitAct,        // activations, window rings, compressor states, scratch (engine: allocated; planner: reserve)
  kFitRuntime,    // what the process takes after the fit check that no item above holds (measured): worker heap
                  // scratch, heap growth, mapped libraries, kernel page tables / slab — the plan's runtime reserve
                  // (runtime_gb in placement.json)
  kFitItems
};
const char* fit_item_name(int item);
// item of a pack tensor (node / DDR / common segment) by name
int dsv4_fit_item(const std::string& name);

// Node memory of the head's int8 copy for a node's N × K slice of the bf16 head (Dsv4 head_q8_fit: Q8B panels
// 64 B-aligned, then 12 B of norms per padded row; kernels/cpu/head_q8.h). Counted with embed / head.
size_t dsv4_head_q8_bytes(int64_t N, int64_t K);

// rows of the token embedding's row cache when the pack keeps the embedding as a row file (config "embed_file",
// io/rowfile.h): 16384 rows (direct-mapped by token id). Counted with the DDR-shared items.
inline size_t dsv4_embed_cache_rows() { return 16384; }

// What the loader allocates in DDR for every node to share (MemFit::ddr_shared) for a pack of the whole layer range
// (pack_config: the manifest's config): each Engram table's row cache of engram_cache_rows rows, the Engram reader's
// batch slots of raw rows for forwards of forward_rows tokens (Dsv4Model::max_forward_rows), and the embedding's
// row cache when the pack keeps it as a row file.
double dsv4_ddr_shared_bytes(const Dsv4Config& c, const Json& pack_config, size_t engram_cache_rows, int forward_rows);

struct MemFit {
  int nn = 0;
  std::vector<std::array<double, kFitItems>> hbm;  // [node] bytes per item in the node's memory
  std::vector<double> ddr_pack, ddr_ceepuq;        // [node] DDR-tier bytes of the node (on its DDR group)
  std::vector<int> ddr_group;                      // [node] DDR node holding its tier; -1: no DDR (node memory)
  std::map<int, double> ddr_reserve;               // [DDR group] kept free / taken after the check: the OS's free
                                                   // buffer + the process's later DDR use (ddr_reserve_gb)
  double ddr_shared = 0;          // interleaved over every DDR group (Engram / embedding row caches); without
                                  // DDR over every node
  std::vector<double> hbm_cap;    // [node] capacity in bytes (< 0: unknown, not checked)
  std::map<int, double> ddr_cap;  // [DDR group] capacity (missing / < 0: unknown)
  std::string note;               // printed under the table

  void init(int nodes);
  int ddr_groups() const;          // distinct groups >= 0
  double node_total(int n) const;  // node memory incl. a node-memory DDR tier and shared share
  double group_total(int g) const;
  // multi-line table (GB): items × nodes, totals, capacities, headroom; DDR groups
  std::string table(const char* title) const;
  // "" when every known capacity holds, else one line per node / group over it
  std::string violations() const;
};

// CEEPUQ expert candidate for the DDR tier: its bytes per node as placed (CeepuqLayerSizes::node_bytes) and its routing
// frequency p (selections per token on the calibration set).
struct CeepuqCand {
  int l = 0, e = 0;
  double p = 0;
  std::vector<double> bytes;  // [nn]
  bool ddr = false;
};
// Moves candidates from kFitCeepuq to the DDR tier coldest first (p ascending; ties: layer, expert) until every node's
// node memory fits its capacity (DDR groups are not consulted: the caller checks violations() afterwards). Every
// candidate must already be counted in hbm[n][kFitCeepuq]. Returns the number moved; nodes without a DDR group cannot
// shed bytes this way (the loop stops when moving more would not help any node over its capacity).
int fit_ceepuq_ddr_coldest(MemFit& f, std::vector<CeepuqCand>& cands);

// ---- hugetlb pages in the capacity. Free hugetlb pages are not in MemFree, and only some allocations can
// use them: of what the fit counts after the check, just the CEEPUQ tiers' blocks (dsv4_ceepuq.h CeepuqNodeMem).
// Compressed KV (striped_alloc) and the Engram row cache (ddr_bound_alloc) are plain mmaps; activations and the
// pack are already resident (counted as held). So a node's capacity is its regular free memory + held + the hugetlb
// bytes its CEEPUQ blocks will actually take, never the whole free pool: setup-host.sh reserves the pack's 1 GiB pages
// up front, and the leftover (under --load mmap nearly all of them) must not count as room for KV.
struct HugePools {
  size_t g1 = 0, m2 = 0;  // free bytes of the 1 GiB and the 2 MiB pool
};
// One allocation request of a CEEPUQ tier: its size and whether 1 GiB pages are allowed (platform/numa alloc_on).
struct FitBlock {
  size_t bytes = 0;
  bool allow_1g = false;
};
// The blocks a CeepuqNodeMem of `total` bytes requests: start() one block of the whole GiBs (1 GiB pages allowed), then
// take() the rest — one block for node memory (tail_block = SIZE_MAX), blocks of at most tail_block for the DDR tier
// (ddr_alloc caps them below 512 MiB). The rest is sized one 2 MiB page over the remainder: the whole-GiB block ends
// up to one slice short of full, so the first tail request is that much larger.
std::vector<FitBlock> ceepuq_tier_blocks(size_t total, size_t tail_block);
// Hugetlb bytes one block takes from `p`, in alloc_on's order: >= 512 MiB with 1 GiB pages allowed → 1 GiB pages if the
// pool holds the whole (rounded) block; else >= 2 MiB → 2 MiB pages if that pool holds it all; else 0 (regular pages).
size_t hugetlb_take(const FitBlock& b, HugePools& p);

// Page rounding of a pack's node allocation [segment | common copy] (io/pack.cpp load_direct -> platform/numa.h
// node_alloc_tiered): whole 1 GiB pages, the rest in 2 MiB pages (hugetlb or THP), so at most one 2 MiB page over the
// bytes.
size_t pack_alloc_rounding(size_t bytes);

}  // namespace xeno
