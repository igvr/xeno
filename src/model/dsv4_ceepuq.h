// CEEPUQ routed experts (Dsv4Options::ceepuq_dir). Per layer file L<l>.ceepuq every routed expert's three records are
// cut into node slices (ceepuq::slice_record) in node memory, so each node streams its own: w1 / w3 rows at ring pairs
// with the pack's node weights, w2 rows on moe_cpu_down's canonical 16-row panel split (whole 128-row blocks per node
// for the un-rotation of the summed output). The parts become WFmt::CEEPUQ and run through moe_cpu's CEEPUQ path.
// Experts that live only in the pack's GPU segment keep it; the DSpark drafter layers keep the pack's formats.
// Loading is two passes: load_ceepuq (inside load_weights) validates and sizes every listed layer file and reads the
// placement plan; place_ceepuq (after the buffers and the fit check) copies the slices into their tier. In between
// nothing reads the replaced experts' parts.
#pragma once
#include "model/dsv4_parts.h"

namespace xeno {

// Node memory (or a node's DDR tier) of the CEEPUQ experts, sized exactly before anything is placed. Not a NodeArena:
// its chunks are pre-faulted and a request that misses a chunk's tail strands it, which over 43 layers would cost GBs
// per node. Here: the whole GiBs of the node's total in one allocation (1 GiB pages when the pool has them), the rest
// in further blocks of 2 MiB pages, each sized for the rest of the plan when the previous one runs out.
// The DDR instance holds the node's DDR-tier experts (platform/numa.h ddr_alloc: the DDR node of the node's socket,
// node memory on hosts without DDR); ddr_alloc takes 1 GiB pages for requests >= 512 MiB, so its blocks past the whole
// GiBs stay below that.
struct CeepuqNodeMem {
  int node = 0;
  bool ddr = false;
  size_t total = 0, placed = 0, off = 0;  // planned bytes, bytes handed out, offset in the current block
  std::vector<NodeAlloc> blk;
  ~CeepuqNodeMem() {
    for (NodeAlloc& a : blk) node_free(a);
  }
  static constexpr size_t kDdrBlock = (size_t(1) << 29) - (size_t(2) << 20);
  NodeAlloc grab(size_t bytes, bool whole_gib) const {
    if (!ddr) return node_alloc(node, bytes, /*allow_1g=*/whole_gib);
    return ddr_alloc(node, whole_gib ? bytes : std::min(bytes, kDdrBlock));
  }
  // Blocks are grouped in lanes by the OS node that holds them (node memory: one lane). A slice goes to the lane with
  // the lowest fill, so every layer's slices spread over the lanes in proportion to their sizes: when part of a DDR
  // tier spilled off the node's own DIMM, each layer reads the same share from every DIMM. Within a lane: bump
  // placement, block after block.
  struct Lane {
    int os = -1;
    size_t cap = 0, placed = 0, cur = 0;  // bytes of its blocks, bytes handed out, the block being filled (index in b)
    std::vector<int> b;
  };
  std::vector<Lane> lanes;
  std::vector<size_t> used;  // [block] bytes handed out
  void add(NodeAlloc a) {
    int os = 0;
    if (ddr) {
      *(volatile uint8_t*)a.ptr = 0;  // resident, so the query below has an answer (regular pages are not pre-faulted)
      os = addr_os_node(a.ptr);
    }
    size_t l = 0;
    while (l < lanes.size() && lanes[l].os != os) ++l;
    if (l == lanes.size()) lanes.push_back({}), lanes[l].os = os;
    lanes[l].b.push_back((int)blk.size());
    lanes[l].cap += a.size;
    blk.push_back(a);
    used.push_back(0);
  }
  // The blocks to take up front. Node memory: the whole GiBs of the total in one allocation. DDR: one block per GiB
  // (dsv4_fit.h ceepuq_tier_blocks) and the rest in blocks below 512 MiB, so the lanes are complete before the first
  // slice is placed.
  std::vector<size_t> start_blocks() const {
    constexpr size_t G = size_t(1) << 30;
    const size_t g = total & ~(G - 1);
    std::vector<size_t> v;
    if (!ddr) {
      if (g) v.push_back(g);
      return v;
    }
    for (size_t k = 0; k < g / G; ++k) v.push_back(G);
    for (size_t rest = total - g; rest;) {
      v.push_back(std::min(rest, kDdrBlock));
      rest -= v.back();
    }
    return v;
  }
  void start() {
    for (size_t b : start_blocks()) add(grab(b, b >= (size_t(1) << 30)));
  }
  void* take(size_t bytes) {
    bytes = ceepuq::align_up(bytes);
    XENO_CHECK(placed + bytes <= total, "CEEPUQ node {}{}: placing {} B past the planned {} B", node,
               ddr ? " (DDR)" : "", placed + bytes, total);
    for (;;) {
      Lane* best = nullptr;
      for (Lane& l : lanes) {
        while (l.cur < l.b.size() && used[l.b[l.cur]] + bytes > blk[l.b[l.cur]].size) ++l.cur;  // <= one slice stranded
        if (l.cur < l.b.size() &&
            (!best || (double)l.placed * (double)best->cap < (double)best->placed * (double)l.cap))
          best = &l;
      }
      if (best) {
        const int i = best->b[best->cur];
        uint8_t* p = (uint8_t*)blk[i].ptr + used[i];
        used[i] += bytes;
        best->placed += bytes;
        placed += bytes;
        return p;
      }
      add(grab(total - placed, false));  // what the blocks' ends stranded (and node memory past its whole GiBs)
      XENO_CHECK(blk.back().size >= bytes, "CEEPUQ node {}: a {} B block for a {} B slice", node, blk.back().size,
                 bytes);
    }
  }
  size_t allocated() const {
    size_t s = 0;
    for (const NodeAlloc& a : blk) s += a.size;
    return s;
  }
};

struct CeepuqState {
  ceepuq::Tables tb;                                // one set of tables per model (DecodeConsts: node copies)
  std::vector<std::unique_ptr<CeepuqNodeMem>> mem;  // [node] node-memory experts, signs, decode constants
  std::vector<std::unique_ptr<CeepuqNodeMem>> ddr;  // [node] DDR-tier experts
  std::vector<const ceepuq::DecodeConsts*> dc;      // [node]
  bool any = false;
  std::vector<CeepuqLayerSizes> plan;      // pass 1: every layer file's sizes
  std::vector<int> at;                     // [layer] its entry of plan, -1 = none
  std::vector<int> s13, s2;                // node strip ranges (ceepuq_place.h): w1 / w3 at ring pairs, w2 canonical
  CeepuqPlacement pl;                      // the placement plan (its DDR-tier experts, runtime reserves)
  std::vector<std::vector<uint8_t>> tier;  // [layer][E] 1: the expert's slices go to the DDR tier
  std::string dropped;                     // "3|5|..." the CEEPUQ layers (the repack hint of an unused pack copy)
  // Dsv4Options::accounting with ceepuq_layers: the layers modelled as CEEPUQ (no files); bufs: the CEEPUQ activation
  // buffers exist (any, or such layers)
  std::vector<uint8_t> acct;
  bool bufs = false;
  std::vector<const CeepuqAct*> hn;  // every node's NodeScratch::ceepuq_h (MoeCpuArgs::ceepuq_hn)
  // A node short of the plan at the load: the coldest node-memory experts go to the DDR tier until every node fits
  // (dsv4_fit.h fit_ceepuq_ddr_coldest), if the DDR has the room. The plan's "ddr" list is not changed.
  std::vector<std::vector<uint8_t>> shed;  // [layer][E] 1: in the DDR tier by this load's fit
  int n_shed = 0;
};

}  // namespace xeno
