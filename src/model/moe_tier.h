// Adaptive tiers of the CEEPUQ routed experts: experts move between node memory (HBM) and the DDR tier by use.
//
// The placement plan keeps the experts that are hot over a calibration corpus in node memory, but a generation's hot
// experts are its own. The first DDR-tier expert a decode step routes streams beside the HBM experts; every further
// one costs its bytes at the DIMMs' bandwidth. So the tiers are exchanged in place, node by node:
//  * promotion: a routed DDR expert is copied into a free node-memory slot of its size class by the step that reads it
//    anyway (the decode dataflow's copy units; its projections read the copy);
//  * demotion: the coldest node-memory expert of the class is copied into a free DDR slot by the node's threads, in a
//    step that routed no DDR expert (the DIMMs are idle), complete before the sub-layer ends.
// Cold = the lowest decayed use count: key = ln(score) + lambda·t orders the experts independently of t (a use adds 1
// to the score, the score halves every half-life tokens); prefill chunks add their counts (moe_tier_observe).
// Free slots start as each class's spare DDR slots (the first quiet steps demote into them); from there free
// node-memory slots + free DDR slots = spare.
// Invariants: the bytes are the same wherever they are (every path reads PackedMat::data). Only node thread 0 changes
// the structure (moe_flow_routed and the end of the step); every node takes the same decisions from the same routing
// (`hash`: the model compares the nodes), and node 0 keeps ColLinear::ddr true to where the records are (sync_flags).
#pragma once
#include "kernels/cpu/gemv.h"
#include "platform/dsa.h"
#include "platform/numa.h"
#include <array>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace xeno {

struct ColLinear;

struct MoeTier {
  static constexpr int kKey = 4096;
  static constexpr double kNever = -1e300, kInf = 1e300;
  struct Slot {
    uint8_t* rec[3] = {nullptr, nullptr, nullptr};  // w1 / w3 / w2 record of this node
    size_t cap = 0;  // bytes the slot holds: an occupant's three records 64 B-aligned, back to back from rec[0]
  };
  struct Ent {
    ColLinear* cl[3] = {nullptr, nullptr, nullptr};  // the expert's w1 / w3 / w2
    PackedMat* pm[3] = {nullptr, nullptr, nullptr};  // their parts on this node: data = where the records are
    Slot home;                                       // the plan's placement (restore)
    double key = kNever, key0 = kNever;              // key0: the key after loading (a kept state's; forget)
    int layer = 0, expert = 0;
    int mi = 0;                                      // index in its class
    size_t b[3] = {0, 0, 0};                         // its records' bytes on this node
    size_t cap = 0;                                  // capacity of the slot it is in (its plan slot: its own size)
    uint64_t pin = 0;                                // flow epoch of the last step that used it
    uint8_t cls = 0, ddr = 0, home_ddr = 0, busy = 0;  // busy: moved by the running step
  };
  // Size classes (classify): every slot of a class holds the same bytes, so any member moves into any free slot of its
  // class. Exact classes: one per distinct (w1, w3, w2) record size (experts of one rate each come in few sizes),
  // kSpare spares each. Otherwise (per-region rates and byte-balanced node cuts give about as many sizes as experts):
  // one class per plan-slot capacity (the records' bytes + the loader's padding, ceepuq_tier_pad), an occupant's
  // records back to back from the slot's start (fit), ceepuq_tier_spares spares.
  static constexpr int kExactClasses = 64;
  static constexpr int kSpare = 8;  // spare DDR slots of an exact class (and spread over the capacity classes)
  struct Classes {
    bool exact = true;
    std::vector<int> of;                      // [member] its class
    std::vector<std::array<size_t, 3>> b;     // [class] the record sizes (capacity classes: of its first member)
    std::vector<size_t> cap;                  // [class] a slot's bytes
    std::vector<int> spare;                   // [class] spare slots
  };
  // sizes / caps: every member's record sizes and plan-slot capacity, in add order
  static Classes classify(const std::vector<std::array<size_t, 3>>& sizes, const std::vector<size_t>& caps, int spare_slots);
  static size_t slot_bytes(const std::array<size_t, 3>& b) {
    return ((b[0] + 63) & ~size_t(63)) + ((b[1] + 63) & ~size_t(63)) + ((b[2] + 63) & ~size_t(63));
  }
  struct Class {
    size_t b[3] = {0, 0, 0};          // record bytes (capacity classes: of the largest member)
    std::vector<int> ent;             // members
    std::vector<double> hkey;         // [members] the key while the expert is in node memory and not busy, else kInf
    std::vector<Slot> free_hbm, free_ddr;
    double minkey = kNever;           // key of the last victim: a lower bound of the node-memory keys
    // The coldest node-memory experts found by the last scan of hkey, {key at the scan, entry}, coldest last. A scan
    // reads the whole array (tens of KB, never in the routing thread's L2); the candidates serve the next kCold
    // demotions. One is valid while its key is the scan's (not used since) and it is still in node memory. Keys only
    // grow, so no expert outside the list is colder than a valid one, except an expert promoted since, which is
    // inserted in order when it is booked.
    std::vector<std::pair<double, int>> cold;
  };
  static constexpr int kCold = 32;
  struct Move {
    int ent = -1;
    Slot from, to;
    bool demote = false;
  };
  int node = 0;
  std::vector<Ent> ents;
  std::vector<int> index;             // [layers · kKey] -> entry (-1: not a tiered expert)
  std::vector<Class> cls;
  bool exact = true;                  // Classes::exact of this node
  std::vector<Move> moves;            // of the running step, reaped at its end
  std::vector<int> flag_pending;      // entries whose ColLinear::ddr is to be updated (node 0)
  NodeAlloc spare_mem;
  double lambda = 0, clock = 0;       // clock: tokens seen (a forward's rows, at its first layer)
  int spare = 0, dmax = 1;
  int displaced = 0;                  // experts not in their plan slot
  uint64_t hash = 0;                  // of the decisions
  uint64_t n_hbm = 0, n_ddr = 0, n_promo = 0, n_demo = 0;  // since the last report: CEEPUQ selections by tier, moves
  // DSA mode (platform/dsa.h; the default where the node has a work queue): the node's DSA copies the moves instead of
  // its threads. A routed DDR expert is read in place by the step; the copies (promotions: a second read of its
  // records; demotions) are submitted after the barrier that ends the sub-layer (the DIMMs are idle from there through
  // the next attention sub-layer) and booked before the next step's routing (settle: waits if the device has not
  // finished). No core copies, nothing in the step waits; at most `step_budget` bytes per step. Not submitted at the
  // end of the node's own part: a DIMM serves a node of each socket, and socket 0's nodes finish before socket 1's —
  // the copies would take the DIMM from reads the step still waits for.
  static constexpr int kJobs = 6;     // moves in flight (3 descriptors each; a dedicated WQ has 18)
  struct Job {
    DsaCompletion rec[3];
    Move m;
    bool sub[3] = {false, false, false};  // the descriptor was accepted
  };
  std::unique_ptr<DsaQueue> dsa;      // opened by the model; used by node thread 0 only
  std::unique_ptr<Job[]> jobs;
  int njobs = 0, max_jobs = 0;
  bool step_dsa = false;              // the running step's moves go to the DSA
  size_t step_bytes = 0, step_budget = size_t(3400) << 10;
  uint64_t n_wait = 0, wait_tsc = 0, n_soft = 0;  // settle: moves waited for, TSC waited, records copied in software
  bool open_dsa();
  void begin_step();                  // node thread 0 before it classifies the step's experts
  void end_step(uint64_t epoch);      // node thread 0, its part of the sub-layer done: the demotions' plan
  void submit();                      // node thread 0, after the barrier that ends the sub-layer on every node (their
                                      // DDR reads are over): the step's moves to the device
  void settle();                      // the moves in flight: complete (waited for) and booked
  void book(const Move& m);
  ~MoeTier();
  void init(int node_, int layers, double half_life_steps, int dmax_);
  // registers a CEEPUQ expert of this node (its three ColLinears; parts already placed). cap: its plan slot's bytes
  // (0: its records', slot_bytes; more: the loader's padding behind them)
  void add(int layer, int expert, ColLinear* w1, ColLinear* w3, ColLinear* w2, size_t cap = 0);
  // the size classes and the spare slots (DDR tier); false: no DDR memory for them
  bool finish(int spare_slots);
  // the spare slots' bytes of a node whose experts have these record sizes (in add order)
  static size_t spare_bytes(const std::vector<std::array<size_t, 3>>& sizes, const std::vector<size_t>& caps, int spare_slots);
  // slot s for occupant e: its records' places (exact classes: the slot's own)
  Slot fit(const Slot& s, const Ent& e) const;
  Ent* find(int layer, int expert) {
    const int i = index.empty() || expert >= kKey ? -1 : index[(size_t)layer * kKey + expert];
    return i < 0 ? nullptr : &ents[i];
  }
  void tick(double tokens) { clock += tokens; }
  void use(Ent& e, double count, uint64_t epoch);
  // a free node-memory slot for a DDR expert that outranks the coldest node-memory expert of its class
  bool promote(Ent& e, Slot& to);
  // the coldest node-memory expert of class c that step `epoch` does not use (-1: none)
  int coldest(int c, uint64_t epoch);
  // demotions for this step into `out` (at most `room`): nd = the step's DDR-tier experts
  int demote(int nd, uint64_t epoch, Move* out, int room);
  void reap();                        // the step's moves are complete (worker copies)
  void sync_flags();                  // node 0: ColLinear::ddr of the experts that moved
  void restore();                     // every expert back to its plan slot
  void forget();                      // the use counts as after loading (with restore: the state a fresh process has)
  void set_key(int layer, int expert, double ln_score);  // after loading: a kept state's decayed use count (clock 0)
};
// A phased step's routing (prefill chunks), node thread 0 after the routing: tokens[e].size() = expert e's count.
void moe_tier_observe(MoeTier& t, int layer, const std::vector<int>& used, const std::vector<std::vector<int>>& tokens, int ticks);
constexpr int kMoeTierMoves = 8;  // demotions per step

}  // namespace xeno
