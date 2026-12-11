// NUMA topology, node memory and the DDR tier, memory policies, thread placement.
//
// A xeno node is a group of cores with the memory it allocates from: a kernel node of cores and memory, or in flat
// mode (Xeon Max with DDR, 1LM) the cores' kernel node paired with its nearest CPU-less HBM node, the socket's DDR
// being the DDR tier. Allocations bind their pages before the first touch and never return nullptr (fatal on OOM).
#pragma once
#include <string>
#include <vector>

#include "core/common.h"

namespace xeno {

struct NumaNode {
  int id = 0;         // xeno node index 0..n-1
  int os_node = 0;    // kernel node of this node's memory, for mbind (-1 = unbound); flat mode: the nearest HBM node
  int cpu_node = -1;  // kernel node holding the cores (== os_node except in flat mode)
  int ddr_node = -1;  // flat mode: the kernel DDR node nearest to the cores (the socket's DDR), else -1
  std::vector<int> ddr_pool;  // the DDR nodes of ddr_node's socket the DDR tier's blocks may use; else {ddr_node}
  int socket = 0;
  std::vector<int> cpus;     // one logical CPU per physical core (pinned workers)
  std::vector<int> smt;      // the SMT siblings (auxiliary threads: ThreadPool::aux_cpu)
  std::vector<int> sibling;  // parallel to cpus: SMT sibling of each worker core (-1 if none)
  size_t mem_total = 0, mem_free = 0;
};

struct Topology {
  std::vector<NumaNode> nodes;
  int n_sockets = 1;
  // Flat mode: HBM and DDR are separate kernel nodes and the HBM nodes have no CPUs. Every xeno node allocates from
  // its HBM node (os_node); its socket's DDR is the DDR tier.
  bool flat = false;
  std::vector<int> hbm_nodes, ddr_nodes;  // kernel node ids (flat mode)
  bool has_amx = false, has_avx512_vnni = false, has_avx512_bf16 = false, has_avx512_fp16 = false, has_vbmi = false;
  bool has_waitpkg = false, has_mwaitx = false;  // monitored user-level waits (platform/wait.h)
  int n_threads() const {
    int n = 0;
    for (auto& d : nodes) n += (int)d.cpus.size();
    return n;
  }
  bool has_ddr() const { return !ddr_nodes.empty(); }
  // xeno node for a kernel node id (cores' node or memory node; e.g. a PCIe device's numa_node), -1 if none
  int node_of_os(int os) const;
  std::string describe() const;
};

// Process-wide machine settings (the tools' Machine options --threads, --nodes, --housekeeping-cpus):
//   threads            cap on the worker count, round-robin over the nodes (0: one worker per core)
//   nodes              only the cores of these kernel nodes (cpulist syntax, e.g. "0,4"; "": every node)
//   housekeeping_cpus  CPUs (cpulist, e.g. "55,167") that are never workers, nor their SMT siblings; unpin_thread()
//                      moves a thread there (HTTP, power watcher, Engram I/O). The GPU driver thread stays on a
//                      worker's sibling: it spins through decode, and an extra awake core lowers its socket's turbo
//                      bucket.
struct TopologyOptions {
  int threads = 0;
  std::string nodes;
  std::string housekeeping_cpus;
};
// Sets the options topology() and housekeeping_cpus() use. Call it before either is first called (the pools, the
// allocators and the thread placement all read the one topology): fatal afterwards.
void configure_topology(const TopologyOptions& o);
const TopologyOptions& topology_options();

// The machine's topology, discovered once (with topology_options()).
// Flat mode (memory-only nodes present): the HBM nodes are the dax-backed (special-purpose) memory-only nodes, else
// those with the higher HMAT bandwidth, else all memory-only nodes; every other memory node is DDR. Each node of cores
// is matched with its nearest HBM node by SLIT distance; a node of cores with several equidistant HBM nodes of its
// own is split into that many xeno nodes.
const Topology& topology();
// Discovery from a sysfs tree rooted at `root` ("" = the real /sys), all CPUs allowed when `aff` is null, with the
// options' threads and nodes (tests).
Topology discover_topology(const std::string& root, const void* aff_cpu_set = nullptr, const TopologyOptions& o = {});

// Kernel NUMA node of the storage under a file: the PCIe root of the block device(s) holding it, through partitions,
// stacked devices (md / dm: slaves/, NVMe multipath heads: multipath/) and btrfs device sets. -1 when unknown, not on a
// block device (NFS, tmpfs, overlay, loop) or spread over several nodes. block_dev_numa_node: the same for a device
// number, from a sysfs tree rooted at `root` ("" = the real /sys; tests).
int file_numa_node(const std::string& path);
int block_dev_numa_node(const std::string& root, unsigned major, unsigned minor);

// ---- node memory: node-bound, hugepage-backed when possible
enum class PageKind { Huge1G, Huge2M, THP, Normal };
struct NodeAlloc {
  void* ptr = nullptr;
  size_t size = 0;
  PageKind kind = PageKind::Normal;
  int node = -1;
  bool ddr = false;  // from ddr_alloc (the DDR tier)
};
// thp = false: plain 4 KiB pages (no huge-page compaction stalls under memory pressure, e.g. large pinned DMA buffers)
NodeAlloc node_alloc(int node, size_t bytes, bool allow_1g = true, bool thp = true);
// One region whose whole GiBs are 1 GiB hugetlb pages and whose rest is 2 MiB pages (hugetlb, else THP): at most one
// 2 MiB page of rounding, where node_alloc rounds the whole region up to 1 GiB pages. When the node's pool has fewer
// free 1 GiB pages than the whole GiBs, it takes those and maps the rest in 2 MiB pages too; with none, or when
// mapping them fails, node_alloc in 2 MiB pages. node_free releases it.
NodeAlloc node_alloc_tiered(int node, size_t bytes);
// The same split with other hugetlb sizes (log2 bytes; node_alloc_tiered = 30, 21), for tests on hosts with other
// page sizes.
NodeAlloc node_alloc_tiered_pages(int node, size_t bytes, int big_log2, int small_log2);
void node_free(NodeAlloc& a);
const char* page_kind_name(PageKind k);

// ---- DDR tier (flat mode): data read rarely or streamed once (cold experts, GPU staging copies, parked
// conversations, n-gram rows). Bound to the DDR node nearest to xeno node `node` (its socket's DDR: no UPI traffic).
// Without DDR (HBM-only machines, dev hosts) it is ordinary node memory.
NodeAlloc ddr_alloc(int node, size_t bytes, bool thp = true);
// Pages interleaved over all DDR nodes (shared tables read by every node); ordinary memory without DDR.
void* ddr_interleaved_alloc(size_t bytes);
void ddr_interleaved_free(void* p, size_t bytes);
// A staging copy in DDR (bytes written once and read once, e.g. on their way to the GPU): 1 GiB pages interleaved over
// the DDR nodes while their hugetlb pools have them, else 4 KiB / THP pages bound to the DDR nodes; never node
// memory. *mapped: the bytes to pass to ddr_staging_free.
void* ddr_staging_alloc(size_t bytes, size_t* mapped);
void ddr_staging_free(void* p, size_t mapped);
// The OS NUMA node holding the (resident) page at p: move_pages query; negative when not resident / unknown.
int addr_os_node(const void* p);
// Whether ddr_alloc(node, bytes) would land on the node's own DDR node (ddr_node) rather than spill into its pool:
// a free 1 GiB page for a block of >= 512 MiB (regular pages only when the node has no 1 GiB pool at all), free
// memory otherwise. True for a pool of one.
bool ddr_home_fits(int node, size_t bytes);
// Whether some DDR node of the node's pool has a free 1 GiB page (true for a pool of one): when none has, a block
// of 1 GiB would be regular pages on one node; the caller places it in smaller pieces instead (each to the pool's
// node with the most free memory).
bool ddr_pool_has_1g(int node);
// Equal contiguous parts bound to each DDR node, populated and pinned at allocation (the Engram row cache: the fit
// counts it in equal parts per DDR node); ddr_interleaved_alloc with fewer than two DDR nodes.
void* ddr_bound_alloc(size_t bytes);
void ddr_bound_free(void* p, size_t bytes);
// One mapping whose 2 MiB stripes are bound to the given xeno nodes in turn (stripe i on nodes[i % n]), populated and
// pinned at allocation: any run of rows of a large array then loads the nodes' memory evenly. Fatal, naming `what`,
// when a node has not the free memory for its stripes. *map_bytes: what to free; node_bytes[i]: the bytes bound to
// nodes[i] (optional).
void* nodes_striped_alloc(size_t bytes, const int* nodes, int n, size_t* map_bytes, size_t* node_bytes,
                          const char* what);
void nodes_striped_free(void* p, size_t map_bytes);
// Free DDR memory nearest to xeno node `node` (MemFree + clean file pages, summed over its DDR pool); 0 without DDR.
size_t ddr_free_bytes(int node);

// ---- per-thread default memory policy (flat mode; no-ops elsewhere, where the local node is already right).
// Allocations that do not name a node (std::vector, library scratch, page cache of files the thread reads) follow it.
void prefer_node_memory(int node);      // worker threads: the HBM node of xeno node `node`
void prefer_ddr_memory(int node = -1);  // loaders / file readers: node's socket DDR (-1: interleaved over all DDR)
// The calling thread's allocations interleave over every node (DDR and HBM) while the scope lives: for what the kernel
// allocates on a thread's behalf (e.g. a pinned range's page arrays, ~12 MB per GB), a little on each node instead of
// all of it on one that runs near its limit.
class SpreadPolicyScope {
 public:
  SpreadPolicyScope();
  ~SpreadPolicyScope();
  SpreadPolicyScope(const SpreadPolicyScope&) = delete;
  SpreadPolicyScope& operator=(const SpreadPolicyScope&) = delete;

 private:
  int mode_ = -1;
  unsigned long mask_[16] = {};
};
// Once per process, before anything is loaded: the calling (main) thread prefers its cores' DDR from here on, and
// what the process already has on the HBM nodes moves there (the dynamic loader placed the libraries' pages under the
// default policy, possibly on an HBM node). No-op without flat mode / DDR, and on every call after the first (a later
// call would move loaded weights).
void place_process_start();
// The program's own file pages (the executable's and its libraries' code and read-only data) on the DDR nodes, when
// the machine has HBM nodes beside them: a page cache page lands where the first toucher's policy says (a worker's:
// HBM), and code fetched from HBM competes with the weight streams. The executable is read in whole, moved and locked
// (a page that left the cache would come back under its next reader's policy); of the libraries the resident pages
// are moved. Call once the model is loaded.
void place_program_files();
// Free pages of the topology's nodes on the kernel's per-CPU free lists (/proc/zoneinfo pagesets): not in MemFree,
// and idle CPUs keep them. node_free_bytes / ddr_free_bytes count them. Root can return them to the free lists with 16
// reads of /proc/sys/vm/stat_refresh (each runs the lists' decay step on every CPU). *ddr: the DDR nodes' part.
size_t parked_free_bytes(size_t* ddr = nullptr);
// The calling thread's default policy is DDR (flat mode) while the object lives, then what it was before; e.g. around
// parsing big metadata or reading files through the page cache. No-op without DDR.
class ScopedDdrPolicy {
 public:
  explicit ScopedDdrPolicy(int node = -1);
  ~ScopedDdrPolicy();
  ScopedDdrPolicy(const ScopedDdrPolicy&) = delete;
  ScopedDdrPolicy& operator=(const ScopedDdrPolicy&) = delete;

 private:
  int mode_ = 0;
  unsigned long mask_[16] = {};
  bool active_ = false;
};

// Memory whose pages are interleaved over xeno's memory nodes (shared state read by every node: first touch by one
// thread would put every page on that thread's node and make it a bandwidth hotspot).
void* interleaved_alloc(size_t bytes);
void interleaved_free(void* p, size_t bytes);
// The same as a populated NodeAlloc (THP where the kernel gives it; free with node_free): NodeArena(kArenaInterleaved)
NodeAlloc interleaved_node_alloc(size_t bytes);
constexpr int kArenaInterleaved = -2;  // NodeArena node: blocks interleaved over every node (interleaved_node_alloc)

// Memory striped over xeno's logical nodes: bytes [i * stripe, (i + 1) * stripe) are bound to node i % nnodes. Unlike
// page interleaving the owner of every byte is known (striped_node), so work on a large shared array (KV / indexer
// caches) can go to the threads of the node that holds the data, keeping those reads off the mesh and UPI. stripe: a
// multiple of 4096 (choose it as a multiple of the work unit too).
void* striped_alloc(size_t bytes, size_t stripe);
void striped_free(void* p, size_t bytes);
inline int striped_node(size_t offset, size_t stripe, int nnodes) { return (int)((offset / stripe) % (size_t)nnodes); }
// Free memory on a xeno node right now (nodes sharing one kernel node: its free memory divided among them).
size_t node_free_bytes(int node);
// Fatal error with a clear message if a striped allocation of `bytes_per_node` per node does not fit the free memory
// of some node (MPOL_BIND would otherwise OOM-kill the process while the cache is first touched). `what` names it.
void check_striped_fit(size_t bytes_per_node, const char* what);

// Stripe size for an array of `bytes` made of `unit`-byte work units: a multiple of lcm(unit, 4096), and at most
// ~256 stripes (bounds the number of mbind ranges / VMAs).
size_t stripe_for(size_t bytes, size_t unit);

template <class T>
class InterleavedArray {
 public:
  InterleavedArray() = default;
  InterleavedArray(const InterleavedArray&) = delete;
  InterleavedArray& operator=(const InterleavedArray&) = delete;
  InterleavedArray(InterleavedArray&& o) noexcept : p_(o.p_), n_(o.n_) {
    o.p_ = nullptr;
    o.n_ = 0;
  }
  InterleavedArray& operator=(InterleavedArray&& o) noexcept {
    if (this != &o) {
      release();
      p_ = o.p_;
      n_ = o.n_;
      o.p_ = nullptr;
      o.n_ = 0;
    }
    return *this;
  }
  ~InterleavedArray() { release(); }
  void assign(size_t n, T v) {
    if (n != n_) {
      release();
      p_ = n ? (T*)interleaved_alloc(n * sizeof(T)) : nullptr;
      n_ = n;
    }
    for (size_t i = 0; i < n_; ++i) p_[i] = v;
  }
  T* data() { return p_; }
  const T* data() const { return p_; }
  size_t size() const { return n_; }
  T& operator[](size_t i) { return p_[i]; }
  const T& operator[](size_t i) const { return p_[i]; }

 private:
  void release() {
    if (p_) interleaved_free(p_, n_ * sizeof(T));
    p_ = nullptr;
    n_ = 0;
  }
  T* p_ = nullptr;
  size_t n_ = 0;
};

template <class T>
class StripedArray {
 public:
  StripedArray() = default;
  StripedArray(const StripedArray&) = delete;
  StripedArray& operator=(const StripedArray&) = delete;
  StripedArray(StripedArray&& o) noexcept : p_(o.p_), n_(o.n_), stripe_(o.stripe_) {
    o.p_ = nullptr;
    o.n_ = 0;
  }
  StripedArray& operator=(StripedArray&& o) noexcept {
    if (this != &o) {
      release();
      p_ = o.p_;
      n_ = o.n_;
      stripe_ = o.stripe_;
      o.p_ = nullptr;
      o.n_ = 0;
    }
    return *this;
  }
  ~StripedArray() { release(); }
  // n elements, value v, work unit of unit_elems elements (stripes hold whole units)
  void assign(size_t n, T v, size_t unit_elems) {
    if (n != n_) {
      release();
      stripe_ = stripe_for(n * sizeof(T), unit_elems * sizeof(T));
      p_ = n ? (T*)striped_alloc(n * sizeof(T), stripe_) : nullptr;
      n_ = n;
    }
    for (size_t i = 0; i < n_; ++i) p_[i] = v;
  }
  T* data() { return p_; }
  const T* data() const { return p_; }
  size_t size() const { return n_; }
  size_t stripe_bytes() const { return stripe_; }
  int node_of(size_t elem, int nnodes) const { return striped_node(elem * sizeof(T), stripe_, nnodes); }
  T& operator[](size_t i) { return p_[i]; }
  const T& operator[](size_t i) const { return p_[i]; }

 private:
  void release() {
    if (p_) striped_free(p_, n_ * sizeof(T));
    p_ = nullptr;
    n_ = 0;
  }
  T* p_ = nullptr;
  size_t n_ = 0, stripe_ = 4096;
};

// Bump arena per node: carves aligned sub-buffers from big node-local blocks (ddr: blocks of the node's DDR tier).
// Every block stays open: a request goes to the first block with room, else to a new block of max(request, chunk),
// so the idle bytes are the blocks' tails. node = kArenaInterleaved: buffers every node shares, their pages spread
// over the nodes.
class NodeArena {
 public:
  explicit NodeArena(int node = -1, size_t chunk = size_t(1) << 30, bool ddr = false)
      : node_(node), chunk_(chunk), ddr_(ddr) {}
  ~NodeArena();
  NodeArena(const NodeArena&) = delete;
  NodeArena& operator=(const NodeArena&) = delete;
  NodeArena(NodeArena&& o) noexcept { *this = std::move(o); }
  NodeArena& operator=(NodeArena&& o) noexcept {
    node_ = o.node_;
    chunk_ = o.chunk_;
    ddr_ = o.ddr_;
    blocks_ = std::move(o.blocks_);
    off_ = std::move(o.off_);
    used_ = o.used_;
    o.blocks_.clear();
    o.off_.clear();
    return *this;
  }
  void* alloc(size_t bytes, size_t align = 64);
  size_t used() const { return used_; }
  size_t capacity() const;
  int node() const { return node_; }
  bool ddr() const { return ddr_; }

 private:
  NodeAlloc grab(size_t bytes) const {
    return node_ == kArenaInterleaved ? interleaved_node_alloc(bytes)
           : ddr_                     ? ddr_alloc(node_, bytes)
                                      : node_alloc(node_, bytes);
  }
  int node_;
  size_t chunk_;
  bool ddr_ = false;
  std::vector<NodeAlloc> blocks_;
  std::vector<size_t> off_;  // [block] bytes taken
  size_t used_ = 0;
};

// ---- threads
void pin_thread_to_cpu(int cpu);
// Lets the calling thread run on every CPU of the process' original affinity (threads created after the ThreadPool
// otherwise inherit worker 0's pin); with housekeeping CPUs set, on those only.
void unpin_thread();
// CPUs that never run a worker: the housekeeping CPUs when set, else every node's SMT siblings.
std::vector<int> spare_cpus(const Topology& topo);
// Moves the process's threads whose name starts with one of `prefixes` onto `cpus` (threads the engine does not
// create, e.g. the profiler's, would otherwise land on pinned workers' cores).
void confine_threads(const std::vector<const char*>& prefixes, const std::vector<int>& cpus);
// TopologyOptions::housekeeping_cpus, parsed once (CPUs outside the original affinity dropped); empty = off.
const std::vector<int>& housekeeping_cpus();
// Allows AMX tile data for this process (arch_prctl). True on success.
bool enable_amx();

}  // namespace xeno
