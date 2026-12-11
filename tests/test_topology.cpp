// Topology discovery on fake sysfs trees: HBM-only SNC4, flat mode (Xeon Max with DDR: CPU-less HBM nodes) in the
// layouts the BIOS may produce with symmetric and asymmetric DIMM population, quadrant mode, a thread cap; block
// devices' NUMA nodes; the node arena and the tiered hugepage allocators on this machine; this machine's topology.
//   build/tests/test_topology      ends with "TOPOLOGY OK"
#include <fmt/format.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "core/check.h"
#include "platform/numa.h"
#include "test_util.h"

using namespace xeno;

namespace {

std::string g_tmp;  // the fake trees' root

void mkdirs(const std::string& p) {
  for (size_t i = 1; i <= p.size(); ++i)
    if (i == p.size() || p[i] == '/') mkdir(p.substr(0, i).c_str(), 0755);
}
void put(const std::string& path, const std::string& text) {
  mkdirs(path.substr(0, path.rfind('/')));
  FILE* f = fopen(path.c_str(), "w");
  XENO_CHECK(f, "cannot write {}", path);
  fputs(text.c_str(), f);
  fclose(f);
}

struct FakeNode {
  std::vector<int> cpus;
  double gib = 0;    // memory
  long long bw = 0;  // HMAT read bandwidth (MB/s), 0 = none
};

// Fake machine: nodes (id → cpus/mem), socket of every CPU, SMT siblings (cpu c and c + smt_off), distance function,
// dax devices targeting nodes.
std::string make_tree(const std::string& name, const std::map<int, FakeNode>& nodes, int ncpu, int smt_off,
                      const std::function<int(int)>& socket_of, const std::function<int(int, int)>& dist,
                      const std::vector<int>& dax_targets) {
  std::string root = fmt::format("{}/{}", g_tmp, name);
  std::string online;
  for (auto& [id, n] : nodes) online += (online.empty() ? "" : ",") + std::to_string(id);
  put(root + "/sys/devices/system/node/online", online + "\n");
  for (auto& [id, n] : nodes) {
    std::string d = fmt::format("{}/sys/devices/system/node/node{}/", root, id);
    std::string cl;
    for (int c : n.cpus) cl += (cl.empty() ? "" : ",") + std::to_string(c);
    put(d + "cpulist", cl + "\n");
    long long kb = (long long)(n.gib * 1024 * 1024);
    put(d + "meminfo",
        fmt::format("Node {} MemTotal:       {} kB\nNode {} MemFree:        {} kB\n", id, kb, id, kb * 9 / 10));
    std::string ds;
    for (auto& [j, m] : nodes) ds += (ds.empty() ? "" : " ") + std::to_string(dist(id, j));
    put(d + "distance", ds + "\n");
    if (n.bw) put(d + "access0/initiators/read_bandwidth", fmt::format("{}\n", n.bw));
  }
  for (int c = 0; c < ncpu; ++c) {
    std::string d = fmt::format("{}/sys/devices/system/cpu/cpu{}/topology/", root, c);
    const int core = smt_off > 0 ? c % smt_off : c;
    put(d + "thread_siblings_list",
        smt_off > 0 ? fmt::format("{},{}\n", core, core + smt_off) : fmt::format("{}\n", c));
    put(d + "physical_package_id", fmt::format("{}\n", socket_of(c)));
  }
  for (size_t i = 0; i < dax_targets.size(); ++i)
    put(fmt::format("{}/sys/bus/dax/devices/dax{}.0/target_node", root, i), fmt::format("{}\n", dax_targets[i]));
  return root;
}

std::vector<int> range(int a, int b) {  // [a, b)
  std::vector<int> r;
  for (int i = a; i < b; ++i) r.push_back(i);
  return r;
}
std::vector<int> cat(std::vector<int> a, const std::vector<int>& b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

// The fake Xeon Max box: 2 sockets × cps cores, Linux numbering (cores 0..cps-1 socket 0, cps..2cps-1 socket 1, SMT
// siblings at +2cps), SNC4 core nodes of cps / 4 cores. Target 9480: cps = 56 (14-core nodes — not a power of two, 224
// CPUs, siblings at +112); the 9462 shape (cps = 32: 8-core nodes, siblings at +64) keeps the discovery generic.
struct Machine {
  const char* name;
  int cps;                              // cores per socket
  int C() const { return cps / 4; }     // cores per SNC4 node
  int smt() const { return 2 * cps; }   // SMT sibling offset
  int ncpu() const { return 4 * cps; }  // logical CPUs
  int socket(int c) const { return (c % smt()) / cps; }
  std::vector<int> quad(int n) const {
    return cat(range(C() * n, C() * n + C()), range(smt() + C() * n, smt() + C() * n + C()));
  }
  std::vector<int> sock(int s) const {
    return cat(range(cps * s, cps * s + cps), range(smt() + cps * s, smt() + cps * s + cps));
  }
  std::string tree(const char* t) const { return fmt::format("{}_{}", name, t); }
};

void show(const char* name, const Topology& t) { fmt::print("{}\n{}", name, t.describe()); }

void run_machine(const Machine& M) {
  fmt::print("==== {}: 2 × {} cores, {} CPUs, SNC4 nodes of {} cores, SMT siblings at +{}\n", M.name, M.cps, M.ncpu(),
             M.C(), M.smt());
  const int C = M.C(), S = M.smt(), N = M.ncpu();
  auto sockf = [&](int c) { return M.socket(c); };

  // 1) HBM-only SNC4: 8 nodes of C cores + 16 GiB HBM each (classic mode)
  {
    std::map<int, FakeNode> nodes;
    for (int n = 0; n < 8; ++n) nodes[n] = {M.quad(n), 16};
    auto dist = [](int a, int b) { return a == b ? 10 : (a / 4 == b / 4 ? 12 : 21); };
    const std::string r = make_tree(M.tree("hbm_only"), nodes, N, S, sockf, dist, {});
    Topology t = discover_topology(r);
    show("HBM-only SNC4", t);
    TEST_CHECK(!t.flat && t.nodes.size() == 8 && t.n_sockets == 2 && !t.has_ddr() && t.n_threads() == 2 * M.cps,
               "classic");
    for (auto& n : t.nodes) {
      TEST_CHECK(n.os_node == n.id && n.cpu_node == n.id && n.ddr_node == -1 && n.socket == n.id / 4, "node {}", n.id);
      TEST_CHECK(
          (int)n.cpus.size() == C && (int)n.smt.size() == C && (int)n.sibling.size() == C && n.cpus[0] == C * n.id,
          "node {} cores", n.id);
      for (size_t i = 0; i < n.cpus.size(); ++i)
        TEST_CHECK(n.sibling[i] == n.cpus[i] + S, "node {} sibling {}", n.id, i);
    }
    // a thread cap (TopologyOptions::threads) that is not a multiple of the node size stays balanced (round robin:
    // nodes differ by <= 1)
    const int cap = 2 * M.cps - 12;
    TopologyOptions capped;
    capped.threads = cap;
    t = discover_topology(r, nullptr, capped);
    {
      size_t lo = SIZE_MAX, hi = 0;
      for (auto& n : t.nodes) {
        lo = std::min(lo, n.cpus.size());
        hi = std::max(hi, n.cpus.size());
        TEST_CHECK(n.sibling.size() == n.cpus.size() && (n.cpus.empty() || n.sibling[0] == n.cpus[0] + S),
                   "capped node {}", n.id);
      }
      TEST_CHECK(t.n_threads() == cap && hi - lo <= 1, "threads {}: {} threads, nodes {}..{}", cap, t.n_threads(), lo,
                 hi);
    }
  }
  // flat SNC4 distances: core nodes 0-7 (DDR), HBM nodes 8-15 (HBM node 8+i in quadrant i)
  auto flat_dist = [](int a, int b) {
    auto quad = [](int n) { return n % 8; };
    auto sock = [](int n) { return (n % 8) / 4; };
    if (a == b) return 10;
    const bool ah = a >= 8, bh = b >= 8;
    if (sock(a) != sock(b)) return ah || bh ? 23 : 21;
    if (ah && bh) return 12;
    if (ah || bh) return quad(a) == quad(b) ? 13 : 14;
    return 12;
  };
  // 2) flat, symmetric DIMMs (SNC4 for DDR and HBM): core nodes with DDR + CPU-less HBM nodes from dax devices
  {
    std::map<int, FakeNode> nodes;
    for (int n = 0; n < 8; ++n) nodes[n] = {M.quad(n), 8};
    for (int n = 8; n < 16; ++n) nodes[n] = {{}, 16};
    Topology t = discover_topology(make_tree(M.tree("flat_sym"), nodes, N, S, sockf, flat_dist, range(8, 16)));
    show("flat SNC4, symmetric DIMMs", t);
    TEST_CHECK(t.flat && t.has_ddr() && t.hbm_nodes == range(8, 16) && t.ddr_nodes == range(0, 8), "classes");
    TEST_CHECK(t.nodes.size() == 8, "{} nodes", t.nodes.size());
    for (auto& n : t.nodes)
      TEST_CHECK(n.os_node == 8 + n.id && n.cpu_node == n.id && n.ddr_node == n.id && (int)n.cpus.size() == C,
                 "node {}", n.id);
    TEST_CHECK(t.node_of_os(3) == 3 && t.node_of_os(11) == 3, "node_of_os");
  }
  // 3) flat, 2 DIMMs per socket (All2All DDR) — layout A: the DDR hangs off one core node per socket, the other core
  // nodes are memoryless; HBM onlined with efi=nosoftreserve (no dax devices)
  {
    std::map<int, FakeNode> nodes;
    for (int n = 0; n < 8; ++n) nodes[n] = {M.quad(n), n % 4 == 0 ? 32.0 : 0.0};
    for (int n = 8; n < 16; ++n) nodes[n] = {{}, 16};
    Topology t = discover_topology(make_tree(M.tree("flat_asym_a"), nodes, N, S, sockf, flat_dist, {}));
    show("flat, asymmetric DDR (layout A)", t);
    TEST_CHECK(t.flat && t.hbm_nodes == range(8, 16) && t.ddr_nodes == std::vector<int>({0, 4}), "classes");
    for (auto& n : t.nodes)
      TEST_CHECK(n.os_node == 8 + n.id && n.ddr_node == (n.id < 4 ? 0 : 4) && n.socket == n.id / 4, "node {}", n.id);
  }
  // 4) layout B: memoryless core nodes, the DDR as CPU-less nodes 8-9, HBM as CPU-less nodes 10-17
  {
    auto distB = [](int a, int b) {
      auto sock = [](int n) { return n < 8 ? n / 4 : (n < 10 ? n - 8 : (n - 10) / 4); };
      auto quad = [](int n) { return n < 8 ? n : n - 10; };
      if (a == b) return 10;
      if (sock(a) != sock(b)) return 23;
      const bool ah = a >= 10, bh = b >= 10, ad = a == 8 || a == 9, bd = b == 8 || b == 9;
      if ((ah && b < 8) || (bh && a < 8)) return quad(a) == quad(b) ? 13 : 14;
      if (ad || bd) return 15;
      return 12;
    };
    std::map<int, FakeNode> nodes;
    for (int n = 0; n < 8; ++n) nodes[n] = {M.quad(n), 0, 0};
    nodes[8] = {{}, 32, 60000};
    nodes[9] = {{}, 32, 60000};
    for (int n = 10; n < 18; ++n) nodes[n] = {{}, 16, 400000};
    // B1: HBM identified by the dax devices
    Topology t = discover_topology(make_tree(M.tree("flat_asym_b1"), nodes, N, S, sockf, distB, range(10, 18)));
    show("flat, asymmetric DDR (layout B, dax)", t);
    TEST_CHECK(t.flat && t.hbm_nodes == range(10, 18) && t.ddr_nodes == std::vector<int>({8, 9}), "classes (dax)");
    for (auto& n : t.nodes) TEST_CHECK(n.os_node == 10 + n.id && n.ddr_node == 8 + n.id / 4, "node {}", n.id);
    // B2: by HMAT bandwidth
    t = discover_topology(make_tree(M.tree("flat_asym_b2"), nodes, N, S, sockf, distB, {}));
    TEST_CHECK(t.flat && t.hbm_nodes == range(10, 18) && t.ddr_nodes == std::vector<int>({8, 9}), "classes (HMAT)");
    // B3: no dax, no HMAT → every memory-only node counts as HBM
    for (auto& [id, n] : nodes) n.bw = 0;
    t = discover_topology(make_tree(M.tree("flat_asym_b3"), nodes, N, S, sockf, distB, {}));
    TEST_CHECK(t.flat && t.hbm_nodes == range(8, 18) && t.ddr_nodes.empty(), "classes (fallback)");
  }
  // 5) flat quadrant: 2 core nodes (one socket's cores each, DDR) + 2 HBM nodes
  {
    std::map<int, FakeNode> nodes;
    nodes[0] = {M.sock(0), 32};
    nodes[1] = {M.sock(1), 32};
    nodes[2] = {{}, 64};
    nodes[3] = {{}, 64};
    auto dist = [](int a, int b) { return a == b ? 10 : (a % 2 == b % 2 ? 13 : (a < 2 && b < 2 ? 21 : 23)); };
    Topology t = discover_topology(make_tree(M.tree("flat_quad"), nodes, N, S, sockf, dist, {2, 3}));
    show("flat quadrant", t);
    TEST_CHECK(t.flat && t.nodes.size() == 2 && t.nodes[0].os_node == 2 && t.nodes[1].os_node == 3 &&
                   t.nodes[0].ddr_node == 0 && t.nodes[1].ddr_node == 1 && (int)t.nodes[0].cpus.size() == M.cps &&
                   t.nodes[1].sibling[0] == M.cps + S,
               "quadrant");
  }
  // 6) cores in one node per socket, HBM in SNC4 (4 equidistant HBM nodes per core node) → split into 8 nodes
  {
    std::map<int, FakeNode> nodes;
    nodes[0] = {M.sock(0), 32};
    nodes[1] = {M.sock(1), 32};
    for (int n = 2; n < 10; ++n) nodes[n] = {{}, 16};
    auto sock = [](int n) { return n < 2 ? n : (n - 2) / 4; };
    auto dist = [&](int a, int b) { return a == b ? 10 : (sock(a) == sock(b) ? 13 : 23); };
    Topology t = discover_topology(make_tree(M.tree("flat_split"), nodes, N, S, sockf, dist, range(2, 10)));
    show("flat, HBM SNC4 under 2 core nodes", t);
    TEST_CHECK(t.flat && t.nodes.size() == 8, "{} nodes", t.nodes.size());
    for (auto& n : t.nodes)
      TEST_CHECK(n.os_node == 2 + n.id && (int)n.cpus.size() == C && n.cpus[0] == C * n.id && (int)n.smt.size() == C &&
                     n.smt[0] == S + C * n.id && n.sibling[0] == S + C * n.id && n.socket == n.id / 4 &&
                     n.ddr_node == n.id / 4,
                 "node {}", n.id);
  }
  // 6b) mixed (SNC4 with all DIMMs on socket 1): socket 0 HBM-only (nodes 0-3 = cores + dax HBM),
  // socket 1 flat (nodes 4-7 = cores + DDR, 8-11 = CPU-less dax HBM). Socket 0 pairs with its own nodes; its DDR tier
  // is the other socket's, spread one DDR node per xeno node.
  {
    auto distM = [](int a, int b) {
      auto sock = [](int n) { return n < 4 ? 0 : 1; };
      auto quad = [](int n) { return n % 4; };
      if (a == b) return 10;
      if (sock(a) != sock(b)) return (a >= 8 || b >= 8) ? 23 : 21;
      if (a < 4 && b < 4) return 14;
      const bool ah = a >= 8, bh = b >= 8;
      if (ah != bh) return quad(a) == quad(b) ? 13 : 14;
      return ah ? 14 : 12;
    };
    std::map<int, FakeNode> nodes;
    for (int n = 0; n < 4; ++n) nodes[n] = {M.quad(n), 16, 869100};
    for (int n = 4; n < 8; ++n) nodes[n] = {M.quad(n), 16, 262100};
    for (int n = 8; n < 12; ++n) nodes[n] = {{}, 16, 869100};
    for (const bool dax : {true, false}) {
      Topology t = discover_topology(make_tree(M.tree(dax ? "mixed_dax" : "mixed_hmat"), nodes, N, S, sockf, distM,
                                               dax ? cat(range(0, 4), range(8, 12)) : std::vector<int>{}));
      if (dax) show("mixed: socket 0 HBM-only, socket 1 flat", t);
      TEST_CHECK(t.flat && t.hbm_nodes == cat(range(0, 4), range(8, 12)) && t.ddr_nodes == range(4, 8),
                 "mixed classes ({})", dax ? "dax" : "HMAT");
      TEST_CHECK(t.nodes.size() == 8 && t.n_sockets == 2, "mixed: {} nodes", t.nodes.size());
      for (auto& n : t.nodes) {
        TEST_CHECK(n.os_node == (n.id < 4 ? n.id : 4 + n.id) && n.cpu_node == n.id && n.socket == n.id / 4 &&
                       (int)n.cpus.size() == C && n.ddr_node == 4 + n.id % 4,
                   "mixed node {}: mem {} ddr {}", n.id, n.os_node, n.ddr_node);
        // every node's DDR pool = the 4 DDR nodes of socket 1 (one fit group), its own DDR node the first choice
        TEST_CHECK(n.ddr_pool == range(4, 8), "mixed node {}: {} DDR nodes in the pool", n.id, n.ddr_pool.size());
      }
    }
  }
}

// NodeArena (every block stays open, first fit): random request sizes around the chunk — every span inside one
// block, aligned, disjoint (each filled with its own byte, all checked at the end), used() == the sum, and the idle
// bytes bounded by one chunk per block that ended up below a chunk + the 2 MiB rounding of the own-block requests;
// the same for an interleaved arena (kArenaInterleaved, here one kernel node: placement is the policy's)
void test_arena() {
  for (int node : {-1, kArenaInterleaved}) {
    const size_t chunk = size_t(8) << 20, M = size_t(2) << 20;
    NodeArena a(node, chunk);
    struct Span {
      uint8_t* p;
      size_t n;
    };
    std::vector<Span> sp;
    uint64_t x = 0x9E3779B97F4A7C15ull;
    size_t sum = 0, big = 0;
    for (int i = 0; i < 300; ++i) {
      x ^= x << 13, x ^= x >> 7, x ^= x << 17;
      const size_t n = i % 37 == 5 ? chunk + (x % (3 * chunk)) : 64 + x % (chunk / 3);
      const size_t al = i % 5 == 0 ? 4096 : 64;
      uint8_t* p = (uint8_t*)a.alloc(n, al);
      TEST_CHECK(((uintptr_t)p & (al - 1)) == 0, "arena alignment {}", al);
      memset(p, (int)(i & 0xFF), n);
      sp.push_back({p, n});
      sum += n;
      big += n > chunk;
    }
    bool ok = true;
    for (size_t i = 0; i < sp.size() && ok; ++i)
      for (size_t k = 0; k < sp[i].n && ok; k += 997)
        ok = sp[i].p[k] == (uint8_t)(i & 0xFF) && sp[i].p[sp[i].n - 1] == (uint8_t)(i & 0xFF);
    TEST_CHECK(ok, "arena spans overlap");
    TEST_CHECK(a.used() == sum, "arena used {}, sum {}", a.used(), sum);
    // first fit: the requests below a chunk fill the chunk-sized blocks to within one request (< chunk / 3) of full
    TEST_CHECK(a.capacity() <= sum + big * M + (sum / chunk + 2) * (chunk / 3), "arena idle {} of {}",
               a.capacity() - sum, a.capacity());
    fmt::print("  arena node {}: {} requests, {:.1f} MiB used, {:.1f} MiB mapped\n", node, sp.size(), sum / 1048576.0,
               a.capacity() / 1048576.0);
  }
}

// node_alloc_tiered (io/pack.cpp load_direct): 1 GiB + 3 MiB is one 1 GiB hugetlb page + a 2 MiB-page tail of 4 MiB
// when the 1 GiB pool has a free page (the pool counters drop by exactly 1 and, with a 2 MiB pool, 2; restored by
// node_free), else the 2 MiB-page fallback of 1 GiB + 4 MiB — never node_alloc's rounding up to 2 GiB, which the
// planner's pack_alloc_rounding (≤ 2 MiB) does not count. Below 1 GiB: 2 MiB rounding. interleaved_node_alloc: whole
// node rounds (nodes × 2 MiB), aligned to one (every node holds exactly 1 / nodes of each block).
long hugetlb_free(const char* kb) {
  FILE* f = fopen(fmt::format("/sys/kernel/mm/hugepages/hugepages-{}kB/free_hugepages", kb).c_str(), "r");
  long v = -1;
  if (f) {
    if (fscanf(f, "%ld", &v) != 1) v = -1;
    fclose(f);
  }
  return v;
}

void test_tiered() {
  const size_t G = size_t(1) << 30, M = size_t(2) << 20;
  for (size_t bytes : {G + 3 * (M / 2), G / 2 + 12345}) {
    const long g0 = hugetlb_free("1048576"), m0 = hugetlb_free("2048");
    NodeAlloc a = node_alloc_tiered(0, bytes);
    const long g1 = hugetlb_free("1048576"), m1 = hugetlb_free("2048");
    const bool one_g = bytes >= G && g0 > 0;
    TEST_CHECK(a.size == (bytes + M - 1) / M * M, "tiered {}: mapped {}, expected the 2 MiB rounding {}", bytes, a.size,
               (bytes + M - 1) / M * M);
    TEST_CHECK((a.kind == PageKind::Huge1G) == one_g, "tiered {}: {} pages with {} free 1 GiB pages", bytes,
               page_kind_name(a.kind), g0);
    if (one_g) {
      TEST_CHECK(g0 - g1 == 1, "tiered: {} 1 GiB pages taken", g0 - g1);
      if (m0 >= 2) TEST_CHECK(m0 - m1 == 2, "tiered: {} 2 MiB pages taken for the tail", m0 - m1);
    }
    volatile uint8_t* p = (volatile uint8_t*)a.ptr;
    for (size_t o = 0; o < a.size; o += 4096) p[o] = (uint8_t)(o >> 12);
    bool ok = true;
    for (size_t o = 0; o < a.size && ok; o += 4096) ok = p[o] == (uint8_t)(o >> 12);
    TEST_CHECK(ok, "tiered {}: pages not distinct", bytes);
    const size_t mapped = a.size;
    node_free(a);
    TEST_CHECK(hugetlb_free("1048576") == g0 && hugetlb_free("2048") == m0, "tiered: hugetlb pages not returned");
    fmt::print("  node_alloc_tiered({}): {} pages, {} B mapped (free 1 GiB pages {} -> {}, 2 MiB {} -> {})\n", bytes,
               page_kind_name(a.kind), mapped, g0, g1, m0, m1);
  }
  // the split itself with the pool sizes a host can give at runtime (a 1 GiB page needs 1 GiB of contiguous free
  // memory): arm64 32 MiB + 64 KiB, x86 hosts have only 1 GiB / 2 MiB (skipped without both pools)
  if (hugetlb_free("32768") >= 2 && hugetlb_free("64") >= 2) {
    const size_t B = size_t(32) << 20, S = size_t(64) << 10, bytes = 2 * B + 100 * 1024;
    const long b0 = hugetlb_free("32768"), s0 = hugetlb_free("64");
    NodeAlloc a = node_alloc_tiered_pages(0, bytes, 25, 16);
    const long b1 = hugetlb_free("32768"), s1 = hugetlb_free("64");
    TEST_CHECK(a.kind == PageKind::Huge1G && a.size == 2 * B + 2 * S && (uintptr_t)a.ptr % B == 0,
               "tiered 32M+64K: {}, {} B at {}", page_kind_name(a.kind), a.size, fmt::ptr(a.ptr));
    TEST_CHECK(b0 - b1 == 2 && s0 - s1 == 2, "tiered 32M+64K: took {} big, {} small pages", b0 - b1, s0 - s1);
    volatile uint8_t* p = (volatile uint8_t*)a.ptr;
    for (size_t o = 0; o < a.size; o += 4096) p[o] = (uint8_t)(o >> 12);
    bool ok = true;
    for (size_t o = 0; o < a.size && ok; o += 4096) ok = p[o] == (uint8_t)(o >> 12);
    TEST_CHECK(ok, "tiered 32M+64K: pages not distinct");
    node_free(a);
    TEST_CHECK(hugetlb_free("32768") == b0 && hugetlb_free("64") == s0, "tiered 32M+64K: pages not returned");
    fmt::print("  node_alloc_tiered_pages({}, 32 MiB + 64 KiB): hugetlb 32 MiB {} -> {}, 64 KiB {} -> {}\n", bytes, b0,
               b1, s0, s1);
  } else {
    fmt::print("  node_alloc_tiered_pages: no 32 MiB + 64 KiB hugetlb pools here, skipped\n");
  }
  NodeAlloc b = interleaved_node_alloc(5 << 20);
  const size_t nodes = std::max<size_t>(1, [] {
    std::set<int> s;
    for (auto& n : topology().nodes)
      if (n.os_node >= 0) s.insert(n.os_node);
    return s.size();
  }());
  TEST_CHECK(b.size % (nodes * M) == 0 && (uintptr_t)b.ptr % (nodes * M) == 0,
             "interleaved block {} B at {}: not whole {}-node rounds", b.size, fmt::ptr(b.ptr), nodes);
  node_free(b);
}

}  // namespace

// Storage locality (block_dev_numa_node) on a fake sysfs: NVMe partitions behind PCI functions of nodes 0 / 1 / none,
// md arrays over one node's drives and over both sockets', an NVMe multipath head (virtual) with a partition, a loop
// device. The target's two Optanes hang off CPU0: the Engram I/O thread follows them (model/dsv4_engram.cpp).
void test_block_numa() {
  const std::string root = fmt::format("{}/blockdev", g_tmp);
  const std::string dev = root + "/sys/devices";
  auto link = [&](const std::string& target, const std::string& at) {
    mkdirs(at.substr(0, at.rfind('/')));
    XENO_CHECK(symlink(target.c_str(), at.c_str()) == 0, "symlink {}", at);
  };
  // PCI function `fn` (numa_node `numa`, "" = no attribute) with NVMe controller `c`, namespace 1, partitions p1..np
  auto nvme = [&](const std::string& fn, const char* numa, int c, int np) {
    if (*numa) put(dev + "/" + fn + "/numa_node", std::string(numa) + "\n");
    const std::string ns = fmt::format("{}/{}/nvme/nvme{}/nvme{}n1", dev, fn, c, c);
    mkdirs(ns + "/slaves");  // whole disks carry empty slaves/ and holders/ directories
    mkdirs(ns + "/holders");
    link(ns, fmt::format("{}/sys/dev/block/259:{}", root, c * 16));
    for (int p = 1; p <= np; ++p) {
      mkdirs(fmt::format("{}/nvme{}n1p{}", ns, c, p));
      link(fmt::format("{}/nvme{}n1p{}", ns, c, p), fmt::format("{}/sys/dev/block/259:{}", root, c * 16 + p));
    }
    return ns;
  };
  const std::string n0 = nvme("pci0000:00/0000:00:01.0/0000:01:00.0", "0", 0, 2);
  const std::string n1 = nvme("pci0000:00/0000:00:01.1/0000:02:00.0", "0", 1, 1);
  const std::string n2 = nvme("pci0000:80/0000:80:01.0/0000:81:00.0", "1", 2, 1);
  nvme("pci0000:c0/0000:c0:01.0/0000:c1:00.0", "-1", 3, 0);  // firmware without proximity info
  nvme("pci0000:d0/0000:d0:01.0/0000:d1:00.0", "", 4, 0);
  // md0: RAID 0 over both drives of node 0; md1: one drive per socket
  link(n0 + "/nvme0n1p2", dev + "/virtual/block/md0/slaves/nvme0n1p2");
  link(n1 + "/nvme1n1p1", dev + "/virtual/block/md0/slaves/nvme1n1p1");
  link(dev + "/virtual/block/md0", root + "/sys/dev/block/9:0");
  mkdirs(dev + "/virtual/block/md0/md0p1");
  link(dev + "/virtual/block/md0/md0p1", root + "/sys/dev/block/259:100");
  link(n0 + "/nvme0n1p1", dev + "/virtual/block/md1/slaves/nvme0n1p1");
  link(n2 + "/nvme2n1p1", dev + "/virtual/block/md1/slaves/nvme2n1p1");
  link(dev + "/virtual/block/md1", root + "/sys/dev/block/9:1");
  // NVMe native multipath: the head lives under virtual/, its path device under the controller of node 1
  const std::string path5 = dev + "/pci0000:80/0000:80:02.0/0000:82:00.0/nvme/nvme5/nvme5c5n1";
  put(dev + "/pci0000:80/0000:80:02.0/0000:82:00.0/numa_node", "1\n");
  mkdirs(path5);
  const std::string head = dev + "/virtual/nvme-subsystem/nvme-subsys5/nvme5n1";
  link(path5, head + "/multipath/nvme5c5n1");
  link(head, root + "/sys/dev/block/259:80");
  mkdirs(head + "/nvme5n1p1");
  link(head + "/nvme5n1p1", root + "/sys/dev/block/259:81");
  mkdirs(dev + "/virtual/block/loop0");
  link(dev + "/virtual/block/loop0", root + "/sys/dev/block/7:0");

  struct Case {
    unsigned ma, mi;
    int want;
    const char* what;
  };
  for (const Case& k : std::vector<Case>{{259, 0, 0, "disk, node 0"},
                                         {259, 2, 0, "partition, node 0"},
                                         {259, 33, 1, "partition, node 1"},
                                         {259, 48, -1, "numa_node -1"},
                                         {259, 64, -1, "no numa_node"},
                                         {9, 0, 0, "md over node 0's drives"},
                                         {259, 100, 0, "md partition"},
                                         {9, 1, -1, "md over both sockets"},
                                         {259, 80, 1, "multipath head"},
                                         {259, 81, 1, "multipath head partition"},
                                         {7, 0, -1, "loop"},
                                         {8, 0, -1, "no such device"}}) {
    const int got = block_dev_numa_node(root, k.ma, k.mi);
    TEST_CHECK(got == k.want, "block {}:{} ({}): node {}, expected {}", k.ma, k.mi, k.what, got, k.want);
  }
  fmt::print("block device NUMA nodes OK unless listed above\n");
}

int main() {
  test_arena();
  test_tiered();
  char tmpl[] = "/tmp/xeno_topo_XXXXXX";
  XENO_CHECK(mkdtemp(tmpl), "mkdtemp");
  g_tmp = tmpl;
  run_machine({"xeon_max_9480", 56});  // the target: 14-core SNC4 nodes, 224 CPUs
  run_machine({"xeon_max_9462", 32});  // 8-core nodes, 128 CPUs
  test_block_numa();
  fmt::print("this machine: storage of {} on kernel node {}\n", tmpl, file_numa_node(tmpl));
  // the real machine
  fmt::print("this machine:\n{}", topology().describe());
  std::error_code ec;
  std::filesystem::remove_all(tmpl, ec);
  if (ec) fmt::print("(could not remove {}: {})\n", tmpl, ec.message());
  return test_finish("TOPOLOGY OK");
}
