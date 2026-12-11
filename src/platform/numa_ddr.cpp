// The DDR tier (flat mode): node-near DDR blocks, interleaved / bound DDR mappings, staging copies. Without DDR
// nodes every function falls back to node memory. Reported to Tracy in the "DDR" pool (node memory without DDR).
#include <numa.h>
#include <numaif.h>
#include <sys/mman.h>

#include <algorithm>
#include <cerrno>
#include <cstring>

#include "core/check.h"
#include "core/log.h"
#include "platform/numa_impl.h"

#ifndef MAP_HUGE_SHIFT
#define MAP_HUGE_SHIFT 26
#endif
#ifndef MAP_HUGE_1GB
#define MAP_HUGE_1GB (30 << MAP_HUGE_SHIFT)
#endif

namespace xeno {

static bool ddr_big(size_t bytes) { return bytes >= (size_t(1) << 29); }  // alloc_on takes 1 GiB pages for it

bool ddr_home_fits(int node, size_t bytes) {
  const Topology& t = topology();
  if (t.ddr_nodes.empty() || node < 0 || node >= (int)t.nodes.size() || t.nodes[node].ddr_pool.size() < 2) return true;
  const int own = t.nodes[node].ddr_node;
  // A block of 1 GiB pages: only while the node has one free (the regular pages of a node with a 1 GiB pool are what
  // its OS and the runtime live on). Regular pages: while 1 GiB stays free after the request.
  bool pool1g = false;
  const long long g1 = os_node_free_1g(own, &pool1g);
  if (ddr_big(bytes) && pool1g) return (g1 << 30) >= (long long)bytes;
  return os_node_free_now(own) >= (long long)(bytes + (size_t(1) << 30));
}

bool ddr_pool_has_1g(int node) {
  const Topology& t = topology();
  if (t.ddr_nodes.empty() || node < 0 || node >= (int)t.nodes.size() || t.nodes[node].ddr_pool.size() < 2) return true;
  for (int d : t.nodes[node].ddr_pool)
    if (os_node_free_1g(d) > 0) return true;
  return false;
}

NodeAlloc ddr_alloc(int node, size_t bytes, bool thp_ok) {
  const Topology& t = topology();
  if (t.ddr_nodes.empty()) return node_alloc(node, bytes, thp_ok, thp_ok);  // no DDR: node memory
  ZoneScopedN("ddr alloc");
  ZoneValue(bytes);
  int os = (node >= 0 && node < (int)t.nodes.size()) ? t.nodes[node].ddr_node : -1;
  if (os < 0) os = t.ddr_nodes[0];
  if (node >= 0 && node < (int)t.nodes.size() && t.nodes[node].ddr_pool.size() > 1 && !ddr_home_fits(node, bytes)) {
    // The node's own DDR node while it can hold the request (each DIMM serves the nodes that belong to it); past
    // that a block of 1 GiB pages goes to the pool's node with the most free ones, anything else to the node with the
    // most free memory (what is left of a DIMM under its 1 GiB pool is a GB or two, and a bound populate that overruns
    // it is killed, not failed). Placing every block by most room would rotate a node's blocks over the DIMMs and
    // leave one DIMM serving several nodes in a layer.
    long long best = -1;
    if (ddr_big(bytes))
      for (int d : t.nodes[node].ddr_pool) {
        const long long g = os_node_free_1g(d);
        if (g > 0 && g > best) best = g, os = d;
      }
    if (best < 0)
      for (int d : t.nodes[node].ddr_pool) {
        const long long room = os_node_free_now(d);
        if (room > best) best = room, os = d;
      }
  }
  NodeAlloc a = alloc_on(os, bytes, true, thp_ok);  // 1 GiB pages only if the admin reserved some on the DDR node
  a.node = node;
  a.ddr = true;
  trace::alloc(a.ptr, a.size, trace::kMemDdr);
  return a;
}

void* ddr_interleaved_alloc(size_t bytes) {
  const Topology& t = topology();
  const size_t sz = round_up(std::max<size_t>(bytes, 1), (size_t)4096);
  void* p = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  XENO_CHECK(p != MAP_FAILED, "ddr_interleaved_alloc({}) failed", bytes);
  if (sz >= (size_t(2) << 20)) madvise(p, sz, MADV_HUGEPAGE);
  if (!t.ddr_nodes.empty()) {
    if (t.ddr_nodes.size() == 1)
      bind_range(p, sz, t.ddr_nodes[0]);
    else
      interleave_range(p, sz, std::set<int>(t.ddr_nodes.begin(), t.ddr_nodes.end()));
  } else {
    interleave_range(p, sz, xeno_mem_nodes());
  }
  trace::alloc(p, sz, ddr_trace_pool());
  return p;
}

void ddr_interleaved_free(void* p, size_t bytes) {
  if (!p) return;
  trace::free(p, ddr_trace_pool());
  munmap(p, round_up(std::max<size_t>(bytes, 1), (size_t)4096));
}

// An interleave policy faulted lazily is no promise: with a DDR node at its watermark the pages go to HBM. Here every
// DDR node takes an equal contiguous part, MPOL_BIND, populated and pinned at allocation: the bytes are where the
// plan put them, or the load fails at this point instead of a node running out later.
void* ddr_bound_alloc(size_t bytes) {
  const Topology& t = topology();
  if (t.ddr_nodes.size() < 2) return ddr_interleaved_alloc(bytes);
  ZoneScopedN("ddr bound alloc");
  ZoneValue(bytes);
  const size_t page = size_t(2) << 20, n = t.ddr_nodes.size();
  const size_t part = round_up((round_up(std::max<size_t>(bytes, 1), (size_t)4096) + n - 1) / n, page);
  const size_t sz = part * n;
  void* p = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  XENO_CHECK(p != MAP_FAILED, "ddr_bound_alloc({}) failed", bytes);
  madvise(p, sz, MADV_HUGEPAGE);
  for (size_t i = 0; i < n; ++i) {
    char* q = (char*)p + i * part;
    XENO_CHECK(bind_range(q, part, t.ddr_nodes[i]), "ddr_bound_alloc: mbind to DDR node {} failed", t.ddr_nodes[i]);
    if (madvise(q, part, MADV_POPULATE_WRITE) != 0) touch(q, part, 4096);
    pin_pages(q, part);
  }
  trace::alloc(p, sz, trace::kMemDdr);
  return p;
}

void ddr_bound_free(void* p, size_t bytes) {
  const Topology& t = topology();
  if (t.ddr_nodes.size() < 2) return ddr_interleaved_free(p, bytes);
  if (!p) return;
  const size_t page = size_t(2) << 20, n = t.ddr_nodes.size();
  trace::free(p, trace::kMemDdr);
  munmap(p, round_up((round_up(std::max<size_t>(bytes, 1), (size_t)4096) + n - 1) / n, page) * n);
}

void* ddr_staging_alloc(size_t bytes, size_t* mapped) {
  ZoneScopedN("ddr staging alloc");
  ZoneValue(bytes);
  const Topology& t = topology();
  const size_t s4 = round_up(std::max<size_t>(bytes, 1), (size_t)4096);
  if (t.ddr_nodes.empty() || numa_available() < 0) {
    void* p = mmap(nullptr, s4, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    XENO_CHECK(p != MAP_FAILED, "ddr_staging_alloc({}) failed", bytes);
    *mapped = s4;
    trace::alloc(p, s4, ddr_trace_pool());
    return p;
  }
  unsigned long mask[16] = {0};
  for (int n : t.ddr_nodes) mask[n / 64] |= 1UL << (n % 64);
  const int mode = t.ddr_nodes.size() > 1 ? MPOL_INTERLEAVE : MPOL_BIND;
  // 1 GiB pages from the DDR nodes' pools, spread over them; populated here, so an exhausted pool fails the populate
  // (and the 4 KiB path takes over) instead of a later fault.
  const size_t s1 = round_up(bytes, size_t(1) << 30);
  void* p = mmap(nullptr, s1, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_HUGE_1GB, -1, 0);
  if (p != MAP_FAILED) {
    if (mbind(p, s1, mode, mask, 1024, 0) == 0 && madvise(p, s1, MADV_POPULATE_WRITE) == 0) {
      *mapped = s1;
      trace::alloc(p, s1, trace::kMemDdr);
      return p;
    }
    munmap(p, s1);
  }
  // 4 KiB / THP pages bound to the DDR nodes (MPOL_BIND: never node memory, whatever the faulting thread's policy)
  p = mmap(nullptr, s4, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  XENO_CHECK(p != MAP_FAILED, "ddr_staging_alloc({}) failed", bytes);
  if (s4 >= (size_t(2) << 20)) madvise(p, s4, MADV_HUGEPAGE);
  if (mbind(p, s4, MPOL_BIND, mask, 1024, 0) != 0) spdlog::warn("ddr_staging_alloc: mbind failed: {}", strerror(errno));
  *mapped = s4;
  trace::alloc(p, s4, trace::kMemDdr);
  return p;
}

void ddr_staging_free(void* p, size_t mapped) {
  if (!p) return;
  trace::free(p, ddr_trace_pool());
  munmap(p, mapped);
}

}  // namespace xeno
