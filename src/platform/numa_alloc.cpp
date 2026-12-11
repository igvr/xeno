// Node memory: node-bound hugepage allocations, interleaved and striped mappings, the bump arena. Every mapping is
// bound (mbind) before its first touch, populated at allocation where the placement matters, and reported to Tracy
// in the "node memory" pool.
#include <fmt/format.h>
#include <numa.h>
#include <numaif.h>
#include <sys/mman.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <thread>

#include "core/check.h"
#include "core/log.h"
#include "platform/numa_impl.h"
#if defined(__SANITIZE_ADDRESS__)
#include <sanitizer/asan_interface.h>
#endif

#ifndef MAP_HUGE_SHIFT
#define MAP_HUGE_SHIFT 26
#endif
#ifndef MAP_HUGE_1GB
#define MAP_HUGE_1GB (30 << MAP_HUGE_SHIFT)
#endif
#ifndef MAP_HUGE_2MB
#define MAP_HUGE_2MB (21 << MAP_HUGE_SHIFT)
#endif

namespace xeno {

const char* page_kind_name(PageKind k) {
  switch (k) {
    case PageKind::Huge1G:
      return "1G";
    case PageKind::Huge2M:
      return "2M";
    case PageKind::THP:
      return "THP";
    default:
      return "4K";
  }
}

// ---- placement primitives

bool bind_range(void* p, size_t sz, int os_node) {
  if (os_node < 0 || numa_available() < 0) return true;
  unsigned long mask[16] = {0};
  mask[os_node / 64] |= 1UL << (os_node % 64);
  return mbind(p, sz, MPOL_BIND, mask, 1024, MPOL_MF_STRICT | MPOL_MF_MOVE) == 0;
}

void interleave_range(void* p, size_t sz, const std::set<int>& os_nodes) {
  if (os_nodes.size() < 2 || numa_available() < 0) return;
  unsigned long mask[16] = {0};
  for (int n : os_nodes) mask[n / 64] |= 1UL << (n % 64);
  if (mbind(p, sz, MPOL_INTERLEAVE, mask, 1024, 0) != 0)
    spdlog::warn("mbind(MPOL_INTERLEAVE) failed: {}", strerror(errno));
}

std::set<int> xeno_mem_nodes() {
  std::set<int> s;
  for (auto& n : topology().nodes)
    if (n.os_node >= 0) s.insert(n.os_node);
  return s;
}

void touch(void* p, size_t sz, size_t page) {
  volatile char* c = (volatile char*)p;
  for (size_t o = 0; o < sz; o += page) c[o] = 0;
}

// Populated pages must stay where they were placed. On Linux >= 6.12 a transparent huge page with more than
// khugepaged/max_ptes_none zero-filled 4 KiB pages is "underused": under memory pressure on its node it is split and
// the zero pages are freed (thp shrink_underused). Buffers populated at load and first written much later are
// exactly that; they would fault in again later, when every node is at its watermark, possibly on another node.
// mlock exempts a mapping (VM_LOCKED). A failed mlock (RLIMIT_MEMLOCK) is reported once and otherwise harmless.
void pin_pages(void* p, size_t sz) {
  if (!p || !sz) return;
  if (mlock(p, sz) != 0) {
    static std::atomic<bool> warned{false};
    if (!warned.exchange(true))
      spdlog::warn(
          "mlock of {} bytes failed ({}): populated buffers can be reclaimed while still zero and fault in on "
          "another node later (raise RLIMIT_MEMLOCK: ulimit -l unlimited / LimitMEMLOCK=infinity)",
          sz, strerror(errno));
  }
}

// The CPUs of the xeno node nearest to kernel node `os` (a DDR node: of its socket); nullptr when unknown.
static const std::vector<int>* cpus_near(int os) {
  if (os < 0 || numa_available() < 0) return nullptr;
  const std::vector<int>* best = nullptr;
  int bd = 0;
  for (const NumaNode& n : topology().nodes) {
    if (n.cpus.empty()) continue;
    const int from = numa_node_of_cpu(n.cpus[0]), d = from < 0 ? 0 : numa_distance(from, os);
    if (d > 0 && (!best || d < bd)) best = &n.cpus, bd = d;
  }
  return best;
}

// MADV_POPULATE_WRITE of a range bound to kernel node `os`, by CPUs near its memory: the kernel clears the pages on
// the CPU that populates them, and from the other socket that takes several times as long. 1 GiB hugetlb pages are
// reserved from the node's pool already, so the node's CPUs clear them side by side; other pages come out of the
// node's free memory, of which every allocating CPU keeps some parked: one CPU. The calling thread's CPUs and memory
// policy stay as they were. True: every page is there.
static bool populate_near(void* p, size_t sz, int os, size_t page) {
  ZoneScopedN("populate pages");
  ZoneValue(sz);
  const std::vector<int>* cpus = cpus_near(os);
  if (!cpus) return madvise(p, sz, MADV_POPULATE_WRITE) == 0;
  const size_t n = page == size_t(1) << 30 ? sz / page : 1, step = n > 1 ? page : sz;
  const size_t nt = std::min(n, cpus->size());
  std::atomic<size_t> next{0};
  std::atomic<bool> ok{true};
  std::vector<std::thread> th;
  for (size_t t = 0; t < nt; ++t)
    th.emplace_back([&, t] {
      pin_thread_to_cpu((*cpus)[t]);
      for (size_t i; ok.load(std::memory_order_relaxed) && (i = next.fetch_add(1)) < n;)
        if (madvise((char*)p + i * step, step, MADV_POPULATE_WRITE) != 0) ok.store(false);
    });
  for (auto& t : th) t.join();
  return ok.load();
}

NodeAlloc alloc_on(int os_node, size_t bytes, bool allow_1g, bool thp_ok) {
  NodeAlloc a;
  if (allow_1g && bytes >= (size_t(1) << 29)) {  // 1 GiB hugetlb
    size_t sz = round_up(bytes, size_t(1) << 30);
    void* p =
        mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_HUGE_1GB, -1, 0);
    if (p != MAP_FAILED) {
      // populated here: a hugetlb fault on an exhausted pool would be a SIGBUS later (MAP_POPULATE would populate
      // before the mbind)
      if (bind_range(p, sz, os_node) && populate_near(p, sz, os_node, size_t(1) << 30)) {
        a.ptr = p;
        a.size = sz;
        a.kind = PageKind::Huge1G;
        return a;
      }
      munmap(p, sz);
    }
  }
  if (thp_ok && bytes >= (size_t(1) << 21)) {  // 2 MiB hugetlb
    size_t sz = round_up(bytes, size_t(1) << 21);
    void* p =
        mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_HUGE_2MB, -1, 0);
    if (p != MAP_FAILED) {
      if (bind_range(p, sz, os_node) && populate_near(p, sz, os_node, size_t(1) << 21)) {
        a.ptr = p;
        a.size = sz;
        a.kind = PageKind::Huge2M;
        return a;
      }
      munmap(p, sz);
    }
  }
  size_t sz = round_up(bytes, size_t(1) << 21);
  void* p = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  XENO_CHECK(p != MAP_FAILED, "mmap of {} bytes failed", sz);
  bool thp = thp_ok && madvise(p, sz, MADV_HUGEPAGE) == 0;
  if (!thp_ok) madvise(p, sz, MADV_NOHUGEPAGE);
  bind_range(p, sz, os_node);
  if (!populate_near(p, sz, os_node, 4096)) touch(p, sz, 4096);
  pin_pages(p, sz);  // (hugetlb pages are never reclaimed)
  a.ptr = p;
  a.size = sz;
  a.kind = thp ? PageKind::THP : PageKind::Normal;
  return a;
}

// ---- node allocations

NodeAlloc node_alloc(int node, size_t bytes, bool allow_1g, bool thp_ok) {
  ZoneScopedN("node alloc");
  ZoneValue(bytes);
  const Topology& t = topology();
  int os_node = (node >= 0 && node < (int)t.nodes.size()) ? t.nodes[node].os_node : -1;
  NodeAlloc a = alloc_on(os_node, bytes, allow_1g, thp_ok);
  a.node = node;
  trace::alloc(a.ptr, a.size, trace::kMemNode);
  return a;
}

NodeAlloc node_alloc_tiered(int node, size_t bytes) {
  constexpr size_t G = size_t(1) << 30, M = size_t(2) << 20;
  const size_t g = bytes & ~(G - 1), tail = round_up(bytes - g, M);
  if (!g) return node_alloc(node, bytes, false);  // under 1 GiB: 2 MiB pages only (no rounding up to a 1 GiB page)
  if (!tail) return node_alloc(node, bytes);      // whole GiBs: nothing to split
  return node_alloc_tiered_pages(node, bytes, 30, 21);
}

// Reads the number of free hugetlb pages of `page_bytes` on kernel node os; -1 when unknown.
static long free_hugepages(int os, size_t page_bytes) {
  const std::string path =
      fmt::format("/sys/devices/system/node/node{}/hugepages/hugepages-{}kB/free_hugepages", os, page_bytes >> 10);
  FILE* f = fopen(path.c_str(), "r");
  long fr = -1;
  if (f) {
    if (fscanf(f, "%ld", &fr) != 1) fr = -1;
    fclose(f);
  }
  return fr;
}

NodeAlloc node_alloc_tiered_pages(int node, size_t bytes, int big_log2, int small_log2) {
  ZoneScopedN("node alloc tiered");
  ZoneValue(bytes);
  const size_t G = size_t(1) << big_log2, M = size_t(1) << small_log2;
  const int big_flag = MAP_HUGETLB | (big_log2 << MAP_HUGE_SHIFT),
            small_flag = MAP_HUGETLB | (small_log2 << MAP_HUGE_SHIFT);
  const size_t g = bytes & ~(G - 1), tail = round_up(bytes - g, M);
  XENO_CHECK(g && tail, "node_alloc_tiered_pages({}): needs a whole big page and a tail", bytes);
  const Topology& t = topology();
  const int os = (node >= 0 && node < (int)t.nodes.size()) ? t.nodes[node].os_node : -1;
  // Without big pages for the whole-GiB part: the region in small pages, never node_alloc's rounding of the whole
  // region up to big pages (the placement plan counts at most one small page of rounding).
  auto fallback = [&](const char* why) {
    spdlog::warn(
        "node {}: {} in {} pages failed ({}): 2 MiB pages instead (1 GiB pages reserved for it stay idle in "
        "the pool; check the reservation / HugePages_Free per node)",
        node, human_bytes((double)bytes), human_bytes((double)G), why);
    return node_alloc(node, bytes, false);
  };
  // As many big pages as the node's pool has free (a pool reserved after memory fragmented holds fewer than the
  // region's whole GiBs; left idle they would be lost), the rest of the whole GiBs and the tail in small pages.
  size_t nbig = g / G;
  if (os >= 0) {
    const long fr = free_hugepages(os, G);
    if (fr >= 0 && (size_t)fr < nbig) {
      if (fr == 0) return fallback("no free page on its node");
      spdlog::warn(
          "node {}: {} of the {} whole {} of {} in {} pages (the node's pool has {} free), the rest in {} pages", node,
          fr, nbig, human_bytes((double)G), human_bytes((double)bytes), human_bytes((double)G), fr,
          human_bytes((double)M));
      nbig = (size_t)fr;
    }
  }
  const size_t gb = nbig * G, rest = g - gb + tail;
  // A G-aligned range of gb + rest bytes inside our own PROT_NONE reservation: both parts are mapped over it with
  // MAP_FIXED (the range is ours: no other mapping can be replaced, no concurrent mmap can take it), the slack
  // unmapped.
  const size_t span = g + tail + G;
  char* r = (char*)mmap(nullptr, span, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (r == (char*)MAP_FAILED) return fallback("address reservation");
  char* p = (char*)round_up((uintptr_t)r, G);
  char* q = p + gb;
  if (p > r) munmap(r, p - r);
  if (r + span > q + rest) munmap(q + rest, r + span - (q + rest));
  auto release = [&] { munmap(p, gb + rest); };  // whatever is mapped there now (holes are fine)
  auto map_at = [](char* at, size_t sz, int extra) {
    return mmap(at, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | extra, -1, 0) == at;
  };
  if (!map_at(p, gb, big_flag)) {  // hugetlb reserves the pool pages at mmap: no free big page
    release();
    return fallback("no free page");
  }
  if (!bind_range(p, gb, os) || !populate_near(p, gb, os, G)) {  // the free pages are on another node
    release();
    return fallback("no page on its node");
  }
  bool huge2m = map_at(q, rest, small_flag);
  if (huge2m && (!bind_range(q, rest, os) || !populate_near(q, rest, os, M))) huge2m = false;
  if (!huge2m) {  // the rest in regular pages (THP), as alloc_on's last resort
    if (!map_at(q, rest, 0)) {
      release();
      return fallback("tail mapping");
    }
    madvise(q, rest, MADV_HUGEPAGE);
    bind_range(q, rest, os);
    if (!populate_near(q, rest, os, 4096)) touch(q, rest, 4096);
    pin_pages(q, rest);
  }
  NodeAlloc a;
  a.ptr = p;
  a.size = gb + rest;
  a.kind = PageKind::Huge1G;
  a.node = node;
  trace::alloc(a.ptr, a.size, trace::kMemNode);
  return a;
}

void node_free(NodeAlloc& a) {
  if (a.ptr) {
    trace::free(a.ptr, a.ddr ? ddr_trace_pool() : trace::kMemNode);
    munmap(a.ptr, a.size);
  }
  a.ptr = nullptr;
  a.size = 0;
}

// ---- interleaved and striped mappings

// Interleaved over xeno's memory nodes only (flat mode: the HBM nodes, never the DDR ones).
void* interleaved_alloc(size_t bytes) {
  const size_t sz = round_up(std::max<size_t>(bytes, 1), (size_t)4096);
  void* p = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  XENO_CHECK(p != MAP_FAILED, "interleaved_alloc({}) failed", bytes);
  interleave_range(p, sz, xeno_mem_nodes());
  trace::alloc(p, sz, trace::kMemNode);
  return p;
}

void interleaved_free(void* p, size_t bytes) {
  if (!p) return;
  trace::free(p, trace::kMemNode);
  munmap(p, round_up(std::max<size_t>(bytes, 1), (size_t)4096));
}

NodeAlloc interleaved_node_alloc(size_t bytes) {
  ZoneScopedN("interleaved alloc");
  ZoneValue(bytes);
  // MPOL_INTERLEAVE places page i of an anonymous mapping on node (address >> page shift) mod nodes: a block that is a
  // whole number of node rounds (nodes x 2 MiB), aligned to one, holds exactly 1 / nodes on every node in 2 MiB (THP)
  // or 4 KiB pages alike, which is what the fit counts.
  const std::set<int> mem = xeno_mem_nodes();
  const size_t round = (size_t(1) << 21) * std::max<size_t>(mem.size(), 1);
  NodeAlloc a;
  a.size = round_up(std::max<size_t>(bytes, 1), round);
  char* r =
      (char*)mmap(nullptr, a.size + round, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  XENO_CHECK(r != (char*)MAP_FAILED, "interleaved_node_alloc({}) failed", bytes);
  char* p = (char*)round_up((uintptr_t)r, round);
  if (p > r) munmap(r, p - r);
  if (r + a.size + round > p + a.size) munmap(p + a.size, r + a.size + round - (p + a.size));
  a.ptr = p;
  const bool thp = madvise(a.ptr, a.size, MADV_HUGEPAGE) == 0;
  interleave_range(a.ptr, a.size, mem);  // before the first touch: the policy places the pages
  if (madvise(a.ptr, a.size, MADV_POPULATE_WRITE) != 0) touch(a.ptr, a.size, 4096);
  pin_pages(a.ptr, a.size);
  a.kind = thp ? PageKind::THP : PageKind::Normal;
  trace::alloc(a.ptr, a.size, trace::kMemNode);
  return a;
}

size_t stripe_for(size_t bytes, size_t unit) {
  size_t g = std::gcd(unit, (size_t)4096), l = unit / g * 4096;  // lcm(unit, page)
  size_t s = l;
  while (bytes / s > 256) s += l;
  return s;
}

void* striped_alloc(size_t bytes, size_t stripe) {
  XENO_CHECK(stripe % 4096 == 0 && stripe > 0, "stripe {}", stripe);
  const size_t sz = round_up(std::max<size_t>(bytes, 1), (size_t)4096);
  void* p = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  XENO_CHECK(p != MAP_FAILED, "striped_alloc({}) failed", bytes);
  const Topology& t = topology();
  const int nn = (int)t.nodes.size();
  bool any_bound = false;
  for (int n = 0; n < nn; ++n) any_bound |= t.nodes[n].os_node >= 0;
  if (any_bound && numa_available() >= 0 && numa_num_configured_nodes() > 1)
    for (size_t off = 0; off < sz; off += stripe)
      if (!bind_range((char*)p + off, std::min(stripe, sz - off), t.nodes[(off / stripe) % nn].os_node))
        spdlog::warn("striped_alloc: mbind failed (stripe at {})", off);
  trace::alloc(p, sz, trace::kMemNode);
  return p;
}

void striped_free(void* p, size_t bytes) {
  trace::free(p, trace::kMemNode);
  munmap(p, round_up(std::max<size_t>(bytes, 1), (size_t)4096));
}

// A node that cannot hold its stripes fails here, named: MPOL_BIND would otherwise get the process OOM-killed while
// the pages are touched.
void* nodes_striped_alloc(size_t bytes, const int* nodes, int n, size_t* map_bytes, size_t* node_bytes,
                          const char* what) {
  ZoneScopedN("nodes striped alloc");
  ZoneValue(bytes);
  const Topology& t = topology();
  XENO_CHECK(n >= 1, "nodes_striped_alloc({}): no nodes", what);
  const size_t stripe = size_t(2) << 20;
  const size_t sz = round_up(std::max<size_t>(bytes, 1), stripe), ns = sz / stripe;
  for (int i = 0; i < n; ++i) {
    const size_t need = (ns / n + ((size_t)i < ns % n ? 1 : 0)) * stripe;
    if (node_bytes) node_bytes[i] = need;
    const size_t fr = node_free_bytes(nodes[i]);
    XENO_CHECK(fr == (size_t)-1 || fr >= need, "{}: node {} needs {:.1f} MiB of it and has {:.1f} MiB free", what,
               nodes[i], (double)need / 1048576.0, (double)fr / 1048576.0);
  }
  void* p = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  XENO_CHECK(p != MAP_FAILED, "nodes_striped_alloc({}, {}) failed", what, bytes);
  madvise(p, sz, MADV_HUGEPAGE);
  for (size_t i = 0; i < ns; ++i) {
    const int node = nodes[i % (size_t)n];
    const int os = node >= 0 && node < (int)t.nodes.size() ? t.nodes[node].os_node : -1;
    XENO_CHECK(bind_range((char*)p + i * stripe, stripe, os), "{}: mbind to kernel node {} failed", what, os);
  }
  if (madvise(p, sz, MADV_POPULATE_WRITE) != 0) touch(p, sz, 4096);
  pin_pages(p, sz);
  if (map_bytes) *map_bytes = sz;
  trace::alloc(p, sz, trace::kMemNode);
  return p;
}

void nodes_striped_free(void* p, size_t map_bytes) {
  if (!p) return;
  trace::free(p, trace::kMemNode);
  munmap(p, map_bytes);
}

// ---- NodeArena

NodeArena::~NodeArena() {
  for (auto& b : blocks_) node_free(b);
}

size_t NodeArena::capacity() const {
  size_t c = 0;
  for (auto& b : blocks_) c += b.size;
  return c;
}

void* NodeArena::alloc(size_t bytes, size_t align) {
  if (bytes == 0) bytes = align;
#if defined(__SANITIZE_ADDRESS__)
  // ASan: a poisoned redzone after every span, so overruns between sub-buffers of the (mmap'd, otherwise invisible)
  // blocks are reported.
  const size_t kRed = 4096;
  if (blocks_.empty() || round_up(off_.back(), align) + bytes + kRed > blocks_.back().size) {
    blocks_.push_back(grab(std::max(bytes + kRed, chunk_)));
    ASAN_POISON_MEMORY_REGION(blocks_.back().ptr, blocks_.back().size);
    off_.push_back(0);
  }
  size_t& off = off_.back();
  off = round_up(off, align);
  void* p = (char*)blocks_.back().ptr + off;
  ASAN_UNPOISON_MEMORY_REGION(p, bytes);
  off += bytes + kRed;
  used_ += bytes;
  return p;
#else
  size_t i = 0;  // first block with room (blocks are page-aligned: the alignment of an offset is the pointer's)
  while (i < blocks_.size() && round_up(off_[i], align) + bytes > blocks_[i].size) ++i;
  if (i == blocks_.size()) {
    blocks_.push_back(grab(std::max(bytes, chunk_)));
    off_.push_back(0);
  }
  off_[i] = round_up(off_[i], align);
  void* p = (char*)blocks_[i].ptr + off_[i];
  off_[i] += bytes;
  used_ += bytes;
  return p;
#endif
}

}  // namespace xeno
