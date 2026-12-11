// Free memory of the kernel nodes and of xeno's nodes (sysfs meminfo, /proc/zoneinfo, hugetlb pools), and the fit
// check of striped caches.
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <map>

#include "core/check.h"
#include "platform/numa_impl.h"

namespace xeno {

// Free pages on the per-CPU free lists of kernel node `os`' zones (/proc/zoneinfo: "count:" of every pageset), kB.
// They are free memory that MemFree leaves out; a CPU allocates from its own list first and the kernel drains all of
// them when an allocation still fails after reclaim. os < 0: per node into *all (kernel node -> kB).
static long long os_node_parked_kb(int os, std::map<int, long long>* all = nullptr) {
  FILE* f = fopen("/proc/zoneinfo", "r");
  if (!f) return 0;
  const long long kb = sysconf(_SC_PAGESIZE) / 1024;
  char line[256];
  int cur = -1;
  long long tot = 0;
  while (fgets(line, sizeof line, f)) {
    int n;
    long long v;
    if (sscanf(line, "Node %d,", &n) == 1) {
      cur = n;
    } else if (sscanf(line, " count: %lld", &v) == 1) {
      if (cur == os) tot += v * kb;
      if (all) (*all)[cur] += v * kb;
    }
  }
  fclose(f);
  return tot;
}

// Calls fn(key, kB) for every "Node N key: value" line of kernel node os's meminfo; false when it cannot be read.
template <class F>
static bool for_each_meminfo(int os, F fn) {
  FILE* f = fopen(("/sys/devices/system/node/node" + std::to_string(os) + "/meminfo").c_str(), "r");
  if (!f) return false;
  char line[256];
  while (fgets(line, sizeof line, f)) {
    long long v;
    char key[64];
    if (sscanf(line, "Node %*d %63[^:]: %lld", key, &v) == 2) fn(std::string(key), v);
  }
  fclose(f);
  return true;
}

// MemFree + the per-CPU free lists + clean file pages (reclaimed before an MPOL_BIND allocation would fail). Without
// the lists the figure would move by what the load itself parks there.
size_t os_node_available(int os) {
  long long memfree = -1, file = 0, shmem = 0, dirty = 0, wb = 0;
  if (!for_each_meminfo(os, [&](const std::string& k, long long v) {
        if (k == "MemFree")
          memfree = v;
        else if (k == "FilePages")
          file = v;
        else if (k == "Shmem")
          shmem = v;
        else if (k == "Dirty")
          dirty = v;
        else if (k == "Writeback")
          wb = v;
      }))
    return (size_t)-1;
  if (memfree < 0) return (size_t)-1;
  memfree += os_node_parked_kb(os);
  return (size_t)((memfree + std::max(0LL, file - shmem - dirty - wb)) * 1024);
}

// Narrower than os_node_available (the fit's capacity), which counts every file page: on the OS's node those are
// mostly shmem / unevictable, and a bound populate that runs into them ends in the OOM killer, not in reclaim.
long long os_node_free_now(int os) {
  long long memfree = 0, inact = 0, dirty = 0, wb = 0;
  if (!for_each_meminfo(os, [&](const std::string& k, long long v) {
        if (k == "MemFree")
          memfree = v;
        else if (k == "Inactive(file)")
          inact = v;
        else if (k == "Dirty")
          dirty = v;
        else if (k == "Writeback")
          wb = v;
      }))
    return 0;
  return (memfree + std::max(0LL, inact - dirty - wb)) * 1024;
}

long long os_node_free_1g(int os, bool* pool) {
  long long g = 0, tot = 0;
  const std::string dir = "/sys/devices/system/node/node" + std::to_string(os) + "/hugepages/hugepages-1048576kB/";
  if (FILE* f = fopen((dir + "free_hugepages").c_str(), "r")) {
    if (fscanf(f, "%lld", &g) != 1) g = 0;
    fclose(f);
  }
  if (FILE* f = fopen((dir + "nr_hugepages").c_str(), "r")) {
    if (fscanf(f, "%lld", &tot) != 1) tot = 0;
    fclose(f);
  }
  if (pool) *pool = tot > 0;
  return g;
}

size_t node_free_bytes(int node) {
  const Topology& t = topology();
  if (node < 0 || node >= (int)t.nodes.size()) return 0;
  const int os = t.nodes[node].os_node >= 0 ? t.nodes[node].os_node : 0;
  const size_t fr = os_node_available(os);
  if (fr == (size_t)-1) return fr;  // unknown: do not block
  size_t sharers = 0;
  for (auto& n : t.nodes) sharers += (n.os_node >= 0 ? n.os_node : 0) == os;
  return fr / std::max<size_t>(1, sharers);
}

size_t ddr_free_bytes(int node) {
  const Topology& t = topology();
  if (t.ddr_nodes.empty()) return 0;
  const bool own_pool = node >= 0 && node < (int)t.nodes.size() && t.nodes[node].ddr_node >= 0;
  size_t tot = 0;
  for (int os : own_pool ? t.nodes[node].ddr_pool : t.ddr_nodes) {
    const size_t fr = os_node_available(os);
    if (fr != (size_t)-1) tot += fr;
  }
  return tot;
}

size_t parked_free_bytes(size_t* ddr) {
  const Topology& t = topology();
  std::map<int, long long> all;
  os_node_parked_kb(-1, &all);
  std::set<int> mine(t.ddr_nodes.begin(), t.ddr_nodes.end());
  long long kb = 0, dkb = 0;
  for (int d : t.ddr_nodes) dkb += all.count(d) ? all[d] : 0;
  for (auto& n : t.nodes)
    if (n.os_node >= 0) mine.insert(n.os_node);
  for (int m : mine) kb += all.count(m) ? all[m] : 0;
  if (ddr) *ddr = (size_t)dkb * 1024;
  return (size_t)kb * 1024;
}

void check_striped_fit(size_t bytes_per_node, const char* what) {
  const Topology& t = topology();
  const size_t margin = size_t(192) << 20;  // runtime buffers allocated after the caches
  for (int n = 0; n < (int)t.nodes.size(); ++n) {
    const size_t fr = node_free_bytes(n);
    if (fr == (size_t)-1) continue;
    if (bytes_per_node + margin > fr)
      fatal(
          "{} needs {:.2f} GB on every node but node {} has {:.2f} GB available (after the weights): lower --context "
          "(the KV cache is allocated for the whole context up front) or plan the pack with a smaller HBM budget",
          what, bytes_per_node / 1e9, n, fr / 1e9);
  }
}

int addr_os_node(const void* p) {
  void* pg = (void*)((uintptr_t)p & ~uintptr_t(4095));
  int st = -1;
  if (syscall(SYS_move_pages, 0, 1UL, &pg, nullptr, &st, 0) != 0) return -1;
  return st;
}

}  // namespace xeno
