// Memory policies of threads (flat mode: HBM nodes for workers, DDR for loaders), the placement of the program's own
// pages, and thread placement (pinning, housekeeping CPUs, AMX permission).
#include <cstdio>
#include <dirent.h>
#include <link.h>
#include <numa.h>
#include <numaif.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <mutex>

#include "core/log.h"
#include "platform/numa_impl.h"

#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22
#endif

namespace xeno {

// ---- memory policies

static void set_policy(int mode, const std::vector<int>& os_nodes) {
  if (numa_available() < 0) return;
  unsigned long mask[16] = {0};
  for (int n : os_nodes)
    if (n >= 0 && n < 1024) mask[n / 64] |= 1UL << (n % 64);
  if (set_mempolicy(mode, mode == MPOL_DEFAULT ? nullptr : mask, mode == MPOL_DEFAULT ? 0 : 1024) != 0)
    spdlog::warn("set_mempolicy({}) failed: {}", mode, strerror(errno));
}

void prefer_node_memory(int node) {
  const Topology& t = topology();
  if (!t.flat || node < 0 || node >= (int)t.nodes.size() || t.nodes[node].os_node < 0) return;
  set_policy(MPOL_PREFERRED, {t.nodes[node].os_node});
}

void prefer_ddr_memory(int node) {
  const Topology& t = topology();
  if (!t.flat || t.ddr_nodes.empty()) return;
  if (node >= 0 && node < (int)t.nodes.size() && t.nodes[node].ddr_node >= 0)
    set_policy(MPOL_PREFERRED, {t.nodes[node].ddr_node});
  else if (t.ddr_nodes.size() == 1)
    set_policy(MPOL_PREFERRED, t.ddr_nodes);
  else
    set_policy(MPOL_INTERLEAVE, t.ddr_nodes);
}

SpreadPolicyScope::SpreadPolicyScope() {
  const Topology& t = topology();
  if (!t.flat || numa_available() < 0) return;
  if (get_mempolicy(&mode_, mask_, 1024, nullptr, 0) != 0) {
    mode_ = -1;
    return;
  }
  std::vector<int> all = t.ddr_nodes;
  all.insert(all.end(), t.hbm_nodes.begin(), t.hbm_nodes.end());
  set_policy(MPOL_INTERLEAVE, all);
}

SpreadPolicyScope::~SpreadPolicyScope() {
  if (mode_ < 0) return;
  if (set_mempolicy(mode_, mode_ == MPOL_DEFAULT ? nullptr : mask_, mode_ == MPOL_DEFAULT ? 0 : 1024) != 0)
    spdlog::warn("set_mempolicy({}) failed: {}", mode_, strerror(errno));
}

ScopedDdrPolicy::ScopedDdrPolicy(int node) {
  const Topology& t = topology();
  if (!t.flat || t.ddr_nodes.empty() || numa_available() < 0) return;
  if (get_mempolicy(&mode_, mask_, 1024, nullptr, 0) != 0) return;
  active_ = true;
  prefer_ddr_memory(node);
}

ScopedDdrPolicy::~ScopedDdrPolicy() {
  if (!active_) return;
  set_mempolicy(mode_, mode_ == MPOL_DEFAULT ? nullptr : mask_, mode_ == MPOL_DEFAULT ? 0 : 1024);
}

// ---- the program's own pages

void place_process_start() {
  static std::atomic<bool> done{false};
  if (done.exchange(true)) return;
  const Topology& t = topology();
  if (!t.flat || t.ddr_nodes.empty() || t.hbm_nodes.empty() || numa_available() < 0) return;
  prefer_ddr_memory(0);
  unsigned long from[16] = {0}, to[16] = {0};
  for (int n : t.hbm_nodes)
    if (n >= 0 && n < 1024) from[n / 64] |= 1UL << (n % 64);
  for (int n : t.ddr_nodes)
    if (n >= 0 && n < 1024) to[n / 64] |= 1UL << (n % 64);
  // every page of the process on an HBM node (anonymous, and file pages no other process maps); nothing is bound yet
  if (migrate_pages(0, 1024, from, to) < 0)
    spdlog::warn("migrate_pages (start-up pages off the HBM nodes) failed: {}", strerror(errno));
}

namespace {
struct ProgramFiles {
  unsigned long* to;
  std::string exe;
  size_t exe_bytes = 0, lib_bytes = 0;
  int libs = 0, unlocked = 0;
};
int place_object(struct dl_phdr_info* info, size_t, void* arg) {
  ProgramFiles& pf = *(ProgramFiles*)arg;
  const bool exe = !info->dlpi_name || !info->dlpi_name[0] || pf.exe == info->dlpi_name;
  if (!exe && info->dlpi_name[0] != '/') return 0;  // the vDSO
  const size_t pg = (size_t)sysconf(_SC_PAGESIZE);
  size_t bytes = 0;
  for (int i = 0; i < info->dlpi_phnum; ++i) {
    const ElfW(Phdr) & ph = info->dlpi_phdr[i];
    if (ph.p_type != PT_LOAD || (ph.p_flags & PF_W)) continue;  // code and read-only data: file pages
    const uintptr_t a0 = (info->dlpi_addr + ph.p_vaddr) & ~(uintptr_t)(pg - 1);
    const size_t len = ((info->dlpi_addr + ph.p_vaddr + ph.p_memsz + pg - 1) & ~(uintptr_t)(pg - 1)) - a0;
    if (!len) continue;
    if (exe) madvise((void*)a0, len, MADV_POPULATE_READ);         // all of it, read in under this thread's policy
    mbind((void*)a0, len, MPOL_BIND, pf.to, 1024, MPOL_MF_MOVE);  // the resident pages; the range's policy with them
    if (exe && mlock((void*)a0, len) != 0) ++pf.unlocked;
    bytes += len;
  }
  if (exe)
    pf.exe_bytes += bytes;
  else
    pf.lib_bytes += bytes, ++pf.libs;
  return 0;
}
}  // namespace

void place_program_files() {
  ZoneScoped;
  const Topology& t = topology();
  if (!t.flat || t.ddr_nodes.empty() || t.hbm_nodes.empty() || numa_available() < 0) return;
  unsigned long to[16] = {0};
  for (int n : t.ddr_nodes)
    if (n >= 0 && n < 1024) to[n / 64] |= 1UL << (n % 64);
  ProgramFiles pf;
  pf.to = to;
  char self[4096];
  const ssize_t n = readlink("/proc/self/exe", self, sizeof self - 1);
  if (n > 0) pf.exe.assign(self, (size_t)n);
  ScopedDdrPolicy ddr(0);
  dl_iterate_phdr(place_object, &pf);
  spdlog::info(
      "program files on the DDR nodes: {} of the executable (read in{}), the resident pages of {} libraries' {}",
      human_bytes((double)pf.exe_bytes), pf.unlocked ? ", not locked: RLIMIT_MEMLOCK" : " and locked", pf.libs,
      human_bytes((double)pf.lib_bytes));
}

// ---- threads

static cpu_set_t g_initial_affinity = [] {
  cpu_set_t s;
  CPU_ZERO(&s);
  sched_getaffinity(0, sizeof s, &s);
  return s;
}();

const std::vector<int>& housekeeping_cpus() {
  static const std::vector<int> hk = [] {
    std::vector<int> r;
    const std::string& e = topology_options_fixed().housekeeping_cpus;
    if (e.empty()) return r;
    for (int c : parse_cpulist(e)) {
      if (c < 0 || c >= CPU_SETSIZE || !CPU_ISSET(c, &g_initial_affinity)) {
        spdlog::warn("housekeeping CPUs: CPU {} is not in the process affinity mask: ignored", c);
        continue;
      }
      r.push_back(c);
    }
    std::sort(r.begin(), r.end());
    r.erase(std::unique(r.begin(), r.end()), r.end());
    if (r.empty())
      spdlog::warn("housekeeping CPUs {}: no usable CPU, housekeeping set off", e);
    else
      spdlog::info(
          "housekeeping CPUs {}: no worker there or on an SMT sibling; HTTP, power watcher and Engram I/O "
          "threads run there",
          e);
    return r;
  }();
  return hk;
}

void unpin_thread() {
  const std::vector<int>& hk = housekeeping_cpus();
  if (hk.empty()) {
    pthread_setaffinity_np(pthread_self(), sizeof g_initial_affinity, &g_initial_affinity);
    return;
  }
  cpu_set_t s;
  CPU_ZERO(&s);
  for (int c : hk) CPU_SET(c, &s);
  pthread_setaffinity_np(pthread_self(), sizeof s, &s);
}

std::vector<int> spare_cpus(const Topology& topo) {
  if (const std::vector<int>& hk = housekeeping_cpus(); !hk.empty()) return hk;
  std::vector<int> r;
  for (const NumaNode& n : topo.nodes) r.insert(r.end(), n.smt.begin(), n.smt.end());
  return r;
}

void confine_threads(const std::vector<const char*>& prefixes, const std::vector<int>& cpus) {
  if (cpus.empty()) return;
  cpu_set_t s;
  CPU_ZERO(&s);
  for (int c : cpus) CPU_SET(c, &s);
  DIR* d = opendir("/proc/self/task");
  if (!d) return;
  while (const dirent* e = readdir(d)) {
    if (e->d_name[0] == '.') continue;
    char path[320], name[32] = {};
    snprintf(path, sizeof path, "/proc/self/task/%s/comm", e->d_name);
    if (FILE* f = fopen(path, "r")) {
      if (!fgets(name, sizeof name, f)) name[0] = 0;
      fclose(f);
    }
    for (const char* p : prefixes)
      if (!strncmp(name, p, strlen(p))) {
        sched_setaffinity((pid_t)atoi(e->d_name), sizeof s, &s);
        break;
      }
  }
  closedir(d);
}

void pin_thread_to_cpu(int cpu) {
  cpu_set_t s;
  CPU_ZERO(&s);
  CPU_SET(cpu, &s);
  pthread_setaffinity_np(pthread_self(), sizeof s, &s);
}

bool enable_amx() {
  constexpr int kArchReqXcompPerm = 0x1023, kXfeatureXtiledata = 18;
  static int ok = -1;
  static std::mutex mu;
  std::lock_guard<std::mutex> lk(mu);
  if (ok < 0) ok = syscall(SYS_arch_prctl, kArchReqXcompPerm, kXfeatureXtiledata) == 0;
  return ok == 1;
}

}  // namespace xeno
