// Topology discovery from sysfs: kernel nodes, cores and SMT siblings, HBM / DDR classes (flat mode).
#include <cpuid.h>
#include <dirent.h>
#include <fmt/format.h>
#include <numa.h>
#include <sched.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <tuple>

#include "core/check.h"
#include "core/log.h"
#include "platform/numa_impl.h"

namespace xeno {

std::vector<int> parse_cpulist(const std::string& s) {
  std::vector<int> r;
  size_t i = 0;
  while (i < s.size()) {
    while (i < s.size() && (s[i] == ',' || s[i] == '\n' || s[i] == ' ')) ++i;
    if (i >= s.size()) break;
    int a = 0;
    while (i < s.size() && isdigit((unsigned char)s[i])) a = a * 10 + (s[i++] - '0');
    int b = a;
    if (i < s.size() && s[i] == '-') {
      ++i;
      b = 0;
      while (i < s.size() && isdigit((unsigned char)s[i])) b = b * 10 + (s[i++] - '0');
    }
    for (int c = a; c <= b; ++c) r.push_back(c);
  }
  return r;
}

static std::string slurp(const std::string& p) {
  std::ifstream f(p);
  if (!f) return {};
  std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  return s;
}

static void detect_isa(Topology& t) {
  unsigned a, b, c, d;
  if (__get_cpuid_count(7, 0, &a, &b, &c, &d)) {
    t.has_avx512_vnni = (c >> 11) & 1;
    t.has_vbmi = (c >> 1) & 1;
    t.has_amx = ((d >> 24) & 1) && ((d >> 25) & 1) && ((d >> 22) & 1);  // tile, int8, bf16
    t.has_avx512_fp16 = (d >> 23) & 1;
  }
  if (__get_cpuid_count(7, 1, &a, &b, &c, &d)) t.has_avx512_bf16 = (a >> 5) & 1;
  if (__get_cpuid_count(7, 0, &a, &b, &c, &d)) t.has_waitpkg = (c >> 5) & 1;  // umonitor/umwait/tpause
  if (__get_cpuid(0x80000001, &a, &b, &c, &d)) t.has_mwaitx = (c >> 29) & 1;  // AMD monitorx/mwaitx
}

namespace {

// One kernel NUMA node as seen through sysfs.
struct OsNode {
  int id = 0;
  std::vector<int> cpus_all, cpus;        // all CPUs / those in the process affinity mask
  long long mem_total = 0, mem_free = 0;  // bytes
  std::map<int, int> dist;                // SLIT distance to node j
  long long read_bw = 0;                  // HMAT read bandwidth from the nearest initiator (MB/s), 0 = unknown
  bool dax = false;                       // target node of a dax device (special-purpose memory: HBM on Xeon Max)
};

std::string node_file(const std::string& root, int n, const char* f) {
  return fmt::format("{}/sys/devices/system/node/node{}/{}", root, n, f);
}

void read_meminfo(const std::string& text, long long& total, long long& freeb) {
  size_t p = 0;
  while (p < text.size()) {
    size_t e = text.find('\n', p);
    if (e == std::string::npos) e = text.size();
    long long v;
    char key[64];
    if (sscanf(text.substr(p, e - p).c_str(), "Node %*d %63[^:]: %lld", key, &v) == 2) {
      if (!strcmp(key, "MemTotal"))
        total = v * 1024;
      else if (!strcmp(key, "MemFree"))
        freeb = v * 1024;
    }
    p = e + 1;
  }
}

std::vector<std::string> list_dir(const std::string& path) {
  std::vector<std::string> r;
  if (DIR* d = opendir(path.c_str())) {
    while (dirent* e = readdir(d))
      if (e->d_name[0] != '.') r.push_back(e->d_name);
    closedir(d);
  }
  std::sort(r.begin(), r.end());
  return r;
}

}  // namespace

Topology discover_topology(const std::string& root, const void* aff_set, const TopologyOptions& opt) {
  ZoneScoped;
  Topology t;
  if (root.empty()) detect_isa(t);
  const cpu_set_t* aff = (const cpu_set_t*)aff_set;
  auto allowed = [&](int c) { return !aff || (c < CPU_SETSIZE && CPU_ISSET(c, aff)); };
  auto cpu_file = [&](int c, const char* f) {
    return fmt::format("{}/sys/devices/system/cpu/cpu{}/topology/{}", root, c, f);
  };
  // ---- kernel nodes
  std::vector<int> online = parse_cpulist(slurp(root + "/sys/devices/system/node/online"));
  std::map<int, OsNode> osn;
  if (online.empty()) {  // no NUMA sysfs: one node with every CPU
    OsNode n;
    std::vector<int> cl = parse_cpulist(slurp(root + "/sys/devices/system/cpu/online"));
    if (cl.empty() && root.empty())
      for (int c = 0; c < (int)sysconf(_SC_NPROCESSORS_ONLN); ++c) cl.push_back(c);
    n.cpus_all = cl;
    online = {0};
    osn[0] = n;
  } else {
    for (int id : online) {
      OsNode n;
      n.id = id;
      n.cpus_all = parse_cpulist(slurp(node_file(root, id, "cpulist")));
      read_meminfo(slurp(node_file(root, id, "meminfo")), n.mem_total, n.mem_free);
      std::istringstream ds(slurp(node_file(root, id, "distance")));
      int v;
      for (size_t j = 0; j < online.size() && (ds >> v); ++j) n.dist[online[j]] = v;
      std::string bw = slurp(node_file(root, id, "access0/initiators/read_bandwidth"));
      if (!bw.empty()) n.read_bw = atoll(bw.c_str());
      osn[id] = n;
    }
  }
  for (auto& [id, n] : osn)
    for (int c : n.cpus_all)
      if (allowed(c)) n.cpus.push_back(c);
  for (const std::string& dev : list_dir(root + "/sys/bus/dax/devices")) {
    std::string tn = slurp(root + "/sys/bus/dax/devices/" + dev + "/target_node");
    if (tn.empty()) continue;
    const int id = atoi(tn.c_str());
    auto it = osn.find(id);
    if (it != osn.end() && it->second.mem_total > 0)
      it->second.dax = true;
    else
      spdlog::warn(
          "{} (special-purpose memory, HBM in flat mode) targets node {}, which has no memory online: run "
          "scripts/setup-host.sh (daxctl reconfigure-device --mode=system-ram) or the HBM stays unused",
          dev, id);
  }
  auto dist = [&](int a, int b) {
    auto it = osn.find(a);
    if (it == osn.end()) return 1000;
    auto jt = it->second.dist.find(b);
    return jt == it->second.dist.end() ? (a == b ? 10 : 1000) : jt->second;
  };
  // nodes of cores used for workers
  std::set<int> only;
  for (int n : parse_cpulist(opt.nodes)) only.insert(n);
  std::vector<int> cpu_nodes, mem_nodes, memonly;
  for (auto& [id, n] : osn) {
    if (!n.cpus.empty() && (only.empty() || only.count(id))) cpu_nodes.push_back(id);
    if (n.mem_total > 0) mem_nodes.push_back(id);
    if (n.mem_total > 0 && n.cpus_all.empty()) memonly.push_back(id);
  }
  // physical cores of a node (lowest SMT sibling represents the core); SMT siblings separately
  auto cores_of = [&](const std::vector<int>& cpus, std::vector<int>& cores, std::vector<int>& smt) {
    for (int c : cpus) {
      auto sibs = parse_cpulist(slurp(cpu_file(c, "thread_siblings_list")));
      int rep = sibs.empty() ? c : *std::min_element(sibs.begin(), sibs.end());
      if (rep == c)
        cores.push_back(c);
      else
        smt.push_back(c);
    }
  };
  // ---- memory classes (flat mode)
  std::set<int> hbm;
  if (!memonly.empty()) {
    // dax-backed nodes are HBM whether or not they hold cores: a socket without DIMMs boots its HBM as the cores' own
    // node (e.g. SNC4 with DIMMs on socket 1 only: nodes 0-3 = cores + HBM, 4-7 = cores + DDR, 8-11 = socket 1's
    // CPU-less HBM). Its cores then pair with their own node (distance 10).
    for (int n : mem_nodes)
      if (osn[n].dax) hbm.insert(n);
    if (hbm.empty()) {
      long long lo = LLONG_MAX, hi = 0;
      bool known = true;
      for (int m : mem_nodes) {
        known &= osn[m].read_bw > 0;
        lo = std::min(lo, osn[m].read_bw);
        hi = std::max(hi, osn[m].read_bw);
      }
      if (known && hi >= 2 * lo) {
        for (int m : mem_nodes)
          if ((double)osn[m].read_bw * osn[m].read_bw >= (double)lo * hi) hbm.insert(m);
      } else {
        for (int n : memonly) hbm.insert(n);
      }
    }
  }
  struct Grp {
    int cpu_node, mem;
    std::vector<int> cores, smt;
  };
  std::vector<Grp> groups;
  if (!hbm.empty()) {
    // each node of cores takes its nearest HBM node(s)
    std::map<int, std::vector<int>> near;
    for (int c : cpu_nodes) {
      int dm = INT_MAX;
      for (int h : hbm) dm = std::min(dm, dist(c, h));
      for (int h : hbm)
        if (dist(c, h) == dm) near[c].push_back(h);
    }
    std::map<int, int> owner;
    bool disjoint = true;
    for (auto& [c, hs] : near)
      for (int h : hs) {
        if (owner.count(h)) disjoint = false;
        owner[h] = c;
      }
    std::map<int, int> match;
    if (!disjoint) {  // shared nearest nodes: greedy matching by distance
      std::vector<std::tuple<int, int, int>> pairs;
      for (int c : cpu_nodes)
        for (int h : hbm) pairs.push_back({dist(c, h), c, h});
      std::sort(pairs.begin(), pairs.end());
      std::set<int> used;
      for (auto [d, c, h] : pairs)
        if (!match.count(c) && !used.count(h)) {
          match[c] = h;
          used.insert(h);
        }
      for (int c : cpu_nodes)
        if (!match.count(c)) match[c] = near[c][0];
    }
    for (int c : cpu_nodes) {
      std::vector<int> cores, smt;
      cores_of(osn[c].cpus, cores, smt);
      std::vector<int> hs = disjoint ? near[c] : std::vector<int>{match[c]};
      const int k = (int)hs.size();
      for (int j = 0; j < k; ++j) {  // several equidistant HBM nodes of its own: split the cores in order
        Grp g;
        g.cpu_node = c;
        g.mem = hs[j];
        const size_t b = cores.size() * j / k, e2 = cores.size() * (j + 1) / k;
        g.cores.assign(cores.begin() + b, cores.begin() + e2);
        for (int s2 : smt) {
          auto sibs = parse_cpulist(slurp(cpu_file(s2, "thread_siblings_list")));
          int rep = sibs.empty() ? s2 : *std::min_element(sibs.begin(), sibs.end());
          if (std::find(g.cores.begin(), g.cores.end(), rep) != g.cores.end()) g.smt.push_back(s2);
        }
        if (!g.cores.empty()) groups.push_back(g);
      }
    }
  } else {
    for (int c : cpu_nodes) {
      Grp g;
      g.cpu_node = g.mem = c;
      cores_of(osn[c].cpus, g.cores, g.smt);
      groups.push_back(g);
    }
  }
  t.flat = !hbm.empty();
  if (t.flat) {
    t.hbm_nodes.assign(hbm.begin(), hbm.end());
    for (int m : mem_nodes)
      if (!hbm.count(m)) t.ddr_nodes.push_back(m);
  }
  std::map<int, int> sharers;
  for (auto& g : groups) sharers[g.mem]++;
  std::vector<NumaNode> nodes;
  const bool have_numa = root.empty() ? numa_available() >= 0 : true;
  std::map<int, int> ddr_users;  // equidistant DDR nodes (a socket without DIMMs sees the other socket's all at one
                                 // distance): spread the xeno nodes over them instead of piling onto the first
  for (auto& g : groups) {
    NumaNode nd;
    nd.os_node = g.mem;
    nd.cpu_node = g.cpu_node;
    nd.cpus = g.cores;
    nd.smt = g.smt;
    if (!t.ddr_nodes.empty()) {
      int best = -1;
      for (int d : t.ddr_nodes) {
        const int dd = dist(g.cpu_node, d), db = best < 0 ? INT_MAX : dist(g.cpu_node, best);
        if (best < 0 || dd < db || (dd == db && ddr_users[d] < ddr_users[best])) best = d;
      }
      nd.ddr_node = best;
      ddr_users[best]++;
      // The DDR pool: the DDR tier may use every DDR node of ddr_node's socket (e.g. SNC4 with all DIMMs on one
      // socket: 4 DDR nodes shared by 8 xeno nodes), so the socket's DDR is one pool for the fit instead of a quota
      // per DDR node. A node's blocks go to its own DDR node first (ddr_alloc).
      nd.ddr_pool = {best};
      for (int d : t.ddr_nodes)
        if (d != best && dist(best, d) < 20) nd.ddr_pool.push_back(d);  // SLIT: same socket <= 14-ish, remote >= 21
      std::sort(nd.ddr_pool.begin(), nd.ddr_pool.end());
    }
    const int c0 = !g.cores.empty() ? g.cores[0] : (g.smt.empty() ? 0 : g.smt[0]);
    std::string pkg = slurp(cpu_file(c0, "physical_package_id"));
    nd.socket = pkg.empty() ? 0 : atoi(pkg.c_str());
    if (have_numa && osn.count(g.mem)) {
      const int sh = std::max(1, sharers[g.mem]);
      nd.mem_total = (size_t)std::max(0LL, osn[g.mem].mem_total) / sh;
      nd.mem_free = (size_t)std::max(0LL, osn[g.mem].mem_free) / sh;
    }
    nodes.push_back(nd);
  }
  if (!have_numa)
    for (auto& n : nodes) n.os_node = n.cpu_node = -1;
  if (t.flat) {
    size_t unused = 0;
    for (int h : t.hbm_nodes) unused += !sharers.count(h);
    if (unused) spdlog::warn("flat mode: {} HBM node(s) have no cores matched to them", unused);
  }
  std::set<int> sockets;
  for (auto& n : nodes) sockets.insert(n.socket);
  t.n_sockets = (int)sockets.size();

  if (const int cap = opt.threads; cap > 0) {
    int total = 0;
    for (auto& n : nodes) total += (int)n.cpus.size();
    if (cap > 0 && cap < total) {
      // keep ceil-balanced per node
      std::vector<std::vector<int>> keep(nodes.size());
      int k = 0;
      for (size_t round = 0; k < cap; ++round)
        for (size_t i = 0; i < nodes.size() && k < cap; ++i)
          if (round < nodes[i].cpus.size()) {
            keep[i].push_back(nodes[i].cpus[round]);
            ++k;
          }
      for (size_t i = 0; i < nodes.size(); ++i) nodes[i].cpus = keep[i];
    }
  }
  for (size_t i = 0; i < nodes.size(); ++i) nodes[i].id = (int)i;
  // SMT sibling of every worker CPU
  for (auto& n : nodes) {
    n.sibling.clear();
    for (int c : n.cpus) {
      auto sibs = parse_cpulist(slurp(cpu_file(c, "thread_siblings_list")));
      int sib = -1;
      for (int x : sibs)
        if (x != c) {
          sib = x;
          break;
        }
      n.sibling.push_back(sib);
    }
  }
  t.nodes = nodes;
  return t;
}

static Topology discover() {
  cpu_set_t aff;
  CPU_ZERO(&aff);
  sched_getaffinity(0, sizeof aff, &aff);
  // no worker on a housekeeping CPU or on its SMT sibling (that worker would share its core with the
  // interrupts, kernel threads and side threads parked there)
  for (int c : housekeeping_cpus())
    for (int x : parse_cpulist(slurp(fmt::format("/sys/devices/system/cpu/cpu{}/topology/thread_siblings_list", c)) +
                               "," + std::to_string(c)))
      if (x >= 0 && x < CPU_SETSIZE) CPU_CLR(x, &aff);
  // (without kernel NUMA support: unbound nodes, os_node -1)
  return discover_topology("", &aff, topology_options_fixed());
}

int Topology::node_of_os(int os) const {
  if (os < 0) return -1;
  for (auto& n : nodes)
    if (n.cpu_node == os) return n.id;
  for (auto& n : nodes)
    if (n.os_node == os || n.ddr_node == os) return n.id;
  return -1;
}

namespace {
TopologyOptions g_topo_opt;
std::atomic<bool> g_topo_used{false};  // topology() or housekeeping_cpus() has read g_topo_opt
}  // namespace

void configure_topology(const TopologyOptions& o) {
  XENO_CHECK(!g_topo_used.load(), "configure_topology: the topology was already discovered with other options");
  g_topo_opt = o;
}
const TopologyOptions& topology_options() { return g_topo_opt; }
const TopologyOptions& topology_options_fixed() {
  g_topo_used.store(true);
  return g_topo_opt;
}

const Topology& topology() {
  static Topology t = discover();
  return t;
}

std::string Topology::describe() const {
  std::string s = fmt::format(
      "{} node(s), {} socket(s); ISA: amx={:d} vnni={:d} bf16={:d} fp16={:d} vbmi={:d} "
      "waitpkg={:d} mwaitx={:d}\n",
      nodes.size(), n_sockets, has_amx, has_avx512_vnni, has_avx512_bf16, has_avx512_fp16, has_vbmi, has_waitpkg,
      has_mwaitx);
  auto list = [](const std::vector<int>& v) {
    std::string r;
    for (int x : v) r += (r.empty() ? "" : ",") + std::to_string(x);
    return r;
  };
  if (flat) {
    size_t ddr_free = 0;
    for (int d : ddr_nodes) {
      const size_t fr = os_node_available(d);
      if (fr != (size_t)-1) ddr_free += fr;
    }
    s += fmt::format("  flat mode: HBM nodes [{}], DDR nodes [{}] ({} DDR available)\n", list(hbm_nodes),
                     list(ddr_nodes), human_bytes((double)ddr_free));
  }
  for (auto& n : nodes) {
    const std::string where = flat ? fmt::format("mem {}, cores on {}, ddr {}", n.os_node, n.cpu_node, n.ddr_node)
                                   : fmt::format("os {}", n.os_node);
    s += fmt::format("  node {} ({}, socket {}): {} cores [{}..{}], mem {} free / {}\n", n.id, where, n.socket,
                     n.cpus.size(), n.cpus.empty() ? -1 : n.cpus.front(), n.cpus.empty() ? -1 : n.cpus.back(),
                     human_bytes((double)n.mem_free), human_bytes((double)n.mem_total));
  }
  return s;
}

}  // namespace xeno
