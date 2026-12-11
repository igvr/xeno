// Internals shared by the numa*.cpp files: topology (numa.cpp), allocators (numa_alloc.cpp, numa_ddr.cpp), free
// memory (numa_meminfo.cpp), memory policies and thread placement (numa_policy.cpp).
#pragma once
#include <set>
#include <string>
#include <vector>

#include "core/trace.h"
#include "platform/numa.h"

namespace xeno {

std::vector<int> parse_cpulist(const std::string& s);
// topology_options(), from here on fixed: configure_topology is refused once the topology or the housekeeping set
// was made with them
const TopologyOptions& topology_options_fixed();

// ---- free memory of kernel nodes (numa_meminfo.cpp)
// Memory of kernel node `os` an allocation can get, file pages included; (size_t)-1 if unknown.
size_t os_node_available(int os);
// Memory an MPOL_BIND populate gets without waiting on reclaim (MemFree + clean inactive file pages), bytes.
long long os_node_free_now(int os);
// Free 1 GiB hugetlb pages of the node; *pool: whether the node has a 1 GiB pool at all.
long long os_node_free_1g(int os, bool* pool = nullptr);

// ---- placement primitives (numa_alloc.cpp)
// MPOL_BIND [p, p + sz) to kernel node os_node (moving resident pages); true for os_node < 0 or without NUMA.
bool bind_range(void* p, size_t sz, int os_node);
// Pages of [p, p + sz) interleaved over the given kernel nodes (no-op for fewer than two).
void interleave_range(void* p, size_t sz, const std::set<int>& os_nodes);
// The kernel nodes of xeno's node memory.
std::set<int> xeno_mem_nodes();
// Populate pages by first touch from the calling thread.
void touch(void* p, size_t sz, size_t page);
// mlock: populated pages stay where they were placed (see numa_alloc.cpp).
void pin_pages(void* p, size_t sz);
// One mapping bound to kernel node os_node, populated: 1 GiB hugetlb (allow_1g, >= 512 MiB), else 2 MiB hugetlb
// (thp_ok), else regular pages (THP when thp_ok). Fatal only if the last mmap fails. Not reported to Tracy.
NodeAlloc alloc_on(int os_node, size_t bytes, bool allow_1g, bool thp_ok);

// The Tracy pool of the DDR tier's memory: node memory on machines without DDR nodes.
inline const char* ddr_trace_pool() { return topology().ddr_nodes.empty() ? trace::kMemNode : trace::kMemDdr; }

}  // namespace xeno
