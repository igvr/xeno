// Intel Data Streaming Accelerator (DSA) from user space: memory moves whose reads do not pass through a core. The
// user is the expert tiers (model/moe_tier.h MoeTier): records move between node memory and the DDR tier. Setup:
// `intel_iommu=on,sm_on` (shared virtual memory: the device walks the process page tables) and user work queues
// (/dev/dsa/wqX.Y, scripts/setup-host.sh); without any, dsa_wqs() is empty and the tiers copy with cores.
//
// A device has at most 8 WQs, so several DsaQueues (one thread each) may share a WQ (open_for_node spreads them):
//  * shared WQ (ENQCMD): the device arbitrates; a full queue rejects the descriptor (retry);
//  * dedicated WQ (MOVDIR64B): no back-pressure, a descriptor written to a full WQ is silently dropped. Its users
//    share one portal mapping and one credit counter of `size` entries: a move takes a credit before the MOVDIR64B
//    and returns it when its completion is retired; each queue holds at most size / users (credit_cap). Close a
//    queue only after the device finished its moves.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace xeno {

struct DsaWqInfo {
  std::string dev;   // "dsa0"
  std::string wq;    // "wq0.0"
  std::string path;  // /dev/dsa/wq0.0
  int os_node = -1;  // kernel NUMA node of the device (the quadrant in SNC4)
  int node = -1;     // xeno node (topology().node_of_os), -1 if unmapped
  int socket = -1;
  bool shared = false;  // shared WQ (ENQCMD) or dedicated (MOVDIR64B)
  bool block_on_fault = false;
  int size = 0;  // WQ entries = descriptors in flight
  uint64_t max_transfer = uint64_t(1) << 31;
};

// All enabled user work queues (empty without the idxd driver / configured queues). Discovered once.
const std::vector<DsaWqInfo>& dsa_wqs();
// Queues usable by xeno node `node`: its own quadrant's first, then its socket's, then any (cross-mesh / UPI traffic
// for the copy, still no core involvement). Empty when there are none.
std::vector<const DsaWqInfo*> dsa_wqs_for_node(int node);
// DsaQueues open on `wq` right now (submitters sharing it).
int dsa_wq_users(const DsaWqInfo& wq);

// Completion record (32 bytes, 32-byte aligned; the device writes it into the LLC). status 0 = pending,
// 1 = success, else an error (0x03: page fault with bytes_completed valid).
struct alignas(64) DsaCompletion {  // own cache line: cores poll it
  volatile uint8_t status;
  uint8_t result;
  uint8_t fault_info;
  uint8_t rsvd;
  uint32_t bytes_completed;
  uint64_t fault_addr;
  uint64_t rsvd2[2];
  char pad[32];
  bool done() const { return status != 0; }
  bool ok() const { return (status & 0x7f) == 1; }
};
static_assert(sizeof(DsaCompletion) == 64);

struct DsaPortal;  // dsa.cpp

class DsaQueue {
 public:
  DsaQueue();
  ~DsaQueue();
  DsaQueue(const DsaQueue&) = delete;
  DsaQueue& operator=(const DsaQueue&) = delete;
  // Map the portal of the work queue a new submitter on xeno node `node` should take: among the nearest tier of
  // dsa_wqs_for_node (same node, else same socket, else any) an unused dedicated WQ, else the shared WQ with the fewest
  // users, else the dedicated WQ with the fewest users (credit-shared). A WQ's portal is mapped once per process and
  // shared by every DsaQueue open on it. Atomic with respect to other open_for_node calls (threads opening
  // concurrently spread over the WQs). False when the node has no queue or the open failed.
  bool open_for_node(int node);
  void close();
  bool is_open() const { return portal_ != nullptr; }
  const DsaWqInfo* info() const { return info_; }
  int inflight() const { return inflight_; }                // this queue's moves in flight
  int capacity() const { return info_ ? info_->size : 0; }  // the WQ's entries (shared by its users)
  // moves this queue may have in flight: capacity() / sharers() on a dedicated hardware WQ (at least 1; the users'
  // count is read live, so it follows other queues opening and closing), capacity() otherwise
  int credit_cap() const;
  int sharers() const { return info_ ? dsa_wq_users(*info_) : 0; }  // DsaQueues on this WQ, this one included

  // Asynchronous memmove of `bytes` from src to dst; *rec is reset here and written by the device when done.
  // to_llc: Cache Control, the destination lines are allocated in the LLC instead of written to memory.
  // Returns false (nothing submitted) when the queue is full: this queue at credit_cap(), a dedicated WQ with
  // capacity() moves in flight over all its users, or a shared WQ that rejected the ENQCMD (retry after a pause).
  // Source and destination must be mapped in this process; pages that are not resident fault into the kernel
  // (block_on_fault) or fail the move, which wait() finishes in software.
  bool memmove(const void* src, void* dst, uint32_t bytes, DsaCompletion* rec, bool to_llc = true);
  // Wait until *rec is written (pause spins, then monitored waits on its line). Returns true if the device
  // completed the move; otherwise the remainder was copied in software (counted in n_sw_fallback) and the
  // destination is complete on return either way.
  bool wait(DsaCompletion* rec, const void* src, void* dst, uint32_t bytes);

  // Statistics.
  uint64_t n_submitted = 0, n_full = 0, n_sw_fallback = 0;

 private:
  bool open_locked(const DsaWqInfo& wq);
  void release_one();
  const DsaWqInfo* info_ = nullptr;
  DsaPortal* port_ = nullptr;  // hardware WQ: its mapping and in-flight credits, shared by the DsaQueues open on it
  void* portal_ = nullptr;
  bool shared_ = false;
  int inflight_ = 0;
};

}  // namespace xeno
