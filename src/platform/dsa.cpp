#include "platform/dsa.h"

#include <dirent.h>
#include <fcntl.h>
#include <fmt/format.h>
#include <immintrin.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>

#include "core/check.h"
#include "core/log.h"
#include "core/trace.h"
#include "platform/numa.h"
#include "platform/wait.h"

namespace xeno {

// ---- descriptor (Intel DSA Architecture Specification section 8; linux/idxd.h has the same layout)
namespace {
constexpr uint8_t kOpMemmove = 0x03;
constexpr uint32_t kFlagBlockOnFault = 0x0002;
constexpr uint32_t kFlagCompletionAddrValid = 0x0004;
constexpr uint32_t kFlagRequestCompletion = 0x0008;
constexpr uint32_t kFlagCacheControl = 0x0100;

struct alignas(64) Desc {
  uint32_t pasid_priv;  // pasid:20 rsvd:11 priv:1; zero from user space (a dedicated WQ carries the PASID, ENQCMD
                        // inserts it)
  uint32_t flags_op;    // flags in bits 0-23, opcode in bits 24-31
  uint64_t completion_addr;
  uint64_t src_addr;
  uint64_t dst_addr;
  uint32_t xfer_size;
  uint16_t int_handle;
  uint16_t rsvd1;
  uint8_t op_specific[24];
};
static_assert(sizeof(Desc) == 64);

// MOVDIR64B rax <- m512 [rdx]: 64-byte atomic write-combining store to the portal (66 0F 38 F8 /r, modrm 0x02)
inline void movdir64b(void* portal, const void* desc) {
  asm volatile(".byte 0x66, 0x0f, 0x38, 0xf8, 0x02" : : "a"(portal), "d"(desc) : "memory");
}
// ENQCMD: the same with the process PASID inserted and a non-posted completion; ZF = 1 means "not accepted" (retry)
inline bool enqcmd(void* portal, const void* desc) {
  uint8_t retry;
  asm volatile(".byte 0xf2, 0x0f, 0x38, 0xf8, 0x02\n\tsetz %0" : "=r"(retry) : "a"(portal), "d"(desc) : "memory");
  return retry == 0;
}

std::string read_attr(const std::string& p) {
  std::ifstream f(p);
  std::string s;
  std::getline(f, s);
  while (!s.empty() && (s.back() == '\n' || s.back() == ' ')) s.pop_back();
  return s;
}

std::string describe(const std::vector<DsaWqInfo>& v) {
  std::string s = fmt::format("DSA: {} user work queues:", v.size());
  for (auto& w : v)
    s += fmt::format(" {}/{}(node {}{},{}{})", w.dev, w.wq, w.node, w.node < 0 ? fmt::format("/os {}", w.os_node) : "",
                     w.size, w.shared ? ",shared" : "");
  return s;
}

std::vector<DsaWqInfo> discover() {
  ZoneScopedN("dsa discover");
  std::vector<DsaWqInfo> out;
  const Topology& topo = topology();
  const std::string root = "/sys/bus/dsa/devices";
  DIR* d = opendir(root.c_str());
  if (!d) return out;
  while (dirent* e = readdir(d)) {
    std::string n = e->d_name;
    if (n.rfind("wq", 0) != 0 || n.find('.') == std::string::npos) continue;  // wqX.Y
    const std::string base = root + "/" + n;
    if (read_attr(base + "/state") != "enabled" || read_attr(base + "/type") != "user") continue;
    DsaWqInfo w;
    w.wq = n;
    w.dev = "dsa" + n.substr(2, n.find('.') - 2);
    w.path = "/dev/dsa/" + n;
    w.shared = read_attr(base + "/mode") == "shared";
    w.size = atoi(read_attr(base + "/size").c_str());
    w.block_on_fault = atoi(read_attr(base + "/block_on_fault").c_str()) != 0;
    const std::string mt = read_attr(base + "/max_transfer_size");
    if (!mt.empty()) w.max_transfer = strtoull(mt.c_str(), nullptr, 0);
    const std::string nn = read_attr(root + "/" + w.dev + "/numa_node");
    w.os_node = nn.empty() ? -1 : atoi(nn.c_str());
    w.node = topo.node_of_os(w.os_node);
    if (w.node >= 0) w.socket = topo.nodes[w.node].socket;
    const std::string pe = read_attr(root + "/" + w.dev + "/pasid_enabled");
    if (!pe.empty() && atoi(pe.c_str()) == 0)
      spdlog::warn("DSA {}: PASID disabled (kernel cmdline needs intel_iommu=on,sm_on): user submissions will fail",
                   w.dev);
    if (access(w.path.c_str(), R_OK | W_OK) != 0) {
      spdlog::warn("DSA {}: {} not accessible ({}): run as root or chmod it (scripts/setup-host.sh)", n, w.path,
                   strerror(errno));
      continue;
    }
    out.push_back(w);
  }
  closedir(d);
  std::sort(out.begin(), out.end(),
            [](const DsaWqInfo& a, const DsaWqInfo& b) { return a.dev != b.dev ? a.dev < b.dev : a.wq < b.wq; });
  if (!out.empty()) spdlog::info("{}", describe(out));
  return out;
}
}  // namespace

const std::vector<DsaWqInfo>& dsa_wqs() {
  static std::vector<DsaWqInfo> v = discover();
  return v;
}

std::vector<const DsaWqInfo*> dsa_wqs_for_node(int node) {
  const auto& all = dsa_wqs();
  const Topology& topo = topology();
  const int socket = node >= 0 && node < (int)topo.nodes.size() ? topo.nodes[node].socket : -1;
  std::vector<const DsaWqInfo*> out;
  for (auto& w : all)
    if (w.node == node) out.push_back(&w);
  if (out.empty())
    for (auto& w : all)
      if (w.socket == socket) out.push_back(&w);
  if (out.empty())
    for (auto& w : all) out.push_back(&w);
  return out;
}

// ---- process-wide WQ registry: users per WQ (the picker spreads submitters) and the shared hardware portals
struct DsaPortal {
  int fd = -1;
  void* map = nullptr;
  // dedicated WQ: descriptors of all its users in the device (taken before MOVDIR64B, returned when the owner retires
  // the completion; conservative: the entry frees when the engine takes the descriptor, earlier than that)
  alignas(64) std::atomic<int> credits{0};
  // DsaQueues open on it (mirror of WqRegistry::users, written under the registry lock): each user may hold at most
  // size / users of the credits, so one submitter that has not retired its finished moves yet cannot starve the
  // others on the same WQ
  std::atomic<int> users{0};
};

namespace {
struct WqRegistry {
  std::mutex mu;
  std::vector<int> users;                           // per dsa_wqs() index
  std::vector<std::unique_ptr<DsaPortal>> portals;  // per dsa_wqs() index (hardware WQs with users)
};
WqRegistry& registry() {  // never destroyed: queues of static-lifetime pools close after other statics are gone
  static WqRegistry* r = [] {
    auto* x = new WqRegistry;
    x->users.assign(dsa_wqs().size(), 0);
    x->portals.resize(dsa_wqs().size());
    return x;
  }();
  return *r;
}
int wq_index(const DsaWqInfo& w) {
  const auto& v = dsa_wqs();
  const ptrdiff_t i = &w - v.data();
  return i >= 0 && i < (ptrdiff_t)v.size() ? (int)i : -1;
}
const DsaWqInfo* pick_locked(WqRegistry& r, int node) {
  const DsaWqInfo* best = nullptr;
  long best_key = 0;
  for (const DsaWqInfo* w : dsa_wqs_for_node(node)) {
    const int u = r.users[wq_index(*w)];
    // an unused dedicated WQ (a submitter of its own: no shared credits), then shared WQs (ENQCMD arbitrates in the
    // device), then the least-used dedicated WQ (users share its credits)
    const long key = !w->shared && u == 0 ? 0 : (w->shared ? (1L << 20) : (2L << 20)) + u;
    if (!best || key < best_key) best = w, best_key = key;
  }
  return best;
}
}  // namespace

int dsa_wq_users(const DsaWqInfo& wq) {
  const int i = wq_index(wq);
  if (i < 0) return 0;
  WqRegistry& r = registry();
  std::lock_guard<std::mutex> lk(r.mu);
  return r.users[i];
}

DsaQueue::DsaQueue() = default;
DsaQueue::~DsaQueue() { close(); }

bool DsaQueue::open_for_node(int node) {
  close();
  WqRegistry& r = registry();
  std::lock_guard<std::mutex> lk(r.mu);
  const DsaWqInfo* w = pick_locked(r, node);
  return w && open_locked(*w);
}

bool DsaQueue::open_locked(const DsaWqInfo& wq) {
  WqRegistry& r = registry();
  const int i = wq_index(wq);
  XENO_CHECK(i >= 0, "DsaQueue::open: {} is not one of dsa_wqs()", wq.wq);
  info_ = &wq;
  shared_ = wq.shared;
  std::unique_ptr<DsaPortal>& p = r.portals[i];
  if (!p) {
    auto np = std::make_unique<DsaPortal>();
    np->fd = ::open(wq.path.c_str(), O_RDWR);
    if (np->fd < 0) {
      spdlog::warn("DSA: open({}): {}", wq.path, strerror(errno));
      info_ = nullptr;
      return false;
    }
    np->map = mmap(nullptr, 4096, PROT_WRITE, MAP_SHARED | MAP_POPULATE, np->fd, 0);
    if (np->map == MAP_FAILED) {
      spdlog::warn("DSA: mmap of the portal of {}: {}", wq.path, strerror(errno));
      ::close(np->fd);
      info_ = nullptr;
      return false;
    }
    p = std::move(np);
  }
  ++r.users[i];
  p->users.store(r.users[i], std::memory_order_relaxed);
  port_ = p.get();
  portal_ = p->map;
  return true;
}

void DsaQueue::close() {
  if (info_) {
    WqRegistry& r = registry();
    std::lock_guard<std::mutex> lk(r.mu);
    const int i = wq_index(*info_);
    // Moves never retired: give their credits back. Callers close only after the device finished every move they
    // submitted; otherwise another user of the dedicated WQ could overfill it while those descriptors are still
    // queued, and the device would write into memory its owner is about to free.
    if (port_ && !shared_ && inflight_ > 0) port_->credits.fetch_sub(inflight_, std::memory_order_release);
    if (i >= 0 && r.users[i] > 0) {
      --r.users[i];
      if (r.portals[i]) r.portals[i]->users.store(r.users[i], std::memory_order_relaxed);
      if (r.users[i] == 0 && r.portals[i]) {
        munmap(r.portals[i]->map, 4096);
        ::close(r.portals[i]->fd);
        r.portals[i].reset();
      }
    }
  }
  port_ = nullptr;
  portal_ = nullptr;
  info_ = nullptr;
  inflight_ = 0;
}

void DsaQueue::release_one() {
  if (inflight_ <= 0) return;
  --inflight_;
  if (port_ && !shared_) port_->credits.fetch_sub(1, std::memory_order_release);
}

int DsaQueue::credit_cap() const {
  if (!info_) return 0;
  if (shared_ || !port_) return info_->size;  // the device arbitrates a shared WQ
  return std::max(1, info_->size / std::max(1, port_->users.load(std::memory_order_relaxed)));
}

bool DsaQueue::memmove(const void* src, void* dst, uint32_t bytes, DsaCompletion* rec, bool to_llc) {
  XENO_CHECK(is_open(), "DsaQueue::memmove on a closed queue");
  memset((void*)rec, 0, sizeof(*rec));
  Desc d{};
  d.flags_op = (kFlagCompletionAddrValid | kFlagRequestCompletion | (to_llc ? kFlagCacheControl : 0) |
                (info_->block_on_fault ? kFlagBlockOnFault : 0)) |
               ((uint32_t)kOpMemmove << 24);
  d.completion_addr = (uint64_t)(uintptr_t)rec;
  d.src_addr = (uint64_t)(uintptr_t)src;
  d.dst_addr = (uint64_t)(uintptr_t)dst;
  d.xfer_size = bytes;
  // Dedicated WQ: take one of its `size` credits (shared by every DsaQueue on it): a MOVDIR64B into a full dedicated
  // WQ is dropped without a trace and its completion record never written. This queue's own share is size / users,
  // so one user's unretired backlog never blocks another; the shared counter stays the hard ceiling.
  if (!shared_) {
    if (inflight_ >= credit_cap()) {
      ++n_full;
      return false;
    }
    if (port_->credits.fetch_add(1, std::memory_order_acquire) >= info_->size) {
      port_->credits.fetch_sub(1, std::memory_order_relaxed);
      ++n_full;
      return false;
    }
  }
  // MOVDIR64B / ENQCMD are weakly ordered direct stores (SDM): fence so the zeroed record is visible before the
  // doorbell
  _mm_mfence();
  if (shared_) {
    if (!enqcmd(portal_, &d)) {
      ++n_full;
      return false;
    }
  } else {
    movdir64b(portal_, &d);
  }
  ++inflight_;
  ++n_submitted;
  return true;
}

bool DsaQueue::wait(DsaCompletion* rec, const void* src, void* dst, uint32_t bytes) {
  {
    XENO_LAZY_ZONE(zone, "wait: dsa move");
    wait_until(
        *rec,
        [&] {
          if (rec->done()) return true;
          zone.open();
          return false;
        },
        0, 2048);
  }
  std::atomic_thread_fence(std::memory_order_acquire);
  release_one();
  if (rec->ok()) return true;
  // Error or partial completion (page fault without block-on-fault): finish in software.
  const uint32_t done = (rec->status & 0x7f) == 0x03 && rec->bytes_completed <= bytes ? rec->bytes_completed : 0;
  memcpy((char*)dst + done, (const char*)src + done, bytes - done);
  ++n_sw_fallback;
  return false;
}

}  // namespace xeno
