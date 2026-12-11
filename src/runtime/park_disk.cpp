#include "runtime/park_disk.h"

// clang-format off
#include "core/trace.h"  // (before liburing: its <linux/fs.h> defines BLOCK_SIZE, a name in Tracy's headers)
// clang-format on

#include <dirent.h>
#include <fcntl.h>
#include <fmt/format.h>
#include <liburing.h>
#include <spdlog/spdlog.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>

#include "core/common.h"

namespace xeno {

namespace {

constexpr uint64_t kMagic = 0x4b5241504e455841ull;  // "AXENPARK" little-endian
constexpr uint32_t kVersion = 2;
constexpr size_t kAlign = 4096;
constexpr size_t kChunk = size_t(4) << 20;  // request size = hash chunk (part of the format)
constexpr unsigned kDepth = 16;
constexpr uint64_t K1 = 0x9E3779B97F4A7C15ull, K2 = 0xC2B2AE3D27D4EB4Full;

struct Hdr {
  uint64_t magic;
  uint32_t version, hdr_bytes;
  uint64_t fp, ntok, bytes, blob_hash, tok_hash;  // ntok: bit 63 = a shared prefix (Entry::shared)
  uint64_t id, base;                              // Entry::id, Entry::base
  uint64_t self_hash;
};
constexpr uint64_t kSharedBit = 1ull << 63;
static_assert(sizeof(Hdr) == 80, "header layout");

inline uint64_t rotl(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }
inline uint64_t fmix(uint64_t h) {
  h ^= h >> 33;
  h *= 0xff51afd7ed558ccdull;
  h ^= h >> 33;
  h *= 0xc4ceb9fe1a85ec53ull;
  return h ^ (h >> 33);
}
inline uint64_t fold(uint64_t h, uint64_t x) { return fmix((h ^ x) * K1); }

// 4 independent multiply-rotate lanes (latency-bound chains interleave): a changed word changes its lane's state for
// good (both steps are bijections of the state for a fixed word)
uint64_t chunk_hash(const uint8_t* p, size_t n, uint64_t seed) {
  uint64_t a = K1 ^ seed, b = K2 + seed, c = rotl(K1, 17) ^ ~seed, d = rotl(K2, 41) - seed;
  auto step = [&](const uint8_t* q) {
    uint64_t w[4];
    memcpy(w, q, 32);
    a = rotl((a ^ w[0]) * K1, 29);
    b = rotl((b ^ w[1]) * K1, 29);
    c = rotl((c ^ w[2]) * K1, 29);
    d = rotl((d ^ w[3]) * K1, 29);
  };
  size_t i = 0;
  for (; i + 32 <= n; i += 32) step(p + i);
  if (i < n) {
    uint8_t t[32] = {};
    memcpy(t, p + i, n - i);
    step(t);
  }
  return fmix(a ^ rotl(b, 16) ^ rotl(c, 32) ^ rotl(d, 48) ^ (n * K2));
}

size_t data_off_of(size_t ntok) { return round_up(sizeof(Hdr) + ntok * 4, kAlign); }

std::string hex64(uint64_t v) { return fmt::format("{:016x}", v); }

int open_maybe_direct(const std::string& p, int flags, bool& direct, mode_t mode = 0644) {
  int fd = ::open(p.c_str(), flags | O_DIRECT | O_CLOEXEC, mode);
  direct = fd >= 0;
  if (fd < 0 && errno == EINVAL) fd = ::open(p.c_str(), flags | O_CLOEXEC, mode);  // tmpfs etc.
  return fd;
}

}  // namespace

uint64_t park_mix(uint64_t h, const void* p, size_t n) { return fold(h, chunk_hash((const uint8_t*)p, n, h)); }

uint64_t park_fingerprint_path(uint64_t h, const std::string& path) {
  struct stat st;
  if (path.empty() || stat(path.c_str(), &st) != 0) return park_mix(h, path.data(), path.size());
  auto add = [&](const std::string& name, const struct stat& s) {
    h = park_mix(h, name.data(), name.size());
    const int64_t v[3] = {(int64_t)s.st_size, (int64_t)s.st_mtim.tv_sec, (int64_t)s.st_mtim.tv_nsec};
    h = park_mix(h, v, sizeof v);
  };
  if (!S_ISDIR(st.st_mode)) {  // by name, not location: a moved model keeps its stored conversations
    add(path.substr(path.rfind('/') + 1), st);
    return h;
  }
  std::vector<std::string> names;
  if (DIR* d = opendir(path.c_str())) {
    while (dirent* de = readdir(d)) names.push_back(de->d_name);
    closedir(d);
  }
  std::sort(names.begin(), names.end());
  for (const auto& n : names) {
    struct stat s;
    if (n[0] != '.' && stat((path + "/" + n).c_str(), &s) == 0 && S_ISREG(s.st_mode)) add(n, s);
  }
  return h;
}

uint64_t park_fingerprint_process(uint64_t h, const std::string& settings) {
  h = park_fingerprint_path(h, "/proc/self/exe");
  return park_mix(h, settings.data(), settings.size() + 1);
}

uint64_t ParkDisk::blob_hash(const uint8_t* p, size_t n) {
  uint64_t h = K2;
  for (size_t i = 0, c = 0; i < n; i += kChunk, ++c) h = fold(h, chunk_hash(p + i, std::min(kChunk, n - i), c));
  return h;
}

size_t ParkDisk::Entry::file_bytes() const { return data_off + round_up(bytes, kAlign); }

struct ParkDisk::Ring {
  io_uring r;
};

ParkDisk::ParkDisk(const std::string& dir, double cap_gb, uint64_t fingerprint) : dir_(dir), fp_(fingerprint) {
  mkdir(dir_.c_str(), 0755);
  struct stat st;
  if (stat(dir_.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) {
    spdlog::warn("conversation store: {} is not a directory: no disk tier", dir_);
    return;
  }
  ring_ = std::make_unique<Ring>();
  if (int e = io_uring_queue_init(kDepth, &ring_->r, 0); e != 0) {
    spdlog::warn("conversation store: io_uring_queue_init: {}: no disk tier", strerror(-e));
    ring_.reset();
    return;
  }
  scan();
  if (cap_gb >= 0) {
    cap_ = (size_t)(cap_gb * 1e9);
  } else {
    struct statvfs vs;
    const size_t free_b = statvfs(dir_.c_str(), &vs) == 0 ? (size_t)vs.f_bavail * vs.f_frsize : 0;
    cap_ = (used_ + free_b) /
           2;  // half of what the store could use: stable across restarts (used + free/2 grows each run)
  }
  while (used_ > cap_ && !e_.empty()) {
    size_t lru = 0;
    for (size_t i = 1; i < e_.size(); ++i)
      if (e_[i].used < e_[lru].used) lru = i;
    drop((int)lru);
  }
  spdlog::info("conversation store: disk tier {}, up to {}; {} parked ({}) from earlier runs", dir_,
               human_bytes((double)cap_), e_.size(), human_bytes((double)used_));
}

ParkDisk::~ParkDisk() {
  if (ring_) io_uring_queue_exit(&ring_->r);
}

void ParkDisk::scan() {
  ZoneScopedN("store scan");
  std::vector<std::string> names;
  if (DIR* d = opendir(dir_.c_str())) {
    while (dirent* de = readdir(d)) names.push_back(de->d_name);
    closedir(d);
  }
  struct Found {
    Entry e;
    int64_t mtime;
  };
  std::vector<Found> found;
  int stale = 0, bad = 0;
  for (const auto& n : names) {
    const std::string p = dir_ + "/" + n;
    if (n.rfind(".tmp-", 0) == 0) {  // a write that never finished
      unlink(p.c_str());
      continue;
    }
    if (n.size() < 6 || n.compare(n.size() - 5, 5, ".park") != 0) continue;
    const int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) continue;
    Hdr h{};
    struct stat st;
    bool ok = pread(fd, &h, sizeof h, 0) == (ssize_t)sizeof h && fstat(fd, &st) == 0 && h.magic == kMagic &&
              h.version == kVersion && h.hdr_bytes == sizeof h &&
              park_mix(0, &h, offsetof(Hdr, self_hash)) == h.self_hash;
    Found f;
    if (ok && h.fp != fp_) {
      ++stale;
      ok = false;
    } else if (ok) {
      f.e.shared = (h.ntok & kSharedBit) != 0;
      h.ntok &= ~kSharedBit;
      f.e.tokens.resize(h.ntok);
      f.e.path = p;
      f.e.bytes = h.bytes;
      f.e.data_off = data_off_of(h.ntok);
      f.e.hash = h.blob_hash;
      f.e.id = h.id;
      f.e.base = h.base;
      f.mtime = (int64_t)st.st_mtim.tv_sec * 1000000000 + st.st_mtim.tv_nsec;
      ok = h.ntok > 0 && pread(fd, f.e.tokens.data(), h.ntok * 4, sizeof h) == (ssize_t)(h.ntok * 4) &&
           park_mix(0, f.e.tokens.data(), h.ntok * 4) == h.tok_hash && (size_t)st.st_size == f.e.file_bytes();
      if (!ok) ++bad;
    } else {
      ++bad;
    }
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    ::close(fd);
    if (!ok) {
      unlink(p.c_str());
      continue;
    }
    found.push_back(std::move(f));
  }
  std::sort(found.begin(), found.end(), [](const Found& a, const Found& b) { return a.mtime < b.mtime; });
  for (auto& f : found) {
    f.e.used = ++clock_;
    used_ += f.e.file_bytes();
    e_.push_back(std::move(f.e));
  }
  // a delta whose base is gone (or is no whole state its tokens start with) is of no use
  for (size_t i = e_.size(); i-- > 0;) {
    if (!e_[i].base) continue;
    const int b = find_id(e_[i].base);
    const Entry* be = b >= 0 ? &e_[(size_t)b] : nullptr;
    if (!be || be->base || be->tokens.size() >= e_[i].tokens.size() ||
        !std::equal(be->tokens.begin(), be->tokens.end(), e_[i].tokens.begin())) {
      drop((int)i);
      ++bad;
    }
  }
  if (stale || bad)
    spdlog::info("conversation store: deleted {} parked states of another model / build / environment, {} unreadable",
                 stale, bad);
}

// The blob's I/O: kChunk requests (the last one rounded up to 4 KiB), kDepth in flight. A write hashes each chunk
// before submitting it, a read hashes each chunk as it completes — either way under the other chunks' I/O.
bool ParkDisk::io(int fd, bool write, uint8_t* buf, size_t bytes, size_t file_off, uint64_t* hash) {
  io_uring* r = &ring_->r;
  const size_t nch = (bytes + kChunk - 1) / kChunk;
  std::vector<uint64_t> ch(nch);
  std::vector<size_t> done(nch, 0);
  auto len_of = [&](size_t c) { return round_up(std::min(kChunk, bytes - c * kChunk), kAlign); };
  auto submit = [&](size_t c) {
    io_uring_sqe* s = io_uring_get_sqe(r);
    uint8_t* p = buf + c * kChunk + done[c];
    const unsigned n = (unsigned)(len_of(c) - done[c]);
    const off_t o = (off_t)(file_off + c * kChunk + done[c]);
    if (write)
      io_uring_prep_write(s, fd, p, n, o);
    else
      io_uring_prep_read(s, fd, p, n, o);
    io_uring_sqe_set_data64(s, c);
  };
  size_t next = 0, inflight = 0, finished = 0;
  bool ok = true;
  while (finished < nch) {
    while (ok && next < nch && inflight < kDepth) {
      if (write) ch[next] = chunk_hash(buf + next * kChunk, std::min(kChunk, bytes - next * kChunk), next);
      submit(next++);
      ++inflight;
    }
    io_uring_submit(r);
    if (!inflight) break;
    io_uring_cqe* cqe;
    int e;
    {
      ZoneScopedN("wait: store io");
      e = io_uring_wait_cqe(r, &cqe);
    }
    if (e != 0) {
      spdlog::warn("conversation store: io_uring_wait_cqe: {}", strerror(-e));
      return false;  // ring state unknown: the caller gives up on the file (later calls see a fresh queue)
    }
    const size_t c = (size_t)io_uring_cqe_get_data64(cqe);
    const int res = cqe->res;
    io_uring_cqe_seen(r, cqe);
    --inflight;
    if (res <= 0) {
      if (ok)
        spdlog::warn("conversation store: {} failed: {}", write ? "write" : "read",
                     res < 0 ? strerror(-res) : "end of file");
      ok = false;
      ++finished;
      continue;
    }
    done[c] += (size_t)res;
    if (done[c] < len_of(c) && ok) {  // short transfer: the rest of the chunk again
      submit(c);
      ++inflight;
      continue;
    }
    if (!write) ch[c] = chunk_hash(buf + c * kChunk, std::min(kChunk, bytes - c * kChunk), c);
    ++finished;
  }
  if (!ok) return false;
  uint64_t h = K2;
  for (uint64_t x : ch) h = fold(h, x);
  *hash = h;
  return true;
}

bool ParkDisk::put(const std::vector<int32_t>& tokens, const uint8_t* blob, size_t bytes, bool shared, uint64_t id,
                   uint64_t base) {
  if (!ring_ || tokens.empty() || !bytes) return false;
  ZoneScopedN("store disk write");
  Entry e;
  e.tokens = tokens;
  e.bytes = bytes;
  e.data_off = data_off_of(tokens.size());
  e.id = id;
  e.base = base;
  const size_t fb = e.file_bytes();
  if (fb > cap_) return false;
  if (base && find_id(base) < 0) return false;
  const uint64_t th = park_mix(0, tokens.data(), tokens.size() * 4);
  e.path = dir_ + "/" + hex64(th) + "-" + std::to_string(tokens.size()) + ".park";
  for (size_t i = e_.size(); i-- > 0;)
    if (i < e_.size() && e_[i].path == e.path) drop((int)i);
  while (used_ + fb > cap_) {  // least recently used out, but for the base of this delta
    int lru = -1;
    for (size_t i = 0; i < e_.size(); ++i)
      if ((!base || e_[i].id != base) && (lru < 0 || e_[i].used < e_[(size_t)lru].used)) lru = (int)i;
    if (lru < 0) return false;
    drop(lru);
  }
  const double t0 = now_sec();
  const std::string tmp = dir_ + "/.tmp-" + std::to_string(getpid()) + "-" + std::to_string(++seq_);
  bool direct;
  const int fd = open_maybe_direct(tmp, O_WRONLY | O_CREAT | O_EXCL, direct);
  if (fd < 0) {
    spdlog::warn("conversation store: cannot create {}: {}", tmp, strerror(errno));
    return false;
  }
  if (fallocate(fd, 0, 0, (off_t)fb) != 0 && errno == ENOSPC) {
    spdlog::warn("conversation store: no space for {} on {}", human_bytes((double)fb), dir_);
    ::close(fd);
    unlink(tmp.c_str());
    return false;
  }
  bool ok = io(fd, true, const_cast<uint8_t*>(blob), bytes, e.data_off, &e.hash);
  if (ok) {  // the header last: a file with a valid header has its whole blob
    uint8_t* hb = (uint8_t*)aligned_alloc(kAlign, e.data_off);
    memset(hb, 0, e.data_off);
    Hdr h{
        kMagic, kVersion, (uint32_t)sizeof(Hdr), fp_, tokens.size() | (shared ? kSharedBit : 0), bytes, e.hash, th, id,
        base,   0};
    h.self_hash = park_mix(0, &h, offsetof(Hdr, self_hash));
    memcpy(hb, &h, sizeof h);
    memcpy(hb + sizeof h, tokens.data(), tokens.size() * 4);
    ok = pwrite(fd, hb, e.data_off, 0) == (ssize_t)e.data_off && fdatasync(fd) == 0;
    if (!ok) spdlog::warn("conversation store: header of {}: {}", tmp, strerror(errno));
    free(hb);
  }
  if (ok && !direct) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
  ::close(fd);
  if (ok && rename(tmp.c_str(), e.path.c_str()) != 0) {
    spdlog::warn("conversation store: rename to {}: {}", e.path, strerror(errno));
    ok = false;
  }
  if (!ok) {
    unlink(tmp.c_str());
    return false;
  }
  const double dt = now_sec() - t0;
  e.used = ++clock_;
  e.shared = shared;
  if (!base) e.head.assign(blob, blob + std::min(bytes, kHeadBytes));
  used_ += fb;
  e_.push_back(std::move(e));
  spdlog::info("conversation store: wrote {} tokens ({}) to disk in {:.0f} ms ({:.2f} GB/s{}); {} on disk, {}",
               tokens.size(), human_bytes((double)bytes), dt * 1e3, (double)bytes / dt / 1e9,
               direct ? "" : ", buffered", e_.size(), human_bytes((double)used_));
  return true;
}

int ParkDisk::find(const std::vector<int32_t>& prompt, size_t min) const {
  int best = -1;
  for (size_t i = 0; i < e_.size(); ++i) {
    const auto& t = e_[i].tokens;
    if (t.size() < prompt.size() && t.size() > min && std::equal(t.begin(), t.end(), prompt.begin()) &&
        (best < 0 || t.size() > e_[(size_t)best].tokens.size()))
      best = (int)i;
  }
  return best;
}

size_t ParkDisk::fork_point(const std::vector<int32_t>& prompt) const {
  size_t best = 0;
  for (const auto& e : e_) {
    const auto& t = e.tokens;
    const size_t n = std::min(t.size(), prompt.size());
    size_t k = 0;
    while (k < n && t[k] == prompt[k]) ++k;
    if (k < t.size() && k < prompt.size()) best = std::max(best, k);
  }
  return best;
}

bool ParkDisk::contains(const std::vector<int32_t>& tokens) const {
  for (const auto& e : e_)
    if (e.tokens == tokens) return true;
  return false;
}

bool ParkDisk::get(int i, uint8_t* dst) {
  ZoneScopedN("store disk read");
  Entry& e = e_[(size_t)i];
  const double t0 = now_sec();
  bool direct;
  const int fd = open_maybe_direct(e.path, O_RDONLY, direct);
  if (fd < 0) {
    spdlog::warn("conversation store: cannot open {}: {}", e.path, strerror(errno));
    drop(i);
    return false;
  }
  uint64_t h = 0;
  bool ok = io(fd, false, dst, e.bytes, e.data_off, &h);
  if (ok && h != e.hash) {
    spdlog::warn("conversation store: {}: blob hash mismatch ({:016x}, header {:016x}): deleted", e.path, h, e.hash);
    ok = false;
  }
  if (ok) futimens(fd, nullptr);  // LRU order for the next run
  if (!direct) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
  ::close(fd);
  if (!ok) {
    drop(i);
    return false;
  }
  e.used = ++clock_;
  if (!e.base) e.head.assign(dst, dst + std::min(e.bytes, kHeadBytes));
  const double dt = now_sec() - t0;
  spdlog::info("conversation store: read {} tokens ({}) from disk in {:.0f} ms ({:.2f} GB/s)", e.tokens.size(),
               human_bytes((double)e.bytes), dt * 1e3, (double)e.bytes / dt / 1e9);
  return true;
}

int ParkDisk::find_id(uint64_t id) const {
  for (size_t i = 0; i < e_.size(); ++i)
    if (e_[i].id == id) return (int)i;
  return -1;
}

void ParkDisk::drop(int i) {
  const uint64_t id = e_[(size_t)i].id;
  const bool whole = !e_[(size_t)i].base;
  unlink(e_[(size_t)i].path.c_str());
  used_ -= e_[(size_t)i].file_bytes();
  e_.erase(e_.begin() + i);
  if (whole && id)  // the deltas on it go with it
    for (size_t k = e_.size(); k-- > 0;)
      if (e_[k].base == id) drop((int)k);
}

void ParkDisk::drop_prefixes(const std::vector<int32_t>& key, bool keep_equal, uint64_t keep) {
  auto superseded = [&](const Entry& e) {
    const auto& t = e.tokens;
    return !e.shared && t.size() <= key.size() && !(keep_equal && t.size() == key.size()) &&
           std::equal(t.begin(), t.end(), key.begin());
  };
  // the deltas first; a whole state stays while a delta on it does (and so does `keep`)
  for (size_t i = e_.size(); i-- > 0;)
    if (e_[i].base && superseded(e_[i])) drop((int)i);
  for (size_t i = e_.size(); i-- > 0;) {
    if (i >= e_.size() || e_[i].base || !superseded(e_[i]) || (keep && e_[i].id == keep)) continue;
    bool held = false;
    for (const Entry& d : e_) held |= d.base == e_[i].id;
    if (!held) drop((int)i);
  }
}

}  // namespace xeno
