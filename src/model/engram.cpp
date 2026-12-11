// EngramRows (engram.h): the Engram table rows of a forward fetched from NVMe by io_uring on a dedicated I/O thread
// (or inline on the caller for small batches), through a direct-mapped DDR row cache.
#include "model/engram.h"
#include "core/check.h"
#include "core/json.h"
#include "core/log.h"
#include "core/trace.h"
#include <algorithm>
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__linux__)
#include <liburing.h>
#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#include <time.h>
#endif

namespace xeno {

#if defined(__linux__)
struct EngramRows::Ring {
  io_uring r{};
  ~Ring() { io_uring_queue_exit(&r); }
};
#else
struct EngramRows::Ring {};
#endif

std::vector<EngramTableDesc> EngramRows::tables_from_config(const Json& et, const std::string& dir, const EngramMeta& meta,
                                                            uint32_t layers) {
  XENO_CHECK(et.is_object(), "pack config has no engram_tables (convert the DSV4.1 checkpoint with xeno-convert)");
  std::vector<EngramTableDesc> v;
  for (int li = 0; li < meta.n_layers; ++li) {
    const std::string key = std::to_string(meta.layer_ids[li]);
    if (!(layers >> li & 1) && !et.has(key)) {  // outside the range this process runs: the pack need not hold it
      v.emplace_back();
      continue;
    }
    XENO_CHECK(et.has(key), "engram_tables has no layer {}", key);
    const Json& e = et[key];
    const std::string fmt = e["format"].str(), file = e["file"].str();
    XENO_CHECK(fmt == "e4m3 row + e8m0 per 32" || fmt == "iq4_nl", "engram_tables[{}]: format '{}' unsupported", key, fmt);
    EngramTableDesc d;
    d.format = fmt == "iq4_nl" ? EngramTableDesc::IQ4NL : EngramTableDesc::E4M3;
    d.offset = (uint64_t)e.get_int("offset", 0);
    d.path = !file.empty() && file[0] == '/' ? file : dir + "/" + file;
    d.rows = e["rows"].i64();
    d.dim = (int)e["dim"].i64();
    d.block = (int)e["block"].i64();
    d.row_bytes = (size_t)e["row_bytes"].i64();
    if (e.has("sparse_rows"))  // xeno-convert --engram-rows: exact only for the token sequence it was cut for
      spdlog::warn("Engram table {}: SPARSE validation subset ({} of {} rows; the others read as zeros)", d.path,
                   e["sparse_rows"].i64(), d.rows);
    v.push_back(d);
  }
  return v;
}

EngramRows::EngramRows(const EngramMeta& meta, std::vector<EngramTableDesc> tables, int max_tokens, const Options& opt)
    : m_(meta), t_(std::move(tables)), max_tokens_(max_tokens), opt_(opt), ring_(std::make_unique<Ring>()) {
  ZoneScopedN("engram open");
  const int L = m_.n_layers, C = m_.n_cols();
  XENO_CHECK((int)t_.size() == L, "Engram: {} tables for {} layers", t_.size(), L);
  XENO_CHECK(max_tokens > 0 && opt_.queue_depth > 0 && opt_.queue_depth <= 32768, "Engram rows: max_tokens {}, queue depth {}",
             max_tokens, opt_.queue_depth);
  XENO_CHECK(opt_.cache_rows == 0 || (opt_.cache_rows & (opt_.cache_rows - 1)) == 0, "Engram cache rows {}: not a power of two",
             opt_.cache_rows);
#if defined(__linux__)
  // a filesystem that refuses O_DIRECT: every table through the page cache instead
  for (int li = 0; li < L && !opt_.buffered; ++li) {
    if (!on(li)) continue;
    const int fd = open(t_[li].path.c_str(), O_RDONLY | O_DIRECT);
    if (fd >= 0) {
      close(fd);
    } else if (errno == EINVAL) {
      spdlog::warn("Engram table {}: its filesystem has no O_DIRECT: the tables are read through the page cache", t_[li].path);
      opt_.buffered = true;
    }
  }
#endif
  XENO_CHECK(L <= 32 && (opt_.layers & (L < 32 ? (1u << L) - 1 : ~0u)), "Engram rows: layer mask 0x{:x} of {} layers", opt_.layers, L);
  size_t rb = 0;
  fidx_.assign(L, -1);
  for (int li = 0; li < L; ++li) {
    const EngramTableDesc& d = t_[li];
    if (!on(li)) {  // not read by this process: its table need not even exist here
      fd_.push_back(-1);
      continue;
    }
    XENO_CHECK(d.rows == m_.num_embeddings[li] && d.dim == m_.head_dim && d.block == 32 &&
               d.row_bytes == (d.format == EngramTableDesc::IQ4NL ? (size_t)d.dim / 32 * 18 : (size_t)d.dim + (size_t)d.dim / 32),
               "Engram table {}: {} rows × dim {} / block {} / {} B, metadata says {} rows × {} (+{} scales)",
               d.path, d.rows, d.dim, d.block, d.row_bytes, m_.num_embeddings[li], m_.head_dim,
               m_.head_dim / 32);
    XENO_CHECK(rb == 0 || d.row_bytes == rb, "Engram tables with different row sizes");
    rb = d.row_bytes;
    struct stat sb;
    XENO_CHECK(stat(d.path.c_str(), &sb) == 0, "Engram table {}: {}", d.path, strerror(errno));
    XENO_CHECK(d.format == EngramTableDesc::E4M3 && !d.offset ? (uint64_t)sb.st_size == (uint64_t)d.rows * d.row_bytes
                                                           : (uint64_t)sb.st_size >= d.offset + (uint64_t)d.rows * d.row_bytes,
               "Engram table {}: {} bytes, expected {}{}", d.path, sb.st_size,
               (d.offset + d.rows * (int64_t)d.row_bytes), d.offset ? " or more" : "");
#if defined(__linux__)
    int fd = open(d.path.c_str(), O_RDONLY | (opt_.buffered ? 0 : O_DIRECT));
    XENO_CHECK(fd >= 0, "Engram table {}: open{}: {}", d.path, opt_.buffered ? "" : " O_DIRECT", strerror(errno));
    size_t a = 1;
    if (opt_.buffered) {
      posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);  // no readahead: every read is one random row
    } else {
      // a multiple of every logical block size: correct when the filesystem does not report its DIO alignment
      a = 4096;
#if defined(STATX_DIOALIGN)
      struct statx sx;
      if (statx(fd, "", AT_EMPTY_PATH, STATX_DIOALIGN, &sx) == 0 && (sx.stx_mask & STATX_DIOALIGN)) {
        XENO_CHECK(sx.stx_dio_offset_align && sx.stx_dio_mem_align, "Engram table {}: the filesystem has no O_DIRECT "
                   "(a filesystem that refuses O_DIRECT outright is read through the page cache by itself)", d.path);
        a = std::max<size_t>(sx.stx_dio_offset_align, sx.stx_dio_mem_align);
      }
#endif
    }
    align_ = std::max(align_, a);
#else
    int fd = open(d.path.c_str(), O_RDONLY);
    XENO_CHECK(fd >= 0, "Engram table {}: {}", d.path, strerror(errno));
#if defined(F_NOCACHE)
    fcntl(fd, F_NOCACHE, 1);
#endif
#endif
    fidx_[li] = (int)std::count_if(fd_.begin(), fd_.end(), [](int f) { return f >= 0; });
    fd_.push_back(fd);
  }
  span_ = align_ > 1 ? round_up(rb + align_ - 1, align_) : rb;
  for (Batch& b : slot_) {
    b.raw.assign(L, nullptr);
    b.raw_bytes.assign(L, 0);
    for (int li = 0; li < L; ++li) {
      if (!on(li)) continue;
      const size_t bytes = (size_t)max_tokens * C * rb;
      b.raw[li] = (uint8_t*)(opt_.alloc_fn ? opt_.alloc_fn(bytes) : aligned_alloc(64, round_up(bytes, (size_t)64)));
      XENO_CHECK(b.raw[li], "Engram batch rows: {} bytes", bytes);
      memset(b.raw[li], 0, bytes);
      b.raw_bytes[li] = bytes;
    }
    b.pending = std::make_unique<std::atomic<int>[]>(L);
    for (int li = 0; li < L; ++li) b.pending[li].store(0, std::memory_order_relaxed);
  }
  cache_.assign(L, nullptr);
  tags_.resize(L);
  if (opt_.cache_rows)
    for (int li = 0; li < L; ++li) {
      if (!on(li)) continue;
      const size_t bytes = opt_.cache_rows * rb;
      cache_[li] = (uint8_t*)(opt_.alloc_fn ? opt_.alloc_fn(bytes) : aligned_alloc(64, round_up(bytes, (size_t)64)));
      XENO_CHECK(cache_[li], "Engram row cache: {} bytes", bytes);
      tags_[li].assign(opt_.cache_rows, -1);
    }
  const size_t sa = std::max<size_t>(align_, 4096), sbytes = round_up((size_t)opt_.queue_depth * span_, sa);
  staging_ = (uint8_t*)aligned_alloc(sa, sbytes);
  XENO_CHECK(staging_, "Engram staging: {} bytes", sbytes);
  slot_req_.assign(opt_.queue_depth, 0);
  slot_batch_.assign(opt_.queue_depth, nullptr);
  for (int s = opt_.queue_depth - 1; s >= 0; --s) free_slots_.push_back((uint32_t)s);
#if defined(__linux__)
  int e = io_uring_queue_init((unsigned)opt_.queue_depth, &ring_->r, 0);
  XENO_CHECK(e == 0, "Engram: io_uring_queue_init({}): {} (io_uring disabled? sysctl kernel.io_uring_disabled=0; containers "
             "need a seccomp profile allowing io_uring)", opt_.queue_depth, strerror(-e));
  std::vector<int> reg;  // the read tables' fds, in fidx_ order
  for (int fd : fd_)
    if (fd >= 0) reg.push_back(fd);
  e = io_uring_register_files(&ring_->r, reg.data(), (unsigned)reg.size());
  XENO_CHECK(e == 0, "Engram: io_uring_register_files: {}", strerror(-e));
  iovec iov{staging_, sbytes};
  e = io_uring_register_buffers(&ring_->r, &iov, 1);
  XENO_CHECK(e == 0, "Engram: io_uring_register_buffers({} B): {} (RLIMIT_MEMLOCK too low? ulimit -l)", sbytes, strerror(-e));
#endif
#if defined(__linux__)
  const char* io = opt_.buffered ? "io_uring, page cache" : "io_uring, O_DIRECT";
#else
  const char* io = "synchronous pread (non-Linux test build)";
#endif
  const int nread = (int)std::count_if(fd_.begin(), fd_.end(), [](int f) { return f >= 0; });
  nread_ = nread;
  for (int li = 0; li < L; ++li)
    if (on(li)) last_on_ = li;
  spdlog::info("Engram rows: {} of {} tables of {}-byte rows, {}, alignment {} (span {} B), queue depth {}, cache {} rows/table ({})",
               nread, L, (int)rb, io, align_, span_, opt_.queue_depth, opt_.cache_rows,
               human_bytes((double)opt_.cache_rows * rb * nread));
  st_ = std::make_unique<AStats>();
  io_ = std::thread([this] { io_main(); });  // last: everything it touches exists
}

// one writer at a time per field: the control thread (begin / prefetch / wait), or the I/O state's owner (plan, reads,
// reaps: the I/O thread, or the control thread during an inline batch — the mu_ hand-over orders the two)
struct EngramRows::AStats {
  std::atomic<uint64_t> lookups{0}, dedup{0}, hits{0}, reads{0}, read_bytes{0}, cancelled{0};
  std::atomic<uint64_t> batches{0}, prefetched{0}, adopted{0}, dropped{0}, lead_reads{0}, reaps{0}, skipped{0};
  std::atomic<uint64_t> inline_batches{0}, inline_waits{0}, inline_blocked{0}, inline_wait_rows{0};
  // (C++20 value-initialises default-constructed atomics to 0)
  std::atomic<uint64_t> misses[kStatLayers], waits[kStatLayers], blocked[kStatLayers], wait_rows[kStatLayers];
};

namespace {
inline void bump(std::atomic<uint64_t>& a, uint64_t x = 1) {  // single writer: no locked read-modify-write
  a.store(a.load(std::memory_order_relaxed) + x, std::memory_order_relaxed);
}
}  // namespace

EngramRows::~EngramRows() {
  if (own_) {  // an inline batch not waited for: its reads land in the staging pool, so finish them first
    cancel_rest(*cur_);
    while (inflight_ > 0) reap(1);
    release();
  }
  {  // nothing queued is read any more; the batch in progress drains what is in flight before the staging memory goes
    std::lock_guard<std::mutex> lk(mu_);
    for (Batch* b : queue_) b->drop.store(true, std::memory_order_release);
    if (pre_) pre_->drop.store(true, std::memory_order_release);
    stop_ = true;
  }
  cv_.notify_all();
  if (io_.joinable()) io_.join();
  ring_.reset();
  for (int fd : fd_)
    if (fd >= 0) close(fd);
  for (size_t li = 0; li < cache_.size(); ++li)
    if (cache_[li]) {
      if (opt_.free_fn) opt_.free_fn(cache_[li], opt_.cache_rows * t_[li].row_bytes);
      else free(cache_[li]);
    }
  for (Batch& b : slot_)
    for (size_t li = 0; li < b.raw.size(); ++li)
      if (b.raw[li]) {
        if (opt_.free_fn) opt_.free_fn(b.raw[li], b.raw_bytes[li]);
        else free(b.raw[li]);
      }
  free(staging_);
}

EngramRows::Stats EngramRows::stats() const {
  auto g = [](const std::atomic<uint64_t>& a) { return a.load(std::memory_order_acquire); };
  const AStats& a = *st_;
  Stats s;
  s.lookups = g(a.lookups), s.dedup = g(a.dedup), s.hits = g(a.hits), s.reads = g(a.reads), s.read_bytes = g(a.read_bytes);
  s.cancelled = g(a.cancelled), s.batches = g(a.batches), s.prefetched = g(a.prefetched), s.adopted = g(a.adopted);
  s.dropped = g(a.dropped), s.lead_reads = g(a.lead_reads), s.reaps = g(a.reaps);
  s.skipped = g(a.skipped), s.inline_batches = g(a.inline_batches), s.inline_waits = g(a.inline_waits);
  s.inline_blocked = g(a.inline_blocked), s.inline_wait_rows = g(a.inline_wait_rows);
  for (int k = 0; k < kStatLayers; ++k) s.misses[k] = g(a.misses[k]), s.waits[k] = g(a.waits[k]), s.blocked[k] = g(a.blocked[k]), s.wait_rows[k] = g(a.wait_rows[k]);
#if defined(__linux__)
  // the I/O thread's CPU time (its thread clock) and involuntary switches (/proc: it was runnable but another thread
  // had its CPU — a helper or the GPU driver on the same SMT sibling)
  clockid_t cid;
  timespec ts;
  if (pthread_getcpuclockid(const_cast<std::thread&>(io_).native_handle(), &cid) == 0 && clock_gettime(cid, &ts) == 0)
    s.io_cpu_ns = (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
  if (const int tid = io_tid_.load(std::memory_order_acquire)) {
    if (FILE* f = fopen(fmt::format("/proc/self/task/{}/status", tid).c_str(), "r")) {
      char line[256];
      unsigned long long v;
      while (fgets(line, sizeof line, f))
        if (sscanf(line, "nonvoluntary_ctxt_switches: %llu", &v) == 1) s.io_nivcsw = v;
      fclose(f);
    }
    // field 39 of /proc/<tid>/stat: the CPU it last ran on
    if (FILE* f = fopen(fmt::format("/proc/self/task/{}/stat", tid).c_str(), "r")) {
      char buf[1024];
      const size_t got = fread(buf, 1, sizeof buf - 1, f);
      fclose(f);
      buf[got] = 0;
      const char* q = strrchr(buf, ')');  // comm may hold spaces: count fields after it (field 3 = state)
      for (int fld = 2; q && *q && fld < 39; ++q)
        if (*q == ' ') ++fld;
      if (q && *q) s.io_cpu = atoi(q);
    }
  }
#endif
  return s;
}

size_t EngramRows::buffer_bytes() const {
  size_t b = round_up((size_t)opt_.queue_depth * span_, std::max<size_t>(align_, 4096));
  if (!opt_.alloc_fn)
    for (const Batch& s : slot_)
      for (size_t r : s.raw_bytes) b += r;
  return b;
}
size_t EngramRows::batch_bytes() const {
  size_t b = 0;
  if (opt_.alloc_fn)
    for (const Batch& s : slot_)
      for (size_t r : s.raw_bytes) b += r;
  return b;
}

// ---- control thread: begin / prefetch / wait

void EngramRows::validate(const int64_t* hashes, int n) const {
  const int L = m_.n_layers, C = m_.n_cols();
  for (int li = 0; li < L; ++li) {
    if (!on(li)) continue;
    const int64_t rows = t_[li].rows;
    for (int t = 0; t < n; ++t)
      for (int c = 0; c < C; ++c) {
        const int64_t r = hashes[((size_t)t * L + li) * C + c];
        XENO_CHECK(r >= 0 && r < rows, "Engram layer {}: row {} outside the table's {}", m_.layer_ids[li], r,
                   rows);
      }
  }
}

bool EngramRows::done(const Batch* b) const {
  for (int li = 0; li < m_.n_layers; ++li)
    if (b->pending[li].load(std::memory_order_acquire) != 0) return false;
  return true;
}

void EngramRows::drained(Batch* b) const {
  for (int li = 0; li < m_.n_layers; ++li)
    for (int v; (v = b->pending[li].load(std::memory_order_acquire)) != 0;) b->pending[li].wait(v, std::memory_order_acquire);
}

void EngramRows::setup(Batch* b, const int64_t* hashes, int n, bool ahead) {
  drained(b);  // callers pick a drained slot (prefetch skips otherwise); a dropped prefetch would land in it
  const int L = m_.n_layers;
  b->n = n;
  b->ids.assign(hashes, hashes + (size_t)n * L * m_.n_cols());
  b->drop.store(false, std::memory_order_relaxed);
  b->ahead.store(ahead, std::memory_order_relaxed);
  for (int li = 0; li < L; ++li) b->pending[li].store(on(li) ? 1 : 0, std::memory_order_relaxed);  // +1: not planned
}

EngramRows::Batch* EngramRows::hand(Batch* b, const int64_t* hashes, int n, bool ahead) {
  setup(b, hashes, n, ahead);
  {
    std::lock_guard<std::mutex> lk(mu_);
    queue_.push_back(b);
  }
  cv_.notify_one();
  return b;
}

bool EngramRows::try_own() {
  std::lock_guard<std::mutex> lk(mu_);
  if (busy_ || !queue_.empty()) return false;
  inl_ = true;
  return true;
}

void EngramRows::release() {
  own_ = false;
  {
    std::lock_guard<std::mutex> lk(mu_);
    inl_ = false;
    if (queue_.empty()) return;
  }
  cv_.notify_one();  // a batch queued meanwhile (a prefetch) starts now
}

void EngramRows::begin(const int64_t* hashes, int n, bool keep_ahead, uint64_t ticket) {
  ZoneScopedN("engram begin");
  ZoneValue(n);
  XENO_CHECK(n >= 0 && n <= max_tokens_, "Engram rows: {} tokens, built for {}", n, max_tokens_);
  if (cur_)
    for (int li = 0; li < m_.n_layers; ++li)
      XENO_CHECK(cur_->pending[li].load(std::memory_order_acquire) == 0,
                 "Engram rows: begin() before the previous batch's layer {} was waited for", li);
  const bool known = ticket && pre_ && ticket == pre_ticket_ && pre_->n == n;  // (validated by prefetch)
  if (!known) validate(hashes, n);
  bump(st_->batches);
  cur_inl_ = false;
  // cur_ (read by the last forward, complete) is free now; the first batch takes slot 1 (a prefetch before the first
  // begin() is in slot 0)
  Batch* const fresh = cur_ ? cur_ : &slot_[1];
  if (pre_) {
    Batch* p = pre_;
    if (known || (p->n == n && memcmp(p->ids.data(), hashes, (size_t)n * m_.n_layers * m_.n_cols() * sizeof(int64_t)) == 0)) {
      pre_ = nullptr;
      p->ahead.store(false, std::memory_order_relaxed);
      bump(st_->adopted);
      cur_ = p;
      return;
    }
    if (!keep_ahead) {
      pre_ = nullptr;
      p->drop.store(true, std::memory_order_release);  // drains on its own; prefetch() skips its slot until it has
      bump(st_->dropped);
    }
  }
  // small batch, idle I/O thread: plan and submit right here, reap in wait() (no thread hop on the decode path)
  if (opt_.inline_small && (size_t)n * m_.n_cols() * nread_ <= (size_t)opt_.queue_depth && try_own()) {
    setup(fresh, hashes, n, false);
    cur_ = fresh;
    own_ = cur_inl_ = true;
    bump(st_->inline_batches);
    plan(*fresh);
    submit_some(*fresh);  // every read fits in the queue (free slots: the I/O thread left nothing in flight)
#if defined(__linux__)
    if (fresh->inflight > 0) {
      const int e = io_uring_submit(&ring_->r);
      XENO_CHECK(e >= 0, "Engram: io_uring_submit: {}", strerror(-e));
    }
#endif
    if (fresh->next == fresh->reqs.size() && fresh->inflight == 0) release();  // all hits (or synchronous reads)
    return;
  }
  cur_ = hand(fresh, hashes, n, false);
}

uint64_t EngramRows::prefetch(const int64_t* hashes, int n) {
  ZoneScopedN("engram prefetch");
  ZoneValue(n);
  XENO_CHECK(n > 0 && n <= max_tokens_, "Engram rows: prefetch of {} tokens, built for {}", n, max_tokens_);
  validate(hashes, n);
  Batch* b = cur_ == &slot_[0] ? &slot_[1] : &slot_[0];  // the outstanding prefetch, if any, is in this slot too
  if (pre_) {  // a second hint before begin()
    if (pre_->n == n && memcmp(pre_->ids.data(), hashes, (size_t)n * m_.n_layers * m_.n_cols() * sizeof(int64_t)) == 0)
      return pre_ticket_;  // the same lookups: already on their way
    pre_->drop.store(true, std::memory_order_release);  // the first one is not going to be used
    bump(st_->dropped);
    pre_ = nullptr;
  }
  // the slot still drains a dropped prefetch (rollback / snapshot mismatch, a replaced hint): no hint rather than a
  // forward blocked on reads it does not need
  if (!done(b)) {
    bump(st_->skipped);
    return 0;
  }
  bump(st_->prefetched);
  pre_ = hand(b, hashes, n, true);
  return pre_ticket_ = ++tickets_;
}

void EngramRows::wait(int li) {
  XENO_CHECK(li >= 0 && li < m_.n_layers && on(li) && cur_, "Engram layer index {} (not read by this process: Options::layers)", li);
  ZoneScopedN("wait: engram rows");
  ZoneValue(li);
  std::atomic<int>& p = cur_->pending[li];
  const int k = std::min(li, kStatLayers - 1);
  if (own_) reap(0);  // inline: first take what completed meanwhile, so the counters below see only rows still due
  int v = p.load(std::memory_order_acquire);
  bump(st_->waits[k]);
  if (v) bump(st_->blocked[k]), bump(st_->wait_rows[k], (uint64_t)v);
  if (cur_inl_) {
    bump(st_->inline_waits);
    if (v) bump(st_->inline_blocked), bump(st_->inline_wait_rows, (uint64_t)v);
  }
  if (own_) {  // inline batch: this thread owns the ring; reap until the layer is complete
    Batch& b = *cur_;
    while (p.load(std::memory_order_relaxed) != 0) {
      submit_some(b);
      reap(1);
    }
    if (b.next == b.reqs.size() && b.inflight == 0) release();
    return;
  }
  while (v != 0) {  // futex: the I/O thread wakes it once, when the layer's last row has landed
    p.wait(v, std::memory_order_acquire);
    v = p.load(std::memory_order_acquire);
  }
}

// ---- I/O thread

void EngramRows::io_main() {
#if defined(__linux__)
  io_tid_.store((int)syscall(SYS_gettid), std::memory_order_release);
#endif
  trace::name_thread("engram io");
  if (opt_.io_init) opt_.io_init();
  for (;;) {
    Batch* b;
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_.wait(lk, [&] { return stop_ || (!queue_.empty() && !inl_); });
      if (queue_.empty() || inl_) return;  // stop (the destructor ended any inline batch first)
      b = queue_.front();
      queue_.pop_front();
      busy_ = true;
    }
    ZoneScopedN("engram batch");
    ZoneValue(b->n);
    // one batch at a time: its cache lookups see every row of the batches before it (timing-free hits). This thread
    // holds one extra pending count on the batch's last layer (consumed last) until it has left the ring and cleared
    // busy_: a wait() that returns for that layer finds the I/O thread idle, so the begin() after it (a decode step
    // after a queued prefill chunk) goes inline deterministically
    b->pending[last_on_].fetch_add(1, std::memory_order_relaxed);
    plan(*b);
    // a batch that fits the queue (a decode step's): layer by layer, a layer's rows landed before the next layer's
    // reads are submitted — the step reaches its first Engram layer while the kernel would still be taking the later
    // layers' reads
    const bool by_layer = b->reqs.size() <= (size_t)opt_.queue_depth;
    while (b->next < b->reqs.size() || b->inflight > 0) {
      if (b->drop.load(std::memory_order_acquire)) cancel_rest(*b);
      size_t end = b->reqs.size();
      if (by_layer && b->next < end) {
        const int li = b->reqs[b->next].li;
        for (end = b->next; end < b->reqs.size() && b->reqs[end].li == li;) ++end;
      }
      submit_some(*b, end);
      if (b->inflight > 0) reap(by_layer ? (unsigned)b->inflight : (unsigned)std::max(1, inflight_ / 8));
    }
    {
      std::lock_guard<std::mutex> lk(mu_);
      busy_ = false;  // nothing in flight: the I/O state is free for an inline batch
    }
    land(*b, last_on_);  // the hold
  }
}

void EngramRows::land(Batch& b, int li) {
  if (b.pending[li].fetch_sub(1, std::memory_order_acq_rel) == 1) b.pending[li].notify_all();
}

void EngramRows::finish_row(Batch& b, int li, const uint8_t* bytes, uint32_t d0, uint32_t d1) {
  const size_t rb = t_[li].row_bytes;
  uint8_t* base = b.raw[li];
  for (uint32_t d = d0; d < d1; ++d) memcpy(base + (size_t)b.dst[d] * rb, bytes, rb);
}

void EngramRows::plan(Batch& b) {
  ZoneScopedN("engram plan");
  const int L = m_.n_layers, C = m_.n_cols(), n = b.n;
  b.reqs.clear();
  b.dst.clear();
  b.next = 0;
  b.inflight = 0;
  for (int li = 0; li < L; ++li) {
    if (!on(li)) continue;
    if (b.drop.load(std::memory_order_acquire)) {  // dropped before it started: nothing read, nothing counted
      land(b, li);
      continue;
    }
    const size_t rb = t_[li].row_bytes;
    sort_.clear();
    for (int t = 0; t < n; ++t)
      for (int c = 0; c < C; ++c) sort_.emplace_back(b.ids[((size_t)t * L + li) * C + c], (uint32_t)(t * C + c));
    // one token's columns live in disjoint bucket ranges (distinct rows); across tokens a repeated n-gram repeats them
    if (n > 1) std::sort(sort_.begin(), sort_.end());
    bump(st_->lookups, sort_.size());
    const size_t r0 = b.reqs.size();
    uint64_t dedup = 0, hits = 0;
    for (size_t a = 0; a < sort_.size();) {
      size_t e = a + 1;
      while (e < sort_.size() && sort_[e].first == sort_[a].first) ++e;
      const int64_t row = sort_[a].first;
      const uint32_t d0 = (uint32_t)b.dst.size();
      for (size_t k = a; k < e; ++k) b.dst.push_back(sort_[k].second);
      const uint32_t d1 = (uint32_t)b.dst.size();
      dedup += e - a - 1;
      const size_t slot = opt_.cache_rows ? (size_t)row & (opt_.cache_rows - 1) : 0;
      if (opt_.cache_rows && tags_[li][slot] == row) {
        finish_row(b, li, cache_[li] + slot * rb, d0, d1);
        ++hits;
      } else {
        b.reqs.push_back({li, row, d0, d1});
      }
      a = e;
    }
    // misses claim their cache slots after every lookup of the layer (lookups see the cache as the batch found it);
    // the last miss mapping to a slot owns it, and only its read writes the slot (complete)
    if (opt_.cache_rows)
      for (size_t i = r0; i < b.reqs.size(); ++i) tags_[li][(size_t)b.reqs[i].row & (opt_.cache_rows - 1)] = b.reqs[i].row;
    bump(st_->dedup, dedup);
    bump(st_->hits, hits);
    if (opt_.cache_rows) {
      TracyPlot("engram cache hits", (int64_t)hits);
      TracyPlot("engram cache misses", (int64_t)(b.reqs.size() - r0));
      TracyPlot("engram cache hit rate", (double)hits / (double)std::max<size_t>(1, hits + b.reqs.size() - r0));
    }
    bump(st_->misses[std::min(li, kStatLayers - 1)], b.reqs.size() - r0);
    b.pending[li].fetch_add((int)(b.reqs.size() - r0), std::memory_order_relaxed);
    land(b, li);  // the plan's +1
  }
}

void EngramRows::cancel_rest(Batch& b) {
  for (; b.next < b.reqs.size(); ++b.next) {
    const Req& q = b.reqs[b.next];
    if (opt_.cache_rows) {  // its claim will never be filled
      int64_t& tag = tags_[q.li][(size_t)q.row & (opt_.cache_rows - 1)];
      if (tag == q.row) tag = -1;
    }
    bump(st_->cancelled);
    land(b, q.li);
  }
}

void EngramRows::complete(uint32_t slot, int res) {
  Batch& b = *slot_batch_[slot];
  const Req& q = b.reqs[slot_req_[slot]];
  const size_t rb = t_[q.li].row_bytes;
  const uint64_t off = t_[q.li].offset + (uint64_t)q.row * rb, a0 = align_ > 1 ? off & ~(uint64_t)(align_ - 1) : off;
  XENO_CHECK(res >= 0 && (uint64_t)res >= off - a0 + rb, "Engram layer {}: read of row {} returned {}{}{}", m_.layer_ids[q.li],
             q.row, res, res < 0 ? ": " : "", res < 0 ? strerror(-res) : "");
  const uint8_t* bytes = staging_ + (size_t)slot * span_ + (off - a0);
  finish_row(b, q.li, bytes, q.d0, q.d1);
  if (opt_.cache_rows) {
    const size_t cs = (size_t)q.row & (opt_.cache_rows - 1);
    if (tags_[q.li][cs] == q.row) memcpy(cache_[q.li] + cs * rb, bytes, rb);
  }
  bump(st_->reads);
  bump(st_->read_bytes, (uint64_t)res);
  --b.inflight;
  --inflight_;
  free_slots_.push_back(slot);
  land(b, q.li);  // last: the control thread may reuse the batch once its counts reach 0
}

void EngramRows::submit_some(Batch& b, size_t end) {
  const bool ahead = b.ahead.load(std::memory_order_relaxed);
  end = std::min(end, b.reqs.size());
#if defined(__linux__)
  while (b.next < end && !free_slots_.empty()) {
    io_uring_sqe* sqe = io_uring_get_sqe(&ring_->r);
    if (!sqe) break;
    const uint32_t slot = free_slots_.back();
    free_slots_.pop_back();
    const Req& q = b.reqs[b.next];
    const size_t rb = t_[q.li].row_bytes;
    const uint64_t off = t_[q.li].offset + (uint64_t)q.row * rb;
    const uint64_t a0 = align_ > 1 ? off & ~(uint64_t)(align_ - 1) : off;
    const uint64_t len = align_ > 1 ? round_up(off + rb, (uint64_t)align_) - a0 : rb;
    io_uring_prep_read_fixed(sqe, fidx_[q.li], staging_ + (size_t)slot * span_, (unsigned)len, a0, 0);
    sqe->flags |= IOSQE_FIXED_FILE;
    io_uring_sqe_set_data64(sqe, slot);
    slot_req_[slot] = (uint32_t)b.next++;
    slot_batch_[slot] = &b;
    ++b.inflight;
    ++inflight_;
    if (ahead) bump(st_->lead_reads);
  }
  // submitted by reap's submit_and_wait (one syscall per refill)
#else
  // test portability (macOS): synchronous reads, one at a time (a drop is seen between them)
  while (b.next < end && !b.drop.load(std::memory_order_acquire)) {
    const Req& q = b.reqs[b.next];
    const size_t rb = t_[q.li].row_bytes;
    const uint32_t slot = free_slots_.back();
    free_slots_.pop_back();
    slot_req_[slot] = (uint32_t)b.next++;
    slot_batch_[slot] = &b;
    ++b.inflight;
    ++inflight_;
    if (ahead) bump(st_->lead_reads);
    const ssize_t got = pread(fd_[q.li], staging_ + (size_t)slot * span_, rb, (off_t)(t_[q.li].offset + (uint64_t)q.row * rb));
    XENO_CHECK(got == (ssize_t)rb, "Engram layer {}: read row {}: {}", m_.layer_ids[q.li], q.row,
               got < 0 ? strerror(errno) : "short read");
    complete(slot, (int)got);
  }
#endif
}

void EngramRows::reap(unsigned want) {
#if defined(__linux__)
  ZoneScopedN("engram reap");
  // the I/O thread asks for 1/8 of the reads in flight (the queue stays >= 7/8 full), an inline wait() for 1 (0: only
  // what has completed, no sleep)
  int e;
  while ((e = want ? io_uring_submit_and_wait(&ring_->r, want) : io_uring_submit(&ring_->r)) == -EINTR) {}
  XENO_CHECK(e >= 0, "Engram: io_uring_submit_and_wait: {}", strerror(-e));
  io_uring_cqe* cqe;
  unsigned head, seen = 0;
  io_uring_for_each_cqe(&ring_->r, head, cqe) {
    complete((uint32_t)io_uring_cqe_get_data64(cqe), cqe->res);
    ++seen;
  }
  io_uring_cq_advance(&ring_->r, seen);
  if (seen) bump(st_->reaps);
#else
  (void)want;
#endif
}

}  // namespace xeno
