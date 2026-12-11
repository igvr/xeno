// Pack loading: the manifest, node / DDR / common segments read into node memory (direct) or mapped (mmap), and
// tensor lookup. The writer is pack_writer.cpp, GGUF-backed packs are made by pack_gguf.cpp.
#include "io/pack.h"

#include <fcntl.h>
#include <fmt/format.h>
#include <malloc.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <thread>

#include "core/check.h"
#include "core/log.h"
#include "core/trace.h"
#include "io/gguf.h"

namespace xeno {

std::string pack_key(const std::string& name, int seg) { return name + "@" + std::to_string(seg); }

Pack::Pack(const std::string& dir, LoadMode mode, PackSkip skip) : dir_(dir), mode_(mode) {
  ZoneScopedN("pack load");
  {
    ScopedDdrPolicy ddr;  // flat mode: the (large) manifest and tensor table are metadata: keep them out of HBM
    parse_manifest();
  }
  malloc_trim(0);  // the parsed tree, freed above, is larger than the table made from it
  size_t ndropped = 0;
  if (skip)
    for (auto& [k, t] : by_key_)
      if (t.seg >= 0 &&
          skip(t, config_)) {  // node / DDR segments only: common tensors are shared, gpu.bin is never loaded
        t.dropped = true;
        dropped_bytes_ += t.bytes;
        ++ndropped;
      }
  const Topology& topo = topology();
  if ((int)topo.nodes.size() != nnodes_)
    spdlog::warn("pack built for {} nodes, the machine has {}", nnodes_, topo.nodes.size());
  double t0 = now_sec();
  if (mode_ == LoadMode::Direct)
    load_direct();
  else
    load_mmap();
  size_t total = common_size_, ddr_total = 0;
  for (auto s : seg_size_) total += s;
  for (auto s : ddr_size_) ddr_total += s;
  total += ddr_total;
  double dt = now_sec() - t0;
  spdlog::info("pack loaded ({}): {} in {:.1f}s ({:.2f} GB/s){}{}", mode_ == LoadMode::Direct ? "direct" : "mmap",
               human_bytes((double)total), dt, total / dt / 1e9,
               ddr_total ? fmt::format(", of it {} DDR tier{}", human_bytes((double)ddr_total),
                                       topo.ddr_nodes.empty() ? " (no DDR on this machine: in node memory)" : "")
                         : "",
               gpu_size_ ? fmt::format(", + {} GPU-only segment", human_bytes((double)gpu_size_)) : "");
  if (ndropped)
    spdlog::info("pack: {} tensors ({}) replaced or not read by the model, {}", ndropped,
                 human_bytes((double)dropped_bytes_),
                 mode_ == LoadMode::Direct ? "not loaded" : "unmapped views (never paged in)");
}

void Pack::parse_manifest() {
  ZoneScopedN("pack: manifest");
  const Json man = Json::parse(read_file(dir_ + "/manifest.json"));
  config_ = man["config"];
  nnodes_ = (int)man["nnodes"].i64();
  for (auto& s : man["segment_bytes"].arr()) seg_size_.push_back((size_t)s.i64());
  common_size_ = seg_size_.back();
  seg_size_.pop_back();
  gpu_size_ = (size_t)man.get_int("gpu_segment_bytes", 0);
  ddr_size_.assign(nnodes_, 0);
  if (man.has("ddr_segment_bytes")) {
    const auto& d = man["ddr_segment_bytes"].arr();
    for (int n = 0; n < nnodes_ && n < (int)d.size(); ++n) ddr_size_[n] = (size_t)d[n].i64();
  }
  for (auto& j : man["tensors"].arr()) {
    PackTensorInfo t;
    t.name = j["name"].str();
    t.seg = (int)j["seg"].i64();
    t.ddr = j.has("tier") && j["tier"].str() == "ddr";
    t.offset = (size_t)j["offset"].i64();
    t.bytes = (size_t)j["bytes"].i64();
    if (j.has("fmt")) {
      t.packed = true;
      t.fmt = wfmt_from_name(j["fmt"].str());
      t.N = j["N"].i64();
      t.K = j["K"].i64();
    } else {
      t.dtype = j["dtype"].str();
      for (auto& s : j["shape"].arr()) t.shape.push_back(s.i64());
    }
    t.meta = j["meta"];
    if (j.has("src")) {  // [file, offset, "TYPE", rows, K, "op"(, c0, c1)]
      const auto& a = j["src"].arr();
      XENO_CHECK(a.size() == 6 || a.size() == 8, "{}: tensor {}: src", dir_, t.name);
      t.src.file = (int)a[0].i64();
      t.src.off = (uint64_t)a[1].i64();
      t.src.type = gg_type_from_name(a[2].str());
      t.src.rows = a[3].i64();
      t.src.K = a[4].i64();
      t.src.op = a[5].str();
      if (a.size() == 8) t.src.c0 = a[6].i64(), t.src.c1 = a[7].i64();
      XENO_CHECK(t.src.file >= 0 && gg_block_weights(t.src.type) > 0 && t.src.rows > 0 && t.src.K > 0,
                 "{}: tensor {}: src file {}, type {}, {} x {}", dir_, t.name, t.src.file, a[2].str(), t.src.rows,
                 t.src.K);
    }
    by_key_[pack_key(t.name, t.seg)] = t;
  }
  if (man.has("source")) {
    const Json& so = man["source"];
    XENO_CHECK(so.get_str("kind", "") == "gguf", "{}: source kind '{}' (this build reads gguf)", dir_,
               so.get_str("kind", ""));
    for (auto& f : so["files"].arr()) {
      const std::string p = f.str();
      src_files_.push_back(!p.empty() && p[0] == '/' ? p : dir_ + "/" + p);
    }
    for (auto& [k, t] : by_key_)
      XENO_CHECK(t.src.file >= 0 && t.src.file < (int)src_files_.size(),
                 "{}: tensor {} has no source in a GGUF-backed pack", dir_, t.name);
  }
}

void Pack::map_gpu() {
  if (gpu_base_ || !gpu_size_) return;
  if (from_gguf()) return stage_gpu_from_source();
  const std::string p = dir_ + "/gpu.bin";
  int fd = open(p.c_str(), O_RDONLY);
  XENO_CHECK(fd >= 0, "open {}", p);
  void* m = mmap(nullptr, gpu_size_, PROT_READ, MAP_SHARED, fd, 0);
  close(fd);
  XENO_CHECK(m != MAP_FAILED, "mmap {}", p);
  gpu_base_ = (uint8_t*)m;
}

// gpu_map_ != 0: the staging copy of a GGUF-backed pack; else the mapping of gpu.bin.
void Pack::unmap_gpu() {
  if (gpu_map_)
    ddr_staging_free(gpu_base_, gpu_map_);
  else
    munmap(gpu_base_, gpu_size_);
}

void Pack::release_gpu_segment() {
  if (!gpu_base_) return;
  unmap_gpu();
  gpu_base_ = nullptr;
  gpu_map_ = 0;
  if (from_gguf()) return;
  int fd = open((dir_ + "/gpu.bin").c_str(), O_RDONLY);
  if (fd >= 0) {
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    close(fd);
  }
}

bool Pack::has_in(const std::string& name, int seg) const { return by_key_.count(pack_key(name, seg)) > 0; }

Pack::~Pack() {
  for (auto& a : allocs_) node_free(a);
  for (auto& [p, s] : maps_) munmap(p, s);
  if (gpu_base_) unmap_gpu();
}

// One contiguous file range -> destination range. Extents of a compacted segment (Pack skip) start on 4 KiB tensor
// boundaries and end on one (or at the file's end), so O_DIRECT's alignment holds for every chunk.
struct ReadExtent {
  size_t src, dst, len;
};

static void read_direct(const std::string& path, uint8_t* dst, const std::vector<ReadExtent>& ext, int nthreads,
                        int pin_node) {
  ZoneScopedN("pack: read");
  ZoneText(path.data(), path.size());
  std::vector<ReadExtent> chunk;  // <= 16 MiB pieces, claimed by the reader threads in file order
  const size_t blk = 16 << 20;
  for (const ReadExtent& e : ext)
    for (size_t o = 0; o < e.len; o += blk) chunk.push_back({e.src + o, e.dst + o, std::min(blk, e.len - o)});
  if (chunk.empty()) return;
  [[maybe_unused]] size_t bytes = 0;
  for (const ReadExtent& c : chunk) bytes += c.len;
  ZoneValue(bytes);
  int fd = open(path.c_str(), O_RDONLY | O_DIRECT);
  if (fd < 0) fd = open(path.c_str(), O_RDONLY);
  XENO_CHECK(fd >= 0, "open {}", path);
  std::atomic<size_t> next{0};
  std::vector<std::thread> th;
  for (int t = 0; t < nthreads; ++t)
    th.emplace_back([&, t] {
      trace::name_thread("pack io");
      const Topology& topo = topology();
      if (pin_node >= 0 && pin_node < (int)topo.nodes.size()) {
        auto& cpus = topo.nodes[pin_node].cpus;
        pin_thread_to_cpu(cpus[t % cpus.size()]);
      }
      for (size_t i; (i = next.fetch_add(1)) < chunk.size();) {
        ZoneScopedN("pack: read chunk");
        const ReadExtent& c = chunk[i];
        size_t done = 0;
        while (done < c.len) {
          ssize_t r = pread(fd, dst + c.dst + done, c.len - done, (off_t)(c.src + done));
          if (r < 0 && errno == EINTR) continue;
          XENO_CHECK(r > 0, "pread {} at {}: {}", path, c.src + done, r < 0 ? strerror(errno) : "end of file");
          done += (size_t)r;
        }
      }
    });
  for (auto& t : th) t.join();
  // The bytes now live in the caller's memory: drop whatever the reads left in the page cache. O_DIRECT leaves
  // nothing, but a filesystem may serve a direct read through the cache (btrfs does): file pages on the readers'
  // nodes during the rest of the load, part of them on the tightest node of the fit check, which does not count
  // active file pages as free.
  posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
  close(fd);
}
static void read_direct(const std::string& path, uint8_t* dst, size_t bytes, int nthreads, int pin_node) {
  read_direct(path, dst, {{0, 0, bytes}}, nthreads, pin_node);
}

// The extents of one node / DDR segment file without its dropped tensors; a dropped tensor's span runs to the next
// tensor's offset (its 4 KiB padding goes with it). Rewrites the kept tensors' offsets to the compacted layout and
// returns its size (= the file size when nothing is dropped).
static size_t compact_segment(std::map<std::string, PackTensorInfo>& by_key, int seg, bool ddr, size_t file_bytes,
                              std::vector<ReadExtent>& ext) {
  std::vector<PackTensorInfo*> ts;
  for (auto& [k, t] : by_key)
    if (t.seg == seg && t.ddr == ddr) ts.push_back(&t);
  std::sort(ts.begin(), ts.end(),
            [](const PackTensorInfo* a, const PackTensorInfo* b) { return a->offset < b->offset; });
  ext.clear();
  size_t src = 0, dst = 0;  // start of the pending kept range (file / compacted)
  for (size_t i = 0; i < ts.size(); ++i) {
    PackTensorInfo& t = *ts[i];
    if (!t.dropped) {
      t.offset = dst + (t.offset - src);
      continue;
    }
    const size_t end = i + 1 < ts.size() ? ts[i + 1]->offset : file_bytes;
    XENO_CHECK(t.offset >= src && t.offset % kPackAlign == 0 && end >= t.offset, "pack: tensor {} at {} overlaps",
               t.name, t.offset);
    if (t.offset > src) ext.push_back({src, dst, t.offset - src});
    dst += t.offset - src;
    src = end;
  }
  if (file_bytes > src) ext.push_back({src, dst, file_bytes - src});
  dst += file_bytes > src ? file_bytes - src : 0;
  return dst;
}

void Pack::load_direct() {
  XENO_CHECK(!config_.get_bool("dry_run", false),
             "{}: a dry-run pack (xeno-convert --dry-run) has no weights (sparse segments, zeros): load it with "
             "LoadMode::Mmap, for accounting only",
             dir_);
  // Dropped tensors (skip): read around them; node memory only for what the model uses (seg_size_ / ddr_size_ become
  // the resident sizes; offsets are rewritten, so mat() / raw() address the compacted copy).
  std::vector<std::vector<ReadExtent>> seg_ext(nnodes_), ddr_ext(nnodes_);
  for (int n = 0; n < nnodes_; ++n) {
    seg_size_[n] = compact_segment(by_key_, n, false, seg_size_[n], seg_ext[n]);
    ddr_size_[n] = compact_segment(by_key_, n, true, ddr_size_[n], ddr_ext[n]);
  }
  allocate_segments();
  if (from_gguf()) return fill_from_source();
  const int nthreads_io = kIoThreads;
  std::vector<std::thread> th;
  for (int n = 0; n < nnodes_; ++n)
    th.emplace_back([&, n] {
      read_direct(fmt::format("{}/node{}.bin", dir_, n), seg_base_[n], seg_ext[n], nthreads_io, n);
      if (ddr_size_[n]) read_direct(fmt::format("{}/ddr{}.bin", dir_, n), ddr_base_[n], ddr_ext[n], nthreads_io, n);
    });
  for (auto& t : th) t.join();
  if (common_size_) {
    read_direct(dir_ + "/common.bin", common_base_[0], common_size_, nthreads_io, 0);
    ZoneScopedN("pack: replicate common");
    for (int n = 1; n < nnodes_; ++n) memcpy(common_base_[n], common_base_[0], common_size_);
  }
}

// Per node: one allocation holding [segment | common copy], whole GiBs in 1 GiB pages, the rest in 2 MiB pages (one
// 1 GiB-page mapping would round each node up to the next GiB). The DDR segments: the DDR node of each node's socket
// (flat mode), else the node's own memory.
void Pack::allocate_segments() {
  ZoneScopedN("pack: allocate");
  const Topology& topo = topology();
  seg_base_.assign(nnodes_, nullptr);
  common_base_.assign(nnodes_, nullptr);
  node_alloc_.assign(nnodes_, 0);
  for (int n = 0; n < nnodes_; ++n) {
    size_t sz = seg_size_[n] + common_size_;
    int node = n < (int)topo.nodes.size() ? n : 0;
    NodeAlloc a = node_alloc_tiered(node, std::max<size_t>(sz, 4096));
    allocs_.push_back(a);
    node_alloc_[n] = a.size;
    seg_base_[n] = (uint8_t*)a.ptr;
    common_base_[n] = (uint8_t*)a.ptr + seg_size_[n];
    spdlog::info("node {}: {} resident ({} pages{}, {} mapped)", n, human_bytes((double)sz), page_kind_name(a.kind),
                 a.kind == PageKind::Huge1G && a.size % (size_t(1) << 30) ? " + a 2 MiB-page tail" : "",
                 human_bytes((double)a.size));
  }
  ddr_base_.assign(nnodes_, nullptr);
  for (int n = 0; n < nnodes_; ++n) {
    if (!ddr_size_[n]) continue;
    int node = n < (int)topo.nodes.size() ? n : 0;
    NodeAlloc a = ddr_alloc(node, ddr_size_[n]);
    allocs_.push_back(a);
    ddr_base_[n] = (uint8_t*)a.ptr;
    spdlog::info("node {}: {} DDR tier ({}, {} pages)", n, human_bytes((double)ddr_size_[n]),
                 topo.ddr_nodes.empty()
                     ? std::string("node memory: no DDR")
                     : fmt::format("DDR node {}", node < (int)topo.nodes.size() ? topo.nodes[node].ddr_node : -1),
                 page_kind_name(a.kind));
  }
}

void Pack::load_mmap() {
  ZoneScopedN("pack: map");
  seg_base_.assign(nnodes_, nullptr);
  common_base_.assign(nnodes_, nullptr);
  auto map_file = [&](const std::string& p, size_t sz) -> uint8_t* {
    if (!sz) return nullptr;
    if (from_gguf()) {  // no segment files: untouched pages (zeros) until the tensors are made
      void* m = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
      XENO_CHECK(m != MAP_FAILED, "pack: map {} bytes", sz);
      maps_.push_back({m, sz});
      return (uint8_t*)m;
    }
    int fd = open(p.c_str(), O_RDONLY);
    XENO_CHECK(fd >= 0, "open {}", p);
    void* m = mmap(nullptr, sz, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    XENO_CHECK(m != MAP_FAILED, "mmap {}", p);
    maps_.push_back({m, sz});
    return (uint8_t*)m;
  };
  ddr_base_.assign(nnodes_, nullptr);
  for (int n = 0; n < nnodes_; ++n) {
    seg_base_[n] = map_file(fmt::format("{}/node{}.bin", dir_, n), seg_size_[n]);
    ddr_base_[n] = map_file(fmt::format("{}/ddr{}.bin", dir_, n), ddr_size_[n]);
  }
  uint8_t* c = map_file(dir_ + "/common.bin", common_size_);
  for (int n = 0; n < nnodes_; ++n) common_base_[n] = c;
  // a dry-run manifest (xeno-gguf --dry-run) is for accounting: its tensors stay zeros
  if (from_gguf() && !config_.get_bool("dry_run", false)) fill_from_source();
}

bool Pack::has(const std::string& name, int node) const {
  if (by_key_.count(pack_key(name, node))) return true;
  return by_key_.count(pack_key(name, kSegCommon)) > 0;
}

const PackTensorInfo& Pack::info(const std::string& name, int node) const {
  auto it = by_key_.find(pack_key(name, node));
  if (it == by_key_.end()) it = by_key_.find(pack_key(name, kSegCommon));
  XENO_CHECK(it != by_key_.end(), "tensor {} (node {}) not in the pack", name, node);
  return it->second;
}

const void* Pack::raw(const std::string& name, int node) const {
  const PackTensorInfo& t = info(name, node);
  if (t.dropped) return nullptr;
  if (t.seg == kSegGpu) {
    const_cast<Pack*>(this)->map_gpu();
    return gpu_base_ + t.offset;
  }
  if (t.seg == kSegCommon) return common_base_[std::max(0, node)] + t.offset;
  return (t.ddr ? ddr_base_[t.seg] : seg_base_[t.seg]) + t.offset;
}

PackedMat Pack::mat(const std::string& name, int node) const {
  const PackTensorInfo& t = info(name, node);
  XENO_CHECK(t.packed, "{} is not a packed matrix", name);
  PackedMat m;
  m.fmt = t.fmt;
  m.N = t.N;
  m.K = t.K;
  m.Np = round_up<int64_t>(t.N, kPanel);
  m.Kp = round_up<int64_t>(t.K, kChunk);
  m.data = (const uint8_t*)raw(name, node);
  m.bytes = t.bytes;
  if (m.fmt == WFmt::F4I && m.data) m.aux = m.data + m.panel_bytes() * (size_t)m.npanels();
  return m;
}

}  // namespace xeno
