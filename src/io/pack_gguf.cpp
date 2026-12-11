// GGUF-backed packs (pack.h): every tensor made in its allocated segment from the rows of its source file.
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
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
#include "io/pack.h"
#include "kernels/cpu/gguf_quants.h"

namespace xeno {

namespace {

// The source files, opened for direct reads (a model is larger than the page cache may hold) where the filesystem
// takes them.
struct SrcFiles {
  struct F {
    int fd = -1;
    bool direct = false;
    size_t size = 0;
  };
  std::vector<F> f;
  std::vector<std::string> path;
  explicit SrcFiles(const std::vector<std::string>& paths) : path(paths) {
    for (const std::string& p : paths) {
      F x;
      x.fd = open(p.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
      x.direct = x.fd >= 0;
      if (!x.direct) x.fd = open(p.c_str(), O_RDONLY | O_CLOEXEC);
      XENO_CHECK(x.fd >= 0, "open {}: {}", p, strerror(errno));
      struct stat st;
      XENO_CHECK(fstat(x.fd, &st) == 0, "stat {}", p);
      x.size = (size_t)st.st_size;
      f.push_back(x);
    }
  }
  ~SrcFiles() {
    for (F& x : f) {
      if (!x.direct) posix_fadvise(x.fd, 0, 0, POSIX_FADV_DONTNEED);
      close(x.fd);
    }
  }
};

// A thread's page-aligned scratch (mapped, so it goes back to the system when the load ends).
struct Scratch {
  uint8_t* p = nullptr;
  size_t cap = 0;
  ~Scratch() {
    if (p) munmap(p, cap);
  }
  uint8_t* get(size_t n) {
    if (n <= cap) return p;
    if (p) munmap(p, cap);
    cap = round_up<size_t>(n + (n >> 2), size_t(2) << 20);
    void* m = mmap(nullptr, cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    XENO_CHECK(m != MAP_FAILED, "pack load: {} bytes of scratch", cap);
    return p = (uint8_t*)m;
  }
};

// n bytes at off -> buf (page-aligned, at least n + 8192); returns where they start in it.
const uint8_t* read_src(const SrcFiles& sf, int file, uint64_t off, size_t n, uint8_t* buf) {
  const SrcFiles::F& f = sf.f[file];
  XENO_CHECK(off <= f.size && n <= f.size - off, "{}: {} bytes at {} past its {}", sf.path[file], n, off, f.size);
  const uint64_t a0 = f.direct ? off & ~uint64_t(4095) : off;
  const size_t want = (size_t)(off - a0) + n, len = f.direct ? round_up<size_t>(want, 4096) : want;
  size_t done = 0;
  while (done < want) {
    const ssize_t r = pread(f.fd, buf + done, len - done, (off_t)(a0 + done));
    if (r < 0 && errno == EINTR) continue;
    XENO_CHECK(r > 0, "{}: read at {}: {}", sf.path[file], a0 + done, r < 0 ? strerror(errno) : "end of file");
    done += (size_t)r;
  }
  return buf + (off - a0);
}

struct FillScratch {
  Scratch rd, tmp;
};

void fill_tensor(const PackTensorInfo& t, const SrcFiles& sf, uint8_t* dst, FillScratch& sc) {
  ZoneScopedN("pack: make tensor");
  ZoneValue(t.bytes);
  const PackSrc& s = t.src;
  const size_t stride = gg_bytes(s.type, s.K), nbytes = (size_t)s.rows * stride;
  const uint8_t* src = read_src(sf, s.file, s.off, nbytes, sc.rd.get(nbytes + 8192));
  auto bad = [&](const std::string& why) {
    fatal("pack tensor {} ({} {} x {} from {} rows): {}", t.name, t.packed ? wfmt_name(t.fmt) : t.dtype.c_str(),
          t.packed ? t.N : s.rows, t.packed ? t.K : s.K, gg_type_name(s.type), why);
  };
  auto rows_f32 = [&](int64_t r0, int64_t r1) {  // rows [r0, r1), dequantised
    float* f = (float*)sc.tmp.get(((size_t)(r1 - r0) * s.K + 16) * 4);
    for (int64_t r = r0; r < r1; ++r) gguf_dequant_row(s.type, src + (size_t)r * stride, s.K, f + (r - r0) * s.K);
    return f;
  };
  if (s.op == "panels") {
    if (!t.packed || wfmt_gguf_type(t.fmt) != s.type || t.N != s.rows || t.K != s.K ||
        t.bytes != packed_bytes(t.fmt, t.N, t.K))
      bad("not this type's panel format or shape");
    pack_gguf(t.fmt, dst, src, stride, s.rows, s.K);
  } else if (s.op == "f4") {
    if (!t.packed || t.fmt != WFmt::F4 || s.type != GG_MXFP4 || t.N != s.rows || t.K != s.K)
      bad("f4 needs MXFP4 rows of the tensor's shape");
    uint8_t* codes = sc.tmp.get((size_t)s.rows * s.K / 2 + (size_t)s.rows * s.K / 32);
    uint8_t* scales = codes + (size_t)s.rows * s.K / 2;
    gguf_mxfp4_to_codes(src, stride, s.rows, s.K, codes, scales);
    pack_f4(dst, codes, scales, s.rows, s.K);
  } else if (s.op == "bf16p") {
    if (!t.packed || t.fmt != WFmt::BF16 || (s.type != GG_BF16 && s.type != GG_F32) || t.N != s.rows || t.K != s.K)
      bad("bf16p needs BF16 or F32 rows of the tensor's shape");
    if (s.type == GG_F32) {  // fp32 rows of bf16 values (a checkpoint's bf16 tensor stored as F32): exact or refused
      const size_t n = (size_t)s.rows * s.K;
      uint16_t* h = (uint16_t*)sc.tmp.get(n * 2 + 64);
      const uint32_t* w = (const uint32_t*)src;
      for (size_t i = 0; i < n; ++i) {
        if (w[i] & 0xffffu) bad("an F32 value that bf16 does not hold exactly");
        h[i] = (uint16_t)(w[i] >> 16);
      }
      pack_bf16(dst, h, s.rows, s.K);
    } else {
      pack_bf16(dst, (const uint16_t*)src, s.rows, s.K);
    }
  } else if (s.op == "f32p") {
    if (!t.packed || t.fmt != WFmt::F32 || t.N != s.rows || t.K != s.K) bad("f32p makes F32 panels of the rows' shape");
    const size_t pb = packed_bytes(WFmt::F32, 16, s.K);
    for (int64_t r = 0; r < s.rows;
         r += 16)  // a panel at a time: the fp32 copy of a whole matrix is 4 to 16 times its rows
      pack_f32(dst + pb * (size_t)(r / 16), rows_f32(r, std::min(s.rows, r + 16)), std::min<int64_t>(16, s.rows - r),
               s.K);
  } else if (s.op == "cols") {
    const int64_t kc = s.c1 - s.c0;
    if (!t.packed || t.fmt != WFmt::F32 || t.N != s.rows || t.K != kc || s.c0 < 0 || s.c1 > s.K || kc <= 0)
      bad("cols: the column range");
    const float* f = rows_f32(0, s.rows);
    std::vector<float> cut((size_t)s.rows * kc);
    for (int64_t r = 0; r < s.rows; ++r) memcpy(cut.data() + r * kc, f + r * s.K + s.c0, (size_t)kc * 4);
    pack_f32(dst, cut.data(), s.rows, kc);
  } else if (s.op == "f32") {
    if (t.packed || t.dtype != "f32" || t.bytes != (size_t)s.rows * s.K * 4)
      bad("f32 makes an fp32 array of the rows' size");
    memcpy(dst, rows_f32(0, s.rows), t.bytes);
  } else if (s.op == "raw") {
    if (t.packed || t.bytes != nbytes) bad("raw copies the rows' bytes");
    memcpy(dst, src, nbytes);
  } else {
    bad("unknown source op '" + s.op + "'");
  }
}

// Every listed tensor made at base(t) + t.offset, by `nthreads` threads per group that run init(group, thread) first
// (pinning). groups[g] = that group's tensors.
void fill_groups(std::vector<std::vector<const PackTensorInfo*>>& groups, const SrcFiles& sf,
                 const std::function<uint8_t*(const PackTensorInfo&)>& base, int nthreads,
                 const std::function<void(int, int)>& init) {
  std::vector<std::thread> th;
  std::vector<std::atomic<size_t>> next(groups.size());
  for (auto& n : next) n.store(0);
  for (size_t g = 0; g < groups.size(); ++g) {
    // file order: a group's reads walk each file forward
    std::sort(groups[g].begin(), groups[g].end(), [](const PackTensorInfo* a, const PackTensorInfo* b) {
      return a->src.file != b->src.file ? a->src.file < b->src.file : a->src.off < b->src.off;
    });
    for (int t = 0; t < nthreads && !groups[g].empty(); ++t)
      th.emplace_back([&, g, t] {
        trace::name_thread("pack fill");
        if (init) init((int)g, t);
        ScopedDdrPolicy ddr;  // the scratch (the rows as read, dequantised copies) stays out of node memory
        FillScratch sc;
        for (size_t i; (i = next[g].fetch_add(1)) < groups[g].size();) {
          const PackTensorInfo& ti = *groups[g][i];
          fill_tensor(ti, sf, base(ti) + ti.offset, sc);
        }
      });
  }
  for (auto& t : th) t.join();
}

}  // namespace

void Pack::fill_from_source() {
  ZoneScopedN("pack: make tensors from gguf");
  const Topology& topo = topology();
  const int nthreads_io = kIoThreads;
  SrcFiles sf(src_files_);
  std::vector<std::vector<const PackTensorInfo*>> groups(nnodes_ +
                                                         1);  // per node (its node and DDR tensors), then common
  size_t src_bytes = 0;
  for (const auto& [k, t] : by_key_) {
    if (t.dropped || t.seg == kSegGpu) continue;
    groups[t.seg == kSegCommon ? nnodes_ : t.seg].push_back(&t);
    src_bytes += (size_t)t.src.rows * gg_bytes(t.src.type, t.src.K);
  }
  spdlog::info("pack: {} of GGUF rows to read from {} files ({})", human_bytes((double)src_bytes), src_files_.size(),
               sf.f[0].direct ? "direct" : "through the page cache");
  fill_groups(
      groups, sf,
      [&](const PackTensorInfo& t) {
        return t.seg == kSegCommon ? common_base_[0] : t.ddr ? ddr_base_[t.seg] : seg_base_[t.seg];
      },
      nthreads_io,
      [&](int g, int t) {
        const int node = g < nnodes_ && g < (int)topo.nodes.size() ? g : 0;
        if (node < (int)topo.nodes.size() && !topo.nodes[node].cpus.empty())
          pin_thread_to_cpu(topo.nodes[node].cpus[t % topo.nodes[node].cpus.size()]);
      });
  ZoneNamedN(replicate_zone, "pack: replicate common", true);
  for (int n = 1; n < nnodes_; ++n)
    if (common_base_[n] != common_base_[0] && common_size_) memcpy(common_base_[n], common_base_[0], common_size_);
}

void Pack::stage_gpu_from_source() {
  ZoneScopedN("pack: stage gpu segment");
  ZoneValue(gpu_size_);
  // A staging copy for the upload, in DDR: under the fill threads' DDR-preferred policy its pages would fall back to
  // node memory once the DDR nodes' 4 KiB memory is used up, and node memory has no room for it.
  gpu_base_ = (uint8_t*)ddr_staging_alloc(gpu_size_, &gpu_map_);
  spdlog::info("pack: GPU segment staged in DDR ({}, {})", human_bytes((double)gpu_size_),
               gpu_map_ % (size_t(1) << 30) == 0 && gpu_map_ != round_up(gpu_size_, (size_t)4096) ? "1 GiB pages"
                                                                                                  : "small pages");
  SrcFiles sf(src_files_);
  std::vector<std::vector<const PackTensorInfo*>> groups(1);
  for (const auto& [k, t] : by_key_)
    if (t.seg == kSegGpu) groups[0].push_back(&t);
  // the caller may be the thread pool's worker 0, pinned to its CPU: the threads pin themselves over the nodes
  const Topology& topo = topology();
  fill_groups(
      groups, sf, [&](const PackTensorInfo&) { return gpu_base_; }, 16,
      [&](int, int t) {
        const int nn = (int)topo.nodes.size();
        const std::vector<int>& cpus = topo.nodes[t % nn].cpus;
        if (!cpus.empty()) pin_thread_to_cpu(cpus[t / nn % cpus.size()]);
      });
}

}  // namespace xeno
