// PackWriter: writes the segment files and the manifest of a pack (pack.h).
#include <fcntl.h>
#include <fmt/format.h>
#include <linux/fs.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>

#include "core/check.h"
#include "core/log.h"
#include "io/pack.h"

namespace xeno {

PackWriter::PackWriter(const std::string& dir, int nnodes) : dir_(dir), nnodes_(nnodes) {
  mkdir(dir.c_str(), 0755);
  nodes_.resize(nnodes);
  ddr_.resize(nnodes);
  for (int i = 0; i < nnodes; ++i) {
    nodes_[i].path = fmt::format("{}/node{}.bin", dir, i);
    ddr_[i].path = fmt::format("{}/ddr{}.bin", dir, i);
  }
  common_.path = dir + "/common.bin";
  gpu_.path = dir + "/gpu.bin";
  // Node and common segments always exist (possibly empty); DDR / GPU segments only when used.
  for (auto& o : nodes_) out_for(&o - nodes_.data(), false);
  out_for(kSegCommon, false);
}

PackWriter::~PackWriter() {
  for (auto* v : {&nodes_, &ddr_})
    for (auto& o : *v)
      if (o.f) fclose(o.f);
  if (common_.f) fclose(common_.f);
  if (gpu_.f) fclose(gpu_.f);
}

PackWriter::Out& PackWriter::out_for(int seg, bool ddr) {
  XENO_CHECK(seg >= kSegGpu && seg < nnodes_, "bad segment {}", seg);
  XENO_CHECK(!ddr || seg >= 0, "DDR tensors must belong to a node (segment {})", seg);
  Out& o = seg == kSegGpu ? gpu_ : seg == kSegCommon ? common_ : ddr ? ddr_[seg] : nodes_[seg];
  if (!o.f) {
    o.f = fopen(o.path.c_str(), "wb");
    XENO_CHECK(o.f, "cannot create {}", o.path);
    setvbuf(o.f, nullptr, _IOFBF, 8 << 20);
  }
  return o;
}

size_t PackWriter::seg_bytes(int seg) const {
  if (seg == kSegGpu) return gpu_.size;
  if (seg == kSegCommon) return common_.size;
  return nodes_[seg].size;
}

size_t PackWriter::begin_tensor(Out& o) {
  size_t off = round_up(o.size, kPackAlign);
  if (off != o.size && !sparse_) {
    static const uint8_t zeros[kPackAlign] = {0};
    XENO_CHECK(fwrite(zeros, 1, off - o.size, o.f) == off - o.size, "write padding of {}", o.path);
    o.size = off;
  }
  return off;
}

void PackWriter::record(int seg, bool ddr, PackTensorInfo info, size_t off) {
  info.seg = seg;
  info.ddr = ddr;
  info.offset = off;
  std::string key = pack_key(info.name, seg);
  XENO_CHECK(!index_.count(key), "duplicate tensor {}", key);
  index_[key] = tensors_.size();
  tensors_.push_back(std::move(info));
}

void PackWriter::write(int seg, bool ddr, PackTensorInfo info, const void* data) {
  Out& o = out_for(seg, ddr);
  const size_t off = begin_tensor(o);
  if (info.bytes && !sparse_) XENO_CHECK(fwrite(data, 1, info.bytes, o.f) == info.bytes, "write tensor {}", info.name);
  o.size = off + info.bytes;
  record(seg, ddr, std::move(info), off);
}

void PackWriter::add_from_file(PackTensorInfo info, int seg, bool ddr, int src_fd, size_t src_off) {
  XENO_CHECK(!sparse_, "add_from_file into a sparse pack");
  Out& o = out_for(seg, ddr);
  const size_t off = begin_tensor(o);
  const size_t len = round_up(info.bytes, kPackAlign);  // segments are padded: the rounded range is inside the source
  bool cloned = false;
  if (info.bytes && src_off % kPackAlign == 0) {
    XENO_CHECK(fflush(o.f) == 0, "flush {}", o.path);
    file_clone_range ar{};
    ar.src_fd = src_fd;
    ar.src_offset = src_off;
    ar.src_length = len;
    ar.dest_offset = off;
    cloned = ioctl(fileno(o.f), FICLONERANGE, &ar) == 0;
    if (cloned) {
      XENO_CHECK(fseeko(o.f, (off_t)(off + len), SEEK_SET) == 0, "seek {}", o.path);
      o.size = off + len;  // the clone covers the tail padding too
      reflinked_ += len;
    }
  }
  if (!cloned && info.bytes) {
    std::vector<uint8_t> buf(std::min<size_t>(info.bytes, size_t(64) << 20));
    for (size_t done = 0; done < info.bytes;) {
      const size_t n = std::min(buf.size(), info.bytes - done);
      ssize_t r = pread(src_fd, buf.data(), n, (off_t)(src_off + done));
      XENO_CHECK(r == (ssize_t)n, "read {}: {}", info.name, strerror(errno));
      XENO_CHECK(fwrite(buf.data(), 1, n, o.f) == n, "write tensor {}", info.name);
      done += n;
    }
    o.size = off + info.bytes;
  }
  record(seg, ddr, std::move(info), off);
}

void PackWriter::add_packed(const std::string& name, int seg, WFmt fmt, int64_t N, int64_t K, const void* data,
                            size_t bytes, Json meta, bool ddr) {
  PackTensorInfo t;
  t.name = name;
  t.packed = true;
  t.fmt = fmt;
  t.N = N;
  t.K = K;
  t.bytes = bytes;
  t.meta = std::move(meta);
  XENO_CHECK(fmt == WFmt::F4I ? bytes >= packed_bytes(fmt, N, K) : bytes == packed_bytes(fmt, N, K),
             "packed size mismatch for {}", name);
  write(seg, ddr, std::move(t), data);
}

void PackWriter::add_raw(const std::string& name, int seg, const std::string& dtype, const std::vector<int64_t>& shape,
                         const void* data, size_t bytes, Json meta, bool ddr) {
  PackTensorInfo t;
  t.name = name;
  t.packed = false;
  t.dtype = dtype;
  t.shape = shape;
  t.bytes = bytes;
  t.meta = std::move(meta);
  write(seg, ddr, std::move(t), data);
}

void PackWriter::finish() {
  auto close = [&](Out& o) {
    if (!o.f) return;
    // pad the segment to the alignment so that O_DIRECT can read the tail
    size_t end = round_up(o.size, kPackAlign);
    static const uint8_t zeros[kPackAlign] = {0};
    if (sparse_)
      XENO_CHECK(fflush(o.f) == 0 && ftruncate(fileno(o.f), (off_t)end) == 0, "truncate {}", o.path);
    else if (end != o.size)
      fwrite(zeros, 1, end - o.size, o.f);
    o.size = end;
    fclose(o.f);
    o.f = nullptr;
  };
  for (auto& o : nodes_) close(o);
  for (auto& o : ddr_) close(o);
  close(common_);
  close(gpu_);
  Json m = Json::object();
  m["format"] = "xpk1";
  m["nnodes"] = (int64_t)nnodes_;
  m["config"] = config_;
  Json segs = Json::array();
  for (auto& o : nodes_) segs.push_back(Json((int64_t)o.size));
  segs.push_back(Json((int64_t)common_.size));
  m["segment_bytes"] = segs;
  if (gpu_.size) m["gpu_segment_bytes"] = (int64_t)gpu_.size;
  size_t ddr_total = 0;
  for (auto& o : ddr_) ddr_total += o.size;
  if (ddr_total) {
    Json d = Json::array();
    for (auto& o : ddr_) d.push_back(Json((int64_t)o.size));
    m["ddr_segment_bytes"] = d;
  }
  Json ts = Json::array();
  for (auto& t : tensors_) {
    Json j = Json::object();
    j["name"] = t.name;
    j["seg"] = (int64_t)t.seg;
    if (t.ddr) j["tier"] = "ddr";
    j["offset"] = (int64_t)t.offset;
    j["bytes"] = (int64_t)t.bytes;
    if (t.packed) {
      j["fmt"] = wfmt_name(t.fmt);
      j["N"] = t.N;
      j["K"] = t.K;
    } else {
      j["dtype"] = t.dtype;
      Json sh = Json::array();
      for (auto s : t.shape) sh.push_back(Json(s));
      j["shape"] = sh;
    }
    if (!t.meta.is_null()) j["meta"] = t.meta;
    ts.push_back(j);
  }
  m["tensors"] = ts;
  FILE* f = fopen((dir_ + "/manifest.json").c_str(), "wb");
  XENO_CHECK(f, "cannot create {}/manifest.json", dir_);
  std::string s = m.dump(1);
  fwrite(s.data(), 1, s.size(), f);
  fclose(f);
  size_t total = common_.size + gpu_.size + ddr_total;
  for (auto& o : nodes_) total += o.size;
  spdlog::info("pack written: {} ({} tensors, {}{}{})", dir_, tensors_.size(), human_bytes((double)total),
               ddr_total ? fmt::format(", of it {} DDR tier", human_bytes((double)ddr_total)) : "",
               reflinked_ ? fmt::format(", {} reflinked", human_bytes((double)reflinked_)) : "");
}

}  // namespace xeno
