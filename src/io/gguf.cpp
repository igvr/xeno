// GGUF container reader (see gguf.h).
#include "io/gguf.h"

#include <fcntl.h>
#include <fmt/format.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstring>

#include "core/trace.h"

namespace xeno {

namespace {

struct TypeInfo {
  uint32_t type;
  const char* name;
  int weights;
  size_t bytes;
};
// block sizes: ggml.c type_traits
const TypeInfo kTypes[] = {
    {GG_F32, "F32", 1, 4},
    {GG_F16, "F16", 1, 2},
    {GG_Q4_0, "Q4_0", 32, 18},
    {GG_Q4_1, "Q4_1", 32, 20},
    {GG_Q5_0, "Q5_0", 32, 22},
    {GG_Q5_1, "Q5_1", 32, 24},
    {GG_Q8_0, "Q8_0", 32, 34},
    {GG_Q8_1, "Q8_1", 32, 36},
    {GG_Q2_K, "Q2_K", 256, 84},
    {GG_Q3_K, "Q3_K", 256, 110},
    {GG_Q4_K, "Q4_K", 256, 144},
    {GG_Q5_K, "Q5_K", 256, 176},
    {GG_Q6_K, "Q6_K", 256, 210},
    {GG_Q8_K, "Q8_K", 256, 292},
    {GG_IQ2_XXS, "IQ2_XXS", 256, 66},
    {GG_IQ2_XS, "IQ2_XS", 256, 74},
    {GG_IQ3_XXS, "IQ3_XXS", 256, 98},
    {GG_IQ1_S, "IQ1_S", 256, 50},
    {GG_IQ4_NL, "IQ4_NL", 32, 18},
    {GG_IQ3_S, "IQ3_S", 256, 110},
    {GG_IQ2_S, "IQ2_S", 256, 82},
    {GG_IQ4_XS, "IQ4_XS", 256, 136},
    {GG_I8, "I8", 1, 1},
    {GG_I16, "I16", 1, 2},
    {GG_I32, "I32", 1, 4},
    {GG_I64, "I64", 1, 8},
    {GG_F64, "F64", 1, 8},
    {GG_IQ1_M, "IQ1_M", 256, 56},
    {GG_BF16, "BF16", 1, 2},
    {GG_TQ1_0, "TQ1_0", 256, 54},
    {GG_TQ2_0, "TQ2_0", 256, 66},
    {GG_MXFP4, "MXFP4", 32, 17},
};
const TypeInfo* type_info(uint32_t t) {
  for (const TypeInfo& i : kTypes)
    if (i.type == t) return &i;
  return nullptr;
}

// The header of a file, read in pieces as the parse advances (the tokenizer arrays make it megabytes).
class Reader {
 public:
  Reader(int fd, size_t size, const std::string& path) : fd_(fd), size_(size), path_(path) {}
  size_t pos() const { return base_ + cur_; }
  template <class T>
  T get() {
    need(sizeof(T));
    T v;
    memcpy(&v, buf_.data() + cur_, sizeof(T));
    cur_ += sizeof(T);
    return v;
  }
  std::string str() {
    const uint64_t n = get<uint64_t>();
    XENO_CHECK(n <= size_ - pos(), "{}: a string of {} bytes at {} runs past the file", path_, n, pos());
    need(n);
    std::string s((const char*)buf_.data() + cur_, n);
    cur_ += n;
    return s;
  }
  // n elements of `width` bytes each are in the file from here
  void check_array(uint64_t n, size_t width) {
    XENO_CHECK(n <= (size_ - pos()) / width, "{}: an array of {} x {} bytes at {} runs past the file", path_, n, width,
               pos());
  }

 private:
  void need(size_t n) {
    if (cur_ + n <= buf_.size()) return;
    // drop what is consumed, then read on
    buf_.erase(buf_.begin(), buf_.begin() + cur_);
    base_ += cur_, cur_ = 0;
    const size_t want = std::max(n, size_t(1) << 20);
    while (buf_.size() < n) {
      const size_t at = base_ + buf_.size();
      XENO_CHECK(at < size_, "{}: truncated header ({} bytes needed at {})", path_, n, base_);
      const size_t take = std::min(want - buf_.size(), size_ - at);
      const size_t old = buf_.size();
      buf_.resize(old + take);
      const ssize_t r = pread(fd_, buf_.data() + old, take, (off_t)at);
      XENO_CHECK(r > 0, "{}: read at {}: {}", path_, at, r < 0 ? strerror(errno) : "end of file");
      buf_.resize(old + (size_t)r);
    }
  }
  int fd_;
  size_t size_;
  std::string path_;
  std::vector<uint8_t> buf_;
  size_t base_ = 0, cur_ = 0;
};

size_t scalar_width(uint32_t t) {
  switch (t) {
    case 0:
    case 1:
    case 7:
      return 1;
    case 2:
    case 3:
      return 2;
    case 4:
    case 5:
    case 6:
      return 4;
    case 10:
    case 11:
    case 12:
      return 8;
  }
  return 0;
}

void read_scalar(Reader& r, uint32_t t, int64_t& i, double& f, const std::string& path) {
  switch (t) {
    case 0:
      i = r.get<uint8_t>();
      break;
    case 1:
      i = r.get<int8_t>();
      break;
    case 2:
      i = r.get<uint16_t>();
      break;
    case 3:
      i = r.get<int16_t>();
      break;
    case 4:
      i = r.get<uint32_t>();
      break;
    case 5:
      i = r.get<int32_t>();
      break;
    case 6:
      f = r.get<float>();
      break;
    case 7:
      i = r.get<uint8_t>() != 0;
      break;
    case 10:
      i = (int64_t)r.get<uint64_t>();
      break;
    case 11:
      i = r.get<int64_t>();
      break;
    case 12:
      f = r.get<double>();
      break;
    default:
      fatal("{}: metadata value type {}", path, t);
  }
}

GgufValue read_value(Reader& r, const std::string& path) {
  GgufValue v;
  v.type = r.get<uint32_t>();
  if (v.type == 8) {
    v.s = r.str();
  } else if (v.type == 9) {
    v.elem = r.get<uint32_t>();
    const uint64_t n = r.get<uint64_t>();
    if (v.elem == 8) {
      r.check_array(n, 8);
      v.as.reserve(n);
      for (uint64_t k = 0; k < n; ++k) v.as.push_back(r.str());
    } else {
      const size_t w = scalar_width(v.elem);
      XENO_CHECK(w, "{}: metadata array of element type {}", path, v.elem);
      r.check_array(n, w);
      const bool fl = v.elem == 6 || v.elem == 12;
      if (fl)
        v.af.reserve(n);
      else
        v.ai.reserve(n);
      for (uint64_t k = 0; k < n; ++k) {
        int64_t i = 0;
        double f = 0;
        read_scalar(r, v.elem, i, f, path);
        if (fl)
          v.af.push_back(f);
        else
          v.ai.push_back(i);
      }
    }
  } else {
    read_scalar(r, v.type, v.i, v.f, path);
  }
  return v;
}

}  // namespace

std::string shard_path(const std::string& path, int no, int count) {
  const std::string suf = fmt::format("-{:05d}-of-{:05d}.gguf", 1, count);
  if (path.size() < suf.size() || path.compare(path.size() - suf.size(), suf.size(), suf)) return {};
  return path.substr(0, path.size() - suf.size()) + fmt::format("-{:05d}-of-{:05d}.gguf", no + 1, count);
}

const char* gg_type_name(uint32_t t) {
  const TypeInfo* i = type_info(t);
  return i ? i->name : "?";
}
uint32_t gg_type_from_name(const std::string& s) {
  for (const TypeInfo& i : kTypes)
    if (s == i.name) return i.type;
  return ~0u;
}
int gg_block_weights(uint32_t t) {
  const TypeInfo* i = type_info(t);
  return i ? i->weights : 0;
}
size_t gg_block_bytes(uint32_t t) {
  const TypeInfo* i = type_info(t);
  return i ? i->bytes : 0;
}

Gguf::~Gguf() {
  for (File& f : files_)
    if (f.fd >= 0) close(f.fd);
}

int Gguf::add(const std::string& path, const std::string& ns, bool with_shards) {
  const int first = add_one(path, ns);
  const std::string pre = ns.empty() ? std::string() : ns + ":";
  const int64_t count = get_int(pre + "split.count", 0), no = get_int(pre + "split.no", 0);
  if (with_shards && count > 1 && no == 0) {
    for (int s = 1; s < count; ++s) {
      const std::string sp = shard_path(path, s, (int)count);
      XENO_CHECK(!sp.empty(), "{}: a split of {} files, but its name does not end in -00001-of-{:05d}.gguf", path,
                 count, count);
      add_one(sp, ns);
    }
  }
  return first;
}

int Gguf::add_one(const std::string& path, const std::string& ns) {
  ZoneScopedN("gguf: read header");
  ZoneText(path.data(), path.size());
  File f;
  f.path = path;
  f.fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
  XENO_CHECK(f.fd >= 0, "open {}: {}", path, strerror(errno));
  struct stat st;
  XENO_CHECK(fstat(f.fd, &st) == 0, "stat {}: {}", path, strerror(errno));
  f.size = (size_t)st.st_size;
  const int fi = (int)files_.size();
  files_.push_back(f);

  Reader r(f.fd, f.size, path);
  const uint32_t magic = r.get<uint32_t>();
  XENO_CHECK(magic == 0x46554747u, "{}: not a GGUF file (magic {:08x})", path, magic);
  const uint32_t version = r.get<uint32_t>();
  XENO_CHECK(version == 2 || version == 3, "{}: GGUF version {} (2 and 3 are read)", path, version);
  const uint64_t nt = r.get<uint64_t>(), nkv = r.get<uint64_t>();
  r.check_array(nkv, 12);
  r.check_array(nt, 24);
  const std::string pre = ns.empty() ? std::string() : ns + ":";
  uint64_t align = 32;
  for (uint64_t k = 0; k < nkv; ++k) {
    const std::string key = r.str();
    GgufValue v = read_value(r, path);
    if (key == "general.alignment" && v.is_int()) align = (uint64_t)v.i;
    // a split's later shards repeat split.* (and nothing else): theirs are the file's own, not the model's
    if (key.rfind("split.", 0) == 0 && kv_.count(pre + key)) continue;
    XENO_CHECK(!kv_.count(pre + key), "{}: metadata key {} is already defined by another file (pass a namespace)", path,
               key);
    kv_[pre + key] = std::move(v);
  }
  XENO_CHECK(align > 0 && (align & (align - 1)) == 0, "{}: general.alignment {}", path, align);
  const size_t t0 = tensors_.size();
  for (uint64_t k = 0; k < nt; ++k) {
    GgufTensor t;
    t.name = pre + r.str();
    const uint32_t nd = r.get<uint32_t>();
    XENO_CHECK(nd >= 1 && nd <= 8, "{}: tensor {} has {} dimensions", path, t.name, nd);
    for (uint32_t d = 0; d < nd; ++d) t.dims.push_back((int64_t)r.get<uint64_t>());
    t.type = r.get<uint32_t>();
    t.offset = r.get<uint64_t>();  // relative to the data section until the header's end is known
    t.file = fi;
    const int bw = gg_block_weights(t.type);
    XENO_CHECK(bw > 0, "{}: tensor {} has ggml type {}, which this build does not know", path, t.name, t.type);
    int64_t n = 1;
    for (int64_t d : t.dims) {
      XENO_CHECK(d > 0 && n <= INT64_MAX / d, "{}: tensor {}: dimension {}", path, t.name, d);
      n *= d;
    }
    XENO_CHECK(t.dims[0] % bw == 0, "{}: tensor {}: rows of {} {} weights are not whole blocks of {}", path, t.name,
               t.dims[0], gg_type_name(t.type), bw);
    t.bytes = gg_bytes(t.type, n);
    XENO_CHECK(!index_.count(t.name), "{}: tensor {} is already defined by another file (pass a namespace)", path,
               t.name);
    index_[t.name] = tensors_.size();
    tensors_.push_back(std::move(t));
  }
  const uint64_t data0 = (r.pos() + align - 1) & ~(align - 1);
  for (size_t i = t0; i < tensors_.size(); ++i) {
    GgufTensor& t = tensors_[i];
    t.offset += data0;
    XENO_CHECK(t.offset <= f.size && t.bytes <= f.size - t.offset,
               "{}: tensor {} ({} bytes at {}) runs past the file's {} bytes", path, t.name, t.bytes, t.offset, f.size);
  }
  return fi;
}

const GgufValue* Gguf::kv(const std::string& key) const {
  auto it = kv_.find(key);
  return it == kv_.end() ? nullptr : &it->second;
}
int64_t Gguf::get_int(const std::string& key, int64_t def) const {
  const GgufValue* v = kv(key);
  if (!v || v->type == 8 || v->type == 9) return def;
  return v->is_float() ? (int64_t)v->f : v->i;
}
double Gguf::get_num(const std::string& key, double def) const {
  const GgufValue* v = kv(key);
  if (!v || v->type == 8 || v->type == 9) return def;
  return v->is_float() ? v->f : (double)v->i;
}
std::string Gguf::get_str(const std::string& key, const std::string& def) const {
  const GgufValue* v = kv(key);
  return v && v->type == 8 ? v->s : def;
}
std::vector<int64_t> Gguf::get_ints(const std::string& key) const {
  const GgufValue* v = kv(key);
  if (!v || v->type != 9) return {};
  if (v->elem == 6 || v->elem == 12) {
    std::vector<int64_t> o;
    for (double x : v->af) o.push_back((int64_t)x);
    return o;
  }
  return v->ai;
}
std::vector<double> Gguf::get_nums(const std::string& key) const {
  const GgufValue* v = kv(key);
  if (!v || v->type != 9) return {};
  if (v->elem == 6 || v->elem == 12) return v->af;
  std::vector<double> o;
  for (int64_t x : v->ai) o.push_back((double)x);
  return o;
}

const GgufTensor* Gguf::find(const std::string& name) const {
  auto it = index_.find(name);
  return it == index_.end() ? nullptr : &tensors_[it->second];
}

void Gguf::read(int file, uint64_t off, void* dst, size_t n) const {
  XENO_CHECK(file >= 0 && file < (int)files_.size(), "GGUF read: file {}", file);
  const File& f = files_[file];
  XENO_CHECK(off <= f.size && n <= f.size - off, "{}: read of {} at {} past its {} bytes", f.path, n, off, f.size);
  uint8_t* p = (uint8_t*)dst;
  while (n) {
    const ssize_t r = pread(f.fd, p, n, (off_t)off);
    if (r < 0 && errno == EINTR) continue;
    XENO_CHECK(r > 0, "{}: read at {}: {}", f.path, off, r < 0 ? strerror(errno) : "end of file");
    p += r, off += (uint64_t)r, n -= (size_t)r;
  }
}

}  // namespace xeno
