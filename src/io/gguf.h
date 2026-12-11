// GGUF container (v2 / v3, little-endian): metadata and the tensor directory of one model spread over any number of
// files (the shards of a split, and side files such as a drafter or an n-gram table). Tensor data stays in the files:
// read() fetches byte ranges (pread; the files are never mapped whole: a model is larger than the machine's DDR).
//
// Dimension order is GGUF's: dims[0] is the innermost (the columns of a matrix), the last the outermost. Quantised
// types are sequences of fixed-size blocks along dims[0] (gg_block_weights / gg_block_bytes).
#pragma once
#include <map>
#include <string>
#include <vector>

#include "core/check.h"
#include "core/common.h"

namespace xeno {

// ggml tensor types (ggml.h enum ggml_type)
enum GgType : uint32_t {
  GG_F32 = 0,
  GG_F16 = 1,
  GG_Q4_0 = 2,
  GG_Q4_1 = 3,
  GG_Q5_0 = 6,
  GG_Q5_1 = 7,
  GG_Q8_0 = 8,
  GG_Q8_1 = 9,
  GG_Q2_K = 10,
  GG_Q3_K = 11,
  GG_Q4_K = 12,
  GG_Q5_K = 13,
  GG_Q6_K = 14,
  GG_Q8_K = 15,
  GG_IQ2_XXS = 16,
  GG_IQ2_XS = 17,
  GG_IQ3_XXS = 18,
  GG_IQ1_S = 19,
  GG_IQ4_NL = 20,
  GG_IQ3_S = 21,
  GG_IQ2_S = 22,
  GG_IQ4_XS = 23,
  GG_I8 = 24,
  GG_I16 = 25,
  GG_I32 = 26,
  GG_I64 = 27,
  GG_F64 = 28,
  GG_IQ1_M = 29,
  GG_BF16 = 30,
  GG_TQ1_0 = 34,
  GG_TQ2_0 = 35,
  GG_MXFP4 = 39,
};
const char* gg_type_name(uint32_t t);              // "IQ2_XXS", ...; "?" for a type this build does not know
uint32_t gg_type_from_name(const std::string& s);  // ~0u: unknown
int gg_block_weights(uint32_t t);                  // weights per block (1 for plain arrays); 0: unknown type
size_t gg_block_bytes(uint32_t t);
// "<stem>-00001-of-00004.gguf" -> the name of shard `no` (0-based), or "" when the path is not of that form
std::string shard_path(const std::string& path, int no, int count);
// bytes of n weights (n a multiple of the block)
inline size_t gg_bytes(uint32_t t, int64_t n) { return (size_t)(n / gg_block_weights(t)) * gg_block_bytes(t); }

struct GgufValue {
  // 0 u8, 1 i8, 2 u16, 3 i16, 4 u32, 5 i32, 6 f32, 7 bool, 8 string, 9 array, 10 u64, 11 i64, 12 f64
  uint32_t type = 0, elem = 0;  // elem: an array's element type
  int64_t i = 0;                // integers and bool
  double f = 0;                 // floats
  std::string s;
  std::vector<int64_t> ai;      // arrays of integers / bools
  std::vector<double> af;       // arrays of floats
  std::vector<std::string> as;  // arrays of strings
  bool is_int() const { return type <= 5 || type == 7 || type == 10 || type == 11; }
  bool is_float() const { return type == 6 || type == 12; }
  size_t count() const {
    return type != 9 ? 1 : elem == 8 ? as.size() : (elem == 6 || elem == 12) ? af.size() : ai.size();
  }
};

struct GgufTensor {
  std::string name;
  std::vector<int64_t> dims;  // GGUF order
  uint32_t type = 0;
  int file = 0;
  uint64_t offset = 0;  // absolute, in its file
  uint64_t bytes = 0;
  int64_t elements() const {
    int64_t n = 1;
    for (int64_t d : dims) n *= d;
    return n;
  }
};

class Gguf {
 public:
  Gguf() = default;
  ~Gguf();
  Gguf(const Gguf&) = delete;
  Gguf& operator=(const Gguf&) = delete;

  // Adds a file's metadata and tensors (a later file's key or tensor of an existing name is fatal unless `ns` is given:
  // then its keys and tensors are stored as "<ns>:<name>"). Returns the file's index. A file that carries split.count
  // and split.no 0 brings its other shards (the "-00001-of-0000N" names beside it) unless with_shards is false.
  int add(const std::string& path, const std::string& ns = std::string(), bool with_shards = true);

  int nfiles() const { return (int)files_.size(); }
  const std::string& path(int file) const { return files_[file].path; }
  size_t size(int file) const { return files_[file].size; }
  int fd(int file) const { return files_[file].fd; }

  const GgufValue* kv(const std::string& key) const;
  bool has(const std::string& key) const { return kv(key) != nullptr; }
  int64_t get_int(const std::string& key, int64_t def) const;
  double get_num(const std::string& key, double def) const;
  std::string get_str(const std::string& key, const std::string& def) const;
  std::vector<int64_t> get_ints(const std::string& key) const;  // empty when absent
  std::vector<double> get_nums(const std::string& key) const;
  const std::map<std::string, GgufValue>& all_kv() const { return kv_; }

  const GgufTensor* find(const std::string& name) const;
  const std::vector<GgufTensor>& tensors() const { return tensors_; }

  // n bytes at `off` of file `file` (every byte or fatal)
  void read(int file, uint64_t off, void* dst, size_t n) const;
  void read(const GgufTensor& t, uint64_t off, void* dst, size_t n) const {
    XENO_CHECK(off + n <= t.bytes, "{}: read of {} at {} past its {} bytes", t.name, n, off, t.bytes);
    read(t.file, t.offset + off, dst, n);
  }

 private:
  struct File {
    std::string path;
    int fd = -1;
    size_t size = 0;
  };
  int add_one(const std::string& path, const std::string& ns);
  std::vector<File> files_;
  std::map<std::string, GgufValue> kv_;
  std::vector<GgufTensor> tensors_;
  std::map<std::string, size_t> index_;
};

}  // namespace xeno
