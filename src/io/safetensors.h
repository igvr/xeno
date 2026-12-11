// Read-only access to Hugging Face safetensors shards (mmap).
#pragma once
#include <map>
#include <string>
#include <vector>

#include "core/common.h"

namespace xeno {

enum class DType { F32, F16, BF16, F8_E4M3, F8_E8M0, I8, U8, I16, I32, I64, BOOL, UNKNOWN };
DType dtype_from_st(const std::string& s);
const char* dtype_name(DType d);
size_t dtype_size(DType d);

struct StTensor {
  std::string name;
  DType dtype = DType::UNKNOWN;
  std::vector<int64_t> shape;
  const uint8_t* data = nullptr;
  size_t bytes = 0;
  int64_t numel() const {
    int64_t n = 1;
    for (auto s : shape) n *= s;
    return n;
  }
  // The values as fp32 (any numeric dtype).
  std::vector<float> to_f32() const;
};

class StFile {
 public:
  explicit StFile(const std::string& path);
  ~StFile();
  StFile(const StFile&) = delete;
  const std::map<std::string, StTensor>& tensors() const { return tensors_; }
  const StTensor* find(const std::string& name) const;
  const std::string& path() const { return path_; }
  // Byte offset of a tensor's data inside the file.
  size_t data_offset(const StTensor& t) const { return (size_t)(t.data - map_); }
  // Drops a tensor's pages from the mapping and the page cache (keeps the page cache small).
  void release(const StTensor& t) const;

 private:
  std::string path_;
  int fd_ = -1;
  uint8_t* map_ = nullptr;
  size_t size_ = 0;
  std::map<std::string, StTensor> tensors_;
};

}  // namespace xeno
