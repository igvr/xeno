#include "io/safetensors.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cstring>

#include "core/check.h"
#include "core/json.h"

namespace xeno {

DType dtype_from_st(const std::string& s) {
  if (s == "F32") return DType::F32;
  if (s == "F16") return DType::F16;
  if (s == "BF16") return DType::BF16;
  if (s == "F8_E4M3") return DType::F8_E4M3;
  if (s == "F8_E8M0") return DType::F8_E8M0;
  if (s == "I8") return DType::I8;
  if (s == "U8") return DType::U8;
  if (s == "I16") return DType::I16;
  if (s == "I32") return DType::I32;
  if (s == "I64") return DType::I64;
  if (s == "BOOL") return DType::BOOL;
  return DType::UNKNOWN;
}
const char* dtype_name(DType d) {
  switch (d) {
    case DType::F32:
      return "f32";
    case DType::F16:
      return "f16";
    case DType::BF16:
      return "bf16";
    case DType::F8_E4M3:
      return "f8e4m3";
    case DType::F8_E8M0:
      return "f8e8m0";
    case DType::I8:
      return "i8";
    case DType::U8:
      return "u8";
    case DType::I16:
      return "i16";
    case DType::I32:
      return "i32";
    case DType::I64:
      return "i64";
    case DType::BOOL:
      return "bool";
    default:
      return "?";
  }
}
size_t dtype_size(DType d) {
  switch (d) {
    case DType::F32:
    case DType::I32:
      return 4;
    case DType::F16:
    case DType::BF16:
    case DType::I16:
      return 2;
    case DType::I64:
      return 8;
    default:
      return 1;
  }
}

std::vector<float> StTensor::to_f32() const {
  int64_t n = numel();
  std::vector<float> r(n);
  for (int64_t i = 0; i < n; ++i) {
    switch (dtype) {
      case DType::F32:
        r[i] = ((const float*)data)[i];
        break;
      case DType::F16:
        r[i] = fp16_to_f32(((const uint16_t*)data)[i]);
        break;
      case DType::BF16:
        r[i] = bf16_to_f32(((const uint16_t*)data)[i]);
        break;
      case DType::F8_E4M3:
        r[i] = fp8e4m3_to_f32(data[i]);
        break;
      case DType::F8_E8M0:
        r[i] = e8m0_to_f32(data[i]);
        break;
      case DType::I8:
        r[i] = (float)((const int8_t*)data)[i];
        break;
      case DType::U8:
        r[i] = (float)data[i];
        break;
      case DType::I16:
        r[i] = (float)((const int16_t*)data)[i];
        break;
      case DType::I32:
        r[i] = (float)((const int32_t*)data)[i];
        break;
      case DType::I64:
        r[i] = (float)((const int64_t*)data)[i];
        break;
      default:
        fatal("to_f32: unsupported dtype {} of {}", dtype_name(dtype), name);
    }
  }
  return r;
}

StFile::StFile(const std::string& path) : path_(path) {
  fd_ = open(path.c_str(), O_RDONLY);
  XENO_CHECK(fd_ >= 0, "open {}", path);
  size_ = file_size(path);
  map_ = (uint8_t*)mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd_, 0);
  XENO_CHECK(map_ != MAP_FAILED, "mmap {}", path);
  uint64_t hlen;
  memcpy(&hlen, map_, 8);
  XENO_CHECK(hlen + 8 <= size_, "bad safetensors header in {}", path);
  Json h = Json::parse(std::string((const char*)map_ + 8, hlen));
  const uint8_t* base = map_ + 8 + hlen;
  for (auto& [k, v] : h.obj()) {
    if (k == "__metadata__") continue;
    StTensor t;
    t.name = k;
    t.dtype = dtype_from_st(v["dtype"].str());
    for (auto& s : v["shape"].arr()) t.shape.push_back(s.i64());
    auto& off = v["data_offsets"].arr();
    t.data = base + off[0].i64();
    t.bytes = (size_t)(off[1].i64() - off[0].i64());
    tensors_[k] = t;
  }
}

StFile::~StFile() {
  if (map_) munmap(map_, size_);
  if (fd_ >= 0) close(fd_);
}

const StTensor* StFile::find(const std::string& name) const {
  auto it = tensors_.find(name);
  return it == tensors_.end() ? nullptr : &it->second;
}

void StFile::release(const StTensor& t) const {
  uintptr_t b = (uintptr_t)t.data & ~uintptr_t(4095);
  uintptr_t e = ((uintptr_t)t.data + t.bytes + 4095) & ~uintptr_t(4095);
  madvise((void*)b, e - b, MADV_DONTNEED);
  posix_fadvise(fd_, (off_t)(b - (uintptr_t)map_), (off_t)(e - b), POSIX_FADV_DONTNEED);
}

}  // namespace xeno
