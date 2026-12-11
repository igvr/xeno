// Row-addressed table on fast storage (NVMe) behind a direct-mapped in-memory cache of raw rows: for tables read a
// few rows per token (token embeddings), so that their bytes stay out of node memory.
// Thread-safe: concurrent get() from all workers (slot-striped locks); misses are O_DIRECT preads.
#pragma once
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <mutex>
#include <string>
#include <vector>

#include "core/check.h"
#include "core/common.h"

namespace xeno {

class RowFile {
 public:
  RowFile(const std::string& path, int64_t rows, size_t row_bytes, size_t cache_rows)
      : rows_(rows), row_bytes_(row_bytes), cache_rows_(std::max<size_t>(cache_rows, 1)) {
    fd_ = open(path.c_str(), O_RDONLY | O_DIRECT);
    if (fd_ < 0) fd_ = open(path.c_str(), O_RDONLY);
    XENO_CHECK(fd_ >= 0, "open {}", path);
    XENO_CHECK(row_bytes_ <= 64 * 1024, "{}: rows of {} bytes (at most 64 KiB)", path, row_bytes_);
    tags_.assign(cache_rows_, -1);
    data_.resize(cache_rows_ * row_bytes_);
  }
  ~RowFile() {
    if (fd_ >= 0) close(fd_);
  }
  RowFile(const RowFile&) = delete;
  RowFile& operator=(const RowFile&) = delete;

  // Copies the raw bytes of row r into out[row_bytes].
  void get(int64_t r, uint8_t* out) {
    XENO_CHECK(r >= 0 && r < rows_, "row {} of {}", r, rows_);
    const size_t slot = (size_t)r % cache_rows_;
    {
      std::lock_guard<std::mutex> lk(mu_[slot % 64]);
      if (tags_[slot] == r) {
        memcpy(out, &data_[slot * row_bytes_], row_bytes_);
        hits_++;
        return;
      }
    }
    misses_++;
    const size_t off = (size_t)r * row_bytes_;
    const size_t a0 = off & ~size_t(4095), a1 = (off + row_bytes_ + 4095) & ~size_t(4095);
    alignas(4096) static thread_local uint8_t buf[64 * 1024 + 8192];
    ssize_t got = pread(fd_, buf, a1 - a0, (off_t)a0);
    XENO_CHECK(got >= (ssize_t)(off - a0 + row_bytes_), "pread of row {} failed", r);
    memcpy(out, buf + (off - a0), row_bytes_);
    std::lock_guard<std::mutex> lk(mu_[slot % 64]);
    tags_[slot] = r;
    memcpy(&data_[slot * row_bytes_], out, row_bytes_);
  }
  // bf16 row -> float[n]
  void get_bf16(int64_t r, float* out, int n) {
    alignas(64) uint16_t tmp[32768];
    get(r, (uint8_t*)tmp);
    for (int k = 0; k < n; ++k) out[k] = bf16_to_f32(tmp[k]);
  }
  uint64_t hits() const { return hits_; }
  uint64_t misses() const { return misses_; }

 private:
  int fd_ = -1;
  int64_t rows_;
  size_t row_bytes_, cache_rows_;
  std::vector<int64_t> tags_;
  std::vector<uint8_t> data_;
  std::mutex mu_[64];
  std::atomic<uint64_t> hits_{0}, misses_{0};
};

}  // namespace xeno
