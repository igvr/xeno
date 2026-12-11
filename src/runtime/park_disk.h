// Disk tier of the conversation store (ConvStore): parked conversation states as files in one directory, written
// through on every park and read back when a prompt extends one that is no longer in DDR (or when there is no DDR
// tier at all: the served DSV4.1 plans leave DDR almost no room for it). The files outlive the process, so a
// restarted server resumes the conversations of the last one instead of re-prefilling them.
//
// A DSV4 / DSV4.1 state is small (compressed KV: ~0.9 KiB per token), so a resume costs one sequential read at the
// device's rate against minutes of prefill.
//
// File (<dir>/<tokhash>-<ntok>.park): an 80-byte header, the token ids, zero padding to 4 KiB, the state blob padded to
// 4 KiB. The header carries a fingerprint of everything that decides the state's bits — the pack's files, the CEEPUQ
// directory / plan / tables, the binary (size + mtime), the machine shape and test hooks (Engine) — so a state is only
// ever imported into an engine that would have computed the same bits; files with another fingerprint are deleted at
// startup (cache, not archive). Blob integrity: one 64-bit hash per 4 MiB chunk (4 lanes of multiply-rotate), folded
// in chunk order; computed while the I/O of the other chunks is in flight. Written as .tmp-*, fdatasync, renamed.
// A file is a whole state or a delta on another file's (Entry::base, ConvStore): a delta whose base is not there at
// startup is deleted.
//
// I/O: io_uring, O_DIRECT (no page cache: on HBM boxes the page cache lands on whichever node the kernel picks),
// 4 MiB requests, queue depth 16; buffered I/O + POSIX_FADV_DONTNEED where O_DIRECT is refused (tmpfs). Buffers are
// page-aligned with their allocation rounded up to 4 KiB (ddr_interleaved_alloc).
// LRU within `cap` bytes; the order across restarts comes from the files' mtime (touched on every resume).
// Single-threaded: the engine's thread only.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace xeno {

class ParkDisk {
 public:
  static constexpr size_t kHeadBytes = 4096;
  struct Entry {
    std::vector<int32_t> tokens;
    std::string path;
    size_t bytes = 0;     // state blob
    size_t data_off = 0;  // blob offset in the file (4 KiB aligned)
    uint64_t hash = 0;    // blob hash
    uint64_t used = 0;    // LRU clock
    bool shared = false;  // a prefix several conversations start with: a longer state does not supersede it
    // the state's identity (ConvStore); base != 0: the blob is a delta on the whole entry of that id
    // (LanguageModel::state_export_delta), which stays while the delta does and takes it along when dropped
    uint64_t id = 0, base = 0;
    std::vector<uint8_t> head;  // a whole entry's first kHeadBytes, once this process wrote or read it (else empty)
    size_t file_bytes() const;
  };
  // cap_gb < 0: auto = half of (what the directory's files already hold + the file system's free space)
  ParkDisk(const std::string& dir, double cap_gb, uint64_t fingerprint);
  ~ParkDisk();
  ParkDisk(const ParkDisk&) = delete;
  ParkDisk& operator=(const ParkDisk&) = delete;

  // blob: page-aligned, readable up to round_up(bytes, 4096). Evicts LRU entries to fit (not a delta's base); false
  // when it does not fit at all, the base is not here, or the write failed (nothing left behind).
  bool put(const std::vector<int32_t>& tokens, const uint8_t* blob, size_t bytes, bool shared = false, uint64_t id = 0,
           uint64_t base = 0);
  // the longest common prefix of `prompt` with an entry that does not continue as the prompt does (the entry is
  // longer than the common part and so is the prompt): where the prompt forks off a stored conversation; 0 if none
  size_t fork_point(const std::vector<int32_t>& prompt) const;
  // the longest entry whose tokens are a proper prefix of `prompt` and longer than `min`; -1 if none
  int find(const std::vector<int32_t>& prompt, size_t min) const;
  bool contains(const std::vector<int32_t>& tokens) const;
  const Entry& entry(int i) const { return e_[(size_t)i]; }
  // read entry i into dst (page-aligned, writable up to round_up(bytes, 4096)); on an I/O error or a hash mismatch
  // the entry is deleted and false returned
  bool get(int i, uint8_t* dst);
  int find_id(uint64_t id) const;  // -1 if none
  void drop(int i);                // (a whole entry: and the deltas on it)
  // entries whose tokens are a prefix of `key` (superseded by it; not the shared ones, not a whole entry a delta is
  // on, not the entry `keep`); keep_equal: not the one equal to it
  void drop_prefixes(const std::vector<int32_t>& key, bool keep_equal, uint64_t keep = 0);

  size_t count() const { return e_.size(); }
  size_t used_bytes() const { return used_; }
  size_t cap_bytes() const { return cap_; }
  const std::string& dir() const { return dir_; }

  // the blob hash (exposed for tests)
  static uint64_t blob_hash(const uint8_t* p, size_t n);

 private:
  struct Ring;
  bool io(int fd, bool write, uint8_t* buf, size_t bytes, size_t file_off, uint64_t* hash);
  void scan();
  std::string dir_;
  uint64_t fp_;
  size_t cap_ = 0, used_ = 0;
  uint64_t clock_ = 0, seq_ = 0;
  std::vector<Entry> e_;
  std::unique_ptr<Ring> ring_;
};

// Fingerprint of the files under `path` (a file, or a directory's regular files, not recursive): names, sizes, mtimes.
uint64_t park_fingerprint_path(uint64_t h, const std::string& path);
// Fingerprint of the running binary (size + mtime) and of `settings`: the process's settings that change the state's
// bits (the caller's text of them).
uint64_t park_fingerprint_process(uint64_t h, const std::string& settings);
uint64_t park_mix(uint64_t h, const void* p, size_t n);

}  // namespace xeno
