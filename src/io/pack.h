// xeno model pack (a directory):
//   manifest.json  config + tensor table
//   node<N>.bin    tensors resident on node N (loaded into node-local hugepages: HBM)
//   ddr<N>.bin     (optional) node N's tensors of the DDR tier (cold experts, embeddings): loaded into the DDR node of
//                  N's socket in flat mode, into N's node memory elsewhere. Same tensor keys as node<N> (manifest
//                  "tier": "ddr"), so models address them like the node's other tensors.
//   common.bin     small tensors replicated into every node
//   gpu.bin        (optional) tensors that live only in GPU memory (full, unsplit matrices); never loaded into node
//                  memory, mapped on demand for the upload
// Every tensor is kPackAlign aligned inside its segment, so segments can be read with O_DIRECT in one sweep.
//
// A pack over a GGUF model (xeno-gguf) has the manifest only: "source" lists the GGUF files and every tensor carries
// "src", the rows of a GGUF tensor it is made of and how (PackSrc). The load allocates the segments as for any pack
// and each node's threads read their tensors' rows from the files and lay them out (kernels/cpu/gguf_quants.h);
// gpu.bin's tensors are made when the segment is first mapped. What the models read is the same as from segment files.
#pragma once
#include <cstdio>
#include <functional>
#include <map>
#include <memory>

#include "core/common.h"
#include "core/json.h"
#include "kernels/cpu/formats.h"
#include "platform/numa.h"

namespace xeno {

constexpr int kSegCommon = -1;
constexpr int kSegGpu = -2;
constexpr size_t kPackAlign = 4096;  // alignment of every tensor and segment end

// How a tensor of a GGUF-backed pack is made from the file: `rows` rows of K weights of ggml type `type` starting at
// byte `off` of source file `file`. op:
//   panels  the type's panel format (IQ2XXS .. Q8B)            f4     MXFP4 -> F4 panels
//   bf16p   BF16 / F32 rows -> BF16 panels                     f32p   any type, dequantised -> F32 panels
//   cols    as f32p, of the columns [c0, c1) only              f32    any type, dequantised -> fp32 array
//   raw     the bytes as they are
struct PackSrc {
  int file = -1;  // -1: the tensor is in the pack's own segment files
  uint64_t off = 0;
  uint32_t type = 0;
  int64_t rows = 0, K = 0, c0 = 0, c1 = 0;
  std::string op;
};

struct PackTensorInfo {
  std::string name;
  int seg = kSegCommon;  // node index, kSegCommon or kSegGpu
  bool ddr = false;      // node tensor stored in the node's DDR segment (ddr<N>.bin)
  size_t offset = 0, bytes = 0;
  bool packed = false;  // packed weight (fmt/N/K) or raw array (dtype/shape)
  WFmt fmt = WFmt::F32;
  int64_t N = 0, K = 0;
  std::string dtype;  // raw: "f32", "bf16", "i32", "u8", ...
  std::vector<int64_t> shape;
  Json meta;             // free-form (e.g. row offset of a slice)
  bool dropped = false;  // node / DDR tensor the model replaces (Pack's skip predicate): not loaded, raw() = nullptr
  PackSrc src;           // GGUF-backed packs
};

class PackWriter {
 public:
  PackWriter(const std::string& dir, int nnodes);
  ~PackWriter();
  void set_config(const Json& cfg) { config_ = cfg; }
  Json& config() { return config_; }
  // seg = node index, kSegCommon or kSegGpu; ddr: a node tensor of the node's DDR segment
  void add_packed(const std::string& name, int seg, WFmt fmt, int64_t N, int64_t K, const void* data, size_t bytes,
                  Json meta = Json(), bool ddr = false);
  void add_raw(const std::string& name, int seg, const std::string& dtype, const std::vector<int64_t>& shape,
               const void* data, size_t bytes, Json meta = Json(), bool ddr = false);
  // Copy a tensor verbatim from an open file (info: name/format/shape/bytes/meta; src_off 4 KiB aligned): reflinked
  // (btrfs/xfs FICLONERANGE: no data written) when the filesystem allows, else copied.
  void add_from_file(PackTensorInfo info, int seg, bool ddr, int src_fd, size_t src_off);
  void finish();
  // Sparse (xeno-convert --dry-run): no tensor bytes are written; every segment becomes a file of its exact size that
  // is one hole (reads as zeros) and the manifest is exact. Such a pack serves the placement plan and a mmap-loaded
  // engine's accounting before the real conversion. add_packed / add_raw then take data = nullptr.
  void set_sparse(bool on) { sparse_ = on; }
  bool sparse() const { return sparse_; }
  int nnodes() const { return nnodes_; }
  size_t seg_bytes(int seg) const;
  size_t reflinked_bytes() const { return reflinked_; }

 private:
  struct Out {
    FILE* f = nullptr;
    size_t size = 0;
    std::string path;
  };
  Out& out_for(int seg, bool ddr);
  size_t begin_tensor(Out& o);  // pad to the alignment, returns the tensor's offset
  void record(int seg, bool ddr, PackTensorInfo info, size_t off);
  void write(int seg, bool ddr, PackTensorInfo info, const void* data);
  std::string dir_;
  int nnodes_;
  std::vector<Out> nodes_, ddr_;  // node<N>.bin, ddr<N>.bin (opened on first use)
  Out common_, gpu_;
  std::vector<PackTensorInfo> tensors_;
  std::map<std::string, size_t> index_;
  Json config_;
  size_t reflinked_ = 0;
  bool sparse_ = false;
};

enum class LoadMode { Direct, Mmap };

// Skip: node / DDR-segment tensors the model replaces with weights of its own (e.g. DeepSeek-V4's CEEPUQ routed
// experts) or never reads. They are marked dropped (raw() / mat().data = nullptr in both modes, so a stray use fails
// loudly instead of reading stale weights); the direct load reads the segments around them and compacts the node
// allocation, so they never occupy node memory. Called with the pack's config.
using PackSkip = std::function<bool(const PackTensorInfo&, const Json& config)>;

class Pack {
 public:
  Pack(const std::string& dir, LoadMode mode = LoadMode::Direct, PackSkip skip = {});
  ~Pack();
  const Json& config() const { return config_; }
  int nnodes() const { return nnodes_; }
  const std::string& dir() const { return dir_; }

  bool has(const std::string& name, int node = kSegCommon) const;
  const PackTensorInfo& info(const std::string& name, int node = kSegCommon) const;
  // packed weight resident on `node` (or common copy for that node)
  PackedMat mat(const std::string& name, int node) const;
  // Raw pointer: the node-local copy of a common tensor; for node tensors `node` must match; kSegGpu for gpu.bin.
  const void* raw(const std::string& name, int node = 0) const;
  // exact segment lookup (no fallback to common)
  bool has_in(const std::string& name, int seg) const;
  size_t gpu_segment_bytes() const { return gpu_size_; }
  size_t ddr_segment_bytes(int node) const { return node >= 0 && node < (int)ddr_size_.size() ? ddr_size_[node] : 0; }
  // Drops the gpu.bin mapping after the upload (frees its page cache).
  void release_gpu_segment();
  void release_gpu_segment_if_unused() const { const_cast<Pack*>(this)->release_gpu_segment(); }
  template <class T>
  const T* raw_as(const std::string& name, int node = 0) const {
    return (const T*)raw(name, node);
  }
  size_t dropped_bytes() const {
    return dropped_bytes_;
  }  // segment bytes of the dropped tensors (all nodes, both tiers)
  // Memory accounting: the node segment's resident bytes (compacted around dropped tensors under Direct), the common
  // segment (one copy per node), every tensor of the table (dropped ones flagged).
  size_t segment_bytes(int node) const { return node >= 0 && node < (int)seg_size_.size() ? seg_size_[node] : 0; }
  size_t common_bytes() const { return common_size_; }
  // Direct load: the node's allocation holding [segment | common copy] as mapped (page rounding included; 0 under
  // Mmap).
  size_t node_alloc_bytes(int node) const {
    return node >= 0 && node < (int)node_alloc_.size() ? node_alloc_[node] : 0;
  }
  LoadMode mode() const { return mode_; }
  void for_each(const std::function<void(const PackTensorInfo&)>& fn) const {
    for (const auto& [k, t] : by_key_) fn(t);
  }
  // Direct load: the node and DDR segments' allocations (e.g. to pin them for DMA).
  std::vector<std::pair<void*, size_t>> host_regions() const {
    std::vector<std::pair<void*, size_t>> v;
    for (const NodeAlloc& a : allocs_)
      if (a.ptr && a.size) v.push_back({a.ptr, a.size});
    return v;
  }
  // A GGUF-backed pack: its source files (absolute paths), in the order PackSrc::file indexes them.
  bool from_gguf() const { return !src_files_.empty(); }
  const std::vector<std::string>& source_files() const { return src_files_; }

 private:
  void parse_manifest();
  static constexpr int kIoThreads = 4;  // reader threads per node of the load

  void load_direct();
  void allocate_segments();  // direct load: node / DDR segment allocations
  void load_mmap();
  void fill_from_source();       // GGUF-backed: every node / DDR / common tensor made in its (allocated) segment
  void stage_gpu_from_source();  // GGUF-backed: gpu.bin's tensors made in a DDR staging copy
  void unmap_gpu();
  std::vector<std::string> src_files_;
  std::string dir_;
  LoadMode mode_;
  int nnodes_ = 0;
  Json config_;
  std::map<std::string, PackTensorInfo> by_key_;  // key = name + "@" + seg
  std::vector<uint8_t*> seg_base_;                // per node segment base
  std::vector<uint8_t*> ddr_base_;                // per node DDR segment base
  std::vector<uint8_t*> common_base_;             // per node copy of common segment
  std::vector<NodeAlloc> allocs_;
  std::vector<size_t> node_alloc_;
  std::vector<std::pair<void*, size_t>> maps_;
  std::vector<size_t> seg_size_, ddr_size_;
  size_t common_size_ = 0;
  size_t gpu_size_ = 0;
  size_t dropped_bytes_ = 0;
  uint8_t* gpu_base_ = nullptr;
  size_t gpu_map_ = 0;  // a GGUF pack's staging copy: its mapped bytes (ddr_staging_alloc); 0: gpu.bin mapped
  void map_gpu();
};

std::string pack_key(const std::string& name, int seg);

}  // namespace xeno
