// xeno-gguf's pack builder: the GGUF files' metadata -> the checkpoint's config, every tensor -> manifest records
// that name GGUF rows (PackSrc: the engine makes the tensors at load; nothing is requantised or written), the tiers
// (GPU segment, node memory, DDR tier) and the manifest.
#pragma once
#include <cstdint>
#include <set>
#include <string>
#include <vector>

#include "core/json.h"
#include "io/gguf.h"
#include "io/pack.h"
#include "model/dsv4_config.h"

namespace xeno {

struct GgufArgs {
  std::string strata, model, drafter, engram, out, profile, tokenizer, check_index, engram_pack;
  int nodes = 8;
  int layer_lo = 0, layer_hi = 1 << 30;
  bool no_drafter = false, no_top = false, dry_run = false, gpu_attn = false, o_split = true;
  int expand = 0;  // bit 0: the routed experts as F32, bit 1: every other matrix
  std::vector<double> node_gb;
  std::string ddr_experts;  // "", "none", "all"
  double gpu_experts_gb = 0;
};

// files and paths
std::vector<std::string> list_dir(const std::string& d);  // sorted, without dot files
bool ends_with(const std::string& s, const std::string& suf);
bool is_dir(const std::string& p);
// absolute, symlinks kept: a file linked in from elsewhere and later replaced by a local copy is read from the copy
std::string abs_path(const std::string& p);
// the first shard of the model in a directory (or the one .gguf file there)
std::string first_shard(const std::string& d);

// What the manifest holds per tensor
struct Rec {
  PackTensorInfo t;
  int layer = -1;   // main layer, n_layers + i for a drafter block, -1 top level
  int expert = -1;  // routed expert (its three matrices move between the tiers together)
};

struct Builder {
  const GgufArgs& a;
  Gguf g;
  std::vector<std::string> files;  // source file paths, by Gguf file index
  Dsv4Config c;
  Json hf;
  int nn;
  std::vector<Rec> recs;
  bool have_drafter = false, have_engram = false;
  int n_draft = 0;

  explicit Builder(const GgufArgs& args) : a(args), nn(args.nodes) {}

  // the config and every tensor's records (builder.cpp)
  void build();
  // the tiers and the pack's files (builder_place.cpp, builder_write.cpp)
  void write(const std::string& out);
  // every tensor of a Strata index (tensors.txt) against this tool's reading of the GGUF files; prints the differences
  // to stdout, returns the exit code
  int check_index(const std::string& path);

 private:
  const GgufTensor& need(const std::string& name);
  static Json slice_meta(int64_t r0, int64_t r1, int64_t N);
  PackSrc src_rows(const GgufTensor& t, int64_t mi, int64_t N, int64_t r0, int64_t r1, const char* op);
  static int64_t rows_of(const GgufTensor& t) { return t.elements() / t.dims[0]; }  // everything above dims[0]
  void small(const std::string& name, const GgufTensor& t);
  Rec panels(const std::string& name, int node, const GgufTensor& t, int64_t mi, int64_t N, int64_t r0, int64_t r1,
             bool routed = false, bool bf16 = false);
  void colpar(const std::string& name, const GgufTensor& t, int layer, bool gpu = false, bool bf16 = false);
  void expert(const std::string& name, const GgufTensor& t, int64_t mi, int64_t N, bool down, int layer, int phase_layer,
              int e, int rec_expert);
  void cols(const std::string& name, const GgufTensor& t, int layer);
  void raw_rows(const std::string& name, const GgufTensor& t, const std::string& dtype, bool ddr);
  void make_config();
  void make_engram_config();
  void make_drafter_config();
  void layer(const std::string& sp, const std::string& pp, int l);

  std::vector<uint32_t> profile() const;
  void to_gpu();
  void place(std::set<std::string>& ddr_list);

  bool has_engram_meta() const;
  void write_engram_meta(const std::string& path);
  void engram_config(const std::string& out, Json& cfg);
  std::string manifest(const std::string& out, const Json& cfg, size_t* total, size_t* ddr_total);
};

}  // namespace xeno
