// DeepSeek-V4.1-Flash checkpoint -> pack: the shards in index order, each tensor by its rule (dsv4_tensors.h).
#pragma once
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "converter.h"
#include "io/safetensors.h"

namespace xeno {

// The checkpoint's shards (model.safetensors.index.json). --stream: a shard is opened once "<shard>.done" exists (a
// concurrent download); --delete-shards: done() removes it.
class ShardSource {
 public:
  explicit ShardSource(const ConvertArgs& a);
  const std::set<std::string>& shards() const { return shards_; }
  std::vector<std::string> names() const;
  std::vector<std::string> tensors_in(const std::string& shard) const;
  std::shared_ptr<StFile> open(const std::string& shard);
  void done(const std::string& shard);

 private:
  ConvertArgs args_;
  std::map<std::string, std::string> weight_map_;
  std::set<std::string> shards_;
};

// Every tensor the arguments select into cv's pack, and the pack's config. Returns whether the pack has Engram tables
// (it then needs engram_meta.bin, written by scripts/engram_meta.py).
bool convert_dsv4(Converter& cv, ShardSource& src);

// The tokenizer and config files beside the weights, copied into the pack.
void copy_aux(const ConvertArgs& a);

}  // namespace xeno
