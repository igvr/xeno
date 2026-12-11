// Byte-level BPE from a Hugging Face tokenizer.json (DeepSeek-V4.1-Flash's): encode with added tokens, NFC and
// Split(Isolated) pre-tokenizers, HF's merge order; decode to sanitised UTF-8. Thread-safe: encode is const, the
// piece cache behind it is shared by every thread under a reader-writer lock.
#pragma once
#include <memory>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "core/json.h"
#include "core/trace.h"
#include "tokenizer/stream_decoder.h"

namespace xeno {

class BpeTokenizer {
 public:
  explicit BpeTokenizer(const std::string& tokenizer_json_path);
  // from the tokenizer.json text itself
  static std::unique_ptr<BpeTokenizer> from_json_text(const std::string& json_text);
  ~BpeTokenizer();

  // An added token an encode met: bytes [begin, end) of the text; `tokens` ids up to and including it
  struct AddedMark {
    size_t begin, end, tokens;
  };
  // Encode text. Special/added tokens in the text are recognised when parse_special is true (marks: where).
  std::vector<int32_t> encode(const std::string& text, bool parse_special = true,
                              std::vector<AddedMark>* marks = nullptr) const;
  // encode(text), given an earlier encode of `base` (its ids and marks): base's ids up to the last added token inside
  // their common start, then text's own rest. The same ids: the text between added tokens is encoded piece by piece,
  // and an added token that far inside the common start (the longest added token's length before its end) is found
  // by both texts' scans alike.
  // marks: text's own (as encode gives them).
  std::vector<int32_t> encode_after(const std::string& text, const std::string& base,
                                    const std::vector<int32_t>& base_ids, const std::vector<AddedMark>& base_marks,
                                    std::vector<AddedMark>* marks = nullptr) const;
  // encode_after(base[0, cut) + tail, ...) without that text or base's ids: its ids are base_ids[0, *n) followed by
  // the ids returned
  std::vector<int32_t> encode_tail(const std::string& base, size_t cut, std::string_view tail,
                                   const std::vector<AddedMark>& base_marks, size_t* n) const;
  std::string decode(const std::vector<int32_t>& ids, bool skip_special = false) const;
  // A single token's raw bytes (may be a partial UTF-8 sequence; empty for an id outside the vocabulary).
  std::string_view token_view(int32_t id) const {
    return id < 0 || (size_t)id + 1 >= tok_off_.size()
               ? std::string_view()
               : std::string_view(tok_bytes_).substr(tok_off_[id], tok_off_[id + 1] - tok_off_[id]);
  }
  std::string token_bytes(int32_t id) const { return std::string(token_view(id)); }
  bool is_special(int32_t id) const;
  int vocab_size() const { return (int)id_to_tok_.size(); }

 private:
  BpeTokenizer() = default;
  void init(const Json& j);
  struct Split;
  struct Scratch;
  // the text between two added tokens: normalised, split by the pre-tokenizers, every piece through the piece cache
  void encode_text(const char* s, size_t n, std::vector<int32_t>& out, Scratch& sc) const;
  std::vector<int32_t> bpe(std::string_view piece) const;  // one pre-token's ids (byte-level map, merges)
  std::vector<int32_t> bpe_ids(std::string_view piece) const;
  std::string normalize(const std::string& s) const;

  std::unordered_map<std::string, int32_t> vocab_;
  std::vector<std::string> id_to_tok_;
  std::unordered_map<std::string, int32_t> merge_rank_;  // "a b" → rank
  // the added tokens as a byte trie: the longest one that starts at a position is the one a scan takes
  struct ANode {
    int32_t id = -1;  // the added token that ends here
    std::vector<std::pair<uint8_t, int32_t>> kids;
    int32_t kid(uint8_t c) const {
      for (const auto& k : kids)
        if (k.first == c) return k.second;
      return -1;
    }
  };
  std::vector<ANode> anodes_;
  int32_t aroot_[256];    // the node after a first byte, -1: no added token starts with it
  size_t added_max_ = 0;  // the longest one's bytes
  // merges by token id: (left << 32 | right) -> (rank, merged id). Empty when a merge or a byte has no id of its own
  // (bpe then merges by string)
  std::unordered_map<uint64_t, std::pair<int32_t, int32_t>> pair_;
  int32_t byte_id_[256];
  std::vector<bool> special_;
  std::vector<std::unique_ptr<Split>> splits_;
  bool nfc_ = false;
  bool ignore_merges_ = false;
  // byte-level map
  std::string byte_to_uni_[256];
  // token id -> its bytes: tok_bytes_[tok_off_[id], tok_off_[id + 1])
  std::string tok_bytes_;
  std::vector<uint32_t> tok_off_;
  // pre-token -> ids, shared by every thread that encodes
  struct SvHash {
    using is_transparent = void;
    size_t operator()(std::string_view v) const noexcept { return std::hash<std::string_view>{}(v); }
  };
  static constexpr size_t kCachedPiece = 256;  // longer pre-tokens (a blob without a break) are merged every time
  mutable TracySharedLockable(std::shared_mutex, cache_mu_);
  mutable std::unordered_map<std::string, std::vector<int32_t>, SvHash, std::equal_to<>> cache_;
};

}  // namespace xeno
