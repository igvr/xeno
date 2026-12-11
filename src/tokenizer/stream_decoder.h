// Token ids to text for a stream: only valid UTF-8 leaves it (byte-level BPE has a token per byte, so the sampler can
// emit byte runs that are not text).
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

namespace xeno {

class BpeTokenizer;

// Valid UTF-8 of `in` appended to `out` (ill-formed subparts -> U+FFFD); stops before a trailing incomplete sequence.
// Returns the bytes consumed.
size_t utf8_sanitize(const std::string& in, std::string& out);

// Incremental UTF-8 safe detokenizer for streaming output.
class StreamDecoder {
 public:
  explicit StreamDecoder(const BpeTokenizer& t) : tok_(t) {}
  // returns newly completed text: valid UTF-8, incomplete sequences held back, ill-formed bytes -> U+FFFD
  std::string push(int32_t id);
  std::string flush();

 private:
  const BpeTokenizer& tok_;
  std::string pending_;
};

}  // namespace xeno
