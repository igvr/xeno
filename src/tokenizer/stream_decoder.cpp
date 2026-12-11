#include "tokenizer/stream_decoder.h"

#include "tokenizer/bpe.h"

namespace xeno {

// Appends the valid UTF-8 of `in` to `out`, each ill-formed maximal subpart replaced by one U+FFFD (the Unicode /
// WHATWG rule, = Python's errors="replace" and HF tokenizers' lossy decode). Stops before a trailing incomplete but so
// far valid sequence and returns the bytes consumed. Byte-level BPE has a token per byte, so the sampler can emit
// byte runs that are not text (a lead byte then ASCII, a lone continuation byte): they must not reach a client.
size_t utf8_sanitize(const std::string& in, std::string& out) {
  static const char kRepl[] = "\xEF\xBF\xBD";
  const size_t n = in.size();
  size_t i = 0;
  out.reserve(out.size() + n);
  while (i < n) {
    const unsigned char c = (unsigned char)in[i];
    if (c < 0x80) {
      out += (char)c;
      ++i;
      continue;
    }
    // sequence length and the allowed range of the second byte (excludes overlongs, surrogates, > U+10FFFF)
    size_t len;
    unsigned char lo = 0x80, hi = 0xBF;
    if (c >= 0xC2 && c <= 0xDF)
      len = 2;
    else if (c == 0xE0)
      len = 3, lo = 0xA0;
    else if (c == 0xED)
      len = 3, hi = 0x9F;
    else if (c >= 0xE1 && c <= 0xEF)
      len = 3;
    else if (c == 0xF0)
      len = 4, lo = 0x90;
    else if (c == 0xF4)
      len = 4, hi = 0x8F;
    else if (c >= 0xF1 && c <= 0xF3)
      len = 4;
    else {  // 0x80-0xC1, 0xF5-0xFF: never valid as a first byte
      out += kRepl;
      ++i;
      continue;
    }
    size_t k = 1;
    for (; k < len; ++k) {
      if (i + k >= n) return i;  // incomplete so far: hold back
      const unsigned char b = (unsigned char)in[i + k];
      if (b < (k == 1 ? lo : 0x80) || b > (k == 1 ? hi : 0xBF)) break;
    }
    if (k == len)
      out.append(in, i, len);
    else
      out += kRepl;  // bytes i .. i+k-1 are the maximal subpart; resync on byte i+k
    i += k;
  }
  return n;
}

std::string StreamDecoder::push(int32_t id) {
  pending_ += tok_.token_view(id);
  std::string out;
  pending_.erase(0, utf8_sanitize(pending_, out));
  return out;
}

std::string StreamDecoder::flush() {
  std::string out;
  size_t used = utf8_sanitize(pending_, out);
  if (used < pending_.size()) out += "\xEF\xBF\xBD";  // the stream ended inside a character
  pending_.clear();
  return out;
}

}  // namespace xeno
