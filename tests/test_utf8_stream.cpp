// StreamDecoder / decode emit valid UTF-8 only: ill-formed byte runs from byte tokens -> U+FFFD (one per maximal
// subpart, Python errors="replace" semantics), incomplete sequences held back, valid text byte-identical.
//   build/tests/test_utf8_stream      ends with "UTF8 OK"
#include <fmt/format.h>

#include <memory>

#include "core/common.h"
#include "tokenizer/bpe.h"
using namespace xeno;

static std::unique_ptr<BpeTokenizer> byte_tok() {  // token id b decodes to the single byte b
  // a byte-level vocabulary: byte b's token is its character of the GPT-2 byte map (the printable bytes themselves,
  // the others U+0100 onwards in byte order)
  std::string v;
  for (int b = 0, n = 0; b < 256; ++b) {
    const bool own = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || b >= 0xAE;
    v += fmt::format("{}\"\\u{:04X}\":{}", b ? "," : "", own ? b : 256 + n++, b);
  }
  return BpeTokenizer::from_json_text(
      "{\"model\":{\"type\":\"BPE\",\"vocab\":{" + v +
      "},\"merges\":[]},\"added_tokens\":[],"
      "\"pre_tokenizer\":{\"type\":\"Split\",\"pattern\":{\"Regex\":\" \"},\"behavior\":\"Isolated\"}}");
}

static std::string hex(const std::string& s) {
  std::string o;
  for (unsigned char c : s) o += fmt::format("{:02X} ", c);
  return o;
}

int main() {
  auto tok = byte_tok();
  const std::string R = "\xEF\xBF\xBD";
  struct Case {
    const char* name;
    std::string in, want;
  };
  const Case cases[] = {
      {"ascii", "hello", "hello"},
      {"cjk", "\xE4\xBD\xA0\xE5\xA5\xBD", "\xE4\xBD\xA0\xE5\xA5\xBD"},
      {"emoji",
       "a\xF0\x9F\x98\x80"
       "b",
       "a\xF0\x9F\x98\x80"
       "b"},
      {"lead then ascii",
       "\xE4"
       "AB",
       R + "AB"},
      {"truncated 3-byte then ascii",
       "\xE4\xBD"
       "A",
       R + "A"},
      {"lone continuation", "x\x80y", "x" + R + "y"},
      {"two continuations", "\x80\xBF", R + R},
      {"overlong C0", "\xC0\xAF", R + R},
      {"surrogate ED A0", "\xED\xA0\x80", R + R + R},
      {"above U+10FFFF", "\xF4\x90\x80\x80", R + R + R + R},
      {"F5..FF", "\xF5\xFF", R + R},
      {"truncated emoji at end", "ok\xF0\x9F\x98", "ok" + R},
      {"lead at end", "z\xC3", "z" + R},
  };
  int bad = 0;
  for (const Case& c : cases) {
    std::vector<int32_t> ids;
    for (unsigned char b : c.in) ids.push_back(b);
    // streaming, one byte token at a time; every piece must itself be valid UTF-8
    StreamDecoder sd(*tok);
    std::string got;
    bool pieces_ok = true;
    for (int32_t id : ids) {
      std::string p = sd.push(id), chk;
      if (utf8_sanitize(p, chk) != p.size() || chk != p) pieces_ok = false;
      got += p;
    }
    got += sd.flush();
    const std::string whole = tok->decode(ids);
    if (got != c.want || whole != c.want || !pieces_ok) {
      ++bad;
      fmt::print("FAIL {}\n  in   {}\n  want {}\n  got  {}\n  dec  {}\n", c.name, hex(c.in), hex(c.want), hex(got),
                 hex(whole));
    }
  }
  const int n = (int)std::size(cases);
  fmt::print("{}/{} utf8 cases ok\n{}\n", n - bad, n, bad ? "UTF8 FAIL" : "UTF8 OK");
  return bad ? 1 : 0;
}
