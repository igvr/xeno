// BpeTokenizer against token ids produced by HF `tokenizers` (tests/reference/tok_ref.py; tok_ref_long.py: prompts
// of hundreds of thousands of tokens), and its incremental paths against its own encode:
//   encode_after  a text encoded from an earlier encode of a text it starts like (ids and marks), bases cut anywhere
//   EncodeCache   a conversation's turns one after another, each a longer text, then a second conversation
//   threads       a tokenizer that has encoded nothing, eight threads on the long cases at once (the server's
//                 handler threads share one tokenizer and its piece cache)
// Prints the encode rate of every long case cold (the first encode of the process) and warm, and what a next turn
// costs through the cache.
//   python3 tests/reference/tok_ref.py tokenizer.json cases.json
//   build/tests/test_tokenizer tokenizer.json cases.json [more cases.json ...]      ends with "TOKENIZER OK"
#include <fmt/format.h>

#include <atomic>
#include <random>
#include <string_view>
#include <thread>

#include "core/check.h"
#include "core/common.h"
#include "tokenizer/bpe.h"
#include "tokenizer/encode_cache.h"

using namespace xeno;

static bool same_marks(const std::vector<BpeTokenizer::AddedMark>& a, const std::vector<BpeTokenizer::AddedMark>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i)
    if (a[i].begin != b[i].begin || a[i].end != b[i].end || a[i].tokens != b[i].tokens) return false;
  return true;
}

int main(int argc, char** argv) {
  XENO_CHECK(argc >= 3, "usage: test_tokenizer tokenizer.json cases.json [more cases.json ...]");
  BpeTokenizer tok(argv[1]);
  int bad = 0, n = 0, bad_after = 0, n_after = 0, bad_cache = 0;
  std::mt19937_64 rng(1);
  std::vector<std::pair<std::string, std::vector<int32_t>>> longs;
  for (int a = 2; a < argc; ++a) {
    Json cases = Json::parse(read_file(argv[a]));
    size_t total_tokens = 0;
    double enc_s = 0;
    for (auto& c : cases.arr()) {
      const std::string text = c["text"].str();
      std::vector<BpeTokenizer::AddedMark> marks;
      const double t0 = now_sec();
      const std::vector<int32_t> ids = tok.encode(text, true, &marks);
      const double cold = now_sec() - t0;
      enc_s += cold;
      total_tokens += ids.size();
      std::vector<int32_t> ref;
      for (auto& v : c["ids"].arr()) ref.push_back((int32_t)v.i64());
      ++n;
      const bool ok = ids == ref && tok.decode(ids) == c["decoded"].str();
      if (!ok) {
        ++bad;
        if (bad <= 5) {
          size_t d = 0;
          while (d < ids.size() && d < ref.size() && ids[d] == ref[d]) ++d;
          fmt::print("MISMATCH at token {} ({} / {} ids): {}\n  xeno:", d, ids.size(), ref.size(),
                     std::string_view(text).substr(0, 60));
          for (size_t i = d; i < std::min<size_t>(ids.size(), d + 12); ++i) fmt::print(" {}", ids[i]);
          fmt::print("\n  ref: ");
          for (size_t i = d; i < std::min<size_t>(ref.size(), d + 12); ++i) fmt::print(" {}", ref[i]);
          fmt::print("\n");
        }
      }
      // encode_after: the text from a base that shares a start with it — a prefix cut anywhere (also inside a
      // character or an added token), the same with other text after the cut
      const int rounds = text.size() > 100000 ? 6 : 3;
      for (int r = 0; r < rounds && !text.empty(); ++r) {
        const size_t cut = rng() % (text.size() + 1);
        std::string base = text.substr(0, cut);
        if (r % 3 == 1) base += "<｜User｜>something else entirely 123";
        if (r % 3 == 2) base += text.substr(rng() % text.size());
        std::vector<BpeTokenizer::AddedMark> bm, am;
        const std::vector<int32_t> bids = tok.encode(base, true, &bm);
        const std::vector<int32_t> got = tok.encode_after(text, base, bids, bm, &am);
        ++n_after;
        if (got != ids || !same_marks(am, marks)) {
          ++bad_after;
          if (bad_after <= 5)
            fmt::print("encode_after differs: base cut at {} of {} bytes (variant {})\n", cut, text.size(), r % 3);
        }
      }
      if (text.size() < 100000) continue;
      longs.push_back({text, ids});
      // the long cases: rates, and a chat that grows turn by turn through the cache
      const double t1 = now_sec();
      const std::vector<int32_t> again = tok.encode(text);
      const double warm = now_sec() - t1;
      if (again != ids) ++bad;
      EncodeCache cache(tok, size_t(64) << 20);
      std::vector<size_t> turns;  // the ends of the conversation's prompts: after an added token each
      for (size_t i = 0; i < marks.size(); ++i)
        if (marks[i].end > text.size() / 2 && (turns.empty() || marks[i].end > turns.back() + text.size() / 16))
          turns.push_back(marks[i].end);
      turns.push_back(text.size());
      double first = 0, next_max = 0;
      for (size_t i = 0; i < turns.size(); ++i) {
        const std::string prompt = text.substr(0, turns[i]) + (i + 1 < turns.size() ? "<｜Assistant｜><think>\n" : "");
        const double t2 = now_sec();
        const auto e = cache.encode(prompt);
        const double dt = now_sec() - t2;
        if (i == 0)
          first = dt;
        else
          next_max = std::max(next_max, dt);
        std::vector<BpeTokenizer::AddedMark> pm;
        if (e->ids != tok.encode(prompt, true, &pm) || !same_marks(e->marks, pm) || e->text != prompt) {
          ++bad_cache;
          fmt::print("EncodeCache differs at turn {} ({} bytes)\n", i, prompt.size());
        }
      }
      // one conversation: every turn replaced the entry of the turn before; a second one gets its own entry
      const bool one = cache.entries() == 1;
      cache.encode("<｜begin▁of▁sentence｜>another conversation<｜User｜>hi<｜Assistant｜>");
      if (!one || cache.entries() != 2) {
        ++bad_cache;
        fmt::print("EncodeCache: {} entries after one conversation's {} turns and a second conversation\n",
                   cache.entries(), turns.size());
      }
      fmt::print(
          "{} bytes, {} tokens: cold {:.1f} ms ({:.0f} ktok/s, {:.1f} MB/s), warm {:.1f} ms ({:.0f} ktok/s); through "
          "the cache: first "
          "turn {:.1f} ms, {} later turns at most {:.2f} ms\n",
          text.size(), ids.size(), cold * 1e3, ids.size() / cold / 1e3, text.size() / cold / 1e6, warm * 1e3,
          ids.size() / warm / 1e3, first * 1e3, turns.size() - 1, next_max * 1e3);
    }
    fmt::print("{}: {} tokens in {:.3f} s ({:.1f} ktok/s, first encode of each case)\n", argv[a], total_tokens, enc_s,
               total_tokens / enc_s / 1e3);
  }
  // text that is not UTF-8: encodes (no split inside the ill-formed piece), decodes to something printable, and is
  // the same from a base
  {
    const std::string texts[] = {std::string("abc \xff\xfe def 123 <｜User｜> caf\xc3 x"), std::string("\x80\x80\x80"),
                                 std::string("ok text<｜Assistant｜>\xf0\x9f\x98 tail 42\n\nmore")};
    for (const std::string& t : texts) {
      std::vector<BpeTokenizer::AddedMark> m, bm, am;
      const std::vector<int32_t> ids = tok.encode(t, true, &m);
      std::string bytes;
      for (int32_t id : ids) bytes += tok.token_bytes(id);
      const std::string base = t.substr(0, t.size() / 2);
      const std::vector<int32_t> bids = tok.encode(base, true, &bm);
      ++n_after;
      if (bytes != t || tok.encode_after(t, base, bids, bm, &am) != ids || !same_marks(am, m)) {
        ++bad_after;
        fmt::print("ill-formed text: {}\n", bytes != t ? "the tokens' bytes are not the text" : "encode_after differs");
      }
    }
  }
  std::atomic<int> bad_mt{0};
  if (!longs.empty()) {
    BpeTokenizer fresh(argv[1]);
    std::vector<std::thread> th;
    for (int t = 0; t < 8; ++t)
      th.emplace_back([&, t] {
        for (size_t i = 0; i < longs.size(); ++i) {
          const auto& c = longs[(i + t) % longs.size()];
          if (fresh.encode(c.first) != c.second) ++bad_mt;
        }
      });
    for (std::thread& x : th) x.join();
  }
  fmt::print("{}/{} cases match the reference, encode_after {}/{}, cache {}, 8 threads on one tokenizer {}\n", n - bad,
             n, n_after - bad_after, n_after, bad_cache ? "FAIL" : "ok",
             bad_mt          ? "FAIL"
             : longs.empty() ? "(no long case)"
                             : "ok");
  const bool fail = bad || bad_after || bad_cache || bad_mt;
  fmt::print("{}\n", fail ? "TOKENIZER FAIL" : "TOKENIZER OK");
  return fail;
}
