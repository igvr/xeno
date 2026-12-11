#include "tokenizer/bpe.h"
#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>

#include <algorithm>
#include <climits>
#include <cstring>
#include <mutex>
#include <queue>

#include "core/check.h"
#include "core/common.h"
#ifdef XENO_HAVE_ICU
#include <unicode/unorm2.h>
#include <unicode/ustring.h>
#endif

namespace xeno {

struct BpeTokenizer::Split {
  pcre2_code* re = nullptr;
  bool jit = false;
  ~Split() {
    if (re) pcre2_code_free(re);
  }
};

namespace {
struct Range {  // bytes [b, e) of a text
  size_t b, e;
};
}  // namespace

// one encode call's working memory: a match block per split, the piece lists of two passes
struct BpeTokenizer::Scratch {
  std::vector<pcre2_match_data*> md;
  std::vector<Range> a, b;
  explicit Scratch(const std::vector<std::unique_ptr<Split>>& splits) {
    for (auto& sp : splits) md.push_back(pcre2_match_data_create_from_pattern(sp->re, nullptr));
  }
  ~Scratch() {
    for (pcre2_match_data* m : md) pcre2_match_data_free(m);
  }
};

static void append_utf8(std::string& s, uint32_t cp) {
  if (cp < 0x80)
    s += (char)cp;
  else if (cp < 0x800) {
    s += (char)(0xC0 | (cp >> 6));
    s += (char)(0x80 | (cp & 0x3F));
  } else if (cp < 0x10000) {
    s += (char)(0xE0 | (cp >> 12));
    s += (char)(0x80 | ((cp >> 6) & 0x3F));
    s += (char)(0x80 | (cp & 0x3F));
  } else {
    s += (char)(0xF0 | (cp >> 18));
    s += (char)(0x80 | ((cp >> 12) & 0x3F));
    s += (char)(0x80 | ((cp >> 6) & 0x3F));
    s += (char)(0x80 | (cp & 0x3F));
  }
}

static size_t utf8_len(unsigned char c) {
  if (c < 0x80) return 1;
  if ((c >> 5) == 6) return 2;
  if ((c >> 4) == 14) return 3;
  if ((c >> 3) == 30) return 4;
  return 1;
}

BpeTokenizer::BpeTokenizer(const std::string& path) { init(Json::parse(read_file(path))); }

std::unique_ptr<BpeTokenizer> BpeTokenizer::from_json_text(const std::string& text) {
  std::unique_ptr<BpeTokenizer> t(new BpeTokenizer());
  t->init(Json::parse(text));
  return t;
}

void BpeTokenizer::init(const Json& j) {
  const Json& model = j["model"];
  XENO_CHECK(model["type"].str() == "BPE", "only BPE tokenizers are supported");
  ignore_merges_ = model.get_bool("ignore_merges", false);
  int32_t max_id = -1;
  for (auto& [k, v] : model["vocab"].obj()) {
    vocab_[k] = (int32_t)v.i64();
    max_id = std::max(max_id, (int32_t)v.i64());
  }
  for (auto& a : j["added_tokens"].arr()) max_id = std::max(max_id, (int32_t)a["id"].i64());
  id_to_tok_.resize(max_id + 1);
  special_.assign(max_id + 1, false);
  for (auto& [k, v] : vocab_) id_to_tok_[v] = k;
  int rank = 0;
  for (auto& m : model["merges"].arr()) {
    std::string key;
    if (m.is_string())
      key = m.str();
    else
      key = m[0].str() + " " + m[1].str();
    merge_rank_.emplace(key, rank++);
  }
  for (auto& a : j["added_tokens"].arr()) {
    int32_t id = (int32_t)a["id"].i64();
    std::string c = a["content"].str();
    id_to_tok_[id] = c;
    vocab_[c] = id;
    special_[id] = a.get_bool("special", false);
    if (c.empty()) continue;
    if (anodes_.empty()) std::fill(aroot_, aroot_ + 256, -1);
    added_max_ = std::max(added_max_, c.size());
    int32_t* at = &aroot_[(unsigned char)c[0]];
    for (size_t i = 1;; ++i) {
      if (*at < 0) {
        const int32_t fresh = (int32_t)anodes_.size();
        *at = fresh;  // (before the push: `at` may point into anodes_)
        anodes_.emplace_back();
      }
      const int32_t node = *at;
      if (i == c.size()) {
        if (anodes_[node].id < 0) anodes_[node].id = id;
        break;
      }
      const unsigned char ch = (unsigned char)c[i];
      if (anodes_[node].kid(ch) < 0) anodes_[node].kids.push_back({ch, -1});
      for (auto& k : anodes_[node].kids)
        if (k.first == ch) at = &k.second;
    }
  }
  XENO_CHECK(!model.get_bool("byte_fallback", false),
             "byte-fallback (SentencePiece-style) tokenizers are not supported");
  // normalizer
  const Json& norm = j["normalizer"];
  if (norm.is_object()) {
    std::vector<const Json*> ns;
    if (norm.has("normalizers"))
      for (auto& n : norm["normalizers"].arr()) ns.push_back(&n);
    else
      ns.push_back(&norm);
    for (const Json* n : ns) {
      const std::string t = n->get_str("type", "");
      if (t == "NFC")
        nfc_ = true;
      else if (!t.empty())
        fatal("unsupported normalizer {}", t);
    }
  }
  // pre-tokenizer: Sequence of Split(Isolated) + ByteLevel(use_regex=false)
  const Json& pre = j["pre_tokenizer"];
  std::vector<const Json*> pts;
  if (pre.get_str("type", "") == "Sequence")
    for (auto& p : pre["pretokenizers"].arr()) pts.push_back(&p);
  else
    pts.push_back(&pre);
  for (const Json* p : pts) {
    std::string t = p->get_str("type", "");
    if (t == "Split") {
      std::string pat = (*p)["pattern"]["Regex"].str();
      XENO_CHECK(p->get_str("behavior", "") == "Isolated" && !p->get_bool("invert", false),
                 "unsupported Split behaviour");
      int err;
      PCRE2_SIZE off;
      auto sp = std::make_unique<Split>();
      sp->re = pcre2_compile((PCRE2_SPTR)pat.c_str(), pat.size(), PCRE2_UTF | PCRE2_UCP, &err, &off, nullptr);
      if (!sp->re) {
        PCRE2_UCHAR buf[256];
        pcre2_get_error_message(err, buf, sizeof buf);
        fatal("regex compile failed at {}: {}", (size_t)off, (const char*)buf);
      }
      sp->jit = pcre2_jit_compile(sp->re, PCRE2_JIT_COMPLETE) == 0;
      splits_.push_back(std::move(sp));
    } else if (t == "ByteLevel") {
      XENO_CHECK(!p->get_bool("use_regex", false), "ByteLevel use_regex=true not supported");
    } else if (!t.empty()) {
      fatal("unsupported pre_tokenizer {}", t);
    }
  }
  // GPT-2 byte ↔ unicode map
  std::vector<int> bs;
  for (int b = '!'; b <= '~'; ++b) bs.push_back(b);
  for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
  for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
  std::vector<int> cs = bs;
  int n = 0;
  for (int b = 0; b < 256; ++b)
    if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
      bs.push_back(b);
      cs.push_back(256 + n++);
    }
  std::unordered_map<std::string, uint8_t> uni_to_byte;
  for (size_t i = 0; i < bs.size(); ++i) {
    std::string u;
    append_utf8(u, (uint32_t)cs[i]);
    byte_to_uni_[bs[i]] = u;
    uni_to_byte[u] = (uint8_t)bs[i];
  }
  // every token's bytes: the reverse byte-level map (special tokens, and characters outside the map — added tokens
  // are literal text — as they are)
  tok_off_.assign(id_to_tok_.size() + 1, 0);
  for (size_t id = 0; id < id_to_tok_.size(); ++id) {
    const std::string& t = id_to_tok_[id];
    if (special_[id]) {
      tok_bytes_ += t;
    } else {
      for (size_t i = 0; i < t.size();) {
        const size_t l = utf8_len((unsigned char)t[i]);
        auto it = uni_to_byte.find(t.substr(i, l));
        if (it != uni_to_byte.end())
          tok_bytes_ += (char)it->second;
        else
          tok_bytes_ += t.substr(i, l);
        i += l;
      }
    }
    tok_off_[id + 1] = (uint32_t)tok_bytes_.size();
  }
  // The merges by id. A symbol is then its id, which is the same thing only while every symbol a merge can meet —
  // the bytes, both sides of every merge and its result — has an id whose token is that very string.
  auto id_of = [&](const std::string& t) {
    auto it = vocab_.find(t);
    return it != vocab_.end() && id_to_tok_[it->second] == t ? it->second : -1;
  };
  bool ok = true;
  for (int b = 0; b < 256; ++b) ok &= (byte_id_[b] = id_of(byte_to_uni_[b])) >= 0;
  pair_.reserve(merge_rank_.size());
  for (auto it = merge_rank_.begin(); ok && it != merge_rank_.end(); ++it) {
    const std::string& key = it->first;
    const size_t sp = key.find(' ');
    ok = sp != std::string::npos && key.find(' ', sp + 1) == std::string::npos;
    if (!ok) break;
    const int32_t l = id_of(key.substr(0, sp)), r = id_of(key.substr(sp + 1)),
                  m = id_of(key.substr(0, sp) + key.substr(sp + 1));
    ok = l >= 0 && r >= 0 && m >= 0 &&
         pair_.emplace((uint64_t)(uint32_t)l << 32 | (uint32_t)r, std::make_pair(it->second, m)).second;
  }
  if (!ok) pair_.clear();
}

BpeTokenizer::~BpeTokenizer() = default;

std::string BpeTokenizer::normalize(const std::string& s) const {
#ifdef XENO_HAVE_ICU
  if (nfc_) {
    UErrorCode st = U_ZERO_ERROR;
    const UNormalizer2* n = unorm2_getNFCInstance(&st);
    std::vector<UChar> src(s.size() * 2 + 4), dst(s.size() * 3 + 8);
    int32_t len = 0;
    u_strFromUTF8(src.data(), (int32_t)src.size(), &len, s.data(), (int32_t)s.size(), &st);
    int32_t dl = unorm2_normalize(n, src.data(), len, dst.data(), (int32_t)dst.size(), &st);
    std::string out(dl * 4 + 4, '\0');
    int32_t ol = 0;
    u_strToUTF8(out.data(), (int32_t)out.size(), &ol, dst.data(), dl, &st);
    if (U_SUCCESS(st)) {
      out.resize(ol);
      return out;
    }
  }
#endif
  return s;
}

static void split_isolated(pcre2_code* re, const std::string& s, std::vector<std::string>& out) {
  pcre2_match_data* md = pcre2_match_data_create_from_pattern(re, nullptr);
  size_t pos = 0, last = 0;
  while (pos <= s.size()) {
    int rc = pcre2_match(re, (PCRE2_SPTR)s.data(), s.size(), pos, 0, md, nullptr);
    if (rc < 0) break;
    PCRE2_SIZE* ov = pcre2_get_ovector_pointer(md);
    size_t b = ov[0], e = ov[1];
    if (e == b) {  // empty match: advance one code point
      pos = b + (b < s.size() ? utf8_len((unsigned char)s[b]) : 1);
      continue;
    }
    if (b > last) out.push_back(s.substr(last, b - last));
    out.push_back(s.substr(b, e - b));
    last = pos = e;
  }
  if (last < s.size()) out.push_back(s.substr(last));
  pcre2_match_data_free(md);
}

std::vector<int32_t> BpeTokenizer::bpe_ids(std::string_view piece) const {
  const int n = (int)piece.size();
  std::vector<int32_t> sym(n);
  for (int i = 0; i < n; ++i) sym[i] = byte_id_[(unsigned char)piece[i]];
  if (n < 2) return sym;
  // HF tokenizers' Word::merge_all, as bpe() below, on ids
  struct Node {
    int prev, next;
    bool alive;
  };
  std::vector<Node> nd(n);
  for (int i = 0; i < n; ++i) nd[i] = {i - 1, i + 1 < n ? i + 1 : -1, true};
  auto pair_of = [&](int i, int j) -> const std::pair<int32_t, int32_t>* {
    auto it = pair_.find((uint64_t)(uint32_t)sym[i] << 32 | (uint32_t)sym[j]);
    return it == pair_.end() ? nullptr : &it->second;
  };
  using E = std::pair<int, int>;  // (rank, position)
  std::priority_queue<E, std::vector<E>, std::greater<E>> q;
  for (int i = 0; i + 1 < n; ++i)
    if (auto* m = pair_of(i, i + 1)) q.push({m->first, i});
  while (!q.empty()) {
    const auto [r, p] = q.top();
    q.pop();
    if (!nd[p].alive || nd[p].next < 0) continue;
    const int nx = nd[p].next;
    const auto* m = pair_of(p, nx);
    if (!m || m->first != r) continue;  // expired entry
    sym[p] = m->second;
    nd[nx].alive = false;
    nd[p].next = nd[nx].next;
    if (nd[p].next >= 0) nd[nd[p].next].prev = p;
    if (nd[p].prev >= 0)
      if (auto* m2 = pair_of(nd[p].prev, p)) q.push({m2->first, nd[p].prev});
    if (nd[p].next >= 0)
      if (auto* m2 = pair_of(p, nd[p].next)) q.push({m2->first, p});
  }
  int k = 0;
  for (int i = 0; i < n; ++i)
    if (nd[i].alive) sym[k++] = sym[i];
  sym.resize(k);
  return sym;
}

std::vector<int32_t> BpeTokenizer::bpe(std::string_view piece) const {
  if (!pair_.empty() && !ignore_merges_) return bpe_ids(piece);
  // byte-level map
  std::string mapped;
  for (unsigned char c : piece) mapped += byte_to_uni_[c];
  if (ignore_merges_) {
    auto it = vocab_.find(mapped);
    if (it != vocab_.end()) return {it->second};
    if (!pair_.empty()) return bpe_ids(piece);
  }
  // symbols = code points of mapped
  std::vector<std::string> sym;
  for (size_t i = 0; i < mapped.size();) {
    size_t l = std::min(utf8_len((unsigned char)mapped[i]), mapped.size() - i);
    sym.push_back(mapped.substr(i, l));
    i += l;
  }
  // Merge exactly as HF tokenizers' Word::merge_all: a min-heap of (rank, position); newly formed pairs enter the heap,
  // stale entries are skipped. (Merging every occurrence of the best pair at once differs when a merge creates a
  // pair of lower rank.)
  {
    struct Node {
      int prev, next;
      bool alive;
    };
    const int n = (int)sym.size();
    std::vector<Node> nd(n);
    for (int i = 0; i < n; ++i) nd[i] = {i - 1, i + 1 < n ? i + 1 : -1, true};
    auto rank_of = [&](int i, int j) {
      auto it = merge_rank_.find(sym[i] + " " + sym[j]);
      return it == merge_rank_.end() ? -1 : it->second;
    };
    using E = std::pair<int, int>;  // (rank, position)
    std::priority_queue<E, std::vector<E>, std::greater<E>> q;
    for (int i = 0; i + 1 < n; ++i)
      if (int r = rank_of(i, i + 1); r >= 0) q.push({r, i});
    while (!q.empty()) {
      const auto [r, p] = q.top();
      q.pop();
      if (!nd[p].alive || nd[p].next < 0) continue;
      const int nx = nd[p].next;
      if (rank_of(p, nx) != r) continue;  // expired entry
      sym[p] += sym[nx];
      nd[nx].alive = false;
      nd[p].next = nd[nx].next;
      if (nd[p].next >= 0) nd[nd[p].next].prev = p;
      if (nd[p].prev >= 0)
        if (int rr = rank_of(nd[p].prev, p); rr >= 0) q.push({rr, nd[p].prev});
      if (nd[p].next >= 0)
        if (int rr = rank_of(p, nd[p].next); rr >= 0) q.push({rr, p});
    }
    std::vector<std::string> kept;
    for (int i = 0; i < n; ++i)
      if (nd[i].alive) kept.push_back(std::move(sym[i]));
    sym.swap(kept);
  }
  std::vector<int32_t> ids;
  for (auto& s : sym) {
    auto it = vocab_.find(s);
    if (it != vocab_.end())
      ids.push_back(it->second);
    else {
      // unknown symbol: fall back to per-byte tokens
      for (size_t i = 0; i < s.size();) {
        size_t l = utf8_len((unsigned char)s[i]);
        auto it2 = vocab_.find(s.substr(i, l));
        if (it2 != vocab_.end()) ids.push_back(it2->second);
        i += l;
      }
    }
  }
  return ids;
}

// The ranges of s[0, n) a Split(Isolated) makes (offsets from `base`): every match a piece, the text between two
// matches a piece. s is well-formed UTF-8 (the caller checked the whole text once: a match call then checks nothing).
static void split_views(pcre2_code* re, bool jit, pcre2_match_data* md, const char* s, size_t n, size_t base,
                        std::vector<Range>& out) {
  size_t pos = 0, last = 0;
  while (pos <= n) {
    const int rc = jit ? pcre2_jit_match(re, (PCRE2_SPTR)s, n, pos, 0, md, nullptr)
                       : pcre2_match(re, (PCRE2_SPTR)s, n, pos, PCRE2_NO_UTF_CHECK, md, nullptr);
    if (rc < 0) break;
    const PCRE2_SIZE* ov = pcre2_get_ovector_pointer(md);
    const size_t b = ov[0], e = ov[1];
    if (e == b) {  // empty match: advance one code point
      pos = b + (b < n ? utf8_len((unsigned char)s[b]) : 1);
      continue;
    }
    if (b > last) out.push_back({base + last, base + b});
    out.push_back({base + b, base + e});
    last = pos = e;
  }
  if (last < n) out.push_back({base + last, base + n});
}

// well-formed UTF-8 by the rule the regex library checks a subject with (no overlong forms, no surrogates, nothing
// above U+10FFFF)
static bool utf8_valid(const char* s, size_t n) {
  size_t i = 0;
  while (i < n) {
    while (i + 8 <= n) {  // ASCII, eight bytes at a time
      uint64_t w;
      memcpy(&w, s + i, 8);
      if (w & 0x8080808080808080ull) break;
      i += 8;
    }
    if (i >= n) break;
    const unsigned char c = (unsigned char)s[i];
    if (c < 0x80) {
      ++i;
      continue;
    }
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
    else
      return false;
    if (i + len > n) return false;
    for (size_t k = 1; k < len; ++k) {
      const unsigned char b = (unsigned char)s[i + k];
      if (b < (k == 1 ? lo : 0x80) || b > (k == 1 ? hi : 0xBF)) return false;
    }
    i += len;
  }
  return true;
}

void BpeTokenizer::encode_text(const char* s, size_t n, std::vector<int32_t>& out, Scratch& sc) const {
  std::string norm;
  if (nfc_) {
    norm = normalize(std::string(s, n));
    s = norm.data(), n = norm.size();
  }
  // pieces of the cache under one shared lock; a piece it does not hold is merged outside the lock and added
  std::shared_lock<SharedLockableBase(std::shared_mutex)> lk(cache_mu_);
  auto piece = [&](std::string_view p) {
    if (auto it = cache_.find(p); it != cache_.end()) {
      out.insert(out.end(), it->second.begin(), it->second.end());
      return;
    }
    lk.unlock();
    std::vector<int32_t> ids = bpe(p);
    out.insert(out.end(), ids.begin(), ids.end());
    if (p.size() <= kCachedPiece) {
      std::unique_lock<SharedLockableBase(std::shared_mutex)> wl(cache_mu_);
      if (cache_.size() > 200000) cache_.clear();
      cache_.emplace(std::string(p), std::move(ids));
    }
    lk.lock();
  };
  if (!utf8_valid(s, n)) {
    // text the regex library refuses: each split as a checked match on a copy of the piece (a split whose subject is
    // ill-formed leaves it whole)
    std::vector<std::string> pieces{std::string(s, n)};
    for (auto& sp : splits_) {
      std::vector<std::string> next;
      for (auto& p : pieces) split_isolated(sp->re, p, next);
      pieces.swap(next);
    }
    for (auto& p : pieces) piece(p);
    return;
  }
  sc.a.assign(1, {0, n});
  for (size_t k = 0; k < splits_.size(); ++k) {
    sc.b.clear();
    for (const Range& r : sc.a) split_views(splits_[k]->re, splits_[k]->jit, sc.md[k], s + r.b, r.e - r.b, r.b, sc.b);
    sc.a.swap(sc.b);
  }
  for (const Range& r : sc.a) piece(std::string_view(s + r.b, r.e - r.b));
}

std::vector<int32_t> BpeTokenizer::encode(const std::string& text, bool parse_special,
                                          std::vector<AddedMark>* marks) const {
  ZoneScopedN("tokenize");
  ZoneValue((uint64_t)text.size());
  std::vector<int32_t> out;
  out.reserve(text.size() / 3 + 8);
  if (marks) marks->clear();
  Scratch sc(splits_);
  const size_t n = text.size();
  size_t i = 0, start = 0;  // text[start, i): not encoded yet
  if (parse_special && !anodes_.empty()) {
    while (i < n) {
      int32_t node = aroot_[(unsigned char)text[i]];
      if (node < 0) {
        ++i;
        continue;
      }
      int32_t hit = -1;  // the longest added token that starts at i
      size_t hl = 0;
      for (size_t j = i + 1;; ++j) {
        const ANode& a = anodes_[node];
        if (a.id >= 0) hit = a.id, hl = j - i;
        if (j >= n || (node = a.kid((unsigned char)text[j])) < 0) break;
      }
      if (hit < 0) {
        ++i;
        continue;
      }
      if (i > start) encode_text(text.data() + start, i - start, out, sc);
      out.push_back(hit);
      if (marks) marks->push_back({i, i + hl, out.size()});
      i += hl;
      start = i;
    }
  }
  if (start < n) encode_text(text.data() + start, n - start, out, sc);
  return out;
}

std::vector<int32_t> BpeTokenizer::encode_after(const std::string& text, const std::string& base,
                                                const std::vector<int32_t>& base_ids,
                                                const std::vector<AddedMark>& base_marks,
                                                std::vector<AddedMark>* marks) const {
  const size_t n = std::min(text.size(), base.size());
  const size_t same =
      (size_t)(std::mismatch(text.begin(), text.begin() + (std::ptrdiff_t)n, base.begin()).first - text.begin());
  // the last added token the scan of text finds as the scan of base did: every position up to its first byte reads
  // at most added_max_ bytes, all of them inside the common start
  const auto end = std::partition_point(base_marks.begin(), base_marks.end(),
                                        [&](const AddedMark& m) { return m.begin + added_max_ <= same; });
  if (end == base_marks.begin()) return encode(text, true, marks);
  const AddedMark& m = *(end - 1);
  std::vector<int32_t> out(base_ids.begin(), base_ids.begin() + (std::ptrdiff_t)m.tokens);
  std::vector<AddedMark> rest_marks;
  const std::vector<int32_t> rest = encode(text.substr(m.end), true, marks ? &rest_marks : nullptr);
  out.insert(out.end(), rest.begin(), rest.end());
  if (marks) {
    marks->assign(base_marks.begin(), end);
    for (const AddedMark& r : rest_marks) marks->push_back({r.begin + m.end, r.end + m.end, r.tokens + m.tokens});
  }
  return out;
}

std::vector<int32_t> BpeTokenizer::encode_tail(const std::string& base, size_t cut, std::string_view tail,
                                               const std::vector<AddedMark>& base_marks, size_t* n) const {
  XENO_CHECK(cut <= base.size(), "encode_tail: cut {} of {} bytes", cut, base.size());
  // encode_after's common start and mark, for text = base[0, cut) + tail
  const size_t m2 = std::min(tail.size(), base.size() - cut);
  const size_t same =
      cut + (size_t)(std::mismatch(tail.begin(), tail.begin() + (std::ptrdiff_t)m2, base.begin() + (std::ptrdiff_t)cut)
                         .first -
                     tail.begin());
  const auto end = std::partition_point(base_marks.begin(), base_marks.end(),
                                        [&](const AddedMark& m) { return m.begin + added_max_ <= same; });
  std::string rest;
  if (end == base_marks.begin()) {
    *n = 0;
    rest.reserve(cut + tail.size());
    rest.append(base, 0, cut);
  } else {
    const AddedMark& m = *(end - 1);
    *n = m.tokens;
    if (m.end <= cut)
      rest.append(base, m.end, cut - m.end);
    else
      tail.remove_prefix(m.end - cut);
  }
  rest += tail;
  return encode(rest);
}

std::string BpeTokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
  ZoneScopedN("detokenize");
  std::string s;
  for (int32_t id : ids) {
    if (skip_special && is_special(id)) continue;
    s += token_view(id);
  }
  std::string out;
  if (utf8_sanitize(s, out) < s.size()) out += "\xEF\xBF\xBD";
  return out;
}

bool BpeTokenizer::is_special(int32_t id) const { return id >= 0 && id < (int32_t)special_.size() && special_[id]; }

}  // namespace xeno
