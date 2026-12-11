// Engram metadata (EngramMeta: the sidecar engram_meta.bin, validated against the invariants of the checkpoint's
// engram.py) and the n-gram hasher (EngramHasher, bit-exact to NgramHashState.forward).
#include "model/engram.h"
#include "core/check.h"
#include "core/trace.h"
#include "core/json.h"
#include "model/dsv4_config.h"
#include <algorithm>

namespace xeno {

namespace {

uint64_t fnv1a64(const uint8_t* p, size_t n) {
  uint64_t h = 0xCBF29CE484222325ull;
  for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 0x100000001B3ull;
  return h;
}

uint64_t mulmod(uint64_t a, uint64_t b, uint64_t m) { return (uint64_t)((unsigned __int128)a * b % m); }
uint64_t powmod(uint64_t a, uint64_t e, uint64_t m) {
  uint64_t r = 1;
  for (a %= m; e; e >>= 1, a = mulmod(a, a, m))
    if (e & 1) r = mulmod(r, a, m);
  return r;
}
// deterministic Miller-Rabin for all n < 2^64 (these 12 bases suffice)
bool is_prime(uint64_t n) {
  if (n < 2) return false;
  for (uint64_t p : {2ull, 3ull, 5ull, 7ull, 11ull, 13ull, 17ull, 19ull, 23ull, 29ull, 31ull, 37ull})
    if (n % p == 0) return n == p;
  uint64_t d = n - 1;
  int s = 0;
  while (!(d & 1)) d >>= 1, ++s;
  for (uint64_t a : {2ull, 3ull, 5ull, 7ull, 11ull, 13ull, 17ull, 19ull, 23ull, 29ull, 31ull, 37ull}) {
    uint64_t x = powmod(a, d, n);
    if (x == 1 || x == n - 1) continue;
    bool comp = true;
    for (int r = 1; r < s && comp; ++r) {
      x = mulmod(x, x, n);
      if (x == n - 1) comp = false;
    }
    if (comp) return false;
  }
  return true;
}

struct Cursor {  // bounds-checked little-endian reader of the sidecar
  const uint8_t* p;
  size_t n, at = 0;
  const char* path;
  void take(void* dst, size_t bytes) {
    XENO_CHECK(at + bytes <= n, "{}: truncated (need {} bytes at offset {} of {})", path, bytes, at, n);
    memcpy(dst, p + at, bytes);
    at += bytes;
  }
  uint32_t u32() { uint32_t v; take(&v, 4); return v; }
  int64_t i64() { int64_t v; take(&v, 8); return v; }
};

}  // namespace

int EngramMeta::layer_index(int model_layer) const {
  for (int i = 0; i < n_layers; ++i)
    if (layer_ids[i] == model_layer) return i;
  return -1;
}

EngramMeta EngramMeta::load(const std::string& path) {
  ZoneScopedN("engram meta load");
  FILE* f = fopen(path.c_str(), "rb");
  XENO_CHECK(f, "cannot open Engram metadata {} (the token map and hash multipliers exported from the checkpoint's "
             "engram.py)", path);
  std::vector<uint8_t> b;
  uint8_t buf[1 << 16];
  for (size_t got; (got = fread(buf, 1, sizeof(buf), f)) > 0;) b.insert(b.end(), buf, buf + got);
  fclose(f);
  XENO_CHECK(b.size() >= 16 && memcmp(b.data(), "XENGMETA", 8) == 0, "{}: not an Engram metadata file", path);
  uint64_t sum;
  memcpy(&sum, b.data() + b.size() - 8, 8);
  XENO_CHECK(sum == fnv1a64(b.data(), b.size() - 8), "{}: checksum mismatch (corrupt or truncated)", path);
  Cursor c{b.data(), b.size() - 8, 8, path.c_str()};
  const uint32_t ver = c.u32();
  XENO_CHECK(ver == 1, "{}: version {}, this build reads 1", path, ver);
  EngramMeta m;
  m.n_layers = (int)c.u32();
  m.max_ngram = (int)c.u32();
  m.n_heads = (int)c.u32();
  m.head_dim = (int)c.u32();
  m.vocab = (int)c.u32();
  m.compressed_vocab = (int)c.u32();
  m.pad_raw = (int)c.u32();
  m.pad_mapped = (int)c.u32();
  m.engram_vocab = c.i64();
  XENO_CHECK(m.n_layers > 0 && m.n_layers <= 64 && m.max_ngram >= 2 && m.max_ngram <= kMaxNgram && m.n_heads > 0 &&
             m.n_heads <= 64 && m.head_dim > 0 && m.head_dim % 32 == 0 && m.vocab > 0 && m.compressed_vocab > 0 &&
             m.compressed_vocab <= m.vocab && m.engram_vocab > 1,
             "{}: bad header (layers {}, max_ngram {}, heads {}, head_dim {}, vocab {} → {}, engram_vocab {})", path,
             m.n_layers, m.max_ngram, m.n_heads, m.head_dim, m.vocab, m.compressed_vocab, m.engram_vocab);
  const int L = m.n_layers, N = m.max_ngram, C = m.n_cols();
  m.layer_ids.resize(L);
  for (int& l : m.layer_ids) l = (int)c.u32();
  m.num_embeddings.resize(L);
  for (int64_t& r : m.num_embeddings) r = c.i64();
  m.mult.resize((size_t)L * N);
  c.take(m.mult.data(), m.mult.size() * 8);
  m.primes.resize((size_t)L * C);
  c.take(m.primes.data(), m.primes.size() * 8);
  m.offsets.resize((size_t)L * C);
  c.take(m.offsets.data(), m.offsets.size() * 8);
  m.token_map.resize(m.vocab);
  c.take(m.token_map.data(), m.token_map.size() * 4);
  XENO_CHECK(c.at == c.n, "{}: {} trailing bytes", path, c.n - c.at);

  // ---- invariants of engram.py, re-derived ----
  for (int i = 0; i < L; ++i)
    XENO_CHECK(m.layer_ids[i] >= 0 && (i == 0 || m.layer_ids[i] > m.layer_ids[i - 1]), "{}: layer ids not ascending",
               path);
  std::vector<uint8_t> used(m.compressed_vocab, 0);
  for (int t = 0; t < m.vocab; ++t) {
    const int32_t v = m.token_map[t];
    XENO_CHECK(v >= 0 && v < m.compressed_vocab, "{}: token {} maps to {} outside [0, {})", path, t, v,
           m.compressed_vocab);
    used[v] = 1;
  }
  // build_compressed_token_map numbers classes in first-seen order: every class is used, class k first appears
  // after class k - 1
  int seen = 0;
  for (int t = 0; t < m.vocab; ++t) {
    XENO_CHECK(m.token_map[t] <= seen, "{}: token map not in first-seen order at token {}", path, t);
    if (m.token_map[t] == seen) ++seen;
  }
  XENO_CHECK(seen == m.compressed_vocab, "{}: {} classes used of {}", path, seen, m.compressed_vocab);
  XENO_CHECK(m.pad_raw >= 0 && m.pad_raw < m.vocab && m.pad_mapped == m.token_map[m.pad_raw], "{}: pad {} → {}, map says {}",
             path, m.pad_raw, m.pad_mapped, m.pad_raw >= 0 && m.pad_raw < m.vocab ? m.token_map[m.pad_raw] : -1);
  // multipliers: odd, and compressed id × multiplier < 2^63 (the reference's int64 products never wrap)
  for (uint64_t x : m.mult)
    XENO_CHECK((x & 1) && x < (uint64_t)INT64_MAX / (uint64_t)m.compressed_vocab, "{}: multiplier {} out of range",
               path, x);
  // primes: EngramLayout.from_args hands out, layer by layer and n-gram by n-gram, the smallest unused prime above
  // engram_vocab - 1 for each head — i.e. the consecutive primes from engram_vocab upward, in order
  uint64_t cand = (uint64_t)m.engram_vocab - 1;
  for (int l = 0; l < L; ++l) {
    uint64_t acc = 0;
    for (int j = 0; j < C; ++j) {
      do ++cand;
      while (!is_prime(cand));
      const uint64_t p = m.primes[(size_t)l * C + j];
      XENO_CHECK(p == cand, "{}: layer {} column {} prime {}, expected {} (the next prime)", path, m.layer_ids[l],
                 j, p, cand);
      XENO_CHECK(m.offsets[(size_t)l * C + j] == acc, "{}: layer {} column {} offset {}, expected {}", path,
                 m.layer_ids[l], j, m.offsets[(size_t)l * C + j], acc);
      acc += p;
    }
    XENO_CHECK(acc <= (uint64_t)m.num_embeddings[l], "{}: layer {} buckets end at {} beyond {} rows", path,
               m.layer_ids[l], acc, m.num_embeddings[l]);
  }
  return m;
}

void EngramMeta::check(const Dsv4Config& c) const {
  if (c.engram_layers != layer_ids) {
    std::string a, b;
    for (int l : layer_ids) a += fmt::format(" {}", l);
    for (int l : c.engram_layers) b += fmt::format(" {}", l);
    fatal("Engram metadata is for layers{}, the model has Engram on{}", a, b.empty() ? " none" : b);
  }
  for (int i = 0; i < n_layers; ++i)
    XENO_CHECK(c.engram_rows[i] == num_embeddings[i], "Engram layer {}: metadata {} rows, config {}", layer_ids[i],
               num_embeddings[i], c.engram_rows[i]);
  XENO_CHECK(c.engram_max_ngram == max_ngram && c.engram_heads == n_heads && c.engram_head_dim == head_dim &&
             c.engram_compressed_vocab == compressed_vocab && c.engram_pad == pad_raw && c.engram_vocab == engram_vocab &&
             c.vocab >= vocab,
             "Engram metadata (max_ngram {}, heads {}, head_dim {}, compressed vocab {}, pad {}, engram_vocab {}, vocab "
             "{}) does not match the config ({}, {}, {}, {}, {}, {}, vocab {})",
             max_ngram, n_heads, head_dim, compressed_vocab, pad_raw, engram_vocab, vocab, c.engram_max_ngram,
             c.engram_heads, c.engram_head_dim, c.engram_compressed_vocab, c.engram_pad, c.engram_vocab, c.vocab);
}

EngramHasher::EngramHasher(const EngramMeta& meta, int max_rewind)
    : m_(meta), N_(meta.max_ngram), L_(meta.n_layers), C_(meta.n_cols()) {
  XENO_CHECK(max_rewind >= 0, "max_rewind {}", max_rewind);
  size_t cap = 16;
  while (cap < (size_t)max_rewind + N_ - 1) cap <<= 1;
  ring_.assign(cap, -1);
  mask_ = cap - 1;
}

void EngramHasher::truncate_all(int pos) { lo_ = end_ = pos; }

void EngramHasher::truncate(int pos) {
  const int b = std::max(0, pos - (N_ - 1));
  XENO_CHECK(pos >= 0 && pos <= end_ && (b == pos || b >= lo_),
             "Engram history: cannot rewind to {} (holds positions {}..{}; raise max_rewind)", pos, lo_, end_ - 1);
  end_ = pos;
}

void EngramHasher::hash(const int32_t* tokens, int n, int pos, int64_t* out, const uint8_t* live) {
  ZoneScopedN("engram hash");
  ZoneValue(n);
  XENO_CHECK(n >= 0, "n {}", n);
  truncate(pos);  // validates the look-back of pos is held
  const int H = N_ - 1;
  work_.resize((size_t)H + n);
  for (int j = 0; j < H; ++j) work_[j] = at(pos - H + j);
  for (int t = 0; t < n; ++t) {
    const int32_t tk = tokens[t];
    XENO_CHECK(tk >= 0 && tk < m_.vocab, "Engram: token {} at position {} outside the tokenizer's {} ids", tk, pos + t,
               m_.vocab);
    work_[(size_t)H + t] = live && !live[t] ? -1 : m_.token_map[tk];
  }
  const uint64_t pad = (uint64_t)m_.pad_mapped;
  for (int t = 0; t < n && out; ++t) {
    // tv[s] = id s positions back; the first dead / before-start slot blocks it and every older one (pad)
    uint64_t tv[EngramMeta::kMaxNgram];
    bool blocked = false;
    for (int s = 0; s < N_; ++s) {
      const int32_t src = work_[(size_t)H + t - s];
      blocked |= src < 0;
      tv[s] = blocked ? pad : (uint64_t)src;
    }
    int64_t* o = out + (size_t)t * L_ * C_;
    for (int l = 0; l < L_; ++l, o += C_) {
      const uint64_t* ml = &m_.mult[(size_t)l * N_];
      const uint64_t* pr = &m_.primes[(size_t)l * C_];
      const uint64_t* of = &m_.offsets[(size_t)l * C_];
      // products < 2^63 (checked at load): the same bits as torch's int64; XOR of non-negatives stays non-negative,
      // so % is the reference's floor modulo
      uint64_t r = tv[0] * ml[0];
      for (int s = 1; s < N_; ++s) {
        r ^= tv[s] * ml[s];
        const int c0 = (s - 1) * m_.n_heads;
        for (int h = 0; h < m_.n_heads; ++h) o[c0 + h] = (int64_t)(r % pr[c0 + h] + of[c0 + h]);
      }
    }
  }
  // record: only the last ring-size positions can survive; positions below end - cap get overwritten
  const int cap = (int)mask_ + 1, w0 = std::max(0, n - cap);
  for (int t = w0; t < n; ++t) ring_[(size_t)(pos + t) & mask_] = work_[(size_t)H + t];
  end_ = pos + n;
  lo_ = std::max(lo_, end_ - cap);
}

EngramCtx EngramHasher::save(int pos) const {
  const int H = N_ - 1, b = std::max(0, pos - H);
  XENO_CHECK(pos >= 0 && pos <= end_ && (b == pos || b >= lo_), "Engram history: no look-back for position {} (holds {}..{})",
             pos, lo_, end_ - 1);
  EngramCtx c;
  c.pos = pos;
  for (int j = 0; j < EngramMeta::kMaxNgram - 1; ++j) c.ids[j] = j < H ? at(pos - H + j) : -1;
  return c;
}

void EngramHasher::restore(const EngramCtx& c) {
  XENO_CHECK(c.pos >= 0, "Engram ctx position {}", c.pos);
  const int H = N_ - 1;
  for (int j = 0; j < H; ++j) {
    const int p = c.pos - H + j;
    XENO_CHECK(c.ids[j] >= -1 && c.ids[j] < m_.compressed_vocab && (p >= 0 || c.ids[j] == -1),
               "Engram ctx: id {} for position {}", c.ids[j], p);
    if (p >= 0) ring_[(size_t)p & mask_] = c.ids[j];
  }
  end_ = c.pos;
  lo_ = std::max(0, c.pos - H);
}

void EngramHasher::restore_tokens(int pos, const int32_t* prev, int n_prev) {
  const int H = N_ - 1, need = std::min(pos, H);
  XENO_CHECK(pos >= 0 && n_prev >= need && n_prev <= pos, "Engram: {} previous tokens for position {} (need {})", n_prev, pos,
             need);
  EngramCtx c;
  c.pos = pos;
  for (int j = 0; j < H; ++j) {
    const int p = pos - H + j;
    if (p < 0) {
      c.ids[j] = -1;
      continue;
    }
    const int32_t tk = prev[n_prev - (pos - p)];
    XENO_CHECK(tk >= 0 && tk < m_.vocab, "Engram: token {} outside the tokenizer's {} ids", tk, m_.vocab);
    c.ids[j] = m_.token_map[tk];
  }
  restore(c);
}

}  // namespace xeno
