// DSV4.1 Engram module (model/engram.h), portable:
//  1. engram_meta.bin (the Engram hash metadata of the checkpoint's engram.py) loads and validates; it matches the
//     DSV4.1 config; corrupted copies (bit flip; a wrong prime with a valid checksum) are rejected (a forked child must
//     die)
//  2. EngramHasher reproduces engram.py's NgramHashState.forward bit-exactly on the golden sequences (real eval rows,
//     random ids with pad aliases, 1-3 token sequences, dead tokens; prefill + decode + verify chunk + rewind)
//  3. history: save / restore / restore_tokens at every step boundary continue identically; rewinding beyond the ring
//     is fatal
//  4. row dequant: all 256 × 256 (e4m3 value, e8m0 scale) pairs bit-exact vs torch's (v.float() * s.float()).to(bf16)
//  5. EngramRows on synthetic row files: dedup, cache hits, queue refill (depth < reads), per-layer wait, dequant vs
//     an independent reference; lookahead (prefetch): adopted prefetches leave every timing-free counter equal to the
//     run without them, mismatching / superseded ones are dropped (or skipped) and the rows still come out exact;
//     small batches go inline (decode: planned / reaped on the caller) and give the same counts as queued ones
//   build/tests/test_engram [meta.bin] [golden.bin] [hf config.json]      ends with "OK"
//   (defaults, from the repo root: tests/data/engram_{meta,golden}.bin, tests/data/dsv41-flash/config.json)
#include <fmt/format.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <random>

#include "core/check.h"
#include "core/json.h"
#include "model/dsv4_config.h"
#include "model/engram.h"
#include "test_util.h"

using namespace xeno;

static std::vector<uint8_t> slurp(const std::string& p) {
  FILE* f = fopen(p.c_str(), "rb");
  XENO_CHECK(f, "open {}", p);
  std::vector<uint8_t> b;
  uint8_t buf[1 << 16];
  for (size_t got; (got = fread(buf, 1, sizeof(buf), f)) > 0;) b.insert(b.end(), buf, buf + got);
  fclose(f);
  return b;
}
static void spit(const std::string& p, const std::vector<uint8_t>& b) {
  FILE* f = fopen(p.c_str(), "wb");
  XENO_CHECK(f && fwrite(b.data(), 1, b.size(), f) == b.size() && fclose(f) == 0, "write {}", p);
}
static uint64_t fnv(const uint8_t* p, size_t n) {
  uint64_t h = 0xCBF29CE484222325ull;
  for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 0x100000001B3ull;
  return h;
}
// the call must terminate the process (fatal): run it in a child
template <class F>
static bool dies(F f) {
  fflush(stdout);
  const pid_t pid = fork();
  if (pid == 0) {
    const rlimit no_core{0, 0};  // the abort is expected: no core dump
    setrlimit(RLIMIT_CORE, &no_core);
    freopen("/dev/null", "w", stderr);
    f();
    _exit(0);
  }
  int st = 0;
  waitpid(pid, &st, 0);
  return !(WIFEXITED(st) && WEXITSTATUS(st) == 0);
}

struct Step {
  int start, n;
  std::vector<int32_t> tok;
  std::vector<uint8_t> live;  // empty = all live
  std::vector<int64_t> want;  // [n][L][C]
};
using Seq = std::vector<Step>;

static std::vector<Seq> read_golden(const std::vector<uint8_t>& b, int L, int C, std::vector<uint16_t>& deq) {
  XENO_CHECK(b.size() > 32 && memcmp(b.data(), "XENGGOLD", 8) == 0, "not a golden file");
  uint64_t sum;
  memcpy(&sum, b.data() + b.size() - 8, 8);
  XENO_CHECK(sum == fnv(b.data(), b.size() - 8), "golden checksum");
  size_t at = 8;
  auto u32 = [&] {
    uint32_t v;
    memcpy(&v, &b[at], 4);
    at += 4;
    return v;
  };
  XENO_CHECK(u32() == 1, "golden version");
  XENO_CHECK((int)u32() == L && (int)u32() == C, "golden layers / columns differ from the metadata");
  std::vector<Seq> seqs(u32());
  for (Seq& s : seqs) {
    s.resize(u32());
    for (Step& st : s) {
      st.start = (int)u32();
      st.n = (int)u32();
      const bool m = u32() != 0;
      st.tok.resize(st.n);
      memcpy(st.tok.data(), &b[at], 4 * st.n);
      at += 4 * st.n;
      if (m) {
        st.live.assign(&b[at], &b[at] + st.n);
        at += st.n;
      }
      st.want.resize((size_t)st.n * L * C);
      memcpy(st.want.data(), &b[at], 8 * st.want.size());
      at += 8 * st.want.size();
    }
  }
  deq.resize(65536);
  memcpy(deq.data(), &b[at], 2 * 65536);
  at += 2 * 65536;
  XENO_CHECK(at + 8 == b.size(), "golden: {} trailing bytes", b.size() - 8 - at);
  return seqs;
}

// ---- 1. metadata ----
static void test_meta(const EngramMeta& m, const std::string& meta_path, const std::string& cfg_path) {
  fmt::print("meta: {} layers ({}, {}), max_ngram {}, {} heads × {}, vocab {} → {}, pad {} → {}, rows {} / {}\n",
             m.n_layers, m.layer_ids[0], m.n_layers > 1 ? m.layer_ids[1] : -1, m.max_ngram, m.n_heads, m.head_dim,
             m.vocab, m.compressed_vocab, m.pad_raw, m.pad_mapped, m.num_embeddings[0],
             (m.n_layers > 1 ? m.num_embeddings[1] : 0));
  for (int l = 0; l < m.n_layers; ++l) {
    const size_t C = m.n_cols(), last = (size_t)l * C + C - 1;
    TEST_CHECK(m.offsets[last] + m.primes[last] == (uint64_t)m.num_embeddings[l],
               "layer {}: buckets cover {} of {} rows", m.layer_ids[l], (m.offsets[last] + m.primes[last]),
               m.num_embeddings[l]);
  }
  if (!cfg_path.empty() && access(cfg_path.c_str(), R_OK) == 0) {
    const Dsv4Config c = Dsv4Config::from_hf(Json::parse(read_file(cfg_path)));
    m.check(c);  // fatal on a mismatch
    fmt::print("meta matches {}\n", cfg_path);
    Dsv4Config bad = c;
    bad.engram_rows[0] += 1;
    TEST_CHECK(dies([&] { m.check(bad); }), "check() accepted a row-count mismatch");
  }
  // corrupted copies are rejected
  const std::vector<uint8_t> b = slurp(meta_path);
  const std::string tmp = fmt::format("/tmp/xeno_test_engram_meta_{}.bin", (int)getpid());
  std::vector<uint8_t> c = b;
  c[b.size() / 2] ^= 0x10;
  spit(tmp, c);
  TEST_CHECK(dies([&] { EngramMeta::load(tmp); }), "bit flip accepted");
  // a prime moved to the next odd number, checksum recomputed: the re-derivation catches it
  c = b;
  const size_t prime_at = 8 + 4 + 8 * 4 + 8 + 4 * m.n_layers + 8 * m.n_layers + 8 * (size_t)m.n_layers * m.max_ngram;
  uint64_t p;
  memcpy(&p, &c[prime_at], 8);
  TEST_CHECK(p == m.primes[0], "prime offset arithmetic ({} vs {})", p, m.primes[0]);
  p += 2;
  memcpy(&c[prime_at], &p, 8);
  const uint64_t s = fnv(c.data(), c.size() - 8);
  memcpy(&c[c.size() - 8], &s, 8);
  spit(tmp, c);
  TEST_CHECK(dies([&] { EngramMeta::load(tmp); }), "wrong prime with a valid checksum accepted");
  unlink(tmp.c_str());
}

// ---- 2 + 3. hashes, history ----
static void test_hash(const EngramMeta& m, const std::vector<Seq>& seqs) {
  const int L = m.n_layers, C = m.n_cols();
  size_t steps = 0, toks = 0, restores = 0;
  std::vector<int64_t> got;
  for (size_t si = 0; si < seqs.size(); ++si) {
    const Seq& s = seqs[si];
    EngramHasher h(m, 64);
    std::vector<int32_t> hist;  // raw tokens by position (for restore_tokens), -1 = dead
    for (size_t k = 0; k < s.size(); ++k) {
      const Step& st = s[k];
      // before the step: a hasher restored from a snapshot / from raw tokens continues identically
      std::vector<int64_t> alt;
      EngramHasher h2(m, 64), h3(m, 64);
      h2.restore(h.save(st.start));
      const bool any_dead = std::count(hist.begin(), hist.begin() + std::min<size_t>(hist.size(), st.start), -1) > 0;
      if (!any_dead) h3.restore_tokens(st.start, hist.data(), st.start);
      got.resize((size_t)st.n * L * C);
      h.hash(st.tok.data(), st.n, st.start, got.data(), st.live.empty() ? nullptr : st.live.data());
      size_t bad = 0;
      for (size_t i = 0; i < got.size(); ++i) bad += got[i] != st.want[i];
      TEST_CHECK(bad == 0, "sequence {} step {} (start {}, n {}): {} of {} hash ids differ (first: got {} want {})", si,
                 k, st.start, st.n, bad, got.size(), got[0], st.want[0]);
      for (EngramHasher* hx : {&h2, &h3}) {
        if (hx == &h3 && any_dead) continue;
        alt.resize(got.size());
        hx->hash(st.tok.data(), st.n, st.start, alt.data(), st.live.empty() ? nullptr : st.live.data());
        TEST_CHECK(alt == got, "sequence {} step {}: {} differs", si, k,
                   hx == &h2 ? "restore(save())" : "restore_tokens()");
        ++restores;
      }
      hist.resize(st.start + st.n);
      for (int t = 0; t < st.n; ++t) hist[st.start + t] = st.live.empty() || st.live[t] ? st.tok[t] : -1;
      ++steps;
      toks += st.n;
    }
  }
  fmt::print("hashes: {} sequences, {} calls, {} tokens vs engram.py NgramHashState; {} restored continuations\n",
             seqs.size(), steps, toks, restores);
  // rewind limits: a 16-position ring (max_rewind 13 → cap 16) after 200 tokens
  EngramHasher h(m, 13);
  std::vector<int32_t> tk(200, 5);
  std::vector<int64_t> out((size_t)200 * L * C);
  h.hash(tk.data(), 200, 0, out.data());
  h.truncate(187);  // look-back 184..186 still held (ring holds 184..199)
  TEST_CHECK(dies([&] { h.truncate(150); }), "rewind beyond the ring accepted");
  TEST_CHECK(dies([&] { h.hash(tk.data(), 1, 190, out.data()); }), "hash past the end (gap) accepted");
  TEST_CHECK(dies([&] {
               int32_t bad = m.vocab;
               h.hash(&bad, 1, 187, out.data());
             }),
             "token id >= vocab accepted");
  // timing (single thread): a 2048-token prefill chunk and decode steps
  std::mt19937 rng(1);
  std::vector<int32_t> big(2048);
  for (int32_t& t : big) t = (int32_t)(rng() % (uint32_t)m.vocab);
  out.resize((size_t)2048 * L * C);
  EngramHasher hb(m, 2048);
  double t0 = now_sec();
  for (int r = 0; r < 20; ++r) hb.hash(big.data(), 2048, 0, out.data());
  const double pre = (now_sec() - t0) / (20 * 2048);
  t0 = now_sec();
  for (int r = 0; r < 20000; ++r) hb.hash(&big[r & 1023], 1, 2048 + r, out.data());
  const double dec = (now_sec() - t0) / 20000;
  fmt::print("hash cost: {:.0f} ns/token in a 2048 chunk, {:.0f} ns per 1-token call ({} row ids each)\n", pre * 1e9,
             dec * 1e9, L * C);
}

// ---- 4. dequant vs torch ----
static void test_dequant_table(const std::vector<uint16_t>& deq) {
  // one row per scale code: 256 values (dim 256 → 8 scale groups, all = s)
  uint8_t row[256 + 8];
  uint16_t out[256];
  int bad = 0, nan = 0;
  for (int s = 0; s < 256; ++s) {
    for (int v = 0; v < 256; ++v) row[v] = (uint8_t)v;
    memset(row + 256, s, 8);
    EngramRows::dequant_row_bf16(row, 256, out);
    for (int v = 0; v < 256; ++v) {
      const uint16_t want = deq[(size_t)s * 256 + v], got = out[v];
      const bool wn = std::isnan(bf16_to_f32(want)), gn = std::isnan(bf16_to_f32(got));
      nan += wn;
      if (wn ? !gn : got != want) {
        if (bad++ < 5) fmt::print("  dequant e4m3 0x{:02x} · e8m0 {}: got 0x{:04x} want 0x{:04x}\n", v, s, got, want);
      }
    }
    float f[256];
    EngramRows::dequant_row(row, 256, f);
    for (int v = 0; v < 256; ++v) {
      uint16_t b;
      uint32_t u;
      memcpy(&u, &f[v], 4);
      b = (uint16_t)(u >> 16);
      bad += (u & 0xffff) != 0 || (b != out[v]);
    }
  }
  TEST_CHECK(bad == 0, "{} of 65536 dequantized values differ from torch", bad);
  fmt::print("dequant: 65536 (e4m3, e8m0) pairs bit-exact vs torch ({} NaN)\n", nan);
}

// ---- 5. rows ----
static float ref_value(uint8_t v, uint8_t s) {  // independent: double arithmetic, then fp32 and bf16 RNE
  const int e = (v >> 3) & 15, mm = v & 7;
  if ((e == 15 && mm == 7) || s == 255) return NAN;
  double x = e ? std::ldexp(1.0 + mm / 8.0, e - 7) : std::ldexp(mm / 8.0, -6);
  if (v & 0x80) x = -x;
  const float f = (float)std::ldexp(x, (int)s - 127);  // exact product → fp32 (as torch's fp32 multiply)
  return bf16_to_f32(f32_to_bf16(f));
}

static void test_rows() {
  EngramMeta m;
  m.n_layers = 2;
  m.max_ngram = 4;
  m.n_heads = 8;
  m.head_dim = 256;
  m.layer_ids = {1, 14};
  m.num_embeddings = {5003, 7001};
  const int L = 2, C = m.n_cols(), dim = 256;
  const size_t rb = 264;
  std::mt19937_64 rng(11);
  std::vector<std::vector<uint8_t>> tab(L);
  std::vector<EngramTableDesc> td;
  for (int l = 0; l < L; ++l) {
    tab[l].resize((size_t)m.num_embeddings[l] * rb);
    for (int64_t r = 0; r < m.num_embeddings[l]; ++r) {
      uint8_t* p = &tab[l][(size_t)r * rb];
      for (int k = 0; k < dim; ++k) p[k] = (uint8_t)rng();
      // realistic scales mostly; every 7th row gets edge codes
      static const uint8_t edge[] = {0, 1, 9, 10, 246, 247, 254, 255};
      for (int g = 0; g < 8; ++g) p[dim + g] = r % 7 == 0 ? edge[(r + g) % 8] : (uint8_t)(110 + rng() % 20);
    }
    EngramTableDesc d;
    d.path = fmt::format("/tmp/xeno_test_engram_l{}_{}.bin", m.layer_ids[l], (int)getpid());
    d.rows = m.num_embeddings[l];
    d.dim = dim;
    d.row_bytes = rb;
    spit(d.path, tab[l]);
    td.push_back(d);
  }
  const int maxT = 64;
  for (int variant = 0; variant < 3; ++variant) {
    EngramRows::Options o;
    o.cache_rows = variant == 1 ? 0 : (variant == 2 ? 256 : 1 << 14);
    o.queue_depth = variant == 2 ? 8 : 512;  // 8: every batch refills the queue many times
    EngramRows rows(m, td, maxT, o);
    std::vector<int64_t> hs((size_t)maxT * L * C);
    std::vector<float> got((size_t)maxT * C * dim);
    std::vector<int64_t> first_batch;
    int bad = 0;
    uint64_t reads5 = 0;
    for (int b = 0; b < 6; ++b) {
      const int n = b == 0 ? maxT : (b == 1 ? 1 : (int)(1 + rng() % maxT));
      for (int t = 0; t < n; ++t)
        for (int l = 0; l < L; ++l)
          for (int c = 0; c < C; ++c) {
            // repeats inside the batch (dedup) and the last row of the table (EOF span)
            const int64_t R = m.num_embeddings[l];
            int64_t r = (int64_t)(rng() % (uint64_t)R);
            if (t % 5 == 3) r = (int64_t)((c * 37 + l) % R);
            if (t == 0 && c == 0) r = R - 1;
            hs[((size_t)t * L + l) * C + c] = r;
          }
      if (b == 5) {  // the first batch again: all hits with a large cache
        reads5 = rows.stats().reads;
        memcpy(hs.data(), first_batch.data(), first_batch.size() * 8);
      }
      if (b == 0) first_batch.assign(hs.begin(), hs.begin() + (size_t)maxT * L * C);
      const int nb = b == 5 ? maxT : n;
      rows.begin(hs.data(), nb);
      for (int l = L - 1; l >= 0; --l) {  // waits in either order
        rows.wait(l);
        // dequant in two token ranges (as workers would split it)
        const int mid = nb / 2;
        rows.dequant(l, 0, mid, got.data());
        rows.dequant(l, mid, nb, got.data() + (size_t)mid * C * dim);
        for (int t = 0; t < nb; ++t)
          for (int c = 0; c < C; ++c) {
            const int64_t r = hs[((size_t)t * L + l) * C + c];
            const uint8_t* src = &tab[l][(size_t)r * rb];
            TEST_CHECK(memcmp(rows.raw(l) + ((size_t)t * C + c) * rb, src, rb) == 0, "raw row {}", r);
            for (int k = 0; k < dim; ++k) {
              const float w = ref_value(src[k], src[dim + k / 32]), g = got[((size_t)t * C + c) * dim + k];
              if (std::isnan(w) ? !std::isnan(g) : memcmp(&w, &g, 4) != 0) ++bad;
            }
          }
      }
    }
    const EngramRows::Stats& s = rows.stats();
    TEST_CHECK(bad == 0, "variant {}: {} dequantized values differ from the reference", variant, bad);
    TEST_CHECK(s.reads + s.hits + s.dedup == s.lookups,
               "variant {} accounting: reads {} + hits {} + dedup {} != "
               "lookups {}",
               variant, s.reads, s.hits, s.dedup, s.lookups);
    // variant 0: a 16384-row cache over tables of < 16384 rows has no slot conflicts, so batch 5 (= batch 0's rows)
    // is served from the cache without a read
    if (variant == 0) TEST_CHECK(s.reads == reads5, "batch 5 read {} rows", (s.reads - reads5));
    if (variant == 1) TEST_CHECK(s.hits == 0 && s.reads + s.dedup == s.lookups, "no-cache accounting");
    fmt::print(
        "rows variant {} (cache {}, depth {}, align {}): {} lookups, {} dedup, {} cache hits, {} reads "
        "({:.1f} KiB)\n",
        variant, o.cache_rows, o.queue_depth, rows.dio_align(), s.lookups, s.dedup, s.hits, s.reads,
        s.read_bytes / 1024.0);
  }
  // lookahead: the same batch sequence without prefetch (A), with each next batch prefetched while the current one is
  // consumed (B), and with wrong / superseded prefetches in between (C)
  for (int variant = 0; variant < 2; ++variant) {
    EngramRows::Options o;
    o.cache_rows = variant == 0 ? 1 << 14 : 256;
    o.queue_depth = variant == 0 ? 512 : 8;
    const int NB = 8;
    std::vector<std::vector<int64_t>> bs(NB), junk(NB);
    for (int b = 0; b < NB; ++b) {
      const int n = b == 0 ? maxT : (int)(1 + rng() % maxT);
      bs[b].resize((size_t)n * L * C);
      junk[b].resize((size_t)n * L * C);
      for (int t = 0; t < n; ++t)
        for (int l = 0; l < L; ++l)
          for (int c = 0; c < C; ++c) {
            const size_t i = ((size_t)t * L + l) * C + c;
            const uint64_t R = (uint64_t)m.num_embeddings[l];
            // later batches repeat some of the earlier rows (cache hits across batches)
            bs[b][i] = (int64_t)((b > 0 && t % 3 == 1 ? (uint64_t)bs[b - 1][i % bs[b - 1].size()] : rng()) % R);
            junk[b][i] = (int64_t)(rng() % R);
          }
    }
    auto nt = [&](int b) { return (int)(bs[b].size() / ((size_t)L * C)); };
    int bad = 0;
    auto consume = [&](EngramRows& rows, int b) {
      for (int l = 0; l < L; ++l) {
        rows.wait(l);
        for (int t = 0; t < nt(b); ++t)
          for (int c = 0; c < C; ++c)
            bad += memcmp(rows.raw(l) + ((size_t)t * C + c) * rb,
                          &tab[l][(size_t)bs[b][((size_t)t * L + l) * C + c] * rb], rb) != 0;
      }
    };
    EngramRows::Stats sa, sb, sc;
    {
      EngramRows rows(m, td, maxT, o);
      for (int b = 0; b < NB; ++b) {
        rows.begin(bs[b].data(), nt(b));
        consume(rows, b);
      }
      sa = rows.stats();
    }
    {  // (each begin names the prefetch made for its ids by its ticket: adopted without a compare)
      EngramRows rows(m, td, maxT, o);
      uint64_t ticket = 0;
      for (int b = 0; b < NB; ++b) {
        rows.begin(bs[b].data(), nt(b), false, ticket);
        if (b + 1 < NB) ticket = rows.prefetch(bs[b + 1].data(), nt(b + 1));
        consume(rows, b);
      }
      sb = rows.stats();
    }
    {
      EngramRows rows(m, td, maxT, o);
      for (int b = 0; b < NB; ++b) {
        rows.begin(bs[b].data(), nt(b));
        if (b + 1 < NB) {
          if (b % 4 == 0)
            rows.prefetch(junk[b + 1].data(), nt(b + 1));  // wrong: dropped at the next begin
          else if (b % 4 == 1) {
            // superseded by the right one (which is skipped while the dropped one's slot still drains)
            rows.prefetch(junk[b + 1].data(), nt(b + 1));
            rows.prefetch(bs[b + 1].data(), nt(b + 1));
          } else if (b % 4 == 2) {
            rows.prefetch(bs[b + 1].data(), nt(b + 1));  // the same hint twice: one prefetch
            rows.prefetch(bs[b + 1].data(), nt(b + 1));
          } else if (nt(b + 1) > 1)
            rows.prefetch(bs[b + 1].data(), nt(b + 1) - 1);  // a shorter chunk: dropped
        }
        consume(rows, b);
      }
      sc = rows.stats();
    }
    EngramRows::Stats sd;
    {
      // a lookahead that waits while other sequences step (begin's keep_ahead): two small foreign batches between a
      // chunk and the next one, which still adopts the prefetch made for it
      EngramRows rows(m, td, maxT, o);
      for (int b = 0; b < NB; ++b) {
        rows.begin(bs[b].data(), nt(b), true);
        if (b + 1 < NB) rows.prefetch(bs[b + 1].data(), nt(b + 1));
        consume(rows, b);
        for (int k = 0; k < 2 && b + 1 < NB; ++k) {
          const int n = std::min(1 + k, (int)(junk[b].size() / ((size_t)L * C)));
          rows.begin(junk[b].data(), n, true);
          for (int l = 0; l < L; ++l) {
            rows.wait(l);
            for (int t = 0; t < n; ++t)
              for (int c = 0; c < C; ++c)
                bad += memcmp(rows.raw(l) + ((size_t)t * C + c) * rb,
                              &tab[l][(size_t)junk[b][((size_t)t * L + l) * C + c] * rb], rb) != 0;
          }
        }
      }
      sd = rows.stats();
    }
    TEST_CHECK(sd.adopted == (uint64_t)NB - 1 && sd.dropped == 0 && sd.batches == (uint64_t)NB + 2 * (NB - 1),
               "lookahead variant {}, kept across foreign batches: {} of {} adopted, {} dropped", variant, sd.adopted,
               NB - 1, sd.dropped);
    TEST_CHECK(bad == 0, "lookahead variant {}: {} raw rows differ from the table", variant, bad);
    TEST_CHECK(sa.lookups == sb.lookups && sa.dedup == sb.dedup && sa.hits == sb.hits && sa.reads == sb.reads &&
                   sb.cancelled == 0 && sb.adopted == (uint64_t)NB - 1 && sb.dropped == 0 && sa.prefetched == 0,
               "lookahead variant {}: adopted prefetches changed the plan: lookups {}/{} dedup {}/{} hits {}/{} "
               "reads {}/{}, adopted {}",
               variant, sa.lookups, sb.lookups, sa.dedup, sb.dedup, sa.hits, sb.hits, sa.reads, sb.reads, sb.adopted);
    TEST_CHECK(
        sb.lookups == sb.reads + sb.hits + sb.dedup && sc.lookups == sc.reads + sc.hits + sc.dedup + sc.cancelled,
        "lookahead variant {} accounting", variant);
    // 11 prefetch calls (b = 0, 4 one wrong; 1, 5 two different; 2, 6 the same twice; 3 one short): each one is handed,
    // skipped (its slot still drains the prefetch dropped just before: always the second of a different pair) or, the
    // repeat of a handed one, ignored
    TEST_CHECK(sc.batches == (uint64_t)NB && sc.adopted + sc.dropped == sc.prefetched && sc.prefetched >= 1 &&
                   sc.skipped >= 2 && sc.prefetched + sc.skipped <= 11,
               "lookahead variant {}: {} prefetched, {} adopted, {} dropped, {} skipped", variant, sc.prefetched,
               sc.adopted, sc.dropped, sc.skipped);
    // inline batches: a decode-like sequence (1..3 tokens, no hints) runs inline whenever every lookup fits in the
    // queue — after the first batch deterministically (the I/O thread is idle once a wait() returned) — and plans
    // exactly as the queued path does (depth 8: never inline)
    {
      EngramRows rows(m, td, maxT, o);
      EngramRows::Stats s0 = rows.stats();
      const bool fits = (size_t)3 * C * L <= (size_t)o.queue_depth;
      for (int b = 1; b < NB; ++b) {
        const int n = std::min(nt(b), 3);
        rows.begin(bs[b].data(), n);
        for (int l = 0; l < L; ++l) {
          rows.wait(l);
          for (int t = 0; t < n; ++t)
            for (int c = 0; c < C; ++c)
              bad += memcmp(rows.raw(l) + ((size_t)t * C + c) * rb,
                            &tab[l][(size_t)bs[b][((size_t)t * L + l) * C + c] * rb], rb) != 0;
        }
      }
      const EngramRows::Stats s1 = rows.stats();
      TEST_CHECK(bad == 0, "inline variant {}: {} raw rows differ", variant, bad);
      TEST_CHECK(fits ? s1.inline_batches == (uint64_t)NB - 1 : s1.inline_batches == 0,
                 "inline variant {}: {} inline batches of {} (fit {})", variant, s1.inline_batches, NB - 1, (int)fits);
      TEST_CHECK(s1.lookups - s0.lookups == s1.reads + s1.hits + s1.dedup &&
                     s1.inline_waits == (fits ? (uint64_t)(NB - 1) * L : 0),
                 "inline variant {} accounting", variant);
      fmt::print("rows inline variant {}: {} of {} batches inline, {} reads, {} hits, {} waits ({} blocked)\n", variant,
                 s1.inline_batches, NB - 1, s1.reads, s1.hits, s1.inline_waits, s1.inline_blocked);
    }
    fmt::print(
        "rows lookahead variant {} (cache {}, depth {}): plain {} reads {} hits; prefetched {} reads {} hits, "
        "{} of {} adopted, {} reads a batch ahead; mixed {} prefetched / {} adopted / {} dropped, {} "
        "cancelled, {} reads\n",
        variant, o.cache_rows, o.queue_depth, sa.reads, sa.hits, sb.reads, sb.hits, sb.adopted, sb.prefetched,
        sb.lead_reads, sc.prefetched, sc.adopted, sc.dropped, sc.cancelled, sc.reads);
  }
  // a row id outside the table and begin() over an un-waited batch are fatal
  {
    EngramRows::Options o;
    o.cache_rows = 1024;
    EngramRows rows(m, td, maxT, o);
    std::vector<int64_t> hs((size_t)L * C, 0);
    hs[5] = m.num_embeddings[0];
    TEST_CHECK(dies([&] { rows.begin(hs.data(), 1); }), "row beyond the table accepted");
    EngramTableDesc wrong = td[1];
    wrong.rows += 1;
    TEST_CHECK(dies([&] { EngramRows r2(m, {td[0], wrong}, maxT, o); }), "table size mismatch accepted");
  }
  // Options::layers (an engine layer sub-range): only layer 1's table is opened (layer 0's need not exist), fetched
  // and cached; waiting for layer 0 is fatal
  {
    EngramRows::Options o;
    o.cache_rows = 1024;
    o.layers = 2;
    EngramTableDesc gone = td[0];
    gone.path += ".missing";
    EngramRows rows(m, {gone, td[1]}, maxT, o);
    std::vector<int64_t> hs((size_t)maxT * L * C);
    for (int t = 0; t < maxT; ++t)
      for (int l = 0; l < L; ++l)
        for (int c = 0; c < C; ++c) hs[((size_t)t * L + l) * C + c] = (int64_t)(rng() % (uint64_t)m.num_embeddings[l]);
    rows.begin(hs.data(), maxT);
    rows.wait(1);
    int bad = 0;
    for (int t = 0; t < maxT; ++t)
      for (int c = 0; c < C; ++c)
        bad += memcmp(rows.raw(1) + ((size_t)t * C + c) * rb, &tab[1][(size_t)hs[((size_t)t * L + 1) * C + c] * rb],
                      rb) != 0;
    const EngramRows::Stats& s = rows.stats();
    TEST_CHECK(bad == 0 && s.lookups == (uint64_t)maxT * C, "layer mask: {} raw rows differ, {} lookups (want {})", bad,
               s.lookups, maxT * C);
    TEST_CHECK(dies([&] { rows.wait(0); }), "wait on a layer outside Options::layers accepted");
    rows.begin(hs.data(), maxT);  // the masked layer never blocks the next batch
    rows.wait(1);
    fmt::print("rows layer mask: layer 1 only, {} lookups, {} reads\n", s.lookups, s.reads);
  }
  // dequant speed: rows / s through dequant() (one token = 48 rows)
  {
    EngramRows::Options o;
    o.cache_rows = 1024;
    EngramRows rows(m, td, maxT, o);
    std::vector<int64_t> hs((size_t)maxT * L * C);
    for (size_t i = 0; i < hs.size(); ++i) hs[i] = (int64_t)(i % 5003);
    rows.begin(hs.data(), maxT);
    rows.wait(0);
    rows.wait(1);
    std::vector<float> out((size_t)maxT * C * dim);
    const double t0 = now_sec();
    for (int r = 0; r < 50; ++r) rows.dequant(r & 1, 0, maxT, out.data());
    fmt::print("dequant cost: {:.1f} ns per 264 B row (float out)\n", (now_sec() - t0) / (50.0 * maxT * C) * 1e9);
  }
  for (auto& d : td) unlink(d.path.c_str());
}

int main(int argc, char** argv) {
  const std::string meta_path = argc > 1 ? argv[1] : "tests/data/engram_meta.bin";
  const std::string gold_path = argc > 2 ? argv[2] : "tests/data/engram_golden.bin";
  const std::string cfg_path = argc > 3 ? argv[3] : "tests/data/dsv41-flash/config.json";
  const EngramMeta m = EngramMeta::load(meta_path);
  test_meta(m, meta_path, cfg_path);
  std::vector<uint16_t> deq;
  const std::vector<Seq> seqs = read_golden(slurp(gold_path), m.n_layers, m.n_cols(), deq);
  test_hash(m, seqs);
  test_dequant_table(deq);
  test_rows();
  return test_finish("OK");
}
