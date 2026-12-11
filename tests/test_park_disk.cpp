// Disk tier of the conversation store (runtime/park_disk.h) through the engine's generate loop, on a mock model whose
// state blob is its token history plus a pseudo-random payload (~2 KiB per token: several 4 MiB I/O chunks and a
// partial last one). Greedy output after every resume must equal a fresh engine's output for the same prompt.
// Checks: park, then resume from disk (no DDR tier); restart (a new engine on the same directory) resumes the previous
// run's conversations; another fingerprint deletes them; a flipped blob byte is caught by the hash (recompute, file
// gone); DDR + disk: a disk resume is promoted into DDR; the disk cap evicts LRU; deltas on disk (a mock with
// append-only rows); the hash itself.
//   build/tests/test_park_disk [tokenizer.json = data/packs/dsv41-syn/tokenizer.json] [dir = a new directory in /tmp]
//                              [MB ...]
// MB: also time put / get of blobs of these sizes on `dir` (the device's rate; a DSV4.1 state of 106K tokens is
// 93 MiB). Prints PARK DISK OK.
#include <dirent.h>
#include <fcntl.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <random>

#include "core/check.h"
#include "mock_lm.h"
#include "platform/numa.h"
#include "runtime/engine.h"
#include "runtime/park_disk.h"

using namespace xeno;
using xeno::testing::mock_mix;
using xeno::testing::MockLM;

namespace {

class StateLM : public MockLM {
 public:
  static constexpr uint32_t kMagic = 0x4b434f4d;
  size_t pad_per_tok = 2048;
  StateLM() {
    base_us = per_tok_us = per_draft_us = 0;
    drafter = false;
  }
  int max_seq() const override { return 8192; }
  size_t state_size(int pos) override { return 8 + (size_t)pos * 4 + (size_t)pos * pad_per_tok; }
  void payload(int pos, uint8_t* p) const {
    uint64_t s = h[pos - 1];
    for (size_t i = 0; i < (size_t)pos * pad_per_tok; i += 8) {
      s = mock_mix(s, i);
      memcpy(p + i, &s, std::min<size_t>(8, (size_t)pos * pad_per_tok - i));
    }
  }
  void state_export(int pos, uint8_t* dst) override {
    const uint32_t hd[2] = {kMagic, (uint32_t)pos};
    memcpy(dst, hd, 8);
    memcpy(dst + 8, hist.data(), (size_t)pos * 4);
    payload(pos, dst + 8 + (size_t)pos * 4);
  }
  bool state_import(int pos, const uint8_t* src, size_t n) override {
    uint32_t hd[2];
    memcpy(hd, src, 8);
    if (n != state_size(pos) || hd[0] != kMagic || (int)hd[1] != pos) return false;
    std::vector<int32_t> t(pos);
    memcpy(t.data(), src + 8, (size_t)pos * 4);
    reset();
    set_tokens(t.data(), pos, 0);
    std::vector<uint8_t> want((size_t)pos * pad_per_tok);
    payload(pos, want.data());
    if (memcmp(want.data(), src + 8 + (size_t)pos * 4, want.size()) != 0) {
      printf("  mock: payload differs after import\n");
      return false;
    }
    return true;
  }
};

// A state of append-only rows (each token's row a function of the prefix up to it) and a rolling part (a function of
// the whole prefix), with deltas: the rows past the base's and the rolling part. An import checks every byte against
// what the tokens give.
class DeltaLM : public MockLM {
 public:
  static constexpr uint32_t kMagic = 0x4c454457, kDelta = 0x44454457;
  static constexpr size_t kRow = 1024, kRoll = 4096;
  int delta_exports = 0, delta_imports = 0;
  DeltaLM() {
    base_us = per_tok_us = per_draft_us = 0;
    drafter = false;
  }
  int max_seq() const override { return 8192; }
  void row(int i, uint8_t* p) const {
    for (size_t j = 0; j < kRow; j += 8) {
      const uint64_t v = mock_mix(h[i], j);
      memcpy(p + j, &v, 8);
    }
  }
  void roll(int pos, uint8_t* p) const {
    for (size_t j = 0; j < kRoll; j += 8) {
      const uint64_t v = mock_mix(h[pos - 1] ^ 0x5bd1e995, j);
      memcpy(p + j, &v, 8);
    }
  }
  size_t state_size(int pos) override { return 8 + (size_t)pos * (4 + kRow) + kRoll; }
  void state_export(int pos, uint8_t* dst) override {
    const uint32_t hd[2] = {kMagic, (uint32_t)pos};
    memcpy(dst, hd, 8);
    uint8_t* p = dst + 8;
    for (int i = 0; i < pos; ++i, p += 4 + kRow) {
      memcpy(p, &hist[i], 4);
      row(i, p + 4);
    }
    roll(pos, p);
  }
  // (a base: its header)
  static bool base_pos(const uint8_t* b, size_t n, int* pos) {
    uint32_t hd[2];
    if (n < 8) return false;
    memcpy(hd, b, 8);
    *pos = (int)hd[1];
    return hd[0] == kMagic;
  }
  size_t state_delta_size(int pos, const uint8_t* b, size_t n) override {
    int bp;
    if (!base_pos(b, n, &bp) || bp > pos) return 0;
    return 12 + (size_t)(pos - bp) * (4 + kRow) + kRoll;
  }
  void state_export_delta(int pos, const uint8_t* b, size_t n, uint8_t* dst) override {
    int bp;
    XENO_CHECK(base_pos(b, n, &bp), "mock: not a base");
    const uint32_t hd[3] = {kDelta, (uint32_t)pos, (uint32_t)bp};
    memcpy(dst, hd, 12);
    uint8_t* p = dst + 12;
    for (int i = bp; i < pos; ++i, p += 4 + kRow) {
      memcpy(p, &hist[i], 4);
      row(i, p + 4);
    }
    roll(pos, p);
    ++delta_exports;
  }
  bool import_rows(int pos, const uint8_t* rows0, int n0, const uint8_t* rows1, const uint8_t* rl) {
    std::vector<int32_t> t(pos);
    for (int i = 0; i < pos; ++i)
      memcpy(&t[i], (i < n0 ? rows0 + (size_t)i * (4 + kRow) : rows1 + (size_t)(i - n0) * (4 + kRow)), 4);
    reset();
    set_tokens(t.data(), pos, 0);
    std::vector<uint8_t> want(std::max(kRow, kRoll));
    for (int i = 0; i < pos; ++i) {
      row(i, want.data());
      const uint8_t* got = (i < n0 ? rows0 + (size_t)i * (4 + kRow) : rows1 + (size_t)(i - n0) * (4 + kRow)) + 4;
      if (memcmp(want.data(), got, kRow) != 0) {
        printf("  mock: row %d differs after import\n", i);
        return false;
      }
    }
    roll(pos, want.data());
    if (memcmp(want.data(), rl, kRoll) != 0) {
      printf("  mock: rolling part differs after import\n");
      return false;
    }
    return true;
  }
  bool state_import(int pos, const uint8_t* src, size_t n) override {
    uint32_t hd[2];
    memcpy(hd, src, 8);
    if (n != state_size(pos) || hd[0] != kMagic || (int)hd[1] != pos) return false;
    return import_rows(pos, src + 8, pos, nullptr, src + 8 + (size_t)pos * (4 + kRow));
  }
  bool state_import_delta(int pos, const uint8_t* b, size_t bn, const uint8_t* d, size_t dn) override {
    int bp;
    uint32_t hd[3];
    memcpy(hd, d, 12);
    if (!base_pos(b, bn, &bp) || bn != state_size(bp) || hd[0] != kDelta || (int)hd[1] != pos || (int)hd[2] != bp ||
        dn != state_delta_size(pos, b, bn))
      return false;
    ++delta_imports;
    return import_rows(pos, b + 8, bp, d + 12, d + 12 + (size_t)(pos - bp) * (4 + kRow));
  }
};

std::string g_tok;
std::unique_ptr<Engine> make_engine() {
  return std::make_unique<Engine>(std::unique_ptr<LanguageModel>(new StateLM()), std::make_unique<BpeTokenizer>(g_tok),
                                  std::vector<int32_t>{});
}

struct Out {
  std::vector<int32_t> toks;
  GenStats st;
};
Out gen(Engine& e, const std::vector<int32_t>& prompt, int n = 24) {
  GenRequest rq;
  rq.prompt = prompt;
  rq.max_tokens = n;
  rq.sampling.temperature = 0;
  rq.speculative = 0;
  Out o;
  o.st = e.generate(rq, [&](const std::string&, int32_t t) {
    if (t >= 0) o.toks.push_back(t);
    return true;
  });
  return o;
}

std::vector<int32_t> rand_toks(std::mt19937& r, int n) {
  std::vector<int32_t> v(n);
  for (auto& t : v) t = 1 + (int32_t)(r() % 511);
  return v;
}
std::vector<int32_t> cat(std::vector<int32_t> a, const std::vector<int32_t>& b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

std::vector<std::string> park_files(const std::string& dir) {
  std::vector<std::string> v;
  if (DIR* d = opendir(dir.c_str())) {
    while (dirent* de = readdir(d)) {
      std::string n = de->d_name;
      if (n.size() > 5 && n.compare(n.size() - 5, 5, ".park") == 0) v.push_back(dir + "/" + n);
    }
    closedir(d);
  }
  return v;
}

bool g_ok = true;
void check(bool c, const char* what) {
  printf("  %-72s %s\n", what, c ? "ok" : "FAIL");
  g_ok &= c;
}

}  // namespace

int main(int argc, char** argv) {
  g_tok = argc > 1 ? argv[1] : "data/packs/dsv41-syn/tokenizer.json";
  std::string dir;
  if (argc > 2) {
    dir = argv[2];
  } else {
    char tmpl[] = "/tmp/xeno_park_test_XXXXXX";
    XENO_CHECK(mkdtemp(tmpl), "mkdtemp");
    dir = tmpl;
  }
  for (const auto& f : park_files(dir)) unlink(f.c_str());
  printf("disk tier in %s\n", dir.c_str());
  const uint64_t FP = 0x1234;

  {  // the hash: chunk boundaries, a flipped bit anywhere, the tail
    std::mt19937 r(5);
    std::vector<uint8_t> b((size_t(4) << 20) * 2 + 1234);
    for (auto& x : b) x = (uint8_t)r();
    const uint64_t h0 = ParkDisk::blob_hash(b.data(), b.size());
    bool all = true;
    for (size_t pos : {size_t(0), size_t(31), (size_t(4) << 20) - 1, size_t(4) << 20, b.size() - 1}) {
      b[pos] ^= 0x10;
      all &= ParkDisk::blob_hash(b.data(), b.size()) != h0;
      b[pos] ^= 0x10;
    }
    check(all && ParkDisk::blob_hash(b.data(), b.size()) == h0,
          "blob hash: one flipped bit at chunk edges / tail changes it");
  }

  std::mt19937 rng(17);
  const auto A = rand_toks(rng, 2100), B = rand_toks(rng, 1700), more = rand_toks(rng, 60);
  auto ref = make_engine();
  auto fresh = [&](const std::vector<int32_t>& p) {
    ref->reset_cache();
    return gen(*ref, p).toks;
  };

  std::vector<int32_t> A1, B1;  // conversations after their first turn (prompt + reply)
  {
    printf("run 1: disk tier only\n");
    auto e = make_engine();
    e->configure_park(0, dir, -1, FP);
    Out a = gen(*e, A), b = gen(*e, B);  // B parks A
    check(park_files(dir).size() == 1, "switching conversations writes the parked one to disk");
    A1 = cat(A, a.toks);
    B1 = cat(B, b.toks);
    const auto pa = cat(A1, more);
    Out a2 = gen(*e, pa);  // parks B, resumes A from disk
    check(a2.st.resumed_tokens > 2000 && a2.st.resumed_tokens < (int)A1.size() + 1, "A resumed from disk");
    check(a2.toks == fresh(pa), "output after the disk resume == fresh engine");
    check(park_files(dir).size() == 2, "both conversations on disk");
    e->park_flush();  // exit: A's latest state (A1 + more + reply) supersedes its earlier one
    check(park_files(dir).size() == 2 && e->parked_disk_count() == 2, "flush at exit: superseded prefix replaced");
  }
  {
    printf("run 2: restart on the same directory\n");
    auto e = make_engine();
    e->configure_park(0, dir, -1, FP);
    check(e->parked_disk_count() == 2, "the previous run's conversations are indexed");
    const auto pb = cat(B1, more);
    Out b2 = gen(*e, pb);
    check(b2.st.resumed_tokens > 1600, "B resumed from the previous run's file");
    check(b2.toks == fresh(pb), "output == fresh engine");
  }
  {
    printf("corruption: one blob byte flipped on disk\n");
    for (const auto& f : park_files(dir)) {
      const int fd = open(f.c_str(), O_RDWR);
      uint8_t x;
      const off_t at = lseek(fd, 0, SEEK_END) - 5000;  // inside the blob of every file
      pread(fd, &x, 1, at);
      x ^= 0x40;
      pwrite(fd, &x, 1, at);
      fsync(fd);
      close(fd);
    }
    auto e = make_engine();
    e->configure_park(0, dir, -1, FP);
    const auto pb = cat(B1, more);
    Out b3 = gen(*e, pb);
    check(b3.st.resumed_tokens == 0, "hash mismatch: not resumed (recomputed)");
    check(b3.toks == fresh(pb), "output == fresh engine");
    check(e->parked_disk_count() < 2, "the corrupt file is deleted");
  }
  {
    printf("fingerprint: another model / build / environment\n");
    auto e1 = make_engine();
    e1->configure_park(0, dir, -1, FP);
    gen(*e1, A);
    gen(*e1, B);
    const size_t n1 = e1->parked_disk_count();
    e1.reset();
    auto e = make_engine();
    e->configure_park(0, dir, -1, FP + 1);
    check(n1 >= 1 && e->parked_disk_count() == 0 && park_files(dir).empty(),
          "states of another fingerprint deleted at startup");
  }
  {
    printf("DDR + disk: disk resume promoted into DDR; DDR LRU falls back to disk\n");
    auto e = make_engine();
    e->configure_park(0.05, dir, -1, FP);  // 50 MB: two 4-5 MB states and more
    gen(*e, A);
    gen(*e, B);  // A: DDR + disk
    check(e->parked_count() == 1 && e->parked_disk_count() == 1, "parked in both tiers");
    e.reset();
    e = make_engine();
    e->configure_park(0.05, dir, -1, FP);
    const auto pa = cat(A1, more);
    Out a = gen(*e, pa);
    check(a.st.resumed_tokens > 2000 && e->parked_count() == 1, "restart: resumed from disk, promoted into DDR");
    check(a.toks == fresh(pa), "output == fresh engine");
    const auto pb = cat(B, more);
    Out b = gen(*e, pb);                           // parks A (DDR + disk), B from scratch
    Out a2 = gen(*e, cat(cat(pa, a.toks), more));  // A from DDR
    check(a2.st.resumed_tokens > 2000, "switch back: resumed (DDR)");
    check(a2.toks == fresh(cat(cat(pa, a.toks), more)), "output == fresh engine");
  }
  {
    printf("disk cap: LRU eviction\n");
    for (const auto& f : park_files(dir)) unlink(f.c_str());
    auto e = make_engine();
    e->configure_park(0, dir, 0.006, FP);  // 6 MB: one state of ~2000 tokens (4.3 MB), not two
    gen(*e, A);
    gen(*e, B);
    gen(*e, more);  // parks B: evicts A
    check(e->parked_disk_count() == 1 && park_files(dir).size() == 1,
          "one state fits: the least recently used is evicted");
    Out b = gen(*e, cat(B1, more));
    check(b.st.resumed_tokens > 1600 && b.toks == fresh(cat(B1, more)),
          "the survivor is the most recent (B) and resumes");
  }
  for (const double ddr_gb : {0.0, 0.05}) {
    printf("deltas (%s): a conversation parked again stores what changed since the state it was resumed from\n",
           ddr_gb > 0 ? "DDR + disk" : "disk only");
    for (const auto& f : park_files(dir)) unlink(f.c_str());
    auto make = [&](DeltaLM** m) {
      *m = new DeltaLM();
      auto e = std::make_unique<Engine>(std::unique_ptr<LanguageModel>(*m), std::make_unique<BpeTokenizer>(g_tok),
                                        std::vector<int32_t>{});
      e->configure_park(ddr_gb, dir, -1, FP);
      return e;
    };
    DeltaLM* m;
    auto e = make(&m);
    const Out a = gen(*e, A), b = gen(*e, B);  // B parks A (whole)
    const auto pa = cat(cat(A, a.toks), more);
    const Out a2 = gen(*e, pa);  // parks B (whole), resumes A
    check(a2.st.resumed_tokens > 2000 && a2.toks == fresh(pa), "A resumed (whole), output == fresh engine");
    const auto pb = cat(cat(B, b.toks), more);
    const Out b2 = gen(*e, pb);  // parks A as a delta on what it was resumed from, resumes B
    check(m->delta_exports == 1 && b2.st.resumed_tokens > 1600 && b2.toks == fresh(pb), "A parked again: a delta");
    const size_t files = park_files(dir).size();
    const auto pa2 = cat(cat(pa, a2.toks), more);
    const Out a3 = gen(*e, pa2);  // parks B as a delta, resumes A from base + delta
    check(m->delta_exports == 2 && m->delta_imports == 1 && a3.st.resumed_tokens > (int)pa.size() &&
              a3.toks == fresh(pa2),
          "A resumed from base + delta, output == fresh engine");
    check(files == 3 && park_files(dir).size() == 4,
          "on disk: both bases and their deltas (a delta replaces the one before)");
    e->park_flush();  // A again: a delta on the same base, replacing its last one
    check(m->delta_exports == 3 && park_files(dir).size() == 4,
          "flush at exit: A's later delta replaces its earlier one");
    e.reset();
    auto e2 = make(&m);  // restart: the deltas and their bases from disk
    check(e2->parked_disk_count() == 4, "restart: bases and deltas indexed");
    const auto pa3 = cat(cat(pa2, a3.toks), more);
    const Out a4 = gen(*e2, pa3);
    check(m->delta_imports == 1 && a4.st.resumed_tokens > (int)pa2.size() && a4.toks == fresh(pa3),
          "restart: A resumed from base + delta on disk, output == fresh engine");
    // a base file gone: its delta is of no use and goes at the next start
    e2.reset();
    for (const auto& f : park_files(dir)) {
      const int fd = open(f.c_str(), O_RDONLY);
      uint8_t hd[80];
      const bool whole = pread(fd, hd, sizeof hd, 0) == (ssize_t)sizeof hd && *(const uint64_t*)(hd + 64) == 0;
      close(fd);
      if (whole) unlink(f.c_str());
    }
    auto e3 = make(&m);
    check(e3->parked_disk_count() == 0 && park_files(dir).empty(),
          "bases deleted: their deltas are deleted at startup");
  }
  for (int a = 3; a < argc; ++a) {
    const size_t bytes = (size_t)(atof(argv[a]) * 1048576);
    uint8_t* blob = (uint8_t*)ddr_interleaved_alloc(bytes);
    for (size_t i = 0; i < bytes; i += 8) {
      const uint64_t v = mock_mix(i, 3);
      memcpy(blob + i, &v, std::min<size_t>(8, bytes - i));
    }
    ParkDisk d(dir, -1, FP);
    for (int rep = 0; rep < 3; ++rep) {
      std::vector<int32_t> key(1000 + rep, 7);
      double t0 = now_sec();
      d.put(key, blob, bytes);
      double t1 = now_sec();
      memset(blob, 0, bytes);
      const bool ok = d.get(d.find(cat(key, {1}), 0), blob);
      double t2 = now_sec();
      printf("  %s: put %.1f ms (%.2f GB/s), get %.1f ms (%.2f GB/s, hash %s)\n", human_bytes((double)bytes).c_str(),
             (t1 - t0) * 1e3, bytes / (t1 - t0) / 1e9, (t2 - t1) * 1e3, bytes / (t2 - t1) / 1e9, ok ? "ok" : "FAIL");
      g_ok &= ok;
    }
    ddr_interleaved_free(blob, bytes);
  }
  for (const auto& f : park_files(dir)) unlink(f.c_str());
  if (argc <= 2) rmdir(dir.c_str());
  printf("%s\n", g_ok ? "PARK DISK OK" : "PARK DISK FAIL");
  return g_ok ? 0 : 1;
}
