// Dsv4Options::checksum: a hash of every forward's last residual rows and of the drafter's window rings after each ingest,
// printed to stderr at reset and exit — the bit-identity check of an A/B (a draft is verified, so the forward hash
// alone cannot see a change of the drafter's state). The lines are plain (no log prefix): tests/test_draft_flush.cpp
// compares them between two runs.
#pragma once
#include <fmt/format.h>

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace xeno {

struct StateChecksum {
  static constexpr uint64_t kSeed = 0x9E3779B97F4A7C15ull;
  bool on = false;  // Dsv4Options::checksum
  uint64_t h = kSeed, n = 0;    // the forwards' rows
  uint64_t dh = kSeed, dn = 0;  // the drafter's rings

  // 8 bytes at a time: rotate, xor, multiply
  void add(const float* p, size_t floats) {
    const uint64_t* q = (const uint64_t*)p;
    uint64_t x = h;
    for (size_t i = 0; i < floats / 2; ++i) x = ((x << 23) | (x >> 41)) ^ q[i], x *= 0xD6E8FEB86659FD93ull;
    h = x;
    ++n;
  }
  void add_drafter(const uint8_t* p, size_t bytes) {
    uint64_t x = dh;
    for (size_t i = 0; i + 8 <= bytes; i += 8) {
      uint64_t q;
      memcpy(&q, p + i, 8);
      x = ((x << 23) | (x >> 41)) ^ q, x *= 0xD6E8FEB86659FD93ull;
    }
    dh = x;
  }
  void report() {
    if (on && dn) fmt::print(stderr, "[drafter window checksum over {} ingests: {:016x}]\n", dn, dh);
    dh = kSeed, dn = 0;
    if (!on || !n) return;
    fmt::print(stderr, "[state checksum over {} forwards: {:016x}]\n", n, h);
    h = kSeed, n = 0;
  }
};

}  // namespace xeno
