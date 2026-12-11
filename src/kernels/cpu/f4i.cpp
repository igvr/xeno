// F4I packer (GF(2) encoder over the signs of the ±0 codes), scalar decoder model and transcoders. See f4i.h.
#include "kernels/cpu/f4i.h"

#include "core/check.h"
#include "core/trace.h"
#include "kernels/cpu/formats.h"
#include <immintrin.h>
#include <algorithm>
#include <cstring>
#include <vector>

namespace xeno {

namespace {

// Fold position of the sign of nibble n (n = 2 * byte + hi) of vector (b, j) of row parity rp within its row pair's
// qword (rows 2q, 2q + 1 of the lane).
int fold_pos(int b, int j, int n, int rp) {
  const int p = 4 * n + 3 + 32 * rp;  // sign bit in the qword
  if (j == 0) return p;
  if (f4i_ms(b, j)) return (p - kF4iRot[j] + 64) & 63;           // ror64
  return 32 * rp + (((p & 31) - kF4iRot[j] + 32) & 31);          // ror32 within the row
}

// clmul column of every fold bit: c[L][q][bit] = the lane's 32 syndrome bits toggled by fold bit `bit` of qword q
struct Columns {
  uint32_t c[4][2][64];
  Columns() {
    for (int L = 0; L < 4; ++L)
      for (int q = 0; q < 2; ++q)
        for (int bit = 0; bit < 64; ++bit) {
          const __m128i P = _mm_clmulepi64_si128(_mm_set_epi64x(0, (long long)(1ull << bit)),
                                                 _mm_set_epi64x(0, (long long)kF4iKey[2 * L + q]), 0x00);
          alignas(16) uint8_t pb[16];
          _mm_store_si128((__m128i*)pb, P);
          uint32_t col = 0;
          for (int r = 0; r < 4; ++r) col |= (uint32_t)pb[kF4iWinByte + r] << (8 * r);
          c[L][q][bit] = col;
        }
  }
};
const Columns& columns() {
  static const Columns c;
  return c;
}

// x with XOR_k x_k col[k] = t; false when t is outside the span. Basis of reduced columns, each with the set of
// original columns it is made of (n <= 512 zero codes per lane).
bool solve_gf2(const uint32_t* col, int n, uint32_t t, uint64_t x[8]) {
  uint32_t basis[32] = {0};
  uint64_t comb[32][8];
  for (int k = 0; k < n; ++k) {
    uint32_t v = col[k];
    uint64_t cm[8] = {0};
    cm[k >> 6] = 1ull << (k & 63);
    while (v) {
      const int hb = 31 - __builtin_clz(v);
      if (!basis[hb]) {
        basis[hb] = v;
        memcpy(comb[hb], cm, sizeof cm);
        break;
      }
      v ^= basis[hb];
      for (int i = 0; i < 8; ++i) cm[i] ^= comb[hb][i];
    }
  }
  memset(x, 0, 8 * sizeof(uint64_t));
  while (t) {
    const int hb = 31 - __builtin_clz(t);
    if (!basis[hb]) return false;
    t ^= basis[hb];
    for (int i = 0; i < 8; ++i) x[i] ^= comb[hb][i];
  }
  return true;
}

inline uint8_t src_code(const uint8_t* codes, int64_t K, int64_t r, int64_t k) {
  const uint8_t b = codes[r * (K / 2) + k / 2];
  return k & 1 ? b >> 4 : b & 15;
}

}  // namespace

void f4i_syndrome_ref(const uint8_t* chunk, uint8_t S[16]) {
  for (int L = 0; L < 4; ++L) {
    uint64_t X[2] = {0, 0};  // row pairs (4L + 2q, 4L + 2q + 1)
    for (int q = 0; q < 2; ++q)
      for (int v = 0; v < 16; ++v) {
        uint64_t w;
        memcpy(&w, chunk + v * 64 + (4 * L + 2 * q) * 4, 8);
        const int b = v >> 2, j = v & 3, s = kF4iRot[j];
        if (j == 0) X[q] ^= w;
        else if (f4i_ms(b, j)) X[q] ^= (w >> s) | (w << (64 - s));
        else {
          const uint64_t lo = (uint32_t)w, hi = w >> 32;
          X[q] ^= ((lo >> s) | (lo << (32 - s))) & 0xffffffffull;
          X[q] ^= (((hi >> s) | (hi << (32 - s))) & 0xffffffffull) << 32;
        }
      }
    const __m128i lane = _mm_set_epi64x((long long)X[1], (long long)X[0]);
    const __m128i k = _mm_set_epi64x((long long)kF4iKey[2 * L + 1], (long long)kF4iKey[2 * L]);
    const __m128i P = _mm_xor_si128(_mm_clmulepi64_si128(lane, k, 0x00), _mm_clmulepi64_si128(lane, k, 0x11));
    alignas(16) uint8_t pb[16];
    _mm_store_si128((__m128i*)pb, P);
    for (int r = 0; r < 4; ++r) S[4 * L + r] = pb[kF4iWinByte + r];
  }
}

std::vector<uint8_t> pack_f4i(const uint8_t* codes, const uint8_t* scales, int64_t N, int64_t K, F4iStats* st) {
  ZoneScoped;
  XENO_CHECK(K % 32 == 0, "F4I: K {} is not a multiple of 32", K);
  const int64_t Np = round_up<int64_t>(N, kPanel), Kp = round_up<int64_t>(K, kChunk);
  const int np = (int)(Np / kPanel), nch = (int)(Kp / kChunk), nb = (int)(K / 32);
  XENO_CHECK(nch < 4096, "F4I: K {} too large", K);
  const size_t pb = 1024 * (size_t)nch;
  const Columns& C = columns();
  F4iStats s;
  std::vector<uint8_t> out(pb * np + kF4iPanelEntry * np);  // panels, panel table; records appended
  // a block counts for the span only if it has a non-zero code
  auto live = [&](int64_t r, int blk) {
    for (int k = 0; k < 32; ++k)
      if (src_code(codes, K, r, (int64_t)blk * 32 + k) & 7) return true;
    return false;
  };
  std::vector<uint8_t> live_b((size_t)kPanel * nb), rec;
  std::vector<uint16_t> ent;
  for (int p = 0; p < np; ++p) {
    uint8_t* pan = out.data() + pb * (size_t)p;
    int lo = 255, hi = 0;
    for (int r = 0; r < kPanel; ++r)
      for (int blk = 0; blk < nb; ++blk) {
        const int64_t row = (int64_t)p * kPanel + r;
        const bool l = row < N && live(row, blk);
        live_b[(size_t)r * nb + blk] = l;
        if (l) lo = std::min<int>(lo, scales[row * nb + blk]), hi = std::max<int>(hi, scales[row * nb + blk]);
      }
    if (lo > hi) lo = hi = 127;
    const bool wide = hi - lo > 3;
    ++s.panels, s.wide += wide;
    rec.clear(), ent.clear();
    if (wide) {  // plain e8m0 lines, as F4
      lo = 127;
      rec.assign(64 * (size_t)nch, 127);
      for (int c = 0; c < nch; ++c)
        for (int b = 0; b < 4; ++b)
          for (int r = 0; r < kPanel; ++r) {
            const int64_t row = (int64_t)p * kPanel + r;
            const int blk = c * 4 + b;
            if (row < N && blk < nb) rec[64 * (size_t)c + 16 * b + r] = scales[row * nb + blk];
          }
    }
    for (int c = 0; c < nch; ++c) {
      uint8_t* ch = pan + 1024 * (size_t)c;
      // codes in the F4 chunk layout, every zero code +0
      for (int b = 0; b < 4; ++b)
        for (int j = 0; j < 4; ++j)
          for (int r = 0; r < kPanel; ++r) {
            const int64_t row = (int64_t)p * kPanel + r;
            for (int q = 0; q < 4; ++q) {
              const int64_t k = (int64_t)c * 128 + b * 32 + j * 8 + q;
              uint8_t l = 0, h = 0;
              if (row < N && k < K) l = src_code(codes, K, row, k);
              if (row < N && k + 4 < K) h = src_code(codes, K, row, k + 4);
              if ((l & 7) == 0) l = 0;
              if ((h & 7) == 0) h = 0;
              ch[(b * 4 + j) * 64 + 4 * r + q] = (uint8_t)(l | h << 4);
            }
          }
      if (wide) continue;
      uint8_t target[16];
      for (int r = 0; r < kPanel; ++r) {
        uint8_t t = 0;
        for (int b = 0; b < 4; ++b) {
          const int blk = c * 4 + b;
          if (blk < nb && live_b[(size_t)r * nb + blk]) t |= (uint8_t)((scales[((int64_t)p * kPanel + r) * nb + blk] - lo) << (2 * b));
        }
        target[r] = t;
      }
      uint8_t S0[16];
      f4i_syndrome_ref(ch, S0);
      unsigned esc = 0;
      for (int L = 0; L < 4; ++L) {
        uint32_t col[512];
        uint16_t where[512];  // byte offset in the chunk << 1 | hi nibble
        int nz = 0;
        for (int r = 0; r < 4; ++r)
          for (int v = 0; v < 16; ++v)
            for (int n = 0; n < 8; ++n) {
              const int off = v * 64 + (4 * L + r) * 4 + n / 2;
              if (((ch[off] >> (4 * (n & 1))) & 15) == 0) {
                col[nz] = C.c[L][r >> 1][fold_pos(v >> 2, v & 3, n, r & 1)];
                where[nz++] = (uint16_t)(off << 1 | (n & 1));
              }
            }
        uint32_t t = 0;
        for (int r = 0; r < 4; ++r) t |= (uint32_t)(S0[4 * L + r] ^ target[4 * L + r]) << (8 * r);
        uint64_t x[8];
        ++s.lanes;
        if (solve_gf2(col, nz, t, x)) {
          for (int k = 0; k < nz; ++k)
            if (x[k >> 6] >> (k & 63) & 1) ch[where[k] >> 1] |= (uint8_t)(8 << (4 * (where[k] & 1)));
        } else {
          esc |= 1u << L;
          ++s.escaped;
          for (int r = 0; r < 4; ++r) rec.push_back(target[4 * L + r]);
        }
      }
      if (esc) ent.push_back((uint16_t)(c | esc << 12));
      uint8_t S[16];
      f4i_syndrome_ref(ch, S);
      for (int r = 0; r < kPanel; ++r)
        XENO_CHECK((esc >> (r / 4) & 1) || S[r] == target[r], "F4I encoder: syndrome mismatch");
    }
    // panel table entry, record = entries then escape bytes (wide: scale lines)
    const size_t meta0 = pb * np, off = out.size() - meta0;
    XENO_CHECK(off <= UINT32_MAX && ent.size() <= UINT16_MAX, "F4I: metadata too large");
    uint8_t* e = out.data() + meta0 + kF4iPanelEntry * p;
    const uint32_t o32 = (uint32_t)off;
    const uint16_t n16 = (uint16_t)ent.size();
    memcpy(e, &o32, 4), e[4] = (uint8_t)lo, e[5] = wide ? kF4iWide : 0, memcpy(e + 6, &n16, 2);
    const size_t at = out.size();
    out.resize(at + 2 * ent.size() + rec.size());
    if (!ent.empty()) memcpy(out.data() + at, ent.data(), 2 * ent.size());
    if (!rec.empty()) memcpy(out.data() + at + 2 * ent.size(), rec.data(), rec.size());
  }
  if (st) *st = s;
  return out;
}

void f4i_to_mxfp4(const PackedMat& m, uint8_t* codes, uint8_t* scales) {
  XENO_CHECK(m.fmt == WFmt::F4I, "f4i_to_mxfp4: {}", wfmt_name(m.fmt));
  const int nch = m.nchunks(), nb = (int)(m.K / 32);
  const uint8_t* meta = m.aux_data();
  for (int p = 0; p < m.npanels(); ++p) {
    const uint8_t* pan = m.panel(p);
    F4iPanel pc;
    pc.init(meta, p, 0);
    for (int c = 0; c < nch; ++c) {
      const uint8_t* ch = pan + 1024 * (size_t)c;
      uint8_t S[16];
      f4i_syndrome_ref(ch, S);
      if (c == pc.next_c) {
        const uint8_t* sd = pc.side;
        for (int L = 0; L < 4; ++L)
          if (pc.mask >> L & 1)
            for (int r = 0; r < 4; ++r) S[4 * L + r] = *sd++;
        pc.skip();
      }
      for (int r = 0; r < kPanel; ++r) {
        const int64_t row = (int64_t)p * kPanel + r;
        if (row >= m.N) continue;
        for (int b = 0; b < 4; ++b) {
          const int blk = c * 4 + b;
          if (blk >= nb) continue;
          scales[row * nb + blk] = pc.wide ? pc.scales(c)[16 * b + r] : (uint8_t)(pc.base + ((S[r] >> (2 * b)) & 3));
          for (int j = 0; j < 4; ++j)
            for (int q = 0; q < 4; ++q) {
              const uint8_t byte = ch[(b * 4 + j) * 64 + 4 * r + q];
              const int64_t k = (int64_t)blk * 32 + j * 8 + q;
              uint8_t* d = codes + row * (m.K / 2);
              d[k / 2] = (uint8_t)(k & 1 ? (d[k / 2] & 15) | (byte & 15) << 4 : (d[k / 2] & 0xf0) | (byte & 15));
              const int64_t k4 = k + 4;
              d[k4 / 2] = (uint8_t)(k4 & 1 ? (d[k4 / 2] & 15) | (byte & 0xf0) : (d[k4 / 2] & 0xf0) | byte >> 4);
            }
        }
      }
    }
  }
}

std::vector<uint8_t> f4i_to_f4(const PackedMat& m) {
  ZoneScoped;
  std::vector<uint8_t> codes((size_t)m.N * m.K / 2), sc((size_t)m.N * m.K / 32), out(packed_bytes(WFmt::F4, m.N, m.K));
  f4i_to_mxfp4(m, codes.data(), sc.data());
  pack_f4(out.data(), codes.data(), sc.data(), m.N, m.K);
  return out;
}

void f4_to_mxfp4(const PackedMat& m, uint8_t* codes, uint8_t* scales) {
  XENO_CHECK(m.fmt == WFmt::F4, "f4_to_mxfp4: {}", wfmt_name(m.fmt));
  const int nch = m.nchunks(), nb = (int)(m.K / 32);
  const size_t cb = wfmt_chunk_bytes(WFmt::F4);
  for (int p = 0; p < m.npanels(); ++p)
    for (int c = 0; c < nch; ++c) {
      const uint8_t* ch = m.panel(p) + cb * c;
      for (int r = 0; r < kPanel; ++r) {
        const int64_t row = (int64_t)p * kPanel + r;
        if (row >= m.N) continue;
        for (int b = 0; b < 4; ++b) {
          const int blk = c * 4 + b;
          if (blk >= nb) continue;
          scales[row * nb + blk] = ch[16 * 64 + b * 16 + r];
          uint8_t* d = codes + row * (m.K / 2) + (int64_t)blk * 16;
          for (int j = 0; j < 4; ++j)
            for (int q = 0; q < 4; ++q) {
              const uint8_t byte = ch[(b * 4 + j) * 64 + 4 * r + q];
              const int k = j * 8 + q;  // k and k + 4 within the block (q < 4: k is even iff q is even)
              d[k / 2] = (uint8_t)(k & 1 ? (d[k / 2] & 15) | (byte & 15) << 4 : (d[k / 2] & 0xf0) | (byte & 15));
              d[(k + 4) / 2] = (uint8_t)(k & 1 ? (d[(k + 4) / 2] & 15) | (byte & 0xf0) : (d[(k + 4) / 2] & 0xf0) | byte >> 4);
            }
        }
      }
    }
}

}  // namespace xeno
