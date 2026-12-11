// CEEPUQ (ceepuq.h): the scalar tile decoder, state codebooks, basis transforms, table loading, record
// slicing and the reference matrix decode the SIMD kernels (ceepuq_gemv.h) are tested against.
#include "kernels/cpu/ceepuq.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>

#include "core/check.h"
#include "core/common.h"
#include "core/trace.h"
#include "kernels/cpu/ops.h"

namespace xeno::ceepuq {

namespace {
uint8_t gf_mul(uint8_t a, uint8_t b) {
  uint8_t r = 0;
  while (b) {
    if (b & 1) r ^= a;
    a = (uint8_t)((a << 1) ^ ((a & 0x80) ? 0x1B : 0));
    b >>= 1;
  }
  return r;
}
}  // namespace

uint8_t gf256_mul(uint8_t a, uint8_t b) { return gf_mul(a, b); }

namespace {
// 64 KB product table (decode_tile)
const uint8_t* gf_table() {
  static const std::vector<uint8_t> t = [] {
    std::vector<uint8_t> v(1 << 16);
    for (int a = 0; a < 256; ++a)
      for (int b = 0; b < 256; ++b) v[a << 8 | b] = gf_mul((uint8_t)a, (uint8_t)b);
    return v;
  }();
  return t.data();
}
// reverse the order of the 8/g g-bit groups of a byte
inline uint32_t rev_groups(uint32_t x, int g) {
  uint32_t o = 0;
  for (int i = 0; i < 8 / g; ++i) o |= ((x >> (g * i)) & ((1u << g) - 1)) << (8 - g * (i + 1));
  return o;
}
// K = 3 label ↔ plane windows (newest-low): see ceepuq.h
inline uint32_t label3(uint32_t A, uint32_t B) {
  return (A & 3) | (B & 1) << 2 | ((A >> 2) & 15) << 3 | ((B >> 1) & 63) << 7 | (A >> 6) << 13 | (B >> 7) << 15;
}
inline void unlabel3(uint32_t s, uint32_t& A, uint32_t& B) {
  A = (s & 3) | ((s >> 3) & 15) << 2 | ((s >> 13) & 3) << 6;
  B = ((s >> 2) & 1) | ((s >> 7) & 63) << 1 | ((s >> 15) & 1) << 7;
}
}  // namespace

uint32_t product_byte(uint32_t s, int K) {
  uint32_t lo, hi;
  if (K == 3) {
    uint32_t A, B;
    unlabel3(s, A, B);
    lo = rev_groups(A, 2), hi = rev_groups(B, 1);
  } else {  // the stream window = the label with its K-bit groups reversed (16-bit)
    uint32_t w = 0;
    for (int g = 0; g < kL / K; ++g) w |= ((s >> (K * g)) & ((1u << K) - 1)) << (kL - K * (g + 1));
    lo = w & 255, hi = (w >> 8) & 255;
  }
  return gf_mul((uint8_t)lo, (uint8_t)hi);
}

std::vector<int16_t> state_codebook(const int8_t* table, int K, bool s256) {
  std::vector<int16_t> cb(1 << kL);
  for (uint32_t s = 0; s < (1u << kL); ++s) cb[s] = (int16_t)code_value(table, K, s256, product_byte(s, K));
  return cb;
}

void pack_symbols(const uint16_t* states, int K, uint32_t* words) {
  memset(words, 0, K * 8 * 4);
  if (K == 3) {  // words 0..15: the 2-bit plane, 16..23: the 1-bit plane
    for (int t = 0; t < kT; ++t) {
      words[t >> 4] |= (uint32_t)(states[t] & 3) << (2 * (t & 15));
      words[16 + (t >> 5)] |= (uint32_t)((states[t] >> 2) & 1) << (t & 31);
    }
    return;
  }
  const uint32_t m = (1u << K) - 1;
  for (int t = 0; t < kT; ++t) {
    const uint32_t b = states[t] & m;
    const int bit = t * K;
    words[bit >> 5] |= b << (bit & 31);
    if ((bit & 31) + K > 32) words[(bit >> 5) + 1] |= b >> (32 - (bit & 31));
  }
}

void unpack_states(const uint32_t* words, int K, uint16_t* states, const uint32_t* prev) {
  if (!prev) prev = words;
  if (K == 3) {
    auto a = [&](const uint32_t* w, int t) { return (w[t >> 4] >> (2 * (t & 15))) & 3; };
    auto b = [&](const uint32_t* w, int t) { return (w[16 + (t >> 5)] >> (t & 31)) & 1; };
    uint32_t A = 0, B = 0;
    for (int t = kT - 8; t < kT; ++t) A = ((A << 2) | a(prev, t)) & 255, B = ((B << 1) | b(prev, t)) & 255;
    for (int t = 0; t < kT; ++t) {
      A = ((A << 2) | a(words, t)) & 255, B = ((B << 1) | b(words, t)) & 255;
      states[t] = (uint16_t)label3(A, B);
    }
    return;
  }
  const uint32_t m = (1u << K) - 1;
  auto sym = [&](const uint32_t* ws, int t) {
    const int bit = t * K;
    uint64_t w = ws[bit >> 5];
    if ((bit >> 5) + 1 < K * 8) w |= (uint64_t)ws[(bit >> 5) + 1] << 32;
    return (uint32_t)(w >> (bit & 31)) & m;
  };
  uint32_t s = 0;
  const int warm = kL / K;  // symbols that fill the window (the ring predecessor's last ones)
  for (int t = kT - warm; t < kT; ++t) s = (s << K) | sym(prev, t);
  for (int t = 0; t < kT; ++t) {
    s = (s << K) | sym(words, t);
    states[t] = (uint16_t)(s & 0xFFFF);
  }
}

void decode_tile(const uint8_t* tile, int K, const int8_t* table, int16_t* codes, const uint8_t* prev, bool s256) {
  if (!prev) prev = tile;
  const uint8_t* G = gf_table();
  // each stream with the ring predecessor's last bytes prepended and zero slack: the window ending at stream bit e
  // starts at bit e of the padded copy
  uint8_t buf[2 + 128 + 8] = {}, buf1[1 + 32 + 8] = {};
  auto ld32 = [](const uint8_t* p) { uint32_t v; memcpy(&v, p, 4); return v; };
  if (K == 3) {
    buf[0] = prev[63];
    memcpy(buf + 1, tile, 64);
    buf1[0] = prev[64 + 31];
    memcpy(buf1 + 1, tile + 64, 32);
    for (int t = 0; t < kT; ++t) {
      const int ea = 2 * t + 2, eb = t + 1;
      const uint32_t A = (ld32(buf + (ea >> 3)) >> (ea & 7)) & 255, B = (ld32(buf1 + (eb >> 3)) >> (eb & 7)) & 255;
      codes[t] = (int16_t)code_value(table, K, s256, G[A << 8 | B]);
    }
    return;
  }
  const int nb = K * 32;
  buf[0] = prev[nb - 2], buf[1] = prev[nb - 1];
  memcpy(buf + 2, tile, nb);
  for (int t = 0; t < kT; ++t) {
    const int e = (t + 1) * K;
    const uint32_t w = (ld32(buf + (e >> 3)) >> (e & 7)) & 0xFFFF;
    codes[t] = (int16_t)code_value(table, K, s256, G[(w & 255) << 8 | (w >> 8)]);
  }
}

void basis_signs(uint64_t seed, int layer, int side, int n, float* s) {
  for (int i = 0; i < n; ++i) {
    uint64_t z = seed ^ ((uint64_t)layer << 40) ^ ((uint64_t)side << 32) ^ (uint64_t)i;
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    s[i] = (z & 1) ? -1.f : 1.f;
  }
}

static const float kHs = 0.08838834764831845f;  // 1 / sqrt(128)

void rot_cols(float* W, int64_t N, int64_t K, const float* s) {
  for (int64_t r = 0; r < N; ++r)
    for (int64_t b = 0; b < K; b += kBlk) {
      float* v = W + r * K + b;
      for (int i = 0; i < kBlk; ++i) v[i] *= s[b + i];
      hadamard(v, kBlk, kHs);
    }
}
void unrot_cols(float* W, int64_t N, int64_t K, const float* s) {
  for (int64_t r = 0; r < N; ++r)
    for (int64_t b = 0; b < K; b += kBlk) {
      float* v = W + r * K + b;
      hadamard(v, kBlk, kHs);
      for (int i = 0; i < kBlk; ++i) v[i] *= s[b + i];
    }
}
// rows: 128-row panels, 16 columns at a time through a transposed scratch
template <bool inverse>
static void rows_impl(float* W, int64_t N, int64_t K, const float* s) {
  float t[16][kBlk];
  for (int64_t b = 0; b < N; b += kBlk)
    for (int64_t c = 0; c < K; c += 16) {
      for (int i = 0; i < kBlk; ++i)
        for (int j = 0; j < 16; ++j) t[j][i] = W[(b + i) * K + c + j] * (inverse ? 1.f : s[b + i]);
      for (int j = 0; j < 16; ++j) hadamard(t[j], kBlk, kHs);
      for (int i = 0; i < kBlk; ++i)
        for (int j = 0; j < 16; ++j) W[(b + i) * K + c + j] = t[j][i] * (inverse ? s[b + i] : 1.f);
    }
}
void rot_rows(float* W, int64_t N, int64_t K, const float* s) { rows_impl<false>(W, N, K, s); }
void unrot_rows(float* W, int64_t N, int64_t K, const float* s) { rows_impl<true>(W, N, K, s); }

void Tables::load(const std::string& path) {
  ZoneScoped;
  FILE* f = fopen(path.c_str(), "rb");
  XENO_CHECK(f, "cannot open tables {}", path);
  int32_t hdr[2];
  while (fread(hdr, 4, 2, f) == 2) {
    const int K = hdr[0] & 0xff;
    const bool sum = hdr[0] & kTabS256;
    XENO_CHECK(K >= kMinK && K <= kMaxK && hdr[1] == table_size(K) && (hdr[0] & ~(0xff | kTabS256)) == 0 &&
                   (!sum || K == 3),
               "{}: not v3 / s256 tables (K word {:#x}, {} entries)", path, hdr[0], hdr[1]);
    if (K == 3) s256 = sum;
    XENO_CHECK(fread(&scale[K], 4, 1, f) == 1, "{}: truncated", path);
    table[K].resize(hdr[1]);
    XENO_CHECK(fread(table[K].data(), 1, hdr[1], f) == (size_t)hdr[1], "{}: truncated", path);
  }
  fclose(f);
  for (int K = kMinK; K <= kMaxK; ++K) {
    XENO_CHECK(!table[K].empty(), "tables {}: K={} missing", path, K);
    cb[K] = state_codebook(table[K].data(), K, s256);
  }
  XENO_CHECK(!s256 || (scale[3] * 4 == scale[2] && scale[4] == scale[2]), "tables {}: s256 needs scale[3] = scale[2] / 4",
             path);
}

size_t mat_record_bytes(int N, int Kd, const uint8_t* kmap, int ph) {
  // ph = 0, N a multiple of 128: 8×8 tiles × 32·K B = 1024·K2 per region
  return mat_header_bytes(N, Kd, ph) + strip_offset(kmap, Kd / kBlk, ph, N / 16) + kRecTail;
}

size_t slice_record(const uint8_t* rec, int rt0, int rt1, uint8_t* out) {
  MatHeader mh;
  memcpy(&mh, rec, sizeof(mh));
  const int N = mh.N, Kd = mh.Kd, ncb = Kd / kBlk, ph = mat_phase(mh.flags), nrt = N / 16;
  const bool paired = mh.flags & kMatPaired;
  XENO_CHECK(N % 16 == 0 && 0 <= rt0 && rt0 < rt1 && rt1 <= nrt, "slice_record: strips [{}, {}) of {}", rt0, rt1, nrt);
  XENO_CHECK(!paired || ((rt0 + ph) % 2 == 0 && ((rt1 + ph) % 2 == 0 || rt1 == nrt)),
             "slice_record: strips [{}, {}) (phase {}) split a ring pair of a paired record", rt0, rt1, ph);
  const int g0 = rt0 + ph, ph2 = g0 & 7, n = rt1 - rt0, kr0 = g0 >> 3, nkr = mat_kmap_rows(16 * n, ph2);
  const uint8_t* kmap = rec + sizeof(MatHeader);
  const uint16_t* rs = (const uint16_t*)(kmap + (size_t)mat_kmap_rows(N, ph) * ncb);
  const uint16_t* cs = rs + N;
  const uint8_t* tiles = rec + mat_header_bytes(N, Kd, ph);
  const size_t t0 = strip_offset(kmap, ncb, ph, rt0), t1 = strip_offset(kmap, ncb, ph, rt1);
  const size_t hb = mat_header_bytes(16 * n, Kd, ph2), bytes = hb + (t1 - t0) + kRecTail;
  if (!out) return bytes;
  memset(out, 0, hb);
  MatHeader sh = mh;
  sh.N = 16 * n;
  sh.flags = (uint16_t)((mh.flags & ~(7u << kMatPhaseShift)) | (unsigned)ph2 << kMatPhaseShift);
  memcpy(out, &sh, sizeof(sh));
  uint8_t* km = out + sizeof(MatHeader);
  memcpy(km, kmap + (size_t)kr0 * ncb, (size_t)nkr * ncb);
  uint16_t* rs2 = (uint16_t*)(km + (size_t)nkr * ncb);
  memcpy(rs2, rs + 16 * rt0, 2 * (size_t)(16 * n));
  memcpy(rs2 + 16 * n, cs, 2 * (size_t)ncb);
  memcpy(out + hb, tiles + t0, t1 - t0);
  memset(out + hb + (t1 - t0), 0, kRecTail);
  return bytes;
}

void pair_tile_get(const uint8_t* blob, int K2, int rt, int ct, uint8_t* tile) {
  int a, b;
  pair_tile_off(K2, rt, ct, a, b);
  const int K = tile_K(K2, rt, ct);
  if (K == 3) memcpy(tile, blob + a, 64), memcpy(tile + 64, blob + b, 32);
  else memcpy(tile, blob + a, tile_bytes(K));
}
void pair_tile_put(uint8_t* blob, int K2, int rt, int ct, const uint8_t* tile) {
  int a, b;
  pair_tile_off(K2, rt, ct, a, b);
  const int K = tile_K(K2, rt, ct);
  if (K == 3) memcpy(blob + a, tile, 64), memcpy(blob + b, tile + 64, 32);
  else memcpy(blob + a, tile, tile_bytes(K));
}

size_t decode_matrix(const uint8_t* rec, const Tables& tb, float* Wrot) {
  MatHeader mh;
  memcpy(&mh, rec, sizeof(mh));
  // ph: row phase (a node slice, slice_record); strip rt is strip g = rt + ph of the region grid
  const int N = mh.N, Kd = mh.Kd, ncb = Kd / kBlk, nrt = N / 16, ph = mat_phase(mh.flags);
  const bool paired = mh.flags & kMatPaired;
  XENO_CHECK(N % 16 == 0 && (!paired || ph % 2 == 0), "CEEPUQ record: N {}, phase {}", N, ph);
  const uint8_t* kmap = rec + sizeof(MatHeader);
  const uint16_t* rs = (const uint16_t*)(kmap + (size_t)mat_kmap_rows(N, ph) * ncb);
  const uint16_t* cs = rs + N;
  const uint8_t* tiles = rec + mat_header_bytes(N, Kd, ph);
  std::vector<float> rsf(N), csf(ncb);
  for (int i = 0; i < N; ++i) rsf[i] = fp16_to_f32(rs[i]);
  for (int i = 0; i < ncb; ++i) csf[i] = fp16_to_f32(cs[i]);
  int16_t codes[kT];
  uint8_t own[128], prev[128];
  const int ns = paired ? 2 : 1;  // strips per unit: a paired record's pair blobs hold both strips' tiles
  for (int rt = 0; rt < nrt; rt += ns)
    for (int ct = 0; ct < Kd / 16; ++ct) {
      const uint8_t K2 = kmap[((rt + ph) / 8) * ncb + ct / 8];
      for (int r = rt; r < rt + ns && r < nrt; ++r) {
        const int g = r + ph, K = tile_K(K2, g, ct);
        if (paired) {
          pair_tile_get(tiles, K2, g, ct, own);
          const int pg = ring_partner(true, K2, g, nrt + ph);
          if (pg != g) pair_tile_get(tiles, K2, pg, ct, prev);
          decode_tile(own, K, tb.table[K].data(), codes, pg != g ? prev : nullptr, tb.s256);
        } else {
          decode_tile(tiles, K, tb.table[K].data(), codes, nullptr, tb.s256);
        }
        const float cscale = tb.scale[K] * csf[ct / 8];
        for (int t = 0; t < kT; ++t) {
          int y, c;
          seq_rc(K, t, y, c);
          Wrot[(size_t)(r * 16 + y) * Kd + ct * 16 + c] = (float)codes[t] * (cscale * rsf[r * 16 + y]);
        }
      }
      tiles += paired ? 32 * (size_t)K2 : tile_bytes(tile_K(K2, rt + ph, ct));
    }
  return (size_t)(tiles - rec) + kRecTail;
}

void decode_expert_matrix(const uint8_t* file, const Tables& tb, int e, int which, float* out) {
  LayerHeader lh;
  memcpy(&lh, file, sizeof(lh));
  XENO_CHECK(!memcmp(lh.magic, kLayerMagic, 4) && (lh.version == 3 || lh.version == kVersion),
             "not a CEEPUQ v3 / v{} layer file (version {})", kVersion, lh.version);
  const uint64_t* offs = (const uint64_t*)(file + sizeof(LayerHeader));
  XENO_CHECK(offs[(size_t)e * 3] != 0, "expert {} has no CEEPUQ record (an expert kept exact)", e);
  const uint16_t* perm = (const uint16_t*)(file + offs[(size_t)e * 3] - 2 * (size_t)lh.I);
  const uint8_t* rec = file + offs[(size_t)e * 3 + which];
  MatHeader mh;
  memcpy(&mh, rec, sizeof(mh));
  std::vector<float> sh(lh.D), si(lh.I), W((size_t)mh.N * mh.Kd);
  basis_signs(lh.seed, lh.layer, 0, lh.D, sh.data());
  basis_signs(lh.seed, lh.layer, 1, lh.I, si.data());
  decode_matrix(rec, tb, W.data());
  if (which < 2) {  // I × D, rows in P_e order
    unrot_cols(W.data(), mh.N, mh.Kd, sh.data());
    unrot_rows(W.data(), mh.N, mh.Kd, si.data());
    for (int j = 0; j < mh.N; ++j) memcpy(out + (size_t)perm[j] * mh.Kd, &W[(size_t)j * mh.Kd], (size_t)mh.Kd * 4);
  } else {  // D × I, cols in P_e order
    unrot_cols(W.data(), mh.N, mh.Kd, si.data());
    unrot_rows(W.data(), mh.N, mh.Kd, sh.data());
    for (int r = 0; r < mh.N; ++r)
      for (int j = 0; j < mh.Kd; ++j) out[(size_t)r * mh.Kd + perm[j]] = W[(size_t)r * mh.Kd + j];
  }
}

// M_t[p] = min_j V_t[p + (j << (L-K))], V_t[s] = M_{t-1}[pred_state(s)] + (cb[s] - x_t)^2, j ascending, strict <.
static double viterbi_pass(const float* x, const int16_t* cb, int K, int init_p, int force_end, uint16_t* states,
                           int* s_best, int T) {
  const int NP = 1 << (kL - K), NJ = 1 << K;
  std::vector<float> M(NP), Mn(NP);
  std::vector<uint8_t> J((size_t)T * NP);
  for (int p = 0; p < NP; ++p) M[p] = init_p < 0 || p == init_p ? 0.f : 1e30f;
  for (int t = 0; t < T; ++t) {
    const float xt = x[t];
    for (int p = 0; p < NP; ++p) {
      float best = 0;
      int bj = 0;
      for (int j = 0; j < NJ; ++j) {
        const int s = p + (j << (kL - K));
        const float d = (float)cb[s] - xt;
        const float e = std::fma(d, d, M[pred_state(s, K)]);
        if (j == 0 || e < best) best = e, bj = j;
      }
      Mn[p] = best;
      J[(size_t)t * NP + p] = (uint8_t)bj;
    }
    std::swap(M, Mn);
  }
  int s;
  if (force_end >= 0) {
    s = force_end;
  } else {
    int bp = 0;
    for (int p = 1; p < NP; ++p)
      if (M[p] < M[bp]) bp = p;
    s = bp + (J[(size_t)(T - 1) * NP + bp] << (kL - K));
  }
  *s_best = s;
  double err = 0;
  for (int t = T - 1; t >= 0; --t) {
    states[t] = (uint16_t)s;
    const double d = (double)cb[s] - x[t];
    err += d * d;
    const int p = (int)pred_state(s, K);
    if (t) s = p + (J[(size_t)(t - 1) * NP + p] << (kL - K));
  }
  return err;
}

double viterbi_ref(const float* x, const int16_t* cb, int K, bool tailbite, uint16_t* states, int T) {
  int s;
  if (!tailbite) return viterbi_pass(x, cb, K, -1, -1, states, &s, T);
  // pass 1 on the ring rotated by T/2: the free path's state at rotated step T/2 - 1 (original T - 1) is the junction
  std::vector<float> xr(T);
  for (int t = 0; t < T; ++t) xr[t] = x[(t + T / 2) & (T - 1)];
  viterbi_pass(xr.data(), cb, K, -1, -1, states, &s, T);
  s = states[T / 2 - 1];
  return viterbi_pass(x, cb, K, s & ((1 << (kL - K)) - 1), s, states, &s, T);
}

}  // namespace xeno::ceepuq
