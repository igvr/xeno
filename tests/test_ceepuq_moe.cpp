// CEEPUQ experts in the engine's CPU MoE (model/moe_cpu.h). A synthetic CEEPUQ layer (random region rates K2 = 4..8
// per 128 × 128 region, random tile bytes: every bit pattern is a valid trellis code; random row / column scales and
// P_e permutations, paired and unpaired records, v4 and s256 tables) is cut into node slices with the engine's
// placement (ceepuq_expert_strips: w1 / w3 at ring pairs, each expert's own byte-balanced cuts, so the slices carry row
// phases and the experts' row splits differ; w2 on the canonical split), plus an exact F32 shared expert (a mixed
// layer: the pack path and the CEEPUQ path in one call). It runs through moe_cpu_ceepuq_x / moe_cpu_up /
// moe_cpu_prep_h / moe_cpu_down on a real ThreadPool, for T = 1, 4, 8 (decode) and a prefill chunk whose hot expert
// exceeds one GEMM call's metadata table (the token chunking). Checks:
//  1. x' (ceepuq_x) == H·(s_h ∘ x) within half a quantisation step (double reference);
//  2. the CEEPUQ experts' g' / u' rows (g_h / g_u) == W1' / W3' · x'_int8 (the full records decoded in the rotated
//     basis, double sums over the engine's own int8 activations): the slicing, phases, gathers and kernels, to fp32
//     rounding;
//  3. the rotated down output y' (ceepuq_y) == Σ_e W2' · h'_int8 over the node's rows (the engine's own h'): prep_h's
//     un-rotation / swiglu / rotation / expert-major layout and the down kernels, to fp32 rounding;
//  4. the output g_out vs a double reference in the natural basis (ceepuq::decode_expert_matrix, the clamped swiglu,
//     the routing weights, the shared expert): |Δ| / |ref| < 3 %. That is the int8 activations' share only: one scale
//     per (token, 128-block) gives a step of amax / 127 ≈ 0.022 σ for a Gaussian block, rms error 0.64 % per
//     quantised vector; x' and h' both quantised → ~1 % expected;
//  5. token 0's output row is bit-identical for T = 1, 4, 8 (a token's result must not depend on the step size: gemv.h
//     kDecodeMaxT);
//  6. AMX == AVX-512 VNNI GEMMs, bit for bit, at every T (hosts with AMX-INT8; elsewhere under Intel SDE -spr);
//  7. DDR-tier CEEPUQ experts (ColLinear::ddr on the odd experts: model/ceepuq_place.h), on both GEMM paths: checks 1-4
//     again, and the output bit-identical to the same run without the tier (only the byte split's weights change);
//  8. h' prepared once for all nodes (MoeCpuArgs::ceepuq_hn, several nodes): the prefill output bit-identical to h'
//     prepared per node.
// Needs AVX-512 VBMI / GFNI (Zen 4, SPR); the node slices and phases need several nodes:
//   build/tests/test_ceepuq_moe [--threads N --nodes LIST]      ends with "test_ceepuq_moe: PASS"
//   sde64 -spr -- build/tests/test_ceepuq_moe                   (hosts without AMX: + the AMX path)
#include <fmt/format.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "core/common.h"
#include "kernels/cpu/ceepuq.h"
#include "kernels/cpu/ceepuq_gemv.h"
#include "kernels/cpu/ceepuq_moe.h"
#include "kernels/cpu/gemm_amx.h"
#include "model/moe_cpu.h"
#include "platform/numa.h"
#include "platform/threadpool.h"
#include "test_flags.h"

using namespace xeno;

namespace {

int g_fail = 0;
void fail(const char* what, double a, double b) {
  if (g_fail++ < 30) fmt::print("FAIL {} ({:g}, {:g})\n", what, a, b);
}

constexpr int kE = 8, kA = 3, kI = 384;  // 3 row regions of I: the w1 / w3 node slices start mid-region (phases)
constexpr float kLimit = 1.0f;           // swiglu clamp (DSV4: 10), low enough to engage on these magnitudes

template <class T>
T* align64(std::vector<T>& v, size_t n) {
  v.resize(n + 64 / sizeof(T) + 1);
  return (T*)(((uintptr_t)v.data() + 63) & ~uintptr_t(63));
}

ceepuq::Tables make_tables(std::mt19937& rng, bool s256, int D) {
  ceepuq::Tables tb;
  tb.s256 = s256;
  for (int K = ceepuq::kMinK; K <= ceepuq::kMaxK; ++K) {
    tb.table[K].resize(ceepuq::table_size(K));
    for (auto& v : tb.table[K]) v = (int8_t)(rng() % 255 - 127);
    tb.scale[K] = 1.f / (100.f * std::sqrt((float)D));  // weights ~ 1 / sqrt(K): O(1) gate / up values
  }
  if (s256) tb.scale[3] = tb.scale[2] / 4;
  return tb;
}

// layer file in memory (ceepuq.h "Layer file"): header, offsets, per expert the perm then w1, w3, w2
struct Layer {
  std::vector<uint8_t> buf;
  uint8_t* file = nullptr;
  int D = 0, I = 0;
  uint64_t seed = 0x5eedull;
  const uint8_t* rec(int e, int m) const {
    return file + ((const uint64_t*)(file + sizeof(ceepuq::LayerHeader)))[(size_t)e * 3 + m];
  }
};
Layer make_layer(int D, int I, std::mt19937& rng) {
  Layer L;
  L.D = D, L.I = I;
  std::vector<std::vector<uint8_t>> kmaps((size_t)kE * 3);
  std::vector<size_t> sz(kmaps.size()), off(kmaps.size());
  size_t pos = ceepuq::align_up(sizeof(ceepuq::LayerHeader) + (size_t)kE * 3 * 8);
  for (int e = 0; e < kE; ++e) {
    pos = ceepuq::align_up(pos + 2 * (size_t)I);  // perm ends at the w1 record
    for (int m = 0; m < 3; ++m) {
      const int N = m < 2 ? I : D, Kd = m < 2 ? D : I;
      auto& km = kmaps[(size_t)e * 3 + m];
      km.resize((size_t)(N / 128) * (Kd / 128));
      for (auto& k : km) k = (uint8_t)(4 + rng() % 5);
      sz[(size_t)e * 3 + m] = ceepuq::mat_record_bytes(N, Kd, km.data());
      off[(size_t)e * 3 + m] = pos;
      pos += sz[(size_t)e * 3 + m];
    }
  }
  L.file = align64(L.buf, pos);
  memset(L.file, 0, pos);
  ceepuq::LayerHeader lh;
  lh.layer = 7, lh.E = kE, lh.D = D, lh.I = I, lh.seed = L.seed;
  memcpy(L.file, &lh, sizeof lh);
  memcpy(L.file + sizeof lh, off.data(), off.size() * 8);
  for (int e = 0; e < kE; ++e) {
    std::vector<uint16_t> perm(I);
    for (int i = 0; i < I; ++i) perm[i] = (uint16_t)i;
    std::shuffle(perm.begin(), perm.end(), rng);
    memcpy(L.file + off[(size_t)e * 3] - 2 * (size_t)I, perm.data(), 2 * (size_t)I);
    for (int m = 0; m < 3; ++m) {
      const size_t k = (size_t)e * 3 + m;
      const int N = m < 2 ? I : D, Kd = m < 2 ? D : I, ncb = Kd / 128;
      uint8_t* r = L.file + off[k];
      ceepuq::MatHeader mh;
      mh.N = N, mh.Kd = (uint16_t)Kd, mh.flags = (e + m) & 1 ? ceepuq::kMatPaired : 0;
      memcpy(r, &mh, sizeof mh);
      memcpy(r + sizeof mh, kmaps[k].data(), kmaps[k].size());
      uint16_t* rs = (uint16_t*)(r + sizeof mh + kmaps[k].size());
      for (int i = 0; i < N + ncb; ++i) rs[i] = (uint16_t)(0x3800 | (rng() & 0x7FF));  // 0.5 .. 2
      const size_t hb = ceepuq::mat_header_bytes(N, Kd);
      for (size_t i = hb; i < sz[k] - ceepuq::kRecTail; ++i) r[i] = (uint8_t)rng();
    }
  }
  return L;
}

void fwht(double* v) {  // H = Sylvester / sqrt(128)
  for (int h = 1; h < 128; h <<= 1)
    for (int i = 0; i < 128; i += 2 * h)
      for (int j = i; j < i + h; ++j) {
        const double a = v[j], b = v[j + h];
        v[j] = a + b, v[j + h] = a - b;
      }
  for (int i = 0; i < 128; ++i) v[i] *= 1.0 / std::sqrt(128.0);
}
// dequantised int8 row (undo the phase permutation: q[16 ct + 4 ph + i] = x[16 ct + 4 i + ph])
void dequant_row(const CeepuqAct& a, int row, double* out) {
  for (int cb = 0; cb < a.K / 128; ++cb)
    for (int ct = 0; ct < 8; ++ct)
      for (int ph = 0; ph < 4; ++ph)
        for (int i = 0; i < 4; ++i)
          out[128 * cb + 16 * ct + 4 * i + ph] =
              (double)a.q[(size_t)row * a.K + 128 * cb + 16 * ct + 4 * ph + i] * a.s[(size_t)cb * a.lds + row];
}
double silu(double g) { return g / (1 + std::exp(-g)); }

struct Ctx {
  int nn = 0, D = 0, Tmax = 0;
  const Layer* L = nullptr;
  const ceepuq::Tables* tb = nullptr;
  std::vector<std::vector<uint8_t>> slice_mem;
  std::vector<ColLinear> w1, w3, w2;  // [kE + 1]: CEEPUQ experts, then the F32 shared expert
  std::vector<std::vector<uint8_t>> shared_mem;
  std::vector<float> shared_w[3];  // natural F32 weights of the shared expert
  std::vector<ceepuq::DecodeConsts> dc;
  std::vector<float> sh, si;
  std::vector<MoeCeepuq> ceepuq;
  std::vector<Act> act_x, act_h;
  std::vector<CeepuqAct> ceepuq_x, ceepuq_h;
  std::vector<std::vector<uint8_t>> node_mem;
  std::vector<std::vector<float>> ceepuq_y;
  std::vector<float> g_h, g_u, g_out;
  std::vector<std::vector<int>> off;
  std::vector<int> s13, s2;
};

void setup(Ctx& c, const Layer& L, const ceepuq::Tables& tb, int nn, int Tmax, std::mt19937& rng) {
  c.nn = nn, c.D = L.D, c.Tmax = Tmax, c.L = &L, c.tb = &tb;
  const int D = L.D, I = L.I;
  ceepuq_node_strips(I, D, nn, {}, c.s13, c.s2);
  c.w1.assign(kE + 1, {}), c.w3.assign(kE + 1, {}), c.w2.assign(kE + 1, {});
  c.slice_mem.clear();
  c.slice_mem.reserve((size_t)kE * 3 * nn);
  int moved = 0;
  for (int e = 0; e < kE; ++e) {
    // the expert's own w1 / w3 cuts (ceepuq_expert_strips: random region rates, so they differ per expert)
    std::vector<int> se(nn + 1);
    ceepuq_expert_strips(L.rec(e, 0), L.rec(e, 1), nn, {}, c.s13, se.data());
    moved += se != c.s13;
    for (int m = 0; m < 3; ++m) {
      const std::vector<int>& s = m < 2 ? se : c.s2;
      std::vector<const uint8_t*> rec(nn, nullptr);
      std::vector<size_t> by(nn, 0);
      for (int n = 0; n < nn; ++n) {
        if (s[n + 1] <= s[n]) continue;
        by[n] = ceepuq::slice_record(L.rec(e, m), s[n], s[n + 1], nullptr);
        c.slice_mem.emplace_back();
        uint8_t* p = align64(c.slice_mem.back(), by[n]);
        ceepuq::slice_record(L.rec(e, m), s[n], s[n + 1], p);
        rec[n] = p;
      }
      (m == 0 ? c.w1 : m == 1 ? c.w3 : c.w2)[e] = ceepuq_col(m < 2 ? I : D, m < 2 ? D : I, s, rec, by);
    }
  }
  fmt::print("  {} of {} experts on their own byte-balanced w1 / w3 cuts\n", moved, kE);
  // shared expert: exact F32 panels, the rows of w1 / w3 on the panel split, w2 on the canonical one
  c.shared_mem.assign(3, {});
  for (int m = 0; m < 3; ++m) {
    const int N = m < 2 ? I : D, K = m < 2 ? D : I;
    std::normal_distribution<float> nd(0.f, 0.5f / std::sqrt((float)K));
    c.shared_w[m].resize((size_t)N * K);
    for (auto& v : c.shared_w[m]) v = nd(rng);
    PackedMat full;
    full.fmt = WFmt::F32, full.N = N, full.K = K, full.Np = N, full.Kp = K;
    full.bytes = packed_bytes(WFmt::F32, N, K);
    uint8_t* p = align64(c.shared_mem[m], full.bytes);
    pack_f32(p, c.shared_w[m].data(), N, K);
    full.data = p;
    ColLinear l;
    l.present = true, l.N = N, l.K = K;
    l.part.resize(nn), l.row0.assign(nn, 0);
    const int64_t P = N / 16;
    for (int n = 0; n < nn; ++n) {
      const int64_t p0 = P * n / nn, p1 = P * (n + 1) / nn;
      PackedMat v = full;
      v.data = full.data + full.panel_bytes() * p0;
      v.N = v.Np = (p1 - p0) * 16;
      v.bytes = full.panel_bytes() * (p1 - p0);
      l.part[n] = v;
      l.row0[n] = p0 * 16;
    }
    (m == 0 ? c.w1 : m == 1 ? c.w3 : c.w2)[kE] = l;
  }
  // bases, decode constants, buffers
  c.dc.assign(nn, ceepuq::DecodeConsts{});
  for (auto& d : c.dc) ceepuq::make_decode_consts(tb, d);
  c.sh.resize(D), c.si.resize(I);
  ceepuq::basis_signs(L.seed, 7, 0, D, c.sh.data());
  ceepuq::basis_signs(L.seed, 7, 1, I, c.si.data());
  c.ceepuq.assign(nn, MoeCeepuq{});
  for (int n = 0; n < nn; ++n) c.ceepuq[n] = MoeCeepuq{&c.dc[n], c.sh.data(), c.si.data()};
  const unsigned kinds = 1u << (int)ActKind::F32 | 1u << (int)ActKind::BF16;
  c.act_x.assign(nn, Act{}), c.act_h.assign(nn, Act{}), c.ceepuq_x.assign(nn, CeepuqAct{}),
      c.ceepuq_h.assign(nn, CeepuqAct{});
  c.node_mem.assign((size_t)nn * 4, {});
  c.ceepuq_y.resize(nn);
  for (int n = 0; n < nn; ++n)
    c.ceepuq_y[n].assign((size_t)Tmax * 16 * (c.s2[n + 1] - c.s2[n]), 0.f);  // [T][the node's rows]
  for (int n = 0; n < nn; ++n) {
    act_bind(c.act_x[n], align64(c.node_mem[4 * n], act_scratch_bytes(Tmax, D, kinds)), Tmax, D, kinds);
    act_bind(c.act_h[n], align64(c.node_mem[4 * n + 1], act_scratch_bytes(Tmax * (kA + 1), I, kinds)), Tmax * (kA + 1),
             I, kinds);
    ceepuq_act_bind(c.ceepuq_x[n], align64(c.node_mem[4 * n + 2], ceepuq_act_bytes(Tmax, D, true)), Tmax, D, true);
    ceepuq_act_bind(c.ceepuq_h[n], align64(c.node_mem[4 * n + 3], ceepuq_act_bytes(Tmax * kA, I)), Tmax * kA, I);
  }
  c.g_h.assign((size_t)Tmax * (kA + 1) * I, 0.f);
  c.g_u.assign(c.g_h.size(), 0.f);
  c.g_out.assign((size_t)Tmax * D, 0.f);
  c.off.assign(nn, {});
}

struct Routing {
  std::vector<int> topi;  // [T][A]
  std::vector<float> topw;
};
Routing make_routing(int T, std::mt19937& rng, bool hot0) {
  Routing r;
  r.topi.resize((size_t)T * kA), r.topw.resize((size_t)T * kA);
  std::uniform_real_distribution<float> uw(0.2f, 1.f);
  for (int t = 0; t < T; ++t) {
    std::vector<int> p(kE);
    for (int e = 0; e < kE; ++e) p[e] = e;
    std::shuffle(p.begin(), p.end(), rng);
    if (hot0) std::swap(p[0], p[std::find(p.begin(), p.end(), 0) - p.begin()]);
    for (int k = 0; k < kA; ++k) r.topi[(size_t)t * kA + k] = p[k], r.topw[(size_t)t * kA + k] = uw(rng);
  }
  return r;
}

// one MoE sub-layer of T tokens (rows of x, routing rows of r) → c.g_out
// share: h' prepared once for all nodes (MoeCpuArgs::ceepuq_hn; prefill chunks); returns whether that path ran
bool forward(Ctx& c, ThreadPool& pool, int T, const float* x, const Routing& r, std::vector<std::vector<int>>& tokens,
             std::vector<int>& active, bool share = false) {
  const int D = c.D, I = c.L->I;
  tokens.assign(kE + 1, {});
  for (int t = 0; t < T; ++t) {
    for (int k = 0; k < kA; ++k) tokens[r.topi[(size_t)t * kA + k]].push_back(t * (kA + 1) + k);
    tokens[kE].push_back(t * (kA + 1) + kA);
  }
  active.clear();
  for (int e = 0; e <= kE; ++e)
    if (!tokens[e].empty()) active.push_back(e);
  std::vector<MoeCpuArgs> ma(c.nn);
  std::vector<const CeepuqAct*> hn(c.nn);
  for (int n = 0; n < c.nn; ++n) hn[n] = &c.ceepuq_h[n];
  for (int n = 0; n < c.nn; ++n) {
    MoeCpuArgs& a = ma[n];
    if (share) a.ceepuq_hn = hn.data();
    a.T = T, a.A = kA, a.I = I, a.dim = D, a.swiglu_limit = kLimit;
    a.w1 = c.w1.data(), a.w3 = c.w3.data(), a.w2 = c.w2.data();
    a.tokens = &tokens, a.active = &active, a.topw = r.topw.data();
    a.act_x = &c.act_x[n], a.act_h = &c.act_h[n];
    a.g_h = c.g_h.data(), a.g_out = c.g_out.data(), a.off = &c.off[n];
    a.ceepuq = &c.ceepuq[n], a.g_u = c.g_u.data(), a.ceepuq_x = &c.ceepuq_x[n], a.ceepuq_h = &c.ceepuq_h[n],
    a.ceepuq_y = c.ceepuq_y[n].data();
    a.ceepuq_ld = 16 * (c.s2[n + 1] - c.s2[n]);
    c.act_x[n].M = T;
  }
  pool.run([&](WorkerCtx& w) {
    const int n = w.node;
    int b, e;
    WorkerCtx::split_range(T, w.ltid, w.lthreads, b, e);
    if (e > b) act_prepare(c.act_x[n], x, D, WFmt::F32, b, e, T);
    moe_cpu_ceepuq_x(w, c.ceepuq[n], x, T, D, c.ceepuq_x[n], 0);
    w.barrier_node();
    moe_cpu_up(w, ma[n]);
    w.barrier_all();
    moe_cpu_prep_h(w, ma[n]);
    moe_cpu_down(w, ma[n]);
    w.barrier_all();
  });
  return moe_cpu_ceepuq_h_shared(ma[0]);
}

// expert matrices for the references: natural basis (decode_expert_matrix) and rotated (decode_matrix)
struct Mats {
  std::vector<std::vector<float>> nat, rot;  // [e·3 + m]
};
Mats decode_all(const Layer& L, const ceepuq::Tables& tb) {
  Mats M;
  M.nat.resize((size_t)kE * 3), M.rot.resize((size_t)kE * 3);
  for (int e = 0; e < kE; ++e)
    for (int m = 0; m < 3; ++m) {
      const size_t sz = (size_t)L.D * L.I;
      M.nat[(size_t)e * 3 + m].resize(sz), M.rot[(size_t)e * 3 + m].resize(sz);
      ceepuq::decode_expert_matrix(L.file, tb, e, m, M.nat[(size_t)e * 3 + m].data());
      ceepuq::decode_matrix(L.rec(e, m), tb, M.rot[(size_t)e * 3 + m].data());
    }
  return M;
}

// checks 1-4 on tokens `check` of the last forward
void check(const Ctx& c, const Mats& M, int T, const float* x, const Routing& r,
           const std::vector<std::vector<int>>& tokens, const std::vector<int>& active,
           const std::vector<int>& check_toks, const char* tag) {
  const int D = c.D, I = c.L->I, nn = c.nn;
  // 1. x' of every node
  double worst_x = 0;
  for (int n = 0; n < nn; ++n)
    for (int t : check_toks) {
      std::vector<double> ref(D), dq(D);
      for (int cb = 0; cb < D / 128; ++cb) {
        for (int i = 0; i < 128; ++i) ref[128 * cb + i] = (double)x[(size_t)t * D + 128 * cb + i] * c.sh[128 * cb + i];
        fwht(ref.data() + 128 * cb);
      }
      dequant_row(c.ceepuq_x[n], t, dq.data());
      for (int k = 0; k < D; ++k) {
        const double step = c.ceepuq_x[n].s[(size_t)(k / 128) * c.ceepuq_x[n].lds + t];
        const double d = std::fabs(dq[k] - ref[k]) / std::max(step, 1e-30);
        worst_x = std::max(worst_x, d);
      }
    }
  if (worst_x > 0.5 + 1e-3) fail("x' off by more than half a step", worst_x, 0.5);
  // 2. g' / u' rows of the CEEPUQ experts (the shared expert's g_h rows hold h)
  double worst_gu = 0;
  for (int e = 0; e < kE; ++e)
    for (int code : tokens[e]) {
      const int t = code / (kA + 1);
      if (std::find(check_toks.begin(), check_toks.end(), t) == check_toks.end()) continue;
      std::vector<double> xq(D);
      dequant_row(c.ceepuq_x[0], t, xq.data());
      for (int m = 0; m < 2; ++m) {
        const std::vector<float>& W = M.rot[(size_t)e * 3 + m];
        const float* got = (m ? c.g_u : c.g_h).data() + (size_t)code * I;
        double e2 = 0, r2 = 0;
        for (int i = 0; i < I; ++i) {
          double s = 0;
          for (int k = 0; k < D; ++k) s += (double)W[(size_t)i * D + k] * xq[k];
          e2 += (got[i] - s) * (got[i] - s), r2 += s * s;
        }
        worst_gu = std::max(worst_gu, std::sqrt(e2 / std::max(r2, 1e-300)));
      }
    }
  if (worst_gu > 2e-5) fail("g' / u' vs W' · x'_int8", worst_gu, 2e-5);
  // 3. y' of each node's rows: Σ over the token's CEEPUQ experts of W2' · h'_int8 (h' rows expert-major, in active
  //    order)
  double worst_y = 0;
  std::vector<int> toff(active.size() + 1, 0);
  for (size_t ai = 0; ai < active.size(); ++ai)
    toff[ai + 1] = toff[ai] + (active[ai] < kE ? (int)tokens[active[ai]].size() : 0);
  for (int n = 0; n < nn; ++n)
    for (int t : check_toks) {
      const int r0 = 16 * c.s2[n], r1 = 16 * c.s2[n + 1];
      std::vector<double> y(r1 - r0, 0.0), hq(I);
      for (size_t ai = 0; ai < active.size(); ++ai) {
        const int e = active[ai];
        if (e >= kE) continue;
        for (size_t i = 0; i < tokens[e].size(); ++i) {
          if (tokens[e][i] / (kA + 1) != t) continue;
          dequant_row(c.ceepuq_h[n], toff[ai] + (int)i, hq.data());
          const std::vector<float>& W = M.rot[(size_t)e * 3 + 2];
          for (int row = r0; row < r1; ++row) {
            double s = 0;
            for (int k = 0; k < I; ++k) s += (double)W[(size_t)row * I + k] * hq[k];
            y[row - r0] += s;
          }
        }
      }
      double e2 = 0, r2 = 0;
      for (int row = r0; row < r1; ++row) {
        const double got = c.ceepuq_y[n][(size_t)t * (r1 - r0) + (row - r0)];
        e2 += (got - y[row - r0]) * (got - y[row - r0]), r2 += y[row - r0] * y[row - r0];
      }
      worst_y = std::max(worst_y, std::sqrt(e2 / std::max(r2, 1e-300)));
    }
  if (worst_y > 2e-5) fail("y' vs Σ W2' · h'_int8", worst_y, 2e-5);
  // 4. the output vs the natural-basis double reference
  double worst = 0;
  for (int t : check_toks) {
    std::vector<double> y(D, 0.0), g(I), u(I);
    auto expert = [&](const float* W1, const float* W3, const float* W2, double wt, bool clamp) {
      for (int i = 0; i < I; ++i) {
        double a = 0, b = 0;
        for (int k = 0; k < D; ++k)
          a += (double)W1[(size_t)i * D + k] * x[(size_t)t * D + k],
              b += (double)W3[(size_t)i * D + k] * x[(size_t)t * D + k];
        if (clamp) a = std::min(a, (double)kLimit), b = std::clamp(b, -(double)kLimit, (double)kLimit);
        g[i] = silu(a) * b;
      }
      for (int d = 0; d < D; ++d) {
        double s = 0;
        for (int i = 0; i < I; ++i) s += (double)W2[(size_t)d * I + i] * g[i];
        y[d] += wt * s;
      }
    };
    for (int k = 0; k < kA; ++k) {
      const int e = r.topi[(size_t)t * kA + k];
      expert(M.nat[(size_t)e * 3].data(), M.nat[(size_t)e * 3 + 1].data(), M.nat[(size_t)e * 3 + 2].data(),
             r.topw[(size_t)t * kA + k], true);
    }
    expert(c.shared_w[0].data(), c.shared_w[1].data(), c.shared_w[2].data(), 1.0, true);
    double e2 = 0, r2 = 0;
    for (int d = 0; d < D; ++d) {
      const double got = c.g_out[(size_t)t * D + d];
      e2 += (got - y[d]) * (got - y[d]), r2 += y[d] * y[d];
    }
    worst = std::max(worst, std::sqrt(e2 / r2));
  }
  if (!(worst < 0.03)) fail("output vs the natural-basis reference", worst, 0.03);
  fmt::print("  {:<26} T={:3}: x' {:.3f} step, g'/u' {:.1e}, y' {:.1e}, output vs reference {:.4f}\n", tag, T, worst_x,
             worst_gu, worst_y, worst);
}

}  // namespace

int main(int argc, char** argv) {
  take_test_flags(argc, argv);  // --threads / --nodes
  const Topology& topo = topology();
  ThreadPool pool(topo);
  const int nn = pool.nnodes();
  if (nn < 2) fmt::print("note: one node: the node slices and phases need several\n");
  // dim: whole 128-row w2 blocks per node, ~2048 (one GEMM call holds 8192 / 16 = 512 tokens: the prefill's hot
  // expert, 520 tokens, takes two)
  const int D = 128 * nn * std::max(1, (16 + nn - 1) / nn);
  const bool amx = amx_int8_available();
  fmt::print("test_ceepuq_moe: {} nodes, {} threads, dim {}, I {}, {} experts top-{} + shared, AMX {}\n", nn,
             pool.nthreads(), D, kI, kE, kA, amx ? "yes (AMX vs AVX-512)" : "no (AVX-512 only)");
  std::mt19937 rng(11);
  for (int s256 = 0; s256 < 2; ++s256) {
    const ceepuq::Tables tb = make_tables(rng, s256, D);
    const Layer L = make_layer(D, kI, rng);
    const Mats M = decode_all(L, tb);
    const int Tp = 520;
    Ctx c;
    setup(c, L, tb, nn, Tp, rng);
    std::normal_distribution<float> nd;
    std::vector<float> x((size_t)Tp * D);
    for (auto& v : x) v = nd(rng);
    const Routing r8 = make_routing(8, rng, false), rp = make_routing(Tp, rng, true);
    std::vector<std::vector<int>> tokens;
    std::vector<int> active;
    std::vector<float> row0[2];  // token 0's output at T = 1 per GEMM path
    for (int pass = 0; pass < (amx ? 2 : 1); ++pass) {
      moe_ceepuq_set_amx(pass == 1);
      const char* path = pass ? "AMX" : "AVX-512";
      std::vector<std::vector<float>> outs;
      for (int T : {1, 4, 8}) {
        forward(c, pool, T, x.data(), r8, tokens, active);
        std::vector<int> ct;
        for (int t = 0; t < T; ++t) ct.push_back(t);
        check(c, M, T, x.data(), r8, tokens, active, ct,
              fmt::format("{} {} decode", s256 ? "s256" : "v4", path).c_str());
        outs.emplace_back(c.g_out.begin(), c.g_out.begin() + (size_t)T * D);
        if (memcmp(outs.back().data(), outs[0].data(), (size_t)D * 4)) fail("token 0's row depends on T", T, 1);
      }
      row0[pass] = outs[0];
      forward(c, pool, Tp, x.data(), rp, tokens, active);
      check(c, M, Tp, x.data(), rp, tokens, active, {0, 1, 255, 256, Tp - 1},
            fmt::format("{} {} prefill", s256 ? "s256" : "v4", path).c_str());
      if (tokens[0].size() * (size_t)(D / 128) <= (size_t)ceepuq::kGemmMetaMax)
        fail("prefill: the hot expert fits one call", (double)tokens[0].size(), 0);
      outs.emplace_back(c.g_out.begin(), c.g_out.begin() + (size_t)Tp * D);
      // 8. h' prepared once for all nodes (each node its share of the units, the down GEMMs gather): the same bits
      if (nn > 1) {
        if (!forward(c, pool, Tp, x.data(), rp, tokens, active, true))
          fail("prefill: the shared h' path did not run", 0, 1);
        if (memcmp(c.g_out.data(), outs.back().data(), outs.back().size() * 4))
          fail("prefill: h' prepared once differs from h' prepared per node", 0, 0);
        else
          fmt::print("  {} {} prefill, h' prepared once for {} nodes: identical\n", s256 ? "s256" : "v4", path, nn);
      }
      static std::vector<std::vector<float>> first;
      if (pass == 0)
        first = outs;
      else
        for (size_t i = 0; i < outs.size(); ++i)
          if (memcmp(outs[i].data(), first[i].data(), outs[i].size() * 4))
            fail("AMX != AVX-512 (run index)", (double)i, 0);
    }
    if (amx && memcmp(row0[0].data(), row0[1].data(), row0[0].size() * 4)) fail("AMX != AVX-512 at T = 1", 0, 0);
    // 7. the odd experts in the DDR tier
    for (int pass = 0; pass < (amx ? 2 : 1); ++pass) {  // both GEMM paths
      moe_ceepuq_set_amx(pass == 1);
      for (int T : {1, 4, 8}) {
        for (int e = 0; e < kE; ++e) c.w1[e].ddr = c.w3[e].ddr = c.w2[e].ddr = false;
        forward(c, pool, T, x.data(), r8, tokens, active);
        const std::vector<float> base(c.g_out.begin(), c.g_out.begin() + (size_t)T * D);
        for (int e = 1; e < kE; e += 2) c.w1[e].ddr = c.w3[e].ddr = c.w2[e].ddr = true;
        forward(c, pool, T, x.data(), r8, tokens, active);
        std::vector<int> ct;
        for (int t = 0; t < T; ++t) ct.push_back(t);
        check(c, M, T, x.data(), r8, tokens, active, ct,
              fmt::format("{} {} DDR tier", s256 ? "s256" : "v4", pass ? "AMX" : "AVX-512").c_str());
        if (memcmp(c.g_out.data(), base.data(), base.size() * 4) != 0)
          fail("DDR-tier CEEPUQ experts change the output", 1, 0);
      }
      for (int e = 0; e < kE; ++e) c.w1[e].ddr = c.w3[e].ddr = c.w2[e].ddr = false;
    }
    moe_ceepuq_set_amx(false);
  }
  fmt::print("test_ceepuq_moe: {}\n", g_fail ? "FAIL" : "PASS");
  return g_fail ? 1 : 0;
}
