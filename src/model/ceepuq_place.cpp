// Placement of CEEPUQ routed experts (ceepuq_place.h): node strips, slice sizes, tier padding, the placement plan.
#include "model/ceepuq_place.h"
#include "core/check.h"
#include "core/common.h"
#include "core/trace.h"
#include "core/json.h"
#include "io/split.h"
#include "kernels/cpu/ceepuq.h"
#include <algorithm>
#include <array>
#include <set>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace xeno {

void ceepuq_node_strips(int I, int dim, int nn, const std::vector<double>& w, std::vector<int>& s13, std::vector<int>& s2) {
  XENO_CHECK(I % 32 == 0 && dim % ceepuq::kBlk == 0, "CEEPUQ layer: moe_inter {} (multiple of 32), dim {} (of 128)", I, dim);
  s13.resize(nn + 1);
  s2.resize(nn + 1);
  const int64_t P = I / 32, P2 = (dim + 15) / 16;  // ring pairs; 16-row panels (moe_cpu_down)
  for (int n = 0; n <= nn; ++n) {
    s13[n] = 2 * (int)panel_bound(P, n, nn, w);
    s2[n] = (int)(P2 * n / nn);
    XENO_CHECK(s2[n] % 8 == 0, "CEEPUQ: node {}'s w2 rows start at {}, not a multiple of 128 (dim {} over {} nodes): the "
               "hidden-side un-rotation needs whole 128-row blocks per node", n, 16 * s2[n], dim, nn);
  }
}

CeepuqFileMap::CeepuqFileMap(const std::string& path, bool willneed) {
  fd = open(path.c_str(), O_RDONLY);
  XENO_CHECK(fd >= 0, "cannot open {}", path);
  struct stat st;
  XENO_CHECK(fstat(fd, &st) == 0, "stat {}", path);
  size = (size_t)st.st_size;
  XENO_CHECK(size > 0, "{}: empty", path);
  p = (const uint8_t*)mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
  XENO_CHECK(p != MAP_FAILED, "mmap {}", path);
  madvise((void*)p, size, willneed ? MADV_WILLNEED : MADV_RANDOM);  // (headers megabytes apart: no read-ahead behind them)
}
CeepuqFileMap::~CeepuqFileMap() {
  munmap((void*)p, size);
#ifdef POSIX_FADV_DONTNEED
  posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);  // read once: drop the file's page cache
#endif
  close(fd);
}

void ceepuq_expert_strips(const uint8_t* rec1, const uint8_t* rec3, int nn, const std::vector<double>& w,
                       const std::vector<int>& even, int* s) {
  XENO_CHECK((int)even.size() == nn + 1, "ceepuq_expert_strips: {} cuts for {} nodes", even.size(), nn);
  ceepuq::MatHeader h1, h3;
  memcpy(&h1, rec1, sizeof h1);
  memcpy(&h3, rec3, sizeof h3);
  XENO_CHECK(h1.N == h3.N && h1.Kd == h3.Kd && ceepuq::mat_phase(h1.flags) == 0 && ceepuq::mat_phase(h3.flags) == 0 &&
             h1.N % 32 == 0 && even[nn] == h1.N / 16,
             "ceepuq_expert_strips: w1 {}x{}, w3 {}x{}, split to strip {}", h1.N, h1.Kd, h3.N, h3.Kd, even[nn]);
  const int ncb = h1.Kd / ceepuq::kBlk, P = h1.N / 32;
  const uint8_t *k1 = rec1 + sizeof(ceepuq::MatHeader), *k3 = rec3 + sizeof(ceepuq::MatHeader);
  std::vector<size_t> c(P + 1);  // tile bytes of w1 and w3 before ring pair p
  for (int p = 0; p <= P; ++p) c[p] = ceepuq::strip_offset(k1, ncb, 0, 2 * p) + ceepuq::strip_offset(k3, ncb, 0, 2 * p);
  bool flat = true;
  for (int p = 1; p < P && flat; ++p) flat = c[p + 1] - c[p] == c[1] - c[0];
  if (flat) {
    for (int n = 0; n <= nn; ++n) s[n] = even[n];
    return;
  }
  double tot = 0;
  for (int i = 0; i < nn; ++i) tot += w.empty() ? 1.0 : w[i];
  double cum = 0;
  s[0] = 0;
  int p = 0;
  for (int n = 1; n < nn; ++n) {
    cum += w.empty() ? 1.0 : w[n - 1];
    const double t = (double)c[P] * cum / tot;
    while (p < P && (double)c[p + 1] <= t) ++p;  // c[p] <= t < c[p + 1]: the nearer of the two
    if (p < P && (double)c[p + 1] - t < t - (double)c[p]) ++p;
    s[n] = 2 * std::max(p, s[n - 1] / 2);
  }
  s[nn] = 2 * P;
}

size_t CeepuqLayerSizes::node_bytes(int e, int n) const {
  size_t b = node_pad(e, n);
  for (int m = 0; m < 3; ++m) b += ceepuq::align_up(sz[((size_t)e * 3 + m) * nn + n]);
  return b;
}

void ceepuq_tier_pad(std::vector<CeepuqLayerSizes>& layers, int nn, int spare_slots, int exact_classes) {
  ZoneScopedN("ceepuq tier pad");
  // Per node: its slots are its own, and one partition shared by every node pads ~30x more. A node with few record
  // sizes keeps the exact classes (MoeTier::classify); else its slot totals within a ratio form a class, each slot
  // padded to the class's largest, at the ratio with the fewest padding + spare bytes.
  for (CeepuqLayerSizes& p : layers) p.pad.assign((size_t)p.E * nn, 0);
  for (int n = 0; n < nn; ++n) {
    struct M {
      CeepuqLayerSizes* p;
      int e;
      size_t t;
    };
    std::vector<M> ms;
    std::set<std::array<size_t, 3>> d;
    for (CeepuqLayerSizes& p : layers)
      for (int e = 0; e < p.E; ++e) {
        if (!p.keep[e]) continue;
        const std::array<size_t, 3> b = {p.sz[((size_t)e * 3) * nn + n], p.sz[((size_t)e * 3 + 1) * nn + n],
                                         p.sz[((size_t)e * 3 + 2) * nn + n]};
        if (!b[0] || !b[1] || !b[2]) continue;
        d.insert(b);
        ms.push_back({&p, e, p.node_bytes(e, n)});
      }
    if ((int)d.size() <= exact_classes) continue;
    std::vector<size_t> u;
    for (const M& m : ms) u.push_back(m.t);
    std::sort(u.begin(), u.end());
    u.erase(std::unique(u.begin(), u.end()), u.end());
    double best = -1;
    std::vector<size_t> best_cap;  // [distinct total] its class's largest
    for (double r : {1.0, 1.001, 1.002, 1.005, 1.01, 1.02, 1.05}) {
      std::vector<size_t> cap(u.size()), ccap;
      size_t lo = 0;
      for (size_t i = 0; i < u.size(); ++i) {
        if (i == 0 || (double)u[i] > (double)lo * r) lo = u[i], ccap.push_back(0);
        ccap.back() = u[i];
      }
      if (ccap.size() > 250) continue;
      size_t c = 0;
      lo = 0;
      for (size_t i = 0; i < u.size(); ++i) {  // each total's class (the same walk)
        if (i && (double)u[i] > (double)lo * r) ++c;
        if (i == 0 || (double)u[i] > (double)lo * r) lo = u[i];
        cap[i] = ccap[c];
      }
      double cost = 0;
      std::vector<long> members(ccap.size(), 0);
      for (const M& m : ms) {
        const size_t i = (size_t)(std::lower_bound(u.begin(), u.end(), m.t) - u.begin());
        cost += (double)(cap[i] - m.t);
        ++members[(size_t)(std::lower_bound(ccap.begin(), ccap.end(), cap[i]) - ccap.begin())];
      }
      for (size_t k = 0; k < ccap.size(); ++k)
        cost += (double)ceepuq_tier_spares(members[k], (long)ms.size(), spare_slots) * (double)ccap[k];
      if (best < 0 || cost < best) best = cost, best_cap = cap;
    }
    XENO_CHECK(best >= 0, "CEEPUQ tiers: node {}'s {} record totals give more than 250 size classes", n, u.size());
    for (const M& m : ms) {
      const size_t i = (size_t)(std::lower_bound(u.begin(), u.end(), m.t) - u.begin());
      m.p->pad[(size_t)m.e * nn + n] = best_cap[i] - m.t;
    }
  }
}

CeepuqLayerSizes ceepuq_layer_sizes(int l, const std::string& path, int E, int D, int I, const std::vector<int>& s13,
                              const std::vector<int>& s2, const std::vector<uint8_t>& keep, const std::vector<double>& w) {
  ZoneScopedN("ceepuq layer sizes");
  ZoneValue(l);
  const int nn = (int)s13.size() - 1;
  XENO_CHECK(nn >= 1 && (int)s2.size() == nn + 1 && (keep.empty() || (int)keep.size() == E), "ceepuq_layer_sizes: split / keep");
  CeepuqFileMap f(path, false);
  ceepuq::LayerHeader lh;
  XENO_CHECK(f.size >= sizeof(lh), "{}: truncated", path);
  memcpy(&lh, f.p, sizeof(lh));
  XENO_CHECK(!memcmp(lh.magic, ceepuq::kLayerMagic, 4) && (lh.version == 3 || lh.version == ceepuq::kVersion),
             "{}: not a CEEPUQ v3 / v{} layer file", path, ceepuq::kVersion);
  XENO_CHECK(lh.layer == l && lh.E == E && lh.D == D && lh.I == I,
             "{}: layer {}, {} experts, D {}, I {} — the model has layer {}, {} experts, dim {}, moe_inter {}", path,
             lh.layer, lh.E, lh.D, lh.I, l, E, D, I);
  // bounds before every read: a truncated or mismatched file fails here, not with SIGBUS past the mapping
  XENO_CHECK(f.size >= sizeof(lh) + (size_t)E * 3 * 8, "{}: truncated in the offset table", path);
  const uint64_t* off = (const uint64_t*)(f.p + sizeof(lh));
  CeepuqLayerSizes p;
  p.l = l, p.E = E, p.nn = nn;
  p.path = path;
  p.fsize = f.size;
  p.seed = lh.seed;
  p.sz.assign((size_t)E * 3 * nn, 0);
  p.keep.assign(E, 0);
  p.s13.resize((size_t)E * (nn + 1));
  for (int e = 0; e < E; ++e) std::copy(s13.begin(), s13.end(), p.s13.begin() + (size_t)e * (nn + 1));
  for (int e = 0; e < E; ++e) {
    if (!keep.empty() && !keep[e]) continue;
    p.keep[e] = 1;
    int* se = p.s13.data() + (size_t)e * (nn + 1);
    for (int m = 0; m < 3; ++m) {
      const uint64_t o = off[(size_t)e * 3 + m];
      XENO_CHECK(o != 0, "{}: expert {} has no CEEPUQ record (an exact expert of the recipe: the pack must hold it in gpu.bin, "
                 "xeno-convert --experts plan:<the placement plan>)", path, e);
      XENO_CHECK(o <= f.size && f.size - o >= sizeof(ceepuq::MatHeader), "{}: expert {} matrix {} at {}, file {} B",
                 path, e, m, o, f.size);
      const uint8_t* rec = f.p + o;
      ceepuq::MatHeader mh;
      memcpy(&mh, rec, sizeof(mh));
      const int N = m < 2 ? I : D, Kd = m < 2 ? D : I;
      XENO_CHECK(mh.N == N && mh.Kd == Kd && ceepuq::mat_phase(mh.flags) == 0, "{}: expert {} matrix {} is {}x{} (flags {:x})",
                 path, e, m, mh.N, mh.Kd, mh.flags);
      XENO_CHECK(f.size - o >= ceepuq::mat_header_bytes(N, Kd), "{}: expert {} matrix {}: header truncated", path, e, m);
      XENO_CHECK(f.size - o >= ceepuq::mat_record_bytes(N, Kd, rec + sizeof(mh)), "{}: expert {} matrix {} truncated",
                 path, e, m);
      if (m == 1) ceepuq_expert_strips(f.p + off[(size_t)e * 3], rec, nn, w, s13, se);  // both w1 and w3 checked
      const int* sp = m < 2 ? se : s2.data();
      if (m == 0) continue;  // w1 is sized with w3, on the cuts of both
      for (int mm = m == 1 ? 0 : 2; mm <= m; ++mm)
        for (int n = 0; n < nn; ++n)
          p.sz[((size_t)e * 3 + mm) * nn + n] =
              sp[n + 1] > sp[n] ? ceepuq::slice_record(f.p + off[(size_t)e * 3 + mm], sp[n], sp[n + 1], nullptr) : 0;
    }
  }
  return p;
}

std::vector<uint8_t> ceepuq_layer_records(const std::string& path) {
  if (!file_exists(path)) return {};
  CeepuqFileMap f(path, false);
  ceepuq::LayerHeader lh;
  XENO_CHECK(f.size >= sizeof(lh), "{}: truncated", path);
  memcpy(&lh, f.p, sizeof(lh));
  XENO_CHECK(!memcmp(lh.magic, ceepuq::kLayerMagic, 4) && lh.E > 0 && f.size >= sizeof(lh) + (size_t)lh.E * 3 * 8,
             "{}: not a CEEPUQ layer file / truncated in the offset table", path);
  const uint64_t* off = (const uint64_t*)(f.p + sizeof(lh));
  std::vector<uint8_t> has(lh.E);
  for (int e = 0; e < lh.E; ++e) {
    const bool a = off[(size_t)e * 3] != 0, b = off[(size_t)e * 3 + 1] != 0, c = off[(size_t)e * 3 + 2] != 0;
    XENO_CHECK(a == b && b == c, "{}: expert {} has some of its three records only", path, e);
    has[e] = a;
  }
  return has;
}

CeepuqLayerSizes ceepuq_layer_sizes_model(int l, int E, int D, int I, const std::vector<int>& s13, const std::vector<int>& s2,
                                    const std::vector<double>& rate) {
  XENO_CHECK((int)rate.size() == E, "ceepuq_layer_sizes_model: {} rates for {} experts", rate.size(), E);
  CeepuqLayerSizes p;
  const int nn = (int)s13.size() - 1;
  p.l = l, p.E = E, p.nn = nn;
  p.path = "(model)";
  p.sz.assign((size_t)E * 3 * nn, 0);
  p.keep.assign(E, 0);
  p.s13.resize((size_t)E * (nn + 1));
  for (int e = 0; e < E; ++e) std::copy(s13.begin(), s13.end(), p.s13.begin() + (size_t)e * (nn + 1));
  std::vector<uint8_t> one(E, 0);
  for (int e = 0; e < E; ++e) {
    if (rate[e] <= 0) continue;
    one.assign(E, 0);
    one[e] = 1;
    const CeepuqLayerSizes q = ceepuq_layer_sizes_model(l, E, D, I, s13, s2, one, rate[e]);
    p.keep[e] = 1;
    for (int k = 0; k < 3 * nn; ++k) p.sz[(size_t)e * 3 * nn + k] = q.sz[(size_t)e * 3 * nn + k];
  }
  return p;
}

CeepuqLayerSizes ceepuq_layer_sizes_model(int l, int E, int D, int I, const std::vector<int>& s13, const std::vector<int>& s2,
                                    const std::vector<uint8_t>& keep, double bpw) {
  const int nn = (int)s13.size() - 1;
  XENO_CHECK(nn >= 1 && (int)s2.size() == nn + 1 && (keep.empty() || (int)keep.size() == E), "ceepuq_layer_sizes_model: split / keep");
  XENO_CHECK(bpw >= ceepuq::kMinK && bpw <= ceepuq::kMaxK, "CEEPUQ model rate {:.3f} bpw outside [{}, {}]", bpw, ceepuq::kMinK, ceepuq::kMaxK);
  XENO_CHECK(D % ceepuq::kBlk == 0 && I % ceepuq::kBlk == 0, "CEEPUQ model: dim {}, moe_inter {} (multiples of {})", D, I, ceepuq::kBlk);
  CeepuqLayerSizes p;
  p.l = l, p.E = E, p.nn = nn;
  p.path = "(model)";
  p.sz.assign((size_t)E * 3 * nn, 0);
  p.keep.assign(E, 0);
  p.s13.resize((size_t)E * (nn + 1));
  for (int e = 0; e < E; ++e) std::copy(s13.begin(), s13.end(), p.s13.begin() + (size_t)e * (nn + 1));
  const int k2lo = (int)std::floor(2 * bpw);
  const double frac = 2 * bpw - k2lo;
  double acc = 0;  // error diffusion of the half-bit rate over the layer's regions
  std::vector<uint8_t> rec;
  for (int e = 0; e < E; ++e) {
    if (!keep.empty() && !keep[e]) continue;
    p.keep[e] = 1;
    for (int m = 0; m < 3; ++m) {
      const int N = m < 2 ? I : D, Kd = m < 2 ? D : I, nr = N / ceepuq::kBlk, nc = Kd / ceepuq::kBlk;
      rec.assign(sizeof(ceepuq::MatHeader) + (size_t)nr * nc, 0);
      ceepuq::MatHeader mh;
      mh.N = N, mh.Kd = (uint16_t)Kd, mh.flags = 0;
      memcpy(rec.data(), &mh, sizeof mh);
      for (int r = 0; r < nr * nc; ++r) {
        acc += frac;
        const int up = acc >= 1 ? 1 : 0;
        acc -= up;
        rec[sizeof mh + r] = (uint8_t)std::min(k2lo + up, ceepuq::kMaxK2);
      }
      const std::vector<int>& sp = m < 2 ? s13 : s2;
      for (int n = 0; n < nn; ++n)  // slice_record sizes from the header and kmap only
        p.sz[((size_t)e * 3 + m) * nn + n] = sp[n + 1] > sp[n] ? ceepuq::slice_record(rec.data(), sp[n], sp[n + 1], nullptr) : 0;
    }
  }
  return p;
}

size_t ceepuq_basis_bytes(int D, int I) { return ceepuq::align_up((size_t)(D + I) * 4); }

CeepuqPlacement ceepuq_placement_load(const std::string& path) {
  CeepuqPlacement p;
  if (path.empty()) return p;
  ZoneScopedN("ceepuq placement load");
  p.path = path;
  const Json j = Json::parse(read_file(path));
  XENO_CHECK(j.is_object() && j["kind"].is_string() && j["kind"].str() == "ceepuq_placement",
             "{}: not a CEEPUQ placement plan (expected \"kind\": \"ceepuq_placement\")", path);
  p.nodes = (int)j.get_int("nodes", 0);
  if (j["node_weights"].is_array())
    for (const Json& v : j["node_weights"].arr()) p.node_weights.push_back(v.num());
  if (j["ddr"].is_array())
    for (const Json& v : j["ddr"].arr()) {
      int l = -1, e = -1, len = -1;
      const std::string& s = v.str();
      XENO_CHECK(sscanf(s.c_str(), "l%d.e%d%n", &l, &e, &len) == 2 && len == (int)s.size() && l >= 0 && e >= 0,
                 "{}: ddr entry '{}' (expected l<layer>.e<expert>)", path, s);
      XENO_CHECK(p.ddr.insert({l, e}).second, "{}: ddr lists {} twice", path, s);
    }
  const Json& sm = j["summary"];
  if (sm.is_object()) {
    if (sm["runtime_gb"].is_array())
      for (const Json& v : sm["runtime_gb"].arr()) p.runtime.push_back(v.num() * 1e9);
    if (sm["ddr_reserve_gb"].is_object())
      for (const auto& [k, v] : sm["ddr_reserve_gb"].obj()) p.ddr_reserve[std::stoi(k)] = v.num() * 1e9;
    p.chunk = (int)sm.get_int("chunk", 0);
  }
  return p;
}

std::string ceepuq_placement_path(const std::string& opt, const std::string& ceepuq_dir) {
  if (!opt.empty()) return opt;
  const std::string d = ceepuq_dir + "/placement.json";
  return !ceepuq_dir.empty() && file_exists(d) ? d : std::string();
}

}  // namespace xeno
