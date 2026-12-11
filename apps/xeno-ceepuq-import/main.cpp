// xeno-ceepuq-import — the DSV4.1 CEEPUQ recipe's pass-1 layers (recipe/pass1.py) → the engine's CEEPUQ layer
// files (kernels/cpu/ceepuq.h "Layer file L<l>.ceepuq"), byte for byte: no decode, no re-encode, no engine change.
//
//   xeno-ceepuq-import --recipe <pass1 --out dir> --tables <ceepuq tables> --out <dir> [--layers a-b]
//
// The recipe quantizes in the engine's basis (ceepuq_quant.py header): per layer the two procedural sign vectors
// ceepuq::basis_signs(seed, layer, 0 / 1) — s_h on w1 / w3 inputs and w2 outputs, s_i on w1 / w3 outputs and w2 inputs —
// natural intermediate order (P_e = identity) or the expert's P_e with per-region rates (pass 1 K = -1: kmap, perm,
// flat trellis), scales on the rotated side (rs per output row × cs per 128-column block), CEEPUQ v4 tiles with paired rings at K = 3, 4 (row tiles 2i, 2i + 1 of a column tile, the
// engine's ring_partner) and 256-symbol rings at K = 2. That is exactly a kMatPaired record with a uniform kmap
// (K2 = 2K): the tile bytes move into the record's pair blobs (ceepuq::pair_tile_put), rs / cs become the record's fp16
// row / column-block scales, the seed goes into the LayerHeader. So the engine's y = W x (x' = H (s_h ∘ x) once per
// token, W' x', s_i ∘ H on the gate / up outputs, ... y = s_h ∘ H Σ y') is the recipe's y = W x up to the engine's
// activation int8, and ceepuq::decode_matrix of each record is bit-identical to the recipe's rotated reconstruction
// (recipe/tests/test_import.py).
//
// Input per layer l: layer_<ll>.json (pass1 metadata: convention, seed, D, I, E, K per expert, ring, tables name +
// FNV-1a 64 of the tables file, s256) and layer_<ll>.safetensors: layers.<l>.ffn.experts.<e>.<w1|w3|w2>.{trellis
// [N/16][Kd/16][32K] u8, rs [N] f16, cs [Kd/128] f16} with N × Kd = out × in (w1 / w3: I × D, w2: D × I).
// Output: <out>/L<l>.ceepuq (written as .part, renamed when complete; existing files are skipped), <out>/tables.bin (a
// copy of --tables: the pack must be decoded with the tables it was encoded with), <out>/import.json (bytes, bpw and
// the K histogram per layer). Every mismatch between the metadata, the tensors and the tables is fatal.
// K = 0 in the layer json (the plan's 'g'): an exact expert that the pack holds as MXFP4 in gpu.bin. It has no tensors
// and gets no record: its three offsets are 0, and the engine refuses to load it from the layer file.
#include <spdlog/spdlog.h>

#include "core/check.h"
#include "core/cli.h"
#include "core/common.h"
#include "core/json.h"
#include "io/safetensors.h"
#include "kernels/cpu/ceepuq.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <sys/stat.h>
#include <vector>

using namespace xeno;

namespace {

constexpr int B = ceepuq::kBlk;

uint64_t fnv1a64(const std::string& s) {
  uint64_t h = 0xcbf29ce484222325ull;
  for (unsigned char c : s) h = (h ^ c) * 0x100000001b3ull;
  return h;
}

std::string shape_str(const std::vector<int64_t>& s) {
  std::string o = "[";
  for (size_t i = 0; i < s.size(); ++i) o += fmt::format("{}{}", i ? ", " : "", (long long)s[i]);
  return o + "]";
}

// (a pointer into sf's tensor map: g++ 14 takes a returned reference for one into the temporary arguments)
const StTensor* need(const StFile& sf, const std::string& name, DType dt, const std::vector<int64_t>& shape) {
  const StTensor* t = sf.find(name);
  XENO_CHECK(t, "{}: missing {}", sf.path().c_str(), name.c_str());
  XENO_CHECK(t->dtype == dt && t->shape == shape, "{}: {} is {} {}, want {} {}", sf.path().c_str(), name.c_str(),
         dtype_name(t->dtype), shape_str(t->shape).c_str(), dtype_name(dt), shape_str(shape).c_str());
  XENO_CHECK(t->bytes == (size_t)t->numel() * dtype_size(dt), "{}: {} byte size", sf.path().c_str(), name.c_str());
  return t;
}

// One matrix record (ceepuq.h layout) from the recipe's tensors of one matrix, N × Kd: K > 0 a single K (trellis
// [N/16][Kd/16][32K]); K < 0 per-region rates (kmap [N/128][Kd/128] u8 K2 = 4..8, trellis flat: tiles in (rt, ct) order,
// 32 tile_K bytes each).
std::vector<uint8_t> build_record(const StFile& sf, const std::string& base, int N, int Kd, int K) {
  const int nrt = N / 16, nct = Kd / 16, ncb = Kd / B;
  std::vector<uint8_t> kmap((size_t)ceepuq::mat_kmap_rows(N, 0) * ncb, (uint8_t)(2 * K));
  if (K < 0) {
    const StTensor& km = *need(sf, base + ".kmap", DType::U8, {N / B, ncb});
    memcpy(kmap.data(), km.data, kmap.size());
    for (size_t i = 0; i < kmap.size(); ++i)
      XENO_CHECK(kmap[i] >= ceepuq::kMinK2 && kmap[i] <= ceepuq::kMaxK2, "{}.kmap[{}] = {}", base.c_str(), i, kmap[i]);
  }
  std::vector<size_t> toff((size_t)nrt * nct + 1, 0);  // the recipe's tile offsets, (rt, ct) order
  for (int rt = 0; rt < nrt; ++rt)
    for (int ct = 0; ct < nct; ++ct) {
      const size_t i = (size_t)rt * nct + ct;
      toff[i + 1] = toff[i] + ceepuq::tile_bytes(ceepuq::tile_K(kmap[(size_t)(rt / 8) * ncb + ct / 8], rt, ct));
    }
  const StTensor& tr = K > 0 ? *need(sf, base + ".trellis", DType::U8, {nrt, nct, 32 * K})
                             : *need(sf, base + ".trellis", DType::U8, {(int64_t)toff.back()});
  const StTensor& rs = *need(sf, base + ".rs", DType::F16, {N});
  const StTensor& cs = *need(sf, base + ".cs", DType::F16, {ncb});
  const uint16_t* rsv = (const uint16_t*)rs.data;
  const uint16_t* csv = (const uint16_t*)cs.data;
  for (int r = 0; r < N; ++r) XENO_CHECK(std::isfinite(fp16_to_f32(rsv[r])), "{}.rs[{}] not finite", base.c_str(), r);
  for (int c = 0; c < ncb; ++c) {
    const float v = fp16_to_f32(csv[c]);
    XENO_CHECK(std::isfinite(v) && v != 0.f, "{}.cs[{}] = {}", base.c_str(), c, v);
  }
  ceepuq::MatHeader mh;
  mh.N = N, mh.Kd = (uint16_t)Kd, mh.flags = ceepuq::kMatPaired;  // row phase 0: a whole matrix
  std::vector<uint8_t> buf(ceepuq::mat_header_bytes(N, Kd), 0);
  memcpy(buf.data(), &mh, sizeof(mh));
  memcpy(buf.data() + sizeof(mh), kmap.data(), kmap.size());
  memcpy(buf.data() + sizeof(mh) + kmap.size(), rsv, 2 * (size_t)N);
  memcpy(buf.data() + sizeof(mh) + kmap.size() + 2 * (size_t)N, csv, 2 * (size_t)ncb);
  // pair blobs: per strip pair (2i, 2i + 1) and column tile, both tiles of the region (K = 3: their planes
  // interleaved) — the ring pairs of integer K = 3, 4 regions and otherwise two independent 256-symbol rings side by
  // side (ring_partner pairs neither); a half-rate pair holds one tile of each K, 32·K2 bytes either way
  for (int rt = 0; rt < nrt; rt += 2)
    for (int ct = 0; ct < nct; ++ct) {
      const int K2 = kmap[(size_t)(rt / 8) * ncb + ct / 8];
      const size_t at = buf.size();
      buf.resize(at + 32 * (size_t)K2);
      for (int r = rt; r < rt + 2; ++r) ceepuq::pair_tile_put(buf.data() + at, K2, r, ct, tr.data + toff[(size_t)r * nct + ct]);
    }
  buf.resize(buf.size() + ceepuq::kRecTail, 0);
  XENO_CHECK(buf.size() == ceepuq::mat_record_bytes(N, Kd, kmap.data()), "{}: record size", base.c_str());
  // read back through the record's own index arithmetic: every tile's bytes where the decoders look for them
  const uint8_t* tiles = buf.data() + ceepuq::mat_header_bytes(N, Kd);
  std::vector<uint8_t> t(ceepuq::tile_bytes(ceepuq::kMaxK));
  for (int rt = 0; rt < nrt; ++rt) {
    const uint8_t* blob = tiles + ceepuq::strip_offset(kmap.data(), ncb, 0, rt & ~1);
    for (int ct = 0; ct < nct; ++ct) {
      const int K2 = kmap[(size_t)(rt / 8) * ncb + ct / 8];
      ceepuq::pair_tile_get(blob, K2, rt, ct, t.data());
      const size_t i = (size_t)rt * nct + ct;
      XENO_CHECK(!memcmp(t.data(), tr.data + toff[i], toff[i + 1] - toff[i]), "{}: tile ({}, {}) misplaced", base.c_str(),
             rt, ct);
      blob += 32 * (size_t)K2;
    }
  }
  return buf;
}

}  // namespace

int main(int argc, char** argv) {
  std::string recipe, tables, out;
  int lo = 0, hi = -1;
  CLI::App app{"xeno-ceepuq-import: the DSV4.1 CEEPUQ recipe's pass-1 layers to the engine's CEEPUQ layer files", "xeno-ceepuq-import"};
  app.add_option("--recipe", recipe, "pass 1's --out directory")->required()->check(CLI::ExistingDirectory);
  app.add_option("--tables", tables, "the CEEPUQ tables the layers were encoded with")->required()->check(CLI::ExistingFile);
  app.add_option("--out", out, "the CEEPUQ layer directory")->required();
  cli::add_range(app, "--layers", lo, hi, "only these layers");
  CLI11_PARSE(app, argc, argv);
  mkdir(out.c_str(), 0755);
  ceepuq::Tables tb;
  tb.load(tables);
  const std::string tbytes = read_file(tables);
  const uint64_t tfnv = fnv1a64(tbytes);
  {  // the tables travel with the layer files
    const std::string dst = out + "/tables.bin";
    if (!file_exists(dst) || read_file(dst) != tbytes) {
      FILE* f = fopen(dst.c_str(), "wb");
      XENO_CHECK(f && fwrite(tbytes.data(), 1, tbytes.size(), f) == tbytes.size() && fclose(f) == 0, "write {}", dst.c_str());
    }
  }
  std::vector<int> layers;  // --layers: exactly those (each must exist); else every layer pass 1 finished (pass 1
  if (hi >= 0)              // may have run a sub-range, e.g. --layers 20-39 on a second GPU)
    for (int l = lo; l <= hi; ++l) layers.push_back(l);
  else
    for (int l = 0; l < 1000; ++l)
      if (file_exists(fmt::format("{}/layer_{:02}.json", recipe.c_str(), l))) layers.push_back(l);
  XENO_CHECK(!layers.empty(), "{}: no layer_<ll>.json", recipe.c_str());
  const std::string sum_path = out + "/import.json";
  Json summary = file_exists(sum_path) ? Json::parse(read_file(sum_path)) : Json::object();
  for (int l : layers) {
    const std::string path = fmt::format("{}/L{}.ceepuq", out.c_str(), l);
    if (file_exists(path)) {
      spdlog::info("layer {}: {} exists, skipped", l, path.c_str());
      continue;
    }
    const double t0 = now_sec();
    const std::string jpath = fmt::format("{}/layer_{:02}.json", recipe.c_str(), l);
    const Json meta = Json::parse(read_file(jpath));
    const std::string conv = meta.get_str("convention", "");
    XENO_CHECK(conv == "xeno-ceepuq-v4",
           "{}: convention '{}' — only pass-1 layers quantized in the engine basis (ceepuq_quant.py, convention "
           "xeno-ceepuq-v4) are engine records; the EXL3 natural-basis arm (suh / svh) has no exact record form",
           jpath, conv);
    XENO_CHECK(meta.get_int("layer", -1) == l, "{}: layer {}", jpath.c_str(), (long long)meta.get_int("layer", -1));
    XENO_CHECK(meta.get_int("ring", 0) == 2, "{}: ring {} (the engine reads K = 3, 4 tiles as paired rings)",
           jpath.c_str(), (long long)meta.get_int("ring", 0));
    XENO_CHECK(meta.get_bool("s256", false) == tb.s256, "{}: encoded with {} tables, --tables {} is {}", jpath.c_str(),
           meta.get_bool("s256", false) ? "s256" : "v4", tables.c_str(), tb.s256 ? "s256" : "v4");
    const std::string want = fmt::format("{:016x}", (unsigned long long)tfnv);
    XENO_CHECK(meta.get_str("tables_fnv1a64", "") == want, "{}: encoded with tables {} (FNV-1a {}), --tables {} is {}",
           jpath.c_str(), meta.get_str("tables", "?").c_str(), meta.get_str("tables_fnv1a64", "?").c_str(),
           tables.c_str(), want.c_str());
    const int E = (int)meta.get_int("E", 0), D = (int)meta.get_int("D", 0), I = (int)meta.get_int("I", 0);
    XENO_CHECK(E > 0 && D > 0 && I > 0 && D % B == 0 && I % B == 0 && D < 65536 && I < 65536,
           "{}: E {}, D {}, I {} (D, I multiples of 128, < 65536)", jpath.c_str(), E, D, I);
    const Json& Kj = meta["K"];
    XENO_CHECK(Kj.is_object() && (int)Kj.size() == E, "{}: K for {} of {} experts", jpath.c_str(), Kj.size(), E);
    const uint64_t seed = std::stoull(meta.get_str("seed", ""), nullptr, 0);
    StFile sf(fmt::format("{}/layer_{:02}.safetensors", recipe.c_str(), l));

    const std::string tmp = path + ".part";
    FILE* f = fopen(tmp.c_str(), "wb");
    XENO_CHECK(f, "cannot write {}", tmp.c_str());
    ceepuq::LayerHeader lh;
    lh.layer = l, lh.E = E, lh.D = D, lh.I = I, lh.seed = seed;
    std::vector<uint64_t> offs((size_t)E * 3, 0);
    XENO_CHECK(fwrite(&lh, sizeof(lh), 1, f) == 1 && fwrite(offs.data(), 8, offs.size(), f) == offs.size(), "write");
    size_t pos = sizeof(lh) + 8 * offs.size();
    auto put = [&](const void* p, size_t n) {
      XENO_CHECK(fwrite(p, 1, n, f) == n, "write {}", tmp.c_str());
      pos += n;
    };
    // zero pad so that the next byte is at a multiple of 64 + `then` (a record after a perm of `then` bytes is aligned)
    auto pad_to = [&](size_t then) {
      static const uint8_t z[64] = {};
      put(z, ceepuq::align_up(pos + then) - then - pos);
    };
    pad_to(0);
    std::vector<uint16_t> perm(I);
    int hist[ceepuq::kMaxK + 1] = {}, n_exact = 0, n_kmap = 0;
    const char* names[3] = {"w1", "w3", "w2"};
    for (int e = 0; e < E; ++e) {
      const Json& ke = Kj[std::to_string(e)];
      XENO_CHECK(ke.is_number(), "{}: no K for expert {}", jpath.c_str(), e);
      const int K = (int)ke.i64();
      if (K == 0) {  // an exact expert of the plan ('g': MXFP4 in the pack's gpu.bin): no record, its offsets stay 0
        ++n_exact;
        continue;
      }
      // K < 0: per-region rates in P_e order (rowalloc): the recipe's perm; else the natural order (P_e = identity)
      XENO_CHECK(K == -1 || (K >= ceepuq::kMinK && K <= ceepuq::kMaxK), "{}: expert {} K {}", jpath.c_str(), e, K);
      if (K < 0) {
        ++n_kmap;
        const StTensor& pt = *need(sf, fmt::format("layers.{}.ffn.experts.{}.perm", l, e), DType::I16, {I});
        std::vector<uint8_t> seen(I, 0);
        for (int j = 0; j < I; ++j) {
          const int v = ((const int16_t*)pt.data)[j];
          XENO_CHECK(v >= 0 && v < I && !seen[v], "{}: expert {} perm[{}] = {} (not a permutation)", jpath.c_str(), e, j, v);
          seen[v] = 1;
          perm[j] = (uint16_t)v;
        }
      } else {
        ++hist[K];
        for (int j = 0; j < I; ++j) perm[j] = (uint16_t)j;
      }
      pad_to(2 * (size_t)I);
      put(perm.data(), 2 * (size_t)I);
      for (int m = 0; m < 3; ++m) {
        const int N = m < 2 ? I : D, Kd = m < 2 ? D : I;
        XENO_CHECK(K == 2 || (N / 16) % 2 == 0, "{} expert {} {}: {} row tiles, odd — no ring pairs", jpath.c_str(), e,
               names[m], N / 16);  // (K < 0: N is a multiple of 128 — whole regions)
        offs[(size_t)e * 3 + m] = pos;
        XENO_CHECK(pos % ceepuq::kAlign == 0, "record alignment");
        const std::vector<uint8_t> rec = build_record(sf, fmt::format("layers.{}.ffn.experts.{}.{}", l, e, names[m]), N, Kd, K);
        put(rec.data(), rec.size());
      }
    }
    XENO_CHECK(fseek(f, sizeof(lh), SEEK_SET) == 0 && fwrite(offs.data(), 8, offs.size(), f) == offs.size() && fclose(f) == 0,
           "write {}", tmp.c_str());
    XENO_CHECK(rename(tmp.c_str(), path.c_str()) == 0, "rename {}", path.c_str());
    const double params = (double)(E - n_exact) * 3 * D * I;  // of the experts that have records
    Json lj = Json::object();
    lj["bytes"] = (int64_t)pos;
    lj["bpw"] = 8.0 * pos / params;
    for (int K = ceepuq::kMinK; K <= ceepuq::kMaxK; ++K) lj[fmt::format("experts_K{}", K)] = (int64_t)hist[K];
    lj["experts_exact"] = (int64_t)n_exact;
    lj["experts_kmap"] = (int64_t)n_kmap;
    lj["seed"] = fmt::format("0x{:x}", (unsigned long long)seed);
    summary[fmt::format("layer{}", l)] = lj;
    const std::string sj = summary.dump(1);
    FILE* g = fopen(sum_path.c_str(), "wb");
    XENO_CHECK(g && fwrite(sj.data(), 1, sj.size(), g) == sj.size() && fclose(g) == 0, "write {}", sum_path.c_str());
    spdlog::info("layer {}: {} experts (per-region rates {}, K2 {}, K3 {}, K4 {}, exact without a record {}), {:.4f} bpw incl. "
           "metadata, {:.2f} GB ({:.1f}s)", l, E, n_kmap, hist[2], hist[3], hist[4], n_exact, 8.0 * pos / params, pos / 1e9,
           now_sec() - t0);
  }
  return 0;
}
