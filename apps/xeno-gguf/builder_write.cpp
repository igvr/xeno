// The pack's files: manifest.json (every tensor's place and GGUF source rows), the Engram tables' config and hash
// metadata, serve.json; and the comparison with a Strata index (--check-index). Paths in the pack are relative to it,
// so the pack and its sources move together.
#include <fmt/format.h>
#include <spdlog/spdlog.h>
#include <sys/stat.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <tuple>

#include "builder.h"
#include "core/check.h"
#include "core/common.h"
#include "core/trace.h"

namespace xeno {

namespace {
// an absolute path as the pack in `dir` names it: relative to the pack (the base without symlinks, so the kernel
// resolves the ".." steps the way they were computed)
std::string pack_rel(const std::string& p, const std::string& dir) {
  const std::filesystem::path base = std::filesystem::weakly_canonical(std::filesystem::absolute(dir));
  const std::string r = std::filesystem::path(p).lexically_relative(base).string();
  return r.empty() ? p : r;
}

void write_file(const std::string& path, const std::string& d) {
  FILE* f = fopen(path.c_str(), "wb");
  XENO_CHECK(f && fwrite(d.data(), 1, d.size(), f) == d.size() && fclose(f) == 0, "write {}", path);
}
}  // namespace

// ---- Engram

// Engram hash metadata (model/engram.h EngramMeta::load) from the GGUF's tensors, or from its metadata arrays
// (llama.cpp's names: ple.layer_multipliers, ple.head_vocab_sizes = the primes, ple.head_offsets, engram.token_map)
bool Builder::has_engram_meta() const { return g.find("engram_token_map.weight") || g.has("deepseek41.engram.token_map"); }

void Builder::write_engram_meta(const std::string& path) {
  const int L = (int)c.engram_layers.size(), N = c.engram_max_ngram, C = (N - 1) * c.engram_heads;
  std::vector<int32_t> map(c.vocab);
  std::vector<int64_t> tabs[3];  // multipliers [L][N], primes [L][C], offsets [L][C]
  if (g.find("engram_token_map.weight")) {
    const GgufTensor &tm = need("engram_token_map.weight"), &pr = need("engram_primes.weight"), &of = need("engram_offsets.weight"),
                     &mu = need("engram_multipliers.weight");
    XENO_CHECK(tm.type == GG_I32 && tm.elements() == c.vocab && pr.type == GG_I64 && pr.elements() == (int64_t)L * C &&
                   of.type == GG_I64 && of.elements() == (int64_t)L * C && mu.type == GG_I64 && mu.elements() == (int64_t)L * N,
               "Engram metadata tensors: token map {} x {}, primes {} x {}, offsets x {}, multipliers x {} ({} layers, "
               "{}-grams, {} columns)",
               gg_type_name(tm.type), tm.elements(), gg_type_name(pr.type), pr.elements(), of.elements(), mu.elements(), L, N, C);
    g.read(tm, 0, map.data(), map.size() * 4);
    const GgufTensor* src[3] = {&mu, &pr, &of};
    for (int i = 0; i < 3; ++i) {
      tabs[i].resize(src[i]->elements());
      g.read(*src[i], 0, tabs[i].data(), tabs[i].size() * 8);
    }
  } else {
    const std::vector<int64_t> tmv = g.get_ints("deepseek41.engram.token_map");
    tabs[0] = g.get_ints("deepseek41.ple.layer_multipliers");
    tabs[1] = g.get_ints("deepseek41.ple.head_vocab_sizes");
    tabs[2] = g.get_ints("deepseek41.ple.head_offsets");
    XENO_CHECK((int64_t)tmv.size() == c.vocab && (int64_t)tabs[0].size() == (int64_t)L * N &&
                   (int64_t)tabs[1].size() == (int64_t)L * C && (int64_t)tabs[2].size() == (int64_t)L * C,
               "Engram metadata arrays: token map {}, multipliers {}, primes {}, offsets {} ({} layers, {}-grams, {} columns)",
               tmv.size(), tabs[0].size(), tabs[1].size(), tabs[2].size(), L, N, C);
    for (int64_t v = 0; v < c.vocab; ++v) map[v] = (int32_t)tmv[v];
    // llama.cpp's offsets run over the layers' tables one after the other (one table of all rows); ours per layer
    int64_t before = 0;
    for (int l = 0; l < L; ++l) {
      XENO_CHECK(tabs[2][(size_t)l * C] == before, "ple.head_offsets: layer {} starts at {}, its tables at {}", l,
                 tabs[2][(size_t)l * C], before);
      for (int j = 0; j < C; ++j) tabs[2][(size_t)l * C + j] -= before;
      before += c.engram_rows[l];
    }
  }
  std::vector<uint8_t> b;
  auto put = [&](const void* p, size_t n) { b.insert(b.end(), (const uint8_t*)p, (const uint8_t*)p + n); };
  auto u32 = [&](uint32_t v) { put(&v, 4); };
  auto i64 = [&](int64_t v) { put(&v, 8); };
  put("XENGMETA", 8);
  u32(1), u32(L), u32(N), u32(c.engram_heads), u32(c.engram_head_dim), u32(c.vocab), u32(c.engram_compressed_vocab), u32(c.engram_pad);
  u32((uint32_t)map[c.engram_pad]);
  i64(c.engram_vocab);
  for (int l : c.engram_layers) u32(l);
  for (int64_t r : c.engram_rows) i64(r);
  for (const std::vector<int64_t>& v : tabs) put(v.data(), v.size() * 8);
  put(map.data(), map.size() * 4);
  uint64_t h = 0xCBF29CE484222325ull;  // FNV-1a of everything before it
  for (uint8_t x : b) h = (h ^ x) * 0x100000001B3ull;
  put(&h, 8);
  write_file(path, std::string((const char*)b.data(), b.size()));
}

// The Engram tables stay in their file: config "engram_tables" names its rows (the GGUF's, or --engram-pack's row
// files), and engram_meta.bin goes beside the manifest.
void Builder::engram_config(const std::string& out, Json& cfg) {
  if (!a.engram_pack.empty() && !c.engram_layers.empty()) {
    const Json other = Json::parse(read_file(a.engram_pack + "/manifest.json"));
    const Json& src = other["config"]["engram_tables"];
    Json et = Json::object();
    for (size_t i = 0; i < c.engram_layers.size(); ++i) {
      const std::string key = std::to_string(c.engram_layers[i]);
      XENO_CHECK(src.is_object() && src.has(key) && src[key].get_int("rows", -1) == c.engram_rows[i] &&
                     src[key].get_int("dim", -1) == c.engram_head_dim,
                 "{}: no Engram table of layer {} with {} rows of {}", a.engram_pack, key, c.engram_rows[i], c.engram_head_dim);
      Json e = src[key];
      const std::string file = e["file"].str();
      e["file"] = pack_rel(!file.empty() && file[0] == '/' ? file : abs_path(a.engram_pack + "/" + file), out);
      et[key] = e;
    }
    cfg["engram_tables"] = et;
    cfg["engram_source"] = pack_rel(abs_path(a.engram_pack), out);
    if (has_engram_meta()) write_engram_meta(out + "/engram_meta.bin");
    else if (file_exists(a.engram_pack + "/engram_meta.bin"))  // a GGUF without the hash metadata: the tables' own
      write_file(out + "/engram_meta.bin", read_file(a.engram_pack + "/engram_meta.bin"));
    else
      spdlog::warn("neither the GGUF nor {} has the Engram hash metadata: {}/engram_meta.bin is needed before the pack runs",
                   a.engram_pack, out);
    spdlog::info("Engram rows from {} (the GGUF's own tables are not read)", a.engram_pack);
  } else if (have_engram) {
    Json et = Json::object();
    for (size_t i = 0; i < c.engram_layers.size(); ++i) {
      const GgufTensor& t = need("engram:blk." + std::to_string(c.engram_layers[i]) + ".engram_embd.weight");
      XENO_CHECK(t.type == GG_IQ4_NL && t.dims.size() == 2 && t.dims[0] == c.engram_head_dim && t.dims[1] == c.engram_rows[i],
                 "{}: {} [{}][{}], expected IQ4_NL [{}][{}]", t.name, gg_type_name(t.type), t.dims.back(), t.dims[0],
                 c.engram_rows[i], c.engram_head_dim);
      Json e = Json::object();
      e["file"] = pack_rel(files[t.file], out);
      e["offset"] = (int64_t)t.offset;
      e["rows"] = t.dims[1];
      e["dim"] = t.dims[0];
      e["block"] = (int64_t)32;
      e["row_bytes"] = (int64_t)gg_bytes(t.type, t.dims[0]);
      e["format"] = "iq4_nl";
      et[std::to_string(c.engram_layers[i])] = e;
    }
    cfg["engram_tables"] = et;
    if (has_engram_meta()) write_engram_meta(out + "/engram_meta.bin");
    else spdlog::warn("the GGUF carries no Engram hash metadata: {}/engram_meta.bin is needed before the pack runs", out);
  }
}

// ---- the manifest

// Places every record (4 KiB aligned in its segment, in the order made: layer by layer) and returns the manifest's
// text, written by hand (a third of a million tensors). total / ddr_total: the bytes of all records / of the DDR tier.
std::string Builder::manifest(const std::string& out, const Json& cfg, size_t* total, size_t* ddr_total) {
  ZoneScopedN("manifest");
  std::vector<size_t> seg(nn, 0), ddr(nn, 0);
  size_t common = 0, gpu = 0;
  for (Rec& r : recs) {
    size_t& s = r.t.seg == kSegGpu ? gpu : r.t.seg == kSegCommon ? common : r.t.ddr ? ddr[r.t.seg] : seg[r.t.seg];
    r.t.offset = round_up<size_t>(s, 4096);
    s = r.t.offset + r.t.bytes;
  }
  std::string m = "{\n \"format\": \"xpk1\",\n \"nnodes\": " + std::to_string(nn) + ",\n \"config\": " + cfg.dump() + ",\n";
  m += " \"source\": {\"kind\": \"gguf\", \"files\": [";
  for (size_t i = 0; i < files.size(); ++i) m += (i ? ", " : "") + Json(pack_rel(files[i], out)).dump();
  m += "]},\n \"segment_bytes\": [";
  for (int n = 0; n < nn; ++n) m += std::to_string(round_up<size_t>(seg[n], 4096)) + ", ";
  m += std::to_string(round_up<size_t>(common, 4096)) + "],\n";
  if (gpu) m += " \"gpu_segment_bytes\": " + std::to_string(round_up<size_t>(gpu, 4096)) + ",\n";
  *ddr_total = 0;
  for (size_t s : ddr) *ddr_total += s;
  if (*ddr_total) {
    m += " \"ddr_segment_bytes\": [";
    for (int n = 0; n < nn; ++n) m += (n ? ", " : "") + std::to_string(round_up<size_t>(ddr[n], 4096));
    m += "],\n";
  }
  m += " \"tensors\": [\n";
  bool first = true;
  *total = 0;
  for (const Rec& r : recs) {
    const PackTensorInfo& t = r.t;
    *total += t.bytes;
    std::string j = fmt::format("  {{\"name\": {}, \"seg\": {}, {}\"offset\": {}, \"bytes\": {}, ", Json(t.name).dump(), t.seg,
                                t.ddr ? "\"tier\": \"ddr\", " : "", t.offset, t.bytes);
    if (t.packed) {
      j += fmt::format("\"fmt\": \"{}\", \"N\": {}, \"K\": {}, ", wfmt_name(t.fmt), t.N, t.K);
    } else {
      j += "\"dtype\": \"" + t.dtype + "\", \"shape\": [";
      for (size_t i = 0; i < t.shape.size(); ++i) j += (i ? ", " : "") + std::to_string(t.shape[i]);
      j += "], ";
    }
    if (!t.meta.is_null()) j += "\"meta\": " + t.meta.dump() + ", ";
    j += fmt::format("\"src\": [{}, {}, \"{}\", {}, {}, \"{}\"", t.src.file, t.src.off, gg_type_name(t.src.type), t.src.rows,
                     t.src.K, t.src.op);
    if (t.src.op == "cols") j += fmt::format(", {}, {}", t.src.c0, t.src.c1);
    j += "]}";
    m += (first ? "" : ",\n") + j;
    first = false;
  }
  m += "\n ]\n}\n";
  return m;
}

void Builder::write(const std::string& out) {
  ZoneScopedN("write pack");
  mkdir(out.c_str(), 0755);
  std::set<std::string> ddr_list;
  to_gpu();
  place(ddr_list);
  Json cfg = Json::object();
  cfg["arch"] = "dsv4";
  cfg["hf_config"] = hf;
  cfg["n_layers_converted_lo"] = (int64_t)std::max(0, a.layer_lo);
  cfg["n_layers_converted_hi"] = (int64_t)std::min(c.n_layers - 1, a.layer_hi);
  cfg["drafter"] = have_drafter && !a.no_drafter;
  cfg["source_model"] = g.get_str("general.name", "");
  if (a.dry_run) cfg["dry_run"] = true;
  engram_config(out, cfg);
  if (!ddr_list.empty()) {
    Json d = Json::array();
    for (const std::string& k : ddr_list) d.push_back(Json(k));
    cfg["ddr_experts"] = d;
  }
  size_t total = 0, ddr_total = 0;
  const std::string m = manifest(out, cfg, &total, &ddr_total);
  write_file(out + "/manifest.json", m);
  // the served settings (the CLI's defaults for this pack): the model's 1M context, prefill in chunks of 2048 rows,
  // approximate prefill that runs the layers after the last kv source on a prompt's last 256 rows (--prefill-keep)
  const std::string sj = out + "/serve.json";
  if (!file_exists(sj)) write_file(sj, "{\n  \"context\": 1048576,\n  \"prefill-chunk\": 2048,\n  \"prefill-keep\": 256\n}\n");
  spdlog::info("pack written: {} ({} tensors over {} GGUF files, {} in memory when loaded, {} of it DDR tier; manifest {})", out,
               recs.size(), files.size(), human_bytes((double)total), human_bytes((double)ddr_total), human_bytes((double)m.size()));
}

// ---- --check-index

// Strata's tensors.txt: "file <n> <path>" lines, then "t <name> <TYPE> <file> <offset> <bytes> <dims..>" lines.
int Builder::check_index(const std::string& path) {
  ZoneScopedN("check index");
  const std::string txt = read_file(path);
  std::map<int, int> file_of;  // the index's file number -> ours
  using Where = std::tuple<int, uint64_t, uint64_t, uint32_t>;  // file, offset, bytes, type
  std::map<std::string, Where> want;                            // by checkpoint name
  size_t pos = 0;
  while (pos < txt.size()) {
    const size_t e = std::min(txt.find('\n', pos), txt.size());
    const std::string line = txt.substr(pos, e - pos);
    pos = e + 1;
    char name[512], ty[64];
    int fi;
    unsigned long long off, by;
    if (sscanf(line.c_str(), "file %d %511s", &fi, name) == 2) {
      const std::string base = std::string(name).substr(std::string(name).rfind('/') + 1);
      for (size_t k = 0; k < files.size(); ++k)
        if (ends_with(files[k], "/" + base)) file_of[fi] = (int)k;
    } else if (sscanf(line.c_str(), "t %511s %63s %d %llu %llu", name, ty, &fi, &off, &by) == 5) {
      want[name] = {file_of.count(fi) ? file_of[fi] : -1, off, by, gg_type_from_name(ty)};
    }
  }
  // our records under their checkpoint names: the node slices of a matrix joined
  std::map<std::string, Where> got;
  for (const Rec& r : recs) {
    std::string n = r.t.name;
    const size_t d = n.find('.');
    if (d != std::string::npos && (n[0] == 'l' || n[0] == 'd') && n.find_first_not_of("0123456789", 1) == d)
      n = (n[0] == 'l' ? "layers." : "mtp.") + n.substr(1);
    const size_t ep = n.find(".e");
    if (ep != std::string::npos && isdigit((unsigned char)n[ep + 2]) && n.find(".w", ep) != std::string::npos)
      n = n.substr(0, ep) + ".ffn.experts." + n.substr(ep + 2);
    const uint64_t by = (uint64_t)r.t.src.rows * gg_bytes(r.t.src.type, r.t.src.K);
    auto it = got.find(n);
    if (it == got.end()) {
      got[n] = {r.t.src.file, r.t.src.off, by, r.t.src.type};
    } else if (r.t.src.op != "cols") {
      std::get<1>(it->second) = std::min(std::get<1>(it->second), r.t.src.off);
      std::get<2>(it->second) += by;
    }
  }
  // the index's names for what the pack names differently
  auto index_name = [](std::string n) {
    static const std::pair<const char*, const char*> ren[] = {{".markov_head.markov_w1", ".markov_head.embed.weight"},
                                                              {".markov_head.markov_w2", ".markov_head.head.weight"}};
    for (auto& [from, to] : ren)
      if (ends_with(n, from)) return n.substr(0, n.size() - strlen(from)) + to;
    return n;
  };
  int bad = 0, seen = 0;
  for (const auto& [n0, v] : got) {
    const std::string n = index_name(n0);
    const auto [fi, off, by, ty] = v;
    auto it = want.find(n);
    if (it == want.end()) it = want.find(n + ".weight");
    if (it == want.end() && ends_with(n, "attn.wo_a")) {  // the index lists the o groups one by one
      uint64_t tot = 0, lo = ~0ull;
      int f0 = -1;
      uint32_t t0 = 0;
      for (int s = 0;; ++s) {
        auto is = want.find(n + ".slice." + std::to_string(s) + ".weight");
        if (is == want.end()) break;
        tot += std::get<2>(is->second), lo = std::min<uint64_t>(lo, std::get<1>(is->second));
        f0 = std::get<0>(is->second), t0 = std::get<3>(is->second);
      }
      if (f0 != fi || lo != off || tot != by || t0 != ty) {
        ++bad;
        fmt::print("DIFFER {}: slices {}/{}/{}, ours {}/{}/{}\n", n, f0, lo, tot, fi, off, by);
      }
      ++seen;
      continue;
    }
    if (it == want.end()) {
      ++bad;
      fmt::print("NOT IN INDEX {}\n", n);
      continue;
    }
    ++seen;
    const auto [wf, woff, wby, wty] = it->second;
    if (wf != fi || woff != off || wby != by || wty != ty) {
      ++bad;
      fmt::print("DIFFER {}: index file {} offset {} bytes {} {}, ours {} {} {} {}\n", it->first, wf, woff, wby,
                 gg_type_name(wty), fi, off, by, gg_type_name(ty));
    }
  }
  fmt::print("{} tensors compared with {}: {}\n", seen, path, bad ? fmt::format("{} DIFFER", bad) : std::string("all agree"));
  return bad ? 1 : 0;
}

}  // namespace xeno
