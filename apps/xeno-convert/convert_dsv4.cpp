// DeepSeek-V4.1-Flash: the pack's hf_config is the flat text config (model/dsv4_config.h), FP8 linears in 32x32
// blocks become E8S, routed experts MXFP4 -> F4 / F4I (exact), the Engram n-gram tables row files engram_l<L>.bin
// (config "engram_tables"), the vision tower is skipped. The pack keeps the arch name "dsv4" and DSV4's tensor names.
// --gpu-attn / --gpu-tensors put column-parallel linears whole into gpu.bin (the formats of their node slices).
// Records are submitted in the source's order, shard by shard, so the pack's layout does not depend on the threads.
#include "convert_dsv4.h"

#include <fcntl.h>
#include <fmt/format.h>
#include <spdlog/spdlog.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <regex>

#include "core/check.h"
#include "core/common.h"
#include "dsv4_tensors.h"
#include "io/split.h"
#include "model/dsv4_config.h"

namespace xeno {

// ---- shards

ShardSource::ShardSource(const ConvertArgs& a) : args_(a) {
  Json idx = Json::parse(read_file(a.src + "/model.safetensors.index.json"));
  for (auto& [k, v] : idx["weight_map"].obj()) {
    weight_map_[k] = v.str();
    shards_.insert(v.str());
  }
}

std::vector<std::string> ShardSource::names() const {
  std::vector<std::string> r;
  for (auto& [k, v] : weight_map_) r.push_back(k);
  return r;
}

std::vector<std::string> ShardSource::tensors_in(const std::string& shard) const {
  std::vector<std::string> r;
  for (auto& [k, v] : weight_map_)
    if (v == shard) r.push_back(k);
  return r;
}

std::shared_ptr<StFile> ShardSource::open(const std::string& shard) {
  const std::string p = args_.src + "/" + shard;
  if (args_.stream) {
    ZoneScopedN("wait: shard download");
    bool warned = false;
    while (!file_exists(p + ".done")) {
      if (!warned) spdlog::info("waiting for {} ...", shard);
      warned = true;
      sleep(2);
    }
  }
  return std::make_shared<StFile>(p);
}

void ShardSource::done(const std::string& shard) {
  if (!args_.delete_shards) return;
  const std::string p = args_.src + "/" + shard;
  unlink(p.c_str());
  unlink((p + ".done").c_str());
}

namespace {

// ---- the routed experts' formats and places (--experts f4 | f4i | plan:<json>)

struct ExpertPlan {
  WFmt main = WFmt::F4, drafter = WFmt::F4;
  std::map<std::string, WFmt> per_tensor;  // "l12.e34" -> fmt
  std::set<std::string> gpu;               // "l12.e34" / "l12.shared": GPU-only (full matrices in gpu.bin, exact)
  std::set<std::string> ddr;               // "l12.e34": node slices in the DDR tier (ddr<N>.bin)
  std::set<std::string> omit;              // "l12.e34": not in the pack (a CEEPUQ-coded expert of an allocation plan)
  WFmt get(const std::string& key, bool drafter_layer) const {
    auto it = per_tensor.find(key);
    if (it != per_tensor.end()) return it->second;
    return drafter_layer ? drafter : main;
  }
};

ExpertPlan make_plan(const ConvertArgs& a) {
  ExpertPlan p;
  p.drafter = wfmt_from_name(a.drafter_experts);
  if (a.experts.rfind("plan:", 0) != 0) {
    p.main = wfmt_from_name(a.experts);
    return p;
  }
  Json j = Json::parse(read_file(a.experts.substr(5)));
  p.main = wfmt_from_name(j.get_str("default", "f4"));
  if (j["experts"].is_object())
    for (auto& [k, v] : j["experts"].obj()) p.per_tensor[k] = wfmt_from_name(v.str());
  if (j["gpu"].is_array())
    for (auto& v : j["gpu"].arr()) p.gpu.insert(v.str());
  // an allocation plan: "layers": {"<l>": one character per expert} — 'g' exact in gpu.bin, 'x' exact in the node
  // segments (the default format, f4i), '2'-'4' / 't' CEEPUQ-coded: its records are the CEEPUQ layer file's, the
  // pack does not hold the expert
  if (j["layers"].is_object()) {
    if (!j["default"].is_string()) p.main = WFmt::F4I;
    for (auto& [l, v] : j["layers"].obj()) {
      const std::string& ks = v.str();
      for (size_t e = 0; e < ks.size(); ++e) {
        const std::string key = "l" + l + ".e" + std::to_string(e);
        if (ks[e] == 'g') {
          p.gpu.insert(key);
        } else if (ks[e] != 'x') {
          XENO_CHECK((ks[e] >= '2' && ks[e] <= '4') || ks[e] == 't', "plan layer {} expert {}: '{}' (2, 3, 4, t, x or g)", l,
                     e, ks[e]);
          p.omit.insert(key);
        }
      }
    }
  }
  // a CEEPUQ placement plan's "ddr" list is the CEEPUQ tier the engine places at load, not the pack's DDR tier: only
  // its "gpu" experts (exact, gpu.bin) and the default format concern the converter
  if (j["ddr"].is_array() && j.get_str("kind", "") != "ceepuq_placement")
    for (auto& v : j["ddr"].arr()) p.ddr.insert(v.str());
  return p;
}

// ---- GPU attention (--gpu-attn)

// The matrices the engine's GPU attention reads whole from gpu.bin: the main layers' attention projections (the
// loader views a matrix absent from the nodes in the mapped segment, Dsv4Model::Impl::col). With o_split, wo_b stays
// on the nodes (the GPU gathers it) and wo_a is also written per o group across the nodes (row_linear).
std::string gpu_attn_regex(bool o_split) {
  return std::string(R"(^l[0-9]+\.attn\.(wq_a|wq_b|wkv|wo_a|)") + (o_split ? "" : "wo_b|") +
         R"(compressor\.(wkv|wgate)|indexer\.(wq_b|weights_proj))$)";
}

// ---- Engram tables

// layers.<L>.engram.embed (e4m3 [rows][dim] + e8m0 [rows][dim / 32]) -> <pack>/engram_l<L>.bin, row r = its dim e4m3
// values then their dim / 32 scales (264 B for dim 256: one pread per lookup). 2 x 101 GB in DSV4.1-Flash, beyond
// HBM + DDR next to the experts, so the engine reads a few rows per token through a RowFile. Exact (the checkpoint's
// bytes). --engram-rows writes a full-size SPARSE file with only the listed rows (validation of one token sequence);
// --engram-reuse hard-links an earlier pack's table instead.
void write_engram_table(const ConvertArgs& a, int L, const StFile& f, const StTensor& w, const StTensor& s, Json& cfg) {
  ZoneScopedN("engram table");
  ZoneValue(L);
  XENO_CHECK(w.dtype == DType::F8_E4M3 && s.dtype == DType::F8_E8M0 && w.shape.size() == 2 && s.shape.size() == 2 &&
                 s.shape[0] == w.shape[0] && w.shape[1] == s.shape[1] * 32,
             "layers.{}.engram.embed: expected e4m3 [rows][dim] + e8m0 [rows][dim/32], got {} / {}", L, dtype_name(w.dtype),
             dtype_name(s.dtype));
  const int64_t rows = w.shape[0], dim = w.shape[1], nb = s.shape[1], rb = dim + nb;
  const std::string name = fmt::format("engram_l{}.bin", L), path = a.out + "/" + name;
  Json e = Json::object();
  e["file"] = name;
  e["rows"] = rows;
  e["dim"] = dim;
  e["block"] = (int64_t)32;
  e["row_bytes"] = rb;
  e["format"] = "e4m3 row + e8m0 per 32";
  const std::string reuse = a.engram_reuse.empty() ? "" : a.engram_reuse + "/" + name;
  struct stat rst;
  const auto sp = a.engram_rows.find(L);
  if (!reuse.empty() && sp == a.engram_rows.end() && stat(reuse.c_str(), &rst) == 0) {
    XENO_CHECK((int64_t)rst.st_size == rows * rb, "--engram-reuse: {} has {} bytes, the table needs {}", reuse,
               (long long)rst.st_size, rows * rb);
    unlink(path.c_str());
    XENO_CHECK(g_dry || link(reuse.c_str(), path.c_str()) == 0, "--engram-reuse: link {} -> {}: {}", reuse, path,
               strerror(errno));
    spdlog::info("{}: hard link of {} (--engram-reuse; not rewritten)", name, reuse);
  } else if (sp != a.engram_rows.end()) {  // validation subset: full-size sparse file, only the listed rows written
    const std::vector<int64_t>& rs = sp->second;
    const int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    XENO_CHECK(fd >= 0, "cannot create {}", path);
    XENO_CHECK(ftruncate(fd, (off_t)(rows * rb)) == 0, "truncate {}", path);
    std::vector<uint8_t> row((size_t)rb);
    for (int64_t r : g_dry ? std::vector<int64_t>() : rs) {
      XENO_CHECK(r >= 0 && r < rows, "--engram-rows: layer {} row {} outside [0, {})", L, r, rows);
      memcpy(row.data(), w.data + (size_t)r * dim, dim);
      memcpy(row.data() + dim, s.data + (size_t)r * nb, nb);
      XENO_CHECK(pwrite(fd, row.data(), (size_t)rb, (off_t)(r * rb)) == (ssize_t)rb, "write {}", path);
    }
    XENO_CHECK(close(fd) == 0, "close {}", path);
    spdlog::warn("{}: SPARSE validation table, {} of {} rows written (--engram-rows; every other row reads as zeros)", name,
                 rs.size(), rows);
    e["sparse_rows"] = (int64_t)rs.size();
  } else {
    FILE* o = fopen(path.c_str(), "wb");
    XENO_CHECK(o, "cannot create {}", path);
    const int64_t chunk = 1 << 18;  // rows per write (69 MB at 264 B)
    std::vector<uint8_t> buf(g_dry ? 0 : (size_t)chunk * rb);
    const double t0 = now_sec();
    double next_log = 10e9;
    if (g_dry) XENO_CHECK(ftruncate(fileno(o), (off_t)(rows * rb)) == 0, "truncate {}", path);  // one hole
    for (int64_t r0 = 0; !g_dry && r0 < rows; r0 += chunk) {
      const int64_t n = std::min(chunk, rows - r0);
      for (int64_t r = 0; r < n; ++r) {
        memcpy(&buf[(size_t)r * rb], w.data + (size_t)(r0 + r) * dim, dim);
        memcpy(&buf[(size_t)r * rb + dim], s.data + (size_t)(r0 + r) * nb, nb);
      }
      XENO_CHECK(fwrite(buf.data(), 1, (size_t)n * rb, o) == (size_t)n * rb, "write {}", path);
      for (const StTensor* t : {&w, &s}) {  // drop the source pages behind us (the shard is ~101 GB)
        const size_t rbytes = t == &w ? (size_t)dim : (size_t)nb;
        StTensor part = *t;
        part.data = t->data + (size_t)r0 * rbytes;
        part.bytes = (size_t)n * rbytes;
        f.release(part);
      }
      if ((double)(r0 + n) * rb >= next_log) {
        spdlog::info("  {}: {:.1f} / {:.1f} GB ({:.0f} MB/s)", name, (r0 + n) * (double)rb / 1e9, rows * (double)rb / 1e9,
                     (r0 + n) * (double)rb / 1e6 / (now_sec() - t0));
        next_log += 10e9;
      }
    }
    XENO_CHECK(fclose(o) == 0, "close {}", path);
  }
  cfg["engram_tables"][std::to_string(L)] = e;
}

// ---- the conversion

std::string strip_weight(const std::string& s) {
  return s.size() > 7 && s.substr(s.size() - 7) == ".weight" ? s.substr(0, s.size() - 7) : s;
}

class Dsv4Converter {
 public:
  Dsv4Converter(Converter& cv, ShardSource& src) : cv_(cv), src_(src), a_(cv.args()), nn_(a_.nodes) {}
  void run();
  bool has_engram() const { return cfg_.has("engram_tables"); }

 private:
  // is the tensor converted at all (layer range, drafter, the vision tower)?
  bool wanted(const std::string& n, bool& layer, bool& is_mtp, int& L, std::string& rest) const {
    layer = dsv4_layer_name(n, is_mtp, L, rest);
    if (layer) return is_mtp ? cfg_["drafter"].boolean() : (L >= a_.layer_lo && L <= a_.layer_hi);
    return !dsv4_vision_tensor(n);
  }
  void make_config();
  void shard(const std::string& shard);
  // one shard's tensors, in its index order (the scales and an expert's other matrices are taken with the first)
  struct Shard {
    std::shared_ptr<StFile> f;
    const std::string* name;
    std::set<std::string> done;
    const StTensor& get(const std::string& n) const {
      const StTensor* t = f->find(n);
      XENO_CHECK(t, "missing tensor {} in {}", n, *name);
      return *t;
    }
    const StTensor& take(const std::string& n) {
      done.insert(n);
      return get(n);
    }
  };
  void top_tensor(Shard& sh, const std::string& n, Dsv4Kind kind);
  void layer_tensor(Shard& sh, const std::string& n, Dsv4Kind kind, bool is_mtp, int L, const std::string& rest,
                    const std::string& lpre);
  void expert(Shard& sh, bool is_mtp, int L, const std::string& rest, const std::string& lpre, const std::string& prefix);
  // matrix rows split across the nodes, a record per node (empty slices left out when `skip_empty`)
  template <class Make>
  void per_node(const std::string& nm, const std::vector<std::pair<int64_t, int64_t>>& sl, bool skip_empty, Make make) {
    cv_.submit([this, nm, sl, skip_empty, make] {
      std::vector<OutRec> o;
      for (int nd = 0; nd < nn_; ++nd)
        if (!skip_empty || sl[nd].second > sl[nd].first) o.push_back(make(nm, nd, sl[nd].first, sl[nd].second));
      return o;
    });
  }
  bool gpu_whole(const std::string& nm) const {
    for (const std::regex& re : gpu_re_)
      if (std::regex_search(nm, re)) return true;
    return false;
  }
  // a node matrix that has no whole form in gpu.bin: refused when a --gpu-tensors rule names it
  void not_gpu(const std::string& nm) const {
    XENO_CHECK(!gpu_whole(nm),
               "{}: --gpu-tensors moves row-split linears only (GPU experts and shared experts: the plan's \"gpu\" list)",
               nm);
  }
  // a column-parallel linear of N rows: whole in gpu.bin when a GPU rule names it (with `o_groups`, a main layer's
  // wo_a under --o-split, also per o group across the nodes), else its rows across the nodes
  template <class Make>
  void row_linear(const std::string& nm, int64_t N, bool skip_empty, bool o_groups, Make make);

  Converter& cv_;
  ShardSource& src_;
  const ConvertArgs& a_;
  const int nn_;
  Json cfg_ = Json::object();
  ExpertPlan plan_;
  Json expert_fmt_ = Json::object();
  int64_t n_skipped_ = 0;
  std::vector<std::regex> gpu_re_;  // --gpu-tensors and --gpu-attn rules
  int o_groups_ = 0;                // --gpu-attn --o-split: wo_a's o groups (the config's o_groups)
  int64_t n_gpu_whole_ = 0;
};

template <class Make>
void Dsv4Converter::row_linear(const std::string& nm, int64_t N, bool skip_empty, bool o_groups, Make make) {
  if (!gpu_whole(nm)) return per_node(nm, split_rows(N, nn_), skip_empty, make);
  ++n_gpu_whole_;
  const int G = o_groups ? o_groups_ : 0;
  XENO_CHECK(G == 0 || (N % G == 0 && N / G % 16 == 0), "{}: {} rows in {} o groups (--o-split: whole 16-row panels)",
             nm, N, G);
  cv_.submit([this, nm, N, G, make] {
    std::vector<OutRec> o{make(nm, kSegGpu, 0, N)};
    // "<nm>.g<g>": group g's rows [g R, (g + 1) R) split across the nodes by panels; meta rows are wo_a's
    const int64_t R = G ? N / G : 0, P = R / 16;
    for (int g = 0; g < G; ++g)
      for (int nd = 0; nd < nn_; ++nd) {
        const int64_t r0 = g * R + P * nd / nn_ * 16, r1 = g * R + P * (nd + 1) / nn_ * 16;
        if (r1 > r0) o.push_back(make(fmt::format("{}.g{}", nm, g), nd, r0, r1));
      }
    return o;
  });
}

void Dsv4Converter::make_config() {
  // config.json nests the text model under text_config: the pack stores it flat (dsv4_text_config), so
  // Dsv4Config::from_hf reads the pack's hf_config unchanged
  const std::vector<std::string> all_names = src_.names();
  Json hf = dsv4_text_config(Json::parse(read_file(a_.src + "/config.json")), &all_names);
  cfg_["arch"] = "dsv4";
  cfg_["hf_config"] = hf;
  const int n_layers = (int)hf["num_hidden_layers"].i64();
  cfg_["n_layers_converted_lo"] = (int64_t)a_.layer_lo;
  cfg_["n_layers_converted_hi"] = (int64_t)std::min(a_.layer_hi, n_layers - 1);
  cfg_["drafter"] = !a_.no_drafter && hf.get_int("dspark_block_size", 0) > 0;
  if (a_.dry_run) cfg_["dry_run"] = true;  // sparse segments: the weights are zeros (sizes / accounting only)
  if (!a_.node_weights.empty()) {
    Json w = Json::array();
    for (double v : a_.node_weights) w.push_back(Json(v));
    cfg_["node_weights"] = w;
  }
  if (!a_.ddr_tensors_set) {  // the embedding in the DDR tier
    (void)Dsv4Config::from_hf(hf);  // refuses a DeepSeek-V4 checkpoint
    cv_.ddr.regex.emplace_back("^embed$");
    spdlog::info("DSV4.1: the token embedding goes to the DDR tier (--ddr-tensors none keeps it in node memory)");
  }
  plan_ = make_plan(a_);
  cv_.ddr.experts = plan_.ddr;
  for (const std::string& re : a_.gpu_tensors) gpu_re_.emplace_back(re);
  if (a_.gpu_attn) {
    gpu_re_.emplace_back(gpu_attn_regex(a_.o_split));
    if (a_.o_split) o_groups_ = Dsv4Config::from_hf(hf).o_groups;
  }
}

void Dsv4Converter::run() {
  ZoneScopedN("convert dsv4");
  make_config();
  for (const std::string& s : src_.shards()) shard(s);
  if (n_skipped_) spdlog::info("skipped {} vision tensors (vision.*, aligner.*, image_*, ffn.gate.bias_vl)", n_skipped_);
  if (!gpu_re_.empty()) {
    if (n_gpu_whole_) spdlog::info("{} matrices whole in gpu.bin (--gpu-attn / --gpu-tensors)", n_gpu_whole_);
    else spdlog::warn("--gpu-attn / --gpu-tensors: no matrix of the converted layers matches");
  }
  cfg_["expert_formats"] = expert_fmt_;
  if (!plan_.gpu.empty()) {
    Json g = Json::array();
    for (auto& k : plan_.gpu) g.push_back(Json(k));
    cfg_["gpu_experts"] = g;
  }
  if (!plan_.ddr.empty()) {
    Json g = Json::array();
    for (auto& k : plan_.ddr) g.push_back(Json(k));
    cfg_["ddr_experts"] = g;
  }
  cv_.writer().set_config(cfg_);
}

void Dsv4Converter::shard(const std::string& shard) {
  ZoneScopedN("shard");
  ZoneText(shard.data(), shard.size());
  const std::vector<std::string> names = src_.tensors_in(shard);
  bool needed = false;
  for (auto& n : names) {
    bool layer, is_mtp;
    int L;
    std::string rest;
    needed |= wanted(n, layer, is_mtp, L, rest);
  }
  if (!needed) {
    spdlog::info("skip {}", shard);
    for (auto& n : names) n_skipped_ += dsv4_vision_tensor(n);
    src_.done(shard);
    return;
  }
  Shard sh{src_.open(shard), &shard, {}};
  spdlog::info("converting {} ({} tensors)", shard, names.size());
  const double t0 = now_sec();
  for (const std::string& n : names) {
    if (sh.done.count(n)) continue;
    bool layer = false, is_mtp = false;
    int L = -1;
    std::string rest;
    if (!wanted(n, layer, is_mtp, L, rest)) {
      n_skipped_ += dsv4_vision_tensor(n);
      sh.done.insert(n);
      continue;
    }
    const std::string src_rest = layer ? rest : n;  // checkpoint name below the layer prefix
    rest = layer ? dsv4_canonical_rest(rest) : n;   // DSV4.1 markov_head.{embed,head} -> markov_w1 / markov_w2
    const Dsv4Kind kind = dsv4_classify(rest, layer, sh.get(n).dtype);
    XENO_CHECK(kind != Dsv4Kind::Unknown, "{}: {} {} bytes has no conversion rule (dsv4_tensors.h dsv4_classify)", n,
               dtype_name(sh.get(n).dtype), sh.get(n).bytes);
    if (!layer) top_tensor(sh, n, kind);
    else layer_tensor(sh, n, kind, is_mtp, L, rest, n.substr(0, n.size() - src_rest.size()));
  }
  cv_.flush();
  for (auto& n : names) XENO_CHECK(sh.done.count(n) || n.find(".scale") != std::string::npos, "unhandled tensor {}", n);
  sh.f.reset();
  src_.done(shard);
  size_t bytes = 0;
  for (int i = -1; i < nn_; ++i) bytes += cv_.writer().seg_bytes(i);
  spdlog::info("  {} done in {:.1f}s; pack so far: {}", shard, now_sec() - t0, human_bytes((double)bytes));
}

void Dsv4Converter::top_tensor(Shard& sh, const std::string& n, Dsv4Kind kind) {
  if (kind == Dsv4Kind::Skip) {
    ++n_skipped_;
    sh.done.insert(n);
  } else if (kind == Dsv4Kind::Embed && a_.embed_file) {
    not_gpu("embed");
    write_embed_file(a_.out, sh.take(n), cfg_);
  } else if (kind == Dsv4Kind::Embed) {
    not_gpu("embed");
    const StTensor* t = &sh.take(n);
    const auto sl = split_rows(t->shape[0], nn_);
    for (int nd = 0; nd < nn_; ++nd)
      cv_.submit([t, nd, sl] {
        return std::vector<OutRec>{raw_copy("embed", nd, *t, t->data + sl[nd].first * t->shape[1] * 2,
                                            sl[nd].second - sl[nd].first, t->shape[1] * 2,
                                            slice_meta(sl[nd].first, sl[nd].second, t->shape[0]))};
      });
  } else if (kind == Dsv4Kind::Head) {
    not_gpu("head");
    const StTensor* t = &sh.take(n);
    const auto sl = split_rows(t->shape[0], nn_);
    for (int nd = 0; nd < nn_; ++nd)
      cv_.submit([t, nd, sl] { return std::vector<OutRec>{bf16_rows("head", nd, *t, sl[nd].first, sl[nd].second)}; });
  } else {  // TopF32: replicated fp32
    const StTensor* t = &sh.take(n);
    cv_.submit([t, nm = strip_weight(n)] { return std::vector<OutRec>{raw_f32(nm, kSegCommon, *t)}; });
  }
}

void Dsv4Converter::expert(Shard& sh, bool is_mtp, int L, const std::string& rest, const std::string& lpre,
                           const std::string& prefix) {
  const size_t e_end = rest.find('.', 12);
  const int E = std::stoi(rest.substr(12, e_end - 12));
  const std::string w = rest.substr(e_end + 1, 2);
  const std::string base = "ffn.experts." + std::to_string(E) + "." + w;
  const StTensor* tw = &sh.take(lpre + base + ".weight");
  const StTensor* ts = &sh.take(lpre + base + ".scale");
  const std::string key = prefix + "e" + std::to_string(E);
  const std::string nm = key + "." + w;
  not_gpu(nm);
  const int64_t N = tw->shape[0];
  if (!is_mtp && plan_.omit.count(key)) {  // CEEPUQ-coded (allocation plan): its records live in the layer file
    expert_fmt_[key] = "ceepuq";
    return;
  }
  Converter* cv = &cv_;
  if (!is_mtp && plan_.gpu.count(key)) {  // GPU-only expert: full exact MXFP4 matrix in gpu.bin
    expert_fmt_[key] = "gpu";
    cv_.submit([cv, tw, ts, nm, N] { return std::vector<OutRec>{expert_rows(*cv, nm, kSegGpu, WFmt::F4, *tw, *ts, 0, N)}; });
    return;
  }
  const WFmt fmt = plan_.get(key, is_mtp);
  expert_fmt_[key] = wfmt_name(fmt);
  // w1/w3 (intermediate rows): node-weighted, dithered per expert; w2 (output rows): balanced — the MoE down phase
  // needs one split shared by every expert
  const auto sl = w == "w2" ? panel_split(N, nn_)
                            : panel_split_dither(N, nn_, a_.node_weights, expert_phase(L + (is_mtp ? 1000 : 0), E));
  per_node(nm, sl, false, [cv, fmt, tw, ts](const std::string& name, int nd, int64_t r0, int64_t r1) {
    return expert_rows(*cv, name, nd, fmt, *tw, *ts, r0, r1);
  });
}

void Dsv4Converter::layer_tensor(Shard& sh, const std::string& n, Dsv4Kind kind, bool is_mtp, int L,
                                 const std::string& rest, const std::string& lpre) {
  const std::string prefix = (is_mtp ? "d" : "l") + std::to_string(L) + ".";
  if (kind == Dsv4Kind::Skip) {
    ++n_skipped_;
    sh.done.insert(n);
    return;
  }
  if (kind == Dsv4Kind::Expert) return expert(sh, is_mtp, L, rest, lpre, prefix);
  if (kind == Dsv4Kind::Scale) return;  // consumed with its weight
  if (kind == Dsv4Kind::EngramTable) {
    XENO_CHECK(!is_mtp, "{}: Engram in a DSpark block", n);
    write_engram_table(a_, L, *sh.f, sh.take(n), sh.take(lpre + "engram.embed.scale"), cfg_);
    return;
  }
  const StTensor* t = &sh.take(n);
  const std::string stem = strip_weight(rest);
  const std::string nm = prefix + stem;
  if (kind != Dsv4Kind::Fp8ColPar && kind != Dsv4Kind::Bf16ColPar && kind != Dsv4Kind::SmallF32) not_gpu(nm);
  auto scale_of = [&] { return &sh.take(n.substr(0, n.size() - 7) + ".scale"); };
  auto e8 = [t](const StTensor* ts) {
    return [t, ts](const std::string& name, int nd, int64_t r0, int64_t r1) { return e8_rows(name, nd, *t, *ts, r0, r1); };
  };
  if (kind == Dsv4Kind::SharedFp8 && !is_mtp && plan_.gpu.count(prefix + "shared")) {
    // GPU-only shared expert: full FP8 matrix in gpu.bin
    const StTensor* ts = scale_of();
    cv_.submit([t, ts, nm] { return std::vector<OutRec>{e8_rows(nm, kSegGpu, *t, *ts, 0, t->shape[0])}; });
  } else if (kind == Dsv4Kind::SharedFp8) {
    // shared expert: the routed experts' node split (w2 balanced, w1/w3 weighted + dithered)
    const StTensor* ts = scale_of();
    const auto sl = stem == "ffn.shared_experts.w2"
                        ? panel_split(t->shape[0], nn_)
                        : panel_split_dither(t->shape[0], nn_, a_.node_weights, expert_phase(L + (is_mtp ? 1000 : 0), 4096));
    per_node(nm, sl, true, e8(ts));
  } else if (kind == Dsv4Kind::Fp8ColPar) {
    // every other FP8 linear is column-parallel (heads / groups split evenly across nodes)
    row_linear(nm, t->shape[0], false, !is_mtp && stem == "attn.wo_a", e8(scale_of()));
  } else if (kind == Dsv4Kind::Bf16ColPar) {
    row_linear(nm, t->shape[0], true, false,
               [t](const std::string& name, int nd, int64_t r0, int64_t r1) { return bf16_rows(name, nd, *t, r0, r1); });
  } else if (kind == Dsv4Kind::HcFn) {
    const int64_t K = t->shape[1];
    const int nn = nn_;
    cv_.submit([t, nm, K, nn] {
      std::vector<OutRec> o;
      for (int nd = 0; nd < nn; ++nd) o.push_back(f32_cols(nm, nd, *t, K * nd / nn, K * (nd + 1) / nn));
      return o;
    });
  } else if (kind == Dsv4Kind::MarkovW1) {
    const auto sl = split_rows(t->shape[0], nn_);
    for (int nd = 0; nd < nn_; ++nd)
      cv_.submit([t, nd, sl, nm] {
        return std::vector<OutRec>{raw_copy(nm, nd, *t, t->data + sl[nd].first * t->shape[1] * 2,
                                            sl[nd].second - sl[nd].first, t->shape[1] * 2,
                                            slice_meta(sl[nd].first, sl[nd].second, t->shape[0]))};
      });
  } else {
    // SmallF32 (dsv4_classify's closed list: norms, biases, sinks, hc base/scale, confidence head): replicated fp32
    cv_.submit([t, nm] { return std::vector<OutRec>{raw_f32(nm, kSegCommon, *t)}; });
  }
}

}  // namespace

bool convert_dsv4(Converter& cv, ShardSource& src) {
  Dsv4Converter c(cv, src);
  c.run();
  return c.has_engram();
}

void copy_aux(const ConvertArgs& a) {
  for (const char* f : {"tokenizer.json", "tokenizer_config.json", "config.json", "generation_config.json", "chat_template.jinja"}) {
    const std::string p = a.src + "/" + f;
    if (!file_exists(p)) continue;
    const std::string d = read_file(p);
    FILE* o = fopen((a.out + "/" + f).c_str(), "wb");
    fwrite(d.data(), 1, d.size(), o);
    fclose(o);
  }
}

}  // namespace xeno
