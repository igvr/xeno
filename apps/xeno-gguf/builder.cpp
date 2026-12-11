// The config from the GGUF metadata and every tensor's records. Tensor names are the checkpoint's as xeno-convert
// stores them (apps/xeno-convert/dsv4_tensors.h): blk.<L>.* -> l<L>.*, the drafter file's blk.<i>.* -> d<i>.*.
// Formats: a GGUF type's own panel format (kernels/cpu/gguf_quants.h), MXFP4 -> F4, BF16 -> BF16 panels, the small
// fp32 tensors replicated. The token embedding stays in its GGUF rows (DDR tier).
#include "builder.h"

#include <dirent.h>
#include <spdlog/spdlog.h>
#include <sys/stat.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <initializer_list>
#include <tuple>
#include <utility>

#include "core/check.h"
#include "core/common.h"
#include "core/trace.h"
#include "io/split.h"
#include "kernels/cpu/gguf_quants.h"

namespace xeno {

// ---- files and paths

std::vector<std::string> list_dir(const std::string& d) {
  std::vector<std::string> v;
  DIR* dir = opendir(d.c_str());
  if (!dir) return v;
  while (dirent* e = readdir(dir))
    if (e->d_name[0] != '.') v.push_back(e->d_name);
  closedir(dir);
  std::sort(v.begin(), v.end());
  return v;
}

bool ends_with(const std::string& s, const std::string& suf) {
  return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

bool is_dir(const std::string& p) {
  struct stat st;
  return stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

std::string abs_path(const std::string& p) {
  struct stat st;
  XENO_CHECK(stat(p.c_str(), &st) == 0, "{}: {}", p, strerror(errno));
  return std::filesystem::absolute(p).lexically_normal().string();
}

std::string first_shard(const std::string& d) {
  std::string one;
  int n = 0;
  for (const std::string& f : list_dir(d)) {
    if (!ends_with(f, ".gguf")) continue;
    if (f.find("-00001-of-") != std::string::npos) return d + "/" + f;
    one = d + "/" + f, ++n;
  }
  XENO_CHECK(n == 1, "{}: {} .gguf files and none named -00001-of-<N>: pass the model's first shard", d, n);
  return one;
}

// ---- records

const GgufTensor& Builder::need(const std::string& name) {
  const GgufTensor* t = g.find(name);
  XENO_CHECK(t, "the GGUF has no tensor {}", name);
  return *t;
}

Json Builder::slice_meta(int64_t r0, int64_t r1, int64_t N) {
  Json m = Json::object();
  m["row0"] = r0, m["row1"] = r1, m["rows_total"] = N;
  return m;
}

// rows [r0, r1) of matrix `mi` (of N rows) of a tensor whose rows have K weights
PackSrc Builder::src_rows(const GgufTensor& t, int64_t mi, int64_t N, int64_t r0, int64_t r1, const char* op) {
  PackSrc s;
  s.file = t.file, s.type = t.type, s.K = t.dims[0], s.rows = r1 - r0, s.op = op;
  s.off = t.offset + (uint64_t)(mi * N + r0) * gg_bytes(t.type, t.dims[0]);
  return s;
}

// a small tensor as fp32, replicated (the common segment)
void Builder::small(const std::string& name, const GgufTensor& t) {
  Rec r;
  r.t.name = name, r.t.seg = kSegCommon, r.t.packed = false, r.t.dtype = "f32";
  for (auto it = t.dims.rbegin(); it != t.dims.rend(); ++it) r.t.shape.push_back(*it);
  r.t.bytes = (size_t)t.elements() * 4;
  r.t.src = src_rows(t, 0, rows_of(t), 0, rows_of(t), "f32");
  recs.push_back(std::move(r));
}

// rows [r0, r1) of matrix mi -> a node's panels. bf16: an F32 tensor that is bf16 in the checkpoint (the router) as
// BF16 panels (the load refuses a value bf16 does not hold exactly)
Rec Builder::panels(const std::string& name, int node, const GgufTensor& t, int64_t mi, int64_t N, int64_t r0, int64_t r1,
                    bool routed, bool bf16) {
  Rec r;
  r.t.name = name, r.t.seg = node, r.t.packed = true, r.t.N = r1 - r0, r.t.K = t.dims[0];
  WFmt f;
  const char* op;
  if (a.expand & (routed ? 1 : 2)) f = WFmt::F32, op = "f32p";
  else if (gguf_wfmt(t.type, f)) op = "panels";
  else if (t.type == GG_MXFP4) f = WFmt::F4, op = "f4";
  else if (t.type == GG_BF16 || (bf16 && t.type == GG_F32)) f = WFmt::BF16, op = "bf16p";
  else if (t.type == GG_F32 || t.type == GG_F16) f = WFmt::F32, op = "f32p";
  else fatal("{} ({}): ggml type {} has no panel format in this build", name, t.name, gg_type_name(t.type));
  r.t.fmt = f;
  r.t.bytes = packed_bytes(f, r.t.N, r.t.K);
  r.t.meta = slice_meta(r0, r1, N);
  r.t.src = src_rows(t, mi, N, r0, r1, op);
  return r;
}

// a matrix whose rows are split evenly across the nodes (column-parallel linears); gpu: whole, in the GPU segment
void Builder::colpar(const std::string& name, const GgufTensor& t, int layer, bool gpu, bool bf16) {
  const int64_t N = rows_of(t), P = ceil_div<int64_t>(N, 16);
  if (gpu) {
    Rec r = panels(name, kSegGpu, t, 0, N, 0, N, false, bf16);
    r.layer = layer;
    recs.push_back(std::move(r));
    return;
  }
  for (int n = 0; n < nn; ++n) {
    const int64_t r0 = std::min(N, P * n / nn * 16), r1 = std::min(N, P * (n + 1) / nn * 16);
    if (r1 <= r0) continue;
    Rec r = panels(name, n, t, 0, N, r0, r1, false, bf16);
    r.layer = layer;
    recs.push_back(std::move(r));
  }
}

// an expert matrix (mi of the tensor's stack): w2 balanced, w1 / w3 by the dithered split of its (layer, expert)
void Builder::expert(const std::string& name, const GgufTensor& t, int64_t mi, int64_t N, bool down, int layer,
                     int phase_layer, int e, int rec_expert) {
  const auto sl = down ? panel_split(N, nn) : panel_split_dither(N, nn, {}, expert_phase(phase_layer, e));
  for (int n = 0; n < nn; ++n) {
    if (sl[n].second <= sl[n].first) continue;
    Rec r = panels(name, n, t, mi, N, sl[n].first, sl[n].second, rec_expert >= 0);
    r.layer = layer, r.expert = rec_expert;
    recs.push_back(std::move(r));
  }
}

// fp32 [N][K] with K split across the nodes
void Builder::cols(const std::string& name, const GgufTensor& t, int layer) {
  const int64_t N = rows_of(t), K = t.dims[0];
  for (int n = 0; n < nn; ++n) {
    Rec r;
    const int64_t c0 = K * n / nn, c1 = K * (n + 1) / nn;
    r.t.name = name, r.t.seg = n, r.t.packed = true, r.t.fmt = WFmt::F32, r.t.N = N, r.t.K = c1 - c0;
    r.t.bytes = packed_bytes(WFmt::F32, N, c1 - c0);
    Json m = Json::object();
    m["col0"] = c0, m["col1"] = c1;
    r.t.meta = m;
    r.t.src = src_rows(t, 0, N, 0, N, "cols");
    r.t.src.c0 = c0, r.t.src.c1 = c1;
    r.layer = layer;
    recs.push_back(std::move(r));
  }
}

// the rows as they are in the file, split across the nodes
void Builder::raw_rows(const std::string& name, const GgufTensor& t, const std::string& dtype, bool ddr) {
  const int64_t N = rows_of(t), P = ceil_div<int64_t>(N, 16);
  for (int n = 0; n < nn; ++n) {
    const int64_t r0 = std::min(N, P * n / nn * 16), r1 = std::min(N, P * (n + 1) / nn * 16);
    Rec r;
    r.t.name = name, r.t.seg = n, r.t.ddr = ddr, r.t.packed = false, r.t.dtype = dtype;
    r.t.shape = {r1 - r0, t.dims[0]};
    r.t.bytes = (size_t)(r1 - r0) * gg_bytes(t.type, t.dims[0]);
    r.t.meta = slice_meta(r0, r1, N);
    r.t.src = src_rows(t, 0, N, r0, r1, "raw");
    recs.push_back(std::move(r));
  }
}

// ---- the model's configuration from the GGUF metadata, in the names of the checkpoint's config.json

void Builder::make_config() {
  const std::string arch = g.get_str("general.architecture", "");
  XENO_CHECK(arch == "deepseek41", "general.architecture '{}': xeno runs DeepSeek-V4.1-Flash (deepseek41)", arch);
  const std::string p = arch + ".";
  auto I = [&](const char* k) {
    XENO_CHECK(g.has(p + k), "the GGUF has no {}{}", p, k);
    return g.get_int(p + k, 0);
  };
  auto F = [&](const char* k) {
    XENO_CHECK(g.has(p + k), "the GGUF has no {}{}", p, k);
    return g.get_num(p + k, 0);
  };
  auto ints = [&](const std::string& k) {
    Json j = Json::array();
    for (int64_t v : g.get_ints(k)) j.push_back(Json(v));
    return j;
  };
  hf = Json::object();
  hf["model_type"] = "deepseek_v41_text";
  hf["vocab_size"] = (int64_t)need("token_embd.weight").dims[1];
  hf["hidden_size"] = I("embedding_length");
  hf["num_hidden_layers"] = I("block_count");
  hf["num_attention_heads"] = I("attention.head_count");
  hf["head_dim"] = I("attention.key_length");
  hf["qk_rope_head_dim"] = I("rope.dimension_count");
  hf["q_lora_rank"] = I("attention.q_lora_rank");
  hf["o_lora_rank"] = I("attention.output_lora_rank");
  hf["o_groups"] = I("attention.output_group_count");
  hf["n_routed_experts"] = I("expert_count");
  hf["n_shared_experts"] = I("expert_shared_count");
  hf["num_experts_per_tok"] = I("expert_used_count");
  hf["moe_intermediate_size"] = I("expert_feed_forward_length");
  hf["routed_scaling_factor"] = F("expert_weights_scale");
  hf["norm_topk_prob"] = g.get_int(p + "expert_weights_norm", 1) != 0;
  hf["scoring_func"] = g.get_str(p + "expert_scoring_func", "sqrtsoftplus");
  hf["topk_method"] = "noaux_tc";
  hf["sliding_window"] = I("attention.sliding_window");
  hf["rms_norm_eps"] = F("attention.layer_norm_rms_epsilon");
  hf["hc_mult"] = I("hyper_connection.count");
  hf["hc_sinkhorn_iters"] = I("hyper_connection.sinkhorn_iterations");
  hf["hc_eps"] = F("hyper_connection.epsilon");
  hf["index_n_heads"] = I("attention.indexer.head_count");
  hf["index_head_dim"] = I("attention.indexer.key_length");
  hf["index_topk"] = I("attention.indexer.top_k");
  hf["max_position_embeddings"] = I("context_length");
  hf["rope_theta"] = F("rope.freq_base");
  hf["compress_rope_theta"] = F("attention.compress_rope_freq_base");
  hf["compress_ratios"] = ints(p + "attention.compress_ratios");
  Json rs = Json::object();
  rs["rope_type"] = g.get_str(p + "rope.scaling.type", "yarn");
  rs["factor"] = F("rope.scaling.factor");
  rs["beta_fast"] = F("rope.scaling.yarn_beta_fast");
  rs["beta_slow"] = F("rope.scaling.yarn_beta_slow");
  rs["original_max_position_embeddings"] = I("rope.scaling.original_context_length");
  hf["rope_scaling"] = rs;
  // one limit for every layer's routed and shared experts
  const std::vector<double> ce = g.get_nums(p + "swiglu_clamp_exp"), cs = g.get_nums(p + "swiglu_clamp_shexp");
  XENO_CHECK(!ce.empty(), "the GGUF has no {}swiglu_clamp_exp", p);
  for (double v : ce) XENO_CHECK(v == ce[0], "swiglu_clamp_exp differs between layers ({:g}, {:g}): one limit is implemented", ce[0], v);
  for (double v : cs) XENO_CHECK(v == ce[0], "swiglu_clamp_shexp {:g} differs from the routed experts' {:g}", v, ce[0]);
  hf["swiglu_limit"] = ce[0];
  hf["num_hash_layers"] = g.get_int(p + "hash_layer_count", 0);
  // (two spellings of these keys exist: the first present one)
  auto first_of = [&](std::initializer_list<const char*> ks) -> std::string {
    for (const char* k : ks)
      if (g.has(p + k)) return p + k;
    fatal("the GGUF has none of the keys {}{} (...)", p, *ks.begin());
  };
  hf["kv_source_layer_ids"] = ints(first_of({"kv_source_layer_ids", "attention.kv_source_layers"}));
  hf["index_source_layer_ids"] = ints(first_of({"index_source_layer_ids", "attention.indexer.source_layers"}));
  hf["candidate_source_layer_id"] =
      g.get_int(first_of({"attention.candidate_source_layer_id", "attention.indexer.candidate_source_layer"}), -1);
  hf["candidate_topk_blocks"] = g.get_int(first_of({"attention.candidate_topk_blocks", "attention.indexer.candidate_top_k_blocks"}), 0);
  hf["candidate_block_size"] = g.get_int(first_of({"attention.candidate_block_size", "attention.indexer.candidate_block_size"}), 0);
  hf["bos_token_id"] = g.get_int("tokenizer.ggml.bos_token_id", 0);
  hf["eos_token_id"] = g.get_int("tokenizer.ggml.eos_token_id", 1);
  make_engram_config();
  if (have_drafter) make_drafter_config();
  c = Dsv4Config::from_hf(hf);
}

void Builder::make_engram_config() {
  const std::string p = "deepseek41.";
  auto I = [&](const char* k) {
    XENO_CHECK(g.has(p + k), "the GGUF has no {}{}", p, k);
    return g.get_int(p + k, 0);
  };
  auto ints = [&](const std::string& k) {
    Json j = Json::array();
    for (int64_t v : g.get_ints(k)) j.push_back(Json(v));
    return j;
  };
  if (g.get_int(p + "engram.present", 0)) {
    hf["engram_layer_ids"] = ints(p + "engram.layer_ids");
    hf["engram_num_embeddings"] = ints(p + "engram.num_embeddings");
    hf["engram_head_dim"] = I("engram_head_dim");
    hf["engram_n_heads"] = I("engram_n_heads");
    hf["engram_max_ngram_size"] = I("engram_max_ngram_size");
    hf["engram_vocab_size"] = I("engram_vocab_size");
    hf["engram_compressed_vocab_size"] = I("engram_compressed_vocab_size");
    hf["engram_pad_token_id"] = I("engram_pad_token_id");
  } else if (g.has(p + "ple.layers")) {  // llama.cpp's names: the "per-layer embedding" (and its hash tables as arrays)
    const std::vector<int64_t> layers = g.get_ints(p + "ple.layers"), hv = g.get_ints(p + "ple.head_vocab_sizes");
    const int64_t heads = I("ple.heads_per_ngram"), ngram = I("ple.ngram_size"), C = (ngram - 1) * heads;
    XENO_CHECK(!layers.empty() && (int64_t)hv.size() == (int64_t)layers.size() * C,
               "{}ple.head_vocab_sizes: {} entries for {} layers of {} heads", p, hv.size(), layers.size(), C);
    Json rows = Json::array();  // a layer's table: its heads' vocabularies one after the other
    for (size_t i = 0; i < layers.size(); ++i) {
      int64_t n = 0;
      for (int64_t j = 0; j < C; ++j) n += hv[i * C + j];
      rows.push_back(Json(n));
    }
    hf["engram_layer_ids"] = ints(p + "ple.layers");
    hf["engram_num_embeddings"] = rows;
    hf["engram_head_dim"] = I("embedding_length_per_layer_input");
    hf["engram_n_heads"] = heads;
    hf["engram_max_ngram_size"] = ngram;
    hf["engram_vocab_size"] = I("engram.vocab_size");
    hf["engram_compressed_vocab_size"] = I("engram.compressed_vocab_size");
    hf["engram_pad_token_id"] = I("engram.pad_token_id");
  }
}

void Builder::make_drafter_config() {
  const std::string p = "deepseek41.", d = "dspark:dflash.";
  n_draft = (int)g.get_int(d + "block_count", 0);
  XENO_CHECK(n_draft > 0, "the drafter file has no dflash.block_count");
  hf["dspark_block_size"] = g.get_int(d + "block_size", 0);
  hf["dspark_noise_token_id"] = g.get_int("dspark:tokenizer.ggml.mask_token_id", 0);
  hf["dspark_markov_rank"] = need("dspark:markov_w1.weight").dims[0];
  hf["dspark_n_routed_experts"] = g.get_int(d + "expert_count", 0);
  hf["dspark_num_experts_per_tok"] = g.get_int(d + "expert_used_count", 0);
  Json ids = Json::array();
  for (int64_t v : g.get_ints(g.has(d + "target_layers") ? d + "target_layers" : p + "dspark_target_layer_ids")) ids.push_back(Json(v));
  hf["dspark_target_layer_ids"] = ids;
  hf["num_nextn_predict_layers"] = (int64_t)n_draft;
}

// ---- tensors

// one layer's tensors: src prefix `sp` ("blk.<L>." or "dspark:blk.<i>."), pack prefix `pp`, model layer index l
void Builder::layer(const std::string& sp, const std::string& pp, int l) {
  ZoneScopedN("layer records");
  ZoneValue(l);
  const bool draft = l >= c.n_layers;
  auto has = [&](const char* n) { return g.find(sp + n) != nullptr; };
  auto T = [&](const char* n) -> const GgufTensor& { return need(sp + n); };
  using Names = std::initializer_list<std::pair<const char*, const char*>>;
  for (const auto& [src, dst] : Names{{"attn_norm.weight", "attn_norm"}, {"ffn_norm.weight", "ffn_norm"},
                                      {"attn_sinks.weight", "attn.attn_sink"}, {"attn_kv_a_norm.weight", "attn.kv_norm"},
                                      {"attn_q_a_norm.weight", "attn.q_norm"}, {"exp_probs_b.bias", "ffn.gate.bias"},
                                      {"hc_attn_base.weight", "hc_attn_base"}, {"hc_attn_scale.weight", "hc_attn_scale"},
                                      {"hc_ffn_base.weight", "hc_ffn_base"}, {"hc_ffn_scale.weight", "hc_ffn_scale"}})
    small(pp + dst, T(src));
  // (engram_gate: the product q_weight · k_weight, which is all the gate reads)
  for (const auto& [src, dst] : Names{{"attn_compressor_norm.weight", "attn.compressor.norm"},
                                      {"indexer.k_norm.weight", "attn.indexer.k_norm"}, {"indexer.attn_k.weight", "attn.indexer.wk"},
                                      {"engram_k.weight", "engram.k_weight"}, {"engram_q.weight", "engram.q_weight"},
                                      {"engram_gate.weight", "engram.qk"}})
    if (has(src)) small(pp + dst, T(src));
  cols(pp + "hc_attn_fn", T("hc_attn_fn.weight"), l);
  cols(pp + "hc_ffn_fn", T("hc_ffn_fn.weight"), l);
  // (the main router is bf16 in the checkpoint; GGUFs may store it as F32)
  for (const auto& [src, dst] : Names{{"attn_q_a.weight", "attn.wq_a"}, {"attn_q_b.weight", "attn.wq_b"}, {"attn_kv.weight", "attn.wkv"},
                                      {"attn_output_a.weight", "attn.wo_a"}, {"attn_output_b.weight", "attn.wo_b"},
                                      {"ffn_gate_inp.weight", "ffn.gate"}})
    colpar(pp + dst, T(src), l,
           a.gpu_attn && !draft && std::string(dst).rfind("attn.", 0) == 0 && !(a.o_split && std::string(dst) == "attn.wo_b"),
           !draft && std::string(dst) == "ffn.gate");
  // --o-split: the CPUs' share of the o path (GpuAttn::Config::o_cpu_groups) — wo_b above on the nodes (the GPU
  // uploads the gathered matrix), wo_a per group with every group's rows across the nodes
  if (a.gpu_attn && a.o_split && !draft) {
    const GgufTensor& t = T("attn_output_a.weight");
    const int64_t N = rows_of(t), G = c.o_groups, R = N / G, P = R / 16;
    XENO_CHECK(G > 0 && N % G == 0 && R % 16 == 0, "{}attn_output_a: {} rows in {} groups", sp, N, G);
    for (int64_t gi = 0; gi < G; ++gi)
      for (int n = 0; n < nn; ++n) {
        const int64_t r0 = gi * R + P * n / nn * 16, r1 = gi * R + P * (n + 1) / nn * 16;
        if (r1 <= r0) continue;
        Rec r = panels(pp + "attn.wo_a.g" + std::to_string(gi), n, t, 0, N, r0, r1);
        r.layer = l;
        recs.push_back(std::move(r));
      }
  }
  for (const auto& [src, dst] : Names{{"attn_compressor_kv.weight", "attn.compressor.wkv"},
                                      {"attn_compressor_gate.weight", "attn.compressor.wgate"},
                                      {"indexer.proj.weight", "attn.indexer.weights_proj"}, {"indexer.attn_q_b.weight", "attn.indexer.wq_b"},
                                      {"engram_wkv.weight", "engram.wkv"}, {"engram_kv.weight", "engram.wkv"}})
    if (has(src)) colpar(pp + dst, T(src), l, a.gpu_attn && !draft && std::string(dst).rfind("attn.", 0) == 0);
  // experts: the stacks' outermost dimension is the expert
  const int ne = c.experts_of(l), I = c.moe_inter, D = c.dim;
  const int phase_layer = draft ? l - c.n_layers + 1000 : l;
  using Stacks = std::initializer_list<std::tuple<const char*, const char*, bool>>;
  for (const auto& [src, w, down] : Stacks{{"ffn_gate_exps.weight", "w1", false}, {"ffn_up_exps.weight", "w3", false},
                                           {"ffn_down_exps.weight", "w2", true}}) {
    const GgufTensor& t = T(src);
    const int64_t N = down ? D : I, K = down ? I : D;
    XENO_CHECK(t.dims.size() == 3 && t.dims[0] == K && t.dims[1] == N && t.dims[2] == ne,
               "{}{}: [{}][{}][{}], expected {} experts of {} x {}", sp, src, t.dims.back(), t.dims[1], t.dims[0], ne, N, K);
    for (int e = 0; e < ne; ++e) expert(pp + "e" + std::to_string(e) + "." + w, t, e, N, down, l, phase_layer, e, e);
  }
  for (const auto& [src, w, down] : Stacks{{"ffn_gate_shexp.weight", "w1", false}, {"ffn_up_shexp.weight", "w3", false},
                                           {"ffn_down_shexp.weight", "w2", true}}) {
    const GgufTensor& t = T(src);
    const int64_t N = down ? D : I;
    XENO_CHECK(rows_of(t) == N, "{}{}: {} rows, expected {}", sp, src, rows_of(t), N);
    expert(pp + "ffn.shared_experts." + w, t, 0, N, down, l, phase_layer, 4096, -1);
  }
}

void Builder::build() {
  ZoneScopedN("build records");
  make_config();
  const int lo = std::max(0, a.layer_lo), hi = std::min(c.n_layers - 1, a.layer_hi);
  if (!a.no_top) {
    const GgufTensor& emb = need("token_embd.weight");
    raw_rows("embed", emb, std::string("gguf:") + gg_type_name(emb.type), true);
    colpar("head", need("output.weight"), -1);
    small("norm", need("output_norm.weight"));
  }
  for (int l = lo; l <= hi; ++l) layer("blk." + std::to_string(l) + ".", "l" + std::to_string(l) + ".", l);
  if (have_drafter && !a.no_drafter) {
    for (int i = 0; i < n_draft; ++i) layer("dspark:blk." + std::to_string(i) + ".", "d" + std::to_string(i) + ".", c.n_layers + i);
    const std::string last = "d" + std::to_string(n_draft - 1) + ".";
    small("d0.main_norm", need("dspark:enc.output_norm.weight"));
    colpar("d0.main_proj", need("dspark:fc.weight"), c.n_layers);
    small(last + "confidence_head.proj", need("dspark:conf_proj.weight"));
    small(last + "norm", need("dspark:output_norm.weight"));
    const GgufTensor& w1 = need("dspark:markov_w1.weight");
    XENO_CHECK(w1.type == GG_BF16, "markov_w1 is {}: the Markov embedding is read as bf16 rows", gg_type_name(w1.type));
    raw_rows(last + "markov_head.markov_w1", w1, "bf16", false);
    colpar(last + "markov_head.markov_w2", need("dspark:markov_w2.weight"), c.n_layers + n_draft - 1);
  }
}

}  // namespace xeno
