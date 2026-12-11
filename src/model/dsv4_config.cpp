// DSV4: the model configuration (dsv4_config.h).
#include "model/dsv4_config.h"

#include <algorithm>
#include <set>

#include "core/check.h"
#include "core/common.h"

namespace xeno {

Json dsv4_text_config(const Json& hf, const std::vector<std::string>* tensor_names) {
  Json out;
  const bool nested = hf.has("text_config");
  if (nested) {
    const Json& tc = hf["text_config"];
    XENO_CHECK(tc.is_object(), "config.json: text_config is not an object");
    out = tc;
    for (const auto& [k, v] : hf.obj())
      if (k != "text_config" && k != "vision_config" && !tc.has(k)) out[k] = v;
  } else {
    out = hf;
  }
  if (tensor_names)  // hash-routed layers (a token → expert table): DeepSeek-V4, not V4.1
    for (const std::string& n : *tensor_names) {
      const std::string suf = ".ffn.gate.tid2eid";
      XENO_CHECK(n.size() <= suf.size() || n.compare(n.size() - suf.size(), suf.size(), suf),
                 "{}: hash-routed layers are "
                 "DeepSeek-V4 (xeno runs DeepSeek-V4.1-Flash only)",
                 n);
    }
  return out;
}

namespace {

std::vector<int> ints_of(const Json& j, const char* k) {
  std::vector<int> v;
  for (auto x : j.get_ints(k)) v.push_back((int)x);
  return v;
}

bool sorted_unique(const std::vector<int>& v) {
  for (size_t i = 1; i < v.size(); ++i)
    if (v[i] <= v[i - 1]) return false;
  return true;
}

bool contains(const std::vector<int>& v, int x) { return std::find(v.begin(), v.end(), x) != v.end(); }

// latest entry of an ascending list at or before l (-1: none)
int latest_at(const std::vector<int>& v, int l) {
  int r = -1;
  for (int x : v)
    if (x <= l) r = x;
  return r;
}

}  // namespace

bool Dsv4Config::is_kv_source(int l) const { return contains(kv_source_layers, l); }
bool Dsv4Config::is_index_source(int l) const { return contains(index_source_layers, l); }
int Dsv4Config::engram_index(int l) const {
  for (size_t i = 0; i < engram_layers.size(); ++i)
    if (engram_layers[i] == l) return (int)i;
  return -1;
}
int Dsv4Config::kv_source_of(int l) const {
  if (l < 0 || l >= n_layers || !ratio(l)) return -1;
  return latest_at(kv_source_layers, l);
}
int Dsv4Config::index_source_of(int l) const {
  if (l < 0 || l >= n_layers || !ratio(l)) return -1;
  return latest_at(index_source_layers, l);
}

void Dsv4Config::validate() const {
  XENO_CHECK(dim > 0 && n_layers > 0 && hc_mult > 0 && n_experts > 0 && n_active > 0 && n_active <= n_experts,
             "DSV4 config: dim {}, {} layers, hc {}, {} experts top-{}", dim, n_layers, hc_mult, n_experts, n_active);
  // the router: both revisions use exactly these (model.py Gate); anything else would need a new routing path
  XENO_CHECK(score_func == "sqrtsoftplus", "DSV4 config: scoring_func '{}' (only sqrtsoftplus is implemented)",
             score_func);
  XENO_CHECK(topk_method == "noaux_tc",
             "DSV4 config: topk_method '{}' (only noaux_tc: bias-steered top-k is implemented)", topk_method);
  XENO_CHECK(gate_temp > 0.f, "DSV4 config: gate_temp {:g}", gate_temp);
  for (int r : compress_ratios) XENO_CHECK(r >= 0 && r <= 128, "DSV4 config: compress ratio {}", r);
  XENO_CHECK(dspark_n_experts >= 0 && dspark_n_experts <= n_experts && dspark_n_active >= 0 &&
                 active_of(n_layers) <= experts_of(n_layers) && active_of(n_layers) <= n_active,
             "DSV4 config: DSpark MoE {} experts top-{} (the engine sizes routing buffers by the main layers' {} / {})",
             dspark_n_experts, dspark_n_active, n_experts, n_active);
  XENO_CHECK(sorted_unique(engram_layers) && engram_rows.size() == engram_layers.size(),
             "DSV4 config: engram_layer_ids ({}, ascending) and engram_num_embeddings ({}) disagree",
             engram_layers.size(), engram_rows.size());
  for (size_t i = 0; i < engram_layers.size(); ++i) {
    XENO_CHECK(engram_layers[i] >= 0 && engram_layers[i] < n_layers && engram_rows[i] > 0,
               "DSV4 config: Engram layer {}, {} rows", engram_layers[i], (long long)engram_rows[i]);
  }
  if (!engram_layers.empty())
    XENO_CHECK(engram_max_ngram >= 2 && engram_heads > 0 && engram_head_dim > 0 && engram_head_dim % 32 == 0 &&
                   engram_vocab > 0 && engram_compressed_vocab > 0,
               "DSV4 config: Engram n-gram {}, {} heads x {}, vocab {}, compressed vocab {}", engram_max_ngram,
               engram_heads, engram_head_dim, (long long)engram_vocab, engram_compressed_vocab);
  // ---- DSV4.1 (model.py 1017: Attention / Indexer / SharedAttentionRuntime)
  XENO_CHECK(!kv_source_layers.empty(),
             "DSV4 config without kv_source_layer_ids: DeepSeek-V4, not V4.1-Flash (xeno runs "
             "DeepSeek-V4.1-Flash only)");
  XENO_CHECK((int)compress_ratios.size() >= n_layers, "DSV4.1 config: {} compress_ratios for {} layers",
             compress_ratios.size(), n_layers);
  XENO_CHECK(sorted_unique(kv_source_layers) && sorted_unique(index_source_layers),
             "DSV4.1 config: kv_source_layer_ids / index_source_layer_ids must be ascending without repeats");
  for (int l : kv_source_layers)
    XENO_CHECK(
        l >= 0 && l < n_layers && ratio(l) > 0 && is_index_source(l),
        "DSV4.1 config: kv source layer {} (ratio {}) must compress and be an index source (its indexer writes the "
        "index keys)",
        l, ratio(l));
  for (int l : index_source_layers)
    XENO_CHECK(l >= 0 && l < n_layers && ratio(l) > 0, "DSV4.1 config: index source layer {} has ratio {}", l,
               ratio(l));
  for (int l = 0; l < n_layers; ++l) {
    if (!ratio(l)) continue;
    const int ks = kv_source_of(l), is = index_source_of(l);
    // a consumer reads the source's caches with its own ratio (compress_len = end_pos // ratio): they must agree
    XENO_CHECK(ks >= 0 && ratio(ks) == ratio(l),
               "DSV4.1 config: layer {} (ratio {}) has no kv source before it with that ratio", l, ratio(l));
    XENO_CHECK(is >= 0 && ratio(is) == ratio(l),
               "DSV4.1 config: layer {} (ratio {}) has no index source before it with that ratio", l, ratio(l));
    XENO_CHECK(kv_source_of(is) >= 0, "DSV4.1 config: index source {} reads no index keys", is);
  }
  if (candidate_source_layer >= 0)
    XENO_CHECK(is_index_source(candidate_source_layer) && candidate_topk_blocks > 0 && candidate_block_size > 0,
               "DSV4.1 config: candidate source layer {} (index source: {}), {} blocks of {}", candidate_source_layer,
               (int)is_index_source(candidate_source_layer), candidate_topk_blocks, candidate_block_size);
  for (int l = n_layers; l < (int)compress_ratios.size(); ++l)
    XENO_CHECK(ratio(l) == 0, "DSV4.1 config: DSpark block {} has compress ratio {}", l - n_layers, ratio(l));
}

Dsv4Config Dsv4Config::from_hf(const Json& hf_in) {
  const Json hf = dsv4_text_config(hf_in);  // config.json: the nested text model (a flat config as is)
  Dsv4Config c;
  // the reference code's inference/config.json (ModelArgs field names) vs the Hugging Face names: one key per field,
  // never both (a HF config has no "dim"; an inference config no "hidden_size")
  const bool inf = hf.has("dim") && !hf.has("hidden_size");
  auto K = [&](const char* hfk, const char* infk) { return inf ? infk : hfk; };
  c.vocab = (int)hf.get_int("vocab_size", c.vocab);
  c.max_positions = hf.get_int("max_position_embeddings", c.max_positions);
  c.dim = (int)hf.get_int(K("hidden_size", "dim"), c.dim);
  c.n_layers = (int)hf.get_int(K("num_hidden_layers", "n_layers"), c.n_layers);
  c.n_heads = (int)hf.get_int(K("num_attention_heads", "n_heads"), c.n_heads);
  c.head_dim = (int)hf.get_int("head_dim", c.head_dim);
  c.rope_dim = (int)hf.get_int(K("qk_rope_head_dim", "rope_head_dim"), c.rope_dim);
  c.q_lora = (int)hf.get_int("q_lora_rank", c.q_lora);
  c.o_lora = (int)hf.get_int("o_lora_rank", c.o_lora);
  c.o_groups = (int)hf.get_int("o_groups", c.o_groups);
  c.n_experts = (int)hf.get_int("n_routed_experts", c.n_experts);
  c.n_active = (int)hf.get_int(K("num_experts_per_tok", "n_activated_experts"), c.n_active);
  c.moe_inter = (int)hf.get_int(K("moe_intermediate_size", "moe_inter_dim"), c.moe_inter);
  c.route_scale = (float)hf.get_num(K("routed_scaling_factor", "route_scale"), c.route_scale);
  c.swiglu_limit = (float)hf.get_num("swiglu_limit", c.swiglu_limit);
  c.norm_eps = (float)hf.get_num(K("rms_norm_eps", "norm_eps"), c.norm_eps);
  c.hc_eps = (float)hf.get_num("hc_eps", c.hc_eps);
  c.hc_mult = (int)hf.get_int("hc_mult", c.hc_mult);
  c.hc_sinkhorn_iters = (int)hf.get_int("hc_sinkhorn_iters", c.hc_sinkhorn_iters);
  c.window = (int)hf.get_int(K("sliding_window", "window_size"), c.window);
  c.index_heads = (int)hf.get_int("index_n_heads", c.index_heads);
  c.index_dim = (int)hf.get_int("index_head_dim", c.index_dim);
  c.index_topk = (int)hf.get_int("index_topk", c.index_topk);
  c.compress_ratios = ints_of(hf, "compress_ratios");
  c.rope_theta = hf.get_num("rope_theta", c.rope_theta);
  c.compress_rope_theta = hf.get_num("compress_rope_theta", c.compress_rope_theta);
  if (inf) {  // flat YaRN fields
    c.rope_factor = hf.get_num("rope_factor", c.rope_factor);
    c.beta_fast = hf.get_num("beta_fast", c.beta_fast);
    c.beta_slow = hf.get_num("beta_slow", c.beta_slow);
    c.original_seq_len = hf.get_int("original_seq_len", c.original_seq_len);
  }
  const Json& rs = hf["rope_scaling"];
  if (rs.is_object()) {
    c.rope_factor = rs.get_num("factor", c.rope_factor);
    c.beta_fast = rs.get_num("beta_fast", c.beta_fast);
    c.beta_slow = rs.get_num("beta_slow", c.beta_slow);
    c.original_seq_len = rs.get_int("original_max_position_embeddings", c.original_seq_len);
  }
  c.bos = (int)hf.get_int("bos_token_id", 0);
  c.eos = (int)hf.get_int("eos_token_id", 1);
  c.score_func = hf.get_str(K("scoring_func", "score_func"), c.score_func);
  c.topk_method = hf.get_str("topk_method", c.topk_method);
  c.norm_topk_prob = hf.get_bool("norm_topk_prob", c.norm_topk_prob);
  c.gate_temp = (float)hf.get_num("gate_temp", c.gate_temp);
  c.dspark_block = (int)hf.get_int("dspark_block_size", 0);
  c.dspark_noise_token = (int)hf.get_int("dspark_noise_token_id", 0);
  c.dspark_markov_rank = (int)hf.get_int("dspark_markov_rank", 256);
  c.dspark_target_layers = ints_of(hf, "dspark_target_layer_ids");
  c.n_mtp = (int)hf.get_int(K("num_nextn_predict_layers", "n_mtp_layers"), 0);
  c.dspark_n_experts = (int)hf.get_int("dspark_n_routed_experts", 0);
  c.dspark_n_active = (int)hf.get_int(K("dspark_num_experts_per_tok", "dspark_n_activated_experts"), 0);
  // DSV4.1
  c.kv_source_layers = ints_of(hf, K("kv_source_layer_ids", "kv_source_layers"));
  c.index_source_layers = ints_of(hf, K("index_source_layer_ids", "index_source_layers"));
  c.candidate_source_layer = (int)hf.get_int(K("candidate_source_layer_id", "candidate_source_layer"), -1);
  c.candidate_topk_blocks = (int)hf.get_int("candidate_topk_blocks", 0);
  c.candidate_block_size = (int)hf.get_int("candidate_block_size", 0);
  c.engram_layers = ints_of(hf, "engram_layer_ids");
  c.engram_rows = hf.get_ints("engram_num_embeddings");
  c.engram_max_ngram = (int)hf.get_int("engram_max_ngram_size", 0);
  c.engram_vocab = hf.get_int("engram_vocab_size", 0);
  c.engram_heads = (int)hf.get_int("engram_n_heads", 0);
  c.engram_head_dim = (int)hf.get_int("engram_head_dim", 0);
  c.engram_pad = (int)hf.get_int(K("engram_pad_token_id", "engram_pad_id"), 2);
  c.engram_compressed_vocab = (int)hf.get_int("engram_compressed_vocab_size", 0);
  // hash-routed layers (DeepSeek-V4's tid2eid routing; packs of DSV4.1 store num_hash_layers = 0)
  XENO_CHECK(hf.get_int(K("num_hash_layers", "n_hash_layers"), 0) == 0,
             "config with hash-routed layers: DeepSeek-V4, not "
             "V4.1-Flash (xeno runs DeepSeek-V4.1-Flash only)");
  c.validate();
  return c;
}

}  // namespace xeno
