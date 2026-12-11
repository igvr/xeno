// DeepSeek-V4.1-Flash model configuration from the Hugging Face config (portable: JSON only, no kernels — the tools and
// the native config tests include it without the engine).
#pragma once
#include <string>
#include <vector>

#include "core/json.h"

namespace xeno {

struct Dsv4Config {
  int vocab = 129280, dim = 4096, n_layers = 43, n_heads = 64, head_dim = 512, rope_dim = 64;
  int q_lora = 1024, o_lora = 1024, o_groups = 8;
  int n_experts = 256, n_active = 6, moe_inter = 2048;
  float route_scale = 1.5f, swiglu_limit = 10.f, norm_eps = 1e-6f, hc_eps = 1e-6f;
  int hc_mult = 4, hc_sinkhorn_iters = 20;
  int window = 128;
  int64_t max_positions = 1048576;  // max_position_embeddings (cap for --context 0 = auto)
  int index_heads = 64, index_dim = 128, index_topk = 512;
  std::vector<int> compress_ratios;
  double rope_theta = 10000, compress_rope_theta = 160000, rope_factor = 16, beta_fast = 32, beta_slow = 1;
  int64_t original_seq_len = 65536;
  int bos = 0, eos = 1;
  // router (Gate): scores = score_func(x·Wᵀ / gate_temp); experts = top-k of scores + bias; weights = their scores,
  // / (Σ + 1e-20) when norm_topk_prob, × route_scale. Only sqrtsoftplus / noaux_tc exist (validated). ffn.gate.bias_vl
  // (image tokens) is not read: text-only engine.
  std::string score_func = "sqrtsoftplus", topk_method = "noaux_tc";
  bool norm_topk_prob = true;
  float gate_temp = 1.f;
  // DSpark
  int dspark_block = 0, dspark_noise_token = 0, dspark_markov_rank = 256, n_mtp = 0;
  std::vector<int> dspark_target_layers;
  int dspark_n_experts = 0, dspark_n_active = 0;  // DSV4.1: the drafter blocks' MoE (128 top-3); 0 = the main layers'
  // ---- DeepSeek-V4.1-Flash-1017 (inference/model.py of that revision); from_hf refuses a config without
  // kv_source_layers (DeepSeek-V4, which xeno does not run).
  //  * KV sharing: only kv_source_layers compress (Compressor) and own the compressed KV + index-key caches; the other
  //    compress_ratio > 0 layers read the latest source's caches (kv_source_of). The indexer's query / weights_proj
  //    exist on index_source_layers only; the layers after one reuse its top-k (index_source_of). The candidate source
  //    publishes its top candidate_topk_blocks blocks of candidate_block_size positions; index sources after it mask
  //    their scores to them (uses_candidates).
  //  * HC pre-mix carried from sub-layer to sub-layer (Block.forward): attention collapses the hc copies with the
  //    previous layer's FFN pre-mix (layer 0: one-hot on copy 0), the FFN with this layer's attention pre-mix; the head
  //    collapses with the last FFN pre-mix (no hc_head_*).
  //  * DSpark target hidden = mean over the hc copies of the target layer's INPUT (after Engram), not its output.
  //  * Engram on engram_layers (before the block): n-gram hashes of the tokenizer-compressed ids → table rows.
  std::vector<int> kv_source_layers, index_source_layers;                                // ascending
  int candidate_source_layer = -1, candidate_topk_blocks = 0, candidate_block_size = 0;  // -1: no pre-filter
  std::vector<int> engram_layers;                                                        // ascending
  std::vector<int64_t> engram_rows;  // per engram layer: table rows (engram_num_embeddings, unpadded)
  int engram_max_ngram = 0, engram_heads = 0, engram_head_dim = 0, engram_pad = 2, engram_compressed_vocab = 0;
  int64_t engram_vocab = 0;  // engram_vocab_size: the bucket size the per-(n, head) prime search starts at

  int ratio(int l) const { return l >= 0 && l < (int)compress_ratios.size() ? compress_ratios[l] : 0; }
  bool is_kv_source(int l) const;
  bool is_index_source(int l) const;
  bool is_engram(int l) const { return engram_index(l) >= 0; }
  int engram_index(int l) const;  // position in engram_layers, -1 if none
  // main layer l with ratio(l) > 0: the kv source whose compressed KV / index keys it reads (itself when a source), the
  // index source whose top-k it uses (itself when one); -1 for ratio-0 layers
  int kv_source_of(int l) const;
  int index_source_of(int l) const;
  bool uses_candidates(int l) const {  // an index source after the candidate source: masked to its blocks
    return candidate_source_layer >= 0 && l > candidate_source_layer && is_index_source(l);
  }
  // routed experts / experts per token of layer l (l >= n_layers: the DSpark drafter blocks)
  int experts_of(int l) const { return l >= n_layers && dspark_n_experts ? dspark_n_experts : n_experts; }
  int active_of(int l) const { return l >= n_layers && dspark_n_active ? dspark_n_active : n_active; }
  // the combinations DSV4.1 defines (fatal with the reason otherwise); from_hf calls it
  void validate() const;
  // hf: a checkpoint's config.json (nested — see dsv4_text_config), a pack's stored hf_config, or the reference
  // code's inference/config.json (ModelArgs names: dim, n_layers, kv_source_layers, ...; recognised by "dim" without
  // "hidden_size")
  static Dsv4Config from_hf(const Json& hf);
};

// The text model's config as one flat object. DSV4.1 (multimodal) nests it under "text_config" next to
// "vision_config" and keeps quantization_config, bos / eos / pad / image token ids and architectures at the top: the
// result is text_config followed by the top-level keys it lacks, vision_config dropped (the vision tower is not
// converted); a flat config (a pack's stored hf_config) comes back unchanged — xeno-convert stores this as the pack's
// hf_config. With tensor_names (the checkpoint index): fatal on hash-routed layers (ffn.gate.tid2eid, DeepSeek-V4).
Json dsv4_text_config(const Json& hf, const std::vector<std::string>* tensor_names = nullptr);

}  // namespace xeno
