// How xeno-convert stores each tensor of a DeepSeek-V4.1-Flash checkpoint (names and dtypes only, no kernels). The
// pack keeps DeepSeek-V4's tensor names (the engine's loader names): DSV4.1's mtp.<i>.markov_head.{embed,head} become
// markov_head.{markov_w1,markov_w2}. FP8 linears are in 32 x 32 blocks with ue8m0 scales (-> E8S,
// kernels/cpu/formats.h); routed experts are MXFP4 (I8 codes [N][K/2], e8m0 [N][K/32]); the Engram n-gram tables of
// layers 1 and 14 (2 x 384 M rows x 256 fp8) become row files. Tensors of DeepSeek-V4 that DSV4.1 dropped
// (ffn.gate.tid2eid, attn.compressor.ape, hc_head_*) are Unknown here, so a DeepSeek-V4 checkpoint stops the converter.
#pragma once
#include "io/safetensors.h"
#include <string>

namespace xeno {

enum class Dsv4Kind {
  Skip,         // not converted: the vision tower and the image-token router bias (text-only engine)
  Scale,        // block scales, consumed with their weight
  Embed,        // token embedding (bf16 rows split across nodes, or embed.bin)
  Head,         // LM head (bf16 rows split across nodes)
  TopF32,       // other top-level tensors (final norm): replicated fp32
  Expert,       // routed expert matrix: MXFP4 codes + scales (F4 / F4I)
  SharedFp8,    // shared expert, FP8 → E8S, the routed experts' node split
  Fp8ColPar,    // every other FP8 linear → E8S, rows split across nodes
  Bf16ColPar,   // bf16 linears kept exact, rows split (compressors, indexer weights_proj, router, markov_w2)
  HcFn,         // hc_{attn,ffn}_fn: fp32, K split across nodes
  MarkovW1,     // DSpark Markov embedding: raw bf16 rows split across nodes
  EngramTable,  // DSV4.1 Engram n-gram embedding → row file engram_l<L>.bin (fp8 row + its e8m0 scales)
  SmallF32,     // small layer tensors (norms, biases, sinks, hc base/scale, confidence head, engram q/k, indexer
                // wk): replicated fp32
  Unknown,      // no rule for it: xeno-convert stops (a new matrix must never be widened to fp32 and replicated unread)
};

inline bool dsv4_ends_with(const std::string& s, const std::string& suf) {
  return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

// Tensors of the vision path (by name; the shard pre-scan has no dtypes): skipped explicitly, never stored by default.
inline bool dsv4_vision_tensor(const std::string& n) {
  return n.rfind("vision.", 0) == 0 || n.rfind("aligner.", 0) == 0 || n == "image_start" || n == "image_end" ||
         n == "image_newline" || dsv4_ends_with(n, ".ffn.gate.bias_vl");
}

// DSV4.1 → DSV4 name of a layer-relative tensor ("<rest>" of layers.<L>.<rest> / mtp.<i>.<rest>); others unchanged.
inline std::string dsv4_canonical_rest(const std::string& rest) {
  if (rest == "markov_head.embed.weight") return "markov_head.markov_w1.weight";
  if (rest == "markov_head.head.weight") return "markov_head.markov_w2.weight";
  return rest;
}

// rest: name below layers.<L>. / mtp.<i>. after dsv4_canonical_rest (layer = true), or the full name (layer = false).
// The order of the tests is the converter's dispatch.
inline Dsv4Kind dsv4_classify(const std::string& rest, bool layer, DType dt) {
  if (!layer) {
    if (dsv4_vision_tensor(rest)) return Dsv4Kind::Skip;
    if (rest == "embed.weight") return Dsv4Kind::Embed;
    if (rest == "head.weight") return Dsv4Kind::Head;
    if (rest == "norm.weight") return Dsv4Kind::TopF32;
    return Dsv4Kind::Unknown;
  }
  if (rest.rfind("ffn.experts.", 0) == 0) {  // ffn.experts.<E>.w{1,2,3}.{weight,scale}
    const size_t e = rest.find('.', 12);
    if (e != std::string::npos && e > 12 && rest.find_first_not_of("0123456789", 12) == e) {
      const std::string t = rest.substr(e + 1);
      if (t == "w1.weight" || t == "w2.weight" || t == "w3.weight" || t == "w1.scale" || t == "w2.scale" || t == "w3.scale")
        return Dsv4Kind::Expert;
    }
  }
  if (dsv4_ends_with(rest, ".scale")) return Dsv4Kind::Scale;
  if (rest == "ffn.gate.bias_vl") return Dsv4Kind::Skip;
  const std::string stem = dsv4_ends_with(rest, ".weight") ? rest.substr(0, rest.size() - 7) : rest;
  if (stem == "engram.embed") return Dsv4Kind::EngramTable;
  if (dt == DType::F8_E4M3 && stem.rfind("ffn.shared_experts.", 0) == 0) return Dsv4Kind::SharedFp8;
  if (dt == DType::F8_E4M3) return Dsv4Kind::Fp8ColPar;
  if (stem == "attn.compressor.wkv" || stem == "attn.compressor.wgate" || stem == "attn.indexer.weights_proj" ||
      stem == "ffn.gate" || stem == "markov_head.markov_w2")
    return Dsv4Kind::Bf16ColPar;
  if (stem == "hc_attn_fn" || stem == "hc_ffn_fn") return Dsv4Kind::HcFn;
  if (stem == "markov_head.markov_w1") return Dsv4Kind::MarkovW1;
  // The replicated-fp32 tail is a closed list (every stem of the DSV4.1 index, 40 KiB at most): anything else is
  // Unknown and fatal, so a new matrix cannot slip through as fp32 on every node.
  static const char* const kSmall[] = {
      "attn.attn_sink", "attn.compressor.norm", "attn.indexer.k_norm", "attn.indexer.wk", "attn.kv_norm", "attn.q_norm",
      "attn_norm", "ffn.gate.bias", "ffn_norm", "hc_attn_base", "hc_attn_scale", "hc_ffn_base", "hc_ffn_scale", "enorm",
      "hnorm", "norm", "main_norm", "confidence_head.proj", "engram.q_weight", "engram.k_weight"};
  for (const char* k : kSmall)
    if (stem == k) return Dsv4Kind::SmallF32;
  return Dsv4Kind::Unknown;
}

// Splits "layers.<L>.<rest>" / "mtp.<i>.<rest>": returns false for a top-level name.
inline bool dsv4_layer_name(const std::string& n, bool& is_mtp, int& L, std::string& rest) {
  size_t p;
  if (n.rfind("layers.", 0) == 0) is_mtp = false, p = 7;
  else if (n.rfind("mtp.", 0) == 0) is_mtp = true, p = 4;
  else return false;
  const size_t d = n.find('.', p);
  if (d == std::string::npos || d == p || n.find_first_not_of("0123456789", p) != d || d + 1 >= n.size()) return false;
  L = std::stoi(n.substr(p, d - p));
  rest = n.substr(d + 1);
  return true;
}

}  // namespace xeno
