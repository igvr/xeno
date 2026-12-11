// Compressed attention state of DSV4.1 (model.py Compressor + Indexer.owns_k + Attention._compress_kv), kv sources
// only. Position B of source l from its pooled latent lat[D] (ratio 1: the token's wkv row; ratio r > 1: the softmax
// pool of positions [B·r, B·r + r), no overlap): latent = norm(lat); index key k = k_norm(wk · latent) from the
// RoPE-free latent, RoPE at B·r, fp4 (32, ue8m0) into the grouped index-key cache; then the latent, RoPE at B·r, fp4
// (16, e4m3 scales) into the compressed KV cache. The fp32 intermediates keep the engine's convention (model.py
// rounds them to bf16 between steps); both quantisations are exact (kv41.h).
#pragma once
#include "model/dsv4_parts.h"

namespace xeno {

// Positions of one kv source finalised together: wk (128 KB of bf16) is read once per batch, each key's dot product
// unchanged. A decode / verify step's positions are one batch.
constexpr int kComp41Batch = kDecodeMaxT;
static_assert(kDecodeMaxT <= GpuMoe::kMaxExactTok,
              "a verify step's GPU experts must take the GPU's decode kernels: "
              "past kMaxExactTok tokens a submit runs the prefill kernels, whose sums round differently");

// The state-update thread's batch of completed positions (layer_state_update)
struct Comp41Pending {
  alignas(64) float lat[kComp41Batch * 512];
  int64_t B0 = 0;
  int n = 0;
};

// Decode / verify steps run the layer state update on the last worker, off the q path. The wk matvec of the step's
// positions would stream through that one core; instead the state node's other workers (`parts`) each project a
// slice of the 128 key rows after their q_b share, from the latents the state thread publishes, and the state thread
// waits for them and finishes the entries. Rows are whole dot products: the same values as one thread computing all
// of them. Each participant writes its rows [n][e − b] into its own 64-byte-aligned slot (no line shared between
// writers). parts == 0: the state thread projects alone (prefill splits positions over all workers instead).
struct Comp41Coop {
  alignas(64) std::atomic<int> ready{0};  // 1: lat / n published (state thread, release)
  alignas(64) std::atomic<int> done{0};   // participants finished their rows (release)
  alignas(64) float k[kComp41Batch * 128];
  std::vector<float> slots;  // participant p's rows at slot(p) (16-float aligned)
  const float* lat = nullptr;
  int n = 0, parts = 0;  // parts: set by the state thread's worker before the state job (run_layer)
  size_t slot_floats(int parts_, int rows) const {
    return ((size_t)kComp41Batch * ((rows + parts_ - 1) / parts_) + 15) & ~(size_t)15;
  }
  float* slot(int p, int parts_, int rows) {
    float* base = (float*)(((uintptr_t)slots.data() + 63) & ~(uintptr_t)63);
    return base + (size_t)p * slot_floats(parts_, rows);
  }
  void reserve(int max_parts, int rows) {
    size_t need = 16;
    for (int p = 1; p <= max_parts; ++p) need = std::max(need, (size_t)p * slot_floats(p, rows) + 16);
    slots.assign(need, 0.f);
  }
};

// out[i] = Σ_j softmax_j(sc_j[i]) · kv_j[i] over n rows of d dims (d a multiple of 16, <= 512); sc_j = scp[j]
void softmax_pool(const float* const* kvp, const float* const* scp, int n, int d, float* out);

// ---- Prefill chunks: a compressor block's pooled entry depends only on its rows, wherever those are — the chunk's
// projections or the carried state — so the blocks are pooled in parallel (state_update_par) with the same arithmetic
// as the serial path.
struct CompRow {
  const float *kv, *sc;
};
// raw row of absolute position q of a compressor for a chunk at pos
inline CompRow comp_row(const CompState& cs, const float* ckv, const float* csc, int64_t pos, int64_t q) {
  const int r = cs.ratio, d = cs.d;
  if (q >= pos) return {ckv + (size_t)(q - pos) * d, csc + (size_t)(q - pos) * d};
  const int slot = (int)(((q % r) + r) % r);  // carried rows of the current (incomplete) block
  return {cs.kv + (size_t)slot * d, cs.score + (size_t)slot * d};
}
// pooled output of block B (positions [B·r, B·r + r)): the rows comp_step would have pooled at its completion
inline void comp_pool_block(const CompState& cs, const float* ckv, const float* csc, int64_t pos, int64_t B,
                            float* out) {
  const int r = cs.ratio, d = cs.d;
  const float* kvp[256];
  const float* scp[256];
  for (int j = 0; j < r; ++j) {
    const CompRow rw = comp_row(cs, ckv, csc, pos, B * r + j);
    kvp[j] = rw.kv;
    scp[j] = rw.sc;
  }
  softmax_pool(kvp, scp, r, d, out);
}
// carried rows after the chunk [pos, pos + T), as comp_step leaves them
inline void comp_store_tail(CompState& cs, const float* ckv, const float* csc, int64_t pos, int T) {
  const int r = cs.ratio, d = cs.d;
  for (int64_t q = std::max<int64_t>(pos, pos + T - r); q < pos + T; ++q) {
    const CompRow rw = comp_row(cs, ckv, csc, pos, q);
    const int slot = (int)(q % r);
    float* dk = cs.kv + (size_t)slot * d;
    float* ds = cs.score + (size_t)slot * d;
    if (rw.kv != dk) memcpy(dk, rw.kv, (size_t)d * 4);
    if (rw.sc != ds) memcpy(ds, rw.sc, (size_t)d * 4);
  }
}

// compressed entries visible to a query at absolute position q
inline int visible(int64_t q, int ratio) { return ratio ? (int)((q + 1) / ratio) : 0; }

// The DSV4.1 indexer's per-thread lists (indexer_select_v41): tokens are scored in rounds of kSub. The candidate
// source also publishes per token the CK best key blocks as a bit mask (cmask); later index sources score only
// inside them. Nothing here outlives a forward.
struct IndexerScratch {
  static constexpr int kSub = 64;
  const bool bf16 = idx_bf16_enabled();     // bf16 brgemm scoring on AMX, else VNNI int8
  std::vector<uint64_t> cnd;                // [nthreads][kSub][index_topk] sorted local top-k (idx_key, descending)
  std::vector<int> ncnd;                    // [nthreads][kSub]
  std::vector<std::vector<uint64_t>> bcnd;  // [nthreads · kSub] candidate source: sorted local top-CK blocks
  uint32_t* cmask = nullptr;                // [T_max][cm_words] candidate blocks per token (candidate source)
  uint8_t* call = nullptr;                  // [T_max] 1: every reachable block is a candidate (mask not written)
  int64_t cm_words = 0;
};

}  // namespace xeno
