// DeepSeek-V4.1 attention sub-layer on the GPU: every main layer's attention from its normalised input rows to its
// output rows, with the layer's KV state (window ring, compressed cache, index keys, compressor state) resident on the
// device. The CPU keeps the residual stream and the FFN; it hands the GPU the bf16 input rows of a layer and reads
// back the fp32 output rows.
//
// Per layer and step (T rows at positions pos .. pos + T - 1), in the order of the CPU path (dsv4_layer.cpp run_layer):
//   q_a, kv, compressor (kv sources), index weights (index sources) = X · W^T
//   q_norm -> q_b (+ indexer q_b) -> RoPE; index queries fp4-simulated
//   window entries (kv_norm, RoPE, kv41w), compressed positions completed by the step (softmax pool, c_norm, index key
//   = k_norm(wk · latent) -> RoPE -> fp4 grouped; latent -> RoPE -> kv41c), the compressor's carried rows
//   index sources: top-k of the visible compressed positions (+ candidate blocks at the candidate source)
//   attention over the window + the selected compressed entries with the head sinks, inverse RoPE
//   o fp8-simulated per 32 -> wo_a per group -> wo_b -> output rows
// Weights are the pack's E8S (fp8 e4m3, e8m0 per 32-K sub-block) or BF16 P16 matrices, or a GGUF pack's Q5K / Q8B /
// Q6K panels, uploaded once. Steps of more than kGemvMaxT rows run the projections as bf16 GEMMs (cuBLAS, fp32
// accumulation) on a per-layer dequantised copy; steps of up to kGemvMaxT rows run GEMV kernels whose every row is
// computed the same way whatever T is (speculative verification: a verify step's rows equal plain decoding's).
// Attention follows the same split: a row's result does not depend on the other rows of its step.
// Entry formats and the state layout are the CPU's (kv41.h, ops.h idx_store_grouped), so the conversation store's blob
// (state_export / state_import) is the same bytes for both paths.
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace xeno {

class GpuAttn {
 public:
  static constexpr int kGemvMaxT = 16;  // = kDecodeMaxT (kernels/cpu/gemv.h): the rows of a decode / verify step
  struct Mat {
    const uint8_t* data = nullptr;  // host, P16 E8S or BF16, the full matrix (node slices concatenated)
    int N = 0, K = 0;
    bool bf16 = false;
    int gguf = 0;  // a GGUF type's panels instead (kernels/cpu/gguf_quants.h): 1 = Q5K, 2 = Q8B, 3 = Q6K
  };
  struct Layer {
    int ratio = 0, kv_src = -1, idx_src = -1;
    bool kv_source = false, idx_source = false, cand_source = false, uses_cand = false;
    Mat wq_a, wkv, c_wkv, c_wgate, i_wproj, wq_b, i_wq_b, wo_b;
    std::vector<Mat> wo_a;  // per o group: [o_lora][heads per group * head_dim]
    const float *q_norm = nullptr, *kv_norm = nullptr, *c_norm = nullptr, *i_k_norm = nullptr, *sink = nullptr;
    const uint16_t* i_wk16 = nullptr;  // [index_dim][head_dim] bf16
  };
  struct Config {
    int n_layers = 0, dim = 0, n_heads = 0, head_dim = 0, rope_dim = 0, q_lora = 0, o_lora = 0, o_groups = 0;
    int window = 0, index_heads = 0, index_dim = 0, index_topk = 0, cand_block = 0, cand_topk = 0;
    float eps = 1e-6f;
    bool o_act_quant = true;
    // the o path shared with the CPUs (set_o_buffer): its last o_cpu_groups groups are theirs, in a call of any size (a
    // row's result must not depend on how many rows its call has)
    int o_cpu_groups = 0;
    // ... or in calls of up to o_cpu_rows rows only (0: any size): for CPUs whose sums are the device's bit for bit
    // (kernels/cpu/gemv_dev.h), where sharing is a matter of time alone
    int o_cpu_rows = 0;
    int max_seq = 0;  // positions a conversation can reach: address space only (reserve() brings the memory)
    int max_T = 0;    // rows per call
    int max_fwd = 0;  // rows of a forward (begin_forward; its calls are row windows of it): 0 = max_T
    int device = 0;
    int n_slots = 1;  // conversation slots (set_slot), every one with the whole max_seq address range
    int n_snap = 1;   // snapshots a slot holds (snapshot_save / snapshot_restore: index 0 .. n_snap - 1; <= kMaxSnap)
    // A thread of the object's own launches the decode / verify step calls (run_layer / run_multi return at once;
    // done() is the same): pass true when it has a CPU to spin on (driver_init pins it there).
    bool driver = false;
    std::function<void()> driver_init;
    // CUDA graphs for the decode / verify step calls (false: kernels launched one by one, for nsys / ncu)
    bool graphs = true;
    // Validation: a call of more than kGemvMaxT rows runs as windows of kGemvMaxT rows on the GEMV kernels, so a row's
    // result does not depend on how the prompt was cut into calls (the CPU's counterpart: set_amx_min_m)
    bool row_invariant = false;
  };
  static bool available();
  explicit GpuAttn(const Config& c);
  ~GpuAttn();
  GpuAttn(const GpuAttn&) = delete;
  GpuAttn& operator=(const GpuAttn&) = delete;

  // Device bytes the state and scratch take (before any layer): the planner's fixed cost.
  size_t fixed_bytes() const;
  // Upload layer l (false: out of device memory; nothing of the layer stays allocated).
  bool add_layer(int l, const Layer& w);
  bool has_layer(int l) const;
  size_t device_bytes() const;
  size_t free_device_bytes() const;

  // ---- context memory. A conversation's compressed caches and index keys (the kv sources': context_bytes_per_position
  // bytes for every position it holds) live in address ranges as long as max_seq; device memory is mapped into them in
  // chunks as the conversation grows, all slots drawing on one budget, and goes back when a slot is reset. Nothing else
  // of a slot depends on the context length.
  // set_context_budget: the device memory of the slots' chunks, taken from the device now and held (so it is there
  // when a conversation grows); context_budget() is what the device gave. 0 at construction: nothing can be reserved.
  // reserve(n): the current slot can hold positions [0, n) — calls may reach pos + T <= n. false: the budget has no
  // chunk left for it, or the device none of the lent ones; what the slot held stays.
  // context_hold(b): of the budget's chunks no slot has mapped, b bytes stay held and the others go back to the device,
  // lent to whoever can leave when a conversation grows (the caller's evictable weights); reserve() takes lent chunks
  // from the device again as it needs them. Returns the bytes held (less than b: the device gave no more, or the
  // budget has no more unmapped).
  void set_context_budget(size_t bytes);
  size_t context_budget() const;
  size_t context_hold(size_t bytes);
  size_t context_held_bytes() const;  // unmapped and held
  size_t context_bytes() const;       // mapped now, all slots
  size_t slot_context_bytes() const;  // mapped now, the current slot
  bool reserve(int64_t positions);
  int64_t reserved() const;  // positions the current slot's memory holds
  double context_bytes_per_position() const;
  size_t context_bytes_for(int64_t positions) const;  // what reserve(positions) maps in an empty slot
  size_t context_chunk_bytes() const;                 // the granule a reserve grows by, per cache
  size_t step_graphs() const;                         // decode / verify step graphs held now
  // The most step graphs kept (the least recently launched go first): a graph holds about kGraphBytes of device
  // memory, which must stay within what the context budget leaves.
  static constexpr size_t kGraphBytes = size_t(256) << 10;
  void set_graph_limit(size_t n);

  // Host memory the input / output rows live in (pinned here; optional, but unregistered memory is staged by copies).
  bool register_host(void* p, size_t bytes);

  // ---- a forward: the RoPE rows of positions [rope_lo, rope_lo + rope_n) of both tables ([n][rope_dim] cos/sin
  // pairs: the window table for ratio-0 layers, the compressed table for the others), the YOCO window cut (win_lo < 0:
  // none; it applies to layers after dec0) and whether the state changes are recorded for rollback.
  // rope_avail: the rows readable at the two pointers (>= rope_n): a step uploads that far ahead, and the steps
  // inside the uploaded positions upload nothing.
  void begin_forward(int pos, int T, const float* rope_win, const float* rope_comp, int64_t rope_lo, int rope_n,
                     int64_t win_lo, int dec0, bool recording, int rope_avail = 0);
  // Layer l, rows [0, T) of the step at positions pos .. (the caller's row window: pos and x already moved).
  // x: input rows [T][ldx] (host), bf16 (x_bf16) or fp32 (rounded to bf16 here). kv_only: the rows only publish their
  // window entries. out[0..n_out): output rows [T][ldo] fp32 (host), one copy each. Asynchronous: every call (kv_only
  // too) advances the completion sequence by one when it has finished, input read and output written (done()).
  void run_layer(int l, int pos, int T, const void* x, int64_t ldx, bool x_bf16, bool kv_only, float* const* out,
                 int n_out, int64_t ldo);
  // The step's next call, launched before its input rows are there: its kernels wait on the device until run_layer is
  // called with the same arguments, which then only lets it go (a launch is tens of microseconds the rows would wait
  // for). x is read and out written after that. It must be the next call made. False: not launched (no driver thread
  // or no step graphs) — run_layer is then an ordinary call.
  bool prelaunch(int l, int pos, int T, const void* x, int64_t ldx, bool x_bf16, float* const* out, int n_out,
                 int64_t ldo);
  // Layer l's projection matrices read into the device's cache, the first `bytes` of them in the order a call reads
  // them: a call of the layer that follows finds them there instead of waiting for device memory. It is work for the
  // device's memory while nothing else uses it (the CPUs' FFN); `stream`: the CUDA stream whose work it follows (null:
  // this object's calls). It changes no result.
  void preload(int l, size_t bytes, void* stream = nullptr);
  struct Call {
    int slot, pos, T;
  };
  static constexpr int kMultiMax = 6;
  // One call for the step rows of several conversations (decode / verify steps, at most kGemvMaxT rows in all): the
  // rows of cs[0], then cs[1], ... in x and out, each conversation's in its slot's state at its positions. The
  // projections run once over all rows; the result of a row is the one run_layer gives it. One completion number.
  // Leaves cs[0].slot current.
  void run_multi(int l, const Call* cs, int n, const void* x, int64_t ldx, bool x_bf16, float* const* out, int n_out,
                 int64_t ldo);
  // run_multi's call launched ahead of its input rows, as prelaunch: run_multi with the same arguments lets it go.
  bool prelaunch_multi(int l, const Call* cs, int n, const void* x, int64_t ldx, bool x_bf16, float* const* out,
                       int n_out, int64_t ldo);
  // calls finished so far (since construction): call number n (1-based) has finished once done(n)
  bool done(uint64_t n) const;
  // Device memory the device reads right behind a step call of layer l (the layer's shared expert): the call's side
  // read brings it into the device's cache once the call's last output projection has read its matrix. w: 16-byte
  // aligned device memory that stays; null: none.
  void set_side_extra(int l, const void* w, size_t bytes);
  // ---- the o path shared with the CPUs (Config::o_cpu_groups = m > 0). A step call (at most kGemvMaxT rows) whose
  // first output rows lie in an output buffer with an o buffer runs wo_a for the first o_groups - m groups only and
  // wo_b over their columns: its output rows are that partial sum. Before it, the rows' o of the last m groups (bf16
  // [T][n_heads * head_dim], their columns only) go to the o buffer at the same rows, and o_ready(n) turns true once
  // call n has written them. The CPUs compute the rest and add it. o: host memory, registered (register_host), `rows`
  // rows as out.
  void set_o_buffer(const float* out, uint16_t* o, int rows);
  bool o_ready(uint64_t n) const;
  bool o_shared(int l, int T, const float* out,
                int64_t ldo) const;  // whether layer l's call of T rows into out shares its o path
  // the splits of K whose partial sums a step call's GEMV of a matrix adds in order (splits of whole 128-K chunks,
  // ceil(chunks / splits) each): what a core needs to know to repeat the sums
  static int gemv_splits(int K);
  void wait();  // every call so far has finished
  // after the layer's indexer (index sources): the selection rows of the call at `pos` (synchronous; validation hooks)
  void selection(int pos, int T, int32_t* sel, int32_t* nsel, int ld);

  // ---- conversation slots: every call below acts on the current slot's state (KV rings and caches, compressor state,
  // snapshot, rollback record, the forward's context). Calls of different slots may be in flight together: the
  // device runs them in submission order. Layers are added with slot 0 current. A forward of more than kGemvMaxT rows
  // uses the one scratch of that size (its selections and RoPE rows): one such forward at a time over all slots.
  int slots() const;
  void set_slot(int s);
  int slot() const;

  // ---- state
  void reset();  // the current slot: empty, its context memory back to the budget
  // snapshot i of the current slot: its rolling state (rings, compressor rows, cache counts) now; restoring it
  // truncates the caches to those counts. The caller keeps track of which index holds what.
  static constexpr int kMaxSnap = 4;
  void snapshot_save(int i);
  void snapshot_restore(int i);
  void rollback(int keep);  // the last recorded forward keeps its first `keep` rows
  // the conversation blob's segments of layer l in the CPU layout (dsv4_state.cpp state_segments): k = 0 ring
  // (window * 640 B), 1 / 2 compressor kv / score rows, 3 compressed entries (n_comp * 288 B), 4 index-key groups
  // (ceil(n_comp / 16) * 1088 B); n bytes from / to host memory, from byte `off` of the segment on
  int n_comp(int l) const;
  void set_n_comp(int l, int n);
  void state_copy(int l, int k, void* host, size_t n, bool to_host, size_t off = 0);
  static size_t comp_state_floats(int ratio, int head_dim) { return (size_t)ratio * head_dim; }

  // tests: matrix m uploaded on its own, then mode 0: the step GEMV of T (<= kGemvMaxT) fp32 rows x [T][K] into y
  // [T][N]; 1: the prefill projection (the dequantised copy, cuBLAS) of T (<= Config::max_T) rows x rounded to bf16; 2:
  // the dequantised copy itself, y [N][K]. m must be no larger than the Config's largest matrix of its kind.
  bool test_linear(const Mat& m, const float* x, int T, float* y, int mode);

  struct Impl;

 private:
  Impl* p_ = nullptr;
};

}  // namespace xeno
