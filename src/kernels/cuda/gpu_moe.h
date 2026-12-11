// GPU-resident MoE experts (co-processor for batch-1 decode and small verification batches).
//
// Weights keep the CPU "P16" layouts (F4 = MXFP4 with e8m0/32 scales, E8S = FP8 e4m3 with an e8m0 scale per (panel,
// 32-K sub-block)), as *full* (unsplit) matrices: w1/w3 [inter x dim], w2 [dim x inter]. A full P16 matrix is the
// concatenation of the per-node row slices of a pack, so uploads need no repacking.
//
// Per layer the CPU submits (token, slot, routing weight) assignments; the GPU computes
//   y[t] = Σ_assignments weight · W2( silu(min(W1 x_t, L)) · clamp(W3 x_t, -L, L) )
// asynchronously while the CPU threads process the remaining experts. Results land in pinned host memory.
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace xeno {

class GpuMoe {
 public:
  static constexpr int kMaxTok = 8;  // tokens per kernel group (submits are split into groups of 8 tokens)
  // Submits of up to this many tokens are decode / verify steps (model/dsv4_kv.h static_asserts kDecodeMaxT <= this):
  // every token's result is the one a one-token submit gives, bit for bit — each group of 8 runs the decode kernels
  // with the decode split. Longer submits are prefill chunks (other kernels, other partial sums: the same to ~1e-6
  // relative).
  static constexpr int kMaxExactTok = 16;
  // large-M path: an expert with at least this many assignments in one submit (prefill: the shared expert) runs on
  // tensor cores from bf16 copies of its weights instead of the GEMV kernels' 8-token groups (other rounding)
  static constexpr int kBigTok = 32;
  static constexpr int kMaxJobs = 64;  // distinct experts per group
  struct Config {
    int n_layers = 0, n_slots = 0;  // slots per layer = routed experts + shared expert(s)
    int dim = 0, inter = 0;
    int max_tokens = 256;  // per submit
    float swiglu_limit = 0;
    int device = 0;
    // runs first on the driver thread (pin it off the workers' cores: ThreadPool::aux_cpu)
    std::function<void()> driver_init;
    // the caller's page-aligned memory for the result rows (max_tokens x dim floats), registered here and kept by the
    // caller until this object is gone; null: allocated here
    void* result_host = nullptr;
    // decode submits through the (then spinning) driver thread too: pass true when it has a CPU of its own (an SMT
    // sibling of a worker)
    bool decode_driver = false;
    // Called by the thread that launches a decode step's work (at most kMaxExactTok rows) once its last launch is made,
    // with the CUDA stream that one went to: what the callee queues there runs on the device when the step's work is
    // done.
    std::function<void(void* stream)> tail;
    // CUDA graphs for the decode steps (false: kernels launched one by one, for nsys / ncu)
    bool graphs = true;
    // count what the prefill submits reuse (reuse_stats; tests)
    bool reuse_stats = false;
    // device memory add_expert leaves free: what the caller still takes (step graphs, the conversations' context)
    size_t keep_free = 0;
    // GGUF experts: add_expert takes ggml's rows of a GGUF type (the WFmt value of the type: IQ2XXS .. Q6K) and only
    // those; the kernels are llama.cpp's (kernels/cuda/ggml)
    bool gguf = false;
  };
  // Device memory to leave unallocated for the decode step graphs of both GPU paths and the driver's own needs; more
  // on a GPU that also drives a display (filling it starves the display driver).
  static size_t step_reserve_bytes();
  static bool available();  // a usable CUDA device exists (and the build has CUDA)
  explicit GpuMoe(const Config& c);
  ~GpuMoe();
  GpuMoe(const GpuMoe&) = delete;
  GpuMoe& operator=(const GpuMoe&) = delete;

  // fmt: 0 = F4, 10 = E8S, with Config::gguf 12 .. 20 = rows of IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / Q5_K / Q8_0 /
  // IQ1_S / Q2_K / Q6_K (WFmt values; any other is fatal). Returns false when the device is out of memory.
  // fmt2 / fmt3: w2's / w3's format when it differs (GGUF experts only; -1 = fmt)
  bool add_expert(int layer, int slot, int fmt, const void* w1, const void* w3, const void* w2, int fmt2 = -1,
                  int fmt3 = -1);
  // Frees a resident expert's device memory (false: not resident). Only while no submit is in flight.
  bool remove_expert(int layer, int slot);
  bool resident(int layer, int slot) const;
  size_t device_bytes() const;
  size_t free_device_bytes() const;
  void set_keep_free(size_t bytes);  // Config::keep_free from here on
  size_t device_granule() const;     // the unit the device hands memory out in
  // the device memory of a resident expert's three matrices when they are one run (w1, w3, w2); false: none
  bool expert_range(int layer, int slot, const void*& w, size_t& bytes) const;
  const char* device_name() const;

  // Host memory the x rows of submit() will come from (e.g. the model's node-0 activation buffer): pinned and mapped
  // here so that prefill submits DMA the rows, and decode / verify steps read them from there on the device, instead
  // of copying them through the staging buffer on the calling thread (8 MB per 512-token chunk — on the critical path
  // of node 0's routing thread). Optional; false if CUDA refuses. Four ranges at most (the pipelined prefill's two
  // streams, the decode steps' two buffer sets).
  bool register_input(const void* x, size_t bytes);
  // Asynchronous: x [T][dim] fp32 host rows (T <= max_tokens); n assignments with tok[i] < T and slot[i] resident in
  // `layer`. Tokens without assignments get y = 0. x must stay unchanged until ready().
  void submit(int layer, const float* x, int T, const int32_t* tok, const int32_t* slot, const float* wt, int n);
  // A decode / verify step in two parts. submit_pre starts the expert in `slot` for all T rows with weight 1 (the
  // shared expert: it does not wait for the routing); the submit() of the step's whole assignment list, which must
  // follow with the same layer, x and T, adds the others. The result is the one submit's, bit for bit: the sums run in
  // slot order, so `slot` has to be the list's highest. False, and nothing is started: T > kMaxExactTok (or
  // max_tokens), or the slot is not resident.
  bool submit_pre(int layer, const float* x, int T, int slot);
  // ---- Experts streamed into prefill submits from the CPU's node slices: a submit may name some of them (stream).
  // CEEPUQ records (kernels/cpu/ceepuq.h format v3/v4) and F4I slices are computed exactly as the CPU computes them,
  // their down outputs to the host rows (set_exact_rows); GGUF panels are decoded to bf16 for the tensor-core path
  // (set_panel_stream). Not for decode / verify steps (T <= kMaxExactTok).
  struct CeepuqTables {
    const int8_t* table[5] = {};  // per K (2..4): table_size(K) entries
    int size[5] = {};
    float scale[5] = {};
    bool s256 = false;
  };
  // per layer (null: no CEEPUQ experts): hidden-side signs [dim], intermediate-side signs [inter]
  bool set_ceepuq(const CeepuqTables& t, const std::vector<const float*>& sh, const std::vector<const float*>& si);
  bool ceepuq_ready() const;
  struct CeepuqRec {
    const uint8_t* rec =
        nullptr;  // a node slice (CEEPUQ: ceepuq::slice_record layout; F4I: panels and metadata), host memory
    size_t bytes = 0;
    int strip0 = 0;  // its first 16-row strip in the full matrix
    int strips = 0;  // F4I: its strips (a CEEPUQ record holds its rows)
  };
  static constexpr int kMaxSlices = 16;
  struct StreamExpert {
    int slot = -1;
    int n[3] = {0, 0, 0};  // slices of w1, w3, w2
    CeepuqRec r[3][kMaxSlices];
    // -1: CEEPUQ records; WFmt::F4I: F4I node slices; else the slices are P16 panels of this GGUF format (WFmt IQ2XXS
    // .. Q6K; strip0 = the first panel, set_panel_stream)
    int fmt[3] = {-1, -1, -1};
  };
  // add_expert from the CPU's panel slices of the GGUF formats (a StreamExpert with fmt set, the slices covering each
  // matrix): copied to the expert's device memory and turned into ggml's rows there, queued on the submits' stream —
  // the slices must stay as they are until sync() (pageable memory: until the call returns). Only while no submit is
  // in flight. False: not possible here (the caller unpacks the rows itself), or out of memory.
  // reserve: Config::keep_free stays free (false: the caller places the expert in memory it has freed itself)
  bool add_expert_panels(int layer, const StreamExpert& e, bool reserve = true);
  // The same for an expert that takes the device memory of the resident (layer_out, slot_out), which leaves: no
  // allocation, nothing freed. False (and nothing changed): the two are not the same size, or as add_expert_panels.
  bool replace_expert_panels(int layer_out, int slot_out, int layer, const StreamExpert& e);
  void sync();  // what add_expert_panels queued is done
  // tests: FNV-1a of every resident expert's device bytes, in (layer, slot) order
  uint64_t weights_hash() const;
  bool panel_stream() const;  // set_panel_stream() succeeded
  // Streamed experts given as panel slices of the GGUF formats (the CPU's layout, kernels/cpu/gguf_quants.h): copied
  // to the device, decoded to bf16 rows with ggml's formulas, then the tensor-core path. Needs that path.
  bool set_panel_stream();
  // host memory the records live in (DMA); unregistered records are copied through the driver's staging (slow)
  bool register_records(void* p, size_t bytes);
  // Host ranges pinned for the streamed experts' copies, counted: pin(p, n) holds every page of [p, p + n) until the
  // matching unpin(p, n) (ranges may share pages; a copy of a record is split where its pinned ranges meet). Pinning
  // costs the driver ~12 MB per GB of the calling thread's policy node. false: not pinned (nothing held).
  bool pin(const void* p, size_t bytes);
  void unpin(const void* p, size_t bytes);  // waits until nothing in flight reads the device's copies' sources
  size_t pinned_bytes() const;
  size_t pinned_ranges()
      const;  // registrations (each costs the driver ~25 KB of its CPU's node, beside the per-GB cost)
  // Streamed CEEPUQ and F4I experts are computed exactly as the CPU computes them, and their down outputs (CEEPUQ:
  // rotated, y') go to these host rows [nrows][dim] (registered here), not into the GPU's sum: a submit's in its stream
  // list's order, each expert's rows in its token order. exact_rows_ready(seq): the rows of submit seq are there
  // (last_seq: the last submit's). The CEEPUQ path's buffers (set_ceepuq) serve both.
  bool set_exact_rows(float* rows, size_t nrows);
  bool exact_rows_ready(unsigned seq) const;
  unsigned last_seq() const;
  // tests: one streamed expert computed exactly as the CPU computes it. CEEPUQ (ceepuq_gemm and the ceepuq_moe.cpp
  // activation side): x [T][dim] the layer's input rows, tok / wt its M rows and routing weights → y [M][dim] its
  // rotated down outputs y'; when not null gu [M][2 inter] (g' then u'), qh [M][inter] / qhs [M][inter / 128] (h' and
  // its scales). F4I (e.fmt WFmt::F4I; gemv, act_prepare, swiglu_row): y its down outputs, gu g then u, qh the int8
  // rows of h, qhs [M][inter / 32] half their scales. M <= min(max_tokens, 512).
  bool ceepuq_exact(int layer, const StreamExpert& e, const float* x, int T, const int* tok, const float* wt, int M,
                    float* y, float* gu = nullptr, int8_t* qh = nullptr, float* qhs = nullptr);
  void submit(int layer, const float* x, int T, const int32_t* tok, const int32_t* slot, const float* wt, int n,
              const StreamExpert* sx, int nsx);

  // A second copy of the prefill result on other memory (multi-group submits: T > kMaxTok): `mem`, at least
  // max_tokens * dim * 4 bytes of populated host memory that stays valid for the object's life — the model places it
  // on the socket the result buffer is not on, whose nodes would otherwise each read the whole buffer across the
  // socket link. Pinned and mapped here; the combine kernel writes both buffers. false if CUDA refuses.
  bool add_mirror(void* mem, size_t bytes);
  // The mirror's y of the last submit (valid like result()), or null: no mirror, or a submit that did not write it.
  const float* result_mirror() const;
  bool ready() const;           // last submit finished (non-blocking, thread-safe)
  const float* result() const;  // y of the last submit (only valid once ready())
  // Waits for the last submit; returns y [T][dim] in pinned host memory (valid until the next submit).
  const float* wait();
  // Config::reuse_stats: per layer, what its multi-group submits (prefill) reused from the submit before. Read after
  // wait().
  struct ReuseStats {
    long submits = 0;                    // multi-group submits
    long no_gemv = 0;                    // of them: every expert on the tensor-core path (no GEMV-path job)
    long bigs = 0;                       // tensor-core experts
    long bf16_kept = 0;                  // of them: bf16 weights still there from the submit before (no dequantisation)
    long streamed = 0;                   // streamed GGUF experts (panels; not resident)
    long stream_hits = 0;                // of them: panels still on the device (no upload)
    double up_bytes = 0, hit_bytes = 0;  // panel bytes uploaded / not uploaded again
  };
  std::vector<ReuseStats> reuse_stats() const;
  void reuse_stats_clear();

  struct Impl;  // (public so kernel launch helpers in the .cu can see it)

 private:
  void submit_impl(int layer, const float* x, int T, const int32_t* tok, const int32_t* slot, const float* wt, int n,
                   int kind = 0);
  Impl* p_ = nullptr;
};

}  // namespace xeno
