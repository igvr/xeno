# Architecture

## Principles

1. **Batch-1 decode is bandwidth bound.** The two Xeon Max packages stream ~1.3 TB/s from HBM; the GPU ~0.6 TB/s from
   its own memory; PCIe carries ~25 GB/s. The model runs on the CPUs out of HBM, and the GPU is a concurrent
   co-processor for the work that suits it (attention, the hottest experts).
2. **Locality.** Every weight matrix is sliced over the 8 NUMA nodes; each node streams only its own HBM. Only
   activations cross nodes.
3. **Every byte of HBM is model.** Packs load with `O_DIRECT` into node-local hugepages; GPU-only tensors never enter
   HBM; rarely-read data (cold experts, the token embedding, Engram rows, parked conversations) lives in DDR.
4. **Exactness.** Speculative decoding, conversation parking and the CPUs' share of the GPU's output projection
   (`--o-share`) never change a token: each path is bit-identical to the plain one, and tests check it. A prefill's
   result depends on how the prompt is cut into forwards (the chunk size, and the cuts at snapshots and shared
   prefixes); GGUF experts on the GPU round differently from the CPU's.

## Execution model

One process, one `ThreadPool` (`src/platform/threadpool.h`): one pinned worker per physical core, grouped by node.
SMT siblings carry only the few auxiliary threads (GPU drivers, Engram I/O). Barriers are hierarchical (node, then
global); a worker waiting at a barrier prefetches its slice of the next matrix. Waits park the logical thread with
`tpause` instead of spinning.

A decode layer:

1. **HC mix.** The residual stream (`hc_mult` copies) is replicated per node and updated identically everywhere.
2. **Projections.** Column-parallel GEMVs write their node's rows into shared buffers; a barrier publishes them.
   Workers steal panels within their node (`colpar`).
3. **Attention** on the GPU (or the CPUs): compressed KV with a sliding window, the lightning indexer selects the
   compressed blocks a query attends to. The CPUs may compute part of the output projection with the GPU's own order
   of sums (`--o-share`).
4. **MoE.** Routing is node-redundant; each node computes its row slice of every selected expert, the gate/up
   results are exchanged and the down projection is split again. Decode runs the MoE as a dataflow between nodes
   rather than barrier phases. GPU-resident experts run concurrently and are folded into the residual.

A forward of at most 16 rows is a *step* (decode, or a verify step with drafts); a longer one is a prefill *chunk*.
A row's result never depends on the other rows of its step; a chunk's rows round as the prefill kernels do, which
differs between chunk sizes. With GPU attention, prefill forwards of 1024 rows or more run as two pipelined
micro-chunks: the GPU's attention of one overlaps the CPUs' FFN of the other.

## Weight formats

Matrices are stored as **P16 panels**: 16 rows x K in chunks of 128, one 32-bit lane per row, so a node's slice is a
contiguous run of panels and the GPU reads the very same bytes.

| format | bits/weight | use |
|---|---|---|
| F4 / F4I | 4.25 / ~4.0 | MXFP4 experts, exact (F4I keeps the block scales in-band) |
| E8S | 8.06 | FP8 e4m3 with e8m0 scales per 32 columns: the checkpoint's FP8 linears, exact |
| GGUF (IQ1S .. Q8) | 1.6–8.5 | GGUF block quants as panels |
| CEEPUQ | ~2–4 | trellis-coded routed experts: hash-LUT trellis, block-128 Hadamard rotation, per-region rates |
| BF16 / F32 | 16 / 32 | routers, compressors, small dense matrices |

CEEPUQ records (`L<l>.ceepuq`) are not part of the pack's node files: at load each layer record is cut into per-node
slices and placed in node memory or the DDR tier according to the placement plan. Activations are rotated and
quantised to int8 once per token and 128-column block; the GEMMs decode the trellis on the fly (AVX-512 or AMX-INT8).

## Memory tiers

* **Topology** (`src/platform/numa.h`): CPU-less memory nodes are HBM when they are DAX targets or by HMAT bandwidth,
  the others DDR. Every node of cores takes its nearest HBM node for all node allocations.
* **Experts move between HBM and DDR** by use (`src/model/moe_tier.h`): decayed use counts per expert, promotions and
  demotions per size class through spare slots, copies by Intel DSA. The residency survives restarts (`--tier-state`).
* **GPU experts**: the hottest experts as exact MXFP4 in device memory; CEEPUQ experts the GPU decodes itself can be
  streamed during prefill.
* **Fit**: before allocating, the loader checks a per-node table of everything it will place (`src/model/dsv4_fit.h`)
  and refuses to start with the table when it does not fit.

## DeepSeek-V4.1 specifics

* Compressed KV and index keys are shared across layers (kv sources); 890 bytes per token for all caches, ~0.9 GB at
  1M tokens.
* **Engram**: two n-gram embedding tables (~100 GB each) stay on NVMe; a chunk's rows are hashed when the forward
  starts and read with io_uring (`O_DIRECT`, registered buffers) on a dedicated I/O thread with a direct-mapped DDR
  row cache, one chunk ahead during prefill.
* **DSpark drafter**: three chained draft blocks with Markov and confidence heads.

## Speculative decoding

* Two draft lanes: the DSpark drafter and an in-context **copy drafter** (LZ77-style hash chains over the
  conversation's tokens, with a refutation memory per context).
* **Draft length**: per lane, k = argmax E(k) - λ t(k) over the calibrated acceptance of each draft's confidence and
  the measured step times, λ the generation's achieved rate. The copy lane drafts a step when its value beats the
  model lane's.
* **Verification** is one forward over the k + 1 tokens with recording; rejection rolls back window rings,
  compressor states, the Engram hasher and the GPU attention state exactly. Sampled decoding uses exact speculative
  sampling with the drafter's full distribution.

## Conversations and the store

The GPU attention holds the KV state of several conversations in one context memory pool; a step can serve several
conversations at once. When a request belongs to another conversation, the current one is parked (its state after
`pos` tokens: rolling state plus caches) in DDR or on disk (`--store-dir`), and the longest parked conversation the
prompt extends is resumed. Switching costs milliseconds instead of a re-prefill.

## Source map

| area | files |
|---|---|
| pool, barriers, waits | `src/platform/threadpool.*`, `src/platform/wait.*` |
| allocation, topology | `src/platform/numa*.cpp` |
| pack loading | `src/io/pack*.cpp` |
| GEMV / GEMM kernels | `src/kernels/cpu/gemv*.cpp`, `gemm*_amx.cpp`, `brgemm*.cpp` |
| CEEPUQ | `src/kernels/cpu/ceepuq*.{h,cpp}`, `src/model/ceepuq_place.*`, `src/kernels/cuda/gpu_moe_ceepuq.cuh` |
| GPU attention / experts | `src/kernels/cuda/gpu_attn*.cu`, `gpu_moe*.cu` |
| model | `src/model/dsv4_impl.h` (the model's components), `dsv4_forward.cpp`, `dsv4_layer.cpp`, ... |
| MoE dataflow and tiers | `src/model/moe_*.{h,cpp}` |
| engine and speculation | `src/runtime/engine*.cpp`, `spec.*`, `copy_draft.*` |
| server | `src/server/` |
