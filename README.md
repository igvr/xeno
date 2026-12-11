# XENO

A C++20 / CUDA inference engine for one model on one class of machine: **DeepSeek-V4.1-Flash** on a dual-socket
**Intel Xeon CPU Max** server (HBM2e on package, AMX) with an **NVIDIA RTX 40-series** GPU beside it. Batch-1 decode
is memory-bandwidth bound, so the engine is built around keeping every weight byte next to the cores that read it.

* **NUMA tensor parallelism.** The machine runs as 8 SNC4 nodes (14 cores and 16 GiB of HBM each). Every matrix is
  split column-parallel over the nodes at 16-row panel granularity; no weight byte crosses a node. Only activations
  (kilobytes) cross the mesh and UPI.
* **Packed weight formats read in place.** AVX-512 VNNI / BF16 GEMVs and AMX kernels decode MXFP4, FP8, GGUF block
  quants and **CEEPUQ** (trellis-coded routed experts, ~2–4 bits per weight; an EXL3-family code a CPU core decodes
  3–4× faster than EXL3, [docs/CEEPUQ.md](docs/CEEPUQ.md)) directly from their panels. Prefill GEMMs,
  attention and the lightning indexer run on an AMX-BF16 brgemm generated at run time.
* **Memory tiers.** Hot experts live in HBM, cold ones in DDR and move between the tiers by use (DSA copies); the GPU
  holds the attention of every conversation plus the hottest experts as exact MXFP4.
* **GPU co-processor.** DeepSeek-V4.1 attention (compressed KV, lightning indexer) and part of the experts run on the
  GPU concurrently with the CPUs; prefill pipelines two micro-chunks so neither side waits.
* **Speculative decoding.** The checkpoint's DSpark drafter plus an in-context copy drafter, adaptive draft length,
  bit-exact rollback: greedy output does not depend on the drafts. Prefill output does depend on how the prompt is cut
  into forwards (`--prefill-chunk`).
* **Conversations.** Several conversations stay resident on the GPU; idle ones are parked in DDR or on disk and resume
  without a re-prefill. Shared prefixes are reused.
* **OpenAI-compatible HTTP server** with SSE streaming, reasoning content, tool calls, heartbeats during long prefills
  and cancellation of requests whose client went away.
* **Instrumented.** Every load step, layer phase, barrier wait, GPU kernel, tier move and HTTP request is a
  [Tracy](https://github.com/wolfpld/tracy) zone (see [docs/PROFILING.md](docs/PROFILING.md)). Logging is
  [spdlog](https://github.com/gabime/spdlog).

Reference numbers (2x Xeon CPU Max 9480, RTX 4080 SUPER, 64 GB DDR5, CEEPUQ pack, 8k-token prompt): prefill ~2400
tok/s, decode ~79 tok/s without drafts and ~137 tok/s with speculative decoding.

## Requirements

* Two Xeon CPU Max sockets in SNC4, flat memory mode (1LM) with DDR5 installed; the engine also runs on any AVX-512
  machine with VNNI and BF16 (AMX paths are used when present), but its memory plans assume this topology.
* Linux with 1 GiB hugetlb pages, `libnuma`, `liburing`, `pcre2`, optionally ICU. `idxd` (DSA) user work queues and
  `CAP_SYS_RAWIO` for DSA-driven tier moves (without them the copies run on the cores).
* GCC 13+ (C++20), CMake 3.28+, Ninja. CUDA 12.4+ for the GPU backend (sm_89 by default).
* spdlog (system package, or fetched at configure time); Tracy is fetched at configure time.

## Build

```bash
cmake -S . -B build -G Ninja                    # -DXENO_TRACY=ON for profiling, -DXENO_CUDA=OFF for CPU-only
ninja -C build
```

Binaries land in `build/apps/`: `xeno` (generate / chat / bench / topo / power), `xeno-server`, `xeno-convert`
(Hugging Face checkpoint to pack) and `xeno-gguf` (GGUF quant to pack).

## Run

A **pack** is a directory holding the model split per node (`node<N>.bin`, `ddr<N>.bin`, `gpu.bin`, `common.bin`), its
manifest, tokenizer, Engram tables and optionally CEEPUQ expert records with a placement plan. A pack may carry its
own settings in `serve.json`, so `--pack` alone serves it:

```json
{ "ceepuq": "ceepuq", "ceepuq-tables": "ceepuq_tables_s256.bin", "ceepuq-plan": "placement.json",
  "context": 1048576, "prefill-chunk": 2048, "o-share": 2 }
```

Make a pack from the Hugging Face checkpoint (attention on the GPU, the engine's fast configuration) or from a GGUF
quant, then write its Engram metadata:

```bash
build/apps/xeno-convert --arch dsv4 --src /path/to/DeepSeek-V4.1-Flash --out models/my-pack --gpu-attn
build/apps/xeno-gguf --model /path/to/model.gguf --out models/my-gguf-pack --gpu-attn
python3 scripts/engram_meta.py --ckpt /path/to/DeepSeek-V4.1-Flash --out models/my-pack/engram_meta.bin
```

CEEPUQ expert records and their placement plan come from the quantization recipe in `recipe/` (calibration, two
passes over the checkpoint, allocation, `recipe/build_pack.sh`): [docs/RECIPE.md](docs/RECIPE.md).

```bash
sudo scripts/setup-host.sh models/my-pack          # per boot: HBM online, 1 GiB pages, governor, DSA queues
build/apps/xeno topo                               # how the engine pairs cores with HBM / DDR nodes
build/apps/xeno chat --pack models/my-pack         # interactive chat
build/apps/xeno-server --pack models/my-pack --port 8080
PACK=models/my-pack scripts/bench.sh baseline --prompt-len 8192 --gen 256 --drafts-list 0,auto
```

Settings are command-line options with the same names in every tool (`--help` lists them; the command line wins over
`serve.json`). The ones that matter most:

| option | meaning |
|---|---|
| `--context N` | positions a conversation can reach |
| `--gpu-context-mb N` | GPU memory for all conversations' KV state (890 B per position) |
| `--prefill-chunk N` | rows per prefill forward |
| `--prefill-keep N` | approximate prefill: upper layers on the last N rows only (0 = exact) |
| `--drafts K\|auto` | draft tokens per decode step |
| `--store-dir DIR` | conversation store on disk (survives restarts) |
| `--o-share N` | CPUs compute N of the 8 attention output groups in one-row steps (same bits) |
| `--log-level L` | trace, debug, info, warn, error (also `SPDLOG_LEVEL`) |

The engine reads no tuning environment variables. `XENO_API_KEY` (or `--api-key`) protects the server.

## Tests

```bash
ctest --test-dir build -L unit                      # kernels, formats, runtime pieces
ctest --test-dir build -L model                     # the synthetic model against reference dumps, bit-exact
```

The model tests need the synthetic packs; see [tests/README.md](tests/README.md).

## Layout

| path | contents |
|---|---|
| `src/core` | logging, checks, tracing, JSON, command-line helpers |
| `src/platform` | NUMA topology and allocators, thread pool, waits, DSA, power profile |
| `src/io` | pack format, GGUF reader, row files |
| `src/kernels/cpu` | GEMVs, AMX GEMMs and brgemm, attention, indexer, CEEPUQ decode |
| `src/kernels/cuda` | GPU experts, GPU attention, CUDA graphs |
| `src/model` | DeepSeek-V4.1: layers, MoE, Engram, drafter, tiers, conversations |
| `src/runtime` | engine, speculative decoding, sampler, chat template, conversation store |
| `src/server` | HTTP server and the OpenAI API |
| `apps/` | command-line tools (engine, server, converters, `xeno-ceepuq-import`, `xeno-plan`) |
| `recipe/` | the CEEPUQ quantization recipe (Python passes, the encoder's C ABI, tables, the served allocation) |

Design notes: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md); making a pack: [docs/RECIPE.md](docs/RECIPE.md). Third-party code:
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Motherboard note

If you are planning to build such a machine, pretty much the only motherboard choice is the **ASUS Z13PE-D16**.

The Gigabyte **MS73-HB1 rev. 3** was tried with 2× Xeon Max 9462 QS and 2× Xeon Max 9480 (every BIOS / memory
setting), and HBM always failed to train. At the same time, eBay sellers claim to have tested the QS variants to
work on this motherboard. Gigabyte's support website and support itself are garbage. Fuck you, Gigabyte!

## License

XENO's own code is under the [WTFPL](LICENSE). The vendored and ported parts keep their own licenses, listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
