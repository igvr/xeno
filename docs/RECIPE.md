# Making a pack: the CEEPUQ recipe for DeepSeek-V4.1-Flash

How the served pack (`dsv41-b0x-a1`) is made from the Hugging Face checkpoint. The routed experts (40 layers × 384,
543.6 G weights, 296 GB as the checkpoint's MXFP4) are quantized to CEEPUQ at ~2.7 bits per weight. Everything else
stays exact: the FP8 linears and shared experts, the Engram tables, the DSpark drafter (its experts F4I). Why CEEPUQ
and not EXL3 or GGUF: [CEEPUQ.md](CEEPUQ.md).

The code is in [`recipe/`](../recipe) (Python), [`recipe/native/`](../recipe/native) (the encoder's C ABI),
`apps/xeno-ceepuq-import` and `apps/xeno-plan`.

## The recipe in one table

| stage | choice |
|---|---|
| levels per expert | `g`: exact on the GPU (MXFP4 in `gpu.bin`); `x`: exact on the host (F4I, 4.003 bits per weight, the checkpoint's own MXFP4); `t`: CEEPUQ with a rate per 128-row region |
| code | CEEPUQ v4 (`kernels/cpu/ceepuq.h`): 16 × 16 tiles, 16-bit bitshift trellis, paired rings at K = 3 / 4, the **s256** codebook at K = 3 (`recipe/tables/ceepuq_tables_s256.bin`) |
| rates | per 128 × 128 region, half-bit steps 2, 2.5, … 4 (A1 / A2 below) |
| basis | the engine's: two procedural sign vectors per layer (`ceepuq::basis_signs(seed, layer, side)`) and block-128 Hadamard on both sides, shared by every expert of the layer. The engine rotates a token once per layer, and the import is a byte copy |
| scales | on the rotated side, as the record stores them: one per output row × one per 128-column block |
| rounding | exllamav3's quantizer, ported (`recipe/ceepuq_quant.py`): block LDLQ (16-row strips, 128-row buffers) in the scaled code space, global scale by grid search with LDLQ drift, 2 rounds of least-squares scale refit. Tiles coded by the GPU Viterbi (`libceepuq_py.so`); optionally part of each batch on idle cores (`$CEEPUQ_CPU_THREADS`) |
| Hessians | per expert, layer by layer through the already-quantized layers: gate / up routing-weighted + τ · prior, down from the expert's own activations + τ_d · prior; τ 8192, τ_d 16384, prior from 32,768 tokens; the first token of each sequence (attention sink) weighted 256 |
| calibration | a coding / terminal / security / reverse-engineering set (`recipe/calib/`): 256 × 2048 tokens for pass 1, 32 × 2048 for pass 0, held-out evaluation rows by document hash |

## Allocation (A1 + A2)

Each routed expert gets its rates from a model of its output error:

```
err(e) = w_e · [ Σ_r s1_r · ε_w1(K2_r) + Σ_r s3_r · ε_w3(K2_r) + ε_w2(K2_w2) ]
w_e    = α_l · tshare_e / tokens_l · token_factor(n_e)
```

* `α_l`: KL per unit of relative routed-output noise in layer l (`recipe/data/alpha_sensitivity.json`, measured
  by sudoingX's dgx-spark-deepseek-v41 recipe: 4.7 at layer 0, 0.019 at layer 39).
* `tshare_e`: expert e's share of its layer's routed output (pass 0).
* `ε_m(K2)`: the **held-out** relative output error of matrix m alone at rate K2 (pass 0 `--eps-k2`, 7 layers,
  log-linear between them). In-sample errors are 4–10× lower and would make each bit look worth 6–7× instead of
  3.7–3.8×.
* **A1, rates by downstream importance.** Channel i of an expert reaches the output only through column i of `W2`.
  Its gate and up rows matter in proportion to `‖W2[:, i]‖²` times the activation terms (`pass0.py --row-stats`).
  The channels are sorted by that importance into the expert's permutation P_e, which the format stores and the
  engine never undoes. Sorted, the important channels share 128-row regions, and a region gets a rate that suits
  all its rows. `s1_r`, `s3_r` are the regions' shares of the expert's error.
* **A2, half rates.** An odd K2 (2.5, 3.5 bits) is a checkerboard of K- and (K+1)-bit tiles. It lands within ~1 % of
  the chord between the two integer rates, so the greedy gets 0.5-bit steps at no extra cost.

`allocate.py` runs one greedy over every region of every host expert, by gain per bit on the lower convex hull of
each `ε_m`, plus an expert-level move to exact. The budget is host bits per weight; the most-selected experts go to
the GPU exact. Layers 37–39 keep at least 3 bits (the drafter reads their states).

At 2.697 host bits per weight with 304 GPU experts it chose 12,599 CEEPUQ experts and 2,457 exact ones. Share of
the CEEPUQ experts' regions per rate:

| | 2 | 2.5 | 3 | 3.5 | 4 bits |
|---|---|---|---|---|---|
| `W1` | 68.7 % | 1.6 % | 28.8 % | 0.1 % | 0.8 % |
| `W3` | 71.0 % | 1.0 % | 26.7 % | 0.1 % | 1.1 % |
| `W2` | 43.5 % | 0.1 % | 42.1 % | 0 % | 14.3 % |

`W2` gets the bits: it carries ~75 % of an expert's output error at every rate. That plan is
[`recipe/plans/dsv41-a1.json`](../recipe/plans/dsv41-a1.json). Its per-expert permutations come from pass 0's
`--row-stats` output (600 MB, not in the repository), so rebuilding the pack from it needs pass 0 again.

## Results (DeepSeek-V4.1-Flash-1017, 9 Dec 2026)

| pack | wiki 1100 tokens: KL / top-1 | long 17k tokens: KL / top-1 |
|---|---|---|
| one rate per expert (2 / 3 bits / exact), same memory footprint | 0.243 / 84.5 % | 0.188 / 88.3 % |
| A1 + A2 (`dsv41-b0x-a1`) | **0.193 / 85.8 %** | **0.141 / 89.2 %** |

At the byte budget of unsloth's UD-IQ2_XXS GGUF, the earlier one-rate recipe already beat that GGUF: KLD 0.211 vs
0.219 on wikitext, 0.093 vs 0.164 on code ([CEEPUQ.md](CEEPUQ.md) §4.2).

## Requirements

* The checkpoint (`deepseek-ai/DeepSeek-V4.1-Flash`, ~300 GB) on a fast local disk: the passes stream every layer's
  shard once per pass, and the Engram row reads are random.
* An NVIDIA GPU with 16 GB: the reference forward runs one layer at a time on it, and the Viterbi encoder runs there.
* ~64 GB of free host memory for the Python passes, and disk for their output: pass 0 1.1 GB, pass 1 127 GB, the
  pack ~290 GB.
* Python 3.12 with `torch` (CUDA), `safetensors`, `numpy`, `tokenizers`; for the calibration set also `pyarrow`
  and `huggingface_hub` (`recipe/requirements.txt`).
* xeno built with CUDA: the engine, plus the targets `ceepuq_py` (encoder library), `ceepuq_cpu` (its host twin for
  the tests), `xeno-ceepuq-import` and `xeno-plan`. A plain `ninja -C build` builds them all.

The machine that serves the pack does not have to be the one that makes it, but `xeno-plan` needs the serving
machine's free memory per node.

## Steps

```bash
CK=/path/to/DeepSeek-V4.1-Flash; W=/path/to/work; PY=python3
# 1. calibration set (~5 GB of sources)
recipe/calib/fetch.sh $W/calib_raw
$PY -I recipe/calib/build.py --raw $W/calib_raw --ckpt $CK --out $W/calib
# 2. pass 0: routing counts, tshare, per-channel importance and P_e, held-out eps per matrix and rate (~2 h)
$PY recipe/pass0.py --ckpt $CK --cal $W/calib/cal_code_32x2048.safetensors --out $W/pass0 --work $W/pass0_work \
    --row-stats --eps-layers 2,8,14,20,26,32,38 --eps-k2 4,5,6,7,8 --tau 8192 --tau-d 16384 --eps-samp 32768
# 3. allocation at a host budget and a GPU expert count
$PY recipe/allocate.py --stats $W/pass0 --gpu-count 304 --bpw 2.697 --exact-bits 4.02 -o $W/plan.json
# 4. pass 1: Hessians, quantization, advance, layer by layer (~12 h on an RTX 4080 SUPER; --resume after a stop)
$PY recipe/pass1.py --ckpt $CK --cal $W/calib/cal_code_256x2048.safetensors --plan $W/plan.json \
    --out $W/pass1 --work $W/pass1_work --tau 8192 --tau-d 16384 --prior-rows 32768
recipe/prestage.sh $CK $W/pass1 &              # optional: keeps the next shards in the page cache (slow disks)
# 5. the pack: layer files, convert, Engram metadata, placement plan, serve.json
CK=$CK PLAN=$W/plan.json PASS1=$W/pass1 PACK=models/my-pack \
  NODE_GB=<free GB of the 8 nodes> DDR_GB=<free DDR GB per group> DDR_GROUPS=0,0,0,0,0,0,0,0 recipe/build_pack.sh
# 6. quality: KL of the quantized model against the native one, both streamed (2–3 h)
$PY recipe/eval_kl.py --ckpt $CK --data $W/calib/eval_code_64x2048.safetensors --work $W/eval --quant $W/pass1
```

Run the Python passes under `numactl --interleave=all` on a multi-node machine: allocated on one node, their 40–50 GB
fill it and get OOM-killed with memory free elsewhere. A killed pass writes no error to its log: check
`journalctl -k`. Release the engine's 1 GiB page pools before the passes (they need the memory) and set them up again
for the first load (`scripts/setup-host.sh`).

`NODE_GB` is what the 8 nodes have free for the model after a clean boot with the page pools set up (`xeno topo`).
`xeno-plan` moves the least-selected CEEPUQ experts to the DDR tier until every node fits. It prints the per-node
table and the DDR selections per token. The engine checks the fit again at load and refuses with the table if it
does not hold. The first load should show every node at ≥ 0 headroom and every GPU expert resident.

## Checks

```bash
ninja -C build ceepuq_cpu ceepuq_py xeno-ceepuq-import
python recipe/tests/test_import.py                         # recipe → record → engine decoders, host only (~1 min)
python recipe/tests/test_import.py --gpu build/libceepuq_py.so   # the same with the GPU encoder
python recipe/tests/test_kmap.py                           # per-region rates on the GPU encoder
DSV41_CKPT=$CK python recipe/tests/test_quant_one.py       # one real expert at K = 2, 3, 4
```

`test_import.py` checks the chain end to end: the decoded record equals the recipe's reconstruction bit for bit,
and the engine's forward order equals the recipe's `y = W x` to 1e-6. `xeno-ceepuq-import` refuses layers whose
tables (FNV-1a 64) or convention differ from the ones it is given. Pass 1 records both in every `layer_XX.json`.

The reference model and its comparison against the engine are in `tests/` (`tests/README.md`):
`tests/reference/dsv41_ref.py --ceepuq-recipe <pass-1 dir>` substitutes a pass-1 directory's experts, and
`recipe/synth_ceepuq.py` makes CEEPUQ layers for the synthetic checkpoint.

## Things that are easy to get wrong

* Never allocate with in-sample errors: pass 0 measures eps on held-out sequences (every 4th) for that reason.
* Do not re-run the allocation while pass 1 runs: encoded layers belong to the plan they were made with.
* Encode and serve with the same tables file. A different tables file decodes to different weights, so the import
  checks the hash.
* The GPU's bf16 matmul depends on the batch size (~0.4 % between batch compositions in `stream41.moe_forward`).
  That is not a bug: it is ~1e-5 in error energy.

## Files

| file | what |
|---|---|
| `recipe/calib/` | calibration set: `fetch.sh` (sources from the Hugging Face Hub), `build.py` (rendering with the checkpoint's chat encoding), `check.py` |
| `recipe/pass0.py` | the native model over the calibration rows: counts, tshare, row stats / P_e, held-out eps |
| `recipe/allocate.py`, `recipe/rowalloc.py` | the allocation above → plan json (`"layers"`: one character per expert, `"kmaps"`: region rates) |
| `recipe/pass1.py` | capture → Hessians → quantize → advance, per layer |
| `recipe/ceepuq_quant.py` | the quantizer (exllamav3's, ported) with CEEPUQ as the tile code, in the engine's basis |
| `recipe/stream41.py` | the layer-streamed reference model (the checkpoint's own `inference/model.py` on `tests/reference/kernel.py`) |
| `recipe/eval_kl.py`, `recipe/kl_summary.py` | KL / top-1 / NLL of quantized against native |
| `recipe/build_pack.sh` | after pass 1: import, convert, Engram metadata, placement, `serve.json` |
| `recipe/native/` | `ceepuq_capi.cu` (CMake target `ceepuq_py`: GPU and host Viterbi, tables, packer), `ceepuq_cpu_capi.cpp` (`ceepuq_cpu`: the host twin) |
| `recipe/tables/` | the trained codebook tables: `ceepuq_tables_s256.bin` (the recipe's), `ceepuq_tables_v4.bin` |
| `recipe/plans/dsv41-a1.json` | the served pack's allocation |
| `recipe/data/alpha_sensitivity.json` | α per layer |
| `apps/xeno-ceepuq-import` | pass-1 layers → `L<l>.ceepuq` layer files, byte for byte |
| `apps/xeno-plan` | the HBM / DDR (and optional GPU) placement of the CEEPUQ experts |
| `src/kernels/cuda/ceepuq_enc.cu`, `src/kernels/cpu/ceepuq_viterbi.cpp` | the GPU Viterbi and its AVX-512 host twin, bit-identical to `ceepuq::viterbi_ref` |
