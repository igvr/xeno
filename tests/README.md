# Tests

CTest runs them; `tests/CMakeLists.txt` registers every test with its command line and success line.

```bash
ctest --test-dir build -j 8 --output-on-failure      # everything whose data is present
ctest --test-dir build -L unit                       # no data needed
ctest --test-dir build -L model -LE gpu              # the synthetic model on the CPUs
ctest --test-dir build -R '^dsv41_step'              # by name
ctest --test-dir build -N -L gguf                    # list a label's tests
```

Labels say what a test needs:

| label | needs |
|---|---|
| `unit` | nothing beyond `tests/data` (kernels, formats, runtime pieces against their definitions) |
| `model` | the synthetic DeepSeek-V4.1 packs and reference dumps (`<data>/packs/dsv41-syn*`, `<data>/ref/dsv41_syn*`) |
| `gguf` | the synthetic GGUF model (`<data>/gguf_syn`, `<data>/gguf_syn_ud`) and the `dsv41-syn` pack's tokenizer |
| `gpu` | a CUDA device (on its own: GPU kernels against the CPU's; with `model` / `gguf`: those suites on the GPU) |
| `ceepuq` | CEEPUQ layer files (`-DXENO_TEST_CEEPUQ=<CEEPUQ pack>`, or the dim-1024 synthetic CEEPUQ data) |
| `slow` | minutes (`test_sampler`) |

`<data>` is the cache variable `XENO_TEST_DATA` (default `data/` of the source tree). A test whose inputs are missing
is disabled at configure time: ctest reports it as "Not Run (Disabled)" and still exits 0, so a machine without the
data runs the unit tests alone and stays green. The configure log names the missing inputs ("xeno tests disabled
(N): ..."). Likewise `XENO_TEST_GPU` (default: `nvidia-smi` sees a device and the build has CUDA) and
`XENO_TEST_DDR_TIER` (default: node 8 is a memory-only NUMA node; the GGUF DDR-tier rows). Reconfigure after making
data.

The tests that pin a worker per core take the whole machine (`RESOURCE_LOCK machine` and every ctest slot), so they
never overlap anything under `ctest -j`; the single-threaded ones run beside each other. GPU tests also lock `gpu`.
Tests run in the source directory. Rows that compare two runs, or check more than one line, go through
`tests/run_check.sh` (runs commands, greps their output, compares files) and `tests/logits_kl.sh` (two logits dumps
within a KL bound, `scripts/cmp_logits.py`; needs a `python3`, standard library only).

The model suite is registered twice: for `dsv41-syn` and, prefixed `gpa_`, for `dsv41-syn-gpa` (the attention on the
GPU). The GGUF suite is registered for `gguf_syn` (prefix `gguf_`) and `gguf_syn_ud` (prefix `gguf_ud_`); its packs are
built by `xeno-gguf` in the build tree as fixtures (`gguf_pack-*`, `gguf_dump-*`), so `ctest -R gguf_step` builds what
it needs first.

## Synthetic DeepSeek-V4.1 reference data and packs

The model tests (`test_dsv41_ref`, `test_rollback`, `test_step_size`, `test_yoco`, ...: label `model`) run on a
synthetic DeepSeek-V4.1-Flash checkpoint: the real architecture and formats with 10
small layers of random weights. `tests/reference/` makes it and the reference dumps `test_dsv41_ref` compares the
engine with; `data/` is not in the repository, so a fresh clone generates them once.

Needs: a Python with `torch` (>= 2.8), `numpy`, `sympy`, `transformers`, `safetensors`; and the small files of a
DeepSeek-V4.1-Flash download (`config.json`, `tokenizer.json`, `tokenizer_config.json`, `inference/` with `model.py`,
`engram.py`, `config.json`; the weights are not read). The checkpoint's `model.py` runs on the pure-torch kernels of
`tests/reference/kernel.py`.

```bash
# 1. the synthetic checkpoint, its Engram metadata and the reference dumps (seconds; 710 MB):
#    data/ref/dsv41_syn/{ckpt, engram_meta.bin, ref}
python3 -I tests/reference/dsv41_ref.py --synthetic data/ref/dsv41_syn --model <DeepSeek-V4.1-Flash dir>

# 2. the pack (8 nodes, the DSpark drafter's experts MXFP4) and the Engram metadata beside it
build/apps/xeno-convert --arch dsv4 --src data/ref/dsv41_syn/ckpt --out data/packs/dsv41-syn --nodes 8 \
    --drafter-experts f4
cp data/ref/dsv41_syn/engram_meta.bin data/packs/dsv41-syn/

# 3. the engine against the dumps: prints MATCH
build/tests/test_dsv41_ref data/packs/dsv41-syn data/ref/dsv41_syn/ref
cmake -S . -B build && ctest --test-dir build -L model
```

The dumps' token sequence is `tests/reference/dsv41_syn_tokens.json` (a public-domain text row); the checkpoint is
seeded, so the same commands give the same files byte for byte (the dumps' `meta.json` aside: paths and timings).

Variants:
* real output-projection shapes for the `oshare*` tests (`data/packs/dsv41-syn-o1k*`):
  `python3 -I tests/reference/dsv41_synth.py --model <dir> --out data/ref/dsv41_syn_o1k/ckpt
  --override o_lora_rank=1024,num_attention_heads=64`, step 2 with that checkpoint into `data/packs/dsv41-syn-o1k`,
  and `python3 -I scripts/engram_meta.py --ckpt data/ref/dsv41_syn_o1k/ckpt --out
  data/packs/dsv41-syn-o1k/engram_meta.bin`.
* GPU attention (`data/packs/dsv41-syn-gpa`, `data/packs/dsv41-syn-o1k-gpa`; the `gpa_*` tests and
  `conv_multi`, `engine_group`, `context_mem`, `gpu_pipe` run on the first): the same packs with the attention
  projections (`l<L>.attn.{wq_a, wq_b, wkv, wo_a, wo_b, compressor.{wkv, wgate}, indexer.{wq_b, weights_proj}}`)
  whole in `gpu.bin`: step 2 with `--gpu-attn --no-o-split` (without `--no-o-split`, wo_b stays on the nodes and wo_a
  is also written per o group there, as `xeno-gguf --o-split` does; the `oshare*` tests want the matrices in `gpu.bin`
  alone), then the same `engram_meta.bin`:

  ```bash
  build/apps/xeno-convert --arch dsv4 --src data/ref/dsv41_syn/ckpt --out data/packs/dsv41-syn-gpa --nodes 8 \
      --drafter-experts f4 --gpu-attn --no-o-split
  cp data/ref/dsv41_syn/engram_meta.bin data/packs/dsv41-syn-gpa/
  build/apps/xeno-convert --arch dsv4 --src data/ref/dsv41_syn_o1k/ckpt --out data/packs/dsv41-syn-o1k-gpa --nodes 8 \
      --drafter-experts f4 --gpu-attn --no-o-split
  cp data/packs/dsv41-syn-o1k/engram_meta.bin data/packs/dsv41-syn-o1k-gpa/
  ```
* the dim-1024 checkpoint of the CEEPUQ rows (`--dim 1024`): its CEEPUQ layer files come from the recipe's encoder
  (`recipe/synth_ceepuq.py`, then `xeno-ceepuq-import`; `dsv41_ref.py --ceepuq-recipe` for the reference).
* real checkpoint, first layers: `dsv41_ref.py --ckpt <dir> --layers 4 --prefill 300 --decode 4 --out <dumps>`,
  `xeno-convert ... --layers 0-3 --no-drafter`, `scripts/engram_meta.py --ckpt <dir> --out <pack>/engram_meta.bin`,
  `test_dsv41_ref <pack> <dumps>`.

## Synthetic GGUF model

The `gguf` tests read three GGUF files of a small synthetic DeepSeek-V4.1-Flash (10 layers at dim 512, random codes,
every quant type the engine reads): `tests/reference/synth_gguf.py`. It needs `numpy` and llama.cpp's `gguf` package
(`pip install gguf`, or `PYTHONPATH=<llama.cpp>/gguf-py`) recent enough to know MXFP4; seeded, so the same command
gives the same bytes.

```bash
python3 tests/reference/synth_gguf.py data/gguf_syn                   # syn.gguf, dspark-syn.gguf, engram-syn.gguf
python3 tests/reference/synth_gguf.py data/gguf_syn_ud --ud --seed 7  # unsloth's UD layout (IQ1_S, Q2_K, Q6_K, ...)
```

The suite builds its packs from them itself. Packs of the same files for running a test by hand
(`data/packs/gguf-syn-*`; they refer to the GGUF files by relative path, `../../gguf_syn`):

```bash
G="--model data/gguf_syn/syn.gguf --engram data/gguf_syn/engram-syn.gguf --tokenizer data/packs/dsv41-syn"
build/apps/xeno-gguf $G --out data/packs/gguf-syn-native --drafter data/gguf_syn/dspark-syn.gguf --ddr-experts none
build/apps/xeno-gguf $G --out data/packs/gguf-syn-f32 --expand f32 --ddr-experts none   # also f32:experts, f32:dense
```

Other reference data: `tests/data/tokenizer_cases.json` (the tokenizer test's cases: `tests/reference/tok_ref.py` with
HF `tokenizers` writes them from the DeepSeek-V4.1 `tokenizer.json`), `tok_ref_long.py` (long tokenizer cases),
`scripts/engram_meta.py --golden` (the real checkpoint's `tests/data/engram_meta.bin` and `engram_golden.bin` of
`test_engram`).
