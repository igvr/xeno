# CEEPUQ: what it is and why the engine does not use EXL3

CEEPUQ is the engine's format for routed-expert weights: a trellis code in the QTIP / EXL3 family at 2–4 bits per
weight, changed so that a CPU core decodes it at about the speed its share of HBM delivers the bytes. EXL3 is the
closest existing format and the one CEEPUQ started from. Its decoder costs a CPU 3–4× more work per weight, and that
work, not memory, sets its speed.

All numbers below were measured on 11 Dec 2026 on the target machine. Each format runs its own project's production
CPU kernels: exllamav3 (EXL3), xeno (CEEPUQ), llama.cpp and ik_llama.cpp (GGUF). The run is reproducible with `bench/formats/` (last section).

## Summary

* **EXL3 is compute-bound on this CPU.** exllamav3's own AVX-512 kernels cost **0.19–0.26 core cycles per weight**.
  One SNC4 node (14 cores) reaches 51–92 GB/s of weights against the 185 GB/s its HBM delivers (28–49 %), and the
  time per layer is about the same with the weights in cache (§3.4).
* **CEEPUQ costs 0.053–0.073 cycles per weight**: 3.1–4.3× less than EXL3 at the same rate. On the same node it runs
  an expert layer faster than EXL3 at the same rate:

  | T (tokens per step) | Qwen3-30B-A3B layer | DeepSeek-V4.1 layer |
  |---|---|---|
  | 1 | 1.3–2.1× | 1.4–2.5× |
  | 4 (speculative verify) | 2.1–2.9× | 2.2–3.4× |
  | 8 | 3.4–4.5× | 4.0–5.8× |

  CEEPUQ reaches 52–66 % (small layer) and 71–80 % (DeepSeek-V4.1 layer) of the node's HBM bandwidth. The T = 8 gap
  is larger partly because EXL3's CPU path takes at most 4 tokens per pass over the weights.
* **GGUF, mainline llama.cpp.** CEEPUQ is faster than every type at 2–4.5 bpw: 1.5–1.6× faster than the K-quants
  and 1.6–2.4× faster than the I-quants at T = 1, and 2.9–7.4× faster at T = 4.
* **GGUF, ik_llama.cpp** (faster CPU kernels, interleaved `_R4` / `_R8` types, fused MoE) is the strongest CPU
  competitor:
  * At the same bytes on the small layer at T = 1 it nearly ties: Q2_K_R4 (2.62 bpw) runs in 112 µs, CEEPUQ at
    2.5 bpw in 113 µs.
  * Every GGUF / ik type gives up 0.37–0.73 bit per weight to the rate-distortion bound on Gaussian weights; CEEPUQ
    gives up 0.08–0.16 (§4.3). At equal distortion CEEPUQ reads 11–23 % fewer bytes and is still faster:
    1.1–1.4× (small layer) and 1.2–1.7× (DeepSeek-V4.1 layer) at T = 1, and 1.7–2.9× at T = 8.
  * ik's own trellis types (`IQ2_KT` … `IQ4_KT`) cost 0.195–0.352 cycles per weight: compute-bound like EXL3.
* **Quality.** On real DeepSeek-V4.1 experts, through the same quantizer, CEEPUQ's weight error is 0.5 % (2 bpw),
  1.2 % (3 bpw) and 7 % (4 bpw) higher than EXL3's: at most 0.05 bit per weight. At equal weight bytes it beats
  unsloth's UD-IQ2_XXS GGUF on wikitext (KLD 0.211 vs 0.219) and on code (0.093 vs 0.164). These are earlier studies
  of the predecessor engine (`xena`), not re-measured here (§4).

## 1. What CEEPUQ is

The same as EXL3 (exllamav3), on purpose:

* **Tiles.** 16 × 16 weight tiles, each coded as a ring (tail-biting) of 256 K-bit symbols with a 16-bit bitshift
  trellis state, K = 2, 3, 4. Encoded by Viterbi on the GPU.
* **Rounding.** EXL3's quantizer, ported (`recipe/ceepuq_quant.py`, docs/RECIPE.md): Hessians from calibration
  activations, block-128 Hadamard rotation with sign vectors, block LDLQ, global-scale search, least-squares refit of
  the scales.

Different, for the CPU:

| | EXL3 | CEEPUQ |
|---|---|---|
| state → weight | `mul1`: state × 0x83DCD12D, weight = byte sum of the product (affine). Each 16-bit state needs its own 32-bit lane: **16 weights per AVX-512 register**, a `vpmulld` (2 port-0 µops) per 16 | GF(2⁸) product of the window's two bytes, then a trained 64/128-entry int8 table: `vgf2p8mulb` + `vpermb`, **64 weights per register** |
| K = 3 codebook | the same affine map | `s256`: the table plus the product byte (a 256-level codebook from the same two ops) |
| rotation basis | sign vectors per tensor: every expert's input is rotated and quantized again | sign vectors per layer: a token is rotated and quantized to int8 **once per layer** for all its experts |
| scales | per input / output channel, outside the rotation | per output row × per 128-column block, inside the rotation |
| rate | one rate per tensor | one rate per 128 × 128 region (`kmap`, half-bit steps 2, 2.5, … 4) |
| MAC | int8 VNNI | int8 VNNI or AMX (the decoded tiles are AMX B tiles) |

The codebook is most of the speed difference. EXL3's affine codebook gives every trellis state its own value, which is
why its error is close to the rate-distortion bound. The price on a CPU is a 32-bit multiply per weight. CEEPUQ maps
the state to a byte first and the byte to a value: 4× more weights per instruction, for a slightly coarser codebook
(§4.1).

## 2. Why decode speed is the limit

A decode step reads every selected expert once, so a format's speed is the smaller of two rates. One is the rate the
memory delivers its bytes. The other is the rate the cores decode them.

* **Memory.** One SNC4 node's 14 cores read their local HBM at **185 GB/s** (`readbw`, 14 threads, 1 GB), 13.2 GB/s
  per core. At 2 bits per weight that is 53 G weights/s per core.
* **Compute.** The cycle budget per weight is the core clock over that weight rate. Two clocks matter:
  * **This study:** one node busy, cores at 3.43–3.49 GHz (turbo, §3.4). Budget: 0.066 cycles per weight at 2 bpw,
    0.132 at 4 bpw.
  * **The engine in decode:** all 8 nodes busy, packages at their 350 W power limit, cores at 2.12–2.37 GHz (the
    engine's decode profile of 11 Dec). Budget: 0.040–0.045 at 2 bpw, 0.080–0.090 at 4 bpw.

| cycles per weight, needed / budget | 2 bpw, turbo | 4 bpw, turbo | 2 bpw, engine clock | 4 bpw, engine clock |
|---|---|---|---|---|
| EXL3 (0.190 / 0.229) | 2.9× | 1.7× | 4.2–4.7× | 2.5–2.9× |
| CEEPUQ (0.053 / 0.073) | 0.80× | 0.55× | 1.2–1.3× | 0.81–0.91× |

Above 1× a format cannot keep up with its memory, whatever the memory does. EXL3 is above it at every rate and clock.
CEEPUQ is below it except at 2 bpw at the engine's clock. The MoE layer around the GEMVs (rotations, activation
quantization, SwiGLU, barriers) adds to both formats' time.

Speculative decoding makes it worse for a compute-bound format. A verify step of T tokens reads the weights once but
multiplies them T times. A format at its memory rate gets the extra tokens almost free; a compute-bound one pays for
each.

## 3. Measurements

### 3.1 Setup

* **Machine.** 2× Xeon CPU Max 9480 in SNC4 flat mode, Linux 7.2.11 (CachyOS), `performance` governor, turbo on,
  uncore at its default. Every node run uses SNC4 node 0's 14 cores (CPUs 0–13), with the weights in that node's own
  HBM (NUMA node 8), under `setarch -R numactl --cpunodebind=0 --membind=8`.
* **EXL3.** exllamav3 `896a4f1` (9 Dec 2026), its CPU MoE kernels (`exllamav3_ext/cpu/moe_mul1*`, the path of
  `--moe_cpu_offload`), built as upstream builds them (`-Ofast`, per-function ISA targets). The harness calls its
  `forward_layer_raw`, which runs the whole expert FFN with exllamav3's own pinned thread pool. Both AVX-512 tiers
  (`vnni`, `vbmi`) are measured and the faster is reported. exllamav3's own tier auto-benchmark picks the same tiers
  on this machine (`vbmi` at 2 and 4 bpw, `vnni` at 3).
* **CEEPUQ.** xeno `316918a`, `ceepuq::gemm_amx` / `gemm_avx512` and the activation helpers of `ceepuq_moe.h`, in an
  OpenMP harness doing the same work per layer:
  1. Rotate and quantize the tokens.
  2. Gate and up GEMMs.
  3. SwiGLU, rotate and quantize.
  4. Down GEMM.
  5. Routing-weighted sum and un-rotation.

  Both MAC paths are measured, and the faster is reported. The harness is not the engine's own MoE scheduler.
* **GGUF.** llama.cpp `45b6604` (5 Nov 2026), ggml-cpu built with `GGML_NATIVE` (AVX-512, VNNI, VBMI, BF16, AMX). The graph is
  llama.cpp's MoE FFN: `mul_mat_id` gate and up, `swiglu`, `mul_mat_id` down, routing weights. Q2_K and Q4_K
  weights sit in the `CPU_REPACK` buffer and take their repacked 8×8 kernels, as llama.cpp does by default. The other
  types have no repacked kernel on x86.
* **GGUF, ik_llama.cpp.** `ac21694` (23 Nov 2026), its ggml (iqk kernels) built CPU-only with `GGML_NATIVE`. The
  graph is ik's MoE FFN with fused MoE, its default: `moe_up_gate` (gate, up and SiLU in one op), `mul_mat_id` down,
  routing weights. The interleaved types that its run-time repack (`-rtr`) produces are measured directly:
  `IQ2_XXS_R4`, `Q2_K_R4`, …. All 27 candidate types were scanned on one core (`bench/formats/ik_run.py`). The tables
  list the 12 that are fastest in their class, and those 12 ran on the node.
* **Workload.** One MoE expert layer per call. All T tokens are routed to the same top-k experts, and consecutive
  calls take disjoint expert groups, so every call streams its experts from HBM. The weights are random codes in each
  format (GGUF: one expert quantized from Gaussian weights, copied). None of the decoders branches on the codes;
  §3.3 checks this on CEEPUQ's production records.
  * **Small test model:** Qwen3-30B-A3B's expert layer: hidden 2048, expert width 768, 128 experts resident, top-8,
    48 layers.
  * **Production shape:** DeepSeek-V4.1-Flash as xeno serves it: hidden 5120, expert width 2304, 36 experts
    resident, top-6, 43 layers.

### 3.2 One core: decode cost per weight

One core, one expert (2048 × 512, L2-resident), core cycles per weight from the PMU (user cycles of the thread).

| format | bpw | cycles / weight, T = 1 | cycles / weight, T = 4 (per token) | kernel |
|---|---|---|---|---|
| EXL3 | 2.00 | 0.190 | 0.353 (0.088) | vbmi |
| EXL3 | 2.50 | 0.263 | 0.407 (0.102) | vnni |
| EXL3 | 3.00 | 0.256 | 0.412 (0.103) | vnni |
| EXL3 | 3.50 | 0.252 | 0.425 (0.106) | vnni |
| EXL3 | 4.00 | 0.229 | 0.375 (0.094) | vbmi |
| CEEPUQ | 2.02 | 0.053 | 0.088 (0.022) | avx512 / amx |
| CEEPUQ | 2.52 | 0.061 | 0.114 (0.028) | avx512 |
| CEEPUQ | 3.02 | 0.065 | 0.130 (0.032) | avx512 |
| CEEPUQ | 3.52 | 0.069 | 0.124 (0.031) | avx512 |
| CEEPUQ | 4.02 | 0.073 | 0.100 (0.025) | avx512 / amx |
| GGUF IQ2_XXS | 2.06 | 0.266 | 1.067 (0.267) |  |
| GGUF IQ2_S | 2.56 | 0.272 | 1.091 (0.273) |  |
| GGUF Q2_K | 2.62 | 0.109 | 0.442 (0.110) | repack |
| GGUF IQ3_XXS | 3.06 | 0.322 | 1.289 (0.322) |  |
| GGUF Q3_K | 3.44 | 0.164 | 0.654 (0.163) |  |
| GGUF IQ4_XS | 4.25 | 0.163 | 0.649 (0.162) |  |
| GGUF Q4_K | 4.50 | 0.109 | 0.435 (0.109) | repack |
| ik IQ2_XXS_R4 | 2.06 | 0.151 | 0.358 (0.090) | fused MoE |
| ik IQ2_KT | 2.16 | 0.195 | 0.379 (0.095) | fused MoE |
| ik IQ2_KS | 2.20 | 0.124 | 0.241 (0.060) | fused MoE |
| ik IQ2_K | 2.38 | 0.101 | 0.227 (0.057) | fused MoE |
| ik Q2_K_R4 | 2.62 | 0.073 | 0.188 (0.047) | fused MoE |
| ik IQ3_KT | 3.16 | 0.205 | 0.426 (0.106) | fused MoE |
| ik IQ3_KS | 3.20 | 0.122 | 0.243 (0.061) | fused MoE |
| ik IQ3_K_R4 | 3.44 | 0.137 | 0.252 (0.063) | fused MoE |
| ik Q3_K_R4 | 3.44 | 0.111 | 0.223 (0.056) | fused MoE |
| ik IQ4_KT | 4.03 | 0.352 | 0.491 (0.123) | fused MoE |
| ik IQ4_XS_R8 | 4.25 | 0.070 | 0.166 (0.042) | fused MoE |
| ik Q4_K_R4 | 4.50 | 0.072 | 0.185 (0.046) | fused MoE |

The T = 4 column is one call of 4 tokens; "kernel" names the faster variant at T = 1 / T = 4.
* **EXL3** spends 1.5–1.9× its T = 1 cycles on 4 tokens.
* **CEEPUQ** spends 1.4–2.0×, and AMX takes over from AVX-512 at some rates.
* **GGUF, llama.cpp** spends 4×: its kernels decode the weights again for every token, the repacked Q2_K / Q4_K
  kernels included.
* **ik_llama.cpp** spends 1.4–2.6×. Its fastest types per weight (Q2_K_R4, IQ4_XS_R8, Q4_K_R4: 0.070–0.073) match
  CEEPUQ at 4 bpw, but CEEPUQ's 2–3.5 bpw rates are cheaper still (0.053–0.069).

### 3.3 One node, streaming from HBM

Weight GB/s counts each format's stored bytes (codes and scales). The last column multiplies the layer time by the
model's layer count: the expert FFN time per decode step if one node ran it alone.

**Small test model: Qwen3-30B-A3B's expert layer** (hidden 2048, expert width 768, top-8; 128 experts resident).

| format | bpw | T = 1: us / layer | T = 1: weight GB/s (% of 185) | T = 4: us / layer | T = 8: us / layer | experts, ms / token (48 layers, T = 1) |
|---|---|---|---|---|---|---|
| EXL3 | 2.00 | 165 | 57 (31 %) | 336 | 617 | 7.9 |
| EXL3 | 2.50 | 232 | 51 (28 %) | 377 | 709 | 11.1 |
| EXL3 | 3.00 | 230 | 62 (33 %) | 384 | 726 | 11.0 |
| EXL3 | 3.50 | 232 | 71 (38 %) | 394 | 742 | 11.1 |
| EXL3 | 4.00 | 206 | 91 (49 %) | 348 | 646 | 9.9 |
| CEEPUQ | 2.01 | 99 | 96 (52 %) | 116 | 137 | 4.7 |
| CEEPUQ | 2.51 | 113 | 105 (57 %) | 143 | 173 | 5.4 |
| CEEPUQ | 3.01 | 128 | 111 (60 %) | 159 | 188 | 6.1 |
| CEEPUQ | 3.51 | 141 | 118 (64 %) | 166 | 198 | 6.8 |
| CEEPUQ | 4.01 | 156 | 122 (66 %) | 170 | 189 | 7.5 |
| GGUF IQ2_XXS | 2.06 | 234 | 42 (22 %) | 861 | 914 | 11.3 |
| GGUF IQ2_S | 2.56 | 254 | 48 (26 %) | 893 | 1053 | 12.2 |
| GGUF Q2_K | 2.62 | 181 | 68 (37 %) | 450 | 812 | 8.7 |
| GGUF IQ3_XXS | 3.06 | 290 | 50 (27 %) | 1047 | 950 | 13.9 |
| GGUF Q3_K | 3.44 | 217 | 75 (40 %) | 595 | 872 | 10.4 |
| GGUF IQ4_XS | 4.25 | 249 | 81 (44 %) | 620 | 629 | 11.9 |
| GGUF Q4_K | 4.50 | 235 | 90 (49 %) | 499 | 854 | 11.3 |
| ik IQ2_XXS_R4 | 2.06 | 145 | 67 (36 %) | 305 | 486 | 6.9 |
| ik IQ2_KT | 2.15 | 183 | 55 (30 %) | 317 | 484 | 8.8 |
| ik IQ2_KS | 2.20 | 140 | 74 (40 %) | 217 | 337 | 6.7 |
| ik IQ2_K | 2.38 | 123 | 91 (49 %) | 207 | 341 | 5.9 |
| ik Q2_K_R4 | 2.62 | 112 | 110 (60 %) | 182 | 304 | 5.4 |
| ik IQ3_KT | 3.15 | 204 | 73 (39 %) | 352 | 519 | 9.8 |
| ik IQ3_KS | 3.20 | 176 | 86 (46 %) | 249 | 359 | 8.4 |
| ik IQ3_K_R4 | 3.44 | 180 | 90 (49 %) | 251 | 367 | 8.6 |
| ik Q3_K_R4 | 3.44 | 165 | 98 (53 %) | 230 | 345 | 7.9 |
| ik IQ4_KT | 4.02 | 307 | 62 (33 %) | 415 | 565 | 14.8 |
| ik IQ4_XS_R8 | 4.25 | 187 | 107 (58 %) | 240 | 312 | 9.0 |
| ik Q4_K_R4 | 4.50 | 168 | 127 (68 %) | 230 | 318 | 8.0 |

EXL3's time over CEEPUQ's at the same rate:

| bpw | EXL3 / CEEPUQ time, T = 1 | T = 4 | T = 8 |
|---|---|---|---|
| 2.0 | 1.67× | 2.89× | 4.51× |
| 2.5 | 2.05× | 2.64× | 4.11× |
| 3.0 | 1.80× | 2.42× | 3.86× |
| 3.5 | 1.65× | 2.37× | 3.75× |
| 4.0 | 1.33× | 2.05× | 3.43× |

**Production shape: DeepSeek-V4.1-Flash's expert layer** (hidden 5120, expert width 2304, top-6; 36 experts resident).

| format | bpw | T = 1: us / layer | T = 1: weight GB/s (% of 185) | T = 4: us / layer | T = 8: us / layer | experts, ms / token (43 layers, T = 1) |
|---|---|---|---|---|---|---|
| EXL3 | 2.00 | 833 | 64 (34 %) | 1592 | 3049 | 35.8 |
| EXL3 | 2.50 | 1211 | 55 (30 %) | 1837 | 3560 | 52.1 |
| EXL3 | 3.00 | 1202 | 66 (36 %) | 1897 | 3673 | 51.7 |
| EXL3 | 3.50 | 1210 | 77 (42 %) | 1924 | 3739 | 52.0 |
| EXL3 | 4.00 | 1039 | 102 (55 %) | 1637 | 3183 | 44.7 |
| CEEPUQ | 2.00 | 406 | 131 (71 %) | 475 | 527 | 17.5 |
| CEEPUQ | 2.50 | 487 | 136 (74 %) | 590 | 706 | 21.0 |
| CEEPUQ | 3.00 | 570 | 140 (76 %) | 690 | 779 | 24.5 |
| CEEPUQ | 3.50 | 645 | 144 (78 %) | 750 | 838 | 27.7 |
| CEEPUQ | 4.00 | 714 | 149 (80 %) | 756 | 794 | 30.7 |
| CEEPUQ (production records) | 2.51 | 492 | 135 (73 %) | 581 | 633 | 21.2 |
| CEEPUQ (same, random codes) | 2.51 | 493 | 135 (73 %) | 581 | 635 | 21.2 |
| GGUF IQ2_XXS | 2.06 | 1183 | 46 (25 %) | 4413 | 4317 | 50.9 |
| GGUF IQ2_S | 2.56 | 1264 | 54 (29 %) | 4535 | 4947 | 54.4 |
| GGUF Q2_K | 2.62 | 904 | 77 (42 %) | 2322 | 4221 | 38.9 |
| GGUF IQ3_XXS | 3.06 | 1485 | 55 (30 %) | 5413 | 4443 | 63.9 |
| GGUF Q3_K | 3.44 | 1074 | 85 (46 %) | 2839 | 4109 | 46.2 |
| GGUF IQ4_XS | 4.25 | 1235 | 91 (49 %) | 3022 | 2629 | 53.1 |
| GGUF Q4_K | 4.50 | 1208 | 99 (53 %) | 2528 | 4314 | 51.9 |
| ik IQ2_XXS_R4 | 2.06 | 684 | 80 (43 %) | 1595 | 2653 | 29.4 |
| ik IQ2_KT | 2.13 | 945 | 60 (32 %) | 1602 | 2366 | 40.6 |
| ik IQ2_KS | 2.19 | 735 | 79 (43 %) | 1036 | 1586 | 31.6 |
| ik IQ2_K | 2.38 | 659 | 96 (52 %) | 1008 | 1546 | 28.3 |
| ik Q2_K_R4 | 2.62 | 589 | 118 (64 %) | 918 | 1529 | 25.3 |
| ik IQ3_KT | 3.13 | 1039 | 80 (43 %) | 1810 | 2552 | 44.7 |
| ik IQ3_KS | 3.19 | 903 | 94 (51 %) | 1215 | 1653 | 38.8 |
| ik IQ3_K_R4 | 3.44 | 957 | 95 (52 %) | 1310 | 1887 | 41.1 |
| ik Q3_K_R4 | 3.44 | 879 | 104 (56 %) | 1183 | 1757 | 37.8 |
| ik IQ4_KT | 4.01 | 1611 | 66 (36 %) | 2088 | 2820 | 69.3 |
| ik IQ4_XS_R8 | 4.25 | 983 | 115 (62 %) | 1266 | 1592 | 42.3 |
| ik Q4_K_R4 | 4.50 | 868 | 138 (74 %) | 1216 | 1619 | 37.3 |

| bpw | EXL3 / CEEPUQ time, T = 1 | T = 4 | T = 8 |
|---|---|---|---|
| 2.0 | 2.05× | 3.35× | 5.79× |
| 2.5 | 2.49× | 3.11× | 5.04× |
| 3.0 | 2.11× | 2.75× | 4.71× |
| 3.5 | 1.88× | 2.57× | 4.46× |
| 4.0 | 1.45× | 2.16× | 4.01× |

**Production records.** CEEPUQ on the A1 pack's own layer-20 records (their mix of region rates, 2.51 bpw), and on the
same records with every tile byte replaced by random bits. The decode cost does not depend on the codes, which is
what lets every other row use random codes:

| records | T = 1: us / layer | T = 4 | T = 8 | weight GB/s, T = 1 |
|---|---|---|---|---|
| production (A1 layer 20, 2.51 bpw) | 492 | 581 | 633 | 135 |
| same records, random codes | 493 | 581 | 635 | 135 |

### 3.4 Compute-bound or memory-bound?

The small-model layer at T = 1 with only its 8 routed experts in the working set (9–21 MB, cache-resident), next to
the same layer streamed from HBM (128 experts). The core clock is node 0's cores' cycles / reference cycles over the
run (`perf stat`).

| format | streamed from HBM: us / layer | cache-resident: us / layer | time saved in cache | core clock |
|---|---|---|---|---|
| EXL3 2.0 bpw | 165 | 161 | 2 % | 3.49 GHz |
| EXL3 3.0 bpw | 228 | 211 | 7 % | 3.43 GHz |
| EXL3 4.0 bpw | 205 | 192 | 6 % | 3.48 GHz |
| CEEPUQ 2.0 bpw | 98 | 69 | 29 % | 3.49 GHz |
| CEEPUQ 3.0 bpw | 127 | 84 | 34 % | 3.49 GHz |
| CEEPUQ 4.0 bpw | 155 | 100 | 36 % | 3.48 GHz |
| GGUF IQ2_XXS | 235 | 219 | 7 % | 3.49 GHz |
| GGUF Q2_K | 178 | 109 | 39 % | 3.49 GHz |
| GGUF IQ3_XXS | 289 | 262 | 9 % | 3.49 GHz |
| GGUF Q4_K | 236 | 103 | 56 % | 3.49 GHz |
| ik IQ2_XXS_R4 | 145 | 139 | 4 % | 3.48 GHz |
| ik IQ2_KT | 183 | 175 | 5 % | 3.49 GHz |
| ik IQ2_K | 122 | 92 | 25 % | 3.48 GHz |
| ik Q2_K_R4 | 111 | 74 | 34 % | 3.49 GHz |
| ik IQ3_KT | 204 | 180 | 12 % | 3.42 GHz |
| ik IQ4_XS_R8 | 186 | 86 | 54 % | 3.49 GHz |
| ik Q4_K_R4 | 164 | 86 | 47 % | 3.49 GHz |

With the weights in cache, EXL3, the GGUF I-quants (both projects) and ik's trellis types save only 2–12 % of their
time. They are compute-bound: faster memory would not make them faster. CEEPUQ saves 29–36 %, and the K-quants and
ik's IQ2_K / IQ4_XS_R8 save 25–56 %: memory is a large part of their time. The clock was the same for every format, so the differences come from the kernels.

## 4. Quality

§4.1 and §4.2 are earlier measurements; §4.3 was measured with this study.

### 4.1 CEEPUQ vs EXL3 at the same rate

The code-gap study of the predecessor engine xena (18 Oct 2026; its git history at `0cdd2a5`). DeepSeek-V4.1-Flash layer 0, 12 held-out
experts, the same Hessians and seeds through the same quantizer. Only the tile code differs: CEEPUQ's coder versus
exllamav3's own `quantize_tiles` with the `mul1` codebook.

| K (bits / weight) | EXL3 / CEEPUQ proxy MSE | CEEPUQ cost in bits / weight |
|---|---|---|
| 2 | 0.995 | 0.004 |
| 3 (s256 tables, adopted later) | 0.988 | 0.009 |
| 4 | 0.935 | 0.049 |

### 4.2 CEEPUQ vs GGUF at the same bytes

The equal-bytes study of the predecessor engine xena (30 Nov 2026; its commit `c3e9524`). Full DeepSeek-V4.1-Flash, routed experts at the byte
budget of unsloth's UD-IQ2_XXS (165.25 vs 165.30 GB), both arms through the engine against the same native
log-probs.

| set | GGUF UD-IQ2_XXS mean KLD | CEEPUQ mean KLD | same top-1 (GGUF / CEEPUQ) |
|---|---|---|---|
| wikitext-2 (25,500 positions) | 0.2188 | **0.2106** | 86.14 % / **86.52 %** |
| code (65,472 positions, held out) | 0.1636 | **0.0925** | 91.88 % / **93.70 %** |

Code is CEEPUQ's calibration domain (held-out documents). unsloth's imatrix data is not known.

### 4.3 Quality per bit on Gaussian weights, and speed at equal quality

`gauss_rd` (this study): 512 × 4096 iid N(0, 1) weights through each ggml / ik type's own quantizer (ik_llama.cpp's
quantizers, the better of no imatrix and a uniform one), dequantized. "Bits above" = stored bpw − ½ log₂(1 / D), with
D = MSE / variance: how many bits per weight the type pays over an ideal code at the same distortion. EXL3 and CEEPUQ
are from the code study of §4.1 (Gaussian tiles), with CEEPUQ's scales (+0.013 bpw) added.

| format | bits above the bound |
|---|---|
| EXL3 K = 2 / 3 / 4 | 0.064 / 0.077 / 0.093 |
| CEEPUQ K = 2 / 3 (s256) / 4 | 0.082 / 0.102 / 0.156 |
| ik trellis IQ2_KT / IQ3_KT / IQ4_KT | 0.372 / 0.435 / 0.482 |
| ik IQ2_KS / IQ2_K / IQ2_KL | 0.505 / 0.532 / 0.567 |
| ik IQ3_KS / IQ3_K / IQ4_KS | 0.454 / 0.507 / 0.455 |
| IQ2_XXS / IQ2_XS / IQ2_S | 0.522 / 0.565 / 0.555 |
| IQ3_XXS / IQ3_S / IQ4_XS | 0.602 / 0.568 / 0.506 |
| Q2_K / Q3_K / Q4_K | 0.729 / 0.646 / 0.676 |

Each CEEPUQ rate against the fastest ik_llama.cpp type of at least its quality (effective bits = bpw − bits above),
CEEPUQ's speed-up from §3.3:

| CEEPUQ | ik type | bytes, ik / CEEPUQ | small layer, T = 1 / 4 / 8 | DeepSeek-V4.1 layer, T = 1 / 4 / 8 |
|---|---|---|---|---|
| 2.0 bpw (1.92 effective) | Q2_K_R4, 2.62 (1.90) | 1.30 | 1.13 / 1.57 / 2.22× | 1.45 / 1.93 / 2.90× |
| 3.0 bpw (2.90 effective) | IQ3_K_R4, 3.44 (2.93) | 1.14 | 1.41 / 1.58 / 1.95× | 1.68 / 1.90 / 2.42× |
| 4.0 bpw (3.84 effective) | Q4_K_R4, 4.50 (3.82) | 1.12 | 1.08 / 1.35 / 1.68× | 1.22 / 1.61 / 2.04× |

Gaussian weights are what the trellis formats quantize after their rotation. GGUF types quantize the unrotated real
weights, where an imatrix and block scales buy some of the gap back. §4.2 is the real-model check.

## 5. Caveats

* **Random codes.** Speed only. On CEEPUQ the production records and the same records with random codes run within
  0.3 % of each other (§3.3). EXL3's `mul1` and the GGUF decoders have no code-dependent branches either.
* **CEEPUQ harness.** The OpenMP harness is simpler than the engine's MoE dataflow. The engine overlaps the activation
  side with the routing, splits experts across 8 nodes and prefetches the next matrix at barriers. The CEEPUQ figures
  here are what the kernels do in a plain harness, not the engine's best.
* **One node at turbo clock.** With all 8 nodes busy the engine's cores run at 2.1–2.4 GHz instead of 3.4–3.5
  (§2). A compute-bound format loses about a third of its speed there, so the one-node numbers flatter EXL3 and the
  GGUF I-quants. The uncore clock was at its default; the engine raises it in decode (`--uncore-busy`), which helps a
  memory-bound format.
* **GGUF kernels.** Mainline llama.cpp and ik_llama.cpp, each with its own MoE graph. llama.cpp's AMX path does not
  cover `mul_mat_id` (MoE) and was not used.
* **EXL3 at T > 4.** exllamav3's CPU path takes at most 4 tokens per pass over the weights (`MAX_M = 4`), so T = 8
  reads every expert twice. That is how it runs today, not a property of the format.
* **Quality.** §4.1 / §4.2 are earlier work on the predecessor engine (format v3 tables, s256 at K = 3), not re-run
  here. §4.3 is Gaussian weights only.

## 6. Reproduce

```bash
# exllamav3 checkout, llama.cpp with a GGML_NATIVE build, ik_llama.cpp checkout, xeno built (build/src/libxeno_core.a),
# the A1 pack in models/
EXLLAMAV3=/path/to/exllamav3 LLAMACPP=/path/to/llama.cpp IKLLAMA=/path/to/ik_llama.cpp bench/formats/build.sh
python3 -I bench/formats/run_all.py results.jsonl core small dsv4                     # ~35 min
python3 -I bench/formats/run_hot.py results.jsonl                                     # ~5 min, perf stat -a
python3 -I bench/formats/ik_run.py results.jsonl                                      # ~35 min
build-formats/gauss_rd iq2_xxs q2_K iq2_kt ...                                         # §4.3, ~1 min
python3 -I bench/formats/doc_tables.py results.jsonl 185                              # this document's tables
setarch x86_64 -R numactl --cpunodebind=0 --membind=8 build-formats/readbw 14 1024 10  # the roofline
```

The raw results of this study are `bench/formats/results-2026-12-11.jsonl` and `gauss_rd-2026-12-11.jsonl`.
`PACK=` points the CEEPUQ runs at another pack: they read its s256 tables, and `dsv4` reads its `ceepuq/L20.ceepuq`.
