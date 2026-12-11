# Coding / cyber / RE / terminal calibration set

The token rows the recipe measures the model on: `pass0.py` (routing counts, `tshare`, held-out eps; the counts also
drive `xeno-plan`'s HBM / DDR placement) and `pass1.py` (the Hessians). They mirror what the engine is used for
(agentic coding in a terminal, C++ / Rust / JS, security, reverse engineering) rather than a generic web mix.

## Files (`--out` of `build.py`)

| file | use |
|---|---|
| `cal_code_1024x2048.safetensors` | the full pool, 2.1 M tokens |
| `cal_code_256x2048.safetensors` | stratified 256 rows (same share per category): **pass 1** |
| `cal_code_32x2048.safetensors` | stratified 32 rows: **pass 0** |
| `eval_code_64x2048.safetensors` | held out by document-id hash (no document in both): `eval_kl.py` |
| `manifest.json` | category per row, shares, per-category document counts, arguments |
| `samples.jsonl` | decoded samples to eyeball the rendering |

Format: safetensors `{tokens [T] int64, offsets [R+1] int64}`, the V4.1 tokenizer. No random-id tail: pass 0 runs with
`--skip-tail 0` (the default).

## Mix (share of rows; each row holds one category)

| category | % | sources |
|---|---|---|
| terminal | 22 | Nemotron-Terminal-Corpus (security, sysadmin, debugging, swe, file ops), OpenThoughts-Agent; terminus JSON → native `bash` tool calls, DeepSeek `<think>` kept |
| code | 30 | codeparrot/github-code-clean, **all languages** (weight √bytes, boosted: Rust ×4, C++/TS/asm ×3, JS/shell ×2.5, C ×2), + local `~/.cargo` crates; raw file or pasted into a user turn with a task |
| cyber | 14 | Trendyol cyber instruct, CVE analyses, CyberNative vulnerable→fixed code |
| re | 12 | decompile-bench (x86-64 asm → C/C++), decompile-ghidra-100k (Ghidra pseudo-C → source), `objdump -M intel` of local binaries as RE-agent tool output |
| swe | 8 | SWE-smith trajectories → `bash` tool calls |
| reasoning | 8 | open-r1/codeforces-cots (long `<think>` + C++17) |
| general | 6 | cosmopedia-v2 slice, so prose experts are not ranked dead |

## Rendering choices

- Everything chat-shaped goes through the checkpoint's own `encoding/encoding.py` (V4.1: `<｜System｜>`, DSML tool
  schemas and `<｜DSML｜ calls>`, `<tool_result>` user turns, interleaved `<think>`, reasoning effort 50/75/100), so
  the template and DSML tokens route as they do when served.
- Three agent harnesses (bash only; bash + read/edit/write/grep; RE analyst) — the schema text differs between rows.
- Long documents give one 2048 window: 20 % the conversation start, 80 % a random later window. The system prompt +
  tool schemas are identical in every agent row; head-only windows would make them ~5 % of all tokens.
- Short documents are packed back to back, each with its own BOS.

## Rebuild

```
recipe/calib/fetch.sh <raw dir>                                      # ~5 GB from the Hugging Face Hub
python -I recipe/calib/build.py --raw <raw dir> --ckpt <checkpoint> --out <calib dir>
python -I recipe/calib/check.py <calib dir>
```

Deterministic for a given `--seed` (default 0) and the same inputs. Two inputs are local to the machine that builds
it: Rust crates under `~/.cargo/registry` (code rows) and binaries under `/usr/bin` (`objdump` rows). Another machine
gets a set with the same mix and different documents. The datasets keep their own licenses: `fetch.sh` downloads them,
this repository does not redistribute them.
