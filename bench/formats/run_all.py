#!/usr/bin/env python3
"""Full matrix: EXL3 (exllamav3 CPU kernels) vs CEEPUQ (xeno) vs GGUF (llama.cpp ggml-cpu) on one Xeon Max 9480.
Regimes:
  core   1 core, one L2-resident expert (H 2048, I 512): decode + MAC cost in core cycles per weight
  small  14 cores of SNC4 node 0, weights in its HBM: a Qwen3-30B-A3B expert layer (H 2048, I 768, 128 experts, top-8)
  dsv4   same node: a DeepSeek-V4.1-Flash expert layer as xeno serves it (H 5120, I 2304, 36 experts resident, top-6),
         plus CEEPUQ on the production pack's own records (A1 layer 20) and on the same records with random codes
Usage: python3 -I run_all.py <out.jsonl> [regime ...]   (after build.sh; FMT_OUT, PACK as there)"""
import json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.environ.setdefault("FMT_OUT", os.path.join(REPO, "build-formats"))  # build.sh's output
PACK = os.environ.get("PACK", os.path.join(REPO, "models", "dsv41-b0x-a1"))
TB = os.path.join(PACK, "ceepuq_tables_s256.bin")
PY = os.path.join(OUT, "venv", "bin", "python")
EXL3 = [PY, "-I", os.path.join(HERE, "exl3_run.py")]
REAL = os.path.join(PACK, "ceepuq", "L20.ceepuq")
PRE = {"core": ["setarch", "x86_64", "-R", "numactl", "--physcpubind=0", "--membind=8"],
       "node": ["setarch", "x86_64", "-R", "numactl", "--cpunodebind=0", "--membind=8"]}
ENV = dict(os.environ, OMP_PLACES="cores", OMP_PROC_BIND="close", OMP_WAIT_POLICY="active", CUDA_VISIBLE_DEVICES="")
EXL3_K = [2.0, 2.5, 3.0, 3.5, 4.0]
CEEPUQ_K2 = [4, 5, 6, 7, 8]
GGUF = [("iq2_xxs", 0), ("iq2_s", 0), ("q2_K", 1), ("iq3_xxs", 0), ("q3_K", 0), ("iq4_xs", 0), ("q4_K", 1)]


def run(regime, where, cmd):
    r = subprocess.run(PRE[where] + cmd, cwd=OUT, env=ENV, capture_output=True, text=True)
    for line in r.stdout.splitlines():
        if line.startswith("{"):
            d = json.loads(line)
            d["regime"] = regime
            print(json.dumps(d), flush=True)
            return d
    print(f"FAILED {regime} {cmd}: {r.stderr[-400:]}", file=sys.stderr, flush=True)
    return None


def matrix(regime, where, H, I, E, topk, Ts, iters, exl3_tiers):
    out = []
    for T in Ts:
        for i in range(5):
            for tier in exl3_tiers:
                out.append(run(regime, where, EXL3 + [tier, str(14 if where == "node" else 1),
                                               str(H), str(I), str(EXL3_K[i]), str(E), str(topk), str(T), str(iters)]))
            for path in ("amx", "avx512"):
                out.append(run(regime, where, ["./ceepuq_bench", "synth", TB, str(14 if where == "node" else 1), str(H), str(I),
                                               str(CEEPUQ_K2[i]), str(E), str(topk), str(T), str(iters), path]))
        for t, rp in GGUF:
            out.append(run(regime, where, ["./ggml_bench", t, str(14 if where == "node" else 1), str(H), str(I), str(E),
                                           str(topk), str(T), str(iters), str(rp)]))
    return out


def main():
    dst = sys.argv[1]
    regimes = sys.argv[2:] or ["core", "small", "dsv4"]
    res = []
    if "core" in regimes:
        res += matrix("core", "core", 2048, 512, 1, 1, [1, 4], 3000, ["vnni", "vbmi"])
    if "small" in regimes:
        res += matrix("small", "node", 2048, 768, 128, 8, [1, 4, 8], 400, ["vnni", "vbmi"])
    if "dsv4" in regimes:
        res += matrix("dsv4", "node", 5120, 2304, 36, 6, [1, 4, 8], 150, ["vnni", "vbmi"])
        for T in (1, 4, 8):
            for path in ("amx", "avx512"):
                for extra in ([], ["scramble"]):
                    res.append(run("dsv4", "node", ["./ceepuq_bench", "real", TB, "14", REAL, "36", "6", str(T), "150", path] + extra))
    with open(dst, "a") as f:
        for d in res:
            if d:
                f.write(json.dumps(d) + "\n")


if __name__ == "__main__":
    main()
