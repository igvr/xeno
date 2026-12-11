#!/usr/bin/env python3
"""Compute-bound check: the small-model layer with only top-k = 8 experts in the working set (one routing set, every
call the same experts: ~9-21 MB, L2 + node LLC resident) next to the same layer streamed from HBM (128 experts).
A format whose time per layer hardly changes when the weights leave memory is compute-bound.
Also the all-core clock of node 0's cores under each format (perf stat -a, cycles / ref-cycles x TSC GHz).
Usage: python3 -I run_hot.py <out.jsonl>"""
import json, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.environ.setdefault("FMT_OUT", os.path.join(REPO, "build-formats"))  # build.sh's output
PACK = os.environ.get("PACK", os.path.join(REPO, "models", "dsv41-b0x-a1"))
TB = os.path.join(PACK, "ceepuq_tables_s256.bin")
PY = os.path.join(OUT, "venv", "bin", "python")
EXL3 = [PY, "-I", os.path.join(HERE, "exl3_run.py")]
PRE = ["setarch", "x86_64", "-R", "numactl", "--cpunodebind=0", "--membind=8"]
ENV = dict(os.environ, OMP_PLACES="cores", OMP_PROC_BIND="close", OMP_WAIT_POLICY="active", CUDA_VISIBLE_DEVICES="")
TSC_GHZ = 1.9  # 9480 base clock = TSC rate

CASES = [  # (label, argv builder(E, iters))
    ("exl3 vbmi 2.0", lambda E, n: EXL3 + ["vbmi", "14", "2048", "768", "2.0", str(E), "8", "1", str(n)]),
    ("exl3 vnni 3.0", lambda E, n: EXL3 + ["vnni", "14", "2048", "768", "3.0", str(E), "8", "1", str(n)]),
    ("exl3 vbmi 4.0", lambda E, n: EXL3 + ["vbmi", "14", "2048", "768", "4.0", str(E), "8", "1", str(n)]),
    ("ceepuq 2.0", lambda E, n: ["./ceepuq_bench", "synth", TB, "14", "2048", "768", "4", str(E), "8", "1", str(n), "avx512"]),
    ("ceepuq 3.0", lambda E, n: ["./ceepuq_bench", "synth", TB, "14", "2048", "768", "6", str(E), "8", "1", str(n), "avx512"]),
    ("ceepuq 4.0", lambda E, n: ["./ceepuq_bench", "synth", TB, "14", "2048", "768", "8", str(E), "8", "1", str(n), "avx512"]),
    ("gguf iq2_xxs", lambda E, n: ["./ggml_bench", "iq2_xxs", "14", "2048", "768", str(E), "8", "1", str(n), "0"]),
    ("gguf q2_K", lambda E, n: ["./ggml_bench", "q2_K", "14", "2048", "768", str(E), "8", "1", str(n), "1"]),
    ("gguf iq3_xxs", lambda E, n: ["./ggml_bench", "iq3_xxs", "14", "2048", "768", str(E), "8", "1", str(n), "0"]),
    ("gguf q4_K", lambda E, n: ["./ggml_bench", "q4_K", "14", "2048", "768", str(E), "8", "1", str(n), "1"]),
]


def one(label, argv, regime):
    # perf counts node 0's 14 cores (and their SMT siblings) for the whole process, setup included: the timed loop
    # dominates (iters chosen for >= 2 s of it)
    cmd = ["perf", "stat", "-x,", "-a", "-C", "0-13,112-125", "-e", "cycles,ref-cycles"] + PRE + argv
    r = subprocess.run(cmd, cwd=OUT, env=ENV, capture_output=True, text=True)
    d = next(json.loads(l) for l in r.stdout.splitlines() if l.startswith("{"))
    cyc = ref = None
    for l in r.stderr.splitlines():
        p = l.split(",")
        if len(p) > 2 and p[2].startswith("cycles"): cyc = float(p[0])
        if len(p) > 2 and p[2].startswith("ref-cycles"): ref = float(p[0])
    d["regime"], d["label"] = regime, label
    if cyc and ref: d["core_ghz"] = round(cyc / ref * TSC_GHZ, 3)
    print(json.dumps(d), flush=True)
    return d


def main():
    out = []
    for label, argv in CASES:
        out.append(one(label, argv(8, 20000), "small-hot"))
        out.append(one(label, argv(128, 8000), "small-stream"))
    with open(sys.argv[1], "a") as f:
        for d in out: f.write(json.dumps(d) + "\n")


if __name__ == "__main__":
    main()
