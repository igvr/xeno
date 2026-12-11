#!/usr/bin/env python3
"""ik_llama.cpp (ik_bench): every candidate type on one core (regime core, T = 1 / 4), then on the node the fastest
variant of each type class, fused MoE (ik's default): regimes small / dsv4 as run_all.py, small-hot / small-stream as
run_hot.py.  Usage: python3 -I ik_run.py <out.jsonl>   (after build.sh with IKLLAMA set)"""
import json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.environ.setdefault("FMT_OUT", os.path.join(REPO, "build-formats"))  # build.sh's output
PRE = ["setarch", "x86_64", "-R", "numactl", "--cpunodebind=0", "--membind=8"]
ENV = dict(os.environ, OMP_PLACES="cores", OMP_PROC_BIND="close", OMP_WAIT_POLICY="active", CUDA_VISIBLE_DEVICES="")
TYPES = ["iq2_xxs_r4", "iq2_kt", "iq2_ks", "iq2_k", "q2_k_r4", "iq3_kt", "iq3_ks", "q3_k_r4", "iq3_k_r4",
         "iq4_kt", "iq4_xs_r8", "q4_k_r4"]
HOT = ["iq2_xxs_r4", "iq2_kt", "iq2_k", "q2_k_r4", "iq3_kt", "iq4_xs_r8", "q4_k_r4"]

def run(regime, argv, perf=False, core=False):
    pre = ["setarch", "x86_64", "-R", "numactl", "--physcpubind=0", "--membind=8"] if core else PRE
    cmd = (["perf", "stat", "-x,", "-a", "-C", "0-13,112-125", "-e", "cycles,ref-cycles"] if perf else []) + pre + argv
    r = subprocess.run(cmd, cwd=OUT, env=ENV, capture_output=True, text=True)
    lines = [l for l in r.stdout.splitlines() if l.startswith("{")]
    if not lines:
        print(f"FAILED {regime} {argv}: {r.stderr[-300:]}", file=sys.stderr, flush=True); return None
    d = json.loads(lines[0]); d["regime"] = regime
    if perf:
        v = {p.split(",")[2]: float(p.split(",")[0]) for p in r.stderr.splitlines() if p[:1].isdigit() and len(p.split(",")) > 2}
        if v.get("ref-cycles"): d["core_ghz"] = round(v["cycles"] / v["ref-cycles"] * 1.9, 3)
    print(json.dumps(d), flush=True); return d

CORE = ["iq2_xxs", "iq2_xxs_r4", "iq2_xs_r4", "iq2_s", "iq2_s_r4", "iq2_ks", "iq2_k", "iq2_k_r4", "iq2_kl", "iq2_kt",
        "q2_K", "q2_k_r4", "iq3_xxs", "iq3_xxs_r4", "iq3_ks", "iq3_k", "iq3_k_r4", "iq3_kt", "q3_K", "q3_k_r4", "iq4_xs",
        "iq4_xs_r8", "iq4_ks", "iq4_ks_r4", "iq4_kt", "q4_K", "q4_k_r4"]
out = []
for t in CORE:
    for T in (1, 4):
        out.append(run("core", ["./ik_bench", t, "1", "2048", "512", "1", "1", str(T), "2000", "1"], core=True))
for t in TYPES:
    for T in (1, 4, 8):
        out.append(run("small", ["./ik_bench", t, "14", "2048", "768", "128", "8", str(T), "400", "1"]))
for t in HOT:
    d = run("small-hot", ["./ik_bench", t, "14", "2048", "768", "8", "8", "1", "20000", "1"], True)
    if d: d["label"] = "ik " + t
    out.append(d)
    d = run("small-stream", ["./ik_bench", t, "14", "2048", "768", "128", "8", "1", "8000", "1"], True)
    if d: d["label"] = "ik " + t
    out.append(d)
for t in TYPES:
    for T in (1, 4, 8):
        out.append(run("dsv4", ["./ik_bench", t, "14", "5120", "2304", "36", "6", str(T), "150", "1"]))
with open(sys.argv[1], "a") as f:
    for d in out:
        if d: f.write(json.dumps(d) + "\n")
