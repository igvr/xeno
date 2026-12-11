#!/usr/bin/env python3
"""Markdown tables for docs/CEEPUQ.md from results.jsonl (run_all.py + run_hot.py)."""
import json, sys
from collections import defaultdict
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
ROOF = float(sys.argv[2]) if len(sys.argv) > 2 else 185.0

def fam(f):
    if f.startswith("exl3"): return "EXL3"
    if f.startswith("ceepuq"): return "CEEPUQ" + (" (production records)" if f.endswith("-real") else " (same, random codes)" if "scrambled" in f else "")
    if f.startswith("ik-"): return "ik " + f.split("-")[1].upper().replace("_R4", "_R4")
    return "GGUF " + f.split("-")[1].upper().replace("_K", "_K")

def best(regime, T):
    g = defaultdict(list)
    for r in rows:
        if r.get("regime") == regime and r["T"] == T: g[(fam(r["fmt"]), round(r["bpw"], 2))].append(r)
    return {k: min(v, key=lambda r: r["us"]) for k, v in g.items()}

def variant(r):
    f = r["fmt"]
    if f.startswith("exl3"): return f.split("-")[1]
    if f.startswith("ceepuq"): return f.split("-")[1]
    if f.startswith("ik-"): return "fused MoE" if f.endswith("-fmoe") else ""
    return "repack" if "repack" in f else ""

order = lambda k: (0 if k[0] == "EXL3" else 1 if k[0] == "CEEPUQ" else 2 if k[0].startswith("CEEPUQ") else 3 if k[0].startswith("GGUF") else 4, k[1], k[0])

IK_NODE = {"IQ2_XXS_R4", "IQ2_KT", "IQ2_KS", "IQ2_K", "Q2_K_R4", "IQ3_KT", "IQ3_KS", "Q3_K_R4", "IQ3_K_R4", "IQ4_KT",
           "IQ4_XS_R8", "Q4_K_R4"}

def core(only_ik_node=True):
    b1, b4 = best("core", 1), best("core", 4)
    if only_ik_node:
        b1 = {k: v for k, v in b1.items() if not k[0].startswith("ik ") or k[0][3:] in IK_NODE}
    print("| format | bpw | cycles / weight, T = 1 | cycles / weight, T = 4 (per token) | kernel |")
    print("|---|---|---|---|---|")
    for k in sorted(b1, key=order):
        r1, r4 = b1[k], b4.get(k)
        t4 = f"{r4['cyc_per_w']:.3f} ({r4['cyc_per_w'] / 4:.3f})" if r4 else ""
        v = variant(r1) + (f" / {variant(r4)}" if r4 and variant(r4) != variant(r1) else "")
        print(f"| {k[0]} | {k[1]:.2f} | {r1['cyc_per_w']:.3f} | {t4} | {v} |")

def node(regime, layers):
    b = {T: best(regime, T) for T in (1, 4, 8)}
    ex = {round(k[1]): r for k, r in b[1].items() if k[0] == "EXL3"}
    print(f"| format | bpw | T = 1: us / layer | T = 1: weight GB/s (% of {ROOF:.0f}) | T = 4: us / layer | T = 8: us / layer | experts, ms / token ({layers} layers, T = 1) |")
    print("|---|---|---|---|---|---|---|")
    for k in sorted(b[1], key=order):
        r = b[1][k]
        c = [f"{b[T][k]['us']:.0f}" if k in b[T] else "" for T in (4, 8)]
        print(f"| {k[0]} | {k[1]:.2f} | {r['us']:.0f} | {r['gbps']:.0f} ({100 * r['gbps'] / ROOF:.0f} %) | {c[0]} | {c[1]} | {layers * r['us'] / 1000:.1f} |")

def ratio(regime):
    b = {T: best(regime, T) for T in (1, 4, 8)}
    print("| bpw | EXL3 / CEEPUQ time, T = 1 | T = 4 | T = 8 |")
    print("|---|---|---|---|")
    for bpw in (2.0, 2.5, 3.0, 3.5, 4.0):
        cells = []
        for T in (1, 4, 8):
            e = [r for k, r in b[T].items() if k[0] == "EXL3" and abs(k[1] - bpw) < 0.05]
            c = [r for k, r in b[T].items() if k[0] == "CEEPUQ" and abs(k[1] - bpw) < 0.05]
            cells.append(f"{e[0]['us'] / c[0]['us']:.2f}×" if e and c else "")
        print(f"| {bpw:.1f} | " + " | ".join(cells) + " |")

def hot():
    h = {r["label"]: r for r in rows if r.get("regime") == "small-hot"}
    s = {r["label"]: r for r in rows if r.get("regime") == "small-stream"}
    print("| format | streamed from HBM: us / layer | cache-resident: us / layer | time saved in cache | core clock |")
    print("|---|---|---|---|---|")
    for lab in h:
        name = {"exl3": "EXL3", "ceepuq": "CEEPUQ", "gguf": "GGUF", "ik": "ik"}[lab.split()[0]] + " " + (lab.split()[-1] if lab.startswith(("exl3", "ceepuq")) else lab.split()[1].upper()) + (" bpw" if lab.startswith(("exl3", "ceepuq")) else "")
        print(f"| {name} | {s[lab]['us']:.0f} | {h[lab]['us']:.0f} | {100 * (1 - h[lab]['us'] / s[lab]['us']):.0f} % | {s[lab]['core_ghz']:.2f} GHz |")

def real():
    print("| records | T = 1: us / layer | T = 4 | T = 8 | weight GB/s, T = 1 |")
    print("|---|---|---|---|---|")
    for lab, f in (("production (A1 layer 20, 2.51 bpw)", "-real"), ("same records, random codes", "-real-scrambled")):
        rs = {T: min((r for r in rows if r.get("regime") == "dsv4" and r["fmt"].endswith(f) and r["T"] == T), key=lambda r: r["us"]) for T in (1, 4, 8)}
        print(f"| {lab} | {rs[1]['us']:.0f} | {rs[4]['us']:.0f} | {rs[8]['us']:.0f} | {rs[1]['gbps']:.0f} |")

print("## core"); core()
print("\n## small"); node("small", 48); print(); ratio("small")
print("\n## dsv4"); node("dsv4", 43); print(); ratio("dsv4")
print("\n## real"); real()
print("\n## hot"); hot()
