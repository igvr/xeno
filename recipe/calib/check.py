"""Sanity checks of a calibration file pair from build.py.
  python -I check.py <out dir> [cal file] [eval file]
Per category of the cal rows: share of rows, special/template token share, distinct tokens; duplicate rows; 64-gram
overlap between cal and eval (held-out leakage); the most repeated 32-grams (boilerplate that would bias counts)."""
import collections, json, os, sys
from safetensors.torch import load_file

d = sys.argv[1]
cal = sys.argv[2] if len(sys.argv) > 2 else sorted(f for f in os.listdir(d) if f.startswith("cal_code_"))[-1]
ev = sys.argv[3] if len(sys.argv) > 3 else next(f for f in os.listdir(d) if f.startswith("eval_code_"))
man = json.load(open(f"{d}/manifest.json"))

def rows(f):
    t = load_file(f"{d}/{f}")
    tok, off = t["tokens"].tolist(), t["offsets"].tolist()
    return [tok[off[i]:off[i + 1]] for i in range(len(off) - 1)]

C, E = rows(cal), rows(ev)
cats = man["rows_cal"][:len(C)] if len(C) == len(man["rows_cal"]) else ["?"] * len(C)
print(f"{cal}: {len(C)} rows x {len(C[0])}; {ev}: {len(E)} rows")
by = collections.defaultdict(list)
for c, r in zip(cats, C): by[c].append(r)
print(f"{'category':10s} {'rows':>5s} {'share':>6s} {'special%':>8s} {'distinct':>8s}")
for c, rs in by.items():
    flat = [t for r in rs for t in r]
    sp = sum(1 for t in flat if t >= 128000 or t < 2)
    print(f"{c:10s} {len(rs):5d} {100 * len(rs) / len(C):5.1f}% {100 * sp / len(flat):7.2f}% {len(set(flat)):8d}")
dup = len(C) - len({tuple(r) for r in C})
print("duplicate cal rows:", dup)
def grams(rs, n, step):
    return {tuple(r[i:i + n]) for r in rs for i in range(0, len(r) - n, step)}
eg = grams(E, 64, 1)
cg = grams(C, 64, 64)
print(f"cal 64-grams (stride 64) also in eval: {len(cg & eg)} of {len(cg)}")
cnt = collections.Counter(tuple(r[i:i + 32]) for r in C for i in range(0, len(r) - 32, 32))
top = cnt.most_common(5)
print("most repeated 32-grams (stride 32):", [n for _, n in top], f"of {sum(cnt.values())}")
