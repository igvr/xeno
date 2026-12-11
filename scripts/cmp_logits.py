#!/usr/bin/env python3
"""Compares two logits dumps of tests/test_logits_dump (float32 records of one vocabulary row each).

    python3 -I scripts/cmp_logits.py a.bin b.bin [--vocab 129280] [--last N]

Prints the bit-identical records, the largest logit difference, KL(a || b) per record (mean and max) and the argmax
agreement, overall and outside near-ties (records whose top logit in a leads the second by less than 0.05), then
every record that differs. Use it where `cmp` is too strict: a restructuring must be bit-identical, a change of
rounding order (another exp, another reduction order) shows a KL around 1e-8, and two numerically different paths
(e.g. GEMV against brgemm prefill) somewhat more.

--last N compares only the last N records of each dump: two dumps of one token stream whose prompts went through
different numbers of chunks.
"""
import argparse
import math
import os
import sys
from array import array


def read_dump(path, v):
    n = os.path.getsize(path)
    if n % (4 * v):
        sys.exit(f"{path}: not a whole number of {v}-logit float32 records")
    x = array("f")
    with open(path, "rb") as f:
        x.fromfile(f, n // 4)
    if sys.byteorder != "little":
        x.byteswap()
    return [x[i:i + v] for i in range(0, len(x), v)]


def log_softmax(r):
    m = max(r)
    lse = m + math.log(math.fsum(math.exp(t - m) for t in r))
    return [t - lse for t in r]


def argmax(r):
    return max(range(len(r)), key=r.__getitem__)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--vocab", type=int, default=129280, help="logits per record (DeepSeek-V4.1: 129280)")
    ap.add_argument("--last", type=int, default=0, help="compare only the last N records")
    args = ap.parse_args()

    a, b = read_dump(args.a, args.vocab), read_dump(args.b, args.vocab)
    if args.last:
        if min(len(a), len(b)) < args.last:
            ap.error(f"a dump holds fewer than {args.last} records")
        a, b = a[-args.last:], b[-args.last:]
    elif len(a) != len(b):
        ap.error(f"the dumps hold {len(a)} and {len(b)} records (--last N compares their ends)")
    n = len(a)

    rows, same, agree, clear, agree_clear, dmax, kls = [], 0, 0, 0, 0, 0.0, []
    for i, (ra, rb) in enumerate(zip(a, b)):
        if ra.tobytes() == rb.tobytes():
            same += 1
            kl, d, ndiff = 0.0, 0.0, 0
        else:
            la, lb = log_softmax(ra), log_softmax(rb)
            kl = math.fsum(math.exp(p) * (p - q) for p, q in zip(la, lb))
            d = max(abs(p - q) for p, q in zip(ra, rb))
            ndiff = sum(p != q for p, q in zip(ra, rb))
            rows.append(f"  record {i}: max |d| {d:.3g}, KL {kl:.3g}, {ndiff} logits differ")
        kls.append(kl)
        dmax = max(dmax, d)
        top = sorted(ra)[-2:]
        ok = argmax(ra) == argmax(rb)
        agree += ok
        if top[1] - top[0] >= 0.05:
            clear += 1
            agree_clear += ok
    print(f"records {n}: bit-identical {same}/{n}; max |dlogit| {dmax:.3g}; "
          f"KL mean {math.fsum(kls) / max(n, 1):.3g} max {max(kls, default=0):.3g}; argmax agree {agree}/{n} "
          f"(outside near-ties {agree_clear}/{clear})")
    for r in rows:
        print(r)
    return 0 if same == n else 1


if __name__ == "__main__":
    raise SystemExit(main())
