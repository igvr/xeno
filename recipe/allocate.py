"""Bit allocation with per-region rates (docs/RECIPE.md, A1 + A2): every routed host expert's gate / up regions (128
intermediate channels of its P_e order each) and its down projection get their own rate in half bits (K2 = 4..8:
2, 2.5, ..., 4 bits per weight), or the whole expert is exact ('x': F4I, --exact-bits) or on the GPU ('g').

Model: expert e of layer l costs  w_e * [sum_r s1_r eps_w1(K2_r) + sum_r s3_r eps_w3(K2_r) + eps_w2(K2_d)]
  w_e = alpha_l * tshare_e / tokens_l * token_factor(n_e)          (the expert's importance; alpha: data/)
  s1, s3 = the expert's region shares (pass0.py --row-stats, rowalloc.region_shares)
  eps_m(K2) = relative routed-output error energy of matrix m alone at a uniform rate K2, minus the expert's floor
              (pass0.py --eps-k2: median over the measured experts of a layer, log-linear between measured layers)
One greedy over all units of all host experts (gain per bit, the lower convex hull of each eps_m), with the exact
level as an expert-level move (lazy re-evaluation). The old recipe's allocation (one rate for all three matrices,
levels 2 / 3 / exact) is computed on the same model and budget for comparison.

  python recipe/allocate.py --stats <pass-0 dir> --gpu-count 304 --bpw 2.697 --exact-bits 4.02 -o plan.json
Out: {"layers": {l: 384 chars of g / x / t}, "bpw": {l: [code bits per weight, 0 for g / x]},
      "kmaps": {l: {e: [w1 K2 per region, w3 K2 per region, w2 K2]}}, "rows": the stats dir (P_e), "summary": ...}
"""
import argparse, heapq, json, math, os
import torch
from safetensors.torch import load_file

import rowalloc as RA

MATS = ("w1", "w3", "w2")


def token_factor(n, knee, exp):
    """Held-out error of an expert relative to the layer's eps table as a function of its calibration tokens n in pass
    1: 1 up to `knee`, (n / knee)^-exp above. Measured on layer 2 (211 rows, 55 experts): flat ~0.016 up to ~6 000
    tokens, ln eps = -1.30 - 0.35 ln n above 4 000 (r = -0.46): an expert with more tokens than its 5 120 inputs has a
    Hessian the rounding can use. The table itself (pass 0's 32 rows) is from experts below the knee."""
    return 1.0 if n <= knee or exp <= 0 else (n / knee) ** -exp


def load_layers(stats, alpha_path):
    alpha = {int(k): v for k, v in json.load(open(alpha_path))["alpha"].items()}
    layers = sorted(int(f[6:8]) for f in os.listdir(stats) if f.startswith("layer_") and f.endswith(".json"))
    js, rows = {}, {}
    for l in layers:
        js[l] = json.load(open(os.path.join(stats, f"layer_{l:02d}.json")))
        rows[l] = load_file(os.path.join(stats, f"layer_{l:02d}.rows.safetensors"))
    return layers, alpha, js, rows


def layer_eps(js, layers, k2s):
    """eps[l][m][K2] from the measured layers (median over experts of the held-out error minus the expert's floor),
    log-linear between measured layers, flat outside."""
    meas = {}
    for l in layers:
        e = js[l].get("eps_k2")
        if not e:
            continue
        meas[l] = {m: {v: sorted(max(r[f"k{v}"][m][0] - r["floor"], 1e-9) for r in e.values())[len(e) // 2]
                       for v in k2s} for m in MATS}
    ls = sorted(meas)
    assert ls, "no layer has an --eps-k2 measurement"
    out = {}
    for l in layers:
        lo = max([x for x in ls if x <= l], default=ls[0])
        hi = min([x for x in ls if x >= l], default=ls[-1])
        t = 0.0 if hi == lo else (l - lo) / (hi - lo)
        out[l] = {m: {v: math.exp((1 - t) * math.log(meas[lo][m][v]) + t * math.log(meas[hi][m][v])) for v in k2s}
                  for m in MATS}
    return out, meas


def greedy(units, w, budget, xh, exact_ok):
    """units: ExpertUnits per host expert; w: weights; budget / xh (an exact expert's size) in half-bit-region units.
    Returns (set of exact experts, used)."""
    used = sum(u.half_bits() for u in units)
    assert used <= budget + 1e-9, f"the floors alone need {used / budget:.4f} of the budget"
    xs, heap = set(), []

    def push_unit(j, k):
        s = units[j].step(k)
        if s is not None and s[1] > 0:
            heapq.heappush(heap, (-w[j] * s[0] / s[1], 0, j, k))

    def xgain(j):
        d = xh - units[j].half_bits()
        return w[j] * units[j].cost() / d if d > 0 else float("inf")

    for j, u in enumerate(units):
        for k in range(len(u.share)):
            push_unit(j, k)
        if exact_ok:
            heapq.heappush(heap, (-xgain(j), 1, j, -1))
    while heap:
        g, kind, j, k = heapq.heappop(heap)
        if j in xs:
            continue
        if kind == 1:
            now = xgain(j)
            if now < -g * (1 - 1e-12):                                  # stale: the expert's units moved since
                heapq.heappush(heap, (-now, 1, j, -1))
                continue
            d = xh - units[j].half_bits()
            if used + d <= budget + 1e-9:
                xs.add(j)
                used += d
            continue
        s = units[j].step(k)
        if s is None or used + s[1] > budget + 1e-9:
            continue
        units[j].at[k] += 1
        used += s[1]
        push_unit(j, k)
        if exact_ok:
            heapq.heappush(heap, (-xgain(j), 1, j, -1))
    return xs, used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", required=True, help="pass0.py --row-stats --eps-k2 output dir")
    ap.add_argument("--alpha", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                    "data/alpha_sensitivity.json"))
    ap.add_argument("--gpu-count", type=int, default=0, help="the N most-selected routed experts exact on the GPU")
    ap.add_argument("--gpu", default="", help="or: a json {'gpu': ['l3.e17', ...]}")
    ap.add_argument("--bpw", type=float, required=True, help="average code bits per weight over the host experts")
    ap.add_argument("--exact-bits", type=float, default=4.02, help="bits per weight of an exact host expert (F4I)")
    ap.add_argument("--k2", default="4,5,6,7,8", help="region rates in half bits")
    ap.add_argument("--floor-layers", default="37,38,39:6", help="layers:minimum K2 (DSpark reads their states)")
    ap.add_argument("--tokens-exp", type=float, default=0.35)
    ap.add_argument("--tokens-knee", type=float, default=4500.0)
    ap.add_argument("--pass1-tokens", type=float, default=524288.0, help="calibration tokens of pass 1 (256 x 2048)")
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    k2s = [int(v) for v in a.k2.split(",")]
    layers, alpha, js, rows = load_layers(a.stats, a.alpha)
    eps, meas = layer_eps(js, layers, k2s)
    floor = {}
    if a.floor_layers:
        ls, kf = a.floor_layers.split(":")
        floor = {int(l): int(kf) for l in ls.split(",")}
    E = len(js[layers[0]]["count"])
    R = rows[layers[0]]["s1"].shape[1]
    ex = []                                                     # (l, e, importance, selections per token)
    for l in layers:
        s = js[l]
        for e, (ts, c) in enumerate(zip(s["tshare"], s["count"])):
            ex.append((l, e, alpha[l] * ts / s["tokens"], c / s["tokens"]))
    if a.gpu:
        at = {(x[0], x[1]): i for i, x in enumerate(ex)}
        gpu = {at[tuple(int(v[1:]) for v in s.split("."))] for s in json.load(open(a.gpu))["gpu"]}
    else:
        gpu = set(sorted(range(len(ex)), key=lambda i: -ex[i][3])[:a.gpu_count])
    host = [i for i in range(len(ex)) if i not in gpu]
    fac = [token_factor(ex[i][3] * a.pass1_tokens, a.tokens_knee, a.tokens_exp) for i in host]
    w = [ex[i][2] * f for i, f in zip(host, fac)]
    budget = 2 * a.bpw * 3 * R * len(host)
    xh = 2 * a.exact_bits * 3 * R

    units = [RA.ExpertUnits(rows[ex[i][0]]["s1"][ex[i][1]].tolist(), rows[ex[i][0]]["s3"][ex[i][1]].tolist(),
                            eps[ex[i][0]], floor.get(ex[i][0], RA.K2_MIN)) for i in host]
    xs, used = greedy(units, w, budget, xh, True)
    cost = sum(w[j] * u.cost() for j, u in enumerate(units) if j not in xs)

    old_cost, old_x = old_allocation(host, ex, eps, w, budget, xh, floor, R)

    plan = {str(l): ["t"] * E for l in layers}
    bpw = {str(l): [0.0] * E for l in layers}
    kmaps = {str(l): {} for l in layers}
    for i in gpu:
        plan[str(ex[i][0])][ex[i][1]] = "g"
    n_x, hist = 0, {}
    for j, i in enumerate(host):
        l, e = ex[i][0], ex[i][1]
        if j in xs:
            plan[str(l)][e] = "x"
            n_x += 1
            continue
        u = units[j]
        bpw[str(l)][e] = u.half_bits() / (2 * 3 * R)
        kmaps[str(l)][str(e)] = [[u.k2(k) for k in range(R)], [u.k2(R + k) for k in range(R)], u.k2(2 * R)]
        for k in range(len(u.share)):
            hist[(u.mat[k], u.k2(k))] = hist.get((u.mat[k], u.k2(k)), 0) + u.size[k]
    tot_w = {m: sum(v for (mm, _), v in hist.items() if mm == m) for m in MATS}
    summary = {
        "experts": len(ex), "gpu": len(gpu), "host": len(host), "exact": n_x, "ceepuq": len(host) - n_x,
        "bpw_budget": a.bpw, "bpw_host": used / (2 * 3 * R * len(host)), "exact_bits": a.exact_bits,
        "predicted_cost": cost, "old_recipe_cost": old_cost, "old_recipe_exact": old_x,
        "predicted_vs_old": cost / old_cost,
        "rate_share": {m: {str(v / 2): hist.get((m, v), 0) / max(tot_w[m], 1) for v in k2s} for m in MATS},
        "eps_measured": {str(l): v for l, v in meas.items()}, "floor": floor,
        "token_factor": {"exp": a.tokens_exp, "knee": a.tokens_knee, "pass1_tokens": a.pass1_tokens},
        "stats": os.path.abspath(a.stats),
    }
    json.dump({"source": "allocate.py", "summary": summary, "rows": os.path.abspath(a.stats),
               "layers": {l: "".join(v) for l, v in plan.items()}, "bpw": bpw, "kmaps": kmaps}, open(a.out, "w"))
    print(json.dumps({k: v for k, v in summary.items() if k != "eps_measured"}))


def old_allocation(host, ex, eps, w, budget, xh, floor, R):
    """The old recipe on the same model: per expert one K2 for w1 / w3 / w2 from {4, 6} or exact, greedy by gain per
    bit. Returns (cost, exact count)."""
    lv = {}
    used = 0.0
    tot = lambda j, v: sum(eps[ex[host[j]][0]][m][v] for m in MATS)
    for j in range(len(host)):
        lv[j] = 6 if floor.get(ex[host[j]][0], 4) > 4 else 4
        used += 3 * R * lv[j]
    heap = []

    def push(j):
        if lv[j] == 4:
            heapq.heappush(heap, (-w[j] * (tot(j, 4) - tot(j, 6)) / (3 * R * 2), j))
        elif lv[j] == 6:
            heapq.heappush(heap, (-w[j] * tot(j, 6) / (xh - 3 * R * 6), j))

    for j in range(len(host)):
        push(j)
    while heap:
        _, j = heapq.heappop(heap)
        d = 3 * R * 2 if lv[j] == 4 else xh - 3 * R * 6
        if used + d > budget + 1e-9:
            continue
        lv[j] = 6 if lv[j] == 4 else 0
        used += d
        push(j)
    cost = sum(w[j] * tot(j, lv[j]) for j in range(len(host)) if lv[j])
    return cost, sum(1 for j in lv if lv[j] == 0)


if __name__ == "__main__":
    main()
