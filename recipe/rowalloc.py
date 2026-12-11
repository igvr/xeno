"""Downstream-weighted row allocation for the gate / up projections of a routed expert (docs/RECIPE.md, A1).

An intermediate channel i of gate / up reaches the expert output only through a_i = silu(g_i) u_i and y = W2 a. For a
row error e_i that is white in the code's basis, the output-side loss of row i is
    up:   I_i^up   = ||W2[:, i]||^2 * E_t[w_t (silu(g_ti) du_ti)^2 ||x_t||^2]
    gate: I_i^gate = ||W2[:, i]||^2 * E_t[w_t (silu'(g_ti) u_ti)^2 ||x_t||^2]
(w_t = the token's Hessian weight: routing weight squared times the sink weight; du / silu' are 0 where the reference
clamps). The channels are relabelled by I^gate / sum + I^up / sum, descending (the expert's P_e), so that 128-blocks
of equal importance can take one rate; the intermediate side is rotated per 128-block (the engine basis), which spreads
a block's channels evenly over its rows, so a block's weight is sum_{i in block} I_i x mean_{rows of block} rs_r^2.
The region shares s (per matrix, summing to 1) split the matrix's relative output error at a uniform rate,
eps_m(K2), over its regions: error(kmap) = sum_r s_r eps_m(K2_r).
"""
import heapq
import torch
import torch.nn.functional as F

import ceepuq_quant as tq

HAD = tq.HAD
K2_MIN, K2_MAX = 4, 8


@torch.inference_mode()
def channel_sums(x, g, tw, W1, W3, lim):
    """Per intermediate channel, summed over the rows x [t, D] (routing weights g [t], sink weights tw [t]):
    (gate sum, up sum) float64 [I]; W1 / W3 natural (I, D)."""
    xf = x.float()
    gate = xf @ W1.t()
    up = xf @ W3.t()
    gc = gate.clamp(max=lim)
    sg = torch.sigmoid(gc)
    silu = gc * sg
    dsilu = torch.where(gate > lim, torch.zeros_like(sg), sg * (1 + gc * (1 - sg)))
    uc = up.clamp(-lim, lim)
    du = (up.abs() <= lim).float()
    wx = ((g * tw).square() * xf.square().sum(-1)).view(-1, 1)
    return (((dsilu * uc).square() * wx).sum(0).double(), ((silu * du).square() * wx).sum(0).double())


def importance(W2, s_gate, s_up):
    """(I^gate, I^up) [I] from W2 natural (D, I) and channel_sums."""
    d = W2.double().square().sum(0)
    return d * s_gate, d * s_up


def relabel(Ig, Iu):
    """P_e: channels by Ig / sum + Iu / sum, descending (stable); perm[j] = original index at position j."""
    key = Ig / Ig.sum().clamp_min(1e-300) + Iu / Iu.sum().clamp_min(1e-300)
    return torch.sort(-key, stable=True).indices


@torch.inference_mode()
def region_shares(W1, W3, Ig, Iu, perm, s_h, s_i):
    """Region shares (w1 [I / 128], w3 [I / 128]) of an expert under perm: block importance x mean rs^2 of the block's
    rotated rows, normalised per matrix. W1 / W3 natural (I, D)."""
    out = []
    for Wm, Im in ((W1, Ig), (W3, Iu)):
        Wr = tq.rotate(Wm[perm].t().contiguous().float(), s_h, s_i)        # (D, I) rotated, rows of P_e on the n side
        rs, _ = tq.engine_scales(Wr)
        b = Im[perm.to(Im.device)].view(-1, HAD).sum(1) * rs.double().square().view(-1, HAD).mean(1).to(Im.device)
        out.append((b / b.sum().clamp_min(1e-300)).float().cpu())
    return out


def hull(eps: dict) -> list:
    """Lower convex hull of eps(K2) over K2_MIN..K2_MAX: the levels a greedy may stop at (K2 ascending)."""
    pts = sorted((k, v) for k, v in eps.items() if K2_MIN <= k <= K2_MAX)
    h = []
    for p in pts:
        while len(h) >= 2:
            (x1, y1), (x2, y2) = h[-2], h[-1]
            if (y2 - y1) * (p[0] - x1) >= (p[1] - y1) * (x2 - x1):      # h[-1] on or above the chord h[-2] -> p
                h.pop()
            else:
                break
        h.append(p)
    return h


class ExpertUnits:
    """The rate units of one expert: 2 x R gate / up regions (weight 1 each) and w2 as one unit of R regions' weights.
    Costs are relative output error energies (weighted by the expert's importance outside)."""

    def __init__(self, s1, s3, eps, floor_k2=K2_MIN):
        self.R = len(s1)
        self.share = [float(v) for v in s1] + [float(v) for v in s3] + [1.0]
        self.mat = ["w1"] * self.R + ["w3"] * self.R + ["w2"]
        self.size = [1] * (2 * self.R) + [self.R]
        self.lv = {m: [p for p in hull(eps[m]) if p[0] >= floor_k2] for m in ("w1", "w3", "w2")}
        for m, h in self.lv.items():
            assert h, f"no rate at or above the floor K2 {floor_k2} for {m}"
        self.at = [0] * len(self.share)                                   # index into self.lv[mat]

    def k2(self, u):
        return self.lv[self.mat[u]][self.at[u]][0]

    def cost(self):
        return sum(self.share[u] * self.lv[self.mat[u]][self.at[u]][1] for u in range(len(self.share)))

    def half_bits(self):
        """Code size in half bits x region weights (a region = 128 x D weights)."""
        return sum(self.size[u] * self.k2(u) for u in range(len(self.share)))

    def step(self, u):
        """(cost drop, half-bit-region units) of unit u's next level, or None."""
        h = self.lv[self.mat[u]]
        if self.at[u] + 1 >= len(h):
            return None
        (k0, e0), (k1, e1) = h[self.at[u]], h[self.at[u] + 1]
        return self.share[u] * (e0 - e1), self.size[u] * (k1 - k0)

    def kmaps(self, D, I):
        """Engine kmaps (w1, w3 [I / 128, D / 128], w2 [D / 128, I / 128]) uint8."""
        R = self.R
        k1 = torch.tensor([self.k2(u) for u in range(R)], dtype=torch.uint8).view(-1, 1).repeat(1, D // HAD)
        k3 = torch.tensor([self.k2(R + u) for u in range(R)], dtype=torch.uint8).view(-1, 1).repeat(1, D // HAD)
        k2 = torch.full((D // HAD, I // HAD), self.k2(2 * R), dtype=torch.uint8)
        return k1, k3, k2


def fill(units: list, weights: list, budget: float):
    """Greedy upgrades over all units of all experts (units: ExpertUnits, weights: their importance multipliers) while
    the summed half-bit size stays within budget. Returns the size used."""
    used = sum(x.half_bits() for x in units)
    assert used <= budget + 1e-9, f"the floors alone need {used} of {budget}"
    heap = []

    def push(j, u):
        s = units[j].step(u)
        if s is not None and s[1] > 0:
            heapq.heappush(heap, (-weights[j] * s[0] / s[1], j, u))

    for j, x in enumerate(units):
        for u in range(len(x.share)):
            push(j, u)
    while heap:
        _, j, u = heapq.heappop(heap)
        s = units[j].step(u)
        if s is None or used + s[1] > budget + 1e-9:
            continue
        units[j].at[u] += 1
        used += s[1]
        push(j, u)
    return used
