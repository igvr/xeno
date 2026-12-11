"""Pass 0 of the V4.1 expert recipe (docs/RECIPE.md): the native model streamed over calibration rows, per layer
the routing statistics the planner and the allocator need. No weights change.

Per layer l, with the reference numerics (stream41: fp8 activations x MXFP4 experts):
  count[e]       routed token slots of expert e                     (xeno-plan --counts <out>: experts.<e>.n / tokens)
  sum_g, sum_g2  routing weights
  out_energy[e]  sum_t |y_e,t|^2, y_e,t = g * expert_e(x_t)
  tshare[e]      sum_t |y_e,t|^2 / |r_t|^2, r_t = the routed output of token t (all its experts, without the shared
                 expert): the allocator's importance
  moe_out_energy, shared_out_energy, tokens
--eps-layers a,b,...: on those layers, --eps-experts experts (spread over the count ranks) are also quantized with
pass 1's code (its Hessians: pass1.Layer.expert_stats; ceepuq_quant.quantize_experts) at K = 2, 3, 4 and run on their
routed tokens: "eps": {e: {"n", "n_out", "2", "3", "4", "floor", "in2", ...}} = relative routed-output error energy of
the quantized expert against the native one (pass 1's rel_err squared) on the tokens of the held-out sequences (every
4th; the Hessians see the others), in<K> = the same on the Hessians' own tokens; floor = the native weights with bf16
instead of fp8 activations, the part of the error that is not the code's. The stream itself stays native. This is the allocator's eps(K) for CEEPUQ.
Rows: --rows evenly spaced over the calibration file's first (rows − --skip-tail) rows (--skip-tail: for a file that
ends in rows of random token ids, as exllamav3's generic set does: routing on them is not usage).
Outputs <out>/layer_XX.json; resumable at layer granularity (--resume; the stream lives in --work).

  python recipe/pass0.py --ckpt <checkpoint> --cal <calibration rows> --out <stats dir> --work <scratch dir>
                         [--rows 32] [--skip-tail 0] [--layers 0-39] [--resume] [--check]   (docs/RECIPE.md: the A1 run)
"""
import argparse, json, os, sys, time
import torch
from safetensors.torch import load_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stream41 as S
import ceepuq_quant as CQ


def sweep_key(a, tau, samp, tau_d, temp, sig):
    """tau<tau>@<sample>/<tau_d>[:T<temp>][:r<sigma_reg>] (the old keys when temp and sigma_reg are the defaults)."""
    return (f"tau{tau:g}@{samp or a.eps_samp}/{tau_d:g}" + (f":T{temp:g}" if temp else "")
            + (f":r{sig:g}" if sig != 0.025 else ""))


def parse_sweep(v):
    """--eps-taus: tau[@sample][/tau_d][:T<prior temp>][:r<sigma_reg>], comma-separated."""
    out = []
    for x in v.split(","):
        head, *opts = x.split(":")
        o = {k[0]: float(k[1:]) for k in opts}
        assert set(o) <= {"T", "r"}, x
        out.append((float(head.split("/")[0].split("@")[0]),
                    int(head.split("/")[0].split("@")[1]) if "@" in head else 0,
                    float(head.split("/")[1]) if "/" in head else 0.0, o.get("T", 0.0), o.get("r", 0.025)))
    return out


@torch.inference_mode()
def measure_eps(a, m, st, l, X, W, IDX, experts, coder, log, gate):
    import pass1 as P1
    import ceepuq_quant as tq
    tq.SIGMA_REG = a.sigma_reg                                  # --sigma-reg (sweep entries set their own)
    dev, N = m.device, st.store.N
    L = P1.Layer.__new__(P1.Layer)                              # pass 1's Hessians on this layer's native capture
    L.a, L.m, L.l, L.N = argparse.Namespace(chunk=a.chunk, tau=a.tau, tau_d=a.tau_d, sink_w=a.sink_w,
                                            prior_temp=a.prior_temp), m, l, N
    L.gate = gate
    # every 4th sequence is held out: the Hessians see the other tokens only, the error is measured on both sets
    off = st.store.off
    ho = torch.zeros(N, dtype=torch.bool, device=dev)
    for i in range(3, len(st.seqs), 4):
        ho[int(off[i]):int(off[i + 1])] = True
    train = torch.where(~ho)[0]
    L.N = train.numel()
    L.x, L.w, L.idx = X, W, IDX.masked_fill(ho[:, None], -1)
    rows = lambda t: X[t.cpu()].to(dev, non_blocking=True)
    L.tw = tq.sink_row_weights(off, N, a.sink_w, dev) * (~ho)
    L.H_all = torch.zeros(X.size(1), X.size(1), dtype=torch.float32, device=dev)
    for c in range(0, N, a.chunk):
        xf = X[c:c + a.chunk].to(dev).float() * L.tw[c:c + a.chunk, None]
        L.H_all.addmm_(xf.t(), xf)
    L.mean_g2 = W[train].square().mean().item()
    perm = train.cpu()[torch.randperm(train.numel(), generator=torch.Generator(device="cpu").manual_seed(1000 + l),
                                      device="cpu")]
    L.samp = perm[:a.eps_samp]
    cnt = torch.bincount(IDX.reshape(-1), minlength=len(experts) // 3)
    order = [e for e in torch.argsort(cnt).tolist() if cnt[e] >= max(256, a.eps_min_count)]
    pick = sorted({order[int((j + 0.5) * len(order) / a.eps_experts)] for j in range(a.eps_experts)})
    basis = tq.LayerBasis(a.seed, l, m.args.dim, m.args.moe_inter_dim, device=dev)
    out = {}
    for e in pick:
        nat = m.expert_weights(experts, e)
        H_gu, H_d, n_h, tok, slot = L.expert_stats(e, *nat)
        Wn = tuple(w.to(torch.bfloat16) for w in nat)

        tok_o, slot_o = torch.where((IDX == e) & ho[:, None])

        def err(Wq, tok=tok_o, slot=slot_o):
            er = en = 0.0
            for c in range(0, tok.numel(), a.chunk):
                t, s = tok[c:c + a.chunk], slot[c:c + a.chunk]
                x = rows(t)
                yn = S.expert_forward(x, W[t, s], *Wn, m.limit, fp8_act=True)
                yq = S.expert_forward(x, W[t, s], *Wq, m.limit, fp8_act=False)
                er += (yq - yn).double().square().sum().item()
                en += yn.double().square().sum().item()
            return er / max(en, 1e-30)

        r = {"n": tok.numel(), "n_out": tok_o.numel(), "floor": err(Wn), "floor_in": err(Wn, tok, slot)}
        for tau, samp, tau_d, temp, sig in a.eps_taus:          # the prior's weights and sample, K = 3 only
            L.a.tau, L.a.tau_d, L.a.prior_temp = tau, tau_d, temp
            if L.samp.numel() != (samp or a.eps_samp):              # same tensor -> route_prior's cache holds
                L.samp = perm[:samp or a.eps_samp]
            tq.SIGMA_REG = sig
            Hg, Hd, nh, _, _ = L.expert_stats(e, *nat)
            q = tq.quantize_experts(coder, basis, 3, [nat], [(Hg, Hd, nh)])[0]
            Wq = tuple(x["Wq"].t().to(torch.bfloat16) for x in q)
            r[sweep_key(a, tau, samp, tau_d, temp, sig)] = [err(Wq), err(Wq, tok, slot)]
            del Hg, Hd, q, Wq
        L.a.tau, L.a.tau_d, L.a.prior_temp = a.tau, a.tau_d, a.prior_temp
        if L.samp.numel() != a.eps_samp:
            L.samp = perm[:a.eps_samp]
        tq.SIGMA_REG = a.sigma_reg
        for K in (() if a.eps_taus else (2, 3, 4)):
            q1, q3, q2 = tq.quantize_experts(coder, basis, K, [nat], [(H_gu.clone(), H_d.clone(), n_h)])[0]
            Wq = tuple(q["Wq"].t().to(torch.bfloat16) for q in (q1, q3, q2))
            r[str(K)], r[f"in{K}"] = err(Wq), err(Wq, tok, slot)
            del Wq
            r[f"proxy{K}"] = [q["err_after"] for q in (q1, q3, q2)]
            del q1, q3, q2
        out[str(e)] = r
        del H_gu, H_d, nat, Wn
    med = lambda k: sorted(v[k] for v in out.values())[len(out) // 2]
    if a.eps_taus:
        mt = lambda k, j: sorted(v[k][j] for v in out.values())[len(out) // 2]
        keys = [sweep_key(a, *x) for x in a.eps_taus]
        log(f"  layer {l:2d} K3 by tau@sample, median of {len(out)} experts (held out / in sample): "
            + ", ".join(f"{k[3:]}: {mt(k, 0):.5f} / {mt(k, 1):.5f}" for k in keys))
        return out
    log(f"  layer {l:2d} eps held out (median of {len(out)} experts): K2 {med('2'):.5f} K3 {med('3'):.5f} K4 "
        f"{med('4'):.6f} floor {med('floor'):.6f}; in sample K2 {med('in2'):.5f} K3 {med('in3'):.5f} K4 {med('in4'):.6f}")
    return out


TILES = {}


@torch.inference_mode()
def measure_eps_k2(a, m, st, l, X, W, IDX, experts, coder, log, gate, rows):
    """eps per matrix at region rates in half bits, the expert in its P_e order (rows): relative routed-output error
    energy on held-out sequences (every 4th; the Hessians see the others) and in sample, with all three matrices
    quantized ("all") and with one only ("w1", "w3", "w2"; the others native). Then the A1 check: at each --a1-bits,
    rowalloc's kmaps (from this expert's own per-matrix eps and region shares) against the uniform rate."""
    import pass1 as P1
    import rowalloc as RA
    import ceepuq_quant as tq
    tq.SIGMA_REG = a.sigma_reg
    dev, N = m.device, st.store.N
    k2s = [int(v) for v in a.eps_k2.split(",")]
    L = P1.Layer.__new__(P1.Layer)
    L.a, L.m, L.l, L.N = argparse.Namespace(chunk=a.chunk, tau=a.tau, tau_d=a.tau_d, sink_w=a.sink_w,
                                            prior_temp=a.prior_temp), m, l, N
    L.gate = gate
    off = st.store.off
    ho = torch.zeros(N, dtype=torch.bool, device=dev)
    for i in range(3, len(st.seqs), 4):
        ho[int(off[i]):int(off[i + 1])] = True
    train = torch.where(~ho)[0]
    L.N = train.numel()
    L.x, L.w, L.idx = X, W, IDX.masked_fill(ho[:, None], -1)
    rows_of = lambda t: X[t.cpu()].to(dev, non_blocking=True)
    L.tw = tq.sink_row_weights(off, N, a.sink_w, dev) * (~ho)
    L.H_all = torch.zeros(X.size(1), X.size(1), dtype=torch.float32, device=dev)
    for c in range(0, N, a.chunk):
        xf = X[c:c + a.chunk].to(dev).float() * L.tw[c:c + a.chunk, None]
        L.H_all.addmm_(xf.t(), xf)
    L.mean_g2 = W[train].square().mean().item()
    perm_s = train.cpu()[torch.randperm(train.numel(), generator=torch.Generator(device="cpu").manual_seed(1000 + l),
                                        device="cpu")]
    L.samp = perm_s[:a.eps_samp]
    cnt = torch.bincount(IDX.reshape(-1), minlength=len(experts) // 3)
    order = [e for e in torch.argsort(cnt).tolist() if cnt[e] >= max(256, a.eps_min_count)]
    pick = sorted({order[int((j + 0.5) * len(order) / a.eps_experts)] for j in range(a.eps_experts)})
    D, I = m.args.dim, m.args.moe_inter_dim
    basis = tq.LayerBasis(a.seed, l, D, I, device=dev)
    gen = torch.Generator(device=dev).manual_seed(7 + l)

    def record(t, K):
        if not a.record_tiles or K not in (2, 3):
            return
        sel = torch.rand(t.size(0), device=t.device, generator=gen) < a.record_keep
        if sel.any():
            TILES.setdefault(K, []).append(t[sel][:, coder.order[K]].half().cpu())

    out = {}
    for e in pick:
        perm = rows["perm"][e].long().to(dev)
        W1, W3, W2 = m.expert_weights(experts, e)
        nat = (W1[perm].contiguous(), W3[perm].contiguous(), W2[:, perm].contiguous())
        Hg, Hd, nh, tok, slot = L.expert_stats(e, *nat)
        Wn = tuple(w.to(torch.bfloat16) for w in nat)
        tok_o, slot_o = torch.where((IDX == e) & ho[:, None])

        def err(Wq, tok=tok_o, slot=slot_o):
            er = en = 0.0
            for c in range(0, tok.numel(), a.chunk):
                t, s = tok[c:c + a.chunk], slot[c:c + a.chunk]
                x = rows_of(t)
                yn = S.expert_forward(x, W[t, s], *Wn, m.limit, fp8_act=True)
                yq = S.expert_forward(x, W[t, s], *Wq, m.limit, fp8_act=False)
                er += (yq - yn).double().square().sum().item()
                en += yn.double().square().sum().item()
            return er / max(en, 1e-30)

        def errs(q):
            Wq = tuple(x["Wq"].t().to(torch.bfloat16) for x in q)
            r = {"all": [err(Wq), err(Wq, tok, slot)]}
            for j, name in enumerate(("w1", "w3", "w2")):
                mix = tuple(Wq[i] if i == j else Wn[i] for i in range(3))
                r[name] = [err(mix), err(mix, tok, slot)]
            return r

        r = {"n": tok.numel(), "n_out": tok_o.numel(), "floor": err(Wn), "floor_in": err(Wn, tok, slot)}
        for v in k2s:
            km = (torch.full((I // tq.HAD, D // tq.HAD), v, dtype=torch.uint8),) * 2 + \
                 (torch.full((D // tq.HAD, I // tq.HAD), v, dtype=torch.uint8),)
            q = tq.quantize_experts_kmap(coder, basis, [nat], [(Hg.clone(), Hd.clone(), nh)], [km], record=record)[0]
            r[f"k{v}"] = errs(q)
            r[f"proxy{v}"] = [x["err_after"] for x in q]
            del q
        eps_e = {mname: {v: r[f"k{v}"][mname][0] for v in k2s} for mname in ("w1", "w3", "w2")}
        for bits in (float(b) for b in a.a1_bits.split(",") if b):
            u = RA.ExpertUnits(rows["s1"][e].tolist(), rows["s3"][e].tolist(), eps_e)
            RA.fill([u], [1.0], 2 * bits * 3 * (I // tq.HAD))
            km = u.kmaps(D, I)
            q = tq.quantize_experts_kmap(coder, basis, [nat], [(Hg.clone(), Hd.clone(), nh)], [km])[0]
            Wq = tuple(x["Wq"].t().to(torch.bfloat16) for x in q)
            pred_uni = sum(eps_e[mn][int(2 * bits)] for mn in eps_e) if int(2 * bits) in k2s else None
            r[f"a1_{bits:g}"] = {"held_out": err(Wq), "in": err(Wq, tok, slot), "pred": u.cost(),
                                 "pred_uniform": pred_uni, "bits": u.half_bits() / (2 * 3 * (I // tq.HAD)),
                                 "k1": [u.k2(i) for i in range(u.R)], "k3": [u.k2(u.R + i) for i in range(u.R)],
                                 "k2": u.k2(2 * u.R)}
            del q, Wq
        out[str(e)] = r
        del Hg, Hd, nat, Wn
    med = lambda f: sorted(f(v) for v in out.values())[len(out) // 2]
    msg = ", ".join(f"K{v / 2:g} all {med(lambda x: x[f'k{v}']['all'][0]):.5f} (w1 {med(lambda x: x[f'k{v}']['w1'][0]):.5f}"
                    f" w3 {med(lambda x: x[f'k{v}']['w3'][0]):.5f} w2 {med(lambda x: x[f'k{v}']['w2'][0]):.5f})" for v in k2s)
    log(f"  layer {l:2d} eps held out, median of {len(out)} experts: {msg}")
    for bits in (float(b) for b in a.a1_bits.split(",") if b):
        key = f"a1_{bits:g}"
        if int(2 * bits) in k2s:
            ratio = med(lambda x: x[key]["held_out"] / x[f"k{int(2 * bits)}"]["all"][0])
            log(f"  layer {l:2d} A1 at {bits:g} bit/w: held-out error / uniform = {ratio:.4f} (median), model "
                f"{med(lambda x: x[key]['pred'] / x[key]['pred_uniform']):.4f}")
    return out


@torch.inference_mode()
def run_layer(a, m, st, l, blk, log, coder=None):
    dev, N, off = m.device, st.store.N, st.store.off
    D = m.args.dim
    t0 = time.time()
    # x and the routed output live in host RAM (pass 1's layout: 250 rows = 5.2 + 10.5 GB); the advance re-runs block
    # l's attention half per sequence against the shared-attention slots it read the first time
    slots_before = [dict(d) for d in st.store.shared]
    X = torch.empty(N, D, dtype=torch.bfloat16, device="cpu", pin_memory=True)
    W, IDX = None, None
    for i in range(len(st.seqs)):
        b0, b1 = int(off[i]), int(off[i + 1])
        x, _ = st.phase_a(blk, l, i, save_shared=True)
        w, idx = blk.ffn.gate(x, None)
        if W is None:
            W = torch.empty(N, w.size(1), dtype=torch.float32, device=dev)
            IDX = torch.empty(N, w.size(1), dtype=torch.long, device=dev)
        X[b0:b1].copy_(x)
        W[b0:b1], IDX[b0:b1] = w.float(), idx
    E = blk.ffn.n_routed_experts
    t1 = time.time()
    Y = torch.zeros(N, D, dtype=torch.float32, device="cpu")    # routed output, fp32 (MoE.forward's accumulation)
    EN = torch.zeros_like(W)                                    # |y_e,t|^2 per (token, slot)
    # the whole layer in one read: a shard holds every scale before every weight, so any subset of experts spans the
    # whole 7.4 GB file (stream41.Checkpoint.get_many merges ranges closer than 64 MB)
    experts = m.load_experts(l)
    t_read = time.time() - t1
    I = m.args.moe_inter_dim
    rows = None
    if a.row_stats:                                             # rowalloc (A1): P_e and region shares per expert
        import rowalloc as RA
        import ceepuq_quant as tq
        basis = tq.LayerBasis(a.seed, l, D, I, device=dev)
        tw = tq.sink_row_weights(off, N, a.sink_w, dev)
        rows = {"perm": torch.arange(I, dtype=torch.int16).repeat(E, 1),
                "s1": torch.full((E, I // tq.HAD), tq.HAD / I), "s3": torch.full((E, I // tq.HAD), tq.HAD / I),
                "ig": torch.zeros(E, I, dtype=torch.float64), "iu": torch.zeros(E, I, dtype=torch.float64)}
    for e in torch.unique(IDX).tolist():
        tok, slot = torch.where(IDX == e)
        W1, W3, W2 = m.expert_weights(experts, e, dtype=torch.bfloat16)
        sg = su = None
        for c in range(0, tok.numel(), a.chunk):
            t, s = tok[c:c + a.chunk], slot[c:c + a.chunk]
            xr = X[t.cpu()].to(dev, non_blocking=True)
            y = S.expert_forward(xr, W[t, s], W1, W3, W2, m.limit, fp8_act=True)
            Y.index_add_(0, t.cpu(), y.cpu())
            EN[t, s] = y.square().sum(-1)
            if rows is not None:
                g_, u_ = RA.channel_sums(xr, W[t, s], tw[t], W1.float(), W3.float(), m.limit)
                sg, su = (g_, u_) if sg is None else (sg + g_, su + u_)
        if rows is not None and sg is not None and sg.sum() > 0 and su.sum() > 0:
            Ig, Iu = RA.importance(W2.float(), sg, su)
            perm = RA.relabel(Ig, Iu)
            s1, s3 = RA.region_shares(W1.float(), W3.float(), Ig, Iu, perm, basis.s_h, basis.s_i)
            rows["perm"][e] = perm.to(torch.int16).cpu()
            rows["s1"][e], rows["s3"][e] = s1, s3
            rows["ig"][e], rows["iu"][e] = Ig.cpu(), Iu.cpu()
    t2 = time.time()
    flat = IDX.reshape(-1)
    r2 = torch.cat([Y[c:c + 65536].to(dev).double().square().sum(-1) for c in range(0, N, 65536)])

    def per_expert(v):
        return torch.zeros(E, dtype=torch.float64, device=dev).index_add_(0, flat, v.double().reshape(-1)).tolist()

    stats = {
        "layer": l, "tokens": N, "topk": W.size(1),
        "count": torch.bincount(flat, minlength=E).tolist(),
        "sum_g": per_expert(W), "sum_g2": per_expert(W.square()),
        "out_energy": per_expert(EN),
        "tshare": per_expert(EN.double() / r2.clamp_min(1e-30)[:, None]),
        "moe_out_energy": r2.sum().item(),
    }
    stats["experts"] = {str(e): {"n": n} for e, n in enumerate(stats["count"])}
    if a.check:                                                 # sequence 0 against stream41.moe_forward (all in one call)
        b1 = int(off[1])
        x0 = X[:b1].to(dev)
        ref = S.moe_forward(m, blk, x0, lambda e: m.expert_weights(experts, e, dtype=torch.bfloat16), True).float()
        mine = (Y[:b1].to(dev) + blk.ffn.shared_experts(x0).float()).to(torch.bfloat16).float()
        stats["check_rel"] = ((mine - ref).norm() / ref.norm()).item()
        del ref, mine
    if rows is not None:
        from safetensors.torch import save_file
        save_file({k: v.contiguous() for k, v in rows.items()}, os.path.join(a.out, f"layer_{l:02d}.rows.safetensors"))
    if coder is not None:
        te = time.time()
        if a.eps_k2:
            stats["eps_k2"] = measure_eps_k2(a, m, st, l, X, W, IDX, experts, coder, log, blk.ffn.gate, rows)
        else:
            stats["eps"] = measure_eps(a, m, st, l, X, W, IDX, experts, coder, log, blk.ffn.gate)
        stats["eps_seconds"] = round(time.time() - te, 1)
    del experts
    t3 = time.time()
    sh = 0.0
    after, st.store.shared = st.store.shared, slots_before
    for i in range(len(st.seqs)):
        b0, b1 = int(off[i]), int(off[i + 1])
        x, pend = st.phase_a(blk, l, i, save_shared=False)
        ys = blk.ffn.shared_experts(x).float()
        sh += ys.double().square().sum().item()
        st.phase_c(blk, i, (Y[b0:b1].to(dev) + ys).to(torch.bfloat16), pend)
    st.store.shared = after
    st.store.swap()
    stats["shared_out_energy"] = sh
    stats["seconds"] = {"capture": round(t1 - t0, 1), "read": round(t_read, 1), "experts": round(t2 - t1 - t_read, 1),
                        "advance": round(time.time() - t3, 1)}
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cal", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--rows", type=int, default=32)
    ap.add_argument("--skip-tail", type=int, default=0,
                    help="rows at the end of --cal left out (a calibration file with a tail of random token ids)")
    ap.add_argument("--layers", default="0-39")
    ap.add_argument("--chunk", type=int, default=16384, help="routed tokens per GEMM chunk")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--check", action="store_true", help="sequence 0's MoE output against stream41.moe_forward")
    ap.add_argument("--eps-layers", default="", help="layers on which eps(K) of the CEEPUQ code is measured, e.g. 2,8,14")
    ap.add_argument("--eps-experts", type=int, default=12)
    ap.add_argument("--tables", default="", help="CEEPUQ tables for --eps-layers (default: recipe/tables s256)")
    ap.add_argument("--tau", type=float, default=512.0)
    ap.add_argument("--tau-d", type=float, default=0.0, help="pass1.py --tau-d (0: --tau)")
    ap.add_argument("--eps-min-count", type=int, default=0, help="sample only experts with at least this many selections")
    ap.add_argument("--eps-samp", type=int, default=1024, help="all-token sample of the down Hessian's prior (pass 1: 1024)")
    ap.add_argument("--eps-taus", default=[],
                    type=parse_sweep,
                    help="instead of K = 2, 3, 4 at --tau: K = 3 at each of these prior weights (pass1.py --tau), "
                         "tau[@sample][/tau_d] (the down prior's token sample, default --eps-samp, and its own weight, "
                         "pass1.py --prior-rows / --tau-d), optional :T<pass1.py --prior-temp> :r<--sigma-reg>")
    ap.add_argument("--prior-temp", type=float, default=0.0, help="pass1.py --prior-temp for the K = 2, 3, 4 run")
    ap.add_argument("--sigma-reg", type=float, default=0.025, help="pass1.py --sigma-reg for the K = 2, 3, 4 run")
    ap.add_argument("--sink-w", type=float, default=256.0)
    ap.add_argument("--seed", type=lambda v: int(v, 0), default=CQ.BASIS_SEED)
    ap.add_argument("--row-stats", action="store_true",
                    help="rowalloc (A1): every expert's P_e and gate / up region shares -> layer_XX.rows.safetensors")
    ap.add_argument("--eps-k2", default="",
                    help="on --eps-layers: per-matrix eps at these region rates in half bits (e.g. 4,5,6,7,8) with the "
                         "expert in its P_e order (needs --row-stats), plus the A1 check at --a1-bits")
    ap.add_argument("--a1-bits", default="2.5,3", help="bits per weight of the A1 check (optimised regions vs uniform)")
    ap.add_argument("--record-tiles", default="", help="dir: real LDLQ tiles of the --eps-k2 runs at K = 2, 3 (e-means)")
    ap.add_argument("--record-keep", type=float, default=0.02, help="share of the LDLQ tiles --record-tiles keeps")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "pass0.log"), "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    d = load_file(a.cal)
    t, o = d["tokens"].tolist(), d["offsets"].tolist()
    n_real = len(o) - 1 - a.skip_tail
    assert 0 < a.rows <= n_real, (a.rows, n_real)
    pick = [int((j + 0.5) * n_real / a.rows) for j in range(a.rows)]
    seqs = [t[o[i]:o[i + 1]] for i in pick]
    lo, hi = (int(x) for x in a.layers.split("-"))
    assert lo == 0, "the stream starts at layer 0 (use --resume to continue)"
    torch.set_default_dtype(torch.bfloat16)
    m = S.Model41(a.ckpt, max(len(s) for s in seqs))
    start, shared_path = 0, os.path.join(a.work, "shared.pt")
    rows_path = os.path.join(a.work, "rows.json")
    if a.resume:
        assert json.load(open(rows_path)) == pick, "--resume with other rows than the stream in --work"
        done = [l for l in range(m.n_layers) if os.path.exists(os.path.join(a.out, f"layer_{l:02d}.json"))
                and os.path.exists(os.path.join(a.work, f"stream_after_{l:02d}"))]
        start = max(done) + 1 if done else 0
    st = S.Streamer(m, seqs, a.work, resume_layer=start if start else None)
    json.dump(pick, open(rows_path, "w"))
    if start:
        st.store.shared = torch.load(shared_path)
        log(f"resume at layer {start}")
    eps_layers, coder = {int(x) for x in a.eps_layers.split(",") if x}, None
    if eps_layers:
        import ceepuq_quant as tq
        coder = tq.CEEPUQCoder(**({"tables": a.tables} if a.tables else {}))
        log(f"eps(K) on layers {sorted(eps_layers)}, {a.eps_experts} experts each, tables {coder.tables}"
            f"{' (s256)' if coder.s256 else ''}")
    log(f"pass 0: rows {pick} of {a.cal}, {st.store.N:,} tokens, layers {start}-{hi}, checkpoint {a.ckpt}")
    for l in range(start, hi + 1):
        t0 = time.time()
        blk = m.load_block(l)
        stats = run_layer(a, m, st, l, blk, log, coder if l in eps_layers else None)
        stats["rows"] = pick
        stats["seconds"]["total"] = round(time.time() - t0, 1)
        with open(os.path.join(a.out, f"layer_{l:02d}.json"), "w") as f:
            json.dump(stats, f)
        torch.save(st.store.shared, shared_path + ".tmp")
        os.replace(shared_path + ".tmp", shared_path)
        p = os.path.join(a.work, f"stream_after_{l - 1:02d}")
        if os.path.exists(p):
            os.remove(p)
        open(os.path.join(a.work, f"stream_after_{l:02d}"), "w").close()
        c = sorted(stats["count"])
        log(f"layer {l:2d}: experts used {sum(1 for x in c if x)}/{len(c)}, count min {c[0]} median {c[len(c) // 2]} max "
            f"{c[-1]}, top-20 share {sum(c[-20:]) / max(sum(c), 1):.3f}"
            + (f", check {stats['check_rel']:.2e}" if a.check else "") + f", seconds {stats['seconds']}")
        del blk
        torch.cuda.empty_cache()
    if a.record_tiles and TILES:
        os.makedirs(a.record_tiles, exist_ok=True)
        for K, v in TILES.items():
            x = torch.cat(v)
            torch.save(x, os.path.join(a.record_tiles, f"tiles_K{K}.pt"))
            xf = x.float()
            log(f"recorded K={K}: {x.size(0)} tiles, rms {xf.square().mean().sqrt():.4f}, kurtosis "
                f"{(xf ** 4).mean() / (xf ** 2).mean() ** 2:.3f}")
    log("DONE")


if __name__ == "__main__":
    main()
