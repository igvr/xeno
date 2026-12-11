"""Pass 1 of the V4.1 expert recipe (docs/RECIPE.md): sequential CEEPUQ quantization of the routed experts, layer by layer,
each layer calibrated on the stream through the already-quantized layers before it (exllamav3's convert loop).

Per layer l:
  1. capture: block l's attention half (native) for every calibration sequence -> MoE input x [N, 5120] (host RAM)
     and the routing (top-6 indices, weights) of every token.
  2. per expert e (batches of experts at one K, the plan's), from the tokens routed to e:
       H_gu = sum w (g x)(g x)^T + tau mean(g^2) H_all / N         (routing-weighted, all-token prior; sudoingX p4_pass1)
       H_d  = sum w a a^T, a = g silu(gate) up of the native expert (+ tau x the same from 1024 sampled tokens)
     --prior-temp T > 0 (MACaQ's SoftCoverage idea, arXiv 2611.10649): both priors from the --prior-rows sample,
     each token weighted by the soft chance pi that the router picks e, sigmoid((s_e + bias_e - theta) / (T m)) with
     theta between the k-th and (k+1)-th biased scores and m the layer's median |margin|, and by the routing weight
     g_e it would get (squared): H_gu prior = tau sum pi g^2 x x^T / sum pi, H_d prior = tau_d sum pi (g a)(g a)^T /
     sum pi. T -> inf: the all-token priors above (g^2 -> mean g^2); T -> 0: the sample's own routed tokens.
     w = --sink-w (ceepuq_quant.SINK_WEIGHT, 256) at each sequence's first token (the attention sink), 1 elsewhere; H_all
     is weighted the same way
     then ceepuq_quant.quantize_group in the engine's basis (ceepuq_quant.py header): the layer's procedural sign vectors
     s_h (hidden) / s_i (intermediate) from --seed, w1 and w3 share H_gu (one LDL), w2 takes H_d; the quantized
     expert (as the engine computes it: decoded from the stored bytes and fp16 scales) is run on its routed tokens and
     accumulated into Y [N, 5120] fp32, its error against the native expert (reference fp8-activation numerics)
     recorded.
  3. advance: block l again for every sequence with the MoE output = Y + the native shared expert -> layer l+1's stream.
Outputs per layer: <out>/layer_XX.safetensors (layers.l.ffn.experts.e.{w1,w3,w2}.{trellis,rs,cs}) and layer_XX.json
(convention, basis seed, shapes, tables + their FNV-1a 64, K per expert, proxy / refit errors, routed-output errors,
timings). Resumable at layer granularity (--resume). Engine layer files: xeno-ceepuq-import --recipe <out> --tables
<the same tables> --out <ceepuq dir> (byte copies into L<l>.ceepuq records).

  python recipe/pass1.py --ckpt <checkpoint> --cal <calibration rows> --plan <allocate.py plan> --out <pass-1 dir>
                         --work <scratch dir> [--layers 0-39] [--resume] [--seed N]   (docs/RECIPE.md: the A1 run)
"""
import argparse, json, os, sys, time
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stream41 as S
import ceepuq_quant as tq

D, I, E, TOPK = 5120, 2304, 384, 6


class Layer:
    def __init__(self, a, m, st, coder, plan, l, log):
        self.a, self.m, self.st, self.coder, self.l, self.log = a, m, st, coder, l, log
        # the plan's character per expert: K = 2, 3, 4, or exact — 'g' (MXFP4 in the pack's gpu.bin) or 'x' (F4I in the
        # pack's node segments: 4.003 bit/w, the checkpoint's own weights): no CEEPUQ record (K 0 in the layer json;
        # xeno-ceepuq-import writes none), the stream takes its native output
        # 't': per-region rates (allocate.py): K -1, the plan's kmaps, the expert's P_e from the plan's rows dir
        self.ks = [0 if c in "gx" else -1 if c == "t" else int(c) for c in plan["layers"][str(l)]]
        assert len(self.ks) == E and all(k in (0, 2, 3, 4, -1) for k in self.ks)
        self.kmaps, self.perm = {}, None
        if -1 in self.ks:
            from safetensors.torch import load_file as _lf
            self.kmaps = plan["kmaps"][str(l)]
            self.perm = _lf(os.path.join(plan["rows"], f"layer_{l:02d}.rows.safetensors"))["perm"]
            assert all(str(e) in self.kmaps for e in range(E) if self.ks[e] == -1), f"layer {l}: a 't' without kmaps"

    @torch.inference_mode()
    def capture(self, blk):
        st, m = self.st, self.m
        self.gate = blk.ffn.gate                                         # --prior-temp: soft routing of the sample
        self.slots_before = [dict(d) for d in st.store.shared]          # what block l reads (advance re-runs it)
        N = st.store.N
        self.x = torch.empty(N, D, dtype=torch.bfloat16, device="cpu", pin_memory=True)
        self.w = torch.empty(N, TOPK, dtype=torch.float32, device=m.device)
        self.idx = torch.empty(N, TOPK, dtype=torch.long, device=m.device)
        self.H_all = torch.zeros(D, D, dtype=torch.float32, device=m.device)
        self.tw = tq.sink_row_weights(st.store.off, N, self.a.sink_w, m.device)   # sqrt Hessian weight per token
        for i in range(len(st.seqs)):
            a, b = int(st.store.off[i]), int(st.store.off[i + 1])
            x, _ = st.phase_a(blk, self.l, i, save_shared=True)
            w, idx = blk.ffn.gate(x, None)
            self.w[a:b], self.idx[a:b] = w.float(), idx
            xf = x.float() * self.tw[a:b, None]
            self.H_all.addmm_(xf.t(), xf)
            self.x[a:b].copy_(x, non_blocking=True)
        torch.cuda.synchronize()
        self.N = N
        self.mean_g2 = self.w.square().mean().item()
        g = torch.Generator(device="cpu").manual_seed(1000 + self.l)
        self.samp = torch.randperm(N, generator=g, device="cpu")[:self.a.prior_rows]

    def rows(self, tok):
        return self.x[tok.cpu()].to(self.m.device, non_blocking=True)

    @torch.inference_mode()
    def route_prior(self, e, xs):
        """--prior-temp: (pi [P], g [P]) for expert e over the prior sample xs = rows(samp): the soft chance that the
        router picks e and the routing weight it would get then (Gate.forward's numerics; if e is not in the top k it
        takes the k-th's place in the normalisation). Per-layer scores cached per sample."""
        G, c = self.gate, getattr(self, "_route", None)
        if c is None or c[0] is not self.samp:
            s = xs @ G.weight.float().t() / G.gate_temp
            s = s.softmax(-1) if G.score_func == "softmax" else s.sigmoid() if G.score_func == "sigmoid" \
                else F.softplus(s).sqrt()
            b = s + G.bias.float()
            top = b.topk(G.topk + 1, dim=-1)
            margin = b - 0.5 * (top.values[:, G.topk - 1] + top.values[:, G.topk])[:, None]
            sel = top.indices[:, :G.topk]
            ssum = s.gather(1, sel).sum(-1)
            skth = s.gather(1, sel[:, -1:]).squeeze(1)
            mscale = margin.abs().flatten()[::7].median().item()            # a strided subset: median of 12.6 M
            c = self._route = (self.samp, s, margin, ssum, skth, mscale)
        _, s, margin, ssum, skth, mscale = c
        m_e, s_e = margin[:, e], s[:, e]
        pi = torch.sigmoid(m_e / (self.a.prior_temp * mscale))
        g = s_e
        if G.norm_topk_prob and G.topk > 1:
            g = s_e / (torch.where(m_e > 0, ssum, ssum - skth + s_e) + 1e-20)
        return pi, g * G.route_scale

    @torch.inference_mode()
    def expert_stats(self, e, W1, W3, W2):
        """H_gu, H_d (summed, with the all-token prior), their row count, the routed tokens and weights."""
        a, m, lim = self.a, self.m, self.m.limit
        tok, slot = torch.where(self.idx == e)
        n_e = tok.numel()
        H_gu = torch.zeros(D, D, dtype=torch.float32, device=m.device)
        H_d = torch.zeros(I, I, dtype=torch.float32, device=m.device)
        for c in range(0, n_e, a.chunk):
            t, s = tok[c:c + a.chunk], slot[c:c + a.chunk]
            x, g = self.rows(t).float(), self.w[t, s]
            gw = (g * self.tw[t])[:, None]
            xg = x * gw
            H_gu.addmm_(xg.t(), xg)
            gate = x @ W1.t()
            up = x @ W3.t()
            act = (F.silu(gate.clamp(max=lim)) * up.clamp(-lim, lim) * g[:, None]).to(torch.bfloat16).float()
            act *= self.tw[t, None]
            H_d.addmm_(act.t(), act)
        xs = self.rows(self.samp).float()
        tau_d = a.tau_d or a.tau                                            # --tau-d: the down prior's own weight
        if a.prior_temp > 0:
            pi, g = self.route_prior(e, xs)
            r = (pi / pi.sum().clamp_min(1e-30)).sqrt()
            xw = xs * (r * g * self.tw[self.samp.to(m.device)])[:, None]
            H_gu.addmm_(xw.t(), xw, alpha=a.tau)
            del xw
            ap = (F.silu((xs @ W1.t()).clamp(max=lim)) * (xs @ W3.t()).clamp(-lim, lim) * g[:, None]
                  ).to(torch.bfloat16).float() * r[:, None]
            H_d.addmm_(ap.t(), ap, alpha=tau_d)
        else:
            H_gu.add_(self.H_all, alpha=a.tau * self.mean_g2 / self.N)
            gs = self.mean_g2 ** 0.5
            ap = (F.silu((xs @ W1.t()).clamp(max=lim)) * (xs @ W3.t()).clamp(-lim, lim) * gs).to(torch.bfloat16).float()
            H_d.addmm_(ap.t(), ap, alpha=tau_d / xs.size(0))
        return H_gu, H_d, n_e + a.tau, tok, slot

    @torch.inference_mode()
    def quantize(self):
        a, m, l, coder = self.a, self.m, self.l, self.coder
        Y = torch.zeros(self.N, D, dtype=torch.float32, device="cpu")
        basis = tq.LayerBasis(a.seed, l, D, I, device=m.device)
        tensors, meta = {}, tq.layer_meta(l, coder, a.seed, D, I, E)
        t_h = t_q = t_y = 0.0
        order = sorted(range(E), key=lambda e: (self.ks[e], e))
        batches = []
        for K in sorted(set(self.ks) - {0}):                                # -1 (per-region rates) first
            es = [e for e in order if self.ks[e] == K]
            batches += [(K, es[i:i + a.batch]) for i in range(0, len(es), a.batch)]
        err_tot = en_tot = 0.0
        # the layer's experts in host RAM, one read (7.4 GB): a shard holds every scale before every weight, so any
        # subset of experts spans the whole file (stream41.Checkpoint.get_many merges ranges closer than 64 MB) and a
        # read per batch re-reads it 48 times — 24 min per layer over NFS
        experts = m.load_experts(l)
        # --reuse: an expert whose K equals its K in the earlier pass-1 output keeps that record byte for byte (encoded
        # on the earlier stream: the stream differs only by the experts re-encoded in the layers before); it is decoded
        # (ceepuq_quant.decode_stored, the engine's numerics) to compute its output for Y and its error on this stream
        reused = set()
        if a.reuse:
            assert -1 not in self.ks, "--reuse does not take per-region-rate experts"
            om = json.load(open(os.path.join(a.reuse, f"layer_{l:02d}.json")))
            for key in ("convention", "seed", "D", "I", "E", "tables_fnv1a64", "s256"):
                assert om[key] == meta[key], f"--reuse layer {l}: {key} {om[key]!r} != {meta[key]!r}"
            reused = {e for e in range(E) if self.ks[e] and om["K"].get(str(e)) == self.ks[e]}
            batches = [(K, es2) for K, es2 in
                       ((K, [e for e in es if e not in reused]) for K, es in batches) if es2]
        if reused:
            # one sequential read of the old layer file (2.8 GB; per-tensor reads over NFS were ~0.4 s per expert), the
            # records decoded on a thread pool ahead of the GPU forward (ceepuq_decode_tiles is single-threaded, ~0.6 s per
            # matrix; ctypes releases the GIL): 793 s for layer 0 before, of it ~600 s in this loop. Same calls as
            # ceepuq_quant.decode_stored, in the same order per matrix.
            import concurrent.futures as cf
            old = load_file(os.path.join(a.reuse, f"layer_{l:02d}.safetensors"))

            def dec(e):
                K, out = self.ks[e], []
                for p in ("w1", "w3", "w2"):
                    k = f"layers.{l}.ffn.experts.{e}.{p}."
                    tr, rs, cs = old[k + "trellis"], old[k + "rs"], old[k + "cs"]
                    tn, tk = tr.shape[:2]
                    codes = coder.decode_codes(tr.transpose(0, 1).contiguous(), K, tq.ring_of(coder, K, tn)).transpose(0, 1)
                    codes = codes.reshape(tn, tk, 16, 16).permute(1, 2, 0, 3).reshape(tk * 16, tn * 16)
                    out.append((p, tq.engine_rot(codes, coder.scale[K], rs, cs)))
                return out

            order_r = sorted(reused)
            win = int(os.environ.get("REUSE_WINDOW", "24"))
            with cf.ThreadPoolExecutor(int(os.environ.get("REUSE_THREADS", "24"))) as ex:
                futs = {e: ex.submit(dec, e) for e in order_r[:win]}
                for i, e in enumerate(order_r):
                    if i + win < len(order_r):
                        futs[order_r[i + win]] = ex.submit(dec, order_r[i + win])
                    rot = futs.pop(e).result()
                    K = self.ks[e]
                    W1, W3, W2 = m.expert_weights(experts, e)
                    Wq = []
                    for p, Wr in rot:
                        k = f"layers.{l}.ffn.experts.{e}.{p}."
                        for t in ("trellis", "rs", "cs"):
                            tensors[k + t] = old[k + t]
                        Wq.append(tq.unrotate(Wr.to(m.device), *(v.to(m.device) for v in basis.signs(p)))
                                  .t().to(torch.bfloat16))
                    del rot
                    Wn = (W1.to(torch.bfloat16), W3.to(torch.bfloat16), W2.to(torch.bfloat16))
                    tok, slot = torch.where(self.idx == e)
                    err = en = 0.0
                    for c in range(0, tok.numel(), a.chunk):
                        t, s = tok[c:c + a.chunk], slot[c:c + a.chunk]
                        x, g = self.rows(t), self.w[t, s]
                        yq = S.expert_forward(x, g, *Wq, m.limit, fp8_act=False)
                        yn = S.expert_forward(x, g, *Wn, m.limit, fp8_act=True)
                        err += (yq - yn).square().sum().item()
                        en += yn.square().sum().item()
                        Y.index_add_(0, t.cpu(), yq.cpu())
                    err_tot += err
                    en_tot += en
                    meta["K"][e] = K
                    meta["experts"][e] = {**om["experts"][str(e)], "n": tok.numel(),
                                          "rel_err": (err / max(en, 1e-30)) ** 0.5, "reused": True}
                    del Wq, Wn, W1, W3, W2
            del old
            self.log(f"  layer {l:2d}: {len(reused)} records reused from {a.reuse}, "
                     f"{sum(len(es) for _, es in batches)} experts to encode")
        for e in (e for e in order if self.ks[e] == 0):                     # exact experts: native output, no record
            Wn = m.expert_weights(experts, e, torch.bfloat16)
            tok, slot = torch.where(self.idx == e)
            for c in range(0, tok.numel(), a.chunk):
                t, s = tok[c:c + a.chunk], slot[c:c + a.chunk]
                Y.index_add_(0, t.cpu(), S.expert_forward(self.rows(t), self.w[t, s], *Wn, m.limit, fp8_act=True).cpu())
            meta["K"][e] = 0
            meta["experts"][e] = {"n": tok.numel(), "exact": True}
        for bi, (K, es) in enumerate(batches):
            t0 = time.time()
            nat, st, kms = {}, {}, []
            for e in es:
                W1, W3, W2 = m.expert_weights(experts, e)
                if K < 0:                                                   # the expert in its P_e order
                    pe = self.perm[e].long().to(W1.device)
                    W1, W3, W2 = W1[pe].contiguous(), W3[pe].contiguous(), W2[:, pe].contiguous()
                    k1, k3, kd = self.kmaps[str(e)]
                    kms.append((torch.tensor(k1, dtype=torch.uint8).view(-1, 1).repeat(1, D // tq.HAD),
                                torch.tensor(k3, dtype=torch.uint8).view(-1, 1).repeat(1, D // tq.HAD),
                                torch.full((D // tq.HAD, I // tq.HAD), kd, dtype=torch.uint8)))
                nat[e] = (W1, W3, W2)
                st[e] = self.expert_stats(e, W1, W3, W2)                    # H_d in the same order as W1 / W3 rows
            t1 = time.time()
            t_h += t1 - t0
            hess = [st[e][:3] for e in es]
            for e in es:
                st[e] = st[e][3:]                                           # keep (tok, slot); the Hessians: hess
            if K < 0:
                res = tq.quantize_experts_kmap(coder, basis, [nat[e] for e in es], hess, kms)
            else:
                res = tq.quantize_experts(coder, basis, K, [nat[e] for e in es], hess)
            del hess
            t2 = time.time()
            t_q += t2 - t1
            for j, e in enumerate(es):
                q1, q3, q2 = res[j]
                if K < 0:
                    tensors.update(tq.expert_tensors_kmap(l, e, res[j], self.perm[e]))
                else:
                    tensors.update(tq.expert_tensors(l, e, res[j]))
                tok, slot = st[e]
                err = en = 0.0
                Wq = (q1["Wq"].t().to(torch.bfloat16), q3["Wq"].t().to(torch.bfloat16), q2["Wq"].t().to(torch.bfloat16))
                Wn = tuple(w.to(torch.bfloat16) for w in nat[e])               # (P_e order for K -1: same function)
                for c in range(0, tok.numel(), a.chunk):
                    t, s = tok[c:c + a.chunk], slot[c:c + a.chunk]
                    x, g = self.rows(t), self.w[t, s]
                    yq = S.expert_forward(x, g, *Wq, m.limit, fp8_act=False)
                    yn = S.expert_forward(x, g, *Wn, m.limit, fp8_act=True)
                    err += (yq - yn).square().sum().item()
                    en += yn.square().sum().item()
                    Y.index_add_(0, t.cpu(), yq.cpu())
                err_tot += err
                en_tot += en
                meta["K"][e] = K
                meta["experts"][e] = {"n": tok.numel(), "rel_err": (err / max(en, 1e-30)) ** 0.5,
                                      **({"bits": [tq.kmap_bits(x["kmap"]) for x in (q1, q3, q2)]} if K < 0 else {}),
                                      **{p: {"proxy": r["proxy"], "refit": [r["err_before"], r["err_after"]],
                                             "g": r["g"]}
                                         for p, r in (("w1", q1), ("w3", q3), ("w2", q2))}}
            del res, nat, st
            t_y += time.time() - t2
            if bi % 8 == 7 or bi == len(batches) - 1:
                self.log(f"  layer {l:2d}: batch {bi + 1}/{len(batches)} (K={K}), {len(meta['K'])} experts, "
                         f"routed-output rel err {(err_tot / max(en_tot, 1e-30)) ** 0.5:.4f}, "
                         f"hess {t_h:.0f}s quant {t_q:.0f}s fwd {t_y:.0f}s")
        del experts
        meta.update(tokens=self.N, tau=a.tau, tau_d=a.tau_d or a.tau, prior_rows=a.prior_rows, prior_temp=a.prior_temp,
                    sigma_reg=tq.SIGMA_REG, routed_rel_err=(err_tot / max(en_tot, 1e-30)) ** 0.5,
                    reused_from=a.reuse or None, reused=len(reused),
                    seconds={"hessians": round(t_h, 1), "quantize": round(t_q, 1), "forward": round(t_y, 1)})
        return Y, tensors, meta

    @torch.inference_mode()
    def advance(self, blk, Y):
        st = self.st
        after, st.store.shared = st.store.shared, self.slots_before
        for i in range(len(st.seqs)):
            a, b = int(st.store.off[i]), int(st.store.off[i + 1])
            x, pend = st.phase_a(blk, self.l, i, save_shared=False)
            if i == 0:
                assert torch.equal(x.cpu(), self.x[a:b]), "phase A is not deterministic"
            y = (Y[a:b].to(self.m.device) + blk.ffn.shared_experts(x).float()).to(torch.bfloat16)
            st.phase_c(blk, i, y, pend)
        st.store.shared = after
        st.store.swap()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cal", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--row-stats", default="", help="pass 0's --row-stats directory (P_e of the per-region-rate experts; "
                                               "default: the plan's \"rows\")")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--layers", default="0-39")
    ap.add_argument("--rows", type=int, default=0)
    ap.add_argument("--tau", type=float, default=512.0)
    ap.add_argument("--tau-d", type=float, default=0.0,
                    help="weight of the down projection's all-token prior in tokens (0: --tau). "
                         "docs/RECIPE.md: held-out error, not the calibration tokens' own, picks tau / tau-d / prior-rows")
    ap.add_argument("--prior-rows", type=int, default=1024,
                    help="sampled tokens behind the down projection's prior (a 1024-token sample cannot span its 2304 "
                         "inputs: held-out K3 error 0.0255 -> 0.0200 at 16384, layer 2)")
    ap.add_argument("--prior-temp", type=float, default=0.0,
                    help="soft-routing priors from the --prior-rows sample at this temperature (x the layer's median "
                         "router margin); 0: the all-token priors.")
    ap.add_argument("--sigma-reg", type=float, default=tq.SIGMA_REG,
                    help="diagonal damping x mean diag H (ceepuq_quant.SIGMA_REG; MACaQ uses 1.0)")
    ap.add_argument("--sink-w", type=float, default=tq.SINK_WEIGHT,
                    help="Hessian weight of each sequence's first token (the attention sink; 1 = unweighted)")
    ap.add_argument("--batch", type=int, default=8, help="experts per quantize_group call")
    ap.add_argument("--chunk", type=int, default=16384, help="routed tokens per GEMM chunk")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--reuse", default="",
                    help="an earlier pass-1 output dir (same seed / tables): experts whose K is unchanged keep its records")
    ap.add_argument("--tables", default="", help="CEEPUQ tables file (default: ceepuq_quant's; s256 tables: ceepuq.h)")
    ap.add_argument("--seed", type=lambda v: int(v, 0), default=tq.BASIS_SEED,
                    help="basis seed of the layers' sign vectors (ceepuq::basis_signs; the layer files' LayerHeader seed)")
    a = ap.parse_args()
    tq.SIGMA_REG = a.sigma_reg
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "pass1.log"), "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    d = load_file(a.cal)
    t, o = d["tokens"].tolist(), d["offsets"].tolist()
    seqs = [t[o[i]:o[i + 1]] for i in range(len(o) - 1)]
    if a.rows:
        seqs = seqs[:a.rows]
    plan = json.load(open(a.plan))
    if a.row_stats:
        plan["rows"] = a.row_stats
    assert plan.get("rows") or all(c in "234xg" for s in plan["layers"].values() for c in s), \
        "--row-stats: the plan has per-region-rate experts ('t') and names no pass-0 directory for their P_e"
    lo, hi = (int(x) for x in a.layers.split("-"))
    torch.set_default_dtype(torch.bfloat16)
    m = S.Model41(a.ckpt, max(len(s) for s in seqs))
    start = 0
    shared_path = os.path.join(a.work, "shared.pt")
    if a.resume:
        done = [l for l in range(m.n_layers) if os.path.exists(os.path.join(a.out, f"layer_{l:02d}.json"))
                and os.path.exists(os.path.join(a.work, f"stream_after_{l:02d}"))]
        start = max(done) + 1 if done else 0
    st = S.Streamer(m, seqs, a.work, resume_layer=start if start else None)
    if start:
        st.store.shared = torch.load(shared_path)
        log(f"resume at layer {start}")
    coder = tq.CEEPUQCoder(**({"tables": a.tables} if a.tables else {}))
    log(f"tables {coder.tables}{' (s256)' if coder.s256 else ''}")
    log(f"pass 1: {len(seqs)} sequences, {st.store.N:,} tokens, layers {max(lo, start)}-{hi}, plan {a.plan}, "
        f"tau {a.tau}, sink weight {a.sink_w}" + (f", prior temp {a.prior_temp}" if a.prior_temp else "")
        + (f", sigma_reg {a.sigma_reg}" if a.sigma_reg != 0.025 else ""))
    for l in range(start, hi + 1):
        t0 = time.time()
        blk = m.load_block(l)
        L = Layer(a, m, st, coder, plan, l, log)
        if l < lo:
            raise SystemExit("layers before --layers need a pass-1 stream (run from 0 or --resume)")
        L.capture(blk)
        t1 = time.time()
        Y, tensors, meta = L.quantize()
        t2 = time.time()
        L.advance(blk, Y)
        t3 = time.time()
        meta["seconds"].update(capture=round(t1 - t0, 1), advance=round(t3 - t2, 1), total=round(t3 - t0, 1))
        path = os.path.join(a.out, f"layer_{l:02d}.safetensors")
        save_file(tensors, path + ".tmp")
        os.replace(path + ".tmp", path)
        with open(os.path.join(a.out, f"layer_{l:02d}.json"), "w") as f:
            json.dump(meta, f)
        torch.save(st.store.shared, shared_path + ".tmp")
        os.replace(shared_path + ".tmp", shared_path)
        for old in (f"stream_after_{l - 1:02d}",):
            p = os.path.join(a.work, old)
            if os.path.exists(p):
                os.remove(p)
        open(os.path.join(a.work, f"stream_after_{l:02d}"), "w").close()
        log(f"layer {l:2d}: routed-output rel err {meta['routed_rel_err']:.4f}, seconds {meta['seconds']}")
        del blk, L, Y, tensors
        torch.cuda.empty_cache()
    log("DONE")


if __name__ == "__main__":
    main()
