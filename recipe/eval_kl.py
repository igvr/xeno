"""KL of a CEEPUQ-quantized DeepSeek-V4.1-Flash (routed experts swapped, everything else native) against the native
model, both streamed layer by layer in one process (each block loaded once, two residual streams).

  python recipe/eval_kl.py --ckpt <checkpoint> --data eval.safetensors --work DIR [--quant PACK[,PACK2...]]
       [--layers 0-39 (layers whose experts are swapped)] [--rows 8]
Without --quant: native only (NLL / perplexity of the reference implementation, a sanity check).
Output: mean KL(native || quant) over all predicted positions, p99, top-1 agreement, NLL of both.
Several packs (comma-separated, 13 Nov): one quant stream each beside the one native stream (each block and each
layer's native experts loaded once); results under "packs" in input order, plus each pack's per-position KL
(kl_positions_<i>.pt) for paired comparisons."""
import argparse, concurrent.futures as cf, json, math, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stream41 as S
from safetensors.torch import load as st_load, load_file

GROUP_TOKENS = 16384                                             # tokens per MoE call
SCORE_ROWS = 2048                                                # positions per block of final logits
PREFETCH = int(os.environ.get("EVAL_PREFETCH", "48"))            # CEEPUQ experts decoding ahead
pool = cf.ThreadPoolExecutor(int(os.environ.get("EVAL_DECODE_THREADS", "32")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True, help="safetensors: tokens [T] int64, offsets [R+1]")
    ap.add_argument("--work", required=True)
    ap.add_argument("--quant", default="")
    ap.add_argument("--layers", default="0-39")
    ap.add_argument("--rows", type=int, default=0)
    ap.add_argument("--n-layers", type=int, default=0, help="debug: stop after this many layers")
    ap.add_argument("--score-from", type=int, default=0,
                    help="score predictions from this position on (llama-perplexity: ctx/2); per-position records saved")
    a = ap.parse_args()
    # torch's default intra-op pool (224 threads here) turns every small host op into ~100 ms of fan-out (14 Nov:
    # a 2 ms trellis transpose took 104 ms); the heavy work is on the GPU and in the decode pool
    torch.set_num_threads(int(os.environ.get("EVAL_TORCH_THREADS", "16")))
    d = load_file(a.data)
    t, o = d["tokens"].tolist(), d["offsets"].tolist()
    seqs = [t[o[i]:o[i + 1]] for i in range(len(o) - 1)]
    if a.rows:
        seqs = seqs[:a.rows]
    lo, hi = (int(x) for x in a.layers.split("-"))
    torch.set_default_dtype(torch.bfloat16)
    m = S.Model41(a.ckpt, max(len(s) for s in seqs))
    nat = S.Streamer(m, seqs, os.path.join(a.work, "native"))
    quants = [x for x in a.quant.split(",") if x]
    qs = [S.Streamer(m, seqs, os.path.join(a.work, "quant" if len(quants) == 1 else f"quant{j}"))
          for j in range(len(quants))]
    coders = []
    if quants:
        import ceepuq_quant as tq
        lo0 = int(a.layers.split("-")[0])
        for qp in quants:
            # the tables the pass-1 layers were encoded with (their metadata names them; ceepuq_quant.layer_tables)
            meta0 = json.load(open(os.path.join(qp, f"layer_{lo0:02d}.json")))
            tpath = tq.layer_tables(meta0)
            coders.append(tq.CEEPUQCoder(tables=tpath))
            print(f"{qp}: tables {tpath}{' (s256)' if coders[-1].s256 else ''}", flush=True)
    L = a.n_layers or m.n_layers
    # 14 Nov: the checkpoint and the quant records live on NFS (2.5 GbE); a reader thread pulls layer l + 1's shards
    # and records into the page cache while layer l computes (Engram tables excluded: their rows come by pread)
    wmap = json.load(open(os.path.join(a.ckpt, "model.safetensors.index.json")))["weight_map"]

    def layer_files(l):
        fs = sorted({os.path.join(a.ckpt, f) for k, f in wmap.items()
                     if k.startswith(f"layers.{l}.") and ".engram.embed." not in k})
        fs = [f for f in fs if os.path.getsize(f) < (16 << 30)]   # the 101 GB Engram shards: their few small tensors
        #                                                             are read by the loader itself
        return fs + [os.path.join(qp, f"layer_{l:02d}.safetensors") for qp in quants]

    def warm(paths):
        buf = bytearray(16 << 20)
        for f in paths:
            with open(f, "rb", buffering=0) as fh:
                while fh.readinto(buf):
                    pass
    reader = cf.ThreadPoolExecutor(1)
    warming = reader.submit(warm, layer_files(0))
    for l in range(L):
        t0 = time.time()
        warming.result()
        if l + 1 < L:
            warming = reader.submit(warm, layer_files(l + 1))
        blk = m.load_block(l)
        experts = m.load_experts(l)
        cache = {}

        def native_w(e):
            return m.expert_weights(experts, e, torch.bfloat16)

        def quant_w(qp, coder):
            # one sequential read into RAM: load_file's tensors are an mmap of the NFS file, and the decode pool's
            # page faults on it are random 4 KiB NFS reads (14 Nov: the link fell to 2 MB/s)
            with open(os.path.join(qp, f"layer_{l:02d}.safetensors"), "rb") as fh:
                pack = st_load(fh.read())
            meta = json.load(open(os.path.join(qp, f"layer_{l:02d}.json")))
            if meta.get("convention") != tq.CONVENTION:
                raise SystemExit(f"layer {l}: pass-1 convention {meta.get('convention')!r}, not {tq.CONVENTION!r}")
            basis = tq.LayerBasis(int(meta["seed"], 16), l, meta["D"], meta["I"])

            # 14 Nov: the host half of the decode (C trellis decoder) runs ahead in a thread pool, the rest on the GPU
            # (ceepuq_quant.decode_raw_*: bit-identical to decode_stored, tests/decode_fast_check.py); moe_forward asks
            # for experts in ascending order, so the next PREFETCH CEEPUQ experts in that order are always in flight.
            ceepuq_e = sorted(int(e) for e, K in meta["K"].items() if K)
            futs, nxt, done = {}, [0], {}
            keep = len(qs[0].groups(GROUP_TOKENS)) > 1        # later token groups ask for every expert again

            Dm, Im = meta["D"], meta["I"]
            kn = {"w1": (Dm, Im), "w3": (Dm, Im), "w2": (Im, Dm)}             # (k, n) of each matrix

            def submit_upto(n):
                while nxt[0] < min(n, len(ceepuq_e)):
                    e = ceepuq_e[nxt[0]]
                    K = meta["K"][str(e)]
                    if K < 0:                                     # per-region rates (P_e order: the same function)
                        futs[e] = [pool.submit(tq.decode_kmap_codes, coder,
                                               pack[f"layers.{l}.ffn.experts.{e}.{p}.trellis"],
                                               pack[f"layers.{l}.ffn.experts.{e}.{p}.kmap"], *kn[p])
                                   for p in ("w1", "w3", "w2")]
                    else:
                        futs[e] = [pool.submit(tq.decode_raw_cpu, coder, pack[f"layers.{l}.ffn.experts.{e}.{p}.trellis"],
                                               K) for p in ("w1", "w3", "w2")]
                    nxt[0] += 1

            def qw(e):
                K = meta["K"][str(e)]
                if K == 0:                                        # exact expert (the plan's 'g' / 'x'), native numerics
                    return native_w(e) + (True,)
                if e in done:
                    return tuple(t.to(m.device, non_blocking=True) for t in done[e])
                if e not in futs:                                 # out of order: catch up to it
                    submit_upto(ceepuq_e.index(e) + 1)
                submit_upto(ceepuq_e.index(e) + 1 + PREFETCH)
                out = []
                for p, f in zip(("w1", "w3", "w2"), futs.pop(e)):
                    k = f"layers.{l}.ffn.experts.{e}.{p}."
                    if K < 0:
                        kk, nn = kn[p]
                        Kt, _ = tq.tile_k_map(pack[k + "kmap"].to(m.device), nn // 16, kk // 16)
                        W = tq.unrotate(tq.engine_rot_kmap(f.result().to(m.device), tq.tscale_map(coder, Kt),
                                                           pack[k + "rs"].to(m.device), pack[k + "cs"].to(m.device)),
                                        *(v.to(m.device) for v in basis.signs(p)))
                    else:
                        W = tq.decode_raw_finish(coder, f.result(), pack[k + "rs"], pack[k + "cs"], K, *basis.signs(p),
                                                 device=m.device)
                    out.append(W.t().to(torch.bfloat16))          # (k, n) -> (out, in)
                if keep:
                    done[e] = tuple(t.cpu() for t in out)
                return tuple(out)
            return qw
        swap = lo <= l <= hi
        runs = [(nat, native_w, True)] + [(st, quant_w(qp, cd) if swap else native_w, not swap)
                                          for st, qp, cd in zip(qs, quants, coders)]
        for st, wfn, fp8 in runs:
            for g in st.groups(GROUP_TOKENS):
                xs, pends = [], []
                for i in g:
                    x, pend = st.phase_a(blk, l, i, save_shared=True)
                    xs.append(x)
                    pends.append(pend)
                y = S.moe_forward(m, blk, torch.cat(xs), wfn, fp8)
                off = 0
                for i, pend in zip(g, pends):
                    n = len(seqs[i])
                    st.phase_c(blk, i, y[off:off + n], pend)
                    off += n
                del xs, pends, y
            st.store.swap()
        del blk, experts
        torch.cuda.empty_cache()
        print(f"layer {l:2d}: {time.time() - t0:.1f}s{' (experts swapped)' if qs and lo <= l <= hi else ''}",
              flush=True)
    norm_w = m.ckpt.get("norm.weight", m.device)
    head_w = m.ckpt.get("head.weight", m.device).float()
    nll_n = 0.0
    nq = len(qs)
    nll_q, kls, top1 = [0.0] * nq, [[] for _ in range(nq)], [0] * nq
    n_pos = 0
    rec = {k: [] for k in ["nll_native"] + [f"{p}{j}" for j in range(nq) for p in ("nll_quant", "same_top1_")]}
    for i, s in enumerate(seqs):
        f0 = a.score_from
        for c0 in range(f0, len(s) - 1, SCORE_ROWS):  # positions in blocks: [rows, vocab] fp32 logits per block
            c1 = min(c0 + SCORE_ROWS, len(s) - 1)
            tgt = torch.tensor(s[c0 + 1:c1 + 1], device=m.device)
            ln = torch.log_softmax(nat.final_logits(i, norm_w, head_w, c0, c1), -1)
            pn = -ln.gather(1, tgt[:, None])[:, 0]
            nll_n += pn.sum().item()
            rec["nll_native"].append(pn.cpu())
            for j, q in enumerate(qs):
                lq = torch.log_softmax(q.final_logits(i, norm_w, head_w, c0, c1), -1)
                pq = -lq.gather(1, tgt[:, None])[:, 0]
                nll_q[j] += pq.sum().item()
                kls[j].append((ln.exp() * (ln - lq)).sum(-1).cpu())
                same = ln.argmax(-1) == lq.argmax(-1)
                top1[j] += same.sum().item()
                rec[f"nll_quant{j}"].append(pq.cpu())
                rec[f"same_top1_{j}"].append(same.cpu())
        n_pos += len(s) - 1 - f0
    res = {"positions": n_pos, "nll_native": nll_n / n_pos, "ppl_native": math.exp(nll_n / n_pos)}
    packs = []
    for j in range(nq):
        k = torch.cat(kls[j])
        r = dict(pack=quants[j], kl_mean=k.mean().item(), kl_p99=k.quantile(0.99).item(), top1=top1[j] / n_pos,
                 nll_quant=nll_q[j] / n_pos, ppl_quant=math.exp(nll_q[j] / n_pos))
        packs.append(r)
        # paired comparisons between packs
        torch.save(k, os.path.join(a.work, "kl_positions.pt" if nq == 1 else f"kl_positions_{j}.pt"))
    if nq == 1:
        res.update({k: v for k, v in packs[0].items() if k != "pack"})
    elif nq:
        res["packs"] = packs
    rec["row_len"] = torch.tensor([len(x) - 1 - a.score_from for x in seqs])
    torch.save({k: torch.cat(v) if isinstance(v, list) else v for k, v in rec.items()},
               os.path.join(a.work, "positions.pt"))
    print(json.dumps(res, indent=1))
    with open(os.path.join(a.work, "result.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
