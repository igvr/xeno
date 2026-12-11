"""Pass-1-format CEEPUQ layers of the SYNTHETIC DSV4.1 checkpoint (tests/reference/dsv41_synth.py): the engine's CEEPUQ path validated
against the reference end to end (docs/RECIPE.md "Validation harness"). Same quantizer and file layout as pass1.py
(ceepuq_quant.quantize_experts / expert_tensors / layer_meta, engine basis, refit), but without pass 1's capture /
advance: the synthetic model is small enough that the stream does not matter for a functional check, so
  - the experts are the checkpoint's MXFP4 experts dequantised exactly (tests/reference/kernel.py dequant_fp4_weight);
  - the Hessians are synthetic (rms-normalised correlated Gaussians x the layer's ffn_norm
    weight; H_d from the native expert's own activations on them);
  - K per expert cycles 2 / 3 / 4 (e % 3: every engine decode path, 256-symbol rings and paired rings, in each layer);
  - the routed-token counts (layer_XX.json experts.e.n / tokens: xeno-plan --ceepuq --counts reads them) are the
    reference's real routing of the dumps (<ref>/prefill_route<l>.bin, decode<i>_route<l>.bin).
Then: xeno-ceepuq-import --recipe <out> --tables <tables> --out <ceepuq dir>, and tests/reference/dsv41_ref.py --ceepuq-recipe <out> dumps
the reference with these experts substituted (the natural weights the engine computes with, ceepuq_quant.decode_stored).

  python -I recipe/synth_ceepuq.py --ckpt data/ref/dsv41_syn1024/ckpt --ref data/ref/dsv41_syn1024/ref \
      --layers 3 --lib build/libceepuq_cpu.so --out data/ref/dsv41_syn1024/recipe3
on the dim-1024 variant (DSV41_SYN_DIM=1024): the default dim-512 checkpoint cannot carry CEEPUQ layers (the engine's CEEPUQ
down projection needs dim / 8 % 128 == 0, ceepuq_place.cpp).
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(HERE, "..", "tests", "reference"))
import ceepuq_quant as tq  # noqa: E402
import kernel  # noqa: E402  (the shim: dequant_fp4_weight)

from dsv41_ref import Ckpt  # noqa: E402


def counts(ref, l, E, n_active):
    """Routed-token count per expert of layer l over every call of the dumps (the reference's own routing)."""
    n, tok = np.zeros(E, np.int64), 0
    files = [f for f in os.listdir(ref) if f.endswith(f"_route{l}.bin")]
    assert files, f"{ref}: no *_route{l}.bin"
    for f in files:
        r = np.fromfile(os.path.join(ref, f), np.int32).reshape(-1, n_active)
        tok += r.shape[0]
        np.add.at(n, r.reshape(-1), 1)
    return n, tok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ref", required=True, help="the reference dumps (routing counts)")
    ap.add_argument("--layers", required=True, help="comma list of main layers")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lib", default=None, help="build/libceepuq_cpu.so or build/libceepuq_py.so; default $CEEPUQ_LIB")
    ap.add_argument("--tables", default=os.path.join(tq.HERE, "tables", "ceepuq_tables_v4.bin"))
    ap.add_argument("--seed", type=lambda v: int(v, 0), default=tq.BASIS_SEED)
    ap.add_argument("--tokens", type=int, default=4096, help="synthetic Hessian tokens")
    a = ap.parse_args()
    torch.manual_seed(0)
    coder = tq.CEEPUQCoder(tables=a.tables, lib=a.lib)
    ck = Ckpt(a.ckpt)
    cfg = json.load(open(os.path.join(a.ckpt, "inference", "config.json")))
    D, I, E, A = cfg["dim"], cfg["moe_inter_dim"], cfg["n_routed_experts"], cfg["n_activated_experts"]
    os.makedirs(a.out, exist_ok=True)
    for l in [int(x) for x in a.layers.split(",")]:
        t0 = time.time()
        basis = tq.LayerBasis(a.seed, l, D, I, device=coder.dev)
        meta, tensors = tq.layer_meta(l, coder, a.seed, D, I, E), {}
        g = torch.Generator().manual_seed(1000 + l)
        nw = ck.get(f"layers.{l}.ffn_norm.weight").float()
        X = torch.randn(a.tokens, D, generator=g) @ (torch.eye(D) + 0.2 * torch.randn(D, D, generator=g) / D ** 0.5)
        X = X / X.square().mean(-1, keepdim=True).sqrt() * nw
        n, tok = counts(a.ref, l, E, A)
        for K in (2, 3, 4):
            es = [e for e in range(E) if 2 + e % 3 == K]
            nat, hess = [], []
            for e in es:
                p = f"layers.{l}.ffn.experts.{e}."
                W = [kernel.dequant_fp4_weight(ck.get(p + w + ".weight").view(torch.float4_e2m1fn_x2),
                                               ck.get(p + w + ".scale")).float() for w in ("w1", "w3", "w2")]
                act = F.silu(X @ W[0].t()) * (X @ W[1].t())
                nat.append(tuple(w.to(coder.dev) for w in W))
                hess.append(((X.t() @ X).to(coder.dev), (act.t() @ act).to(coder.dev), float(a.tokens)))
            res = tq.quantize_experts(coder, basis, K, nat, hess)
            for e, r3, w3 in zip(es, res, nat):
                tensors.update(tq.expert_tensors(l, e, r3))
                meta["K"][e] = K
                rel = [((r["Wq"].t() - w).norm() / w.norm()).item() for r, w in zip(r3, w3)]
                meta["experts"][e] = {"n": int(n[e]), "proxy": [r["proxy"] for r in r3], "rel_w": rel}
            print(f"  layer {l} K={K}: {len(es)} experts, weight rel err "
                  f"{np.mean([meta['experts'][e]['rel_w'] for e in es]):.4f} ({time.time() - t0:.0f}s)", flush=True)
        meta.update(tokens=tok, hessian="synthetic", source=os.path.abspath(a.ckpt))
        save_file(tensors, os.path.join(a.out, f"layer_{l:02d}.safetensors"))
        json.dump(meta, open(os.path.join(a.out, f"layer_{l:02d}.json"), "w"))
        print(f"layer {l}: {E} experts in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
