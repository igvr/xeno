"""DeepSeek-V4.1-Flash reference dumps for tests/test_dsv41_ref.cpp.

The checkpoint's own inference/model.py (+ engram.py) on the pure-torch kernels of kernel.py (this directory), run
LAYER-MAJOR (one block resident at a time: the real checkpoint's 40 x 7 GB of experts never sit in RAM together) over
a fixed call schedule, and dumped per layer / per call.

  synthetic: writes a tiny checkpoint (dsv41_synth.py; kept when <root>/ckpt exists) and its engram_meta.bin, runs it,
  dumps to <root>/ref and checks the layer-major runner against Transformer.forward itself (bit-identical):
    python3 tests/reference/dsv41_ref.py --synthetic <root> --model <DeepSeek-V4.1-Flash dir>
  real checkpoint, first N layers (keep < 15 GB: one layer of experts + embed / head resident):
    python3 tests/reference/dsv41_ref.py --ckpt <dir> --layers 4 --prefill 300 --decode 4 --out <dumps dir>

--model / --ckpt: a DeepSeek-V4.1-Flash download; --synthetic reads only its small files (configs, tokenizer,
inference/{model.py, engram.py}). --inference DIR: model.py + engram.py from elsewhere (default <model or ckpt>/
inference). Needs torch (>= 2.8: float8_e8m0fnu, float4_e2m1fn_x2), numpy, sympy, transformers, safetensors.

Schedule (one sequence): prefill P tokens in ONE call (start_pos 0), then D single-token decode calls at P .. P+D-1
(teacher-forced: the next token of the token list; default dsv41_syn_tokens.json, a public-domain text row whose
n-grams repeat like real text, which the Engram row dedup / cache sees). The reference cannot run a chunk at
start_pos > 0 (Compressor / _window_kv / Indexer treat start_pos > 0 as one token), so the engine's chunked prefills
and multi-token verify calls are checked against these same dumps. DSpark (forward_spec): seeded with the main hidden
of positions [0, P) at start_pos 0, then one draft block per decode position P+j from the token the main model's
greedy logits give there (temperature 0), the loop of model.py __main__.

Reference semantics (switches, recorded in meta.json):
  * index keys: an index-key owner (kv source) always publishes ITS OWN k_cache to shared_attn.index_k (patched in
    when the given model.py publishes it only when a compression group completes, which is a bug; --mutant
    stale-index-k keeps the bug, literal runner only: layer-major cannot see the future layers' caches).
  * --o-act-quant 0|1: fp8 act-quant (32-blocks, ue8m0) of the attention output o before wo_a, in Attention and
    DSparkAttention. Default 1 = the released model.py (the engine's model too). One patch line either way.
  * precise (default): torch default dtype fp32 and every bf16 parameter widened to fp32 (exact), so the reference
    keeps fp32 activations like the engine; the model's own quantisation points stay (fp8 act-quant of linear inputs
    and window KV, fp4 simulation of compressed KV (16 / e4m3) and index K / q (32 / e8m0), bf16 attention
    probabilities, bf16 Engram rows). --bf16 runs it as DeepSeek does on GPU (bf16 default dtype): the noise scale
    between two valid implementations.
  * --ceepuq-recipe DIR: the routed experts of the layers with an encoded CEEPUQ layer in DIR (layer_XX.safetensors +
    .json) replaced by the natural fp32 weights their stored records decode to (what the engine's CEEPUQ records
    hold, bit for bit in the rotated basis); they run as plain fp32 linears (no act-quant). Pairs with test_dsv41_ref
    --ceepuq <the layer files> --ceepuq-tables <their tables>. Needs the CEEPUQ encoder's Python module ceepuq_quant
    (recipe/, or --ceepuq-py DIR) and its coder library (--ceepuq-lib / $CEEPUQ_LIB, default build/libceepuq_py.so).
  * calibration variants (tolerances of test_dsv41_ref, compared with test_dsv41_ref --dumps): --numerics engine (the
    engine's activation numerics: bf16 inputs to FP8 linears, int8 per 32 to MXFP4 experts), --perturb EPS (relative
    noise per layer), --mutant (deliberately wrong models), --spec-from DIR (the drafter fed another dump's main
    hidden rows / draft tokens, as the C++ test feeds it).

Dumps (<out>/, little-endian f32 unless noted; t = tokens of the call; l = main layer in [layer_lo, layer_hi]):
  meta.json, tokens.json
  prefill_layer<l>.bin [P][hc][dim]   output of block l (Block.forward's x)        decode<i>_layer<l>.bin [1][hc][dim]
  prefill_mix<l>.bin   [P][hc]        its FFN pre-mix (the carry into l+1)         decode<i>_mix<l>.bin   [1][hc]
  prefill_logits.bin   [P - logit_pos0][vocab]  positions logit_pos0 .. P-1        decode<i>_logits.bin   [vocab]
    (head = hc_pre(h, last pre-mix) -> norm -> head, also after a layer subset)
  prefill_topk<l>.bin / decode<i>_topk<l>.bin  int32 [t][k]  index-source layers: compressed positions attended
    (-1 none, no window offset); prefill_route<l>.bin / decode<i>_route<l>.bin int32 [t][n_active]: routed experts
  main_hidden.bin [P + D][n_target * dim]  DSpark input rows (mean over hc of each target layer's INPUT)
  spec<j>_logits.bin [block][vocab] (Markov bias included); meta.spec: pos, tok, out_ids, conf
"""
import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # kernel.py: the pure-torch kernels (model.py's `from kernel import ...`), dsv41_synth.py
TOKENS = os.path.join(HERE, "dsv41_syn_tokens.json")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

FORMAT = "dsv41_ref v1"

# ---------------------------------------------------------------------------------------------------------------------
# the reference module, patched


def load_model_module(inference_dir, o_act_quant, fix_index_k=True, mutant="", numerics="reference"):
    """model.py of `inference_dir` as module `model`, with kernel = the shim and two source patches (see the header).
    Returns (module, engram module, {what the source had / what was applied})."""
    import kernel
    assert kernel.__file__.startswith(HERE), kernel.__file__
    sys.path.insert(1, os.path.abspath(inference_dir))
    import engram
    # vision-only imports (the checkpoint's need PIL): stubs, the runs are text-only
    # (vision_n_layers = 0: no ViT / Aligner built, no image spans, the IMAGE_* constants never compared)
    for name in ("image_processor", "vision"):
        if name not in sys.modules:
            stub = types.ModuleType(name)
            if name == "image_processor":
                stub.IMAGE, stub.IMAGE_END, stub.IMAGE_NEW_LINE, stub.IMAGE_START = 0, 1, 2, 3
            else:
                stub.Aligner = stub.ViT = None
            sys.modules[name] = stub
    path = os.path.join(inference_dir, "model.py")
    src = open(path).read()
    info = {"model_py": os.path.abspath(path), "model_py_sha256": hashlib.sha256(src.encode()).hexdigest()}
    # (1) index-key publication by every owner (patched in when the source lacks it)
    old = ("            self.k_cache[:bsz, start_pos // ratio : start_pos // ratio + k.size(1)] = k\n"
           "            shared_attn.index_k = self.k_cache\n")
    new = ("            self.k_cache[:bsz, start_pos // ratio : start_pos // ratio + k.size(1)] = k\n"
           "        if self.owns_k:\n"
           "            shared_attn.index_k = self.k_cache\n")
    info["index_k_fix_in_source"] = new in src
    if not info["index_k_fix_in_source"] and fix_index_k:
        assert src.count(old) == 1, "model.py: the index-key publication is not where the patch expects it"
        src = src.replace(old, new)
    elif info["index_k_fix_in_source"] and not fix_index_k:
        src = src.replace(new, old)
    info["index_k_fix"] = bool(fix_index_k)
    # (2) fp8 act-quant of the attention output before wo_a (Attention, DSparkAttention)
    aq = "        act_quant(o, fp8_block_size, scale_fmt, scale_dtype, True)\n"
    views = ["        o = o.view(bsz, seqlen, self.n_local_groups, -1)\n",
             "        o = o.view(bsz, block_size, self.n_local_groups, -1)\n"]
    info["o_act_quant_in_source"] = all(src.count(v + aq) == 1 for v in views)
    for v in views:
        assert src.count(v) == 1, f"model.py: `{v.strip()}` expected once"
        src = src.replace(v + aq, v)
        if o_act_quant:
            src = src.replace(v, v + aq)
    info["o_act_quant"] = bool(o_act_quant)
    M = types.ModuleType("model")
    M.__file__ = path
    sys.modules["model"] = M
    exec(compile(src, path, "exec"), M.__dict__)
    if mutant == "no-carry":  # DSV4's rule: each attention collapses with its own pre-mix, nothing carried
        def fwd(self, x, start_pos, pre_mix, image_mask, *attn_args):
            residual = x
            attn_pre, attn_post, attn_comb = self.hc_mixes(x, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base)
            x = self.attn(self.attn_norm(self.hc_pre(x, attn_pre)), start_pos, *attn_args)
            x = self.hc_post(x, residual, attn_post, attn_comb)
            residual = x
            ffn_pre, ffn_post, ffn_comb = self.hc_mixes(x, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base)
            x = self.ffn(self.ffn_norm(self.hc_pre(x, ffn_pre)), image_mask)
            return self.hc_post(x, residual, ffn_post, ffn_comb), ffn_pre
        M.Block.forward = fwd
    if mutant == "no-kv-fp4":  # compressed KV kept unquantised (the indexer's fp4 stays)
        orig = M.fp4_act_quant
        M.fp4_act_quant = lambda x, bs, inplace, scale_dtype=torch.float8_e8m0fnu: (
            x if scale_dtype == torch.float8_e4m3fn else orig(x, bs, inplace, scale_dtype=scale_dtype))
    if numerics == "engine":
        # xeno's activation numerics instead of the reference's fp8 act-quant of every quantised linear's input
        # (kernels/cpu/gemv_act.cpp act_kind): E8 / E8S GEMVs read bf16 activations, MXFP4 (F4) experts int8 per 32
        # with an fp32 scale. Not a model semantic: the scale of the engine-vs-reference noise (tolerance calibration).
        def linear_engine(x, weight, bias=None):
            assert bias is None
            if weight.dtype == torch.float4_e2m1fn_x2:
                xb = x.float().unflatten(-1, (-1, 32))
                s = xb.abs().amax(-1, keepdim=True).clamp(min=1e-30) / 127
                xq = ((xb / s).round().clamp(-127, 127) * s).flatten(-2)
                W = kernel.dequant_fp4_weight(weight, weight.scale)
                return (xq @ W.t()).to(torch.get_default_dtype())
            if weight.dtype == torch.float8_e4m3fn:
                W = kernel._cached(weight, weight.scale, kernel.dequant_fp8_weight)  # bf16: exact for e4m3 x 2^k
                return (x.to(torch.bfloat16).float() @ W.float().t()).to(torch.get_default_dtype())
            return F.linear(x, weight)
        M.linear = linear_engine
    info["numerics"] = numerics
    return M, engram, kernel, info


# ---------------------------------------------------------------------------------------------------------------------
# checkpoint access (safetensors headers; shared by the real and the synthetic checkpoint)

_DT = {"F8_E4M3": torch.float8_e4m3fn, "F8_E8M0": torch.float8_e8m0fnu, "BF16": torch.bfloat16, "F16": torch.float16,
       "F32": torch.float32, "I8": torch.int8, "U8": torch.uint8, "I32": torch.int32, "I64": torch.int64}


class Ckpt:
    def __init__(self, d):
        self.dir = d
        self.wm = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
        self.hdr = {}
        self.used = set()

    def meta(self, name):
        fn = self.wm[name]
        if fn not in self.hdr:
            with open(os.path.join(self.dir, fn), "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                h = json.loads(f.read(n))
            h.pop("__metadata__", None)
            self.hdr[fn] = (8 + n, h)
        base, h = self.hdr[fn]
        t = h[name]
        return os.path.join(self.dir, fn), base + t["data_offsets"][0], t["data_offsets"][1] - t["data_offsets"][0], \
            _DT[t["dtype"]], t["shape"]

    def has(self, name):
        return name in self.wm

    def get(self, name):
        path, off, nb, dt, shape = self.meta(name)
        self.used.add(name)
        with open(path, "rb") as f:
            f.seek(off)
            b = bytearray(f.read(nb))
        assert len(b) == nb, f"short read {name}"
        return torch.frombuffer(b, dtype=torch.uint8).view(dt).view(shape) if nb else torch.empty(shape, dtype=dt)

    def names(self, prefix):
        return sorted(n for n in self.wm if n.startswith(prefix))


class DiskEngramEmbedding(torch.nn.Module):
    """model.py ParallelEngramEmbedding (world size 1) with the table left in the checkpoint: the rows a call hashes to
    are pread and dequantised exactly like the reference ((e4m3.float() * e8m0.float()) per 32 -> bf16)."""

    def __init__(self, ck, prefix):
        super().__init__()
        self.wpath, self.woff, _, wdt, (self.rows, self.dim) = ck.meta(prefix + "engram.embed.weight")
        self.spath, self.soff, _, sdt, (_, self.sdim) = ck.meta(prefix + "engram.embed.scale")
        assert wdt == torch.float8_e4m3fn and sdt == torch.float8_e8m0fnu
        ck.used |= {prefix + "engram.embed.weight", prefix + "engram.embed.scale"}

    def forward(self, indices):
        uniq, inv = torch.unique(indices.reshape(-1), return_inverse=True)
        assert int(uniq.min()) >= 0 and int(uniq.max()) < self.rows
        w, s = bytearray(len(uniq) * self.dim), bytearray(len(uniq) * self.sdim)
        fw, fs = os.open(self.wpath, os.O_RDONLY), os.open(self.spath, os.O_RDONLY)
        try:
            for i, r in enumerate(uniq.tolist()):
                w[i * self.dim:(i + 1) * self.dim] = os.pread(fw, self.dim, self.woff + r * self.dim)
                s[i * self.sdim:(i + 1) * self.sdim] = os.pread(fs, self.sdim, self.soff + r * self.sdim)
        finally:
            os.close(fw)
            os.close(fs)
        w = torch.frombuffer(w, dtype=torch.uint8).view(-1, self.dim).view(torch.float8_e4m3fn)
        s = torch.frombuffer(s, dtype=torch.uint8).view(-1, self.sdim).view(torch.float8_e8m0fnu)
        v = (w.float().unflatten(-1, (self.sdim, -1)) * s.float().unsqueeze(-1)).flatten(-2).to(torch.bfloat16)
        return v[inv].view(*indices.shape, self.dim)


def load_params(module, prefix, ck, precise, skip=()):
    """Checkpoint tensors prefix+<param> into module's parameters with the checkpoint's convert.py rules: fp8 / e8m0
    byte copies, wo_a dequantised to bf16, routed experts' I8 viewed as float4_e2m1fn_x2, the rest cast to the
    parameter dtype; precise: bf16 parameters widened to fp32 afterwards (exact). Every parameter must be found."""
    import kernel
    missing = []
    with torch.no_grad():
        for pname, p in module.named_parameters():
            if any(pname.startswith(s) for s in skip):
                continue
            n = prefix + pname
            if not ck.has(n):
                missing.append(n)
                continue
            t = ck.get(n)
            if pname.endswith("wo_a.weight") and t.dtype == torch.float8_e4m3fn:
                t = kernel.dequant_fp8_weight(t, ck.get(n[:-len("weight")] + "scale")).to(torch.bfloat16)
            if t.dtype == torch.int8 and p.dtype == torch.float4_e2m1fn_x2:
                t = t.view(torch.float4_e2m1fn_x2)
            assert tuple(p.shape) == tuple(t.shape), f"{n}: parameter {tuple(p.shape)} vs checkpoint {tuple(t.shape)}"
            if p.dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu, torch.float4_e2m1fn_x2) or \
                    t.dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu):
                assert p.dtype == t.dtype, (n, p.dtype, t.dtype)
                p.data.view(torch.uint8).copy_(t.view(torch.uint8))
            else:
                p.data.copy_(t.to(p.dtype))
            if precise and p.dtype == torch.bfloat16:
                p.data = p.data.float()
    assert not missing, f"not in the checkpoint: {missing[:8]}"


class CeepuqRecipe:
    """--ceepuq-recipe: encoded layers (layer_XX.safetensors + .json) -> natural expert weights per layer, cached."""

    def __init__(self, d, py, lib, tables=None):
        assert py, "--ceepuq-recipe needs --ceepuq-py (the directory of the CEEPUQ encoder's ceepuq_quant module)"
        sys.path.insert(2, os.path.abspath(py))
        import ceepuq_quant as tq
        from safetensors.torch import load_file
        self.tq, self.load_file, self.dir = tq, load_file, os.path.abspath(d)
        self.metas = {}
        for f in sorted(os.listdir(d)):
            if f.startswith("layer_") and f.endswith(".json"):
                m = json.load(open(os.path.join(d, f)))
                assert m["convention"] == tq.CONVENTION, f"{f}: convention {m['convention']} (engine records only)"
                self.metas[int(m["layer"])] = m
        assert self.metas, f"--ceepuq-recipe {d}: no layer_XX.json"
        t = {m["tables_path"] for m in self.metas.values()}
        assert tables or len(t) == 1, f"--ceepuq-recipe: layers encoded with different tables {t}"
        self.tables = tables or t.pop()
        assert all(m["tables_fnv1a64"] == tq.fnv1a64_file(self.tables) for m in self.metas.values()), \
            f"--ceepuq-recipe: {self.tables} is not the tables the layers were encoded with"
        self.coder = tq.CEEPUQCoder(tables=self.tables, lib=lib)

    def layers(self):
        return sorted(self.metas)

    def apply(self, blk, l, dtype):
        """Replace layer l's routed experts (if the recipe has the layer) by their decoded natural weights."""
        m = self.metas.get(l)
        if m is None:
            return
        tq = self.tq
        st = self.load_file(os.path.join(self.dir, f"layer_{l:02d}.safetensors"))
        basis = tq.LayerBasis(int(m["seed"], 0), l, m["D"], m["I"])
        assert m["E"] == len(blk.ffn.experts), f"layer {l}: recipe {m['E']} experts vs model {len(blk.ffn.experts)}"
        for e, ex in enumerate(blk.ffn.experts):
            K = int(m["K"].get(str(e), 0))
            if K == 0:  # an expert the plan keeps exact (absent from a partial recipe, or K 0: 'g' / 'x'): as it is
                continue
            for w in ("w1", "w3", "w2"):
                p = f"layers.{l}.ffn.experts.{e}.{w}."
                su, sv = basis.signs(w)
                W = tq.decode_stored(self.coder, st[p + "trellis"], st[p + "rs"], st[p + "cs"], K, su, sv, device="cpu")
                lin = getattr(ex, w)
                assert tuple(W.shape) == (lin.in_features, lin.out_features), (p, tuple(W.shape))
                lin.weight = torch.nn.Parameter(W.t().contiguous().to(dtype), requires_grad=False)
                lin.scale = None


def make_args(M, ck_dir, max_seq, mutant):
    cfg = json.load(open(os.path.join(ck_dir, "inference", "config.json")))
    fields = set(M.ModelArgs.__dataclass_fields__)
    args = M.ModelArgs(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in cfg.items() if k in fields})
    args.max_batch_size, args.max_seq_len, args.temperature = 1, max_seq, 0
    args.vision_n_layers = 0  # text only: no ViT, no bias_vl
    if mutant == "no-candidates":
        args.candidate_source_layer = -1
    return args


# ---------------------------------------------------------------------------------------------------------------------
# runners: both return the same result structure


def hook_routes(blk, store):
    return blk.ffn.gate.register_forward_hook(lambda m, i, o: store.append(o[1].int().clone()))


def kv_source_of(args, l):
    r = [s for s in args.kv_source_layers if s <= l]
    return r[-1] if r else -1


def index_source_of(args, l):
    r = [s for s in args.index_source_layers if s <= l]
    return r[-1] if r else -1


class Ctx:
    def __init__(self, M, EG, kernel, ck, args, tokenizer, precise, layers, mutant):
        self.M, self.EG, self.kernel, self.ck, self.args = M, EG, kernel, ck, args
        self.tokenizer, self.precise, self.layers, self.mutant = tokenizer, precise, layers, mutant
        self.layout = M.EngramLayout.from_args(args)
        self.perturb, self.gen = 0.0, torch.Generator().manual_seed(4242)
        self.hc = args.hc_mult
        self.ceepuq = None


def final_logits(ctx, norm, head, h, pm, sel):
    """Transformer.forward's tail on positions `sel` of a call: hc_pre with the carried pre-mix, norm, head."""
    x = ctx.M.Block.hc_pre(None, h[:, sel], pm[:, sel])
    return head(norm(x), full_logits=True)[0].float()


def run_layer_major(ctx, toks, calls, logit_pos0):
    """Transformer.forward over `calls` with one block resident at a time. Shared-attention slots are re-established
    per (layer, call) from what their writers left: a source's compressed KV / index keys are its whole cache (appended
    by position, never rewritten: the prefix a call reads is what the call saw), top-k and candidates per call."""
    M, args, ck, hc = ctx.M, ctx.args, ctx.ck, ctx.hc
    sa = M.shared_attn
    res = {"layers": {}, "topk": {}, "route": {}, "logits": [], "main_hidden": [[] for _ in calls]}
    embed = M.ParallelEmbedding(args.vocab_size, args.dim)
    load_params(embed, "embed.", ck, ctx.precise)
    ids = [torch.tensor([toks[s:s + n]]) for s, n in calls]
    hasher = ctx.EG.NgramHashState(args, ctx.layout, ctx.tokenizer) if ctx.layout is not None else None
    hashes = [hasher(i, s) if hasher is not None else None for i, (s, _) in zip(ids, calls)]
    with torch.inference_mode():
        h = [embed(i).unsqueeze(2).repeat(1, 1, hc, 1) for i in ids]
    pm = [M.make_identity_pre_mix(x, hc) for x in h]
    del embed
    caches, kcaches, topk, cand = {}, {}, {}, {}
    for l in ctx.layers:
        t0 = time.time()
        saved = M.ParallelEngramEmbedding
        M.ParallelEngramEmbedding = lambda *a, **k: torch.nn.Module()  # the table stays on disk
        try:
            blk = M.Block(l, args, ctx.layout)
        finally:
            M.ParallelEngramEmbedding = saved
        if blk.engram is not None:
            blk.engram.embed = DiskEngramEmbedding(ck, f"layers.{l}.")
        load_params(blk, f"layers.{l}.", ck, ctx.precise, skip=("engram.embed.",))
        if ctx.ceepuq is not None:
            ctx.ceepuq.apply(blk, l, torch.get_default_dtype())
        for n in ck.names(f"layers.{l}."):  # every checkpoint tensor of the layer consumed (or the image-path bias)
            assert n in ck.used or n.endswith((".scale", ".bias_vl")) or \
                (ctx.mutant == "no-engram" and ".engram." in n), f"unused checkpoint tensor {n}"
        blk.eval()
        attn = blk.attn
        routes = []
        hk = hook_routes(blk, routes)
        r = args.compress_ratios[l]
        out_h, out_pm = [], []
        for c, (s, n) in enumerate(calls):
            sa.compress_kv = sa.index_k = sa.topk_idxs = sa.candidates = None
            if r and not attn.is_kv_source:
                sa.compress_kv = caches[kv_source_of(args, l)]
            if r and attn.is_index_source and not attn.indexer.owns_k:
                sa.index_k = kcaches[kv_source_of(args, l)]
            if r and not attn.is_index_source:
                sa.topk_idxs = topk[(index_source_of(args, l), c)]
            if r and attn.is_index_source and attn.indexer.uses_candidates:
                sa.candidates = cand[c]
            x, p = h[c], pm[c]
            with torch.inference_mode():
                if blk.engram is not None:
                    x = blk.engram(x, hashes[c][:, :, blk.engram.layer_hash_index, :], None)
                if l in args.dspark_target_layer_ids:
                    res["main_hidden"][c].append(x.mean(dim=2))
                x, p = blk(x, s, p, None)
                if ctx.perturb:  # fp32-implementation noise model: a relative error of `perturb` per element per layer
                    x = x * (1 + ctx.perturb * torch.randn(x.shape, generator=ctx.gen, dtype=torch.float32).to(x.dtype))
            h[c], pm[c] = x, p
            out_h.append(x[0].float().clone())
            out_pm.append(p[0].float().clone())
            if r and attn.is_index_source:
                topk[(l, c)] = sa.topk_idxs
                res["topk"].setdefault(l, []).append(sa.topk_idxs[0].clone())
            if r and attn.is_index_source and attn.indexer.is_candidate_source:
                cand[c] = sa.candidates
        hk.remove()
        res["route"][l] = routes
        res["layers"][l] = (out_h, out_pm)
        if attn.is_kv_source:
            caches[l], kcaches[l] = attn.compress_kv_cache, attn.indexer.k_cache
        del blk, attn
        ctx.kernel.clear_cache()  # kernel.py caches dequantised weights by data_ptr: never across freed blocks
        print(f"  layer {l} ({time.time() - t0:.1f}s)", flush=True)
    norm = M.RMSNorm(args.dim, args.norm_eps)
    head = M.ParallelHead(args.vocab_size, args.dim, args.norm_eps, args.hc_eps)
    load_params(norm, "norm.", ck, ctx.precise)
    load_params(head, "head.", ck, ctx.precise)
    with torch.inference_mode():
        for c, (s, n) in enumerate(calls):
            sel = list(range(max(0, logit_pos0 - s), n))
            res["logits"].append(final_logits(ctx, norm, head, h[c], pm[c], sel))
    res["main_hidden"] = [torch.cat(m, -1)[0].float() if m else None for m in res["main_hidden"]]
    res["_norm_head"] = (norm, head)
    return res


def build_full(ctx):
    """The whole Transformer resident (synthetic checkpoint only): Engram tables in memory as model.py has them."""
    M = ctx.M
    model = M.Transformer(ctx.args, ctx.tokenizer)
    skip = []
    for k, blk in enumerate(model.mtp):
        blk.embed, blk.head = None, None  # tied to the backbone's (named_parameters lists them once anyway)
    load_params(model, "", ctx.ck, ctx.precise, skip=tuple(skip))
    for k, blk in enumerate(model.mtp):
        blk.embed, blk.head = model.embed, model.head
    if ctx.ceepuq is not None:
        for l, blk in enumerate(model.layers):
            ctx.ceepuq.apply(blk, l, torch.get_default_dtype())
    return model.eval()


def run_literal(ctx, model, toks, calls, logit_pos0):
    """Transformer.forward itself, call after call (synthetic: everything resident) with hooks."""
    M, args = ctx.M, ctx.args
    res = {"layers": {l: ([], []) for l in ctx.layers}, "topk": {}, "route": {l: [] for l in ctx.layers}, "logits": [],
           "main_hidden": []}
    hooks, last = [], {}
    for l, blk in enumerate(model.layers):
        def f(mod, inp, out, l=l):
            res["layers"][l][0].append(out[0][0].float().clone())
            res["layers"][l][1].append(out[1][0].float().clone())
            last["h"], last["pm"] = out
            if mod.attn.compress_ratio and mod.attn.is_index_source:
                res["topk"].setdefault(l, []).append(M.shared_attn.topk_idxs[0].clone())
        hooks.append(blk.register_forward_hook(f))
        hooks.append(hook_routes(blk, res["route"][l]))
    for s, n in calls:
        with torch.inference_mode():
            _, lg, mh = model.forward(torch.tensor([toks[s:s + n]]), s)
        sel = list(range(max(0, logit_pos0 - s), n))
        with torch.inference_mode():
            full = final_logits(ctx, model.norm, model.head, last["h"], last["pm"], sel)
        d = float((full[-1] - lg[0].float()).abs().max())  # same math, GEMM shapes differ: summation order only
        assert d <= 1e-4 * float(lg.abs().max()), \
            f"Transformer.forward's logits differ from hc_pre -> norm -> head ({d})"
        res["logits"].append(full)
        res["main_hidden"].append(mh[0].float() if mh is not None else None)
    for hk in hooks:
        hk.remove()
    return res


def spec_calls(res, calls, P, D, dim, n_target, random_hidden, seed, spec_from=None):
    """forward_spec schedule: seed with main hidden [0, P) at start_pos 0, then one block per decode position P+j from
    the greedy next token of the main logits there. spec_from: another dump dir's main hidden rows and tokens instead
    (the drafter then sees exactly the inputs the C++ test feeds it: calibration of the drafter alone)."""
    if spec_from:
        m = json.load(open(os.path.join(spec_from, "meta.json")))
        mh = torch.from_numpy(np.fromfile(os.path.join(spec_from, "main_hidden.bin"), "<f4"))
        mh = mh.view(P + D, n_target * dim)
        toks = [0] + [sp["tok"] for sp in m["spec"]]  # the start_pos 0 call only seeds the windows: its token is unused
        return mh, [(0, mh[:P], toks[0])] + [(P + j, mh[P + j:P + j + 1], toks[1 + j]) for j in range(D)]
    if random_hidden:
        g = torch.Generator().manual_seed(seed + 7)
        mh = torch.randn(P + D, n_target * dim, generator=g) * 0.5
    else:
        mh = torch.cat([m for m in res["main_hidden"]], 0)
    out = [(0, mh[:P], int(res["logits"][0][-1].argmax()))]
    for j in range(D):
        out.append((P + j, mh[P + j:P + j + 1], int(res["logits"][1 + j][-1].argmax())))
    return mh, out


def run_spec_stage_major(ctx, scalls, norm_head):
    """Transformer.forward_spec stage by stage (one DSpark block resident): stage 0 embeds + projects the main hidden
    (main_x feeds every stage), the hc pre-mix is carried, the last stage's head adds the Markov bias and confidence."""
    M, args, ck, hc = ctx.M, ctx.args, ctx.ck, ctx.hc
    embed = M.ParallelEmbedding(args.vocab_size, args.dim)
    load_params(embed, "embed.", ck, ctx.precise)
    norm, head = norm_head
    L, S = args.n_layers, args.n_mtp_layers
    state = [None] * len(scalls)
    out = []
    for k in range(S):
        blk = M.DSparkBlock(L + k, args)
        load_params(blk, f"mtp.{k}.", ck, ctx.precise)
        for n in ck.names(f"mtp.{k}."):
            assert n in ck.used or n.endswith((".scale", ".bias_vl")), f"unused checkpoint tensor {n}"
        blk.embed, blk.head = embed, head
        blk.eval()
        for c, (s, mh, tok) in enumerate(scalls):
            with torch.inference_mode():
                if k == 0:
                    x, main_x = blk.forward_embed(mh.unsqueeze(0).to(torch.get_default_dtype()), torch.tensor([tok]))
                    state[c] = [x, M.make_identity_pre_mix(x, hc), main_x]
                x, p, main_x = state[c]
                x, p = blk(x, s, p, main_x)
                state[c][:2] = [x, p]
                if k == S - 1 and s > 0:
                    ids, lg, conf = blk.forward_head(x, p, torch.tensor([tok]))
                    out.append({"pos": s, "tok": tok, "out_ids": ids[0].tolist(), "logits": lg[0].float().clone(),
                                "conf": conf[0].float().tolist()})
        del blk
        ctx.kernel.clear_cache()
    return out


def run_spec_literal(model, scalls):
    out = []
    for s, mh, tok in scalls:
        with torch.inference_mode():
            r = model.forward_spec(torch.tensor([tok]), mh.unsqueeze(0).to(torch.get_default_dtype()), s)
        if s > 0:
            ids, lg, conf = r
            out.append({"pos": s, "tok": tok, "out_ids": ids[0].tolist(), "logits": lg[0].float().clone(),
                        "conf": conf[0].float().tolist()})
    return out


# ---------------------------------------------------------------------------------------------------------------------
# dumps + self-check


def dump(out, res, spec, meta, calls):
    os.makedirs(out, exist_ok=True)

    def w(name, t):
        t.contiguous().numpy().astype("<f4" if t.dtype.is_floating_point else "<i4").tofile(os.path.join(out, name))

    tags = ["prefill"] + [f"decode{i}" for i in range(len(calls) - 1)]
    for l, (hs, pms) in res["layers"].items():
        for c, tag in enumerate(tags):
            w(f"{tag}_layer{l}.bin", hs[c])
            w(f"{tag}_mix{l}.bin", pms[c])
            w(f"{tag}_route{l}.bin", res["route"][l][c].int())
    for l, ts in res["topk"].items():  # minus the window part's size (prefill: the call's tokens; decode: the ring)
        for c, tag in enumerate(tags):
            off = calls[c][1] if calls[c][0] == 0 else meta["window"]
            w(f"{tag}_topk{l}.bin", torch.where(ts[c] >= 0, ts[c] - off, -1).int())
    w("prefill_logits.bin", res["logits"][0])
    for c in range(1, len(calls)):
        w(f"decode{c - 1}_logits.bin", res["logits"][c][0])
    if meta.get("main_hidden_rows"):
        w("main_hidden.bin", torch.cat(res["main_hidden"], 0))
    for j, sp in enumerate(spec or []):
        w(f"spec{j}_logits.bin", sp["logits"])
    if spec is not None:
        meta["spec"] = [{k: v for k, v in sp.items() if k != "logits"} for sp in spec]
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)


def same(a, b, what):
    """Layer-major vs literal: the same ops on the same values, so bit-identical is expected; report otherwise."""
    bad = []
    for l in a["layers"]:
        for c in range(len(a["layers"][l][0])):
            for i, nm in ((0, "h"), (1, "pre-mix")):
                x, y = a["layers"][l][i][c], b["layers"][l][i][c]
                if not torch.equal(x, y):
                    bad.append(f"layer {l} call {c} {nm}: max |d| {float((x - y).abs().max()):.3g}")
        for c in range(len(a["route"][l])):
            if not torch.equal(a["route"][l][c], b["route"][l][c]):
                bad.append(f"layer {l} call {c} routes")
    for l in a["topk"]:
        for c in range(len(a["topk"][l])):
            if not torch.equal(a["topk"][l][c], b["topk"][l][c]):
                bad.append(f"layer {l} call {c} top-k")
    for c in range(len(a["logits"])):
        if not torch.equal(a["logits"][c], b["logits"][c]):
            bad.append(f"call {c} logits: max |d| {float((a['logits'][c] - b['logits'][c]).abs().max()):.3g}")
        x, y = a["main_hidden"][c], b["main_hidden"][c]
        if x is not None and not torch.equal(x, y):
            bad.append(f"call {c} main hidden")
    print(f"  {what}: {'bit-identical' if not bad else 'DIFFERS: ' + '; '.join(bad[:10])}", flush=True)
    return not bad


def same_spec(a, b):
    bad = [j for j, (x, y) in enumerate(zip(a, b)) if not (torch.equal(x["logits"], y["logits"]) and
                                                          x["out_ids"] == y["out_ids"] and x["conf"] == y["conf"])]
    print(f"  DSpark stage-major vs forward_spec: {'bit-identical' if not bad else f'DIFFERS at blocks {bad}'}",
          flush=True)
    return not bad


def default_tokens(n, vocab, seed):
    """The first n ids of dsv41_syn_tokens.json (real text: n-grams repeat like in use, which the Engram row dedup /
    cache sees), else random ids."""
    row = json.load(open(TOKENS))
    if len(row) >= n:
        return row[:n]
    g = torch.Generator().manual_seed(seed)
    return torch.randint(100, vocab - 200, (n,), generator=g).tolist()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", metavar="ROOT",
                    help="write <ROOT>/ckpt + engram_meta.bin, dump to <ROOT>/ref (or --out)")
    ap.add_argument("--model", help="--synthetic: the DeepSeek-V4.1-Flash dir of the configs, tokenizer, model.py")
    ap.add_argument("--ckpt", help="DSV4.1 checkpoint dir (config.json, shards, tokenizer, inference/)")
    ap.add_argument("--out")
    ap.add_argument("--inference", help="dir with model.py + engram.py (default: <--model or --ckpt>/inference)")
    ap.add_argument("--o-act-quant", type=int, default=1, choices=(0, 1),
                    help="fp8 act-quant of o before wo_a (1 = the released model.py, default)")
    ap.add_argument("--bf16", action="store_true", help="bf16 default dtype (DeepSeek's GPU numerics), not precise")
    ap.add_argument("--layers", type=int, default=0, help="main layers 0..N-1 (0 = all)")
    ap.add_argument("--prefill", type=int, default=0)
    ap.add_argument("--decode", type=int, default=6)
    ap.add_argument("--logit-positions", type=int, default=64, help="prefill positions with dumped logits (the last N)")
    ap.add_argument("--tokens", help="json list of token ids (default: dsv41_syn_tokens.json)")
    ap.add_argument("--max-seq", type=int, default=0)
    ap.add_argument("--spec", choices=("auto", "model", "random", "off"), default="auto",
                    help="DSpark dumps: main hidden from the model (needs every target layer), random rows, or none")
    ap.add_argument("--spec-from", help="DSpark inputs (main_hidden.bin, draft tokens) from this dump dir")
    ap.add_argument("--literal", choices=("auto", "on", "off"), default="auto",
                    help="also run Transformer.forward itself and require bit-identity (auto: synthetic only)")
    ap.add_argument("--mutant", default="", choices=("", "stale-index-k", "no-candidates", "no-carry", "no-kv-fp4",
                                                     "no-engram"),
                    help="a deliberately wrong model (harness sensitivity; stale-index-k: synthetic, whole model)")
    ap.add_argument("--perturb", type=float, default=0.0,
                    help="multiply every block output by 1 + eps N(0, 1): an fp32 implementation's rounding noise "
                         "(tolerance calibration: how far the model's quantisation points / top-k amplify it)")
    ap.add_argument("--numerics", choices=("reference", "engine"), default="reference",
                    help="engine: linear inputs as xeno reads them (bf16 for FP8 linears, int8 / 32 for MXFP4 experts) "
                         "instead of fp8 act-quant (tolerance calibration)")
    ap.add_argument("--ceepuq-recipe",
                    help="encoded CEEPUQ layers: their decoded routed experts replace the checkpoint's")
    ap.add_argument("--ceepuq-py", default=os.path.join(HERE, "..", "..", "recipe"),
                    help="directory of the CEEPUQ encoder's Python module ceepuq_quant (default: recipe/)")
    ap.add_argument("--ceepuq-lib", help="CEEPUQ coder library for --ceepuq-recipe (default $CEEPUQ_LIB)")
    ap.add_argument("--ceepuq-tables", help="tables file for --ceepuq-recipe (default: the layers' tables_path)")
    ap.add_argument("--override", action="append", default=[], metavar="FIELD=JSON",
                    help="set a ModelArgs field after inference/config.json (repeatable), e.g. index_topk=64 "
                         "candidate_topk_blocks=16: a real checkpoint's short prefill then exercises the indexer's "
                         "selection and the candidate mask (with 512 / 2048 x 8 they select everything below 1K / 16K "
                         "tokens); the pack's config must carry the same values (test_dsv41_ref checks)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    assert bool(a.synthetic) != bool(a.ckpt), "exactly one of --synthetic ROOT / --ckpt DIR"
    assert not a.synthetic or a.model, "--synthetic needs --model (the DeepSeek-V4.1-Flash dir)"
    inference = a.inference or os.path.join(a.model or a.ckpt, "inference")
    torch.set_num_threads(a.threads)
    t_start = time.time()
    if a.synthetic:
        import dsv41_synth
        ck_dir = os.path.join(a.synthetic, "ckpt")
        if not os.path.exists(os.path.join(ck_dir, "model.safetensors.index.json")):
            dsv41_synth.write_checkpoint(ck_dir, a.model)
        meta_bin = os.path.join(a.synthetic, "engram_meta.bin")
        if not os.path.exists(meta_bin):  # from the checkpoint's own engram.py + tokenizer
            script = os.path.join(HERE, "..", "..", "scripts", "engram_meta.py")
            subprocess.run([sys.executable, "-I", script, "--ckpt", ck_dir, "--out", meta_bin], check=True)
        out = a.out or os.path.join(a.synthetic, "ref")
        prefill, max_seq = a.prefill or 301, a.max_seq or 1024
    else:
        ck_dir, out = a.ckpt, a.out
        assert out, "--out"
        prefill, max_seq = a.prefill or 300, a.max_seq or 4096
    t_setup = time.time()
    M, EG, kernel, info = load_model_module(inference, a.o_act_quant, fix_index_k=a.mutant != "stale-index-k",
                                            mutant=a.mutant, numerics=a.numerics)
    precise = not a.bf16
    torch.set_default_dtype(torch.float32 if precise else torch.bfloat16)
    ck = Ckpt(ck_dir)
    args = make_args(M, ck_dir, max_seq, a.mutant)
    if a.mutant == "no-engram":
        args.engram_layer_ids = ()
    overrides = {}
    for kv in a.override:
        k, v = kv.split("=", 1)
        assert k in M.ModelArgs.__dataclass_fields__, f"--override {k}: not a ModelArgs field"
        overrides[k] = json.loads(v)
        setattr(args, k, tuple(overrides[k]) if isinstance(overrides[k], list) else overrides[k])
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(ck_dir)
    NL = a.layers or args.n_layers
    assert 1 <= NL <= args.n_layers
    D = a.decode
    toks = json.load(open(a.tokens)) if a.tokens else default_tokens(prefill + D, args.vocab_size, a.seed)
    assert len(toks) >= prefill + D, f"{len(toks)} tokens for {prefill} + {D}"
    toks = toks[:prefill + D]
    calls = [(0, prefill)] + [(prefill + i, 1) for i in range(D)]
    logit_pos0 = max(0, prefill - a.logit_positions)
    ctx = Ctx(M, EG, kernel, ck, args, tokenizer, precise, list(range(NL)), a.mutant)
    ctx.perturb = a.perturb
    if a.ceepuq_recipe:
        ctx.ceepuq = CeepuqRecipe(a.ceepuq_recipe, a.ceepuq_py, a.ceepuq_lib, a.ceepuq_tables)
        assert all(l < NL for l in ctx.ceepuq.layers()), \
            f"--ceepuq-recipe layers {ctx.ceepuq.layers()} outside 0..{NL - 1}"
    # stale-index-k is only expressible by Transformer.forward itself (the bug reads a LATER layer's cache of the
    # previous forward); everything else runs layer-major, and the synthetic model also literally (bit-identical)
    layer_major = a.mutant != "stale-index-k"
    literal = a.literal == "on" or (a.literal == "auto" and a.synthetic is not None and not a.perturb) or \
        not layer_major
    assert not (a.perturb and literal), "--perturb is layer-major only (Transformer.forward has no noise)"
    assert not literal or NL == args.n_layers, "the literal runner runs the whole model"
    targets = list(args.dspark_target_layer_ids)
    have_targets = all(t < NL for t in targets) and args.dspark_block_size > 0
    spec_mode = a.spec if a.spec != "auto" else ("model" if have_targets else "off")
    assert spec_mode != "model" or have_targets, f"--spec model needs layers {targets} (have 0..{NL - 1})"
    print(f"DSV4.1 reference: {ck_dir}, layers 0..{NL - 1} of {args.n_layers}, prefill {prefill} + {D} decode, "
          f"{'precise' if precise else 'bf16'}, o_act_quant {a.o_act_quant}, index_k fix {info['index_k_fix']} "
          f"(in source: {info['index_k_fix_in_source']}), mutant '{a.mutant}', model.py {info['model_py']}", flush=True)
    timing = {"setup_s": round(time.time() - t_setup, 2)}

    t0 = time.time()
    model = res = None
    if layer_major:
        res = run_layer_major(ctx, toks, calls, logit_pos0)
        norm_head = res.pop("_norm_head")
        timing["layer_major_s"] = round(time.time() - t0, 2)
    if literal:
        t1 = time.time()
        model = build_full(ctx)
        lit = run_literal(ctx, model, toks, calls, logit_pos0)
        timing["literal_s"] = round(time.time() - t1, 2)
        if res is None:
            res, norm_head = lit, (model.norm, model.head)
        elif not same(res, lit, "layer-major vs Transformer.forward"):
            sys.exit("layer-major runner disagrees with Transformer.forward")
    spec = None
    mh_rows = 0
    if spec_mode != "off":
        mh, scalls = spec_calls(res, calls, prefill, D, args.dim, len(targets), spec_mode == "random", a.seed,
                                a.spec_from)
        if spec_mode == "random" or a.spec_from:
            res["main_hidden"] = [mh[s:s + n] for s, n in calls]
        mh_rows = prefill + D
        t2 = time.time()
        if layer_major:
            spec = run_spec_stage_major(ctx, scalls, norm_head)
            timing["spec_stage_major_s"] = round(time.time() - t2, 2)
        if literal:
            lspec = run_spec_literal(model, scalls)
            if spec is None:
                spec = lspec
            elif not same_spec(spec, lspec):
                sys.exit("DSpark stage-major runner disagrees with forward_spec")
    timing["total_s"] = round(time.time() - t_start, 2)
    meta = {"format": FORMAT, "mode": "synthetic" if a.synthetic else "ckpt", "ckpt": os.path.abspath(ck_dir),
            "prefill": prefill, "decode": D, "layer_lo": 0, "layer_hi": NL - 1, "n_layers_model": args.n_layers,
            "dim": args.dim, "hc": args.hc_mult, "vocab": args.vocab_size, "logit_pos0": logit_pos0,
            "precise": precise, "mutant": a.mutant, "perturb": a.perturb, "max_seq": max_seq, **info,
            "index_sources": [l for l in args.index_source_layers if l < NL], "index_topk": args.index_topk,
            "candidate_topk_blocks": args.candidate_topk_blocks, "overrides": overrides,
            "n_active": args.n_activated_experts, "targets": targets, "main_hidden_rows": mh_rows,
            "ceepuq_recipe": ctx.ceepuq.dir if ctx.ceepuq else None,
            "ceepuq_layers": ctx.ceepuq.layers() if ctx.ceepuq else [],
            "synthetic": json.load(open(os.path.join(ck_dir, "xeno_synthetic.json"))) if a.synthetic else None,
            "spec_hidden": spec_mode if not a.spec_from else "from " + os.path.abspath(a.spec_from),
            "block": args.dspark_block_size, "window": args.window_size, "timing": timing}
    dump(out, res, spec, meta, calls)
    json.dump(toks, open(os.path.join(out, "tokens.json"), "w"))
    if spec:
        print("  DSpark drafts:", [sp["out_ids"][1:] for sp in spec][:3], "...", flush=True)
    print(f"dumps in {out}; timing {timing}", flush=True)


if __name__ == "__main__":
    main()
