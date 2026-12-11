"""DeepSeek-V4.1-Flash reference forward, one layer at a time, on a 16 GB GPU (the calibration stream of docs/RECIPE.md).

DeepSeek's own inference/model.py from the checkpoint dir runs every non-expert op (the tilelang kernels replaced by
tests/reference/kernel.py, the pure-torch kernels); the routed experts run here (native: the reference's fp8-activation x fp4 numerics; quantized: the
CEEPUQ reconstruction). Layer streaming, the per-sequence shared-attention slots and the block loader follow sudoingX's
dsv41q/stream.py + refmodel.py (Apache-2.0, github.com/sudoingX/dgx-spark-deepseek-v41; recipe/licenses/), adapted for
a workstation with one 16 GB GPU:
  - the residual stream of every calibration token lives in two memory-mapped files in --work (h: [N, 4, 5120]
    bf16, pre_mix: [N, 4] fp32; layer l reads one, writes the other), not in (unified) device memory;
  - the shared-attention slots of a sequence (compressed KV, indexer keys, top-k, candidates) live in host RAM;
  - routed experts never sit on the GPU as a module: the layer's MXFP4 bytes stay in host RAM and are dequantized per
    expert when needed;
  - Engram rows are read with a thread pool of preads from the safetensors shard (no vLLM extension).
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import os
import struct
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
_REF = None


INDEX_Q_CHUNK = 2048  # queries per indexer score block (_chunk_indexer_scores)


def _chunk_indexer_scores(model):
    """Indexer.forward with its score einsum [b, s, heads, t] taken in blocks of INDEX_Q_CHUNK queries: each (query, key)
    score is the same relu'd, head-weighted sum, so the result is unchanged; a 17k-token prefill otherwise asks for one
    9 GiB intermediate (64 heads x 17408 queries x 4352 compressed keys)."""
    import inspect, textwrap
    src = textwrap.dedent(inspect.getsource(model.Indexer.forward))
    old = ('    index_score = torch.einsum("bshd,btd->bsht", q, index_k)\n'
           '    index_score = (index_score.relu_() * weights.unsqueeze(-1)).sum(dim=2)\n')
    new = ('    index_score = torch.cat([(torch.einsum("bshd,btd->bsht", q[:, c:c + INDEX_Q_CHUNK], index_k).relu_()\n'
           '                              * weights[:, c:c + INDEX_Q_CHUNK].unsqueeze(-1)).sum(dim=2)\n'
           '                             for c in range(0, q.size(1), INDEX_Q_CHUNK)], dim=1)\n')
    assert src.count(old) == 1, "inference/model.py Indexer.forward changed: the score chunking does not apply"
    ns = dict(model.__dict__, INDEX_Q_CHUNK=INDEX_Q_CHUNK)
    exec(compile(src.replace(old, new), model.__file__ + " (Indexer.forward, chunked scores)", "exec"), ns)
    model.Indexer.forward = ns["forward"]


def load_reference(ckpt_dir: str):
    """Import the checkpoint's inference/{model,engram}.py with tests/reference/kernel.py (pure torch) in place of its
    tilelang kernel.py."""
    global _REF
    if _REF is None:
        shim = os.path.join(HERE, "..", "tests", "reference")
        sys.path.insert(0, shim)
        sys.path.insert(1, os.path.join(ckpt_dir, "inference"))
        import kernel  # noqa: F401  (the shim: first on the path)
        assert os.path.samefile(os.path.dirname(kernel.__file__), shim), kernel.__file__
        import engram
        import model
        model.world_size, model.rank = 1, 0
        model.default_dtype = torch.float8_e4m3fn
        _chunk_indexer_scores(model)
        _REF = (model, kernel, engram)
    return _REF


class Checkpoint:
    """Tensor name -> shard + byte range; batched sequential reads into a pinned buffer (sudoingX refmodel.py)."""
    _DT = {"F8_E4M3": torch.float8_e4m3fn, "F8_E8M0": torch.float8_e8m0fnu, "BF16": torch.bfloat16,
           "F16": torch.float16, "F32": torch.float32, "I8": torch.int8, "U8": torch.uint8, "I32": torch.int32,
           "I64": torch.int64}

    def __init__(self, ckpt_dir: str):
        self.dir = ckpt_dir
        with open(os.path.join(ckpt_dir, "model.safetensors.index.json")) as f:
            self.weight_map = json.load(f)["weight_map"]
        self._headers = {}
        self._buf = None

    def header(self, fname):
        h = self._headers.get(fname)
        if h is None:
            with open(os.path.join(self.dir, fname), "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                meta = json.loads(f.read(n))
            meta.pop("__metadata__", None)
            h = self._headers[fname] = (8 + n, meta)
        return h

    def locate(self, name):
        fname = self.weight_map[name]
        base, meta = self.header(fname)
        t = meta[name]
        return os.path.join(self.dir, fname), base + t["data_offsets"][0], t["dtype"], t["shape"]

    def names(self, prefix):
        return sorted(k for k in self.weight_map if k.startswith(prefix))

    def get(self, name, device="cpu"):
        return self.get_many([name], device)[name]

    def get_many(self, names, device="cpu", gap=64 << 20):
        by_file = {}
        for n in names:
            by_file.setdefault(self.weight_map[n], []).append(n)
        out = {}
        for fname, ns in by_file.items():
            base, meta = self.header(fname)
            ents = sorted((base + meta[n]["data_offsets"][0], base + meta[n]["data_offsets"][1], n) for n in ns)
            spans, cur = [], None
            for s0, s1, n in ents:
                if cur and s0 - cur[1] <= gap:
                    cur[1] = max(cur[1], s1)
                    cur[2].append((s0, s1, n))
                else:
                    cur = [s0, s1, [(s0, s1, n)]]
                    spans.append(cur)
            with open(os.path.join(self.dir, fname), "rb", buffering=0) as f:
                for s0, s1, members in spans:
                    buf = self._pinned(s1 - s0)
                    f.seek(s0)
                    mv, got = memoryview(buf.numpy()), 0
                    while got < s1 - s0:
                        r = f.readinto(mv[got:s1 - s0])
                        if not r:
                            raise IOError(f"short read {fname} @ {s0 + got}")
                        got += r
                    for t0, t1, n in members:
                        m = meta[n]
                        t = buf[t0 - s0:t1 - s0].view(self._DT[m["dtype"]]).view(m["shape"])
                        out[n] = t.to(device, non_blocking=True) if str(device) != "cpu" else t.clone()
                    if str(device) != "cpu":
                        torch.cuda.current_stream().synchronize()
                    if hasattr(os, "posix_fadvise"):  # not on macOS
                        os.posix_fadvise(f.fileno(), s0, s1 - s0, os.POSIX_FADV_DONTNEED)
        return out

    def _pinned(self, nbytes):
        if self._buf is None or self._buf.numel() < nbytes:
            self._buf = torch.empty(max(nbytes, 1 << 30), dtype=torch.uint8, device="cpu",
                                    pin_memory=torch.cuda.is_available())
        return self._buf


class DiskEngramEmbedding(torch.nn.Module):
    """Reference ParallelEngramEmbedding (world size 1) with the fp8 table left in its shard: the rows a batch hashes
    to are pread by a thread pool and dequantized exactly like the reference (fp8 x e8m0 per 32 -> bf16)."""

    def __init__(self, ckpt: Checkpoint, layer_id: int, threads: int = 32):
        super().__init__()
        self.wpath, self.woff, wdt, (self.rows, self.dim) = ckpt.locate(f"layers.{layer_id}.engram.embed.weight")
        self.spath, self.soff, sdt, (_, self.sdim) = ckpt.locate(f"layers.{layer_id}.engram.embed.scale")
        assert wdt == "F8_E4M3" and sdt == "F8_E8M0", (wdt, sdt)
        self.fw, self.fs = os.open(self.wpath, os.O_RDONLY), os.open(self.spath, os.O_RDONLY)
        # ENGRAM_BIN_DIR: the pack's engram_l<L>.bin (xeno-convert write_engram_table: row r = its dim e4m3 bytes then
        # its dim / 32 e8m0 scales, the checkpoint's own bytes) on local disk — one pread per row instead of two
        # random reads from the shard (over NFS ~270 rows/s; 13 Nov: the shards no longer fit on the local disk)
        self.fb = -1
        bdir = os.environ.get("ENGRAM_BIN_DIR", "")
        bpath = os.path.join(bdir, f"engram_l{layer_id}.bin") if bdir else ""
        if bpath and os.path.exists(bpath):
            assert os.path.getsize(bpath) == self.rows * (self.dim + self.sdim), bpath
            self.fb = os.open(bpath, os.O_RDONLY)
            print(f"Engram layer {layer_id}: rows from {bpath}", flush=True)
        self.pool = cf.ThreadPoolExecutor(threads)

    def _read(self, rows: np.ndarray):
        w = bytearray(len(rows) * self.dim)
        s = bytearray(len(rows) * self.sdim)
        rb = self.dim + self.sdim

        def job(lo, hi):
            for i in range(lo, hi):
                r = int(rows[i])
                if self.fb >= 0:
                    b = os.pread(self.fb, rb, r * rb)
                    w[i * self.dim:(i + 1) * self.dim] = b[:self.dim]
                    s[i * self.sdim:(i + 1) * self.sdim] = b[self.dim:]
                    continue
                w[i * self.dim:(i + 1) * self.dim] = os.pread(self.fw, self.dim, self.woff + r * self.dim)
                s[i * self.sdim:(i + 1) * self.sdim] = os.pread(self.fs, self.sdim, self.soff + r * self.sdim)
        step = 4096
        list(self.pool.map(lambda a: job(a, min(a + step, len(rows))), range(0, len(rows), step)))
        return w, s

    @torch.inference_mode()
    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        dev = indices.device
        uniq, inv = torch.unique(indices.reshape(-1), return_inverse=True)
        w, s = self._read(uniq.cpu().numpy())
        w = torch.frombuffer(w, dtype=torch.uint8).view(-1, self.dim).to(dev).view(torch.float8_e4m3fn)
        s = torch.frombuffer(s, dtype=torch.uint8).view(-1, self.sdim).to(dev).view(torch.float8_e8m0fnu)
        vals = (w.float().unflatten(-1, (self.sdim, -1)) * s.float().unsqueeze(-1)).flatten(-2).to(torch.bfloat16)
        return vals[inv].view(*indices.shape, self.dim)


class _NoTable(torch.nn.Module):
    def __init__(self, *a, **k):
        super().__init__()


def _load_state(module, sd):
    params = dict(module.named_parameters())
    missing = [k for k in params if k not in sd]
    unexpected = [k for k in sd if k not in params]
    with torch.no_grad():
        for k, v in sd.items():
            p = params.get(k)
            if p is None:
                continue
            if p.shape != v.shape:
                raise RuntimeError(f"{k}: param {tuple(p.shape)} {p.dtype} vs checkpoint {tuple(v.shape)} {v.dtype}")
            if p.dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu) or v.dtype in (torch.float8_e4m3fn,
                                                                                     torch.float8_e8m0fnu):
                assert p.dtype == v.dtype, (k, p.dtype, v.dtype)
                p.data.view(torch.uint8).copy_(v.view(torch.uint8))
            else:
                p.data.copy_(v.to(p.dtype))
    return missing, unexpected


class Model41:
    def __init__(self, ckpt_dir: str, max_seq_len: int, device="cuda"):
        self.M, self.kernel, self.EG = load_reference(ckpt_dir)
        self.ckpt = Checkpoint(ckpt_dir)
        self.device = torch.device(device)
        with open(os.path.join(ckpt_dir, "inference", "config.json")) as f:
            cfg = json.load(f)
        self.args = self.M.ModelArgs(**{k: tuple(v) if isinstance(v, list) else v for k, v in cfg.items()})
        self.args.max_batch_size, self.args.max_seq_len = 1, max_seq_len
        self.args.vision_n_layers = 0                       # text-only (vision bias stays unused)
        self.layout = self.EG.EngramLayout.from_args(self.args)
        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(ckpt_dir)
        torch.set_default_device(self.device)
        with torch.device(self.device):
            self.hasher = self.EG.NgramHashState(self.args, self.layout, self.tokenizer)
        self.n_layers = self.args.n_layers
        self.limit = self.args.swiglu_limit

    def load_block(self, l: int):
        """Block l on the GPU without its routed experts (an empty ModuleList; the MoE runs in this module)."""
        M = self.M
        prev = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        saved_pee, saved_init = M.ParallelEngramEmbedding, M.MoE.__init__

        def moe_init(mself, layer_id, args):
            torch.nn.Module.__init__(mself)
            n_routed, n_act = args.get_moe_config(layer_id)
            mself.layer_id, mself.dim = layer_id, args.dim
            mself.n_routed_experts, mself.n_activated_experts = n_routed, n_act
            mself.gate = M.Gate(layer_id, args)
            mself.experts = torch.nn.ModuleList()
            mself.shared_experts = M.Expert(args.dim, args.moe_inter_dim, swiglu_limit=args.swiglu_limit)

        M.ParallelEngramEmbedding, M.MoE.__init__ = _NoTable, moe_init
        try:
            with torch.device(self.device):
                blk = M.Block(l, self.args, self.layout)
        finally:
            M.ParallelEngramEmbedding, M.MoE.__init__ = saved_pee, saved_init
            torch.set_default_dtype(prev)
        pre = f"layers.{l}."
        want = [n for n in self.ckpt.names(pre) if not n[len(pre):].startswith("engram.embed.")
                and not (".experts." in n and "shared_experts" not in n) and "bias_vl" not in n]
        sd = {n[len(pre):]: t for n, t in self.ckpt.get_many(want, self.device).items()}
        if "attn.wo_a.weight" in sd:          # inference/convert.py: wo_a dequantized to bf16
            w, s = sd["attn.wo_a.weight"], sd.pop("attn.wo_a.scale")
            sd["attn.wo_a.weight"] = self.kernel.dequant_fp8_weight(w, s).bfloat16()
        missing, unexpected = _load_state(blk, sd)
        if blk.engram is not None:
            blk.engram.embed = DiskEngramEmbedding(self.ckpt, l)
            missing = [m for m in missing if not m.startswith("engram.embed.")]
        missing = [m for m in missing if "bias_vl" not in m]
        if missing or unexpected:
            raise RuntimeError(f"layer {l}: missing {missing[:8]}, unexpected {unexpected[:8]}")
        self.kernel.clear_cache()
        return blk.eval()

    def load_experts(self, l: int, which=None) -> dict:
        """Routed experts of layer l (all, or the ids in `which`) in host RAM:
        {(e, 'w1'|'w3'|'w2'): (uint8 [out, in/2], e8m0 [out, in/32])}."""
        names = [n for n in self.ckpt.names(f"layers.{l}.ffn.experts.")
                 if which is None or int(n.split(".")[4]) in which]
        t = self.ckpt.get_many(names, "cpu")
        out = {}
        for n, v in t.items():
            parts = n.split(".")
            e, m, kind = int(parts[4]), parts[5], parts[6]
            out.setdefault((e, m), [None, None])[0 if kind == "weight" else 1] = v
        return {k: tuple(v) for k, v in out.items()}

    def expert_weights(self, experts: dict, e: int, dtype=torch.float32):
        """Native (MXFP4) expert e on the GPU: W1, W3 [2304, 5120], W2 [5120, 2304]."""
        d = self.kernel.dequant_fp4_weight
        return tuple(d(experts[(e, m)][0].to(self.device).view(torch.uint8), experts[(e, m)][1].to(self.device))
                     .to(dtype) for m in ("w1", "w3", "w2"))


def expert_forward(x, w, W1, W3, W2, limit, fp8_act: bool):
    """inference/model.py Expert.forward on routed rows x [n, dim] bf16 with routing weights w [n]: fp8_act = the
    reference's numerics (fp8 activations per 32 with power-of-two scales, fp4 weights exact in bf16), else bf16
    activations against the given weights (the quantized model, as exllamav3 calibrates)."""
    import kernel
    def lin(a, W):
        if fp8_act:
            q, s = kernel.act_quant(a, 32, "ue8m0", torch.float8_e8m0fnu)
            a = kernel._act_dequant(q, s, 32).to(torch.bfloat16)
        return (a.to(torch.bfloat16) @ W.to(torch.bfloat16).t()).to(torch.bfloat16)
    gate = lin(x, W1).float()
    up = lin(x, W3).float()
    if limit > 0:
        up = up.clamp(-limit, limit)
        gate = gate.clamp(max=limit)
    h = (w.view(-1, 1) * (F.silu(gate) * up)).to(torch.bfloat16)
    return lin(h, W2).float()


class StateStore:
    """The residual stream of every calibration token across layers: ping-pong memmaps (h, pre_mix) + per-sequence
    shared-attention slots in host RAM."""
    SLOTS = ("compress_kv", "index_k", "topk_idxs", "candidates")

    def __init__(self, work: str, lengths: list[int], dim: int, hc: int, create: bool):
        self.lengths = lengths
        self.off = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
        N = int(self.off[-1])
        self.N, self.dim, self.hc = N, dim, hc
        mode = "w+" if create else "r+"
        self.h = [np.memmap(os.path.join(work, f"h{i}.bin"), dtype=np.int16, mode=mode, shape=(N, hc, dim))
                  for i in (0, 1)]
        self.pm = [np.memmap(os.path.join(work, f"pm{i}.bin"), dtype=np.float32, mode=mode, shape=(N, hc))
                   for i in (0, 1)]
        self.shared = [dict() for _ in lengths]
        self.cur = 0

    def read(self, i, device):
        a, b = self.off[i], self.off[i + 1]
        h = torch.from_numpy(np.ascontiguousarray(self.h[self.cur][a:b])).view(torch.bfloat16).to(device)
        pm = torch.from_numpy(np.ascontiguousarray(self.pm[self.cur][a:b])).to(device)
        return h.unsqueeze(0), pm.unsqueeze(0)

    def write(self, i, h, pm):
        a, b = self.off[i], self.off[i + 1]
        self.h[1 - self.cur][a:b] = h[0].view(torch.int16).cpu().numpy()
        self.pm[1 - self.cur][a:b] = pm[0].float().cpu().numpy()

    def swap(self):
        for m in self.h + self.pm:
            m.flush()
        self.cur = 1 - self.cur


class Streamer:
    def __init__(self, m: Model41, seqs: list[list[int]], work: str, resume_layer: int | None = None):
        self.m, self.seqs = m, seqs
        self.ids = [torch.tensor(s, dtype=torch.long, device="cpu") for s in seqs]
        os.makedirs(work, exist_ok=True)
        self.store = StateStore(work, [len(s) for s in seqs], m.args.dim, m.args.hc_mult, create=resume_layer is None)
        if resume_layer is None:
            embed = m.ckpt.get("embed.weight", m.device)
            for i, ids in enumerate(self.ids):
                h = embed[ids.to(m.device)].unsqueeze(0).unsqueeze(2).repeat(1, 1, m.args.hc_mult, 1)
                pm = m.M.make_identity_pre_mix(h, m.args.hc_mult)
                self.store.write(i, h, pm)
            del embed
            self.store.swap()
        else:
            self.store.cur = (resume_layer + 1) % 2     # the embedding went to buffer 1: layer l reads (l + 1) % 2

    def _restore_shared(self, i):
        sa = self.m.M.shared_attn
        for k in StateStore.SLOTS:
            v = self.store.shared[i].get(k)
            setattr(sa, k, None if v is None else v.to(self.m.device, non_blocking=True))

    def _save_shared(self, i, l, seqlen, before):
        sa = self.m.M.shared_attn
        for k in StateStore.SLOTS:
            v = getattr(sa, k)
            if v is None or v is before.get(k):
                continue
            if k in ("compress_kv", "index_k"):
                v = v[:1, :seqlen // self.m.args.compress_ratios[l]]
            self.store.shared[i][k] = v.to("cpu", copy=True)

    @torch.inference_mode()
    def phase_a(self, blk, l, i, save_shared: bool):
        """Everything of block l before the MoE for sequence i. Returns (x [L, dim] bf16, pend for phase_c)."""
        h, pre_mix = self.store.read(i, self.m.device)
        self._restore_shared(i)
        before = {k: getattr(self.m.M.shared_attn, k) for k in StateStore.SLOTS}
        if blk.engram is not None:
            hashes = self.m.hasher(self.ids[i].to(self.m.device).unsqueeze(0), 0, None)
            h = blk.engram(h, hashes[:, :, blk.engram.layer_hash_index, :], None)
        residual = h
        attn_pre, attn_post, attn_comb = blk.hc_mixes(h, blk.hc_attn_fn, blk.hc_attn_scale, blk.hc_attn_base)
        x = blk.attn_norm(blk.hc_pre(h, pre_mix))
        x = blk.attn(x, 0)
        x = blk.hc_post(x, residual, attn_post, attn_comb)
        if save_shared:
            self._save_shared(i, l, h.size(1), before)
        residual = x
        ffn_pre, ffn_post, ffn_comb = blk.hc_mixes(x, blk.hc_ffn_fn, blk.hc_ffn_scale, blk.hc_ffn_base)
        x = blk.ffn_norm(blk.hc_pre(x, attn_pre))
        return x[0], (residual, ffn_pre, ffn_post, ffn_comb)

    @torch.inference_mode()
    def phase_c(self, blk, i, y, pend):
        residual, ffn_pre, ffn_post, ffn_comb = pend
        h = blk.hc_post(y.unsqueeze(0), residual, ffn_post, ffn_comb)
        self.store.write(i, h, ffn_pre)

    def groups(self, max_tokens: int):
        out, cur, n = [], [], 0
        for i, s in enumerate(self.seqs):
            if cur and n + len(s) > max_tokens:
                out.append(cur)
                cur, n = [], 0
            cur.append(i)
            n += len(s)
        if cur:
            out.append(cur)
        return out

    @torch.inference_mode()
    def final_logits(self, i, norm_w, head_w, r0=0, r1=None):
        """fp32 logits [r1 - r0, vocab] of positions [r0, r1) of sequence i after the last layer (Transformer.forward:
        hc_pre with the last pre_mix, norm, head); each position's row is computed alone."""
        h, pm = self.store.read(i, self.m.device)
        x = torch.sum(pm.unsqueeze(-1) * h.float(), dim=2).to(torch.bfloat16).float()
        x = (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.m.args.norm_eps) * norm_w.float())
        return F.linear(x.to(torch.bfloat16)[0, r0:r1].float(), head_w)


@torch.inference_mode()
def moe_forward(m: Model41, blk, x: torch.Tensor, expert_w, fp8_act: bool, chunk: int = 32768):
    """inference/model.py MoE.forward on x [n, dim] bf16: gate, routed experts (expert_w(e) -> (W1, W3, W2) on the
    GPU, or (W1, W3, W2, fp8_act) for an expert with its own numerics: a native expert inside a quantized layer),
    fp32 accumulation, + the shared expert, bf16 out."""
    w, idx = blk.ffn.gate(x, None)
    y = torch.zeros(x.size(0), x.size(1), dtype=torch.float32, device=x.device)
    for e in torch.unique(idx).tolist():
        tok, slot = torch.where(idx == e)
        ws = expert_w(e)
        W1, W3, W2 = ws[:3]
        fp8 = ws[3] if len(ws) > 3 else fp8_act
        for c in range(0, tok.numel(), chunk):
            t, s = tok[c:c + chunk], slot[c:c + chunk]
            y.index_add_(0, t, expert_forward(x[t], w[t, s], W1, W3, W2, m.limit, fp8))
    y += blk.ffn.shared_experts(x).float()
    return y.to(torch.bfloat16)
