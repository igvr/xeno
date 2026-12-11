"""A tiny DeepSeek-V4.1-Flash checkpoint for end-to-end validation: dsv41_ref.py --synthetic writes it (or this script
alone), runs the reference on it and dumps; xeno-convert converts it into a pack; tests/test_dsv41_ref.cpp compares
the engine with the dumps.

  python3 tests/reference/dsv41_synth.py --model <DeepSeek-V4.1-Flash dir> --out <ckpt dir> [--dim N]
                                         [--override field=int,...] [--out-gain G] [--gate-gain G] [--seed S]

--model: the real checkpoint's small files (config.json, inference/{config.json, engram.py}, tokenizer.json,
tokenizer_config.json; the weights are not read). The synthetic checkpoint copies the configs with the shrunk fields
below, the tokenizer and engram.py, and checks its tensor set against dsv41_tensor_roles.json (the real checkpoint's
tensor names, dtypes and ranks per layer class).

What is real and what is shrunk:
  * kept exactly (architecture constants the engine may legitimately hard-wire): head_dim 512, rope 64,
    index_head_dim 128, window 128, hc_mult 4 (Sinkhorn 20, eps), o_groups 8 (= the engine's nodes), Engram n-gram 4
    x 8 heads x 256 with the real tokenizer (vocab 129280 -> 99092 compressed classes, pad 2), DSpark 3 stages of
    block 5 with Markov rank 256 and noise token 128799, YaRN (factor 16, 65536, beta 32/1), rope thetas, swiglu limit
    10, sqrtsoftplus routing with route_scale 1.5, norm_eps 1e-20, every dtype and scale layout (FP8 e4m3 + 32x32
    e8m0, MXFP4 experts I8 [N][K/2] + e8m0 [N][K/32], bf16 / fp32 small tensors), the nested config.json, tensor names;
  * shrunk (random weights, scaled as below): dim 512, 10 layers, 16 heads, q_lora 256, o_lora 128, 32 experts top-4
    (DSpark 16 top-2), inter 384, 16 index heads, index_topk 16, candidates 8 blocks of 4, Engram buckets from 3001
    (~72 K rows per table).
Layer plan (every layer class of the real 40): ratios [0, 0, 2, 2, 2, 2, 1, 1, 1, 1]; kv sources 2, 4, 6; index
sources 2, 4, 6, 8; candidate source 6 (layer 8 masks to its blocks, 9 reuses 8's top-k); Engram on 1 (ratio 0) and 4
(a ratio-2 kv source, like the real 14); DSpark targets 7, 8, 9. Real: ratios 0x2 / 2x18 / 1x20, kv 2, 8, 14, 20,
index + 24..36, candidate 20, Engram 1, 14, targets 37-39. Shapes satisfy the engine's splits at 8 nodes:
hc*dim/8 = 256 (a multiple of 128 inside one stream), heads / index heads / o_groups per node, E8S (N % 16, K % 128),
16-row node panels of every column-parallel matrix.

Dynamics: unit-gain random sub-layers make the stream chaotic (the engine's activation numerics alone reach ~30 %
relative error at layer 9), far beyond the real checkpoint's few % in the early layers. Output projections (wo_b,
expert / shared w2, Engram wkv) at gain 0.25 (--out-gain) and router logits at gain 3 (--gate-gain, decisive top-k)
give the real model's early growth (under 2 % at layers 0-2). The checkpoint records the values it was made with
(xeno_synthetic.json).
--dim: the hidden size (default 512). The CEEPUQ variant uses 1024: the engine's CEEPUQ down projection un-rotates
whole 128-row blocks per node (dim / 8 nodes % 128 == 0), which 512 / 8 = 64 cannot satisfy. Embed / head / hc /
Engram wkv scale with it.
--override field=int,...: any integer field of SYN, e.g. o_lora_rank=1024,num_attention_heads=64 (the real output
projections' shapes, for the o-share tests).
"""
import argparse
import json
import math
import os
import shutil
import struct

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROLES = os.path.join(HERE, "dsv41_tensor_roles.json")

SYN = dict(
    vocab_size=129280, hidden_size=512, moe_intermediate_size=384, num_hidden_layers=10, num_attention_heads=16,
    head_dim=512, qk_rope_head_dim=64, q_lora_rank=256, o_lora_rank=128, o_groups=8, n_routed_experts=32,
    num_experts_per_tok=4, index_n_heads=16, index_head_dim=128, index_topk=16, sliding_window=128,
    compress_ratios=[0, 0, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0], kv_source_layer_ids=[2, 4, 6],
    index_source_layer_ids=[2, 4, 6, 8], candidate_source_layer_id=6, candidate_topk_blocks=8, candidate_block_size=4,
    engram_layer_ids=[1, 4], engram_max_ngram_size=4, engram_vocab_size=3001, engram_n_heads=8, engram_head_dim=256,
    num_nextn_predict_layers=3, dspark_block_size=5, dspark_target_layer_ids=[7, 8, 9], dspark_markov_rank=256,
    dspark_n_routed_experts=16, dspark_num_experts_per_tok=2,
)

# HF text_config key -> inference/config.json (ModelArgs) key, for the keys whose names differ
HF2INF = {
    "hidden_size": "dim", "moe_intermediate_size": "moe_inter_dim", "num_hidden_layers": "n_layers",
    "num_attention_heads": "n_heads", "qk_rope_head_dim": "rope_head_dim", "num_experts_per_tok": "n_activated_experts",
    "sliding_window": "window_size", "kv_source_layer_ids": "kv_source_layers",
    "index_source_layer_ids": "index_source_layers", "candidate_source_layer_id": "candidate_source_layer",
    "num_nextn_predict_layers": "n_mtp_layers", "dspark_num_experts_per_tok": "dspark_n_activated_experts",
    "engram_pad_token_id": "engram_pad_id", "rms_norm_eps": "norm_eps", "routed_scaling_factor": "route_scale",
    "scoring_func": "score_func",
}


def engram_rows(cfg):
    """Rows per Engram table = the sum of its (n-gram, head) primes: the layout engram.py derives
    (EngramLayout.from_args), every row addressable like the real tables (384006168 = sum of layer 1's 24 primes)."""
    from sympy import isprime
    seen, rows = set(), []
    for _ in cfg["engram_layer_ids"]:
        tot = 0
        for _ in range(cfg["engram_max_ngram_size"] - 1):
            cur = cfg["engram_vocab_size"] - 1
            for _ in range(cfg["engram_n_heads"]):
                cur += 1
                while not isprime(cur) or cur in seen:
                    cur += 1
                seen.add(cur)
                tot += cur
        rows.append(tot)
    return rows


def syn_fields(dim=512, override=""):
    """SYN with --dim and --override applied."""
    syn = dict(SYN)
    syn["hidden_size"] = dim
    for kv in filter(None, override.split(",")):
        k, v = kv.split("=")
        assert k in syn and isinstance(syn[k], int), k
        syn[k] = int(v)
    return syn


def configs(model_dir, syn):
    """(config.json nested like the real one, inference/config.json flat like the real one) for the synthetic model."""
    real = json.load(open(os.path.join(model_dir, "config.json")))
    real_inf = json.load(open(os.path.join(model_dir, "inference", "config.json")))
    tc = dict(real["text_config"])
    tc.update(syn)
    tc["engram_num_embeddings"] = engram_rows(tc)
    hf = dict(real)
    hf["text_config"] = tc
    inf = dict(real_inf)
    for k, v in tc.items():
        ik = HF2INF.get(k, k)
        if ik in inf:
            inf[ik] = v
    inf["n_routed_experts"], inf["n_shared_experts"] = tc["n_routed_experts"], tc["n_shared_experts"]
    inf["dspark_n_routed_experts"] = tc["dspark_n_routed_experts"]
    inf["vision_n_layers"] = 0  # the synthetic checkpoint has no vision tower (the text path never reads it)
    missing = [k for k in tc if HF2INF.get(k, k) not in inf and k not in (
        "model_type", "num_key_value_heads", "hidden_act", "attention_bias", "attention_dropout", "initializer_range",
        "use_cache", "tie_word_embeddings", "max_position_embeddings", "rope_scaling", "topk_method", "norm_topk_prob",
        "engram_pad_token_id", "n_shared_experts")]
    assert not missing, f"synthetic text_config keys without an inference/config.json twin: {missing}"
    return hf, inf


# ---------------------------------------------------------------------------------------------------------------------
# quantisation into the checkpoint's formats (the same rules as the tilelang / shim kernels: power-of-two ue8m0 scales)

def _pow2_ceil(x):
    m, e = torch.frexp(x)  # x = m 2^e, m in [0.5, 1)
    return torch.ldexp(torch.ones_like(x), torch.where(m == 0.5, e - 1, e))


def fp8_block(w):
    """fp32 [N, K] -> (e4m3 [N, K], e8m0 [N/32, K/32]): a power-of-two scale per 32 x 32 block (DSV4.1 FP8 linears)."""
    N, K = w.shape
    b = w.view(N // 32, 32, K // 32, 32)
    s = _pow2_ceil((b.abs().amax((1, 3)) / 448).clamp(min=2.0 ** -100))
    q = (b / s[:, None, :, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    return q.view(N, K), s.to(torch.float8_e8m0fnu)


def fp8_rows(w):
    """fp32 [R, D] -> (e4m3 [R, D], e8m0 [R, D/32]): Engram table rows (a scale per 32 values of a row)."""
    R, D = w.shape
    b = w.view(R, D // 32, 32)
    s = _pow2_ceil((b.abs().amax(-1) / 448).clamp(min=2.0 ** -100))
    return (b / s[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn).view(R, D), s.to(torch.float8_e8m0fnu)


_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def fp4_rows(w):
    """fp32 [N, K] -> (I8 [N, K/2] two e2m1 codes per byte, low nibble = even k; e8m0 [N, K/32]): MXFP4 experts."""
    N, K = w.shape
    b = w.view(N, K // 32, 32)
    s = _pow2_ceil((b.abs().amax(-1) / 6).clamp(min=2.0 ** -100))
    v = (b / s[..., None]).clamp(-6, 6)
    a = v.abs()
    idx = (torch.bucketize(a, _E2M1, right=True) - 1).clamp(0, 7)
    lo, hi = _E2M1[idx], _E2M1[(idx + 1).clamp(max=7)]
    up = ((hi - a < a - lo) | ((hi - a == a - lo) & (idx % 2 == 1))) & (idx < 7)  # nearest, ties to even
    code = (idx + up.long()) | ((v < 0) & (idx + up.long() > 0)).long() << 3
    code = code.view(N, K).to(torch.uint8)
    packed = code[:, 0::2] | (code[:, 1::2] << 4)
    return packed.view(torch.int8), s.to(torch.float8_e8m0fnu)


# ---------------------------------------------------------------------------------------------------------------------
# tensors

def tensors(hf, seed=1017, out_gain=0.25, gate_gain=3.0):
    """name -> tensor in the checkpoint's dtype, every name the real checkpoint has for these layer classes (and the
    image-path tensors the converter must skip: ffn.gate.bias_vl, image_{start,end,newline})."""
    tc = hf["text_config"]
    g = torch.Generator().manual_seed(seed)
    D, V, H, HD = tc["hidden_size"], tc["vocab_size"], tc["num_attention_heads"], tc["head_dim"]
    QL, OL, OG, I, hc = tc["q_lora_rank"], tc["o_lora_rank"], tc["o_groups"], tc["moe_intermediate_size"], tc["hc_mult"]
    IH, ID, mix = tc["index_n_heads"], tc["index_head_dim"], (2 + tc["hc_mult"]) * tc["hc_mult"]
    out = {}

    def randn(*shape, std=1.0, mean=0.0):
        return torch.randn(*shape, generator=g) * std + mean

    def lin(n, k, gain=1.0):  # unit-variance outputs for unit-RMS inputs
        return randn(n, k, std=gain / math.sqrt(k))

    def fp8(name, n, k, gain=1.0):
        out[name + ".weight"], out[name + ".scale"] = fp8_block(lin(n, k, gain))

    def bf16(name, t):
        out[name] = t.to(torch.bfloat16)

    def norm(name, n):
        bf16(name + ".weight", randn(n, std=0.1, mean=1.0))

    def block(p, l, n_exp, stage=None):
        cr = tc["compress_ratios"][l]
        L = tc["num_hidden_layers"]
        out[p + "attn.attn_sink"] = randn(H)
        norm(p + "attn.q_norm", QL)
        norm(p + "attn.kv_norm", HD)
        fp8(p + "attn.wq_a", QL, D)
        fp8(p + "attn.wq_b", H * HD, QL)
        fp8(p + "attn.wkv", HD, D)
        fp8(p + "attn.wo_a", OG * OL, H * HD // OG)
        fp8(p + "attn.wo_b", D, OG * OL, gain=out_gain)
        norm(p + "attn_norm", D)
        norm(p + "ffn_norm", D)
        if l < L and cr and l in tc["kv_source_layer_ids"]:
            bf16(p + "attn.compressor.wkv.weight", lin(HD, D))
            if cr > 1:
                bf16(p + "attn.compressor.wgate.weight", lin(HD, D))
            norm(p + "attn.compressor.norm", HD)
            bf16(p + "attn.indexer.wk.weight", lin(ID, HD))
            norm(p + "attn.indexer.k_norm", ID)
        if l < L and cr and l in tc["index_source_layer_ids"]:
            fp8(p + "attn.indexer.wq_b", IH * ID, QL)
            bf16(p + "attn.indexer.weights_proj.weight", lin(IH, D))
        if l < L and l in tc["engram_layer_ids"]:
            rows = tc["engram_num_embeddings"][tc["engram_layer_ids"].index(l)]
            ed = tc["engram_head_dim"]
            ncol = (tc["engram_max_ngram_size"] - 1) * tc["engram_n_heads"]
            out[p + "engram.embed.weight"], out[p + "engram.embed.scale"] = fp8_rows(randn(rows, ed))
            fp8(p + "engram.wkv", D * (hc + 1), ncol * ed, gain=out_gain)
            bf16(p + "engram.q_weight", randn(hc, D, std=0.2, mean=1.0))
            bf16(p + "engram.k_weight", randn(hc, D, std=0.2, mean=1.0))
        bf16(p + "ffn.gate.weight", lin(n_exp, D, gate_gain))
        out[p + "ffn.gate.bias"] = randn(n_exp, std=0.1)
        out[p + "ffn.gate.bias_vl"] = randn(n_exp, std=0.1)  # image-token router bias: in the checkpoint, never read
        for e in range(n_exp):
            for m, (n, k) in (("w1", (I, D)), ("w2", (D, I)), ("w3", (I, D))):
                out[f"{p}ffn.experts.{e}.{m}.weight"], out[f"{p}ffn.experts.{e}.{m}.scale"] = \
                    fp4_rows(lin(n, k, out_gain if m == "w2" else 1.0))
        fp8(p + "ffn.shared_experts.w1", I, D)
        fp8(p + "ffn.shared_experts.w2", D, I, gain=out_gain)
        fp8(p + "ffn.shared_experts.w3", I, D)
        for s in ("attn", "ffn"):
            out[f"{p}hc_{s}_fn"] = randn(mix, hc * D, std=1 / math.sqrt(hc * D))
            out[f"{p}hc_{s}_base"] = randn(mix, std=0.3)
            out[f"{p}hc_{s}_scale"] = randn(3, std=0.1, mean=0.5)
        if stage == 0:
            fp8(p + "main_proj", D, D * len(tc["dspark_target_layer_ids"]))
            norm(p + "main_norm", D)
        if stage == tc["num_nextn_predict_layers"] - 1:
            norm(p + "norm", D)
            MR = tc["dspark_markov_rank"]
            bf16(p + "markov_head.embed.weight", randn(V, MR))
            bf16(p + "markov_head.head.weight", lin(V, MR))
            bf16(p + "confidence_head.proj.weight", lin(1, D + MR))

    bf16("embed.weight", randn(V, D))
    bf16("head.weight", lin(V, D, gain=3.0))  # peaked logits: a top-1 that means something, KL away from flat
    norm("norm", D)
    for k in ("image_start", "image_end", "image_newline"):
        bf16(k, randn(D))  # image-span embeddings: in the checkpoint, never read by a text-only engine
    for l in range(tc["num_hidden_layers"]):
        block(f"layers.{l}.", l, tc["n_routed_experts"])
    for s in range(tc["num_nextn_predict_layers"]):
        block(f"mtp.{s}.", tc["num_hidden_layers"] + s, tc["dspark_n_routed_experts"], stage=s)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# role check against the real checkpoint's tensor set

def layer_class(tc, l):
    L = tc["num_hidden_layers"]
    if l >= L:
        s = l - L
        if s == 0:
            return "dspark_first"
        return "dspark_last" if s == tc["num_nextn_predict_layers"] - 1 else "dspark_middle"
    r = tc["compress_ratios"][l]
    return "ratio%d%s%s%s%s" % (r, "+kv" if l in tc["kv_source_layer_ids"] else "",
                                "+index" if l in tc["index_source_layer_ids"] else "",
                                "+candidate" if l == tc["candidate_source_layer_id"] else "",
                                "+engram" if l in tc["engram_layer_ids"] else "")


_ST = {torch.float32: "F32", torch.bfloat16: "BF16", torch.float8_e4m3fn: "F8_E4M3", torch.float8_e8m0fnu: "F8_E8M0",
       torch.int8: "I8"}


def check_roles(hf, ts):
    """Every synthetic layer has exactly the real tensor set (names below the prefix, dtypes, ranks) of the real layer
    of its class; top-level names likewise (the vision tower aside). Returns the classes covered."""
    import re
    roles = json.load(open(ROLES))
    by_class = {c: r for r, c in roles["class"].items()}
    tc = hf["text_config"]
    got, covered = {}, set()
    for n, t in ts.items():
        m = re.match(r"(layers|mtp)\.(\d+)\.(.*)", n)
        if not m:
            assert n in roles["top"], f"{n}: not a top-level tensor of the real checkpoint"
            assert roles["top"][n] == [_ST[t.dtype], t.dim()], (n, roles["top"][n], _ST[t.dtype], t.dim())
            continue
        l = int(m.group(2)) + (tc["num_hidden_layers"] if m.group(1) == "mtp" else 0)
        got.setdefault(l, {})[re.sub(r"experts\.\d+\.", "experts.N.", m.group(3))] = [_ST[t.dtype], t.dim()]
    missing_top = set(roles["top"]) - set(ts)
    assert not missing_top, f"real top-level tensors missing: {sorted(missing_top)}"
    for l, rests in got.items():
        c = layer_class(tc, l)
        assert c in by_class, f"layer {l}: class {c} has no real counterpart"
        real = roles["roles"][by_class[c]]
        assert rests == real, f"layer {l} ({c}) vs real {by_class[c]}: only synthetic " \
            f"{sorted(set(rests.items()) - set(map(lambda kv: (kv[0], kv[1]), real.items())), key=str)[:6]}, " \
            f"only real {sorted(set(real) - set(rests))[:6]}, dtype/rank differences " \
            f"{[(k, rests[k], real[k]) for k in rests if k in real and rests[k] != real[k]][:6]}"
        covered.add(c)
    assert covered == set(by_class), f"layer classes not covered: {sorted(set(by_class) - covered)}"
    return sorted(covered)


# ---------------------------------------------------------------------------------------------------------------------
# writer (own safetensors writer: F8_E8M0 / F8_E4M3 / I8 exactly as the real shards store them)

def write_safetensors(path, items):
    header, off, blobs = {}, 0, []
    for n, t in items:
        b = t.contiguous().view(torch.uint8).numpy().tobytes() if t.dtype != torch.int8 else t.numpy().tobytes()
        header[n] = {"dtype": _ST[t.dtype], "shape": list(t.shape), "data_offsets": [off, off + len(b)]}
        off += len(b)
        blobs.append(b)
    header["__metadata__"] = {"format": "pt"}
    h = json.dumps(header, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for b in blobs:
            f.write(b)


def write_checkpoint(out, model_dir, seed=1017, dim=512, override="", out_gain=0.25, gate_gain=3.0):
    """Writes <out>/{config.json, model-*-of-*.safetensors, model.safetensors.index.json, tokenizer*.json,
    xeno_synthetic.json, inference/{config.json, engram.py}} and returns (hf config, inference config)."""
    os.makedirs(os.path.join(out, "inference"), exist_ok=True)
    hf, inf = configs(model_dir, syn_fields(dim, override))
    ts = tensors(hf, seed, out_gain, gate_gain)
    classes = check_roles(hf, ts)
    # shards like the real index: top-level first, layers in order, the DSpark blocks last; several per layer group
    groups = [("top", lambda n: not n.startswith(("layers.", "mtp.")))]
    L = hf["text_config"]["num_hidden_layers"]
    for a in range(0, L, 3):
        groups.append((f"layers {a}-{min(a + 2, L - 1)}",
                       lambda n, a=a: n.startswith("layers.") and a <= int(n.split(".")[1]) < a + 3))
    groups.append(("mtp", lambda n: n.startswith("mtp.")))
    wm, total = {}, 0
    for i, (_, pred) in enumerate(groups):
        fn = f"model-{i + 1:05d}-of-{len(groups):05d}.safetensors"
        items = [(n, t) for n, t in ts.items() if pred(n)]
        write_safetensors(os.path.join(out, fn), items)
        for n, t in items:
            wm[n] = fn
            total += t.numel() * t.element_size()
    assert len(wm) == len(ts)
    json.dump({"metadata": {"total_size": total}, "weight_map": dict(sorted(wm.items()))},
              open(os.path.join(out, "model.safetensors.index.json"), "w"), indent=2)
    json.dump(hf, open(os.path.join(out, "config.json"), "w"), indent=2)
    made = {"out_gain": out_gain, "gate_gain": gate_gain, "seed": seed}  # what this checkpoint was made with
    if dim != 512:
        made["dim"] = dim
    if override:
        made["override"] = override
    json.dump(made, open(os.path.join(out, "xeno_synthetic.json"), "w"))
    json.dump(inf, open(os.path.join(out, "inference", "config.json"), "w"), indent=4)
    for f in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copyfile(os.path.join(model_dir, f), os.path.join(out, f))
    shutil.copyfile(os.path.join(model_dir, "inference", "engram.py"), os.path.join(out, "inference", "engram.py"))
    print(f"synthetic DSV4.1 checkpoint: {out}: {len(ts)} tensors, {total / 2**20:.1f} MiB in {len(groups)} shards; "
          f"layer classes {classes}", flush=True)
    return hf, inf


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="DeepSeek-V4.1-Flash dir (configs, tokenizer, inference/engram.py)")
    ap.add_argument("--out", required=True, help="the synthetic checkpoint's directory")
    ap.add_argument("--dim", type=int, default=512, help="hidden size")
    ap.add_argument("--override", default="", metavar="FIELD=INT,...", help="integer fields of SYN")
    ap.add_argument("--out-gain", type=float, default=0.25, help="gain of the output projections")
    ap.add_argument("--gate-gain", type=float, default=3.0, help="gain of the router logits")
    ap.add_argument("--seed", type=int, default=1017)
    a = ap.parse_args()
    write_checkpoint(a.out, a.model, a.seed, a.dim, a.override, a.out_gain, a.gate_gain)


if __name__ == "__main__":
    main()
