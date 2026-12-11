"""Pure-torch replacements for DeepSeek-V4.1-Flash inference/kernel.py (tilelang, SM90+), CPU or CUDA.

The checkpoint's model.py imports its kernels as `from kernel import ...`; dsv41_ref.py puts this directory first on
sys.path so that model.py runs on these. Same numerics as the tilelang kernels: power-of-two (ue8m0) or fp32
activation scales, fp8 activations, fp32 accumulation, bf16 probabilities in the PV product, an attention sink per
head. Weights are dequantised to bf16 / fp32 and multiplied with the dequantised fp8 activation, which equals the
kernels' fp8 x fp8 MMA with scale-corrected fp32 accumulation up to summation order.
"""
import torch

FP8_MAX = 448.0
FP4_MAX = 6.0
_FP4 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
_tab = {}


def fp4_table(device):
    t = _tab.get(device)
    if t is None:
        t = _tab[device] = torch.tensor(_FP4, dtype=torch.float32, device=device)
    return t


def _pow2_ceil(v):
    """2^ceil(log2 v) by exponent bits (fast_round_scale)."""
    bits = v.float().contiguous().view(torch.int32)
    exp = ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0).int()
    return ((exp + 127).to(torch.int32) << 23).view(torch.float32)


def act_quant(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
    shp = x.shape
    xb = x.float().reshape(*shp[:-1], shp[-1] // block_size, block_size)
    amax = xb.abs().amax(-1, keepdim=True).clamp(min=1e-4)
    s = _pow2_ceil(amax / FP8_MAX) if scale_fmt is not None else amax / FP8_MAX
    if scale_dtype == torch.float8_e8m0fnu:
        s = s.to(torch.float8_e8m0fnu).float()
    y = (xb / s).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    if inplace:
        x.copy_((y.float() * s).reshape(shp).to(x.dtype))
        return x
    return y.reshape(shp), s.squeeze(-1).to(scale_dtype)


def _fp4_round(v):
    """Round to nearest on the e2m1 grid, ties to even (|v| <= 6)."""
    grid = fp4_table(v.device)[:8]
    a = v.abs()
    idx = (torch.bucketize(a, grid, right=True) - 1).clamp(0, 7)
    lo, hi = grid[idx], grid[(idx + 1).clamp(max=7)]
    d0, d1 = a - lo, hi - a
    pick_hi = ((d1 < d0) | ((d1 == d0) & (idx % 2 == 1))) & (idx < 7)
    return torch.copysign(torch.where(pick_hi, hi, lo), v)


def fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=torch.float8_e8m0fnu):
    shp = x.shape
    xb = x.float().reshape(*shp[:-1], shp[-1] // block_size, block_size)
    amax = xb.abs().amax(-1, keepdim=True)
    if scale_dtype == torch.float8_e4m3fn:
        s = (amax.clamp(min=6 * 2 ** -9) / FP4_MAX).to(torch.float8_e4m3fn).float()
    else:
        s = _pow2_ceil(amax.clamp(min=6 * 2 ** -126) / FP4_MAX)
    q = _fp4_round((xb / s).clamp(-FP4_MAX, FP4_MAX))
    if inplace:
        x.copy_((q * s).reshape(shp).to(x.dtype))
        return x
    raise NotImplementedError("fp4_act_quant: only the in-place (quant + dequant) form is used by the reference")


def dequant_fp8_weight(w, s):
    N, K = w.shape
    sf = s.float()
    br, bc = (N + sf.size(0) - 1) // sf.size(0), (K + sf.size(1) - 1) // sf.size(1)
    full = sf.repeat_interleave(br, 0)[:N].repeat_interleave(bc, 1)[:, :K]
    return w.float() * full


def dequant_fp4_weight(w, s):
    """[N, K/2] float4_e2m1fn_x2 (low nibble = even k) + [N, K/32] e8m0 -> fp32 [N, K]."""
    u = w.view(torch.uint8)
    t = fp4_table(u.device)
    v = torch.stack([t[(u & 0x0F).long()], t[(u >> 4).long()]], dim=-1).flatten(-2)
    return v * s.float().repeat_interleave(v.size(-1) // s.size(-1), dim=-1)


_wcache = {}


def _cached(w, s, fn):
    """Dequantized weights of the resident block (keyed by storage; cleared when a new block is loaded)."""
    key = (w.data_ptr(), s.data_ptr(), w.device)
    v = _wcache.get(key)
    if v is None:
        v = fn(w, s).to(torch.bfloat16)
        if len(_wcache) > 64:
            _wcache.clear()
        _wcache[key] = v
    return v


def clear_cache():
    _wcache.clear()


def _act_dequant(a, a_s, block):
    return (a.float().reshape(*a.shape[:-1], -1, block) * a_s.float().unsqueeze(-1)).reshape(a.shape)


def fp8_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, block_size=128):
    x = _act_dequant(a, a_s, block_size)
    W = _cached(b, b_s, dequant_fp8_weight)
    return torch.matmul(x.to(torch.bfloat16), W.t()).to(torch.get_default_dtype())


def fp4_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, act_block_size=128):
    x = _act_dequant(a, a_s, act_block_size)
    W = dequant_fp4_weight(b, b_s)          # routed experts: never cached (384 per layer)
    return (x @ W.t()).to(torch.get_default_dtype())


SPARSE_ATTN_CHUNK = 256   # queries per gather: [chunk, topk, d] fp32 stays ~0.5 GB at topk 640, d 512


def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
    """q [b,m,h,d] bf16, kv [b,n,d] bf16, idx [b,m,k] int (-1 = invalid). Online-softmax kernel semantics: running max
    starts at -1e30 (a row without valid index gives 0), probabilities cast to bf16 before PV, sink added to the
    denominator only."""
    b, m, h, d = q.shape
    out = torch.empty_like(q)
    for bi in range(b):
        kvb = kv[bi]
        for c in range(0, m, SPARSE_ATTN_CHUNK):
            idx = topk_idxs[bi, c:c + SPARSE_ATTN_CHUNK].long()
            valid = idx >= 0
            g = kvb[idx.clamp(min=0)]                                       # [mc, k, d] bf16
            s = torch.einsum("mhd,mkd->mhk", q[bi, c:c + SPARSE_ATTN_CHUNK].float(), g.float()) * softmax_scale
            s = s.masked_fill(~valid.unsqueeze(1), float("-inf"))
            mx = s.amax(-1, keepdim=True).clamp(min=-1e30)
            p = torch.exp(s - mx)
            den = p.sum(-1, keepdim=True) + torch.exp(attn_sink.float().view(1, h, 1) - mx)
            o = torch.einsum("mhk,mkd->mhd", p.bfloat16().float(), g.float()) / den
            out[bi, c:c + SPARSE_ATTN_CHUNK] = o.to(q.dtype)
            del g, s, p
    return out


def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
    hc = hc_mult
    m = mixes.float()
    pre = torch.sigmoid(m[..., :hc] * hc_scale[0] + hc_base[:hc]) + eps
    post = 2 * torch.sigmoid(m[..., hc:2 * hc] * hc_scale[1] + hc_base[hc:2 * hc])
    comb = (m[..., 2 * hc:] * hc_scale[2] + hc_base[2 * hc:]).unflatten(-1, (hc, hc))
    comb = torch.softmax(comb, dim=-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb
