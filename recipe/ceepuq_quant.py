"""EXL3's linear-layer quantizer with CEEPUQ as the tile code, in the xeno engine's basis (the DeepSeek-V4.1-Flash expert
recipe, docs/RECIPE.md). Its output is a CEEPUQ v4 matrix record of the engine (kernels/cpu/ceepuq.h) as it stands:
xeno-ceepuq-import writes pass 1's layers into L<l>.ceepuq files byte for byte, no re-encoding, no engine change.

Everything except the code and the basis is exllamav3's (MIT, turboderp-org/exllamav3 @ a3bfbfd,
exllamav3/modules/quant/exl3_lib/quantize.py), ported to plain torch with the same arithmetic and defaults:
  finalize_capture_H   H / count, diagonal damping sigma_reg = 0.025 x mean diag, the rotated Hessian
                       P diag(su) H diag(su) P (P = block-128 Hadamard), block LDL with 16-blocks
  g scale              global scale from a sampled-tile grid search (coarse 0.1..1.9, fine +-0.15, parabolic
                       refinement), the LDLQ drift correction of the sampled tiles
  ldlq                 block LDLQ over 16-row strips, 128-row buffers, error feedback through L^T
  refit_scales         post-quantization least-squares refit of the stored scales in the Hessian metric (2 rounds)
  proxy error          tr(E H E^T) / tr(W H W^T)
What differs:
  code     the 16x16 tile is coded by CEEPUQ (kernels/cpu/ceepuq.h, format v4: hash-LUT
           bitshift trellis, ring / tail-biting, paired rings at K = 3, 4, tables ceepuq_tables_v4.bin, K = 2..4) instead
           of the EXL3 mul1 trellis; CEEPUQ's own Sylvester block-128 Hadamard (the engine's); codebook scale 1 (CEEPUQ tables
           are trained on N(0, 1)); several experts' LDLQ steps go to the encoder in one call (ldlq_batch).
  basis    the engine's (ceepuq.h "Basis of an expert", kernels/cpu/ceepuq_moe.h): the signs are not drawn per tensor but
           are the layer's two procedural vectors basis_signs(seed, layer, side) — s_h (side 0, hidden dim) on w1 / w3
           inputs and w2 outputs of every expert of the layer, s_i (side 1, intermediate) on w1 / w3 outputs and w2
           inputs — so the engine rotates a token once per layer (x' = H (s_h o x)) and un-rotates the routing-weighted
           sum of the experts' down outputs once (y = s_h o H y'); the intermediate order is natural (P_e = identity:
           one K per expert, no per-region allocation to sort for).
  scales   on the rotated side, as the record stores them: rs per rotated output channel x cs per 128-block of rotated
           input channels (W' = code . tscale_K . cs . rs), instead of EXL3's natural-basis per-channel su / sv (which
           do not commute with the Hadamard: no record of the engine can hold them, and per-expert hidden-side vectors
           would cost the engine 12 extra rotations + int8 passes of the token per layer on the routing-critical path;
           measured on real weights). The LDLQ runs in the metric of the scaled code space,
           H_z = diag(cs) Hr diag(cs) — exact, and free: cs is constant on each 128-row LDLQ buffer, so only the
           cross-buffer feedback is scaled (ldlq_batch rscale); the refit fits rs in closed form per output channel and
           cs by one (k/128)^2 solve.
Orientation as in exllamav3: a weight is (k = in_features, n = out_features); the CEEPUQ tile (rt, ct) is out rows
[16 rt, +16) x in cols [16 ct, +16) in CEEPUQ sequence order (ceepuq.h seq_pos). Stored per matrix: trellis
[n / 16, k / 16, 32 K] uint8 (tiles in (row tile, col tile) order, ceepuq.h pack_symbols; K >= 3: row tiles (2i, 2i + 1)
one paired ring), rs [n] fp16, cs [k / 128] fp16. In the engine's N x Kd = n x k orientation the rotated weight is
W'[r][c] = code[r][c] * ((tscale_K * cs[c / 128]) * rs[r]) (fp32, decode_matrix's association) and the natural one
W = diag(sv) H W' H diag(su) with su / sv the layer's sign vectors of the two sides.
"""
from __future__ import annotations

import ctypes
import math
import os

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
TABLES = os.path.join(HERE, "tables", "ceepuq_tables_s256.bin")  # the recipe's tables (s256 at K = 3)

HAD = 128
SIGMA_REG = 0.025
CODEBOOK_SCALE = 1.0
RING = 2          # CEEPUQ v4 paired rings (K = 3, 4): LDLQ tiles (2i, 2i + 1) of one strip step as one 512-symbol ring
OUT_SCALES_MAX_RATIO = 1.05
BUF_SIZE_K = 128
LDLQ_DRIFT = {1: 1.08, 1.5: 1.035, 2: 1.018, 2.5: 1.009, 3: 1.004}   # exllamav3's (Qwen3-8B measurement)
# Hessian weight of each calibration sequence's first token, the attention sink:
# attention reads it at every position, the calibration Hessian counts it once per sequence; its hidden state lives on a
# few massive natural dims, a direction the plain H leaves almost free (Qwen3-0.6B K3: v_proj sink output rel err 0.86
# vs EXL3 0.20; this weight makes the error there expensive for +0.6 % plain H-error). Pure calibration: no format or
# engine change. The capture weights position 0 of every sequence's rows by SINK_WEIGHT in every Hessian it feeds.
SINK_WEIGHT = 256.0
BASIS_SEED = 0x435055510001  # the layer files' default seed (LayerHeader::seed, kernels/cpu/ceepuq.h kDefaultSeed)
SCALE_ITERS = 2            # rs / cs alternations
CONVENTION = "xeno-ceepuq-v4"  # pass-1 metadata: the layers are engine records (xeno-ceepuq-import checks it)


# ---------------------------------------------------------------------------------------------------------------- code


def seq_order(K: int) -> list[int]:
    """order[t] = c * 16 + r of sequence position t (ceepuq.h seq_rc: r = out row, c = in col of the tile)."""
    out = []
    for t in range(256):
        if K == 4:
            r, c = (t >> 3) & 15, 4 * ((t >> 1) & 3) + 2 * (t >> 7) + (t & 1)
        else:
            r, c = t >> 4, t & 15
        out.append(c * 16 + r)
    return out


_M64 = (1 << 64) - 1


def basis_signs(seed: int, layer: int, side: int, n: int) -> torch.Tensor:
    """ceepuq::basis_signs: +-1 [n] fp32 from splitmix64(seed ^ layer << 40 ^ side << 32 ^ i), bit 0 set -> -1."""
    out = []
    for i in range(n):
        z = (seed ^ (layer << 40) ^ (side << 32) ^ i) & _M64
        z = (z + 0x9E3779B97F4A7C15) & _M64
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _M64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _M64
        z ^= z >> 31
        out.append(-1.0 if z & 1 else 1.0)
    return torch.tensor(out, dtype=torch.float32)


def sink_row_weights(offsets, n: int, w: float = SINK_WEIGHT, device="cpu") -> torch.Tensor:
    """sqrt of the per-row Hessian weight [n] of a token stream made of sequences [offsets[i], offsets[i + 1]): w at each
    sequence's first row, 1 elsewhere (multiply rows by it before x^T x)."""
    s = torch.ones(n, dtype=torch.float32, device=device)
    s[torch.as_tensor(list(offsets[:-1]), dtype=torch.long, device=device)] = w ** 0.5
    return s


def fnv1a64_file(path: str) -> str:
    """FNV-1a 64 of a file's bytes as 16 hex digits (pass-1 metadata of the tables file; xeno-ceepuq-import checks it)."""
    h = 0xCBF29CE484222325
    for c in open(path, "rb").read():
        h = ((h ^ c) * 0x100000001B3) & _M64
    return f"{h:016x}"


class LayerBasis:
    """The engine's two sign vectors of one layer (ceepuq.h basis_signs; LayerHeader seed / layer): s_h [D] (side 0), s_i
    [I] (side 1). Per matrix (in-signs, out-signs): w1, w3 (s_h, s_i); w2 (s_i, s_h)."""

    def __init__(self, seed: int, layer: int, D: int, I: int, device="cpu"):
        self.seed, self.layer = seed, layer
        self.s_h = basis_signs(seed, layer, 0, D).to(device)
        self.s_i = basis_signs(seed, layer, 1, I).to(device)

    def signs(self, which: str):
        return (self.s_h, self.s_i) if which in ("w1", "w3") else (self.s_i, self.s_h)


class CEEPUQCoder:
    """The CEEPUQ encoder / packer / reference decoder (C ABI, ctypes) on torch tensors: build/libceepuq_py.so is the GPU
    Viterbi on device tensors (CMake target ceepuq_py); build/libceepuq_cpu.so is its host twin (CMake target ceepuq_cpu:
    the scalar Viterbi with the GPU's arithmetic, ceepuq::viterbi_ref; tests and small studies) on CPU tensors. lib
    default: $CEEPUQ_LIB, else build/libceepuq_py.so."""

    rings = True  # quantize_tiles takes ring (CEEPUQ v4 paired rings)

    def __init__(self, tables=TABLES, lib=None, max_tiles=1024,
                 device=0):
        lib = lib or os.environ.get("CEEPUQ_LIB") or os.path.join(REPO, "build/libceepuq_py.so")
        self.tables = tables
        self.lib = ctypes.CDLL(lib)
        L = self.lib
        self.host = hasattr(L, "ceepuq_is_host") and L.ceepuq_is_host() == 1
        L.ceepuq_create.restype = ctypes.c_void_p
        L.ceepuq_create.argtypes = [ctypes.c_int, ctypes.c_int]
        L.ceepuq_load_tables.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
        L.ceepuq_codebook.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        L.ceepuq_encode.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                 ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        L.ceepuq_pack.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p]
        L.ceepuq_unpack.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
        L.ceepuq_decode_tiles.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p,
                                       ctypes.c_int]
        if self.host:
            self.dev = torch.device("cpu")
        else:
            self.dev = torch.device("cuda", device)
            torch.cuda.init()
        self.h = L.ceepuq_create(max_tiles, device)
        sc = (ctypes.c_float * 5)()
        L.ceepuq_load_tables(self.h, tables.encode(), sc)
        self.scale = {K: float(sc[K]) for K in (2, 3, 4)}   # exact: the tables' fp32 scales
        L.ceepuq_s256.restype = ctypes.c_int
        L.ceepuq_s256.argtypes = [ctypes.c_void_p]
        self.s256 = bool(L.ceepuq_s256(self.h))  # K = 3 values 4 t[p & 63] + p - 128 (kernels/cpu/ceepuq.h)
        self.cb, self.order, self.iorder = {}, {}, {}
        for K in (2, 3, 4):
            cb = torch.empty(65536, dtype=torch.int16, device="cpu")  # code values (s256 K = 3: beyond int8)
            L.ceepuq_codebook(self.h, K, ctypes.c_void_p(cb.data_ptr()))
            self.cb[K] = cb.to(self.dev).float() * self.scale[K]          # state label -> N(0, 1) units
            o = torch.tensor(seq_order(K), dtype=torch.long, device="cpu")
            self.order[K] = o.to(self.dev)
            self.iorder[K] = torch.argsort(o).to(self.dev)

    def sync(self):
        if not self.host:
            torch.cuda.synchronize()

    def quantize_tiles(self, tiles: torch.Tensor, K: int, ring: int = 1):
        """tiles [n, 256] fp32 (on the coder's device) in the c * 16 + r layout (exllamav3's tile view of a (k, n)
        strip). ring = 2: tiles (2i, 2i + 1) are coded as one paired ring (n even). Returns (quantized tiles in the
        same layout, states [n, 256] int16 in sequence order)."""
        n = tiles.size(0)
        assert n % ring == 0
        x = (tiles[:, self.order[K]] / self.scale[K]).contiguous()
        st = torch.empty((n, 256), dtype=torch.int16, device=self.dev)
        err = torch.empty(n // ring, dtype=torch.float32, device=self.dev)
        self.sync()
        self.lib.ceepuq_encode(self.h, ctypes.c_void_p(x.data_ptr()), n, K, 1, ctypes.c_void_p(st.data_ptr()),
                            ctypes.c_void_p(err.data_ptr()), ring)
        q = self.cb[K][st.int() & 0xFFFF]
        return q[:, self.iorder[K]], st

    def pack(self, states: torch.Tensor, K: int) -> torch.Tensor:
        """states [..., 256] int16 -> [..., 32 K] uint8 (host)."""
        s = states.cpu().contiguous()
        n = s.numel() // 256
        out = torch.empty(*s.shape[:-1], 32 * K, dtype=torch.uint8, device="cpu")
        self.lib.ceepuq_pack(ctypes.c_void_p(s.data_ptr()), n, K, ctypes.c_void_p(out.data_ptr()))
        return out

    def decode_codes(self, tb: torch.Tensor, K: int, ring: int = 1) -> torch.Tensor:
        """Reference decoder of packed tiles [..., 32 K] uint8 -> integer code values [..., 256] int16 (table units;
        s256 K = 3: up to |636|) in the c * 16 + r layout (the format definition, independent of the encoder's
        labels). ring = 2: flat tiles (2i, 2i + 1) are pairs."""
        t = tb.cpu().contiguous()
        n = t.numel() // (32 * K)
        codes = torch.empty(*t.shape[:-1], 256, dtype=torch.int16, device="cpu")
        self.lib.ceepuq_decode_tiles(self.h, ctypes.c_void_p(t.data_ptr()), n, K, ctypes.c_void_p(codes.data_ptr()), ring)
        return codes[..., self.iorder[K].cpu()]

    def decode_bytes(self, tb: torch.Tensor, K: int, ring: int = 1) -> torch.Tensor:
        """decode_codes in N(0, 1) units (code x tscale_K)."""
        return self.decode_codes(tb, K, ring).float() * self.scale[K]


def ring_of(coder, K: int, tn: int) -> int:
    """Ring length (tiles) of a strip step with tn output tiles: paired rings at K = 3, 4 (ceepuq.h ring_partner: the
    engine pairs row tiles (2i, 2i + 1) of every integer-rate K = 3, 4 region); K = 2 keeps 256-symbol rings."""
    return RING if getattr(coder, "rings", False) and tn % RING == 0 and K >= 3 else 1


# ----------------------------------------------------------------------------------------------------- linear algebra

_had = {}


def hadamard(device, n=HAD):
    h = _had.get(device)
    if h is None:
        m = torch.ones(1, 1, dtype=torch.float32, device="cpu")
        while m.size(0) < n:
            m = torch.cat([torch.cat([m, m], 1), torch.cat([m, -m], 1)], 0)
        h = _had[device] = (m / math.sqrt(n)).to(device)
    return h


def had_l(x: torch.Tensor) -> torch.Tensor:
    """P x along the first dim (blockwise 128); x [k, n] or [B, k, n]."""
    P = hadamard(x.device)
    s = x.shape
    return (P @ x.reshape(*s[:-2], s[-2] // HAD, HAD, s[-1])).reshape(s)


def had_r(x: torch.Tensor) -> torch.Tensor:
    """x P along the last dim."""
    P = hadamard(x.device)
    s = x.shape
    return (x.reshape(*s[:-1], s[-1] // HAD, HAD) @ P).reshape(s)


def block_ldl(H: torch.Tensor, b: int = 16) -> torch.Tensor:
    """exllamav3 block_ldl + finalize's zero diagonal: L with identity diagonal blocks, then the scalar diagonal
    zeroed (so the diagonal blocks are 0). Retries with 2 x sigma_reg extra damping like exllamav3."""
    n = H.size(0)
    m = n // b
    for attempt in range(11):
        try:
            L = torch.linalg.cholesky(H)
            break
        except torch.linalg.LinAlgError:
            if attempt == 10:
                raise
            H = H.clone()
            H.diagonal().add_(2.0 * SIGMA_REG * H.diagonal().mean())
    DL = torch.diagonal(L.reshape(m, b, m, b), dim1=0, dim2=2).permute(2, 0, 1)
    DL = torch.linalg.inv(DL)
    L = torch.einsum("nmi,mij->nmj", L.view(n, m, b), DL).reshape(n, n)   # each block column times its inverse
    Lb = L.view(m, b, m, b).permute(0, 2, 1, 3)
    dr = torch.arange(m, device=L.device)
    Lb[dr, dr] = torch.eye(b, device=L.device, dtype=L.dtype)
    L = L.contiguous()
    L.diagonal().zero_()
    return L


def finalize_H(H: torch.Tensor, count: float, su: torch.Tensor):
    """(damped H in the original basis, rotated H = P diag(su) H diag(su) P, its block LDL factor L). H is summed
    x x^T over `count` rows; su: the input-side signs [k] (+-1)."""
    H = H / max(count, 1e-30)
    diag_mean = H.diagonal().mean().item()
    if not math.isfinite(diag_mean) or diag_mean < 1e-20:
        raise ValueError(f"degenerate Hessian (mean diag {diag_mean})")
    H.diagonal().add_(SIGMA_REG * diag_mean)
    su = su.view(-1, 1).to(H.device, torch.float32)
    Hr = H * su.T
    Hr = had_r(Hr)
    Hr = Hr * su
    Hr = had_l(Hr)
    L = block_ldl(Hr)
    return H, Hr, L


def block_rms(x: torch.Tensor, dim: int, keepdim: bool = False) -> torch.Tensor:
    return x.square().mean(dim=dim, keepdim=keepdim).sqrt()


def out_scales_ratio(ocs: torch.Tensor, sens: torch.Tensor):
    e = ocs.flatten().double().square()
    s = sens.flatten().to(e.device).double()
    den = s.mean() * e.mean()
    if not torch.isfinite(s).all() or not torch.isfinite(den) or den.item() <= 0.0:
        return None
    return ((s * e).mean() / den).item()


def sample_scale_tiles(w: torch.Tensor, width: int = 3) -> torch.Tensor:
    """exllamav3 sample_scale_tiles: a wrapped diagonal of tiles + the highest / lowest RMS tiles (c * 16 + r)."""
    dev = w.device
    tk, tn = w.size(0) // 16, w.size(1) // 16
    w4 = w.view(tk, 16, tn, 16)
    dl = max(tk, tn)
    ii = torch.arange(dl, device=dev).repeat_interleave(width)
    ww = torch.arange(width, device=dev).repeat(dl)
    kk, nn = ii % tk, (ii + ww) % tn
    nx = min(max(8, (dl * width) // 16), (tk * tn + 1) // 2)
    ms = w4.square().mean(dim=(1, 3)).flatten()
    idx = torch.cat((torch.topk(ms, nx).indices, torch.topk(ms, nx, largest=False).indices))
    tiles = w4[torch.cat((kk, idx // tn)), :, torch.cat((nn, idx % tn)), :]
    return tiles.reshape(-1, 256).contiguous()


def g_scale_search(coder: CEEPUQCoder, samples: list[torch.Tensor], K: int) -> list[float]:
    """exllamav3 g_scale_search_batch with CEEPUQ tiles: coarse grid on every third tile, fine grid + parabola."""
    def eval_pairs(pairs, sets):
        batch = torch.cat([sets[t] * s for t, s in pairs])
        q, _ = coder.quantize_tiles(batch, K)
        out, off = [], 0
        for t, s in pairs:
            c = sets[t].size(0)
            out.append((q[off:off + c] / s - sets[t]).square().mean().item())
            off += c
        return out

    n = len(samples)
    coarse = [0.1 + 0.2 * i for i in range(10)]
    subs = [s[::3] for s in samples]
    m1 = eval_pairs([(t, s) for t in range(n) for s in coarse], subs)
    centers = [coarse[min(range(10), key=lambda i: m1[t * 10 + i])] for t in range(n)]
    step = 0.075
    fine = [[c + step * (i - 2) for i in range(5)] for c in centers]
    m2 = eval_pairs([(t, s) for t in range(n) for s in fine[t]], samples)
    res = []
    for t in range(n):
        y = m2[t * 5:(t + 1) * 5]
        b = min(range(5), key=lambda i: y[i])
        off = 0.0
        if 0 < b < 4:
            den = y[b - 1] - 2.0 * y[b] + y[b + 1]
            off = max(-0.5, min(0.5, 0.5 * (y[b - 1] - y[b + 1]) / den)) if den > 0 else 0.0
        res.append(max(fine[t][b] + off * step, 0.01))
    return res


def ldlq_batch(coder: CEEPUQCoder, W: torch.Tensor, Lu: torch.Tensor, lmap: torch.Tensor, K: int,
               rscale: torch.Tensor | None = None):
    """exllamav3 ldlq for B matrices at once (one encoder call per 16-row step for all of them).
    W [B, k, n] regularized weights; Lu [U, k, k] the distinct LDL factors, lmap [B] the factor of each matrix
    (tensors sharing an input Hessian share L, as in exllamav3). rscale [B, k]: per input row scale c of each matrix's
    code space, constant on every 128-row buffer (the engine basis' cs): the factor of H_z = diag(c) Hr diag(c) is
    L_z = diag(c) L diag(c)^-1, which is L inside a buffer and L scaled by c_buffer / c_row across buffers.
    Returns (Wq [B, k, n], states [B, k/16, n/16, 256])."""
    B, k, n = W.shape
    tn = n // 16
    ring = ring_of(coder, K, tn)
    prod = torch.zeros_like(W)
    Wq = torch.zeros_like(W)
    enc = torch.empty((B, k // 16, tn, 256), dtype=torch.int16, device=W.device)
    for j in range(k, 0, -BUF_SIZE_K):
        i = j - BUF_SIZE_K
        bW, bL = W[:, i:j], Lu[:, i:j][lmap]                                  # [B, 128, k]
        for bj in range(BUF_SIZE_K, 0, -16):
            bi = bj - 16
            err = bW[:, bj:] - Wq[:, i + bj:j]
            Lc = bL[:, bj:, i + bi:i + bj]                                    # [B, m, 16]
            comp = prod[:, i + bi:i + bj] + torch.bmm(Lc.transpose(1, 2), err)
            rows = bW[:, bi:bj] + comp                                        # [B, 16, n]
            tiles = rows.reshape(B, 16, tn, 16).permute(0, 2, 1, 3).reshape(B * tn, 256)
            # paired rings: tiles (2i, 2i + 1) of a matrix = output row tiles 2i, 2i + 1 of this strip step
            q, st = coder.quantize_tiles(tiles, K, ring) if ring > 1 else coder.quantize_tiles(tiles, K)
            Wq[:, i + bi:i + bj] = q.view(B, tn, 16, 16).permute(0, 2, 1, 3).reshape(B, 16, n)
            enc[:, (i + bi) // 16] = st.view(B, tn, 256)
        fb = torch.bmm(bL.transpose(1, 2), W[:, i:j] - Wq[:, i:j])
        if rscale is not None:
            fb *= (rscale[:, i:i + 1] / rscale).unsqueeze(2)
        prod += fb
    return Wq, enc


def block_trace(A: torch.Tensor, H: torch.Tensor) -> float:
    """trace(A^T H A)."""
    return (A * (H @ A)).sum().item()


# ------------------------------------------------------------------------------------------- engine basis (the recipe)


def rotate(W: torch.Tensor, su: torch.Tensor, sv: torch.Tensor) -> torch.Tensor:
    """Rotated basis of a natural (k, n) weight: Wr = P diag(su) W diag(sv) P (the engine's W' transposed)."""
    return had_l(had_r(W * su.view(-1, 1) * sv.view(1, -1)))


def unrotate(Wr: torch.Tensor, su: torch.Tensor, sv: torch.Tensor) -> torch.Tensor:
    """Natural (k, n) weight of a rotated one: W = diag(su) P Wr P diag(sv)."""
    return had_r(had_l(Wr)) * su.view(-1, 1) * sv.view(1, -1)


def engine_scales(Wr: torch.Tensor, iters: int = SCALE_ITERS):
    """Separable scales of a rotated (k, n) weight as the engine stores them: rs [n] per output channel (RMS over the inputs) x cs
    [k / 128] per input block, alternated `iters` times starting at cs = 1. All-zero channels / blocks get scale 1 for
    the normalisation (their codes are 0; the refit sets their scale)."""
    k, n = Wr.shape
    nb = k // HAD
    W3 = Wr.view(nb, HAD, n)
    cs = torch.ones(nb, device=Wr.device)
    for _ in range(iters):
        rs = (W3 / cs.view(nb, 1, 1)).square().mean(dim=(0, 1)).sqrt()
        rs = torch.where(rs > 1e-30, rs, torch.ones_like(rs))
        cs = (W3 / rs.view(1, 1, n)).square().mean(dim=(1, 2)).sqrt()
        cs = torch.where(cs > 1e-30, cs, torch.ones_like(cs))
    return rs, cs


def engine_rot(codes: torch.Tensor, ts: float, rs: torch.Tensor, cs: torch.Tensor) -> torch.Tensor:
    """The rotated (k, n) weight exactly as ceepuq::decode_matrix computes it (fp32, its association):
    W'[r][c] = code * ((tscale_K * cs[c / 128]) * rs[r]); codes (k, n) integer table units, rs / cs fp16."""
    k, n = codes.shape
    c = (torch.tensor(ts, dtype=torch.float32, device=cs.device) * cs.float()).repeat_interleave(HAD)       # fp32 tscale * cs
    return codes.float() * (c.view(k, 1) * rs.float().view(1, n))


def refit_engine(Wr: torch.Tensor, Q: torch.Tensor, H: torch.Tensor, rs: torch.Tensor, cs: torch.Tensor,
                 rounds: int = 2):
    """exllamav3 refit_scales for the engine's scales: Wq = diag(cs_k) Q diag(rs) with Q the codes (N(0, 1) units),
    fitted to the rotated target Wr in the rotated Hessian Hr (= the original metric: the basis change is orthogonal).
    rs per output column in closed form; cs by the normal equations of the k / 128 block scalars,
    A = blocksum((M M^T) o H), b = blocksum(rowsum(M o H Wr)), M = Q diag(rs). Damping share sigma / (1 + sigma)
    taken out of H for the reported errors only. Returns (rs, cs, error before, error after)."""
    k, n = Q.shape
    nb = k // HAD
    d_off = SIGMA_REG / (1.0 + SIGMA_REG) * H.diagonal().mean().item()
    He = H.clone()
    He.diagonal().sub_(d_off)
    HW = H @ Wr
    den_ref = (Wr * (He @ Wr)).sum().item()

    def err(rs_, cs_):
        E = Wr - Q * cs_.repeat_interleave(HAD).view(k, 1) * rs_.view(1, n)
        return (E * (He @ E)).sum().item() / max(den_ref, 1e-30)

    e0 = err(rs, cs)
    for _ in range(rounds):
        Q1 = Q * cs.repeat_interleave(HAD).view(k, 1)
        num, dn = (Q1 * HW).sum(0), (Q1 * (H @ Q1)).sum(0)
        rs = torch.where(dn > 1e-30, num / dn.clamp(min=1e-30), rs)
        M = Q * rs.view(1, n)
        A = ((M @ M.T) * H).view(nb, HAD, nb, HAD).sum(dim=(1, 3))
        b_ = (M * HW).sum(1).view(nb, HAD).sum(1)
        A.diagonal().add_(1e-6 * A.diagonal().mean())
        c = torch.linalg.solve(A, b_)
        cs = torch.where(torch.isfinite(c) & (c > 0), c, cs)
    return rs, cs, e0, err(rs, cs)


class HData:
    """One input Hessian shared by the tensors it feeds (exllamav3 H_data): summed x x^T, the row count and the input
    signs (the layer's engine-basis vector of that side)."""

    def __init__(self, H: torch.Tensor, count: float, signs: torch.Tensor | None = None, seed: int | None = None):
        assert (signs is None) != (seed is None)
        self.H_sum, self.count, self.signs, self.seed = H, count, signs, seed
        self.done = False

    def finalize(self):
        if not self.done:
            dev = self.H_sum.device
            if self.signs is None:   # exllamav3's random input signs
                g = torch.Generator(device=dev).manual_seed(self.seed)
                k = self.H_sum.size(0)
                self.signs = (torch.randn(k, generator=g, device=dev, dtype=torch.float32).sign() + 1e-5).sign()
            self.H, self.Hr, self.L = finalize_H(self.H_sum, self.count, self.signs)
            self.su = self.signs.view(-1, 1).to(dev, torch.float32)
            del self.H_sum
            self.done = True
        return self


def quantize_group(coder: CEEPUQCoder, weights: list[torch.Tensor], hdata: list[HData], K: int,
                   out_signs: list[torch.Tensor], refit: bool = True, keep_rot: bool = False):
    """Quantize B tensors of one shape at one K into engine records. weights[i]: (k, n) fp32 (coder device), natural
    basis (in, out); hdata[i]: its input Hessian with the layer's input-side signs; out_signs[i]: the layer's
    output-side signs [n]. Returns per tensor dict(trellis [n/16, k/16, 32K] uint8, rs [n] fp16, cs [k/128] fp16 (cpu),
    Wq: the natural (k, n) fp32 weight the engine computes with — decoded from the stored bytes and fp16 scales,
    proxy (rotated-domain, before refit), err_before / err_after refit (H metric), g; keep_rot: Wrot, the rotated
    (k, n) weight bit-identical to ceepuq::decode_matrix of the record, transposed)."""
    B = len(weights)
    drift = LDLQ_DRIFT.get(float(K), 1.0)
    Qs, rss, css, Ls = [], [], [], []
    for i in range(B):
        hd = hdata[i].finalize()
        Wr = rotate(weights[i], hd.su, out_signs[i].to(weights[i].device))
        rs, cs = engine_scales(Wr)
        Qs.append(Wr / (cs.repeat_interleave(HAD).view(-1, 1) * rs.view(1, -1)))
        rss.append(rs), css.append(cs), Ls.append(hd.L)
        del Wr
    gs = g_scale_search(coder, [sample_scale_tiles(q) * drift for q in Qs], K)
    for i in range(B):
        Qs[i] *= gs[i]
        css[i] = css[i] / gs[i]
    W = torch.stack(Qs)
    del Qs
    rscale = torch.stack([c.repeat_interleave(HAD) for c in css])
    uniq = {}
    for x in Ls:
        uniq.setdefault(id(x), (len(uniq), x))
    Lu = torch.stack([x for _, x in uniq.values()])
    lmap = torch.tensor([uniq[id(x)][0] for x in Ls], device=W.device)
    Wq, enc = ldlq_batch(coder, W, Lu, lmap, K, rscale)
    del Lu
    k, n = W.shape[1:]
    tn = n // 16
    ring = ring_of(coder, K, tn)
    res = []
    for i in range(B):
        hd = hdata[i]
        c = rscale[i].view(k, 1)
        proxy = block_trace((W[i] - Wq[i]) * c, hd.Hr) / max(block_trace(W[i] * c, hd.Hr), 1e-8)   # H_z metric
        rs, cs, e0, e1 = rss[i], css[i], None, None
        if refit:
            Wr = rotate(weights[i], hd.su, out_signs[i].to(W.device))
            rs, cs, e0, e1 = refit_engine(Wr, Wq[i], hd.Hr, rs, cs)
            del Wr
        rs16, cs16 = rs.half().cpu(), cs.half().cpu()
        if not (torch.isfinite(rs16).all() and torch.isfinite(cs16).all() and (cs16 != 0).all()):
            raise ValueError(f"scales out of fp16 range (rs {rs.abs().max().item():.3g}, cs {cs.min().item():.3g} .. "
                             f"{cs.max().item():.3g})")
        trellis = coder.pack(enc[i].transpose(0, 1).contiguous(), K)        # (row tile = out, col tile = in)
        # the stored bytes through the format's reference decoder (row tiles 2i, 2i + 1 adjacent per column tile)
        codes = coder.decode_codes(trellis.transpose(0, 1).contiguous(), K, ring).transpose(0, 1)    # [tn, tk, 256]
        codes = codes.reshape(tn, k // 16, 16, 16).permute(1, 2, 0, 3).reshape(k, n)
        if not torch.equal(codes.to(Wq.device).float() * coder.scale[K], Wq[i]):
            raise RuntimeError("stored tiles do not decode to the LDLQ's quantized weights (ring / pairing mismatch)")
        Wrot = engine_rot(codes, coder.scale[K], rs16, cs16).to(W.device)
        Wn = unrotate(Wrot, hd.su, out_signs[i].to(W.device))
        r = dict(trellis=trellis, rs=rs16, cs=cs16, Wq=Wn, proxy=proxy, err_before=e0, err_after=e1, g=gs[i])
        if keep_rot:
            r["Wrot"] = Wrot
        res.append(r)
    return res


def layer_tables(meta: dict, extra_dirs=()) -> str:
    """The tables file a pass-1 layer was encoded with: its tables_path if that file exists and matches, else the file
    in recipe/tables/ or extra_dirs whose FNV-1a 64 is the layer's."""
    want = meta.get("tables_fnv1a64")
    cands = [meta.get("tables_path") or ""] + [os.path.join(d, n) for d in (os.path.dirname(TABLES), *extra_dirs)
                                                for n in sorted(os.listdir(d)) if n.endswith(".bin")]
    for c in cands:
        if c and os.path.isfile(c) and (not want or fnv1a64_file(c) == want):
            return c
    raise FileNotFoundError(f"no tables file with FNV-1a 64 {want} among {cands}")

def layer_meta(l: int, coder: CEEPUQCoder, seed: int, D: int, I: int, E: int) -> dict:
    """pass 1's layer_XX.json header: what xeno-ceepuq-import checks before it copies a layer into L<l>.ceepuq."""
    return {"layer": l, "convention": CONVENTION, "seed": hex(seed), "D": D, "I": I, "E": E, "K": {}, "experts": {},
            "ring": RING, "tables": os.path.basename(coder.tables), "tables_path": os.path.abspath(coder.tables),
            "tables_fnv1a64": fnv1a64_file(coder.tables), "s256": coder.s256}


def quantize_experts(coder: CEEPUQCoder, basis: LayerBasis, K: int, nat: list, hess: list, keep_rot: bool = False):
    """pass 1's quantization of a batch of experts at one K. nat[j] = (W1, W3, W2) natural (out, in) fp32, hess[j] =
    (H_gu, H_d, count): w1 / w3 share H_gu (one LDL) with the hidden-side input signs, w2 takes H_d with the
    intermediate-side ones (one quantize_group call per side). Returns [(r_w1, r_w3, r_w2)] quantize_group dicts."""
    gu_w, gu_h, d_w, d_h = [], [], [], []
    for (W1, W3, W2), (H_gu, H_d, cnt) in zip(nat, hess):
        hgu = HData(H_gu, cnt, signs=basis.s_h)
        gu_w += [W1.t().contiguous(), W3.t().contiguous()]
        gu_h += [hgu, hgu]
        d_w.append(W2.t().contiguous())
        d_h.append(HData(H_d, cnt, signs=basis.s_i))
    r_gu = quantize_group(coder, gu_w, gu_h, K, [basis.s_i] * len(gu_w), keep_rot=keep_rot)
    del gu_w, gu_h
    r_d = quantize_group(coder, d_w, d_h, K, [basis.s_h] * len(d_w), keep_rot=keep_rot)
    return [(r_gu[2 * j], r_gu[2 * j + 1], r_d[j]) for j in range(len(nat))]


def expert_tensors(l: int, e: int, rs3) -> dict:
    """pass 1's safetensors entries of one expert: layers.l.ffn.experts.e.{w1,w3,w2}.{trellis,rs,cs}."""
    out = {}
    for p, r in zip(("w1", "w3", "w2"), rs3):
        k = f"layers.{l}.ffn.experts.{e}.{p}."
        out[k + "trellis"], out[k + "rs"], out[k + "cs"] = r["trellis"], r["rs"], r["cs"]
    return out


def decode_stored(coder: CEEPUQCoder, trellis: torch.Tensor, rs: torch.Tensor, cs: torch.Tensor, K: int,
                  su: torch.Tensor, sv: torch.Tensor, device="cuda") -> torch.Tensor:
    """Natural (k, n) weight of stored engine-basis tensors (trellis [n/16, k/16, 32K], rs [n], cs [k/128] fp16; su /
    sv the layer's input / output side signs, LayerBasis.signs) via the format's reference decoder: what the engine
    computes with (the rotated part bit-identical to ceepuq::decode_matrix)."""
    tn, tk = trellis.shape[:2]
    codes = coder.decode_codes(trellis.transpose(0, 1).contiguous(), K, ring_of(coder, K, tn)).transpose(0, 1)
    codes = codes.reshape(tn, tk, 16, 16).permute(1, 2, 0, 3).reshape(tk * 16, tn * 16)
    return unrotate(engine_rot(codes, coder.scale[K], rs, cs).to(device), su.to(device), sv.to(device))


def decode_raw_cpu(coder: CEEPUQCoder, trellis: torch.Tensor, K: int) -> torch.Tensor:
    """decode_stored's host half (thread-safe: the C decoder only reads its tables; ctypes drops the GIL): raw tile
    codes [tk, tn, 256] int16 in the decoder's own symbol order (decode_codes before its iorder gather)."""
    tn = trellis.shape[0]
    t = torch.from_numpy(np.ascontiguousarray(trellis.numpy().transpose(1, 0, 2)))   # numpy: no OpenMP fan-out per call
    codes = torch.empty(*t.shape[:-1], 256, dtype=torch.int16)
    coder.lib.ceepuq_decode_tiles(coder.h, ctypes.c_void_p(t.data_ptr()), t.numel() // (32 * K), K,
                               ctypes.c_void_p(codes.data_ptr()), ring_of(coder, K, tn))
    return codes


def decode_raw_finish(coder: CEEPUQCoder, raw: torch.Tensor, rs: torch.Tensor, cs: torch.Tensor, K: int,
                      su: torch.Tensor, sv: torch.Tensor, device="cuda") -> torch.Tensor:
    """decode_stored's device half on decode_raw_cpu's output: the same gather / layout / fp32 products (elementwise,
    unfused: bit-identical to the host path), on the GPU."""
    c = raw.to(device, non_blocking=True)
    c = c[..., coder.iorder[K].to(device)].transpose(0, 1)
    tn, tk = c.shape[:2]
    c = c.reshape(tn, tk, 16, 16).permute(1, 2, 0, 3).reshape(tk * 16, tn * 16)
    return unrotate(engine_rot(c, coder.scale[K], rs.to(device), cs.to(device)), su.to(device), sv.to(device))


# ------------------------------------------------------------------------------------- per-region rates (record kmap)
# A matrix's kmap [n / 128, k / 128] holds the region rate in half bits (ceepuq.h: K2 = 4..8, a half rate alternates
# K2 / 2 and K2 / 2 + 1 by tile parity, tile_K); regions at K2 = 6, 8 code their row tiles (2i, 2i + 1) as one paired
# ring. Engine rows = n (output channels), engine columns = k (inputs): tile (rt, ct) = output tile rt, input tile ct.
# The stored trellis of such a matrix is one flat byte string: tiles in (rt, ct) order, 32 K bytes each.

def tile_k_map(kmap: torch.Tensor, tn: int, tk: int):
    """(per-tile K [tn, tk], ring-paired [tn, tk]) of a kmap [tn / 8, tk / 8] (ceepuq.h tile_K, ring_partner)."""
    K2 = kmap.long().repeat_interleave(8, 0).repeat_interleave(8, 1)
    assert K2.shape == (tn, tk), (tuple(K2.shape), tn, tk)
    rt = torch.arange(tn, device=K2.device).view(-1, 1)
    ct = torch.arange(tk, device=K2.device).view(1, -1)
    Kt = (K2 + ((rt + ct) & K2 & 1)) >> 1
    return Kt, (K2 == 6) | (K2 == 8)


def kmap_uniform(kmap: torch.Tensor) -> int:
    """K of a kmap with one integer rate everywhere, else 0."""
    v = int(kmap.flatten()[0])
    return v // 2 if v % 2 == 0 and bool((kmap == v).all()) else 0


def kmap_bits(kmap: torch.Tensor) -> float:
    """Code bits per weight of a kmap (every region has the same weight count)."""
    return float(kmap.double().mean()) / 2.0


def g_scale_search_k2(coder: CEEPUQCoder, samples: list[torch.Tensor], K2s: list[int]) -> list[float]:
    """g_scale_search for region rates in half bits: an integer rate is g_scale_search at its K; a half rate scores each
    scale by the mean of its K2 / 2 and K2 / 2 + 1 errors (its tiles alternate the two)."""
    out = [0.0] * len(samples)
    for v in sorted(set(K2s)):
        idx = [i for i, x in enumerate(K2s) if x == v]
        if v % 2 == 0:
            for i, g in zip(idx, g_scale_search(coder, [samples[i] for i in idx], v // 2)):
                out[i] = g
            continue
        lo, hi = v // 2, v // 2 + 1

        def eval_pairs(pairs, sets):
            batch = torch.cat([sets[t] * s for t, s in pairs])
            res = []
            for K in (lo, hi):
                q, _ = coder.quantize_tiles(batch, K)
                r, off = [], 0
                for t, s in pairs:
                    c = sets[t].size(0)
                    r.append((q[off:off + c] / s - sets[t]).square().mean().item())
                    off += c
                res.append(r)
            return [(a + b) / 2 for a, b in zip(*res)]

        sm = [samples[i] for i in idx]
        n = len(sm)
        coarse = [0.1 + 0.2 * i for i in range(10)]
        subs = [s[::3] for s in sm]
        m1 = eval_pairs([(t, s) for t in range(n) for s in coarse], subs)
        centers = [coarse[min(range(10), key=lambda i: m1[t * 10 + i])] for t in range(n)]
        step = 0.075
        fine = [[c + step * (i - 2) for i in range(5)] for c in centers]
        m2 = eval_pairs([(t, s) for t in range(n) for s in fine[t]], sm)
        for t in range(n):
            y = m2[t * 5:(t + 1) * 5]
            b = min(range(5), key=lambda i: y[i])
            off = 0.0
            if 0 < b < 4:
                den = y[b - 1] - 2.0 * y[b] + y[b + 1]
                off = max(-0.5, min(0.5, 0.5 * (y[b - 1] - y[b + 1]) / den)) if den > 0 else 0.0
            out[idx[t]] = max(fine[t][b] + off * step, 0.01)
    return out


def ldlq_kmap(coder: CEEPUQCoder, W: torch.Tensor, Lu: torch.Tensor, lmap: torch.Tensor, Kt: torch.Tensor,
              Pt: torch.Tensor, rscale: torch.Tensor | None = None, record=None):
    """ldlq_batch with a K per tile: Kt / Pt [B, tn, tk] (tile_k_map of each matrix's kmap). Each strip step's tiles
    go to the encoder in one call per (K, ring) group of all B matrices; a uniform integer kmap is ldlq_batch's single
    call, bit for bit. record(tiles [m, 256], K): the LDLQ targets as the encoder gets them (c * 16 + r layout)."""
    B, k, n = W.shape
    tn = n // 16
    prod = torch.zeros_like(W)
    Wq = torch.zeros_like(W)
    enc = torch.empty((B, k // 16, tn, 256), dtype=torch.int16, device=W.device)
    groups = [(K, p) for K in (2, 3, 4) for p in (False, True)]
    for j in range(k, 0, -BUF_SIZE_K):
        i = j - BUF_SIZE_K
        bW, bL = W[:, i:j], Lu[:, i:j][lmap]
        for bj in range(BUF_SIZE_K, 0, -16):
            bi = bj - 16
            ct = (i + bi) // 16
            err = bW[:, bj:] - Wq[:, i + bj:j]
            Lc = bL[:, bj:, i + bi:i + bj]
            comp = prod[:, i + bi:i + bj] + torch.bmm(Lc.transpose(1, 2), err)
            rows = bW[:, bi:bj] + comp
            tiles = rows.reshape(B, 16, tn, 16).permute(0, 2, 1, 3).reshape(B * tn, 256)
            kk, pp = Kt[:, :, ct].reshape(-1), Pt[:, :, ct].reshape(-1)
            q_all = torch.empty_like(tiles)
            st_all = torch.empty((B * tn, 256), dtype=torch.int16, device=W.device)
            for K, p in groups:
                sel = torch.nonzero((kk == K) & (pp == p)).squeeze(1)
                if sel.numel() == 0:
                    continue
                t = tiles.index_select(0, sel)
                if record is not None:
                    record(t, K)
                q, st = coder.quantize_tiles(t, K, RING) if p else coder.quantize_tiles(t, K)
                q_all[sel] = q
                st_all[sel] = st
            Wq[:, i + bi:i + bj] = q_all.view(B, tn, 16, 16).permute(0, 2, 1, 3).reshape(B, 16, n)
            enc[:, ct] = st_all.view(B, tn, 256)
        fb = torch.bmm(bL.transpose(1, 2), W[:, i:j] - Wq[:, i:j])
        if rscale is not None:
            fb *= (rscale[:, i:i + 1] / rscale).unsqueeze(2)
        prod += fb
    return Wq, enc




def pack_kmap(coder: CEEPUQCoder, states: torch.Tensor, Kt: torch.Tensor) -> torch.Tensor:
    """states [tn, tk, 256] (rt, ct order) -> the flat trellis: tiles in (rt, ct) order, 32 K bytes each (host)."""
    tn, tk = Kt.shape
    Kf = Kt.reshape(-1).cpu()
    sizes = 32 * Kf
    off = torch.cumsum(sizes, 0) - sizes
    out = torch.zeros(int(sizes.sum()), dtype=torch.uint8, device="cpu")
    s = states.reshape(-1, 256)
    for K in (2, 3, 4):
        sel = torch.nonzero(Kf == K).squeeze(1)
        if sel.numel() == 0:
            continue
        b = coder.pack(s.index_select(0, sel.to(s.device)), K)                  # [m, 32 K]
        pos = (off[sel].view(-1, 1) + torch.arange(32 * K, device="cpu").view(1, -1)).reshape(-1)
        out[pos] = b.reshape(-1)
    return out


def decode_kmap_codes(coder: CEEPUQCoder, flat: torch.Tensor, kmap: torch.Tensor, k: int, n: int) -> torch.Tensor:
    """The format's reference decoder of a flat trellis: integer code values (k, n) int16 (table units per tile K)."""
    tn, tk = n // 16, k // 16
    Kt, Pt = tile_k_map(kmap.cpu(), tn, tk)
    Kf, Pf = Kt.reshape(-1), Pt.reshape(-1)
    sizes = 32 * Kf
    off = torch.cumsum(sizes, 0) - sizes
    codes = torch.empty(tn * tk, 256, dtype=torch.int16, device="cpu")
    flat = flat.cpu()
    for K in (2, 3, 4):
        for p in (False, True):
            sel = torch.nonzero((Kf == K) & (Pf == p)).squeeze(1)
            if sel.numel() == 0:
                continue
            if p:  # ring partners adjacent: (2i, ct), (2i + 1, ct)
                rt, ct = sel // tk, sel % tk
                key = ((rt // 2) * tk + ct) * 2 + (rt % 2)
                sel = sel[torch.argsort(key)]
            pos = (off[sel].view(-1, 1) + torch.arange(32 * K, device="cpu").view(1, -1)).reshape(-1)
            tb = flat[pos].view(-1, 32 * K)
            codes[sel] = coder.decode_codes(tb, K, RING if p else 1)
    return codes.view(tn, tk, 16, 16).permute(1, 2, 0, 3).reshape(k, n)


def tscale_map(coder: CEEPUQCoder, Kt: torch.Tensor) -> torch.Tensor:
    """(k, n) fp32 table scale of every weight from the per-tile K [tn, tk]."""
    sc = torch.tensor([0.0, 0.0, coder.scale[2], coder.scale[3], coder.scale[4]], dtype=torch.float32, device=Kt.device)
    return sc[Kt].t().repeat_interleave(16, 0).repeat_interleave(16, 1)


def engine_rot_kmap(codes: torch.Tensor, ts: torch.Tensor, rs: torch.Tensor, cs: torch.Tensor) -> torch.Tensor:
    """engine_rot with a table scale per weight (ts (k, n), tscale_map): W' = code * ((tscale_K * cs) * rs) in fp32,
    ceepuq::decode_matrix's association."""
    c = cs.float().repeat_interleave(HAD).view(-1, 1)
    return codes.float() * ((ts * c) * rs.float().view(1, -1))


def quantize_group_kmap(coder: CEEPUQCoder, weights: list[torch.Tensor], hdata: list[HData], kmaps: list[torch.Tensor],
                        out_signs: list[torch.Tensor], refit: bool = True, keep_rot: bool = False, record=None):
    """quantize_group with a kmap per tensor (kmaps[i] [n / 128, k / 128], K2 in 4..8). A uniform integer kmap takes
    quantize_group's global scale g folded into cs; any other kmap must be constant along k (rates by output-row region)
    and takes one g per rate, folded into the rs of that rate's rows (the rows of a region share its tiles' K). Returns
    per tensor dict(trellis flat uint8, kmap, rs, cs, Wq, proxy, err_before, err_after, g)."""
    B = len(weights)
    Qs, rss, css, Ls, gs = [], [], [], [], []
    for i in range(B):
        hd = hdata[i].finalize()
        Wr = rotate(weights[i], hd.su, out_signs[i].to(weights[i].device))
        rs, cs = engine_scales(Wr)
        Qs.append(Wr / (cs.repeat_interleave(HAD).view(-1, 1) * rs.view(1, -1)))
        rss.append(rs), css.append(cs), Ls.append(hd.L)
        del Wr
    # the global scale g: a uniform kmap's as quantize_group's (one g, folded into cs); a mixed kmap's per rate of the
    # matrix (rs and cs already bring every region to unit RMS, so g is the codebook's), from the matrix's sample tiles
    # split over its rates (the search costs what one g does), folded into the rs of that rate's rows
    jobs, K2s, samples = [], [], []                       # (tensor, K2 or -1 for the uniform kmap's single g)
    for i in range(B):
        km = kmaps[i]
        K = kmap_uniform(km)
        base = sample_scale_tiles(Qs[i])
        if K:
            jobs.append((i, -1))
            K2s.append(2 * K)
            samples.append(base * LDLQ_DRIFT.get(float(K), 1.0))
            continue
        assert bool((km == km[:, :1]).all()), "a mixed kmap must be constant along k (rates by output-row region)"
        rates = sorted({int(v) for v in km[:, 0].tolist()})
        for j, v in enumerate(rates):
            jobs.append((i, v))
            K2s.append(v)
            samples.append(base[j::len(rates)] * LDLQ_DRIFT.get(v / 2.0, 1.0))
    g = g_scale_search_k2(coder, samples, K2s)
    for (i, v), gv in zip(jobs, g):
        if v < 0:
            Qs[i] *= gv
            css[i] = css[i] / gv
            continue
        rows = (kmaps[i][:, 0].to(Qs[i].device) == v).repeat_interleave(HAD)
        Qs[i][:, rows] *= gv
        rss[i][rows] /= gv
    gs = [[gv for (j, _), gv in zip(jobs, g) if j == i] for i in range(B)]
    W = torch.stack(Qs)
    del Qs
    k, n = W.shape[1:]
    tn, tk = n // 16, k // 16
    KP = [tile_k_map(km.to(W.device), tn, tk) for km in kmaps]
    Kt = torch.stack([a for a, _ in KP])
    Pt = torch.stack([b for _, b in KP])
    rscale = torch.stack([c.repeat_interleave(HAD) for c in css])
    uniq = {}
    for x in Ls:
        uniq.setdefault(id(x), (len(uniq), x))
    Lu = torch.stack([x for _, x in uniq.values()])
    lmap = torch.tensor([uniq[id(x)][0] for x in Ls], device=W.device)
    Wq, enc = ldlq_kmap(coder, W, Lu, lmap, Kt, Pt, rscale, record)
    del Lu
    res = []
    for i in range(B):
        hd = hdata[i]
        c = rscale[i].view(k, 1)
        proxy = block_trace((W[i] - Wq[i]) * c, hd.Hr) / max(block_trace(W[i] * c, hd.Hr), 1e-8)
        rs, cs, e0, e1 = rss[i], css[i], None, None
        if refit:
            Wr = rotate(weights[i], hd.su, out_signs[i].to(W.device))
            rs, cs, e0, e1 = refit_engine(Wr, Wq[i], hd.Hr, rs, cs)
            del Wr
        rs16, cs16 = rs.half().cpu(), cs.half().cpu()
        if not (torch.isfinite(rs16).all() and torch.isfinite(cs16).all() and (cs16 != 0).all()):
            raise ValueError(f"scales out of fp16 range (rs {rs.abs().max().item():.3g}, cs {cs.min().item():.3g} .. "
                             f"{cs.max().item():.3g})")
        flat = pack_kmap(coder, enc[i].transpose(0, 1).contiguous(), Kt[i])
        codes = decode_kmap_codes(coder, flat, kmaps[i], k, n)
        ts = tscale_map(coder, Kt[i])
        if not torch.equal(codes.to(Wq.device).float() * ts, Wq[i]):
            raise RuntimeError("stored tiles do not decode to the LDLQ's quantized weights (kmap / ring / pairing)")
        Wrot = engine_rot_kmap(codes.to(W.device), ts, rs16.to(W.device), cs16.to(W.device))
        Wn = unrotate(Wrot, hd.su, out_signs[i].to(W.device))
        r = dict(trellis=flat, kmap=kmaps[i].to(torch.uint8).cpu(), rs=rs16, cs=cs16, Wq=Wn, proxy=proxy,
                 err_before=e0, err_after=e1, g=gs[i])
        if keep_rot:
            r["Wrot"] = Wrot
        res.append(r)
    return res


def quantize_experts_kmap(coder: CEEPUQCoder, basis: LayerBasis, nat: list, hess: list, kmaps: list,
                          keep_rot: bool = False, record=None):
    """quantize_experts with a kmap per matrix: kmaps[j] = (w1, w3, w2) kmaps in engine orientation (w1 / w3:
    [I / 128, D / 128], w2: [D / 128, I / 128]). nat[j] = (W1, W3, W2) natural (out, in) fp32, the intermediate
    channels already in the expert's P_e order (and H_d in the same order)."""
    gu_w, gu_h, gu_k, d_w, d_h, d_k = [], [], [], [], [], []
    for (W1, W3, W2), (H_gu, H_d, cnt), (k1, k3, k2) in zip(nat, hess, kmaps):
        hgu = HData(H_gu, cnt, signs=basis.s_h)
        gu_w += [W1.t().contiguous(), W3.t().contiguous()]
        gu_h += [hgu, hgu]
        gu_k += [k1, k3]
        d_w.append(W2.t().contiguous())
        d_h.append(HData(H_d, cnt, signs=basis.s_i))
        d_k.append(k2)
    r_gu = quantize_group_kmap(coder, gu_w, gu_h, gu_k, [basis.s_i] * len(gu_w), keep_rot=keep_rot, record=record)
    del gu_w, gu_h
    r_d = quantize_group_kmap(coder, d_w, d_h, d_k, [basis.s_h] * len(d_w), keep_rot=keep_rot, record=record)
    return [(r_gu[2 * j], r_gu[2 * j + 1], r_d[j]) for j in range(len(nat))]


def expert_tensors_kmap(l: int, e: int, rs3, perm: torch.Tensor) -> dict:
    """pass 1's safetensors entries of a per-region-rate expert: layers.l.ffn.experts.e.{w1,w3,w2}.{trellis (flat),
    kmap, rs, cs} and layers.l.ffn.experts.e.perm (uint16 [I]: P_e, original intermediate index at each position)."""
    out = {f"layers.{l}.ffn.experts.{e}.perm": perm.to(torch.int16).cpu()}
    for p, r in zip(("w1", "w3", "w2"), rs3):
        k = f"layers.{l}.ffn.experts.{e}.{p}."
        out[k + "trellis"], out[k + "kmap"], out[k + "rs"], out[k + "cs"] = r["trellis"], r["kmap"], r["rs"], r["cs"]
    return out


def decode_stored_kmap(coder: CEEPUQCoder, flat: torch.Tensor, kmap: torch.Tensor, rs: torch.Tensor, cs: torch.Tensor,
                       su: torch.Tensor, sv: torch.Tensor, device="cuda") -> torch.Tensor:
    """decode_stored for a flat per-region-rate trellis: the natural (k, n) weight in the stored (P_e) order."""
    k, n = cs.numel() * HAD, rs.numel()
    codes = decode_kmap_codes(coder, flat, kmap, k, n).to(device)
    Kt, _ = tile_k_map(kmap.to(device), n // 16, k // 16)
    return unrotate(engine_rot_kmap(codes, tscale_map(coder, Kt), rs.to(device), cs.to(device)), su.to(device),
                    sv.to(device))
