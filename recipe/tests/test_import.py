"""Recipe -> engine record, end to end on the host (no GPU, no x86): a small synthetic MoE layer goes through pass 1's
quantization code (ceepuq_quant.quantize_experts / expert_tensors / layer_meta, the host twin of the GPU encoder with
the same Viterbi arithmetic), pass 1's file layout, xeno-ceepuq-import, and the engine's reference decoders of the written
L<l>.ceepuq file (ceepuq::decode_matrix / decode_expert_matrix through build/libceepuq_cpu.so). Checks:
  1. the layer's sign vectors: ceepuq_quant.basis_signs == ceepuq::basis_signs (both sides);
  2. per expert and matrix, decode_matrix of the record == the recipe's rotated reconstruction, bit for bit (fp32);
  3. decode_expert_matrix (the engine's natural basis: unrot_cols / unrot_rows, scalar Hadamard here) == the weight
     pass 1 streams with (ceepuq_quant Wq), to fp32 rounding of the two transforms (rel. max error < 1e-5);
  4. the engine's forward order on random tokens in float64 — x' = H (s_h o x) once, g' = W1' x', u' = W3' x',
     g = s_i o H g', u = s_i o H u', h = silu(g) u, h' = H (s_i o h), y = s_h o H (sum_e w_e W2' h'_e) — equals the
     recipe's y = sum_e w_e W2 (silu(W1 x) W3 x) with its natural weights (rel. error < 1e-6): the engine computes the
     recipe's y = W x up to its own activation int8;
  5. LayerHeader / identity perm / record flags and K maps; the converter refuses other tables and other conventions.
Every K (2: 256-symbol rings, 3 and 4: paired rings), v4 and s256 tables, layer 7 (non-zero layer in the signs), and
a fourth expert with per-region rates in its own P_e (rowalloc: ceepuq_quant.quantize_experts_kmap, K = -1 in the layer
json): half rates, paired K = 3 / 4 regions and unpaired ones in one matrix, the perm written before its w1 record,
checks 2-4 through it (decode_expert_matrix undoes P_e; the engine order stays in P_e order).

  ninja -C build ceepuq_cpu xeno-ceepuq-import && python recipe/tests/test_import.py      (no GPU)
  python recipe/tests/test_import.py --gpu build/libceepuq_py.so   (+ the same checks with the GPU encoder quantizing and
                                                                    the host library decoding the file)
The build tree: $XENO_BUILD, default build/.
"""
import ctypes, json, os, struct, subprocess, sys, tempfile, time
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import ceepuq_quant as tq

BUILD = os.environ.get("XENO_BUILD") or os.path.join(tq.REPO, "build")   # the CMake build tree (targets ceepuq_cpu,
                                                                          # ceepuq_py, xeno-ceepuq-import)
LAYER, D, I, KS = 7, 384, 256, (2, 3, 4)          # one expert per K, then one with per-region rates (K -1)
NE = len(KS) + 1
KMAPS = (torch.tensor([[5, 5, 5], [8, 8, 8]], dtype=torch.uint8),   # w1 [I/128, D/128]: half rate, paired K = 4
         torch.tensor([[6, 6, 6], [4, 4, 4]], dtype=torch.uint8),   # w3: paired K = 3, K = 2
         torch.full((D // 128, I // 128), 7, dtype=torch.uint8))     # w2: half rate 3.5
fails = 0


def check(ok, what):
    global fails
    print(("ok   " if ok else "FAIL ") + what, flush=True)
    fails += 0 if ok else 1


def build():
    lib, tool = os.path.join(BUILD, "libceepuq_cpu.so"), os.path.join(BUILD, "apps", "xeno-ceepuq-import")
    for f in (lib, tool):
        assert os.path.exists(f), f"{f}: build it first (ninja -C {BUILD} ceepuq_cpu xeno-ceepuq-import)"
    return lib, tool


def synth_layer(seed):
    """3 experts with MXFP4-like weights (e2m1 values x power-of-two scales per 32 inputs, uneven rows / columns) and
    their Hessians from synthetic tokens with a few loud hidden channels; H_d from the experts' own activations."""
    g = torch.Generator().manual_seed(seed)
    e2m1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6.])

    def mx(n, k):
        v = e2m1[torch.randint(0, 8, (n, k), generator=g)] * (torch.randint(0, 2, (n, k), generator=g) * 2 - 1)
        sc = 2.0 ** torch.randint(-9, -5, (n, k // 32), generator=g).float()
        return (v * sc.repeat_interleave(32, 1) * (1 + torch.rand(n, 1, generator=g))).float()

    X = torch.randn(4096, D, generator=g) @ (torch.eye(D) + 0.2 * torch.randn(D, D, generator=g) / D ** 0.5)
    X[:, :5] *= 10
    nat, hess = [], []
    for _ in range(NE):
        W1, W3, W2 = mx(I, D), mx(I, D), mx(D, I)
        a = F.silu(X @ W1.t()) * (X @ W3.t())
        nat.append((W1, W3, W2))
        hess.append((X.t() @ X, a.t() @ a, float(X.size(0))))
    return nat, hess


def run(tables, lib, tool, tmp, enc_lib=None):
    """enc_lib: the GPU encoder (build/libceepuq_py.so) quantizes; the host library still decodes the written file."""
    print(f"--- tables {os.path.basename(tables)}" + (f", encoder {enc_lib}" if enc_lib else ""), flush=True)
    dec = tq.CEEPUQCoder(tables=tables, lib=lib)
    coder = tq.CEEPUQCoder(tables=tables, lib=enc_lib) if enc_lib else dec
    L = dec.lib
    L.ceepuq_basis_signs.argtypes = [ctypes.c_uint64, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    L.ceepuq_file_decode.restype = ctypes.c_int64
    L.ceepuq_file_decode.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                                  ctypes.c_void_p]
    seed = 0x1234ABCD5678
    basis = tq.LayerBasis(seed, LAYER, D, I, device=coder.dev)
    for side, v in ((0, basis.s_h), (1, basis.s_i)):
        c = torch.empty(v.numel())
        L.ceepuq_basis_signs(seed, LAYER, side, v.numel(), ctypes.c_void_p(c.data_ptr()))
        check(torch.equal(c, v.cpu()), f"basis_signs side {side} (n {v.numel()}) == ceepuq::basis_signs")

    nat, hess = synth_layer(1)
    t0 = time.time()
    meta, tensors, res = tq.layer_meta(LAYER, coder, seed, D, I, NE), {}, []
    for e, K in enumerate(KS):
        r3 = tq.quantize_experts(coder, basis, K, [tuple(w.to(coder.dev) for w in nat[e])],
                                 [tuple(h.clone().to(coder.dev) if torch.is_tensor(h) else h for h in hess[e])],
                                 keep_rot=True)[0]
        r3 = [{k: (v.cpu() if torch.is_tensor(v) else v) for k, v in r.items()} for r in r3]
        tensors.update(tq.expert_tensors(LAYER, e, r3))
        meta["K"][e] = K
        res.append(r3)
        print(f"  expert {e} K={K}: proxy " + " ".join(f"{p} {r['proxy']:.4f}/{r['err_after']:.4f}"
              for p, r in zip(("w1", "w3", "w2"), r3)), flush=True)
    e = len(KS)                                                            # per-region rates in a random P_e
    perm = torch.randperm(I, generator=torch.Generator().manual_seed(5))
    W1, W3, W2 = nat[e]
    Hg, Hd_, cnt = hess[e]
    natp = (W1[perm].contiguous(), W3[perm].contiguous(), W2[:, perm].contiguous())
    r3 = tq.quantize_experts_kmap(coder, basis, [tuple(w.to(coder.dev) for w in natp)],
                                  [(Hg.clone().to(coder.dev), Hd_[perm][:, perm].contiguous().to(coder.dev), cnt)],
                                  [KMAPS], keep_rot=True)[0]
    r3 = [{k: (v.cpu() if torch.is_tensor(v) else v) for k, v in r.items()} for r in r3]
    tensors.update(tq.expert_tensors_kmap(LAYER, e, r3, perm))
    meta["K"][e] = -1
    res.append(r3)
    print(f"  expert {e} per-region rates: proxy " + " ".join(f"{p} {r['proxy']:.4f}/{r['err_after']:.4f}"
          for p, r in zip(("w1", "w3", "w2"), r3)), flush=True)
    print(f"  quantized in {time.time() - t0:.0f}s", flush=True)
    rec = os.path.join(tmp, "recipe")
    os.makedirs(rec, exist_ok=True)
    save_file(tensors, os.path.join(rec, f"layer_{LAYER:02d}.safetensors"))
    json.dump(meta, open(os.path.join(rec, f"layer_{LAYER:02d}.json"), "w"))
    out = os.path.join(tmp, "ceepuq")
    p = subprocess.run([tool, "--recipe", rec, "--tables", tables, "--out", out, "--layers", str(LAYER)],
                       capture_output=True, text=True)
    check(p.returncode == 0, "xeno-ceepuq-import " + (p.stderr.strip().splitlines() or [""])[-1])
    path = os.path.join(out, f"L{LAYER}.ceepuq")
    raw = open(path, "rb").read()
    magic, ver, layer, E, d, i, sd = struct.unpack_from("<4s5iQ", raw, 0)
    check((magic, ver, layer, E, d, i, sd) == (b"CPUQ", 4, LAYER, NE, D, I, seed), "LayerHeader")
    check(open(os.path.join(out, "tables.bin"), "rb").read() == open(tables, "rb").read(), "tables.bin copy")
    offs = struct.unpack_from(f"<{3 * NE}Q", raw, 32)
    for e in range(NE):
        pf = np.frombuffer(raw, np.uint16, I, offs[3 * e] - 2 * I)
        want = perm.numpy() if e == len(KS) else np.arange(I)
        check((pf == want).all(), f"expert {e}: {'its P_e' if e == len(KS) else 'identity perm'} before w1")
    names = ("w1", "w3", "w2")
    x = torch.randn(5, D, dtype=torch.float64)                              # tokens for the forward check
    wts = torch.rand(NE, dtype=torch.float64)                               # routing weights
    y_rec = torch.zeros(5, D, dtype=torch.float64)
    yr_acc = torch.zeros(5, D, dtype=torch.float64)                         # engine: sum_e w_e W2' h'_e (rotated)
    Hd = tq.hadamard("cpu").double()
    blk = lambda v: v.reshape(*v.shape[:-1], -1, tq.HAD)

    def H(v):  # block-128 Hadamard along the last dim (engine: hadamard(·, 128, 1/sqrt(128)) per block)
        return (blk(v) @ Hd).reshape(v.shape)

    sh, si = basis.s_h.cpu().double(), basis.s_i.cpu().double()
    xr = H(x * sh)                                                          # x' once per token and layer
    for e in range(NE):
        K = KS[e] if e < len(KS) else -1
        Wn, Wr = [], []
        for m in range(3):
            r = res[e][m]
            N, Kd = (I, D) if m < 2 else (D, I)
            rot, nt = torch.empty(N, Kd), torch.empty(N, Kd)
            nk = L.ceepuq_file_decode(dec.h, path.encode(), e, m, ctypes.c_void_p(rot.data_ptr()),
                                   ctypes.c_void_p(nt.data_ptr()))
            check(nk == N * 65536 + Kd, f"expert {e} {names[m]}: record {nk >> 16}x{nk & 65535}")
            o = offs[3 * e + m]
            n_, kd_, flags = struct.unpack_from("<iHH", raw, o)
            kmap = np.frombuffer(raw, np.uint8, (N // 128) * (Kd // 128), o + 8)
            if K > 0:
                check(flags == 1 and (kmap == 2 * K).all(), f"expert {e} {names[m]}: paired, phase 0, kmap all K2={2 * K}")
            else:
                check(flags == 1 and (kmap == KMAPS[m].numpy().reshape(-1)).all(),
                      f"expert {e} {names[m]}: paired, phase 0, kmap {KMAPS[m].tolist()}")
            ref = r["Wrot"].t().contiguous()                                # (k, n) -> engine N x Kd
            check(torch.equal(rot.view(torch.int32), ref.view(torch.int32)),
                  f"expert {e} K={K} {names[m]}: decode_matrix == recipe rotated reconstruction, bit for bit")
            wq = r["Wq"].t().double()                                      # P_e order for the kmap expert
            if K < 0:                                                       # natural order: undo P_e
                nat_o = torch.empty_like(wq)
                if m < 2:
                    nat_o[perm] = wq
                else:
                    nat_o[:, perm] = wq
                wq = nat_o
            err = ((nt.double() - wq).abs().max() / wq.abs().max()).item()
            check(err < 1e-5, f"expert {e} K={K} {names[m]}: decode_expert_matrix == recipe natural weight "
                              f"(rel max {err:.1e})")
            Wn.append(wq)
            Wr.append(rot.double())
        # recipe forward (natural weights) vs the engine's order of operations (rotated records + per-layer bases)
        y_rec += wts[e] * (F.silu(x @ Wn[0].t()) * (x @ Wn[1].t())) @ Wn[2].t()
        g = H(xr @ Wr[0].t()) * si
        u = H(xr @ Wr[1].t()) * si
        hr = H(F.silu(g) * u * si)
        yr_acc += wts[e] * (hr @ Wr[2].t())
    y_eng = H(yr_acc) * sh                                                  # once per token after the expert sum
    rel = ((y_eng - y_rec).norm() / y_rec.norm()).item()
    check(rel < 1e-6, f"engine-order forward == recipe y = W x (rel {rel:.1e})")
    # an exact expert (the plan's 'g', K 0 in the layer json): no record, offsets 0, the other experts' records unchanged
    meta_x = json.loads(json.dumps(meta))
    meta_x["K"] = {str(k): (0 if int(k) == 1 else v) for k, v in meta["K"].items()}
    rec_x, out_x = os.path.join(tmp, "recipe_x"), os.path.join(tmp, "ceepuq_x")
    os.makedirs(rec_x, exist_ok=True)
    save_file({k: v for k, v in tensors.items() if ".experts.1." not in k}, os.path.join(rec_x, f"layer_{LAYER:02d}.safetensors"))
    json.dump(meta_x, open(os.path.join(rec_x, f"layer_{LAYER:02d}.json"), "w"))
    p = subprocess.run([tool, "--recipe", rec_x, "--tables", tables, "--out", out_x, "--layers", str(LAYER)],
                       capture_output=True, text=True)
    check(p.returncode == 0, "xeno-ceepuq-import with an exact expert " + (p.stderr.strip().splitlines() or [""])[-1])
    raw_x = open(os.path.join(out_x, f"L{LAYER}.ceepuq"), "rb").read()
    offs_x = struct.unpack_from(f"<{3 * NE}Q", raw_x, 32)
    check(offs_x[3:6] == (0, 0, 0), "exact expert: offsets 0, no record")
    same = all(raw_x[offs_x[3 * e + m2]:offs_x[3 * e + m2] + n2] == raw[offs[3 * e + m2]:offs[3 * e + m2] + n2]
               for e in (0, 2) for m2 in range(3)
               for n2 in [(offs[3 * e + m2 + 1] if 3 * e + m2 + 1 < len(offs) and m2 < 2 else len(raw)) - offs[3 * e + m2]
                          if (m2 < 2) else 4096])
    check(same, "exact expert: the other experts' records are byte-identical")
    return rec, out


def main():
    lib, tool = build()
    with tempfile.TemporaryDirectory() as tmp:
        v4 = os.path.join(tq.HERE, "tables", "ceepuq_tables_v4.bin")
        s256 = tq.TABLES
        rec, _ = run(v4, lib, tool, os.path.join(tmp, "v4"))
        # refusals: other tables, other convention
        p = subprocess.run([tool, "--recipe", rec, "--tables", s256, "--out", os.path.join(tmp, "bad1")],
                           capture_output=True, text=True)
        check(p.returncode != 0 and "tables" in p.stderr, "refuses a pack encoded with other tables")
        mp = os.path.join(rec, f"layer_{LAYER:02d}.json")
        meta = json.load(open(mp))
        meta["convention"] = "exl3"
        json.dump(meta, open(mp, "w"))
        p = subprocess.run([tool, "--recipe", rec, "--tables", v4, "--out", os.path.join(tmp, "bad2")],
                           capture_output=True, text=True)
        check(p.returncode != 0 and "convention" in p.stderr, "refuses an EXL3-convention pack")
        run(s256, lib, tool, os.path.join(tmp, "s256"))
        if len(sys.argv) > 2 and sys.argv[1] == "--gpu":   # the GPU Viterbi (libceepuq_py.so) through the same checks
            for name, t in (("v4", v4), ("s256", s256)):
                run(t, lib, tool, os.path.join(tmp, "gpu_" + name), enc_lib=sys.argv[2])
    print("ALL OK" if not fails else f"{fails} FAILED")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    torch.manual_seed(0)
    main()
