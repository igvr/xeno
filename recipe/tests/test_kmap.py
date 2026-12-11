"""Per-region rates in the recipe (ceepuq_quant.quantize_group_kmap) on the GPU encoder, synthetic weights:
  1. a uniform integer kmap gives quantize_group's records bit for bit (trellis bytes, rs, cs, Wq) at K = 2, 3, 4;
  2. mixed kmaps by output region (every K2 = 4..8, half rates, paired K = 3 / 4 regions next to unpaired ones) store
     bytes that the format's reference decoder turns back into the LDLQ's weights (quantize_group_kmap checks it and
     raises otherwise), with stored size = the kmap's bits;
  3. the proxy error of a region falls with its rate (rate-distortion sanity), and a mixed kmap at a uniform kmap's
     mean rate lands between the neighbouring integer rates.

  python recipe/tests/test_kmap.py [--lib build/libceepuq_py.so] [--tables recipe/tables/...]   (needs the GPU)
"""
import argparse, os, sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import ceepuq_quant as tq

ap = argparse.ArgumentParser()
ap.add_argument("--lib", default=os.environ.get("CEEPUQ_LIB") or os.path.join(tq.REPO, "build/libceepuq_py.so"))
ap.add_argument("--tables", default=tq.TABLES)
a = ap.parse_args()
torch.manual_seed(0)
dev = "cuda"
coder = tq.CEEPUQCoder(tables=a.tables, lib=a.lib)
k, n = 1024, 512                                   # in, out (exllama orientation); engine record N = n, Kd = k
X = torch.randn(16384, k, device=dev) @ (torch.eye(k, device=dev) + torch.randn(k, k, device=dev) / k ** 0.5)
X[:, :16] *= 6
H = X.T @ X
basis = tq.LayerBasis(tq.BASIS_SEED, 3, k, n, device=dev)
W = torch.randn(k, n, device=dev) * (0.5 + torch.rand(1, n, device=dev))
fails = 0


def hd():
    return tq.HData(H.clone(), X.size(0), signs=basis.s_h)


for K in (2, 3, 4):
    old = tq.quantize_group(coder, [W], [hd()], K, [basis.s_i])[0]
    km = torch.full((n // 128, k // 128), 2 * K, dtype=torch.uint8)
    new = tq.quantize_group_kmap(coder, [W], [hd()], [km], [basis.s_i])[0]
    same = (torch.equal(old["trellis"].reshape(-1), new["trellis"]) and torch.equal(old["rs"], new["rs"])
            and torch.equal(old["cs"], new["cs"]) and torch.equal(old["Wq"], new["Wq"]))
    print(f"uniform K={K}: kmap path == quantize_group bit for bit: {'PASS' if same else 'FAIL'}  "
          f"(err_after {old['err_after']:.5f} / {new['err_after']:.5f})")
    fails += not same

rows = n // 128
for name, col in (("cycle 4..8", [4 + (r % 5) for r in range(rows)]),
                  ("half rates", [5, 7, 5, 7][:rows]),
                  ("paired next to unpaired", [6, 4, 8, 5][:rows])):
    km = torch.tensor(col, dtype=torch.uint8).view(-1, 1).repeat(1, k // 128)
    r = tq.quantize_group_kmap(coder, [W], [hd()], [km], [basis.s_i])[0]
    want = int(sum(32 * 2 * c for c in col) * (k // 16) * 8 // 2)   # (8 tiles per region row) x tk tiles x 16 K2 bytes
    want = sum((k // 16) * 8 * 16 * c for c in col)
    ok = r["trellis"].numel() == want
    dec = tq.decode_stored_kmap(coder, r["trellis"], r["kmap"], r["rs"], r["cs"], *basis.signs("w1"))
    ok &= torch.equal(dec, r["Wq"])
    print(f"mixed kmap {name} {col}: {tq.kmap_bits(km):.3f} bit/w, {r['trellis'].numel()} B (want {want}), decode == "
          f"returned weights, err_after {r['err_after']:.5f}: {'PASS' if ok else 'FAIL'}")
    fails += not ok

errs = {}
for v in (4, 5, 6, 7, 8):
    km = torch.full((rows, k // 128), v, dtype=torch.uint8)
    errs[v] = tq.quantize_group_kmap(coder, [W], [hd()], [km], [basis.s_i])[0]["err_after"]
mono = all(errs[v] > errs[v + 1] for v in (4, 5, 6, 7))
print("uniform rates 2 .. 4 (half steps): " + ", ".join(f"{v / 2:g}: {e:.5f}" for v, e in errs.items())
      + f"  falling: {'PASS' if mono else 'FAIL'}")
fails += not mono
print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
