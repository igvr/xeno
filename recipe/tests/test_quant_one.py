"""One real V4.1 expert through quantize_group at K = 2, 3, 4 with a synthetic correlated Hessian: proxy error,
refit gain, and the stored tensors decoded by the format's reference decoder match the returned weights (engine basis:
the layer's sign vectors, rotated-side rs / cs; the returned Wq is itself decoded from the stored bytes, so the match is
exact). GPU + the checkpoint ($DSV41_CKPT); tests/test_import.py is the host-only end-to-end test into L<l>.ceepuq records."""
import json, os, sys, time
import torch
from safetensors import safe_open
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import ceepuq_quant as tq
sys.path.insert(0, os.path.join(tq.REPO, "tests", "reference"))
from kernel import dequant_fp4_weight

ck = os.environ["DSV41_CKPT"]   # the DeepSeek-V4.1-Flash checkpoint directory
idx = json.load(open(ck + "/model.safetensors.index.json"))["weight_map"]
def get(k):
    with safe_open(os.path.join(ck, idx[k]), "pt") as f:
        return f.get_tensor(k)
p = "layers.10.ffn.experts.5.w1"
W = dequant_fp4_weight(get(p + ".weight").view(torch.uint8), get(p + ".scale")).cuda()   # [2304, 5120] (out, in)
Wkn = W.T.contiguous()
torch.manual_seed(0)
A = torch.randn(5120, 5120, device="cuda") / 5120 ** 0.5
X = torch.randn(8192, 5120, device="cuda") @ (A + torch.eye(5120, device="cuda"))
X[:, :64] *= 8                                                       # a few loud input channels
H = X.T @ X
coder = tq.CEEPUQCoder()
for K in (2, 3, 4):
    t0 = time.time()
    basis = tq.LayerBasis(tq.BASIS_SEED, 10, 5120, 2304, device="cuda")
    hd = tq.HData(H.clone(), X.size(0), signs=basis.s_h)
    r = tq.quantize_group(coder, [Wkn], [hd], K, [basis.s_i])[0]
    torch.cuda.synchronize()
    dec = tq.decode_stored(coder, r["trellis"], r["rs"], r["cs"], K, *basis.signs("w1"))
    rel = ((dec - r["Wq"]).norm() / r["Wq"].norm()).item()
    rfn = ((r["Wq"] - Wkn).norm() / Wkn.norm()).item()
    print(f"K={K}: proxy {r['proxy']:.5f}  refit {r['err_before']:.5f} -> {r['err_after']:.5f}  rfn {rfn:.4f}  "
          f"g {r['g']:.3f}  stored-vs-returned {rel:.2e}  trellis {tuple(r['trellis'].shape)}  "
          f"{time.time() - t0:.1f}s")
