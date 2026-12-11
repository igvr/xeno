"""llama-perplexity --kl-divergence style statistics from eval_kl.py's per-position records (positions.pt +
kl_positions.pt), per row range.

  python kl_summary.py WORK_DIR [name:first:last ...]      e.g. nobos:0:100 bos:100:200
"""
import math, os, sys
import torch


def main():
    w = sys.argv[1]
    rec = torch.load(os.path.join(w, "positions.pt"))
    kl = torch.load(os.path.join(w, "kl_positions.pt")).double()
    lens = rec["row_len"].tolist()
    starts = [0]
    for n in lens:
        starts.append(starts[-1] + n)
    ranges = [x.split(":") for x in sys.argv[2:]] or [["all", "0", str(len(lens))]]
    for name, r0, r1 in ranges:
        a, b = starts[int(r0)], starts[int(r1)]
        k, nn, nq = kl[a:b], rec["nll_native"][a:b].double(), rec["nll_quant0"][a:b].double()
        same = rec["same_top1_0"][a:b].double()
        n = len(k)
        ppl_n, ppl_q = math.exp(nn.mean()), math.exp(nq.mean())
        d = nq - nn                                     # ln(PPL(Q)/PPL(base)) per position
        print(f"== {name}: rows {r0}-{r1}, {n} scored tokens")
        print(f"PPL(base)              {ppl_n:.4f} +/- {ppl_n * nn.std().item() / math.sqrt(n):.4f}")
        print(f"PPL(Q)                 {ppl_q:.4f} +/- {ppl_q * nq.std().item() / math.sqrt(n):.4f}")
        print(f"PPL(Q)/PPL(base)       {math.exp(d.mean()):.5f} +/- {math.exp(d.mean()) * d.std().item() / math.sqrt(n):.5f}")
        print(f"Mean KLD               {k.mean():.6f} +/- {k.std().item() / math.sqrt(n):.6f}")
        print(f"Median KLD             {k.median():.6f}")
        print(f"99.0% KLD              {k.quantile(0.99):.6f}")
        print(f"Same top p             {100 * same.mean():.3f} +/- {100 * same.std().item() / math.sqrt(n):.3f} %")


if __name__ == "__main__":
    main()
