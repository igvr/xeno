"""Writes the Engram hash metadata (engram_meta.bin) of a DeepSeek-V4.1 checkpoint: every DSV4.1 pack needs it.

Usage (after xeno-convert, which reminds you when the pack has Engram layers):

  python3 -I scripts/engram_meta.py --ckpt <checkpoint dir> --out <pack>/engram_meta.bin

The test goldens of tests/test_engram.cpp (tests/data/engram_meta.bin, engram_golden.bin; real checkpoint):

  python3 -I scripts/engram_meta.py --ckpt <dir> --out tests/data/engram_meta.bin \
      --golden tests/data/engram_golden.bin [--tokens T]

<checkpoint dir>: a DeepSeek-V4.1-Flash download (tokenizer.json, tokenizer_config.json, config.json,
inference/{config.json, engram.py}; the weights are not read), or the synthetic checkpoint of
tests/reference/dsv41_synth.py. --tokens: safetensors {tokens, offsets} whose first rows become golden sequences
besides the random ones. Needs torch, numpy, sympy, transformers (the checkpoint's engram.py imports them).

The Engram n-gram hash needs three things the checkpoint's tensors do not hold:
  * the compressed token map: every token id -> id of its normalised text (NFKC, NFD, StripAccents, Lowercase,
    whitespace folding, ...). The normalisers live in the Rust `tokenizers` library; the map is computed here by the
    checkpoint's own engram.py and shipped as data (517 KB) instead of reimplementing them;
  * the bucket primes: the first (max_ngram - 1) * n_heads * n_layers primes above engram_vocab_size - 1, handed out
    in order (engram.py EngramLayout.from_args; the engine's loader re-derives and checks them);
  * the hash multipliers: numpy PCG64 draws seeded 10007 * layer_id (engram.py compute_hash_multipliers).
Everything is taken from engram.py's own NgramHashState buffers, so the file is the reference by construction. The
engine reads it as <pack>/engram_meta.bin (model/engram.h; --engram-meta for another path).

engram_meta.bin, little-endian, no padding:
  char[8] "XENGMETA"; u32 version (1)
  u32 n_layers, max_ngram, n_heads, head_dim, vocab (= len(tokenizer)), compressed_vocab, pad_raw, pad_mapped
  i64 engram_vocab_size (prime search start + 1)
  u32 layer_ids[n_layers]; i64 num_embeddings[n_layers]
  i64 multipliers[n_layers][max_ngram]
  i64 primes[n_layers][max_ngram - 1][n_heads]
  i64 offsets[n_layers][(max_ngram - 1) * n_heads]
  i32 token_map[vocab]
  u64 FNV-1a 64 of every byte before it

golden (--golden), little-endian:
  char[8] "XENGGOLD"; u32 version (1), n_layers, n_cols; u32 n_seqs
  per sequence: u32 n_steps; per step: i32 start_pos, n, has_mask; i32 tokens[n]; u8 live[n] if has_mask;
                i64 hashes[n][n_layers][n_cols]   (NgramHashState.forward of that call, batch 1, one state per sequence)
  u16 dequant[256 e8m0 scale][256 e4m3 value] = bf16 bits of (e4m3(v).float() * e8m0(s).float()).to(bfloat16)
  u64 FNV-1a 64 of every byte before it
"""
import argparse, json, os, struct, sys
from types import SimpleNamespace

import numpy as np
import torch

MAGIC, GOLD_MAGIC, VERSION = b"XENGMETA", b"XENGGOLD", 1


def fnv1a64(b: bytes) -> int:
    h = 0xCBF29CE484222325
    for x in b:
        h = ((h ^ x) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def load_reference(ckpt):
    sys.path.insert(0, os.path.join(ckpt, "inference"))
    import engram as EG  # the checkpoint's own engram.py

    flat = json.load(open(os.path.join(ckpt, "inference", "config.json")))
    nested = json.load(open(os.path.join(ckpt, "config.json")))
    tc = nested.get("text_config", nested)
    # ModelArgs defaults for the engram fields (model.py), overridden by inference/config.json
    a = dict(engram_layer_ids=(), engram_num_embeddings=(), engram_max_ngram_size=1, engram_vocab_size=0,
             engram_n_heads=0, engram_head_dim=0, engram_pad_id=2, engram_compressed_vocab_size=0)
    a.update({k: v for k, v in flat.items() if k.startswith("engram_")})
    # the HF config names the pad engram_pad_token_id: both configs must agree on every field
    for k in a:
        hk = "engram_pad_token_id" if k == "engram_pad_id" else k
        if hk in tc:
            assert list(np.atleast_1d(tc[hk])) == list(np.atleast_1d(a[k])), (k, tc[hk], a[k])
    a["max_batch_size"], a["max_seq_len"] = 1, 1 << 16
    args = SimpleNamespace(**a)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(ckpt)  # what generate.py hands the Transformer
    assert len(tok) <= flat["vocab_size"], (len(tok), flat["vocab_size"])
    layout = EG.EngramLayout.from_args(args)
    assert layout is not None, "config has no engram_layer_ids"
    state = EG.NgramHashState(args, layout, tok)  # asserts compressed vocab == engram_compressed_vocab_size
    return EG, args, tok, layout, state


def meta_bytes(args, tok, layout, state):
    L, N, H = len(layout.layer_ids), layout.max_ngram_size, layout.n_heads
    tm = state.token_map.numpy().astype(np.int64)
    primes = state.primes.numpy().astype(np.int64)  # [L][N-1][H]
    offsets = state.offsets.numpy().astype(np.int64)  # [L][(N-1)H]
    mult = state.multipliers.numpy().astype(np.int64)  # [L][N]
    assert primes.shape == (L, N - 1, H) and offsets.shape == (L, (N - 1) * H) and mult.shape == (L, N)
    cv = int(tm.max()) + 1
    assert cv == args.engram_compressed_vocab_size and tm.min() == 0 and len(np.unique(tm)) == cv
    # coverage: the (n-gram, head) bucket ranges tile [0, sum primes) and fit the table
    for l in range(L):
        flat = primes[l].reshape(-1)
        assert (offsets[l] == np.concatenate([[0], np.cumsum(flat)[:-1]])).all()
        end = int(offsets[l][-1] + flat[-1])
        assert end <= layout.num_embeddings[l], (l, end, layout.num_embeddings[l])
        print(f"layer {layout.layer_ids[l]}: buckets {end} of {layout.num_embeddings[l]} rows "
              f"({layout.num_embeddings[l] - end} never addressed), primes {flat.min()}..{flat.max()}")
    # products stay below 2^63: compressed id < cv, multiplier < int64 max // cv
    assert (mult % 2 == 1).all() and int(mult.max()) * (cv - 1) < 2**63
    hdr = MAGIC + struct.pack("<9I", VERSION, L, N, H, layout.head_dim, len(tm), cv, args.engram_pad_id,
                              int(state.pad_id))
    hdr += struct.pack("<q", args.engram_vocab_size)
    body = (np.array(layout.layer_ids, "<u4").tobytes() + np.array(layout.num_embeddings, "<i8").tobytes() +
            mult.astype("<i8").tobytes() + primes.astype("<i8").tobytes() + offsets.astype("<i8").tobytes() +
            tm.astype("<i4").tobytes())
    b = hdr + body
    return b + struct.pack("<Q", fnv1a64(b))


def hash_call(state, toks, start, live=None):
    ids = torch.tensor([toks], dtype=torch.int64)
    m = None if live is None else torch.tensor([live], dtype=torch.bool)
    return state(ids, start, m)[0].numpy().astype("<i8")  # [n][L][cols]


def golden_bytes(EG, args, tok, layout, state, token_file):
    rng = np.random.default_rng(1017)
    V, pad = len(tok), args.engram_pad_id
    tm = state.token_map.numpy()
    same_as_pad = np.nonzero(tm == tm[pad])[0]  # raw ids that compress onto the pad id: hash like history-less slots
    seqs = []  # each: list of (start, tokens, live|None)

    def plan(toks, steps):  # steps: list of (start, n) over toks
        return [(s, list(map(int, toks[s:s + n])), None) for s, n in steps]

    if token_file:
        from safetensors.numpy import load_file
        d = load_file(token_file)
        t, off = d["tokens"], d["offsets"]
        for r in range(min(4, len(off) - 1)):
            row = t[off[r]:off[r + 1]][:320]
            # prefill 200, decode 10 singly, a 6-token verify chunk, roll back 4 and re-feed 5 other tokens, decode 3
            alt = row.copy()
            alt[212:217] = rng.integers(0, V, 5)
            st = plan(row, [(0, 200)] + [(200 + i, 1) for i in range(10)] + [(210, 6)])
            st += [(212, list(map(int, alt[212:217])), None)] + [(217 + i, list(map(int, alt[217 + i:218 + i])), None)
                                                              for i in range(3)]
            seqs.append(st)
    # random ids over the whole vocab, with the pad id and its aliases sprinkled in; odd chunk sizes
    for r in range(4):
        n = 97
        toks = rng.integers(0, V, n)
        toks[rng.integers(0, n, 6)] = pad
        toks[rng.integers(0, n, 4)] = rng.choice(same_as_pad, 4)
        toks[:2] = [V - 1, 0]
        sizes = [1, 2, 3, 5, 31, 1, 1, 53]
        pos, st = 0, []
        for s in sizes:
            st.append((pos, list(map(int, toks[pos:pos + s])), None))
            pos += s
        seqs.append(st)
    # short sequences: 1, 2, 3 tokens then single decodes (lookback hits the sequence start)
    for n0 in (1, 2, 3):
        toks = rng.integers(0, V, n0 + 4)
        seqs.append(plan(toks, [(0, n0)] + [(n0 + i, 1) for i in range(4)]))
    # dead tokens (image spans): blocked lookback across them, live tokens after
    toks = rng.integers(0, V, 40)
    live = np.ones(40, bool)
    live[10:14] = False
    live[25] = False
    seqs.append([(0, list(map(int, toks[:30])), list(map(bool, live[:30])))] +
                [(30 + i, [int(toks[30 + i])], [bool(live[30 + i])]) for i in range(10)])

    L, cols = len(layout.layer_ids), (layout.max_ngram_size - 1) * layout.n_heads
    out = GOLD_MAGIC + struct.pack("<4I", VERSION, L, cols, len(seqs))
    for st in seqs:
        state.cache.fill_(EG.NgramHashState.DEAD)  # fresh sequence (only positions < start_pos are read anyway)
        out += struct.pack("<I", len(st))
        for start, tk, lv in st:
            h = hash_call(state, tk, start, lv)
            assert h.shape == (len(tk), L, cols)
            out += struct.pack("<3i", start, len(tk), lv is not None) + np.array(tk, "<i4").tobytes()
            if lv is not None:
                out += np.array(lv, np.uint8).tobytes()
            out += h.tobytes()
    v = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    s = torch.arange(256, dtype=torch.uint8).view(torch.float8_e8m0fnu).float()
    deq = (s[:, None] * v[None, :]).to(torch.bfloat16).view(torch.int16).numpy().astype("<i2")
    out += deq.tobytes()
    return out + struct.pack("<Q", fnv1a64(out)), len(seqs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True, help="engram_meta.bin (put it in the pack dir)")
    ap.add_argument("--golden", help="also write golden hashes for tests/test_engram.cpp")
    ap.add_argument("--tokens", help="safetensors {tokens, offsets}: real rows for the golden sequences")
    a = ap.parse_args()
    EG, args, tok, layout, state = load_reference(a.ckpt)
    b = meta_bytes(args, tok, layout, state)
    with open(a.out, "wb") as f:
        f.write(b)
    print(f"{a.out}: {len(b)} bytes, vocab {len(tok)} -> {args.engram_compressed_vocab_size} compressed, pad "
          f"{args.engram_pad_id} -> {int(state.pad_id)}, layers {layout.layer_ids}")
    if a.golden:
        g, ns = golden_bytes(EG, args, tok, layout, state, a.tokens)
        with open(a.golden, "wb") as f:
            f.write(g)
        print(f"{a.golden}: {len(g)} bytes, {ns} sequences")


if __name__ == "__main__":
    main()
