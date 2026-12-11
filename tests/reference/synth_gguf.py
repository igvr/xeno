#!/usr/bin/env python3
"""A small synthetic DeepSeek-V4.1-Flash model as GGUF files: the test asset of the GGUF path (xeno-gguf, the
GGUF-backed pack load, the kernels, the model) without real weights.

    python3 tests/reference/synth_gguf.py <out dir> [--seed N] [--ud]

Needs numpy and llama.cpp's `gguf` package (`pip install gguf`, or PYTHONPATH=<llama.cpp>/gguf-py) recent enough to
know MXFP4. Writes three files (seeded: the same arguments give the same bytes):
  syn.gguf          10 layers of the real architecture at dim 512: IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS routed experts
                    by layer, Q5_K shared experts and attention output matrices, Q8_0 input projections, BF16 / F32
                    where the real files have them;
  dspark-syn.gguf   the DSpark drafter: MXFP4 experts, Q8_0 dense matrices;
  engram-syn.gguf   the Engram tables (IQ4_NL).
Codes are random bits; the block scales are chosen for unit-scale activations.
--ud: unsloth's UD layout instead (IQ1_S / Q2_K among the expert types, Q6_K attention matrices in the later layers,
Q6_K head and Engram projection, Q8_0 embedding, an F32 router of bf16 values, attn_output_a as one matrix, the Engram
gate as engram_gate = q_weight * k_weight and its projection as engram_kv).

The GGUF tests (label `gguf`, tests/CMakeLists.txt) read <XENO_TEST_DATA>/gguf_syn (and gguf_syn_ud for --ud --seed 7)
and compare packs of these files: the types' own formats against `xeno-gguf --expand f32`, i.e. the same weights
through the engine's fp32 kernels.
"""
import argparse
import os

import numpy as np
import gguf
from gguf import GGMLQuantizationType as Q

VOCAB, DIM, INTER, LAYERS = 129280, 512, 256, 10
HEADS, HEAD_DIM, ROPE, QL, OL, OG = 16, 512, 64, 256, 128, 8
NEXP, TOPK, HC = 32, 4, 4
IH, ID, ITOPK = 16, 128, 16
RATIOS = [0, 0, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0]
KV_SRC, IDX_SRC, CAND = [2, 4, 6], [2, 4, 6, 8], 6
ENG_LAYERS, ENG_NGRAM, ENG_HEADS, ENG_DIM, ENG_VOCAB, ENG_CV, ENG_PAD = [1, 4], 4, 8, 256, 3001, 1000, 2
D_BLOCKS, D_NEXP, D_TOPK, D_TARGETS, MARKOV = 3, 16, 2, [7, 8, 9], 256
UD_EXPERT_TYPES = [Q.IQ1_S, Q.IQ2_XXS, Q.Q2_K, Q.IQ2_S, Q.IQ3_XXS, Q.IQ2_XS]
EXPERT_TYPES = [Q.IQ2_XXS, Q.IQ2_XS, Q.IQ2_S, Q.IQ3_XXS]
UD_Q6 = 5  # --ud: main layers from this one on: Q6_K attention matrices, Q5_K shared experts (earlier ones: Q8_0)


def f16(x):
    return np.asarray(x, dtype=np.float16).view(np.uint8)


def bf16_rounded(x):
    """float32 values rounded to the nearest bf16 (ties up: synthetic values), kept as float32."""
    return ((x.view(np.uint32) + 0x8000) & 0xffff0000).view(np.float32)


class Synth:
    def __init__(self, out, seed, ud):
        self.out, self.ud = out, ud
        self.rng = np.random.default_rng(seed)
        self.w = None

    # ---- tensors of the open file
    def blocks(self, qtype, rows, cols, rms):
        """rows x cols weights of a block type as bytes: random codes, scales for a weight RMS near `rms`."""
        bw, bb = gguf.GGML_QUANT_SIZES[qtype]
        nb = rows * cols // bw
        b = self.rng.integers(0, 256, size=(nb, bb), dtype=np.uint8)
        jitter = self.rng.uniform(0.5, 1.5, size=nb)
        if qtype in (Q.IQ2_XXS, Q.IQ2_XS, Q.IQ2_S):      # d (ls + 0.5) / 4 x {8, 25, 43}
            b[:, 0:2] = f16(rms / 60.0 * jitter).reshape(nb, 2)
        elif qtype == Q.IQ3_XXS:                           # d (ls + 0.5) / 2 x {4 .. 62}
            b[:, 0:2] = f16(rms / 150.0 * jitter).reshape(nb, 2)
        elif qtype == Q.Q5_K:                              # d sc u - dmin m: sc, m in 0..63, u in 0..31
            d = rms / 330.0 * jitter
            b[:, 0:2] = f16(d).reshape(nb, 2)
            b[:, 2:4] = f16(d * 15.5).reshape(nb, 2)
        elif qtype == Q.IQ1_S:                             # d (2 ls + 1) (g +- 1/8), g in -1..1, ls in 0..7
            b[:, 0:2] = f16(rms / 7.0 * jitter).reshape(nb, 2)
        elif qtype == Q.Q2_K:                              # d sc q - dmin m: sc, m in 0..15, q in 0..3
            d = rms / 16.0 * jitter
            b[:, 80:82] = f16(d).reshape(nb, 2)
            b[:, 82:84] = f16(d * 1.5).reshape(nb, 2)
        elif qtype == Q.Q6_K:                              # d sc (q - 32): sc in -128..127, q in 0..63
            b[:, 208:210] = f16(rms / 1370.0 * jitter).reshape(nb, 2)
        elif qtype == Q.Q8_0:                              # d q, q in -128..127
            b[:, 0:2] = f16(rms / 74.0 * jitter).reshape(nb, 2)
        elif qtype == Q.IQ4_NL:                            # d k, |k| <= 127
            b[:, 0:2] = f16(rms / 70.0 * jitter).reshape(nb, 2)
        elif qtype == Q.MXFP4:                             # 2 e2m1 2^(e - 128): e2m1 RMS ~ 3.3
            b[:, 0] = np.clip(np.round(127 + np.log2(rms / 3.3 * jitter)), 100, 140).astype(np.uint8)
        else:
            raise ValueError(qtype)
        return b.reshape(-1)

    def q(self, name, qtype, shape, rms=None):
        """A block-quantised tensor. shape: outermost first (experts, rows, cols); rms defaults to 1 / sqrt(cols)."""
        rows = int(np.prod(shape[:-1]))
        data = self.blocks(qtype, rows, shape[-1], rms if rms else 1.0 / np.sqrt(shape[-1]))
        bw, bb = gguf.GGML_QUANT_SIZES[qtype]  # gguf-py takes a quantised tensor's shape in bytes per row
        self.w.add_tensor(name, data, raw_shape=(*shape[:-1], shape[-1] // bw * bb), raw_dtype=qtype)

    def bf16(self, name, shape, rms=None):
        x = (self.rng.standard_normal(shape) * (rms if rms else 1.0 / np.sqrt(shape[-1]))).astype(np.float32)
        u = (x.view(np.uint32) + 0x8000 >> 16).astype(np.uint16)
        self.w.add_tensor(name, u.view(np.uint8).reshape(-1), raw_shape=(*shape[:-1], shape[-1] * 2), raw_dtype=Q.BF16)

    def f32(self, name, x):
        self.w.add_tensor(name, np.ascontiguousarray(x, dtype=np.float32))

    def norm(self, n):
        return 1 + 0.1 * self.rng.standard_normal(n)

    # ---- files
    def open(self, name, arch):
        self.w = gguf.GGUFWriter(os.path.join(self.out, name), arch)

    def close(self):
        self.w.write_header_to_file()
        self.w.write_kv_data_to_file()
        self.w.write_tensors_to_file()
        self.w.close()
        self.w = None

    def layer(self, p, l, nexp, drafter):
        """One decoder layer (main model or drafter block) under the tensor prefix p."""
        rng = self.rng
        ratio = 0 if drafter else RATIOS[l]
        self.f32(p + 'attn_norm.weight', self.norm(DIM))
        self.f32(p + 'ffn_norm.weight', self.norm(DIM))
        self.f32(p + 'attn_sinks.weight', 0.1 * rng.standard_normal(HEADS))
        self.f32(p + 'attn_kv_a_norm.weight', self.norm(HEAD_DIM))
        self.f32(p + 'attn_q_a_norm.weight', self.norm(QL))
        # the ranges of the real model's parameters (router bias near 9.8, positive hc scales, hc bases of a few units)
        self.f32(p + 'exp_probs_b.bias', 9.8 + 0.1 * rng.standard_normal(nexp))
        for s in ('attn', 'ffn'):
            self.f32(p + f'hc_{s}_base.weight', 3 * rng.standard_normal(HC * HC + 2 * HC) - 2)
            self.f32(p + f'hc_{s}_scale.weight', rng.uniform(0.01, 0.06, 3))
            self.f32(p + f'hc_{s}_fn.weight', 0.025 * rng.standard_normal((HC * HC + 2 * HC, HC * DIM)))
        ud = self.ud and not drafter
        q6 = ud and l >= UD_Q6
        dense = Q.Q8_0 if drafter or (ud and not q6) else Q.Q6_K if q6 else Q.Q5_K
        self.q(p + 'attn_q_a.weight', Q.Q6_K if q6 else Q.Q8_0, (QL, DIM))
        self.q(p + 'attn_kv.weight', Q.Q6_K if q6 else Q.Q8_0, (HEAD_DIM, DIM))
        self.q(p + 'attn_q_b.weight', dense, (HEADS * HEAD_DIM, QL))
        if drafter or ud:
            self.q(p + 'attn_output_a.weight', dense, (OG * OL, HEADS // OG * HEAD_DIM))
        else:
            self.q(p + 'attn_output_a.weight', dense, (OG, OL, HEADS // OG * HEAD_DIM))
        self.q(p + 'attn_output_b.weight', dense, (DIM, OG * OL))
        if drafter:
            self.f32(p + 'ffn_gate_inp.weight', rng.standard_normal((nexp, DIM)) / np.sqrt(DIM))
        elif ud:  # bf16 values stored as F32
            x = (rng.standard_normal((nexp, DIM)) / np.sqrt(DIM)).astype(np.float32)
            self.f32(p + 'ffn_gate_inp.weight', bf16_rounded(x))
        else:
            self.bf16(p + 'ffn_gate_inp.weight', (nexp, DIM))
        if ratio and l in KV_SRC:
            self.f32(p + 'attn_compressor_norm.weight', self.norm(HEAD_DIM))
            self.bf16(p + 'attn_compressor_kv.weight', (HEAD_DIM, DIM))
            if ratio > 1:
                self.bf16(p + 'attn_compressor_gate.weight', (HEAD_DIM, DIM))
            self.f32(p + 'indexer.k_norm.weight', self.norm(ID))
            self.bf16(p + 'indexer.attn_k.weight', (ID, HEAD_DIM))
        if ratio and l in IDX_SRC:
            self.bf16(p + 'indexer.proj.weight', (IH, DIM))
            self.bf16(p + 'indexer.attn_q_b.weight', (IH * ID, QL))
        eng_cols = (ENG_NGRAM - 1) * ENG_HEADS * ENG_DIM
        if not drafter and l in ENG_LAYERS and ud:
            def bf(shape):
                return bf16_rounded((rng.standard_normal(shape) / np.sqrt(shape[-1])).astype(np.float32))
            self.f32(p + 'engram_gate.weight', bf((HC, DIM)) * bf((HC, DIM)))
            self.q(p + 'engram_kv.weight', Q.Q6_K, (DIM * (HC + 1), eng_cols))
        elif not drafter and l in ENG_LAYERS:
            self.bf16(p + 'engram_k.weight', (HC, DIM))
            self.bf16(p + 'engram_q.weight', (HC, DIM))
            self.q(p + 'engram_wkv.weight', Q.Q5_K, (DIM * (HC + 1), eng_cols))
        shared = Q.Q8_0 if drafter or (ud and not q6) else Q.Q5_K
        types = UD_EXPERT_TYPES if self.ud else EXPERT_TYPES
        for i, (nm, n, k) in enumerate((('gate', INTER, DIM), ('up', INTER, DIM), ('down', DIM, INTER))):
            # --ud: gate and up of a layer share their type (as in the UD files), the down projection the next one
            t = Q.MXFP4 if drafter else types[(l + (i == 2 if self.ud else i)) % len(types)]
            self.q(p + f'ffn_{nm}_exps.weight', t, (nexp, n, k))
            self.q(p + f'ffn_{nm}_shexp.weight', shared, (n, k))

    def model(self, eng_primes):
        """syn.gguf: hyperparameters, the Engram hash metadata, embedding, head and the layers."""
        self.open('syn.gguf', 'deepseek41')
        w, A = self.w, 'deepseek41.'
        u32 = (('block_count', LAYERS), ('context_length', 1048576), ('embedding_length', DIM),
               ('attention.head_count', HEADS), ('attention.key_length', HEAD_DIM), ('rope.dimension_count', ROPE),
               ('attention.q_lora_rank', QL), ('attention.output_lora_rank', OL),
               ('attention.output_group_count', OG), ('expert_count', NEXP), ('expert_shared_count', 1),
               ('expert_used_count', TOPK), ('expert_feed_forward_length', INTER), ('attention.sliding_window', 128),
               ('hyper_connection.count', HC), ('hyper_connection.sinkhorn_iterations', 20),
               ('attention.indexer.head_count', IH), ('attention.indexer.key_length', ID),
               ('attention.indexer.top_k', ITOPK), ('rope.scaling.original_context_length', 65536),
               ('hash_layer_count', 0), ('attention.candidate_source_layer_id', CAND),
               ('attention.candidate_topk_blocks', 8), ('attention.candidate_block_size', 4),
               ('engram_head_dim', ENG_DIM), ('engram_n_heads', ENG_HEADS), ('engram_max_ngram_size', ENG_NGRAM),
               ('engram_vocab_size', ENG_VOCAB), ('engram_compressed_vocab_size', ENG_CV),
               ('engram_pad_token_id', ENG_PAD))
        for k, v in u32:
            w.add_uint32(A + k, v)
        f32 = (('expert_weights_scale', 1.5), ('attention.layer_norm_rms_epsilon', 1e-20),
               ('hyper_connection.epsilon', 1e-6), ('rope.freq_base', 10000.0),
               ('attention.compress_rope_freq_base', 160000.0), ('rope.scaling.factor', 16.0),
               ('rope.scaling.yarn_beta_fast', 32.0), ('rope.scaling.yarn_beta_slow', 1.0))
        for k, v in f32:
            w.add_float32(A + k, v)
        w.add_string('general.name', 'DeepSeek-V4.1-Flash synthetic')
        w.add_string(A + 'rope.scaling.type', 'yarn')
        w.add_string(A + 'expert_scoring_func', 'sqrtsoftplus')
        w.add_bool(A + 'expert_weights_norm', True)
        w.add_bool(A + 'engram.present', True)
        w.add_array(A + 'swiglu_clamp_exp', [10.0] * LAYERS)
        w.add_array(A + 'swiglu_clamp_shexp', [10.0] * LAYERS)
        w.add_array(A + 'attention.compress_ratios', RATIOS)
        w.add_array(A + 'kv_source_layer_ids', KV_SRC)
        w.add_array(A + 'index_source_layer_ids', IDX_SRC)
        w.add_array(A + 'dspark_target_layer_ids', D_TARGETS)
        w.add_array(A + 'engram.layer_ids', ENG_LAYERS)
        w.add_array(A + 'engram.num_embeddings', [int(p.sum()) for p in eng_primes])
        w.add_uint32('tokenizer.ggml.bos_token_id', 0)
        w.add_uint32('tokenizer.ggml.eos_token_id', 1)
        # Engram hash metadata: classes in first-seen order, odd multipliers below 2^63 / classes, consecutive primes
        ids = np.arange(VOCAB)
        w.add_tensor('engram_token_map.weight', np.where(ids < ENG_CV, ids, (ids * 7919) % ENG_CV).astype(np.int32))
        w.add_tensor('engram_primes.weight', eng_primes)
        w.add_tensor('engram_offsets.weight', np.cumsum(eng_primes, axis=1) - eng_primes)
        mult = self.rng.integers(1, 1 << 40, size=(len(ENG_LAYERS), ENG_NGRAM), dtype=np.int64) | 1
        w.add_tensor('engram_multipliers.weight', mult)
        # --ud: RMS 3, since a Q8_0 embedding of RMS 1 leaves this random model's routing at near-ties, where rounding
        # decides the experts
        self.q('token_embd.weight', Q.Q8_0 if self.ud else Q.Q5_K, (VOCAB, DIM), rms=3.0 if self.ud else 1.0)
        self.q('output.weight', Q.Q6_K if self.ud else Q.Q5_K, (VOCAB, DIM))
        self.f32('output_norm.weight', self.norm(DIM))
        for l in range(LAYERS):
            self.layer(f'blk.{l}.', l, NEXP, False)
        self.close()

    def drafter(self):
        """dspark-syn.gguf: the DSpark drafter (dflash architecture)."""
        self.open('dspark-syn.gguf', 'dflash')
        for k, v in (('block_count', D_BLOCKS), ('block_size', 5), ('expert_count', D_NEXP),
                     ('expert_used_count', D_TOPK)):
            self.w.add_uint32('dflash.' + k, v)
        self.w.add_array('dflash.target_layers', D_TARGETS)
        self.w.add_uint32('tokenizer.ggml.mask_token_id', 128799)
        for i in range(D_BLOCKS):
            self.layer(f'blk.{i}.', i, D_NEXP, True)
        self.f32('enc.output_norm.weight', self.norm(DIM))
        self.q('fc.weight', Q.Q8_0, (DIM, len(D_TARGETS) * DIM))
        self.f32('conf_proj.weight', self.rng.standard_normal((1, DIM + MARKOV)) / np.sqrt(DIM + MARKOV))
        self.f32('output_norm.weight', self.norm(DIM))
        self.bf16('markov_w1.weight', (VOCAB, MARKOV), rms=1.0)
        self.bf16('markov_w2.weight', (VOCAB, MARKOV))
        self.close()

    def engram(self, eng_primes):
        """engram-syn.gguf: one IQ4_NL table per Engram layer, a row per hash bucket."""
        self.open('engram-syn.gguf', 'deepseek41')
        for i, l in enumerate(ENG_LAYERS):
            self.q(f'blk.{l}.engram_embd.weight', Q.IQ4_NL, (int(eng_primes[i].sum()), ENG_DIM), rms=1.0)
        self.close()


def primes_from(n, count):
    out = []
    while len(out) < count:
        if n > 1 and all(n % d for d in range(2, int(n ** 0.5) + 1)):
            out.append(n)
        n += 1
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('out', help='output directory')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--ud', action='store_true', help="unsloth's UD layout")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    # the Engram hash buckets: consecutive primes from the Engram vocabulary size, (ngram - 1) x heads per layer
    ncols = (ENG_NGRAM - 1) * ENG_HEADS
    eng_primes = np.array(primes_from(ENG_VOCAB, len(ENG_LAYERS) * ncols), dtype=np.int64)
    eng_primes = eng_primes.reshape(len(ENG_LAYERS), ncols)
    s = Synth(args.out, args.seed, args.ud)
    s.model(eng_primes)
    s.drafter()
    s.engram(eng_primes)
    print('wrote', args.out, '(syn.gguf, dspark-syn.gguf, engram-syn.gguf)')


if __name__ == '__main__':
    main()
