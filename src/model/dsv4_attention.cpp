// DSV4: the DSV4.1 indexer and the CPU attention.
#include "model/dsv4_impl.h"

namespace xeno {

// The DSV4.1 indexer (model.py Indexer.forward on an index source; any step size). Token t at position q sees
// nvis = (q + 1) / r index keys of its kv source and keeps the index_topk best by Σ_h w_h · relu(q_h · k) (chunked
// prefill and decode apply the same per-token rule, so any chunking equals token-by-token).
// Two-level top-k: the candidate source scores every visible key anyway — it also ranks blocks of CB keys by their
// best key (the block of the newest key pinned) and publishes the CK best per token as a bit mask (indexer.cmask);
// a masked index source after it scores only inside its token's candidate blocks. Both are no-ops while a token's
// reachable blocks fit CK (indexer.call), and nothing of it outlives the forward.
// Work: every thread scores the 64-key blocks its node holds (owned_blocks) — on AMX the bf16 brgemm (one shape per
// token whatever T is), else VNNI int8 — and keeps per token a sorted local top-k (+ top-CK blocks at the candidate
// source); after a barrier the threads split the (token, list) merges (dsv41_select.h). A masked layer scores only
// the 16-key groups holding one of the token's candidate blocks: VNNI one call per run of groups, bf16 one brgemm per
// (token, key block) over the span of the step's union of groups in that block. Per-key scores do not depend on the
// span (idx_bf16_span_check enforces it at setup), so decode, verification and any chunking select identically.
void Dsv4Model::Impl::indexer_select_v41(WorkerCtx& w, int l, int pos, int T, int max_sel) {
  ZoneScopedN("indexer");
  const LayerW& lw = L[l];
  const LayerState& kst = S[lw.kv_src];
  const int r = lw.ratio, IH = c.index_heads, ID = c.index_dim, K = c.index_topk, NT = w.nthreads;
  const int CB = c.candidate_block_size, CK = c.candidate_topk_blocks;
  const bool csrc = l == c.candidate_source_layer, ucand = c.uses_candidates(l);
  const int nvis_last = visible(pos + T - 1, r);
  auto mask_of = [&](int t) { return indexer.cmask + (size_t)t * indexer.cm_words; };
  auto select_all = [&](int t, int nvis) {
    int32_t* sel = bufs.sel + (size_t)t * max_sel;
    for (int j = 0; j < nvis; ++j) sel[j] = j;
    bufs.nsel[t] = nvis;
  };
  // every token sees ≤ K keys: all selected; the candidate source's tokens then reach ≤ ceil(K / CB) ≤ CK blocks
  // (v41_setup) — all candidates
  if (nvis_last <= K) {
    int b, e;
    w.split(T, b, e);
    for (int t = b; t < e; ++t) {
      select_all(t, visible(pos + t, r));
      if (csrc) indexer.call[t] = 1;
    }
    return;
  }
  // masked layers: the groups of key block kb token t scores (bit g = group 4·kb + g)
  auto groups_of = [&](int t, int kb) {
    return cmask_groups(mask_of(t), kb, visible(pos + t, r), CB, indexer.call[t]);
  };
  // bf16 queries: bufs.iq16, written per node's heads in run_layer's q post (complete since the q-ready barrier)
  const int ngrp = (nvis_last + kIdxGroup - 1) / kIdxGroup, nblk = (ngrp + 3) / 4;
  thread_local std::vector<int> mine;      // this thread's 64-key blocks (held by its node on large caches)
  thread_local std::vector<uint8_t> mgrp;  // masked layers: per block of mine, the union of the step's tokens' groups
  owned_blocks(w, nblk, kst.icomp.stripe_bytes(), (size_t)4 * kIdxGroupBytes, mine);
  if (ucand) {  // only the key blocks some token of the step scores (sees > K keys) and wants, with their groups
    thread_local std::vector<uint32_t> uw;  // union words (scratch)
    thread_local std::vector<int64_t> mwords;
    cmask_step_union(
        {T, K, CB, indexer.cmask, indexer.cm_words, indexer.call}, [&](int t) { return (int64_t)visible(pos + t, r); },
        mine, mgrp, uw, mwords);
  }
  const int nmine = (int)mine.size(), ldsc = std::max(1, nmine) * kIdxKeyBlk;
  thread_local Vec64<uint16_t> kp;  // kp / cb: the indexer brgemm's B / C (cache-line aligned)
  thread_local Vec64<float> cb;
  thread_local std::vector<float> sc;
  thread_local std::vector<uint64_t> loc;
  thread_local std::vector<uint8_t> gms;  // [kSub][nmine]: the groups each token of a round scores per block
  // bf16 key blocks ([64 pairs][64][2]; masked layers: the union's span [64 pairs][16·ng][2]) are packed from the
  // fp4 cache per step. A step of one round (decode / verify: T <= kSub) packs each block just before scoring it
  // against the round's tokens (jit: a 16 KB thread-local block, L1-resident); longer chunks pack the thread's whole
  // slice once and reuse it over their rounds (a decode step's whole slice can exceed the L2 at long contexts). jit is
  // the loop order of the VNNI path too.
  const bool jit = T <= IndexerScratch::kSub;
  auto pack_block = [&](int i, uint16_t* kb) {
    if (!ucand) {
      idx_pack_keys_bf16(kst.icomp.data(), mine[i] * 4, ngrp, 1, kb);
      return;
    }
    int g0, ng;
    cmask_span(mgrp[i], g0, ng);
    idx_pack_span_bf16(kst.icomp.data(), mine[i] * 4 + g0, ng, kb);
  };
  if (indexer.bf16) {
    kp.resize(jit ? (size_t)kIdxKeyBlkElems : (size_t)std::max(1, nmine) * kIdxKeyBlkElems);
    if (!jit)
      for (int i = 0; i < nmine; ++i) pack_block(i, kp.data() + (size_t)i * kIdxKeyBlkElems);
    cb.resize((size_t)IH * kIdxKeyBlk);
  }
  const uint16_t* kblk = indexer.bf16 ? kp.data() : nullptr;  // jit: the one packed block; else the slice (+ k · elems)
  sc.resize((size_t)IndexerScratch::kSub * ldsc);
  gms.resize((size_t)IndexerScratch::kSub * std::max(1, nmine));
  // scores of token t against this thread's block k (the bf16 kernel reads the packed block kb)
  auto score_block = [&](int t, int k, unsigned gm, const uint16_t* kb, float* o) {
    const float* iw = bufs.iw + (size_t)t * IH;
    const size_t qi = (size_t)t * IH;
    const int g0 = mine[k] * 4;
    if (indexer.bf16) {
      const uint16_t* A = bufs.iq16 + qi * ID;
      if (!ucand) {
        XENO_CHECK(idx_scores_bf16(A, 1, IH, kb, iw, o, ldsc, cb.data()), "bf16 indexer brgemm");
      } else {  // the step union's span of this block (decode: the token's own)
        int gs, ng;
        cmask_span(mgrp[k], gs, ng);
        XENO_CHECK(idx_scores_bf16_span(A, IH, kb, ng, iw, o + gs * kIdxGroup, cb.data()),
                   "bf16 indexer brgemm (span)");
      }
      return;
    }
    auto vnni = [&](int ga, int gb) {
      idx_scores_vnni(bufs.iq8 + qi * ID, bufs.iqs + qi * (ID / 32), bufs.iqsum + qi * (ID / 32), iw, IH,
                      kst.icomp.data(), ga, gb, o + (size_t)(ga - g0) * kIdxGroup);
    };
    if (!ucand) {
      vnni(g0, std::min(g0 + 4, ngrp));
      return;
    }
    for (int g = 0; g < 4;) {  // one call per run of consecutive groups (per-key scores do not depend on the range)
      if (!(gm >> g & 1)) {
        ++g;
        continue;
      }
      int ge = g;
      while (ge < 4 && (gm >> ge & 1)) ++ge;
      vnni(g0 + g, g0 + ge);
      g = ge;
    }
  };
  for (int t0 = 0; t0 < T; t0 += IndexerScratch::kSub) {
    const int tn = std::min(IndexerScratch::kSub, T - t0);
    // the groups each token scores of each block (0: the block is skipped for that token)
    for (int i = 0; i < tn; ++i) {
      const int t = t0 + i, nvis = visible(pos + t, r);
      uint8_t* g = gms.data() + (size_t)i * std::max(1, nmine);
      for (int k = 0; k < nmine; ++k) {
        const int64_t j0 = (int64_t)mine[k] * kIdxKeyBlk;
        g[k] = nvis > K && j0 < nvis ? (ucand ? (uint8_t)groups_of(t, mine[k]) : 15) : 0;
      }
    }
    // scores: blocks outer when packing just in time (one pack per block per round), tokens outer otherwise
    if (jit) {
      for (int k = 0; k < nmine; ++k) {
        bool any = false;
        for (int i = 0; i < tn && !any; ++i) any = gms[(size_t)i * nmine + k] != 0;
        if (!any) continue;
        if (indexer.bf16) pack_block(k, kp.data());
        for (int i = 0; i < tn; ++i) {
          const unsigned gm = gms[(size_t)i * nmine + k];
          if (gm) score_block(t0 + i, k, gm, kblk, sc.data() + (size_t)i * ldsc + (size_t)k * kIdxKeyBlk);
        }
      }
    } else {
      for (int i = 0; i < tn; ++i)
        for (int k = 0; k < nmine; ++k) {
          const unsigned gm = gms[(size_t)i * nmine + k];
          if (gm)
            score_block(t0 + i, k, gm, kblk ? kblk + (size_t)k * kIdxKeyBlkElems : nullptr,
                        sc.data() + (size_t)i * ldsc + (size_t)k * kIdxKeyBlk);
        }
    }
    for (int i = 0; i < tn; ++i) {
      const int t = t0 + i, nvis = visible(pos + t, r);
      float* st = sc.data() + (size_t)i * ldsc;
      uint64_t* out = indexer.cnd.data() + ((size_t)w.tid * IndexerScratch::kSub + i) * K;
      int& nout = indexer.ncnd[(size_t)w.tid * IndexerScratch::kSub + i];
      nout = 0;
      if (csrc) indexer.bcnd[(size_t)w.tid * IndexerScratch::kSub + i].clear();
      if (nvis <= K) continue;  // selected whole in the merge
      const bool all = !ucand || indexer.call[t];
      loc.clear();
      for (int k = 0; k < nmine; ++k) {
        const int64_t j0 = (int64_t)mine[k] * kIdxKeyBlk;
        if (j0 >= nvis) continue;
        const unsigned gm = ucand ? gms[(size_t)i * nmine + k] : 0;
        if (ucand && !gm) continue;
        // local list: the scored keys this token may select (visible, and in its candidate blocks when masked)
        idx_local_keys(st + (size_t)k * kIdxKeyBlk, j0, (int)std::min<int64_t>(kIdxKeyBlk, nvis - j0), gm, mask_of(t),
                       all, CB, loc);
      }
      idx_keep_best_keys(loc, K);
      std::copy(loc.begin(), loc.end(), out);
      nout = (int)loc.size();
      if (csrc && !cand_all(nvis, CB, CK)) {  // the source scores every visible key of its blocks: block maxima
        std::vector<uint64_t>& bl = indexer.bcnd[(size_t)w.tid * IndexerScratch::kSub + i];
        for (int k = 0; k < nmine; ++k) {
          const int64_t j0 = (int64_t)mine[k] * kIdxKeyBlk;
          if (j0 >= nvis) continue;
          idx_block_max_keys(st + (size_t)k * kIdxKeyBlk, j0, (int)std::min<int64_t>(kIdxKeyBlk, nvis - j0), nvis, CB,
                             bl);
        }
        idx_keep_best_keys(bl, CK);
      }
    }
    w.barrier_all();
    // merges: (token, list) items over the threads — the candidate source's mask merge (CK picks) and top-k merge (K
    // picks) of a token run on different threads (at T = 1: two threads instead of one doing both)
    const int per = csrc ? 2 : 1;
    int b, e;
    w.split(tn * per, b, e);
    thread_local std::vector<const uint64_t*> lists;
    thread_local std::vector<int> lens;
    lists.resize(NT);
    lens.resize(NT);
    for (int it = b; it < e; ++it) {
      const int i = it / per, t = t0 + i, nvis = visible(pos + t, r);
      if (csrc && it % per == 0) {  // the candidate mask (with indexer.call; read by the later masked layers)
        indexer.call[t] = cand_all(nvis, CB, CK);
        if (!indexer.call[t]) {
          for (int th = 0; th < NT; ++th) {
            const std::vector<uint64_t>& bl = indexer.bcnd[(size_t)th * IndexerScratch::kSub + i];
            lists[th] = bl.data();
            lens[th] = (int)bl.size();
          }
          // a set (no order): galloping selection of the CK best (idx_kway_top_set), then the cut prefixes' bits
          thread_local std::vector<int> cut;
          cut.resize(NT);
          cmask_from_lists(lists.data(), lens.data(), NT, CK, (nvis + CB - 1) / CB, mask_of(t), cut.data());
        }
        continue;
      }
      if (nvis <= K) {  // v41_setup: a token seeing ≤ K keys has every block as a candidate
        select_all(t, nvis);
        continue;
      }
      for (int th = 0; th < NT; ++th) {
        lists[th] = indexer.cnd.data() + ((size_t)th * IndexerScratch::kSub + i) * K;
        lens[th] = indexer.ncnd[(size_t)th * IndexerScratch::kSub + i];
      }
      int32_t* sel = bufs.sel + (size_t)t * max_sel;
      int n = 0;
      idx_kway_merge_keys(lists.data(), lens.data(), NT, K, [&](uint64_t x) { sel[n++] = idx_key_j(x); });
      bufs.nsel[t] = n;
    }
    if (t0 + IndexerScratch::kSub < T) w.barrier_all();  // the next round reuses the lists
  }
}

// Decode / verification: MQA heads share every entry, so the node's threads split the entries (flash-decoding split-K):
// each entry is decoded once and used by all of the node's heads with an online softmax; the per-thread partials are
// merged afterwards.
void Dsv4Model::Impl::attention_split(WorkerCtx& w, int l, int pos, int T) {
  ZoneScopedN("attention (split)");
  LayerW& lw = L[l];
  NodeScratch& s = ns[w.node];
  const int D = c.head_dim, R = c.rope_dim;
  const float scale = 1.f / std::sqrt((float)D);
  const int PS = attn_rec_ld(D);  // record: acc[D], m, l (attn.h)
  thread_local std::vector<const uint8_t*> ents;
  thread_local AttnScratch scr;
  for (int t = 0; t < T; ++t) {
    attention_entries(l, pos, T, t, w.node, ents, [&](int n, int& b, int& e) { node_split(w, n, b, e); });
    // the DSpark drafter stays on fp32 (bf16 Q / rope dims shift its first-position logits off the reference)
    mqa_partial(bufs.q + ((size_t)t * c.n_heads + (size_t)w.node * hpn) * D, hpn, ents.data(), (int)ents.size(), D,
                scale, s.att_part + ((size_t)w.ltid * kParTok + t) * hpn * PS, PS, scr, lw.dspark);
  }
  w.barrier_node();
  // merge: node threads split (token, head) pairs
  int b, e;
  node_split(w, T * hpn, b, e);
  for (int idx = b; idx < e; ++idx) {
    const int t = idx / hpn, hl = idx % hpn, h = w.node * hpn + hl;
    float M = lw.attn_sink[w.node][h];
    for (int th = 0; th < w.lthreads; ++th)
      M = std::max(M, attn_rec_m(s.att_part + (((size_t)th * kParTok + t) * hpn + hl) * PS, D));
    double den = std::exp((double)lw.attn_sink[w.node][h] - M);
    float* o = s.o_grp + (size_t)t * hpn * D + (size_t)hl * D;
    std::fill(o, o + D, 0.f);
    for (int th = 0; th < w.lthreads; ++th) {
      const float* pp = s.att_part + (((size_t)th * kParTok + t) * hpn + hl) * PS;
      if (attn_rec_l(pp, D) <= 0.f) continue;
      const float f = std::exp(attn_rec_m(pp, D) - M);
      den += (double)attn_rec_l(pp, D) * f;
      axpy(f, pp, o, D);
    }
    const float inv = (float)(1.0 / den);
    for (int d = 0; d < D; ++d) o[d] *= inv;
    rope_interleaved(o + D - R, rope_at(lw, pos + t), R, true);
  }
}

// Prefill: node threads split tokens; each token attends with all of the node's heads at once (mqa_attend: entries
// decoded once per 64-entry block, online softmax). Output -> s.o_grp [T][hpn * D]
void Dsv4Model::Impl::attention(WorkerCtx& w, int l, int pos, int T) {
  ZoneScopedN("attention");
  if (par_select && T <= kParTok && hpn <= 64 && w.lthreads > 1) {
    attention_split(w, l, pos, T);
    return;
  }
  auto rows = [&](int b, int e) { attention_rows(w, l, pos, T, b, e); };
  if (T > kDecodeMaxT) {  // a token's row is its own: the node's threads claim runs of tokens
    const int chunk = std::clamp(T / (w.lthreads * 8), 1, 16);
    claims.claim(w, T, true, [&](int from, int e) { return std::min(from + chunk, e); }, rows);
    return;
  }
  int b, e;
  node_split(w, T, b, e);
  rows(b, e);
}

}  // namespace xeno
