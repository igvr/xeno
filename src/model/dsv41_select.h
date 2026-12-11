// DeepSeek-V4.1 indexer selection pieces (model.py: Indexer.forward's top-k, select_candidate_blocks), portable: no
// intrinsics, so the native tests run them on hosts without AVX-512. The engine (dsv4_attention.cpp indexer_select_v41)
// scores slices of the compressed positions per thread, keeps per-thread sorted lists (idx_key) with these helpers and
// merges them:
//   top-k:      the k best (score, then the lower position) of the union of the threads' sorted local top-k lists;
//   candidates: blocks of CB positions scored by their best position, the block holding the newest visible position
//               pinned (+inf), the CK best blocks of the union of the threads' sorted local top-CK block lists; a
//               block with no reachable position never enters a list (model.py: picks of -inf dropped).
// Ties: model.py's torch.topk leaves their order unspecified; here score descending, then position ascending — the
// same rule on every split, so decode and speculative verification select identically.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <vector>

namespace xeno {

struct IdxCand {
  float s;
  int32_t j;  // compressed position (top-k) or block index (candidates)
};
inline bool idx_better(const IdxCand& a, const IdxCand& b) { return a.s > b.s || (a.s == b.s && a.j < b.j); }

// ---- the same order as one unsigned 64-bit key (the engine's lists): idx_better(a, b) ⇔ idx_key(a) > idx_key(b).
// High word: the score's bits made monotone (−0 → +0 first: idx_better compares them equal); low word: ~j (lower
// position = larger key). Scores are never NaN (Σ w · relu(finite)); a NaN would get a fixed place instead of
// idx_better's inconsistent one. A sort / select / merge on keys is one integer compare per step instead of a float
// compare + tie branch, and the k-way merge below keeps the keys in its heap (no list indirection per compare).
inline uint64_t idx_key(float s, int32_t j) {
  s += 0.f;  // −0 + 0 = +0 (round to nearest)
  uint32_t u;
  memcpy(&u, &s, 4);
  u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
  return (uint64_t)u << 32 | (uint32_t)~(uint32_t)j;
}
inline int32_t idx_key_j(uint64_t k) { return (int32_t)~(uint32_t)k; }
// keep the k largest keys of v (the k best candidates), sorted descending
inline void idx_keep_best_keys(std::vector<uint64_t>& v, int k) {
  const size_t kk = std::min<size_t>((size_t)std::max(k, 0), v.size());
  if (kk < v.size()) std::nth_element(v.begin(), v.begin() + kk, v.end(), std::greater<uint64_t>());
  v.resize(kk);
  std::sort(v.begin(), v.end(), std::greater<uint64_t>());
}
// k-way merge of nl descending key lists → the first k of their union, emit(key) per pick; returns the number emitted.
// A binary max-heap of (head key, list) pairs: the same std::pop_heap / push_heap sequence as a heap of list cursors
// compared through idx_better, but each compare is one integer compare of heap-resident keys instead of two dependent
// loads per side + a float compare and tie branch. Keys are distinct across lists. The merge is bound by its
// dependent load chain, not by mispredicts.
template <class Emit>
int idx_kway_merge_keys(const uint64_t* const* lists, const int* lens, int nl, int k, Emit emit) {
  struct Head {
    uint64_t key;
    int list, pos;
  };
  thread_local std::vector<Head> heap;
  heap.clear();
  auto lower = [](const Head& x, const Head& y) { return x.key < y.key; };
  for (int i = 0; i < nl; ++i)
    if (lens[i] > 0) heap.push_back({lists[i][0], i, 0});
  std::make_heap(heap.begin(), heap.end(), lower);
  int n = 0;
  while (n < k && !heap.empty()) {
    std::pop_heap(heap.begin(), heap.end(), lower);
    Head& h = heap.back();
    emit(h.key);
    ++n;
    if (++h.pos < lens[h.list]) {
      h.key = lists[h.list][h.pos];
      std::push_heap(heap.begin(), heap.end(), lower);
    } else {
      heap.pop_back();
    }
  }
  return n;
}

// The k best of the union of nl descending key lists as a SET (the candidate mask: no order needed): cut[i] = how many
// of list i's leading keys are in it; returns Σ cut (= min(k, Σ lens)). Galloping selection: with m lists still holding
// keys and r picks left, take s = max(1, ⌊r / 2m⌋) keys at once from the list whose s-th next key x is the largest such
// key among the lists with ≥ s left. Every list has < s untaken keys above x (its s-th next is ≤ x, keys distinct), so
// ≤ m(s − 1) untaken keys beat x: while m(s − 1) + 1 ≤ r, x and the s − 1 above it are all in the top r. s halves
// per phase (≈ m pops each), so ≈ m·log2(k / m) heap pops of s keys + ≤ 2m single picks instead of k single picks.
// Same set exactly.
// cnt (optional) accumulates the comparator calls (the tests' op count).
inline int idx_kway_top_set(const uint64_t* const* lists, const int* lens, int nl, int k, int* cut, long* cnt = nullptr) {
  int r = k, m = 0;
  for (int i = 0; i < nl; ++i) {
    cut[i] = 0;
    m += lens[i] > 0;
  }
  struct Head {
    uint64_t key;  // the s-th next key of the list
    int list;
  };
  thread_local std::vector<Head> heap;
  long c = 0;
  auto lower = [&c](const Head& x, const Head& y) { ++c; return x.key < y.key; };
  while (r > 0 && m > 0) {
    int maxleft = 0;
    for (int i = 0; i < nl; ++i) maxleft = std::max(maxleft, lens[i] - cut[i]);
    const int s = std::max(1, std::min(r / (2 * m), maxleft));  // ≥ 1 list in the heap: every phase makes progress
    heap.clear();
    for (int i = 0; i < nl; ++i)
      if (lens[i] - cut[i] >= s) heap.push_back({lists[i][cut[i] + s - 1], i});
    std::make_heap(heap.begin(), heap.end(), lower);
    // the phase ends when the bound fails (s > 1) or no list has s keys left
    while (r > 0 && !heap.empty() && (s == 1 || (int64_t)m * (s - 1) + 1 <= r)) {
      std::pop_heap(heap.begin(), heap.end(), lower);
      Head& h = heap.back();
      const int take = std::min(s, r);  // s ≤ r always (s = 1 or m(s − 1) + 1 ≤ r with m ≥ 1); kept for safety
      cut[h.list] += take;
      r -= take;
      const int left = lens[h.list] - cut[h.list];
      if (!left) --m;
      if (left >= s) {
        h.key = lists[h.list][cut[h.list] + s - 1];
        std::push_heap(heap.begin(), heap.end(), lower);
      } else {
        heap.pop_back();
      }
    }
    if (s == 1) break;  // s = 1 ran until r = 0 or every list was empty
  }
  if (cnt) *cnt += c;
  return k - r;
}

// ---- candidate masks: one bit per block of CB compressed positions (32 blocks per word), per token
inline bool cmask_bit(const uint32_t* m, int64_t b) { return (m[b >> 5] >> (b & 31)) & 1u; }
inline void cmask_set(uint32_t* m, int64_t b) { m[b >> 5] |= 1u << (b & 31); }
// bits [b0, b1) as the low bits of a word (b1 − b0 ≤ 64); reads only the words the range touches (a token's mask is
// written up to its own reachable blocks)
inline uint64_t cmask_range(const uint32_t* m, int64_t b0, int64_t b1) {
  uint64_t v = 0;
  for (int k = 0; b0 < b1;) {
    const int sh = (int)(b0 & 31), n = (int)std::min<int64_t>(32 - sh, b1 - b0);
    v |= (uint64_t)((m[b0 >> 5] >> sh) & (uint32_t)((1ull << n) - 1)) << k;
    k += n;
    b0 += n;
  }
  return v;
}
inline bool cmask_any(const uint32_t* m, int64_t b0, int64_t b1) {  // any bit in [b0, b1), a word at a time
  for (; b0 < b1; b0 = std::min(b1, (b0 | 31) + 1))
    if ((m[b0 >> 5] >> (b0 & 31)) & (uint32_t)((1ull << std::min<int64_t>(32 - (b0 & 31), b1 - b0)) - 1)) return true;
  return false;
}
// The 16-key groups of 64-key block kb a masked token scores: bit g = group 4·kb + g holds a candidate block of the
// token among its nvis visible keys (all = every visible group: no mask). CB divides 16 (v41_setup), so a group is
// whole candidate blocks: no key of a group without a set bit can be selected: the block-sparse scoring unit (one
// AMX tile / VNNI group), at most 2·CK·CB keys per token instead of the 64·CK of whole key blocks.
inline unsigned cmask_groups(const uint32_t* m, int64_t kb, int64_t nvis, int CB, bool all) {
  const int64_t j0 = kb * 64;
  if (j0 >= nvis) return 0;
  const int ng = (int)std::min<int64_t>(4, (nvis - j0 + 15) / 16);
  if (all) return (1u << ng) - 1;
  const uint64_t v = cmask_range(m, j0 / CB, (std::min<int64_t>(j0 + 64, nvis) + CB - 1) / CB);
  if (!v) return 0;  // the common case of a masked token (≤ CK of its blocks are candidates)
  const int bpg = 16 / CB;  // mask bits per group (≤ 16)
  const uint64_t gm = (1ull << bpg) - 1;
  unsigned g = 0;
  for (int i = 0; i < ng; ++i) g |= (unsigned)(((v >> (i * bpg)) & gm) != 0) << i;
  return g;
}
// a token whose reachable blocks all fit in the candidate budget: the mask would keep every one (the masked layers
// skip it; model.py keeps them all through topk(min(CK, num_blocks)))
inline bool cand_all(int64_t nvis, int CB, int CK) { return (nvis + CB - 1) / CB <= CK; }

// Block maxima of a slice: entries [j0, j0 + n) with scores sc[0, n), j0 a multiple of CB; positions ≥ nvis are not
// reachable (masked -inf in model.py) — a block with none reachable is skipped. The block holding position nvis − 1
// (the newest visible) gets +inf. Appends (max, block) to out.
template <class Out>
inline void idx_block_max_any(const float* sc, int64_t j0, int n, int64_t nvis, int CB, Out out) {
  const int64_t last = (nvis - 1) / CB;
  for (int i = 0; i < n; i += CB) {
    const int64_t j = j0 + i;
    if (j >= nvis) break;
    const int m = (int)std::min<int64_t>({(int64_t)CB, (int64_t)n - i, nvis - j});
    float mx = sc[i];
    for (int u = 1; u < m; ++u) mx = std::max(mx, sc[i + u]);
    const int64_t b = j / CB;
    out(b == last ? INFINITY : mx, (int32_t)b);
  }
}
inline void idx_block_max(const float* sc, int64_t j0, int n, int64_t nvis, int CB, std::vector<IdxCand>& out) {
  idx_block_max_any(sc, j0, n, nvis, CB, [&](float s, int32_t b) { out.push_back({s, b}); });
}
// the same as keys (the engine's lists)
inline void idx_block_max_keys(const float* sc, int64_t j0, int n, int64_t nvis, int CB, std::vector<uint64_t>& out) {
  idx_block_max_any(sc, j0, n, nvis, CB, [&](float s, int32_t b) { out.push_back(idx_key(s, b)); });
}

// ---- the masked layers' step pieces (indexer_select_v41 and the tests call these same functions)
// The groups a call scores: the span [g0, g0 + ng) from the lowest to the highest set bit of gm (gm ≠ 0) — one
// brgemm of N = 16·ng per (token, key block), never more calls than whole 64-key blocks and never more keys.
inline void cmask_span(unsigned gm, int& g0, int& ng) {
  g0 = __builtin_ctz(gm);
  ng = 32 - __builtin_clz(gm) - g0;
}
// A step's scoring tokens on a masked layer: T tokens, nvis(t) visible keys, those with nvis ≤ K are selected whole
// (not scored), call[t] = every reachable block a candidate (mask not written), else masks + t·words is the token's
// mask (written over its first ⌈⌈nvis / CB⌉ / 32⌉ words).
struct CmaskStep {
  int T, K, CB;
  const uint32_t* masks;
  int64_t words;
  const uint8_t* call;
};
// The step's union of candidate groups over a thread's 64-key blocks: drops the blocks of `mine` no scoring token
// wants, grp[i] = OR over the scoring tokens of cmask_groups of kept block mine[i]. Two exact ways, the cheaper one by
// count:
//   word-OR: the mask words holding the blocks' bits (mwords) OR-ed over the masked tokens, then one cmask_groups per
//            block — n_msk·|mwords| word reads + |mine| (needs ascending blocks: the engine's owned_blocks);
//   per block: cmask_groups per (block, token) until all 4 groups are in — ≤ n_msk·|mine| calls.
// Contiguous owners hold 64 / CB / 32 = ¼ word per block at CB 8: word-OR; scattered blocks (≥ 1 word each) keep the
// per-block loop. A single masked token (decode) reads its own mask. *reads (optional) += the word reads / calls
// made. uw / mwords: scratch.
template <class Nvis>
inline void cmask_step_union(const CmaskStep& s, Nvis nvis, std::vector<int>& mine, std::vector<uint8_t>& grp,
                             std::vector<uint32_t>& uw, std::vector<int64_t>& mwords, double* reads = nullptr) {
  int64_t nv_all = 0, nv_msk = 0;  // the largest nvis of the scoring tokens without / with a mask
  int n_msk = 0, t_msk = 0;        // how many scoring tokens have a mask (the last one)
  for (int t = 0; t < s.T; ++t) {
    const int64_t nv = nvis(t);
    if (nv <= s.K) continue;
    int64_t& mx = s.call[t] ? nv_all : nv_msk;
    mx = std::max(mx, nv);
    if (!s.call[t]) ++n_msk, t_msk = t;
  }
  auto mask_of = [&](int t) { return s.masks + (size_t)t * s.words; };
  double cnt = 0;
  bool word_or = false;
  if (n_msk > 1) {
    mwords.clear();
    bool asc = true;
    for (size_t i = 0; i < mine.size() && asc; ++i) {
      const int64_t b0 = (int64_t)mine[i] * 64 / s.CB, b1 = ((int64_t)mine[i] + 1) * 64 / s.CB;
      asc = !i || mine[i] > mine[i - 1];
      for (int64_t wd = std::max(b0 >> 5, mwords.empty() ? (int64_t)0 : mwords.back() + 1); wd <= (b1 - 1) >> 5; ++wd)
        mwords.push_back(wd);
    }
    word_or = asc && mwords.size() < mine.size();
  }
  if (word_or && uw.size() < (size_t)s.words) uw.resize((size_t)s.words);
  const uint32_t* um = n_msk == 1 ? mask_of(t_msk) : uw.data();  // (after the resize)
  if (word_or) {
    for (int64_t wd : mwords) uw[wd] = 0;
    for (int t = 0; t < s.T; ++t) {
      const int64_t nv = nvis(t);
      if (nv <= s.K || s.call[t]) continue;
      const int64_t wt = ((nv + s.CB - 1) / s.CB + 31) / 32;  // the words the candidate source wrote
      const uint32_t* m = mask_of(t);
      for (int64_t wd : mwords) {
        if (wd >= wt) break;
        uw[wd] |= m[wd];
        ++cnt;
      }
    }
  }
  size_t o = 0;
  grp.clear();
  for (int kb : mine) {
    unsigned u = nv_all ? cmask_groups(nullptr, kb, nv_all, s.CB, true) : 0u;
    if (n_msk == 1 || word_or) {
      if (nv_msk) u |= cmask_groups(um, kb, nv_msk, s.CB, false), ++cnt;
    } else if (n_msk > 1) {
      for (int t = 0; t < s.T && u != 15u; ++t)
        if (nvis(t) > s.K && !s.call[t]) u |= cmask_groups(mask_of(t), kb, nvis(t), s.CB, false), ++cnt;
    }
    if (u) {
      mine[o++] = kb;
      grp.push_back((uint8_t)u);
    }
  }
  mine.resize(o);
  if (reads) *reads += cnt;
}
// A token's local list from the scores o[0, jn) of key block kb (keys j0 = 64·kb …): the keys it may select — visible,
// and (masked: all = false) in its scored groups gm and its candidate blocks.
inline void idx_local_keys(const float* o, int64_t j0, int jn, unsigned gm, const uint32_t* mask, bool all, int CB,
                           std::vector<uint64_t>& loc) {
  for (int c2 = 0; c2 < jn; ++c2)
    if (all || (((gm >> (c2 >> 4)) & 1) && cmask_bit(mask, (j0 + c2) / CB)))
      loc.push_back(idx_key(o[c2], (int32_t)(j0 + c2)));
}
// The candidate source's mask of a token from the threads' sorted local top-CK block lists: zeroed over its nb
// reachable blocks' words, then the CK best blocks' bits (a set: idx_kway_top_set). cut: scratch of nl.
inline void cmask_from_lists(const uint64_t* const* lists, const int* lens, int nl, int CK, int64_t nb, uint32_t* m,
                             int* cut, long* cnt = nullptr) {
  std::fill(m, m + (nb + 31) / 32, 0u);
  idx_kway_top_set(lists, lens, nl, CK, cut, cnt);
  for (int th = 0; th < nl; ++th)
    for (int q = 0; q < cut[th]; ++q) cmask_set(m, idx_key_j(lists[th][q]));
}

// ---- the 64-key blocks a thread works on, of a striped cache (platform/numa.h StripedArray: stripes of `stripe` bytes
// round-robin over nn nodes, a block = `unit` bytes, blocks never straddle a stripe when the stripe is a multiple of
// the unit — the caches' assign() makes it one). The node's blocks are those of its stripes s ≡ node (mod nn):
// b ∈ [⌈s·stripe / unit⌉, ⌈(s + 1)·stripe / unit⌉) — exactly the b with striped_node(b·unit) == node —, split evenly
// over the node's threads in block order. O(stripes / nn + |out|), where a scan of every block through node_of is
// O(nblk) on every thread per index layer and step (16 K blocks at 1 M context, a 64-bit division each).
inline void striped_thread_blocks(int64_t nblk, size_t stripe, size_t unit, int nn, int node, int ltid, int lthreads,
                                  std::vector<int>& out) {
  out.clear();
  if (nblk <= 0) return;
  auto blk_lo = [&](int64_t s) { return (int64_t)(((unsigned __int128)s * stripe + unit - 1) / unit); };
  const int64_t nstripes = ((int64_t)nblk * (int64_t)unit + (int64_t)stripe - 1) / (int64_t)stripe;
  int64_t total = 0;
  for (int64_t s = node; s < nstripes; s += nn) total += std::min<int64_t>(nblk, blk_lo(s + 1)) - blk_lo(s);
  // this thread's [b, e) of the node's block sequence (WorkerCtx::split_range)
  const int64_t q = total / lthreads, rem = total % lthreads;
  const int64_t b = q * ltid + std::min<int64_t>(ltid, rem), e = b + q + (ltid < rem ? 1 : 0);
  int64_t seen = 0;
  for (int64_t s = node; s < nstripes && seen < e; s += nn) {
    const int64_t lo = blk_lo(s), hi = std::min<int64_t>(nblk, blk_lo(s + 1)), n = hi - lo;
    const int64_t f = std::max<int64_t>(0, b - seen), t = std::min<int64_t>(n, e - seen);
    for (int64_t i = f; i < t; ++i) out.push_back((int)(lo + i));
    seen += n;
  }
}

}  // namespace xeno
