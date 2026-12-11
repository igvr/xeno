#include "runtime/copy_draft.h"

#include <algorithm>
#include <cstring>

namespace xeno {

uint64_t CopyDrafter::mix(uint64_t h) {  // splitmix64 finaliser
  h ^= h >> 30;
  h *= 0xbf58476d1ce4e5b9ull;
  h ^= h >> 27;
  h *= 0x94d049bb133111ebull;
  return h ^ (h >> 31);
}

uint64_t CopyDrafter::gram_hash(int32_t a, int32_t b, int32_t c) const {
  uint64_t h = mix((uint64_t)(uint32_t)a + 0x9e3779b97f4a7c15ull);
  h = mix(h ^ ((uint64_t)(uint32_t)b << 20));
  return mix(h ^ ((uint64_t)(uint32_t)c << 40) ^ h >> 29);
}

uint64_t CopyDrafter::gram_at(size_t end) const { return gram_hash(ctx_[end - 2], ctx_[end - 1], ctx_[end]); }

void CopyDrafter::reset() {
  ctx_.clear();
  prev_.clear();
  head_.clear();
  mask_ = 0;
  ref_.clear();
  at_ = left_ = -1;
  run_ = since_ = 0;
  copied_ = false;
  first_ = -1;
  guess_ = false;
  edit_.clear();
}

void CopyDrafter::link(size_t j) {
  const size_t h = (size_t)gram_at(j) & mask_;
  prev_[j] = head_[h];
  head_[h] = (int32_t)j;
}

void CopyDrafter::rebuild(size_t cap) {
  head_.assign(cap, -1);
  mask_ = cap - 1;
  prev_.assign(ctx_.size(), -1);
  for (size_t j = kOrder - 1; j < ctx_.size(); ++j) link(j);
}

void CopyDrafter::append(int32_t tok) { push(tok, true); }

void CopyDrafter::push(int32_t tok, bool commit) {
  const size_t n = ctx_.size();
  if (at_ >= 0) {  // the cursor moves with a token that is its source's next; with any other the text has left it
    const size_t nx = (size_t)at_ + 1;
    const Edit* sk = skip_at(nx);
    if (ctx_[nx] == tok) {
      // followed where earlier lines left it out (an edit that puts the text's own tokens has no `last` to know its
      // place by: any place the token is followed)
      if (const Edit* ed = sk ? sk : edit_find(tok); ed && ed->streak && (sk || ed->put)) edit(tok).streak = 0;
      ++at_;
      if (run_ < kLongMatch) ++run_;
      copied_ |= run_ >= kLongMatch;
      if (first_ >= 0 && run_ >= kOrder) learn_edit();
    } else if (sk && ctx_[nx + sk->cut] == tok) {  // the edit again: the copy goes on behind it
      at_ = (int64_t)(nx + sk->cut);
      Edit& e = edit(ctx_[nx]);
      e.streak += e.streak < 0xffff;
    } else {
      if (sk) edit(ctx_[nx]).streak = 0;                            // something else there this time
      if (first_ >= 0 && guess_ && !run_) edit(first_).streak = 0;  // resumed from an edit the text did not make
      // (a copy resumed on less than a gram that the next tokens did not bear out was not one: the place stays)
      if (copied_ && (run_ >= kOrder || (guess_ && run_))) left_ = at_, since_ = 0;
      at_ = -1, run_ = 0, copied_ = false;
      first_ = -1, guess_ = false;
    }
  }
  if (left_ >= 0 && since_ <= kMaxChain) ++since_;  // (past kMaxChain it only has to be past it)
  if (commit && n >= kOrder) {                      // the target committed `tok` after the gram ending at n - 1
    Ref& r = ref(gram_at(n - 1));
    if (r.committed == tok) {
      if (r.streak < 0xffff) ++r.streak;
    } else {
      r.committed = tok;
      r.streak = 1;
    }
    if (r.refuted == tok) r.refuted = -1;  // committed after all (a wider context decided it): no longer refuted
  }
  ctx_.push_back(tok);
  prev_.push_back(-1);
  if (n + 1 < (size_t)kOrder) return;
  // head table ≥ 2× the positions, doubled when the positions catch up (a rebuild re-links every position: amortised
  // O(1) per token)
  if (head_.empty() || (n + 1) * 2 > head_.size())
    rebuild(std::max(kMinHead, head_.size() * 2));
  else
    link(n);
}

void CopyDrafter::set_context(const int32_t* toks, size_t n) {
  if (n >= ctx_.size() && std::equal(ctx_.begin(), ctx_.end(), toks)) {
    at_ = left_ = -1;  // another request's text: no source is being followed
    run_ = since_ = 0;
    copied_ = false;
    first_ = -1, guess_ = false;
    for (size_t i = ctx_.size(); i < n; ++i) push(toks[i], false);
    return;
  }
  reset();
  ctx_.reserve(n + 1024);
  prev_.reserve(n + 1024);
  ctx_.assign(toks, toks + n);
  prev_.assign(n, -1);
  if (n < (size_t)kOrder) return;
  size_t cap = kMinHead;  // the table push() would have grown to, linked once
  while (n * 2 > cap) cap *= 2;
  rebuild(cap);
}

CopyDrafter::Ref& CopyDrafter::ref(uint64_t h) {
  if (ref_.empty()) ref_.assign((size_t)1 << kRefBits, Ref{});
  Ref& r = ref_[(size_t)h & (((size_t)1 << kRefBits) - 1)];
  const uint32_t tag = (uint32_t)(h >> 32) | 1u;
  if (r.tag != tag) r = Ref{tag, -1, -1, 0, 0};
  return r;
}

const CopyDrafter::Ref* CopyDrafter::ref_find(uint64_t h) const {
  if (ref_.empty()) return nullptr;
  const Ref& r = ref_[(size_t)h & (((size_t)1 << kRefBits) - 1)];
  return r.tag == ((uint32_t)(h >> 32) | 1u) ? &r : nullptr;
}

void CopyDrafter::refute(int32_t tok) {
  if (ctx_.size() < (size_t)kOrder) return;
  ref(gram_at(ctx_.size() - 1)).refuted = tok;
}

int CopyDrafter::unrefuted(const int32_t* d, int k) const {
  const size_t n = ctx_.size();
  if (n < (size_t)kOrder || ref_.empty()) return k;
  int32_t a = ctx_[n - 3], b = ctx_[n - 2], c = ctx_[n - 1];
  for (int i = 0; i < k; ++i) {
    const Ref* r = ref_find(gram_hash(a, b, c));
    if (r && r->refuted == d[i]) return i;
    a = b;
    b = c;
    c = d[i];
  }
  return k;
}

int CopyDrafter::back(size_t j, int cap) const {
  const size_t e = ctx_.size() - 1;
  int len = 0;
  while (len < cap && (size_t)len <= j && ctx_[j - len] == ctx_[e - len]) ++len;
  return len;
}

CopyDrafter::Edit& CopyDrafter::edit(int32_t tok) {
  if (edit_.empty()) edit_.assign((size_t)1 << kRefBits, Edit{});
  Edit& e = edit_[(size_t)mix((uint64_t)(uint32_t)tok) & (((size_t)1 << kRefBits) - 1)];
  if (e.tok != tok) e = Edit{tok, -1, 0, 0, 0, 0};
  return e;
}

const CopyDrafter::Edit* CopyDrafter::edit_find(int32_t tok) const {
  if (edit_.empty()) return nullptr;
  const Edit& e = edit_[(size_t)mix((uint64_t)(uint32_t)tok) & (((size_t)1 << kRefBits) - 1)];
  return e.tok == tok ? &e : nullptr;
}

// The text left the source before the token first_ and came back put_ tokens later, cut_ source tokens further: the
// edit made from that token the last time, or another one.
void CopyDrafter::learn_edit() {
  if (cut_ > 0 && cut_ <= 0xffff && put_ <= 0xffff) {
    Edit& e = edit(first_);
    if (e.cut == cut_ && e.put == put_) {
      e.streak += e.streak < 0xffff;
      if (e.last != last_) e.last = -1;
    } else {
      e.cut = (uint16_t)cut_, e.put = (uint16_t)put_, e.last = last_, e.streak = 1;
    }
  }
  first_ = -1;
}

const CopyDrafter::Edit* CopyDrafter::skip_at(size_t j) const {
  if (j >= ctx_.size()) return nullptr;
  const Edit* e = edit_find(ctx_[j]);
  if (!e || e->streak < 2 || e->put || e->last < 0 || j + e->cut >= ctx_.size() || ctx_[j + e->cut - 1] != e->last)
    return nullptr;
  return e;
}

// The text left a copied region at left_ and has committed since_ tokens since. It has come back to that source at p
// when its last m tokens are the source's ending at p; what the match does not cover is the edit: u of the text's
// tokens in the place of v of the source's (a changed value, a line's number left out). The longest match wins, then
// the smallest edit; a match shorter than a gram counts only within kMaxChain tokens of the place (draft() classes
// such a copy apart: the gate learns what it is worth on this text).
int CopyDrafter::resume(int* put, int* cut, bool* guess) const {
  *guess = false;
  if (left_ < 0) return -1;
  const size_t e = ctx_.size() - 1, hi = std::min((size_t)left_ + kMaxChain, e - 1);
  int best = -1, bm = 0, bedit = 0;
  for (size_t p = (size_t)left_ + 1; p <= hi; ++p) {
    if (ctx_[p] != ctx_[e]) continue;
    const int past = (int)(p - (size_t)left_);  // the source's tokens since the text left it
    const int m = back(p, std::min({past, since_, kMaxMatch})), u = since_ - m, v = past - m;
    if (m < kOrder && since_ > kMaxChain) continue;
    if (m > bm || (m == bm && u + v < bedit)) best = (int)p, bm = m, bedit = u + v, *put = u, *cut = v;
  }
  // nothing of the text is there yet, but it has just put as many tokens of its own as it did the last times it left
  // out this token and the ones behind it: the source goes on behind those
  if (best < 0 && (size_t)left_ + 1 < e)
    if (const Edit* ed = edit_find(ctx_[(size_t)left_ + 1]);
        ed && ed->streak >= 2 && ed->put && since_ == ed->put && (size_t)left_ + ed->cut < e)
      best = (int)left_ + ed->cut, *put = ed->put, *cut = ed->cut, *guess = true;
  return best;
}

CopyDrafter::Draft CopyDrafter::draft(int kmax, std::vector<int32_t>& out, std::vector<float>& conf) {
  out.clear();
  conf.clear();
  Draft r;
  const size_t n = ctx_.size();
  kmax = std::min(kmax, kMaxDraft);
  if (kmax <= 0 || n < (size_t)kOrder + 1) return r;
  const size_t e = n - 1;  // the current gram ends here; head_[...] == e since append() linked it
  struct Cand {
    int pos, len;
  } cand[kMaxCand];
  int nc = 0;
  // the cursor's position first (it wins ties): the source the text follows, else the one it has come back to
  bool held = false, came_back = false;  // cand[0] is a copied region's; the text has just come back to it
  int put = 0, cut = 0;
  bool guess = false;
  if (at_ >= 0) {
    cand[nc++] = {(int)at_, back((size_t)at_, kMaxMatch)};
    held = copied_;
  } else if (const int p = resume(&put, &cut, &guess); p >= 0) {
    cand[nc++] = {p, back((size_t)p, kMaxMatch)};
    held = came_back = true;
  }
  const int own = nc;
  for (int32_t j = prev_[e], steps = 0; j >= 0 && nc < own + kMaxHits && steps < kMaxChain; j = prev_[j], ++steps) {
    if (ctx_[j] != ctx_[e] || ctx_[j - 1] != ctx_[e - 1] || ctx_[j - 2] != ctx_[e - 2])
      continue;  // head-slot collision
    if (own && j == cand[0].pos) continue;
    cand[nc++] = {j, back((size_t)j, kMaxMatch)};
  }
  if (!nc) return r;
  int best = 0;  // longest; the cursor's, then the most recent, on ties
  for (int i = 1; i < nc; ++i)
    if (cand[i].len > cand[best].len) best = i;
  // a copied region is not left for a short match elsewhere, unless less than a gram says the text is back in it
  if (held && cand[0].len >= kOrder && cand[best].len < kLongMatch) best = 0;
  const int bl = cand[best].len;
  const size_t bp = (size_t)cand[best].pos;
  const bool lng = bl >= kLongMatch, mid = bl >= 6, resumed = held && best == 0 && !lng;
  at_ = (int64_t)bp;
  run_ = std::min(bl, kLongMatch);
  copied_ = lng || resumed;
  if (came_back && best == 0) {  // the edit it came back over, learnt once a gram of the copy has been followed
    first_ = ctx_[(size_t)left_ + 1], last_ = ctx_[(size_t)left_ + cut], put_ = put, cut_ = cut, guess_ = guess;
    if (!cut)
      first_ = -1;  // (nothing left out: no edit of the source to learn)
    else if (run_ >= kOrder)
      learn_edit();
  } else if (came_back || !own || best != 0) {  // (anything but the cursor's own source)
    first_ = -1, guess_ = false;
  }
  // consensus among the candidates of the best length: positions over which all of them continue alike (each one's
  // continuation is bounded by the context end); agree: candidates of any length whose next token is the offer's
  const int32_t first = ctx_[bp + 1];
  int consensus = kMaxDraft, agree = 0;
  for (int i = 0; i < nc; ++i) {
    const size_t p = (size_t)cand[i].pos;
    if (ctx_[p + 1] == first) ++agree;
    if (cand[i].len != bl || resumed) continue;
    int m = 0;
    while (m < consensus && bp + 1 + m < n && p + 1 + m < n && ctx_[bp + 1 + m] == ctx_[p + 1 + m]) ++m;
    consensus = std::min(consensus, m);
  }
  r.match = bl;
  r.agree = agree;
  r.consensus = consensus;
  r.cands = nc;
  for (int i = 0; i < nc; ++i) {
    r.cand_next[i] = ctx_[(size_t)cand[i].pos + 1];
    r.cand_len[i] = cand[i].len;
    r.cand_pos[i] = cand[i].pos;
  }
  r.best = best;
  r.resumed = resumed;
  // the continuation up to kmax, classed token by token; cut before a token the target rejected in this context,
  // unless it has put the same token in its place twice or more: then that one, and the source goes on behind it
  const int avail = (int)std::min<size_t>(n - 1 - bp, (size_t)kMaxDraft);
  const int cnt = std::min(kmax, avail);
  // the first token's class by the candidate set: alone / a minority (at most half agree) / a majority / unanimous
  const int set = nc == 1 ? 0 : 2 * agree <= nc ? 1 : agree < nc ? 2 : 3;
  const int first_cls = lng ? 11 : mid ? (set == 1 ? 4 : 5) : set;
  int32_t a = ctx_[n - 3], b = ctx_[n - 2], c = ctx_[n - 1];
  size_t si = bp + 1;                              // the source's next token
  bool skipped = false;                            // the offer has made a skip of its own
  for (int i = 0; i < cnt && si < n; ++i, ++si) {  // (a skip may bring si to the text's end before cnt tokens)
    if (const Edit* sk = skip_at(si))
      si += sk->cut, skipped = true;  // (skip_at: the token behind it is there)
    else if (const Edit* ed = edit_find(ctx_[si]); ed && ed->streak >= 2 && ed->put)
      break;  // the text's own tokens come here
    int32_t tok = ctx_[si];
    const Ref* rf = ref_find(gram_hash(a, b, c));
    if (rf && rf->refuted == tok) {
      if (rf->streak < 2) break;
      tok = rf->committed;
    }
    int cls;
    if (rf && rf->committed == tok && rf->streak >= 2)
      cls = i == 0 ? 14 : 15;
    else if (skipped)
      cls = 10;
    else if (resumed)
      cls = bl >= kOrder ? 9 : 10;
    else if (i == 0)
      cls = first_cls;
    else if (i >= consensus)
      cls = 13;
    else if (lng)
      cls = 12;
    else
      cls = i == 1 ? (mid ? 7 : 6) : 8;
    out.push_back(tok);
    conf.push_back(class_conf(cls));
    a = b;
    b = c;
    c = tok;
  }
  r.n = (int)out.size();
  return r;
}

}  // namespace xeno
