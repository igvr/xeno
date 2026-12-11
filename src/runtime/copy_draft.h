// In-context copy drafter for speculative decoding (prompt-lookup / n-gram drafting): draft the tokens that followed
// an earlier occurrence of the last kOrder committed tokens. It reads no weight bytes — a few cache lines of the
// context per step — and is exact under the engine's verification: greedy commits only the target's argmax; sampled,
// a copy draft is a point mass (q = 1) and the rejection rule / residual resampling of engine_spec.cpp apply as they
// do to a model drafter. The engine runs it as a second draft lane beside the model drafter (DSpark): the
// lane with the higher expected committed tokens per second (per-lane DraftController statistics) drafts the step.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace xeno {

// Index over the request's committed tokens (prompt + generated) as LZ77 hash chains: head[h(gram ending at j)] = the
// most recent such position, prev[j] = the one before it with the same head slot (collisions are verified against the
// tokens). A lookup walks the chain of the current gram: O(hits), never a scan over the context. Memory: 8 B per
// token (the tokens + prev links) + the head table (power of two, 2–4× the tokens, 4 B per slot, doubled by a rebuild
// that re-links every position: amortised O(1) per token) — 16–24 MB at 1 M tokens.
//
// Offer (per step, after the committed token): candidates = the last kMaxHits earlier occurrences of the current
// kOrder-gram, each extended backwards to its match length (≤ kMaxMatch). The offer is the continuation of the
// longest (most recent on ties), up to kmax tokens, each with a class (kClasses, encoded as a confidence
// (class + 0.5) / kClasses so that DraftController's calibration bins it by class): the first token by (match length,
// agreeing candidates), later ones by the match regime and their offset, any token past the equally long candidates'
// agreement by that, any token the target committed ≥ 2 times in a row in that context (refutation memory) by that
// streak. Two more candidates come from where the text is, not from the gram (the cursor: draft() notes the position
// it drafts from, append() moves it along while the committed tokens are the source's):
//   * the source the text is following, whatever the gram's recent occurrences are (a common gram's are all
//     elsewhere);
//   * the source the text has come back to after it left one it had followed for kLongMatch tokens or more (an edit
//     inside a copy; a source whose every line carries a number the text leaves out): the nearest position after
//     the place it left where the text's last tokens end again (resume()). Its offer is classed as resumed.
// A token the target rejected in this context and replaced by the same token twice or more is offered as that
// replacement, and the source goes on behind it. A source whose lines carry something the text leaves out (a line
// number) is left for the same edit every line: the same number of source tokens from the same first one, the same
// number of the text's own tokens in their place. Once an edit has been made twice in a row from a token (edit_),
// the offer makes it itself: it steps over the source's tokens and goes on with the next line when the text puts
// nothing in their place, and ends there when it does (the copy is then resumed right behind the text's own tokens).
// The length is the copy lane's DraftController's: it learns the acceptance per class from the verified drafts (prior
// kClassPrior) and picks k per step by its E − λ t rule (spec.h). The refutation memory (a 4096-entry direct-mapped
// table keyed by the gram hash: the token the target committed there last, its streak, and the draft it rejected)
// cuts the offer before a token the target rejected in the same context; the same memory truncates the model
// drafter's drafts (unrefuted()). Only tokens the target committed (append()) count as commits;
// the prompt (set_context()) is indexed but not counted, and the memory is cleared with the index when a request
// does not extend the indexed context.
class CopyDrafter {
 public:
  static constexpr int kOrder = 3;      // gram length matched
  static constexpr int kMaxMatch = 24;  // longest backward extension counted (the tie-break among long candidates;
                                        // the extension is a few compares)
  static constexpr int kMaxHits = 5;    // occurrences of the gram examined per lookup (most recent first)
  static constexpr int kMaxCand = kMaxHits + 1;  // and the cursor's position
  static constexpr int kMaxChain = 64;  // positions a lookup walks: chain steps (head-slot collisions are skipped), and
                                        // the source positions and the text's tokens a resumed copy may lie apart
  static constexpr int kMaxDraft = 15;  // = kDecodeMaxT - 1 (verify steps stay on the decode path; engine_spec checks)
  static constexpr int kRefBits = 12;   // refutation table: 2^12 entries × 16 B = 64 KB (L2-resident)
  // Confidence classes of a gated draft's tokens (= DraftController::kCalBins; engine_spec.cpp checks). The features
  // are from real text: the match length is bimodal — a match of 3–9 tokens is mostly coincidence, a match that reaches
  // kLongMatch is a copied region — so the regime conditions every later position (pooled over both, a continuation
  // looks sure after a 3-token match and the gate over-drafts). The first token of a short match is decided by the
  // other candidates: alone (the only occurrence), a minority (another candidate's continuation disagrees and at most
  // half agree), a majority, unanimous (≥ 2, all agree); pooling alone with minority (as "one hit") drafts the
  // minority at the alone's rate. Scoring the candidates by votes instead of by match length does not help: the
  // plurality token is right no more often than the longest candidate's. A token past the equally long candidates'
  // agreement, a token the target committed ≥ 2 times in a row in this context (refutation memory) and a resumed copy
  // (see above; by whether a gram brought the text back) are classes of their own.
  // The priors are each class's acceptance (of its tokens, given the offer's earlier ones held) where the lane
  // offers, inside code blocks and tool calls, on the assistant turns of a balanced pool of served-like text
  // (terminal and repository agents, security, reverse engineering, code, reasoning, prose).
  // In ordinary text the same classes are right less often: the gate's table learns it.
  //   0..3   short match (3–5), first token: alone / minority / majority / unanimous
  //   4, 5   short match (6–9), first token: minority / alone, majority or unanimous
  //   6, 7   short match, offset 1: match 3–5 / 6–9;   8  offset ≥ 2  (agreed; the gate's tables are per position)
  //   9, 10  a resumed copy whose match is still short, any offset: resumed on a gram or more / on fewer tokens
  //   11, 12 long match (≥ kLongMatch): first token / a later one (agreed)
  //   13     past the equally long candidates' agreement (offset ≥ 1)
  //   14, 15 committed streak ≥ 2 in this context: offset 0 / later
  static constexpr int kClasses = 16;
  static constexpr int kLongMatch = 10;
  static constexpr double kClassPrior[kClasses] = {0.61, 0.29, 0.39, 0.81, 0.36, 0.64, 0.68, 0.91,
                                                   0.85, 0.81, 0.60, 0.94, 0.94, 0.60, 0.84, 0.94};
  static float class_conf(int cls) { return (float)((cls + 0.5) / kClasses); }
  static int conf_class(float c) { return (int)(c * kClasses); }

  struct Draft {
    int n = 0;          // tokens offered (0: no earlier occurrence of the gram, or the next token is refuted here)
    int match = 0;      // match length of the candidate drafted from (kOrder .. kMaxMatch)
    int agree = 0;      // candidates (any length) whose continuation agrees with the offer's first token
    int consensus = 0;  // positions over which every candidate of length `match` agrees (the rest are classed "past")
    int cands = 0;      // candidates found
    // the candidates, most recent first: each one's next token and match length
    int32_t cand_next[kMaxCand] = {};
    int cand_len[kMaxCand] = {};
    int cand_pos[kMaxCand] = {};  // position of the gram's last token in the context
    int best = 0;                 // index of the candidate drafted from
    bool resumed = false;         // drafted from a resumed copy (classes 9, 10)
  };

  void reset();  // index and refutation memory
  // the tokens a request starts from (prompt / cached prefix): extends the index when they extend the indexed context,
  // else rebuilds it (and clears the refutation memory: its contexts are gone); no commits are counted
  void set_context(const int32_t* toks, size_t n);
  void append(int32_t tok);  // a token the target committed after the current context
  size_t size() const { return ctx_.size(); }
  const std::vector<int32_t>& context() const { return ctx_; }
  // the offer: up to kmax (≤ kMaxDraft) tokens after the current context into `out`, conf[i] = class_conf(class of
  // token i)
  Draft draft(int kmax, std::vector<int32_t>& out, std::vector<float>& conf);
  // the draft `tok` proposed at the current context (the position after the last committed token) was rejected
  void refute(int32_t tok);
  // drafts d[0..k) proposed at the current context: how many precede the first one the memory refutes
  int unrefuted(const int32_t* d, int k) const;
  // bytes held (index + table), for logs
  size_t bytes() const {
    return (ctx_.capacity() + prev_.capacity() + head_.capacity()) * 4 + ref_.size() * sizeof(Ref);
  }

 private:
  struct Ref {
    uint32_t tag = 0;        // upper hash bits (0 = empty)
    int32_t committed = -1;  // the token the target committed last in this context
    int32_t refuted = -1;    // the draft it rejected last in this context
    uint16_t streak = 0;     // consecutive commits of `committed`
    uint16_t pad_ = 0;
  };
  static uint64_t mix(uint64_t h);
  uint64_t gram_hash(int32_t a, int32_t b, int32_t c) const;
  uint64_t gram_at(size_t end) const;   // hash of the gram ending at position `end` (end >= kOrder - 1)
  void push(int32_t tok, bool commit);  // index one token; commit: count it in the refutation memory
  void link(size_t j);                  // chain position j (the gram ending at j)
  void rebuild(size_t cap);             // head table of `cap` slots, every position re-linked
  Ref& ref(uint64_t h);                 // the table entry of a gram hash (claimed on a tag mismatch)
  const Ref* ref_find(uint64_t h) const;
  int back(size_t j, int cap) const;  // tokens ending at j that equal the tokens ending at the context's end (≤ cap)
  // the position the text has come back to after left_ (-1: none), and the edit that lies between: `put` of the
  // text's tokens in the place of `cut` of the source's
  int resume(int* put, int* cut, bool* guess) const;  // *guess: from edit_ alone, none of the text's tokens yet
  struct Edit {
    int32_t tok = -1;           // the first source token the text left out (-1: empty)
    int32_t last = -1;          // the last one, when it was the same every time (-1: it was not)
    uint16_t cut = 0, put = 0;  // source tokens left out from there, the text's own tokens in their place
    uint16_t streak = 0;        // times in a row
    uint16_t pad_ = 0;
  };
  Edit& edit(int32_t tok);  // the entry of a token (claimed on a mismatch)
  const Edit* edit_find(int32_t tok) const;
  // the edit the source position j opens, when the text has made it twice in a row and puts nothing of its own
  // there: the tokens from j to its `last` are stepped over (nullptr: none)
  const Edit* skip_at(size_t j) const;
  void learn_edit();  // the pending edit, now that a gram bears the resumed copy out

  static constexpr size_t kMinHead = size_t(1) << 16;  // slots of the smallest head table
  std::vector<int32_t> ctx_, prev_, head_;
  size_t mask_ = 0;
  std::vector<Ref> ref_;
  // the cursor: ctx_[at_] is the source's token for the context's last one (-1: the text follows nothing); copied_:
  // it is a copied region's (followed for kLongMatch tokens, or resumed). left_: the last position of the copied
  // region the text left (-1: none), since_: tokens committed after that
  int64_t at_ = -1, left_ = -1;
  int run_ = 0, since_ = 0;
  bool copied_ = false;
  // the edit a resumed copy came back over, until a gram of the copy has been followed: its first source token
  // (-1: none), put_, cut_
  int32_t first_ = -1, last_ = -1;
  int put_ = 0, cut_ = 0;
  bool guess_ = false;      // the cursor's copy was resumed from edit_ alone
  std::vector<Edit> edit_;  // 2^kRefBits entries by token
};

}  // namespace xeno
