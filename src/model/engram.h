// DeepSeek-V4.1 Engram: n-gram hash ids (EngramHasher) and the fp8 table rows they address (EngramRows), driven by the
// Dsv4Model forward. Reference: the checkpoint's inference/engram.py (NgramHashState, EngramLayout) and model.py
// (ParallelEngramEmbedding, Engram); both parts are bit-exact. Portable C++ (no intrinsics): tests/test_engram.cpp runs
// natively anywhere.
//
// Hash: position p looks at the compressed ids c[p], c[p-1], ..., c[p-N+1] (N = max_ngram; compressed =
// token_map[token], the tokenizer-normalised class). Look-back stops at the sequence start and at a dead (masked)
// token: that slot and every older one become pad_mapped. With m[l][s] the per-layer odd multipliers, the (s+1)-gram
// hash is r_s = (c[p]·m[l][0]) ^ ... ^ (c[p-s]·m[l][s]) (int64 products, never negative: m < INT64_MAX /
// compressed_vocab), and column (s-1)·H + h of layer l is r_s % primes[l][s-1][h] + offsets[l][(s-1)·H + h]: one row
// per column and Engram layer per token, each column in its own prime-sized bucket range of the table (the ranges tile
// the table). Only the last N-1 compressed ids matter, so the hasher keeps a short ring and a snapshot is N-1 ids + the
// position (EngramCtx).
//
// Metadata (<pack>/engram_meta.bin): the token map (the tokenizer's normalisers) and the multipliers (numpy's PCG64),
// exported by scripts/engram_meta.py from the checkpoint's engram.py. The loader re-derives what it can (primes = the
// consecutive primes above engram_vocab_size - 1, offsets = their exclusive prefix sum, token-map range / pad,
// FNV-1a) and checks the rest against the pack config.
//
// Rows: engram_l<L>.bin (config "engram_tables"): row r = 256 e4m3 values then 8 e8m0 scales (one per 32), 264 B;
// value = bf16(float(e4m3) · 2^(e8m0 - 127)). GGUF packs: IQ4_NL blocks.
#pragma once
#include "core/common.h"
#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace xeno {

class Json;
struct Dsv4Config;

struct EngramMeta {
  static constexpr int kMaxNgram = 8;
  int n_layers = 0, max_ngram = 0, n_heads = 0, head_dim = 0;
  int vocab = 0, compressed_vocab = 0, pad_raw = 0, pad_mapped = 0;
  int64_t engram_vocab = 0;         // engram_vocab_size: primes are drawn upward from it
  std::vector<int> layer_ids;       // model layers carrying an Engram, ascending
  std::vector<int64_t> num_embeddings;  // [n_layers] table rows
  std::vector<uint64_t> mult;       // [n_layers][max_ngram]
  std::vector<uint64_t> primes;     // [n_layers][n_cols]: column (s-1)·n_heads + h = primes[l][s-1][h]
  std::vector<uint64_t> offsets;    // [n_layers][n_cols]
  std::vector<int32_t> token_map;   // [vocab] → [0, compressed_vocab)

  int n_cols() const { return (max_ngram - 1) * n_heads; }
  int layer_index(int model_layer) const;  // position in layer_ids, -1 if none
  // read + validate engram_meta.bin (fatal on any inconsistency)
  static EngramMeta load(const std::string& path);
  // the sidecar must describe this model: layers, rows, n-gram size, heads, head dim, compressed vocab, pad id,
  // engram_vocab and vocab (fatal with both values on a mismatch)
  void check(const Dsv4Config& c) const;
};

// Per-sequence look-back state of the hasher: the compressed ids of positions pos - (N-1) .. pos - 1 (-1 = before the
// sequence start or a dead token). Fixed size, POD: what snapshot / state export store.
struct EngramCtx {
  int32_t pos = 0;
  int32_t ids[EngramMeta::kMaxNgram - 1];
};

class EngramHasher {
 public:
  // max_rewind: how far behind the last hashed position truncate() / a re-hash may start (the engine's largest
  // forward chunk covers rollback of a recorded verify step); the ring holds max_rewind + N - 1 positions.
  EngramHasher(const EngramMeta& meta, int max_rewind);

  // Row ids of tokens [pos, pos + n) into out[n][n_layers][n_cols] (absolute rows of each layer's table).
  // live (optional, [n]): 0 = dead token (image span; no n-gram spans it). Positions >= pos are forgotten first, so
  // hashing at pos < this->pos() is a rewind (needs pos >= pos() - max_rewind). Fatal on a token id >= meta.vocab.
  // out = null: the look-back only (the ids are known: an earlier hash of the same tokens from the same look-back).
  void hash(const int32_t* tokens, int n, int pos, int64_t* out, const uint8_t* live = nullptr);
  // forget positions >= pos (rollback); fatal if the look-back of pos is no longer held
  void truncate(int pos);
  void reset() { truncate_all(0); }
  int pos() const { return end_; }
  // look-back of position pos (<= pos(), within the ring) / restore it (the hasher then continues at ctx.pos)
  EngramCtx save(int pos) const;
  void restore(const EngramCtx& ctx);
  // rebuild the look-back of pos from raw (live) token ids prev[0 .. n_prev): the tokens of positions
  // pos - n_prev .. pos - 1
  void restore_tokens(int pos, const int32_t* prev, int n_prev);

 private:
  void truncate_all(int pos);
  int32_t at(int p) const { return p < 0 ? -1 : ring_[(size_t)p & mask_]; }
  const EngramMeta& m_;
  int N_, L_, C_;
  size_t mask_;
  std::vector<int32_t> ring_;  // compressed id of position p at ring_[p & mask_], -1 = dead
  int end_ = 0, lo_ = 0;       // positions [lo_, end_) are held
  std::vector<int32_t> work_;
};

// EngramRows counters (namespace scope so dsv4.h can forward-declare it without this header's thread includes)
struct EngramStats {
  static constexpr int kLayers = 4;  // per-layer wait counters (Engram layers beyond fold into the last)
  // timing-free (the plan order is fixed): lookups = reads + hits + dedup + cancelled
  uint64_t lookups = 0, dedup = 0, hits = 0, reads = 0, read_bytes = 0, cancelled = 0;
  uint64_t batches = 0, prefetched = 0, adopted = 0, dropped = 0;  // begin()s + prefetch()es; prefetches used / not
  uint64_t misses[kLayers] = {};  // per layer: rows planned as reads (reads + cancelled)
  // timing-dependent: reads submitted while their batch was still a prefetch (before the begin() of its forward: at
  // least one whole forward of lead), completion reaps (I/O thread wake-ups / inline wait() polls); hints skipped
  // (their slot was still draining a dropped prefetch); per layer: wait() calls, those that found rows outstanding,
  // and Σ rows outstanding at entry (+1 while the batch was not planned yet; on the last layer +1 until the I/O thread
  // has finished the batch: io_main's hold)
  uint64_t lead_reads = 0, reaps = 0, skipped = 0;
  uint64_t waits[kLayers] = {}, blocked[kLayers] = {}, wait_rows[kLayers] = {};
  // inline batches (begin() planned and submitted them on the caller: decode / verify) and their wait() calls that
  // found rows outstanding after taking the completions already there (+ Σ rows then outstanding): the decode
  // critical-path picture (rows the device had not delivered when the forward reached the layer)
  uint64_t inline_batches = 0, inline_waits = 0, inline_blocked = 0, inline_wait_rows = 0;
  // the I/O thread: CPU time and involuntary context switches so far (Linux; contention on its pinned CPU), the CPU
  // it runs on at the snapshot (-1 unknown)
  uint64_t io_cpu_ns = 0, io_nivcsw = 0;
  int io_cpu = -1;
};

struct EngramTableDesc {
  std::string path;
  int64_t rows = 0;
  int dim = 0, block = 32;
  size_t row_bytes = 0;  // dim (e4m3) + dim / block (e8m0); IQ4_NL: 18 B per block of 32
  uint64_t offset = 0;   // of row 0 in the file (a table inside a GGUF file)
  enum Format { E4M3 = 0, IQ4NL = 1 };
  int format = E4M3;     // E4M3: the checkpoint's rows; IQ4NL: GGUF IQ4_NL blocks (fp16 scale + 32 nibbles)
};

// Fetch design (two tables of ~100 GB, 48 random 264 B reads per token):
//  * Storage tier: the tables stay on NVMe, read with O_DIRECT (a page cache over uniformly hashed rows would grow into
//    the DDR the expert tier and the conversation store own and get thrashed). Filesystems without O_DIRECT are read
//    through the page cache (POSIX_FADV_RANDOM), chosen at open.
//  * Row cache: a direct-mapped cache of raw rows per table (tag = row index, slot = row & (C - 1)) in memory the
//    caller chooses (DDR). Reuse is concentrated in 2-grams; past ~2^20 rows per table a bigger cache buys little.
//  * Issue ahead: hashes depend only on token ids, so begin() hands every lookup of the forward (both layers) to the
//    I/O thread, which deduplicates them across the chunk's tokens, copies cache hits and submits the misses; the
//    forward consumes them with wait(). Submission order = consumption order (all of the first Engram layer first).
//    prefetch() hands the NEXT chunk's lookups while the current chunk runs; the next begin() adopts that batch only
//    when its row ids are exactly the prefetched ones (else the prefetch is dropped), so a hint never changes what a
//    forward reads. A hint whose slot still drains a dropped prefetch is skipped (Stats::skipped).
//  * One I/O thread (named "engram io", pinned by Options::io_init) owns the ring, the staging pool and the row cache
//    while it serves a batch. It sleeps in io_uring_submit_and_wait for 1/8 of the reads in flight, so the queue stays
//    >= 7/8 full; a completed read is copied to its destinations and the cache on that thread; wait() is a futex wait
//    on the layer's pending count. Batches are planned strictly one after another (a batch's cache lookups after every
//    read of the previous one landed), so hits, reads and cache contents do not depend on timing; a cache slot is
//    claimed at plan time by the last miss mapping to it and written only by that row's read. The queue drains at each
//    batch boundary: at most one device round trip per batch (< 1 % of a 2048-token chunk's device time).
//  * Small batches (decode, verify: every lookup fits in the queue) go inline when the I/O thread is idle: begin()
//    plans and submits them on the caller and wait() reaps there, no hand-off on the token's critical path. The caller
//    owns the ring until the batch's last read landed; batches queued meanwhile start then (Stats::inline_*).
//  * Linux: io_uring with the table fds and the staging pool registered (fixed file + read_fixed). O_DIRECT needs
//    offset, length and buffer aligned to the file's DIO alignment (statx STATX_DIOALIGN; 4096 when unreported): a row
//    is read as the aligned span covering it into a staging slot, then copied to its destinations and the cache.
//    In-flight reads are capped at the queue depth. Other platforms (the native tests): synchronous pread.
class EngramRows {
 public:
  static constexpr int kSlots = 2;  // batches of rows: the current forward's and the next one's
  struct Options {
    size_t cache_rows = size_t(1) << 20;  // per table, power of two (0 = no cache)
    int queue_depth = 512;                // reads in flight (io_uring SQ entries); staging = queue_depth × span
    // page-cache reads instead of O_DIRECT (chosen by itself where O_DIRECT is refused)
    bool buffered = false;
    // a batch that fits the queue is planned and submitted by begin()'s thread when the I/O thread is idle (no thread,
    // no wake-up: tests, tools); false: every batch goes to the I/O thread and begin() returns at once
    bool inline_small = true;
    // Engram layers this process reads (bit li = meta.layer_ids[li]): the others' tables are not opened, cached or
    // fetched (an engine running a layer sub-range holds one of the two 101 GB tables at most); wait / dequant on them
    // is fatal
    uint32_t layers = ~0u;
    // memory for the row caches (bytes → pointer, freed with free_fn); default aligned_alloc / free
    void* (*alloc_fn)(size_t) = nullptr;
    void (*free_fn)(void*, size_t) = nullptr;
    std::function<void()> io_init;        // runs first on the I/O thread (pin it off the workers' cores)
  };
  // tables[i] = Engram layer i of meta (meta.layer_ids order); max_tokens = largest n begin() / prefetch() will see
  EngramRows(const EngramMeta& meta, std::vector<EngramTableDesc> tables, int max_tokens, const Options& opt);
  EngramRows(const EngramMeta& meta, std::vector<EngramTableDesc> tables, int max_tokens)
      : EngramRows(meta, std::move(tables), max_tokens, Options{}) {}
  ~EngramRows();
  EngramRows(const EngramRows&) = delete;
  EngramRows& operator=(const EngramRows&) = delete;
  // config "engram_tables" ({"<L>": {file, rows, dim, block, row_bytes, format}}) of the pack in dir → descs in
  // meta.layer_ids order (fatal on a missing layer / unsupported format / size mismatch with the file). Only the
  // tables selected by `layers` must be there — bit li = meta.layer_ids[li] (Dsv4Config::engram_index), as
  // Options::layers: a layer sub-range pack (xeno-convert --layers) holds the tables of its own Engram layers only, the
  // others get an empty desc (never opened).
  static std::vector<EngramTableDesc> tables_from_config(const Json& engram_tables, const std::string& dir,
                                                         const EngramMeta& meta, uint32_t layers = ~0u);

  // Forward start: hashes = EngramHasher::hash output [n][n_layers][n_cols] becomes the current batch — the prefetched
  // one if its ids are exactly these (its reads are then already done or in flight), else a new batch queued for the
  // I/O thread (a non-matching prefetch is dropped). Returns without waiting. Every layer of the previous batch must
  // have been waited for. Row ids are range-checked here, on the caller (fatal).
  // keep_ahead: a prefetch that is not this batch stays (it was made for another sequence's next forward, which is
  // still to come: the batches between are that sequence's neighbours, not its continuation).
  // ticket: prefetch()'s for exactly these ids (the caller hashed the same tokens from the same look-back): that
  // prefetch, while it is the outstanding one, becomes the batch without a range check or a compare of the ids.
  void begin(const int64_t* hashes, int n, bool keep_ahead = false, uint64_t ticket = 0);
  // Lookahead: the lookups the NEXT begin() will most likely bring, read behind the current batch (at most one
  // prefetch outstanding: a second one drops the first). Advisory — begin() verifies by row id. Returns the
  // outstanding prefetch's ticket (0: the hint was skipped).
  uint64_t prefetch(const int64_t* hashes, int n);
  // block until every row of Engram layer li (index into meta.layer_ids) of the current batch is in raw(li)
  void wait(int li);
  // raw rows of the current batch: [n][n_cols][row_bytes] (valid after wait(li))
  const uint8_t* raw(int li) const { return cur_->raw[li]; }
  // rows of tokens [t0, t1) of layer li → out[t1 - t0][n_cols · dim] as float (bf16 values, exactly the reference's
  // embed(hash_ids).flatten(-2)). Const and thread-safe after wait(li): workers may split the tokens.
  void dequant(int li, int t0, int t1, float* out) const;
  // one row: dim e4m3 + dim/32 e8m0 → bf16 bits (exact incl. subnormal / NaN / inf; integer only, so FTZ / DAZ in
  // MXCSR cannot change it)
  static void dequant_row_bf16(const uint8_t* row, int dim, uint16_t* out);
  static void dequant_row(const uint8_t* row, int dim, float* out);
  // a raw row of table li as fp32, whatever the table's format (IQ4NL: ggml's values, d · k)
  void row_f32(int li, const uint8_t* row, float* out) const;
  size_t row_bytes(int li) const { return t_[li].row_bytes; }
  int format(int li) const { return t_[li].format; }

  static constexpr int kStatLayers = EngramStats::kLayers;
  using Stats = EngramStats;
  Stats stats() const;  // snapshot (exact for every batch that has been waited for)
  size_t dio_align() const { return align_; }
  // host memory this reader allocated outside the row caches: the staging pool (touched at construction, in the
  // constructing thread's node), and both batch slots' raw rows — 2 × 6.3 KB per token and Engram layer, read once per
  // chunk by every node: through Options::alloc_fn when set (the row caches' memory: DDR on the target), else with
  // the staging pool
  size_t buffer_bytes() const;  // staging (+ the batches without alloc_fn)
  size_t batch_bytes() const;   // the batches when alloc_fn made them (0 otherwise)

 private:
  struct Req {  // one table read: row → destinations dst[d0 .. d1) of its batch
    int li;
    int64_t row;
    uint32_t d0, d1;
  };
  struct Batch {
    int n = 0;
    std::vector<int64_t> ids;                   // [n][n_layers][n_cols] (prefetches: what begin() compares)
    std::vector<uint8_t*> raw;                  // [li][max_tokens · n_cols · row_bytes] (null: layer not read)
    std::vector<size_t> raw_bytes;              // [li]
    // the I/O state's owner only
    std::vector<Req> reqs;                      // the batch's reads, submission order
    std::vector<uint32_t> dst;                  // destination row slots (t · n_cols + c) of the reqs
    size_t next = 0;                            // reqs submitted (or cancelled)
    int inflight = 0;
    // shared: [li] rows not yet in raw (+1 until the I/O thread has planned the batch); 0 = layer complete
    std::unique_ptr<std::atomic<int>[]> pending;
    std::atomic<bool> drop{false};              // dropped prefetch: cancel what is not submitted yet
    std::atomic<bool> ahead{false};             // still a prefetch (not adopted by begin()): lead_reads
  };
  struct AStats;  // Stats as single-writer atomics
  void validate(const int64_t* hashes, int n) const;
  void setup(Batch* b, const int64_t* hashes, int n, bool ahead);  // ids, flags, pending = +1 per layer read
  Batch* hand(Batch* b, const int64_t* hashes, int n, bool ahead);  // setup + queue for the I/O thread
  bool try_own();   // take the I/O state for an inline batch if the I/O thread is idle with nothing queued
  void release();   // give it back (the inline batch has nothing in flight)
  void drained(Batch* b) const;  // block until b has nothing pending (reads cancelled or landed)
  bool done(const Batch* b) const;
  void io_main();
  void plan(Batch& b);
  void cancel_rest(Batch& b);
  // prepare the reads of b.reqs[b.next .. end) that find a free slot
  void submit_some(Batch& b, size_t end = SIZE_MAX);
  // submit what is prepared, sleep for `want` completions (0: none), process every one there is
  void reap(unsigned want);
  void complete(uint32_t slot, int res);
  void finish_row(Batch& b, int li, const uint8_t* bytes, uint32_t d0, uint32_t d1);
  void land(Batch& b, int li);  // one row of layer li is in b.raw: pending - 1, wake wait() at 0
  const EngramMeta& m_;
  std::vector<EngramTableDesc> t_;
  int max_tokens_;
  Options opt_;
  size_t align_ = 1, span_ = 0;
  bool on(int li) const { return (opt_.layers >> li) & 1; }
  std::vector<int> fd_;    // [li] (-1: layer not read)
  std::vector<int> fidx_;  // [li] index in the io_uring's registered file set
  // control thread (begin / prefetch / wait): two batch slots — the one the forward reads, the lookahead
  Batch slot_[kSlots];
  Batch* cur_ = nullptr;   // the forward's batch (raw / dequant / wait)
  Batch* pre_ = nullptr;   // the outstanding prefetch, if any
  uint64_t pre_ticket_ = 0, tickets_ = 0;  // its ticket (prefetch), the last one issued
  bool own_ = false;       // the control thread owns the I/O state: cur_ is an inline batch with reads outstanding
  bool cur_inl_ = false;   // cur_ went inline (Stats::inline_*)
  int nread_ = 0;          // tables read (Options::layers)
  int last_on_ = 0;        // the last of them (the I/O thread's hold on a batch: io_main)
  // the I/O state: the I/O thread's, or the control thread's while own_ (hand-over under mu_)
  std::vector<uint8_t*> cache_;             // [li] cache_rows × row_bytes
  std::vector<std::vector<int64_t>> tags_;  // [li][cache_rows], -1 empty
  std::vector<std::pair<int64_t, uint32_t>> sort_;
  uint8_t* staging_ = nullptr;              // queue_depth × span_, align_-aligned
  std::vector<uint32_t> free_slots_, slot_req_;
  std::vector<Batch*> slot_batch_;
  int inflight_ = 0;
  struct Ring;
  std::unique_ptr<Ring> ring_;
  // hand-off: batches in submission order (begin / prefetch push, the I/O thread pops one after the other)
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<Batch*> queue_;
  bool stop_ = false;
  bool busy_ = false;      // the I/O thread is serving a batch (from its pop until the batch's last read landed)
  bool inl_ = false;       // the control thread owns the I/O state (an inline batch): the I/O thread does not pop
  std::atomic<int> io_tid_{0};  // the I/O thread's kernel tid (stats: /proc context switches)
  std::unique_ptr<AStats> st_;
  std::thread io_;
};

}  // namespace xeno
