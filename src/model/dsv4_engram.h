// The model's side of DSV4.1 Engram (model/engram.h; only when an Engram layer is in [lo, hi]). The hash ids depend
// only on the token ids, so forward() hashes the chunk and hands every lookup to the row reader's I/O thread before
// the pool job; the reads run on the NVMe while the first layers compute, and worker 0 waits where an Engram layer
// consumes its rows. Prefill lookahead (prefetch_next): a forward also hashes the caller's next chunk with a copy of
// the look-back and queues its reads behind its own; the next forward adopts them only if its row ids are exactly
// those.
#pragma once
#include "model/dsv4_parts.h"

namespace xeno {

// what EngramState::ids_next was hashed from (conv -1: nothing)
struct EngramAhead {
  uint64_t ticket = 0;  // EngramRows::prefetch's for them
  int conv = -1;
  EngramCtx ctx;
  std::vector<int32_t> tok;
};

// the last recorded (verification) forward: rollback truncates the look-back to its kept rows
struct EngramRecord {
  bool valid = false;
  int pos = 0, T = 0;
};

struct EngramState {
  static constexpr int kQueueDepth = 512;  // row reads in flight (io_uring queue depth)
  std::unique_ptr<EngramMeta> meta;
  std::unique_ptr<EngramRows> rows;
  std::unique_ptr<EngramHasher> hash;  // the n-gram look-back: N-1 compressed ids + position
  std::unique_ptr<EngramHasher> look;  // scratch hasher of the lookahead (continues from hash's look-back)
  std::vector<int64_t> ids;            // [f_max][meta layers][n_cols] row ids of the chunk
  std::vector<int64_t> ids_next;       // the same for the lookahead chunk
  EngramAhead ahead;
  std::vector<int32_t> next;  // prefetch_next's tokens (consumed by the next forward)
  int ahead_conv = -1;        // the conversation whose forward made the outstanding lookahead (-1: none)
  EngramRecord rec;
  uint32_t mask = 0;       // Engram layers in [lo, hi] (bits of Dsv4Config::engram_index)
  WFmt fmt = WFmt::E8S;    // wkv format (every slice: act_e is prepared for it)
  int64_t K = 0;           // wkv input width = n_cols · head_dim
  float* kv = nullptr;     // [T][(hc + 1) · dim] wkv output: hc keys, then the shared value
  size_t cache_bytes = 0;  // row caches + batch rows (engram_setup: DDR, bound per node)
  size_t buf_bytes = 0;    // staging pool (EngramRows::buffer_bytes: heap, touched on node 0)
};

}  // namespace xeno
