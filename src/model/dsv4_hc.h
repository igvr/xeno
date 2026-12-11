// The residual stream (hyper-connections, hc_mult copies of dim) and how the workers split its work.
//  * Decode / verify steps (<= kDecodeMaxT rows): one replica of the stream per node (NodeScratch::x_hc ...), updated
//    identically by every node; hc_partial / hc_post split the dims (HcSplit), so no node barrier separates them.
//  * Longer forwards: one stream per socket (HcSock), the socket's workers split its TOKENS. A token's owner runs
//    hc_post, the partial mixes of every (node, thread) K-slice in the replicas' partition (the same gemv calls,
//    reduced in the same order: the same bits), the mixes, the pre-mix and the norm, and writes the normalised row and
//    its activations once for the socket. The token split depends on T, so readers of other workers' rows are behind
//    a global barrier (hc_sync) where the replicas need a node barrier.
#pragma once
#include "model/dsv4_colpar.h"

namespace xeno {

// A socket's stream of a long forward
struct HcSock {
  int socket = 0, w0 = 0, nw = 0;  // its workers: tids [w0, w0 + nw)
  std::vector<int> nodes;          // consecutive xeno nodes of one socket
  float *x_hc = nullptr, *pre = nullptr, *pin = nullptr, *post = nullptr, *comb = nullptr;
  float* out = nullptr;  // [T][dim] the sub-layer outputs for this socket's readers (out_buf)
  size_t out_map = 0;
  float* xn = nullptr;  // [T][dim] the normalised sub-layer input, one copy for the socket's nodes
  Act act_x;            // and its activations
  void* act_mem = nullptr;
  size_t xn_map = 0, act_map = 0;
  size_t map_bytes = 0;  // x_hc's mapping (nodes_striped_alloc)
};

// A worker's share of the replicas' dims. A node's slice of the hc_fn columns (x_hc column k·dim + d) is the dim
// range [dlo, dlo + ds) of one stream (checked at load). Each thread owns the 128-dim chunks [qb, qe) of the slice —
// the node split of hc_partial's chunks: it reads x_hc only there, and the preceding hc_post writes those dims (all
// streams) on the same thread. The dims outside the slice are split as [fb, fe) of the (dim − ds) / 64 free 64-dim
// blocks, sized so that slice chunks + free blocks come out even over the node's threads.
struct HcSplit {
  int dlo, ds, qb, qe, fb, fe;
  // the dims this split owns (its slice chunks, then its free blocks): up to three [d0, d1) runs
  int runs(int r[3][2]) const {
    int n = 0;
    auto add = [&](int b0, int b1) {
      if (b1 > b0) {
        r[n][0] = b0 << 6;
        r[n][1] = b1 << 6;
        ++n;
      }
    };
    const int s0 = dlo >> 6, sn = ds >> 6;
    add(s0 + 2 * qb, s0 + 2 * qe);
    add(fb, std::min(fe, s0));            // free blocks before the slice
    add(std::max(fb, s0) + sn, fe + sn);  // free blocks after it
    return n;
  }
};

// a worker's split and the dims it owns, made once at load (hc_free_init)
struct HcDims {
  HcSplit h;
  int nr;
  int r[3][2];
};

// a worker's node and its 128-column chunks of the node's hc_fn slice (hc_pre_own's partials)
struct HcTk {
  int node, qb, qe;
};

struct HcStreams {
  static constexpr uint64_t kOwnSynced = ~uint64_t(0);  // own_last: a global barrier has passed since the last write
  std::vector<HcSock> sock;                             // the sockets' streams (empty: forwards fit the replicas)
  std::vector<HcSock> sock2;           // the prefill pipeline's other micro-chunk's streams (swapped in by pipe_use)
  int pipe_cur = 0;                    // the micro-chunk whose streams are in `sock`
  std::vector<int> of_node;            // [node] its entry of sock
  std::vector<size_t> node_bytes;      // [node] bytes of its socket's shared buffers bound to it (the fit table)
  std::vector<HcTk> tk;                // [tid]
  std::vector<HcDims> tab;             // [tid]
  bool own = false;                    // the stream in flight is the sockets' (hc_stream_mode)
  unsigned x_kinds = 0;                // the activation kinds of act_x (alloc_buffers), for the sockets' copies
  bool x_alias = false;                // act_x's fp32 rows are xn itself
  std::unique_ptr<PadU64[]> own_last;  // [tid] rows of the token split that last wrote the stream, or kOwnSynced
  int min_node_threads = 0;            // the fewest workers of a node
  int mix = 0;                         // floats of a token's mixes: pre, post, comb
  int part_ld = 0;                     // floats per partial record (mix sums + the sum of squares), whole cache lines
  // [kDecodeMaxT][nthreads][part_ld] every worker's partial records, token-major: the records a token's reduction
  // reads (every worker's, in worker order) are one contiguous run of lines, each line written by one worker only
  float* part = nullptr;
};

}  // namespace xeno
