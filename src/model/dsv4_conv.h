// Conversations, prefix snapshots and the state blob.
//  * Conversations (GPU attention only): conversation k's attention state is GpuAttn slot k. Its CPU state — the
//    drafter layers' rings and rollback records, the Engram look-back / record, the snapshots, the prefill span, the
//    recording flag, its following of the GPU experts — lives in the model's fields while k is current (set_conv) and
//    in its ConvState otherwise; the current one's ConvState is the empty hole its fields came from.
//  * Prefix snapshots: the rolling state at a position (window rings, compressor states, cache counts); the
//    append-only compressed / indexer caches are truncated on restore.
//  * State blob: the complete state after `pos` tokens (rolling state + the caches up to their counts), so a
//    conversation can be parked and resumed after others have overwritten the caches. Layout: header (kStateMagic,
//    version, pos, layer count, per layer n_comp / n_icomp; version 2: + the Engram look-back), then every layer's
//    segments. A delta: kDeltaMagic, the base's position, the state's header, the rolling segments whole and the cache
//    rows past the base's counts.
#pragma once
#include "model/dsv4_engram.h"
#include "model/dsv4_gpu_experts.h"
#include "model/dsv4_row_windows.h"

namespace xeno {

constexpr uint32_t kStateMagic = 0x34565344;  // "DSV4"
constexpr uint32_t kDeltaMagic = 0x44565344;  // "DSVD"

struct StateSnapshot {
  int pos = 0;
  int gslot = 0;                          // its buffers on the GPU (GpuAttn::snapshot_save's index)
  std::vector<std::vector<uint8_t>> win;  // [layer] ring replica 0 (a GPU-attention layer's is in gslot: empty)
  std::vector<int> n_comp, n_icomp;
  std::vector<CompVals> cstate;
  EngramCtx eng{};  // the Engram hasher's look-back at pos
};

// a segment of the state blob; l >= 0: segment k of layer l lives on the GPU (GpuAttn::state_copy), p is not read
struct StateSeg {
  uint8_t* p;
  size_t n;
  int l = -1, k = 0;
};

// A conversation's CPU state while another one is current (conv_exchange)
struct ConvState {
  std::vector<LayerState> S;  // the drafter layers' (Conversations::dlayers order)
  std::vector<LayerRecord> rec;
  std::unique_ptr<EngramHasher> eng_hash;
  std::vector<int32_t> eng_next;
  EngramRecord eng_rec{};
  std::vector<StateSnapshot> snaps;
  PrefillSpan span;
  RopeWindow rope_win, rope_comp;
  bool owed = false, recording = false;
  int mh_row0 = 0;  // forward_multi: this conversation's first row in the forward (its drafter ingest reads from there)
  FollowConv follow;
};

struct Conversations {
  static constexpr int kSnapshots = 2;  // prefix snapshots a conversation holds: the last turn's start and its end
  std::vector<ConvState> all;           // empty: one conversation (CPU attention)
  int cur = 0;
  std::vector<int> dlayers;          // the drafter layers (their state is per conversation)
  std::vector<StateSnapshot> snaps;  // the current conversation's, ascending positions
};

}  // namespace xeno
