// GPU Viterbi encoder of the CEEPUQ hash-LUT trellis (kernels/cpu/ceepuq.h): one 1024-thread block per ring (one 256-weight
// tile, or a pair of them: ceepuq.h paired rings).
// The min-cost array M[p] (2^(16-K) floats) lives in shared memory; every thread keeps its 64 states' code values
// (int8, or int16 when a codebook needs it: s256, ceepuq.h) in registers for the whole tile and writes its 2^(16-K)/1024 K-bit backpointers as one u32 per step.
// Arithmetic and tie-breaking match ceepuq::viterbi_ref exactly.
#pragma once
#include <cstdint>

namespace xeno {

class TrellisEncoder {
 public:
  explicit TrellisEncoder(int max_tiles = 2048, int device = 0);
  ~TrellisEncoder();
  TrellisEncoder(const TrellisEncoder&) = delete;
  TrellisEncoder& operator=(const TrellisEncoder&) = delete;
  static bool available();
  // x: [n][256] host floats in table units; cb: the 65536-entry state codebook for K (ceepuq::state_codebook).
  // ring: tiles per ring (1, or 2 for the paired rings of ceepuq.h: tiles 2i, 2i + 1 coded as one 512-symbol ring).
  // Outputs (host): states [n][256], err [n / ring] (squared error per ring). Batches of max_tiles tiles.
  void encode(const float* x, int n, int K, const int16_t* cb, bool tailbite, uint16_t* states, float* err,
              int ring = 1);
  int max_tiles() const { return max_tiles_; }
  // Device-resident variant (calibration pipelines that keep the work on the GPU): set_codebook uploads the state
  // codebook of K once (cb: 65536 host entries); encode_dev reads x and writes states / err in device memory (any
  // n, batched by max_tiles), on the legacy default stream, synchronised before it returns.
  // Launches of encode_dev take whole rounds: a round = one ring per SM (rings_per_round()), and a launch that is not a
  // multiple of it leaves SMs idle for its last ring (512 pair rings = 6.4 rounds cost 7). max_rings: rings per launch
  // (the backpointer buffer; a multiple of the round). sync = false: returns after the launches, the caller
  // synchronises (libceepuq_py: the host Viterbi takes its share of the call's rings meanwhile).
  void set_codebook(int K, const int16_t* cb);
  void encode_dev(const float* d_x, int n, int K, bool tailbite, uint16_t* d_states, float* d_err, int ring = 1,
                  bool sync = true);
  int rings_per_round() const { return nsm_; }
  int max_rings(int K, int ring) const;

 private:
  int max_tiles_;
  int device_;
  int nsm_ = 1;                // SMs = k_encode blocks in flight
  float* d_x_ = nullptr;
  int16_t* d_cb_ = nullptr;
  uint32_t* d_cbw_ = nullptr;  // per-thread packed code words (layout of the kernel's thread → state ownership)
  uint32_t* d_bp_ = nullptr;
  uint32_t* d_send_ = nullptr;
  uint16_t* d_states_ = nullptr;
  float* d_err_ = nullptr;
  int16_t* d_cbk_[5] = {};     // set_codebook: per-K state codebook and packed code words
  uint32_t* d_cbwk_[5] = {};
  bool wide_[5] = {};          // int16 code words
};

}  // namespace xeno
