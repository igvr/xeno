// AVX-512 Viterbi encoder of the CEEPUQ trellis (kernels/cpu/ceepuq.h): the host twin of the GPU encoder
// (kernels/cuda/ceepuq_enc.cu) with the same arithmetic and tie-breaking as ceepuq::viterbi_ref — states and err are bit
// for bit what the GPU kernel and the scalar reference give, so a calibration pass can hand any ring to either device
// (recipe/ceepuq_quant.py: libceepuq_py splits each encoder call between the GPU and the idle Xeon cores).
//
// One ring per core. A step is 65536 edges e = fma(d, d, M[pred]), d = x_t − code: 16 edges per zmm, the edges of one
// state in ascending j. What makes it cheap is the order of the work, not the arithmetic:
//   layout   survivors are stored so that the 2^K predecessors of 16·2^K new states are 2^K contiguous vectors (K = 2,
//            4: label order; K = 3: the two planes' windows side by side, lay_of_p) and the new states are the 2^K (K =
//            3: 4, twice) results interleaved lane-wise into consecutive lines: no gather, no scatter;
//   codes    one fp32 table per K in exactly the step's edge order (256 KB, a sequential L2 stream), the subtraction
//            takes it as its memory operand;
//   select   the 2^K-way minimum is a tree of vminps; the winner's index bits come from the top down as
//            (even child != best) on operands blended by the bits already known — 2^K − 1 mins, K compares,
//            2^K − K − 1 blends per 16 states instead of a compare and two blends per edge — and are stored as K mask
//            words per 16 states (K bits per state: the whole ring's backpointers stay in L2);
//   pass 1   of the tail-biting encode keeps backpointers only from step T/2 − 1 on and reads the junction state by a
//            traceback (the GPU kernel carries a tag per survivor instead; same state).
#pragma once
#include <cstdint>

namespace xeno::ceepuq {

class ViterbiCpu {
 public:
  // threads > 0: that many workers, each pinned to the first hardware thread of its own core (the cores the process
  // may run on; cores left out are taken evenly from the packages). threads = 0: encode() runs on the caller.
  explicit ViterbiCpu(int threads);
  ~ViterbiCpu();
  ViterbiCpu(const ViterbiCpu&) = delete;
  ViterbiCpu& operator=(const ViterbiCpu&) = delete;
  static bool supported();  // AVX-512 F on this CPU
  int threads() const;
  // cb: the 65536-entry state codebook of K (ceepuq::state_codebook).
  void set_codebook(int K, const int16_t* cb);
  // x [n_rings][256 ring] table units; states [n_rings][256 ring]; err [n_rings] (the GPU kernel's fp32 sum).
  // ring: tiles per ring (1 or 2, ceepuq.h paired rings). start() returns at once, wait() blocks until every ring is
  // done and returns the seconds from start() to the last ring's end. One job at a time.
  void start(const float* x, int n_rings, int K, bool tailbite, uint16_t* states, float* err, int ring = 1);
  double wait();
  void encode(const float* x, int n_rings, int K, bool tailbite, uint16_t* states, float* err, int ring = 1) {
    start(x, n_rings, K, tailbite, states, err, ring);
    wait();
  }

 private:
  struct Impl;
  Impl* p_;
};

}  // namespace xeno::ceepuq
