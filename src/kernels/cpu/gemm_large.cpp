// Large-M (prefill) GEMM over P16 weights: per group of up to 4 panels, dequantise into a bf16 VNNI ("pack32") block
// that stays in L2, then run the AMX-BF16 brgemm microkernel (brgemm.h) over all token rows.
#include <algorithm>
#include <atomic>
#include <cstring>
#include <vector>

#include "core/check.h"
#include "core/common.h"
#include "core/trace.h"
#include "kernels/cpu/brgemm.h"
#include "kernels/cpu/gemm_amx.h"

namespace xeno {

namespace {

constexpr int kNBlk = 64;  // output rows (4 panels) per B block at most
constexpr int kMBlk = 32;  // token rows per brgemm call
// Panels per B block for K columns: 4, fewer for wide matrices so that a block (16 K bf16 per panel) stays near 1 MB
// and with the brgemm's token rows inside the 2 MB L2 it is sized for — at 4 panels the DSpark main-hidden projection
// (K = 3 dim = 15360 on DSV4.1-Flash) would make 1.97 MB blocks: written by the dequantisation and read back from L3
// by every brgemm call of each prefill chunk's drafter ingest. Every output is the same dot product over K whatever
// the number of columns per call (bit-identical).
inline int group_panels(int64_t K) { return (int)std::clamp<int64_t>((int64_t(1) << 20) / (K * 32), 1, kNBlk / 16); }

// Panels the call's last block may take beyond group_panels, so that a short tail does not walk the activations in
// a call of its own. The block stays under 1.25 MB.
inline int tail_panels(int64_t K) {
  const int gpn = group_panels(K);
  return (int)std::clamp<int64_t>((int64_t(5) << 18) / (K * 32) - gpn, 0, 2);
}

bool probe() { return brgemm_available(); }

}  // namespace

// AMX machines only (the brgemm is AMX-BF16)
bool gemm_large_m_available() {
  static const bool v = probe();  // thread-safe static init (workers probe concurrently)
  return v;
}

namespace {
// GemmLargeKeep: the calling thread's kept B block
struct KeptBlock {
  std::vector<uint16_t> buf;
  const void* data = nullptr;  // W.data of the block in buf (null: none)
  uint64_t owner = 0;
  int p0 = 0, p1 = 0;
};
thread_local KeptBlock t_kept;
thread_local uint64_t t_keep = 0;  // the owner of the scope in force (0: none)
std::atomic<uint64_t> g_keep_owner{0};
}  // namespace

uint64_t gemm_large_keep_owner() { return g_keep_owner.fetch_add(1, std::memory_order_relaxed) + 1; }
GemmLargeKeep::GemmLargeKeep(uint64_t owner) : prev_(t_keep) { t_keep = owner; }
GemmLargeKeep::~GemmLargeKeep() { t_keep = prev_; }

int gemm_large_group_panels(int64_t K) { return group_panels(K); }
int gemm_large_tail_panels(int64_t K) { return tail_panels(K); }

void gemm_large_m(const PackedMat& W, const uint16_t* A, int64_t lda, int M, float* Y, int64_t ldy, int p0, int p1,
                  bool accumulate) {
  if (p1 <= p0 || M <= 0) return;
  const int64_t K = W.Kp;
  thread_local std::vector<uint16_t> bbuf, cpad;
  const int gpn = group_panels(K), tail = tail_panels(K);
  const size_t blk = (size_t)K * (gpn + tail) * 16;  // the B block (K × 16 panels bf16; a multiple of 64 bytes)
  // a kept block: one block per call, in its own buffer; dequantised only when that holds another block
  KeptBlock* kept = t_keep && p1 - p0 <= gpn + tail ? &t_kept : nullptr;
  std::vector<uint16_t>& bb = kept ? kept->buf : bbuf;
  if (bb.size() < blk + 64) {
    bb.resize(blk + 64);
    if (kept) kept->data = nullptr;
  }
  uint16_t* B = (uint16_t*)(((uintptr_t)bb.data() + 63) & ~uintptr_t(63));
  const bool have = kept && kept->data == (const void*)W.data && kept->owner == t_keep && kept->p0 == p0 && kept->p1 == p1;
  if (kept) kept->data = (const void*)W.data, kept->owner = t_keep, kept->p0 = p0, kept->p1 = p1;
  // the brgemm kernels of the call: full row batches and the tail, by the C stride (a padded last block has its own)
  const BrgemmKernel* kc[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
  int kn[2] = {-1, -1};
  for (int pg = p0, np; pg < p1; pg += np) {
    np = p1 - pg <= gpn + tail ? p1 - pg : gpn;  // the last block takes a short tail with it
    const int N = np * 16;
    if (!have) for (int i = 0; i < np; ++i) amx_dequant_panel(W, pg + i, B, N, i * 16);
    const int64_t row0 = (int64_t)pg * 16;
    const int nvalid = (int)std::min<int64_t>(N, W.N - row0);
    for (int m0 = 0; m0 < M; m0 += kMBlk) {
      const int mb = std::min(kMBlk, M - m0);
      // rows past W.N (padded last panel) must not be written into Y: compute into a padded buffer then
      float* C = Y + (int64_t)m0 * ldy + row0;
      int64_t ldc = ldy;
      const bool pad = nvalid < N;
      if (pad) {
        if (cpad.size() < (size_t)kMBlk * N * 2) cpad.resize((size_t)kMBlk * N * 2);  // floats in a uint16 vector
        C = (float*)cpad.data();
        ldc = N;
        if (accumulate)
          for (int r = 0; r < mb; ++r) memcpy(C + (size_t)r * N, Y + (int64_t)(m0 + r) * ldy + row0, (size_t)nvalid * 4);
      }
      const int ki = mb < kMBlk;
      if (kn[pad] != N) kn[pad] = N, kc[pad][0] = kc[pad][1] = nullptr;
      const BrgemmKernel*& kb = kc[pad][ki];
      if (!kb) kb = brgemm_bf16(mb, N, K, lda, ldc, accumulate);
      XENO_CHECK(kb, "brgemm kernel M={} N={} K={}", mb, N, K);
      brgemm_exec(kb, A + (int64_t)m0 * lda, B, C);
      if (pad)
        for (int r = 0; r < mb; ++r) memcpy(Y + (int64_t)(m0 + r) * ldy + row0, C + (size_t)r * N, (size_t)nvalid * 4);
    }
  }
}

void gemm_large_m_gateup(const PackedMat& W1, const PackedMat& W3, const uint16_t* A, int64_t lda, int M, int p0, int p1,
                         GateUpEpilogue epi, void* ctx) {
  ZoneScoped;
  ZoneValue(M);
  if (p1 <= p0 || M <= 0) return;
  thread_local std::vector<float> cbuf;
  const int64_t K = W1.Kp;
  // panels per matrix and group: 2 keeps the B block (both matrices) at the size of gemm_large_m's (K × 64 bf16)
  constexpr int gp = 2;
  thread_local std::vector<uint16_t> bbuf;
  const size_t blk = (size_t)K * 2 * kNBlk;  // the B block (both matrices' panels of a group)
  if (bbuf.size() < blk + 64) bbuf.resize(blk + 64);
  if (cbuf.size() < (size_t)kMBlk * 2 * kNBlk + 16) cbuf.resize((size_t)kMBlk * 2 * kNBlk + 16);
  uint16_t* B = (uint16_t*)(((uintptr_t)bbuf.data() + 63) & ~uintptr_t(63));
  float* C = (float*)(((uintptr_t)cbuf.data() + 63) & ~uintptr_t(63));
  const BrgemmKernel* kg[2] = {nullptr, nullptr};  // full row batches, the tail (for N = kgn)
  int kgn = -1;
  for (int pg = p0; pg < p1; pg += gp) {
    const int np = std::min(gp, p1 - pg), N = np * 16, NT = 2 * N;
    for (int i = 0; i < np; ++i) {
      amx_dequant_panel(W1, pg + i, B, NT, i * 16);
      amx_dequant_panel(W3, pg + i, B, NT, N + i * 16);
    }
    const int64_t row0 = (int64_t)pg * 16;
    const int nvalid = (int)std::min<int64_t>(N, W1.N - row0);
    for (int m0 = 0; m0 < M; m0 += kMBlk) {
      const int mb = std::min(kMBlk, M - m0);
      const int ki = mb < kMBlk;
      if (kgn != NT) kgn = NT, kg[0] = kg[1] = nullptr;
      const BrgemmKernel*& kb = kg[ki];
      if (!kb) kb = brgemm_bf16(mb, NT, K, lda, NT, false);
      XENO_CHECK(kb, "brgemm kernel M={} N={} K={}", mb, NT, K);
      brgemm_exec(kb, A + (int64_t)m0 * lda, B, C);
      epi(ctx, m0, mb, row0, nvalid, C, NT, N);
    }
  }
}

}  // namespace xeno
