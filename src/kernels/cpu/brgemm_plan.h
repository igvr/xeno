// Blocking / loop-order plan of the AMX-BF16 brgemm microkernel (brgemm.cpp builds it, brgemm_amx.cpp generates the
// kernel for it).
//
// Ported from Intel oneDNN (Apache-2.0), xeon-max fork 5ae5b6bf98: src/cpu/x64/brgemm/brgemm_utils.cpp
// (brgemm_blocking_tmm, recalc_blocking, brgemm_loop_order), brgemm_types.hpp (tile decomposition) and
// jit_brgemm_amx_uker.cpp (loop nest, interleaved tile stores, fused copy B, M chunks, C prefetch), restricted to what
// DSV4.1-Flash uses: bf16 x bf16 -> f32, row-major A, B in the VNNI "pack32" layout
// (ldb = N), batch size 1, alpha 1, beta 0 or 1, no post-ops, uker attributes (use_uker, use_interleave_stores,
// prf0 C prefetch, loop order left to the planner).
#pragma once
#include <cstdint>

namespace xeno {

struct BrgemmPlan {
  // problem (oneDNN names: bcast_dim = M, load_dim = N, reduce_dim = K)
  int M = 0, N = 0;
  int64_t K = 0, lda = 0, ldc = 0;
  bool beta = false;  // C += (true) or C = (false)
  // blocking
  int bd_block = 0, bdb = 0, bdb_tail = 0, bd_block2 = 0;
  int ld_block = 16, ldb = 0, ldb_tail = 0, ld_block2 = 0;
  int rd_block = 0, rdb = 0;
  bool load_nt_A = false, load_nt_B = false;
  bool bd_innermost = false;           // brgemm_bd_loop_innermost (else ld innermost)
  bool interleave_tilestores = false;  // C tiles stored inside the TDP stream of the next block (beta 0, 4 C tiles)
  bool fused_copy_b = false;           // bd order: B tiles of an ld iteration copied densely on first use
  int bd_chunk = 0;                    // bd order: bd iterations per M chunk, 0 = none
  // tile decomposition (brgemm_desc_t::get_*)
  int bd_block2_tiles() const { return bdb <= bd_block2 ? bdb : bd_block2 + (bdb_tail ? 1 : 0); }
  int ld_block2_tiles() const { return ldb <= ld_block2 ? ldb : ld_block2 + (ldb_tail ? 1 : 0); }
  int num_C_tiles() const { return bd_block2_tiles() * ld_block2_tiles(); }
  int num_A_tiles() const {
    const int req = (bdb_tail && bdb > 1) ? 2 : 1, mx = 8 - num_C_tiles() - 1;
    const int n = bd_block2_tiles() < mx ? bd_block2_tiles() : mx;
    return n > req ? n : req;
  }
  int num_B_tiles() const {
    const int req = (ldb_tail && ldb > 1) ? 2 : 1, mx = 8 - num_C_tiles() - num_A_tiles();
    const int n = ld_block2_tiles() < mx ? ld_block2_tiles() : mx;
    return n > req ? n : req;
  }
  int C_tensor(int m, int n, bool m_tail, bool n_tail) const {
    return (m_tail ? bd_block2_tiles() - 1 : m) * ld_block2_tiles() + (n_tail ? ld_block2_tiles() - 1 : n);
  }
  int A_tensor(int m, bool m_tail) const {
    const int full = num_A_tiles() - (bdb_tail ? 1 : 0);
    return num_C_tiles() + ((m_tail || full == 0) ? num_A_tiles() - 1 : m % full);
  }
  int B_tensor(int n, bool n_tail) const {
    const int full = num_B_tiles() - (ldb_tail ? 1 : 0);
    return num_C_tiles() + num_A_tiles() + ((n_tail || full == 0) ? num_B_tiles() - 1 : n % full);
  }
  // workspace bytes of the fused copies (64-byte aligned buffer)
  int64_t wsp_bytes() const;
};

// false: shape not supported (odd K, more than 8 tiles, 6+ C tiles — the cases oneDNN refuses too)
bool brgemm_make_plan(int M, int N, int64_t K, int64_t lda, int64_t ldc, bool beta, BrgemmPlan& p);

}  // namespace xeno
