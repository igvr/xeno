// AMX-BF16 brgemm: plan construction (blocking + loop order) and the per-shape kernel cache. The planner is a port of
// Intel oneDNN's (Apache-2.0, xeon-max fork 5ae5b6bf98) brgemm_blocking_tmm / recalc_blocking / brgemm_loop_order for
// the configuration xeno uses (see brgemm_plan.h); brgemm_amx.cpp generates the kernel.
// Same plan and the same generated instruction stream as the oneDNN kernel, hence the same bits: every C
// element is C0 + the K products accumulated in rd blocks of the same size, in order.
#include "kernels/cpu/brgemm.h"

#include <spdlog/spdlog.h>
#include <unistd.h>

#include <algorithm>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <tuple>
#include <vector>

#include "core/common.h"
#include "core/trace.h"
#include "kernels/cpu/brgemm_impl.h"
#include "kernels/cpu/gemm_amx.h"

namespace xeno {

namespace {

inline int64_t div_up(int64_t a, int64_t b) { return (a + b - 1) / b; }

// per-core L1D size (platform::get_per_core_cache_size(1)): 48 KB on Sapphire Rapids
int64_t l1_size() {
  static const int64_t v = [] {
    const long s = sysconf(_SC_LEVEL1_DCACHE_SIZE);
    return s > 0 ? (int64_t)s : (int64_t)48 * 1024;
  }();
  return v;
}

// oneDNN's brgemm_desc_t fields the AMX blocking reads and writes (bf16 x bf16 -> f32)
struct Desc {
  int64_t BD, LD, RD, LDA, LDB, LDC;
  bool beta;
  int bd_block = 0, bdb_tail = 0, bd_block2 = 0, bdb2_tail = 0;
  int64_t bdb = 0, bdb2 = 0;
  bool is_M_tail = false;
  int ld_block = 0, ldb_tail = 0, ld_block2 = 0, ldb2_tail = 0;
  int64_t ldb = 0, ldb2 = 0;
  int rd_block = 0, rdb_tail = 0;
  int64_t rdb = 0;
  bool load_nt_A = false, load_nt_B = false, bd_innermost = false, interleave = false;
  bool fused_copy_b = false;
  int bd_chunk = 0;
  static constexpr int typesize_A = 2, typesize_B = 2, typesize_C = 4, max_rd_block = 32, rd_block_step = 2;

  int get_bd_block2() const { return (int)(bdb <= bd_block2 ? bdb : bd_block2 + (bdb_tail ? 1 : 0)); }
  int get_ld_block2() const { return (int)(ldb <= ld_block2 ? ldb : ld_block2 + (ldb_tail ? 1 : 0)); }
  int num_C() const { return get_bd_block2() * get_ld_block2(); }
  int num_A() const {
    const int req = (bdb_tail && bdb > 1) ? 2 : 1;
    return std::max(req, std::min(get_bd_block2(), 8 - num_C() - 1));
  }
  int num_B() const {
    const int req = (ldb_tail && ldb > 1) ? 2 : 1;
    return std::max(req, std::min(get_ld_block2(), 8 - num_C() - num_A()));
  }
};


void recalc_blocking(Desc* b, int new_bd_block, int new_ld_block, int new_bd_block2, int new_ld_block2) {
  if (new_bd_block) {
    b->bd_block = new_bd_block;
    b->bdb = div_up(b->BD, b->bd_block);
    b->bdb_tail = (int)(b->BD % b->bd_block);
    b->is_M_tail = b->bdb_tail != 0;
  }
  if (new_ld_block) {
    b->ld_block = new_ld_block;
    b->ldb = div_up(b->LD, b->ld_block);
    b->ldb_tail = (int)(b->LD % b->ld_block);
  }
  if (new_bd_block2) {  // uker dispatch: bd iterations cover the tail block too
    b->bd_block2 = new_bd_block2;
    b->bdb2 = div_up(b->bdb, b->bd_block2);
    b->bdb2_tail = 0;
  }
  if (new_ld_block2) {
    b->ld_block2 = new_ld_block2;
    b->ldb2 = div_up(b->ldb, b->ld_block2);
    b->ldb2_tail = 0;
  }
}

// ---- the fork's loop-order planner (brgemm_utils.cpp brgemm_loop_order, its knobs at their defaults) ----
constexpr int64_t l1_line = 64, l1_sets = 64, l1_ways = 12, l1_ways_slack = 1;
bool l1_block_fits(int64_t budget, int64_t rows, int64_t row_bytes, int64_t stride) {
  if (rows * row_bytes > budget) return false;
  if (stride % l1_line != 0) return true;  // rows are not set-aligned
  const int64_t step = (stride / l1_line) % l1_sets;
  const int64_t period = step == 0 ? 1 : l1_sets / std::gcd(step, l1_sets);
  return div_up(rows, period) <= l1_ways;
}

void loop_order(Desc* b) {
  constexpr int env_kb = 32, env_chunk_kb = 48;  // ONEDNN_CPU_BRGEMM_L1_KB / _BD_CHUNK_KB defaults
  // plain_loop holds for every xeno kernel (uker, max_bs 1, no conversion / masks / sprinkled prefetches)
  const int n_bdis = (int)div_up(b->bdb, b->bd_block2);
  const int n_ldis = (int)div_up(b->ldb + (b->ldb_tail ? 1 : 0), b->ld_block2);
  if (n_bdis < 2 || n_ldis < 2) return;  // nothing is re-read

  const int64_t budget = (int64_t)env_kb * 1024;
  const int64_t vnni = 2;
  const int64_t a_rows = b->BD, a_row_bytes = b->RD * Desc::typesize_A, a_stride = b->LDA * Desc::typesize_A;
  const int64_t a_slice_rows = std::min<int64_t>(a_rows, (int64_t)b->bd_block2 * b->bd_block);
  const int64_t b_rows = div_up(b->RD, vnni), b_row_bytes = b->LD * vnni * Desc::typesize_B;
  const int64_t b_slice_row_bytes = std::min<int64_t>(b->LD, (int64_t)b->ld_block2 * b->ld_block) * vnni * Desc::typesize_B;
  const int64_t b_stride = b->LDB * vnni * Desc::typesize_B;
  const int64_t a_total = a_rows * a_row_bytes, b_total = b_rows * b_row_bytes;
  const int64_t a_slice = a_slice_rows * a_row_bytes, b_slice = b_rows * b_slice_row_bytes;

  // ld innermost: B stays in L1 across the bd loop only whole beside the A slice; the A slice of a bd block survives
  // one ld iteration beside what B keeps there. beta != 0: the C tiles are the operand the caller keeps hot across
  // accumulating calls, so they take their share of the budget.
  const int64_t c_resident = b->beta ? a_rows * b->LD * Desc::typesize_C : 0;
  const int64_t ld_budget = budget - c_resident;
  const bool ld_b_fits = ld_budget > a_slice && l1_block_fits(ld_budget - a_slice, b_rows, b_row_bytes, b_stride);
  const int64_t a_budget = ld_budget - (ld_b_fits ? b_total : b_slice);
  const bool ld_a_src_fits = l1_block_fits(a_budget, a_slice_rows, a_row_bytes, a_stride);
  // (the fork's dense copy of an aliasing A slice is never planned for DSV4.1's shapes and is not ported:
  // ONEDNN_CPU_BRGEMM_COPY_A=0)
  const bool ld_a_fits = ld_a_src_fits;
  const int64_t t_ld = a_total * (ld_a_fits ? 1 : n_ldis) + b_total * (ld_b_fits ? 1 : n_bdis);
  auto keep_ld_order = [&]() {
    if (ld_a_fits && ld_b_fits) b->load_nt_B = false;
  };

  // bd innermost, optionally in M chunks of c bd iterations: the A rows of a chunk stay in L1 over the ld loop and the
  // B slice of an ld iteration is kept across the chunk's bd iterations, in place or through a dense copy when its rows
  // alias in L1. L2 bytes: A once + B once per chunk.
  const int64_t chunk_budget = (int64_t)env_chunk_kb * 1024 - l1_ways_slack * l1_sets * l1_line;
  struct BdPlan {
    int ld_block2 = 0, n_ldis = 0, chunk = 0;
    bool b_fits = false, copy = false;
    int64_t t = 0;
  };
  auto make_plan = [&](int ld_block2) {
    BdPlan pl;
    pl.ld_block2 = ld_block2;
    pl.n_ldis = (int)div_up(b->ldb + (b->ldb_tail ? 1 : 0), ld_block2);
    const int64_t slice_row_bytes =
        std::min<int64_t>(b->LD, (int64_t)ld_block2 * b->ld_block) * vnni * Desc::typesize_B;
    const int64_t slice = b_rows * slice_row_bytes;
    const bool fits_src = budget > a_slice && l1_block_fits(budget - a_slice, b_rows, slice_row_bytes, b_stride);
    pl.copy = !fits_src && b->rdb_tail == 0 && budget > a_slice &&
              l1_block_fits(budget - a_slice, b_rows, slice_row_bytes, l1_line);
    pl.b_fits = fits_src || pl.copy;
    const int64_t c_block_bytes = (int64_t)b->bd_block2 * b->bd_block * ld_block2 * b->ld_block * Desc::typesize_C;
    auto chunk_fits = [&](int c) {
      const int64_t rows = std::min<int64_t>(a_rows, (int64_t)c * a_slice_rows);
      const int64_t others = slice + c * c_block_bytes;
      return others < chunk_budget && l1_block_fits(chunk_budget - others, rows, a_row_bytes, a_stride);
    };
    if (pl.b_fits)
      for (int c = n_bdis; c >= 2; c--) {
        if (!chunk_fits(c)) continue;
        pl.chunk = (int)div_up(n_bdis, div_up(n_bdis, c));
        break;
      }
    pl.t = pl.chunk > 0 ? a_total + b_total * div_up(n_bdis, pl.chunk)
                        : b_total * (pl.b_fits ? 1 : n_bdis) + a_total * pl.n_ldis;
    return pl;
  };
  BdPlan plan = make_plan(b->ld_block2);
  // 2x1 register block for the M chunking: taken when the 2x2 one cannot chunk and it saves a quarter of the L2 bytes
  const bool may_2x1 = b->bd_block2 == 2 && b->ld_block2 == 2 && b->ldb_tail == 0;
  if (may_2x1 && plan.chunk == 0) {
    const BdPlan narrow = make_plan(1);
    if (narrow.chunk > 0 && narrow.t < plan.t && narrow.t * 4 <= t_ld * 3) plan = narrow;
  }
  // one ld iteration and no chunk: both nests visit the tiles in the same order, the ld order is the cheaper code
  const bool same_nest = plan.chunk == 0 && n_ldis == 1;
  if (plan.t >= t_ld || same_nest) {
    keep_ld_order();
    return;
  }
  if (plan.ld_block2 != b->ld_block2) {
    recalc_blocking(b, 0, 0, 0, plan.ld_block2);
    b->interleave = false;  // interleaved stores need the 2x2 block
  }
  b->bd_innermost = true;
  b->fused_copy_b = plan.copy;
  b->bd_chunk = (plan.chunk > 1 && plan.chunk < n_bdis) ? plan.chunk : 0;
  b->load_nt_A = plan.chunk == 0;  // the operand that still streams from L2 should not evict the reused one
  b->load_nt_B = !plan.b_fits;
}

// ---- brgemm_blocking_tmm (AMX), bd_mask_level 0, no hints ----
bool blocking_tmm(Desc* b) {
  const int64_t L1 = l1_size();
  const int64_t BD = b->BD, BD_R16 = div_up(BD, 16) * 16, LD = b->LD, LD_R16 = div_up(LD, 16) * 16;
  const int max_width = 16, min_width = 1;
  b->ld_block = 16;
  b->ldb = LD / b->ld_block;
  b->ldb_tail = (int)(LD % b->ld_block);

  auto set_decomposition_by_ld = [&]() {
    if (b->bd_block2 == 1 && b->ldb > 0 && b->ldb_tail == 0) {
      b->ld_block2 = b->ldb % 3 == 0 ? 3 : b->ldb % 2 == 0 ? 2 : 1;
    } else {
      // Differs from oneDNN, which takes the 2-wide block only for an even block count: an odd count of 3 or more
      // keeps it and ends with a 1-wide iteration. Every output is the same chain over K, so the bits do not change.
      b->ld_block2 = (b->ldb >= 2 && b->ldb_tail == 0 && b->bd_block2 < 3) ? 2 : 1;
    }
    b->ldb2 = b->ldb / b->ld_block2;
    b->ldb2_tail = (int)(b->ldb % b->ld_block2);
    if (b->ld_block2 == 1 && !b->is_M_tail && b->ldb_tail == 0) {  // re-adjust bd_block2 if possible
      b->bd_block2 = b->bdb >= 3 ? 3 : b->bdb >= 2 ? 2 : 1;
      b->bdb2 = b->bdb / b->bd_block2;
      b->bdb2_tail = (int)(b->bd_block2 == 1 ? b->bdb : b->bdb % b->bd_block2);
    }
  };
  auto try_3x1_decomposition = [&](int width_step) {
    b->is_M_tail = false;
    if (BD > (width_step - 1) * max_width && BD < width_step * max_width && b->ldb_tail == 0) {
      b->bd_block = max_width;
      b->bdb = div_up(BD, b->bd_block);
      b->bdb_tail = (int)(BD % b->bd_block);
      b->is_M_tail = true;
      b->bd_block2 = width_step;
      b->bdb2 = b->bdb / b->bd_block2;
      b->bdb2_tail = (int)(b->bdb % b->bd_block2);
      set_decomposition_by_ld();
      return true;
    }
    return false;
  };
  auto try_2x2_decomposition = [&]() {
    for (int m_block = max_width; m_block >= min_width; m_block--)
      if (BD % m_block == 0) {
        b->bd_block = m_block;
        break;
      }
    if (b->bd_block == 1) {
      b->bd_block = (int)std::min<int64_t>(max_width, BD);
      b->bdb_tail = (int)(BD % max_width);
      for (int i = max_width; i >= min_width; i--) {
        const int i_tail = (int)(BD % i);
        if (i_tail > b->bdb_tail || i_tail == 0) {
          b->bd_block = i;
          b->bdb_tail = i_tail;
          if (i_tail == 0) break;
        }
      }
    }
    b->bdb = BD / b->bd_block;
    b->bdb_tail = (int)(BD % b->bd_block);
    b->bd_block2 = b->bdb >= 2 ? 2 : 1;
    b->bdb2 = b->bdb / b->bd_block2;
    b->bdb2_tail = (int)(b->bd_block2 == 1 ? b->bdb : b->bdb % b->bd_block2);
    b->is_M_tail = false;
    set_decomposition_by_ld();
    return !(b->ld_block2 == 1 || b->bd_block2 == 1 || b->bd_block < 8);
  };
  auto recalc_blocking_ext = [&](int nbd, int nld, int nbd2, int nld2, bool ntA, bool ntB, bool bd_inner) {
    recalc_blocking(b, nbd, nld, nbd2, nld2);
    b->load_nt_A = ntA;
    b->load_nt_B = ntB;
    b->bd_innermost = bd_inner;
  };

  if (!try_2x2_decomposition() && !try_3x1_decomposition(3) && !try_3x1_decomposition(2)) try_2x2_decomposition();

  // hint_expected_{A,B,C}_size default to L1 each: their byte sum always reaches L1, so the operand streamed by the
  // innermost loop (B in the default ld order) is loaded with the T1 hint
  b->load_nt_A = b->bd_innermost;
  b->load_nt_B = !b->bd_innermost;
  recalc_blocking(b, b->bd_block, b->ld_block, b->bd_block2, b->ld_block2);

  {  // uker blocking heuristics for some shapes
    const int64_t eff_K = b->RD * Desc::typesize_A;
    const int64_t low_K = (L1 - 4 * 1024) / (6 * 16);
    const bool bdb_block_tail = !(b->bd_block > 12 && BD % b->bd_block == 0);
    const bool ldb_tail_16 = LD % 16 != 0;
    if (!bdb_block_tail && !ldb_tail_16) {  // 1x(4|5) or (4|5)x1 for a range of K
      const int64_t upper_K5 = (L1 - 5 * 1024) / (5 * 16), upper_K4 = (L1 - 4 * 1024) / (4 * 16);
      const bool K5_fit_L1 = low_K <= eff_K && eff_K < upper_K5, K4_fit_L1 = low_K <= eff_K && eff_K < upper_K4;
      const bool bd_big = BD > 32, ld_big = LD > 32;
      if (LD % 80 == 0 && K5_fit_L1 && bd_big)
        recalc_blocking_ext(0, 16, 1, 5, true, false, true);
      else if (LD % 64 == 0 && K4_fit_L1 && bd_big)
        recalc_blocking_ext(0, 16, 1, 4, true, false, true);
      else if (BD % 80 == 0 && K5_fit_L1 && ld_big)
        recalc_blocking_ext(0, 16, 5, 1, false, true, false);
      else if (BD % 64 == 0 && K4_fit_L1 && ld_big)
        recalc_blocking_ext(16, 16, 4, 1, false, true, false);
    }
    // tile decomposition for shapes with small dimensions or tails
    const bool weak_ldb = b->ld_block < 8 || b->ldb_tail > 0;
    const bool weak_bdb = b->bd_block < 8 || b->bdb_tail > 0;
    const bool ldb_tail_only = ldb_tail_16 && !bdb_block_tail;
    const bool bdb_tail_only = bdb_block_tail && !ldb_tail_16;
    if (ldb_tail_only && LD > 64 && b->ld_block < 8) {
      recalc_blocking(b, 0, 16, 2, 1);
    } else if (ldb_tail_only && weak_ldb && LD_R16 == 64) {
      recalc_blocking(b, 0, 16, 1, 4);
    } else if (ldb_tail_only && weak_ldb && LD_R16 == 48) {
      recalc_blocking(b, 0, 16, 1, 3);
    } else if (ldb_tail_only && weak_ldb && LD_R16 == 32) {
      recalc_blocking(b, 0, 16, 2, 2);
    } else if (BD <= 16) {
      recalc_blocking(b, (int)BD, 16, 0, 0);
      const int ld_block2 = (int)std::min<int64_t>(ldb_tail_16 ? (b->ldb > 4 ? 3 : 4) : 5, div_up(LD, 16));
      recalc_blocking(b, 0, 0, 1, ld_block2);
    } else if (bdb_tail_only && weak_bdb && BD > 64) {
      recalc_blocking(b, 16, 16, 1, 2);
    } else if (bdb_tail_only && weak_bdb && BD_R16 == 64) {
      recalc_blocking(b, 16, 16, 4, 1);
    } else if (bdb_tail_only && weak_bdb && BD_R16 == 48) {
      recalc_blocking(b, 16, 16, 3, 1);
    } else if (bdb_tail_only && weak_bdb && BD_R16 == 32 && LD % 32 == 0) {
      recalc_blocking(b, 16, 16, 2, 2);
    } else if (LD <= 16) {
      recalc_blocking(b, 16, 16, 0, 0);
      const int bd_block2 = (int)std::min<int64_t>(b->bdb_tail ? (b->bdb > 4 ? 3 : 4) : 5, div_up(BD, 16));
      recalc_blocking(b, 0, 0, bd_block2, 1);
    } else if (bdb_block_tail && ldb_tail_16 && BD_R16 == 32 && LD_R16 == 32 && (weak_ldb || weak_bdb)) {
      recalc_blocking(b, 16, 16, 2, 2);
    }
  }
  if (b->num_A() + b->num_B() + b->num_C() > 8) return false;
  recalc_blocking(b, 0, 0, b->bd_block2, b->ld_block2);

  b->rd_block = Desc::rd_block_step;
  for (int i = Desc::max_rd_block; i > 0; i -= Desc::rd_block_step)
    if (b->RD % i == 0) {
      b->rd_block = i;
      break;
    }
  b->rdb = b->RD / b->rd_block;
  b->rdb_tail = (int)(b->RD % b->rd_block);
  if (b->rdb_tail) return false;  // odd K: oneDNN would need an extended / wary K tail, not used by xeno
  b->interleave = !b->beta && b->bd_block2 * b->ld_block2 == 4 && b->ldb % 2 == 0;  // every register block 2x2
  loop_order(b);
  return true;
}

}  // namespace

int64_t BrgemmPlan::wsp_bytes() const {
  int64_t s = 0;
  // fused copy B (bd order): one tile per (rd block, ld block of the ld iteration)
  if (fused_copy_b) s += (int64_t)rdb * ld_block2 * 1024;
  return s;
}

bool brgemm_make_plan(int M, int N, int64_t K, int64_t lda, int64_t ldc, bool beta, BrgemmPlan& p) {
  if (M <= 0 || N <= 0 || K <= 0 || lda < K || ldc < N) return false;
  Desc d{M, N, K, lda, N, ldc, beta};
  if (!blocking_tmm(&d)) return false;
  if (d.get_bd_block2() >= 6 || d.num_C() >= 6) return false;  // brgemm_init_tiles: no 1x6 / 6x1
  p = BrgemmPlan{};
  p.M = M;
  p.N = N;
  p.K = K;
  p.lda = lda;
  p.ldc = ldc;
  p.beta = beta;
  p.bd_block = d.bd_block;
  p.bdb = (int)d.bdb;
  p.bdb_tail = d.bdb_tail;
  p.bd_block2 = d.bd_block2;
  p.ld_block = d.ld_block;
  p.ldb = (int)d.ldb;
  p.ldb_tail = d.ldb_tail;
  p.ld_block2 = d.ld_block2;
  p.rd_block = d.rd_block;
  p.rdb = (int)d.rdb;
  p.load_nt_A = d.load_nt_A;
  p.load_nt_B = d.load_nt_B;
  p.bd_innermost = d.bd_innermost;
  p.interleave_tilestores = d.interleave;
  p.fused_copy_b = d.fused_copy_b;
  p.bd_chunk = d.bd_chunk;
  return true;
}

const BrgemmKernel* brgemm_bf16(int M, int N, int64_t K, int64_t lda, int64_t ldc, bool add_c) {
  using Key = std::tuple<int, int, int64_t, int64_t, int64_t, bool>;
  static TracyLockable(std::mutex, mu);  // every worker asks for its first kernels at once
  static std::map<Key, std::unique_ptr<BrgemmKernel>> cache;
  thread_local std::map<Key, const BrgemmKernel*> local;
  const Key key{M, N, K, lda, ldc, add_c};
  auto it = local.find(key);
  if (it != local.end()) return it->second;
  if (!amx_available()) return local[key] = nullptr;
  std::lock_guard<LockableBase(std::mutex)> lk(mu);
  auto& slot = cache[key];
  if (!slot) {
    ZoneScopedN("brgemm kernel build");
    auto k = std::make_unique<BrgemmKernel>();
    if (!brgemm_make_plan(M, N, K, lda, ldc, add_c, k->p)) return local[key] = nullptr;
    if (!brgemm_amx_prepare(*k)) return local[key] = nullptr;
    slot = std::move(k);
  }
  return local[key] = slot.get();
}

void brgemm_exec(const BrgemmKernel* k, const void* A, const void* B, float* C) { brgemm_amx_run(*k, A, B, C); }

bool brgemm_available() {
  static const bool ok = [] {  // thread-safe static init (workers probe concurrently)
    const bool r = brgemm_bf16(32, 64, 4096, 4096, 64, false) != nullptr;
    if (!r) spdlog::warn("AMX-BF16 brgemm unavailable on this CPU");
    return r;
  }();
  return ok;
}

}  // namespace xeno
