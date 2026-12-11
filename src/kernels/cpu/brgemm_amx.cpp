// AMX-BF16 brgemm kernel generator: emits, per plan (brgemm_plan.h), the machine code oneDNN's jit_brgemm_amx_uker
// emits for it. A port of the code path DSV4.1-Flash takes through src/cpu/x64/brgemm/jit_brgemm_amx_uker.cpp
// (Intel oneDNN, Apache-2.0, xeon-max fork 5ae5b6bf98): top_loop / bdb_loop / ldb_loop / bs_loop, load_accumulators,
// gemm_microkernel_amx, maybe_tileloadd_nt, maybe_fused_copy_B_nt_load, tdpbxxd, maybe_tilestore, prefetch_CD and
// store_accumulators, for bf16 x bf16 -> f32, batch 1, alpha 1, beta 0 / 1, no post-ops (tiles stored straight to C,
// so "store by vectors" and the unrolled-bd-loop reuse are off). Like there the code is a straight line: every
// register block of the loop nest is unrolled with immediate offsets, one tile configuration for the whole kernel.
// The assembler is xbyak (third_party/xbyak, BSD-3), the one oneDNN uses.
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "core/trace.h"
#include "kernels/cpu/brgemm_impl.h"
#include "kernels/cpu/gemm_amx.h"
#define XBYAK_NO_OP_NAMES
#include "xbyak/xbyak.h"

namespace xeno {

namespace {

struct TileCfg {
  uint8_t palette_id, start_row;
  uint8_t reserved[14];
  uint16_t colsb[16];
  uint8_t rows[16];
};
static_assert(sizeof(TileCfg) == 64);

// one block of a bd (rows) / ld (16-column blocks) iteration (dim_iteration_t::blocks)
struct IterBlk {
  int64_t pos;  // bd: first row; ld: block index
  int size;     // rows / columns
  bool tail;
};
struct Iter {
  std::vector<IterBlk> b;
  size_t idx = 0;
  int n() const { return (int)b.size(); }      // block2()
  int length() const {
    int l = 0;
    for (const IterBlk& x : b) l += x.size;
    return l;
  }
};
struct BlockIter {  // brgemm_iteration_t
  const Iter* bd = nullptr;
  const Iter* ld = nullptr;
};

// fill_imap
void make_iters(const BrgemmPlan& p, std::vector<Iter>& bds, std::vector<Iter>& lds) {
  int64_t pos = 0;
  for (int b = 0; b < p.bdb; b += p.bd_block2) {
    Iter it;
    for (int i = 0; i < p.bd_block2 && b + i < p.bdb; ++i) {
      const bool tail = p.bdb_tail && b + i == p.bdb - 1;
      it.b.push_back({pos, tail ? p.bdb_tail : p.bd_block, tail});
      pos += p.bd_block;
    }
    it.idx = bds.size();
    bds.push_back(it);
  }
  pos = 0;
  for (int b = 0; b < p.ldb; b += p.ld_block2) {
    Iter it;
    for (int i = 0; i < p.ld_block2 && b + i < p.ldb; ++i) {
      const bool tail = p.ldb_tail && b + i == p.ldb - 1;
      it.b.push_back({pos, tail ? p.ldb_tail : p.ld_block, tail});
      pos++;
    }
    it.idx = lds.size();
    lds.push_back(it);
  }
}

struct Gen : Xbyak::CodeGenerator {
  const BrgemmPlan& p;
  std::vector<Iter> bds, lds;
  // sizes in bytes
  const int64_t LDA, LDB, LDC, rd_A, rd_B;
  // interleaved tile stores: the previous block
  bool was_prev = false;
  BlockIter prev;
  int prf_vec = 0;  // prf0C.vec: C lines of the current block already prefetched
  std::vector<BlockIter> order;  // the register blocks in execution order
  size_t cur = 0;                // the one being emitted
  // prfC.dist0, in blocks. oneDNN's ukernel uses 0 (the block's own lines, during its TDPs): right for C = (the
  // lines are first touched by the stores). For C += the block has just loaded its lines, so its prefetches only
  // cost; the next block's lines instead hide the L2 latency of its accumulator loads.
  const size_t pf_dist;
  bool ok = true;  // every displacement fits 32 bits

  // void kernel(const void* A, const void* B, void* C, void* wsp)
  const Xbyak::Reg64 reg_A = rdi, reg_B = rsi, reg_C = rdx, reg_buf = rcx;
  const Xbyak::Reg64 reg_stride_lda = r8, reg_stride_ldb = r9, reg_stride_ldc = r10, reg_stride_64 = r11;

  explicit Gen(const BrgemmPlan& plan)
      : Xbyak::CodeGenerator(4096, Xbyak::AutoGrow),
        p(plan),
        LDA(plan.lda * 2),
        LDB((int64_t)plan.N * 4),
        LDC(plan.ldc * 4),
        rd_A((int64_t)plan.rd_block * 2),
        rd_B((int64_t)(plan.rd_block / 2) * plan.N * 4),
        pf_dist(plan.beta ? 1 : 0) {
    make_iters(p, bds, lds);
  }

  Xbyak::Address at(const Xbyak::Reg64& base, int64_t off, const Xbyak::Reg64& stride) {
    if (off != (int32_t)off) ok = false, off = 0;
    return ptr[base + stride + (int32_t)off];
  }
  int C_tensor(const BlockIter& bi, int m, int n) const { return p.C_tensor(m, n, bi.bd->b[m].tail, bi.ld->b[n].tail); }
  int A_tensor(const BlockIter& bi, int m) const { return p.A_tensor(m, bi.bd->b[m].tail); }
  int B_tensor(const BlockIter& bi, int n) const { return p.B_tensor(n, bi.ld->b[n].tail); }
  int64_t A_offset(const BlockIter& bi, int m, int rd) const { return bi.bd->b[m].pos * LDA + rd * rd_A; }
  int64_t B_offset(const BlockIter& bi, int n, int rd) const { return rd * rd_B + bi.ld->b[n].pos * p.ld_block * 4; }
  int64_t B_offset_wsp(int n, int rd) const { return ((int64_t)rd * p.ld_block2 + n) * 1024; }
  // row bd of bd block m, ld block index ldb (absolute)
  int64_t C_offset(const BlockIter& bi, int m, int bd, int64_t ldb) const {
    return (bi.bd->b[m].pos + bd) * LDC + ldb * p.ld_block * 4;
  }

  // first bd iteration of its M chunk
  bool chunk_first(const BlockIter& bi) const { return p.bd_chunk > 0 ? bi.bd->idx % p.bd_chunk == 0 : bi.bd->idx == 0; }

  void load_accumulators(const BlockIter& bi) {
    for (int m = 0; m < bi.bd->n(); ++m)
      for (int n = 0; n < bi.ld->n(); ++n) {
        const Xbyak::Tmm t(C_tensor(bi, m, n));
        if (p.beta) tileloadd(t, at(reg_C, C_offset(bi, m, 0, bi.ld->b[n].pos), reg_stride_ldc));
        else if (!p.interleave_tilestores || (bi.bd->idx == 0 && bi.ld->idx == 0)) tilezero(t);
      }
  }

  // prf0 C: every output line of the block pf_dist ahead once (prefetchw), spread evenly over this block's TDPs
  void prefetch_C(const BlockIter& cur_bi) {
    if (cur + pf_dist >= order.size()) return;  // bi_shift_output
    const BlockIter& bi = order[cur + pf_dist];
    const int calc_ops = p.rdb * cur_bi.ld->n() * cur_bi.bd->n();
    const int bdb_row = bi.bd->b[0].size * bi.ld->n();
    const int tot_vecs = bi.bd->length() * bi.ld->n();
    const int nvecs = std::min((tot_vecs + calc_ops - 1) / calc_ops, tot_vecs - prf_vec);
    for (int iv = 0; iv < nvecs && prf_vec < tot_vecs; ++iv) {
      const int m = prf_vec / bdb_row;
      const int in_row = prf_vec - m * bdb_row;
      const int n = in_row / bi.bd->b[m].size, bd = in_row % bi.bd->b[m].size;
      int64_t off = C_offset(bi, m, bd, bi.ld->b[n].pos);
      if (off != (int32_t)off) ok = false, off = 0;
      prefetchw(ptr[reg_C + (int32_t)off]);
      prf_vec++;
    }
  }

  // interleaved tile stores: before a TDP (pre) the previous block's tile one (two for a single block row) past the
  // TDP's is stored and zeroed; after a tile's last TDP (post) the block's first two tiles are
  void maybe_tilestore(const BlockIter& bi, int m, int n, bool pre, bool post) {
    if (!p.interleave_tilestores) return;
    const int cur = C_tensor(bi, m, n), cur_number = cur - C_tensor(bi, 0, 0);
    const int shift = pre ? (bi.bd->n() == 1 ? 2 : 1) : 0;
    const int store_idx = cur + shift, store_number = cur_number + shift;
    const BlockIter& sbi = pre ? prev : bi;
    const int max_number = sbi.bd->n() * sbi.ld->n();
    const bool perform = (pre && store_number >= 2 && store_number < max_number) || (post && store_number < 2);
    if (!perform) return;
    if (pre) m = store_idx / bi.ld->n(), n = store_idx % bi.ld->n();
    const int64_t ldb0 = pre ? prev.ld->b[0].pos : bi.ld->b[0].pos;
    const Xbyak::Tmm acc(store_idx);
    tilestored(at(reg_C, C_offset(sbi, m, 0, ldb0 + n), reg_stride_ldc), acc);
    tilezero(acc);
  }

  void tdp(const BlockIter& bi, int m, int n, bool pre, bool post) {
    prefetch_C(bi);
    maybe_tilestore(bi, m, n, pre, false);
    tdpbf16ps(Xbyak::Tmm(C_tensor(bi, m, n)), Xbyak::Tmm(A_tensor(bi, m)), Xbyak::Tmm(B_tensor(bi, n)));
    maybe_tilestore(bi, m, n, false, post);
  }

  void load_A(const BlockIter& bi, int m, int rd) {
    const Xbyak::Tmm t(A_tensor(bi, m));
    if (p.load_nt_A) tileloaddt1(t, at(reg_A, A_offset(bi, m, rd), reg_stride_lda));
    else tileloadd(t, at(reg_A, A_offset(bi, m, rd), reg_stride_lda));
  }
  // fused copy B (bd order): the chunk's first bd iteration loads the tile from B (T1 hint: it is not read there
  // again) and stores it densely into the workspace, the others load it from there
  void load_B(const BlockIter& bi, int n, int rd) {
    const Xbyak::Tmm t(B_tensor(bi, n));
    if (p.fused_copy_b) {
      if (chunk_first(bi)) {
        tileloaddt1(t, at(reg_B, B_offset(bi, n, rd), reg_stride_ldb));
        tilestored(at(reg_buf, B_offset_wsp(n, rd), reg_stride_64), t);
      } else {
        tileloadd(t, at(reg_buf, B_offset_wsp(n, rd), reg_stride_64));
      }
    } else if (p.load_nt_B) {
      tileloaddt1(t, at(reg_B, B_offset(bi, n, rd), reg_stride_ldb));
    } else {
      tileloadd(t, at(reg_B, B_offset(bi, n, rd), reg_stride_ldb));
    }
  }

  // gemm_microkernel_amx: one rd block of a register block; the B tiles load on the first block row and every TDP
  // runs one load behind
  void microkernel(const BlockIter& bi, int rd) {
    const bool post = p.interleave_tilestores && rd == p.rdb - 1;
    const bool pre = p.interleave_tilestores && rd == 0 && was_prev;
    const int nb = bi.bd->n(), nl = bi.ld->n();
    for (int m = 0; m < nb; ++m) {
      load_A(bi, m, rd);
      for (int n = 0; n < nl; ++n) {
        if (m == 0) load_B(bi, n, rd);
        if (n == 0) {
          if (m > 0) tdp(bi, m - 1, nl - 1, pre, post);
        } else {
          tdp(bi, m, n - 1, pre, post);
        }
      }
    }
    tdp(bi, nb - 1, nl - 1, pre, post);
  }

  void store_accumulators(const BlockIter& bi) {
    prev = bi;
    was_prev = true;
    prf_vec = 0;
    if (p.interleave_tilestores) return;
    for (int m = 0; m < bi.bd->n(); ++m)
      for (int n = 0; n < bi.ld->n(); ++n)
        tilestored(at(reg_C, C_offset(bi, m, 0, bi.ld->b[n].pos), reg_stride_ldc), Xbyak::Tmm(C_tensor(bi, m, n)));
  }

  // bs_loop (batch 1)
  void block(const BlockIter& bi) {
    load_accumulators(bi);
    for (int rd = 0; rd < p.rdb; ++rd) microkernel(bi, rd);
    store_accumulators(bi);
  }

  void generate() {
    mov(reg_stride_lda, LDA);
    mov(reg_stride_ldb, LDB);
    mov(reg_stride_ldc, LDC);
    mov(reg_stride_64, 64);
    // top_loop: the register blocks in execution order
    if (!p.bd_innermost) {
      for (const Iter& bd : bds)
        for (const Iter& ld : lds) order.push_back({&bd, &ld});
    } else {
      // M chunks outermost: chunk -> ld -> bd; the chunk bounds the A rows that stay in L1 across the ld loop
      const size_t chunk = p.bd_chunk > 0 ? (size_t)p.bd_chunk : bds.size();
      for (size_t c = 0; c < bds.size(); c += chunk)
        for (const Iter& ld : lds)
          for (size_t i = c; i < std::min(bds.size(), c + chunk); ++i) order.push_back({&bds[i], &ld});
    }
    for (cur = 0; cur < order.size(); ++cur) block(order[cur]);
    const BlockIter bi = order.back();
    if (p.interleave_tilestores) {  // the last block's pending tiles
      prev = bi;
      was_prev = true;
      for (int m = 0; m < prev.bd->n(); ++m)
        for (int n = 0; n < prev.ld->n(); ++n) maybe_tilestore(prev, m, n, true, false);
    }
    ret();
  }
};

// brgemm_init_tiles: one configuration for all the kernel's tiles
bool make_palette(const BrgemmPlan& p, const std::vector<Iter>& bds, const std::vector<Iter>& lds, uint8_t* out) {
  TileCfg cfg{};
  cfg.palette_id = 1;
  bool ok = true;
  auto set = [&](int t, int rows, int colsb) {
    if (t < 0 || t > 7 || (cfg.rows[t] && (cfg.rows[t] != rows || cfg.colsb[t] != colsb))) ok = false;
    else cfg.rows[t] = (uint8_t)rows, cfg.colsb[t] = (uint16_t)colsb;
  };
  for (const Iter& bd : bds)
    for (const Iter& ld : lds)
      for (int m = 0; m < bd.n(); ++m) {
        set(p.A_tensor(m, bd.b[m].tail), bd.b[m].size, 2 * p.rd_block);
        for (int n = 0; n < ld.n(); ++n) {
          set(p.B_tensor(n, ld.b[n].tail), p.rd_block / 2, ld.b[n].size * 4);
          set(p.C_tensor(m, n, bd.b[m].tail, ld.b[n].tail), bd.b[m].size, ld.b[n].size * 4);
        }
      }
  memcpy(out, &cfg, 64);
  return ok;
}

// per-thread state: the copy-B workspace (the tile configuration: amx_config)
struct Tls {
  uint8_t* wsp;
  size_t wsp_bytes;
};
thread_local Tls g_tls = {nullptr, 0};
struct WspFree {  // frees the thread's workspace at thread exit
  ~WspFree() { free(g_tls.wsp); }
};

__attribute__((noinline)) void grow_wsp(size_t need) {
  thread_local WspFree guard;
  (void)guard;
  free(g_tls.wsp);
  g_tls.wsp_bytes = (need + 4095) & ~(size_t)4095;
  g_tls.wsp = (uint8_t*)aligned_alloc(4096, g_tls.wsp_bytes);
  if (!g_tls.wsp) abort();
}

}  // namespace

namespace {
std::atomic<bool> g_perf_map{false};
}  // namespace

void brgemm_perf_map(bool on) { g_perf_map.store(on, std::memory_order_relaxed); }

bool brgemm_amx_prepare(BrgemmKernel& k) {
  ZoneScopedN("brgemm jit");
  Gen* g = new Gen(k.p);  // never freed: the code lives in its buffer (kernels are cached for the process lifetime)
  bool ok = make_palette(k.p, g->bds, g->lds, k.palette);
  if (ok) {
    g->generate();
    ok = g->ok;
  }
  if (!ok) {
    delete g;
    return false;
  }
  g->readyRE();
  k.code = g->getCode<void (*)(const void*, const void*, void*, void*)>();
  k.code_bytes = g->getSize();
  k.wsp_bytes = (size_t)k.p.wsp_bytes();
  // the kernel's address range, named by shape, in perf's JIT map
  if (g_perf_map.load(std::memory_order_relaxed)) {
    char path[64];
    snprintf(path, sizeof path, "/tmp/perf-%d.map", (int)getpid());
    if (FILE* f = fopen(path, "a")) {
      fprintf(f, "%llx %zx brgemm_M%d_N%d_K%lld%s\n", (unsigned long long)(uintptr_t)k.code, k.code_bytes, k.p.M, k.p.N,
              (long long)k.p.K, k.p.beta ? "_acc" : "");
      fclose(f);
    }
  }
  return true;
}

void brgemm_amx_run(const BrgemmKernel& k, const void* A, const void* B, float* C) {
  Tls& t = g_tls;
  amx_config(k.palette);
  if (k.wsp_bytes > t.wsp_bytes) grow_wsp(k.wsp_bytes);
  k.code(A, B, C, t.wsp);
}

}  // namespace xeno
