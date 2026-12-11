// CPU matrix-vector / skinny matrix-matrix kernels over P16 packed weights: the activation representations (Act,
// gemv_act.cpp), gemv() and the kernels it dispatches to by format and row count (gemv_avx512.cpp, gemv_gguf.cpp,
// the *_amx.cpp kernels). Every kernel of a format gives the same bits for a row whatever the call's row count, except
// the large-M bf16 paths (prefill only: kDecodeMaxT).
#pragma once
#include <algorithm>

#include "kernels/cpu/formats.h"

namespace xeno {

// Activations prepared for one packed weight family.
//  * int8 path (F4 / F4I / GGUF): q[M][Kp] int8, s[M][Kp/32] float, bsum[M][Kp/32] int32; F4I scale tables
//    f4t[M][Kp/32][16] float (entry i of block b: 2^o(i) · s/2, o = bits 0–1 of i for even b, 2–3 for odd b)
//  * bf16 path (E8S):      h[M][Kp] bf16
//  * f32 path (BF16/F32):  f[M][Kp] float
//  * int16 path (Q5K / Q6K / Q8B high precision): q16[M][Kp] int16, s16/b16[M][Kp/32] (scale, block sum)
struct Act {
  int M = 0;
  int64_t K = 0, Kp = 0;
  int8_t* q = nullptr;
  float* s = nullptr;
  int32_t* bsum = nullptr;
  float* f4t = nullptr;      // F4I tables: set by act_prepare / act_copy_row (null: the F4I GEMV builds them per call)
  float* f4t_buf = nullptr;  // their bound storage
  int f4t_rows = 0;          // rows of it, from this Act's row 0 (act_bind's tab_rows: the Act's first rows only)
  uint16_t* h = nullptr;
  float* f = nullptr;
  int16_t* q16 = nullptr;
  float* s16 = nullptr;
  int32_t* b16 = nullptr;
  // the int8 rows + 128 as unsigned bytes (row stride Kp), when a caller made them for several i-quant GEMVs of the
  // same rows (gemv_pair): the i-quant kernels of two or more rows read them instead of making their own
  const uint8_t* qu = nullptr;
  uint8_t kinds = 0;  // bit (1 << ActKind) set when that representation has been prepared
  // gemv() may take the large-M GEMM (AMX brgemm) for these rows: set by act_prepare from the consumer's row
  // count, by the MoE for its prefill experts — never for decode / verify steps (kDecodeMaxT)
  bool large = false;
};

// Rows of a decode / verify step: one token plus up to 15 drafts. Steps of up to this many rows use the GEMV kernels
// only, whatever g_amx_min_m says: a token's result must not depend on the step's row count, or speculative greedy
// output would differ from plain decoding (the bf16 brgemm rounds differently from the GEMVs). The GEMVs take any row
// count in blocks of 4. A model whose rollback state holds fewer rows caps its verify steps lower
// (LanguageModel::verify_max).
constexpr int kDecodeMaxT = 16;

// Scratch for M tokens of width K in the representations of `kinds` (bitmask of 1 << ActKind; default: all).
// tab_rows: rows that get storage for the F4I scale tables (Act::f4t, 2 B per activation value; < 0: all M). The
// tables are a function of the int8 rows' scales, so an Act prepared for more rows than that carries none and the
// F4I GEMV builds them per call from the same expression (bit-identical) — a model binds them for its decode /
// verify rows only: a prefill chunk reads int8 rows through gathered copies (act_copy_row makes the copy's tables)
// or not at all (large-M: bf16).
size_t act_scratch_bytes(int M, int64_t K, unsigned kinds = 0xF, int tab_rows = -1);
// Bind scratch memory to an Act (does not fill it); representations outside `kinds` stay null.
void act_bind(Act& a, void* scratch, int M, int64_t K, unsigned kinds = 0xF, int tab_rows = -1);
// Fill representations needed by `fmt` from float x[M][ldx]. Single-threaded (call per token range in parallel).
// Int8 / int16 / fp32 consumers also get bf16 rows when the GEMV will take the large-M (AMX) path: total_m = rows the
// consumer multiplies at once (< 0: a.M), large-M when total_m > kDecodeMaxT and >= g_amx_min_m (sets a.large).
// Threads preparing slices of a shared Act must pass it — a.M may still hold a previous call's row count while another
// thread updates it.
void act_prepare(Act& a, const float* x, int64_t ldx, WFmt fmt, int m0 = 0, int m1 = -1, int total_m = -1);
// The same for columns [c0, c1) of rows [m0, m1) (c0 a multiple of 32; c1 one too, or Kp; the K padding inside the
// range is zeroed): every 32-column block is prepared on its own, so threads splitting a row by columns produce the
// bytes act_prepare would (decode steps: a row split over a node's threads instead of one thread per token).
void act_prepare_cols(Act& a, const float* x, int64_t ldx, WFmt fmt, int m0, int m1, int64_t c0, int64_t c1, int total_m);
// The same for every format of a list in one pass over x (each representation once, whatever the formats repeat)
void act_prepare_cols(Act& a, const float* x, int64_t ldx, const WFmt* fmts, int n, int m0, int m1, int64_t c0, int64_t c1,
                      int total_m);
// Rows [m0, m1) for every format of a list: the bytes of one act_prepare per format, each representation made once
// (a list of several formats on the large-M path otherwise converts the bf16 rows once per format).
void act_prepare_set(Act& a, const float* x, int64_t ldx, const WFmt* fmts, int n, int m0, int m1, int total_m);
// Which representation a format consumes
enum class ActKind { I8 = 0, BF16 = 1, F32 = 2, I16 = 3 };
// Kernel thresholds: process-wide row counts that pick a kernel. Each choice below is the default of a tuned machine;
// tests change them (set_amx_min_m, or the variables directly) to force one path. Set them while no forward runs.
//
// Minimum token count for which gemv() switches to the AMX-BF16 GEMM (if available, bf16 acts are prepared and
// a.large is set — prefill only, see kDecodeMaxT). Default 8. The large-M GEMM rounds differently from the GEMVs:
// set_amx_min_m(1000000) keeps every prefill chunk on the GEMVs (the exactness tests' setting: a row's result then
// does not depend on its chunk's size).
extern int g_amx_min_m;
void set_amx_min_m(int rows);
// fp8 (E8S) decode GEMVs take the AMX kernel from this many rows per call (default 2; 0 = never): the AVX-512 kernel
// below it and the AMX kernel give the same bits (gemv_avx512.cpp), so the choice is cost only — and the cost includes
// the turbo licence: one-row calls stay off AMX so a plain decode step runs none.
extern int g_e8_amx_min_m;
// F4 / F4I GEMVs take the AMX-INT8 kernel (gemm_f4_amx.cpp) from this many rows per call (default 5; 0 = never).
// Integer block sums and the same float epilogue: the same bits as the AVX-512 kernels, so the choice is cost only and
// a token's result does not depend on its step's row count (kDecodeMaxT).
extern int g_f4_amx_min_m;
// gemv() of an F4I matrix over M rows reads the Act's scale tables (Act::f4t; the AVX-512 kernel — the AMX one takes
// the block scales). Advisory: a kernel that finds no tables makes them, so a wrong answer costs time, not bits.
bool gemv_wants_f4t(WFmt fmt, int M);
// F4 / F4I over any number of rows on AMX-INT8 (gemm_f4_amx.cpp): one tile product per (16 rows, 32-K block, panel),
// the weights looked up once per chunk for all rows. The GEMVs' arithmetic and bits: decode and verify steps of 5
// or more rows and prefill experts alike (models/moe_cpu). Reads the Act's int8 rows and block scales (not the F4I
// tables); rows [0, a.M), panels [p0, p1), chunks [c0, c1) (c1 < 0: all). Needs amx_int8_available().
void gemm_f4_amx(const PackedMat& W, const Act& a, float* y, int64_t ldy, int p0, int p1, bool accumulate, int c0 = 0,
                 int c1 = -1);
// The GGUF panel formats (gemv_gguf.cpp; gguf_quants.h): the i-quants on int8 activations — the AVX-512 kernels
// below g_iq_amx_min_m rows per call for IQ2XXS (one more for IQ1S, 7 for the others), gemm_iq_amx from there, the
// same bits; Q5K / Q6K / Q8B on the Act's int16 rows when it has them (g_q8_hp), else its int8 rows; Q2K int8 rows.
void gemv_gguf(const PackedMat& W, const Act& a, float* y, int64_t ldy, int p0, int p1, bool accumulate, int c0, int c1);
extern int g_iq_amx_min_m;
bool gemv_iq_amx_rows(WFmt fmt, int M);
// The i-quants over any number of rows on AMX-INT8 (gemm_gguf_amx.cpp): the weights looked up once per chunk for all
// rows, one tile product per (16 rows, scale group, panel). Rows [0, a.M), panels [p0, p1), chunks [c0, c1). Needs
// amx_int8_available().
void gemm_iq_amx(const PackedMat& W, const Act& a, float* y, int64_t ldy, int p0, int p1, bool accumulate, int c0, int c1);
// The i-quants over bf16 activation rows on AMX-BF16 (gemm_iq_bf16_amx.cpp): h[M][Kp] (Kp >= W.Kp, zero past K), all
// chunks of panels [p0, p1). The file's weights rounded to bf16, fp32 sums kept in the tiles over the whole K range:
// other rounding than the int8 kernels, the same bits for a row whatever the call's row count. Needs amx_available().
void gemm_iq_bf16(const PackedMat& W, const uint16_t* h, int64_t Kp, int M, float* y, int64_t ldy, int p0, int p1, bool accumulate);
// gemm_iq_bf16 of W1 into y1, then of W3 into y3, on the same rows (an expert's gate and up): the rows are transposed
// for the tiles once when the two formats allow it. The same sums as the two calls.
void gemm_iq_bf16_pair(const PackedMat& W1, const PackedMat& W3, const uint16_t* h, int64_t Kp, int M, float* y1, float* y3,
                       int64_t ldy, int p0, int p1);
// The same with row i at rows[i] (each row >= width words, zero past K: a gather's rows read where they are)
void gemm_iq_bf16_pair_rows(const PackedMat& W1, const PackedMat& W3, const uint16_t* const* rows, int64_t width, int M, float* y1,
                            float* y3, int64_t ldy, int p0, int p1);
// lookups per panel of a gemm_iq_bf16 call of M rows over K = Kp (rows past 64 multiply by the images of the first 64)
int gemm_iq_bf16_lookups(int64_t Kp, int M);
// gemv(W1, a, y1) and gemv(W3, a, y3) over panels [p0, p1) (the pair entry of the kernels that have one)
void gemv_pair(const PackedMat& W1, const PackedMat& W3, const Act& a, float* y1, float* y3, int64_t ldy, int p0, int p1);
// an Act with `large` set (a prefill chunk's rows) and bf16 rows takes it from this many rows per call
bool gemv_iq_bf16_rows(WFmt fmt, int M);
// the bf16 weights that kernel multiplies by: panel p as out[16][W.Kp] (tests)
void gemm_iq_bf16_image(const PackedMat& W, int p, uint16_t* out);
// total_m rows take the large-M path (act_prepare sets a.large; gemv of the whole Act, full K → gemm_large_m on bf16)
bool act_large_m(int total_m);
ActKind act_kind(WFmt f);
extern bool g_q8_hp;  // Q5K / Q6K / Q8B weights use int16 activations (~fp32 accuracy); false: int8 activations
// An Act bound with int16 rows gets int8 rows too (set before the buffers are bound): for a caller that turns g_q8_hp
// off around passes whose result may be coarser (a drafter's) and back on after them
extern bool g_act_i8_beside_i16;
// Copy token `row` of src into token i of dst for every representation set in `kinds` (bitmask of ActKind).
void act_copy_row(Act& dst, int i, const Act& src, int row, unsigned kinds);

// y[m][row] (= or +=) W[row,:] · x[m,:]   for rows in panels [p0, p1).
// ldy: stride between tokens in y. accumulate: add to y instead of overwriting.
// c0/c1: K-chunk range (128-wide) for split-K partial products (default: all).
void gemv(const PackedMat& W, const Act& a, float* y, int64_t ldy, int p0, int p1, bool accumulate = false, int c0 = 0,
          int c1 = -1);
// View of tokens [m0, m0+cnt) of an Act (inline: the kernels take a view per row group of every call).
inline Act act_rows(const Act& a, int m0, int cnt) {
  const int64_t r = (int64_t)m0 * a.Kp, rb = (int64_t)m0 * (a.Kp / 32);
  Act s = a;
  s.M = cnt;
  s.q = a.q ? a.q + r : nullptr;
  s.s = a.s ? a.s + rb : nullptr;
  s.bsum = a.bsum ? a.bsum + rb : nullptr;
  // F4I tables: the view's rows that have storage; it carries tables only if all of them do
  s.f4t_rows = std::max(0, std::min(cnt, a.f4t_rows - m0));
  s.f4t = a.f4t && m0 + cnt <= a.f4t_rows ? a.f4t + rb * 16 : nullptr;
  s.f4t_buf = a.f4t_buf && s.f4t_rows > 0 ? a.f4t_buf + rb * 16 : nullptr;
  s.h = a.h ? a.h + r : nullptr;
  s.f = a.f ? a.f + r : nullptr;
  s.q16 = a.q16 ? a.q16 + r : nullptr;
  s.s16 = a.s16 ? a.s16 + rb : nullptr;
  s.b16 = a.b16 ? a.b16 + rb : nullptr;
  s.qu = a.qu ? a.qu + r : nullptr;
  return s;
}
// rows per call from which gemv() takes the large-M GEMM for an Act with `large` set (g_amx_min_m)
int act_large_min_m();

// Scalar reference (for tests): uses unpack_to_f32 + the same activation representation.
void gemv_ref(const PackedMat& W, const Act& a, float* y, int64_t ldy);

}  // namespace xeno
