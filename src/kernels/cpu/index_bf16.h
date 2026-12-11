// DeepSeek-V4.1 lightning indexer on the AMX-BF16 brgemm (brgemm.h).
// Indexer queries and keys are e2m1 values with power-of-two scales per 32 → exact in bf16, so the head scores
// S = Q·Kᵀ are one bf16 GEMM with fp32 accumulation per (token block × 64-entry key block); the epilogue applies
// relu and the per-token head weights: score[t][j] = Σ_h w[t][h] · relu(S[t·H + h][j]).
#pragma once
#include <cstdint>

namespace xeno {

constexpr int kIdxKeyBlk = 64;                                  // entries per packed key block (4 groups of 16)
constexpr int kIdxKeyBlkElems = 128 * kIdxKeyBlk;               // bf16 elements per packed block (index_dim = 128)

// AMX brgemm available.
bool idx_bf16_enabled();
// Pack key groups [g0, g0 + 4·nblk) of the grouped indexer cache (ops.h layout) into nblk pack32 blocks
// ([64 dim pairs][64 entries][2] bf16); groups ≥ g_end are zero.
void idx_pack_keys_bf16(const uint8_t* groups, int g0, int g_end, int nblk, uint16_t* out);
// Block-sparse scoring (DSV4.1's candidate-masked index sources): the span of ng consecutive 16-key groups
// g … g + ng − 1 (1 ≤ ng ≤ 4) as one pack32 block ([64 dim pairs][16·ng entries][2] bf16; ng = 4:
// idx_pack_keys_bf16's layout), and the scores of one token's heads against it (M = heads, N = 16·ng; out[j] as
// idx_scores_bf16's, j < 16·ng; ng = 4 is idx_scores_bf16 itself). Every C element is the same tile accumulation over
// K whatever N is, so the scores equal the 64-key call's — idx_bf16_span_check verifies that on the running CPU
// (every span against the 64-key call on random fp4 keys; false also when a shape is unavailable).
void idx_pack_span_bf16(const uint8_t* groups, int g, int ng, uint16_t* out);
bool idx_scores_bf16_span(const uint16_t* A, int heads, const uint16_t* kspan, int ng, const float* w, float* out,
                          float* cbuf);
bool idx_bf16_span_check();
// rows × 128 fp32 query values (fp4·2^e, already quantised) → bf16 rows (exact)
void idx_queries_bf16(const float* q, int rows, uint16_t* out);
// Scores of tb tokens (A: [tb·heads][128] bf16 rows) against one packed key block:
//   out[t·ldo + j] = Σ_h w[t·heads + h] · relu(Σ_d A[t·heads + h][d] · K[j][d]),  j < 64.
// cbuf: scratch of tb·heads·64 floats. Returns false if the brgemm kernel is unavailable.
bool idx_scores_bf16(const uint16_t* A, int tb, int heads, const uint16_t* kblk, const float* w, float* out, int64_t ldo,
                     float* cbuf);

}  // namespace xeno
