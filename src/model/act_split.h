// Activation preparation split over a node's threads by (token, 128-column chunk) items instead of by tokens: a decode
// step (T = 1) otherwise prepares its row on one thread per node while the others wait at the next barrier. Every
// 32-column block is prepared on its own (act_prepare_cols), so the split does not change a byte; prefill chunks
// (T >> threads) degenerate to the token split with a shared row at each boundary.
#pragma once
#include <algorithm>
#include <cstdint>

#include "kernels/cpu/gemv.h"

namespace xeno {

constexpr int64_t kPrepCols = 128;

inline int prep_items(int T, int64_t K) { return T * (int)((K + kPrepCols - 1) / kPrepCols); }

// f(t, c0, c1) for items [b, e) of T × ceil(K / 128) (token-major), a token's consecutive chunks merged into one call
template <class F> inline void for_item_cols(int b, int e, int64_t K, F&& f) {
  const int nc = (int)((K + kPrepCols - 1) / kPrepCols);
  for (int i = b; i < e;) {
    const int t = i / nc, c = i % nc, n = std::min(e - i, nc - c);
    f(t, (int64_t)c * kPrepCols, std::min<int64_t>((int64_t)(c + n) * kPrepCols, K));
    i += n;
  }
}

}  // namespace xeno
