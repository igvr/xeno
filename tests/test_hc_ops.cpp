// The AVX-512 kernels of kernels/cpu/hc_ops.h and the vector quant-sims of ops.h against their scalar definitions,
// bit for bit. The scalar references here round every product on its own (a volatile temporary: this TU is compiled
// with the default -ffp-contract=fast, which would otherwise be free to fuse them).
//   build/tests/test_hc_ops [exhaustive]      ends with "HC OPS OK" (exhaustive: expf8 against libm on every float
//                                             with |x| <= 92, about a minute)
#include <fmt/format.h>

#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include "core/check.h"
#include "core/common.h"
#include "kernels/cpu/hc_ops.h"
#include "kernels/cpu/ops.h"
#include "kernels/cpu/swiglu.h"

using namespace xeno;

static inline float mulr(float a, float b) {
  volatile float p = a * b;  // rounded product, never fused into the add that follows
  return p;
}

static void ref_post(float* xh, int64_t D, int H, const float* post, const float* comb, const float* out,
                     const float* out2, int d0, int d1) {
  for (int d = d0; d < d1; ++d) {
    float x[16], r[16];
    for (int j = 0; j < H; ++j) x[j] = xh[j * D + d];
    const float o = out[d] + (out2 ? out2[d] : 0.f);
    for (int k = 0; k < H; ++k) {
      float v = mulr(post[k], o);
      for (int j = 0; j < H; ++j) v += mulr(comb[j * H + k], x[j]);
      r[k] = v;
    }
    for (int k = 0; k < H; ++k) xh[k * D + d] = r[k];
  }
}
static void ref_premix(const float* xh, int64_t D, int H, const float* pre, float* y, int d0, int d1) {
  for (int d = d0; d < d1; ++d) {
    float v = 0;
    for (int h = 0; h < H; ++h) v += mulr(pre[h], xh[h * D + d]);
    y[d] = v;
  }
}
static void ref_sinkhorn(float* comb, int H, int iters, float eps) {
  auto colnorm = [&] {
    for (int k = 0; k < H; ++k) {
      float cs = 0;
      for (int j = 0; j < H; ++j) cs += comb[j * H + k];
      for (int j = 0; j < H; ++j) comb[j * H + k] /= (cs + eps);
    }
  };
  auto rownorm = [&] {
    for (int j = 0; j < H; ++j) {
      float rsum = 0;
      for (int k = 0; k < H; ++k) rsum += comb[j * H + k];
      for (int k = 0; k < H; ++k) comb[j * H + k] /= (rsum + eps);
    }
  };
  colnorm();
  for (int it = 0; it < iters - 1; ++it) {
    rownorm();
    colnorm();
  }
}

static long g_cmp = 0;
static void same(const float* a, const float* b, size_t n, const char* what, int cse) {
  g_cmp += (long)n;
  if (!memcmp(a, b, n * 4)) return;
  for (size_t i = 0; i < n; ++i) {
    uint32_t ua, ub;
    memcpy(&ua, a + i, 4);
    memcpy(&ub, b + i, 4);
    XENO_CHECK(ua == ub, "{} case {}: element {} differs: {:.9g} ({:08x}) vs reference {:.9g} ({:08x})", what, cse, i,
               a[i], ua, b[i], ub);
  }
}

int main(int argc, char** argv) {
  const bool exhaustive = argc > 1 && !strcmp(argv[1], "exhaustive");  // expf8 on every float of its main path
  std::mt19937 rng(11);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::uniform_real_distribution<float> ud(0.f, 1.f);
  const float qnan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();

  // ---- hc_post_dims / hc_premix_dims: 4 streams (the vector path) and 3 (the scalar fallback), ragged ranges
  for (int cse = 0; cse < 400; ++cse) {
    const int H = cse % 5 == 4 ? 3 : 4, D = 64 * (1 + (int)(rng() % 12));
    std::vector<float> xh((size_t)H * D), out(D), out2(D), post(H), comb(H * H), pre(H);
    const float amp = std::exp(nd(rng) * 3.f);
    for (auto& v : xh) v = nd(rng) * amp;
    for (auto& v : out) v = nd(rng) * amp;
    for (auto& v : out2) v = nd(rng) * amp;
    for (auto& v : post) v = 2.f * ud(rng);
    for (auto& v : comb) v = ud(rng);
    for (auto& v : pre) v = ud(rng);
    if (cse % 7 == 0) {  // zeros of both signs and exact cancellations
      for (int d = 0; d < D; d += 3) out[d] = -0.f;
      for (int d = 1; d < D; d += 5) xh[d] = xh[D + d] = -0.f;
      comb[1] = -comb[0];
      xh[2 * D + 7] = xh[3 % H * D + 7];
    }
    int d0 = (int)(rng() % D), d1 = d0 + (int)(rng() % (D - d0 + 1));
    if (cse % 3 == 0) {
      d0 = 64 * (d0 / 64);
      d1 = std::min(D, 64 * ((d1 + 63) / 64));
    }  // the engine's block-aligned runs
    const float* o2 = cse % 2 ? out2.data() : nullptr;
    std::vector<float> a = xh, b = xh, ya(D, 3.f), yb(D, 3.f);
    hc_premix_dims(xh.data(), D, H, pre.data(), ya.data(), d0, d1);
    ref_premix(xh.data(), D, H, pre.data(), yb.data(), d0, d1);
    same(ya.data(), yb.data(), D, "hc_premix_dims", cse);
    {                                             // the whole row with its sum of squares, against the two calls
      const int Dr = D - (cse % 4 == 1 ? 5 : 0);  // (a row of no multiple of 16 too)
      std::vector<float> yr(D, 3.f), yq(D, 3.f);
      ref_premix(xh.data(), Dr, H, pre.data(), yr.data(), 0, Dr);
      const float sr = sum_sq(yr.data(), Dr), sq = hc_premix_sum_sq(xh.data(), Dr, H, pre.data(), yq.data());
      same(yq.data(), yr.data(), D, "hc_premix_sum_sq (y)", cse);
      same(&sq, &sr, 1, "hc_premix_sum_sq", cse);
    }
    hc_post_dims(a.data(), D, H, post.data(), comb.data(), out.data(), o2, d0, d1);
    ref_post(b.data(), D, H, post.data(), comb.data(), out.data(), o2, d0, d1);
    same(a.data(), b.data(), (size_t)H * D, "hc_post_dims", cse);
    // the fused update + pre-mix, and its peek (y alone, the streams untouched)
    std::vector<float> f = xh, yf(D, 3.f), yg(D, 3.f), yp(D, 3.f);
    hc_post_premix_dims(f.data(), D, H, post.data(), comb.data(), out.data(), o2, pre.data(), yf.data(), d0, d1);
    ref_premix(b.data(), D, H, pre.data(), yg.data(), d0, d1);
    same(f.data(), b.data(), (size_t)H * D, "hc_post_premix_dims (streams)", cse);
    same(yf.data(), yg.data(), D, "hc_post_premix_dims (y)", cse);
    hc_post_premix_peek_dims(xh.data(), D, H, post.data(), comb.data(), out.data(), o2, pre.data(), yp.data(), d0, d1);
    same(yp.data(), yf.data(), D, "hc_post_premix_peek_dims", cse);
  }

  // ---- hc_sinkhorn: H = 4 (xmm) and others, the model's 20 iterations and odd counts, the model's eps and larger
  for (int cse = 0; cse < 2000; ++cse) {
    const int H = cse % 4 == 3 ? 2 + (int)(rng() % 5) : 4, iters = cse % 9 == 0 ? 1 + (int)(rng() % 7) : 20;
    const float eps = cse % 2 ? 1e-6f : 1e-3f;
    std::vector<float> m(H * H);
    for (auto& v : m) v = std::exp(nd(rng) * (cse % 5 == 0 ? 6.f : 1.f)) + eps;  // softmax rows + eps: positive
    if (cse % 11 == 0) m[rng() % m.size()] = eps;
    std::vector<float> a = m, b = m;
    hc_sinkhorn(a.data(), H, iters, eps);
    ref_sinkhorn(b.data(), H, iters, eps);
    same(a.data(), b.data(), m.size(), "hc_sinkhorn", cse);
  }

  // ---- fp8_quant_sim / fp4_quant_sim against the scalar definitions
  const float special[] = {
      0.f,      -0.f,  qnan, -qnan, inf,     -inf,    1e-4f,    -1e-4f,         448.f,  -448.f,    1e-30f,
      -1e-38f,  1e30f, 6.f,  -6.f,  0x1p-6f, 0x1p-9f, 0x1p-10f, 3.f * 0x1p-10f, 0.25f,  0.75f,     1.25f,
      1.75f,    2.5f,  3.5f, 5.f,   5.5f,    1.0625f, 1.1875f,  1.9375f,        447.9f, 0x1p-126f, 6.f * 0x1p-126f,
      0x1p-140f};
  const int ns = (int)(sizeof(special) / sizeof(special[0]));
  for (int cse = 0; cse < 6000; ++cse) {
    const int block = 16 << (rng() % 4), n = block * (1 + (int)(rng() % 6));
    std::vector<float> x(n);
    const float amp = std::exp(nd(rng) * (cse % 4 == 0 ? 12.f : 2.f));
    for (auto& v : x) v = nd(rng) * amp;
    if (cse % 3 == 0)  // exact grid points and rounding ties of both formats, under the block's power-of-two scale
      for (int i = 0; i < n; i += 2) {
        const float g = (float)(rng() % 64) * 0.125f + (rng() % 2 ? 0.0625f : 0.f);
        x[i] = std::ldexp(rng() % 2 ? g : -g, (int)(rng() % 9) - 4);
      }
    if (cse % 5 == 0)
      for (int k = 0; k < 4; ++k) x[rng() % n] = special[rng() % ns];
    if (cse % 17 == 0)
      for (int i = 0; i < block; ++i)
        x[i] = special[rng() % ns] * (cse % 34 ? 1.f : 0.f);  // a block of specials / zeros
    std::vector<float> a = x, b = x;
    fp8_quant_sim(a.data(), n, block);
    fp8_quant_sim_ref(b.data(), n, block);
    same(a.data(), b.data(), n, "fp8_quant_sim", cse);
    if (cse % 5 && cse % 17) {
      // finite blocks: a quant-simmed block is a fixed point of the function and exact as bf16 - rows that arrive
      // quant-simmed as bf16 (the GPU's o rows, model/dsv4_gpu_attn.cpp o_cpu_part) need no second pass
      b = a;
      fp8_quant_sim(b.data(), n, block);
      same(b.data(), a.data(), n, "fp8_quant_sim twice", cse);
      for (float v : a) {
        uint32_t u;
        memcpy(&u, &v, 4);
        XENO_CHECK(!(u & 0xffff), "fp8_quant_sim: {:a} is not a bf16 value (case {})", v, cse);
      }
    }
    a = x;
    b = x;
    fp4_quant_sim(a.data(), n, block);
    fp4_quant_sim_ref(b.data(), n, block);
    same(a.data(), b.data(), n, "fp4_quant_sim", cse);
  }
  // sizes the vector path does not take (ragged tail, block not a multiple of 16): the definition itself
  for (int cse = 0; cse < 50; ++cse) {
    const int block = 8 + (int)(rng() % 40), n = 1 + (int)(rng() % 200);
    std::vector<float> x(n);
    for (auto& v : x) v = nd(rng);
    std::vector<float> a = x, b = x;
    fp8_quant_sim(a.data(), n, block);
    fp8_quant_sim_ref(b.data(), n, block);
    same(a.data(), b.data(), n, "fp8_quant_sim (ragged)", cse);
    a = x;
    b = x;
    fp4_quant_sim(a.data(), n, block);
    fp4_quant_sim_ref(b.data(), n, block);
    same(a.data(), b.data(), n, "fp4_quant_sim (ragged)", cse);
  }
  // ---- expf8 against libm's expf (swiglu.h): every float of a stride over the main path, the edges of its range
  // checks, specials. Equality is what makes the vector SwiGLU the scalar one's bits; it holds for glibc's expf as
  // built for x86-64 with FMA (2.28 .. 2.44 at least) — another libm fails here and the kernel defines the result.
  {
    std::vector<float> x, y;
    long bad = 0;
    auto run = [&] {
      y.resize(x.size());
      expf_rows(x.data(), (int)x.size(), y.data());
      for (size_t i = 0; i < x.size(); ++i) {
        const float r = std::exp(x[i]);
        if (memcmp(&r, &y[i], 4) && !(std::isnan(r) && std::isnan(y[i]))) {
          if (bad++ < 5) fmt::print("expf8({:.9g}) = {:.9g}, libm {:.9g}\n", x[i], y[i], r);
        }
      }
      g_cmp += (long)x.size();
      x.clear();
    };
    for (uint32_t u = 0; u < 0x42b80000u; u += exhaustive ? 1 : 37) {  // |x| from 0 up to 92: both signs
      float f;
      memcpy(&f, &u, 4);
      x.push_back(f);
      x.push_back(-f);
      if (x.size() >= (1u << 22)) run();
    }
    for (float e : {88.f, 88.72283f, 88.7229f, -103.2f, -103.28f, -103.97f, -104.f, -150.f, 1e30f, -1e30f, 0.f, -0.f,
                    inf, -inf, qnan, -qnan, 0x1p-126f, 0x1p-149f, -0x1p-149f})
      for (int d = -3; d <= 3; ++d) {
        float f = e;
        for (int i = 0; i < std::abs(d); ++i) f = std::nextafter(f, d < 0 ? -inf : inf);
        x.push_back(f);
      }
    for (int i = 0; i < 4000000; ++i) {  // any bit pattern
      uint32_t u = rng();
      float f;
      memcpy(&f, &u, 4);
      x.push_back(f);
    }
    run();
    XENO_CHECK(bad == 0,
               "expf8 differs from this libm's expf on {} inputs (swiglu.h: the kernel is glibc's x86-64 FMA "
               "evaluation)",
               bad);
  }
  // ---- swiglu_row against the scalar definition: gates over the silu range and far outside, with and without limit
  for (int cse = 0; cse < 20000; ++cse) {
    const int n = 1 + (int)(rng() % 200);
    std::vector<float> g(n), u(n), a(n, 7.f), b(n, 7.f);
    const float amp = std::exp(nd(rng) * 2.f);
    for (auto& v : g) v = nd(rng) * amp;
    for (auto& v : u) v = nd(rng) * amp;
    if (cse % 5 == 0)
      for (int k = 0; k < 3; ++k) {
        g[rng() % n] = special[rng() % ns] * (rng() % 2 ? 1.f : -200.f);
        u[rng() % n] = special[rng() % ns];
      }
    const float lim = cse % 3 == 0   ? 0.f
                      : cse % 3 == 1 ? 10.f
                                     : 0.5f + 4.f * ud(rng),
                wt = cse % 2 ? 1.f : ud(rng) * 1.5f;
    swiglu_row(g.data(), u.data(), n, lim, wt, a.data());
    swiglu_row_ref(g.data(), u.data(), n, lim, wt, b.data());
    for (int i = 0; i < n; ++i)  // NaN results: the same lanes, payloads aside
      if (std::isnan(a[i]) && std::isnan(b[i])) a[i] = b[i];
    same(a.data(), b.data(), n, "swiglu_row", cse);
  }
  fmt::print("HC OPS OK ({} values compared bit for bit)\n", g_cmp);
  return 0;
}
