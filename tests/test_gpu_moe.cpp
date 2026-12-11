// GPU MoE experts against a CPU double-precision reference (F4 routed experts + an E8S shared expert): one-submit and
// two-part steps, registered input rows, streamed panels, prefill mixes, bit-identity of a token's rows with its
// one-token decode step; plus decode / prefill timing.
//   build/tests/test_gpu_moe [layers = 4] [iters = 200] [gguf]      ends with "ALL OK" (or "skipped" without a device)
// gguf: GGUF experts (GpuMoe::Config::gguf: ggml's rows, llama.cpp's kernels) at DeepSeek-V4.1-Flash's sizes, random
// blocks of IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ1_S / Q2_K / Q6_K / Q8_0 routed experts and a Q5_K shared one; the
// reference rounds the activations as llama.cpp's quantize_q8_1 does.
#include <fmt/format.h>
#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "core/check.h"
#include "core/common.h"
#include "io/gguf.h"
#include "kernels/cpu/formats.h"
#include "kernels/cpu/gguf_quants.h"
#include "kernels/cuda/gpu_moe.h"

using namespace xeno;

struct HostExpert {
  int fmt, fmt2 = -1;
  std::vector<uint8_t> w1, w3, w2;  // packed P16 (full matrices)
  std::vector<float> d1, d3, d2;    // dense reference
};

static std::vector<uint8_t> rand_f4(std::mt19937& rng, int64_t N, int64_t K, std::vector<float>& dense) {
  std::vector<uint8_t> codes((size_t)N * K / 2), sc((size_t)N * K / 32);
  for (auto& b : codes) b = (uint8_t)rng();
  for (auto& s : sc) s = (uint8_t)(118 + rng() % 6);
  std::vector<uint8_t> out(packed_bytes(WFmt::F4, N, K));
  pack_f4(out.data(), codes.data(), sc.data(), N, K);
  PackedMat m{WFmt::F4, N, K, round_up<int64_t>(N, 16), round_up<int64_t>(K, 128), out.data(), out.size()};
  dense.resize((size_t)N * K);
  unpack_to_f32(m, dense.data());
  return out;
}

// E8S: 32x32 blocks with e8m0 scales (DSV4.1 FP8 linears / shared experts)
static std::vector<uint8_t> rand_e8s(std::mt19937& rng, int64_t N, int64_t K, std::vector<float>& dense) {
  std::vector<uint8_t> w((size_t)N * K);
  for (auto& b : w) {
    uint8_t v;
    do v = (uint8_t)rng();
    while ((v & 0x7f) == 0x7f);  // no NaN
    b = v;
  }
  std::vector<uint8_t> bs((size_t)((N + 31) / 32) * ((K + 31) / 32));
  for (auto& s : bs) s = (uint8_t)(127 - 6 - rng() % 4);
  std::vector<uint8_t> out(packed_bytes(WFmt::E8S, N, K));
  pack_e8s(out.data(), w.data(), bs.data(), N, K, 32, 32);
  PackedMat m{WFmt::E8S, N, K, round_up<int64_t>(N, 16), round_up<int64_t>(K, 128), out.data(), out.size()};
  dense.resize((size_t)N * K);
  unpack_to_f32(m, dense.data());
  return out;
}

// N random rows of GGUF type `fmt` (a WFmt value): random fields, the fp16 scales set to a size that keeps the
// products moderate; dense = ggml's values
static std::vector<uint8_t> rand_gguf(std::mt19937& rng, WFmt fmt, int64_t N, int64_t K, std::vector<float>& dense) {
  const uint32_t t = wfmt_gguf_type(fmt);
  const size_t rb = gg_bytes(t, K), bb = gg_block_bytes(t);
  std::vector<uint8_t> rows(rb * N);
  for (auto& b : rows) b = (uint8_t)rng();
  auto f16 = [](float v) { return (uint16_t)_cvtss_sh(v, 0); };
  for (size_t o = 0; o < rows.size(); o += bb) {
    uint16_t* h = reinterpret_cast<uint16_t*>(rows.data() + o);
    const float u = 0.5f + (rng() % 1000) / 1000.f;
    if (fmt == WFmt::Q5K)
      h[0] = f16(4e-4f * u), h[1] = f16(2e-4f * u);
    else if (fmt == WFmt::Q8B)
      h[0] = f16(2e-4f * u);
    else if (fmt == WFmt::Q2K)
      h[40] = f16(4e-4f * u), h[41] = f16(2e-4f * u);  // d, dmin at byte 80
    else if (fmt == WFmt::Q6K)
      h[104] = f16(1e-5f * u);  // d at byte 208
    else if (fmt == WFmt::IQ1S)
      h[0] = f16(1e-3f * u);
    else
      h[0] = f16(2e-4f * u);
  }
  dense.resize((size_t)N * K);
  for (int64_t r = 0; r < N; ++r) gguf_dequant_row(t, rows.data() + rb * r, K, dense.data() + (size_t)r * K);
  return rows;
}
// llama.cpp's quantize_q8_1 of one row: per 32 values d = amax / 127, q = roundf(x / d); the values q · d
static void q8_1_round(const float* x, int K, double* out) {
  for (int b = 0; b < K; b += 32) {
    float am = 0.f;
    for (int i = 0; i < 32; ++i) am = std::max(am, std::fabs(x[b + i]));
    const float d = am / 127.0f;
    for (int i = 0; i < 32; ++i) out[b + i] = am == 0.f ? 0.0 : (double)(int8_t)std::roundf(x[b + i] / d) * d;
  }
}

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);
  if (!GpuMoe::available()) {
    fmt::print("no CUDA device — skipped\n");
    return 0;
  }
  const bool gguf = argc > 3 && !strcmp(argv[3], "gguf");
  const int dim = gguf ? 5120 : 4096, inter = gguf ? 2304 : 2048,
            E = 8;  // E routed slots per layer in the test + shared slot E
  const float L = 10.f;
  int layers = argc > 1 ? atoi(argv[1]) : 4, iters = argc > 2 ? atoi(argv[2]) : 200;
  std::mt19937 rng(42);
  GpuMoe::Config cfg;
  cfg.n_layers = layers;
  cfg.n_slots = E + 1;
  cfg.dim = dim;
  cfg.inter = inter;
  cfg.swiglu_limit = L;
  cfg.max_tokens = gguf ? 1024 : 512;
  cfg.gguf = gguf;
  GpuMoe g(cfg);
  fmt::print("device: {}\n", g.device_name());
  // reference experts for layer 0 (dense kept), other layers share packed data of layer 0 (timing only)
  std::vector<HostExpert> ex(E + 1);
  for (int e = 0; e <= E; ++e) {
    HostExpert& h = ex[e];
    if (gguf) {  // (w1 / w3, w2): the three IQ2 types, IQ2_XXS with an IQ3_XXS w2, IQ1_S with a Q2_K / Q6_K w2, Q8_0;
                 // Q5_K shared
      static const WFmt f13[8] = {WFmt::IQ2XXS, WFmt::IQ2XS, WFmt::IQ2S, WFmt::IQ2XXS,
                                  WFmt::IQ1S,   WFmt::IQ1S,  WFmt::Q8B,  WFmt::IQ2XXS};
      static const WFmt f2[8] = {WFmt::IQ2XXS, WFmt::IQ2XS, WFmt::IQ2S, WFmt::IQ3XXS,
                                 WFmt::Q2K,    WFmt::Q6K,   WFmt::Q8B,  WFmt::IQ2S};
      const WFmt a = e < E ? f13[e] : WFmt::Q5K, b = e < E ? f2[e] : WFmt::Q5K;
      h.fmt = (int)a, h.fmt2 = (int)b;
      h.w1 = rand_gguf(rng, a, inter, dim, h.d1);
      h.w3 = rand_gguf(rng, a, inter, dim, h.d3);
      h.w2 = rand_gguf(rng, b, dim, inter, h.d2);
      continue;
    }
    h.fmt = (int)(e == E || e == 5 ? WFmt::E8S : WFmt::F4);  // the shared expert and one routed one FP8
    if (h.fmt == (int)WFmt::E8S) {
      h.w1 = rand_e8s(rng, inter, dim, h.d1);
      h.w3 = rand_e8s(rng, inter, dim, h.d3);
      h.w2 = rand_e8s(rng, dim, inter, h.d2);
    } else {
      h.w1 = rand_f4(rng, inter, dim, h.d1);
      h.w3 = rand_f4(rng, inter, dim, h.d3);
      h.w2 = rand_f4(rng, dim, inter, h.d2);
    }
  }
  for (int l = 0; l < layers; ++l)
    for (int e = 0; e <= E; ++e)
      XENO_CHECK(g.add_expert(l, e, ex[e].fmt, ex[e].w1.data(), ex[e].w3.data(), ex[e].w2.data(), ex[e].fmt2),
                 "upload");
  fmt::print("uploaded {:.2f} GB\n", g.device_bytes() / 1e9);
  // ---- correctness: each token 3 routed experts + shared. An expert with >= big_tok (32) assignments in a submit
  // takes the tensor-core path (bf16 activations and h): checked against a reference with the same roundings (and
  // loosely against the exact one); the rest must match the exact reference (fp32 kernels).
  std::normal_distribution<float> nd(0.f, 1.f);
  bool ok = true;
  const int big_tok = GpuMoe::kBigTok;
  auto r16 = [](double v) { return (double)bf16_to_f32(f32_to_bf16((float)v)); };
  for (int T : {1, 3, 6, 8, 20, 37, 64, 200}) {
    std::vector<float> x((size_t)T * dim);
    for (auto& v : x) v = nd(rng) * 0.5f;
    std::vector<int32_t> tok, slot;
    std::vector<float> wt;
    for (int t = 0; t < T; ++t) {
      std::vector<int> pick;
      while ((int)pick.size() < 3) {
        int e = rng() % E;
        if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e);
      }
      for (int e : pick) {
        tok.push_back(t);
        slot.push_back(e);
        wt.push_back(0.2f + 0.1f * (rng() % 5));
      }
      tok.push_back(t);
      slot.push_back(E);
      wt.push_back(1.f);
    }
    g.submit(0, x.data(), T, tok.data(), slot.data(), wt.data(), (int)tok.size());
    const float* y = g.wait();
    std::vector<int> cnt(E + 1, 0);
    for (int sl : slot) cnt[sl]++;
    const bool any_big =
        T > GpuMoe::kMaxTok && big_tok > 0 && std::any_of(cnt.begin(), cnt.end(), [&](int k) { return k >= big_tok; });
    // rows checked: all for small T, else the first and last 12 tokens (keeps the fp64 reference cheap)
    std::vector<char> check(T, T <= 40);
    for (int t = 0; t < std::min(T, 12); ++t) check[t] = check[T - 1 - t] = 1;
    std::vector<double> yr((size_t)T * dim, 0.0), yb((size_t)T * dim, 0.0);  // exact / with the big path's roundings
    for (size_t i = 0; i < tok.size(); ++i) {
      if (!check[tok[i]]) continue;
      const HostExpert& h = ex[slot[i]];
      const bool big = T > GpuMoe::kMaxTok && big_tok > 0 && cnt[slot[i]] >= big_tok;
      const float* xt = x.data() + (size_t)tok[i] * dim;
      // gguf: the GEMV path's reference (pass 1 for every expert) rounds x and h as quantize_q8_1
      const bool q8 = gguf && !big;
      std::vector<double> xq8(dim);
      if (q8) q8_1_round(xt, dim, xq8.data());
      for (int pass = 0; pass < (big || q8 ? 2 : 1); ++pass) {
        const bool emu = pass == 1 && big, qe = pass == 1 && q8;
        auto w = [&](const std::vector<float>& d, size_t j) { return emu ? r16(d[j]) : (double)d[j]; };
        std::vector<double> hv(inter);
        for (int r = 0; r < inter; ++r) {
          double gs = 0, us = 0;
          for (int k = 0; k < dim; ++k) {
            const double xv = emu ? r16(xt[k]) : qe ? xq8[k] : (double)xt[k];
            gs += w(h.d1, (size_t)r * dim + k) * xv;
            us += w(h.d3, (size_t)r * dim + k) * xv;
          }
          us = std::clamp(us, (double)-L, (double)L);
          gs = std::min(gs, (double)L);
          hv[r] = gs / (1 + std::exp(-gs)) * us * wt[i];
          if (emu) hv[r] = r16(hv[r]);
        }
        if (qe) {
          std::vector<float> hf(hv.begin(), hv.end());
          q8_1_round(hf.data(), inter, hv.data());
        }
        std::vector<double>& out = emu || qe ? yb : yr;
        for (int d = 0; d < dim; ++d) {
          double sum = 0;
          for (int r = 0; r < inter; ++r) sum += w(h.d2, (size_t)d * inter + r) * hv[r];
          out[(size_t)tok[i] * dim + d] += sum;
          if (!big && !q8) yb[(size_t)tok[i] * dim + d] += sum;  // small experts: exact in both references
        }
      }
    }
    auto rel = [&](const std::vector<double>& ref, double& maxe) {
      double num = 0, den = 0;
      maxe = 0;
      for (int t = 0; t < T; ++t) {
        if (!check[t]) continue;
        for (int d = 0; d < dim; ++d) {
          const size_t i = (size_t)t * dim + d;
          const double e = y[i] - ref[i];
          num += e * e;
          den += ref[i] * ref[i];
          maxe = std::max(maxe, std::fabs(e));
        }
      }
      return std::sqrt(num / std::max(den, 1e-30));
    };
    double me = 0, mb = 0;
    const double re = rel(yr, me), rb = rel(yb, mb);
    if (gguf) {
      fmt::print(
          "T={} assignments={}{}: rel err {:.3e} vs the reference with the kernels' roundings (q8_1 activations{}), "
          "{:.3e} vs exact\n",
          T, tok.size(), any_big ? " (tensor-core path for some)" : "", rb, any_big ? ", bf16" : "", re);
      ok &= rb < 2e-3 && re < 3e-2;
    } else if (any_big) {
      fmt::print(
          "T={} assignments={} (tensor-core path for experts with >= {}): rel err {:.3e} vs bf16-rounded reference, "
          "{:.3e} vs exact\n",
          T, tok.size(), big_tok, rb, re);
      ok &= rb < 1e-3 && re < 1e-2;
    } else {
      fmt::print("T={} assignments={}: rel err {:.3e} (max abs {:.3e})\n", T, tok.size(), re, me);
      ok &= re < 1e-4;
    }
  }
  // weight bytes a submit streams: w1 + w3 + w2 of every distinct slot it uses (F4 slots + the E8S ones)
  auto slot_bytes = [&](const std::vector<int32_t>& slots) {
    std::vector<char> seen(E + 1, 0);
    double b = 0;
    for (int sl : slots) {
      if (seen[sl]) continue;
      seen[sl] = 1;
      b += ex[sl].w1.size() + ex[sl].w3.size() + ex[sl].w2.size();
    }
    return b;
  };
  // x rows in registered (pinned, mapped) memory: prefill submits DMA them, decode / verify steps read them there
  std::vector<float> xreg((size_t)cfg.max_tokens * dim);
  const bool reg = g.register_input(xreg.data(), xreg.size() * 4);
  // ---- a step in two parts (submit_pre: the shared slot, then submit: the whole list) against the one submit: the
  // same bits, with 0 / 1 / 3 routed experts per token (steps of up to two token groups). The same rows from registered
  // memory (read there by the step graphs): one submit and two parts, the same bits as the copied rows.
  for (int T : {1, 2, 3, 5, 8, 9, 12, 15, 16})
    for (int nr : {0, 1, 3}) {
      std::vector<float> x((size_t)T * dim);
      for (auto& v : x) v = nd(rng) * 0.5f;
      std::vector<int32_t> tok, slot;
      std::vector<float> wt;
      for (int e = 0; e <= E; ++e)  // slot order, as the model lists a step's assignments
        for (int t = 0; t < T; ++t) {
          bool on = e == E;
          for (int k = 0; k < nr; ++k) on |= e == (t * 3 + k * 2 + nr) % E;
          if (!on) continue;
          tok.push_back(t);
          slot.push_back(e);
          wt.push_back(e == E ? 1.f : 0.2f + 0.1f * ((t + e) % 5));
        }
      g.submit(0, x.data(), T, tok.data(), slot.data(), wt.data(), (int)tok.size());
      const float* y = g.wait();
      const std::vector<float> y1(y, y + (size_t)T * dim);
      bool pre = true, same = true;
      for (int rep = 0; rep < 3 && pre; ++rep) {  // (the second and third: the parts' graphs exist)
        pre = g.submit_pre(0, x.data(), T, E);
        if (!pre) break;
        if (rep == 2)  // the first part has finished before the second starts
          for (const double t0 = now_sec(); now_sec() - t0 < 300e-6;) {
          }
        g.submit(0, x.data(), T, tok.data(), slot.data(), wt.data(), (int)tok.size());
        same &= memcmp(g.wait(), y1.data(), y1.size() * 4) == 0;
      }
      if (!pre || !same)
        fmt::print("T={}, {} routed per token: two-part step {}\n", T, nr, pre ? "DIFFERS" : "not taken");
      ok &= pre && same;
      if (!reg) continue;
      memcpy(xreg.data(), x.data(), x.size() * 4);
      bool sm = true;
      g.submit(0, xreg.data(), T, tok.data(), slot.data(), wt.data(), (int)tok.size());
      sm &= memcmp(g.wait(), y1.data(), y1.size() * 4) == 0;
      sm &= g.submit_pre(0, xreg.data(), T, E);
      g.submit(0, xreg.data(), T, tok.data(), slot.data(), wt.data(), (int)tok.size());
      sm &= memcmp(g.wait(), y1.data(), y1.size() * 4) == 0;
      if (!sm) fmt::print("T={}, {} routed per token, registered rows: DIFFERS\n", T, nr);
      ok &= sm;
    }
  fmt::print("two-part steps (T = 1..16, 0 / 1 / 3 routed per token): {}\n",
             ok ? "bit-identical to one submit" : "FAILED");
  ok &= !g.submit_pre(0, nullptr, GpuMoe::kMaxExactTok + 1, E);
  // ---- its timing, T=1: the shared slot starts `lead` us before the routed experts are known; us from that start to
  // the result, against the one submit made at `lead`
  for (int nr : {0, 1, 3})
    for (double lead : {30e-6, 60e-6}) {
      std::vector<float> x(dim);
      for (auto& v : x) v = nd(rng) * 0.5f;
      std::vector<int32_t> tok, slot;
      std::vector<float> wt;
      for (int e = 0; e < nr; ++e) {
        tok.push_back(0);
        slot.push_back(e);
        wt.push_back(0.3f);
      }
      tok.push_back(0);
      slot.push_back(E);
      wt.push_back(1.f);
      double dt[2] = {0, 0};
      for (int two = 0; two < 2; ++two)
        for (int it = -10; it < iters; ++it) {
          const double t0 = now_sec();
          if (two) g.submit_pre((it + 16) % layers, x.data(), 1, E);
          while (now_sec() - t0 < lead) {
          }
          g.submit((it + 16) % layers, x.data(), 1, tok.data(), slot.data(), wt.data(), (int)tok.size());
          g.wait();
          if (it >= 0) dt[two] += now_sec() - t0;
        }
      fmt::print(
          "T=1, {} routed + shared, routing known after {:.0f} us: result after {:.1f} us in one part, {:.1f} us in "
          "two\n",
          nr, lead * 1e6, dt[0] / iters * 1e6, dt[1] / iters * 1e6);
    }
  // ---- decode timing: T=1, 6 routed + shared per layer, rotating layers
  for (int nr : {0, 1, 3, 6}) {
    std::vector<float> x(dim);
    for (auto& v : x) v = nd(rng) * 0.5f;
    std::vector<int32_t> tok, slot;
    std::vector<float> wt;
    for (int e = 0; e < nr; ++e) {
      tok.push_back(0);
      slot.push_back(e);
      wt.push_back(0.3f);
    }
    tok.push_back(0);
    slot.push_back(E);
    wt.push_back(1.f);
    for (int it = 0; it < 10; ++it) {
      g.submit(it % layers, x.data(), 1, tok.data(), slot.data(), wt.data(), (int)tok.size());
      g.wait();
    }
    double t0 = now_sec(), tsub = 0;
    for (int it = 0; it < iters; ++it) {
      double a = now_sec();
      g.submit(it % layers, x.data(), 1, tok.data(), slot.data(), wt.data(), (int)tok.size());
      tsub += now_sec() - a;
      g.wait();
    }
    double dt = (now_sec() - t0) / iters;
    const double bytes = slot_bytes(slot);
    fmt::print("T=1, {} routed + shared: {:.1f} us/layer (submit {:.1f} us), {:.0f} GB/s ({:.0f} MB of weights)\n", nr,
               dt * 1e6, tsub / iters * 1e6, bytes / dt / 1e9, bytes / 1e6);
  }
  // ---- verify-step timing: T tokens, `nj` distinct routed experts (each token picks 6 of them) + shared — the shape
  // of a speculative verify step with hot experts on the GPU (~8 distinct experts per layer and step)
  for (auto [T, nj] : std::initializer_list<std::pair<int, int>>{{4, 6}, {4, 8}, {6, 8}, {6, 8 /* E */}}) {
    nj = std::min(nj, E);
    std::vector<float> x((size_t)T * dim);
    for (auto& v : x) v = nd(rng) * 0.5f;
    std::vector<int32_t> tok, slot;
    std::vector<float> wt;
    for (int t = 0; t < T; ++t) {
      for (int k = 0; k < 6; ++k) {
        tok.push_back(t);
        slot.push_back((t + k) % nj);
        wt.push_back(0.3f);
      }
      tok.push_back(t);
      slot.push_back(E);
      wt.push_back(1.f);
    }
    for (int it = 0; it < 10; ++it) {
      g.submit(it % layers, x.data(), T, tok.data(), slot.data(), wt.data(), (int)tok.size());
      g.wait();
    }
    double t0 = now_sec(), tsub = 0;
    for (int it = 0; it < iters; ++it) {
      double a = now_sec();
      g.submit(it % layers, x.data(), T, tok.data(), slot.data(), wt.data(), (int)tok.size());
      tsub += now_sec() - a;
      g.wait();
    }
    double dt = (now_sec() - t0) / iters;
    const double bytes = slot_bytes(slot);
    fmt::print(
        "T={}, {} distinct routed + shared ({} assignments): {:.1f} us/layer (submit {:.1f} us), {:.0f} GB/s ({:.0f} "
        "MB of weights)\n",
        T, nj, tok.size(), dt * 1e6, tsub / iters * 1e6, bytes / dt / 1e9, bytes / 1e6);
  }
  // ---- verify steps of two token groups (the copy drafter's): 6 of the E routed experts per token + shared, the
  // routing known 30 us after the step's start; the result's time from that start: one submit, the two-part step
  for (int T : {12, 16}) {
    std::vector<float> x((size_t)T * dim);
    for (auto& v : x) v = nd(rng) * 0.5f;
    std::vector<int32_t> tok, slot;
    std::vector<float> wt;
    for (int e = 0; e <= E; ++e)
      for (int t = 0; t < T; ++t)
        if (e == E || (e - t + 2 * E) % E < 6) {
          tok.push_back(t);
          slot.push_back(e);
          wt.push_back(e == E ? 1.f : 0.3f);
        }
    static const char* const name[2] = {"one submit", "two parts"};
    for (int mode = 0; mode < 2; ++mode) {
      double tsub = 0, tot = 0;
      for (int it = -10; it < iters; ++it) {
        const int l = (it + 16) % layers;
        const double t0 = now_sec();
        if (mode == 1) g.submit_pre(l, x.data(), T, E);
        while (now_sec() - t0 < 30e-6) {
        }
        const double a = now_sec();
        g.submit(l, x.data(), T, tok.data(), slot.data(), wt.data(), (int)tok.size());
        if (it >= 0) tsub += now_sec() - a;
        g.wait();
        if (it >= 0) tot += now_sec() - t0;
      }
      fmt::print("T={}, {} assignments, {}: result after {:.1f} us (submit {:.1f} us)\n", T, (int)tok.size(),
                 name[mode], tot / iters * 1e6, tsub / iters * 1e6);
    }
  }
  // ---- steps with the rows in registered memory (the model's, read by the step graphs there): the submitting
  // thread's time (the driver thread's for steps of 9..16 rows) and the result's
  if (reg)
    for (int T : {1, 8, 16}) {
      for (auto& v : xreg) v = nd(rng) * 0.5f;
      std::vector<int32_t> tok, slot;
      std::vector<float> wt;
      for (int e = 0; e <= E; ++e)
        for (int t = 0; t < T; ++t)
          if (e == E || (e - t + 2 * E) % E < 6) {
            tok.push_back(t);
            slot.push_back(e);
            wt.push_back(e == E ? 1.f : 0.3f);
          }
      double tsub = 0, tot = 0;
      for (int it = -10; it < iters; ++it) {
        const double t0 = now_sec();
        g.submit((it + 16) % layers, xreg.data(), T, tok.data(), slot.data(), wt.data(), (int)tok.size());
        if (it >= 0) tsub += now_sec() - t0;
        g.wait();
        if (it >= 0) tot += now_sec() - t0;
      }
      fmt::print("T={}, {} assignments, registered rows: submit {:.2f} us, result after {:.1f} us\n", T,
                 (int)tok.size(), tsub / iters * 1e6, tot / iters * 1e6);
    }
  // ---- decode submits with cold caches (in a model the weight stream evicts the driver's state between layers)
  {
    std::vector<float> x(dim);
    for (auto& v : x) v = nd(rng) * 0.5f;
    std::vector<int32_t> tok, slot;
    std::vector<float> wt;
    for (int k = 0; k < 3; ++k) {
      tok.push_back(0);
      slot.push_back(k);
      wt.push_back(0.3f);
    }
    tok.push_back(0);
    slot.push_back(E);
    wt.push_back(1.f);
    std::vector<char> thrash(size_t(256) << 20, 1);
    double tsub = 0;
    const int it = 50;
    for (int i = 0; i < it; ++i) {
      for (size_t o = 0; o < thrash.size(); o += 64) thrash[o] = (char)(thrash[o] + 1);  // evict the caches
      double a = now_sec();
      g.submit(i % layers, x.data(), 1, tok.data(), slot.data(), wt.data(), (int)tok.size());
      tsub += now_sec() - a;
      g.wait();
    }
    fmt::print("T=1 submit with cold caches: {:.1f} us\n", tsub / it * 1e6);
  }
  // ---- prefill-sized submits: every token uses the shared expert + 3 routed experts (x rows registered: DMA path)
  fmt::print("registered input rows: {}\n", reg ? "yes" : "no");
  for (int T : {64, 256, 512}) {
    if (T > cfg.max_tokens) break;
    float* x = xreg.data();
    for (int i = 0; i < T * dim; ++i) x[i] = nd(rng) * 0.5f;
    std::vector<int32_t> tok, slot;
    std::vector<float> wt;
    for (int t = 0; t < T; ++t) {
      for (int k = 0; k < 3; ++k) {
        tok.push_back(t);
        slot.push_back((t + k) % E);
        wt.push_back(0.3f);
      }
      tok.push_back(t);
      slot.push_back(E);
      wt.push_back(1.f);
    }
    g.submit(0, x, T, tok.data(), slot.data(), wt.data(), (int)tok.size());
    g.wait();
    double tsub = 0, t0 = now_sec();
    const int it = 5;
    for (int i = 0; i < it; ++i) {
      double a = now_sec();
      g.submit(i % layers, x, T, tok.data(), slot.data(), wt.data(), (int)tok.size());
      tsub += now_sec() - a;
      g.wait();
    }
    fmt::print("prefill T={}: {:.2f} ms/layer (submit {:.1f} us)\n", T, (now_sec() - t0) / it * 1e3, tsub / it * 1e6);
  }
  // ---- GGUF experts streamed as the CPU's panels (set_panel_stream): the same result as the resident copy, bit for
  // bit (both decoded to the same bf16 values: ggml's formulas)
  if (gguf) {
    XENO_CHECK(g.set_panel_stream(), "set_panel_stream");
    const int T = 200;
    std::vector<float> x((size_t)T * dim);
    for (auto& v : x) v = nd(rng) * 0.5f;
    for (int e : {0, 1, 2, 3, 4, 5, 6, E}) {  // IQ2_XXS, IQ2_XS, IQ2_S, IQ2_XXS + IQ3_XXS w2, IQ1_S + Q2_K / Q6_K w2,
                                              // Q8_0, the Q5_K shared one
      std::vector<int32_t> tok, slot;
      std::vector<float> wt;
      for (int t = 0; t < T; ++t) {
        tok.push_back(t);
        slot.push_back(e);
        wt.push_back(0.7f);
      }
      g.submit(0, x.data(), T, tok.data(), slot.data(), wt.data(), (int)tok.size());
      const std::vector<float> y0(g.wait(), g.wait() + (size_t)T * dim);
      std::vector<uint8_t> pan[3];
      GpuMoe::StreamExpert sx;
      sx.slot = e;
      const std::vector<uint8_t>* rows[3] = {&ex[e].w1, &ex[e].w3, &ex[e].w2};
      const int fm[3] = {ex[e].fmt, ex[e].fmt, ex[e].fmt2};  // w1, w3 (the test's share a type), w2
      for (int m = 0; m < 3; ++m) {
        const WFmt f = (WFmt)fm[m];
        const int64_t N = m < 2 ? inter : dim, K = m < 2 ? dim : inter;
        pan[m].resize(packed_bytes(f, N, K));
        pack_gguf(f, pan[m].data(), rows[m]->data(), gg_bytes(wfmt_gguf_type(f), K), N, K);
        sx.n[m] = 1, sx.r[m][0] = {pan[m].data(), pan[m].size(), 0}, sx.fmt[m] = fm[m];
      }
      g.submit(0, x.data(), T, tok.data(), slot.data(), wt.data(), (int)tok.size(), &sx, 1);
      const bool same = memcmp(g.wait(), y0.data(), y0.size() * 4) == 0;
      fmt::print("streamed GGUF panels, slot {} (w1 {}, w2 {}): {}\n", e, wfmt_name((WFmt)fm[0]),
                 wfmt_name((WFmt)fm[2]), same ? "bit-identical to the resident expert" : "DIFFERS");
      ok &= same;
    }
  }
  // ---- GGUF experts placed from the CPU's panels (add_expert_panels: turned into rows on the device, every type):
  // the device bytes of every layer's experts the same as from the rows unpacked on the host and uploaded with
  // add_expert, and the time per expert of both, from pageable host memory
  if (gguf) {
    const uint64_t h0 = g.weights_hash();
    std::vector<uint8_t> pan[E + 1][3];
    for (int e = 0; e <= E; ++e) {
      const std::vector<uint8_t>* rows[3] = {&ex[e].w1, &ex[e].w3, &ex[e].w2};
      const int fm[3] = {ex[e].fmt, ex[e].fmt, ex[e].fmt2};
      for (int m = 0; m < 3; ++m) {
        const WFmt f = (WFmt)fm[m];
        const int64_t N = m < 2 ? inter : dim, K = m < 2 ? dim : inter;
        pan[e][m].resize(packed_bytes(f, N, K));
        pack_gguf(f, pan[e][m].data(), rows[m]->data(), gg_bytes(wfmt_gguf_type(f), K), N, K);
      }
    }
    double t_dev = 0, t_host = 0;
    uint64_t hw[2] = {0, 0};
    for (int way = 0; way < 2; ++way) {
      for (int l = 0; l < layers; ++l)
        for (int e = 0; e <= E; ++e) {
          XENO_CHECK(g.remove_expert(l, e), "remove_expert");
          const int fm[3] = {ex[e].fmt, ex[e].fmt, ex[e].fmt2};
          const double t0 = now_sec();
          if (way == 0) {
            GpuMoe::StreamExpert sx;
            sx.slot = e;
            for (int m = 0; m < 3; ++m)
              sx.n[m] = 1, sx.r[m][0] = {pan[e][m].data(), pan[e][m].size(), 0}, sx.fmt[m] = fm[m];
            XENO_CHECK(g.add_expert_panels(l, sx), "add_expert_panels");
            g.sync();
            t_dev += now_sec() - t0;
          } else {
            std::vector<uint8_t> r[3];
            for (int m = 0; m < 3; ++m) {
              PackedMat pm;
              pm.fmt = (WFmt)fm[m], pm.N = m < 2 ? inter : dim, pm.K = m < 2 ? dim : inter;
              pm.Np = pm.N, pm.Kp = pm.K, pm.data = pan[e][m].data(), pm.bytes = pan[e][m].size();
              const size_t stride = gg_bytes(wfmt_gguf_type(pm.fmt), pm.K);
              r[m].resize(stride * pm.N);
              unpack_gguf_rows(pm, r[m].data(), stride);
            }
            XENO_CHECK(g.add_expert(l, e, fm[0], r[0].data(), r[1].data(), r[2].data(), fm[2]), "add_expert");
            t_host += now_sec() - t0;
          }
        }
      hw[way] = g.weights_hash();
    }
    const bool same = hw[0] == h0 && hw[1] == h0;
    fmt::print(
        "experts placed from panels: device bytes {} the rows' (hash {:016x}); per expert {:.2f} ms from panels, "
        "{:.2f} ms "
        "unpacked on the host\n",
        same ? "the same as" : "DIFFER from", hw[0], t_dev / (layers * (E + 1)) * 1e3,
        t_host / (layers * (E + 1)) * 1e3);
    ok &= same;
  }
  // ---- a prefill chunk's mix: 1024 tokens, the shared expert for all, routed experts with 200 .. 2 tokens each at
  // random positions (an expert's tokens spread over the chunk's 8-token groups, as routing spreads them)
  if (gguf) {
    const int T = 1024;
    const int cnt[E] = {200, 100, 60, 40, 24, 16, 8, 4};
    float* x = xreg.data();
    for (int i = 0; i < T * dim; ++i) x[i] = nd(rng) * 0.5f;
    std::vector<int32_t> tok, slot;
    std::vector<float> wt;
    for (int e = 0; e <= E; ++e) {
      std::vector<int> ts(T);
      for (int t = 0; t < T; ++t) ts[t] = t;
      std::shuffle(ts.begin(), ts.end(), rng);
      const int n = e < E ? cnt[e] : T;
      std::sort(ts.begin(), ts.begin() + n);
      for (int i = 0; i < n; ++i) {
        tok.push_back(ts[i]);
        slot.push_back(e);
        wt.push_back(e < E ? 0.3f : 1.f);
      }
    }
    g.submit(0, x, T, tok.data(), slot.data(), wt.data(), (int)tok.size());
    g.wait();
    const double t0 = now_sec();
    for (int i = 0; i < 5; ++i) {
      g.submit(i % layers, x, T, tok.data(), slot.data(), wt.data(), (int)tok.size());
      g.wait();
    }
    fmt::print("prefill mix T={} (shared + experts of 200..4 tokens): {:.2f} ms/layer (kBigTok {})\n", T,
               (now_sec() - t0) / 5 * 1e3, big_tok);
  }
  // ---- the pipelined prefill's two micro-chunks (model/dsv4_forward.cpp forward_pipe) submit every layer twice back
  // to back: the shared expert, resident experts on both paths, streamed experts (some in both halves). What a submit
  // reuses from the one before (bf16 weights, streamed panels) must give the bits of the same submit made after the
  // other layer's (nothing to reuse); ms per pair of submits.
  if (gguf) {
    GpuMoe::Config c2 = cfg;
    const int E2 = 16, S2 = E2;  // routed slots 0..15, the shared one 16
    c2.n_layers = 2, c2.n_slots = E2 + 1, c2.max_tokens = 2048, c2.reuse_stats = true;
    GpuMoe g2(c2);
    XENO_CHECK(g2.set_panel_stream(), "set_panel_stream");
    for (int l = 0; l < 2; ++l) {
      for (int e = 0; e < 4; ++e)
        XENO_CHECK(g2.add_expert(l, e, ex[e].fmt, ex[e].w1.data(), ex[e].w3.data(), ex[e].w2.data(), ex[e].fmt2),
                   "upload");
      XENO_CHECK(g2.add_expert(l, S2, ex[E].fmt, ex[E].w1.data(), ex[E].w3.data(), ex[E].w2.data(), ex[E].fmt2),
                 "upload");
    }
    // streamed slots 4..15: the panels of ex[1] (IQ2_XS) or ex[3] (IQ2_XXS, IQ3_XXS w2), registered like the pack's
    std::vector<uint8_t> pan[2][3];
    for (int v = 0; v < 2; ++v) {
      const HostExpert& h = ex[v ? 3 : 1];
      const std::vector<uint8_t>* rows[3] = {&h.w1, &h.w3, &h.w2};
      const int fm[3] = {h.fmt, h.fmt, h.fmt2};
      for (int m = 0; m < 3; ++m) {
        const WFmt f = (WFmt)fm[m];
        const int64_t N = m < 2 ? inter : dim, K = m < 2 ? dim : inter;
        pan[v][m].resize(packed_bytes(f, N, K));
        pack_gguf(f, pan[v][m].data(), rows[m]->data(), gg_bytes(wfmt_gguf_type(f), K), N, K);
        g2.register_records(pan[v][m].data(), pan[v][m].size());
      }
    }
    auto sx_of = [&](int slot) {
      GpuMoe::StreamExpert sx;
      sx.slot = slot;
      const int v = slot & 1;
      const int fm[3] = {ex[v ? 3 : 1].fmt, ex[v ? 3 : 1].fmt, ex[v ? 3 : 1].fmt2};
      for (int m = 0; m < 3; ++m) {  // two slices per matrix, as node slices
        const int npan = (m < 2 ? inter : dim) / 16, np = npan / 2;
        const size_t pb = pan[v][m].size() / npan;
        sx.n[m] = 2, sx.fmt[m] = fm[m];
        sx.r[m][0] = {pan[v][m].data(), (size_t)np * pb, 0};
        sx.r[m][1] = {pan[v][m].data() + (size_t)np * pb, pan[v][m].size() - (size_t)np * pb, np};
      }
      return sx;
    };
    std::vector<float> xs[2];
    const int Tk[2] = {2048, 1960};
    for (int k = 0; k < 2; ++k) {
      xs[k].resize((size_t)c2.max_tokens * dim);
      for (auto& v : xs[k]) v = nd(rng) * 0.5f;
      XENO_CHECK(g2.register_input(xs[k].data(), xs[k].size() * 4), "register_input");
    }
    // per (layer, half): the experts and their rows; layer 0's halves share four of six streamed experts, layer 1's
    // second half streams two lower slots before the shared ones (their places cannot evict the panels read later)
    struct Sub {
      std::vector<int32_t> tok, slot;
      std::vector<float> wt;
      std::vector<GpuMoe::StreamExpert> sx;
    };
    auto make = [&](int l, int k, bool gemv) {
      Sub s;
      std::vector<std::pair<int, int>> ec = {{0, 120}, {1, 64}};
      if (gemv) ec.push_back({2, 20}), ec.push_back({3, 12});
      static const int str[2][2][6][2] = {{{{4, 300}, {5, 200}, {6, 150}, {7, 120}, {8, 90}, {9, 60}},
                                           {{5, 250}, {6, 180}, {8, 130}, {9, 100}, {10, 70}, {11, 50}}},
                                          {{{8, 260}, {9, 210}, {10, 160}, {11, 110}, {12, 80}, {13, 40}},
                                           {{4, 140}, {5, 90}, {8, 240}, {9, 200}, {10, 150}, {11, 120}}}};
      for (int i = 0; i < 6; ++i) {
        ec.push_back({str[l][k][i][0], str[l][k][i][1]});
        s.sx.push_back(sx_of(str[l][k][i][0]));
      }
      ec.push_back({S2, Tk[k]});
      std::sort(ec.begin(), ec.end());
      std::sort(s.sx.begin(), s.sx.end(),
                [](const GpuMoe::StreamExpert& a, const GpuMoe::StreamExpert& b) { return a.slot < b.slot; });
      std::mt19937 r2(1000 + 10 * l + k);
      for (auto [e, n] : ec) {
        std::vector<int> ts(Tk[k]);
        for (int t = 0; t < Tk[k]; ++t) ts[t] = t;
        if (e != S2) std::shuffle(ts.begin(), ts.end(), r2);
        std::sort(ts.begin(), ts.begin() + n);
        for (int i = 0; i < n; ++i)
          s.tok.push_back(ts[i]), s.slot.push_back(e), s.wt.push_back(e == S2 ? 1.f : 0.25f + 0.05f * (i % 7));
      }
      return s;
    };
    for (int gemv = 1; gemv >= 0; --gemv) {
      Sub sub[2][2];
      for (int l = 0; l < 2; ++l)
        for (int k = 0; k < 2; ++k) sub[l][k] = make(l, k, gemv);
      auto run = [&](int l, int k) {
        const Sub& s = sub[l][k];
        g2.submit(l, xs[k].data(), Tk[k], s.tok.data(), s.slot.data(), s.wt.data(), (int)s.tok.size(), s.sx.data(),
                  (int)s.sx.size());
        return g2.wait();
      };
      std::vector<float> ref[2][2];
      for (int l = 0; l < 2; ++l)
        for (int k = 0; k < 2; ++k) {
          run(1 - l, 1 - k);
          const float* y = run(l, k);
          ref[l][k].assign(y, y + (size_t)Tk[k] * dim);
        }
      bool same = true;
      double tp = 0;
      const int reps = 6;
      for (int rep = 0; rep < reps; ++rep) {
        if (rep == 1) g2.reuse_stats_clear();
        const double t0 = now_sec();
        for (int l = 0; l < 2; ++l)
          for (int k = 0; k < 2; ++k) {
            const float* y = run(l, k);
            if (rep == 0) same &= memcmp(y, ref[l][k].data(), ref[l][k].size() * 4) == 0;
          }
        if (rep > 0) tp += now_sec() - t0;
      }
      const auto st = g2.reuse_stats();
      // what a submit left in the GEMV path's idle buffers is gone once a step, or a submit with GEMV-path jobs, writes
      // there
      for (int between = 0; between < 2; ++between)
        for (int l = 0; l < 2; ++l) {
          run(l, 0);
          if (between == 0) {
            std::vector<int32_t> tk, sl;
            std::vector<float> wt;
            for (int t = 0; t < 8; ++t)
              for (int e = 0; e < 4; ++e) tk.push_back(t), sl.push_back(e), wt.push_back(0.5f);
            g2.submit(l, xs[0].data(), 8, tk.data(), sl.data(), wt.data(), (int)tk.size());
            g2.wait();
          } else {
            const Sub s = make(l, 0, true);
            g2.submit(l, xs[0].data(), Tk[0], s.tok.data(), s.slot.data(), s.wt.data(), (int)s.tok.size(), s.sx.data(),
                      (int)s.sx.size());
            g2.wait();
          }
          same &= memcmp(run(l, 1), ref[l][1].data(), ref[l][1].size() * 4) == 0;
        }
      long kept = 0, hits = 0, strm = 0, ng = 0, subs = 0;
      double up = 0;
      for (const auto& r : st)
        kept += r.bf16_kept, hits += r.stream_hits, strm += r.streamed, up += r.up_bytes, ng += r.no_gemv,
            subs += r.submits;
      fmt::print(
          "prefill pairs{}: {:.2f} ms per pair of submits; per pair: {:.1f} bf16 weights kept, {:.1f} of {:.1f} "
          "streamed experts' panels "
          "kept, {:.1f} MB uploaded{}; {}\n",
          gemv ? "" : " (no GEMV-path job)", tp / (reps - 1) / 2 * 1e3, kept / (double)(subs / 2),
          hits / (double)(subs / 2), strm / (double)(subs / 2), up / (subs / 2) / 1e6,
          ng ? fmt::format(", {} of {} submits with no GEMV-path job", ng, subs) : "",
          same ? "bit-identical to the submits with nothing to reuse" : "DIFFERS");
      ok &= same;
    }
  }
  // ---- a micro-chunk of a pack with many resident experts: 16 on the GEMV path (31 .. 2 rows, spread over the chunk's
  // 8-token groups), 6 on the tensor-core path (40 .. 200 rows per 1024), the shared expert: ms per submit. The
  // GEMV-path experts alone (jobs per expert): every token's row the one a decode step of that token alone gives, bit
  // for bit.
  if (gguf) {
    GpuMoe::Config c3 = cfg;
    const int E3 = 22, S3 = E3;
    c3.n_layers = 1, c3.n_slots = E3 + 1, c3.max_tokens = 2048;
    GpuMoe g3(c3);
    for (int e = 0; e < E3; ++e) {
      const HostExpert& h = ex[e % E];
      XENO_CHECK(g3.add_expert(0, e, h.fmt, h.w1.data(), h.w3.data(), h.w2.data(), h.fmt2), "upload");
    }
    XENO_CHECK(g3.add_expert(0, S3, ex[E].fmt, ex[E].w1.data(), ex[E].w3.data(), ex[E].w2.data(), ex[E].fmt2),
               "upload");
    std::vector<float> x3((size_t)c3.max_tokens * dim);
    for (auto& v : x3) v = nd(rng) * 0.5f;
    XENO_CHECK(g3.register_input(x3.data(), x3.size() * 4), "register_input");
    const int cnt[E3] = {31, 28, 25, 22, 20, 18, 16, 14, 12, 10, 9, 8, 6, 5, 4, 2, 40, 64, 90, 120, 160, 200};
    for (int T : {1024, 2048}) {
      std::vector<int32_t> tok, slot;
      std::vector<float> wt;
      std::mt19937 r3(77 + T);
      for (int e = 0; e <= E3; ++e) {
        std::vector<int> ts(T);
        for (int t = 0; t < T; ++t) ts[t] = t;
        if (e < E3) std::shuffle(ts.begin(), ts.end(), r3);
        const int n = e < 16 ? cnt[e] : e < E3 ? cnt[e] * T / 1024 : T;
        std::sort(ts.begin(), ts.begin() + n);
        for (int i = 0; i < n; ++i)
          tok.push_back(ts[i]), slot.push_back(e), wt.push_back(e == S3 ? 1.f : 0.25f + 0.05f * (i % 7));
      }
      g3.submit(0, x3.data(), T, tok.data(), slot.data(), wt.data(), (int)tok.size());
      g3.wait();
      const int reps = 10;
      const double t0 = now_sec();
      for (int rep = 0; rep < reps; ++rep) {
        g3.submit(0, x3.data(), T, tok.data(), slot.data(), wt.data(), (int)tok.size());
        g3.wait();
      }
      const double ms = (now_sec() - t0) / reps * 1e3;
      std::vector<int32_t> tg, sg;
      std::vector<float> wg;
      for (size_t i = 0; i < tok.size(); ++i)
        if (slot[i] < 16) tg.push_back(tok[i]), sg.push_back(slot[i]), wg.push_back(wt[i]);
      g3.submit(0, x3.data(), T, tg.data(), sg.data(), wg.data(), (int)tg.size());
      const float* yp = g3.wait();
      const std::vector<float> yg(yp, yp + (size_t)T * dim);
      int rows = 0, bad = -1;
      for (int t = 0; t < T && bad < 0; ++t) {
        std::vector<int32_t> t1, s1;
        std::vector<float> w1;
        for (size_t i = 0; i < tg.size(); ++i)
          if (tg[i] == t) t1.push_back(0), s1.push_back(sg[i]), w1.push_back(wg[i]);
        if (t1.empty()) continue;
        g3.submit(0, x3.data() + (size_t)t * dim, 1, t1.data(), s1.data(), w1.data(), (int)t1.size());
        if (memcmp(g3.wait(), yg.data() + (size_t)t * dim, (size_t)dim * 4)) bad = t;
        ++rows;
      }
      fmt::print(
          "prefill T={}, 16 GEMV-path experts (2..31 rows) + 6 large + shared: {:.2f} ms per submit; the GEMV-path "
          "experts "
          "alone: {}\n",
          T, ms,
          bad < 0 ? fmt::format("{} token rows bit-identical to one-token decode steps", rows)
                  : fmt::format("token {} DIFFERS from its one-token decode step", bad));
      ok &= bad < 0;
    }
  }
  fmt::print("{}\n", ok ? "ALL OK" : "FAILED");
  return ok ? 0 : 1;
}
