// GPU attention conversation slots (kernels/cuda/gpu_attn.h set_slot): two conversations whose calls are interleaved
// layer by layer — slot 0's call, then slot 1's, without waiting between them (decode / verify steps; prefill forwards
// one after the other) — must give every output row each gives alone, and the slots' context memory: its budget, its
// growth chunk by chunk. Synthetic weights at the DSV4.1-Flash shapes (the five layer kinds), prefill in chunks of C
// rows, decode steps of 1 row (CUDA graphs per slot), a recorded 6-row verify step and its rollback, decode after it.
//   build/tests/test_gpu_slots [chunk C = 128]      ends with "GPU SLOTS OK"
#include <fmt/format.h>

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "core/check.h"
#include "core/common.h"
#include "kernels/cuda/gpu_attn.h"

using namespace xeno;

#ifdef XENO_HAVE_CUDA
#include <cuda_runtime.h>
static std::vector<uint8_t> e8s_mat(int N, int K, std::mt19937& r) {
  const int nch = K / 128;
  const size_t pb = 2048 * (size_t)nch + ((nch * 4 + 63) / 64) * 64;
  std::vector<uint8_t> m(pb * (N / 16));
  for (int p = 0; p < N / 16; ++p) {
    uint8_t* pan = m.data() + pb * p;
    for (size_t i = 0; i < 2048 * (size_t)nch; ++i) {
      uint8_t c = (uint8_t)(r() & 0xff);
      if ((c & 0x7f) == 0x7f) c ^= 1;
      if (((c >> 3) & 15) > 9) c = (uint8_t)((c & 0x87) | (9 << 3));  // |w| < ~8
      pan[i] = c;
    }
    for (int c = 0; c < nch; ++c)
      for (int b = 0; b < 4; ++b) pan[2048 * (size_t)nch + c * 4 + b] = (uint8_t)(127 - 7);
  }
  return m;
}
static std::vector<uint8_t> bf16_mat(int N, int K, std::mt19937& r) {
  std::vector<uint8_t> m((size_t)N * K * 2);
  std::normal_distribution<float> nd(0.f, 0.02f);
  uint16_t* p = (uint16_t*)m.data();
  for (size_t i = 0; i < (size_t)N * K; ++i) {
    const float f = nd(r);
    uint32_t u;
    memcpy(&u, &f, 4);
    p[i] = (uint16_t)(u >> 16);
  }
  return m;
}

struct Call {
  int pos, T;
  bool rec;
  int rollback;
};  // rollback >= 0: rollback(keep) after the call's forward

int main(int argc, char** argv) {
  const int C = argc > 1 ? atoi(argv[1]) : 128;
  GpuAttn::Config c;
  c.n_layers = 5;
  c.dim = 5120;
  c.n_heads = 64;
  c.head_dim = 512;
  c.rope_dim = 64;
  c.q_lora = 1280;
  c.o_lora = 1024;
  c.o_groups = 8;
  c.window = 128;
  c.index_heads = 32;
  c.index_dim = 128;
  c.index_topk = 512;
  c.cand_block = 8;
  c.cand_topk = 2048;
  c.eps = 1e-6f;
  c.max_seq = 65536;
  c.max_T = C;
  c.max_fwd = C;
  c.n_slots = 3;
  GpuAttn g(c);
  std::mt19937 r(5);
  struct Kind {
    int ratio, kv_src, idx_src;
    bool kvs, idxs, cand, ucand;
  };
  const Kind kinds[5] = {{2, 0, 0, true, true, false, false},
                         {2, 0, 0, false, false, false, false},
                         {1, 2, 2, true, true, true, false},
                         {1, 2, 3, false, true, false, true},
                         {1, 2, 3, false, false, false, false}};
  std::vector<std::vector<uint8_t>> keep;
  auto E = [&](int N, int K) {
    keep.push_back(e8s_mat(N, K, r));
    return GpuAttn::Mat{keep.back().data(), N, K, false};
  };
  auto B = [&](int N, int K) {
    keep.push_back(bf16_mat(N, K, r));
    return GpuAttn::Mat{keep.back().data(), N, K, true};
  };
  std::vector<float> ones(8192, 1.f), sink(64, 0.5f);
  std::vector<uint16_t> wk(128 * 512);
  for (auto& x : wk) x = 0x3c00 + (uint16_t)(r() % 64);  // ~0.008 .. 0.015
  for (int l = 0; l < 5; ++l) {
    const Kind& k = kinds[l];
    GpuAttn::Layer y;
    y.ratio = k.ratio;
    y.kv_src = k.kv_src;
    y.idx_src = k.idx_src;
    y.kv_source = k.kvs;
    y.idx_source = k.idxs;
    y.cand_source = k.cand;
    y.uses_cand = k.ucand;
    y.wq_a = E(1280, 5120);
    y.wkv = E(512, 5120);
    if (k.kvs) {
      y.c_wkv = B(512, 5120);
      if (k.ratio > 1) y.c_wgate = B(512, 5120);
      y.c_norm = ones.data();
      y.i_k_norm = ones.data();
      y.i_wk16 = wk.data();
    }
    if (k.idxs) {
      y.i_wproj = B(32, 5120);
      y.i_wq_b = E(4096, 1280);
    }
    y.wq_b = E(32768, 1280);
    for (int gi = 0; gi < 8; ++gi) y.wo_a.push_back(E(1024, 4096));
    y.wo_b = E(5120, 8192);
    y.q_norm = ones.data();
    y.kv_norm = ones.data();
    y.sink = sink.data();
    if (!g.add_layer(l, y)) {
      fmt::print("out of device memory at layer {}\n", l);
      return 1;
    }
    keep.clear();
  }
  // context memory: two kv sources (layers 0 and 2), each a compressed cache and its index keys
  const size_t chunk = g.context_chunk_bytes();
  g.set_context_budget(64 * chunk);
  std::vector<float> rope((size_t)(c.max_seq + 16) * 64);
  for (int p = 0; p < c.max_seq + 16; ++p)
    for (int i = 0; i < 32; ++i) {
      const double f = std::pow(10000.0, -2.0 * i / 64) * p;
      rope[(size_t)p * 64 + 2 * i] = (float)std::cos(f);
      rope[(size_t)p * 64 + 2 * i + 1] = (float)std::sin(f);
    }
  // two conversations: prompts of 3.5 and 2.3 chunks, 6 decodes, a recorded 6-row verify kept to 3, 4 decodes
  auto plan = [&](int P) {
    std::vector<Call> v;
    for (int p = 0; p < P; p += C) v.push_back({p, std::min(C, P - p), false, -1});
    int pos = P;
    for (int i = 0; i < 6; ++i) v.push_back({pos++, 1, false, -1});
    v.push_back({pos, 6, true, 3});
    pos += 3;
    for (int i = 0; i < 4; ++i) v.push_back({pos++, 1, false, -1});
    return v;
  };
  const std::vector<Call> plans[2] = {plan(C * 7 / 2), plan(C * 23 / 10)};
  std::vector<uint16_t> x[2];
  std::vector<float> out[2];
  std::normal_distribution<float> nd(0.f, 1.f);
  for (int s = 0; s < 2; ++s) {
    x[s].resize((size_t)C * c.dim);
    for (auto& v : x[s]) {
      const float f = nd(r);
      uint32_t u;
      memcpy(&u, &f, 4);
      v = (uint16_t)(u >> 16);
    }
    out[s].resize((size_t)C * c.dim);
    g.register_host(x[s].data(), x[s].size() * 2);
    g.register_host(out[s].data(), out[s].size() * 4);
  }
  uint64_t calls = 0;
  // a call's start in the current slot: its positions' context memory reserved, then begin_forward; layer() queues
  // one layer without waiting and returns the sequence number to wait for
  auto begin = [&](int s, const Call& k) {
    const int64_t rlo = std::max(0, k.pos - 256);
    XENO_CHECK(g.reserve(k.pos + k.T), "no context memory for position {}", k.pos + k.T);
    g.begin_forward(k.pos, k.T, rope.data() + rlo * 64, rope.data() + rlo * 64, rlo, (int)(k.pos + k.T + 8 - rlo), -1,
                    -1, k.rec);
  };
  auto layer = [&](int s, const Call& k, int l) {
    float* o[1] = {out[s].data()};
    g.run_layer(l, k.pos, k.T, x[s].data(), c.dim, true, false, o, 1, c.dim);
    return ++calls;
  };
  // solo: each conversation alone in slot 0
  std::vector<std::vector<float>> want[2], got[2];
  for (int s = 0; s < 2; ++s) {
    g.set_slot(0);
    g.reset();
    for (const Call& k : plans[s]) {
      begin(s, k);
      for (int l = 0; l < 5; ++l) {
        const uint64_t n = layer(s, k, l);
        while (!g.done(n)) {
        }
        want[s].emplace_back(out[s].begin(), out[s].begin() + (size_t)k.T * c.dim);
      }
      if (k.rollback >= 0) g.rollback(k.rollback);
    }
  }
  // interleaved: slot 0 = conversation 0, slot 1 = conversation 1
  for (int s = 1; s >= 0; --s) {
    g.set_slot(s);
    g.reset();
  }
  const size_t n0 = plans[0].size(), n1 = plans[1].size();
  for (size_t i = 0; i < std::max(n0, n1); ++i) {
    const bool a = i < n0, b = i < n1;
    // forwards of more than kGemvMaxT rows share one scratch: one such forward at a time (as the engine prefills —
    // only decode / verify steps of several conversations are in flight together)
    const bool lng = (a && plans[0][i].T > GpuAttn::kGemvMaxT) || (b && plans[1][i].T > GpuAttn::kGemvMaxT);
    if (lng) {
      for (int s = 0; s < 2; ++s) {
        if (!(s ? b : a)) continue;
        g.set_slot(s);
        begin(s, plans[s][i]);
        for (int l = 0; l < 5; ++l) {
          const uint64_t n = layer(s, plans[s][i], l);
          while (!g.done(n)) {
          }
          got[s].emplace_back(out[s].begin(), out[s].begin() + (size_t)plans[s][i].T * c.dim);
        }
      }
      continue;
    }
    if (a) g.set_slot(0), begin(0, plans[0][i]);
    if (b) g.set_slot(1), begin(1, plans[1][i]);
    for (int l = 0; l < 5; ++l) {
      uint64_t na = 0, nb = 0;
      if (a) g.set_slot(0), na = layer(0, plans[0][i], l);
      if (b) g.set_slot(1), nb = layer(1, plans[1][i], l);
      while (!g.done(std::max(na, nb))) {
      }
      if (a) got[0].emplace_back(out[0].begin(), out[0].begin() + (size_t)plans[0][i].T * c.dim);
      if (b) got[1].emplace_back(out[1].begin(), out[1].begin() + (size_t)plans[1][i].T * c.dim);
    }
    if (a && plans[0][i].rollback >= 0) g.set_slot(0), g.rollback(plans[0][i].rollback);
    if (b && plans[1][i].rollback >= 0) g.set_slot(1), g.rollback(plans[1][i].rollback);
  }
  bool ok = true;
  for (int s = 0; s < 2; ++s) {
    size_t diff = 0, n = 0;
    double mx = 0;
    for (size_t j = 0; j < want[s].size(); ++j)
      for (size_t e = 0; e < want[s][j].size(); ++e, ++n)
        if (memcmp(&want[s][j][e], &got[s][j][e], 4))
          ++diff, mx = std::max(mx, (double)std::fabs(want[s][j][e] - got[s][j][e]));
    fmt::print(
        "conversation {} (slot {}, {} calls x 5 layers): {} of {} output values differ from it alone (max |d| {:g})\n",
        s, s, plans[s].size(), diff, n, mx);
    ok &= diff == 0 && got[s].size() == want[s].size();
  }
  // ---- context memory
  // the budget: the two conversations hold 4 chunks each (their caches fit one chunk apiece); with the budget at
  // exactly that a third conversation gets nothing until one of them is reset
  g.set_slot(0);
  const size_t per_slot = g.slot_context_bytes();
  bool mem_ok = per_slot == 4 * chunk && g.context_bytes() == 2 * per_slot;
  g.set_context_budget(g.context_bytes());
  g.set_slot(2);
  mem_ok &= !g.reserve(1) && g.slot_context_bytes() == 0;
  g.set_slot(1);
  g.reset();
  mem_ok &= g.slot_context_bytes() == 0 && g.reserved() == 0;
  g.set_slot(2);
  mem_ok &= g.reserve(1) && g.slot_context_bytes() == per_slot && g.context_bytes() == 2 * per_slot;
  g.reset();
  fmt::print("context budget: {} bytes per conversation, refused beyond the budget, returned by reset: {}\n", per_slot,
             mem_ok ? "ok" : "FAIL");
  ok &= mem_ok;
  // growth: a conversation whose caches pass several chunk boundaries, its memory mapped forward by forward (slot 2),
  // against the same calls with all of it mapped before the first (slot 1): every output row and the caches' bytes
  // equal, the memory taken as the positions need it
  {
    g.set_context_budget(256 * chunk);
    const int P = std::max(4 * C, (int)(2.5 * chunk / 288));  // 2.5 chunks of the ratio-1 source's entries
    std::vector<Call> v;
    for (int q = 0; q < P; q += C) v.push_back({q, std::min(C, P - q), false, -1});
    for (int i = 0; i < 3; ++i) v.push_back({P + i, 1, false, -1});
    std::vector<std::vector<float>> o2[2];
    std::vector<uint8_t> blob[2];
    size_t grown[2] = {0, 0}, first[2] = {0, 0};
    for (int m = 0; m < 2; ++m) {
      g.set_slot(1 + m);
      g.reset();
      if (m == 0) XENO_CHECK(g.reserve(P + 16), "no context memory for {} positions", P + 16);
      for (size_t i = 0; i < v.size(); ++i) {
        begin(0, v[i]);
        if (i == 0) first[m] = g.slot_context_bytes();
        for (int l = 0; l < 5; ++l) {
          const uint64_t n = layer(0, v[i], l);
          while (!g.done(n)) {
          }
          if (l == 4) o2[m].emplace_back(out[0].begin(), out[0].begin() + (size_t)v[i].T * c.dim);
        }
      }
      grown[m] = g.slot_context_bytes();
      blob[m].resize((size_t)g.n_comp(2) * 288);
      g.state_copy(2, 3, blob[m].data(), blob[m].size(), true);
    }
    size_t diff = 0;
    for (size_t j = 0; j < o2[0].size(); ++j)
      diff += memcmp(o2[0][j].data(), o2[1][j].data(), o2[0][j].size() * 4) != 0;
    const bool same = diff == 0 && blob[0] == blob[1] && !blob[0].empty();
    const bool lazy =
        first[1] == 4 * chunk && first[0] > first[1] && grown[1] >= grown[0] - 4 * chunk && grown[1] <= grown[0];
    fmt::print(
        "context growth to {} positions: {} of {} calls differ, caches {}; mapped {} -> {} bytes forward by forward "
        "({} -> {} when reserved first): {}\n",
        P + 3, diff, o2[0].size(), blob[0] == blob[1] ? "equal" : "DIFFER", first[1], grown[1], first[0], grown[0],
        same && lazy ? "ok" : "FAIL");
    ok &= same && lazy;
  }
  // lent chunks: the unmapped part of the budget goes back to the device (context_hold), the budget stays what it
  // was, and a conversation that grows takes its chunks from the device again — the rows of the run above. With the
  // device full the reserve is refused and the slot keeps what it had; with room again it goes through.
  {
    const size_t budget = g.context_budget(), held0 = g.context_held_bytes(), free0 = g.free_device_bytes();
    const size_t held1 = g.context_hold(0), free1 = g.free_device_bytes();
    bool lent = held0 > 0 && held1 == 0 && g.context_budget() == budget && free1 >= free0 + held0 - 2 * chunk;
    const int P = std::max(4 * C, (int)(2.5 * chunk / 288));
    g.set_slot(2);
    g.reset();
    g.context_hold(0);
    const size_t used0 = g.context_bytes();
    lent &= g.reserve(P + 16) && g.context_held_bytes() == 0 && g.context_bytes() > used0 + 4 * chunk &&
            g.context_budget() == budget;
    const size_t used1 = g.context_bytes(), slot1 = g.slot_context_bytes();
    // the device filled: no chunk comes back
    std::vector<void*> ballast;
    for (size_t piece = size_t(1) << 30; piece >= chunk;) {
      void* p = nullptr;
      if (cudaMalloc(&p, piece) == cudaSuccess)
        ballast.push_back(p);
      else
        cudaGetLastError(), piece >>= 1;
    }
    const int64_t far = c.max_seq - 64;
    XENO_CHECK(far > P + 16 + (int64_t)(4 * chunk / 288), "max_seq {}: no room to grow by chunks", c.max_seq);
    const bool refused = !g.reserve(far) && g.slot_context_bytes() == slot1 && g.context_bytes() == used1;
    for (void* p : ballast) cudaFree(p);
    const bool given = g.reserve(far) && g.slot_context_bytes() > slot1 && g.reserved() >= far;
    g.reset();
    fmt::print(
        "lent context chunks: {} bytes back to the device and taken again: {}; refused with the device full: {}; given "
        "after it: {}\n",
        held0, lent ? "ok" : "FAIL", refused ? "ok" : "FAIL", given ? "ok" : "FAIL");
    ok &= lent && refused && given;
  }
  fmt::print("{}\n", ok ? "GPU SLOTS OK" : "GPU SLOTS FAIL");
  return ok ? 0 : 1;
}
#else
int main() {
  fmt::print("built without CUDA\n");
  return 0;
}
#endif
