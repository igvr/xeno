// Host twin of recipe/native/ceepuq_capi.cu (the ctypes library ceepuq_quant.CEEPUQCoder loads): the same C ABI on host
// pointers, so the recipe's quantizer runs where there is no GPU (tests, small studies). The encoder is ceepuq::viterbi_ref,
// the scalar Viterbi with the GPU kernel's exact arithmetic and tie-breaking (kernels/cpu/ceepuq.h), one tile / ring pair
// per task over all hardware threads: ~30 ms per 256-symbol ring per thread (two tail-biting passes over 2^16 labels),
// i.e. fine for test-sized matrices, hours for a real expert.
// Extra entry points for the import test (recipe/tests/test_import.py, of apps/xeno-ceepuq-import): the engine's reference
// decoders of a written layer file (ceepuq::decode_matrix, ceepuq::decode_expert_matrix) and the procedural basis signs.
// CMake target ceepuq_cpu (build/libceepuq_cpu.so).
#include "core/check.h"
#include "core/common.h"
#include "kernels/cpu/ceepuq.h"

#include <atomic>
#include <cstring>
#include <thread>
#include <vector>

using namespace xeno;

namespace {
struct Handle {
  ceepuq::Tables tb;
};

template <class F>
void parallel(int64_t n, F f) {
  std::atomic<int64_t> next{0};
  const int nt = (int)std::max<int64_t>(1, std::min<int64_t>(n, std::thread::hardware_concurrency()));
  std::vector<std::thread> th;
  for (int t = 0; t < nt; ++t)
    th.emplace_back([&] {
      for (int64_t i; (i = next.fetch_add(1)) < n;) f(i);
    });
  for (auto& t : th) t.join();
}
}  // namespace

extern "C" {

// 1: this library takes host pointers (ceepuq_quant.CEEPUQCoder keeps its tensors on the CPU).
int ceepuq_is_host() { return 1; }

void* ceepuq_create(int, int) { return new Handle(); }

void ceepuq_destroy(void* h) { delete (Handle*)h; }

void ceepuq_load_tables(void* hp, const char* path, float* scales) {
  Handle* h = (Handle*)hp;
  h->tb.load(path);
  for (int K = ceepuq::kMinK; K <= ceepuq::kMaxK; ++K) scales[K] = h->tb.scale[K];
}

void ceepuq_codebook(void* hp, int K, int16_t* out) { memcpy(out, ((Handle*)hp)->tb.cb[K].data(), 2 << ceepuq::kL); }

int ceepuq_s256(void* hp) { return ((Handle*)hp)->tb.s256; }

// x: [n][256] fp32 in table units, states [n][256] u16, err [n / ring]. ring = 2: tiles (2i, 2i + 1) are one paired
// ring of 512 symbols (their sequences back to back), as the GPU encoder codes them.
void ceepuq_encode(void* hp, const float* x, int n, int K, int tailbite, uint16_t* states, float* err, int ring) {
  Handle* h = (Handle*)hp;
  XENO_CHECK(ring == 1 || (ring == 2 && n % 2 == 0), "ceepuq_encode: ring {} over {} tiles", ring, n);
  const int16_t* cb = h->tb.cb[K].data();
  parallel(n / ring, [&](int64_t i) {
    err[i] = (float)ceepuq::viterbi_ref(x + i * ring * ceepuq::kT, cb, K, tailbite != 0, states + i * ring * ceepuq::kT,
                                     ring * ceepuq::kT);
  });
}

void ceepuq_pack(const uint16_t* states, int64_t n, int K, uint8_t* out) {
  const size_t tb = ceepuq::tile_bytes(K);
  for (int64_t i = 0; i < n; ++i) ceepuq::pack_symbols(states + i * ceepuq::kT, K, (uint32_t*)(out + i * tb));
}

void ceepuq_unpack(const uint8_t* in, int64_t n, int K, uint16_t* states, int ring) {
  const size_t tb = ceepuq::tile_bytes(K);
  for (int64_t i = 0; i < n; ++i) {
    const int64_t p = ring == 2 ? (i ^ 1) : i;
    ceepuq::unpack_states((const uint32_t*)(in + i * tb), K, states + i * ceepuq::kT, (const uint32_t*)(in + p * tb));
  }
}

void ceepuq_decode_tiles(void* hp, const uint8_t* in, int64_t n, int K, int16_t* codes, int ring) {
  Handle* h = (Handle*)hp;
  const size_t tb = ceepuq::tile_bytes(K);
  for (int64_t i = 0; i < n; ++i) {
    const int64_t p = ring == 2 ? (i ^ 1) : i;
    ceepuq::decode_tile(in + i * tb, K, h->tb.table[K].data(), codes + i * ceepuq::kT, in + p * tb, h->tb.s256);
  }
}

// ceepuq::basis_signs (the layer's procedural ±1 vectors: side 0 hidden, 1 intermediate).
void ceepuq_basis_signs(uint64_t seed, int layer, int side, int n, float* s) { ceepuq::basis_signs(seed, layer, side, n, s); }

// Engine reference decode of matrix `which` (0 w1, 1 w3, 2 w2) of expert e of a layer file: rot = ceepuq::decode_matrix
// (rotated basis, N × Kd), nat = ceepuq::decode_expert_matrix (natural basis). Either may be null. Returns the record's
// N · 65536 + Kd.
int64_t ceepuq_file_decode(void* hp, const char* path, int e, int which, float* rot, float* nat) {
  Handle* h = (Handle*)hp;
  const std::string bytes = read_file(path);
  const uint8_t* f = (const uint8_t*)bytes.data();
  ceepuq::LayerHeader lh;
  XENO_CHECK(bytes.size() >= sizeof(lh), "{}: truncated", path);
  memcpy(&lh, f, sizeof(lh));
  XENO_CHECK(e >= 0 && e < lh.E && which >= 0 && which < 3, "{}: expert {} matrix {}", path, e, which);
  const uint64_t off = ((const uint64_t*)(f + sizeof(lh)))[(size_t)e * 3 + which];
  ceepuq::MatHeader mh;
  memcpy(&mh, f + off, sizeof(mh));
  // decode_matrix reads the record in place: give it a 64 B-aligned copy like the engine's mapping
  if (rot) {
    std::vector<uint8_t> rec(bytes.begin() + off, bytes.end());
    const size_t n = ceepuq::decode_matrix(rec.data(), h->tb, rot);
    XENO_CHECK(n == ceepuq::mat_record_bytes(mh.N, mh.Kd, rec.data() + sizeof(mh)), "record size");
  }
  if (nat) ceepuq::decode_expert_matrix(f, h->tb, e, which, nat);
  return (int64_t)mh.N * 65536 + mh.Kd;
}

}  // extern "C"
