// CPU-only builds (compiled when XENO_CUDA is off): GpuMoe and GpuAttn report no device. Neither can be constructed
// (available() is false and the constructors are fatal), so their other members are only here for the linker; keep
// them in step with gpu_moe.h and gpu_attn.h.
#include "core/check.h"
#include "kernels/cuda/gpu_attn.h"
#include "kernels/cuda/cuda_trace.h"
#include "kernels/cuda/gpu_moe.h"

namespace xeno {

// ---- GpuMoe

size_t GpuMoe::step_reserve_bytes() { return 0; }
bool GpuMoe::available() { return false; }
GpuMoe::GpuMoe(const Config&) { fatal("xeno was built without CUDA"); }
GpuMoe::~GpuMoe() = default;
bool GpuMoe::add_expert(int, int, int, const void*, const void*, const void*, int, int) { return false; }
bool GpuMoe::remove_expert(int, int) { return false; }
bool GpuMoe::resident(int, int) const { return false; }
size_t GpuMoe::device_bytes() const { return 0; }
size_t GpuMoe::free_device_bytes() const { return 0; }
void GpuMoe::set_keep_free(size_t) {}
size_t GpuMoe::device_granule() const { return 1; }
bool GpuMoe::expert_range(int, int, const void*&, size_t&) const { return false; }
const char* GpuMoe::device_name() const { return "none"; }
bool GpuMoe::register_input(const void*, size_t) { return false; }
void GpuMoe::submit(int, const float*, int, const int32_t*, const int32_t*, const float*, int) {}
bool GpuMoe::submit_pre(int, const float*, int, int) { return false; }
bool GpuMoe::set_ceepuq(const CeepuqTables&, const std::vector<const float*>&, const std::vector<const float*>&) {
  return false;
}
bool GpuMoe::ceepuq_ready() const { return false; }
bool GpuMoe::add_expert_panels(int, const StreamExpert&, bool) { return false; }
bool GpuMoe::replace_expert_panels(int, int, int, const StreamExpert&) { return false; }
void GpuMoe::sync() {}
uint64_t GpuMoe::weights_hash() const { return 0; }
bool GpuMoe::panel_stream() const { return false; }
bool GpuMoe::set_panel_stream() { return false; }
bool GpuMoe::register_records(void*, size_t) { return false; }
bool GpuMoe::pin(const void*, size_t) { return false; }
void GpuMoe::unpin(const void*, size_t) {}
size_t GpuMoe::pinned_bytes() const { return 0; }
size_t GpuMoe::pinned_ranges() const { return 0; }
bool GpuMoe::set_exact_rows(float*, size_t) { return false; }
bool GpuMoe::exact_rows_ready(unsigned) const { return true; }
unsigned GpuMoe::last_seq() const { return 0; }
bool GpuMoe::ceepuq_exact(int, const StreamExpert&, const float*, int, const int*, const float*, int, float*, float*,
                          int8_t*, float*) {
  return false;
}
void GpuMoe::submit(int, const float*, int, const int32_t*, const int32_t*, const float*, int, const StreamExpert*,
                    int) {}
bool GpuMoe::add_mirror(void*, size_t) { return false; }
const float* GpuMoe::result_mirror() const { return nullptr; }
bool GpuMoe::ready() const { return true; }
const float* GpuMoe::result() const { return nullptr; }
const float* GpuMoe::wait() { return nullptr; }
std::vector<GpuMoe::ReuseStats> GpuMoe::reuse_stats() const { return {}; }
void GpuMoe::reuse_stats_clear() {}
void GpuMoe::submit_impl(int, const float*, int, const int32_t*, const int32_t*, const float*, int, int) {}

// ---- GpuAttn

bool GpuAttn::available() { return false; }
GpuAttn::GpuAttn(const Config&) { fatal("xeno was built without CUDA"); }
GpuAttn::~GpuAttn() = default;
size_t GpuAttn::fixed_bytes() const { return 0; }
bool GpuAttn::add_layer(int, const Layer&) { return false; }
bool GpuAttn::has_layer(int) const { return false; }
size_t GpuAttn::device_bytes() const { return 0; }
size_t GpuAttn::free_device_bytes() const { return 0; }
void GpuAttn::set_context_budget(size_t) {}
size_t GpuAttn::context_budget() const { return 0; }
size_t GpuAttn::context_hold(size_t) { return 0; }
size_t GpuAttn::context_held_bytes() const { return 0; }
size_t GpuAttn::context_bytes() const { return 0; }
size_t GpuAttn::slot_context_bytes() const { return 0; }
bool GpuAttn::reserve(int64_t) { return false; }
int64_t GpuAttn::reserved() const { return 0; }
double GpuAttn::context_bytes_per_position() const { return 0; }
size_t GpuAttn::context_bytes_for(int64_t) const { return 0; }
size_t GpuAttn::context_chunk_bytes() const { return 0; }
size_t GpuAttn::step_graphs() const { return 0; }
void GpuAttn::set_graph_limit(size_t) {}
bool GpuAttn::register_host(void*, size_t) { return false; }
void GpuAttn::begin_forward(int, int, const float*, const float*, int64_t, int, int64_t, int, bool, int) {}
void GpuAttn::run_layer(int, int, int, const void*, int64_t, bool, bool, float* const*, int, int64_t) {}
bool GpuAttn::prelaunch(int, int, int, const void*, int64_t, bool, float* const*, int, int64_t) { return false; }
void GpuAttn::preload(int, size_t, void*) {}
void GpuAttn::run_multi(int, const Call*, int, const void*, int64_t, bool, float* const*, int, int64_t) {}
bool GpuAttn::prelaunch_multi(int, const Call*, int, const void*, int64_t, bool, float* const*, int, int64_t) {
  return false;
}
bool GpuAttn::done(uint64_t) const { return true; }
void GpuAttn::set_side_extra(int, const void*, size_t) {}
void GpuAttn::set_o_buffer(const float*, uint16_t*, int) {}
bool GpuAttn::o_ready(uint64_t) const { return true; }
bool GpuAttn::o_shared(int, int, const float*, int64_t) const { return false; }
int GpuAttn::gemv_splits(int) { return 1; }
void GpuAttn::wait() {}
void GpuAttn::selection(int, int, int32_t*, int32_t*, int) {}
int GpuAttn::slots() const { return 0; }
void GpuAttn::set_slot(int) {}
int GpuAttn::slot() const { return 0; }
void GpuAttn::reset() {}
void GpuAttn::snapshot_save(int) {}
void GpuAttn::snapshot_restore(int) {}
void GpuAttn::rollback(int) {}
int GpuAttn::n_comp(int) const { return 0; }
void GpuAttn::set_n_comp(int, int) {}
void GpuAttn::state_copy(int, int, void*, size_t, bool, size_t) {}
bool GpuAttn::test_linear(const Mat&, const float*, int, float*, int) { return false; }

namespace trace {
void gpu_trace_enable(bool) {}
void gpu_trace_init() {}
void gpu_trace_poll() {}
}  // namespace trace

}  // namespace xeno
