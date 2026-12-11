#include "kernels/cuda/cuda_trace.h"

#ifdef TRACY_ENABLE
#include <cuda.h>
#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <atomic>
#include <cstring>
#include <mutex>
#include <tracy/Tracy.hpp>
#include <tracy/TracyCUDA.hpp>

#include <pthread.h>
#include <sched.h>

#include "platform/numa.h"
#endif

namespace xeno::trace {

#ifdef TRACY_ENABLE
namespace {
std::atomic<bool> g_enabled{false};  // --trace-gpu
std::atomic<bool> g_used{false};     // a GPU component exists
std::atomic<bool> g_running{false};  // CUPTI is subscribed

// The context is made at the first connection (its clock calibration sleeps ~1 s) and kept; CUPTI is subscribed
// only while a profiler is connected.
struct GpuTrace {
  std::mutex mu;
  tracy::CUDACtx* ctx = nullptr;
  void set(bool on) {
    std::lock_guard<std::mutex> lk(mu);
    if (on == g_running.load(std::memory_order_relaxed)) return;
    if (on) {
      // The collector and CUPTI threads start from this thread (a pinned worker) and inherit its affinity: start
      // them from the CPUs that never run a worker.
      cpu_set_t pinned, spare;
      pthread_getaffinity_np(pthread_self(), sizeof pinned, &pinned);
      CPU_ZERO(&spare);
      for (int c : spare_cpus(topology())) CPU_SET(c, &spare);
      if (CPU_COUNT(&spare)) pthread_setaffinity_np(pthread_self(), sizeof spare, &spare);
      if (!ctx) {
        static constexpr char kName[] = "RTX GPU";
        ctx = TracyCUDAContext();
        TracyCUDAContextName(ctx, kName, (uint16_t)strlen(kName));
      }
      TracyCUDAStartProfiling(ctx);
      pthread_setaffinity_np(pthread_self(), sizeof pinned, &pinned);
    } else {
      TracyCUDAStopProfiling(ctx);
    }
    g_running.store(on, std::memory_order_relaxed);
    spdlog::info("Tracy: GPU timeline {} (profiler {})", on ? "on" : "off", on ? "connected" : "gone");
  }
  ~GpuTrace() {
    if (!ctx) return;
    if (g_running.load(std::memory_order_relaxed)) TracyCUDAStopProfiling(ctx);
    TracyCUDAContextDestroy(ctx);
  }
};
GpuTrace& gpu_trace() {
  static GpuTrace t;  // (destroyed at exit before the Tracy client)
  return t;
}
}  // namespace
#endif

void gpu_trace_enable(bool on) {
#ifdef TRACY_ENABLE
  g_enabled.store(on, std::memory_order_relaxed);
#else
  (void)on;
#endif
}

void gpu_trace_init() {
#ifdef TRACY_ENABLE
  gpu_trace();
  g_used.store(true, std::memory_order_relaxed);
#endif
}

void gpu_trace_poll() {
#ifdef TRACY_ENABLE
  if (!g_used.load(std::memory_order_relaxed) || !g_enabled.load(std::memory_order_relaxed)) return;
  const bool connected = TracyIsConnected;
  if (connected != g_running.load(std::memory_order_relaxed)) gpu_trace().set(connected);
#endif
}

}  // namespace xeno::trace
