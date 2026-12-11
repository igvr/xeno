#include "platform/wait.h"

#include <cpuid.h>

#include <algorithm>
#include <ctime>

#include "core/trace.h"

#define XENO_TARGET(isa) __attribute__((target(isa)))

namespace xeno {

// ---- backends: out of line, so the target attributes do not leak into callers compiled without them

static void monitor_none(const void*) {}
static void park_pause(uint64_t) { _mm_pause(); }

XENO_TARGET("waitpkg") static void monitor_umwait(const void* line) { _umonitor(const_cast<void*>(line)); }
XENO_TARGET("waitpkg") static void park_umwait_c01(uint64_t max_tsc) { _umwait(1, __rdtsc() + max_tsc); }
XENO_TARGET("waitpkg") static void tpause_c01(uint64_t max_tsc) { _tpause(1, __rdtsc() + max_tsc); }
// tpause backend: nothing is monitored, so a park is one short timed wait and the caller's loop re-checks its
// predicate; the slice bounds the wake-up latency a store can see.
static uint64_t g_slice_tsc = 1;
XENO_TARGET("waitpkg") static void park_tpause_c01(uint64_t max_tsc) {
  _tpause(1, __rdtsc() + std::min(max_tsc, g_slice_tsc));
}
// Does umwait sleep on this machine? Arm a private line nobody writes and ask for 20 us; a working umwait stays
// close to that (an interrupt may cut single tries short, hence the longest of 8).
XENO_TARGET("waitpkg") static bool umwait_sleeps(uint64_t tsc_per_us) {
  alignas(64) static char line[64];
  const uint64_t want = 20 * tsc_per_us;
  uint64_t longest = 0;
  for (int i = 0; i < 8; ++i) {
    _umonitor(line);
    const uint64_t t0 = __rdtsc();
    _umwait(1, t0 + want);
    longest = std::max<uint64_t>(longest, __rdtsc() - t0);
  }
  return longest >= want / 4;
}

// MWAITX: EAX hint 0xF = stay in C0 (no C-state), ECX bit 1 = timer enabled, EBX = 32-bit timeout in timer ticks.
// The timer's rate is not the TSC's on every part, so it is calibrated at startup (g_mwaitx_scale = ticks per TSC
// cycle).
static constexpr uint64_t kMwaitxMax = 0xffffffffull;
static double g_mwaitx_scale = 1.0;
static inline unsigned mwaitx_ticks(uint64_t tsc) {
  const double t = (double)tsc * g_mwaitx_scale;
  return (unsigned)(t < (double)kMwaitxMax ? t : (double)kMwaitxMax);
}
XENO_TARGET("mwaitx") static void monitor_mwaitx(const void* line) { __builtin_ia32_monitorx(line, 0, 0); }
XENO_TARGET("mwaitx") static void park_mwaitx(uint64_t max_tsc) {
  __builtin_ia32_mwaitx(0x2, 0xf, mwaitx_ticks(max_tsc));
}
XENO_TARGET("mwaitx") static void beat_mwaitx(uint64_t max_tsc) {
  // a timed wait with nothing monitored: monitorx on a private line, then mwaitx with the timer
  alignas(64) static thread_local char line[64];
  __builtin_ia32_monitorx(line, 0, 0);
  __builtin_ia32_mwaitx(0x2, 0xf, mwaitx_ticks(max_tsc));
}
static void calibrate_mwaitx(uint64_t tsc_per_us) {
  // request 40 us beats at scale 1 and take the shortest: ticks per TSC cycle = requested / measured
  const uint64_t want = 40 * tsc_per_us;
  uint64_t best = ~0ull;
  for (int i = 0; i < 8; ++i) {
    const uint64_t t0 = __rdtsc();
    beat_mwaitx(want);
    best = std::min<uint64_t>(best, __rdtsc() - t0);
  }
  if (best > 0) g_mwaitx_scale = std::clamp((double)want / (double)best, 0.25, 4.0);
}

static void beat_pause(uint64_t tsc) {
  const uint64_t t0 = __rdtsc();
  do cpu_relax();
  while (__rdtsc() - t0 < tsc);
}

static void (*g_monitor)(const void*) = monitor_none;
static void (*g_park)(uint64_t) = park_pause;
static void (*g_beat)(uint64_t) = beat_pause;

void wait_monitor(const void* line) { g_monitor(line); }
void wait_park(uint64_t max_tsc) { g_park(max_tsc); }
void wait_cycles(uint64_t tsc) {
  amx_release();
  g_beat(tsc);
}

__thread bool t_amx_held = false;
void amx_release_held() {
  __asm__ volatile("tilerelease" ::: "memory");
  t_amx_held = false;
}

// ---- configuration ----

static uint64_t calibrate_tsc_per_us() {
  timespec a, b;
  clock_gettime(CLOCK_MONOTONIC, &a);
  const uint64_t t0 = __rdtsc();
  double el;
  do {
    clock_gettime(CLOCK_MONOTONIC, &b);
    el = (double)(b.tv_sec - a.tv_sec) * 1e6 + (double)(b.tv_nsec - a.tv_nsec) * 1e-3;
  } while (el < 500.0);  // 0.5 ms
  const uint64_t t1 = __rdtsc();
  return (uint64_t)((double)(t1 - t0) / el);
}

static constexpr double kTpauseSliceNs = 250.0;  // one tpause slice: its length does not change the power drawn, so
                                                 // it is short for the wake-up latency
constexpr double kWaitUs = 50;                   // deadline of one monitored wait, us

static WaitConfig make_config() {
  ZoneScopedN("calibrate waits");
  WaitConfig c;
  unsigned a, b, cx, d;
  bool waitpkg = false, mwaitx = false;
  if (__get_cpuid_count(7, 0, &a, &b, &cx, &d)) waitpkg = (cx >> 5) & 1;
  if (__get_cpuid(0x80000001, &a, &b, &cx, &d)) mwaitx = (cx >> 29) & 1;
  c.tsc_per_us = std::max<uint64_t>(1, calibrate_tsc_per_us());
  if (waitpkg) {
    c.umwait_probed_dead = !umwait_sleeps(c.tsc_per_us);
    c.backend = c.umwait_probed_dead ? WaitBackend::Tpause : WaitBackend::Umwait;
  } else
    c.backend = mwaitx ? WaitBackend::Mwaitx : WaitBackend::Pause;
  c.cap_tsc = (uint64_t)(kWaitUs * (double)c.tsc_per_us);
  switch (c.backend) {
    case WaitBackend::Umwait:
      g_monitor = monitor_umwait;
      g_park = park_umwait_c01;
      g_beat = tpause_c01;
      break;
    case WaitBackend::Tpause: {
      c.slice_tsc = g_slice_tsc = std::max<uint64_t>(1, (uint64_t)(kTpauseSliceNs * 1e-3 * (double)c.tsc_per_us));
      g_park = park_tpause_c01;
      g_beat = tpause_c01;
      break;
    }
    case WaitBackend::Mwaitx:
      calibrate_mwaitx(c.tsc_per_us);
      g_monitor = monitor_mwaitx;
      g_park = park_mwaitx;
      g_beat = beat_mwaitx;
      break;
    case WaitBackend::Pause:
      break;
  }
  return c;
}

const WaitConfig& wait_config() {
  static const WaitConfig c = make_config();
  return c;
}

const char* wait_backend_name() {
  switch (wait_config().backend) {
    case WaitBackend::Umwait:
      return "umwait(C0.1)";
    case WaitBackend::Tpause:
      return "tpause(C0.1)";
    case WaitBackend::Mwaitx:
      return "mwaitx";
    default:
      return "pause";
  }
}

}  // namespace xeno
