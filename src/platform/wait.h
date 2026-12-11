// Waiting without stealing the core from the SMT sibling.
//
// Pool workers run one per physical core; the sibling hyperthread is idle or runs an auxiliary thread (GPU driver,
// Engram I/O). A thread that spins on `pause` shares the core's front end with that sibling and slows it down. The
// monitored waits below park the logical thread until the watched cache line is written or a deadline passes:
//   WAITPKG (Sapphire Rapids)       umonitor / umwait (C0.1), tpause
//   WAITPKG whose umwait returns at once (some microcode): tpause slices (C0.1), the predicate re-checked between
//                                   slices; umwait is probed at startup
//   MWAITX (Zen 4)                  monitorx / mwaitx with the timer (hint C0: no C-state entry)
//   anything else                   a pause spin
// Waits only read the watched line. No exponential backoff: the waits are uncontended reads of private lines, and
// backoff would only add wake-up latency.
//
// Usage: wait_until(atomic, [&]{ return atomic.load(acquire) == x; }). The predicate is re-checked between arming the
// monitor and sleeping, so a store landing in that gap is seen at once.
#pragma once
#include <immintrin.h>

#include <cstdint>

namespace xeno {

enum class WaitBackend { Pause, Umwait, Mwaitx, Tpause };

struct WaitConfig {
  WaitBackend backend = WaitBackend::Pause;
  int spin = 32;                    // pauses before the first monitored wait
  uint64_t cap_tsc = 0;             // deadline of one monitored wait (TSC cycles)
  uint64_t tsc_per_us = 0;          // calibrated at startup
  uint64_t slice_tsc = 0;           // tpause backend: one timed wait (TSC cycles)
  bool umwait_probed_dead = false;  // WAITPKG present but umwait did not sleep in the startup probe
};
const WaitConfig& wait_config();
const char* wait_backend_name();
inline uint64_t wait_us_to_tsc(double us) { return (uint64_t)(us * (double)wait_config().tsc_per_us); }

// Backend primitives (chosen once): arm the monitor on the cache line holding `line`; park until that line is
// written, `max_tsc` cycles pass, or an interrupt. Pause backend: nothing / one pause.
void wait_monitor(const void* line);
void wait_park(uint64_t max_tsc);
// An idle beat of up to `tsc` cycles that yields the core to the sibling (tpause / mwaitx timer / pause loop).
void wait_cycles(uint64_t tsc);

inline void cpu_relax() { _mm_pause(); }

// The AMX tile configuration a thread's kernels keep from one call to the next (kernels/cpu/gemm_amx.h amx_config),
// released before the thread waits so that no tile state is held while it does not compute.
extern __thread bool t_amx_held;
void amx_release_held();
inline void amx_release() {
  if (__builtin_expect(t_amx_held, 0)) amx_release_held();
}

// Wait until ok() holds. `a` is the object whose line the writer stores to; cap_tsc 0 = the configured deadline of
// one monitored wait; spin < 0 = the configured pauses before the first monitored wait (a loop whose condition flips
// every few us passes a larger spin so that it does not pay the park / wake latency each time).
template <class A, class Pred>
inline void wait_until(const A& a, Pred ok, uint64_t cap_tsc = 0, int spin = -1) {
  if (ok()) return;
  amx_release();
  const WaitConfig& c = wait_config();
  if (spin < 0) spin = c.spin;
  for (int i = 0; i < spin; ++i) {
    cpu_relax();
    if (ok()) return;
  }
  if (c.backend == WaitBackend::Pause) {
    while (!ok()) cpu_relax();
    return;
  }
  const uint64_t cap = cap_tsc ? cap_tsc : c.cap_tsc;
  do {
    wait_monitor(&a);
    if (ok()) return;
    wait_park(cap);
  } while (!ok());
}

}  // namespace xeno
