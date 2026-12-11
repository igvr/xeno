// Machine power profile: low power while the engine waits for work, full speed while it works.
//
// The uncore clock and a governor that pins HWP's minimum are most of the idle draw. The governor is not switched per
// request (the kernel serialises the switch over the CPUs: seconds); powersave with EPP "performance" runs the same
// clock under load. Profiles:
//   rest  performance governor, every uncore at its highest clock. Enforced when the profile starts and restored when
//         it ends (exit, or a signal whose default action ends the process); after a SIGKILL `xeno power perf`.
//   idle  powersave governor with EPP "performance" (written once, at the first idle switch), uncores at their lowest.
//   busy  uncores at their highest clock or set_uncore_busy's; the governor stays where the first idle switch put it.
// The thread that brings work (a pool dispatch, an engine request) writes the busy values when it finds the machine
// idle. A watcher thread writes the idle values after the linger (2 s) without a dispatch or a hold.
// The knobs (sysfs attributes) are root's: `sudo xeno power grant [user]` hands them to a user for this boot. The
// profile is active when every knob is writable, off otherwise.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace xeno {

class PowerProfile {
 public:
  enum State : int { kOff = 0, kBusy = 1, kIdle = 2 };
  enum Profile : int { kToRest = 0, kToBusy = 1, kToIdle = 2 };
  // One sysfs attribute and its value in each profile; an empty value = not written for that profile. Going idle the
  // knobs are written first to last, going busy or to rest last to first: an uncore's min is listed before its max
  // (min must drop first and rise last), the governor before the EPP (EPP is only writable under powersave).
  struct Knob {
    std::string path, rest, busy, idle;
  };
  struct Options {
    std::string root;    // "" = the real sysfs; a test passes a directory that mirrors /sys
    int linger_ms = -1;  // -1 = 2000
    int poll_ms = 0;     // watcher period; 0 = linger / 8, at least 5 ms
    bool warn = false;   // say so when the machine has no knobs or they are not writable (default: quietly off)
    bool adopt = true;  // false: find the knobs and touch nothing (the CLI's one-shot use: set_rest / set_idle / grant)
    bool global = false;  // the process's profile: registered for the dispatch hook and the signal restore
    std::vector<std::string>* trace = nullptr;  // tests: every write as "path=value", in order
  };
  PowerProfile() : PowerProfile(Options()) {}
  explicit PowerProfile(const Options& o);
  ~PowerProfile();
  PowerProfile(const PowerProfile&) = delete;
  PowerProfile& operator=(const PowerProfile&) = delete;

  bool active() const { return state_.load(std::memory_order_relaxed) != kOff; }
  State state() const { return (State)state_.load(std::memory_order_acquire); }
  // Work is being issued (the pool's dispatch path): two relaxed accesses while busy, the busy writes when idle.
  void touch() {
    const int s = state_.load(std::memory_order_relaxed);
    if (s == kOff) return;
    if (s == kIdle) wake();
    touched_.store(1, std::memory_order_relaxed);
  }
  // A span that must stay busy although it may not dispatch for longer than the linger (model load, a request's
  // GPU-only or I/O-only stretches). Counted; the machine goes idle only with no hold and no dispatch.
  void hold();
  void release();
  // Direct control (CLI, tests): write one profile now. Returns the number of failed writes.
  int set_rest();
  int set_idle();

  const std::vector<Knob>& knobs() const { return knobs_; }
  size_t unwritable() const { return unwritable_; }
  uint64_t transitions() const { return n_idle_.load() + n_busy_.load(); }
  double last_switch_ms() const { return last_ms_.load(); }
  std::string describe() const;  // the knobs found and their present values, for `xeno power status`
  // chown every knob to uid (root only); returns the number of failures
  int grant(unsigned uid) const;

  // The process's profile, created on first use (by the pool's constructor at the latest).
  static PowerProfile& global();
  // the uncores' clock while busy, kHz (0: their highest), within each uncore's range; takes effect at once if busy
  void set_uncore_busy(long khz);
  static PowerProfile* global_if_active() { return g_active.load(std::memory_order_relaxed); }

 private:
  void discover(const Options& o);
  int apply(Profile to);  // caller holds mu_
  void wake();
  void watch_loop();
  void install_signals();

  std::vector<Knob> knobs_;
  std::vector<std::string>* trace_ = nullptr;
  size_t unwritable_ = 0;
  int linger_ms_ = 2000, poll_ms_ = 250;
  alignas(64) std::atomic<int> state_{kOff};
  alignas(64) std::atomic<int> touched_{0};  // written by the dispatching thread only
  alignas(64) std::atomic<int> holds_{0};
  std::atomic<uint64_t> n_idle_{0}, n_busy_{0};
  std::atomic<double> last_ms_{0.0};
  std::mutex mu_;  // every apply, hold / release against the watcher's idle decision
  std::condition_variable cv_;
  bool stop_ = false;
  bool is_global_ = false;
  bool dirty_ = false;  // an idle switch moved knobs that only the rest profile puts back (the governors)
  std::thread watcher_;
  static std::atomic<PowerProfile*> g_active;
  friend void power_signal_restore(int);
};

// The dispatch hook: free when no profile is active (one relaxed load of a null pointer).
inline void power_touch() {
  if (PowerProfile* p = PowerProfile::global_if_active()) p->touch();
}
struct PowerHold {
  PowerHold() : p_(&PowerProfile::global()) { p_->hold(); }
  ~PowerHold() { p_->release(); }
  PowerHold(const PowerHold&) = delete;
  PowerHold& operator=(const PowerHold&) = delete;

 private:
  PowerProfile* p_;
};

}  // namespace xeno
