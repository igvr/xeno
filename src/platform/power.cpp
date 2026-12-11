#include "platform/power.h"

#include <fcntl.h>
#include <fmt/format.h>
#include <glob.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstring>
#include <map>

#include "core/log.h"
#include "core/trace.h"
#include "platform/numa.h"

namespace xeno {

std::atomic<PowerProfile*> PowerProfile::g_active{nullptr};
// Set by the signal path: an idle switch in flight stops writing, so the busy values written by the handler stand.
static std::atomic<int> g_power_quit{0};

// open / write / close only: also called from the signal handler.
static int write_knob(const char* path, const char* val, size_t n) {
  const int fd = open(path, O_WRONLY | O_TRUNC | O_CLOEXEC);
  if (fd < 0) return -1;
  const ssize_t w = write(fd, val, n);
  close(fd);
  return w == (ssize_t)n ? 0 : -1;
}

static std::string read_trim(const std::string& path) {
  std::string s;
  const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) return s;
  char buf[128];
  const ssize_t n = read(fd, buf, sizeof buf);
  close(fd);
  if (n > 0) s.assign(buf, (size_t)n);
  while (!s.empty() && (s.back() == '\n' || s.back() == ' ' || s.back() == '\t')) s.pop_back();
  return s;
}

static std::vector<std::string> glob_paths(const std::string& pattern) {
  std::vector<std::string> v;
  glob_t g{};
  if (glob(pattern.c_str(), 0, nullptr, &g) == 0)
    for (size_t i = 0; i < g.gl_pathc; ++i) v.emplace_back(g.gl_pathv[i]);
  globfree(&g);
  return v;
}

void PowerProfile::discover(const Options& o) {
  const std::string cpu = o.root + "/sys/devices/system/cpu";
  // CPUs: only under intel_pstate (its powersave governor is HWP with the EPP below, not a frequency floor)
  std::vector<std::string> epp;
  if (read_trim(cpu + "/cpu0/cpufreq/scaling_driver") == "intel_pstate") {
    for (const std::string& g : glob_paths(cpu + "/cpu[0-9]*/cpufreq/scaling_governor")) {
      knobs_.push_back({g, "performance", "", "powersave"});  // not switched per request (power.h)
      const std::string e = g.substr(0, g.size() - strlen("scaling_governor")) + "energy_performance_preference";
      if (access(e.c_str(), F_OK) == 0) epp.push_back(e);
    }
    for (const std::string& e : epp)
      knobs_.push_back({e, "", "", "performance"});  // the performance governor implies it
  }
  // Uncores: min before max (see Knob).
  for (const std::string& d : glob_paths(cpu + "/intel_uncore_frequency/package_*_die_*")) {
    const std::string hi = read_trim(d + "/initial_max_freq_khz"), lo = read_trim(d + "/initial_min_freq_khz");
    if (hi.empty() || lo.empty()) continue;
    const std::string &busy = hi,
                      &idle = lo;  // the uncore clock: the hardware's highest while busy, its lowest while idle
    knobs_.push_back({d + "/min_freq_khz", busy, busy, idle});
    knobs_.push_back({d + "/max_freq_khz", busy, busy, idle});
  }
  for (const Knob& k : knobs_) unwritable_ += access(k.path.c_str(), W_OK) != 0;
}

constexpr int kPowerIdleMs = 2000;  // time without work before the machine drops to its idle profile, ms

PowerProfile::PowerProfile(const Options& o) {
  linger_ms_ = o.linger_ms >= 0 ? o.linger_ms : kPowerIdleMs;
  poll_ms_ = o.poll_ms > 0 ? o.poll_ms : std::max(5, linger_ms_ / 8);
  is_global_ = o.global;
  trace_ = o.trace;
  discover(o);
  if (!o.adopt) return;  // the CLI's one-shot use: knobs known, nothing touched, no thread
  if (knobs_.empty()) {
    if (o.warn) spdlog::warn("power profile: this machine has no intel_pstate / intel_uncore_frequency knobs");
    return;
  }
  if (unwritable_) {
    if (o.warn)
      spdlog::warn(
          "power profile off: {} of {} knobs are not writable by this user (once per boot: sudo xeno power "
          "grant)",
          unwritable_, knobs_.size());
    else
      spdlog::debug("power profile off: {} of {} knobs not writable", unwritable_, knobs_.size());
    return;
  }
  // A machine found off its rest profile (a process killed while it waited) is corrected before anything runs on it.
  size_t off_rest = 0;
  for (const Knob& k : knobs_) off_rest += !k.rest.empty() && read_trim(k.path) != k.rest;
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (off_rest)
      apply(kToRest);
    else
      state_.store(kBusy, std::memory_order_release);
  }
  if (off_rest)
    spdlog::info("power profile: {} knobs, idle after {} ms; {} knobs were off the rest profile: set in {:.1f} ms",
                 knobs_.size(), linger_ms_, off_rest, last_ms_.load());
  else
    spdlog::info("power profile: {} knobs, idle after {} ms", knobs_.size(), linger_ms_);
  if (is_global_) {
    g_active.store(this, std::memory_order_release);
    install_signals();
  }
  watcher_ = std::thread([this] { watch_loop(); });
}

PowerProfile::~PowerProfile() {
  if (watcher_.joinable()) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    watcher_.join();
    if (is_global_) g_active.store(nullptr, std::memory_order_release);
    std::lock_guard<std::mutex> lk(mu_);
    if (dirty_ || state_.load() == kIdle) apply(kToRest);  // never leave the machine slow behind us
    spdlog::debug("power profile: {} switches to idle, {} to busy", n_idle_.load(), n_busy_.load());
  }
}

int PowerProfile::apply(Profile to) {
  static const char* const kNames[] = {"rest", "busy", "idle"};
  ZoneScopedN("power profile switch");
  ZoneText(kNames[to], strlen(kNames[to]));
  const auto t0 = std::chrono::steady_clock::now();
  int bad = 0;
  if (to == kToIdle) {
    for (size_t i = 0; i < knobs_.size(); ++i) {
      if (g_power_quit.load(std::memory_order_relaxed)) return bad;  // the process is being terminated: stay as we are
      const Knob& k = knobs_[i];
      // a knob only the rest profile puts back is written by the first idle switch and then left alone
      if (k.idle.empty() || (k.busy.empty() && dirty_)) continue;
      bad += write_knob(k.path.c_str(), k.idle.data(), k.idle.size()) != 0;
      if (trace_) trace_->push_back(k.path + "=" + k.idle);
    }
    dirty_ = true;
    ++n_idle_;
  } else {
    for (size_t i = knobs_.size(); i-- > 0;) {
      const Knob& k = knobs_[i];
      const std::string& v = to == kToRest ? k.rest : k.busy;
      if (v.empty()) continue;
      bad += write_knob(k.path.c_str(), v.data(), v.size()) != 0;
      if (trace_) trace_->push_back(k.path + "=" + v);
    }
    if (to == kToRest) dirty_ = false;
    ++n_busy_;
  }
  state_.store(to == kToIdle ? kIdle : kBusy, std::memory_order_release);
  last_ms_.store(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  if (bad)
    spdlog::warn("power profile: {} writes failed going to {}", bad, kNames[to]);
  else
    spdlog::debug("power profile: {} in {:.2f} ms", kNames[to], last_ms_.load());
  return bad;
}

void PowerProfile::wake() {
  std::lock_guard<std::mutex> lk(mu_);
  if (state_.load(std::memory_order_acquire) == kIdle) apply(kToBusy);
}

void PowerProfile::hold() {
  if (!active()) return;
  std::lock_guard<std::mutex> lk(mu_);  // against the watcher deciding "idle" between the count and the switch
  holds_.fetch_add(1, std::memory_order_acq_rel);
  if (state_.load(std::memory_order_acquire) == kIdle) apply(kToBusy);
}

void PowerProfile::release() {
  if (!active()) return;
  touched_.store(1, std::memory_order_relaxed);  // the linger starts at the end of the hold
  holds_.fetch_sub(1, std::memory_order_acq_rel);
}

int PowerProfile::set_rest() {
  std::lock_guard<std::mutex> lk(mu_);
  return apply(kToRest);
}
int PowerProfile::set_idle() {
  std::lock_guard<std::mutex> lk(mu_);
  dirty_ = false;  // a one-shot write puts every idle value down
  return apply(kToIdle);
}

void PowerProfile::watch_loop() {
  trace::name_thread("power");
  unpin_thread();  // created by a pinned thread (worker 0's CPU): do not wake up on a worker's core
  std::unique_lock<std::mutex> lk(mu_);
  int quiet = 0;
  while (!stop_) {
    cv_.wait_for(lk, std::chrono::milliseconds(poll_ms_));
    if (stop_) break;
    if (state_.load(std::memory_order_acquire) != kBusy || holds_.load(std::memory_order_acquire) > 0 ||
        touched_.exchange(0, std::memory_order_relaxed)) {
      quiet = 0;
      continue;
    }
    if ((quiet += poll_ms_) >= linger_ms_) {
      apply(kToIdle);
      quiet = 0;
    }
  }
}

// Async-signal-safe: the knob table is immutable after construction; open / write / close / raise only.
void power_signal_restore(int sig) {
  g_power_quit.store(1, std::memory_order_relaxed);
  if (PowerProfile* p = PowerProfile::g_active.load(std::memory_order_relaxed))
    for (size_t i = p->knobs_.size(); i-- > 0;) {
      const PowerProfile::Knob& k = p->knobs_[i];
      if (!k.rest.empty() && (p->dirty_ || !k.busy.empty())) write_knob(k.path.c_str(), k.rest.data(), k.rest.size());
    }
  raise(sig);  // SA_RESETHAND put the default action back: delivered when this handler returns
}

void PowerProfile::install_signals() {
  // Every signal whose default action ends the process: SIGPIPE too (a test piped into `head` dies of it) and the
  // faults (the handler returns into the faulting instruction with the default action back: the same core dump).
  for (int sig : {SIGTERM, SIGINT, SIGHUP, SIGQUIT, SIGABRT, SIGPIPE, SIGALRM, SIGUSR1, SIGUSR2, SIGXCPU, SIGSEGV,
                  SIGBUS, SIGFPE, SIGILL}) {
    struct sigaction old{};
    if (sigaction(sig, nullptr, &old) != 0 || old.sa_handler != SIG_DFL)
      continue;  // the application's own handler stays
    struct sigaction sa{};
    sa.sa_handler = power_signal_restore;
    sa.sa_flags = SA_RESETHAND;
    sigemptyset(&sa.sa_mask);
    sigaction(sig, &sa, nullptr);
  }
}

int PowerProfile::grant(unsigned uid) const {
  int bad = 0;
  for (const Knob& k : knobs_) bad += chown(k.path.c_str(), (uid_t)uid, (gid_t)-1) != 0;
  return bad;
}

std::string PowerProfile::describe() const {
  std::map<std::string, int> gov, epp;
  std::string unc;
  for (const Knob& k : knobs_) {
    const std::string v = read_trim(k.path);
    if (k.path.size() > 16 && !k.path.compare(k.path.size() - 16, 16, "scaling_governor"))
      ++gov[v];
    else if (k.path.find("energy_performance_preference") != std::string::npos)
      ++epp[v];
    else
      unc += fmt::format("  {} = {} (rest and busy {}, idle {})\n", k.path, v, k.rest, k.idle);
  }
  std::string s = fmt::format("power profile: {} knobs, {} not writable by this user\n", knobs_.size(), unwritable_);
  auto line = [&](const char* name, const std::map<std::string, int>& m) {
    if (m.empty()) return;
    s += fmt::format("  {}:", name);
    for (auto& kv : m) s += fmt::format(" {} x {}", kv.second, kv.first);
    s += "\n";
  };
  line("governor (rest performance; powersave from the first wait on)", gov);
  line("EPP (performance in every profile)", epp);
  return s + unc;
}

void PowerProfile::set_uncore_busy(long khz) {
  std::lock_guard<std::mutex> lk(mu_);
  for (Knob& k : knobs_) {
    if (k.path.find("/intel_uncore_frequency/") == std::string::npos) continue;
    const long hi = std::stol(k.rest), lo = std::stol(k.idle);  // (an uncore's rest is its highest, idle its lowest)
    k.busy = std::to_string(khz > 0 ? std::clamp(khz, lo, hi) : hi);
  }
  if (state_.load(std::memory_order_relaxed) == kBusy) apply(kToBusy);
}

PowerProfile& PowerProfile::global() {
  static PowerProfile p([] {
    Options o;
    o.global = true;
    return o;
  }());
  return p;
}

}  // namespace xeno
