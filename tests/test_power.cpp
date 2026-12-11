// platform/power.h against a directory that mirrors the sysfs knobs: discovery, the three profiles and their write
// order (the governor moves once, the uncores at every switch), the linger, holds, the as-found correction, the restore
// at destruction, a process that never waits, the off cases. No machine setting is touched (every profile here has a
// root other than "").
//   build/tests/test_power      ends with "POWER OK"
#include <fmt/format.h>
#include <sys/stat.h>
#include <unistd.h>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <thread>

#include "core/check.h"
#include "core/common.h"
#include "platform/power.h"

using namespace xeno;

static void put(const std::string& path, const std::string& v) {
  std::ofstream f(path);
  XENO_CHECK(f.good(), "cannot write {}", path);
  f << v << "\n";
}
static std::string get(const std::string& path) {
  std::ifstream f(path);
  std::string s;
  std::getline(f, s);
  return s;
}
static void mkdirs(const std::string& p) {
  for (size_t i = 1; i <= p.size(); ++i)
    if (i == p.size() || p[i] == '/') mkdir(p.substr(0, i).c_str(), 0755);
}
static const int kCpus = 6, kPkgs = 2;
static std::string cpu_dir(const std::string& r, int c) {
  return r + "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/cpufreq";
}
static std::string unc_dir(const std::string& r, int p) {
  return r + fmt::format("/sys/devices/system/cpu/intel_uncore_frequency/package_{:02}_die_{:02}", p, p);
}
static void make_tree(const std::string& r, const char* driver = "intel_pstate") {
  for (int c = 0; c < kCpus; ++c) {
    mkdirs(cpu_dir(r, c));
    put(cpu_dir(r, c) + "/scaling_driver", driver);
    put(cpu_dir(r, c) + "/scaling_governor", "performance");
    put(cpu_dir(r, c) + "/energy_performance_preference", "performance");
  }
  for (int p = 0; p < kPkgs; ++p) {
    mkdirs(unc_dir(r, p));
    put(unc_dir(r, p) + "/initial_max_freq_khz", "2500000");
    put(unc_dir(r, p) + "/initial_min_freq_khz", "800000");
    put(unc_dir(r, p) + "/max_freq_khz", "2500000");
    put(unc_dir(r, p) + "/min_freq_khz", "2500000");
  }
}
static bool all_cpus(const std::string& r, const char* file, const char* want) {
  for (int c = 0; c < kCpus; ++c)
    if (get(cpu_dir(r, c) + "/" + file) != want) return false;
  return true;
}
static bool all_unc(const std::string& r, const char* want) {
  for (int p = 0; p < kPkgs; ++p)
    if (get(unc_dir(r, p) + "/min_freq_khz") != want || get(unc_dir(r, p) + "/max_freq_khz") != want) return false;
  return true;
}
static void sleep_ms(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }
static bool wait_state(PowerProfile& p, PowerProfile::State s, int ms) {
  for (int t = 0; t < ms; t += 2) {
    if (p.state() == s) return true;
    sleep_ms(2);
  }
  return p.state() == s;
}
static long idx(const std::vector<std::string>& tr, const std::string& entry) {
  for (size_t i = 0; i < tr.size(); ++i)
    if (tr[i] == entry) return (long)i;
  return -1;
}

int main() {
  char tmpl[] = "/tmp/xeno_power_XXXXXX";
  XENO_CHECK(mkdtemp(tmpl), "mkdtemp");
  const std::string base = tmpl;
  int n = 0;

  {  // 1. discovery, no write on a machine already in the busy profile, idle after the linger, order of the idle writes
    const std::string r = base + "/a";
    make_tree(r);
    std::vector<std::string> tr;
    PowerProfile::Options o;
    o.root = r, o.linger_ms = 60, o.poll_ms = 5, o.warn = true, o.trace = &tr;
    PowerProfile p(o);
    XENO_CHECK(p.active() && p.state() == PowerProfile::kBusy, "active and busy at start");
    XENO_CHECK(p.knobs().size() == (size_t)(2 * kCpus + 2 * kPkgs), "knobs {}", p.knobs().size());
    XENO_CHECK(p.transitions() == 0 && tr.empty(), "no write when the machine is already busy");
    XENO_CHECK(wait_state(p, PowerProfile::kIdle, 1000), "idle after the linger");
    XENO_CHECK(all_cpus(r, "scaling_governor", "powersave") &&
                   all_cpus(r, "energy_performance_preference", "performance") && all_unc(r, "800000"),
               "idle values");
    XENO_CHECK(tr.size() == (size_t)(2 * kCpus + 2 * kPkgs), "first idle switch writes every knob");
    for (int c = 0; c < kCpus; ++c)  // EPP is only writable under powersave: governor first
      XENO_CHECK(idx(tr, cpu_dir(r, c) + "/scaling_governor=powersave") >= 0 &&
                     idx(tr, cpu_dir(r, c) + "/scaling_governor=powersave") <
                         idx(tr, cpu_dir(r, c) + "/energy_performance_preference=performance"),
                 "governor before EPP");
    for (int k = 0; k < kPkgs; ++k)  // lowering: min first
      XENO_CHECK(idx(tr, unc_dir(r, k) + "/min_freq_khz=800000") >= 0 &&
                     idx(tr, unc_dir(r, k) + "/min_freq_khz=800000") < idx(tr, unc_dir(r, k) + "/max_freq_khz=800000"),
                 "uncore min before max going idle");
    ++n;

    // 2. a dispatch brings the uncores back at once (raising: max first) and writes nothing else: the governor stays
    tr.clear();
    p.touch();
    XENO_CHECK(p.state() == PowerProfile::kBusy, "busy after touch");
    XENO_CHECK(all_cpus(r, "scaling_governor", "powersave") && all_unc(r, "2500000"), "busy values");
    XENO_CHECK(tr.size() == (size_t)(2 * kPkgs), "going busy writes the uncores only ({} writes)", tr.size());
    for (int k = 0; k < kPkgs; ++k)
      XENO_CHECK(
          idx(tr, unc_dir(r, k) + "/max_freq_khz=2500000") >= 0 &&
              idx(tr, unc_dir(r, k) + "/max_freq_khz=2500000") < idx(tr, unc_dir(r, k) + "/min_freq_khz=2500000"),
          "uncore max before min going busy");
    ++n;

    // 3. dispatches keep it busy across several lingers; a hold keeps it busy without dispatches
    for (int i = 0; i < 40; ++i) {
      p.touch();
      sleep_ms(5);
    }
    XENO_CHECK(p.state() == PowerProfile::kBusy, "busy while dispatching");
    p.hold();
    sleep_ms(250);
    XENO_CHECK(p.state() == PowerProfile::kBusy, "busy under a hold");
    tr.clear();
    p.release();
    XENO_CHECK(wait_state(p, PowerProfile::kIdle, 1000), "idle after the hold");
    XENO_CHECK(tr.size() == (size_t)(2 * kPkgs) && all_unc(r, "800000"),
               "a later idle switch writes the uncores only ({} writes)", tr.size());
    p.hold();  // a hold on an idle machine wakes it
    XENO_CHECK(p.state() == PowerProfile::kBusy && all_unc(r, "2500000"), "hold wakes");
    p.release();
    XENO_CHECK(wait_state(p, PowerProfile::kIdle, 1000), "idle again");
    ++n;
  }  // 4. destroyed while idle: the rest profile is written back, governors included
  XENO_CHECK(all_cpus(base + "/a", "scaling_governor", "performance") && all_unc(base + "/a", "2500000"),
             "restored at destruction");
  ++n;

  {  // 4a. the engine's busy uncore clock (set_uncore_busy): written at once while busy, used by later busy switches,
     // clamped to the uncore's range (0: its highest); the rest profile keeps the highest
    const std::string r = base + "/u";
    make_tree(r);
    PowerProfile::Options o;
    o.root = r, o.linger_ms = 60, o.poll_ms = 5;
    {
      PowerProfile p(o);
      p.set_uncore_busy(1800000);
      XENO_CHECK(p.state() == PowerProfile::kBusy && all_unc(r, "1800000"), "the busy clock written at once");
      XENO_CHECK(wait_state(p, PowerProfile::kIdle, 1000) && all_unc(r, "800000"), "idle");
      p.hold();
      XENO_CHECK(all_unc(r, "1800000"), "a later busy switch at the set clock");
      p.set_uncore_busy(9000000);
      XENO_CHECK(all_unc(r, "2500000"), "above the range: the highest");
      p.set_uncore_busy(100);
      XENO_CHECK(all_unc(r, "800000"), "below the range: the lowest");
      p.set_uncore_busy(0);
      XENO_CHECK(all_unc(r, "2500000"), "0: the highest");
      p.set_uncore_busy(1800000);
      p.release();
      XENO_CHECK(wait_state(p, PowerProfile::kIdle, 1000), "idle again");
    }
    XENO_CHECK(all_unc(r, "2500000"), "rest profile at destruction");
    ++n;
  }

  {  // 4b. destroyed while busy after a wait: the governors still go back; a process that never waited writes nothing
    const std::string r = base + "/g";
    make_tree(r);
    std::vector<std::string> tr;
    PowerProfile::Options o;
    o.root = r, o.linger_ms = 40, o.poll_ms = 5, o.warn = true, o.trace = &tr;
    {
      PowerProfile p(o);
      XENO_CHECK(wait_state(p, PowerProfile::kIdle, 1000), "idle");
      p.touch();
      XENO_CHECK(p.state() == PowerProfile::kBusy && all_cpus(r, "scaling_governor", "powersave"),
                 "busy, governor left");
    }
    XENO_CHECK(all_cpus(r, "scaling_governor", "performance") && all_unc(r, "2500000"),
               "rest profile after a busy exit");
    tr.clear();
    o.linger_ms = 100000;
    {
      PowerProfile p(o);
      for (int i = 0; i < 100; ++i) p.touch();
      p.hold();
      p.release();
    }
    XENO_CHECK(tr.empty(), "a process that never waits writes nothing ({} writes)", tr.size());
    ++n;
  }

  {  // 5. found outside the busy profile (a process killed while idle): corrected in the constructor
    const std::string r = base + "/b";
    make_tree(r);
    put(cpu_dir(r, 3) + "/scaling_governor", "powersave");
    put(unc_dir(r, 1) + "/max_freq_khz", "800000");
    put(unc_dir(r, 1) + "/min_freq_khz", "800000");
    PowerProfile::Options o;
    o.root = r, o.linger_ms = 100000;
    PowerProfile p(o);
    XENO_CHECK(p.active() && p.transitions() == 1, "one corrective switch");
    XENO_CHECK(all_cpus(r, "scaling_governor", "performance") && all_unc(r, "2500000"), "corrected");
    ++n;
  }

  {  // 6. the one-shot use of the CLI: nothing touched by the constructor or the destructor
    const std::string r = base + "/c";
    make_tree(r);
    PowerProfile::Options o;
    o.root = r, o.warn = true, o.adopt = false;
    {
      PowerProfile p(o);
      XENO_CHECK(!p.active() && p.knobs().size() == (size_t)(2 * kCpus + 2 * kPkgs), "knobs without adoption");
      XENO_CHECK(p.set_idle() == 0 && all_unc(r, "800000") && all_cpus(r, "scaling_governor", "powersave"), "set_idle");
    }
    XENO_CHECK(all_unc(r, "800000"), "one-shot idle stays idle");
    {
      PowerProfile p(o);
      XENO_CHECK(p.set_rest() == 0, "set_rest");
    }
    XENO_CHECK(all_unc(r, "2500000") && all_cpus(r, "scaling_governor", "performance"), "one-shot rest");
    ++n;
  }

  {  // 7. off: on another cpufreq driver without uncores, with a knob that is not writable
    PowerProfile::Options o;
    const std::string r2 = base + "/e";
    for (int c = 0; c < kCpus; ++c) {
      mkdirs(cpu_dir(r2, c));
      put(cpu_dir(r2, c) + "/scaling_driver", "amd-pstate-epp");
      put(cpu_dir(r2, c) + "/scaling_governor", "performance");
    }
    o.root = r2;
    PowerProfile none(o);
    XENO_CHECK(!none.active() && none.knobs().empty(), "no knobs on another driver");
    if (geteuid() != 0) {
      const std::string r3 = base + "/f";
      make_tree(r3);
      chmod((unc_dir(r3, 0) + "/max_freq_khz").c_str(), 0444);
      o.root = r3;
      PowerProfile ro(o);
      XENO_CHECK(!ro.active() && ro.unwritable() == 1, "a read-only knob turns the profile off");
      ro.touch();
      XENO_CHECK(all_cpus(r3, "scaling_governor", "performance"), "nothing written");
    }
    ++n;
  }

  std::error_code ec;
  std::filesystem::remove_all(base, ec);
  if (ec) fmt::print("could not remove {}: {}\n", base, ec.message());
  fmt::print("POWER OK ({} groups)\n", n);
  return 0;
}
