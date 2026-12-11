// xeno topo (the NUMA topology as the engine sees it) and xeno power (the machine's power profile).
#include <fmt/format.h>
#include <pwd.h>

#include <cstdlib>
#include <memory>

#include "commands.h"
#include "core/check.h"
#include "platform/numa.h"
#include "platform/power.h"

namespace xeno::tool {

namespace {

int power_cmd(const std::string& sub, const std::string& user) {
  PowerProfile::Options o;
  o.warn = true;
  o.adopt = false;  // look, do not touch
  PowerProfile p(o);
  if (p.knobs().empty()) {
    fmt::print("power profile: no intel_pstate / intel_uncore_frequency knobs on this machine\n");
    return sub == "status" ? 0 : 1;
  }
  if (sub == "status") {
    fmt::print("{}", p.describe());
    return 0;
  }
  if (sub == "grant") {
    unsigned uid = 0;
    if (!user.empty()) {
      const passwd* pw = getpwnam(user.c_str());
      XENO_CHECK(pw, "no user {}", user);
      uid = pw->pw_uid;
    } else {
      XENO_CHECK(getenv("SUDO_UID"), "usage: sudo xeno power grant [USER]");
      uid = (unsigned)atoi(getenv("SUDO_UID"));
    }
    const int bad = p.grant(uid);
    fmt::print("power profile: {} knobs handed to uid {}{}\n", p.knobs().size() - (size_t)bad, uid,
               bad ? " (the rest failed: run as root)" : "");
    return bad ? 1 : 0;
  }
  const int bad = sub == "perf" ? p.set_rest() : p.set_idle();
  fmt::print("power profile: {} profile written in {:.1f} ms{}\n", sub == "perf" ? "rest (performance)" : "idle",
             p.last_switch_ms(), bad ? fmt::format(", {} writes failed (sudo xeno power grant)", bad) : std::string());
  return bad ? 1 : 0;
}

}  // namespace

Subcommand add_topo(CLI::App& app) {
  struct Args {
    bool map = false;
    TopologyOptions machine;
  };
  auto a = std::make_shared<Args>();
  CLI::App& topo = *app.add_subcommand("topo", "NUMA topology as xeno sees it (with the Machine options given)");
  topo.add_flag("--map", a->map, "one line per node for scripts");
  add_machine_options(topo, a->machine);
  return {&topo, [a] {
            configure_topology(a->machine);
            const Topology& t = topology();
            if (!a->map) {
              fmt::print("{}", t.describe());
              return 0;
            }
            for (auto& n : t.nodes)
              fmt::print("node {} mem {} cpu {} ddr {} socket {} cores {}\n", n.id, n.os_node, n.cpu_node, n.ddr_node,
                         n.socket, n.cpus.size());
            return 0;
          }};
}

Subcommand add_power(CLI::App& app) {
  struct Args {
    std::string sub = "status", user;
  };
  auto a = std::make_shared<Args>();
  CLI::App& power = *app.add_subcommand(
      "power",
      "the machine's power profile (platform/power.h): show the knobs, write the rest (performance) / the idle profile "
      "now, or (as root) hand the knobs to USER for this boot so the engine switches them itself");
  power.add_option("action", a->sub)->check(CLI::IsMember({"status", "perf", "save", "grant"}))->capture_default_str();
  power.add_option("user", a->user, "grant: the user (default: $SUDO_UID)");
  return {&power, [a] { return power_cmd(a->sub, a->user); }};
}

}  // namespace xeno::tool
