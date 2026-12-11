// The engine's command line: the options every tool that builds an Engine shares (xeno, xeno-server), so one name
// means one thing everywhere. A pack directory may carry serve.json with what belongs to it — the options below by
// their names without the dashes, e.g. {"ceepuq": "ceepuq", "ceepuq-tables": "ceepuq_tables_s256.bin", "ceepuq-plan":
// "...", "context": 1048576, "prefill-chunk": 2048}; paths relative to the pack directory. The command line wins.
// Two more groups are command line only: Machine (the topology options, applied before the topology is first built)
// and Debug (aids for an A/B or a profiler; serving leaves them off).
#pragma once
#include "core/cli.h"
#include "platform/numa.h"
#include "runtime/engine.h"

namespace xeno {

class EngineCli {
 public:
  // Adds the engine options to `app`, bound to `eo`; a value already in `eo` is the tool's default. When `app` has
  // parsed its command line, serve.json fills the options it left out (a bad or unknown setting is a CLI::ConfigError).
  EngineCli(CLI::App& app, EngineOptions& eo);

 private:
  void apply_serve_json();
  CLI::App& app_;
  EngineOptions& eo_;
  TopologyOptions topo_;
  bool no_drafter_ = false, no_cuda_graphs_ = false, perf_map_ = false;
};

// The Machine options (--threads, --nodes, --housekeeping-cpus) bound to `o`; the caller applies them with
// configure_topology once the command line is parsed (EngineCli does).
void add_machine_options(CLI::App& app, TopologyOptions& o);

// --log-level trace|debug|info|warn|error, applied as soon as it is parsed (log::set_level)
CLI::Option* add_log_level(CLI::App& app);

}  // namespace xeno
