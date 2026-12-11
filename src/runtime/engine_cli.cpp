#include "runtime/engine_cli.h"

#include "kernels/cuda/cuda_trace.h"

#include <filesystem>

#include "core/common.h"
#include "core/json.h"
#include "core/log.h"
#include "kernels/cpu/brgemm.h"

namespace xeno {

namespace {
// serve.json's relative paths name files in the pack directory (normalised: the plan's path names the tiers' state
// file beside it and enters the conversation store's fingerprint)
bool is_path_setting(const std::string& name, const std::string& v) {
  for (const char* n : {"ceepuq", "ceepuq-tables", "ceepuq-plan", "engram-meta", "store-dir"})
    if (name == n) return true;
  return name == "tier-state" && v != "off" && v != "auto";
}
const char* const kGroup = "Engine options (a pack's serve.json may hold them; the command line wins)";
const char* const kMachineGroup = "Machine";
const char* const kDebugGroup = "Debug";
}  // namespace

EngineCli::EngineCli(CLI::App& app, EngineOptions& eo) : app_(app), eo_(eo) {
  auto add = [&](const std::string& name, auto& var, const std::string& desc) {
    return app.add_option(name, var, desc)->group(kGroup);
  };
  add("--pack", eo.pack_dir, "the model pack")->required()->check(CLI::ExistingDirectory);
  add("--ceepuq", eo.ceepuq_dir, "CEEPUQ records of the routed experts (layer files L<l>.ceepuq)")
      ->check(CLI::ExistingDirectory);
  add("--ceepuq-tables", eo.ceepuq_tables, "the tables those records were encoded with")->check(CLI::ExistingFile);
  add("--ceepuq-plan", eo.ceepuq_plan, "the placement plan: which experts start in the DDR tier")
      ->check(CLI::ExistingFile);
  add("--ceepuq-layers", eo.ceepuq_layers,
      "only these layers' experts as CEEPUQ, e.g. 3,5-9 (default: every layer with a file)")
      ->type_name("LIST");
  add("--tier-state", eo.tier_state, "keep the experts' HBM / DDR residency across runs (auto: <plan>.tiers)")
      ->type_name("off|auto|PATH")
      ->capture_default_str();
  add("--context", eo.max_seq,
      "positions a conversation can reach; 0 = the most there is room for (CPU attention: node memory; GPU attention: "
      "the "
      "model's limit, memory is taken as it grows)")
      ->check(CLI::NonNegativeNumber)
      ->capture_default_str();
  add("--gpu-context-mb", eo.gpu_context_mb,
      "GPU memory for the conversations' KV state, all of them together (890 B per position: 1024 holds one "
      "conversation of "
      "1M or several shorter ones); 0 = all the device has left beside the weights. Every GPU expert stays on the "
      "device.")
      ->check(CLI::NonNegativeNumber)
      ->capture_default_str();
  add("--prefill-chunk", eo.max_chunk, "rows per prefill forward (0 = 512 with AMX, else 256)")
      ->check(CLI::NonNegativeNumber)
      ->capture_default_str();
  add("--prefill-keep", eo.prefill_keep,
      "APPROXIMATE: a prefill of more than N new tokens runs the upper layers on its last N rows only (0 = exact, the "
      "default)")
      ->check(CLI::NonNegativeNumber)
      ->capture_default_str();
  add("--o-share", eo.o_share,
      "a pack with FP8 attention on the GPU: in one-row steps the CPUs compute N of the 8 groups of the output "
      "projections, "
      "with the GPU's own sums (the same output bits). Faster decode without drafts, for about 50 MB of node memory "
      "per group "
      "and node (0: none)")
      ->check(CLI::NonNegativeNumber)
      ->capture_default_str();
  add("--uncore-busy", eo.uncore_busy_mhz,
      "the uncores' clock in MHz while the engine works (0: their highest). Where the packages run at their power "
      "limit, "
      "a lower clock leaves the watts to the cores: measure it per machine and pack (scripts/bench.sh)")
      ->check(CLI::NonNegativeNumber)
      ->capture_default_str();
  app.add_option_function<std::pair<double, double>>(
         "--spec-clock",
         [&eo](const std::pair<double, double>& v) { eo.spec_clock_row = v.first, eo.spec_clock_draft = v.second; },
         "the pack's step costs in one-row steps (+ROW per verified draft, +DRAFT for the drafter's call): the draft "
         "lengths "
         "of bench runs")
      ->delimiter(',')
      ->type_name("ROW,DRAFT")
      ->default_str(CLI::detail::to_string(eo.spec_clock_row) + "," + CLI::detail::to_string(eo.spec_clock_draft))
      ->group(kGroup);
  add("--store-dir", eo.park_dir,
      "conversation store on disk: parked conversations resume from it, also after a restart")
      ->type_name("DIR");
  add("--store-gb", eo.park_disk_gb, "its size (default: half of what DIR holds plus the free space)")
      ->check(CLI::NonNegativeNumber);
  add("--store-ram-gb", eo.park_gb, "the store's DDR tier (default: most of the DDR the model leaves)")
      ->check(CLI::NonNegativeNumber);
  add("--engram-meta", eo.engram_meta, "Engram metadata (default <pack>/engram_meta.bin)")->check(CLI::ExistingFile);
  add("--engram-cache-rows", eo.engram_cache_rows, "Engram rows cached in DDR per table (a power of two)")
      ->check(CLI::Validator(
          [](std::string& v) -> std::string {
            size_t n = 0;
            return CLI::detail::lexical_cast(v, n) && n && !(n & (n - 1)) ? std::string()
                                                                          : "\"" + v + "\" is not a power of two";
          },
          "POW2", "PowerOfTwo"))
      ->capture_default_str();
  add("--load", eo.load, "read the pack into node memory (direct) or map it (mmap)")
      ->transform(CLI::CheckedTransformer(
          std::map<std::string, LoadMode>{{"direct", LoadMode::Direct}, {"mmap", LoadMode::Mmap}}));
  app.add_flag("--no-drafter", no_drafter_, "leave the DSpark drafter out (no model drafts; frees its memory)")
      ->group(kGroup);
  cli::add_range(app, "--layers", eo.layer_lo, eo.layer_hi, "run a layer range (validation packs)")->group(kGroup);
  add_machine_options(app, topo_);
  app.add_flag("--checksum", eo.checksum,
               "hash every forward's last rows and the drafter's windows, printed to stderr at exit: the bit-identity "
               "check of an A/B")
      ->group(kDebugGroup);
  app.add_flag("--no-cuda-graphs", no_cuda_graphs_,
               "launch the GPU's step kernels one by one instead of as CUDA graphs (nsys / ncu see every launch)")
      ->group(kDebugGroup);
  app.add_flag_callback("--trace-gpu", [] { trace::gpu_trace_enable(true); },
                        "Tracy builds: record every GPU kernel and copy (CUPTI) while a profiler is connected. Slows "
                        "the GPU path several times; the CPU zones show GPU submits and waits without it")
      ->group(kDebugGroup);
  app.add_flag("--perf-map", perf_map_,
               "name the generated AMX kernels in /tmp/perf-<pid>.map (perf report resolves samples in them)")
      ->group(kDebugGroup);
  app.parse_complete_callback([this] {
    apply_serve_json();
    eo_.drafter = !no_drafter_;
    eo_.cuda_graphs = !no_cuda_graphs_;
    if (perf_map_) brgemm_perf_map(true);
    configure_topology(topo_);
  });
}

void add_machine_options(CLI::App& app, TopologyOptions& o) {
  app.add_option("--threads", o.threads, "cap the worker threads, round-robin over the nodes (default: one per core)")
      ->check(CLI::PositiveNumber)
      ->group(kMachineGroup);
  app.add_option("--nodes", o.nodes, "only the cores of these kernel NUMA nodes (default: every node)")
      ->type_name("LIST")
      ->group(kMachineGroup);
  app.add_option("--housekeeping-cpus", o.housekeeping_cpus,
                 "CPUs that run no worker (nor do their SMT siblings): HTTP, power watcher and Engram I/O threads run "
                 "there")
      ->type_name("LIST")
      ->group(kMachineGroup);
}

CLI::Option* add_log_level(CLI::App& app) {
  return app
      .add_option_function<std::string>(
          "--log-level", [](const std::string& level) { log::set_level(level); },
          "log messages of this level and above (default: info, or $SPDLOG_LEVEL)")
      ->check(CLI::IsMember({"trace", "debug", "info", "warn", "error"}))
      ->trigger_on_parse();
}

void EngineCli::apply_serve_json() {
  const std::string f = eo_.pack_dir + "/serve.json";
  if (!file_exists(f)) return;
  Json j;
  try {
    j = Json::parse(read_file(f));
  } catch (const std::exception& e) {
    throw CLI::ConfigError(f + ": " + e.what());
  }
  if (!j.is_object()) throw CLI::ConfigError(f + ": not a JSON object");
  for (const auto& [k, v] : j.obj()) {
    CLI::Option* op = k == "pack" ? nullptr : app_.get_option_no_throw("--" + k);
    if (!op || op->get_group() != kGroup) throw CLI::ConfigError(f + ": unknown setting \"" + k + "\"");
    if (!op->empty()) continue;  // the command line's
    std::string text = v.is_string() ? v.str() : v.dump();
    if (text.empty()) continue;  // "" leaves the setting unset
    if (is_path_setting(k, text) && !text.empty() && text[0] != '/')
      text = std::filesystem::path(eo_.pack_dir + "/" + text).lexically_normal().string();
    try {
      op->add_result(text);
      op->run_callback();
    } catch (const CLI::Error& e) {
      throw CLI::ConfigError(f + ": " + e.what());
    }
  }
}

}  // namespace xeno
