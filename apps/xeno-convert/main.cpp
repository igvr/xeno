// xeno-convert: a Hugging Face DeepSeek-V4.1-Flash checkpoint -> a xeno pack. Every format is exact: MXFP4 experts as
// F4 / F4I, FP8 linears as E8S, bf16 kept, small tensors fp32. --dry-run reads the shard headers only and writes the
// pack's exact manifest with every segment a sparse file of its size (the per-node byte table of a planned pack in
// seconds); F4I experts count their escape-free floor there. --gpu-attn writes a GPU-attention pack (the attention
// projections whole in gpu.bin). A DSV4.1 pack also needs engram_meta.bin (scripts/engram_meta.py).
#include <spdlog/spdlog.h>

#include <algorithm>

#include "convert_dsv4.h"
#include "converter.h"
#include "core/check.h"
#include "core/cli.h"
#include "core/common.h"
#include "core/log.h"
#include "core/trace.h"

using namespace xeno;

namespace {

void add_options(CLI::App& app, ConvertArgs& a, std::string& log_level) {
  app.add_option("--arch", a.arch, "model architecture")->check(CLI::IsMember({"dsv4"}))->capture_default_str();
  app.add_option("--src", a.src, "the checkpoint directory")->required()->check(CLI::ExistingDirectory);
  app.add_option("--out", a.out, "the pack directory")->required();
  app.add_option("--nodes", a.nodes, "memory nodes of the pack")->check(CLI::PositiveNumber)->capture_default_str();
  app.add_option("--node-weights", a.node_weights, "expert row share per node (e.g. 0.85,1,1,1,1,1,1,1: node 0 hosts the OS)")
      ->delimiter(',')
      ->check(CLI::PositiveNumber);
  app.add_flag("--embed-file", a.embed_file, "token embeddings to <pack>/embed.bin, read per token through a row cache");
  app.add_option("--experts", a.experts,
                 "routed expert format: f4, f4i (exact, block scales in-band: ~4.003 bit/w) or plan:<json> (per-expert "
                 "formats, GPU experts, the DDR tier's experts, CEEPUQ-coded experts left out)")
      ->type_name("f4|f4i|plan:<json>")
      ->capture_default_str();
  app.add_option("--drafter-experts", a.drafter_experts, "drafter expert format")->check(CLI::IsMember({"f4", "f4i"}))->capture_default_str();
  app.add_flag("--no-drafter", a.no_drafter, "leave the DSpark drafter out");
  cli::add_range(app, "--layers", a.layer_lo, a.layer_hi, "only these layers");
  app.add_flag("--stream", a.stream, "wait for each shard and its <shard>.done (a concurrent download)");
  app.add_flag("--delete-shards", a.delete_shards, "remove each shard once converted (disks smaller than the model)");
  app.add_option("--threads", a.threads, "converter threads (0 = every core)")->check(CLI::NonNegativeNumber);
  app.add_option_function<std::vector<std::string>>(
         "--ddr-tensors",
         [&a](const std::vector<std::string>& v) {
           a.ddr_tensors_set = true;
           for (const std::string& re : v)
             if (re != "none") a.ddr_tensors.push_back(re);
         },
         "node tensors whose name matches go to the DDR tier (DSV4.1 default '^embed$'; none = no tensor)")
      ->type_name("REGEX|none")
      ->check(cli::Regex)
      ->allow_extra_args(false);
  app.add_flag("--gpu-attn", a.gpu_attn,
               "the main layers' attention matrices whole in the GPU segment: the engine runs the attention on the GPU");
  app.add_flag("--o-split,!--no-o-split", a.o_split,
               "with --gpu-attn: per-group slices of wo_a on the nodes, the CPUs compute part of a decode step's o path "
               "beside the GPU (wo_b stays on the nodes; default on)");
  app.add_option("--gpu-tensors", a.gpu_tensors,
                 "column-parallel linears whose name matches go whole to the GPU segment (e.g. '^l[0-9]+\\.attn\\.wq_b$')")
      ->type_name("REGEX")
      ->check(cli::Regex)
      ->allow_extra_args(false);
  app.add_flag("--dry-run", a.dry_run, "headers only: the exact manifest, every segment a sparse file of its size");
  app.add_option("--engram-reuse", a.engram_reuse, "hard-link DIR/engram_l<L>.bin of the right size instead of writing it")
      ->check(CLI::ExistingDirectory);
  app.add_option_function<std::string>(
         "--engram-rows",
         [&a](const std::string& f) {
           const Json j = Json::parse(read_file(f));
           if (!j.is_object()) throw CLI::ValidationError("--engram-rows", f + ": expected {\"<layer>\": [row, ...]}");
           for (const auto& [k, v] : j.obj()) {
             int layer = 0;
             if (!CLI::detail::lexical_cast(k, layer))
               throw CLI::ValidationError("--engram-rows", f + ": layer \"" + k + "\" is not a number");
             std::vector<int64_t>& rs = a.engram_rows[layer];
             for (const Json& r : v.arr()) rs.push_back(r.i64());
             std::sort(rs.begin(), rs.end());
             rs.erase(std::unique(rs.begin(), rs.end()), rs.end());
           }
         },
         "validation packs: only these rows of the Engram tables ({\"<L>\": [row, ...]}); every other row is a hole of "
         "zeros, exact only for the token sequence the rows were listed for")
      ->check(CLI::ExistingFile);
  app.add_option("--log-level", log_level, "log level (default info; SPDLOG_LEVEL works too)")
      ->check(CLI::IsMember({"trace", "debug", "info", "warn", "error"}));
}

}  // namespace

int main(int argc, char** argv) {
  ConvertArgs a;
  std::string log_level;
  CLI::App app{"xeno-convert: Hugging Face checkpoint (DeepSeek-V4.1-Flash) to a xeno pack", "xeno-convert"};
  add_options(app, a, log_level);
  CLI11_PARSE(app, argc, argv);
  if (!log_level.empty()) log::set_level(log_level);
  g_dry = a.dry_run;
  XENO_CHECK(!a.dry_run || !a.embed_file, "--dry-run: without --embed-file");
  const double t0 = now_sec();
  bool engram = false;
  {
    Converter cv(a);
    for (const std::string& re : a.ddr_tensors) cv.ddr.regex.emplace_back(re);
    ShardSource src(a);
    XENO_CHECK(a.arch == "dsv4", "unknown arch {} (xeno converts DeepSeek-V4.1-Flash: --arch dsv4)", a.arch);
    engram = convert_dsv4(cv, src);
    cv.flush();
    {
      ZoneScopedN("manifest");
      cv.writer().finish();
    }
    for (auto& [k, v] : cv.fmt_bytes) spdlog::info("experts {}: {}", k, human_bytes(v));
    if (cv.f4i.panels)
      spdlog::info("F4I: {:.2f} % of lanes escaped, {:.3f} % of panels wide (plain scales)",
                   100.0 * cv.f4i.escaped / std::max<int64_t>(1, cv.f4i.lanes), 100.0 * cv.f4i.wide / cv.f4i.panels);
  }
  copy_aux(a);
  spdlog::info("conversion finished in {:.1f} min", (now_sec() - t0) / 60);
  // the Engram hash metadata needs the tokenizer's Unicode normalisers and numpy's PCG64: a Python script writes it
  if (engram && !file_exists(a.out + "/engram_meta.bin"))
    spdlog::warn("the pack has Engram layers and needs their hash metadata (the engine refuses it without): run\n"
                 "  python3 scripts/engram_meta.py --ckpt {} --out {}/engram_meta.bin",
                 a.src, a.out);
  return 0;
}
