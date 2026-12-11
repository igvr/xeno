// xeno-gguf: a GGUF quant of DeepSeek-V4.1-Flash -> a xeno pack that is its manifest only. The tensors are made at
// load from the GGUF files' rows (io/pack.h PackSrc): nothing is requantised and no weight is written to disk. The
// sources: a Strata model directory (--strata: models/<quant>/, packs/<quant>/{pack-source.json, tokenizer/,
// expert-profile.bin}) or the model's shards (--model) plus the drafter and Engram GGUFs.
#include <spdlog/spdlog.h>

#include <cstdio>
#include <map>

#include "builder.h"
#include "core/check.h"
#include "core/cli.h"
#include "core/common.h"
#include "core/log.h"
#include "core/trace.h"

using namespace xeno;

namespace {

void add_options(CLI::App& app, GgufArgs& a, std::string& log_level) {
  auto one = app.add_option_group("source");
  one->add_option("--strata", a.strata, "a Strata model directory")->check(CLI::ExistingDirectory);
  one->add_option("--model", a.model, "the first shard, or the directory of the shards")->check(CLI::ExistingPath);
  one->require_option(1, 2);
  app.add_option("--drafter", a.drafter, "the DSpark drafter GGUF")->check(CLI::ExistingFile);
  app.add_option("--engram", a.engram, "the Engram GGUF")->check(CLI::ExistingFile);
  app.add_option("--out", a.out, "the pack directory");
  app.add_option("--nodes", a.nodes, "memory nodes of the pack")->check(CLI::PositiveNumber)->capture_default_str();
  cli::add_range(app, "--layers", a.layer_lo, a.layer_hi, "only these layers");
  app.add_flag("--no-drafter", a.no_drafter, "leave the drafter out");
  app.add_flag("--no-top", a.no_top, "leave the embedding and the head out");
  app.add_option("--profile", a.profile,
                 "routing counts, uint32 [layers][experts] (Strata's expert-profile.bin): what does not fit goes to DDR "
                 "coldest first (without it: by index)")
      ->check(CLI::ExistingFile);
  app.add_option("--node-gb", a.node_gb,
                 "the pack's node-memory budget per node, one value or one per node (default 15.9: a 16 GiB HBM node less "
                 "the activations, KV and runtime the engine's fit table counts)")
      ->delimiter(',')
      ->check(CLI::PositiveNumber)
      ->type_name("G[,G..]");
  app.add_option("--ddr-experts", a.ddr_experts, "no DDR tier / every routed expert there (tests)")->check(CLI::IsMember({"none", "all"}));
  app.add_flag("--gpu-attn", a.gpu_attn,
               "the main layers' attention matrices whole in the GPU segment: the engine runs the attention on the GPU");
  app.add_flag("--o-split,!--no-o-split", a.o_split,
               "with --gpu-attn: per-group slices of wo_a on the nodes, the CPUs compute part of a decode step's o path "
               "beside the GPU (+0.25 GB per node; default on)");
  app.add_option("--gpu-experts", a.gpu_experts_gb,
                 "GB of the main layers' shared experts, then the hottest routed experts, whole in the GPU segment (the "
                 "engine runs them on the GPU)")
      ->check(CLI::NonNegativeNumber);
  app.add_option("--tokenizer", a.tokenizer, "tokenizer.json (+ tokenizer_config.json, chat_template.jinja) to copy into the pack")
      ->check(CLI::ExistingDirectory);
  app.add_option("--engram-pack", a.engram_pack,
                 "the Engram rows from that pack's row files (the checkpoint's e4m3 tables) instead of the GGUF's, and its "
                 "engram_meta.bin when the GGUF has no hash metadata; a missing shard of the model is then skipped")
      ->check(CLI::ExistingDirectory);
  app.add_flag("--dry-run", a.dry_run, "config \"dry_run\": the engine maps the pack without making a tensor");
  app.add_option("--expand", a.expand,
                 "matrices as F32 panels of ggml's dequantised values: all, the routed experts or the rest (references "
                 "to compare a model with; 4 to 16 times the memory)")
      ->transform(CLI::CheckedTransformer(std::map<std::string, int>{{"f32", 3}, {"f32:experts", 1}, {"f32:dense", 2}}));
  app.add_option("--check-index", a.check_index, "compare every tensor with a Strata index (tensors.txt, or strata), then stop");
  app.add_option("--log-level", log_level, "log level (default info; SPDLOG_LEVEL works too)")
      ->check(CLI::IsMember({"trace", "debug", "info", "warn", "error"}));
}

// --strata: packs/<quant>/pack-source.json names the model directory's files; the shared ones are beside it
void resolve_strata(GgufArgs& a) {
  std::string pk;
  for (const std::string& d : list_dir(a.strata + "/packs"))
    if (file_exists(a.strata + "/packs/" + d + "/pack-source.json")) pk = a.strata + "/packs/" + d;
  XENO_CHECK(!pk.empty(), "{}/packs has no pack-source.json", a.strata);
  const Json ps = Json::parse(read_file(pk + "/pack-source.json"));
  std::string md;
  for (const std::string& d : list_dir(a.strata + "/models")) {
    const std::string base = ps.get_str("model_dir", "");
    if (ends_with(base, "/" + d)) md = a.strata + "/models/" + d;
  }
  XENO_CHECK(!md.empty(), "{}/models has no directory named as {}/pack-source.json's model_dir", a.strata, pk);
  if (a.model.empty()) a.model = md;
  for (const auto& [name, v] : ps["files"].obj()) {
    const std::string p = md + "/" + name, base = name.substr(name.rfind('/') + 1);
    if (!file_exists(p)) continue;
    if (a.engram.empty() && base.find("Engram") != std::string::npos) a.engram = p;
    if (a.drafter.empty() && base.rfind("dspark", 0) == 0) a.drafter = p;
  }
  if (a.profile.empty() && file_exists(pk + "/expert-profile.bin")) a.profile = pk + "/expert-profile.bin";
  if (a.tokenizer.empty() && file_exists(pk + "/tokenizer/tokenizer.json")) a.tokenizer = pk + "/tokenizer";
  if (a.check_index == "strata") a.check_index = pk + "/tensors.txt";
}

// The model's shards one by one (with --engram-pack a shard that holds only the GGUF's own Engram table need not be
// there), then the drafter and Engram files.
void open_sources(Builder& b, const GgufArgs& a) {
  ZoneScopedN("open gguf");
  const std::string first = abs_path(is_dir(a.model) ? first_shard(a.model) : a.model);
  b.g.add(first, std::string(), false);
  const int64_t nsplit = b.g.get_int("split.count", 1);
  for (int64_t s = 1; s < nsplit; ++s) {
    const std::string sp = shard_path(first, (int)s, (int)nsplit);
    XENO_CHECK(!sp.empty(), "{}: a split of {} files, but its name does not end in -00001-of-{:05}.gguf", first, nsplit, nsplit);
    if (file_exists(sp)) b.g.add(sp, std::string(), false);
    else if (!a.engram_pack.empty()) spdlog::warn("{} is not there: its tensors are not read (any the pack needs is fatal below)", sp);
    else fatal("{} is not there", sp);
  }
  if (!a.drafter.empty() && !a.no_drafter) b.g.add(abs_path(a.drafter), "dspark"), b.have_drafter = true;
  if (!a.engram.empty()) b.g.add(abs_path(a.engram), "engram"), b.have_engram = true;
  for (int i = 0; i < b.g.nfiles(); ++i) b.files.push_back(b.g.path(i));
  spdlog::info("{}: {} tensors in {} files", b.g.get_str("general.name", first), b.g.tensors().size(), b.g.nfiles());
}

}  // namespace

int main(int argc, char** argv) {
  GgufArgs a;
  std::string log_level;
  CLI::App app{"xeno-gguf: a GGUF quant of DeepSeek-V4.1-Flash to a xeno pack that is its manifest only", "xeno-gguf"};
  add_options(app, a, log_level);
  CLI11_PARSE(app, argc, argv);
  if (!log_level.empty()) log::set_level(log_level);
  if (!a.strata.empty()) resolve_strata(a);
  XENO_CHECK(!a.model.empty() && (!a.out.empty() || !a.check_index.empty()),
             "usage: xeno-gguf --strata <dir> | --model <gguf> ... --out <pack dir>");
  Builder b(a);
  open_sources(b, a);
  b.build();
  if (!a.check_index.empty()) return b.check_index(a.check_index);
  b.write(a.out);
  if (!a.tokenizer.empty())
    for (const char* f : {"tokenizer.json", "tokenizer_config.json", "chat_template.jinja"}) {
      const std::string p = a.tokenizer + "/" + f;
      if (!file_exists(p)) continue;
      const std::string d = read_file(p);
      FILE* o = fopen((a.out + "/" + f).c_str(), "wb");
      XENO_CHECK(o && fwrite(d.data(), 1, d.size(), o) == d.size() && fclose(o) == 0, "write {}/{}", a.out, f);
    }
  else spdlog::warn("no --tokenizer: copy the model's tokenizer.json into {} before running it", a.out);
  return 0;
}
