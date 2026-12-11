// runtime/engine_cli.h + core/cli.h: the engine options as every tool parses them, without an engine. Values are
// taken whole or refused ("8k" is no number), a pack's serve.json fills only what the command line left out (its
// relative paths are the pack's), and a bad or unknown serve.json setting is refused. With packs given: their
// serve.json as a tool reads it, and what it sets.
//   build/tests/test_engine_cli [PACK ...]      ends with "ENGINE CLI OK"
#include <fmt/format.h>
#include <sys/stat.h>
#include <unistd.h>

#include <fstream>

#include "core/cli.h"
#include "runtime/engine_cli.h"

using namespace xeno;

static int fails = 0;
static void check(bool ok, const std::string& what) {
  if (!ok) fmt::print("  FAIL: {}\n", what), ++fails;
}

static std::string g_pack;
static void serve_json(const std::string& text) {
  if (text.empty())
    unlink((g_pack + "/serve.json").c_str());
  else
    std::ofstream(g_pack + "/serve.json") << text;
}

// the arguments after --pack <the test pack>; false: refused (the message in err)
static bool parse(EngineOptions& eo, std::vector<std::string> args, std::string* err = nullptr) {
  CLI::App app;
  EngineCli ecli(app, eo);
  args.insert(args.begin(), {"--pack", g_pack});
  std::vector<std::string> rev(args.rbegin(), args.rend());  // CLI11 takes them last first
  try {
    app.parse(rev);
  } catch (const CLI::ParseError& e) {
    if (err) *err = e.what();
    return false;
  }
  return true;
}
static bool refused(std::vector<std::string> args, const std::string& says = "") {
  EngineOptions eo;
  std::string err;
  if (parse(eo, std::move(args), &err)) return false;
  return says.empty() || err.find(says) != std::string::npos;
}

int main(int argc, char** argv) {
  char tmpl[] = "/tmp/test_engine_cli.XXXXXX";
  check(mkdtemp(tmpl) != nullptr, "mkdtemp");
  g_pack = tmpl;
  mkdir((g_pack + "/ceepuq").c_str(), 0755);
  std::ofstream(g_pack + "/tables.bin") << "t";

  fmt::print("command line\n");
  {
    EngineOptions eo;
    check(parse(eo, {"--context", "4096", "--prefill-chunk", "1024", "--layers", "3-5", "--load", "mmap",
                     "--spec-clock", "0.5,0.3", "--no-drafter", "--engram-cache-rows", "1024", "--store-gb", "1.5"}),
          "valid options");
    check(eo.max_seq == 4096 && eo.max_chunk == 1024, "--context / --prefill-chunk");
    check(eo.layer_lo == 3 && eo.layer_hi == 5, "--layers 3-5");
    check(eo.load == LoadMode::Mmap, "--load mmap");
    check(eo.spec_clock_row == 0.5 && eo.spec_clock_draft == 0.3, "--spec-clock 0.5,0.3");
    check(!eo.drafter, "--no-drafter");
    check(eo.engram_cache_rows == 1024 && eo.park_disk_gb == 1.5, "--engram-cache-rows / --store-gb");
  }
  {
    EngineOptions eo;
    check(parse(eo, {"--layers", "7"}) && eo.layer_lo == 7 && eo.layer_hi == 7, "--layers 7");
    check(eo.drafter && eo.max_seq == EngineOptions().max_seq, "defaults kept");
  }
  check(refused({"--context", "8k"}), "--context 8k refused");
  check(refused({"--context", "-1"}), "--context -1 refused");
  check(refused({"--gpu-context-mb", "1e3x"}), "--gpu-context-mb 1e3x refused");
  check(refused({"--layers", "5-3"}), "--layers 5-3 refused");
  check(refused({"--layers", "3-"}), "--layers 3- refused");
  check(refused({"--load", "mapped"}), "--load mapped refused");
  check(refused({"--loop-cd", "0.3,last"}), "--loop-cd 0.3,last refused");
  check(refused({"--spec-clock", "0.4"}), "--spec-clock 0.4 refused");
  check(refused({"--engram-cache-rows", "1000"}), "--engram-cache-rows 1000 refused");
  check(refused({"--loop-depth", "0"}), "--loop-depth 0 refused");
  check(refused({"--ceepuq", g_pack + "/nothing"}), "--ceepuq of a missing directory refused");
  check(refused({"--context"}), "--context without a value refused");
  check(refused({"--bogus", "1"}), "unknown option refused");
  {
    EngineOptions eo;
    CLI::App app;
    EngineCli ecli(app, eo);
    std::vector<std::string> none;
    bool ok = false;
    try {
      app.parse(none);
    } catch (const CLI::RequiredError&) {
      ok = true;
    }
    check(ok, "--pack required");
  }

  fmt::print("serve.json\n");
  serve_json(
      R"({"context": 1048576, "prefill-chunk": 2048, "ceepuq": "ceepuq", "ceepuq-tables": "./tables.bin", "tier-state": "auto",
                 "no-drafter": true, "spec-clock": "0.5,0.3", "load": "mmap", "gpu-context-mb": 1024})");
  {
    EngineOptions eo;
    std::string err;
    check(parse(eo, {"--context", "8192"}, &err), "serve.json accepted: " + err);
    check(eo.max_seq == 8192, "the command line's --context wins");
    check(eo.max_chunk == 2048 && eo.gpu_context_mb == 1024, "serve.json's numbers");
    check(eo.ceepuq_dir == g_pack + "/ceepuq" && eo.ceepuq_tables == g_pack + "/tables.bin",
          "serve.json paths are the pack's: " + eo.ceepuq_tables);
    check(eo.tier_state == "auto", "tier-state auto stays a word");
    check(!eo.drafter && eo.load == LoadMode::Mmap && eo.spec_clock_row == 0.5, "serve.json's flag, mode, pairs");
  }
  {
    EngineOptions eo;
    eo.tier_state = "auto";  // a tool's default (xeno-server)
    serve_json(R"({"context": 4096})");
    check(parse(eo, {}) && eo.tier_state == "auto" && eo.max_seq == 4096, "a tool's default survives serve.json");
    serve_json(R"({"tier-state": "off"})");
    EngineOptions e2;
    e2.tier_state = "auto";
    check(parse(e2, {}) && e2.tier_state == "off", "serve.json overrides a tool's default");
  }
  serve_json(R"({"ceepuq-plan": "", "context": 4096})");
  {
    EngineOptions eo;
    check(parse(eo, {}) && eo.ceepuq_plan.empty() && eo.max_seq == 4096, "serve.json \"\" leaves a setting unset");
  }
  serve_json(R"({"context": "8k"})");
  check(refused({}, "serve.json"), "serve.json context 8k refused");
  serve_json(R"({"bogus": 1})");
  check(refused({}, "unknown setting"), "serve.json unknown setting refused");
  serve_json(R"({"pack": "elsewhere"})");
  check(refused({}, "unknown setting"), "serve.json pack refused");
  serve_json(R"({"max-seq": 5})");
  check(refused({}, "unknown setting"), "serve.json unknown option refused");
  serve_json("[1]");
  check(refused({}, "not a JSON object"), "serve.json array refused");
  serve_json("");

  fmt::print("value shapes\n");
  {
    CLI::App app;
    int k = 0;
    std::vector<int> list;
    std::string text;
    cli::add_drafts(app, "--drafts", k, "");
    app.add_option("--list", list, "")->delimiter(',')->transform(cli::DraftCount);
    cli::add_text(app, "--text", text, "");
    std::ofstream(g_pack + "/prompt.txt") << "from a file";
    std::vector<std::string> rev = {"@" + g_pack + "/prompt.txt", "--text", "0,1,auto", "--list", "auto", "--drafts"};
    bool ok = true;
    try {
      app.parse(rev);
    } catch (const CLI::ParseError& e) {
      ok = false, fmt::print("  {}\n", e.what());
    }
    check(ok && k == -1 && list == std::vector<int>({0, 1, -1}) && text == "from a file",
          "K|auto, lists of them, @FILE");
  }
  {
    std::string v = "1.5,2,2";
    check(cli::NumberList(v).empty() && cli::numbers(v) == std::vector<double>({1.5, 2, 2}), "number list");
    for (std::string bad : {"1.5,", "1.5,x", "", "8k"})
      check(!cli::NumberList(bad).empty(), "number list \"" + bad + "\" refused");
    std::string re = "^l[0-9]+\\.e", bad_re = "(";
    check(cli::Regex(re).empty() && !cli::Regex(bad_re).empty(), "regex check");
  }

  for (int i = 1; i < argc; ++i) {
    g_pack = argv[i];
    EngineOptions eo;
    std::string err;
    const bool ok = parse(eo, {}, &err);
    check(ok, std::string(argv[i]) + ": " + err);
    if (ok)
      fmt::print(
          "{}: context {}, prefill-chunk {}, prefill-keep {}, ceepuq {}, tables {}, plan {}, tier-state {}, drafter "
          "{}\n",
          argv[i], eo.max_seq, eo.max_chunk, eo.prefill_keep, eo.ceepuq_dir, eo.ceepuq_tables, eo.ceepuq_plan,
          eo.tier_state, eo.drafter);
  }
  g_pack = tmpl;
  unlink((g_pack + "/prompt.txt").c_str());
  unlink((g_pack + "/tables.bin").c_str());
  rmdir((g_pack + "/ceepuq").c_str());
  rmdir(g_pack.c_str());
  if (fails)
    fmt::print("ENGINE CLI FAILED ({})\n", fails);
  else
    fmt::print("ENGINE CLI OK\n");
  return fails ? 1 : 0;
}
