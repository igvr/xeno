// xeno: the engine's command line tool.
//   xeno generate --pack DIR (--prompt TEXT | --chat TEXT) [...]   one completion (TEXT may be @FILE)
//   xeno chat --pack DIR [...]                                     interactive multi-turn chat
//   xeno bench --pack DIR [...]                                    speed, one JSON row per run on stdout
//   xeno topo [--map] | power [status|perf|save|grant [USER]]
//   xeno [--log-level LEVEL] <command> --help                      every option of a command
#include <thread>
#include <vector>

#include "commands.h"
#include "core/trace.h"

using namespace xeno;

static int tool_main(int argc, char** argv) {
  CLI::App app{"xeno: DeepSeek-V4.1-Flash on this machine", "xeno"};
  app.require_subcommand(1);
  app.fallthrough();  // --log-level after the command's name too
  add_log_level(app);
  const std::vector<tool::Subcommand> cmds = {tool::add_generate(app), tool::add_chat(app), tool::add_bench(app),
                                              tool::add_topo(app), tool::add_power(app)};
  CLI11_PARSE(app, argc, argv);
  for (const tool::Subcommand& c : cmds)
    if (c.app->parsed()) return c.run();
  return 1;
}

// The engine's caller is one of the pool's workers. It runs on a thread's stack: the main thread's stack starts below
// the environment and the arguments, so its place would move with their size, and the caller's speed with it.
int main(int argc, char** argv) {
  int rc = 0;
  std::thread t([&] {
    trace::name_thread("worker 0 (engine)", 1);
    rc = tool_main(argc, argv);
  });
  t.join();
  return rc;
}
