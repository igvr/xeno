// The subcommands of the xeno tool. Each add_* registers its subcommand and options on the tool's app and returns
// what runs it once the command line is parsed.
#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "core/cli.h"
#include "runtime/chat.h"
#include "runtime/engine.h"
#include "runtime/engine_cli.h"

namespace xeno::tool {

struct Subcommand {
  CLI::App* app = nullptr;
  std::function<int()> run;  // the exit code
};

Subcommand add_generate(CLI::App& app);
Subcommand add_chat(CLI::App& app);
Subcommand add_bench(CLI::App& app);
Subcommand add_topo(CLI::App& app);
Subcommand add_power(CLI::App& app);

// What generate, chat and bench share: the engine, the sampling and the chat format
struct GenOptions {
  EngineOptions eo;
  std::unique_ptr<EngineCli> engine_cli;  // binds eo; lives until the command line is parsed and applied
  SamplerParams sp;
  std::string system, effort;
  bool no_think = false;
  int max_tokens = 256;
  int drafts = -1;  // GenRequest::speculative
  GenOptions() {
    sp.temperature = 0.6f;
    sp.top_p = 0.95f;
  }
};

// The sampling and chat-format options (greedy: decoding is greedy unless --temp is given)
void add_sampling(CLI::App& sub, GenOptions& g, bool greedy = false);
// --no-think and --effort as chat options; false (logged) for an effort set_reasoning_effort refuses
bool chat_options(const GenOptions& g, ChatOptions& co);
// The messages of a one-message chat: the system message when given, then the user's
std::vector<ChatMessage> one_message(const GenOptions& g, const std::string& text);
// A generation's statistics into the log (speed, the draft lanes, the pool's synchronisation)
void log_stats(const GenStats& st);

}  // namespace xeno::tool
