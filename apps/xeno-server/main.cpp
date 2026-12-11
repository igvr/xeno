// xeno-server: the engine behind an OpenAI-compatible HTTP API (server/server.h).
//   xeno-server --pack DIR [--host 0.0.0.0] [--port 8080] [--drafts K|auto] [--heartbeat SEC] [--temp T] [--top-p P]
//               [--api-key KEY] [--no-reuse] [--no-idle-prefill] [--log-level LEVEL] + the engine options
//               (runtime/engine_cli.h)
#include "core/log.h"
#include "runtime/engine.h"
#include "runtime/engine_cli.h"
#include "server/server.h"

using namespace xeno;

int main(int argc, char** argv) {
  server::ServerOptions so;
  EngineOptions eo;
  eo.tier_state = "auto";  // a server keeps the experts' residency it adapted across restarts unless told otherwise
  bool no_reuse = false, no_idle_prefill = false;
  CLI::App app{"xeno-server: OpenAI-compatible HTTP API of the engine", "xeno-server"};
  EngineCli engine_cli(app, eo);
  add_log_level(app);
  app.add_option("--host", so.host, "address to listen on")->capture_default_str();
  app.add_option("--port", so.port, "port to listen on")->check(CLI::Range(1, 65535))->capture_default_str();
  cli::add_drafts(app, "--drafts", so.drafts, "draft tokens per decode step: auto = adaptive length, 0 = none")
      ->default_str("auto");
  app.add_option("--heartbeat", so.heartbeat,
                 "SSE comment line while a stream waits or prefills, every SEC seconds (0 = none)")
      ->check(CLI::NonNegativeNumber)
      ->type_name("SEC")
      ->capture_default_str();
  app.add_option("--temp", so.temperature, "temperature of requests that do not set one (0 = greedy)")
      ->check(CLI::NonNegativeNumber)
      ->capture_default_str();
  app.add_option("--top-p", so.top_p, "top_p of requests that do not set one")
      ->check(CLI::Range(0.0, 1.0))
      ->capture_default_str();
  app.add_option("--api-key", so.api_key, "required as \"Authorization: Bearer KEY\" (all but GET /health)")
      ->envname("XENO_API_KEY");
  app.add_flag("--no-reuse", no_reuse, "every request starts from an empty model (no prefix cache, no store)");
  app.add_flag("--no-idle-prefill", no_idle_prefill,
               "no prefill of the next turn's known part while the engine is idle");
  CLI11_PARSE(app, argc, argv);
  so.reuse = !no_reuse;
  so.idle_prefill = !no_idle_prefill;
  server::catch_stop_signals();  // before the engine starts any thread: every thread inherits the mask
  Engine eng(eo);
  server::Server srv(eng, so);
  return srv.run();
}
