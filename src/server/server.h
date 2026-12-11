// The OpenAI-compatible HTTP server (cpp-httplib, MIT: third_party/cpp-httplib).
//   GET /health, GET /v1/models, POST /v1/chat/completions (streamed or not), POST /v1/completions; the same routes
//   answer without the /v1 prefix (DeepSeek's base URL has none).
// Threads: the engine runs on the thread that built it (EngineThread); HTTP handler threads parse, template and
// tokenize their request, hand it to the engine and write its answer. Requests that are there together run together
// (Engine::run). Reasoning streams as reasoning_content deltas; tool calls are parsed at the completion's end, and on a
// stream the content deltas stop at the tool-call block and one delta carries the calls. A streaming request gets an
// SSE comment line every `heartbeat` seconds while it waits for the engine and through its prefill (clients and proxies
// drop a silent stream after 30-100 s). Every request is cancelled when its client closes the connection (Watch).
// SIGTERM / SIGINT stop the listener, let the running requests finish and park every conversation in the store.
#pragma once
#include <memory>
#include <string>

namespace xeno {

class Engine;

namespace server {

struct ServerOptions {
  std::string host = "0.0.0.0";
  int port = 8080;
  std::string api_key;       // non-empty: every request but GET /health carries "Authorization: Bearer KEY" (else 401)
  int drafts = -1;           // GenRequest::speculative of every request (-1: adaptive)
  double heartbeat = 5;      // seconds between SSE comment lines on a stream; 0 = none
  double temperature = 1.0;  // for requests without "temperature" (the OpenAI API's default)
  double top_p = 1.0;        // for requests without "top_p"
  bool reuse = true;         // false: every request starts from an empty model (no prefix cache, snapshot or store)
  bool idle_prefill = true;  // the next turn's known part is prefilled while the engine is idle
};

// SIGTERM and SIGINT stop run(). They are blocked for the calling thread and every thread it starts from here on (no
// worker of the engine is interrupted by them): call it before the engine starts its threads.
void catch_stop_signals();

class Server {
 public:
  Server(Engine& eng, const ServerOptions& opt);
  ~Server();
  // Serves until SIGTERM / SIGINT or a listener failure; runs the engine on the calling thread (the one that built
  // it). Returns the process's exit code.
  int run();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace server
}  // namespace xeno
