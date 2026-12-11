// The engine's thread for the HTTP server. loop() runs Engine::run on the thread that constructed the Engine, with
// this object as the run's source of requests: handler threads hand their generations over (submit) and wait for
// their end (wait), a stream writing its text on its own thread meanwhile. While the engine is idle it prefills the
// next turn of conversations that have just ended one (prepare). How requests share the engine is the engine's
// business (Engine::run); what a request needs before the engine (its JSON, the chat template, the tokenizer) runs on
// its own handler thread.
#pragma once
#include <atomic>
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "core/trace.h"
#include "runtime/engine.h"

namespace xeno::server {

class EngineThread : public Engine::Source {
 public:
  explicit EngineThread(Engine& eng) : eng_(eng) {}

  // A generation: the caller sets t.req and t.on_text (and on_end: called on the engine's thread, under this
  // object's lock, when the generation has ended — finished, or ended by an error), submit()s it and keeps it alive
  // until wait() returned.
  struct Gen {
    Engine::Task t;
    std::function<void()> on_end;
    bool done = false;
    std::exception_ptr err;
  };
  void submit(Gen& g);
  GenStats wait(Gen& g);  // rethrows what ended the generation with an error
  GenStats gen(GenRequest rq, const std::function<bool(const std::string&, int32_t)>& on_text);

  // A background request (GenRequest::background) for when nothing else runs; the newest kMaxIdle are kept (one per
  // conversation that has just ended a turn). id: the request whose turn it prepares, for the log.
  static constexpr size_t kMaxIdle = 6;
  void prepare(GenRequest rq, std::string id);

  void loop();  // on the engine's thread, until stop() and nothing queued
  void stop();  // also ends the background request in flight at its next slice

  // Engine::Source, on the engine's thread between two steps: a generation; with the engine idle a background
  // request, or a wait for either
  Engine::Task* next(bool idle) override;

 private:
  struct Idle {
    Engine::Task t;
    std::string id;
    bool done = false;
  };
  void end(Gen& g);  // (under mu_)
  Engine& eng_;
  TracyLockable(std::mutex, mu_);
  std::condition_variable_any cv_;  // one for both directions: something queued (next), something done (its caller)
  std::deque<Gen*> gq_;
  std::vector<Gen*> live_;                  // handed to the engine, not ended
  std::deque<std::unique_ptr<Idle>> idle_;  // background requests waiting for an idle engine
  std::unique_ptr<Idle> bg_;                // the one the engine has
  bool stop_ = false;
  std::atomic<bool> stopping_{false};  // the background requests' cancel flag
};

}  // namespace xeno::server
