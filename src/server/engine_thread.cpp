#include "server/engine_thread.h"

#include <spdlog/spdlog.h>

#include <algorithm>

namespace xeno::server {

using Lock = std::unique_lock<LockableBase(std::mutex)>;

void EngineThread::submit(Gen& g) {
  g.t.on_done = [this, &g] {
    Lock lk(mu_);
    live_.erase(std::find(live_.begin(), live_.end(), &g));
    end(g);
  };
  Lock lk(mu_);
  gq_.push_back(&g);
  cv_.notify_all();
}

GenStats EngineThread::wait(Gen& g) {
  ZoneScopedN("wait: engine");
  Lock lk(mu_);
  cv_.wait(lk, [&] { return g.done; });
  if (g.err) std::rethrow_exception(g.err);
  return std::move(g.t.st);
}

GenStats EngineThread::gen(GenRequest rq, const std::function<bool(const std::string&, int32_t)>& on_text) {
  Gen g;
  g.t.req = std::move(rq);
  g.t.on_text = on_text;
  submit(g);
  return wait(g);
}

void EngineThread::prepare(GenRequest rq, std::string id) {
  auto b = std::make_unique<Idle>();
  b->t.req = std::move(rq);
  b->t.req.cancel = &stopping_;
  b->id = std::move(id);
  Lock lk(mu_);
  idle_.push_back(std::move(b));
  while (idle_.size() > kMaxIdle) idle_.pop_front();
  cv_.notify_all();
}

void EngineThread::loop() {
  for (;;) {
    try {
      eng_.run(*this);
      return;        // stopped, nothing queued
    } catch (...) {  // the requests the engine held end with the error; the loop goes on with the queue
      const std::exception_ptr e = std::current_exception();
      Lock lk(mu_);
      for (Gen* g : live_) g->err = e, end(*g);
      live_.clear();
      bg_.reset();
    }
  }
}

void EngineThread::stop() {
  Lock lk(mu_);
  stop_ = true;
  stopping_.store(true);
  cv_.notify_all();
}

Engine::Task* EngineThread::next(bool idle) {
  Lock lk(mu_);
  if (bg_ && bg_->done) bg_.reset();
  for (;;) {
    if (!gq_.empty()) {
      Gen* g = gq_.front();
      gq_.pop_front();
      live_.push_back(g);
      return &g->t;
    }
    if (!idle || stop_) return nullptr;
    if (!idle_.empty() && !bg_) {
      bg_ = std::move(idle_.back());  // the conversation whose turn ended last is the likeliest to go on first
      idle_.pop_back();
      Idle* b = bg_.get();
      b->t.on_done = [b] {
        const GenStats& st = b->t.st;
        b->done = true;                                      // (read under the lock by the next next(): same thread)
        if (!st.error.empty() || st.prefill_s == 0) return;  // the conversation had moved on, or holds it already
        spdlog::info("{}: next turn prepared while idle: {} of {} prompt tokens fed in {:.2f}s{}", b->id,
                     st.prompt_tokens - st.reused_tokens, st.prompt_tokens, st.prefill_s,
                     st.cancelled ? " (a request took the conversation)" : "");
      };
      return &b->t;
    }
    cv_.wait(lk);
  }
}

void EngineThread::end(Gen& g) {
  g.done = true;
  if (g.on_end) g.on_end();
  cv_.notify_all();
}

}  // namespace xeno::server
