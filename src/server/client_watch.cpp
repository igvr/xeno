#include "server/client_watch.h"

#include <chrono>

#include "server/http.h"

namespace xeno::server {

Watch::Watch(std::function<bool()> closed, httplib::DataSink* sink, double heartbeat)
    : closed_(std::move(closed)), sink_(sink), heartbeat_(sink ? heartbeat : 0) {
  th_ = std::thread([this] { run(); });
}

bool Watch::write(const std::string& s) {
  ZoneScopedN("stream write");
  std::lock_guard<LockableBase(std::mutex)> lk(wmu_);
  if (gone_.load()) return false;
  if (sink_->write(s.data(), s.size())) return true;
  gone_.store(true);
  return false;
}

void Watch::stop() {
  {
    std::lock_guard<std::mutex> lk(cmu_);
    finished_ = true;
  }
  cv_.notify_all();
  if (th_.joinable()) th_.join();
}

void Watch::run() {
  trace::name_thread("http watch");
  using clk = std::chrono::steady_clock;
  const auto period = std::chrono::duration_cast<clk::duration>(std::chrono::duration<double>(heartbeat_));
  auto next_ping = clk::now() + period;
  std::unique_lock<std::mutex> lk(cmu_);
  while (!cv_.wait_for(lk, std::chrono::duration<double>(kPollS), [&] { return finished_; })) {
    lk.unlock();
    bool ok = !gone_.load() && !closed_();
    if (!ok) gone_.store(true);
    if (ok && heartbeat_ > 0 && clk::now() >= next_ping) {
      ok = write(": ping\n\n");
      next_ping += period;
    }
    lk.lock();
    if (!ok) return;
  }
}

void PieceQueue::push(const std::string& piece) {
  {
    std::lock_guard<LockableBase(std::mutex)> lk(mu_);
    buf_ += piece;
    ends_.push_back(buf_.size());
  }
  cv_.notify_one();
}

void PieceQueue::close() {
  {
    std::lock_guard<LockableBase(std::mutex)> lk(mu_);
    closed_ = true;
  }
  cv_.notify_one();
}

bool PieceQueue::take(std::string& buf, std::vector<size_t>& ends) {
  std::unique_lock<LockableBase(std::mutex)> lk(mu_);
  cv_.wait(lk, [&] { return !ends_.empty() || closed_; });
  if (ends_.empty()) return false;
  buf.swap(buf_);
  ends.swap(ends_);
  buf_.clear();
  ends_.clear();
  return true;
}

}  // namespace xeno::server
