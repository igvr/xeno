// A request's connection to its client: the watcher that cancels a request whose client has gone (and keeps a waiting
// stream alive with heartbeats), and the queue that carries a stream's text from the engine's thread to the handler
// thread that writes it.
#pragma once
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "core/trace.h"

namespace httplib {
class DataSink;
}

namespace xeno::server {

// One request's watcher (every request, streaming or not): a thread of its own polls the client's socket every
// kPollS seconds (`closed`: httplib's Request::is_connection_closed, a non-blocking peek for the peer's FIN or RST)
// and sets gone() when the client has closed it. gone() is the request's cancel flag (GenRequest::cancel): a request
// nobody waits for any more stops at the engine's next prefill chunk boundary or token, or is skipped while still
// queued. A client that half-closes its side after sending reads as gone. On a stream every write to the sink goes
// through write() (the engine's thread and this one share the sink), this thread writes ": ping" every `heartbeat`
// seconds (0 = none) until stop(), and a write the socket refuses sets gone() too.
class Watch {
 public:
  static constexpr double kPollS = 0.25;
  Watch(std::function<bool()> closed, httplib::DataSink* sink, double heartbeat);
  ~Watch() { stop(); }
  Watch(const Watch&) = delete;
  Watch& operator=(const Watch&) = delete;
  bool write(const std::string& s);
  bool gone() const { return gone_.load(); }
  const std::atomic<bool>* cancel() const { return &gone_; }
  void stop();  // ends the polling and the heartbeats (before a stream's final frames)

 private:
  void run();
  std::function<bool()> closed_;
  httplib::DataSink* sink_;
  double heartbeat_;
  TracyLockable(std::mutex, wmu_);
  std::atomic<bool> gone_{false};
  std::mutex cmu_;
  std::condition_variable cv_;
  bool finished_ = false;
  std::thread th_;
};

// A stream's text from the engine's thread to its handler thread: the engine's thread appends each piece; the
// handler thread makes the frames and writes them, so a slow client's socket never holds the engine
class PieceQueue {
 public:
  void push(const std::string& piece);
  void close();
  // the pieces pushed since the last take (their text in buf, each one's end in ends); false: closed, none left
  bool take(std::string& buf, std::vector<size_t>& ends);

 private:
  TracyLockable(std::mutex, mu_);
  std::condition_variable_any cv_;
  std::string buf_;
  std::vector<size_t> ends_;
  bool closed_ = false;
};

}  // namespace xeno::server
