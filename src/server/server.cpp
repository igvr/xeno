#include "server/server.h"

#include <fcntl.h>
#include <malloc.h>
#include <spdlog/spdlog.h>
#include <unistd.h>

#include <atomic>
#include <csignal>
#include <ctime>
#include <thread>

#include "core/check.h"
#include "core/common.h"
#include "core/trace.h"
#include "platform/numa.h"
#include "runtime/engine.h"
#include "server/chat_stream.h"
#include "server/client_watch.h"
#include "server/engine_thread.h"
#include "server/http.h"
#include "server/openai_api.h"

namespace xeno::server {

namespace {

// HTTP handler threads. A request holds one from its first byte to its last token, so this is how many requests can
// be in flight or waiting with a live connection; more wait in the listener's queue. Each thread that has served a
// large request keeps several MiB.
constexpr size_t kHandlerThreads = 32;

// glibc keeps what a thread frees in that thread's arena; malloc_trim(0) gives the free pages of every arena back.
// httplib frees a request's Request and Response (its body, the reply's provider and what that holds) after the
// logger returns: a trim in the logger returns the pages of the requests before it, not its own. So a handler thread
// that has served a request with a body owes a trim, made in the logger of its connection's next such request or
// when the connection ends (TrimQueue: a task is a connection).
thread_local bool trim_owed = false;

// httplib's thread pool, its threads named for the profiler, a trim after each connection
class TrimQueue final : public httplib::TaskQueue {
 public:
  explicit TrimQueue(size_t n) : pool_(n) {}
  bool enqueue(std::function<void()> fn) override {
    return pool_.enqueue([f = std::move(fn)] {
      name_handler_thread();
      f();
      if (trim_owed) trim_owed = false, malloc_trim(0);
    });
  }
  void shutdown() override { pool_.shutdown(); }

 private:
  static void name_handler_thread() {
    thread_local bool named = false;
    if (named) return;
    static std::atomic<int> count{0};
    const std::string name = "http " + std::to_string(count++);
    trace::name_thread(name.c_str(), 1000);
    named = true;
  }
  httplib::ThreadPool pool_;
};

// one line per served request: what the prefix cache saved and both rates
void log_request(const std::string& id, const GenStats& st) {
  spdlog::info(
      "{}: done: {} prompt tokens ready in {:.3f} s ({:.0f} tok/s): {} reused ({} from the conversation store), {} "
      "prefilled in {:.3f} s ({:.0f} tok/s); {} generated in {:.2f} s ({:.1f} tok/s){}",
      id, st.prompt_tokens, st.ready_s, st.ready_tps(), st.reused_tokens, st.resumed_tokens,
      st.prompt_tokens - st.reused_tokens, st.prefill_s, st.prefill_tps(), st.gen_tokens, st.decode_s, st.decode_tps(),
      st.cancelled ? ", cancelled" : "");
}

// a request whose client closed the connection (queued: nothing ran; else stopped at a chunk boundary or a token)
void log_gone(const std::string& id, const GenStats& st) {
  if (st.prompt_tokens == 0 && st.prefill_s == 0)
    spdlog::info("{}: client gone while queued", id);
  else
    spdlog::info(
        "{}: client gone, cancelled after {:.2f} s of prefill ({} prompt tokens, {} reused) and {} generated "
        "tokens",
        id, st.prefill_s, st.prompt_tokens, st.reused_tokens, st.gen_tokens);
}

void log_start(const std::string& id, const GenRequest& rq, bool stream) {
  spdlog::info("{}: start: {} prompt tokens{}", id, rq.prompt.size(), stream ? ", streamed" : "");
}

// a request that cannot be served: an OpenAI-style 400, and why in the log
void reject(const httplib::Request& req, httplib::Response& res, const std::string& msg) {
  spdlog::warn("{}: 400: {}", req.path, msg);
  res.status = 400;
  res.set_content(error_json(msg), "application/json");
}

bool parse_body(const httplib::Request& req, httplib::Response& res, Json& j) {
  try {
    j = Json::parse(req.body);
  } catch (const std::exception& e) {
    reject(req, res, std::string("bad json: ") + e.what());
    return false;
  }
  return true;
}

}  // namespace

namespace {
int g_stop_pipe[2] = {-1, -1};  // the stop signal's number, from its handler to the server's signal thread

sigset_t stop_signals() {
  sigset_t s;
  sigemptyset(&s);
  sigaddset(&s, SIGTERM);
  sigaddset(&s, SIGINT);
  return s;
}

void on_stop_signal(int sn) {
  const char c = (char)sn;
  (void)!write(g_stop_pipe[1], &c, 1);
}

// The signal thread's wait for SIGTERM / SIGINT: it takes them itself (unblocked here only), and so does any thread
// that existed before catch_stop_signals (the profiler's): the handler hands the signal over through the pipe
int wait_stop_signal() {
  const sigset_t s = stop_signals();
  pthread_sigmask(SIG_UNBLOCK, &s, nullptr);
  char c = 0;
  while (read(g_stop_pipe[0], &c, 1) != 1) {
  }
  return c;
}
}  // namespace

void catch_stop_signals() {
  const sigset_t s = stop_signals();
  pthread_sigmask(SIG_BLOCK, &s, nullptr);
  if (pipe2(g_stop_pipe, O_CLOEXEC) != 0) fatal("cannot create the stop signals' pipe");
  struct sigaction sa = {};
  sa.sa_handler = on_stop_signal;
  sa.sa_flags = SA_RESTART;
  sigemptyset(&sa.sa_mask);
  sigaction(SIGTERM, &sa, nullptr);
  sigaction(SIGINT, &sa, nullptr);
}

struct Server::Impl {
  Engine& eng;
  ServerOptions opt;
  EngineThread et;
  httplib::Server srv;
  std::atomic<uint64_t> seq{0};

  Impl(Engine& e, const ServerOptions& o) : eng(e), opt(o), et(e) { routes(); }

  void routes();
  GenRequest base_request(const Json& j) const;
  void chat(const httplib::Request& req, httplib::Response& res);
  void chat_plain(const httplib::Request& req, httplib::Response& res, Json& j, std::vector<ChatMessage>& msgs,
                  ChatOptions& co, const std::string& id, int64_t created);
  void chat_stream(const httplib::Request& req, httplib::Response& res, Json& j, std::vector<ChatMessage>& msgs,
                   ChatOptions& co, const std::string& id, int64_t created);
  void completion(const httplib::Request& req, httplib::Response& res);
  void warm_next(std::vector<ChatMessage>&& msgs, const ChatOptions& co, const ParsedCompletion& reply,
                 const Json& tool_calls, const std::string& id, const GenStats& turn);
};

GenRequest Server::Impl::base_request(const Json& j) const {
  GenRequest rq;
  rq.fresh = !opt.reuse;
  apply_sampling(j, eng.model().max_seq(), opt.temperature, opt.top_p, rq);
  rq.speculative = opt.drafts;
  return rq;
}

void Server::Impl::routes() {
  // A request's JSON, rendered prompt and token vectors are megabytes on its handler thread, and glibc keeps what a
  // thread frees in that thread's arena (the top of an arena up to twice the largest block the process has freed):
  // the process grows by that for every thread that has served a request. So few handler threads, and once a request
  // with a body (the completions) is freed, the free pages inside the arenas go back to the system (TrimQueue).
  srv.new_task_queue = [] { return new TrimQueue(kHandlerThreads); };
  srv.set_logger([](const httplib::Request& req, const httplib::Response&) {
    if (req.method != "POST") return;
    if (trim_owed) malloc_trim(0);  // (the connection's requests before this one: freed)
    trim_owed = true;
  });
  if (!opt.api_key.empty())
    srv.set_pre_routing_handler([this](const httplib::Request& req, httplib::Response& res) {
      if (req.path == "/health" || req.get_header_value("Authorization") == "Bearer " + opt.api_key)
        return httplib::Server::HandlerResponse::Unhandled;
      res.status = 401;
      res.set_content(error_json("invalid or missing API key"), "application/json");
      return httplib::Server::HandlerResponse::Handled;
    });
  srv.Get("/health", [](const httplib::Request&, httplib::Response& res) {
    res.set_content("{\"status\":\"ok\"}", "application/json");
  });
  auto models = [](const httplib::Request&, httplib::Response& res) {
    res.set_content(models_json(), "application/json");
  };
  srv.Get("/v1/models", models);
  srv.Get("/models", models);
  auto chat_h = [this](const httplib::Request& req, httplib::Response& res) { chat(req, res); };
  srv.Post("/v1/chat/completions", chat_h);
  srv.Post("/chat/completions", chat_h);
  srv.Post("/v1/completions", [this](const httplib::Request& req, httplib::Response& res) { completion(req, res); });
}

void Server::Impl::chat(const httplib::Request& req, httplib::Response& res) {
  ZoneScopedN("http chat completion");
  Json j;
  if (!parse_body(req, res, j)) return;
  std::vector<ChatMessage> msgs;
  ChatOptions co;
  if (std::string err; !parse_chat(j, msgs, co, err)) {
    reject(req, res, err);
    return;
  }
  const std::string id = "chatcmpl-" + std::to_string(time(nullptr)) + "-" + std::to_string(seq++);
  const int64_t created = (int64_t)time(nullptr);
  if (j.get_bool("stream", false))
    chat_stream(req, res, j, msgs, co, id, created);
  else
    chat_plain(req, res, j, msgs, co, id, created);
}

void Server::Impl::chat_plain(const httplib::Request& req, httplib::Response& res, Json& j,
                              std::vector<ChatMessage>& msgs, ChatOptions& co, const std::string& id, int64_t created) {
  std::string out;
  Watch w(req.is_connection_closed, nullptr, 0);
  GenRequest rq = base_request(j);
  const int max_tokens = rq.max_tokens;
  rq.cancel = w.cancel();          // (a client that leaves while this waits for the engine: nothing of it runs)
  eng.chat_request(rq, msgs, co);  // the prompt and its snapshot points
  log_start(id, rq, false);
  const GenStats st = et.gen(std::move(rq), [&](const std::string& p, int32_t) {
    out += p;
    return true;
  });
  if (st.error.empty() && !st.cancelled) log_request(id, st);
  w.stop();
  if (st.cancelled) {  // nobody to answer
    log_gone(id, st);
    return;
  }
  if (!st.error.empty()) {
    reject(req, res, st.error);
    return;
  }
  ParsedCompletion pc = parse_completion(out, co.thinking);
  pc.tool_calls = ChatStream::with_ids(pc.tool_calls, id, false);
  res.set_content(chat_completion(id, created, pc, st, max_tokens).dump(), "application/json");
  warm_next(std::move(msgs), co, pc, pc.tool_calls, id, st);
}

// Streaming: the frames (server/chat_stream.h) made and written on the handler thread from the pieces the engine's
// thread queues; heartbeats from the first byte (while the request waits for the engine) to the end
void Server::Impl::chat_stream(const httplib::Request& req, httplib::Response& res, Json& j,
                               std::vector<ChatMessage>& msgs, ChatOptions& co, const std::string& id,
                               int64_t created) {
  struct Stream {
    GenRequest rq;
    std::vector<ChatMessage> msgs;
    ChatOptions co;
    std::string id;
    int64_t created;
  };
  auto S = std::make_shared<Stream>(Stream{base_request(j), std::move(msgs), std::move(co), id, created});
  res.set_chunked_content_provider("text/event-stream", [this, S, closed = req.is_connection_closed](
                                                            size_t, httplib::DataSink& sink) {
    ZoneScopedN("http chat stream");
    Watch out(closed, &sink, opt.heartbeat);
    const std::string& id = S->id;
    const ChatOptions& co = S->co;
    if (out.gone()) {  // left while waiting for the engine
      spdlog::info("{}: client gone while queued", id);
      out.stop();
      sink.done();
      return true;
    }
    const int max_tokens = S->rq.max_tokens;
    EngineThread::Gen g;
    g.t.req = std::move(S->rq);
    g.t.req.cancel = out.cancel();
    eng.chat_request(g.t.req, S->msgs, co);
    log_start(id, g.t.req, true);
    ChatStream cs(id, S->created, kModelName, co.thinking, co.tools.is_array() && !co.tools.arr().empty());
    auto write = [&](const std::string& f) { return out.write(f); };
    write(cs.role_frame());
    PieceQueue q;
    g.t.on_text = [&](const std::string& p, int32_t) {
      q.push(p);
      return !out.gone();
    };
    g.on_end = [&] { q.close(); };
    et.submit(g);
    {
      std::string buf;
      std::vector<size_t> ends;
      while (q.take(buf, ends))
        for (size_t i = 0, b = 0; i < ends.size(); b = ends[i++])
          if (!out.gone()) cs.piece(std::string_view(buf).substr(b, ends[i] - b), write);
    }
    const GenStats st = et.wait(g);
    out.stop();                        // heartbeats end before the final frames (or the dead socket's close)
    if (st.cancelled || out.gone()) {  // the flag stopped the engine, or a content delta hit the closed socket first
      log_gone(id, st);
      sink.done();
      return true;
    }
    if (!st.error.empty()) {  // rejected before anything was generated
      spdlog::warn("{}: stream rejected: {}", id, st.error);
      out.write("data: " + error_json(st.error) + "\n\ndata: [DONE]\n\n");
      sink.done();
      return true;
    }
    log_request(id, st);
    Json calls;
    cs.finish(id, calls, write);
    out.write(sse(chat_final_chunk(id, S->created, st, max_tokens, !calls.arr().empty())) + "data: [DONE]\n\n");
    sink.done();
    warm_next(std::move(S->msgs), co, cs.completion(), calls, id, st);
    return true;
  });
}

void Server::Impl::completion(const httplib::Request& req, httplib::Response& res) {
  ZoneScopedN("http completion");
  Json j;
  if (!parse_body(req, res, j)) return;
  std::string out;
  const std::string id = "cmpl-" + std::to_string(seq++);
  Watch w(req.is_connection_closed, nullptr, 0);
  GenRequest rq = base_request(j);
  rq.prompt = eng.tokenizer().encode(take_text(j["prompt"]));
  const int max_tokens = rq.max_tokens;
  rq.cancel = w.cancel();
  if (eng.arch() == "dsv4") rq.prompt.insert(rq.prompt.begin(), 0);  // BOS
  log_start(id, rq, false);
  const GenStats st = et.gen(std::move(rq), [&](const std::string& p, int32_t) {
    out += p;
    return true;
  });
  if (st.error.empty() && !st.cancelled) log_request(id, st);
  w.stop();
  if (st.cancelled) {
    log_gone(id, st);
    return;
  }
  if (!st.error.empty()) {
    reject(req, res, st.error);
    return;
  }
  res.set_content(text_completion(out, st, max_tokens).dump(), "application/json");
}

// When a chat turn has ended: a background request for what the conversation's next prompt is known to start
// with — the reply as the template renders it for the next turn — so the next request only feeds its new message.
// It runs while nothing else does, in the conversation the turn ran in and only while that one is as the turn left
// it (GenStats::conv, conv_gen); a request that extends what it has fed takes over from there.
void Server::Impl::warm_next(std::vector<ChatMessage>&& msgs, const ChatOptions& co, const ParsedCompletion& reply,
                             const Json& tool_calls, const std::string& id, const GenStats& turn) {
  if (!opt.idle_prefill || !opt.reuse || turn.conv < 0) return;
  ZoneScopedN("next turn");
  ChatMessage a;
  a.role = "assistant";
  a.content = reply.content;
  a.reasoning_content = reply.reasoning;
  const bool tools = tool_calls.is_array() && !tool_calls.arr().empty();
  if (tools) a.tool_calls = tool_calls;
  msgs.push_back(std::move(a));
  GenRequest rq;
  rq.prompt = eng.next_turn_prefix(msgs, co, tools ? "tool" : "user");  // (tokenized here, on the request's thread)
  if (rq.prompt.empty()) return;
  rq.prefill_only = rq.background = true;
  rq.conv = turn.conv;
  rq.conv_gen = turn.conv_gen;
  et.prepare(std::move(rq), id);
}

Server::Server(Engine& eng, const ServerOptions& opt) : impl_(std::make_unique<Impl>(eng, opt)) {}
Server::~Server() = default;

int Server::run() {
  Impl& s = *impl_;
  const ServerOptions& opt = s.opt;
  spdlog::info("xeno-server: {} on http://{}:{} (OpenAI API: /v1/chat/completions)", kModelName, opt.host, opt.port);
  // HTTP on a thread of its own, off worker 0's CPU (threads inherit the affinity of the pinned thread that creates
  // them: the listener and the handler threads it starts would all wake up on worker 0's core); this thread — the one
  // that built the engine — serves the engine's jobs until the listener ends
  bool listened = false;
  std::thread http([&] {
    trace::name_thread("http listen", 1000);
    unpin_thread();
    listened = s.srv.listen(opt.host, opt.port);
    if (!listened) spdlog::error("xeno-server: cannot listen on {}:{}", opt.host, opt.port);
    s.et.stop();
  });
  // SIGTERM / SIGINT (catch_stop_signals) end in this thread: it stops the listener, the engine thread then parks the
  // conversations and returns
  std::thread sig([&] {
    trace::name_thread("signals", 1000);
    const int sn = wait_stop_signal();
    spdlog::info("xeno-server: {}: stopping", sn == SIGTERM ? "SIGTERM" : "SIGINT");
    s.srv.wait_until_ready();  // a stop before the listener runs would be lost
    s.srv.stop();
  });
  sig.detach();  // a listener that failed leaves it waiting: the exit ends it
  trace::name_thread("worker 0 (engine)", 1);
  s.et.loop();
  http.join();
  if (opt.reuse) {
    const double t0 = now_sec();
    s.eng.park_flush();
    spdlog::info("xeno-server: conversation store at exit: {} in DDR, {} on disk ({}); parked in {:.0f} ms",
                 s.eng.parked_count(), s.eng.parked_disk_count(), human_bytes((double)s.eng.parked_disk_bytes()),
                 (now_sec() - t0) * 1e3);
  }
  return listened ? 0 : 1;
}

}  // namespace xeno::server
