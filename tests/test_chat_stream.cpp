// xeno-server's stream frames (server/chat_stream.h ChatStream) against the frames built per delta with a
// JSON DOM (the reference below): random completions — reasoning, </think> split across pieces, content, tool-call
// blocks and look-alikes of their marker, unicode, quotes, backslashes, control bytes — cut into random pieces, with
// and without thinking and tools. PASS: every frame byte-identical, in the same order, and the same tool calls.
//   build/tests/test_chat_stream [cases = 3000]      ends with "CHAT STREAM OK"
#include <fmt/format.h>

#include <random>

#include "core/common.h"
#include "server/chat_stream.h"
using namespace xeno;

namespace {

// the reference: every frame built with a JSON DOM
struct Ref {
  std::string id, model;
  int64_t created;
  bool thinking, has_tools;
  std::vector<std::string>& out;
  bool in_reasoning;
  std::string pending, all, cpend;
  bool in_tools = false;
  const std::string tc_mark = tool_calls_marker();
  Ref(std::string i, int64_t c, std::string m, bool th, bool t, std::vector<std::string>& o)
      : id(std::move(i)), model(std::move(m)), created(c), thinking(th), has_tools(t), out(o), in_reasoning(th) {}
  static std::string sse(const Json& j) { return "data: " + j.dump() + "\n\n"; }
  bool send(const Json& d) {
    Json ch = Json::object(), chs = Json::array(), r = Json::object();
    ch["index"] = (int64_t)0;
    ch["delta"] = d;
    ch["finish_reason"] = Json();
    chs.push_back(ch);
    r["id"] = id;
    r["object"] = "chat.completion.chunk";
    r["created"] = created;
    r["model"] = model;
    r["choices"] = chs;
    out.push_back(sse(r));
    return true;
  }
  bool delta(const char* key, const std::string& text) {
    if (text.empty()) return true;
    Json d = Json::object();
    d[key] = text;
    return send(d);
  }
  bool content(const std::string& p) {
    if (!has_tools) return delta("content", p);
    cpend += p;
    if (in_tools) return true;
    const size_t k = cpend.find(tc_mark);
    if (k != std::string::npos) {
      in_tools = true;
      const bool ok = delta("content", cpend.substr(0, k));
      cpend.erase(0, k);
      return ok;
    }
    size_t keep = std::min(cpend.size(), tc_mark.size() - 1);
    while (keep > 0 && tc_mark.compare(0, keep, cpend, cpend.size() - keep, keep) != 0) --keep;
    const bool ok = delta("content", cpend.substr(0, cpend.size() - keep));
    cpend.erase(0, cpend.size() - keep);
    return ok;
  }
  void start() {
    Json d = Json::object();
    d["role"] = "assistant";
    d["content"] = "";
    send(d);
  }
  bool piece(const std::string& p) {
    all += p;
    if (!in_reasoning) return content(p);
    pending += p;
    size_t k = pending.find("</think>");
    if (k == std::string::npos) {
      static const std::string kTag = "</think>";
      size_t keep = std::min(pending.size(), kTag.size() - 1);
      while (keep > 0 && kTag.compare(0, keep, pending, pending.size() - keep, keep) != 0) --keep;
      bool ok = delta("reasoning_content", pending.substr(0, pending.size() - keep));
      pending.erase(0, pending.size() - keep);
      return ok;
    }
    in_reasoning = false;
    bool ok = delta("reasoning_content", pending.substr(0, k));
    std::string rest = pending.substr(k + 8);
    pending.clear();
    return ok && content(rest);
  }
  Json finish() {
    if (in_reasoning) delta("reasoning_content", pending);
    Json calls = Json::array();
    if (has_tools) {
      calls = ChatStream::with_ids(parse_completion(all, thinking).tool_calls, id, true);
      if (calls.arr().empty())
        delta("content", cpend);
      else {
        Json d = Json::object();
        d["tool_calls"] = calls;
        send(d);
      }
    }
    return calls;
  }
};

const char* kParts[] = {"Let me think",
                        " about it.",
                        "</think>",
                        "</thi",
                        "nk>",
                        "<",
                        "</",
                        "</t",
                        "plain text",
                        "\n",
                        "\n\n",
                        "\"quoted\"",
                        "back\\slash",
                        "tab\there",
                        "\r\n",
                        "\x01\x02\x1f ctl",
                        "\x7f",
                        "日本語",
                        "🎉",
                        "\xe2\x82",
                        "\xac",
                        "é",
                        "{\"json\": 1}",
                        "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"bash\">\n<｜DSML｜ parameter name=\"cmd\" "
                        "string=\"true\">ls -l</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
                        "\n\n<｜DSML｜ calls>",
                        "\n\n<｜DS",
                        "ML｜ calls>",
                        "<｜DSML｜ invoke name=\"read\">\n<｜DSML｜ parameter name=\"n\" string=\"false\">12</｜DSML｜ "
                        "parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
                        "<｜end▁of▁sentence｜>",
                        "",
                        "x",
                        "  "};
constexpr int kN = sizeof kParts / sizeof kParts[0];

}  // namespace

int main(int argc, char** argv) {
  const int cases = argc > 1 ? atoi(argv[1]) : 3000;
  std::mt19937_64 r(11);
  int bad = 0;
  long frames = 0, pieces_n = 0;
  double t_ref = 0, t_new = 0;  // seconds in the two formatters (their piece calls)
  for (int c = 0; c < cases; ++c) {
    const bool thinking = r() % 3 != 0, tools = r() % 2;
    const std::string id = "chatcmpl-1764000000-" + std::to_string(c),
                      model = c % 7 ? "deepseek-v4.1-flash" : "m\"odel\\";
    const int64_t created = 1764000000 + c;
    // a completion, then cut into pieces anywhere (a token's bytes may be a partial UTF-8 sequence)
    std::string text;
    const int np = 1 + (int)(r() % 24);
    for (int i = 0; i < np; ++i) text += kParts[r() % kN];
    std::vector<std::string> pieces;
    for (size_t b = 0; b < text.size();) {
      const size_t n = std::min(text.size() - b, (size_t)(r() % 12));
      pieces.push_back(text.substr(b, n));
      b += n;
    }
    std::vector<std::string> want, got;
    Ref ref(id, created, model, thinking, tools, want);
    ref.start();
    double t0 = now_sec();
    for (auto& p : pieces) ref.piece(p);
    t_ref += now_sec() - t0;
    pieces_n += (long)pieces.size();
    const Json want_calls = ref.finish();
    ChatStream cs(id, created, model, thinking, tools);
    auto write = [&](const std::string& f) {
      got.push_back(f);
      return true;
    };
    write(cs.role_frame());
    t0 = now_sec();
    for (auto& p : pieces) cs.piece(p, write);
    t_new += now_sec() - t0;
    Json calls;
    cs.finish(id, calls, write);
    frames += (long)want.size();
    const bool ok = want == got && want_calls.dump() == calls.dump() && cs.text() == text;
    if (!ok && ++bad <= 5) {
      fmt::print("case {}: {} / {} frames\n", c, want.size(), got.size());
      for (size_t i = 0; i < std::max(want.size(), got.size()); ++i) {
        const std::string a = i < want.size() ? want[i] : "-", b = i < got.size() ? got[i] : "-";
        if (a != b) {
          fmt::print("  frame {}\n  want {}  got  {}", i, a, b);
          break;
        }
      }
    }
  }
  fmt::print("{} cases, {} pieces, {} frames, {} differ; per piece: DOM frames {:.0f} ns, ChatStream {:.0f} ns\n{}\n",
             cases, pieces_n, frames, bad, t_ref / pieces_n * 1e9, t_new / pieces_n * 1e9,
             bad ? "CHAT STREAM FAIL" : "CHAT STREAM OK");
  return bad != 0;
}
