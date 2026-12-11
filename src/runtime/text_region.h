// Where a reply is while it is generated: inside a fenced code block, inside the chat format's tool-call block, or in
// ordinary text. The copy draft lane (runtime/copy_draft.h) drafts in the first two only: there a reply repeats its
// context (a file rewritten, a call's arguments), in ordinary text it rarely does.
//   * a code block: Markdown's fence. A line whose first characters after blanks are three or more backticks or
//     tildes opens it (the rest of the line is its info string); a line of at least as many of the same character
//     and nothing but blanks after them closes it.
//   * a tool call: from the text `open` to the text `close` (runtime/chat.h tool_calls_open / tool_calls_close).
// push() takes the reply's text in pieces of any size (a marker may arrive split over pieces).
#pragma once
#include <algorithm>
#include <string>
#include <string_view>

namespace xeno {

class TextRegion {
 public:
  TextRegion() = default;
  TextRegion(std::string open, std::string close) : open_(std::move(open)), close_(std::move(close)) {}
  void reset() {
    line_ = Line::Indent;
    run_c_ = fence_c_ = 0;
    run_n_ = fence_n_ = 0;
    call_ = false;
    tail_.clear();
  }
  void push(std::string_view piece) {
    for (const char c : piece) fence(c);
    if (open_.empty() || close_.empty()) return;
    tail_.append(piece);
    size_t at = 0;
    for (;;) {
      const std::string& m = call_ ? close_ : open_;
      const size_t p = tail_.find(m, at);
      if (p == std::string::npos) break;
      call_ = !call_;
      at = p + m.size();
    }
    // what a marker split over two pieces needs of this one: all but its last byte
    const size_t keep = std::max(open_.size(), close_.size()) - 1;
    tail_.erase(0, std::max(at, tail_.size() > keep ? tail_.size() - keep : 0));
  }
  bool in_code() const { return fence_n_ > 0; }
  bool in_call() const { return call_; }
  bool copies() const { return in_code() || in_call(); }

 private:
  static constexpr int kFenceMin = 3;  // Markdown: a fence is at least three of its character
  // the current line: blanks only so far, in the run of fence characters that follows them, in the blanks behind a
  // run that closes the block if the line ends there, or past all that
  enum class Line { Indent, Run, Close, Text };
  static bool blank(char c) { return c == ' ' || c == '\t' || c == '\r'; }
  void fence(char c) {
    switch (line_) {
      case Line::Indent:
        if (blank(c)) return;
        if (c == '`' || c == '~') {
          run_c_ = c, run_n_ = 1, line_ = Line::Run;
          return;
        }
        break;
      case Line::Run:
        if (c == run_c_) {
          ++run_n_;
          return;
        }
        if (run_n_ >= kFenceMin) {
          if (!fence_n_) {
            fence_c_ = run_c_, fence_n_ = run_n_;
          } else if (run_c_ == fence_c_ && run_n_ >= fence_n_) {
            if (c == '\n')
              fence_n_ = 0;
            else if (blank(c)) {
              line_ = Line::Close;
              return;
            }
          }
        }
        break;
      case Line::Close:
        if (blank(c)) return;
        if (c == '\n') fence_n_ = 0;
        break;
      case Line::Text:
        break;
    }
    line_ = c == '\n' ? Line::Indent : Line::Text;
  }
  std::string open_, close_, tail_;
  Line line_ = Line::Indent;
  char run_c_ = 0, fence_c_ = 0;
  int run_n_ = 0, fence_n_ = 0;  // fence_n_: the open block's fence length (0: no block)
  bool call_ = false;
};

}  // namespace xeno
