// Invariant checks that stay on in release builds. A failed check logs file, line, condition and message at
// critical level and aborts: the engine never continues on state it cannot trust.
//   XENO_CHECK(n <= cap, "{} rows exceed the buffer's {}", n, cap);
//   fatal("cannot open {}", path);
#pragma once
#include <fmt/format.h>

#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include "core/common.h"

namespace xeno {

[[noreturn]] void die(const char* file, int line, std::string_view what);

namespace detail {
[[noreturn]] void check_failed(const char* file, int line, const char* cond, std::string_view msg);
inline std::string check_message() { return {}; }
// The format of a check message: checked at compile time like fmt::format_string, passed as one pointer so the failure
// branch of a check inside a hot kernel stays a single call taking its arguments by reference.
template <class... A>
struct CheckFormat {
  const char* s;
  template <size_t N>
  consteval CheckFormat(const char (&lit)[N]) : s(lit) {
    (void)fmt::format_string<A...>(lit);
  }
};
template <class... A>
[[gnu::noinline, gnu::noclone]] std::string check_message(std::type_identity_t<CheckFormat<A...>> f, const A&... a) {
  return fmt::vformat(f.s, fmt::make_format_args(a...));
}
}  // namespace detail

template <class... A>
[[noreturn, gnu::noinline, gnu::noclone]] void fatal(std::type_identity_t<detail::CheckFormat<A...>> f, const A&... a) {
  die(nullptr, 0, fmt::vformat(f.s, fmt::make_format_args(a...)));
}

}  // namespace xeno

#define XENO_CHECK(cond, ...)                                                                                  \
  do {                                                                                                         \
    if (XENO_UNLIKELY(!(cond)))                                                                                \
      ::xeno::detail::check_failed(__FILE__, __LINE__, #cond, ::xeno::detail::check_message(__VA_ARGS__));     \
  } while (0)

#ifdef NDEBUG
#define XENO_DCHECK(cond, ...) \
  do {                         \
  } while (0)
#else
#define XENO_DCHECK(cond, ...) XENO_CHECK(cond, __VA_ARGS__)
#endif
