// Shared helpers of the unit tests: checks that record a failure and go on, and the test's last line.
//   TEST_CHECK(cond);                          on failure: "FAIL file:line: cond", counted, the test continues
//   TEST_CHECK(cond, "row {} got {}", r, v);   ... with a fmt message
//   TEST_REQUIRE(cond, ...);                   as TEST_CHECK, then ends the process (exit code 1) on failure
//   TEST_NEAR(a, b, tol, ...);                 |a - b| <= tol, the values printed on failure
//   test_near(a, b, abs_tol, rel_tol = 0)      |a - b| <= abs_tol + rel_tol * max(|a|, |b|) (NaN never near)
//   test_failures()                            failures recorded so far (thread-safe)
//   return test_finish("POOL OK");             prints the success line, or "FAIL: N check(s) failed"; the exit code
// Failures go to stdout (CTest matches the success line: tests/CMakeLists.txt).
#pragma once
#include <fmt/format.h>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>

namespace xeno {

namespace test_detail {
inline std::atomic<int> failures{0};

inline void fail(const char* file, int line, const char* cond, const std::string& msg = {}) {
  failures.fetch_add(1, std::memory_order_relaxed);
  if (msg.empty())
    fmt::print("FAIL {}:{}: {}\n", file, line, cond);
  else
    fmt::print("FAIL {}:{}: {}: {}\n", file, line, cond, msg);
  std::fflush(stdout);
}
template <class... A>
void fail(const char* file, int line, const char* cond, fmt::format_string<A...> f, A&&... a) {
  fail(file, line, cond, fmt::format(f, std::forward<A>(a)...));
}
inline std::string near_note(double a, double b, double tol, const std::string& msg) {
  std::string s = fmt::format("{} vs {} (tol {})", a, b, tol);
  return msg.empty() ? s : msg + ": " + s;
}
}  // namespace test_detail

inline int test_failures() { return test_detail::failures.load(std::memory_order_relaxed); }

inline bool test_near(double a, double b, double abs_tol, double rel_tol = 0) {
  return std::fabs(a - b) <= abs_tol + rel_tol * std::fmax(std::fabs(a), std::fabs(b));
}

inline int test_finish(const char* ok_line) {
  const int n = test_failures();
  if (n == 0)
    fmt::print("{}\n", ok_line);
  else
    fmt::print("FAIL: {} check(s) failed\n", n);
  std::fflush(stdout);
  return n == 0 ? 0 : 1;
}

}  // namespace xeno

#define TEST_CHECK(cond, ...)                                                                     \
  do {                                                                                            \
    if (!(cond)) ::xeno::test_detail::fail(__FILE__, __LINE__, #cond __VA_OPT__(, ) __VA_ARGS__); \
  } while (0)

#define TEST_REQUIRE(cond, ...)                                                        \
  do {                                                                                 \
    if (!(cond)) {                                                                     \
      ::xeno::test_detail::fail(__FILE__, __LINE__, #cond __VA_OPT__(, ) __VA_ARGS__); \
      ::xeno::test_finish("");                                                         \
      std::exit(1);                                                                    \
    }                                                                                  \
  } while (0)

#define TEST_NEAR(a, b, tol, ...)                                                                    \
  do {                                                                                               \
    const double test_a_ = (a), test_b_ = (b), test_tol_ = (tol);                                    \
    if (!::xeno::test_near(test_a_, test_b_, test_tol_))                                             \
      ::xeno::test_detail::fail(                                                                     \
          __FILE__, __LINE__, #a " ~ " #b,                                                           \
          ::xeno::test_detail::near_note(test_a_, test_b_, test_tol_, fmt::format("" __VA_ARGS__))); \
  } while (0)
