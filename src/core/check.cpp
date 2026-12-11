#include "core/check.h"

#include <cstdlib>

#include "core/log.h"

namespace xeno {

void die(const char* file, int line, std::string_view what) {
  if (file)
    spdlog::critical("{}:{}: {}", file, line, what);
  else
    spdlog::critical("{}", what);
  spdlog::default_logger()->flush();
  std::abort();
}

namespace detail {
void check_failed(const char* file, int line, const char* cond, std::string_view msg) {
  die(file, line, msg.empty() ? fmt::format("check failed: {}", cond) : fmt::format("check failed: {} :: {}", cond, msg));
}
}  // namespace detail

}  // namespace xeno
