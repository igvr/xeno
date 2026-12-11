#include "core/log.h"

#include <spdlog/cfg/env.h>
#include <spdlog/pattern_formatter.h>
#include <spdlog/sinks/base_sink.h>
#include <spdlog/sinks/stdout_color_sinks.h>

#include <chrono>
#include <mutex>

#include "core/trace.h"

namespace xeno::log {
namespace {

const auto g_start = std::chrono::steady_clock::now();

// %* : seconds since start, right-aligned to 8 columns with millisecond precision.
class UptimeFlag final : public spdlog::custom_flag_formatter {
 public:
  void format(const spdlog::details::log_msg&, const std::tm&, spdlog::memory_buf_t& dest) override {
    fmt::format_to(std::back_inserter(dest), "{:8.3f}", uptime());
  }
  std::unique_ptr<custom_flag_formatter> clone() const override { return std::make_unique<UptimeFlag>(); }
};

#ifdef TRACY_ENABLE
class TracySink final : public spdlog::sinks::base_sink<std::mutex> {
 protected:
  void sink_it_(const spdlog::details::log_msg& msg) override {
    static constexpr uint32_t kColor[] = {0x808080, 0xa0a0a0, 0xffffff, 0xffc000, 0xff4040, 0xff0000, 0};
    TracyMessageC(msg.payload.data(), msg.payload.size(), kColor[msg.level]);
  }
  void flush_() override {}
};
#endif

struct Init {
  Init() {
    auto stderr_sink = std::make_shared<spdlog::sinks::stderr_color_sink_mt>();
    auto formatter = std::make_unique<spdlog::pattern_formatter>();
    formatter->add_flag<UptimeFlag>('*').set_pattern("[%* %^%L%$] %v");
    stderr_sink->set_formatter(std::move(formatter));
    std::vector<spdlog::sink_ptr> sinks{stderr_sink};
#ifdef TRACY_ENABLE
    sinks.push_back(std::make_shared<TracySink>());
#endif
    auto logger = std::make_shared<spdlog::logger>("xeno", sinks.begin(), sinks.end());
    logger->flush_on(spdlog::level::warn);
    spdlog::set_default_logger(std::move(logger));
    spdlog::cfg::load_env_levels();  // SPDLOG_LEVEL=debug etc.
  }
};
const Init g_init;

}  // namespace

bool set_level(std::string_view name) {
  const auto lv = spdlog::level::from_str(std::string(name));
  if (lv == spdlog::level::off && name != "off") return false;
  spdlog::set_level(lv);
  return true;
}

double uptime() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - g_start).count(); }

}  // namespace xeno::log
