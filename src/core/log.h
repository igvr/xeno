// Logging is spdlog: call spdlog::info / warn / error / debug / trace with fmt format strings.
// The default logger writes to stderr as "[seconds-since-start L] message"; with Tracy enabled every line is also a
// message on the profiler's timeline.
#pragma once
#include <spdlog/spdlog.h>

#include <string_view>

namespace xeno::log {

// Applies a level name (trace, debug, info, warn, error, critical, off). False for an unknown name.
bool set_level(std::string_view name);

// Seconds since the process started, the clock of the log prefix.
double uptime();

}  // namespace xeno::log
