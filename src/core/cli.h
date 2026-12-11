// Command lines of the tools: CLI11 (third_party/CLI11, BSD-3-Clause) and the value shapes several tools share.
// A value CLI11 cannot convert whole ("8k" for a number), a missing or unknown option, or a failed check ends the
// tool with CLI11's message and exit code (CLI11_PARSE); `--help` lists every option of the command.
#pragma once
#include <CLI11.hpp>
#include <string>
#include <vector>

namespace xeno::cli {

// --name LO-HI or N (= N-N): an inclusive range, e.g. of layers
CLI::Option* add_range(CLI::App& app, const std::string& name, int& lo, int& hi, const std::string& desc);

// --name K | auto: a draft count, auto = -1 (adaptive length); a list option of the same values takes this transform
extern const CLI::Validator DraftCount;
CLI::Option* add_drafts(CLI::App& app, const std::string& name, int& k, const std::string& desc);

// --name TEXT | @FILE: the text, or the contents of FILE (long prompts exceed the argument limits)
CLI::Option* add_text(CLI::App& app, const std::string& name, std::string& text, const std::string& desc);

// a value that must compile as an ECMAScript regular expression (std::regex)
extern const CLI::Validator Regex;

// a comma-separated list of numbers, e.g. "15.9" or "15.2,16,16,16"; numbers() gives its values
extern const CLI::Validator NumberList;
std::vector<double> numbers(const std::string& list);

}  // namespace xeno::cli
