#include "core/cli.h"

#include <limits>
#include <map>
#include <regex>

#include "core/check.h"
#include "core/common.h"

namespace xeno::cli {

CLI::Option* add_range(CLI::App& app, const std::string& name, int& lo, int& hi, const std::string& desc) {
  return app
      .add_option_function<std::string>(
          name,
          [&lo, &hi, name](const std::string& v) {
            const size_t d = v.find('-');
            int a = 0, b = 0;
            if (!CLI::detail::lexical_cast(v.substr(0, d), a) ||
                !CLI::detail::lexical_cast(d == std::string::npos ? v.substr(0, d) : v.substr(d + 1), b) || a < 0 ||
                b < a)
              throw CLI::ValidationError(name, "\"" + v + "\" is not LO-HI or N (0 <= LO <= HI)");
            lo = a, hi = b;
          },
          desc)
      ->type_name("LO-HI");
}

const CLI::Validator DraftCount =
    CLI::Transformer(std::map<std::string, std::string>{{"auto", "-1"}, {"a", "-1"}}).description("").name("DRAFTS");

CLI::Option* add_drafts(CLI::App& app, const std::string& name, int& k, const std::string& desc) {
  return app.add_option(name, k, desc)
      ->transform(DraftCount)
      ->check(CLI::Range(-1, std::numeric_limits<int>::max()).description(""))
      ->type_name("K|auto");
}

CLI::Option* add_text(CLI::App& app, const std::string& name, std::string& text, const std::string& desc) {
  return app.add_option(name, text, desc)
      ->transform(CLI::Validator(
          [](std::string& v) -> std::string {
            if (v.empty() || v[0] != '@') return {};
            const std::string f = v.substr(1);
            if (!file_exists(f)) return "no file " + f;
            v = read_file(f);
            return {};
          },
          "", "TextOrFile"))
      ->type_name("TEXT|@FILE");
}

const CLI::Validator Regex = CLI::Validator(
    [](std::string& v) -> std::string {
      try {
        std::regex re(v);
      } catch (const std::regex_error& e) {
        return "\"" + v + "\" is not a regular expression: " + e.what();
      }
      return {};
    },
    "REGEX", "Regex");

namespace {
bool split_numbers(const std::string& list, std::vector<double>& v) {
  v.clear();
  for (size_t a = 0;;) {
    const size_t b = std::min(list.find(',', a), list.size());
    double x;
    if (!CLI::detail::lexical_cast(list.substr(a, b - a), x)) return false;
    v.push_back(x);
    if (b == list.size()) return true;
    a = b + 1;
  }
}
}  // namespace

const CLI::Validator NumberList = CLI::Validator(
    [](std::string& v) -> std::string {
      std::vector<double> x;
      return split_numbers(v, x) ? std::string() : "\"" + v + "\" is not a comma-separated list of numbers";
    },
    "N[,N..]", "NumberList");

std::vector<double> numbers(const std::string& list) {
  std::vector<double> v;
  XENO_CHECK(split_numbers(list, v), "\"{}\" is not a comma-separated list of numbers", list);
  return v;
}

}  // namespace xeno::cli
