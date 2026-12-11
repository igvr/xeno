// core/json.h: what Json::parse (yyjson behind xeno's DOM) must read, repair and refuse. A request's body reaches
// it from the network, so the cases are the ones a client can send: nesting without end, halves of surrogate
// pairs, bytes that are no UTF-8 or belong escaped (both pass through), numbers at the edges, text after the value.
// Then a real tokenizer.json through parse, dump and parse again.
//   build/tests/test_json [tokenizer.json = data/packs/dsv41-syn/tokenizer.json]      ends with "JSON OK"
#include <fmt/format.h>

#include <cmath>
#include <fstream>
#include <sstream>

#include "core/check.h"
#include "core/common.h"
#include "core/json.h"
#include "test_util.h"

using namespace xeno;

static bool refused(const std::string& text) {
  try {
    Json::parse(text);
  } catch (const std::exception&) {
    return true;
  }
  return false;
}
static std::string str_of(const std::string& json_string) {
  const Json j = Json::parse("[" + json_string + "]");
  return j.arr()[0].str();
}

int main(int argc, char** argv) {
  const std::string tj = argc > 1 ? argv[1] : "data/packs/dsv41-syn/tokenizer.json";
  // nesting
  TEST_CHECK(refused(std::string(100000, '[')), "100,000 open brackets are refused");
  TEST_CHECK(refused(std::string(2000000, '[')), "2,000,000 open brackets are refused");
  TEST_CHECK(refused(std::string(5000, '[') + std::string(5000, ']')), "5,000 levels are refused (the DOM's bound)");
  {
    std::string s;
    for (int i = 0; i < 400; ++i) s += i % 2 ? "[" : "{\"k\":";
    s += "1";
    for (int i = 400; i-- > 0;) s += i % 2 ? "]" : "}";
    const Json j = Json::parse(s);
    TEST_CHECK(j.is_object() && Json::parse(j.dump()).dump() == j.dump(), "400 levels parse and dump");
  }
  // strings
  TEST_CHECK(str_of("\"\\ud83d\\ude00\"") == "\xF0\x9F\x98\x80", "a surrogate pair is one character");
  TEST_CHECK(str_of("\"a\\ud83d\"") == "a\xEF\xBF\xBD", "a lone high surrogate is U+FFFD");
  TEST_CHECK(str_of("\"\\ude00b\"") ==
                 "\xEF\xBF\xBD"
                 "b",
             "a lone low surrogate is U+FFFD");
  TEST_CHECK(str_of("\"\\ud83d\\u0041\"") ==
                 "\xEF\xBF\xBD"
                 "A",
             "a high surrogate before another escape is U+FFFD");
  TEST_CHECK(str_of("\"\\ud83d\\ud83d\\ude00\"") == "\xEF\xBF\xBD\xF0\x9F\x98\x80", "a lone surrogate before a pair");
  TEST_CHECK(str_of("\"\\\\ud83d\"") == "\\ud83d", "an escaped backslash before u is text");
  TEST_CHECK(str_of("\"x\\u0000y\"") == std::string("x\0y", 3), "an escaped NUL stays in the string");
  TEST_CHECK(str_of("\"caf\xC3\xA9 \\n\\t\\\"\"") == "caf\xC3\xA9 \n\t\"", "UTF-8 and the short escapes");
  TEST_CHECK(str_of("\"a\xFF\xC3z\"") == "a\xFF\xC3z", "bytes that are no UTF-8 pass through");
  // numbers
  {
    const Json j = Json::parse(
        "[0, -1, 9223372036854775807, -9223372036854775808, 18446744073709551615, 1e3, 1.5, -0.25, NaN, Infinity, "
        "-Infinity]");
    TEST_CHECK(j[(size_t)0].i64() == 0 && j[(size_t)1].i64() == -1 && j[(size_t)2].i64() == INT64_MAX &&
                   j[(size_t)3].i64() == INT64_MIN,
               "64-bit integers");
    TEST_CHECK((uint64_t)j[(size_t)4].i64() == UINT64_MAX, "the largest unsigned integer");
    TEST_CHECK(j[(size_t)5].num() == 1000.0 && j[(size_t)6].num() == 1.5 && j[(size_t)7].num() == -0.25, "reals");
    TEST_CHECK(std::isnan(j[(size_t)8].num()) && std::isinf(j[(size_t)9].num()) && j[(size_t)10].num() < 0,
               "NaN and the infinities");
    TEST_CHECK(Json::parse("{\"n\": 12}").get_int("n", 0) == 12 && Json::parse("{\"n\": 12.0}").get_num("n", 0) == 12.0,
               "the getters");
  }
  // structure
  {
    const Json j =
        Json::parse("\xEF\xBB\xBF {\"z\": 1, \"a\": [true, false, null], \"m\": {\"k\": \"v\"}, \"z\": 2}\n");
    TEST_CHECK(j.obj().size() == 4 && j.obj()[0].first == "z" && j.obj()[1].first == "a" && j.obj()[2].first == "m",
               "keys keep their order (after a byte order mark)");
    TEST_CHECK(j["z"].i64() == 1 && j["a"].size() == 3 && j["a"][(size_t)2].is_null() && j["m"]["k"].str() == "v" &&
                   j["none"].is_null(),
               "lookups");
  }
  TEST_CHECK(refused("") && refused("{") && refused("{\"a\":}") && refused("[1,]") && refused("{\"a\" 1}"),
             "broken structure is refused");
  TEST_CHECK(refused("{} x") && refused("[1] [2]"), "text after the value is refused");
  TEST_CHECK(refused("\"abc") && refused("\"\\q\"") && refused("\"\\u12\""), "broken strings are refused");
  TEST_CHECK(str_of("\"a\nb\tc\"") == "a\nb\tc",
             "unescaped control characters pass through (with the bytes that are no UTF-8)");
  TEST_CHECK(refused("01") && refused("1.") && refused("+1") && refused("nul"),
             "broken numbers and literals are refused");
  // a real file, and a request the size of a long conversation
  {
    std::ifstream f(tj);
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string text = ss.str();
    XENO_CHECK(!text.empty(), "cannot read {}", tj);
    const double t0 = now_sec();
    const Json j = Json::parse(text);
    const double t1 = now_sec();
    const std::string d = j.dump();
    TEST_CHECK(j["model"]["vocab"].obj().size() > 1000 && j["added_tokens"].is_array(),
               "tokenizer.json: the vocabulary is there");
    TEST_CHECK(Json::parse(d).dump() == d, "tokenizer.json: dump, parse and dump again is the same text");
    Json body = Json::object(), msgs = Json::array(), m = Json::object();
    m["role"] = Json("user");
    m["content"] = Json(text.substr(0, 1000000));
    for (int i = 0; i < 2; ++i) msgs.push_back(m);
    body["messages"] = msgs;
    const std::string rq = body.dump();
    const double t2 = now_sec();
    const Json back = Json::parse(rq);
    const double t3 = now_sec();
    TEST_CHECK(back["messages"][(size_t)1]["content"].str() == m["content"].str(),
               "a 2 MB request body comes back whole");
    fmt::print("{}: {:.1f} MB parsed in {:.1f} ms ({:.0f} MB/s); a {:.1f} MB request body in {:.1f} ms\n", tj,
               text.size() / 1e6, (t1 - t0) * 1e3, text.size() / 1e6 / (t1 - t0), rq.size() / 1e6, (t3 - t2) * 1e3);
  }
  return test_finish("JSON OK");
}
