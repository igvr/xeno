#include "core/json.h"

#include <fmt/format.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iterator>
#include <stdexcept>

#include "core/check.h"
#include "yyjson/yyjson.h"

namespace xeno {

static const Json kNull;

// Parsing is yyjson's (no recursion; strict about escapes, numbers and structure); the DOM is ours. Accepted beyond
// RFC 8259: NaN / Infinity (configs written by Python), a byte order mark, and strings holding invalid UTF-8 or
// unescaped control characters. Such strings pass through unchanged: clients send tool output without escaping it.
struct JsonParser {
  // Building, dumping and destroying the DOM recurse once per level of nesting: the bound keeps the stack bounded.
  static constexpr int kMaxDepth = 512;
  static Json value(yyjson_val* v, int depth) {
    if (depth > kMaxDepth) throw std::runtime_error(fmt::format("json parse error: nested deeper than {}", kMaxDepth));
    switch (yyjson_get_type(v)) {
      case YYJSON_TYPE_NULL:
        return Json();
      case YYJSON_TYPE_BOOL:
        return Json(yyjson_get_bool(v));
      case YYJSON_TYPE_NUM:
        if (yyjson_is_sint(v)) return Json((int64_t)yyjson_get_sint(v));
        if (yyjson_is_uint(v)) {
          const uint64_t u = yyjson_get_uint(v);
          return u <= (uint64_t)INT64_MAX ? Json((int64_t)u) : Json(u);
        }
        return Json(yyjson_get_real(v));
      case YYJSON_TYPE_STR:
        return Json(std::string(yyjson_get_str(v), yyjson_get_len(v)));
      case YYJSON_TYPE_ARR: {
        Json j = Json::array();
        j.a_.reserve(yyjson_arr_size(v));
        yyjson_arr_iter it = yyjson_arr_iter_with(v);
        while (yyjson_val* e = yyjson_arr_iter_next(&it)) j.a_.push_back(value(e, depth + 1));
        return j;
      }
      case YYJSON_TYPE_OBJ: {
        Json j = Json::object();
        j.o_.reserve(yyjson_obj_size(v));
        yyjson_obj_iter it = yyjson_obj_iter_with(v);
        while (yyjson_val* k = yyjson_obj_iter_next(&it))
          j.o_.emplace_back(std::string(yyjson_get_str(k), yyjson_get_len(k)),
                            value(yyjson_obj_iter_get_val(k), depth + 1));
        return j;
      }
      default:
        throw std::runtime_error("json parse error: a value of no JSON type");
    }
  }
};

// A \uD800-\uDFFF escape that is not half of a pair is no character, and yyjson refuses the text. Clients produce
// them all the same (a string cut between the two halves of a pair, then escaped): U+FFFD takes its place.
// False: the text has none (`out` is not written).
static bool replace_lone_surrogates(const std::string& in, std::string& out) {
  auto unit = [&](size_t i) -> int {  // the code unit of a \uXXXX at i, or -1
    if (i + 6 > in.size() || in[i] != '\\' || in[i + 1] != 'u') return -1;
    int v = 0;
    for (size_t k = i + 2; k < i + 6; ++k) {
      const char c = in[k];
      const int d = c >= '0' && c <= '9'   ? c - '0'
                    : c >= 'a' && c <= 'f' ? c - 'a' + 10
                    : c >= 'A' && c <= 'F' ? c - 'A' + 10
                                           : -1;
      if (d < 0) return -1;
      v = v << 4 | d;
    }
    return v;
  };
  std::vector<size_t> lone;
  for (size_t i = in.find('\\'); i != std::string::npos && i + 1 < in.size(); i = in.find('\\', i)) {
    const int u = unit(i);
    if (u < 0) {  // another escape (\\ among them: the character after it starts nothing)
      i += 2;
      continue;
    }
    const int lo = u >= 0xD800 && u < 0xDC00 ? unit(i + 6) : -1;
    if (lo >= 0xDC00 && lo < 0xE000) {
      i += 12;
      continue;
    }
    if (u >= 0xD800 && u < 0xE000) lone.push_back(i);
    i += 6;
  }
  if (lone.empty()) return false;
  out = in;
  for (size_t i : lone) out.replace(i + 2, 4, "fffd");
  return true;
}

Json Json::parse(const std::string& text) {
  std::string fixed;
  const std::string& t = replace_lone_surrogates(text, fixed) ? fixed : text;
  yyjson_read_err err;
  yyjson_doc* doc = yyjson_read_opts(
      const_cast<char*>(t.data()), t.size(),
      YYJSON_READ_ALLOW_INF_AND_NAN | YYJSON_READ_ALLOW_INVALID_UNICODE | YYJSON_READ_ALLOW_BOM, nullptr, &err);
  if (!doc) {
    const size_t at = std::min(err.pos, t.size());
    throw std::runtime_error(
        fmt::format("json parse error: {} at byte {} near {}", err.msg, err.pos, std::string_view(t).substr(at, 20)));
  }
  struct Free {
    yyjson_doc* d;
    ~Free() { yyjson_doc_free(d); }
  } free_doc{doc};
  return JsonParser::value(yyjson_doc_get_root(doc), 1);
}

double Json::num() const {
  XENO_CHECK(type_ == Number, "not a number");
  return d_;
}
int64_t Json::i64() const {
  XENO_CHECK(type_ == Number, "not a number");
  return is_int_ ? i_ : (int64_t)d_;
}
bool Json::boolean() const {
  XENO_CHECK(type_ == Bool, "not a bool");
  return b_;
}
const std::string& Json::str() const {
  XENO_CHECK(type_ == String, "not a string");
  return s_;
}
std::string& Json::str() {
  XENO_CHECK(type_ == String, "not a string");
  return s_;
}
const std::vector<Json>& Json::arr() const {
  XENO_CHECK(type_ == Array, "not an array");
  return a_;
}
std::vector<Json>& Json::arr() {
  XENO_CHECK(type_ == Array, "not an array");
  return a_;
}
const std::vector<std::pair<std::string, Json>>& Json::obj() const {
  XENO_CHECK(type_ == Object, "not an object");
  return o_;
}

bool Json::has(const std::string& k) const {
  if (type_ != Object) return false;
  for (auto& kv : o_)
    if (kv.first == k) return true;
  return false;
}
const Json& Json::operator[](const std::string& k) const {
  if (type_ != Object) return kNull;
  for (auto& kv : o_)
    if (kv.first == k) return kv.second;
  return kNull;
}
Json& Json::operator[](const std::string& k) {
  if (type_ == Null) type_ = Object;
  XENO_CHECK(type_ == Object, "not an object");
  for (auto& kv : o_)
    if (kv.first == k) return kv.second;
  o_.emplace_back(k, Json());
  return o_.back().second;
}
const Json& Json::operator[](size_t i) const {
  XENO_CHECK(type_ == Array && i < a_.size(), "index {} of {}", i, size());
  return a_[i];
}
size_t Json::size() const { return type_ == Array ? a_.size() : type_ == Object ? o_.size() : 0; }
void Json::push_back(Json v) {
  if (type_ == Null) type_ = Array;
  XENO_CHECK(type_ == Array, "not an array");
  a_.push_back(std::move(v));
}

std::vector<int64_t> Json::get_ints(const std::string& k) const {
  std::vector<int64_t> r;
  const Json& v = (*this)[k];
  if (v.is_array())
    for (auto& e : v.arr()) r.push_back(e.i64());
  return r;
}

void Json::append_quoted(std::string& out, std::string_view s) {
  out += '"';
  size_t b = 0;  // s[b, i): bytes that go out as they are
  for (size_t i = 0; i < s.size(); ++i) {
    const unsigned char c = (unsigned char)s[i];
    if (c >= 0x20 && c != '"' && c != '\\') continue;
    out.append(s.data() + b, i - b);
    b = i + 1;
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        fmt::format_to(std::back_inserter(out), "\\u{:04x}", c);
    }
  }
  out.append(s.data() + b, s.size() - b);
  out += '"';
}

void Json::dump_to(std::string& out, int indent, int depth) const {
  auto nl = [&](int d) {
    if (indent >= 0) {
      out += '\n';
      out.append((size_t)(indent * d), ' ');
    }
  };
  switch (type_) {
    case Null:
      out += "null";
      break;
    case Bool:
      out += b_ ? "true" : "false";
      break;
    case Number:
      if (is_int_)
        out += std::to_string(i_);
      else if (std::isnan(d_))
        out += "NaN";
      else if (std::isinf(d_))
        out += d_ > 0 ? "Infinity" : "-Infinity";
      else {
        char buf[32];
        out.append(buf, (size_t)snprintf(buf, sizeof buf, "%.17g", d_));
      }
      break;
    case String:
      append_quoted(out, s_);
      break;
    case Array:
      out += '[';
      for (size_t i = 0; i < a_.size(); ++i) {
        if (i) out += ',';
        nl(depth + 1);
        a_[i].dump_to(out, indent, depth + 1);
      }
      if (!a_.empty()) nl(depth);
      out += ']';
      break;
    case Object:
      out += '{';
      for (size_t i = 0; i < o_.size(); ++i) {
        if (i) out += ',';
        nl(depth + 1);
        append_quoted(out, o_[i].first);
        out += indent >= 0 ? ": " : ":";
        o_[i].second.dump_to(out, indent, depth + 1);
      }
      if (!o_.empty()) nl(depth);
      out += '}';
      break;
  }
}

std::string Json::dump(int indent) const {
  std::string out;
  dump_to(out, indent, 0);
  return out;
}

}  // namespace xeno
