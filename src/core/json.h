// Minimal JSON DOM (parse + serialize): safetensors headers, HF configs, tokenizer.json, manifests, the server's
// requests. The parser is yyjson (third_party/yyjson); json.cpp says what it reads beyond the standard.
#pragma once
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace xeno {

class Json {
 public:
  enum Type { Null, Bool, Number, String, Array, Object };
  Json() : type_(Null) {}
  Json(std::nullptr_t) : type_(Null) {}
  Json(bool b) : type_(Bool), b_(b) {}
  Json(double d) : type_(Number), d_(d) {}
  Json(int v) : type_(Number), d_(v), i_(v), is_int_(true) {}
  Json(int64_t v) : type_(Number), d_((double)v), i_(v), is_int_(true) {}
  Json(uint64_t v) : type_(Number), d_((double)v), i_((int64_t)v), is_int_(true) {}
  Json(const char* s) : type_(String), s_(s) {}
  Json(std::string s) : type_(String), s_(std::move(s)) {}
  static Json array() {
    Json j;
    j.type_ = Array;
    return j;
  }
  static Json object() {
    Json j;
    j.type_ = Object;
    return j;
  }

  static Json parse(const std::string& text);
  std::string dump(int indent = -1) const;
  // s as a JSON string literal (quoted, escaped as dump() escapes strings)
  static void append_quoted(std::string& out, std::string_view s);

  Type type() const { return type_; }
  bool is_null() const { return type_ == Null; }
  bool is_number() const { return type_ == Number; }
  bool is_string() const { return type_ == String; }
  bool is_array() const { return type_ == Array; }
  bool is_object() const { return type_ == Object; }
  bool is_bool() const { return type_ == Bool; }

  double num() const;
  int64_t i64() const;
  bool boolean() const;
  const std::string& str() const;
  std::string& str();  // (e.g. to move the string out)
  const std::vector<Json>& arr() const;
  std::vector<Json>& arr();
  const std::vector<std::pair<std::string, Json>>& obj() const;

  bool has(const std::string& k) const;
  const Json& operator[](const std::string& k) const;  // returns null Json if missing
  Json& operator[](const std::string& k);              // inserts
  const Json& operator[](size_t i) const;
  size_t size() const;
  void push_back(Json v);

  // convenience getters with defaults
  double get_num(const std::string& k, double def) const {
    return has(k) && (*this)[k].is_number() ? (*this)[k].num() : def;
  }
  int64_t get_int(const std::string& k, int64_t def) const {
    return has(k) && (*this)[k].is_number() ? (*this)[k].i64() : def;
  }
  std::string get_str(const std::string& k, const std::string& def) const {
    return has(k) && (*this)[k].is_string() ? (*this)[k].str() : def;
  }
  bool get_bool(const std::string& k, bool def) const {
    return has(k) && (*this)[k].is_bool() ? (*this)[k].boolean() : def;
  }
  std::vector<int64_t> get_ints(const std::string& k) const;

 private:
  Type type_;
  bool b_ = false;
  double d_ = 0;
  int64_t i_ = 0;
  bool is_int_ = false;
  std::string s_;
  std::vector<Json> a_;
  std::vector<std::pair<std::string, Json>> o_;
  friend struct JsonParser;
  void dump_to(std::string& out, int indent, int depth) const;
};

}  // namespace xeno
