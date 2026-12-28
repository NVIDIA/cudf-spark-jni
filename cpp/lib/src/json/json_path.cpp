/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "definitions.hpp"

#include <cudf_spark/json_path.hpp>

#include <charconv>
#include <limits>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace cudf_spark_jni {

namespace {

constexpr bool is_regex_parser_ws(char c) noexcept
{
  return c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '\f' || c == '\r';
}

constexpr bool is_ascii_digit(char c) noexcept { return c >= '0' && c <= '9'; }

std::size_t skip_ws(std::string_view s, std::size_t pos) noexcept
{
  while (pos < s.size() && is_regex_parser_ws(s[pos])) {
    ++pos;
  }
  return pos;
}

bool parse_dot_field(std::string_view s,
                     std::size_t& pos,
                     std::vector<json_path_instruction>& instructions)
{
  pos              = skip_ws(s, pos + 1);
  auto const start = pos;
  while (pos < s.size() && s[pos] != '.' && s[pos] != '[') {
    ++pos;
  }
  if (pos == start) { return false; }
  instructions.emplace_back(
    path_instruction_type::NAMED, std::string{s.substr(start, pos - start)}, -1);
  return true;
}

bool parse_quoted_field(std::string_view s,
                        std::size_t& pos,
                        bool allow_quoted_question_mark,
                        std::vector<json_path_instruction>& instructions)
{
  pos              = skip_ws(s, pos + 2);
  auto const start = pos;
  while (pos < s.size() && s[pos] != '\'' && (allow_quoted_question_mark || s[pos] != '?')) {
    ++pos;
  }
  if (pos == start) { return false; }
  auto const name = s.substr(start, pos - start);
  if (s.substr(pos, 2) != "']") { return false; }
  pos += 2;
  instructions.emplace_back(path_instruction_type::NAMED, std::string{name}, -1);
  return true;
}

bool parse_subscript(std::string_view s,
                     std::size_t& pos,
                     bool& always_null,
                     std::vector<json_path_instruction>& instructions)
{
  ++pos;
  if (s.substr(pos, 2) == "*]") {
    pos += 2;
    instructions.emplace_back(path_instruction_type::WILDCARD, std::string{}, -1);
    return true;
  }
  pos = skip_ws(s, pos);
  if (pos >= s.size() || !is_ascii_digit(s[pos])) { return false; }

  auto const digits_start = pos;
  while (pos < s.size() && is_ascii_digit(s[pos])) {
    ++pos;
  }
  int64_t idx_val      = 0;
  auto const [ptr, ec] = std::from_chars(s.data() + digits_start, s.data() + pos, idx_val);
  if (ec != std::errc{} || ptr != s.data() + pos) { return false; }
  if (pos >= s.size() || s[pos] != ']') { return false; }
  ++pos;
  if (idx_val > std::numeric_limits<int32_t>::max()) {
    always_null = true;
  } else {
    instructions.emplace_back(
      path_instruction_type::INDEX, std::string{}, static_cast<int32_t>(idx_val));
  }
  return true;
}

}  // namespace

parsed_json_path inspect_json_path(std::string_view json_path, bool allow_quoted_question_mark)
{
  using enum json_path_status;
  if (!json_path.starts_with('$')) { return {}; }
  std::size_t pos = 1;

  std::vector<json_path_instruction> instructions;
  std::size_t filtered_depth = 0;
  bool always_null           = false;

  while (pos < json_path.size()) {
    // Spark's RegexParsers skips whitespace for literals and regexes, not Char tokens.
    // Keep pos unchanged until a whole node matches. phrase accepts trailing whitespace.
    auto const literal = skip_ws(json_path, pos);
    if (literal == json_path.size()) { break; }
    auto next = pos;
    if (json_path.substr(literal, 2) == ".*") {
      next        = literal + 2;
      always_null = true;
    } else if (json_path.substr(literal, 5) == "['*']") {
      next        = literal + 5;
      always_null = true;
    } else if (json_path.substr(literal, 2) == "['") {
      next = literal;
      if (!parse_quoted_field(json_path, next, allow_quoted_question_mark, instructions)) {
        return {};
      }
    } else if (json_path[pos] == '.') {
      if (!parse_dot_field(json_path, next, instructions)) { return {}; }
    } else if (json_path[pos] == '[') {
      if (!parse_subscript(json_path, next, always_null, instructions)) { return {}; }
    } else {
      return {};
    }
    pos = next;
    ++filtered_depth;
  }

  if (filtered_depth > static_cast<std::size_t>(MAX_JSON_PATH_DEPTH)) {
    return {DEPTH_EXCEEDED, filtered_depth, std::move(instructions)};
  }
  if (always_null) { return {ALWAYS_NULL, filtered_depth, {}}; }
  return {OK, filtered_depth, std::move(instructions)};
}

std::optional<std::vector<json_path_instruction>> parse_json_path(std::string_view json_path,
                                                                  bool allow_quoted_question_mark)
{
  using enum json_path_status;
  switch (auto parsed = inspect_json_path(json_path, allow_quoted_question_mark); parsed.status) {
    case OK: return std::move(parsed.instructions);
    case MALFORMED:
    case ALWAYS_NULL: return std::nullopt;
    case DEPTH_EXCEEDED:
      JNI_FAIL("JSON Path has depth exceeds the maximum allowed value.", std::invalid_argument);
  }
  JNI_UNREACHABLE("Unexpected json_path_status.");
}

}  // namespace cudf_spark_jni
