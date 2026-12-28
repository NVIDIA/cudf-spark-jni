/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf_spark/json_path.hpp>
#include <gtest/gtest.h>

#include <format>
#include <initializer_list>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using cudf_spark_jni::inspect_json_path;
using cudf_spark_jni::json_path_instruction;
using cudf_spark_jni::json_path_status;
using cudf_spark_jni::MAX_JSON_PATH_DEPTH;
using cudf_spark_jni::parse_json_path;
using cudf_spark_jni::path_instruction_type;

TEST(JsonPathTest, ValidPathsAndWhitespaceParity)
{
  using enum path_instruction_type;
  auto const expect_ok = [](char const* path, std::vector<json_path_instruction> const& expected) {
    auto const parsed = inspect_json_path(path);
    EXPECT_EQ(parsed.status, json_path_status::OK) << path;
    EXPECT_EQ(parsed.filtered_depth, expected.size()) << path;
    EXPECT_EQ(parse_json_path(path), std::optional{expected}) << path;
  };
  expect_ok("$", {});
  // Spark's phrase parser accepts trailing whitespace after the last node.
  expect_ok("$   ", {});
  expect_ok("$[0]   ", {{INDEX, "", 0}});
  expect_ok("$['a']   ", {{NAMED, "a", -1}});
  expect_ok("$ ['title'] ", {{NAMED, "title", -1}});

  for (auto const* p :
       {"$.store.bicycle", "$['store'].bicycle", "$.store['bicycle']", "$['store']['bicycle']"}) {
    expect_ok(p, {{NAMED, "store", -1}, {NAMED, "bicycle", -1}});
  }

  auto const expect_named = [&](char const* path, char const* name) {
    expect_ok(path, {{NAMED, name, -1}});
  };
  expect_named("$['key with spaces']", "key with spaces");
  expect_named("$.zip code", "zip code");
  expect_named("$.fb:testid", "fb:testid");
  expect_named("$.\U0001F680", "\U0001F680");
  expect_named(R"($['a.b[0]\\c'])", R"(a.b[0]\\c)");
  expect_named("$['*foo']", "*foo");
  expect_named("$.'a'", "'a'");

  // Leading whitespace after `.` or `['` is skipped by Spark's RegexParsers, while trailing
  // whitespace before `.` / `[` / `']` is retained as part of the field name.
  expect_named("$. a", "a");
  expect_ok("$. a . b ", {{NAMED, "a ", -1}, {NAMED, "b ", -1}});
  expect_ok("$['a'] ['b']", {{NAMED, "a", -1}, {NAMED, "b", -1}});
  expect_ok("$[ 1]", {{INDEX, "", 1}});
  expect_named("$[' b ']", "b ");
  expect_named("$[' *']", "*");
  expect_named("$. *", "*");

  std::vector<json_path_instruction> const expected_complex{{NAMED, "store", -1},
                                                            {INDEX, "", 7},
                                                            {INDEX, "", 2147483647},
                                                            {WILDCARD, "", -1},
                                                            {NAMED, "title", -1}};
  expect_ok("$.store[ 007][2147483647][*] ['title']", expected_complex);
  expect_ok("$. \t\n\v\f\rstore[ 007][2147483647][*] ['title']  ", expected_complex);
}

TEST(JsonPathTest, QuotedQuestionMarkToggle)
{
  EXPECT_TRUE(parse_json_path("$.?", /*allow_quoted_question_mark=*/true).has_value());
  EXPECT_TRUE(parse_json_path("$.?", /*allow_quoted_question_mark=*/false).has_value());
  EXPECT_EQ(inspect_json_path("$['?']", /*allow_quoted_question_mark=*/true).status,
            json_path_status::OK);
  EXPECT_EQ(inspect_json_path("$['?']", /*allow_quoted_question_mark=*/false).status,
            json_path_status::MALFORMED);
  EXPECT_EQ(inspect_json_path("$['a?b']", /*allow_quoted_question_mark=*/true).status,
            json_path_status::OK);
  EXPECT_EQ(inspect_json_path("$['a?b']", /*allow_quoted_question_mark=*/false).status,
            json_path_status::MALFORMED);
}

TEST(JsonPathTest, MalformedVsAlwaysNullVsDepthExceeded)
{
  auto const check_malformed = [](std::initializer_list<char const*> paths) {
    for (auto const* path : paths) {
      EXPECT_EQ(inspect_json_path(path).status, json_path_status::MALFORMED) << path;
      EXPECT_FALSE(parse_json_path(path).has_value()) << path;
    }
  };
  check_malformed({"", "store", "$.", "$.*foo", "$..no_recursive"});
  check_malformed({"  $ . store[ 007 ][2147483647][ * ] ['title']  "});
  check_malformed({" $", "$ .a", "$.a[0] .b", "$ [0]", "$[0] [1]", "$ [*]", "$.   "});
  check_malformed({"$[ 1 ]", "$[1 ]", "$[ *]", "$[* ]", "$[ * ]", "$[ 'title' ]", "$['*' ]"});
  check_malformed({"$[ 'title']", "$['title' ]", "$[0]\u00a0", "$[\uff11\uff12]"});
  check_malformed({"$[", "$[]", "$[-1]", "$[+0]", "$[abc]", "$[0", "$[0x", "$[*", "$[*x"});
  check_malformed(
    {"$['   ']", "$['']", "$['unterminated]", "$['a'", "$['a'x", "$['a'b']", R"($['\'a'])"});

  for (auto const* always_null : {"$.*",
                                  "$['*']",
                                  "$ .*",
                                  "$ ['*']",
                                  "$.a.*",
                                  "$.a['*'].b",
                                  "$[2147483648]",
                                  "$[9223372036854775807]"}) {
    auto const res = inspect_json_path(always_null);
    EXPECT_EQ(res.status, json_path_status::ALWAYS_NULL) << always_null;
    EXPECT_FALSE(parse_json_path(always_null).has_value()) << always_null;
  }

  std::string suffix16;
  for (int i = 0; i < MAX_JSON_PATH_DEPTH; ++i) {
    suffix16 += std::format(".f{}", i);
  }
  auto const ok16 = inspect_json_path(std::format("${}", suffix16));
  EXPECT_EQ(ok16.status, json_path_status::OK);
  EXPECT_EQ(ok16.filtered_depth, static_cast<std::size_t>(MAX_JSON_PATH_DEPTH));

  // Valid 64-bit subscript (> INT32_MAX, <= INT64_MAX) and object wildcard (`.*`) count toward
  // Spark's filtered depth, so 1 + 16 = 17 reports DEPTH_EXCEEDED.
  for (auto const* prefix : {"$[2147483648]", "$.*"}) {
    auto const path = std::format("{}{}", prefix, suffix16);
    EXPECT_EQ(inspect_json_path(path).status, json_path_status::DEPTH_EXCEEDED);
    EXPECT_THROW(parse_json_path(path), std::invalid_argument);
  }
  EXPECT_THROW(parse_json_path(std::format("${}.extra", suffix16)), std::invalid_argument);

  // Subscript > INT64_MAX overflows Spark's Long.parseLong -> MALFORMED regardless of depth.
  EXPECT_EQ(inspect_json_path("$[9223372036854775808]").status, json_path_status::MALFORMED);
  auto const overflow = std::format("$[9223372036854775808]{}", suffix16);
  EXPECT_EQ(inspect_json_path(overflow).status, json_path_status::MALFORMED);
  EXPECT_FALSE(parse_json_path(overflow).has_value());
}

}  // namespace
