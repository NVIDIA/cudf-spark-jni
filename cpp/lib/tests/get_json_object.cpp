/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "definitions.hpp"
#include "get_json_object_detail.hpp"

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/cudf_gtest.hpp>
#include <cudf_test/memory_resource_utilities.hpp>

#include <cudf/column/column.hpp>
#include <cudf/copying.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/types.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/mr/callback_memory_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <cuda_runtime_api.h>

#include <cudf_spark/get_json_object.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

struct GetJsonObjectTest : public cudf::test::BaseFixture {};

namespace {

using instruction = std::tuple<cudf_spark_jni::path_instruction_type, std::string, int32_t>;

[[nodiscard]] std::unique_ptr<cudf::column> run(std::vector<std::string> const& rows,
                                                std::vector<instruction> const& path)
{
  auto input = cudf::test::strings_column_wrapper(rows.begin(), rows.end());
  return cudf_spark_jni::get_json_object(cudf::strings_column_view{input}, path);
}

cudf::test::strings_column_wrapper expected_column(std::vector<std::string> const& values,
                                                   std::vector<bool> const& valid)
{
  return cudf::test::strings_column_wrapper(values.begin(), values.end(), valid.begin());
}

// Apply validity after building strings, since nullable wrappers erase null rows' bytes.
[[nodiscard]] std::unique_ptr<cudf::column> make_nonempty_nulls(
  std::vector<std::string> const& rows, std::vector<bool> const& valid)
{
  auto input            = cudf::test::strings_column_wrapper(rows.begin(), rows.end()).release();
  auto const chars_size = cudf::strings_column_view{*input}.chars_size(cudf::get_default_stream());
  auto [mask, null_count] = cudf::test::detail::make_null_mask(valid.begin(), valid.end());
  input->set_null_mask(std::move(mask), null_count);
  EXPECT_EQ(cudf::strings_column_view{*input}.chars_size(cudf::get_default_stream()), chars_size);
  return input;
}

// A malformed row must null only itself.
constexpr char malformed[] = R"({"a":"b"c"})";

}  // namespace

// Row 0's output expands past its input interval and engages the retry launch; each malformed
// row then races the following victim row. Interleaved pairs spread the race across warps.
TEST_F(GetJsonObjectTest, RetryCorruption_InterleavedPairs)
{
  auto const path        = std::vector<instruction>{};
  auto const expand      = R"({"a":")" + std::string(32, '\x01') + R"("})";
  std::string expand_out = R"({"a":")";
  for (int i = 0; i < 32; ++i) {
    expand_out += "\\u0001";
  }
  expand_out += R"("})";
  auto const victim = R"({"big":")" + std::string(64, 'v') + R"("})";

  std::vector<std::string> rows{expand};
  std::vector<std::string> values{expand_out};
  std::vector<bool> valid{true};
  for (int i = 0; i < 64; ++i) {
    rows.emplace_back(malformed);
    values.emplace_back("");
    valid.emplace_back(false);
    rows.emplace_back(victim);
    values.emplace_back(victim);
    valid.emplace_back(true);
  }

  for (int rep = 0; rep < 16; ++rep) {
    auto const result   = run(rows, path);
    auto const expected = expected_column(values, valid);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }
}

// Same race on a named path: the expanding row's value is an object, whose structure copy
// re-escapes each literal newline to two bytes.
TEST_F(GetJsonObjectTest, RetryCorruption_NamedPathValue)
{
  auto const path =
    std::vector<instruction>{{cudf_spark_jni::path_instruction_type::NAMED, "big", 0}};
  auto const expand      = R"({"big":{"k":")" + std::string(64, '\n') + R"("}})";
  std::string expand_out = R"({"k":")";
  for (int i = 0; i < 64; ++i) {
    expand_out += "\\n";
  }
  expand_out += R"("})";
  auto const victim_value = std::string(64, 'v');

  std::vector<std::string> rows{expand};
  std::vector<std::string> values{expand_out};
  std::vector<bool> valid{true};
  for (int i = 0; i < 64; ++i) {
    rows.emplace_back(R"({"big":"b"c"})");
    values.emplace_back("");
    valid.emplace_back(false);
    rows.emplace_back(R"({"big":")" + victim_value + R"("})");
    values.emplace_back(victim_value);
    valid.emplace_back(true);
  }

  for (int rep = 0; rep < 16; ++rep) {
    auto const result   = run(rows, path);
    auto const expected = expected_column(values, valid);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }
}

// Without an out-of-bound retry, a malformed row still nulls only itself.
TEST_F(GetJsonObjectTest, MalformedRow_NullsOnlyItself)
{
  auto const path =
    std::vector<instruction>{{cudf_spark_jni::path_instruction_type::NAMED, "k", 0}};
  auto const result   = run({R"({"k":"v1"})", malformed, R"({"k":"v2"})"}, path);
  auto const expected = expected_column({"v1", "", "v2"}, {true, false, true});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
}

// The malformed row's partial output overruns its own slot: selecting the object re-escapes
// the control run to six bytes per input byte, and the error only surfaces at the trailing
// `x` after that copy completed. The overrun must raise the out-of-bound flag instead of
// polluting the neighboring rows.
TEST_F(GetJsonObjectTest, RetryCorruption_OverrunningMalformedRow)
{
  auto const path =
    std::vector<instruction>{{cudf_spark_jni::path_instruction_type::NAMED, "k", 0}};
  auto const overrun = R"({"k":{"j":")" + std::string(64, '\x01') + R"("}x})";
  for (int rep = 0; rep < 128; ++rep) {
    auto const result   = run({R"({"k":"v1"})", overrun, R"({"k":"v2"})", R"({"k":"v3"})"}, path);
    auto const expected = expected_column({"v1", "", "v2", "v3"}, {true, false, true, true});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }
}

// Trailing garbage after the selected index element must not escape its slot.
TEST_F(GetJsonObjectTest, RetryCorruption_TrailingGarbageAfterIndex)
{
  auto const path = std::vector<instruction>{{cudf_spark_jni::path_instruction_type::INDEX, "", 1}};
  auto const malformed = R"([0,{"a":")" + std::string(64, '\x01') + R"("}x,2])";
  for (int rep = 0; rep < 128; ++rep) {
    auto const result   = run({R"([0,1])", malformed, R"([0,2])"}, path);
    auto const expected = expected_column({"1", "", "2"}, {true, false, true});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }
}

// A malformed field after the matched one must not corrupt the valid rows.
TEST_F(GetJsonObjectTest, RetryCorruption_MalformedTrailingField)
{
  auto const path =
    std::vector<instruction>{{cudf_spark_jni::path_instruction_type::NAMED, "k", 0}};
  auto const malformed_tail = R"({"k":{"j":")" + std::string(64, '\x01') + R"("},"m":x})";
  for (int rep = 0; rep < 128; ++rep) {
    auto const result   = run({R"({"k":"v1"})", malformed_tail, R"({"k":"v2"})"}, path);
    auto const expected = expected_column({"v1", "", "v2"}, {true, false, true});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }
}

// Same overrun, with the error inside the structure copy: the string closes, the object does
// not — the copy loop hits end of input after the escaped run was fully copied, and those
// bytes must count toward the output length.
TEST_F(GetJsonObjectTest, RetryCorruption_UnclosedStructureOverrun)
{
  auto const path    = std::vector<instruction>{};
  auto const overrun = R"({"k":")" + std::string(64, '\x01') + R"(")";
  for (int rep = 0; rep < 128; ++rep) {
    auto const result   = run({R"({"k":"v1"})", overrun, R"({"k":"v2"})", R"({"k":"v3"})"}, path);
    auto const expected = expected_column({R"({"k":"v1"})", "", R"({"k":"v2"})", R"({"k":"v3"})"},
                                          {true, false, true, true});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }
}

// Same overrun through a wildcard path: the first array element's structure copy re-escapes
// its control run past the row's slot, and the parse error surfaces only when the parent
// re-enters the array loop at the malformed second element — after the child generator has
// already written past this context's extent.
TEST_F(GetJsonObjectTest, RetryCorruption_WildcardArrayOverrun)
{
  auto const path =
    std::vector<instruction>{{cudf_spark_jni::path_instruction_type::NAMED, "k", 0},
                             {cudf_spark_jni::path_instruction_type::WILDCARD, "", 0}};
  auto const expand_row = R"({"k":[{"a":")" + std::string(64, '\x01') + R"("},x]})";
  auto const victim_row = R"({"k":[{"a":"c"}]})";
  for (int rep = 0; rep < 128; ++rep) {
    auto const result   = run({R"({"k":[{"a":"b"}]})", expand_row, victim_row, victim_row}, path);
    auto const expected = expected_column({R"({"a":"b"})", "", R"({"a":"c"})", R"({"a":"c"})"},
                                          {true, false, true, true});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }
}

// Discarded wildcard child bytes must not leak into the output.
TEST_F(GetJsonObjectTest, RetryCorruption_DiscardedWildcardBytes)
{
  auto const path =
    std::vector<instruction>{{cudf_spark_jni::path_instruction_type::WILDCARD, "", 0},
                             {cudf_spark_jni::path_instruction_type::WILDCARD, "", 0},
                             {cudf_spark_jni::path_instruction_type::NAMED, "k", 0},
                             {cudf_spark_jni::path_instruction_type::WILDCARD, "", 0},
                             {cudf_spark_jni::path_instruction_type::NAMED, "z", 0},
                             {cudf_spark_jni::path_instruction_type::WILDCARD, "", 0},
                             {cudf_spark_jni::path_instruction_type::WILDCARD, "", 0},
                             {cudf_spark_jni::path_instruction_type::NAMED, "t", 0}};
  auto const expanding = R"([{"k":[{"z":[{"t":")" + std::string(200, '\x01') + R"("}]}]}])";
  auto const result =
    run({R"([{"k":[{"z":[{"t":1}]}]},{"k":[{"z":[{}]},{"z":[{}]}]}])", expanding}, path);
  // the expanding row's output is its t value wrapped in two array levels
  std::string row_b_out = "[[\"";
  for (int i = 0; i < 200; ++i) {
    row_b_out += "\\u0001";
  }
  row_b_out += "\"]]";

  auto const expected = cudf::test::strings_column_wrapper({R"([[1]])", row_b_out});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
}

// Same-row expansion and abandoned shells must not corrupt the victims.
TEST_F(GetJsonObjectTest, RetryCorruption_SameRowExpandAndAbandon)
{
  auto const path =
    std::vector<instruction>{{cudf_spark_jni::path_instruction_type::WILDCARD, "", 0},
                             {cudf_spark_jni::path_instruction_type::WILDCARD, "", 0},
                             {cudf_spark_jni::path_instruction_type::NAMED, "k", 0},
                             {cudf_spark_jni::path_instruction_type::WILDCARD, "", 0},
                             {cudf_spark_jni::path_instruction_type::NAMED, "z", 0},
                             {cudf_spark_jni::path_instruction_type::WILDCARD, "", 0},
                             {cudf_spark_jni::path_instruction_type::WILDCARD, "", 0},
                             {cudf_spark_jni::path_instruction_type::NAMED, "t", 0}};
  auto const expand_row =
    R"([{"k":[{"z":[{"t":")" + std::string(64, '\x01') + R"("}]}]},{"k":[{"z":[{}]},{"z":[{}]}]}])";
  std::string expand_out = "[[\"";
  for (int i = 0; i < 64; ++i) {
    expand_out += "\\u0001";
  }
  expand_out += "\"]]";
  auto const victim_row = R"([{"k":[{"z":[{"t":"vvvv"}]}]}])";
  auto const victim_out = "[[\"vvvv\"]]";
  auto const result     = run({expand_row, victim_row, victim_row}, path);
  auto const expected   = cudf::test::strings_column_wrapper({expand_out, victim_out, victim_out});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);

  // The abandon row alone never retries: its footprint fits inside its input-size slot.
  auto const no_retry_row = R"([{"k":[{"z":[{"t":1}]}]},{"k":[{"z":[{}]},{"z":[{}]}]}])";
  auto const result2      = run({no_retry_row}, path);
  auto const expected2    = cudf::test::strings_column_wrapper({R"([[1]])"});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result2->view(), expected2);
}

namespace {

using path_spec = std::tuple<cudf_spark_jni::path_instruction_type, std::string, int32_t>;

path_spec named_path(std::string name)
{
  return {cudf_spark_jni::path_instruction_type::NAMED, std::move(name), 0};
}

path_spec wildcard_path() { return {cudf_spark_jni::path_instruction_type::WILDCARD, "", 0}; }
path_spec index_path(int index)
{
  return {cudf_spark_jni::path_instruction_type::INDEX, "", index};
}

}  // namespace

TEST_F(GetJsonObjectTest, RejectsInvalidNamedFieldMatchContracts)
{
  auto const input_col = cudf::test::strings_column_wrapper{R"({"a":{"b":"value"}})"};
  auto const input     = cudf::strings_column_view{input_col};

  std::vector<std::vector<path_spec>> const named_paths{{named_path("a")}};
  EXPECT_THROW(
    cudf_spark_jni::get_json_object_multiple_paths(
      input, named_paths, -1, -1, static_cast<cudf_spark_jni::named_field_match_policy>(2)),
    cudf::logic_error);

  std::vector<std::vector<path_spec>> const empty_paths{{}};
  EXPECT_THROW(
    cudf_spark_jni::get_json_object_multiple_paths(
      input, empty_paths, -1, -1, cudf_spark_jni::named_field_match_policy::LAST_NON_NULL),
    cudf::logic_error);

  std::vector<std::vector<path_spec>> const wildcard_paths{{wildcard_path()}};
  EXPECT_THROW(
    cudf_spark_jni::get_json_object_multiple_paths(
      input, wildcard_paths, -1, -1, cudf_spark_jni::named_field_match_policy::LAST_NON_NULL),
    cudf::logic_error);

  std::vector<std::vector<path_spec>> const nested_paths{{named_path("a"), named_path("b")}};
  EXPECT_THROW(
    cudf_spark_jni::get_json_object_multiple_paths(
      input, nested_paths, -1, -1, cudf_spark_jni::named_field_match_policy::LAST_NON_NULL),
    cudf::logic_error);
}

TEST_F(GetJsonObjectTest, LastNonNullSurrogateInvalidatesTuple)
{
  using cudf_spark_jni::get_json_object_multiple_paths;
  using enum cudf_spark_jni::named_field_match_policy;
  auto const strings = cudf::test::strings_column_wrapper{"prefix",
                                                          R"({"a":"\uD800","b":1})",
                                                          R"({"a":"\uD800","a":2,"b":1})",
                                                          R"({"b":1,"a":"\uD800"})",
                                                          R"({"a":null,"b":1})",
                                                          R"({"a":["\uD800"],"b":1})",
                                                          R"({"a":2,"b":"\uDC00"})",
                                                          R"({"a":"\uD83D\uDE00","b":1})"};
  auto const input   = cudf::strings_column_view{cudf::slice(strings, {1, 8}).front()};
  std::vector<std::vector<path_spec>> const paths{{named_path("a")}, {named_path("b")}};
  auto const a           = expected_column({"", "", "", "", R"(["\uD800"])", "", "😀"},
                                           {false, false, false, false, true, false, true});
  auto const b           = expected_column({"", "", "", "1", "1", "", "1"},
                                           {false, false, false, true, true, false, true});
  auto const independent = expected_column({"1", "1", "1", "1", "1", "", "1"},
                                           {true, true, true, true, true, false, true});
  for (auto const budget : {-1, 1}) {
    SCOPED_TRACE(budget);
    auto const tuple = get_json_object_multiple_paths(input, paths, budget, -1, LAST_NON_NULL);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(a, *tuple[0]);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(b, *tuple[1]);
    auto const only_b =
      get_json_object_multiple_paths(input, {paths[1]}, budget, -1, LAST_NON_NULL);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(independent, *only_b[0]);
    auto const plain = get_json_object_multiple_paths(input, paths, budget, -1);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(independent, *plain[1]);
    auto const first = expected_column({"", "", "", "", R"(["\uD800"])", "2", "😀"},
                                       {false, false, false, false, true, true, true});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(first, *plain[0]);
  }
}

TEST_F(GetJsonObjectTest, NonEmptyNulls)
{
  // The empty prefix offsets the sliced mask without moving the character base.
  auto const input_col =
    make_nonempty_nulls({"",
                         R"({"k":"first","k":"last","k":null})",
                         R"({"k":"masked-first","k":"masked-last"})",
                         R"({"k":""})",
                         R"({"k":null,"k":"set"})",
                         "",
                         "",
                         R"({"k":x})",
                         R"({"k":"sentinel"})"},
                        {true, true, false, true, true, true, false, false, true});
  ASSERT_EQ(input_col->null_count(), 3);
  // A null first duplicate fails only that field: the later "set" is Spark's answer.
  auto const first_expected =
    expected_column({"", "first", "", "", "set", "", "", "", "sentinel"},
                    {false, true, false, true, true, false, false, false, true});
  auto const last_expected =
    expected_column({"", "last", "", "", "set", "", "", "", "sentinel"},
                    {false, true, false, true, true, false, false, false, true});
  auto const missing_expected =
    expected_column(std::vector<std::string>(9), std::vector<bool>(9, false));
  std::vector<std::vector<path_spec>> const paths{
    {named_path("k")}, {named_path("missing")}, {named_path("k")}};

  for (auto const offset : std::array<cudf::size_type, 2>{0, 1}) {
    SCOPED_TRACE(testing::Message() << "offset=" << offset);
    auto const input =
      cudf::strings_column_view{cudf::slice(*input_col, {offset, input_col->size()}).front()};
    auto const first   = cudf::slice(first_expected, {offset, input_col->size()}).front();
    auto const last    = cudf::slice(last_expected, {offset, input_col->size()}).front();
    auto const missing = cudf::slice(missing_expected, {offset, input_col->size()}).front();
    auto const single  = cudf_spark_jni::get_json_object(input, {named_path("k")});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(first, *single);

    for (auto const budget : std::array<int64_t, 2>{-1, 1}) {
      SCOPED_TRACE(testing::Message() << "budget=" << budget);
      auto const first_batch =
        cudf_spark_jni::get_json_object_multiple_paths(input, paths, budget, -1);
      auto const last_batch = cudf_spark_jni::get_json_object_multiple_paths(
        input, paths, budget, -1, cudf_spark_jni::named_field_match_policy::LAST_NON_NULL);
      ASSERT_EQ(first_batch.size(), paths.size());
      ASSERT_EQ(last_batch.size(), paths.size());
      for (std::size_t i = 0; i < paths.size(); ++i) {
        CUDF_TEST_EXPECT_COLUMNS_EQUAL(i == 1 ? missing : first, *first_batch[i]);
        CUDF_TEST_EXPECT_COLUMNS_EQUAL(i == 1 ? missing : last, *last_batch[i]);
      }
    }
  }
}

TEST_F(GetJsonObjectTest, SlicedInputUsesRelativeScratchOffsets)
{
  auto const input_col =
    cudf::test::strings_column_wrapper{std::string(1'000, ' '), R"({"a":"ok"})"};
  auto const sliced   = cudf::slice(input_col, {1, 2}).front();
  auto const input    = cudf::strings_column_view{sliced};
  auto const expected = cudf::test::strings_column_wrapper{"ok"};
  auto const missing  = cudf::test::strings_column_wrapper({""}, {false});
  auto const single   = cudf_spark_jni::get_json_object(input, {named_path("a")});
  ASSERT_EQ(single->size(), 1);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, *single);

  std::vector<std::vector<path_spec>> const paths{{named_path("missing")}, {named_path("a")}};
  for (auto const budget : std::array<int64_t, 2>{-1, 1}) {
    auto const result = cudf_spark_jni::get_json_object_multiple_paths(input, paths, budget, -1);
    ASSERT_EQ(result.size(), 2);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(missing, *result[0]);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, *result[1]);

    auto const last = cudf_spark_jni::get_json_object_multiple_paths(
      input, paths, budget, -1, cudf_spark_jni::named_field_match_policy::LAST_NON_NULL);
    ASSERT_EQ(last.size(), 2);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(missing, *last[0]);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, *last[1]);
  }
}
TEST_F(GetJsonObjectTest, SlicedInputRetriesExpandedObject)
{
  std::string const expanding = "{\"a\":'\x01\x01\x01\x01\x01\x01\x01\x01\"\"'}";
  auto const input_col        = cudf::test::strings_column_wrapper(
    {std::string(1'000, ' '), R"({"a":"ok"})", "", "", R"({"a":""})", expanding},
    {true, true, false, true, true, true});
  auto const sliced       = cudf::strings_column_view{cudf::slice(input_col, {1, 6}).front()};
  auto const unsliced_col = cudf::test::strings_column_wrapper(
    {R"({"a":"ok"})", "", "", R"({"a":""})", expanding}, {true, false, true, true, true});
  auto const unsliced = cudf::strings_column_view{unsliced_col};
  auto const strings  = cudf::test::strings_column_wrapper(
    {"ok", "", "", "", "\x01\x01\x01\x01\x01\x01\x01\x01\"\""}, {true, false, false, true, true});
  auto const objects = cudf::test::strings_column_wrapper(
    {R"({"a":"ok"})",
     "",
     "",
     R"({"a":""})",
     R"({"a":"\u0001\u0001\u0001\u0001\u0001\u0001\u0001\u0001\"\""})"},
    {true, false, false, true, true});
  std::vector<std::vector<path_spec>> const paths{{named_path("a")}, {}};

  for (auto const& input : std::array{sliced, unsliced}) {
    auto const single = cudf_spark_jni::get_json_object(input, {named_path("a")});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(strings, *single);
    auto const root = cudf_spark_jni::get_json_object(input, {});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(objects, *root);
    for (auto const budget : std::array<int64_t, 2>{-1, 1}) {
      auto const result = cudf_spark_jni::get_json_object_multiple_paths(input, paths, budget, -1);
      ASSERT_EQ(result.size(), 2);
      ASSERT_EQ(result[0]->size(), 5);
      ASSERT_EQ(result[1]->size(), 5);
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(strings, *result[0]);
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(objects, *result[1]);
    }
  }
}

TEST_F(GetJsonObjectTest, SlicedEmptyAndAllNullInputs)
{
  auto const input_col =
    cudf::test::strings_column_wrapper({std::string(1'000, ' '), "", ""}, {true, false, false});
  auto const slices         = cudf::slice(input_col, {1, 1, 1, 3});
  auto const empty          = cudf::strings_column_view{slices[0]};
  auto const nulls          = cudf::strings_column_view{slices[1]};
  auto const expected_empty = cudf::test::strings_column_wrapper{};
  auto const expected_nulls = cudf::test::strings_column_wrapper({"", ""}, {false, false});
  auto const empty_result   = cudf_spark_jni::get_json_object(empty, {named_path("a")});
  auto const null_result    = cudf_spark_jni::get_json_object(nulls, {named_path("a")});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_empty, *empty_result);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_nulls, *null_result);

  std::vector<std::vector<path_spec>> const paths{{named_path("a")}, {named_path("missing")}};
  auto const empty_batch = cudf_spark_jni::get_json_object_multiple_paths(
    empty, paths, 1, -1, cudf_spark_jni::named_field_match_policy::LAST_NON_NULL);
  auto const null_batch = cudf_spark_jni::get_json_object_multiple_paths(
    nulls, paths, 1, -1, cudf_spark_jni::named_field_match_policy::LAST_NON_NULL);
  ASSERT_EQ(empty_batch.size(), 2);
  ASSERT_EQ(null_batch.size(), 2);
  for (auto const& result : empty_batch) {
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_empty, *result);
  }
  for (auto const& result : null_batch) {
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_nulls, *result);
  }

  auto const zero_prefix = cudf::test::strings_column_wrapper{"", R"({"a":"ok"})"};
  auto const zero_slice  = cudf::strings_column_view{cudf::slice(zero_prefix, {1, 2}).front()};
  auto const zero_result = cudf_spark_jni::get_json_object(zero_slice, {named_path("a")});
  auto const expected    = cudf::test::strings_column_wrapper{"ok"};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, *zero_result);
}

struct GetJsonObjectBoundaryTest : public GetJsonObjectTest,
                                   public testing::WithParamInterface<std::tuple<int, char>> {};

TEST_P(GetJsonObjectBoundaryTest, StringAndQuotedObjectBoundaries)
{
  auto const [padding, quote] = GetParam();
  struct string_case {
    std::string input;
    std::string unescaped;
    std::string escaped;
    bool terminated;
    bool valid;
  };
  std::array<string_case, 12> const cases{{
    {"", "", "", true, true},
    {R"(\")", "\"", R"(\")", true, true},
    {R"(\\)", "\\", R"(\\)", true, true},
    {R"(\')", "'", "'", true, true},
    {"\b\t\n\f\r", "\b\t\n\f\r", R"(\b\t\n\f\r)", true, true},
    {"\x0F", "\x0F", R"(\u000F)", true, true},
    {"\"", "\"", R"(\")", true, quote == '\''},
    {R"(\q)", "", "", true, false},
    {"", "", "", false, false},
    {"\\", "", "", false, false},
    {R"(\u00)", "", "", false, false},
    {"\n", "", "", false, false},
  }};

  for (auto const length : std::array<int, 9>{0, 1, 3, 4, 5, 7, 8, 9, 15}) {
    std::string const prefix(length, 'x');
    for (auto const& value : cases) {
      SCOPED_TRACE(testing::Message() << "length=" << length << " tail=" << value.input
                                      << " terminated=" << value.terminated);
      std::string const json = std::string(padding, ' ') + R"({"a":)" + quote + prefix +
                               value.input + (value.terminated ? std::string(1, quote) + "}" : "");
      auto const input_col = cudf::test::strings_column_wrapper{json};
      auto const input     = cudf::strings_column_view{input_col};
      auto const expected_string =
        cudf::test::strings_column_wrapper({prefix + value.unescaped}, {value.valid});
      auto const expected_object = cudf::test::strings_column_wrapper(
        {R"({"a":")" + prefix + value.escaped + R"("})"}, {value.valid});
      auto const extracted = cudf_spark_jni::get_json_object(input, {named_path("a")});
      auto const object    = cudf_spark_jni::get_json_object(input, {});
      // Nullability follows null presence, so all-valid inputs yield non-nullable outputs.
      CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected_string, *extracted);
      CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected_object, *object);
    }
  }
}

INSTANTIATE_TEST_SUITE_P(PaddingAndQuotes,
                         GetJsonObjectBoundaryTest,
                         testing::Combine(testing::Range(0, 9), testing::Values('"', '\'')));

using cudf_spark_jni::path_instruction_type;

namespace {

using path_list     = std::vector<path_spec>;
using multi_paths   = std::vector<path_list>;
using multi_outputs = std::vector<std::unique_ptr<cudf::column>>;
using cudf_spark_jni::detail::gjo_scan_mode;

path_list named(std::initializer_list<std::string> keys)
{
  path_list path;
  for (auto const& key : keys) {
    path.push_back(named_path(key));
  }
  return path;
}

auto col_from(std::vector<std::string> const& rows)
{
  return cudf::test::strings_column_wrapper(rows.begin(), rows.end());
}

auto same_rows(int n, std::string const& row) { return std::vector<std::string>(n, row); }

multi_outputs run_fused(cudf::strings_column_view const& input, multi_paths const& paths)
{
  return cudf_spark_jni::get_json_object_multiple_paths(input, paths, -1, -1);
}

void expect_rows_eq(cudf::column const& col, std::string const& expected, bool all_valid)
{
  if (all_valid) { ASSERT_EQ(col.null_count(), 0); }
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(col_from(same_rows(64, expected)), col);
}

// The hooks observe first-pass routes and the merged launch's rows-per-warp (1 or 2; 0 if no
// merged launch ran), without changing admission. expected_r pins R when the caller cares; -1
// leaves it unchecked.
multi_outputs routed(cudf::strings_column_view const& input,
                     multi_paths const& paths,
                     std::vector<char> const& expected,
                     gjo_scan_mode scan = gjo_scan_mode::sampled,
                     int64_t budget     = -1,
                     bool last          = false,
                     int expected_r     = -1)
{
  std::vector<char> routes;
  int r_per_warp    = 0;
  auto mode         = static_cast<gjo_scan_mode>(-1);
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();
  auto out          = cudf_spark_jni::detail::get_json_object(
    input, paths, budget, -1, last, stream, mr, &routes, &r_per_warp, &mode);
  EXPECT_EQ(routes, expected);
  EXPECT_EQ(mode, scan);
  if (expected_r >= 0) { EXPECT_EQ(r_per_warp, expected_r); }
  EXPECT_EQ(out.size(), paths.size());
  return out;
}

void expect_uniform(multi_outputs const& out, int rows, std::string const& value)
{
  auto const expected = col_from(same_rows(rows, value));
  for (auto const& col : out) {
    // Merged-route outputs carry a null mask even when every row is valid.
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected, *col);
  }
}

// Each raw double quote in a single-quoted value adds one byte when serialized.
std::string quote_bomb(int n, bool escaped = false)
{
  std::string out = escaped ? R"({"a":")" : R"({"a":')";
  for (int i = 0; i < n; ++i) {
    out += escaped ? R"(\")" : "\"";
  }
  return out + (escaped ? "\"}" : "'}");
}

std::string flat_row(int members, int value_bytes, int first_key, int extra = 0)
{
  std::string row = "{";
  for (int i = 0; i < members; ++i) {
    if (i != 0) { row += ','; }
    row += "\"k" + std::to_string(first_key + i) + "\":\"" +
           std::string(value_bytes + (i == 0 ? extra : 0), 'A') + '"';
  }
  return row + '}';
}

void expect_budget_routes(int rows,
                          int members,
                          int value_bytes,
                          int extra,
                          std::initializer_list<std::pair<int64_t, int>> budgets)
{
  auto const col = col_from(same_rows(rows, flat_row(members, value_bytes, 100, extra)));
  multi_paths paths;
  for (int i = 223; i >= 100; --i) {
    paths.push_back(named({"k" + std::to_string(i)}));
  }
  auto const ordinary = col_from(same_rows(rows, std::string(value_bytes, 'A')));
  auto const first    = col_from(same_rows(rows, std::string(value_bytes + extra, 'A')));
  for (auto const& [budget, spill] : budgets) {
    SCOPED_TRACE(budget);
    std::vector<char> routes(124, 1);
    std::fill_n(routes.begin(), spill, 0);
    auto const out =
      routed(cudf::strings_column_view{col}, paths, routes, gjo_scan_mode::sampled, budget);
    for (std::size_t i = 0; i < out.size(); ++i) {
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(i == 123 ? first : ordinary, *out[i]);
    }
  }
}

// Each Spark path-evaluation oracle exercises one case where a failed or empty match must not
// abort the enclosing scan. Expected values follow Spark's evaluatePath; see the G1 semantics
// doc for the per-row derivation.
TEST_F(GetJsonObjectTest, PathEval_IndexPastInnerArrayEndKeepsOtherElements)
{
  // $[*][1]: an index past one inner array's end fails only that element, so the enclosing
  // wildcard loop keeps scanning; a later element still supplies the result.
  auto const result =
    run({"[[1],[8,9]]", "[[1],[7,8,9]]", "[[1,2],[8,9]]"}, {wildcard_path(), index_path(1)});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(col_from({"9", "8", "[2,9]"}), *result);

  auto const past_last = run({"[[1],[7,8,9]]"}, {wildcard_path(), index_path(2)});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(col_from({"9"}), *past_last);

  auto const into_object =
    run({"[[1],[9,{\"a\":7}]]"}, {wildcard_path(), index_path(1), named_path("a")});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(col_from({"7"}), *into_object);
}

TEST_F(GetJsonObjectTest, PathEval_SingleWildcardSurrogateRawValueParity)
{
  // Spark's single-wildcard leaf goes through StringWriter and writeRawValue: a
  // lone surrogate throws there and nulls the row, a valid pair stays raw
  // 4-byte UTF-8, and a nested two-wildcard leaf is re-serialized through the
  // escaping writer with the surrogate kept escaped.
  auto const lone = run({"['\\uD800','ok']", "['\\uD83D\\uDE00','ok']"}, {wildcard_path()});
  auto const expected_lone =
    expected_column({std::string(), "[\"\xF0\x9F\x98\x80\",\"ok\"]"}, {false, true});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_lone, *lone);

  auto const nested = run({"[['\\uD800','ok']]"}, {wildcard_path(), wildcard_path()});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(col_from({R"(["\uD800","ok"])"}), *nested);

  // Quotes, backslashes, and control bytes re-escape inside the StringWriter
  // buffer.
  auto const escapes = run({"['a\"b','c\\\\d','e\\nf','g\\u0010h']"}, {wildcard_path()});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(col_from({R"(["a\"b","c\\d","e\nf","g\u0010h"])"}), *escapes);

  // Separators resume after a buffered leaf; a single match stays unwrapped but
  // keeps quotes (writeRawValue writes the buffered text as-is).
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(col_from({R"(["a","b"])", R"("hello")"}),
                                 *run({"['a','b']", "['hello']"}, {wildcard_path()}));

  // $[0][*] routes through the quoted branch with the outer generator: no
  // StringWriter, so a lone surrogate re-escapes instead of nulling the row and
  // a pair re-escapes too.
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    col_from({R"(["\uD800","ok"])", R"(["\uD83D\uDE00","ok"])"}),
    *run({"[['\\uD800','ok']]", "[['\\uD83D\\uDE00','ok']]"}, {index_path(0), wildcard_path()}));

  // Case 6's StringWriter scope covers container descendants: a lone surrogate
  // in a value or a field name nulls the row, a valid pair stays raw.
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    expected_column({std::string(), "[{\"a\":\"\xF0\x9F\x98\x80\"},{\"a\":\"ok\"}]"},
                    {false, true}),
    *run({"[{\"a\":\"\\uD800\"},{\"a\":\"ok\"}]", "[{\"a\":\"\\uD83D\\uDE00\"},{\"a\":\"ok\"}]"},
         {wildcard_path()}));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    expected_column({std::string(), "[{\"\xF0\x9F\x98\x80\":1},{\"b\":2}]"}, {false, true}),
    *run({"[{\"\\uD800\":1},{\"b\":2}]", "[{\"\\uD83D\\uDE00\":1},{\"b\":2}]"}, {wildcard_path()}));

  // Wildcard and index paths nested under Case 6 inherit the StringWriter scope: a lone
  // surrogate in a nested string nulls the row, a valid pair stays raw ($[*].a[*]).
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    expected_column({std::string(), R"([["😀"],["ok"]])"}, {false, true}),
    *run({"[{\"a\":[\"\\uD800\"]},{\"a\":[\"ok\"]}]",
          "[{\"a\":[\"\\uD83D\\uDE00\"]},{\"a\":[\"ok\"]}]"},
         {wildcard_path(), named_path("a"), wildcard_path()}));

  // An index path under Case 6 ($[*][0] on a 2D array) keeps the scope too: the lone surrogate
  // nulls, a valid pair stays raw.
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    expected_column({std::string(), R"(["😀","ok"])"}, {false, true}),
    *run({"[[\"\\uD800\"],[\"ok\"]]", "[[\"\\uD83D\\uDE00\"],[\"ok\"]]"},
         {wildcard_path(), index_path(0)}));

  // FLATTEN entered inside Case 6 keeps the raw-value scope for its own descendants.
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    expected_column({std::string(), R"([["😀","ok"]])"}, {false, true}),
    *run({"[[{\"a\":[\"\\uD800\",\"ok\"]}]]", "[[{\"a\":[\"\\uD83D\\uDE00\",\"ok\"]}]]"},
         {wildcard_path(), wildcard_path(), wildcard_path(), named_path("a"), wildcard_path()}));
}

TEST_F(GetJsonObjectTest, PathEval_IndexAndWildcardPastInnerArrayEnd)
{
  // $[*][1][*]: the quoted branch after an index. Element [1] has no index 1 and must fail
  // alone; [[8],[9]] has one and still matches.
  auto const result = run({"[[1],[[8],[9]]]"}, {wildcard_path(), index_path(1), wildcard_path()});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(col_from({"[9]"}), *result);
}

TEST_F(GetJsonObjectTest, PathEval_NestedWildcardDoesNotOverNest)
{
  // Spark feeds its wildcard counter a per-element boolean, so a nested match contributes
  // exactly one. Passing the child's raw item count through instead adds an extra array
  // nesting level to the output.
  auto const result =
    run({"[[{\"a\":[1,2]}]]"},
        {wildcard_path(), wildcard_path(), wildcard_path(), named_path("a"), wildcard_path()});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(col_from({"[[1,2]]"}), *result);
}

TEST_F(GetJsonObjectTest, PathEval_NullFieldDoesNotAbortWholeRow)
{
  // A matched field whose value is null fails only that field. Spark keeps scanning, so a later
  // element or a later duplicate key can still supply the value.
  auto const wildcard_parent =
    run({"[{\"a\":null},{\"a\":1}]"}, {wildcard_path(), named_path("a")});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(col_from({"1"}), *wildcard_parent);

  auto const duplicate_key = run({R"({"a":null,"a":1})"}, {named_path("a")});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(col_from({"1"}), *duplicate_key);
}

TEST_F(GetJsonObjectTest, PathEval_DuplicateKeyObjectScanContinues)
{
  // Jackson does not reject duplicate keys, and Spark re-enters the object loop for every
  // remaining field until one produces output, so a second field of the same name gets another
  // chance to satisfy the rest of the path.
  auto const result = run({R"({"a":{"c":1},"a":{"b":2}})"}, {named_path("a"), named_path("b")});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(col_from({"2"}), *result);
}

TEST_F(GetJsonObjectTest, PathEval_EmptyArrayMatchDoesNotStopObjectScan)
{
  // Spark's object loop keeps scanning until a field yields output, and its array-wildcard
  // branch reports an empty array as no output. The two styles then differ: the raw-style
  // branch buffers and discards those bytes, while the quoted-style branch has already
  // committed them, so a later duplicate key appends after them.
  auto const plain = run({R"({"a":[],"a":[1]})"}, {named_path("a"), wildcard_path()});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(col_from({"1"}), *plain);

  auto const wildcard_parent =
    run({"[{\"a\":[],\"a\":[1]}]"}, {wildcard_path(), named_path("a"), wildcard_path()});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(col_from({"[],[1]"}), *wildcard_parent);

  // A double wildcard writes its array tokens straight to the shared generator, so the re-scan
  // lands the second match beside the first at the root, where an array comma does not apply.
  // Spark emits Jackson's root value separator there -- a single space, not nothing.
  auto const double_wildcard =
    run({R"({"a":[],"a":[[1]]})"}, {named_path("a"), wildcard_path(), wildcard_path()});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(col_from({"[] [1]"}), *double_wildcard);

  // Three root values: the separator keys off the accumulated output length, not a once-only
  // flag, and the object scan re-enters once per non-producing match.
  auto const two_empty =
    run({R"({"a":[],"a":[],"a":[[1]]})"}, {named_path("a"), wildcard_path(), wildcard_path()});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(col_from({"[] [] [1]"}), *two_empty);
}

// The merged trie route (all-named paths) must agree with the general route on the same
// duplicate-key shapes: a first structural match that produces nothing, and a first match whose
// child values miss, must not veto later duplicate keys.
TEST_F(GetJsonObjectTest, MergedRouteDuplicateKeyScanParity)
{
  // The pad keeps the request's average row size high enough to admit the merged route.
  auto const healthy   = R"({"a":{"v":"V"},"pad":")" + std::string(300, 'p') + "\"}";
  auto const dup_child = R"({"a":{"c":1},"a":{"b":2}})";
  auto const dup_null  = R"({"a":null,"a":{"b":2}})";
  auto pad_to_healthy  = [&](std::string const& row) {
    return row + std::string(healthy.size() - row.size(), 'p');
  };
  multi_paths paths(8, named({"a"}));
  for (int i = 1; i < 8; i += 3) {
    paths[i] = named({"a", "b"});
  }
  for (int i = 2; i < 8; i += 3) {
    paths[i] = named({"a", "c"});
  }
  auto rows         = same_rows(64, healthy);
  rows[3]           = pad_to_healthy(dup_child);
  rows[5]           = pad_to_healthy(dup_null);
  auto const col    = col_from(rows);
  auto const input  = cudf::strings_column_view{col};
  auto const merged = routed(input, paths, std::vector<char>(8, 1));
  for (std::size_t i = 0; i < paths.size(); ++i) {
    auto const oracle = cudf_spark_jni::get_json_object(input, paths[i]);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*oracle, *merged[i]);
  }
}
}  // namespace

TEST_F(GetJsonObjectTest, GeneralGroupMoreThan32Paths)
{
  // Forty array INDEX paths must all be evaluated, including paths beyond one warp.
  std::string row_body = "[";
  for (int p = 0; p < 40; ++p) {
    if (p > 0) { row_body += ","; }
    row_body += "\"v" + std::to_string(p) + "\"";
  }
  row_body += "]";
  auto const rows = same_rows(64, row_body);

  multi_paths paths;
  paths.reserve(40);
  for (int p = 0; p < 40; ++p) {
    paths.emplace_back();
    paths.back().emplace_back(path_instruction_type::INDEX, "", p);
  }

  auto const out = run_fused(cudf::strings_column_view{col_from(rows)}, paths);
  ASSERT_EQ(out.size(), 40u);

  for (std::size_t col = 0; col < 40; ++col) {
    SCOPED_TRACE("index path column " + std::to_string(col));
    auto const expected = "v" + std::to_string(col);
    ASSERT_NO_FATAL_FAILURE(expect_rows_eq(*out[col], expected, true));
  }
}

TEST_F(GetJsonObjectTest, MergedRouteValueKindParity)
{
  // Spark's Jackson leaves ALLOW_UNQUOTED_FIELD_NAMES off, so the unquoted key 1231 nulls the row.
  auto const row =
    std::string{
      R"({"r":{"sameA":"first","sameA":"later","sameB":"q\"","SameA":"case","\u0065sc":"\uD83D\uDE00",)"
      R"("\uD83D\uDE00":"surrogate","n":null,"n":{"v":"late"},"v":{"b":[1,true,null]},)"
      R"("z": {"b" : -0,"s":"http:\/\/x","1231":2},"":"","f":0.0003,"zero":-0,"i":-42,"flag":true},"pad":")"} +
    std::string(1024, 'p') + "\"}";
  auto const col   = col_from(same_rows(32, row));
  auto const input = cudf::strings_column_view{col};
  using entry      = std::pair<char const*, char const*>;
  std::array const cases{entry{"z", R"({"b":0,"s":"http://x","1231":2})"},
                         entry{"sameA", "first"},
                         entry{"SameA", "case"},
                         entry{"sameB", "q\""},
                         entry{"sameC", nullptr},
                         entry{"esc", "\xF0\x9F\x98\x80"},
                         entry{"\xF0\x9F\x98\x80", "surrogate"},
                         // A null first duplicate does not veto the later "n" object.
                         entry{"n", R"({"v":"late"})"},
                         entry{"v", R"({"b":[1,true,null]})"},
                         entry{"", ""},
                         entry{"f", "3.0E-4"},
                         entry{"zero", "0"},
                         entry{"i", "-42"},
                         entry{"flag", "true"}};
  multi_paths paths{named({"r"})};
  for (auto const& c : cases) {
    paths.push_back(named({"r", c.first}));
  }
  paths.resize(16, named({"r", "sameA"}));
  auto const out    = routed(input, paths, std::vector<char>(16, 1));
  auto const parent = cudf_spark_jni::get_json_object(input, paths.front());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*parent, *out.at(0));
  auto const nulls = expected_column(same_rows(32, ""), std::vector<bool>(32, false));
  for (std::size_t i = 1; i < out.size(); ++i) {
    auto const* want = i <= cases.size() ? cases[i - 1].second : "first";
    if (want == nullptr) {
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(nulls, *out[i]);
    } else {
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(col_from(same_rows(32, want)), *out[i]);
    }
  }
}

TEST_F(GetJsonObjectTest, MergedRouteDepthFloors)
{
  auto const row =
    R"({"d":{"e":{"f":{"g":{"h":"five"}}}},"s":{"v":"two"},"p":")" + std::string(2048, 'x') + "\"}";
  auto rows = same_rows(32, row);
  // The null first duplicate fails only that field, so the deep path still reaches "five".
  rows[1].insert(row.find("\"f\""), R"("f":null,)");
  auto const col  = col_from(rows);
  auto const two  = col_from(same_rows(32, "two"));
  auto const five = col_from(same_rows(32, "five"));
  for (auto const& [shallow, deep] :
       std::array{std::pair{3, 0}, std::pair{4, 7}, std::pair{1, 8}}) {
    SCOPED_TRACE(shallow);
    multi_paths paths(shallow, named({"s", "v"}));
    paths.insert(paths.end(), deep, named({"d", "e", "f", "g", "h"}));
    std::vector<char> routes(shallow, shallow >= 4 || deep == 8 ? 1 : 0);
    routes.insert(routes.end(), deep, deep == 8 ? 2 : 0);
    auto const out = routed(cudf::strings_column_view{col},
                            paths,
                            routes,
                            shallow == 3 ? gjo_scan_mode::offset_only : gjo_scan_mode::sampled);
    for (int i = 0; i < shallow + deep; ++i) {
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(i < shallow ? two : five, *out.at(i));
    }
  }
}

TEST_F(GetJsonObjectTest, MergedRouteMixedDepthCapParity)
{
  auto const row = R"({"a":[1,2],"d":{"e":{"f":{"g":{"h":{"i":"six"}}}}},)"
                   R"("s":"S","t":"T","z":"Z","p":")" +
                   std::string(2048, 'p') + "\"}";
  auto const col = col_from(same_rows(32, row));
  multi_paths paths{named({"z"}),
                    named({"t"}),
                    {named_path("a"), wildcard_path()},
                    {named_path("a"), {path_instruction_type::INDEX, "", 1}},
                    named({"d", "e", "f", "g", "h", "i"})};
  paths.insert(paths.end(), 760, named({"s"}));
  paths.insert(paths.end(), 8, named({"d", "e", "f", "g", "h"}));
  std::vector<char> routes(5, 0);
  routes.insert(routes.end(), 760, 1);
  routes.insert(routes.end(), 8, 2);
  auto const out = routed(cudf::strings_column_view{col}, paths, routes, gjo_scan_mode::exact);
  std::array const values{"Z", "T", "[1,2]", "2", "six", "S", R"({"i":"six"})"};
  std::vector<cudf::test::strings_column_wrapper> expected;
  for (auto const* value : values) {
    expected.push_back(col_from(same_rows(32, value)));
  }
  for (std::size_t i = 0; i < out.size(); ++i) {
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected[i < 5 ? i : i < 765 ? 5 : 6], *out[i]);
  }
}

TEST_F(GetJsonObjectTest, MergedRouteDeadPathDepthErrorParity)
{
  // The depth wall is row-fatal on both routes: a killed record must not mute it, or the same
  // row would throw or not depending on which route the batch took.
  auto const nested   = R"({"v":)" + std::string(65, '[') + '0' + std::string(65, ']') + '}';
  auto const dead_col = col_from(same_rows(32, R"({"a":1,"a":)" + nested + '}'));
  auto const live_col = col_from(same_rows(32, R"({"a":)" + nested + '}'));
  // The scalar first match exhausts the object scan without a wall, so dead paths stay null.
  // The flat row is also wall-free, so the sampled probe completes and prices a nonzero
  // threshold; only rows whose probe clips at the merge-walk depth budget re-price to exact.
  auto const miss_col =
    col_from(same_rows(32, R"({"a":1,"pad":")" + std::string(300, 'p') + "\"}"));
  multi_paths paths{named({"a", "v"})};
  for (int i = 1; i < 16; ++i) {
    paths.push_back(named({"a", "missing" + std::to_string(i)}));
  }
  auto const routes = std::vector<char>(16, 1);
  EXPECT_THROW(routed(cudf::strings_column_view{dead_col}, paths, routes, gjo_scan_mode::exact),
               cudf::logic_error);
  EXPECT_THROW(routed(cudf::strings_column_view{live_col}, paths, routes, gjo_scan_mode::exact),
               cudf::logic_error);
  // The single-path API routes the general engine, proving the same row throws on both routes.
  EXPECT_THROW(cudf_spark_jni::get_json_object(cudf::strings_column_view{dead_col}, paths.front()),
               cudf::logic_error);
  auto const out =
    routed(cudf::strings_column_view{miss_col}, paths, routes, gjo_scan_mode::sampled);
  auto const nulls = expected_column(same_rows(32, ""), std::vector<bool>(32, false));
  for (auto const& col : out) {
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(nulls, *col);
  }
  // The general route parses the same wall-free row without tripping the depth wall, so the
  // same path returns the same nulls on both routes in the no-throw flow.
  auto const miss_single =
    cudf_spark_jni::get_json_object(cudf::strings_column_view{miss_col}, paths.front());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(nulls, *miss_single);
}

TEST_F(GetJsonObjectTest, LastNonNullWideNamedBatches)
{
  auto const row =
    R"({"k":"first","k":"last","k":null,"e":"old","e":"","pad":")" + std::string(512, 'x') + "\"}";
  auto const col   = col_from(same_rows(32, row));
  auto const input = cudf::strings_column_view{col};
  multi_paths paths(40, named({"k"}));
  paths[0] = named({"e"});
  auto const out =
    routed(input, paths, std::vector<char>(40, 0), gjo_scan_mode::offset_only, -1, true);
  auto const last  = col_from(same_rows(32, "last"));
  auto const empty = col_from(same_rows(32, ""));
  for (std::size_t i = 0; i < out.size(); ++i) {
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(i == 0 ? empty : last, *out[i]);
  }
}

TEST_F(GetJsonObjectTest, MergedRouteR2RowsParity)
{
  int device = 0, sms = 0;
  JNI_CUDA_TRY(cudaGetDevice(&device));
  JNI_CUDA_TRY(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
  // A partial warp after one R=1 walk round; leave row 3 empty but outside the eight samples.
  int const n = sms * 32 + 1;
  std::vector<std::string> rows(n + 2), k(n), u(n);
  auto const pad = R"(,"pad":")" + std::string(512, 'p') + "\"}";
  for (int i = 0; i < n; ++i) {
    k[i]        = std::string(i % 2 == 0 ? 1 : 257, 's') + std::to_string(i);
    u[i]        = i % 2 == 0 ? "U" : "odd";
    rows[i + 1] = R"({"k":")" + k[i] + R"(","u":{"v":")" + u[i] + R"("},"e":"")" + pad;
  }
  rows.front() = R"({'outside':1})";
  rows.back()  = R"({"outside":)";
  // Different rows and write extents force two independent retry offset columns.
  rows[1] = R"({"k":)" + quote_bomb(60) + R"(,"u":{"v":"U"},"e":""})";
  rows[2] = R"({"k":"other","u":{"v":)" + quote_bomb(40) + R"(},"e":""})";
  rows[n] = rows[1].substr(0, rows[1].size() - 1) + R"(,"z":x})";
  rows[4].clear();
  k[0] = quote_bomb(60, true);
  k[1] = "other";
  u[1] = quote_bomb(40, true);
  ASSERT_GT(k[0].size(), rows[1].size());
  ASSERT_GT(u[1].size(), rows[2].size());
  std::vector<bool> mask(n + 2, true), valid(n, true);
  mask[5] = valid[4] = false;  // Nonempty masked row.
  valid[3] = valid.back() = false;
  auto const col          = make_nonempty_nulls(rows, mask);
  auto const input        = cudf::strings_column_view{cudf::slice(*col, {1, n + 1}).front()};
  multi_paths paths{named({"u", "v"}), named({"k"}), named({"e"})};
  for (int i = 3; i < 18; ++i) {
    paths.push_back(named({"k", "missing" + std::to_string(i)}));
  }
  auto const out = routed(input, paths, std::vector<char>(18, 1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_column(u, valid), *out.at(0));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_column(k, valid), *out.at(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_column(same_rows(n, ""), valid), *out.at(2));
  auto const nulls = expected_column(same_rows(n, ""), std::vector<bool>(n, false));
  for (std::size_t i = 3; i < out.size(); ++i) {
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(nulls, *out[i]);
  }
}

TEST_F(GetJsonObjectTest, MergedRetryDeepRouteAfterMatch)
{
  auto const big = std::string(1024, 's');
  auto rows      = same_rows(33, R"({"d":{"e":{"f":")" + big + R"("}},"g":"G"})");
  rows[0]        = R"({"d":{"e":{"f":)" + quote_bomb(80) + R"(}},"g":"G"})";
  auto const col = col_from(rows);
  multi_paths paths(8, named({"d", "e", "missing"}));
  paths[0] = named({"d", "e", "f"});
  paths.push_back(named({"g"}));
  std::vector<char> routes(8, 2);
  routes.push_back(1);
  auto expected = same_rows(33, big);
  expected[0]   = quote_bomb(80, true);
  ASSERT_GT(expected[0].size(), rows[0].size());
  auto const out = routed(cudf::strings_column_view{col}, paths, routes);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(col_from(expected), *out.at(0));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(col_from(same_rows(33, "G")), *out.at(8));
}

TEST_F(GetJsonObjectTest, MergedRouteFanoutPairRoutesMerged)
{
  auto const col = col_from(same_rows(32, R"({"k0":"AA","k1":"AA"})"));
  for (int n : {43, 44}) {
    multi_paths paths(n, named({"k0"}));
    for (int i = 1; i < n; i += 2) {
      paths[i] = named({"k1"});
    }
    expect_uniform(
      routed(cudf::strings_column_view{col}, paths, std::vector<char>(n, n == 44)), 32, "AA");
  }
}

TEST_F(GetJsonObjectTest, MultiBatchTailNonDefaultStreamAndResources)
{
  auto const expanded = quote_bomb(60, true);
  std::vector<std::string> const rows{
    R"({"a":"A","b":"B","c":"C","d":"D","e":)" + quote_bomb(60) + "}",
    R"({"a":"A","b":"B","c":"C","d":"D","e":"E"})"};
  ASSERT_GT(expanded.size(), rows[0].size());
  auto const col = col_from(rows);
  multi_paths const paths{named({"a"}), named({"b"}), named({"c"}), named({"d"}), named({"e"})};
  rmm::cuda_stream stream{rmm::cuda_stream::flags::non_blocking};
  auto output_mr    = rmm::mr::statistics_resource_adaptor{mr()};
  auto temporary_mr = rmm::mr::statistics_resource_adaptor{mr()};
  cudf::get_default_stream().sync();
  multi_outputs out;
  {
    auto current = cudf::test::scoped_current_device_resource{temporary_mr};
    out          = cudf_spark_jni::get_json_object_multiple_paths(
      cudf::strings_column_view{col}, paths, -1, 4, stream, output_mr);
    stream.synchronize();
  }
  std::size_t bytes = 0;
  for (auto const& result : out) {
    bytes += result->alloc_size();
  }
  EXPECT_EQ(output_mr.get_bytes_counter().value, bytes);
  EXPECT_GT(temporary_mr.get_bytes_counter().total, 0);
  EXPECT_EQ(temporary_mr.get_bytes_counter().value, 0);
  std::array<std::string, 4> const healthy{"A", "B", "C", "D"};
  for (std::size_t i = 0; i < healthy.size(); ++i) {
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(col_from({healthy[i], healthy[i]}), *out.at(i));
  }
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(col_from({expanded, "E"}), *out.at(4));
  out.clear();
  stream.synchronize();
  EXPECT_EQ(output_mr.get_bytes_counter().value, 0);
}

TEST_F(GetJsonObjectTest, MergedRouteRowFloorDenyBoundary)
{
  multi_paths const paths(47, named({"k0"}));
  for (int n : {31, 32}) {
    auto const col  = col_from(same_rows(n, R"({"k0":"A"})"));
    auto const mode = n == 32 ? gjo_scan_mode::sampled : gjo_scan_mode::offset_only;
    expect_uniform(
      routed(cudf::strings_column_view{col}, paths, std::vector<char>(47, n == 32), mode), n, "A");
  }
}

TEST_F(GetJsonObjectTest, MergedRouteMemberBandDenyBoundary)
{
  multi_paths paths;
  for (int i = 0; i < 16; ++i) {
    paths.push_back(named({"k" + std::to_string(i % 4)}));
  }
  for (int bytes : {1, 100}) {
    auto const col = col_from(same_rows(32, flat_row(4, bytes, 0)));
    expect_uniform(
      routed(cudf::strings_column_view{col}, paths, std::vector<char>(16, bytes == 100)),
      32,
      std::string(bytes, 'A'));
  }
  // Child members give Q=4 with actual credit and Q=7 with its upper bound.
  auto const col = col_from(same_rows(32, R"({"r":)" + flat_row(40, 194, 100) + '}'));
  auto const out = routed(cudf::strings_column_view{col},
                          multi_paths(4, named({"r", "k100"})),
                          {1, 1, 1, 1},
                          gjo_scan_mode::exact);
  expect_uniform(out, 32, std::string(194, 'A'));
}

TEST_F(GetJsonObjectTest, MergedRouteBatchCountCostBoundary)
{
  // Q=31 at 3151 B/row; capacities 9 and 36 leave tails of 7 and 16, respectively.
  expect_budget_routes(64, 150, 11, 0, {{2 << 20, 124}, {8 << 20, 16}, {-1, 0}});
}

TEST_F(GetJsonObjectTest, MergedRouteRequestFloorSurvivesBatchSplit)
{
  // Q=23 with 204800 B scratch/path. Adding one byte moves capacity from 22 to 23.
  constexpr int64_t budget = 22 * 204800;
  expect_budget_routes(40,
                       124,
                       23,
                       3,
                       {{1 << 20, 124},
                        {2 << 20, 124},
                        {budget, 124},
                        {budget + 1, 9},
                        {budget + 204800, 9},
                        {-1, 0}});
}

TEST_F(GetJsonObjectTest, MergedRouteCapSaturationAdmitsSampledComplete)
{
  // A request that fills the merged record budget (k_merged_max_paths) trips the sampled walk's
  // member/credit cutoffs long before counting rows, so without the cap handler its batches all
  // route general. With the handler, sampled-complete evidence admits the cap-sized request the
  // way an unsaturated budget-width request is admitted. The census must carry rooted paths: a
  // census with no depth-2 path has no design point and keeps the model's deny. The same rows
  // with a single-quoted name deny in the walk and must keep routing general.
  std::string row = "{";
  for (int root = 0; root < 4; ++root) {
    if (root > 0) { row += ","; }
    row += '"' + std::string("f") + std::to_string(root) + "\":{";
    for (int i = 0; i < 192; ++i) {
      if (i > 0) { row += ","; }
      auto const p = i * 4 + root;
      row += R"("c)" + std::to_string(p) + R"(":"V)" + std::to_string(p) + '"';
    }
    row += "}";
  }
  row += "}";
  auto const rows = same_rows(32, row);
  auto column     = col_from(rows);

  multi_paths paths;
  paths.reserve(768);
  for (int p = 0; p < 768; ++p) {
    paths.push_back(named({"f" + std::to_string(p % 4), "c" + std::to_string(p)}));
  }
  auto out = routed(cudf::strings_column_view{column}, paths, std::vector<char>(768, 1));
  for (std::size_t col = 0; col < out.size(); ++col) {
    SCOPED_TRACE(testing::Message() << "capped path " << col);
    multi_outputs one;
    one.push_back(std::move(out[col]));
    ASSERT_NO_FATAL_FAILURE(expect_uniform(one, 32, "V" + std::to_string(col)));
  }

  // Defect rows keep the model's deny: the single-quoted name makes the walk report deny, so the
  // cap handler never fires and every batch stays general.
  std::string denied_row = row;
  denied_row.replace(denied_row.find("\"f0\""), 4, "'f0'");
  auto denied_column = col_from(same_rows(32, denied_row));
  auto denied = routed(cudf::strings_column_view{denied_column}, paths, std::vector<char>(768, 0));
  for (std::size_t col = 0; col < denied.size(); ++col) {
    SCOPED_TRACE(testing::Message() << "denied path " << col);
    multi_outputs one;
    one.push_back(std::move(denied[col]));
    ASSERT_NO_FATAL_FAILURE(expect_uniform(one, 32, "V" + std::to_string(col)));
  }
}

TEST_F(GetJsonObjectTest, MergedRouteCapSaturationDeniesDenseFlatUnsplitAndBatch4)
{
  // Dense-flat rows of 768 short members are unpartitioned, so they keep the bucket-priced model
  // and deny directly in the sampled scan both unsplit and under batch-4 splits.
  std::string row = "{";
  for (int p = 0; p < 768; ++p) {
    if (p > 0) { row += ","; }
    row +=
      R"("k)" + std::string(4 - std::to_string(p).size(), '0') + std::to_string(p) + R"(":"x")";
  }
  row += "}";
  auto const rows = same_rows(32, row);
  auto column     = col_from(rows);
  multi_paths paths;
  paths.reserve(768);
  for (int p = 0; p < 768; ++p) {
    paths.push_back(
      named({"k" + std::string(4 - std::to_string(p).size(), '0') + std::to_string(p)}));
  }

  auto const input = cudf::strings_column_view{column};
  auto unsplit     = routed(input, paths, std::vector<char>(768, 0));
  expect_uniform(unsplit, 32, "x");

  auto const scratch = 10 * row.size() + 32 * row.size();
  auto budget_split =
    routed(input, paths, std::vector<char>(768, 0), gjo_scan_mode::sampled, 3 * scratch + 1);
  expect_uniform(budget_split, 32, "x");

  std::vector<char> routes;
  auto mode           = static_cast<gjo_scan_mode>(-1);
  auto const stream   = cudf::get_default_stream();
  auto const mr       = cudf::get_current_device_resource_ref();
  auto override_split = cudf_spark_jni::detail::get_json_object(
    input, paths, -1, 4, false, stream, mr, &routes, nullptr, &mode);
  EXPECT_EQ(routes, std::vector<char>(768, 0));
  EXPECT_EQ(mode, gjo_scan_mode::sampled);
  expect_uniform(override_split, 32, "x");
}

TEST_F(GetJsonObjectTest, MergedRouteCapSaturationClampedExactFallbackAdmitsLowMember)
{
  // A saturated scan leaves min_eligible at the cap on device; re-pricing a narrow batch through
  // the exact walk must zero it first, or the atomic fetch_max clamps every threshold to the cap
  // and denies a request the exact walk admits.
  auto const value = std::string(100, 'A');
  auto const row   = R"({"f0":{"c0":")" + value + R"("},"f1":{"c0":")" + value +
                   R"("},"f2":{"c0":")" + value + R"("},"f3":{"c0":")" + value + R"("}})";
  auto column      = col_from(same_rows(32, row));
  auto const input = cudf::strings_column_view{column};
  multi_paths paths;
  paths.reserve(768);
  for (int p = 0; p < 768; ++p) {
    paths.push_back(named({"f" + std::to_string(p % 4), "c0"}));
  }
  std::vector<char> routes;
  auto mode         = static_cast<gjo_scan_mode>(-1);
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();
  auto const out    = cudf_spark_jni::detail::get_json_object(
    input, paths, -1, 16, false, stream, mr, &routes, nullptr, &mode);
  EXPECT_EQ(routes, std::vector<char>(768, 1));
  EXPECT_EQ(mode, gjo_scan_mode::exact);
  expect_uniform(out, 32, value);
}

TEST_F(GetJsonObjectTest, MergedRouteCapSaturationRootedBudgetSplitAdmitsWideAndDeniesNarrow)
{
  // A fully rooted census keeps the cap admit on a wide budget split: the lexicographic batch
  // descends only its own roots and skips the other subtrees wholesale. A narrow split re-prices
  // through the exact walk and denies, and so does an explicit narrow override.
  std::string row = "{";
  for (int root = 0; root < 4; ++root) {
    if (root > 0) { row += ","; }
    row += '"' + std::string("f") + std::to_string(root) + "\":{";
    for (int i = 0; i < 192; ++i) {
      if (i > 0) { row += ","; }
      row += R"("c)" + std::to_string(i * 4 + root) + R"(":"x")";
    }
    row += "}";
  }
  row += R"(,"pad":")" + std::string(1024, 'x') + R"("})";
  auto const rows = same_rows(32, row);
  auto column     = col_from(rows);
  multi_paths paths;
  paths.reserve(768);
  for (int p = 0; p < 768; ++p) {
    paths.push_back(named({"f" + std::to_string(p % 4), "c" + std::to_string(p)}));
  }

  auto const scratch = 10 * row.size() + 32 * row.size();
  auto const input   = cudf::strings_column_view{column};
  // Budget width 37, the design point: the rooted split admits from the merged minimum.
  auto wide =
    routed(input, paths, std::vector<char>(768, 1), gjo_scan_mode::sampled, 36 * scratch + 1);
  expect_uniform(wide, 32, "x");

  std::vector<char> routes;
  auto mode           = static_cast<gjo_scan_mode>(-1);
  auto const stream   = cudf::get_default_stream();
  auto const mr       = cudf::get_current_device_resource_ref();
  auto override_split = cudf_spark_jni::detail::get_json_object(
    input, paths, -1, 4, false, stream, mr, &routes, nullptr, &mode);
  EXPECT_EQ(routes, std::vector<char>(768, 0));
  EXPECT_EQ(mode, gjo_scan_mode::exact);
  expect_uniform(override_split, 32, "x");

  // Tight budget width 4: the exact walk re-prices and denies.
  auto narrow =
    routed(input, paths, std::vector<char>(768, 0), gjo_scan_mode::exact, 3 * scratch + 1);
  expect_uniform(narrow, 32, "x");
}

TEST_F(GetJsonObjectTest, MergedRouteScanBoundaries)
{
  auto const pad = R"(,"pad":")" + std::string(1024, 'p') + "\"}";
  auto const row = R"({"k":'ok')" + pad;
  multi_paths const paths(4, named({"k"}));
  for (auto const& [json, merged] : std::array{std::pair{row + ' ', true},
                                               std::pair{row + "  ", false},
                                               std::pair{R"({'k':'ok')" + pad, false}}) {
    auto const col = col_from(same_rows(32, json));
    expect_uniform(
      routed(cudf::strings_column_view{col}, paths, std::vector<char>(4, merged)), 32, "ok");
  }
  auto const open  = col_from(same_rows(32, row.substr(0, row.size() - 1)));
  auto const nulls = expected_column(same_rows(32, ""), std::vector<bool>(32, false));
  for (auto const& col : routed(cudf::strings_column_view{open}, paths, std::vector<char>(4))) {
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(nulls, *col);
  }
  for (int bytes : {4095, 4096}) {
    auto const key   = std::string(bytes, 'L');
    auto rival       = key;
    rival[bytes / 2] = 'M';
    auto const col =
      col_from(same_rows(32, "{\"" + rival + R"(":"other",")" + key + R"(":"hit"})"));
    auto const merged = bytes == 4095;
    auto const mode   = bytes == 4095 ? gjo_scan_mode::sampled : gjo_scan_mode::exact;
    auto const out    = routed(cudf::strings_column_view{col},
                               {named({key}), named({rival}), named({key}), named({rival})},
                            std::vector<char>(4, merged),
                            mode);
    for (std::size_t i = 0; i < out.size(); ++i) {
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(col_from(same_rows(32, i % 2 == 0 ? "hit" : "other")),
                                     *out[i]);
    }
  }
}

TEST_F(GetJsonObjectTest, MergedRouteEmptyRowDoesNotVetoRequest)
{
  // An empty row parses to nothing on either route: it must not veto the sampled request as a
  // deny sample, nor deny an exact request.
  auto const row   = R"({"k":"ok","pad":")" + std::string(512, 'x') + "\"}";
  auto const paths = multi_paths(8, named({"k"}));
  // The sampled rows are {0, 9, 18, 27, 36, 45, 54, 63}; row 5 is the non-sample control.
  for (int empty_row : {0, 9, 5, 63}) {
    SCOPED_TRACE(empty_row);
    auto rows           = same_rows(64, row);
    rows[empty_row]     = "";
    auto const col      = col_from(rows);
    auto const input    = cudf::strings_column_view{col};
    auto const out      = routed(input, paths, std::vector<char>(8, 1));
    auto valid          = std::vector<bool>(64, true);
    valid[empty_row]    = false;
    auto const expected = expected_column(same_rows(64, "ok"), valid);
    for (auto const& result : out) {
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, *result);
    }
  }
  // Rows past the sample cap clip the sampled walk, forcing the exact pass over every row.
  auto rows           = same_rows(64, R"({"k":"ok","pad":")" + std::string(12'270, 'x') + "\"})");
  rows[3]             = "";
  auto const col      = col_from(rows);
  auto const input    = cudf::strings_column_view{col};
  auto const out      = routed(input, paths, std::vector<char>(8, 1), gjo_scan_mode::exact);
  auto valid          = std::vector<bool>(64, true);
  valid[3]            = false;
  auto const expected = expected_column(same_rows(64, "ok"), valid);
  for (auto const& result : out) {
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, *result);
  }
}

TEST_F(GetJsonObjectTest, MergedRouteEdgeCaseParity)
{
  // Shapes that push the walk or the evaluators to their boundaries: truncated after `:` or
  // `,`, a bad member after a matched one, duplicate-key descendants, scalar and null roots,
  // and a single-quoted key. Sample rows stay healthy so the request still admits merged, and
  // each edge shape must agree with the single-path evaluator per row.
  std::array const edge_rows{R"({"a":)",
                             R"({"x":1,)",
                             R"({"a":{"v":"A"},"b":x})",
                             R"({"a":[1],"a":{"v":1}})",
                             R"({"a":"x","a":{"v":1}})",
                             R"({"a":null,"a":{"v":1}})",
                             R"("x","k":"v")",
                             R"(null,"k":"v")",
                             R"({'k':'v'})"};
  auto const healthy = R"({"a":{"v":"V"},"b":"B","pad":")" + std::string(300, 'p') + "\"}";
  multi_paths paths(8, named({"a"}));
  for (int i = 1; i < 8; i += 3) {
    paths[i] = named({"b"});
  }
  for (int i = 2; i < 8; i += 3) {
    paths[i] = named({"k"});
  }
  paths[3] = named({"a", "v"});
  paths[6] = named({"a", "v"});
  for (auto const& edge : edge_rows) {
    SCOPED_TRACE(edge);
    // Pad the edge rows to the healthy length: tiny rows would collapse the request's average
    // and deny the whole sampled walk before the edge shapes ever reach a merged batch.
    auto rows = same_rows(64, edge + std::string(healthy.size() - std::strlen(edge), ' '));
    for (int r = 0; r < 64; r += 9) {
      rows[r] = healthy;
    }  // Keep every sampled row healthy.
    auto const col    = col_from(rows);
    auto const input  = cudf::strings_column_view{col};
    auto const merged = routed(input, paths, std::vector<char>(8, 1));
    for (std::size_t i = 0; i < paths.size(); ++i) {
      auto const oracle = cudf_spark_jni::get_json_object(input, paths[i]);
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(*oracle, *merged[i]);
    }
  }
}

TEST_F(GetJsonObjectTest, MergedRouteCompactContainerRawEligibility)
{
  // certify_raw_subtree's fallback branches: -0, floats, unicode/slash escapes, unquoted keys,
  // control bytes and astral characters fall back to the writer; compact canonical containers
  // borrow raw bytes.
  // Sample rows stay healthy so the container rows actually execute the merged route.
  using container_case = std::pair<char const*, std::string>;
  std::array const cases{
    container_case{R"({"w":{"b":-0}})", R"({"b":0})"},
    container_case{R"({"w":{"f":1.50}})", R"({"f":1.5})"},
    container_case{R"({"w":{"s":"a\/b"}})", R"({"s":"a/b"})"},
    container_case{R"({'w':{'q':1}})", R"({"q":1})"},
    container_case{R"({"w":["\u0001"]})", R"(["\u0001"])"},
    container_case{R"({"w":{"s":"q\"\\\n","u":"é"}})", R"({"s":"q\"\\\n","u":"é"})"},
    container_case{R"({"w":["😀"]})", R"(["\uD83D\uDE00"])"}};
  auto const healthy = R"({"w":{"v":1},"pad":")" + std::string(200, 'p') + "\"}";
  multi_paths const paths(8, named({"w"}));
  for (auto const& [row, expected] : cases) {
    SCOPED_TRACE(row);
    // Pad the case rows to the healthy length: tiny rows would collapse the request's average
    // and deny the whole sampled walk before the containers ever reach a merged batch.
    auto rows = same_rows(64, row + std::string(healthy.size() - std::strlen(row), ' '));
    for (int r = 0; r < 64; r += 9) {
      rows[r] = healthy;
    }  // Keep every sampled row healthy.
    auto const col    = col_from(rows);
    auto const input  = cudf::strings_column_view{col};
    auto const merged = routed(input, paths, std::vector<char>(8, 1));
    auto const oracle = cudf_spark_jni::get_json_object(input, paths.front());
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*oracle, *merged[0]);
    // Sample rows keep the healthy container; the other rows carry the case container.
    std::vector<std::string> values(64, expected);
    std::vector<bool> valid(64, true);
    for (int r = 0; r < 64; r += 9) {
      values[r] = R"({"v":1})";
    }
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected_column(values, valid), *merged[0]);
  }
}

TEST_F(GetJsonObjectTest, MergedRouteLoneSurrogateLeafNullsRow)
{
  // A lone surrogate in a named leaf string nulls its row on the merged route exactly like the
  // general route: Spark's raw write throws on the split surrogate. Clean 4-ASCII bodies in the
  // same compact containers certify raw (the scan's StopOnHighBit run is ASCII-only by
  // construction). Lone-surrogate rows are never sampled rows, so the scan's admission stays
  // healthy and the merged walk actually executes.
  auto const healthy = R"({"w":"clean","pad":")" + std::string(200, 'p') + "\"}";
  auto const lone    = R"({"w":"\uD800"})";
  auto const ascii4  = R"({"w":"abcd"})";
  std::vector<std::string> rows;
  std::vector<std::string> values;
  std::vector<bool> valid;
  rows.reserve(64);
  values.reserve(64);
  valid.reserve(64);
  for (int r = 0; r < 64; ++r) {
    if (r % 9 == 0) {
      rows.push_back(healthy);
      values.push_back("clean");
      valid.push_back(true);
    } else if (r % 2 == 0) {
      rows.push_back(lone + std::string(healthy.size() - std::strlen(lone), ' '));
      values.emplace_back();
      valid.push_back(false);
    } else {
      rows.push_back(ascii4 + std::string(healthy.size() - std::strlen(ascii4), ' '));
      values.push_back("abcd");
      valid.push_back(true);
    }
  }
  auto const col   = col_from(rows);
  auto const input = cudf::strings_column_view{col};
  multi_paths const paths(8, named({"w"}));
  auto const merged = routed(input, paths, std::vector<char>(8, 1));
  auto const oracle = cudf_spark_jni::get_json_object(input, paths.front());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*oracle, *merged[0]);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected_column(values, valid), *merged[0]);
}

TEST_F(GetJsonObjectTest, MergedRouteDeepPairRowsParity)
{
  // One row over the pair-rows threshold forces R=2 on the deep evaluator; every row varies its
  // deepest value so the deep walk executes across the whole row range.
  int device = 0, sms = 0;
  JNI_CUDA_TRY(cudaGetDevice(&device));
  JNI_CUDA_TRY(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
  int const n = sms * 32 + 1;
  std::vector<std::string> rows(n);
  for (int i = 0; i < n; ++i) {
    rows[i] = R"({"d":{"e":{"f":{"g":{"h":"five)" + std::to_string(i % 10) + R"("}}}},"pad":")" +
              std::string(400, 'p') + R"("})";
  }
  auto const col   = col_from(rows);
  auto const input = cudf::strings_column_view{col};
  multi_paths paths(8, named({"d", "e", "f", "g", "h"}));
  for (int i = 1; i < 8; i += 2) {
    paths[i] = named({"d", "e", "f", "g", "missing" + std::to_string(i)});
  }
  auto const merged =
    routed(input, paths, std::vector<char>(8, 2), gjo_scan_mode::sampled, -1, false, 2);
  std::vector<std::string> expected;
  expected.reserve(rows.size());
  for (int i = 0; i < n; ++i) {
    expected.push_back("five" + std::to_string(i % 10));
  }
  std::vector<bool> const valid_all(n, true);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected_column(expected, valid_all), *merged[0]);
  // Misses at the deepest level agree with the single-path evaluator per path.
  for (std::size_t i = 1; i < merged.size(); ++i) {
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*cudf_spark_jni::get_json_object(input, paths[i]),
                                        *merged[i]);
  }
}

TEST_F(GetJsonObjectTest, MergedRouteExactScanCountsMaskedBytes)
{
  using scan_case = std::tuple<int, int, char, gjo_scan_mode>;
  // Slice-relative row 1 is not sampled; row 9 is. Both retain their bytes under a null.
  for (auto const& [bytes, poison, route, scan] :
       std::array{scan_case{12288, 1, 1, gjo_scan_mode::sampled},
                  scan_case{12288, 9, 0, gjo_scan_mode::sampled},
                  scan_case{12289, 1, 0, gjo_scan_mode::exact},
                  scan_case{12289, -1, 1, gjo_scan_mode::exact}}) {
    std::string const prefix = R"({"k":"ok","pad":")";
    auto rows    = same_rows(66, prefix + std::string(bytes - prefix.size() - 2, 'p') + "\"}");
    rows.front() = R"({'outside':1})" + std::string(20'000, ' ');
    rows.back()  = R"({"outside":)";
    std::vector<bool> valid(66, true);
    if (poison >= 0) {
      rows[poison + 1][1] = rows[poison + 1][3] = '\'';
      valid[poison + 1]                         = false;
    }
    auto const col   = make_nonempty_nulls(rows, valid);
    auto const input = cudf::strings_column_view{cudf::slice(*col, {1, 65}).front()};
    // One extra budget byte permits four paths only with slice-relative scratch sizing.
    auto const out = routed(
      input, multi_paths(4, named({"k"})), std::vector<char>(4, route), scan, 3 * 74 * bytes + 1);
    auto const offsets64 = cudf::cast(
      input.offsets(), cudf::data_type{cudf::type_id::INT64}, cudf::get_default_stream());
    auto const& v = input.parent();
    cudf::column_view const slice{
      v.type(), v.size(), v.head(), v.null_mask(), v.null_count(), v.offset(), {offsets64->view()}};
    cudf::strings_column_view const wide{slice};
    auto const wide_out = routed(
      wide, multi_paths(4, named({"k"})), std::vector<char>(4, route), scan, 3 * 74 * bytes + 1);
    auto const expected =
      poison < 0 ? col_from(same_rows(64, "ok"))
                 : expected_column(same_rows(64, "ok"),
                                   std::vector<bool>(valid.begin() + 1, valid.end() - 1));
    for (auto const& result : out) {
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, *result);
    }
    for (auto const& result : wide_out) {
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, *result);
    }
  }
}

TEST_F(GetJsonObjectTest, ParallelOverrideForcesBatchWidth)
{
  // Override 4 splits 8 identical k0 paths into two admitted width-4 batches; columns hold.
  auto const col =
    col_from(same_rows(32, R"({"k0":"AA","pad":")" + std::string(512, 'x') + "\"})"));
  multi_paths const paths(8, named({"k0"}));
  std::vector<char> routes;
  int r_per_warp    = 0;
  auto mode         = static_cast<gjo_scan_mode>(-1);
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();
  auto const out    = cudf_spark_jni::detail::get_json_object(
    cudf::strings_column_view{col}, paths, -1, 4, false, stream, mr, &routes, &r_per_warp, &mode);
  EXPECT_EQ(routes, std::vector<char>(8, 1));
  EXPECT_EQ(r_per_warp, 1);
  EXPECT_EQ(mode, gjo_scan_mode::sampled);
  EXPECT_EQ(out.size(), paths.size());
  expect_uniform(out, 32, "AA");
}

TEST_F(GetJsonObjectTest, MergedRouteBucketProbeAndPartitionedCapDeny)
{
  auto const k_name = [](int p) {
    auto const s = std::to_string(p);
    return "k" + std::string(4 - s.size(), '0') + s;
  };
  auto const make_flat_body = [&](int begin, int end) {
    std::string body;
    for (int p = begin; p < end; ++p) {
      if (p > begin) { body += ","; }
      body += '"' + k_name(p) + R"(":"x")";
    }
    return body;
  };

  // 1-parent x 768 is unpartitioned and must deny both unsplit and under parallel_override = 37.
  {
    auto const col   = col_from(same_rows(32, R"({"f0":{)" + make_flat_body(0, 768) + "}}"));
    auto const input = cudf::strings_column_view{col};
    multi_paths paths;
    paths.reserve(768);
    for (int p = 0; p < 768; ++p) {
      paths.push_back(named({"f0", k_name(p)}));
    }
    expect_uniform(
      routed(input, paths, std::vector<char>(768, 0), gjo_scan_mode::sampled), 32, "x");

    std::vector<char> routes;
    auto mode         = static_cast<gjo_scan_mode>(-1);
    auto const stream = cudf::get_default_stream();
    auto const mr     = cudf::get_current_device_resource_ref();
    auto const split  = cudf_spark_jni::detail::get_json_object(
      input, paths, -1, 37, false, stream, mr, &routes, nullptr, &mode);
    EXPECT_EQ(routes, std::vector<char>(768, 0));
    EXPECT_EQ(mode, gjo_scan_mode::sampled);
    expect_uniform(split, 32, "x");
  }

  // 767 flat + 1 nested is not fully rooted and must deny unsplit.
  {
    auto const col =
      col_from(same_rows(32, "{" + make_flat_body(0, 767) + R"(,"nest":{"v":"x"}})"));
    auto const input = cudf::strings_column_view{col};
    multi_paths paths;
    paths.reserve(768);
    for (int p = 0; p < 767; ++p) {
      paths.push_back(named({k_name(p)}));
    }
    paths.push_back(named({"nest", "v"}));
    expect_uniform(
      routed(input, paths, std::vector<char>(768, 0), gjo_scan_mode::sampled), 32, "x");
  }

  // 2-parent skewed 767 + 1 exceeds the half-cap parent limit and must deny unsplit.
  {
    auto const col =
      col_from(same_rows(32, R"({"f0":{)" + make_flat_body(0, 767) + R"(},"f1":{"k0767":"x"}})"));
    auto const input = cudf::strings_column_view{col};
    multi_paths paths;
    paths.reserve(768);
    for (int p = 0; p < 767; ++p) {
      paths.push_back(named({"f0", k_name(p)}));
    }
    paths.push_back(named({"f1", k_name(767)}));
    expect_uniform(
      routed(input, paths, std::vector<char>(768, 0), gjo_scan_mode::sampled), 32, "x");
  }

  // Flat same-length buckets at 767/512/256/128/64 paths on 768-member short rows all deny.
  {
    auto const col   = col_from(same_rows(32, "{" + make_flat_body(0, 768) + "}"));
    auto const input = cudf::strings_column_view{col};
    for (int p_count : {767, 512, 256, 128, 64}) {
      SCOPED_TRACE(p_count);
      multi_paths paths;
      paths.reserve(p_count);
      for (int p = 0; p < p_count; ++p) {
        paths.push_back(named({k_name(p)}));
      }
      auto const out = routed(input, paths, std::vector<char>(p_count, 0), gjo_scan_mode::sampled);
      auto const oracle_first = cudf_spark_jni::get_json_object(input, paths.front());
      auto const oracle_last  = cudf_spark_jni::get_json_object(input, paths.back());
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(*oracle_first, *out.front());
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(*oracle_last, *out.back());
    }
  }

  // Dense deep-only 768 paths (depth 3, rooted == 0, eligible == 768) are unpartitioned and
  // must deny unsplit via the bucket-priced sampled model.
  {
    auto const col   = col_from(same_rows(32, R"({"a":{"b":{)" + make_flat_body(0, 768) + "}}}"));
    auto const input = cudf::strings_column_view{col};
    multi_paths paths;
    paths.reserve(768);
    for (int p = 0; p < 768; ++p) {
      paths.push_back(named({"a", "b", k_name(p)}));
    }
    expect_uniform(
      routed(input, paths, std::vector<char>(768, 0), gjo_scan_mode::sampled), 32, "x");
  }
}

TEST_F(GetJsonObjectTest, MergedRouteBucketProbeAdmitsMediumDensityControl)
{
  std::string row = "{";
  for (int p = 0; p < 340; ++p) {
    if (p > 0) { row += ","; }
    auto const s = std::to_string(p);
    row += R"("k)" + std::string(4 - s.size(), '0') + s + R"(":"x")";
  }
  row += "}";
  auto const col   = col_from(same_rows(32, row));
  auto const input = cudf::strings_column_view{col};
  for (int p_count : {64, 128}) {
    SCOPED_TRACE(p_count);
    multi_paths paths;
    paths.reserve(p_count);
    for (int p = 0; p < p_count; ++p) {
      auto const s = std::to_string(p);
      paths.push_back(named({"k" + std::string(4 - s.size(), '0') + s}));
    }
    expect_uniform(
      routed(input, paths, std::vector<char>(p_count, 1), gjo_scan_mode::sampled), 32, "x");
  }
}

TEST_F(GetJsonObjectTest, MergedRouteSparseNullSampleProbeAndExactFallback)
{
  auto const k_name = [](int p) {
    auto const s = std::to_string(p);
    return "k" + std::string(4 - s.size(), '0') + s;
  };
  std::string wide_row = "{";
  for (int p = 0; p < 768; ++p) {
    if (p > 0) { wide_row += ","; }
    wide_row += '"' + k_name(p) + R"(":"x")";
  }
  wide_row += "}";

  // All 8 fixed sample slots are empty, while wide rows sit within the 64-row forward probe window.
  {
    constexpr int n_rows = 256;
    std::vector<std::string> rows(n_rows);
    std::vector<bool> valid(n_rows, false);
    for (int r = 1; r < n_rows; r += 10) {
      rows[r]  = wide_row;
      valid[r] = true;
    }
    auto const col   = expected_column(rows, valid);
    auto const input = cudf::strings_column_view{col};
    multi_paths paths;
    paths.reserve(8);
    for (int p = 0; p < 8; ++p) {
      paths.push_back(named({k_name(p)}));
    }
    auto const out      = routed(input, paths, std::vector<char>(8, 0), gjo_scan_mode::sampled);
    auto const expected = expected_column(same_rows(n_rows, "x"), valid);
    for (auto const& result : out) {
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, *result);
    }
  }

  // All 8 sample slots and their 64-row forward windows are empty: defer to exact scan.
  {
    constexpr int n_rows = 600;
    std::array const active_rows{70, 155, 240, 325, 410, 495, 580};
    multi_paths paths;
    paths.reserve(12);
    for (int p = 0; p < 12; ++p) {
      paths.push_back(named({k_name(p)}));
    }

    // Wide non-empty rows past the probe window must deny via the exact scan.
    {
      std::vector<std::string> rows(n_rows);
      std::vector<bool> valid(n_rows, false);
      for (int r : active_rows) {
        rows[r]  = wide_row;
        valid[r] = true;
      }
      auto const col      = expected_column(rows, valid);
      auto const input    = cudf::strings_column_view{col};
      auto const out      = routed(input, paths, std::vector<char>(12, 0), gjo_scan_mode::exact);
      auto const expected = expected_column(same_rows(n_rows, "x"), valid);
      for (auto const& result : out) {
        CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, *result);
      }
    }

    // Narrow non-empty rows (< 12 KB so clipping never fires) past the probe window admit via
    // exact.
    {
      auto const narrow_row = R"({"k0000":"x","pad":")" + std::string(10'000, 'p') + R"("})";
      std::vector<std::string> rows(n_rows);
      std::vector<bool> valid(n_rows, false);
      for (int r : active_rows) {
        rows[r]  = narrow_row;
        valid[r] = true;
      }
      auto const col   = expected_column(rows, valid);
      auto const input = cudf::strings_column_view{col};
      auto const out   = routed(input, paths, std::vector<char>(12, 1), gjo_scan_mode::exact);
      auto const expected_hit = expected_column(same_rows(n_rows, "x"), valid);
      auto const expected_miss =
        expected_column(same_rows(n_rows, ""), std::vector<bool>(n_rows, false));
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_hit, *out[0]);
      for (std::size_t i = 1; i < out.size(); ++i) {
        CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_miss, *out[i]);
      }
    }
  }
}

TEST_F(GetJsonObjectTest, MergedRouteSparseDecoyAndProbeBoundaries)
{
  auto const k_name = [](int p) {
    auto const s = std::to_string(p);
    return "k" + std::string(4 - s.size(), '0') + s;
  };
  std::string wide_row = "{";
  for (int p = 0; p < 768; ++p) {
    if (p > 0) { wide_row += ","; }
    wide_row += '"' + k_name(p) + R"(":"x")";
  }
  wide_row += "}";

  constexpr int n_rows = 600;
  multi_paths paths;
  paths.reserve(12);
  for (int p = 0; p < 12; ++p) {
    paths.push_back(named({k_name(p)}));
  }

  // Tiny `{}` decoy at row 0 or 599 must not mask wide rows past the 64-row probe windows.
  std::array const active_rows{70, 155, 240, 325, 410, 495, 580};
  for (int decoy_row : {0, 599}) {
    SCOPED_TRACE(decoy_row);
    std::vector<std::string> rows(n_rows);
    std::vector<bool> input_valid(n_rows, false);
    std::vector<bool> expected_valid(n_rows, false);
    rows[decoy_row]        = "{}";
    input_valid[decoy_row] = true;
    for (int r : active_rows) {
      rows[r]           = wide_row;
      input_valid[r]    = true;
      expected_valid[r] = true;
    }
    auto const col      = expected_column(rows, input_valid);
    auto const input    = cudf::strings_column_view{col};
    auto const out      = routed(input, paths, std::vector<char>(12, 0), gjo_scan_mode::exact);
    auto const expected = expected_column(same_rows(n_rows, "x"), expected_valid);
    for (auto const& result : out) {
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, *result);
    }
  }

  // Single wide row at +64 from slot 0 hits the probe window; +65 defers to exact scan.
  for (int hit_row : {64, 65}) {
    SCOPED_TRACE(hit_row);
    std::vector<std::string> rows(n_rows);
    std::vector<bool> valid(n_rows, false);
    rows[hit_row]   = wide_row;
    valid[hit_row]  = true;
    auto const col  = expected_column(rows, valid);
    auto const mode = hit_row == 64 ? gjo_scan_mode::sampled : gjo_scan_mode::exact;
    auto const out  = routed(cudf::strings_column_view{col}, paths, std::vector<char>(12, 0), mode);
    auto const expected = expected_column(same_rows(n_rows, "x"), valid);
    for (auto const& result : out) {
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, *result);
    }
  }
}

TEST_F(GetJsonObjectTest, MergedRouteCombinedShallowDeepCensus)
{
  auto const k_name = [](int p) {
    auto const s = std::to_string(p);
    return "k" + std::string(4 - s.size(), '0') + s;
  };
  std::string body;
  for (int p = 0; p < 768; ++p) {
    if (p > 0) { body += ","; }
    body += '"' + k_name(p) + R"(":"x")";
  }

  // 129 duplicate shallow `$.s` + 128 distinct deep `$.a.b.kNNNN`: combined bucket prices both.
  {
    auto const col   = col_from(same_rows(32, R"({"a":{"b":{)" + body + R"(}},"s":"S"})"));
    auto const input = cudf::strings_column_view{col};
    multi_paths paths(129, named({"s"}));
    paths.reserve(257);
    for (int p = 0; p < 128; ++p) {
      paths.push_back(named({"a", "b", k_name(p)}));
    }
    auto const out        = routed(input, paths, std::vector<char>(257, 0));
    auto const expected_s = col_from(same_rows(32, "S"));
    auto const expected_x = col_from(same_rows(32, "x"));
    for (std::size_t i = 0; i < out.size(); ++i) {
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(i < 129 ? expected_s : expected_x, *out[i]);
    }
  }

  // Reverse: 129 duplicate deep `$.a.b.s` + 128 distinct flat `$.kNNNN`.
  {
    auto const col   = col_from(same_rows(32, "{" + body + R"(,"a":{"b":{"s":"S"}}})"));
    auto const input = cudf::strings_column_view{col};
    multi_paths paths(129, named({"a", "b", "s"}));
    paths.reserve(257);
    for (int p = 0; p < 128; ++p) {
      paths.push_back(named({k_name(p)}));
    }
    auto const out        = routed(input, paths, std::vector<char>(257, 0));
    auto const expected_s = col_from(same_rows(32, "S"));
    auto const expected_x = col_from(same_rows(32, "x"));
    for (std::size_t i = 0; i < out.size(); ++i) {
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(i < 129 ? expected_s : expected_x, *out[i]);
    }
  }
}

TEST_F(GetJsonObjectTest, MergedRouteOverCapPrefixOrderInvariant)
{
  auto const pad_num = [](int n, std::size_t width) {
    auto const s = std::to_string(n);
    return std::string(width - s.size(), '0') + s;
  };
  std::string flat_row = "{";
  for (int p = 0; p < 768; ++p) {
    if (p > 0) { flat_row += ","; }
    flat_row += R"("a)" + pad_num(p, 4) + R"(":"x")";
  }
  flat_row += "}";
  auto const col   = col_from(same_rows(32, flat_row));
  auto const input = cudf::strings_column_view{col};

  multi_paths z_paths;
  z_paths.reserve(768);
  for (int root = 0; root < 4; ++root) {
    for (int k = 0; k < 192; ++k) {
      z_paths.push_back(named({"z" + std::to_string(root), "k" + pad_num(k, 3)}));
    }
  }
  multi_paths a_paths;
  a_paths.reserve(768);
  for (int p = 0; p < 768; ++p) {
    a_paths.push_back(named({"a" + pad_num(p, 4)}));
  }

  auto const expected_x    = col_from(same_rows(32, "x"));
  auto const expected_null = expected_column(same_rows(32, ""), std::vector<bool>(32, false));
  for (bool z_first : {true, false}) {
    SCOPED_TRACE(z_first ? "z_first" : "a_first");
    multi_paths paths;
    paths.reserve(1536);
    auto const& first  = z_first ? z_paths : a_paths;
    auto const& second = z_first ? a_paths : z_paths;
    paths.insert(paths.end(), first.begin(), first.end());
    paths.insert(paths.end(), second.begin(), second.end());
    auto const out       = routed(input, paths, std::vector<char>(1536, 0));
    std::size_t const a0 = z_first ? 768 : 0;
    std::size_t const z0 = z_first ? 0 : 768;
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_x, *out[a0]);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_x, *out[a0 + 767]);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_null, *out[z0]);
  }
}

TEST_F(GetJsonObjectTest, MergedRouteEscapedKeyPricing)
{
  multi_paths paths;
  paths.reserve(256);
  for (int len = 1; len <= 8; ++len) {
    for (int k = 0; k < 32; ++k) {
      auto const c = static_cast<char>(k < 25 ? 'a' + k : 'A' + (k - 25));
      paths.push_back(named({std::string(len, c)}));
    }
  }
  auto const make_row = [](std::string const& member) {
    std::string row = "{";
    for (int i = 0; i < 768; ++i) {
      if (i > 0) { row += ","; }
      row += member;
    }
    row += "}";
    return row;
  };
  auto const expected_null = expected_column(same_rows(32, ""), std::vector<bool>(32, false));
  for (auto const& [member, route] : std::array{std::pair{std::string{R"("\u007a":0)"}, char{0}},
                                                std::pair{std::string{R"("z":0)"}, char{1}}}) {
    SCOPED_TRACE(member);
    auto const col = col_from(same_rows(32, make_row(member)));
    auto const out = routed(cudf::strings_column_view{col}, paths, std::vector<char>(256, route));
    for (auto const& result : out) {
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_null, *result);
    }
  }
}

namespace {

std::string make_k_padded_name(int p)
{
  auto const s = std::to_string(p);
  return "k" + std::string(4 - s.size(), '0') + s;
}

void append_partitioned_parent_members(std::string& row,
                                       int parent_idx,
                                       int per_parent,
                                       int skip_idx)
{
  row += R"("f)" + std::to_string(parent_idx) + R"(":{)";
  bool first = true;
  for (int c = 0; c < per_parent; ++c) {
    if (c == skip_idx) { continue; }
    if (!first) { row += ","; }
    first        = false;
    char const v = static_cast<char>('a' + (parent_idx * 7 + c) % 26);
    row += '"' + make_k_padded_name(c) + R"(":")" + std::string(1, v) + '"';
  }
  row += R"(,"k9999":"m"})";
}

std::string make_partitioned_cap_row(int parents, int per_parent, int skip_idx)
{
  std::string row = "{";
  for (int r = 0; r < parents; ++r) {
    if (r > 0) { row += ","; }
    append_partitioned_parent_members(row, r, per_parent, skip_idx);
  }
  return row + "}";
}

void verify_partitioned_cap_bucket_parity(int parents, int per_parent)
{
  SCOPED_TRACE(parents);
  multi_paths paths;
  paths.reserve(768);
  for (int r = 0; r < parents; ++r) {
    for (int c = 0; c < per_parent; ++c) {
      paths.push_back(named({"f" + std::to_string(r), make_k_padded_name(c)}));
    }
  }
  std::vector<std::string> rows(32);
  for (int i = 0; i < 32; ++i) {
    rows[i] = make_partitioned_cap_row(parents, per_parent, i % 2 == 0 ? per_parent - 2 : 1);
  }
  auto const col   = col_from(rows);
  auto const input = cudf::strings_column_view{col};
  auto const out   = routed(input, paths, std::vector<char>(768, 1), gjo_scan_mode::sampled);
  for (int r = 0; r < parents; ++r) {
    int const base = r * per_parent;
    for (int off : {0, 1, per_parent / 2, per_parent - 2, per_parent - 1}) {
      auto const oracle = cudf_spark_jni::get_json_object(input, paths[base + off]);
      CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*oracle, *out[base + off]);
    }
  }
}

std::string make_sig_collision_key(int i)
{
  auto const s = std::to_string(i);
  return "aaaa" + std::string(2 - s.size(), '0') + s + "bbbb";
}

void append_sig_collision_root(std::string& row, int root_idx)
{
  row += R"("r)" + std::to_string(root_idx) + R"(":{)";
  bool first = true;
  for (int idx : {0, 15, 16, 31, 32, 39}) {
    if (!first) { row += ","; }
    first = false;
    row += '"' + make_sig_collision_key(idx) + R"(":"v)" + std::to_string(root_idx) + "_" +
           std::to_string(idx) + '"';
  }
  row += R"(,"aaaa99bbbb":"miss"})";
}

void verify_sig_collision_bucket_parity()
{
  multi_paths paths;
  paths.reserve(80);
  for (int r = 0; r < 2; ++r) {
    for (int i = 0; i < 40; ++i) {
      paths.push_back(named({"r" + std::to_string(r), make_sig_collision_key(i)}));
    }
  }
  std::string row = "{";
  for (int r = 0; r < 2; ++r) {
    if (r > 0) { row += ","; }
    append_sig_collision_root(row, r);
  }
  row += "}";
  auto const col   = col_from(same_rows(32, row));
  auto const input = cudf::strings_column_view{col};
  auto const out   = routed(input, paths, std::vector<char>(80, 1), gjo_scan_mode::sampled);
  for (int r = 0; r < 2; ++r) {
    int const base = r * 40;
    for (int idx : {0, 10, 15, 16, 31, 32, 39}) {
      auto const oracle = cudf_spark_jni::get_json_object(input, paths[base + idx]);
      CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*oracle, *out[base + idx]);
    }
  }
}

void verify_half_warp_bucket_parity()
{
  int device = 0, sms = 0;
  JNI_CUDA_TRY(cudaGetDevice(&device));
  JNI_CUDA_TRY(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
  int const n = std::max(64, sms * 32 + 32);
  multi_paths paths;
  paths.reserve(43);
  for (int i = 0; i < 3; ++i) {
    paths.push_back(named({"s", "s" + std::to_string(i)}));
  }
  for (int i = 0; i < 40; ++i) {
    paths.push_back(named({"w", make_k_padded_name(i)}));
  }
  auto const pad = std::string(150, 'p');
  auto const even_row =
    R"({"s":{"s0":"e0","s2":"e2","sx":"m"},"w":{"k0000":"e0","k0015":"e15","k0032":"e32","k9999":"m"},"pad":")" +
    pad + R"("})";
  auto const odd_row =
    R"({"s":{"s1":"o1","sx":"m"},"w":{"k0016":"o16","k0031":"o31","k0039":"o39","k9999":"m"},"pad":")" +
    pad + R"("})";
  std::vector<std::string> rows(n);
  for (int i = 0; i < n; ++i) {
    rows[i] = (i % 2 == 0) ? even_row : odd_row;
  }
  auto const col   = col_from(rows);
  auto const input = cudf::strings_column_view{col};
  auto const out =
    routed(input, paths, std::vector<char>(paths.size(), 1), gjo_scan_mode::sampled, -1, false, 2);
  for (int idx : {0, 1, 2, 3, 3 + 7, 3 + 15, 3 + 16, 3 + 31, 3 + 32, 3 + 39}) {
    auto const oracle = cudf_spark_jni::get_json_object(input, paths[idx]);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*oracle, *out[idx]);
  }
}

}  // namespace

TEST_F(GetJsonObjectTest, MergedRouteCooperativeBucketScanParity)
{
  // Partitioned-cap wide buckets (2x384 and 3x256, 768 paths): admitted on sampled scan with
  // exact parity on first, middle, last, absent, and extra same-length unmatched keys.
  for (auto const& [parents, per_parent] : std::array{std::pair{2, 384}, std::pair{3, 256}}) {
    verify_partitioned_cap_bucket_parity(parents, per_parent);
  }

  // 100% name_sig-collision bucket (40 keys sharing identical first 4 + last 4 bytes) under 2
  // roots: spans two 32-lane cooperative chunks and exercises full byte comparison on every lane.
  verify_sig_collision_bucket_parity();

  // R=2 (width=16) half-warp coverage: rows > sms * 32 triggers both group_base=0 (even rows) and
  // group_base=16 (odd rows) across both a small serial bucket (3) and a wide bucket (40, 3
  // chunks).
  verify_half_warp_bucket_parity();
}

// With the linked JDK default table, a root `true` continued by an identifier-part BMP code
// point is a bad record (null), while the same literal followed by a non-part code point parses
// and the tail is ignored after SUCCESS. U+00AA is inside the default 0x00AA-0x00AA range;
// U+00A0 (no-break space) sits in the 0x009F..0x00AA gap and is not an identifier part.
TEST_F(GetJsonObjectTest, RootKeywordContinuationFollowsLinkedIdentifierTable)
{
  auto const path = std::vector<instruction>{};

  // U+00AA encoded as UTF-8 (0xC2 0xAA) continues `true`: Jackson keeps reading and rejects.
  // The hex escapes are split literals so the escape's hex digits cannot absorb the next byte:
  // "\xc2\xaa" is two valid single-byte escapes, but a split is required before a literal hex
  // digit 0-9A-Fa-f, which an unterminated escape would otherwise consume.
  auto const continued =
    cudf::test::strings_column_wrapper({"true\xc2"
                                        "\xaa"});
  auto const continued_result =
    cudf_spark_jni::get_json_object(cudf::strings_column_view{continued}, path);
  auto const continued_expected = cudf::test::strings_column_wrapper({"true\xc2"
                                                                      "\xaa"},
                                                                     {false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(continued_expected, *continued_result);

  // U+00A0 encoded as UTF-8 (0xC2 0xA0) cannot continue an identifier: the document parses and
  // the trailing bytes are ignored.
  auto const terminated =
    cudf::test::strings_column_wrapper({"true\xc2"
                                        "\xa0"});
  auto const terminated_result =
    cudf_spark_jni::get_json_object(cudf::strings_column_view{terminated}, path);
  auto const terminated_expected = cudf::test::strings_column_wrapper({"true"});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(terminated_expected, *terminated_result);
}

// With a zeroed bitmap no code unit is an identifier part, so the parser's explicit ASCII branch
// alone decides continuation: a non-ASCII trailing byte is NOT a continuation, the document
// parses, and the trailing bytes are ignored after SUCCESS; the ASCII continuation "true_" is
// still rejected by that branch. Documents the mechanism the production path replaces: the
// JVM-provided table.
TEST_F(GetJsonObjectTest, RootKeywordAsciiContinuationNeedsNoTable)
{
  auto const path = std::vector<instruction>{};

  // Upload an all-zero bitmap for this test only, restoring the linked default on scope exit
  // so a failure here cannot leave later tests running against zeros.
  struct ZeroedBitmapGuard {
    ZeroedBitmapGuard() : default_bits(cudf_spark_jni::default_identifier_part_bits())
    {
      cudf_spark_jni::set_identifier_part_bits_for_test(
        std::span<uint8_t const>(zeroed.data(), zeroed.size()), cudf::get_default_stream());
    }
    ~ZeroedBitmapGuard()
    {
      cudf_spark_jni::set_identifier_part_bits_for_test(
        std::span<uint8_t const>(default_bits.data(), default_bits.size()),
        cudf::get_default_stream());
    }
    std::array<uint8_t, cudf_spark_jni::identifier_part_table_bytes> const zeroed{};
    std::array<uint8_t, cudf_spark_jni::identifier_part_table_bytes> const default_bits;
  } guard;

  // "_" is handled by the parser's explicit ASCII branch, not the table; with the bitmap
  // zeroed, "true_" is still rejected, proving the ASCII branch needs no table bytes.
  auto const ascii_continued = cudf::test::strings_column_wrapper({"true_"});
  auto const result =
    cudf_spark_jni::get_json_object(cudf::strings_column_view{ascii_continued}, path);
  auto const expected = cudf::test::strings_column_wrapper({"true_"}, {false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, *result);

  // U+00AA encoded as UTF-8 (0xC2 0xAA) no longer continues `true` with a zero bitmap: the
  // document parses as "true" and the trailing bytes are ignored.
  auto const non_ascii =
    cudf::test::strings_column_wrapper({"true\xc2"
                                        "\xaa"});
  auto const non_ascii_result =
    cudf_spark_jni::get_json_object(cudf::strings_column_view{non_ascii}, path);
  auto const non_ascii_expected = cudf::test::strings_column_wrapper({"true"});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(non_ascii_expected, *non_ascii_result);
}

// A truncated outer brace (the Java fixture built one `7D` short) must null every path with
// Spark, and the completed doc must produce the replaced outputs on every evaluator the batch
// can select: unpadded rows deny the sampled request (general evaluator) and padded rows admit
// it (merged walk), so the malformed key cannot poison sibling paths on either route.
TEST_F(GetJsonObjectTest, MalformedUtf8TruncatedBraceParityAndCompletedMergedWalk)
{
  // {"a":"a1","b":"b\xFF1","c":"c1","a\xFFb":{"d":"v\xFF"}} raw bytes.
  std::string const doc_hex =
    "7B2261223A226131222C2262223A2262FF31222C2263223A226331222C"
    "2261FF62223A7B2264223A2276FF227D";
  // Same doc completed with the outer closing brace.
  std::string const fixed_hex = doc_hex + "7D";
  auto const hex_col          = [](std::string const& hex) {
    std::string bytes;
    bytes.reserve(hex.size() / 2);
    for (std::size_t j = 0; j < hex.size(); j += 2) {
      bytes += static_cast<char>(std::stoi(hex.substr(j, 2), nullptr, 16));
    }
    return bytes;
  };
  auto const hex_rows = [&](std::string const& hex, int rows) {
    auto const body = hex_col(hex);
    std::vector<std::string_view> sv;
    sv.reserve(rows);
    for (int i = 0; i < rows; ++i) {
      sv.emplace_back(body.data(), body.size());
    }
    return cudf::test::strings_column_wrapper(sv.begin(), sv.end());
  };
  auto const expect_fused = [&](cudf::strings_column_view const& in,
                                std::array<std::string, 4> const& exp_hex,
                                std::vector<bool> const& valid) {
    multi_paths const ps{
      named({"a"}), named({"b"}), named({"c"}), named({std::string("a") + "\xEF\xBF\xBD" + "b"})};
    auto const out = run_fused(in, ps);
    for (int i = 0; i < 4; ++i) {
      auto const body = hex_col(exp_hex[i]);
      std::vector<std::string_view> sv(valid.size(), {body.data(), body.size()});
      CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
        cudf::test::strings_column_wrapper(sv.begin(), sv.end(), valid.begin()), *out[i]);
    }
  };

  // Truncated: the outer brace never closes, so every path nulls with Spark.
  expect_fused(cudf::strings_column_view{hex_rows(doc_hex, 64)},
               {"", "", "", ""},
               std::vector<bool>(64, false));

  // Completed but unpadded: five dense members deny the sampled request, so the general
  // evaluator runs; the malformed key must not poison the sibling paths.
  std::string const a_hex  = "6131";                      // a1
  std::string const b_hex  = "62EFBFBD31";                // b<U+FFFD>1
  std::string const c_hex  = "6331";                      // c1
  std::string const ff_hex = "7B2264223A2276EFBFBD227D";  // {"d":"v<U+FFFD>"}
  expect_fused(cudf::strings_column_view{hex_rows(fixed_hex, 64)},
               {a_hex, b_hex, c_hex, ff_hex},
               std::vector<bool>(64, true));

  // Completed and padded: a large member lifts the average so the sampled request admits
  // merged; the merged walk must agree per path with the general evaluator. The pad member
  // sits inside the outer object: the doc keeps its final closing brace and stays balanced.
  std::string padded_hex = fixed_hex.substr(0, fixed_hex.size() - 2);
  padded_hex += "2C22706164223A22";
  padded_hex.append(6000, '7');
  padded_hex += "227D227D";
  expect_fused(cudf::strings_column_view{hex_rows(padded_hex, 64)},
               {a_hex, b_hex, c_hex, ff_hex},
               std::vector<bool>(64, true));
}

TEST_F(GetJsonObjectTest, LastNonNullInvalidRowsSurviveShortBatches)
{
  // A two-path pass retries b alone, then a one-path tail processes c. Either pass
  // can invalidate the whole row, including fields produced in another pass.
  auto const strings = col_from({R"({"a":"\uD800","b":1,"c":2})",
                                 R"({"a":1,"b":2,"c":"\uDC00"})",
                                 R"({"a":3,"b":)" + quote_bomb(61) + R"(,"c":4})"});
  auto const tuple   = cudf_spark_jni::get_json_object_multiple_paths(
    cudf::strings_column_view{strings},
    {{named_path("a")}, {named_path("b")}, {named_path("c")}},
    -1,
    2,
    cudf_spark_jni::named_field_match_policy::LAST_NON_NULL);
  ASSERT_EQ(tuple.size(), 3u);
  auto const a = expected_column({"", "", "3"}, {false, false, true});
  auto const b = expected_column({"", "", quote_bomb(61, true)}, {false, false, true});
  auto const c = expected_column({"", "", "4"}, {false, false, true});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(a, *tuple[0]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(b, *tuple[1]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(c, *tuple[2]);
}

TEST_F(GetJsonObjectTest, LastNonNullEmptySlice)
{
  using namespace cudf_spark_jni;
  auto const rows  = col_from({R"({"a":"\uD800","b":1})"});
  auto const input = cudf::strings_column_view{cudf::slice(rows, {1, 1}).front()};
  multi_paths const paths{named({"a"}), named({"b"})};
  auto const tuple =
    get_json_object_multiple_paths(input, paths, -1, -1, named_field_match_policy::LAST_NON_NULL);
  ASSERT_EQ(tuple.size(), paths.size());
  for (auto const& col : tuple) {
    ASSERT_NE(col, nullptr);
    EXPECT_EQ(col->type().id(), cudf::type_id::STRING);
    EXPECT_EQ(col->size(), 0);
  }
}

TEST_F(GetJsonObjectTest, LastNonNullMissingSibling)
{
  using namespace cudf_spark_jni;
  using enum named_field_match_policy;
  auto const rows  = col_from({R"({"a":"drop","z":"\uD800"})", R"({"a":"keep","z":2})"});
  auto const input = cudf::strings_column_view{rows};
  // With budget 1, the last path invalidates a previously gathered value of "a".
  multi_paths const paths{named({"missing"}), named({"a"}), named({"z"})};
  auto const missing = expected_column({"", ""}, {false, false});
  auto const a       = expected_column({"", "keep"}, {false, true});
  auto const z       = expected_column({"", "2"}, {false, true});
  rmm::cuda_stream stream{rmm::cuda_stream::flags::non_blocking};
  cudf::get_default_stream().sync();
  for (auto const budget : {1, -1}) {
    SCOPED_TRACE(budget);
    auto const tuple =
      get_json_object_multiple_paths(input, paths, budget, -1, LAST_NON_NULL, stream);
    stream.synchronize();
    ASSERT_EQ(tuple.size(), paths.size());
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(missing, *tuple[0]);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(a, *tuple[1]);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(cudf::column_view{a}.child(0), tuple[1]->view().child(0));
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(z, *tuple[2]);
  }
}

TEST_F(GetJsonObjectTest, LastNonNullAlreadyNull)
{
  using namespace cudf_spark_jni;
  using enum named_field_match_policy;
  auto const clean    = col_from({"{}", R"({"a":1,"b":1})"});
  auto const bad      = col_from({R"({"a":"\uD800","a":2})", R"({"a":1,"b":1})"});
  auto const expected = expected_column({"", "1"}, {false, true});
  multi_paths paths{named({"a"})};
  for (int width : {1, 2}) {
    SCOPED_TRACE(width);
    if (width == 2) { paths.push_back(named({"b"})); }
    auto const extract = [&paths, &expected, this](cudf::strings_column_view input) {
      auto output      = rmm::mr::statistics_resource_adaptor{mr()};
      auto const tuple = get_json_object_multiple_paths(
        input, paths, -1, -1, LAST_NON_NULL, cudf::get_default_stream(), output);
      EXPECT_EQ(tuple.size(), paths.size());
      for (auto const& col : tuple) {
        CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, *col);
      }
      return output.get_bytes_counter().total;
    };
    auto const bytes  = extract(cudf::strings_column_view{clean});
    auto const actual = extract(cudf::strings_column_view{bad});
    // A single path needs no pass. Two already-null paths need only measurement masks.
    EXPECT_EQ(actual, bytes + (width == 1 ? 0 : 2 * cudf::bitmask_allocation_size_bytes(2)));
  }
}

TEST_F(GetJsonObjectTest, LastNonNullMixedEmptyAndNonEmpty)
{
  using namespace cudf_spark_jni;
  using enum named_field_match_policy;
  auto const rows = col_from(
    {R"({"a":"\uDC00","b":"","c":"discard"})", R"({"a":1,"b":"","c":"keep"})", R"({"b":""})"});
  auto const input = cudf::strings_column_view{rows};
  multi_paths const paths{named({"a"}), named({"b"}), named({"c"})};
  auto const tuple = get_json_object_multiple_paths(input, paths, -1, -1, LAST_NON_NULL);
  ASSERT_EQ(tuple.size(), 3u);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_column({"", "1", ""}, {false, true, false}), *tuple[0]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_column({"", "", ""}, {false, true, true}), *tuple[1]);
  auto const c = expected_column({"", "keep", ""}, {false, true, false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(c, *tuple[2]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(cudf::column_view{c}.child(0), tuple[2]->view().child(0));

  // All rebuilt columns have zero bytes when only the invalid row is selected.
  auto const one = cudf::strings_column_view{cudf::slice(rows, {0, 1}).front()};
  auto const nulls =
    get_json_object_multiple_paths(one, {paths[0], paths[2]}, 1, -1, LAST_NON_NULL);
  ASSERT_EQ(nulls.size(), 2u);
  for (auto const& col : nulls) {
    EXPECT_EQ(col->null_count(), 1);
    EXPECT_EQ(cudf::strings_column_view{*col}.chars_size(cudf::get_default_stream()), 0);
  }
}

TEST_F(GetJsonObjectTest, LastNonNullNarrowsOffsets)
{
  using namespace cudf_spark_jni;
  auto const rows  = col_from({R"({"a":"\uD800","b":"drop"})", R"({"a":1,"b":"keep"})"});
  auto const input = cudf::strings_column_view{rows};
  // Exercise both offset widths without a multi-gigabyte column, even on small-string builds.
  struct scoped_setting {
    char const* name;
    std::optional<std::string> saved;
    scoped_setting(char const* key, char const* value) : name(key)
    {
      if (auto const* old = std::getenv(name)) { saved = old; }
      EXPECT_EQ(setenv(name, value, 1), 0);
    }
    ~scoped_setting() { saved ? setenv(name, saved->c_str(), 1) : unsetenv(name); }
  };
  scoped_setting const enabled{"LIBCUDF_LARGE_STRINGS_ENABLED", "1"};
  scoped_setting const threshold{"LIBCUDF_LARGE_STRINGS_THRESHOLD", "8"};
  multi_paths const paths{named({"a"}), named({"b"})};
  auto const plain = get_json_object_multiple_paths(input, paths, -1, -1);
  EXPECT_EQ(plain.at(1)->view().child(0).type().id(), cudf::type_id::INT64);
  auto const tuple =
    get_json_object_multiple_paths(input, paths, -1, -1, named_field_match_policy::LAST_NON_NULL);
  EXPECT_EQ(tuple.at(1)->view().child(0).type().id(), cudf::type_id::INT32);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_column({"", "keep"}, {false, true}), *tuple[1]);
}

TEST_F(GetJsonObjectTest, LastNonNullSurrogateRetryAndAllocationFailures)
{
  using namespace cudf_spark_jni;
  using enum named_field_match_policy;
  auto rows   = same_rows(513, R"({"a":2,"b":1})");
  auto values = same_rows(513, "1");
  std::vector<bool> valid(rows.size(), true);
  for (auto i : {0, 31, 32, 255, 256, 257, 512}) {
    rows[i]  = R"({"a":"\uDC00","b":"discard"})";
    valid[i] = false;
  }
  rows[258]   = R"({"a":2,"b":)" + quote_bomb(61) + "}";
  values[258] = quote_bomb(61, true);
  ASSERT_GT(values[258].size(), rows[258].size());
  auto const strings = col_from(rows);
  auto const input   = cudf::strings_column_view{strings};
  auto const a       = expected_column(same_rows(513, "2"), valid);
  auto const b       = expected_column(values, valid);
  rmm::cuda_stream stream{rmm::cuda_stream::flags::non_blocking};
  cudf::get_default_stream().sync();
  auto upstream           = mr();
  std::size_t allocations = 0, fail_at = 0;
  rmm::mr::callback_memory_resource checked{
    [&stream, &allocations, &fail_at, &upstream](
      cuda::stream_ref s, auto bytes, auto alignment, auto) {
      EXPECT_EQ(s.get(), stream.value());
      if (++allocations == fail_at) { throw std::bad_alloc{}; }
      return upstream.allocate(s, bytes, alignment);
    },
    [&upstream](cuda::stream_ref s, auto ptr, auto bytes, auto alignment, auto) {
      upstream.deallocate(s, ptr, bytes, alignment);
    }};
  multi_paths const paths{named({"a"}), named({"b"})};
  auto output = rmm::mr::statistics_resource_adaptor{checked};
  for (auto const budget : {1, -1}) {
    SCOPED_TRACE(budget);
    allocations        = 0;
    auto const extract = [&input, &paths, budget, &stream, &output] {
      return get_json_object_multiple_paths(
        input, paths, budget, -1, LAST_NON_NULL, stream, output);
    };
    {
      auto const tuple = extract();
      stream.synchronize();
      EXPECT_EQ(output.get_bytes_counter().value, tuple[0]->alloc_size() + tuple[1]->alloc_size());
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(a, *tuple[0]);
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(b, *tuple[1]);
    }
    for (fail_at = allocations; fail_at > 0; --fail_at) {
      SCOPED_TRACE(fail_at);
      allocations = 0;
      EXPECT_THROW(extract(), std::bad_alloc);
      stream.synchronize();
      EXPECT_EQ(output.get_bytes_counter().value, 0);
    }
  }
}

TEST_F(GetJsonObjectTest, StringPaths)
{
  using namespace cudf_spark_jni;
  cudf::test::strings_column_wrapper const rows{
    "{}", R"({"a":"first","a":"second"})", R"({"a?b":1})"};
  auto const input = cudf::strings_column_view{cudf::slice(rows, {1, 3}).front()};
  auto const first = expected_column({"first", ""}, {true, false});
  auto const nulls = expected_column({"", ""}, {false, false});
  rmm::cuda_stream stream{rmm::cuda_stream::flags::non_blocking};
  // The padded second row keeps retry scratch larger than the serialized output.
  auto const bomb        = col_from({quote_bomb(61), "  {}"});
  auto upstream          = mr();
  std::size_t fail_bytes = 0;
  rmm::mr::callback_memory_resource checked{
    [&stream, &fail_bytes, &upstream](cuda::stream_ref s, auto bytes, auto alignment, auto) {
      EXPECT_EQ(s.get(), stream.value());
      if (bytes == fail_bytes) { throw std::bad_alloc{}; }
      return upstream.allocate(s, bytes, alignment);
    },
    [&upstream](cuda::stream_ref s, auto ptr, auto bytes, auto alignment, auto) {
      upstream.deallocate(s, ptr, bytes, alignment);
    }};
  auto output_mr = rmm::mr::statistics_resource_adaptor{checked};
  cudf::get_default_stream().sync();
  {
    auto temp    = rmm::mr::statistics_resource_adaptor{upstream};
    auto current = cudf::test::scoped_current_device_resource{temp};
    cudf::strings_column_view const empty{cudf::slice(rows, {1, 1}).front()};
    auto col = get_json_object_from_path(empty, "$[", stream, output_mr);
    EXPECT_EQ(col->type().id(), cudf::type_id::STRING);
    EXPECT_EQ(col->size(), 0);
    EXPECT_EQ(output_mr.get_bytes_counter().total, 0);
    col = get_json_object_from_path(input, "$[", stream, output_mr);
    EXPECT_EQ(temp.get_bytes_counter().total, 0);
    EXPECT_EQ(output_mr.get_bytes_counter().total, col->alloc_size());
  }
  std::string_view const quoted = R"($['a?b'])";
  auto const hit                = expected_column({"", "1"}, {false, true});
  std::array<std::string_view, 5> const paths{"$[", "$.a", "$.*", quoted, "$"};
  std::array<cudf::column_view, 5> const expected{nulls, first, nulls, hit, input.parent()};
  auto results = get_json_object_from_paths(input, paths, -1, 2, stream, output_mr);
  ASSERT_EQ(results.size(), paths.size());
  std::size_t bytes = 0;
  for (std::size_t i = 0; i < paths.size(); ++i) {
    auto const before = output_mr.get_bytes_counter().value;
    auto col          = get_json_object_from_path(input, paths[i], stream, output_mr);
    stream.synchronize();
    EXPECT_EQ(output_mr.get_bytes_counter().value - before, col->alloc_size());
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected[i], *col);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected[i], *results[i]);
    bytes += results[i]->alloc_size();
  }
  EXPECT_EQ(output_mr.get_bytes_counter().value, bytes);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(cudf::column_view{nulls}.child(0), results[0]->view().child(0));
  auto denied = get_json_object_from_path(input, quoted, stream, upstream, false);
  auto batch  = get_json_object_from_paths(input, paths, -1, 2, stream, upstream, false);
  stream.synchronize();
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(nulls, *denied);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(nulls, *batch.at(3));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*get_json_object(input, {}), *results.back());
  results.clear();
  // Width-one flags, retry offsets, expanded root scratch, then $.a in the next batch.
  for (std::size_t bytes :
       std::array<std::size_t, 4>{2, 3 * sizeof(int64_t), quote_bomb(61, true).size() + 4, 61}) {
    auto current = cudf::test::scoped_current_device_resource{output_mr};
    fail_bytes   = bytes;
    EXPECT_THROW(
      get_json_object_from_paths(cudf::strings_column_view{bomb}, paths, 1, -1, stream, output_mr),
      std::bad_alloc);
    stream.synchronize();
    EXPECT_EQ(output_mr.get_bytes_counter().value, 0);
  }
  std::string_view const deep = "$.a.a.a.a.a.a.a.a.a.a.a.a.a.a.a.a.a";
  EXPECT_THROW(get_json_object_from_path(input, deep), std::invalid_argument);
  std::array<std::string_view, 2> const invalid{"$.a", deep};
  EXPECT_THROW(get_json_object_from_paths(input, invalid), std::invalid_argument);
  EXPECT_TRUE(get_json_object_from_paths(input, {}).empty());
  auto const v = input.parent();
  cudf::strings_column_view const shifted{
    {v.type(), v.size(), v.head(), nullptr, 0, 0, cudf::slice(input.offsets(), {1, 4})}};
  EXPECT_THROW(get_json_object_from_path(shifted, "$.a"), cudf::logic_error);
}

TEST_F(GetJsonObjectTest, FloatNormalization)
{
  auto const result = run(
    {"-0.0", "5e-324", "1.25E+2", "-1e309", "1e9999999999", "12345678900000000000.0", "3.5e-1000"},
    {});
  auto const expected = col_from(
    {"-0.0", "4.9E-324", "125.0", R"("-Infinity")", R"("Infinity")", "1.23456789E19", "0.0"});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, *result);
}
