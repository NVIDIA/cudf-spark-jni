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
#include "json_utils.hpp"

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_wrapper.hpp>

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/copying.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/structs/structs_column_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/error.hpp>

#include <rmm/device_buffer.hpp>

#include <algorithm>
#include <cstddef>
#include <format>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

struct FromJsonTest : public cudf::test::BaseFixture {};

TEST_F(FromJsonTest, ConvertFromStringsPreservesSlicedIntegerNulls)
{
  for (cudf::size_type const offset : {1, 33}) {
    SCOPED_TRACE(offset);
    auto values = std::vector<std::string>(offset, "outside-before");
    values.insert(values.end(), {"1", "3.5", "4e2", "7", "-2", "outside-after"});
    auto const strings = cudf::test::strings_column_wrapper(values.begin(), values.end()).release();
    auto valids        = std::vector<bool>(values.size(), true);
    valids[offset + 3] = false;
    auto [null_mask, null_count] = cudf::bools_to_mask(
      cudf::test::fixed_width_column_wrapper<bool>(valids.begin(), valids.end()));
    strings->set_null_mask(std::move(*null_mask), null_count);

    auto const sliced = cudf::slice(strings->view(), {offset, offset + 5})[0];
    auto const result =
      cudf_spark_jni::convert_from_strings(cudf::strings_column_view{sliced},
                                           {0},
                                           {static_cast<int>(cudf::type_id::INT32)},
                                           {0},
                                           {0},
                                           true,
                                           true,
                                           {});
    auto const expected =
      cudf::test::fixed_width_column_wrapper<int32_t>({1, 0, 0, 0, -2}, {1, 0, 0, 0, 1});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }
}

TEST_F(FromJsonTest, ConvertFromStringsPreservesSlicedDecimalNulls)
{
  // These native cases exercise ASCII decimals. Java regressions supply the active JVM's full
  // Unicode digit table for Unicode input coverage.
  static auto const ascii_digit_values = [] {
    auto values = std::vector<int8_t>(1 << 16, -1);
    for (int digit = 0; digit < 10; ++digit) {
      values['0' + digit] = static_cast<int8_t>(digit);
    }
    return values;
  }();
  for (bool const quoted : {false, true}) {
    SCOPED_TRACE(quoted);
    auto const strings =
      cudf::test::strings_column_wrapper{"outside-before",
                                         quoted ? "\"0E2147483647\"" : "0E2147483647",
                                         quoted ? "\"7\"" : "7",
                                         quoted ? "\"0.0E57\"" : "0.0E57",
                                         quoted ? "\"2\"" : "2",
                                         "outside-after"}
        .release();
    auto const valids            = std::vector<bool>{false, true, false, false, true, true};
    auto [null_mask, null_count] = cudf::test::detail::make_null_mask(valids.begin(), valids.end());
    strings->set_null_mask(std::move(null_mask), null_count);

    auto const sliced = cudf::slice(strings->view(), {1, 5})[0];
    auto const result =
      cudf_spark_jni::convert_from_strings(cudf::strings_column_view{sliced},
                                           {0},
                                           {static_cast<int>(cudf::type_id::DECIMAL64)},
                                           {0},
                                           {10},
                                           true,
                                           true,
                                           ascii_digit_values);
    auto const expected = cudf::test::fixed_point_column_wrapper<int64_t>(
      {0, 0, 0, 2}, {1, 0, 0, 1}, numeric::scale_type{0});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }
}

TEST_F(FromJsonTest, ConvertFromStringsSupportsSlicedPrimitiveTypes)
{
  {
    auto const strings =
      cudf::test::strings_column_wrapper{"outside-before", "true", "false", "outside-after"};
    auto const sliced = cudf::slice(strings, {1, 3})[0];
    auto const result =
      cudf_spark_jni::convert_from_strings(cudf::strings_column_view{sliced},
                                           {0},
                                           {static_cast<int>(cudf::type_id::BOOL8)},
                                           {0},
                                           {0},
                                           true,
                                           true,
                                           {});
    auto const expected = cudf::test::fixed_width_column_wrapper<bool>{true, false};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }

  {
    auto const strings =
      cudf::test::strings_column_wrapper{"outside-before", "1", "-2", "outside-after"};
    auto const sliced = cudf::slice(strings, {1, 3})[0];
    auto const result =
      cudf_spark_jni::convert_from_strings(cudf::strings_column_view{sliced},
                                           {0},
                                           {static_cast<int>(cudf::type_id::INT32)},
                                           {0},
                                           {0},
                                           true,
                                           true,
                                           {});
    auto const expected = cudf::test::fixed_width_column_wrapper<int32_t>({1, -2}, {1, 1});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }

  {
    auto const strings =
      cudf::test::strings_column_wrapper{"outside-before", "1.5", "-2.25", "outside-after"};
    auto const sliced = cudf::slice(strings, {1, 3})[0];
    auto const result =
      cudf_spark_jni::convert_from_strings(cudf::strings_column_view{sliced},
                                           {0},
                                           {static_cast<int>(cudf::type_id::FLOAT64)},
                                           {0},
                                           {0},
                                           true,
                                           true,
                                           {});
    auto const expected = cudf::test::fixed_width_column_wrapper<double>({1.5, -2.25}, {1, 1});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }

  {
    auto const strings =
      cudf::test::strings_column_wrapper{"outside-before", "\"alpha\"", "beta", "outside-after"};
    auto const sliced = cudf::slice(strings, {1, 3})[0];
    auto const result =
      cudf_spark_jni::convert_from_strings(cudf::strings_column_view{sliced},
                                           {0},
                                           {static_cast<int>(cudf::type_id::STRING)},
                                           {0},
                                           {0},
                                           true,
                                           true,
                                           {});
    auto const expected = cudf::test::strings_column_wrapper{"alpha", "beta"};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }
}

namespace {

// One (key, value) entry of a raw-map row, in the exact textual content the raw-map engine emits.
// A string value (or key) is stored WITHOUT surrounding quotes and JSON-unescaped; a non-string
// scalar carries its Spark-rendered text, while a nested object or array is re-serialized compactly
// (see the RawMapOpt_* contract block below). A `std::nullopt` value models a SQL NULL value slot:
// a JSON `null` value keeps the pair but nulls the corresponding entry of the values child.
using kv = std::pair<std::string, std::optional<std::string>>;

// Build the expected `LIST<STRUCT<STRING,STRING>>` raw-map column directly from host data.
//
// `rows[r]` is the ordered list of (key, value) pairs that row `r` must contain (already in the
// exact byte content the engine emits). `row_valid[r] == false` makes row `r` a NULL list row (its
// pairs, if any, are ignored and contribute nothing to the children). The keys child and values
// child are flat STRING columns concatenated in row-major order; a `std::nullopt` value makes its
// values-child entry null (the pair itself is kept). The structs child wraps them; the list
// offsets are the running per-row pair counts of the valid rows; the row null mask comes from
// `row_valid`.
std::unique_ptr<cudf::column> make_expected_raw_map(std::vector<std::vector<kv>> const& rows,
                                                    std::vector<bool> const& row_valid)
{
  JNI_EXPECTS(rows.size() == row_valid.size(),
              "make_expected_raw_map: rows and row_valid size mismatch");

  auto const num_rows = rows.size();

  std::vector<std::string> flat_keys;
  std::vector<std::string> flat_values;  // Content (empty placeholder for a NULL value).
  std::vector<bool> flat_value_valid;    // SQL-NULL value slots (a JSON `null` value) are false.
  std::vector<cudf::size_type> offsets{0};
  offsets.reserve(num_rows + 1);

  cudf::size_type running = 0;
  for (std::size_t r = 0; r < num_rows; ++r) {
    // A null row contributes no children entries (the list slot is masked out).
    if (row_valid[r]) {
      for (auto const& [k, v] : rows[r]) {
        flat_keys.push_back(k);
        flat_values.push_back(v.value_or(""));
        flat_value_valid.push_back(v.has_value());
        ++running;
      }
    }
    offsets.push_back(running);
  }

  auto keys_child = cudf::test::strings_column_wrapper(flat_keys.begin(), flat_keys.end());

  bool const any_value_null = std::any_of(
    flat_value_valid.begin(), flat_value_valid.end(), [](bool value) { return !value; });
  auto values_child =
    any_value_null ? cudf::test::strings_column_wrapper(
                       flat_values.begin(), flat_values.end(), flat_value_valid.begin())
                   : cudf::test::strings_column_wrapper(flat_values.begin(), flat_values.end());

  auto structs_child = cudf::test::structs_column_wrapper{{keys_child, values_child}}.release();

  auto offsets_col =
    cudf::test::fixed_width_column_wrapper<cudf::size_type>(offsets.begin(), offsets.end())
      .release();

  auto [null_mask, null_count] = cudf::bools_to_mask(
    cudf::test::fixed_width_column_wrapper<bool>(row_valid.begin(), row_valid.end()));

  return cudf::make_lists_column(static_cast<cudf::size_type>(num_rows),
                                 std::move(offsets_col),
                                 std::move(structs_child),
                                 null_count,
                                 null_count > 0
                                   ? std::move(*null_mask)
                                   : cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
}

// Convenience: every row valid.
std::vector<bool> all_valid(std::size_t n) { return std::vector<bool>(n, true); }

// Returns the delimiter `concat_json` picks for `input`; used to pin delimiter selection.
char selected_delimiter(std::string const& input)
{
  auto const input_col = cudf::test::strings_column_wrapper{input};
  auto const result    = cudf_spark_jni::concat_json(cudf::strings_column_view{input_col});
  return std::get<1>(result);
}

char selected_delimiter(std::vector<std::string> const& input, bool nullify_invalid_rows)
{
  auto const input_col = cudf::test::strings_column_wrapper{input.begin(), input.end()};
  auto const result =
    cudf_spark_jni::concat_json(cudf::strings_column_view{input_col}, nullify_invalid_rows);
  return std::get<1>(result);
}

// Default leniency options shared by all calls and the single source of truth for the defaults.
// Individual tests override only the field a case exercises (designated initializers below).
constexpr cudf_spark_jni::json_parse_options default_options{
  .normalize_single_quotes  = false,
  .allow_leading_zeros      = true,
  .allow_nonnumeric_numbers = true,
  .allow_unquoted_control   = false,
};

// Thin wrapper to invoke the `Map[String,String]` engine-under-test with the shared default flags.
std::unique_ptr<cudf::column> raw_map(cudf::strings_column_view const& input)
{
  return cudf_spark_jni::from_json_to_raw_map(input, default_options);
}

// Thin wrapper to invoke the `Map[String,Array[String]]` engine-under-test with the shared flags.
std::unique_ptr<cudf::column> raw_map_array(cudf::strings_column_view const& input)
{
  return cudf_spark_jni::from_json_to_raw_map_array_values(input, default_options);
}

}  // namespace

TEST_F(FromJsonTest, ConcatJsonDelimiter_PrefersLineFeedWithEmbeddedNul)
{
  auto input = std::string{R"({"v":"a)"};
  input.push_back('\0');
  input.append(R"(b"})");

  EXPECT_EQ(selected_delimiter(input), '\n');
}

TEST_F(FromJsonTest, ConcatJsonDelimiter_SkipsPresentPrintable)
{
  auto const input = std::string{"{\n!}"};

  EXPECT_EQ(selected_delimiter(input), '#');
}

TEST_F(FromJsonTest, ConcatJsonDelimiter_CountsDelAndSkipsNulFallback)
{
  auto input = std::string{"{\n"};
  for (int byte = 0x20; byte <= 0x7f; ++byte) {
    input.push_back(static_cast<char>(byte));
  }

  EXPECT_EQ(selected_delimiter(input), '\x01');
}

TEST_F(FromJsonTest, ConcatJsonDelimiter_PrefersDelBeforeC0Fallback)
{
  // '\n' plus every printable 0x20..0x7e are present, but DEL (0x7f) is absent. DEL is preferred
  // over the C0 control-byte fallback, so it must be selected instead of dropping to 0x01.
  auto input = std::string{"{\n"};
  for (int byte = 0x20; byte <= 0x7e; ++byte) {
    input.push_back(static_cast<char>(byte));
  }

  EXPECT_EQ(selected_delimiter(input), '\x7f');
}

TEST_F(FromJsonTest, ConcatJsonDelimiter_UsesLastC0Fallback)
{
  auto input = std::string{"{"};
  for (int byte = 0x01; byte <= 0x1e; ++byte) {
    input.push_back(static_cast<char>(byte));
  }
  for (int byte = 0x21; byte <= 0x7f; ++byte) {
    input.push_back(static_cast<char>(byte));
  }

  EXPECT_EQ(selected_delimiter(input), '\x1f');
}

TEST_F(FromJsonTest, ConcatJsonDelimiter_IgnoresInvalidRowsWhenExhausted)
{
  auto invalid_row = std::string{"not-json"};
  for (int byte = 0; byte <= 0x7f; ++byte) {
    invalid_row.push_back(static_cast<char>(byte));
  }

  std::vector<std::string> rows{R"({"k":"v"})", std::move(invalid_row)};
  EXPECT_EQ(selected_delimiter(rows, /*nullify_invalid_rows=*/true), '\n');
}

TEST_F(FromJsonTest, ConcatJsonDelimiter_ThrowsWhenAsciiExhausted)
{
  auto input = std::string{"{"};
  for (int byte = 0; byte <= 0x7f; ++byte) {
    input.push_back(static_cast<char>(byte));
  }

  EXPECT_THROW(selected_delimiter(input), std::logic_error);
}

TEST_F(FromJsonTest, RawMapOpt_UnquotedControlCharactersStrict)
{
  std::vector<std::string> rows{R"({"str":"value"})",
                                "{\"str\":\t\"value\"}",
                                "{\"str\":\"val\001ue\"}",
                                "{\"str\":\"val\002ue\"}",
                                "{\"str\":\"v\003alue\"}",
                                "{\"str\":\"value\",\"other\":\"in\001fo\"}"};
  auto const input_col = cudf::test::strings_column_wrapper{rows.begin(), rows.end()};
  auto const input     = cudf::strings_column_view{input_col};

  auto const expected =
    make_expected_raw_map({{{"str", "value"}}, {{"str", "value"}}, {}, {}, {}, {}},
                          {true, true, false, false, false, false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// ===========================================================================
// RawMapOpt_* : pin the exact LIST<STRUCT<STRING,STRING>> output of `from_json_to_raw_map`.
// Value semantics match Spark's `from_json` StringType conversion (Jackson):
//   * String VALUES/KEYS are emitted WITHOUT surrounding quotes and JSON-UNESCAPED (`\"` -> `"`,
//     `\uXXXX` -> UTF-8, ...); escape-free strings are byte-identical to the raw extraction.
//   * Numbers are re-rendered: floats via Java `Double.toString`; integer leading zeros and `-0`
//     are stripped; `NaN`/`Infinity` spellings become their QUOTED canonical forms.
//   * A nested object/array value is re-serialized compactly (whitespace dropped, inner strings
//     re-escaped, inner numbers re-rendered); a nested `null` stays the literal `null`.
//   * A JSON `null` VALUE keeps the pair but nulls the values-child entry (SQL NULL).
//   * `true`/`false` and already-canonical scalars are byte-identical to the input.
//   * A populated object yields a non-null list of its (key, value) pairs in INPUT TEXTUAL order;
//     a duplicate key is emitted once PER OCCURRENCE (no collapsing).
//   * An empty object `{}` yields an EMPTY, NON-NULL list row.
//   * A true-null / empty / whitespace-only / invalid row yields a NULL list row.
//   * A value that is a number past the JSON parser's digit cap (`json_parser.cuh`'s
//     `max_num_len`, counting digits only, after leading zeros) is a Spark BAD RECORD: the WHOLE
//     row is nullified, integers and floats alike, even when its other pairs are fine.
// ===========================================================================

// Single key, single row.
TEST_F(FromJsonTest, RawMapOpt_SingleKeySingleRow)
{
  auto const input_col = cudf::test::strings_column_wrapper{R"({"k":"v"})"};
  auto const input     = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map({{{"k", "v"}}}, all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// Many keys (8, 32, 64), pure-ASCII string values, consistent key order across rows.
TEST_F(FromJsonTest, RawMapOpt_ManyKeys)
{
  for (int const num_keys : {8, 32, 64}) {
    SCOPED_TRACE(std::format("num_keys={}", num_keys));
    constexpr int num_rows = 3;
    std::vector<std::string> input_rows;
    std::vector<std::vector<kv>> expected_rows;
    input_rows.reserve(num_rows);
    expected_rows.reserve(num_rows);

    for (int r = 0; r < num_rows; ++r) {
      std::string obj = "{";
      std::vector<kv> pairs;
      pairs.reserve(static_cast<std::size_t>(num_keys));
      for (int k = 0; k < num_keys; ++k) {
        auto const key = std::format("k{}", k);
        auto const val = std::format("v{}_{}", r, k);
        if (k > 0) { obj += ","; }
        obj += std::format(R"("{}":"{}")", key, val);
        pairs.emplace_back(key, val);
      }
      obj += "}";
      input_rows.push_back(std::move(obj));
      expected_rows.push_back(std::move(pairs));
    }

    auto const input_col = cudf::test::strings_column_wrapper(input_rows.begin(), input_rows.end());
    auto const input     = cudf::strings_column_view{input_col};

    auto const expected = make_expected_raw_map(expected_rows, all_valid(num_rows));
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
  }
}

// Empty-string values `{"k":""}` -> empty (not null) string value.
TEST_F(FromJsonTest, RawMapOpt_EmptyStringValues)
{
  auto const input_col = cudf::test::strings_column_wrapper{R"({"k":""})", R"({"a":"","b":"x"})"};
  auto const input     = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map({{{"k", ""}}, {{"a", ""}, {"b", "x"}}}, all_valid(2));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// Structural characters inside a quoted string value survive verbatim (only outer quotes stripped).
TEST_F(FromJsonTest, RawMapOpt_StructuralCharValues)
{
  auto const input_col = cudf::test::strings_column_wrapper{
    R"({"a":"{}","b":"[]","c":",:"})", R"({"d":"{}[], <=semantic-symbols-string"})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map(
    {{{"a", "{}"}, {"b", "[]"}, {"c", ",:"}}, {{"d", "{}[], <=semantic-symbols-string"}}},
    all_valid(2));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// UTF-8 / emoji in keys and values pass through verbatim; `704` is the unquoted literal text "704".
TEST_F(FromJsonTest, RawMapOpt_Utf8AndEmoji)
{
  auto const input_col = cudf::test::strings_column_wrapper{
    "{\"Zipcóde\":704,\"ZípCodeTypé\":\"\U00029E3D\",\"City\":\"\U0001F3F3\"}"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map(
    {{{"Zipcóde", "704"}, {"ZípCodeTypé", "\U00029E3D"}, {"City", "\U0001F3F3"}}}, all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// Long values (> 1KB), exercising the chars-buffer sizing / offsets path.
TEST_F(FromJsonTest, RawMapOpt_LongValues)
{
  std::string const long_a(1500, 'A');
  std::string const long_b(2048, 'B');
  auto const input_col = cudf::test::strings_column_wrapper{
    "{\"k\":\"" + long_a + "\"}", "{\"k\":\"" + long_b + "\",\"s\":\"tail\"}", R"({"k":"short"})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map(
    {{{"k", long_a}}, {{"k", long_b}, {"s", "tail"}}, {{"k", "short"}}}, all_valid(3));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// Heterogeneous per-row key sets: each row emits its own keys in textual order.
TEST_F(FromJsonTest, RawMapOpt_HeterogeneousKeySets)
{
  auto const input_col =
    cudf::test::strings_column_wrapper{R"({"k1":"a","k2":"b"})", R"({"k2":"c","k3":"d"})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected =
    make_expected_raw_map({{{"k1", "a"}, {"k2", "b"}}, {{"k2", "c"}, {"k3", "d"}}}, all_valid(2));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// True-null input rows yield a NULL list row; surrounding populated rows are unaffected.
TEST_F(FromJsonTest, RawMapOpt_NullInputRows)
{
  auto const input_col = cudf::test::strings_column_wrapper(
    {R"({"k":"a"})", R"(unused)", R"({"k":"c"})"}, {true, false, true});
  auto const input = cudf::strings_column_view{input_col};

  auto const expected =
    make_expected_raw_map({{{"k", "a"}}, {}, {{"k", "c"}}}, {true, false, true});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// Empty object `{}` between populated rows -> EMPTY, NON-NULL list row.
TEST_F(FromJsonTest, RawMapOpt_EmptyObjectRow)
{
  auto const input_col =
    cudf::test::strings_column_wrapper{R"({"a":"1","b":"2"})", R"({})", R"({"c":"3"})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected =
    make_expected_raw_map({{{"a", "1"}, {"b", "2"}}, {}, {{"c", "3"}}}, {true, true, true});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// ---------------------------------------------------------------------------
// Edge-case tests: each pins the exact output. The shape helper below is retained for the large
// stress test, where building a 50k-row expected column would dominate the test.
// ---------------------------------------------------------------------------

namespace {

// Assert the column is LIST<STRUCT<STRING,STRING>> with `num_rows` rows. Uses fatal `ASSERT_*`, so
// a mismatch returns from this function (guarding the subsequent child inspection); wrap calls in
// `ASSERT_NO_FATAL_FAILURE(...)` so the caller stops too.
void expect_raw_map_shape(cudf::column_view const& col, cudf::size_type num_rows)
{
  ASSERT_EQ(col.type().id(), cudf::type_id::LIST);
  ASSERT_EQ(col.size(), num_rows);

  auto const lcv          = cudf::lists_column_view{col};
  auto const structs_view = lcv.child();
  ASSERT_EQ(structs_view.type().id(), cudf::type_id::STRUCT);
  ASSERT_EQ(structs_view.num_children(), 2);

  auto const scv = cudf::structs_column_view{structs_view};
  EXPECT_EQ(scv.child(0).type().id(), cudf::type_id::STRING);
  EXPECT_EQ(scv.child(1).type().id(), cudf::type_id::STRING);
}

}  // namespace

// JSON `null` literal value `{"k":null}` -- the pair is KEPT and its values-child entry is SQL
// NULL, matching Spark (JacksonParser's map conversion nulls the value slot). The whole row stays
// valid, and sibling pairs of the same row are unaffected.
TEST_F(FromJsonTest, RawMapOpt_Char_NullLiteralValue)
{
  auto const input_col = cudf::test::strings_column_wrapper{
    R"({"a":"x"})", R"({"k":null})", R"({"b":"y"})", R"({"c":null,"d":"z"})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map(
    {{{"a", "x"}}, {{"k", std::nullopt}}, {{"b", "y"}}, {{"c", std::nullopt}, {"d", "z"}}},
    all_valid(4));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// Escaped quote `\"` and escaped backslash `\\` inside a quoted string value are JSON-unescaped,
// matching Spark's `getText` conversion of string values.
TEST_F(FromJsonTest, RawMapOpt_Char_EscapedValues)
{
  auto const input_col = cudf::test::strings_column_wrapper{R"({"d":"x\"y","e":"p\\q"})"};
  auto const input     = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map({{{"d", R"(x"y)"}, {"e", R"(p\q)"}}}, all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// Every simple JSON escape inside string values is unescaped: \n \t \r \b \f \/ \" \\ .
TEST_F(FromJsonTest, RawMapOpt_Render_StringEscapes)
{
  auto const input_col = cudf::test::strings_column_wrapper{
    R"({"a":"l1\nl2","b":"t\tb","c":"cr\rx","d":"bs\bx","e":"ff\fx",)"
    R"("f":"sl\/x","g":"q\"r","h":"p\\q"})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map({{{"a", "l1\nl2"},
                                                {"b", "t\tb"},
                                                {"c", "cr\rx"},
                                                {"d", "bs\bx"},
                                                {"e", "ff\fx"},
                                                {"f", "sl/x"},
                                                {"g", R"(q"r)"},
                                                {"h", R"(p\q)"}}},
                                              all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// \uXXXX escapes decode to UTF-8, including a surrogate pair (U+1F600) and mixed-case hex digits.
TEST_F(FromJsonTest, RawMapOpt_Render_UnicodeEscapes)
{
  auto const input_col =
    cudf::test::strings_column_wrapper{R"({"u":"\u4e2d\u56FD","v":"A\u00e9B","w":"\ud83d\uDE00"})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected =
    make_expected_raw_map({{{"u", "中国"}, {"v", "AéB"}, {"w", "\U0001F600"}}}, all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// Keys are unescaped too: an escaped key renders like an escaped string value. The first value
// also carries an escape, so BOTH the keys gate and the values gate of the same conversion open
// -- the two are computed in one fused pass, and this is the only test that drives both.
TEST_F(FromJsonTest, RawMapOpt_Render_KeyEscapes)
{
  auto const input_col =
    cudf::test::strings_column_wrapper{R"({"k\u00e9y":"v\tz","a\tb":"w","q\"r":"x"})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected =
    make_expected_raw_map({{{"kéy", "v\tz"}, {"a\tb", "w"}, {"q\"r", "x"}}}, all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// Float values re-render via Java `Double.toString` semantics (exact Java parse bits: the bignum
// float parse is correctly rounded, so adversarial long mantissas render byte-identically too).
TEST_F(FromJsonTest, RawMapOpt_Render_FloatCanonical)
{
  auto const input_col = cudf::test::strings_column_wrapper{
    R"({"a":1.00000,"b":1e2,"c":351.980,"d":1E308,"e":0.0003,"f":0.003})",
    R"({"g":12345678900000000000.0,"h":-2.5,"i":-0.5,"j":-0.0})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected =
    make_expected_raw_map({{{"a", "1.0"},
                            {"b", "100.0"},
                            {"c", "351.98"},
                            {"d", "1.0E308"},
                            {"e", "3.0E-4"},
                            {"f", "0.003"}},
                           {{"g", "1.23456789E19"}, {"h", "-2.5"}, {"i", "-0.5"}, {"j", "-0.0"}}},
                          all_valid(2));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// Float overflow/underflow: out-of-range magnitudes parse to +/-Infinity (rendered QUOTED) or
// +/-0.0, matching Java `Double.parseDouble` + `Double.toString`.
TEST_F(FromJsonTest, RawMapOpt_Render_FloatOverflow)
{
  auto const input_col =
    cudf::test::strings_column_wrapper{R"({"a":1e309,"b":-1e309,"c":1e-999,"d":-1e-999})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map(
    {{{"a", R"("Infinity")"}, {"b", R"("-Infinity")"}, {"c", "0.0"}, {"d", "-0.0"}}}, all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// Extreme decimal exponents: lexemes far outside double range (|dec exp| beyond ~1544 for a
// 1-digit mantissa) previously ran a doomed multi-thousand-iteration bignum loop that overran the
// 56-limb buffer (device abort / OOB write). They must now short-circuit to the same result Java
// produces: +/-Infinity (QUOTED, with the closing quote -- the V3 engine's specials path dropped
// it) or +/-0.0. Row 2's near-cap mantissas stay within the digit cap but overflow the bignum
// product, so the bit-capacity gate resolves them to Infinity before the multiply runs; row 3's
// 1e1543/1e-1518 sit just INSIDE the exponent gate and pin that it does not swallow reachable
// values.
TEST_F(FromJsonTest, RawMapOpt_Render_FloatExtremeExponents)
{
  // Mantissa + exponent digits together sit exactly at the cap (1000); one more digit anywhere
  // makes the classifier reject the token, which nullifies the whole row (pinned by the digit-cap
  // boundary tests below). Row 2 here is the deepest mantissa that still renders.
  auto const deep_mantissa = std::string{"9."} + std::string(994, '7');
  auto const input_col     = cudf::test::strings_column_wrapper{
    R"({"a":1e1544,"b":1e9999,"c":1e99999,"d":-1e9999,"e":1e-1519,"f":1e-9999,"g":-1e-99999})",
    "{\"h\":" + deep_mantissa + "e115,\"i\":" + deep_mantissa + "e9999,\"j\":" + deep_mantissa +
      "e-9999}",
    R"({"k":1e1543,"l":1e-1518})"};
  auto const input = cudf::strings_column_view{input_col};

  // Row 2: each lexeme carries 1000 counted digits and Java under/overflows to a special. JDK 11's
  // legacy correction and JDK 19+'s Schubfach both render `9.777777777777778E115` for `h`
  // (same double bits, `5803DA3348D183AB`).
  auto const expected =
    make_expected_raw_map({{{"a", R"("Infinity")"},
                            {"b", R"("Infinity")"},
                            {"c", R"("Infinity")"},
                            {"d", R"("-Infinity")"},
                            {"e", "0.0"},
                            {"f", "0.0"},
                            {"g", "-0.0"}},
                           {{"h", "9.777777777777778E115"}, {"i", R"("Infinity")"}, {"j", "0.0"}},
                           {{"k", R"("Infinity")"}, {"l", "0.0"}}},
                          all_valid(3));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// Integer leading zeros (`allow_leading_zeros`) and `-0` are stripped textually, so digit runs
// far beyond int64 range keep every significant digit (matching Jackson's BigInteger re-render).
TEST_F(FromJsonTest, RawMapOpt_Render_IntLeadingZeros)
{
  auto const huge_digits = std::string(26, '9');
  auto const input_col   = cudf::test::strings_column_wrapper{
    R"({"a":007,"b":-007,"c":-0,"d":0,"e":42})",
    "{\"f\":00" + huge_digits + ",\"g\":0000000000000000000000000000007}"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected =
    make_expected_raw_map({{{"a", "7"}, {"b", "-7"}, {"c", "0"}, {"d", "0"}, {"e", "42"}},
                           {{"f", huge_digits}, {"g", "7"}}},
                          all_valid(2));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// Floats carrying leading zeros (`allow_leading_zeros`) re-render from the parsed value,
// including a negative overflow whose sign must land INSIDE the quoted special form.
TEST_F(FromJsonTest, RawMapOpt_Render_FloatLeadingZeros)
{
  auto const input_col = cudf::test::strings_column_wrapper{
    R"({"a":007.5,"b":-007.5,"c":00.5,"d":-000e1,"e":-007e309})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map(
    {{{"a", "7.5"}, {"b", "-7.5"}, {"c", "0.5"}, {"d", "-0.0"}, {"e", R"("-Infinity")"}}},
    all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// Exact Java `Double.toString` parity for the map float arm (V3): every vector below was dumped
// from a real JVM (`Double.parseDouble` + `Double.toString`, JDK 11 and JDK 25 agree on all of
// them) and pins the previously-lossy `stod` + shortest-repr path at the boundaries where the two
// disagreed -- the minimum subnormal `5e-324` (Java prints `4.9E-324`), long mantissas that a
// double parse re-rounds (`1e-24`), an overflow-boundary lexeme just past `Double.MAX_VALUE`, and
// subnormals. The `1e-25` vectors additionally pin the `dropped != 0` rounding case: the same
// shift temporary stack-slot aliasing that misrounded `1e-24` (the `dropped == 0` case) also
// corrupts this path, where the dropped-quotient limb is nonzero. Both map schemas and a nested
// object value share the same render path.
TEST_F(FromJsonTest, RawMapOpt_Render_FloatJavaParity)
{
  auto const input_col = cudf::test::strings_column_wrapper{
    R"({"a":5e-324,"b":1e-24,"c":1.7976931348623158e308,"d":2.5e-320,"e":1e-320,)"
    R"("f":1e7,"g":0.001,"h":1e-4,"i":-5e-324,"j":-1e-24,)"
    R"("k":1e-25,"l":-1e-25})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map({{{"a", "4.9E-324"},
                                                {"b", "1.0E-24"},
                                                {"c", "1.7976931348623157E308"},
                                                {"d", "2.5E-320"},
                                                {"e", "1.0E-320"},
                                                {"f", "1.0E7"},
                                                {"g", "0.001"},
                                                {"h", "1.0E-4"},
                                                {"i", "-4.9E-324"},
                                                {"j", "-1.0E-24"},
                                                {"k", "1.0E-25"},
                                                {"l", "-1.0E-25"}}},
                                              all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

namespace {

// One (key, value) entry of a map-of-array row. The inner optional models inner-list nullability
// (std::nullopt = null inner list, mask #1); the innermost optional models per-element nullability
// (std::nullopt = null element, mask #2). An empty (present) vector is an empty non-null inner
// list.
using array_value = std::optional<std::vector<std::optional<std::string>>>;
using kva         = std::pair<std::string, array_value>;

// Build the expected `LIST<STRUCT<STRING, LIST<STRING>>>` column directly from host data, mirroring
// `make_expected_raw_map` but for both list levels.
//
// Flattening: all elements across all pairs in all valid rows are concatenated into one STRING
// child built with the null-AWARE `strings_column_wrapper(begin, end, validity)`. The inner offsets
// (length num_pairs+1) give each pair's element span; a null inner list AND an empty inner list
// both produce a 0-length span, distinguished only by the inner null mask (from each pair's
// `array_value.has_value()`). The keys child has no nulls. The outer offsets give per-row pair
// counts; the outer null mask comes from `row_valid`.
std::unique_ptr<cudf::column> make_expected_raw_map_array(std::vector<std::vector<kva>> const& rows,
                                                          std::vector<bool> const& row_valid)
{
  JNI_EXPECTS(rows.size() == row_valid.size(),
              "make_expected_raw_map_array: rows and row_valid size mismatch");

  auto const num_rows = rows.size();

  std::vector<std::string> flat_keys;
  std::vector<std::string> flat_elements;      // String child content (placeholder for null elems).
  std::vector<bool> flat_element_valid;        // Mask #2 per flattened element.
  std::vector<bool> inner_valid;               // Mask #1 per (key,value) pair.
  std::vector<cudf::size_type> inner_offsets;  // length num_pairs + 1.
  std::vector<cudf::size_type> outer_offsets;  // length num_rows + 1.
  outer_offsets.reserve(num_rows + 1);
  // inner_offsets holds one entry per (key,value) pair plus the leading 0.
  std::size_t total_pairs = 0;
  for (auto const& row : rows) {
    total_pairs += row.size();
  }
  inner_offsets.reserve(total_pairs + 1);

  inner_offsets.push_back(0);
  outer_offsets.push_back(0);

  cudf::size_type pair_running = 0;
  cudf::size_type elem_running = 0;
  for (std::size_t r = 0; r < num_rows; ++r) {
    if (row_valid[r]) {
      for (auto const& [k, arr] : rows[r]) {
        flat_keys.push_back(k);
        inner_valid.push_back(arr.has_value());
        if (arr.has_value()) {
          for (auto const& elem : *arr) {
            flat_elements.push_back(elem.value_or(""));
            flat_element_valid.push_back(elem.has_value());
            ++elem_running;
          }
        }
        ++pair_running;
        inner_offsets.push_back(elem_running);
      }
    }
    outer_offsets.push_back(pair_running);
  }

  auto const num_pairs = pair_running;

  auto keys_child = cudf::test::strings_column_wrapper(flat_keys.begin(), flat_keys.end());

  bool const any_element_null =
    std::any_of(flat_element_valid.begin(), flat_element_valid.end(), [](bool v) { return !v; });
  auto elements_child =
    any_element_null
      ? cudf::test::strings_column_wrapper(
          flat_elements.begin(), flat_elements.end(), flat_element_valid.begin())
      : cudf::test::strings_column_wrapper(flat_elements.begin(), flat_elements.end());

  auto inner_offsets_col = cudf::test::fixed_width_column_wrapper<cudf::size_type>(
                             inner_offsets.begin(), inner_offsets.end())
                             .release();

  auto [inner_mask, inner_null_count] = cudf::bools_to_mask(
    cudf::test::fixed_width_column_wrapper<bool>(inner_valid.begin(), inner_valid.end()));

  auto inner_list = cudf::make_lists_column(
    num_pairs,
    std::move(inner_offsets_col),
    elements_child.release(),
    inner_null_count,
    inner_null_count > 0 ? std::move(*inner_mask)
                         : cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

  std::vector<std::unique_ptr<cudf::column>> struct_children;
  struct_children.emplace_back(keys_child.release());
  struct_children.emplace_back(std::move(inner_list));
  auto structs_child =
    cudf::make_structs_column(num_pairs,
                              std::move(struct_children),
                              0,
                              cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

  auto outer_offsets_col = cudf::test::fixed_width_column_wrapper<cudf::size_type>(
                             outer_offsets.begin(), outer_offsets.end())
                             .release();

  auto [outer_mask, outer_null_count] = cudf::bools_to_mask(
    cudf::test::fixed_width_column_wrapper<bool>(row_valid.begin(), row_valid.end()));

  return cudf::make_lists_column(static_cast<cudf::size_type>(num_rows),
                                 std::move(outer_offsets_col),
                                 std::move(structs_child),
                                 outer_null_count,
                                 outer_null_count > 0
                                   ? std::move(*outer_mask)
                                   : cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
}

// Convenience builders for `array_value` literals.
array_value arr(std::vector<std::optional<std::string>> elems)
{
  return array_value{std::move(elems)};
}
array_value null_arr() { return std::nullopt; }
std::optional<std::string> null_elem() { return std::nullopt; }

}  // namespace

// Array mirror of RawMapOpt_Render_FloatJavaParity: direct array elements take the same
// `dto_java` engine, so the JDK-dumped boundaries hold there too.
TEST_F(FromJsonTest, RawMapArray_Render_FloatJavaParity)
{
  auto const input_col = cudf::test::strings_column_wrapper{
    R"({"k":[5e-324,1e-24,1.7976931348623158e308,2.5e-320,1e7,-5e-324,-1e-24]})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map_array({{{"k",
                                                       arr({"4.9E-324",
                                                            "1.0E-24",
                                                            "1.7976931348623157E308",
                                                            "2.5E-320",
                                                            "1.0E7",
                                                            "-4.9E-324",
                                                            "-1.0E-24"})}}},
                                                    all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map_array(input), *expected);
}

// The parity engine inside a nested object value: the float leaf re-renders through the same
// `dto_java` path as top-level map values, byte for byte against the JVM.
TEST_F(FromJsonTest, RawMapOpt_Render_NestedFloatJavaParity)
{
  auto const input_col = cudf::test::strings_column_wrapper{
    R"({"k":{"a":5e-324,"b":1e-24,"c":-1.7976931348623158e308}})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map(
    {{{"k", R"({"a":4.9E-324,"b":1.0E-24,"c":-1.7976931348623157E308})"}}}, all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

namespace {

// The JSON parser's number digit cap (`max_num_len` in `json_parser.cuh`, which also matches
// Jackson's `StreamReadConstraints.DEFAULT_MAX_NUM_LEN`). A number is refused once its digit
// count EXCEEDS this, so exactly this many digits is still accepted. Spelled out here rather than
// included: `json_parser.cuh` is device-only, and an independent literal is what makes these
// tests catch the classifier drifting away from the parser.
constexpr int max_num_digits = 1000;

// `n` copies of one digit -- the building block for a number with an exact digit count.
std::string digits(int n, char d = '7') { return std::string(static_cast<std::size_t>(n), d); }

// A float carrying exactly `n` counted digits: `n - 1` nines and a one-digit exponent. Its
// magnitude overflows double by such a margin that it renders as the quoted `Infinity` special
// whatever the mantissa rounds to, so the expectation does not depend on float parsing detail.
std::string huge_float(int n) { return digits(n - 1, '9') + "e9"; }

// True iff OUTPUT ROW `row` is a null list row. Asserts the OUTER row's validity specifically --
// an empty or degenerate row is not a null row, and only slicing distinguishes them.
bool row_is_null(cudf::column_view const& result, cudf::size_type row)
{
  return cudf::slice(result, {row, row + 1})[0].null_count() == 1;
}

}  // namespace

// Digit-cap boundary for INTEGERS, on both classification arms: a canonical integer (verbatim,
// the raw fast path) and one carrying leading zeros or a sign (textually stripped). Exactly
// `max_num_digits` digits renders; one more makes the record a Spark bad record and nulls the
// whole row. This boundary is what pins the classifier's digit count to the parser's own, so it
// must break loudly if either side moves.
TEST_F(FromJsonTest, RawMapOpt_Reject_IntDigitCapBoundary)
{
  auto const at_cap    = digits(max_num_digits);
  auto const over      = digits(max_num_digits + 1);
  auto const input_col = cudf::test::strings_column_wrapper{
    // Row 0: every arm exactly AT the cap -> all render.
    R"({"plain":)" + at_cap + R"(,"zeros":00)" + at_cap + R"(,"neg":-00)" + at_cap + "}",
    // Rows 1-3: one digit OVER, one arm each -> whole row null.
    R"({"plain":)" + over + "}",
    R"({"zeros":00)" + over + "}",
    R"({"neg":-00)" + over + "}"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map(
    {{{"plain", at_cap}, {"zeros", at_cap}, {"neg", "-" + at_cap}}, {}, {}, {}},
    {true, false, false, false});
  auto const result = raw_map(input);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, *expected);

  EXPECT_FALSE(row_is_null(result->view(), 0));
  EXPECT_TRUE(row_is_null(result->view(), 1));
  EXPECT_TRUE(row_is_null(result->view(), 2));
  EXPECT_TRUE(row_is_null(result->view(), 3));
}

// Digit-cap boundary for FLOATS, on both rendering arms of `render_normalized_float`: the plain
// arm (no leading zeros, parsed whole) and the negative-with-stripped-zeros arm that renders the
// positive value one byte in and re-applies the sign INSIDE the quoted special. The over-cap
// negative case is the crash repro: the parser refuses it and writes nothing, which used to be
// read back as a rendered byte and turned into a `memcpy` of length `0 - 1`.
TEST_F(FromJsonTest, RawMapOpt_Reject_FloatDigitCapBoundary)
{
  auto const at_cap    = huge_float(max_num_digits);
  auto const over      = huge_float(max_num_digits + 1);
  auto const input_col = cudf::test::strings_column_wrapper{
    // Row 0: both arms exactly AT the cap -> both render as the quoted special.
    R"({"plain":)" + at_cap + R"(,"negzeros":-00)" + at_cap + "}",
    // Rows 1-2: one digit OVER, one arm each -> whole row null.
    R"({"plain":)" + over + "}",
    R"({"negzeros":-00)" + over + "}"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map(
    {{{"plain", R"("Infinity")"}, {"negzeros", R"("-Infinity")"}}, {}, {}}, {true, false, false});
  auto const result = raw_map(input);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, *expected);

  EXPECT_FALSE(row_is_null(result->view(), 0));
  EXPECT_TRUE(row_is_null(result->view(), 1));
  EXPECT_TRUE(row_is_null(result->view(), 2));
}

// Leading zeros are NOT counted toward the cap -- both the parser and Jackson skip them before
// counting. These tokens are far longer than the cap in raw bytes yet carry only two counted
// digits, so they must render normally. A digit count taken over the raw range would reject every
// one of them.
TEST_F(FromJsonTest, RawMapOpt_Reject_LeadingZerosNotCounted)
{
  auto const zeros = digits(max_num_digits + 5, '0');
  auto const input_col =
    cudf::test::strings_column_wrapper{R"({"a":)" + zeros + R"(.5,"b":-)" + zeros + R"(.5,"c":)" +
                                       zeros + R"(7,"d":-)" + zeros + "7}"};
  auto const input = cudf::strings_column_view{input_col};

  // `a`/`b` keep one zero before the point (a zero is dropped only while another DIGIT follows);
  // `c`/`d` strip the whole run down to the single significant digit.
  auto const expected =
    make_expected_raw_map({{{"a", "0.5"}, {"b", "-0.5"}, {"c", "7"}, {"d", "-7"}}}, all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// A refused number nullifies its ENTIRE row, not merely its own value slot, and touches no other
// row: the neighbours keep every pair. Also pins that a rejected value nulls the row even when
// the object is otherwise well formed and its other pairs already rendered.
TEST_F(FromJsonTest, RawMapOpt_Reject_NullsWholeRowNotJustValue)
{
  auto const over = digits(max_num_digits + 1);
  auto const input_col =
    cudf::test::strings_column_wrapper{R"({"a":"keep","b":1})",
                                       R"({"a":"drop","b":)" + over + R"(,"c":"drop too"})",
                                       R"({"a":"keep2"})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected =
    make_expected_raw_map({{{"a", "keep"}, {"b", "1"}}, {}, {{"a", "keep2"}}}, {true, false, true});
  auto const result = raw_map(input);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, *expected);

  EXPECT_EQ(result->null_count(), 1);
  EXPECT_FALSE(row_is_null(result->view(), 0));
  EXPECT_TRUE(row_is_null(result->view(), 1));
  EXPECT_FALSE(row_is_null(result->view(), 2));
}

// Every value in the column renders zero bytes -- one refused number and one SQL NULL -- so the
// VALUES extraction's total size is zero and `make_strings_children` skips its write pass
// entirely. The reject must therefore already be settled at classification time: a signal raised
// only while writing chars would never run here. The surviving `null` row keeps the case
// non-degenerate.
TEST_F(FromJsonTest, RawMapOpt_Reject_ZeroTotalValueBytesSkipsWritePass)
{
  auto const input_col = cudf::test::strings_column_wrapper{
    R"({"k":)" + digits(max_num_digits + 1) + "}", R"({"n":null})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map({{}, {{"n", std::nullopt}}}, {false, true});
  auto const result   = raw_map(input);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, *expected);
  EXPECT_TRUE(row_is_null(result->view(), 0));
  EXPECT_FALSE(row_is_null(result->view(), 1));
}

// A row nulled for a refused number is a well-formed object whose earlier pairs were already
// materialized, so its outer list slot would be a NON-EMPTY null. The hand-assembled list must be
// sanitized: `CUDF_TEST_EXPECT_COLUMNS_EQUAL` compares offsets, so an unpurged row fails here.
TEST_F(FromJsonTest, RawMapOpt_Reject_AfterValidPairsPurgesNonEmptyNull)
{
  auto const over      = huge_float(max_num_digits + 1);
  auto const input_col = cudf::test::strings_column_wrapper{
    R"({"p":"one","q":"two","r":"three","s":)" + over + "}", R"({"p":"kept"})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map({{}, {{"p", "kept"}}}, {false, true});
  auto const result   = raw_map(input);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, *expected);
  EXPECT_TRUE(row_is_null(result->view(), 0));
}

// A `.` followed by no digit (`1.e2`, `0.e0`, `1.E+5`, `-001.e2`) is tokenizer-valid but the
// number parser refuses it. Classification must therefore route it into the rejected bad-record
// path -- a NULL row, never a rendered fragment (`""`, `"-"`) -- on every spelling the tokenizer
// accepts without a digit between the radix point and the exponent.
TEST_F(FromJsonTest, RawMapOpt_Reject_RadixWithoutDigit)
{
  auto const input_col = cudf::test::strings_column_wrapper{R"({"a":1.e2})",
                                                            R"({"a":-001.e2})",
                                                            R"({"a":0.e0})",
                                                            R"({"a":1.E+5})",
                                                            R"({"ok":"still here"})"};
  auto const input     = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map({{}, {}, {}, {}, {{"ok", "still here"}}},
                                              {false, false, false, false, true});
  auto const result   = raw_map(input);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, *expected);
  for (cudf::size_type row = 0; row < 4; ++row) {
    SCOPED_TRACE(std::format("row={}", row));
    EXPECT_TRUE(row_is_null(result->view(), row));
  }
  EXPECT_FALSE(row_is_null(result->view(), 4));
}

// Two rejected nodes in ONE row fold into the same `should_be_nullified` bool (the fold starts
// one work item per node), so concurrent same-value stores race on a plain write. Aliases both
// sink shapes the fold can reach: two `1.e2`-style radix rejects as scalar values, and a rejected
// value alongside a distinct rejected spelling.
TEST_F(FromJsonTest, RawMapOpt_Reject_AliasedRowFlagWrites)
{
  auto const input_col = cudf::test::strings_column_wrapper{
    R"({"a":1.e2,"b":0.e0})", R"({"a":1.e2,"b":1.E+5})", R"({"ok":1.e2,"b":false})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map({{}, {}, {}}, {false, false, false});
  auto const result   = raw_map(input);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, *expected);
  for (cudf::size_type row = 0; row < 3; ++row) {
    SCOPED_TRACE(std::format("row={}", row));
    EXPECT_TRUE(row_is_null(result->view(), row));
  }
}

// ===========================================================================
// Nesting depth vs. the raw-map map/array builders. The tokenizer accepts up to 255 open
// `{`/`[` per row (its `StackLevelT` is `int8_t` and counts only braces/brackets, not field
// names); the 256th open wraps the int8 stack level to the root context, the PDA emits
// `ErrorBegin`, and the row becomes an empty null row. That admission boundary is not the
// wide-level threshold the rest of this section covers: nested objects peak at raw tree level
// 2O (each `{` push comes with a `FieldNameBegin` push), so object rows from O = 128 opens on
// take the wide path (`max_stored_level` is 255) while the tokenizer still accepts them.
// Nested arrays push only `ListBegin`, so a map value with n nested arrays (O = n + 1 opens,
// e.g. `{"k":[[...1...]]}`) peaks at n + 2 = O + 1: narrow through n = 253 (peak 255), wide
// from n = 254 (peak 256). When the int8 level storage would wrap (raw level > 255), the
// parent tree is recomputed on the raw int32 levels inside `compute_parent_node_ids`, so
// deep-but-tokenizer-legal rows keep all their entries and match Spark. Building the strings:
// `deep(n)` is `n` nested `{"a":` objects around `1` (O = n + 1 opens, peak raw token-tree
// level `2n + 2`).
// ===========================================================================

namespace {
// `n` nested objects around a scalar: `{"a":{"a":...1...}}`.
std::string deep(int n)
{
  std::string s;
  s.reserve(static_cast<std::size_t>(n) * 6 + 8);
  for (int i = 0; i < n; ++i) {
    s += R"({"a":)";
  }
  s += '1';
  s.append(static_cast<std::size_t>(n), '}');
  return s;
}
}  // namespace

// 126 nested objects peak at raw tree level 254 -- the deepest shape the tree scan stores in
// int8 without touching the rare wide-level path. Both keys survive, matching Spark.
TEST_F(FromJsonTest, RawMapOpt_DeepNested_AtRepresentableBoundary)
{
  auto const input_col =
    cudf::test::strings_column_wrapper{R"({"k":)" + deep(126) + R"(,"z":"1"})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map({{{"k", deep(126)}, {"z", "1"}}}, all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// The exact wrap threshold: 127 nested objects peak at raw tree level 256, past what the int8
// storage holds, so the wide-level rare path recomputes the parent tree -- and the row still
// keeps BOTH keys, matching Spark. Before the fix, this depth was the first silent wrap: level
// 256 read back as 0, colliding with later rows' root objects at level 0 (keys are at level 1).
TEST_F(FromJsonTest, RawMapOpt_DeepNested_WrapThresholdKeepsBothKeys)
{
  auto const input_col =
    cudf::test::strings_column_wrapper{R"({"k":)" + deep(127) + R"(,"z":"1"})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map({{{"k", deep(127)}, {"z", "1"}}}, all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// This deep-row-then-shallow-row pair is what catches a missed level-256 wrap: a narrow-only
// fold merges the shallow row's root keys into the deep bucket and the batch fails or
// nullifies -- the single-row threshold test above cannot see it.
TEST_F(FromJsonTest, RawMapOpt_DeepNested_WrapThresholdDetectsLaterRow)
{
  auto const input_col =
    cudf::test::strings_column_wrapper{R"({"k":)" + deep(127) + "}", R"({"x":"1"})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map({{{"k", deep(127)}}, {{"x", "1"}}}, all_valid(2));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// A nested-array value pushes only `ListBegin`, so 254 nested arrays peak at raw tree level
// 256 -- the wide-level threshold. Paired with a shallow row, it catches a missed wrap on the
// array path: both rows must keep their entries.
TEST_F(FromJsonTest, RawMapOpt_DeepNested_NestedArrayWrapThresholdDetectsLaterRow)
{
  auto const nested = std::string(254, '[') + "1" + std::string(254, ']');
  auto const input_col =
    cudf::test::strings_column_wrapper{R"({"k":)" + nested + "}", R"({"x":"1"})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map({{{"k", nested}}, {{"x", "1"}}}, all_valid(2));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// One nested object past the wrap threshold (peak raw level 258): the wide-level rare path
// runs and the row keeps both keys, matching Spark. Previously the `z` pair was silently
// dropped when the wrapped level collided with a shallow one.
TEST_F(FromJsonTest, RawMapOpt_DeepNested_OverBoundaryKeepsBothKeys)
{
  auto const input_col =
    cudf::test::strings_column_wrapper{R"({"k":)" + deep(128) + R"(,"z":"1"})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map({{{"k", deep(128)}, {"z", "1"}}}, all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// A number past the parser's digit cap following a deep value: previously the deep row's
// corruption hid the reject and the row was KEPT; Spark 3.5+ nulls it. With the parent tree
// kept exact by the wide-level path, the rejected-number fold now sees the reject and nulls
// the row on its own.
TEST_F(FromJsonTest, RawMapOpt_DeepNested_BadNumberAfterDeepNullsRow)
{
  auto const over = digits(max_num_digits + 1);
  auto const input_col =
    cudf::test::strings_column_wrapper{R"({"k":)" + deep(128) + R"(,"z":)" + over + "}"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map({{}}, {false});
  auto const result   = raw_map(input);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, *expected);
  EXPECT_TRUE(row_is_null(result->view(), 0));
}

// Per-row isolation: a deep row inside a 3-row batch nullifies nothing -- all rows keep their
// maps. Before the fix, the whole batch failed with the list-size invariant (`Invalid list
// size computation`) because the later rows' objects inherited corrupted parents.
TEST_F(FromJsonTest, RawMapOpt_DeepNested_BatchIsolatesDeepRow)
{
  auto const input_col = cudf::test::strings_column_wrapper{
    R"({"k":)" + deep(128) + "}", R"({"x":"1"})", R"({"y":"2"})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected =
    make_expected_raw_map({{{"k", deep(128)}}, {{"x", "1"}}, {{"y", "2"}}}, all_valid(3));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// The tokenizer accepts up to 255 open brackets; the 256th open errors the row (deep(255) in
// this row = 256 opens): the PDA emits `ErrorBegin` and the line collapses to a placeholder
// pair that the tree pass still walks; the row nulls only via the tree-side invalid-row
// check. Only that row nulls; its batch-mates are untouched.
TEST_F(FromJsonTest, RawMapOpt_DeepNested_PastTokenizerLimitNullsOnlyItsRow)
{
  auto const input_col =
    cudf::test::strings_column_wrapper{R"({"k":)" + deep(255) + "}", R"({"x":"1"})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map({{}, {{"x", "1"}}}, {false, true});
  auto const result   = raw_map(input);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, *expected);
  EXPECT_TRUE(row_is_null(result->view(), 0));
  EXPECT_FALSE(row_is_null(result->view(), 1));
}

// The admission boundary's accepted side: 255 opens (`deep(254)` plus the outer map) are
// accepted with both keys kept -- peak raw tree level 510 takes the wide-level path.
TEST_F(FromJsonTest, RawMapOpt_DeepNested_TokenizerAdmits255Opens)
{
  auto const input_col =
    cudf::test::strings_column_wrapper{R"({"k":)" + deep(254) + R"(,"z":"1"})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map({{{"k", deep(254)}, {"z", "1"}}}, all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// All six tokenizer-accepted non-numeric spellings (`allow_nonnumeric_numbers`) render as their
// QUOTED canonical forms, exactly as Jackson writes them with QUOTE_NON_NUMERIC_NUMBERS.
TEST_F(FromJsonTest, RawMapOpt_Render_NonNumeric)
{
  auto const input_col = cudf::test::strings_column_wrapper{
    R"({"a":NaN,"b":Infinity,"c":+INF,"d":+Infinity,"e":-INF,"f":-Infinity})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map({{{"a", R"("NaN")"},
                                                {"b", R"("Infinity")"},
                                                {"c", R"("Infinity")"},
                                                {"d", R"("Infinity")"},
                                                {"e", R"("-Infinity")"},
                                                {"f", R"("-Infinity")"}}},
                                              all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// Nested object/array values re-serialize compactly: whitespace dropped, inner strings re-escaped
// (`\t` stays escaped, `\uXXXX` decodes to UTF-8), inner lenient numbers re-rendered, and a
// nested `null` stays the literal `null`. The last row covers empty containers nested INSIDE a
// value, which close on the token immediately after their open.
TEST_F(FromJsonTest, RawMapOpt_Render_Nested)
{
  auto const input_col =
    cudf::test::strings_column_wrapper{R"({"k":{ "a" : 1 , "b" : [ 2 , 3 ] }})",
                                       R"({"k":[007, NaN, 1.50, "x y"]})",
                                       R"({"k":{"s":"a\tb","u":"中"}})",
                                       R"({"k":[null,true,false]})",
                                       R"({"k":{}})",
                                       R"({"k":[]})",
                                       R"({"k":{"a":[ ],"b":{ },"c":[[]]}})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map({{{"k", R"({"a":1,"b":[2,3]})"}},
                                               {{"k", R"([7,"NaN",1.5,"x y"])"}},
                                               {{"k", "{\"s\":\"a\\tb\",\"u\":\"中\"}"}},
                                               {{"k", R"([null,true,false])"}},
                                               {{"k", "{}"}},
                                               {{"k", "[]"}},
                                               {{"k", R"({"a":[],"b":{},"c":[[]]})"}}},
                                              all_valid(7));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// Re-escape round-trip inside a nested value: the inner strings are unescaped and RE-escaped, so
// `\"`, `\\` and `\t` come back byte-identical, `\/` collapses to `/`, and BMP `\uXXXX` becomes
// raw UTF-8. The escaped KEY takes the same path as the inner string values. Astral code points
// -- raw UTF-8 or a surrogate escape pair in the input -- render as the Jackson-writer surrogate
// escape pair, never raw 4-byte UTF-8, so the output is JSON-escaping-correct by construction.
TEST_F(FromJsonTest, RawMapOpt_Render_NestedStringEscapes)
{
  auto const input_col =
    cudf::test::strings_column_wrapper{R"({"k":{"q\"k":"a\"b","bs":"p\\q",)"
                                       R"("u":"\u4e2d\u56FD","e":"\ud83d\uDE00",)"
                                       R"("sl":"x\/y","t":"a\tb"}})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected =
    make_expected_raw_map({{{"k",
                             "{\"q\\\"k\":\"a\\\"b\",\"bs\":\"p\\\\q\",\"u\":\"中国\","
                             "\"e\":\"\\uD83D\\uDE00\",\"sl\":\"x/y\",\"t\":\"a\\tb\"}"}}},
                          all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// V1 escape-validity set: every emitted byte inside a nested value is valid JSON and valid UTF-8.
// Covers an escaped quote (Jackson renders a plain ASCII quote in the text, not a swallowed
// delimiter), backslash, each short escape, the other C0 controls, a raw astral scalar, an
// escaped astral scalar, and an escaped field name. The expected strings are exactly what
// Jackson's writer emits for the same decoded text.
TEST_F(FromJsonTest, RawMapOpt_Render_NestedEscapeValidity)
{
  auto const input_col = cudf::test::strings_column_wrapper{
    R"({"k":{"s":"\u0022","bs":"\u005c","c":"\u0000","d":"\u0001","e":"\u001F",)"
    "\"raw\":\"\U0001F600\","
    R"("esc":"\uD83D\uDE00","q\"n":"v"}})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected =
    make_expected_raw_map({{{"k",
                             R"({"s":"\"","bs":"\\","c":"\u0000","d":"\u0001","e":"\u001F",)"
                             R"("raw":"\uD83D\uDE00","esc":"\uD83D\uDE00","q\"n":"v"})"}}},
                          all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// An escaped backslash before a quote must not swallow the closing delimiter, and a lone
// (unpaired) surrogate unit inside a nested string stays its own escape -- never invalid UTF-8.
TEST_F(FromJsonTest, RawMapOpt_Render_NestedEscapeSwallowAndLoneSurrogate)
{
  auto const input_col =
    cudf::test::strings_column_wrapper{R"({"k":{"a":"\u005c","b":"\uD800","c":"\uDC00",)"
                                       R"("d":"\uD800x","e":"\uD800\u0041"}})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map(
    {{{"k", R"({"a":"\\","b":"\uD800","c":"\uDC00","d":"\uD800x","e":"\uD800A"})"}}}, all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// V2 lone-surrogate replacement set for top-level leaf strings and keys: every unpaired surrogate
// escape (high alone, low alone, high not followed by a low, low without a high) becomes one
// ASCII
// `?` instead of the parser's invalid CESU-8 bytes, so the output stays valid UTF-8; valid pairs
// still decode to one 4-byte character; a real escape sequence and an escaped backslash are
// untouched; and escaped keys take the same path as values.
TEST_F(FromJsonTest, RawMapOpt_StringUnescape_LoneSurrogateReplacement)
{
  auto const input_col = cudf::test::strings_column_wrapper{
    R"({"a":"\uD800","b":"\uDC00","c":"\uD800x","d":"\uDC00y","e":"\uD800\u0041",)"
    R"("f":"\uDC00\uD800","g":"\uD800\uD800","h":"\uD83D\uDE00","i":"\uDC00\uD83D\uDE00",)"
    R"("j":"\u005c\uD800","k\uD800l":"v"})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map({{{"a", "?"},
                                                {"b", "?"},
                                                {"c", "?x"},
                                                {"d", "?y"},
                                                {"e", "?A"},
                                                {"f", "??"},
                                                {"g", "??"},
                                                {"h", "\U0001F600"},
                                                {"i", "?\U0001F600"},
                                                {"j", R"(\?)"},
                                                {"k?l", "v"}}},
                                              all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// Array mirror of RawMapOpt_StringUnescape_LoneSurrogateReplacement: direct ARRAY elements take
// the same replacement path, with a valid pair and an escaped backslash in the mix.
TEST_F(FromJsonTest, RawMapArray_StringUnescape_LoneSurrogateReplacement)
{
  auto const input_col = cudf::test::strings_column_wrapper{
    R"({"k":["\uD800","\uDC00","\uD800x","\uDC00y","\uD800\u0041","\uD800\uD800",)"
    R"("\uD83D\uDE00","\uDC00\uD83D\uDE00","\u005c\uD800","\uD800"]})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map_array(
    {{{"k", arr({"?", "?", "?x", "?y", "?A", "??", "\U0001F600", "?\U0001F600", R"(\?)", "?"})}}},
    all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map_array(input), *expected);
}

// Nested value deeper than 64 levels (the in-tree `json_parser` depth cap): the token-walk
// renderer has no depth limit, so a 70-deep value must re-render, not error. The innermost
// lenient scalar proves the walker composes with the number re-render at depth.
TEST_F(FromJsonTest, RawMapOpt_Render_DeepNestedValue)
{
  constexpr int depth  = 70;
  auto const open      = std::string(depth, '[');
  auto const close     = std::string(depth, ']');
  auto const input_col = cudf::test::strings_column_wrapper{"{\"k\":" + open + "007" + close + "}"};
  auto const input     = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map({{{"k", open + "7" + close}}}, all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// Companion to RawMapOpt_Render_DeepNestedValue (which stresses nesting DEPTH): a single nested
// object VALUE with many sibling fields stresses render_nested's token-walk WIDTH, proving its
// two-pass size and write passes agree over thousands of structural tokens -- a mismatch would
// overflow the chars buffer.
TEST_F(FromJsonTest, RawMapOpt_Render_WideNestedValue)
{
  constexpr int num_fields = 2000;
  std::string obj          = R"({"k":{)";
  std::string expected_val = "{";
  for (int i = 0; i < num_fields; ++i) {
    if (i > 0) {
      obj += ",";
      expected_val += ",";
    }
    obj += std::format(R"("f{}":{})", i, i);
    expected_val += std::format(R"("f{}":{})", i, i);
  }
  obj += "}}";
  expected_val += "}";

  auto const input_col = cudf::test::strings_column_wrapper{obj};
  auto const input     = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map({{{"k", expected_val}}}, all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// Multi-block companion to the nested render tests above: enough rows that the nested arm of
// `transform_fn` and the compaction that carries each node's token id both run across many thread
// blocks. The rendered length varies per row (the digit count of the lenient inner integer), so a
// two-pass sizing mismatch cannot cancel out. `RawMapOpt_StressInvariantsWithBadRows` below is
// the other large map input, but every node there is verbatim, so it takes the raw fast path
// instead.
TEST_F(FromJsonTest, RawMapOpt_Render_NestedManyRows)
{
  constexpr int num_rows = 50000;
  std::vector<std::string> input_rows;
  std::vector<std::vector<kv>> expected_rows;
  input_rows.reserve(num_rows);
  expected_rows.reserve(num_rows);
  for (int r = 0; r < num_rows; ++r) {
    input_rows.push_back(std::format(R"({{"k":{{ "a" : 00{0} , "b" : "x\ty" }}}})", r));
    expected_rows.push_back({{"k", std::format(R"({{"a":{0},"b":"x\ty"}})", r)}});
  }

  auto const input_col = cudf::test::strings_column_wrapper(input_rows.begin(), input_rows.end());
  auto const expected  = make_expected_raw_map(expected_rows, all_valid(num_rows));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(cudf::strings_column_view{input_col}), *expected);
}

// The digit cap reaches INSIDE a nested value: a number the parser refuses makes the record a
// Spark bad record wherever it sits, so a nested value holding one nulls its whole row exactly as
// a top-level value does. Row 0 keeps every arm at the cap to pin that the boundary did not move.
TEST_F(FromJsonTest, RawMapOpt_Reject_NestedInnerDigitCapBoundary)
{
  auto const at_cap = digits(max_num_digits);
  auto const over   = digits(max_num_digits + 1);
  auto const input_col =
    cudf::test::strings_column_wrapper{// Row 0: at the cap inside an object and inside a list.
                                       R"({"o":{"a":)" + at_cap + R"(},"l":[)" + at_cap + "]}",
                                       // Row 1: one digit over, inside an object -> row null.
                                       R"({"o":{"a":)" + over + "}}",
                                       // Row 2: one digit over, inside a list -> row null.
                                       R"({"l":[1,)" + over + "]}",
                                       // Row 3: one digit over, three levels deep -> row null.
                                       R"({"d":{"x":[{"y":)" + over + "}]}}"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map(
    {{{"o", R"({"a":)" + at_cap + "}"}, {"l", "[" + at_cap + "]"}}, {}, {}, {}},
    {true, false, false, false});
  auto const result = raw_map(input);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, *expected);

  EXPECT_EQ(result->null_count(), 3);
  EXPECT_FALSE(row_is_null(result->view(), 0));
  for (cudf::size_type row = 1; row < 4; ++row) {
    SCOPED_TRACE(std::format("row={}", row));
    EXPECT_TRUE(row_is_null(result->view(), row));
  }
}

// A refused number nested inside a value nulls the row even when valid pairs already rendered
// before it, and leaves its neighbours untouched. The nulled row has materialized pairs, so the
// outer list would carry a non-empty null without the sanitation step -- which
// `CUDF_TEST_EXPECT_COLUMNS_EQUAL` would catch as an offsets mismatch.
TEST_F(FromJsonTest, RawMapOpt_Reject_NestedInnerAfterValidPairs)
{
  auto const over      = digits(max_num_digits + 1);
  auto const input_col = cudf::test::strings_column_wrapper{
    R"({"ok":"keep"})",
    R"({"a":"drop","n":{"deep":)" + over + R"(},"z":"drop too"})",
    R"({"ok2":"keep2"})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected =
    make_expected_raw_map({{{"ok", "keep"}}, {}, {{"ok2", "keep2"}}}, {true, false, true});
  auto const result = raw_map(input);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, *expected);

  EXPECT_EQ(result->null_count(), 1);
  EXPECT_FALSE(row_is_null(result->view(), 0));
  EXPECT_TRUE(row_is_null(result->view(), 1));
  EXPECT_FALSE(row_is_null(result->view(), 2));
}

// A `.` with no following digit (`1.e2`, `-001.e2`) inside a nested value is refused by the
// number parser exactly like an over-cap number, so `nested_has_rejected_scalar` must nullify
// the whole row through `render_nested` -- not emit the parser's zero-byte fragment (`""`, or the
// sign-only `"-"`) inside the re-serialized nested text.
TEST_F(FromJsonTest, RawMapOpt_Reject_NestedInnerRadixWithoutDigit)
{
  auto const input_col = cudf::test::strings_column_wrapper{R"({"k":{"a":1.e2}})",
                                                            R"({"k":[0.e0,"ok"]})",
                                                            R"({"k":{"a":-001.e2,"b":"drop"}})",
                                                            R"({"k":{"a":1.5,"b":"fine"}})"};
  auto const input     = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map({{}, {}, {}, {{"k", R"({"a":1.5,"b":"fine"})"}}},
                                              {false, false, false, true});
  auto const result   = raw_map(input);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, *expected);
  for (cudf::size_type row = 0; row < 3; ++row) {
    SCOPED_TRACE(std::format("row={}", row));
    EXPECT_TRUE(row_is_null(result->view(), row));
  }
  EXPECT_FALSE(row_is_null(result->view(), 3));
}

// All-canonical, escape-free column: every key/value classifies verbatim, so the extraction takes
// the raw-copy fast path (the transform gate stays FALSE) and the output is byte-identical to the
// input ranges. Covers escape-free strings, integers, booleans, an empty object, and duplicate
// keys; the `null` literal and nested object/array values are pinned by their own tests above.
TEST_F(FromJsonTest, RawMapOpt_Render_FastPathAllCanonical)
{
  auto const input_col = cudf::test::strings_column_wrapper{R"({"s":"plain","t":"","u":"a b c"})",
                                                            R"({"i":0,"j":-1,"k":10,"l":42})",
                                                            R"({"b":true,"c":false})",
                                                            R"({})",
                                                            R"({"m":"x","m":"y"})"};
  auto const input     = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map({{{"s", "plain"}, {"t", ""}, {"u", "a b c"}},
                                               {{"i", "0"}, {"j", "-1"}, {"k", "10"}, {"l", "42"}},
                                               {{"b", "true"}, {"c", "false"}},
                                               {},
                                               {{"m", "x"}, {"m", "y"}}},
                                              all_valid(5));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// Escaped and canonical values in the SAME extraction: one escaped value opens the transform gate
// for the whole values column, so the canonical values beside it must still come out
// byte-identical to their raw ranges. This is the only shape that runs the verbatim arm of the
// render dispatch -- an all-canonical column takes the raw-copy fast path instead and never
// enters it. The keys are escape-free, so the keys extraction stays on the fast path.
TEST_F(FromJsonTest, RawMapOpt_Render_MixedEscapedAndVerbatim)
{
  auto const input_col =
    cudf::test::strings_column_wrapper{R"({"a":"x\"y","b":"plain","c":42,"d":true,"e":""})",
                                       R"({"f":"clean","g":"t\tb","h":"a b c"})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected =
    make_expected_raw_map({{{"a", R"(x"y)"}, {"b", "plain"}, {"c", "42"}, {"d", "true"}, {"e", ""}},
                           {{"f", "clean"}, {"g", "t\tb"}, {"h", "a b c"}}},
                          all_valid(2));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// The transform path across many thread blocks: 5,000 rows x 4 keys puts 20,000 values through
// the two-pass materializer, far past the single block every other gate-opening test fits in.
// Every row carries an escaped value beside canonical ones, so both arms of the render dispatch
// run at scale and the per-string offsets stay aligned across block boundaries.
TEST_F(FromJsonTest, RawMapOpt_Render_MultiBlockEscaped)
{
  constexpr int num_rows = 5000;
  constexpr int num_keys = 4;

  std::vector<std::string> rows;
  std::vector<std::vector<kv>> expected_rows;
  rows.reserve(num_rows);
  expected_rows.reserve(num_rows);

  for (int r = 0; r < num_rows; ++r) {
    std::string obj = "{";
    std::vector<kv> pairs;
    pairs.reserve(static_cast<std::size_t>(num_keys));
    for (int k = 0; k < num_keys; ++k) {
      if (k > 0) { obj += ","; }
      auto const key = std::format("k{}", k);
      // Odd keys carry a `\t` escape, even keys stay canonical, so one extraction holds both.
      if (k % 2 == 1) {
        obj += std::format(R"("{}":"v{}\tr{}")", key, k, r);
        pairs.emplace_back(key, std::format("v{}\tr{}", k, r));
      } else {
        obj += std::format(R"("{}":"v{}r{}")", key, k, r);
        pairs.emplace_back(key, std::format("v{}r{}", k, r));
      }
    }
    obj += "}";
    rows.push_back(std::move(obj));
    expected_rows.push_back(std::move(pairs));
  }

  auto const input_col = cudf::test::strings_column_wrapper(rows.begin(), rows.end());
  auto const input     = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map(expected_rows, all_valid(num_rows));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// Non-string scalar values keep their verbatim raw JSON bytes: booleans, zero, and a negative
// number each render as their literal input text, per the contract block above.
TEST_F(FromJsonTest, RawMapOpt_Render_VerbatimScalarValues)
{
  auto const input_col =
    cudf::test::strings_column_wrapper{R"({"b":true,"c":false})", R"({"i":0,"j":-1,"k":10})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map(
    {{{"b", "true"}, {"c", "false"}}, {{"i", "0"}, {"j", "-1"}, {"k", "10"}}}, all_valid(2));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// Long ESCAPED value: `RawMapOpt_LongValues` covers the long escape-free (verbatim memcpy) path;
// this covers the long unescape path, where `make_strings_children` re-parses the whole token
// once per pass and the rendered length shrinks across hundreds of escapes.
TEST_F(FromJsonTest, RawMapOpt_Render_LongEscapedValue)
{
  constexpr int num_repeats = 512;
  std::string raw;
  std::string unescaped;
  for (int i = 0; i < num_repeats; ++i) {
    raw += R"(\u4e2d\tx\\y)";
    unescaped += "中\tx\\y";
  }
  auto const input_col = cudf::test::strings_column_wrapper{R"({"k":")" + raw + R"("})"};
  auto const input     = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map({{{"k", unescaped}}}, all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// A nested object/array VALUE keeps its VERBATIM raw JSON bytes -- its inner escapes and spacing
// are NOT re-rendered -- which is the one contract line above that no other test pins. The
// escaped sibling value forces the values gate TRUE, so the nested bytes are materialized by the
// render dispatch rather than the raw fast path, and over a range spanning many tokens rather
// than one.
TEST_F(FromJsonTest, RawMapOpt_Render_NestedValuesVerbatim)
{
  auto const input_col =
    cudf::test::strings_column_wrapper{R"({"o":{"a":"x\"y"},"l":[1,{"b":2},"s"],"e":"p\\q"})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map(
    {{{"o", R"({"a":"x\"y"})"}, {"l", R"([1,{"b":2},"s"])"}, {"e", R"(p\q)"}}}, all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// Multi-block coverage for the render path: every other gate-flipping test is small enough to fit
// one thread block, so the render dispatch, the zip compaction, and the device-scope sticky gate
// flags have never run across blocks. Both gates are TRUE here -- the key carries an escape, and
// the values span four render categories.
TEST_F(FromJsonTest, RawMapOpt_Render_MultiBlockTransform)
{
  constexpr int num_rows = 50000;
  std::vector<std::string> rows(static_cast<std::size_t>(num_rows),
                                R"({"e\tk":"a\"b","f":1.50000,"z":007,"n":NaN})");
  std::vector<std::vector<kv>> expected_rows(
    static_cast<std::size_t>(num_rows),
    {{"e\tk", R"(a"b)"}, {"f", "1.5"}, {"z", "7"}, {"n", R"("NaN")"}});

  auto const input_col = cudf::test::strings_column_wrapper(rows.begin(), rows.end());
  auto const input     = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map(expected_rows, all_valid(num_rows));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// Malformed / invalid rows mixed with valid rows -> invalid rows become NULL list rows; the valid
// rows contribute their pairs unchanged. The null rows' pairs are ignored (passed as `{}`).
TEST_F(FromJsonTest, RawMapOpt_Char_MalformedRows)
{
  auto const input_col = cudf::test::strings_column_wrapper{
    R"({"a":"1"})", R"(not json at all)", R"({"b":"2"})", R"(@@@)"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected =
    make_expected_raw_map({{{"a", "1"}}, {}, {{"b", "2"}}, {}}, {true, false, true, false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// Duplicate keys `{"a":"1","a":"2"}` emit one pair per occurrence in textual order (no
// collapsing).
TEST_F(FromJsonTest, RawMapOpt_Char_DuplicateKeys)
{
  auto const input_col = cudf::test::strings_column_wrapper{R"({"a":"1","a":"2"})"};
  auto const input     = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map({{{"a", "1"}, {"a", "2"}}}, all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// Whitespace-only row between valid rows -> NULL list row; the surrounding rows are unaffected.
TEST_F(FromJsonTest, RawMapOpt_Char_WhitespaceOnlyRow)
{
  auto const input_col = cudf::test::strings_column_wrapper{R"({"a":"1"})", "   ", R"({"b":"2"})"};
  auto const input     = cudf::strings_column_view{input_col};

  auto const expected =
    make_expected_raw_map({{{"a", "1"}}, {}, {{"b", "2"}}}, {true, false, true});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// Stress: 50k rows x 32 keys with interspersed NULL-input and malformed rows. Asserts the
// structural invariants and the row-validity contract.
TEST_F(FromJsonTest, RawMapOpt_StressInvariantsWithBadRows)
{
  constexpr int num_rows = 50000;
  constexpr int num_keys = 32;

  std::vector<int> const null_rows{100, 12345, 49999};
  std::vector<int> const bad_rows{0, 7, 25000, 49998};

  auto const is_in = [](std::vector<int> const& v, int x) {
    return std::ranges::find(v, x) != v.end();
  };

  std::vector<std::string> rows;
  std::vector<bool> validity;
  rows.reserve(num_rows);
  validity.reserve(num_rows);

  for (int r = 0; r < num_rows; ++r) {
    if (is_in(null_rows, r)) {
      rows.emplace_back("unused-null");
      validity.push_back(false);
      continue;
    }
    if (is_in(bad_rows, r)) {
      rows.emplace_back("not-an-object");
      validity.push_back(true);
      continue;
    }
    std::string obj = "{";
    for (int k = 0; k < num_keys; ++k) {
      if (k > 0) { obj += ","; }
      obj += std::format(R"("key{0}":"r{1}k{0}")", k, r);
    }
    obj += "}";
    rows.push_back(std::move(obj));
    validity.push_back(true);
  }

  auto const input_col =
    cudf::test::strings_column_wrapper(rows.begin(), rows.end(), validity.begin());
  auto const input  = cudf::strings_column_view{input_col};
  auto const result = raw_map(input);

  ASSERT_NO_FATAL_FAILURE(expect_raw_map_shape(result->view(), num_rows));
  EXPECT_EQ(result->view().null_count(),
            static_cast<cudf::size_type>(null_rows.size() + bad_rows.size()));
}

// Empty input for the map function exercises the `make_empty_map` zero-row fast path.
TEST_F(FromJsonTest, RawMapOpt_EmptyInput)
{
  auto const input_col = cudf::test::strings_column_wrapper{};
  auto const input     = cudf::strings_column_view{input_col};

  auto const result = raw_map(input);
  EXPECT_EQ(result->size(), 0);
  ASSERT_EQ(result->type().id(), cudf::type_id::LIST);

  auto const lcv          = cudf::lists_column_view{result->view()};
  auto const structs_view = lcv.child();
  ASSERT_EQ(structs_view.type().id(), cudf::type_id::STRUCT);
  ASSERT_EQ(structs_view.num_children(), 2);
  auto const scv = cudf::structs_column_view{structs_view};
  EXPECT_EQ(scv.child(0).type().id(), cudf::type_id::STRING);  // key.
  EXPECT_EQ(scv.child(1).type().id(), cudf::type_id::STRING);  // value.
}

// allow_unquoted_control=true: literal C0 bytes inside quoted values are accepted and copied
// verbatim. Keeping several distinct bytes present also guards delimiter selection.
TEST_F(FromJsonTest, RawMapOpt_UnquotedControl)
{
  std::vector<std::string> rows{R"({"str":"value"})",
                                "{\"str\":\t\"value\"}",
                                "{\"str\":\"val\001ue\"}",
                                "{\"str\":\"val\002ue\"}",
                                "{\"str\":\"v\003alue\"}",
                                "{\"str\":\"value\",\"other\":\"in\001fo\"}"};
  auto const input_col = cudf::test::strings_column_wrapper{rows.begin(), rows.end()};
  auto const input     = cudf::strings_column_view{input_col};

  auto const result = cudf_spark_jni::from_json_to_raw_map(
    input,
    cudf_spark_jni::json_parse_options{
      .normalize_single_quotes  = default_options.normalize_single_quotes,
      .allow_leading_zeros      = default_options.allow_leading_zeros,
      .allow_nonnumeric_numbers = default_options.allow_nonnumeric_numbers,
      .allow_unquoted_control   = true});

  auto const expected = make_expected_raw_map({{{"str", "value"}},
                                               {{"str", "value"}},
                                               {{"str", "val\001ue"}},
                                               {{"str", "val\002ue"}},
                                               {{"str", "v\003alue"}},
                                               {{"str", "value"}, {"other", "in\001fo"}}},
                                              all_valid(rows.size()));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, *expected);
}

// With allow_unquoted_control=true, a literal C0 control byte inside a string nested in a map
// value must render exactly like the equivalent Unicode escape: Spark re-escapes `b` `f` `n` `r`
// `t` as the short escape whichever spelling the input used, and other C0 bytes keep their
// uppercase `\uXXXX`. Both keys and string values, both map shapes. The same rows with
// allow_unquoted_control=false are refused by the tokenizer and nullify their rows.
TEST_F(FromJsonTest, RawMapOpt_UnquotedControlNestedShortEscapes)
{
  // Literal control BYTES inside nested containers; each (literal, escaped) pair renders
  // byte-identically. Keys and string values; nested containers and plain strings.
  std::vector<std::string> rows{
    "{\"k\":[\"a\tb\"]}",     // literal tab
    "{\"k\":[\"a\\tb\"]}",    // \t escape: same output bytes
    "{\"a\010b\":\"v\"}",     // literal backspace in a KEY
    "{\"a\\u0008b\":\"v\"}",  // \u0008 in a key: same key bytes
    "{\"k\":{\"s\":\"x\\u000Af\"},\"c\":\"y\\u000Cz\"}",
    "{\"k\":{\"s\":\"x\nf\"},\"c\":\"y\fz\"}",
    "{\"k\":[\"u\001v\"]}",  // SOH stays its \u0001 escape in both spellings
    "{\"k\":[\"u\\u0001v\"]}"};
  auto const input_col = cudf::test::strings_column_wrapper{rows.begin(), rows.end()};
  auto const input     = cudf::strings_column_view{input_col};

  auto const result = cudf_spark_jni::from_json_to_raw_map(
    input,
    cudf_spark_jni::json_parse_options{
      .normalize_single_quotes  = default_options.normalize_single_quotes,
      .allow_leading_zeros      = default_options.allow_leading_zeros,
      .allow_nonnumeric_numbers = default_options.allow_nonnumeric_numbers,
      .allow_unquoted_control   = true});

  auto const expected = make_expected_raw_map({{{"k", "[\"a\\tb\"]"}},
                                               {{"k", "[\"a\\tb\"]"}},
                                               {{"a\bb", "v"}},
                                               {{"a\bb", "v"}},
                                               {{"k", "{\"s\":\"x\\nf\"}"}, {"c", "y\fz"}},
                                               {{"k", "{\"s\":\"x\\nf\"}"}, {"c", "y\fz"}},
                                               {{"k", "[\"u\\u0001v\"]"}},
                                               {{"k", "[\"u\\u0001v\"]"}}},
                                              all_valid(rows.size()));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, *expected);

  // Option off: rows holding a literal control byte anywhere (0, 2, 5, 6) are refused by
  // the tokenizer and nullify; rows whose controls are escaped parse fine and stay valid.
  auto const strict_result = raw_map(input);
  auto const strict_expected =
    make_expected_raw_map({{},
                           {{"k", "[\"a\\tb\"]"}},
                           {},
                           {{"a\bb", "v"}},
                           {{"k", "{\"s\":\"x\\nf\"}"}, {"c", "y\fz"}},
                           {},
                           {},
                           {{"k", "[\"u\\u0001v\"]"}}},
                          {false, true, false, true, true, false, false, true});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*strict_result, *strict_expected);
  EXPECT_EQ(strict_result->null_count(), 4);
}

// Sliced (nonzero-offset) input: slice off row 0 of a 3-row column and verify the 2-row result.
TEST_F(FromJsonTest, RawMapOpt_SlicedInput)
{
  auto const input_col =
    cudf::test::strings_column_wrapper{R"({"skip":"me"})", R"({"k":"a"})", R"({"k":"b"})"};
  auto const sliced = cudf::slice(input_col, {1, 3})[0];
  auto const input  = cudf::strings_column_view{sliced};

  auto const expected = make_expected_raw_map({{{"k", "a"}}, {{"k", "b"}}}, all_valid(2));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// The nested renderer's size accumulates in 64 bits and is clamped once at the return: at the
// representability boundary the clamp yields the saturation value (which the strings builder's
// own column-size-limit check then rejects), below it the exact sum. Pure host arithmetic -- the
// boundary is exercised without allocating any oversized data.
TEST_F(FromJsonTest, RawMapOpt_Render_CheckedSizeBoundary)
{
  using cudf_spark_jni::detail::clamp_render_size;
  auto const max  = cuda::std::numeric_limits<cudf::size_type>::max();
  auto const i64m = cuda::std::numeric_limits<int64_t>::max();
  EXPECT_EQ(clamp_render_size(0), 0);
  EXPECT_EQ(clamp_render_size(12), 12);    // a 4-byte scalar nested re-render
  EXPECT_EQ(clamp_render_size(max), max);  // exact at the boundary: representable
  EXPECT_EQ(clamp_render_size(static_cast<int64_t>(max) + 1), max);  // first past: saturates
  EXPECT_EQ(clamp_render_size(i64m), max);         // a ~720MB-string worst case stays non-negative
  EXPECT_EQ(clamp_render_size(max - 1), max - 1);  // just below the boundary stays exact
}

// The decimal-overflow pre-gate trips at dec_exp > 309 (a nonzero value is `0.<digits> *
// 10^dec_exp`, so dec_exp = 310 is already beyond finite double range regardless of the digit
// count). `1e308` (dec_exp = 309) still renders through the engine; `1e309` short-circuits to the
// quoted Infinity; a long mantissa whose dec_exp = 309 (`123e307` = 1.23e309) is gated too, while
// `123e306` (dec_exp = 308) renders finite.
TEST_F(FromJsonTest, RawMapOpt_Render_FloatExpOverflowGate)
{
  auto const input_col = cudf::test::strings_column_wrapper{
    R"({"a":1e308,"b":1e309,"c":123e306,"d":123e307,"e":1.5e308})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map({{{"a", "1.0E308"},
                                                {"b", R"("Infinity")"},
                                                {"c", "1.23E308"},
                                                {"d", R"("Infinity")"},
                                                {"e", "1.5E308"}}},
                                              all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// Exact-54-bit significands: rounding `18014398509481983.0` (2^54 - 1, an odd exact midpoint) to
// even must CARRY into the next binade -- losing the carry returns twice the value. Both signs
// pinned; JDK renders `1.8014398509481984E16` for all three of a/b/c. The neighboring non-carry
// ties (`6710886399999999999.0` odd / `6710886400000000000.0` even, both `6.7108864E18`) pin that
// the fold fires only when `keep` actually reaches 2^53.
TEST_F(FromJsonTest, RawMapOpt_Render_FloatExact54BitCarry)
{
  auto const input_col = cudf::test::strings_column_wrapper{
    R"({"a":18014398509481983.0,"b":-18014398509481983.0,"c":18014398509481984.0,)"
    R"("d":6710886399999999999.0,"e":6710886400000000000.0,"f":9007199254740991.0})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map({{{"a", "1.8014398509481984E16"},
                                                {"b", "-1.8014398509481984E16"},
                                                {"c", "1.8014398509481984E16"},
                                                {"d", "6.7108864E18"},
                                                {"e", "6.7108864E18"},
                                                {"f", "9.007199254740991E15"}}},
                                              all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map(input), *expected);
}

// Null-mask write path around warp word boundaries (< 32, == 32, > 32, > 64 rows). The first and
// last rows are null in each size so the boundary word is exercised.
TEST_F(FromJsonTest, RawMapOpt_WarpBoundaryNullMask)
{
  for (int const num_rows : {31, 32, 33, 65}) {
    SCOPED_TRACE(std::format("num_rows={}", num_rows));
    std::vector<std::string> rows(static_cast<std::size_t>(num_rows), R"({"k":"v"})");
    std::vector<bool> validity(static_cast<std::size_t>(num_rows), true);
    validity[0]                                      = false;
    validity[static_cast<std::size_t>(num_rows - 1)] = false;

    auto const input_col =
      cudf::test::strings_column_wrapper(rows.begin(), rows.end(), validity.begin());
    auto const result = raw_map(cudf::strings_column_view{input_col});
    EXPECT_EQ(result->null_count(), 2);
  }
}

// The VALUES-child null mask around 32-bit bitmask word boundaries. That mask is indexed by PAIR,
// not by row, so a one-row column still drives it arbitrarily wide; every other null-value test
// stays under a single word. The first and last pair of each size is a JSON `null`, so the
// boundary word is written from both ends.
TEST_F(FromJsonTest, RawMapOpt_WarpBoundaryValueNullMask)
{
  for (int const num_pairs : {31, 32, 33, 65}) {
    SCOPED_TRACE(std::format("num_pairs={}", num_pairs));

    std::string row = "{";
    std::vector<kv> expected_row;
    expected_row.reserve(static_cast<std::size_t>(num_pairs));
    for (int p = 0; p < num_pairs; ++p) {
      bool const is_null    = p == 0 || p == num_pairs - 1;
      auto const value_text = is_null ? std::string{"null"} : std::format(R"("v{}")", p);
      if (p > 0) { row += ","; }
      row += std::format(R"("k{}":{})", p, value_text);
      expected_row.emplace_back(
        std::format("k{}", p),
        is_null ? std::optional<std::string>{} : std::optional<std::string>{std::format("v{}", p)});
    }
    row += "}";

    auto const input_col = cudf::test::strings_column_wrapper{row};
    auto const result    = raw_map(cudf::strings_column_view{input_col});
    auto const expected  = make_expected_raw_map({expected_row}, all_valid(1));
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, *expected);

    auto const values =
      cudf::structs_column_view{cudf::lists_column_view{result->view()}.child()}.child(1);
    EXPECT_EQ(values.size(), num_pairs);
    EXPECT_EQ(values.null_count(), 2);
  }
}

// ===========================================================================
// Array path: `from_json_to_raw_map_array_values` -> LIST<STRUCT<STRING, LIST<STRING>>>.
// Each test asserts exact output via `make_expected_raw_map_array`. Element/value semantics:
//   * value = JSON array of strings -> non-null inner List<String> of de-quoted elements.
//   * value = `[]` -> empty (non-null) inner list.
//   * value = JSON `null` literal -> row KEPT, NULL inner list (mask #1).
//   * value = scalar / object (present, non-null, NOT an array) -> HARD TYPE MISMATCH: the WHOLE
//     row is nullified (Spark row-level bad-record semantics), even if other keys are valid
//     arrays.
//   * element = Spark-rendered like the string-map values: strings de-quoted and JSON-unescaped;
//     numbers re-rendered (float canonical, leading-zero strip, quoted NaN/Infinity); nested
//     object/array elements re-serialized compactly; bools byte-identical.
//   * element = literal `null` -> NULL element (mask #2); a JSON STRING "null" stays valid.
//   * element = number past the JSON parser's digit cap -> Spark BAD RECORD: the WHOLE row is
//     nullified, exactly as for a string-map value (a rejected number sitting directly as a value
//     is already covered by the hard-type-mismatch rule above).
// ===========================================================================
// Simple map-of-array: one row, one key, a 3-element string array.
TEST_F(FromJsonTest, RawMapArray_Simple)
{
  auto const input_col = cudf::test::strings_column_wrapper{R"({"k":["a","b","c"]})"};
  auto const input     = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map_array({{{"k", arr({"a", "b", "c"})}}}, all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map_array(input), *expected);
}

// Multiple keys across multiple rows.
TEST_F(FromJsonTest, RawMapArray_MultiKeyMultiRow)
{
  auto const input_col =
    cudf::test::strings_column_wrapper{R"({"a":["1"],"b":["x","y"]})", R"({"c":["p","q","r"]})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map_array(
    {{{"a", arr({"1"})}, {"b", arr({"x", "y"})}}, {{"c", arr({"p", "q", "r"})}}}, all_valid(2));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map_array(input), *expected);
}

// Empty array `[]` -> empty NON-NULL inner list.
TEST_F(FromJsonTest, RawMapArray_EmptyArray)
{
  auto const input_col = cudf::test::strings_column_wrapper{R"({"k":[]})"};
  auto const input     = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map_array({{{"k", arr({})}}}, all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map_array(input), *expected);
}

// Empty object `{}` -> empty (non-null) map row, no pairs.
TEST_F(FromJsonTest, RawMapArray_EmptyObject)
{
  auto const input_col =
    cudf::test::strings_column_wrapper{R"({"a":["1"]})", R"({})", R"({"b":["2"]})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected =
    make_expected_raw_map_array({{{"a", arr({"1"})}}, {}, {{"b", arr({"2"})}}}, all_valid(3));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map_array(input), *expected);
}

// Spark row-level bad-record semantics for non-array values:
//   * value = JSON `null` literal -> row KEPT, inner list null (mask #1).
//   * value = scalar (string/number/bool) or object (NOT an array, NOT null) -> WHOLE ROW null.
// Each case is its own row so the kept-vs-nullified rows are pinned independently. The
// `true`/`false` rows pin that a scalar boolean value takes the same hard-mismatch path as
// string/number/object. The last row is a number past the parser's digit cap sitting DIRECTLY as
// the value: it nulls the row through this same category-blind mismatch rule, never through the
// reject category, which is why the array path needs no nested-reject walk on value nodes.
TEST_F(FromJsonTest, RawMapArray_NonArrayValuesNullInnerList)
{
  auto const over_int  = digits(max_num_digits + 1);
  auto const input_col = cudf::test::strings_column_wrapper{R"({"a":null})",
                                                            R"({"a":"s"})",
                                                            R"({"a":9})",
                                                            R"({"a":{"x":"y"}})",
                                                            R"({"a":true})",
                                                            R"({"a":false})",
                                                            R"({"a":)" + over_int + "}"};
  auto const input     = cudf::strings_column_view{input_col};

  // Row 0 kept (null inner list); rows 1-6 are hard type mismatches -> whole row null. The pairs
  // of the nullified rows are ignored by `make_expected_raw_map_array`, so their content is
  // irrelevant.
  auto const expected =
    make_expected_raw_map_array({{{"a", null_arr()}},
                                 {{"a", null_arr()}},
                                 {{"a", null_arr()}},
                                 {{"a", null_arr()}},
                                 {{"a", null_arr()}},
                                 {{"a", null_arr()}},
                                 {{"a", null_arr()}}},
                                {true, false, false, false, false, false, false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map_array(input), *expected);
}

// Row-level bad-record semantics across MULTI-KEY rows: a hard type mismatch in ANY value nulls
// the entire row even when other keys hold valid arrays; a JSON `null` value keeps the row.
//   * `{"a":["x"],"b":"s"}` -> WHOLE ROW null (even though `a` is a valid array).
//   * `{"a":["x"],"b":null}` -> row KEPT: `{a:[x], b:null}`.
TEST_F(FromJsonTest, RawMapArray_TypeMismatchValueNullsRow)
{
  auto const input_col =
    cudf::test::strings_column_wrapper{R"({"a":["x"],"b":"s"})", R"({"a":["x"],"b":null})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map_array(
    {{{"a", arr({"x"})}, {"b", null_arr()}}, {{"a", arr({"x"})}, {"b", null_arr()}}},
    {false, true});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map_array(input), *expected);
}

// Array mirror of the depth semantics: a scalar sitting where `ARRAY<STRING>` needs an array
// AFTER a deep value previously slipped through un-nullified (the wrap corrupted the
// type-mismatch detection). With the parent tree kept exact by the wide-level path, the
// type-mismatch fold now nulls the row on its own.
TEST_F(FromJsonTest, RawMapArray_DeepNested_ScalarValueNullsRow)
{
  auto const input_col =
    cudf::test::strings_column_wrapper{R"({"k":[)" + deep(127) + R"(],"z":5})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map_array({{}}, {false});
  auto const result   = raw_map_array(input);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, *expected);
  EXPECT_TRUE(row_is_null(result->view(), 0));
}

// Per-row isolation on the array path: a deep ARRAY value changes nothing anywhere else in the
// batch, and the batch-mates' maps of arrays come through untouched. Row 0 uses an array
// value (`[deep(128)]`) so depth -- not a scalar type mismatch -- is the exercised mechanism.
TEST_F(FromJsonTest, RawMapArray_DeepNested_BatchIsolatesDeepRow)
{
  auto const input_col = cudf::test::strings_column_wrapper{
    R"({"k":[)" + deep(128) + "]}", R"({"x":["1"]})", R"({"y":["2"]})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map_array(
    {{{"k", arr({deep(128)})}}, {{"x", arr({"1"})}}, {{"y", arr({"2"})}}}, all_valid(3));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map_array(input), *expected);
}

// One array mixing literal `null`, the STRING "null", a number, both bools, and nested obj/array
// elements. Pins mask #2 (literal null -> null element) + rendering + de-quote together. The
// nested `{"x":1}` and `[2,3]` elements are already compact, so their re-render is
// byte-identical.
TEST_F(FromJsonTest, RawMapArray_MixedElementKinds)
{
  auto const input_col =
    cudf::test::strings_column_wrapper{R"({"k":[null,"null",123,true,false,{"x":1},[2,3]]})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map_array(
    {{{"k", arr({null_elem(), "null", "123", "true", "false", R"({"x":1})", "[2,3]"})}}},
    all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map_array(input), *expected);
}

// Already-canonical number / bool elements are byte-identical to their input text.
TEST_F(FromJsonTest, RawMapArray_NumberBoolElements)
{
  auto const input_col = cudf::test::strings_column_wrapper{R"({"k":[1,22,333,true,false]})"};
  auto const input     = cudf::strings_column_view{input_col};

  auto const expected =
    make_expected_raw_map_array({{{"k", arr({"1", "22", "333", "true", "false"})}}}, all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map_array(input), *expected);
}

// Null input row yields a NULL map row.
TEST_F(FromJsonTest, RawMapArray_NullInputRow)
{
  auto const input_col = cudf::test::strings_column_wrapper(
    {R"({"k":["a"]})", R"(unused)", R"({"k":["c"]})"}, {true, false, true});
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map_array({{{"k", arr({"a"})}}, {}, {{"k", arr({"c"})}}},
                                                    {true, false, true});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map_array(input), *expected);
}

// Empty / whitespace-only / non-object / malformed rows -> NULL map rows.
TEST_F(FromJsonTest, RawMapArray_InvalidRows)
{
  auto const input_col = cudf::test::strings_column_wrapper{
    R"({"a":["1"]})", "   ", R"(not json)", R"([1,2,3])", R"({"b":["2"]})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map_array(
    {{{"a", arr({"1"})}}, {}, {}, {}, {{"b", arr({"2"})}}}, {true, false, false, false, true});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map_array(input), *expected);
}

// Escaped quotes, backslashes, and \uXXXX escapes inside string elements are JSON-unescaped,
// matching Spark's `getText` conversion of string elements. The last element is a surrogate pair
// (U+1F600), which decodes to a single 4-byte UTF-8 character.
TEST_F(FromJsonTest, RawMapArray_EscapedElements)
{
  auto const input_col =
    cudf::test::strings_column_wrapper{R"({"k":["x\"y","p\\q","a\tb","\u4e2d","\ud83d\uDE00"]})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map_array(
    {{{"k", arr({R"(x"y)", R"(p\q)", "a\tb", "中", "\U0001F600"})}}}, all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map_array(input), *expected);
}

// Escaped and canonical elements in the SAME extraction: one escaped element opens the transform
// gate for the whole elements column, so the canonical ones beside it must still come out
// byte-identical. The literal `null` element is the sharpest case -- it stays `verbatim` with an
// EMPTY byte range, so it runs the verbatim arm on a zero-length span while mask #2 nulls the
// slot.
TEST_F(FromJsonTest, RawMapArray_Render_MixedEscapedAndVerbatim)
{
  auto const input_col =
    cudf::test::strings_column_wrapper{R"({"k":["x\"y","plain",null,123,true,""]})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map_array(
    {{{"k", arr({R"(x"y)", "plain", null_elem(), "123", "true", ""})}}}, all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map_array(input), *expected);
}

// Keys of the array-valued map are unescaped too. The array also carries an escaped element, so
// BOTH the keys gate and the elements gate of the same conversion open.
TEST_F(FromJsonTest, RawMapArray_KeyEscapes)
{
  auto const input_col = cudf::test::strings_column_wrapper{R"({"k\u00e9":["v","x\"y"]})"};
  auto const input     = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map_array({{{"ké", arr({"v", R"(x"y)"})}}}, all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map_array(input), *expected);
}

// Structural characters inside quoted string elements survive verbatim.
TEST_F(FromJsonTest, RawMapArray_StructuralCharElements)
{
  auto const input_col = cudf::test::strings_column_wrapper{R"({"k":["{}","[]",",:"]})"};
  auto const input     = cudf::strings_column_view{input_col};

  auto const expected =
    make_expected_raw_map_array({{{"k", arr({"{}", "[]", ",:"})}}}, all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map_array(input), *expected);
}

// UTF-8 / emoji in keys and elements pass through verbatim.
TEST_F(FromJsonTest, RawMapArray_Utf8)
{
  auto const input_col =
    cudf::test::strings_column_wrapper{"{\"Zipcóde\":[\"\U00029E3D\",\"\U0001F3F3\"]}"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected =
    make_expected_raw_map_array({{{"Zipcóde", arr({"\U00029E3D", "\U0001F3F3"})}}}, all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map_array(input), *expected);
}

// Single-quote normalization: with normalize_single_quotes on, `'...'` strings parse like
// `"..."`.
TEST_F(FromJsonTest, RawMapArray_SingleQuoteNormalization)
{
  auto const input_col = cudf::test::strings_column_wrapper{R"({'k':['a','b']})"};
  auto const input     = cudf::strings_column_view{input_col};

  auto const result = cudf_spark_jni::from_json_to_raw_map_array_values(
    input,
    cudf_spark_jni::json_parse_options{/*normalize_single_quotes=*/true,
                                       default_options.allow_leading_zeros,
                                       default_options.allow_nonnumeric_numbers,
                                       default_options.allow_unquoted_control});

  auto const expected = make_expected_raw_map_array({{{"k", arr({"a", "b"})}}}, all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, *expected);
}

// `normalize_single_quotes` + escaped strings: normalization rewrites the quotes before
// tokenization, so the unescape re-parse -- which rebuilds the quoted token from the byte before
// the stored range -- must still see a 1-byte double quote on each side.
TEST_F(FromJsonTest, RawMapArray_SingleQuoteNormalizationWithEscapes)
{
  auto const input_col = cudf::test::strings_column_wrapper{R"({'k':['a\tb','x\\y']})"};
  auto const input     = cudf::strings_column_view{input_col};

  auto const result = cudf_spark_jni::from_json_to_raw_map_array_values(
    input,
    cudf_spark_jni::json_parse_options{/*normalize_single_quotes=*/true,
                                       default_options.allow_leading_zeros,
                                       default_options.allow_nonnumeric_numbers,
                                       default_options.allow_unquoted_control});

  auto const expected =
    make_expected_raw_map_array({{{"k", arr({"a\tb", R"(x\y)"})}}}, all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, *expected);
}

// Leading-zeros / non-numeric-number leniency on numeric elements: lenient numbers re-render like
// the string-map values (leading zeros stripped, non-numeric spellings quoted canonical). All six
// spellings the tokenizer accepts are pinned here, as on the map side. The zero-padded run is far
// beyond int64 range, so it also pins that the element strip stays textual rather than going
// through an integer parse.
TEST_F(FromJsonTest, RawMapArray_NumericLeniency)
{
  auto const huge_digits = std::string(26, '9');
  auto const input_col   = cudf::test::strings_column_wrapper{
    R"({"k":[007,NaN,Infinity,+INF,+Infinity,-INF,-Infinity,-0,00)" + huge_digits + "]}"};
  auto const input = cudf::strings_column_view{input_col};

  auto const result = cudf_spark_jni::from_json_to_raw_map_array_values(
    input,
    cudf_spark_jni::json_parse_options{default_options.normalize_single_quotes,
                                       /*allow_leading_zeros=*/true,
                                       /*allow_nonnumeric_numbers=*/true,
                                       default_options.allow_unquoted_control});

  auto const expected = make_expected_raw_map_array({{{"k",
                                                       arr({"7",
                                                            R"("NaN")",
                                                            R"("Infinity")",
                                                            R"("Infinity")",
                                                            R"("Infinity")",
                                                            R"("-Infinity")",
                                                            R"("-Infinity")",
                                                            "0",
                                                            huge_digits})}}},
                                                    all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, *expected);
}

// Float elements re-render via Java `Double.toString` semantics; an overflow renders quoted. The
// last three carry leading zeros (`allow_leading_zeros`), which the strict parser refuses, so
// they are stripped and re-rendered from the parsed value -- and a NEGATIVE one has its sign
// re-applied to that render, landing INSIDE the quote of a quoted special.
TEST_F(FromJsonTest, RawMapArray_Render_FloatElements)
{
  auto const input_col =
    cudf::test::strings_column_wrapper{R"({"k":[1.00000,1e2,-1e309,007.5,-007.5,-007e309]})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map_array(
    {{{"k", arr({"1.0", "100.0", R"("-Infinity")", "7.5", "-7.5", R"("-Infinity")"})}}},
    all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map_array(input), *expected);
}

// Nested object/array ELEMENTS re-serialize compactly (whitespace dropped, inner strings
// re-escaped, inner lenient numbers re-rendered). The empty object and empty array elements
// close on the token immediately after their open.
TEST_F(FromJsonTest, RawMapArray_Render_NestedElements)
{
  auto const input_col =
    cudf::test::strings_column_wrapper{R"({"k":[{ "x" : 1 }, [ 2 , 3 ], { }, [ ], [007, "a b"]]})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map_array(
    {{{"k", arr({R"({"x":1})", "[2,3]", "{}", "[]", R"([7,"a b"])"})}}}, all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map_array(input), *expected);
}

// Array mirror of RawMapOpt_Render_NestedStringEscapes: the inner strings and the escaped KEY of
// a nested ELEMENT take the same unescape-then-RE-escape walk, so `\"`, `\\` and `\t` come back
// byte-identical, `\/` collapses to `/`, and BMP `\uXXXX` becomes raw UTF-8. Astral code points
// render as the Jackson-writer surrogate escape pair, never raw 4-byte UTF-8.
TEST_F(FromJsonTest, RawMapArray_Render_NestedElementStringEscapes)
{
  auto const input_col =
    cudf::test::strings_column_wrapper{R"({"k":[{"q\"k":"a\"b","bs":"p\\q",)"
                                       R"("u":"\u4e2d\u56FD","e":"\ud83d\uDE00",)"
                                       R"("sl":"x\/y","t":"a\tb"}]})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map_array(
    {{{"k",
       arr({"{\"q\\\"k\":\"a\\\"b\",\"bs\":\"p\\\\q\",\"u\":\"中国\","
            "\"e\":\"\\uD83D\\uDE00\",\"sl\":\"x/y\",\"t\":\"a\\tb\"}"})}}},
    all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map_array(input), *expected);
}

// V1 escape-validity set on the array path: the same byte-validity guarantees for an escaped
// nested OBJECT element -- an escaped quote, backslash, C0 controls, raw and escaped astral, and
// an escaped field name, all inside `Map[String, Array[String]]`.
TEST_F(FromJsonTest, RawMapArray_Render_NestedEscapeValidity)
{
  auto const input_col = cudf::test::strings_column_wrapper{
    R"({"k":[{"s":"\u0022","bs":"\u005c","c":"\u0000","d":"\u0001",)"
    "\"raw\":\"\U0001F600\","
    R"("esc":"\uD83D\uDE00","q\"n":"v"}]})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map_array(
    {{{"k",
       arr({R"({"s":"\"","bs":"\\","c":"\u0000","d":"\u0001",)"
            R"("raw":"\uD83D\uDE00","esc":"\uD83D\uDE00","q\"n":"v"})"})}}},
    all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map_array(input), *expected);
}

// Lone surrogate units inside a nested array element stay their own `\uXXXX` escapes -- never the
// invalid CESU-8 bytes the shared decoder emits. A nested element re-renders through
// `render_nested`; direct string elements unescape per-element with lone units replaced by `?`
// (RawMapArray_StringUnescape_LoneSurrogateReplacement).
TEST_F(FromJsonTest, RawMapArray_Render_NestedElementLoneSurrogates)
{
  auto const input_col =
    cudf::test::strings_column_wrapper{R"({"k":[["\uD800","\uDC00","\uD800x","\uD83D\uDE00"]]})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map_array(
    {{{"k", arr({R"(["\uD800","\uDC00","\uD800x","\uD83D\uDE00"])"})}}}, all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map_array(input), *expected);
}

// Nested element deeper than 64 levels (the in-tree `json_parser` depth cap): the token-walk
// renderer has no depth limit, so a 70-deep element must re-render, not error.
TEST_F(FromJsonTest, RawMapArray_Render_DeepNestedElement)
{
  constexpr int depth  = 70;
  auto const open      = std::string(depth, '[');
  auto const close     = std::string(depth, ']');
  auto const input_col = cudf::test::strings_column_wrapper{"{\"k\":[" + open + "1" + close + "]}"};
  auto const input     = cudf::strings_column_view{input_col};

  auto const expected =
    make_expected_raw_map_array({{{"k", arr({open + "1" + close})}}}, all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map_array(input), *expected);
}

// Array-path mirror of RawMapOpt_Render_NestedManyRows: enough rows that the nested arm of
// `transform_fn` runs across many thread blocks on the ELEMENT extraction, which passes its own
// element ranges and categories. The rendered length varies per row so a two-pass sizing mismatch
// cannot cancel out.
TEST_F(FromJsonTest, RawMapArray_Render_NestedElementsManyRows)
{
  constexpr int num_rows = 50000;
  std::vector<std::string> input_rows;
  std::vector<std::vector<kva>> expected_rows;
  input_rows.reserve(num_rows);
  expected_rows.reserve(num_rows);
  for (int r = 0; r < num_rows; ++r) {
    input_rows.push_back(std::format(R"({{"k":[{{ "a" : 00{0} }}, [ "x\ty" ]]}})", r));
    expected_rows.push_back({{"k", arr({std::format(R"({{"a":{0}}})", r), R"(["x\ty"])"})}});
  }

  auto const input_col = cudf::test::strings_column_wrapper(input_rows.begin(), input_rows.end());
  auto const expected  = make_expected_raw_map_array(expected_rows, all_valid(num_rows));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map_array(cudf::strings_column_view{input_col}), *expected);
}

// All-canonical, escape-free column (clean strings/ints/bools, an empty array): every key/element
// classifies verbatim, so the extraction takes the raw-copy fast path (the transform gate stays
// FALSE) and the output is byte-identical to the raw extraction.
TEST_F(FromJsonTest, RawMapArray_Render_FastPathAllCanonical)
{
  auto const input_col =
    cudf::test::strings_column_wrapper{R"({"a":["x","y"],"b":[],"c":[1,-2,true,false,0]})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map_array(
    {{{"a", arr({"x", "y"})}, {"b", arr({})}, {"c", arr({"1", "-2", "true", "false", "0"})}}},
    all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map_array(input), *expected);
}

// The transform path across many thread blocks on the array engine: 5,000 rows x 5 elements puts
// 25,000 elements through the two-pass materializer, far past the single block every other
// gate-opening test fits in. Every row mixes escaped, canonical, and null elements, so both arms
// of the render dispatch and the zero-length null span run at scale. The keys carry no escape, so
// the keys extraction stays on the raw-copy fast path.
TEST_F(FromJsonTest, RawMapArray_Render_MultiBlockEscaped)
{
  constexpr int num_rows = 5000;

  std::vector<std::string> rows;
  std::vector<std::vector<kva>> expected_rows;
  rows.reserve(num_rows);
  expected_rows.reserve(num_rows);

  for (int r = 0; r < num_rows; ++r) {
    rows.emplace_back(R"({"a":["x\"y","plain"],"b":["p\\q",null,42]})");
    expected_rows.push_back(
      {{"a", arr({R"(x"y)", "plain"})}, {"b", arr({R"(p\q)", null_elem(), "42"})}});
  }

  auto const input_col = cudf::test::strings_column_wrapper(rows.begin(), rows.end());
  auto const input     = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map_array(expected_rows, all_valid(num_rows));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map_array(input), *expected);
}

// Digit-cap boundary for ARRAY ELEMENTS, mirroring the string-map boundary tests: exactly
// `max_num_digits` renders, one more nullifies the whole row. Covers integers on both
// classification arms (canonical/verbatim and leading-zero-stripped) and floats on both rendering
// arms (plain and negative-with-stripped-zeros).
TEST_F(FromJsonTest, RawMapArray_Reject_ElementDigitCapBoundary)
{
  auto const at_cap_int   = digits(max_num_digits);
  auto const over_int     = digits(max_num_digits + 1);
  auto const at_cap_float = huge_float(max_num_digits);
  auto const over_float   = huge_float(max_num_digits + 1);
  auto const input_col =
    cudf::test::strings_column_wrapper{// Row 0: every arm exactly AT the cap -> all render.
                                       R"({"k":[)" + at_cap_int + ",00" + at_cap_int + "," +
                                         at_cap_float + ",-00" + at_cap_float + "]}",
                                       // Rows 1-4: one digit OVER, one arm each -> whole row null.
                                       R"({"k":[)" + over_int + "]}",
                                       R"({"k":[00)" + over_int + "]}",
                                       R"({"k":[)" + over_float + "]}",
                                       R"({"k":[-00)" + over_float + "]}"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map_array(
    {{{"k", arr({at_cap_int, at_cap_int, R"("Infinity")", R"("-Infinity")"})}}, {}, {}, {}, {}},
    {true, false, false, false, false});
  auto const result = raw_map_array(input);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, *expected);

  EXPECT_FALSE(row_is_null(result->view(), 0));
  for (cudf::size_type row = 1; row < 5; ++row) {
    SCOPED_TRACE(std::format("row={}", row));
    EXPECT_TRUE(row_is_null(result->view(), row));
  }
}

// A refused ELEMENT nullifies the whole row even when it sits among valid elements and valid
// keys, and leaves neighbouring rows untouched. The nulled row has materialized pairs, so the
// outer list would carry a non-empty null without the sanitation step --
// `CUDF_TEST_EXPECT_COLUMNS_EQUAL` compares offsets and would fail. A refused number sitting
// DIRECTLY as a value needs no case here: it is already a hard type mismatch, pinned by
// `RawMapArray_NonArrayValuesNullInnerList`.
TEST_F(FromJsonTest, RawMapArray_Reject_ElementNullsWholeRow)
{
  auto const over      = digits(max_num_digits + 1);
  auto const input_col = cudf::test::strings_column_wrapper{
    R"({"ok":["a","b"]})", R"({"good":["x"],"bad":["1",)" + over + R"(,"3"]})", R"({"ok2":["c"]})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map_array(
    {{{"ok", arr({"a", "b"})}}, {}, {{"ok2", arr({"c"})}}}, {true, false, true});
  auto const result = raw_map_array(input);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, *expected);

  EXPECT_EQ(result->null_count(), 1);
  EXPECT_FALSE(row_is_null(result->view(), 0));
  EXPECT_TRUE(row_is_null(result->view(), 1));
  EXPECT_FALSE(row_is_null(result->view(), 2));
}

// Array mirror of `RawMapOpt_Reject_RadixWithoutDigit`: a `.` with no following digit inside an
// element refuses the number, nullifying the WHOLE row like any other rejected element.
TEST_F(FromJsonTest, RawMapArray_Reject_ElementRadixWithoutDigit)
{
  auto const input_col = cudf::test::strings_column_wrapper{
    R"({"k":[1.e2]})", R"({"k":[0.e0,"ok"]})", R"({"k":[-001.e2]})", R"({"k":["fine"]})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map_array(
    {{{"k", arr({})}}, {}, {}, {{"k", arr({"fine"})}}}, {false, false, false, true});
  auto const result = raw_map_array(input);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, *expected);
  for (cudf::size_type row = 0; row < 3; ++row) {
    SCOPED_TRACE(std::format("row={}", row));
    EXPECT_TRUE(row_is_null(result->view(), row));
  }
  EXPECT_FALSE(row_is_null(result->view(), 3));
}

// Two nodes of one row can reach the SAME array-path sink bool: two refused (`1.e2`-style)
// elements aliasing the element-reject store, and a rejected element aliasing a hard
// type-mismatch value's store. Both stores fold into one `should_be_nullified` bool per row, so
// the concurrent same-value writes race unless they are atomic.
TEST_F(FromJsonTest, RawMapArray_Reject_AliasedRowFlagWrites)
{
  auto const input_col = cudf::test::strings_column_wrapper{
    R"({"a":[1.e2,0.e0],"b":false})", R"({"a":["x"],"b":1.e2})", R"({"ok":[1.e2],"clean":["y"]})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map_array({{}, {}, {}}, {false, false, false});
  auto const result   = raw_map_array(input);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, *expected);
  for (cudf::size_type row = 0; row < 3; ++row) {
    SCOPED_TRACE(std::format("row={}", row));
    EXPECT_TRUE(row_is_null(result->view(), row));
  }
}

// The element mirror of the nested-inner reject: an element that is itself a nested object/array
// holding a refused number nulls the whole row, at the cap it renders. Both classification paths
// reach the same sink, so the two engines cannot drift on where the digit cap applies.
TEST_F(FromJsonTest, RawMapArray_Reject_NestedElementInner)
{
  auto const at_cap    = digits(max_num_digits);
  auto const over      = digits(max_num_digits + 1);
  auto const input_col = cudf::test::strings_column_wrapper{R"({"k":[{"a":)" + at_cap + "}]}",
                                                            R"({"k":[{"a":)" + over + "}]}",
                                                            R"({"k":["ok",[1,)" + over + "]]}"};
  auto const input     = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map_array(
    {{{"k", arr({R"({"a":)" + at_cap + "}"})}}, {}, {}}, {true, false, false});
  auto const result = raw_map_array(input);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, *expected);

  EXPECT_EQ(result->null_count(), 2);
  EXPECT_FALSE(row_is_null(result->view(), 0));
  EXPECT_TRUE(row_is_null(result->view(), 1));
  EXPECT_TRUE(row_is_null(result->view(), 2));
}

// Whitespace around values: insignificant whitespace is not part of the element bytes. The
// expectation pins the de-quoted-string and trimmed-scalar interpretation.
TEST_F(FromJsonTest, RawMapArray_WhitespaceAroundValues)
{
  auto const input_col = cudf::test::strings_column_wrapper{R"({ "k" : [ "a" , "b" ] })"};
  auto const input     = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map_array({{{"k", arr({"a", "b"})}}}, all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map_array(input), *expected);
}

// Many keys, each with a small array.
TEST_F(FromJsonTest, RawMapArray_ManyKeys)
{
  constexpr int num_keys = 32;
  std::string obj        = "{";
  std::vector<kva> pairs;
  pairs.reserve(num_keys);
  for (int k = 0; k < num_keys; ++k) {
    auto const key = std::format("k{}", k);
    if (k > 0) { obj += ","; }
    obj += std::format(R"("{}":["v{}"])", key, k);
    pairs.emplace_back(key, arr({std::format("v{}", k)}));
  }
  obj += "}";

  auto const input_col = cudf::test::strings_column_wrapper{obj};
  auto const input     = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map_array({pairs}, all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map_array(input), *expected);
}

// Duplicate keys emit one (key, array) pair per occurrence, in textual order.
TEST_F(FromJsonTest, RawMapArray_DuplicateKeys)
{
  auto const input_col = cudf::test::strings_column_wrapper{R"({"a":["1"],"a":["2","3"]})"};
  auto const input     = cudf::strings_column_view{input_col};

  auto const expected =
    make_expected_raw_map_array({{{"a", arr({"1"})}, {"a", arr({"2", "3"})}}}, all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map_array(input), *expected);
}

// Adversarial inner-offset test: a row interleaving a 0-element array, a null inner list, a
// many-element array, and a 1-element array. Pins the inner-offset off-by-one handling exactly.
TEST_F(FromJsonTest, RawMapArray_InnerOffsetAdversarial)
{
  auto const input_col =
    cudf::test::strings_column_wrapper{R"({"a":[],"b":null,"c":["x","y","z"],"d":["w"]})"};
  auto const input = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map_array(
    {{{"a", arr({})}, {"b", null_arr()}, {"c", arr({"x", "y", "z"})}, {"d", arr({"w"})}}},
    all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map_array(input), *expected);
}

// Adversarial inner-offset test at scale: 50k rows of the same interleaved shape, for
// sanitizer race coverage on the inner-offset scatter.
TEST_F(FromJsonTest, RawMapArray_InnerOffsetAdversarialLarge)
{
  constexpr int num_rows = 50000;
  std::vector<std::string> rows;
  std::vector<std::vector<kva>> expected_rows;
  rows.reserve(num_rows);
  expected_rows.reserve(num_rows);

  for (int r = 0; r < num_rows; ++r) {
    rows.emplace_back(R"({"a":[],"b":null,"c":["x","y","z"],"d":["w"]})");
    expected_rows.push_back(
      {{"a", arr({})}, {"b", null_arr()}, {"c", arr({"x", "y", "z"})}, {"d", arr({"w"})}});
  }

  auto const input_col = cudf::test::strings_column_wrapper(rows.begin(), rows.end());
  auto const input     = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map_array(expected_rows, all_valid(num_rows));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map_array(input), *expected);
}

// Escaped and escape-free elements mixed inside every row at 50k-row scale, so both category arms
// of `transform_fn` run within the same warp. Mirrors the large-input sanitizer vehicle above.
TEST_F(FromJsonTest, RawMapArray_Render_MixedCategoriesLarge)
{
  constexpr int num_rows = 50000;
  std::vector<std::string> rows;
  std::vector<std::vector<kva>> expected_rows;
  rows.reserve(num_rows);
  expected_rows.reserve(num_rows);

  for (int r = 0; r < num_rows; ++r) {
    rows.emplace_back(R"({"a":["x","y\tz","\u00e9"],"b":["w"]})");
    expected_rows.push_back({{"a", arr({"x", "y\tz", "é"})}, {"b", arr({"w"})}});
  }

  auto const input_col = cudf::test::strings_column_wrapper(rows.begin(), rows.end());
  auto const input     = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map_array(expected_rows, all_valid(num_rows));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map_array(input), *expected);
}

// Empty input for the array function (exercises make_empty_map_array).
TEST_F(FromJsonTest, RawMapArray_EmptyInput)
{
  auto const input_col = cudf::test::strings_column_wrapper{};
  auto const input     = cudf::strings_column_view{input_col};

  auto const result = raw_map_array(input);
  EXPECT_EQ(result->size(), 0);
  ASSERT_EQ(result->type().id(), cudf::type_id::LIST);

  auto const lcv          = cudf::lists_column_view{result->view()};
  auto const structs_view = lcv.child();
  ASSERT_EQ(structs_view.type().id(), cudf::type_id::STRUCT);
  ASSERT_EQ(structs_view.num_children(), 2);
  auto const scv = cudf::structs_column_view{structs_view};
  EXPECT_EQ(scv.child(0).type().id(), cudf::type_id::STRING);  // key.
  ASSERT_EQ(scv.child(1).type().id(), cudf::type_id::LIST);    // value List<String>.
  EXPECT_EQ(cudf::lists_column_view{scv.child(1)}.child().type().id(), cudf::type_id::STRING);
}

// size_type-boundary construction: a single row with many elements, sized so the inner offset
// values stay well within int32 but exercise a large element count in one list. This does NOT
// reach overflow; it pins the wide-inner-list path.
TEST_F(FromJsonTest, RawMapArray_WideInnerList)
{
  constexpr int num_elems = 100000;
  std::string obj         = R"({"k":[)";
  std::vector<std::optional<std::string>> elems;
  elems.reserve(num_elems);
  for (int e = 0; e < num_elems; ++e) {
    if (e > 0) { obj += ","; }
    obj += std::format(R"("e{}")", e);
    elems.emplace_back(std::format("e{}", e));
  }
  obj += "]}";

  auto const input_col = cudf::test::strings_column_wrapper{obj};
  auto const input     = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map_array({{{"k", arr(std::move(elems))}}}, all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map_array(input), *expected);
}

// All-null-element array `{"k":[null,null,null]}` -> non-null inner list of three null elements
// (mask #2 all-false), exercising the degenerate `el_null_count == array_len` element path.
TEST_F(FromJsonTest, RawMapArray_AllNullElements)
{
  auto const input_col = cudf::test::strings_column_wrapper{R"({"k":[null,null,null]})"};
  auto const input     = cudf::strings_column_view{input_col};

  auto const expected = make_expected_raw_map_array(
    {{{"k", arr({null_elem(), null_elem(), null_elem()})}}}, all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map_array(input), *expected);
}

// allow_unquoted_control=true: a literal control char (tab) inside a quoted array element is
// accepted and copied verbatim into the element bytes.
TEST_F(FromJsonTest, RawMapArray_UnquotedControl)
{
  auto const input_col = cudf::test::strings_column_wrapper{"{\"k\":[\"a\tb\"]}"};
  auto const input     = cudf::strings_column_view{input_col};

  auto const result = cudf_spark_jni::from_json_to_raw_map_array_values(
    input,
    cudf_spark_jni::json_parse_options{default_options.normalize_single_quotes,
                                       default_options.allow_leading_zeros,
                                       default_options.allow_nonnumeric_numbers,
                                       /*allow_unquoted_control=*/true});

  auto const expected = make_expected_raw_map_array({{{"k", arr({"a\tb"})}}}, all_valid(1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, *expected);
}

// Sliced (nonzero-offset) input: slice off row 0 of a 3-row column and verify the 2-row result.
// Multi-level offsets (outer + inner list) make this the most off-by-one-prone path.
TEST_F(FromJsonTest, RawMapArray_SlicedInput)
{
  auto const input_col =
    cudf::test::strings_column_wrapper{R"({"skip":[]})", R"({"k":["a"]})", R"({"k":["b"]})"};
  auto const sliced = cudf::slice(input_col, {1, 3})[0];
  auto const input  = cudf::strings_column_view{sliced};

  auto const expected =
    make_expected_raw_map_array({{{"k", arr({"a"})}}, {{"k", arr({"b"})}}}, all_valid(2));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*raw_map_array(input), *expected);
}
