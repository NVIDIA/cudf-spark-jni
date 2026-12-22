/*
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "cuda_memcpy.hpp"
#include "definitions.hpp"

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/iterator_utilities.hpp>
#include <cudf_test/memory_resource_utilities.hpp>
#include <cudf_test/table_utilities.hpp>
#include <cudf_test/type_lists.hpp>

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/strings/convert/convert_floats.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/mr/callback_memory_resource.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>

#include <cuda/buffer>
#include <cuda/memory_resource>

#include <cast_string.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

using namespace cudf;

template <typename T>
struct StringToIntegerTests : public test::BaseFixture {};

struct StringToDecimalTests : public test::BaseFixture {};

struct ParseTimestampWithFormatTests : public test::BaseFixture {};

struct HexToBytesTests : public test::BaseFixture {};

struct ParseCsvDateWithFormatTests : public test::BaseFixture {};

enum class timestamp_test_api { corrected, legacy, exception, checked, csv };
constexpr timestamp_test_api timestamp_test_apis[] = {timestamp_test_api::corrected,
                                                      timestamp_test_api::legacy,
                                                      timestamp_test_api::exception,
                                                      timestamp_test_api::checked,
                                                      timestamp_test_api::csv};

std::unique_ptr<column> parse_timestamp_for_test(timestamp_test_api api,
                                                 strings_column_view input,
                                                 cuda::stream_ref stream,
                                                 cuda::mr::device_resource_ref mr)
{
  auto const format = "yyyy-MM-dd HH:mm:ss";
  if (api == timestamp_test_api::checked) {
    return cudf_spark_jni::parse_timestamp_strings_with_format_checked(
      input, format, {}, {}, stream, mr);
  }
  if (api == timestamp_test_api::csv) {
    return cudf_spark_jni::parse_csv_date_strings(input, format, {}, stream, mr);
  }
  return cudf_spark_jni::parse_timestamp_strings_with_format(input,
                                                             format,
                                                             api == timestamp_test_api::legacy,
                                                             api == timestamp_test_api::exception,
                                                             stream,
                                                             mr);
}

template <typename T>
struct StringToFloatTests : public test::BaseFixture {};

TYPED_TEST_SUITE(StringToIntegerTests, cudf::test::IntegralTypesNotBool);
TYPED_TEST_SUITE(StringToFloatTests, cudf::test::FloatingPointTypes);

TEST_F(HexToBytesTests, SparkUnhexSemantics)
{
  std::vector<std::string> values{"4142",
                                  "aF",
                                  "F",
                                  "ABC",
                                  "",
                                  "GG",
                                  "0xFF",
                                  " F",
                                  "00ff",
                                  "7F80",
                                  "00",
                                  "bad",
                                  "001122334455667788",
                                  "ignored"};
  std::vector<bool> valid(values.size(), true);
  valid.back()     = false;
  auto const input = test::strings_column_wrapper(values.begin(), values.end(), valid.begin());
  auto const actual =
    cudf_spark_jni::hex_to_bytes(cudf::strings_column_view{input}, cudf::get_default_stream());
  auto const expected =
    test::lists_column_wrapper<uint8_t>({{0x41, 0x42},
                                         {0xAF},
                                         {0x0F},
                                         {0x0A, 0xBC},
                                         {},
                                         {},
                                         {},
                                         {},
                                         {0x00, 0xFF},
                                         {0x7F, 0x80},
                                         {0x00},
                                         {0x0B, 0xAD},
                                         {0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88},
                                         {}},
                                        test::iterators::nulls_at({5, 6, 7, 13}));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(actual->view(), expected);
}

TEST_F(HexToBytesTests, SlicedInput)
{
  std::vector<std::string> values{"outside", "AB", "bad!", "ignored", "FF", "outside"};
  std::vector<bool> valid{true, true, true, false, true, true};
  auto const strings = test::strings_column_wrapper(values.begin(), values.end(), valid.begin());
  auto const sliced  = cudf::slice(strings, {1, 5})[0];
  auto const actual =
    cudf_spark_jni::hex_to_bytes(cudf::strings_column_view{sliced}, cudf::get_default_stream());
  auto const expected = test::lists_column_wrapper<uint8_t>({{0xAB}, {}, {}, {0xFF}},
                                                            test::iterators::nulls_at({1, 2}));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(actual->view(), expected);
}

TEST_F(HexToBytesTests, EmptyInput)
{
  auto const input = test::strings_column_wrapper{};
  auto const actual =
    cudf_spark_jni::hex_to_bytes(cudf::strings_column_view{input}, cudf::get_default_stream());
  auto const expected = test::lists_column_wrapper<uint8_t>{};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(actual->view(), expected);
}

TEST_F(HexToBytesTests, LongRows)
{
  std::string valid(131'073, 'A');
  std::string invalid = valid;
  invalid.back()      = 'G';
  std::vector<std::string> values{valid, invalid, "ignored"};
  std::vector<bool> input_validity{true, true, false};
  auto const input =
    test::strings_column_wrapper(values.begin(), values.end(), input_validity.begin());
  auto const actual =
    cudf_spark_jni::hex_to_bytes(cudf::strings_column_view{input}, cudf::get_default_stream());

  std::vector<uint8_t> expected_bytes(65'537, 0xAA);
  expected_bytes.front() = 0x0A;
  auto const expected_child =
    test::fixed_width_column_wrapper<uint8_t>(expected_bytes.begin(), expected_bytes.end());
  auto const expected_offsets =
    test::fixed_width_column_wrapper<cudf::size_type>{0, 65'537, 65'537, 65'537};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(actual->view().child(0), expected_offsets);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(actual->view().child(1), expected_child);
  EXPECT_EQ(actual->view().null_count(), 2);
}

TEST_F(HexToBytesTests, SlicedLongRow)
{
  std::vector<std::string> values{"outside", std::string(131'072, 'F'), "outside"};
  auto const input  = test::strings_column_wrapper(values.begin(), values.end());
  auto const sliced = cudf::slice(input, {1, 2})[0];
  auto const actual =
    cudf_spark_jni::hex_to_bytes(cudf::strings_column_view{sliced}, cudf::get_default_stream());

  std::vector<uint8_t> expected_bytes(65'536, 0xFF);
  auto const expected_child =
    test::fixed_width_column_wrapper<uint8_t>(expected_bytes.begin(), expected_bytes.end());
  auto const expected_offsets = test::fixed_width_column_wrapper<cudf::size_type>{0, 65'536};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(actual->view().child(0), expected_offsets);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(actual->view().child(1), expected_child);
  EXPECT_EQ(actual->view().null_count(), 0);
}

TEST_F(HexToBytesTests, ManyShortRows)
{
  std::vector<std::string> values(8193, "aF");
  auto const input = test::strings_column_wrapper(values.begin(), values.end());
  auto const actual =
    cudf_spark_jni::hex_to_bytes(cudf::strings_column_view{input}, cudf::get_default_stream());

  std::vector<uint8_t> expected_bytes(values.size(), 0xAF);
  auto const expected_child =
    test::fixed_width_column_wrapper<uint8_t>(expected_bytes.begin(), expected_bytes.end());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(actual->view().child(1), expected_child);
  EXPECT_EQ(actual->view().null_count(), 0);
}

TEST_F(HexToBytesTests, ManyRowsWithLongValues)
{
  std::vector<std::string> values(8193, "aF");
  values[0]        = std::string(131'073, 'A');
  values[1]        = values[0];
  values[1].back() = 'G';
  std::vector<bool> validity(values.size(), true);
  validity[2]      = false;
  auto const input = test::strings_column_wrapper(values.begin(), values.end(), validity.begin());
  auto const actual =
    cudf_spark_jni::hex_to_bytes(cudf::strings_column_view{input}, cudf::get_default_stream());

  std::vector<cudf::size_type> expected_offsets(values.size() + 1);
  for (std::size_t row = 0; row < values.size(); ++row) {
    expected_offsets[row + 1] = expected_offsets[row] + (row == 0 ? 65'537 : row < 3 ? 0 : 1);
  }
  auto expected_offsets_column = test::fixed_width_column_wrapper<cudf::size_type>(
    expected_offsets.begin(), expected_offsets.end());
  std::vector<uint8_t> expected_bytes(expected_offsets.back(), 0xAF);
  std::fill_n(expected_bytes.begin(), 65'537, 0xAA);
  expected_bytes.front() = 0x0A;
  auto expected_child =
    test::fixed_width_column_wrapper<uint8_t>(expected_bytes.begin(), expected_bytes.end());
  auto const valid_iter = test::iterators::nulls_at({1, 2});
  auto [null_mask, null_count] =
    cudf::test::detail::make_null_mask(valid_iter, valid_iter + values.size());
  auto const expected = cudf::make_lists_column(values.size(),
                                                expected_offsets_column.release(),
                                                expected_child.release(),
                                                null_count,
                                                std::move(null_mask));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(actual->view(), expected->view());
}

TEST_F(HexToBytesTests, ManyRowsWithSparseLongValues)
{
  std::vector<std::string> values(20'001, "aF");
  values[0]        = std::string(131'073, 'A');
  values[1]        = values[0];
  values[1].back() = 'G';
  std::vector<bool> validity(values.size(), true);
  validity[2]      = false;
  auto const input = test::strings_column_wrapper(values.begin(), values.end(), validity.begin());
  auto const actual =
    cudf_spark_jni::hex_to_bytes(cudf::strings_column_view{input}, cudf::get_default_stream());

  std::vector<cudf::size_type> expected_offsets(values.size() + 1);
  for (std::size_t row = 0; row < values.size(); ++row) {
    expected_offsets[row + 1] = expected_offsets[row] + (row == 0 ? 65'537 : row < 3 ? 0 : 1);
  }
  auto expected_offsets_column = test::fixed_width_column_wrapper<cudf::size_type>(
    expected_offsets.begin(), expected_offsets.end());
  std::vector<uint8_t> expected_bytes(expected_offsets.back(), 0xAF);
  std::fill_n(expected_bytes.begin(), 65'537, 0xAA);
  expected_bytes.front() = 0x0A;
  auto expected_child =
    test::fixed_width_column_wrapper<uint8_t>(expected_bytes.begin(), expected_bytes.end());
  auto const valid_iter = test::iterators::nulls_at({1, 2});
  auto [null_mask, null_count] =
    cudf::test::detail::make_null_mask(valid_iter, valid_iter + values.size());
  auto const expected = cudf::make_lists_column(values.size(),
                                                expected_offsets_column.release(),
                                                expected_child.release(),
                                                null_count,
                                                std::move(null_mask));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(actual->view(), expected->view());
}

TEST_F(HexToBytesTests, MixedLengthsAcrossChunks)
{
  // Rows of every length below `max_length` start and end at all positions within the decoder's
  // character chunks. Invalid characters appear at the first, middle, and last positions. A batch
  // of rows up to 32 characters is decoded one thread per row, and one with longer rows by chunks.
  for (int const max_length : {33, 100}) {
    SCOPED_TRACE(max_length);
    std::vector<std::string> values;
    for (int row = 0; row < 3'000; ++row) {
      auto const length = row % max_length;
      std::string value(length, ' ');
      for (int i = 0; i < length; ++i) {
        value[i] = "0123456789abcdefABCDEF"[(row + i) % 22];
      }
      if (length > 0 && row % 7 == 0) { value[(row / 7 % 3) * (length - 1) / 2] = 'g'; }
      values.push_back(value);
    }
    auto input = test::strings_column_wrapper(values.begin(), values.end()).release();
    // Null rows keep their characters, which must be ignored.
    auto const null_iter = test::iterators::nulls_at({5, 1'234, 2'999});
    auto [input_mask, input_null_count] =
      cudf::test::detail::make_null_mask(null_iter, null_iter + values.size());
    input->set_null_mask(std::move(input_mask), input_null_count);
    auto const sliced = cudf::slice(input->view(), {3, 3'000})[0];
    auto const actual =
      cudf_spark_jni::hex_to_bytes(cudf::strings_column_view{sliced}, cudf::get_default_stream());

    auto const decode = [](char value) {
      return static_cast<uint8_t>(value <= '9' ? value - '0' : (value | 0x20) - 'a' + 10);
    };
    std::vector<cudf::size_type> expected_offsets{0};
    std::vector<uint8_t> expected_bytes;
    std::vector<bool> expected_valid;
    for (std::size_t row = 3; row < values.size(); ++row) {
      auto const& value = values[row];
      auto const valid  = null_iter[row] && value.find('g') == std::string::npos;
      if (valid) {
        std::size_t i = 0;
        if (value.size() % 2 != 0) { expected_bytes.push_back(decode(value[i++])); }
        for (; i < value.size(); i += 2) {
          expected_bytes.push_back((decode(value[i]) << 4) | decode(value[i + 1]));
        }
      }
      expected_valid.push_back(valid);
      expected_offsets.push_back(expected_bytes.size());
    }
    auto expected_offsets_column = test::fixed_width_column_wrapper<cudf::size_type>(
      expected_offsets.begin(), expected_offsets.end());
    auto expected_child =
      test::fixed_width_column_wrapper<uint8_t>(expected_bytes.begin(), expected_bytes.end());
    auto [null_mask, null_count] =
      cudf::test::detail::make_null_mask(expected_valid.begin(), expected_valid.end());
    auto const expected = cudf::make_lists_column(expected_valid.size(),
                                                  expected_offsets_column.release(),
                                                  expected_child.release(),
                                                  null_count,
                                                  std::move(null_mask));
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(actual->view(), expected->view());
  }
}

TEST_F(HexToBytesTests, SlicedSparseLongRowsAtThreshold)
{
  std::vector<std::string> values(20'003, "aF");
  values[10'002]        = std::string(312, 'A');
  values[20'001]        = std::string(312, 'A');
  values[20'001].back() = 'G';
  std::vector<bool> validity(values.size(), true);
  validity[10'003]  = false;
  auto const input  = test::strings_column_wrapper(values.begin(), values.end(), validity.begin());
  auto const sliced = cudf::slice(input, {1, 20'002})[0];
  auto const actual =
    cudf_spark_jni::hex_to_bytes(cudf::strings_column_view{sliced}, cudf::get_default_stream());

  std::vector<cudf::size_type> expected_offsets(20'002);
  for (std::size_t row = 0; row < 20'001; ++row) {
    auto const row_size       = row == 10'001 ? 156 : row == 10'002 || row == 20'000 ? 0 : 1;
    expected_offsets[row + 1] = expected_offsets[row] + row_size;
  }
  auto expected_offsets_column = test::fixed_width_column_wrapper<cudf::size_type>(
    expected_offsets.begin(), expected_offsets.end());

  std::vector<uint8_t> expected_bytes(expected_offsets.back(), 0xAF);
  std::fill_n(expected_bytes.begin() + expected_offsets[10'001], 156, 0xAA);
  auto expected_child =
    test::fixed_width_column_wrapper<uint8_t>(expected_bytes.begin(), expected_bytes.end());
  auto const valid_iter = test::iterators::nulls_at({10'002, 20'000});
  auto [null_mask, null_count] =
    cudf::test::detail::make_null_mask(valid_iter, valid_iter + 20'001);
  auto const expected = cudf::make_lists_column(20'001,
                                                expected_offsets_column.release(),
                                                expected_child.release(),
                                                null_count,
                                                std::move(null_mask));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(actual->view(), expected->view());
}

TEST_F(HexToBytesTests, CompactsRowsAfterInvalidRows)
{
  // Rows found invalid while decoding are dropped from the output, so that the bytes of later
  // rows move by amounts that are not word multiples, and long rows span many copy chunks.
  std::vector<std::string> values;
  for (int row = 0; row < 60; ++row) {
    auto const length = row % 3 == 0 ? 9'001 + row : row % 3 == 1 ? 1 + row : 5'000 + row;
    std::string value(length, ' ');
    for (int i = 0; i < length; ++i) {
      value[i] = "0123456789abcdef"[(row * 7 + i) % 16];
    }
    if (row % 4 == 1) { value[length / 2] = 'x'; }
    values.push_back(value);
  }
  auto const input = test::strings_column_wrapper(values.begin(), values.end());
  auto const actual =
    cudf_spark_jni::hex_to_bytes(cudf::strings_column_view{input}, cudf::get_default_stream());

  auto const decode = [](char value) {
    return static_cast<uint8_t>(value <= '9' ? value - '0' : value - 'a' + 10);
  };
  std::vector<cudf::size_type> expected_offsets{0};
  std::vector<uint8_t> expected_bytes;
  std::vector<bool> expected_valid;
  for (auto const& value : values) {
    auto const valid = value.find('x') == std::string::npos;
    if (valid) {
      std::size_t i = 0;
      if (value.size() % 2 != 0) { expected_bytes.push_back(decode(value[i++])); }
      for (; i < value.size(); i += 2) {
        expected_bytes.push_back((decode(value[i]) << 4) | decode(value[i + 1]));
      }
    }
    expected_valid.push_back(valid);
    expected_offsets.push_back(expected_bytes.size());
  }
  auto expected_offsets_column = test::fixed_width_column_wrapper<cudf::size_type>(
    expected_offsets.begin(), expected_offsets.end());
  auto expected_child =
    test::fixed_width_column_wrapper<uint8_t>(expected_bytes.begin(), expected_bytes.end());
  auto [null_mask, null_count] =
    cudf::test::detail::make_null_mask(expected_valid.begin(), expected_valid.end());
  auto const expected = cudf::make_lists_column(values.size(),
                                                expected_offsets_column.release(),
                                                expected_child.release(),
                                                null_count,
                                                std::move(null_mask));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(actual->view(), expected->view());
}

TEST_F(ParseTimestampWithFormatTests, RejectsConflictingPolicies)
{
  auto const strings = test::strings_column_wrapper{"2024-05-06"};
  strings_column_view scv{strings};

  EXPECT_THROW(static_cast<void>(cudf_spark_jni::parse_timestamp_strings_with_format(
                 scv, "yyyy-MM-dd", true, true)),
               std::invalid_argument);
}

TEST_F(ParseTimestampWithFormatTests, ExplicitStreamAndResourceOverloads)
{
  auto const strings = test::strings_column_wrapper{"1970-01-01 00:00:01", "invalid"};
  auto const input   = strings_column_view{strings};
  auto const stream  = cudf::get_default_stream();
  auto const mr      = cudf::get_current_device_resource_ref();
  auto const expected =
    test::fixed_width_column_wrapper<timestamp_us>({1'000'000, 0}, {true, false});
  auto const with_stream = cudf_spark_jni::parse_timestamp_strings_with_format(
    input, "yyyy-MM-dd HH:mm:ss", false, false, stream);
  auto const with_resource = cudf_spark_jni::parse_timestamp_strings_with_format(
    input, "yyyy-MM-dd HH:mm:ss", false, false, stream, mr);
  auto const with_options = cudf_spark_jni::parse_timestamp_strings_with_format(
    input, "yyyy-MM-dd HH:mm:ss", false, false, {}, stream, mr);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(with_stream->view(), expected);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(with_resource->view(), expected);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(with_options->view(), expected);
}

TEST_F(ParseTimestampWithFormatTests, ExplicitJdkCompatibilityOptions)
{
  // Observed formatter options on JDK 8, 11 and 17, respectively. Keep every combination
  // covered independently of the JVM used for the Java tests.
  cudf_spark_jni::timestamp_format_parse_options const options[] = {
    {true, true, false}, {false, true, true}, {false, false, true}};
  struct sample {
    char const* format;
    char const* input;
    int64_t micros;
    bool valid[3];
  };
  // Expected values and nulls come from Spark's formatter recipe on those JDKs.
  sample const samples[] = {
    {"yyyyMMddHHmmssSXXX", "202401020304051Z", 1'704'164'645'100'000, {false, true, true}},
    {"yyyyMMddHHmmssSXXX", "20240102030405Z", 1'704'164'645'000'000, {true, true, false}},
    {"yyyy-MM-dd HH:mm:ss.SXXX",
     "2024-01-02 03:04:05.Z",
     1'704'164'645'000'000,
     {true, true, false}},
    {"yyyy-MM-dd HH:mm:ss.SSSXX",
     "2024-01-02 03:04:05.123+083001",
     1'704'134'044'123'000,
     {true, false, false}},
    {"yyyy-MM-dd HH:mm:ss.SSSXXX",
     "2024-01-02 03:04:05.123+08:30:01",
     1'704'134'044'123'000,
     {true, false, false}},
    {"yyyyMMddHHmmssS", "20240102030405", 0, {false, false, false}}};
  for (int jdk = 0; jdk < 3; ++jdk) {
    for (auto const& item : samples) {
      SCOPED_TRACE(::testing::Message()
                   << "JDK option index " << jdk << ": " << item.format << ", " << item.input);
      auto const strings = test::strings_column_wrapper{item.input};
      auto const input   = strings_column_view{strings};
      auto const expected =
        test::fixed_width_column_wrapper<timestamp_us>({item.micros}, {item.valid[jdk]});
      auto const ordinary = cudf_spark_jni::parse_timestamp_strings_with_format(
        input, item.format, false, false, options[jdk]);
      auto const checked = cudf_spark_jni::parse_timestamp_strings_with_format_checked(
        input, item.format, options[jdk], {});
      CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(ordinary->view(), expected);
      CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(checked->view(), expected);
    }
  }
}

TEST_F(ParseTimestampWithFormatTests, AmPmWithoutHour)
{
  constexpr int64_t zero    = 0;
  constexpr int64_t noon    = 43'200'000'000;
  constexpr int64_t morning = 671'000'000;
  constexpr int64_t evening = 43'871'000'000;

  auto const am_pm          = test::strings_column_wrapper{"AM", "PM", "am", "XM"};
  auto const am_pm_expected = test::fixed_width_column_wrapper<timestamp_us>(
    {zero, noon, zero, zero}, {true, true, true, false});
  for (bool const legacy : {false, true}) {
    auto const result = cudf_spark_jni::parse_timestamp_strings_with_format(
      strings_column_view{am_pm}, "a", legacy, false);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), am_pm_expected);
  }

  auto const minute_second = test::strings_column_wrapper{"11:11 AM", "11:11 PM"};
  auto const minute_second_expected =
    test::fixed_width_column_wrapper<timestamp_us>{morning, evening};
  for (bool const legacy : {false, true}) {
    auto const result = cudf_spark_jni::parse_timestamp_strings_with_format(
      strings_column_view{minute_second}, "mm:ss a", legacy, false);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), minute_second_expected);
  }

  auto const trailing_literal = test::strings_column_wrapper{"PM-", "PM-1"};
  auto const corrected_trailing =
    test::fixed_width_column_wrapper<timestamp_us>({noon, zero}, {true, false});
  auto const legacy_trailing = test::fixed_width_column_wrapper<timestamp_us>{noon, noon};
  auto const corrected       = cudf_spark_jni::parse_timestamp_strings_with_format(
    strings_column_view{trailing_literal}, "a-", false, false);
  auto const legacy = cudf_spark_jni::parse_timestamp_strings_with_format(
    strings_column_view{trailing_literal}, "a-", true, false);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(corrected->view(), corrected_trailing);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(legacy->view(), legacy_trailing);

  auto const leading_literal  = test::strings_column_wrapper{"-AM", "-PM"};
  auto const leading_expected = test::fixed_width_column_wrapper<timestamp_us>{zero, noon};
  for (bool const legacy_policy : {false, true}) {
    auto const result = cudf_spark_jni::parse_timestamp_strings_with_format(
      strings_column_view{leading_literal}, "-a", legacy_policy, false);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), leading_expected);
  }

  EXPECT_THROW(
    static_cast<void>(cudf_spark_jni::parse_csv_date_strings(strings_column_view{am_pm}, "a", {})),
    std::invalid_argument);
  EXPECT_THROW(static_cast<void>(cudf_spark_jni::parse_csv_date_strings(
                 strings_column_view{am_pm}, "yyyy-MM-dd a", {})),
               std::invalid_argument);

  for (auto const* format : {"mm:mm a", "a mm:mm", "yyyy/yyyy a"}) {
    SCOPED_TRACE(format);
    for (int policy = 0; policy < 3; ++policy) {
      EXPECT_THROW(static_cast<void>(cudf_spark_jni::parse_timestamp_strings_with_format(
                     strings_column_view{am_pm}, format, policy == 1, policy == 2)),
                   std::invalid_argument);
    }
    EXPECT_THROW(static_cast<void>(cudf_spark_jni::parse_timestamp_strings_with_format_checked(
                   strings_column_view{am_pm}, format, {}, {})),
                 std::invalid_argument);
  }
}

TEST_F(ParseTimestampWithFormatTests, AmPmWhitespaceAndDigitLiteralBoundaries)
{
  constexpr int64_t zero                = 0;
  constexpr int64_t noon                = 43'200'000'000;
  constexpr int64_t evening             = 43'871'000'000;
  constexpr int64_t legacy_short_minute = 43'271'000'000;
  auto const expect_exception           = [](char const* input, char const* format) {
    auto const strings = test::strings_column_wrapper{input};
    EXPECT_THROW(static_cast<void>(cudf_spark_jni::parse_timestamp_strings_with_format(
                   strings_column_view{strings}, format, false, true)),
                 cudf_spark_jni::cast_error);
  };

  auto const trailing_space =
    test::strings_column_wrapper{"11:11 PM ", " 11:11 PM ", "11:11 PM", "1:11 PM "};
  auto const corrected_trailing = test::fixed_width_column_wrapper<timestamp_us>(
    {evening, zero, zero, zero}, {true, false, false, false});
  auto const legacy_trailing = test::fixed_width_column_wrapper<timestamp_us>(
    {evening, evening, zero, legacy_short_minute}, {true, true, false, true});
  auto const corrected = cudf_spark_jni::parse_timestamp_strings_with_format(
    strings_column_view{trailing_space}, "mm:ss a ", false, false);
  auto const legacy = cudf_spark_jni::parse_timestamp_strings_with_format(
    strings_column_view{trailing_space}, "mm:ss a ", true, false);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(corrected->view(), corrected_trailing);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(legacy->view(), legacy_trailing);
  EXPECT_THROW(static_cast<void>(cudf_spark_jni::parse_timestamp_strings_with_format(
                 strings_column_view{trailing_space}, "mm:ss a ", false, true)),
               cudf_spark_jni::cast_error);

  auto const space_literal = test::strings_column_wrapper{" 11:11 PM", "11:11 PM"};
  auto const space_expected =
    test::fixed_width_column_wrapper<timestamp_us>({evening, zero}, {true, false});
  auto const dash_literal = test::strings_column_wrapper{" -11:11 PM", "-11:11 PM"};
  auto const dash_expected =
    test::fixed_width_column_wrapper<timestamp_us>({zero, evening}, {false, true});
  for (bool const legacy_policy : {false, true}) {
    auto const space_result = cudf_spark_jni::parse_timestamp_strings_with_format(
      strings_column_view{space_literal}, " mm:ss a", legacy_policy, false);
    auto const dash_result = cudf_spark_jni::parse_timestamp_strings_with_format(
      strings_column_view{dash_literal}, "-mm:ss a", legacy_policy, false);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(space_result->view(), space_expected);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(dash_result->view(), dash_expected);
  }
  auto const exception_space = cudf_spark_jni::parse_timestamp_strings_with_format(
    strings_column_view{space_literal}, " mm:ss a", false, true);
  auto const exception_dash = cudf_spark_jni::parse_timestamp_strings_with_format(
    strings_column_view{dash_literal}, "-mm:ss a", false, true);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(exception_space->view(), space_expected);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(exception_dash->view(), dash_expected);

  auto const numeric_literal = test::strings_column_wrapper{"111", "1112"};
  auto const corrected_numeric =
    test::fixed_width_column_wrapper<timestamp_us>({int64_t{11'000'000}, zero}, {true, false});
  auto const legacy_numeric =
    test::fixed_width_column_wrapper<timestamp_us>({zero, zero}, {false, false});
  auto const corrected_numeric_result = cudf_spark_jni::parse_timestamp_strings_with_format(
    strings_column_view{numeric_literal}, "ss1", false, false);
  auto const legacy_numeric_result = cudf_spark_jni::parse_timestamp_strings_with_format(
    strings_column_view{numeric_literal}, "ss1", true, false);
  auto const exception_numeric_result = cudf_spark_jni::parse_timestamp_strings_with_format(
    strings_column_view{numeric_literal}, "ss1", false, true);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(corrected_numeric_result->view(), corrected_numeric);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(legacy_numeric_result->view(), legacy_numeric);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(exception_numeric_result->view(), corrected_numeric);

  auto const text_literal = test::strings_column_wrapper{"PM1", "PM12"};
  auto const corrected_text =
    test::fixed_width_column_wrapper<timestamp_us>({noon, zero}, {true, false});
  auto const legacy_text           = test::fixed_width_column_wrapper<timestamp_us>{noon, noon};
  auto const corrected_text_result = cudf_spark_jni::parse_timestamp_strings_with_format(
    strings_column_view{text_literal}, "a1", false, false);
  auto const legacy_text_result = cudf_spark_jni::parse_timestamp_strings_with_format(
    strings_column_view{text_literal}, "a1", true, false);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(corrected_text_result->view(), corrected_text);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(legacy_text_result->view(), legacy_text);
  EXPECT_THROW(static_cast<void>(cudf_spark_jni::parse_timestamp_strings_with_format(
                 strings_column_view{text_literal}, "a1", false, true)),
               cudf_spark_jni::cast_error);

  auto const newline_text = test::strings_column_wrapper{"\nPM", "\nPM ", "\nPM1", " \nPM"};
  auto const corrected_newline_text = test::fixed_width_column_wrapper<timestamp_us>(
    {noon, zero, zero, zero}, {true, false, false, false});
  auto const legacy_newline_text = test::fixed_width_column_wrapper<timestamp_us>(
    {noon, noon, noon, zero}, {true, true, true, false});
  auto const corrected_newline_text_result = cudf_spark_jni::parse_timestamp_strings_with_format(
    strings_column_view{newline_text}, "\na", false, false);
  auto const legacy_newline_text_result = cudf_spark_jni::parse_timestamp_strings_with_format(
    strings_column_view{newline_text}, "\na", true, false);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(corrected_newline_text_result->view(), corrected_newline_text);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(legacy_newline_text_result->view(), legacy_newline_text);
  expect_exception("\nPM ", "\na");
  expect_exception("\nPM1", "\na");

  auto const space_newline = test::strings_column_wrapper{" \nPM", "\nPM"};
  auto const space_newline_expected =
    test::fixed_width_column_wrapper<timestamp_us>({noon, zero}, {true, false});
  for (auto const& [legacy_policy, exception_policy] :
       {std::pair{false, false}, std::pair{true, false}, std::pair{false, true}}) {
    auto const result = cudf_spark_jni::parse_timestamp_strings_with_format(
      strings_column_view{space_newline}, " \na", legacy_policy, exception_policy);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), space_newline_expected);
  }

  auto const newline_time = test::strings_column_wrapper{"\n11:11 PM", "\n1:11 PM"};
  auto const corrected_newline_time =
    test::fixed_width_column_wrapper<timestamp_us>({evening, zero}, {true, false});
  auto const legacy_newline_time =
    test::fixed_width_column_wrapper<timestamp_us>{evening, legacy_short_minute};
  auto const corrected_newline_time_result = cudf_spark_jni::parse_timestamp_strings_with_format(
    strings_column_view{newline_time}, "\nmm:ss a", false, false);
  auto const legacy_newline_time_result = cudf_spark_jni::parse_timestamp_strings_with_format(
    strings_column_view{newline_time}, "\nmm:ss a", true, false);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(corrected_newline_time_result->view(), corrected_newline_time);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(legacy_newline_time_result->view(), legacy_newline_time);
  expect_exception("\n1:11 PM", "\nmm:ss a");

  auto const numeric_first_newline = test::strings_column_wrapper{"\n11:11 PM", " \n11:11 PM"};
  auto const all_invalid =
    test::fixed_width_column_wrapper<timestamp_us>({zero, zero}, {false, false});
  for (auto const& [legacy_policy, exception_policy] :
       {std::pair{false, false}, std::pair{true, false}, std::pair{false, true}}) {
    auto const result = cudf_spark_jni::parse_timestamp_strings_with_format(
      strings_column_view{numeric_first_newline}, "mm:ss a", legacy_policy, exception_policy);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), all_invalid);
  }

  expect_exception("  11:11 PM", " mm:ss a");
  expect_exception(" 11:11 PM ", " mm:ss a");
  expect_exception("- 11:11 PM", "-mm:ss a");

  auto const text_then_numeric =
    test::strings_column_wrapper{"PM 11:11", "PM  11:11", " PM 11:11", "PM 11:11 ", "PM 11:111"};
  auto const corrected_text_then_numeric = test::fixed_width_column_wrapper<timestamp_us>(
    {evening, zero, zero, zero, zero}, {true, false, false, false, false});
  auto const legacy_text_then_numeric = test::fixed_width_column_wrapper<timestamp_us>(
    {evening, evening, zero, evening, zero}, {true, true, false, true, false});
  auto const corrected_text_then_numeric_result =
    cudf_spark_jni::parse_timestamp_strings_with_format(
      strings_column_view{text_then_numeric}, "a mm:ss", false, false);
  auto const legacy_text_then_numeric_result = cudf_spark_jni::parse_timestamp_strings_with_format(
    strings_column_view{text_then_numeric}, "a mm:ss", true, false);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(corrected_text_then_numeric_result->view(),
                                 corrected_text_then_numeric);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(legacy_text_then_numeric_result->view(), legacy_text_then_numeric);
  expect_exception("PM  11:11", "a mm:ss");
  expect_exception("PM 11:11 ", "a mm:ss");

  constexpr int64_t eleven_seconds = 11'000'000;
  auto const delimited_digit       = test::strings_column_wrapper{"11-1", "11-12"};
  auto const corrected_delimited_digit =
    test::fixed_width_column_wrapper<timestamp_us>({eleven_seconds, zero}, {true, false});
  auto const legacy_delimited_digit =
    test::fixed_width_column_wrapper<timestamp_us>{eleven_seconds, eleven_seconds};
  auto const corrected_delimited_digit_result = cudf_spark_jni::parse_timestamp_strings_with_format(
    strings_column_view{delimited_digit}, "ss-1", false, false);
  auto const legacy_delimited_digit_result = cudf_spark_jni::parse_timestamp_strings_with_format(
    strings_column_view{delimited_digit}, "ss-1", true, false);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(corrected_delimited_digit_result->view(),
                                 corrected_delimited_digit);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(legacy_delimited_digit_result->view(), legacy_delimited_digit);
  expect_exception("11-12", "ss-1");

  auto const non_terminal_digit = test::strings_column_wrapper{"111 PM", "1112 PM"};
  auto const corrected_non_terminal_digit =
    test::fixed_width_column_wrapper<timestamp_us>({int64_t{43'211'000'000}, zero}, {true, false});
  auto const corrected_non_terminal_digit_result =
    cudf_spark_jni::parse_timestamp_strings_with_format(
      strings_column_view{non_terminal_digit}, "ss1 a", false, false);
  auto const legacy_non_terminal_digit_result = cudf_spark_jni::parse_timestamp_strings_with_format(
    strings_column_view{non_terminal_digit}, "ss1 a", true, false);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(corrected_non_terminal_digit_result->view(),
                                 corrected_non_terminal_digit);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(legacy_non_terminal_digit_result->view(), all_invalid);

  auto const packed_digit = test::strings_column_wrapper{"11111", "111112"};
  auto const corrected_packed_digit =
    test::fixed_width_column_wrapper<timestamp_us>({int64_t{671'000'000}, zero}, {true, false});
  auto const corrected_packed_digit_result = cudf_spark_jni::parse_timestamp_strings_with_format(
    strings_column_view{packed_digit}, "mmss1", false, false);
  auto const legacy_packed_digit_result = cudf_spark_jni::parse_timestamp_strings_with_format(
    strings_column_view{packed_digit}, "mmss1", true, false);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(corrected_packed_digit_result->view(), corrected_packed_digit);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(legacy_packed_digit_result->view(), all_invalid);
}

TEST_F(ParseTimestampWithFormatTests, AmPmWithExtendedTokens)
{
  constexpr int64_t zero       = 0;
  auto const fraction          = test::strings_column_wrapper{"PM.123", "AM.000", "PM.12"};
  auto const fraction_expected = test::fixed_width_column_wrapper<timestamp_us>{
    int64_t{43'200'123'000}, zero, int64_t{43'200'120'000}};
  auto const fraction_result = cudf_spark_jni::parse_timestamp_strings_with_format(
    strings_column_view{fraction}, "a.SSS", false, false);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(fraction_result->view(), fraction_expected);

  auto const offset = test::strings_column_wrapper{"PM +08", "AM -05"};
  auto const offset_expected =
    test::fixed_width_column_wrapper<timestamp_us>{14'400'000'000, 18'000'000'000};
  auto const offset_result = cudf_spark_jni::parse_timestamp_strings_with_format(
    strings_column_view{offset}, "a X", false, false);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(offset_result->view(), offset_expected);

  auto const date = test::strings_column_wrapper{"1970-01-01TPM", "1970-01-01TAM"};
  auto const date_expected =
    test::fixed_width_column_wrapper<timestamp_us>{int64_t{43'200'000'000}, zero};
  auto const date_result = cudf_spark_jni::parse_timestamp_strings_with_format(
    strings_column_view{date}, "yyyy-MM-dd'T'a", false, false);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(date_result->view(), date_expected);
}

TEST_F(ParseTimestampWithFormatTests, NonzeroOffsetInputView)
{
  auto const strings = test::strings_column_wrapper({"outside",
                                                     "1970-01-01 00:00:01.123456Z",
                                                     "ignored",
                                                     "invalid",
                                                     "1970-01-01 00:00:02.000001Z",
                                                     "outside"},
                                                    {true, true, false, true, true, true});
  auto const sliced  = cudf::slice(strings, {1, 5}).front();
  ASSERT_EQ(sliced.offset(), 1);
  auto const input    = strings_column_view{sliced};
  auto const expected = test::fixed_width_column_wrapper<timestamp_us>({1'123'456, 0, 0, 2'000'001},
                                                                       {true, false, false, true});
  auto const ordinary = cudf_spark_jni::parse_timestamp_strings_with_format(
    input, "yyyy-MM-dd HH:mm:ss.SSSSSSX", false, false);
  auto const checked = cudf_spark_jni::parse_timestamp_strings_with_format_checked(
    input, "yyyy-MM-dd HH:mm:ss.SSSSSSX", {}, {});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(ordinary->view(), expected);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(checked->view(), expected);
}

TEST_F(ParseTimestampWithFormatTests, NonemptyNullRowsDoNotReportOverflow)
{
  std::vector<std::string> const values{"1970-01-01T00:00:01.123456Z",
                                        "+294247-01-10T04:00:54.775808Z",
                                        "2000-01-01T00:00:00.000000Z",
                                        "1969-12-31T23:59:59.999999Z"};
  auto const strings = test::strings_column_wrapper(values.begin(), values.end()).release();
  auto const format  = "yyyy-MM-dd'T'HH:mm:ss.SSSSSSX";
  EXPECT_THROW(static_cast<void>(cudf_spark_jni::parse_timestamp_strings_with_format_checked(
                 strings_column_view{*strings}, format, {}, {})),
               cudf_spark_jni::timestamp_parse_overflow);

  // Apply the mask after construction so null rows retain their original character ranges.
  std::vector<bool> const valid{true, false, false, true};
  auto [null_mask, null_count] = test::detail::make_null_mask(valid.begin(), valid.end());
  strings->set_null_mask(std::move(null_mask), null_count);
  auto const input           = strings_column_view{*strings};
  std::size_t expected_chars = 0;
  for (auto const& value : values) {
    expected_chars += value.size();
  }
  ASSERT_EQ(input.chars_size(cudf::get_default_stream()), expected_chars);
  auto const expected =
    test::fixed_width_column_wrapper<timestamp_us>({1'123'456, 0, 0, -1}, valid.begin());
  auto const ordinary =
    cudf_spark_jni::parse_timestamp_strings_with_format(input, format, false, false);
  auto const checked =
    cudf_spark_jni::parse_timestamp_strings_with_format_checked(input, format, {}, {});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(ordinary->view(), expected);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(checked->view(), expected);
}

TEST_F(ParseTimestampWithFormatTests, TokenUploadCompletesBeforeOutputAllocationFailure)
{
  auto const strings = test::strings_column_wrapper{"1970-01-01 00:00:01"};
  cudf::get_default_stream().sync();
  rmm::cuda_stream stream{rmm::cuda_stream::flags::non_blocking};
  rmm::mr::cuda_async_memory_resource upstream;
  for (auto const api : timestamp_test_apis) {
    SCOPED_TRACE(static_cast<int>(api));
    std::atomic<int> completed{0};
    int submitted                    = 0;
    bool output_allocation_attempted = false;
    rmm::mr::callback_memory_resource temporary_mr{
      [&](cuda::stream_ref allocation_stream, std::size_t bytes, std::size_t alignment, void*) {
        auto* ptr = upstream.allocate(allocation_stream, bytes, alignment);
        // Delay each upload without depending on the parser's allocation count. The final
        // marker must finish before output allocation can unwind host token storage.
        auto const launch_status = cudaLaunchHostFunc(
          allocation_stream.get(),
          [](void* state) {
            std::this_thread::sleep_for(std::chrono::milliseconds{100});
            static_cast<std::atomic<int>*>(state)->fetch_add(1);
          },
          &completed);
        if (launch_status != cudaSuccess) {
          upstream.deallocate(allocation_stream, ptr, bytes, alignment);
        }
        JNI_CUDA_TRY(launch_status);
        ++submitted;
        return ptr;
      },
      [&](cuda::stream_ref allocation_stream,
          void* ptr,
          std::size_t bytes,
          std::size_t alignment,
          void*) { upstream.deallocate(allocation_stream, ptr, bytes, alignment); }};
    rmm::mr::callback_memory_resource output_mr{
      [&](cuda::stream_ref, std::size_t, std::size_t, void*) -> void* {
        output_allocation_attempted = true;
        EXPECT_GT(submitted, 0);
        EXPECT_EQ(completed.load(), submitted);
        throw std::bad_alloc{};
      },
      [](cuda::stream_ref, void*, std::size_t, std::size_t, void*) {}};
    {
      test::scoped_current_device_resource current_scope{temporary_mr};
      EXPECT_THROW(static_cast<void>(parse_timestamp_for_test(
                     api, strings_column_view{strings}, stream, output_mr)),
                   std::bad_alloc);
      // Keep callback state and resources alive even when an assertion fails.
      stream.synchronize();
    }
    EXPECT_TRUE(output_allocation_attempted);
  }
}

TEST_F(ParseTimestampWithFormatTests, NonDefaultStreamUsesOutputResource)
{
  auto const strings = test::strings_column_wrapper(
    {"1970-01-01 00:00:01", "invalid", "1970-01-01 00:00:01"}, {true, true, false});
  cudf::get_default_stream().sync();
  rmm::cuda_stream stream{rmm::cuda_stream::flags::non_blocking};
  rmm::mr::cuda_async_memory_resource upstream;
  for (auto const api : timestamp_test_apis) {
    SCOPED_TRACE(static_cast<int>(api));
    bool output_allocated = false;
    rmm::mr::callback_memory_resource output_mr{
      [&](cuda::stream_ref allocation_stream, std::size_t bytes, std::size_t alignment, void*) {
        EXPECT_EQ(allocation_stream.get(), stream.value());
        output_allocated = true;
        return upstream.allocate(allocation_stream, bytes, alignment);
      },
      [&](cuda::stream_ref allocation_stream,
          void* ptr,
          std::size_t bytes,
          std::size_t alignment,
          void*) { upstream.deallocate(allocation_stream, ptr, bytes, alignment); }};
    auto const result =
      parse_timestamp_for_test(api, strings_column_view{strings}, stream, output_mr);
    stream.synchronize();
    EXPECT_TRUE(output_allocated);
    if (api == timestamp_test_api::csv) {
      auto const expected =
        test::fixed_width_column_wrapper<timestamp_D>({0, 0, 0}, {true, false, false});
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
    } else {
      auto const expected =
        test::fixed_width_column_wrapper<timestamp_us>({1'000'000, 0, 0}, {true, false, false});
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
    }
  }
}

TEST_F(ParseTimestampWithFormatTests, RegionTableValidationAndBypass)
{
  auto times   = test::fixed_width_column_wrapper<int64_t>{std::numeric_limits<int64_t>::min()};
  auto offset  = test::fixed_width_column_wrapper<int32_t>{0};
  auto entries = test::structs_column_wrapper{{times, times, offset}};
  auto offsets = test::fixed_width_column_wrapper<size_type>{0, 1};
  auto fixed   = make_lists_column(
    1, offsets.release(), entries.release(), 0, create_null_mask(0, mask_state::UNALLOCATED));
  auto empty_offsets = test::fixed_width_column_wrapper<size_type>{0, 0};
  auto rules         = make_lists_column(1,
                                 empty_offsets.release(),
                                 make_empty_column(data_type{type_id::INT32}),
                                 0,
                                 create_null_mask(0, mask_state::UNALLOCATED));
  table_view const timezone{{fixed->view(), rules->view()}};
  auto const strings  = test::strings_column_wrapper{"1970-01-01 00:00:01"};
  auto const zoned    = test::strings_column_wrapper{"1970-01-01 00:00:01Z"};
  auto const empty    = make_empty_column(data_type{type_id::STRING});
  auto const expected = test::fixed_width_column_wrapper<timestamp_us>{1'000'000};
  auto const normal   = cudf_spark_jni::parse_timestamp_strings_with_format_checked(
    strings_column_view{strings}, "yyyy-MM-dd HH:mm:ss", {}, {&timezone, 0, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(normal->view(), expected);

  for (auto const& [table, index] :
       std::vector<std::pair<table_view, size_type>>{{table_view{{fixed->view()}}, 0},
                                                     {table_view{{offset, rules->view()}}, 0},
                                                     {table_view{{fixed->view(), offset}}, 0},
                                                     {timezone, -1},
                                                     {timezone, 1}}) {
    SCOPED_TRACE(::testing::Message() << "columns=" << table.num_columns() << ", row=" << index);
    cudf_spark_jni::timestamp_parse_timezone const invalid{&table, index, 0};
    EXPECT_THROW(static_cast<void>(cudf_spark_jni::parse_timestamp_strings_with_format_checked(
                   strings_column_view{strings}, "yyyy-MM-dd HH:mm:ss", {}, invalid)),
                 cudf::logic_error);
    auto const explicit_offset = cudf_spark_jni::parse_timestamp_strings_with_format_checked(
      strings_column_view{zoned}, "yyyy-MM-dd HH:mm:ssX", {}, invalid);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(explicit_offset->view(), expected);
    auto const no_rows = cudf_spark_jni::parse_timestamp_strings_with_format_checked(
      strings_column_view{*empty}, "yyyy-MM-dd HH:mm:ss", {}, invalid);
    EXPECT_EQ(no_rows->size(), 0);
    EXPECT_EQ(no_rows->type(), data_type{type_id::TIMESTAMP_MICROSECONDS});
  }
}

TEST_F(ParseTimestampWithFormatTests, RepeatedFieldsPreserveStrictPolicyDeviation)
{
  // LEGACY matches Spark's last-value behavior. CORRECTED/EXCEPTION preserve a known
  // JNI deviation: Spark rejects conflicting repeated fields. These patterns are
  // outside the plugin's expression format allowlists.
  auto const strings           = test::strings_column_wrapper{"2020-05-01-05", "2020-05-01-06"};
  constexpr int64_t us_per_day = 86'400'000'000;
  auto const expected =
    test::fixed_width_column_wrapper<timestamp_us>({18'383 * us_per_day, 18'414 * us_per_day});
  for (bool const legacy : {false, true}) {
    auto const result = cudf_spark_jni::parse_timestamp_strings_with_format(
      strings_column_view{strings}, "yyyy-MM-dd-MM", legacy, false);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }
  auto const exception_result = cudf_spark_jni::parse_timestamp_strings_with_format(
    strings_column_view{strings}, "yyyy-MM-dd-MM", false, true);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(exception_result->view(), expected);
}

TEST_F(ParseTimestampWithFormatTests, StrictPartsRequireMatchingRepeatedFields)
{
  struct repeated_field {
    char const* pattern;
    char const* matching;
    char const* conflicting;
  };
  // First occurrences equal the default values, so the walker must track presence,
  // rather than infer it from a nondefault field value.
  repeated_field const fields[] = {{"yyyy", "1970", "1971"},
                                   {"MM", "01", "02"},
                                   {"dd", "01", "02"},
                                   {"HH", "00", "01"},
                                   {"mm", "00", "01"},
                                   {"ss", "00", "01"}};
  struct layout {
    std::string pattern;
    std::string input;
    int64_t micros;
    bool extended;
  };
  layout const layouts[] = {{"yyyy-MM-dd HH:mm:ss.SSS", "1970-01-01 00:00:00.123", 123'000, true},
                            {"yyyy-MM-dd HH:mm:ssX", "1970-01-01 00:00:00Z", 0, true},
                            {"yyyy-MM-dd'T'HH:mm:ss", "1970-01-01T00:00:00", 0, true},
                            {"yyyy-MM-dd HH:mm:ss", "1970-01-01 00:00:00", 0, false}};
  for (auto const& syntax : layouts) {
    for (auto const& field : fields) {
      auto const pattern = syntax.pattern + "/" + field.pattern + "/" + field.pattern;
      SCOPED_TRACE(pattern);
      auto const strings =
        test::strings_column_wrapper{syntax.input + "/" + field.matching + "/" + field.matching,
                                     syntax.input + "/" + field.matching + "/" + field.conflicting,
                                     syntax.input + "/" + field.conflicting + "/" + field.matching};
      auto const input    = strings_column_view{strings};
      auto const expected = test::fixed_width_column_wrapper<timestamp_us>(
        {syntax.micros, int64_t{0}, int64_t{0}}, {true, false, false});
      auto const checked =
        cudf_spark_jni::parse_timestamp_strings_with_format_checked(input, pattern, {}, {});
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(checked->view(), expected);
      if (syntax.extended) {
        auto const ordinary =
          cudf_spark_jni::parse_timestamp_strings_with_format(input, pattern, false, false);
        CUDF_TEST_EXPECT_COLUMNS_EQUAL(ordinary->view(), expected);
      }
    }
  }
}

TEST_F(ParseTimestampWithFormatTests, SlashDateUsesExactWidths)
{
  auto const strings = test::strings_column_wrapper{"1970/01/01", "1970/1/01", "1970/01/1"};
  auto const input   = strings_column_view{strings};
  auto const expected =
    test::fixed_width_column_wrapper<timestamp_us>({0, 0, 0}, {true, false, false});
  auto const checked =
    cudf_spark_jni::parse_timestamp_strings_with_format_checked(input, "yyyy/MM/dd", {}, {});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(checked->view(), expected);
  auto const corrected =
    cudf_spark_jni::parse_timestamp_strings_with_format(input, "yyyy/MM/dd", false, false);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(corrected->view(), expected);
  // LEGACY accepts the unpadded rows, so EXCEPTION reports a parser disagreement.
  EXPECT_THROW(static_cast<void>(cudf_spark_jni::parse_timestamp_strings_with_format(
                 input, "yyyy/MM/dd", false, true)),
               cudf_spark_jni::cast_error);
}

TEST_F(ParseTimestampWithFormatTests, AdjacentPartReservationIsBounded)
{
  std::string format = "yyyy";
  std::string value  = "1970";
  for (int i = 0; i < 63; ++i) {
    format += "MMdd";
    value += "0101";
  }
  auto const strings = test::strings_column_wrapper{value + "01"};
  auto const result  = cudf_spark_jni::parse_timestamp_strings_with_format_checked(
    strings_column_view{strings}, format + "MM", {}, {});
  auto const expected = test::fixed_width_column_wrapper<timestamp_us>{0};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  EXPECT_THROW(static_cast<void>(cudf_spark_jni::parse_timestamp_strings_with_format_checked(
                 strings_column_view{strings}, format + "MMdd", {}, {})),
               std::invalid_argument);
}

TEST_F(ParseCsvDateWithFormatTests, StrictInput)
{
  auto const strings = test::strings_column_wrapper({"2020-05-01",
                                                     "2020-5-1",
                                                     " 2020-05-01",
                                                     "2020-05-01 ",
                                                     "200-01-01",
                                                     "2020-05-01T10:11:12 PST",
                                                     "2020-02-30",
                                                     "2020-02-29",
                                                     "",
                                                     "+",
                                                     "-",
                                                     "2020-05-",
                                                     ""},
                                                    {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0});
  auto const result  = cudf_spark_jni::parse_csv_date_strings(
    strings_column_view{strings},
    "yyyy-MM-dd",
    {.enable_fallback = false, .trim_control_characters = true});
  auto const expected = test::fixed_width_column_wrapper<timestamp_D>(
    {18383, 0, 0, 0, 0, 0, 0, 18321, 0, 0, 0, 0, 0}, {1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
}

TEST_F(ParseCsvDateWithFormatTests, PartialFormatConsumesAllInput)
{
  auto const strings = test::strings_column_wrapper{"2020-02", "2020-02-29", "2020-2", "2020-13"};
  auto const result  = cudf_spark_jni::parse_csv_date_strings(
    strings_column_view{strings},
    "yyyy-MM",
    {.enable_fallback = false, .trim_control_characters = true});
  auto const expected =
    test::fixed_width_column_wrapper<timestamp_D>({18293, 0, 0, 0}, {1, 0, 0, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
}

TEST_F(ParseCsvDateWithFormatTests, RepeatedFieldsRequireMatchingValues)
{
  struct example {
    std::string format;
    std::string matching;
    std::string conflicting;
    int32_t days;
  };
  std::vector<example> const examples{
    {"yyyy-MM-dd-MM", "2020-05-01-05", "2020-05-01-06", 18'383},
    {"yyyy-MM-dd-MM", "2020-05-01-05", "2020-13-01-05", 18'383},
    {"yyyy-MM-dd-yyyy", "1970-01-01-1970", "1970-01-01-1971", 0},
    {"yyyy-MM-dd-MM", "1970-01-01-01", "1970-01-01-02", 0},
    {"yyyy-MM-dd-dd", "1970-01-01-01", "1970-01-01-02", 0},
    {"yyyy-MM-dd HH:mm:ss-HH", "1970-01-01 00:00:00-00", "1970-01-01 00:00:00-01", 0},
    {"yyyy-MM-dd HH:mm:ss-mm", "1970-01-01 00:00:00-00", "1970-01-01 00:00:00-01", 0},
    {"yyyy-MM-dd HH:mm:ss-ss", "1970-01-01 00:00:00-00", "1970-01-01 00:00:00-01", 0},
    {"yyyy-MM-dd-MM-MM", "1970-01-01-01-01", "1970-01-01-02-01", 0},
    {"yyyy-MM-dd-yyyy", "+02020-05-01-2020", "+02020-05-01-2021", 18'383}};
  for (auto const& e : examples) {
    SCOPED_TRACE(::testing::Message() << "format=" << e.format << ", matching=" << e.matching
                                      << ", conflicting=" << e.conflicting);
    auto const strings = test::strings_column_wrapper{e.matching, e.conflicting};
    auto const result  = cudf_spark_jni::parse_csv_date_strings(
      strings_column_view{strings},
      e.format,
      {.enable_fallback = false, .trim_control_characters = true});
    auto const expected = test::fixed_width_column_wrapper<timestamp_D>({e.days, 0}, {1, 0});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }
}

TEST_F(ParseCsvDateWithFormatTests, RepeatedFieldConflictUsesConfiguredFallback)
{
  auto const strings = test::strings_column_wrapper{
    "2020-05-01 00:00:00-01", "2020-02-30 00:00:00-01", "2020-05-01 00:00:00-00"};
  auto const strict = cudf_spark_jni::parse_csv_date_strings(
    strings_column_view{strings},
    "yyyy-MM-dd HH:mm:ss-HH",
    {.enable_fallback = false, .trim_control_characters = true});
  auto const strict_expected =
    test::fixed_width_column_wrapper<timestamp_D>({0, 0, 18'383}, {0, 0, 1});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(strict->view(), strict_expected);
  auto const fallback = cudf_spark_jni::parse_csv_date_strings(
    strings_column_view{strings},
    "yyyy-MM-dd HH:mm:ss-HH",
    {.enable_fallback = true, .trim_control_characters = true});
  auto const fallback_expected =
    test::fixed_width_column_wrapper<timestamp_D>({18'383, 0, 18'383}, {1, 0, 1});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(fallback->view(), fallback_expected);
}

TEST_F(ParseCsvDateWithFormatTests, DateTimeFormatValidatesTime)
{
  auto const strings = test::strings_column_wrapper{"2020-05-01 10:11:12",
                                                    "2020-05-01 24:00:00",
                                                    "2020-05-01T10:11:12",
                                                    "2020-05-01 10:11:12 PST",
                                                    "2020-05-01 10:11:60",
                                                    "+5881580-07-11 23:59:59",
                                                    "-5877641-06-23 00:00:00"};
  auto const result  = cudf_spark_jni::parse_csv_date_strings(
    strings_column_view{strings},
    "yyyy-MM-dd HH:mm:ss",
    {.enable_fallback = false, .trim_control_characters = true});
  auto const expected = test::fixed_width_column_wrapper<timestamp_D>(
    {18383, 0, 0, 0, 0, std::numeric_limits<int32_t>::max(), std::numeric_limits<int32_t>::min()},
    {1, 0, 0, 0, 0, 1, 1});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
}

TEST_F(ParseCsvDateWithFormatTests, SignedYearsAndEpochDayBounds)
{
  auto const strings = test::strings_column_wrapper{"0000-01-01",
                                                    "-0000-01-01",
                                                    "-0001-01-01",
                                                    "+12345-01-01",
                                                    "+02020-05-01",
                                                    "+2020-05-01",
                                                    "02020-05-01",
                                                    "+5881580-07-11",
                                                    "+5881580-07-12",
                                                    "-5877641-06-23",
                                                    "-5877641-06-22",
                                                    "+999999999-01-01"};
  auto const result  = cudf_spark_jni::parse_csv_date_strings(
    strings_column_view{strings},
    "yyyy-MM-dd",
    {.enable_fallback = false, .trim_control_characters = true});
  auto const expected =
    test::fixed_width_column_wrapper<timestamp_D>({-719528,
                                                   0,
                                                   -719893,
                                                   3789391,
                                                   18383,
                                                   0,
                                                   0,
                                                   std::numeric_limits<int32_t>::max(),
                                                   0,
                                                   std::numeric_limits<int32_t>::min(),
                                                   0,
                                                   0},
                                                  {1, 0, 1, 1, 1, 0, 0, 1, 0, 1, 0, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
}

TEST_F(ParseCsvDateWithFormatTests, IntegerYearOverflowIsNull)
{
  auto const strings = test::strings_column_wrapper{"+2147483648-05-01",
                                                    "-2147483648-05-01",
                                                    "+4294969316-05-01",
                                                    "-4294969316-05-01",
                                                    "+0000002020-05-01"};
  auto const result  = cudf_spark_jni::parse_csv_date_strings(
    strings_column_view{strings},
    "yyyy-MM-dd",
    {.enable_fallback = false, .trim_control_characters = true});
  auto const expected =
    test::fixed_width_column_wrapper<timestamp_D>({0, 0, 0, 0, 18'383}, {0, 0, 0, 0, 1});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
}

TEST_F(ParseCsvDateWithFormatTests, SliceAndEmpty)
{
  auto const strings = test::strings_column_wrapper(
    {"invalid", "2020-05-01", "", "2020-02-29", "invalid"}, {1, 1, 0, 1, 1});
  auto const views  = cudf::slice(strings, {1, 4, 0, 0, 2, 3});
  auto const result = cudf_spark_jni::parse_csv_date_strings(
    strings_column_view{views[0]},
    "yyyy-MM-dd",
    {.enable_fallback = false, .trim_control_characters = true});
  auto const expected = test::fixed_width_column_wrapper<timestamp_D>({18383, 0, 18321}, {1, 0, 1});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  auto const empty = cudf_spark_jni::parse_csv_date_strings(
    strings_column_view{views[1]},
    "yyyy-MM-dd",
    {.enable_fallback = false, .trim_control_characters = true});
  EXPECT_EQ(empty->type(), data_type{type_id::TIMESTAMP_DAYS});
  EXPECT_EQ(empty->size(), 0);
  auto const null_result = cudf_spark_jni::parse_csv_date_strings(
    strings_column_view{views[2]},
    std::nullopt,
    {.enable_fallback = true, .trim_control_characters = true});
  auto const null_expected = test::fixed_width_column_wrapper<timestamp_D>({0}, {0});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(null_result->view(), null_expected);
}

TEST_F(ParseCsvDateWithFormatTests, AllNumericFormatsUseStrictTokens)
{
  struct example {
    char const* format;
    char const* input;
    int days;
  };
  std::vector<example> const examples{{"yyyy-MM-dd", "2020-05-01", 18383},
                                      {"yyyy/MM/dd", "2020/05/01", 18383},
                                      {"yyyy-MM", "2020-05", 18383},
                                      {"yyyy/MM", "2020/05", 18383},
                                      {"dd/MM/yyyy", "01/05/2020", 18383},
                                      {"yyyy-MM-dd HH:mm:ss", "2020-05-01 10:11:12", 18383},
                                      {"MM-dd", "05-01", 120},
                                      {"MM/dd", "05/01", 120},
                                      {"dd-MM", "01-05", 120},
                                      {"dd/MM", "01/05", 120},
                                      {"MM/yyyy", "05/2020", 18383},
                                      {"MM-yyyy", "05-2020", 18383},
                                      {"MM/dd/yyyy", "05/01/2020", 18383},
                                      {"MM-dd-yyyy", "05-01-2020", 18383},
                                      {"MMyyyy", "052020", 18383},
                                      {"yyyyMMdd", "20200501", 18383}};
  for (auto const& e : examples) {
    SCOPED_TRACE(e.format);
    auto const strings = test::strings_column_wrapper{e.input, std::string(e.input) + "junk"};
    auto const result  = cudf_spark_jni::parse_csv_date_strings(
      strings_column_view{strings},
      std::string(e.format),
      {.enable_fallback = false, .trim_control_characters = true});
    auto const expected = test::fixed_width_column_wrapper<timestamp_D>({e.days, 0}, {1, 0});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }
}

TEST_F(ParseCsvDateWithFormatTests, StrictSlashDateWidths)
{
  auto const strings = test::strings_column_wrapper{
    "2020/05/01", "2020/5/01", "2020/05/1", "2020/005/01", "2020/05/001"};
  auto const result = cudf_spark_jni::parse_csv_date_strings(
    strings_column_view{strings},
    "yyyy/MM/dd",
    {.enable_fallback = false, .trim_control_characters = true});
  auto const expected =
    test::fixed_width_column_wrapper<timestamp_D>({18'383, 0, 0, 0, 0}, {1, 0, 0, 0, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
}

TEST_F(ParseCsvDateWithFormatTests, DefaultGrammarAndCsvFallback)
{
  auto const strings  = test::strings_column_wrapper{"2020",
                                                    "2020-05",
                                                    " 2020-5-1 ",
                                                    "2020-05-01T10:11:12 PST",
                                                    "200-01-01",
                                                    "\x7f"
                                                     "2020-05-01"
                                                     "\x7f",
                                                    "20GMT20-05-01",
                                                    "GMT2020"};
  auto const expected = test::fixed_width_column_wrapper<timestamp_D>(
    {18262, 18383, 18383, 18383, 0, 18383, 18383, 18262}, {1, 1, 1, 1, 0, 1, 1, 1});
  auto const result = cudf_spark_jni::parse_csv_date_strings(
    strings_column_view{strings},
    std::nullopt,
    {.enable_fallback = true, .trim_control_characters = true});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  auto const no_fallback = cudf_spark_jni::parse_csv_date_strings(
    strings_column_view{strings},
    std::nullopt,
    {.enable_fallback = false, .trim_control_characters = true});
  auto const no_fallback_expected = test::fixed_width_column_wrapper<timestamp_D>(
    {18'262, 18'383, 18'383, 18'383, 0, 18'383, 0, 0}, {1, 1, 1, 1, 0, 1, 0, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(no_fallback->view(), no_fallback_expected);
  auto const formatted = cudf_spark_jni::parse_csv_date_strings(
    strings_column_view{strings},
    "yyyy/MM/dd",
    {.enable_fallback = true, .trim_control_characters = true});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(formatted->view(), expected);
  auto const old_trim_expected = test::fixed_width_column_wrapper<timestamp_D>(
    {18262, 18383, 18383, 18383, 0, 0, 18383, 18262}, {1, 1, 1, 1, 0, 0, 1, 1});
  auto const old_trim = cudf_spark_jni::parse_csv_date_strings(
    strings_column_view{strings},
    "yyyy/MM/dd",
    {.enable_fallback = true, .trim_control_characters = false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(old_trim->view(), old_trim_expected);
}

TEST_F(ParseCsvDateWithFormatTests, CompleteDateSuffixes)
{
  struct example {
    std::string input;
    bool default_valid;
    bool fallback_valid;
    bool requires_control_trim = false;
  };
  std::vector<example> const examples{
    {"2024-01-01", true, true},
    {"2024-01-01 ", true, true},
    {"2024-01-01 x", true, true},
    {"2024-01-01Tx", true, true},
    {"2024-01-01" + std::string(1'000'000, ' ') + "x", true, true},
    {"2024-01-01\tx", false, false},
    {"2024-01-01\t", true, true},
    {"2024-01-01\x7f", true, true, true},
    {"2024-01-01\x7fx", false, false},
    {"2024-01-01GMT", false, true},
    {"2024-01-01GMTGMT x", false, true},
    {"2024-01-01GMTTx", false, true},
    {"2024-01-01\tGMT", false, true},
    {"2024-01-01GMT\tx", false, false},
    {"GMT20GMT24-01-01GMT x", false, true},
    {"2024 x", false, false},
    {"2024-01Tx", false, false},
    {"2024\t", true, true},
    {"2024-01\t", true, true},
    {"2024-02-30 x", false, false},
    {"+5881580-07-12 x", false, false}};
  std::vector<std::string> inputs;
  for (auto const& e : examples) {
    inputs.push_back(e.input);
  }
  auto const strings = test::strings_column_wrapper(inputs.begin(), inputs.end());
  // Complete and partial valid dates above all resolve to 2024-01-01.
  std::vector<int> const days(examples.size(), 19'723);
  for (bool const trim_control_characters : {false, true}) {
    SCOPED_TRACE(trim_control_characters);
    std::vector<bool> default_validity;
    std::vector<bool> fallback_validity;
    for (auto const& e : examples) {
      bool const trim_allowed = !e.requires_control_trim || trim_control_characters;
      default_validity.push_back(e.default_valid && trim_allowed);
      fallback_validity.push_back(e.fallback_valid && trim_allowed);
    }
    auto const default_expected = test::fixed_width_column_wrapper<timestamp_D>(
      days.begin(), days.end(), default_validity.begin());
    auto const default_result = cudf_spark_jni::parse_csv_date_strings(
      strings_column_view{strings},
      std::nullopt,
      {.enable_fallback = false, .trim_control_characters = trim_control_characters});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(default_result->view(), default_expected);
    auto const fallback_expected = test::fixed_width_column_wrapper<timestamp_D>(
      days.begin(), days.end(), fallback_validity.begin());
    auto const fallback_result = cudf_spark_jni::parse_csv_date_strings(
      strings_column_view{strings},
      "yyyy/MM/dd",
      {.enable_fallback = true, .trim_control_characters = trim_control_characters});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(fallback_result->view(), fallback_expected);
  }
}

TEST_F(ParseCsvDateWithFormatTests, ExtendedYearWidths)
{
  auto const strings = test::strings_column_wrapper{"+0000002020-05-01",
                                                    "-0000002020-05-01",
                                                    "+0000000000000002020-05-01",
                                                    "+00000000000000002020-05-01",
                                                    "0000002020-05-01"};
  auto const result  = cudf_spark_jni::parse_csv_date_strings(
    strings_column_view{strings},
    "yyyy-MM-dd",
    {.enable_fallback = false, .trim_control_characters = true});
  auto const expected =
    test::fixed_width_column_wrapper<timestamp_D>({18383, -1457197, 18383, 0, 0}, {1, 1, 1, 0, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
}

TEST_F(ParseCsvDateWithFormatTests, TruncationAtEveryTokenBoundary)
{
  std::vector<std::pair<std::string, std::string>> const examples{
    {"yyyy-MM-dd", "2020-05-01"},
    {"yyyy/MM/dd", "2020/05/01"},
    {"yyyy-MM", "2020-05"},
    {"yyyy/MM", "2020/05"},
    {"dd/MM/yyyy", "01/05/2020"},
    {"yyyy-MM-dd HH:mm:ss", "2020-05-01 23:59:59"},
    {"MM-dd", "05-01"},
    {"MM/dd", "05/01"},
    {"dd-MM", "01-05"},
    {"dd/MM", "01/05"},
    {"MM/yyyy", "05/2020"},
    {"MM-yyyy", "05-2020"},
    {"MM/dd/yyyy", "05/01/2020"},
    {"MM-dd-yyyy", "05-01-2020"},
    {"MMyyyy", "052020"}};
  for (auto const& [format, valid_input] : examples) {
    SCOPED_TRACE(format);
    std::vector<std::string> inputs;
    for (size_t end = 0; end < valid_input.size(); ++end) {
      inputs.push_back(valid_input.substr(0, end));
    }
    inputs.push_back(valid_input + "x");
    inputs.push_back(valid_input);
    std::vector<int32_t> days(inputs.size(), format.size() == 5 ? 120 : 18'383);
    std::vector<bool> validity(inputs.size(), false);
    validity.back()    = true;
    auto const strings = test::strings_column_wrapper(inputs.begin(), inputs.end());
    auto const expected =
      test::fixed_width_column_wrapper<timestamp_D>(days.begin(), days.end(), validity.begin());
    auto const result = cudf_spark_jni::parse_csv_date_strings(
      strings_column_view{strings},
      format,
      {.enable_fallback = false, .trim_control_characters = true});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }
}

TEST_F(ParseCsvDateWithFormatTests, PackedYearSignAndReservedDigits)
{
  auto const strings = test::strings_column_wrapper{"20200501",
                                                    "+20200501",
                                                    "+020200501",
                                                    "020200501",
                                                    "-00010501",
                                                    "-00000501",
                                                    "+00000000000000020200501",
                                                    "+000000000000000020200501",
                                                    "+21474836480501",
                                                    "2020050",
                                                    "202005011",
                                                    "20201301",
                                                    "20200230"};
  auto const result  = cudf_spark_jni::parse_csv_date_strings(
    strings_column_view{strings},
    "yyyyMMdd",
    {.enable_fallback = false, .trim_control_characters = true});
  auto const expected = test::fixed_width_column_wrapper<timestamp_D>(
    {18'383, 0, 18'383, 0, -719'773, 0, 18'383, 0, 0, 0, 0, 0, 0},
    {1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
}

TEST_F(ParseCsvDateWithFormatTests, CalendarAndTimeBoundaries)
{
  auto const strings  = test::strings_column_wrapper{"2000-02-29 00:00:00",
                                                    "1900-02-29 00:00:00",
                                                    "0000-02-29 23:59:59",
                                                    "2020-04-30 23:59:59",
                                                    "2020-04-31 23:59:59",
                                                    "2020-05-01 24:00:00",
                                                    "2020-05-01 23:60:00",
                                                    "2020-05-01 23:59:60",
                                                    "2020-05-01 -1:00:00",
                                                    "2020-05-01 00:-1:00",
                                                    "2020-05-01 00:00:-1",
                                                    "2020-00-01 00:00:00",
                                                    "2020-13-01 00:00:00",
                                                    "2020-01-00 00:00:00",
                                                    "2020-01-32 00:00:00"};
  auto const expected = test::fixed_width_column_wrapper<timestamp_D>(
    {11'016, 0, -719'469, 18'382, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0});
  auto const result = cudf_spark_jni::parse_csv_date_strings(
    strings_column_view{strings},
    "yyyy-MM-dd HH:mm:ss",
    {.enable_fallback = false, .trim_control_characters = true});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
}

TEST_F(ParseCsvDateWithFormatTests, GmtCleaningIsCaseSensitiveAndNonRecursive)
{
  auto const strings  = test::strings_column_wrapper{"GMTGMT2020-05-01GMTGMT",
                                                    "20GMT20-0GMT5-0GMT1",
                                                    "GMT",
                                                    "GMTGMT",
                                                    "GM2020-05-01",
                                                    "2020-05-01GM",
                                                    "2020-05-01G",
                                                    "gmt2020-05-01",
                                                    "GGMTMT2020-05-01",
                                                    "20GGMTMT20-05-01",
                                                    "2020-05-01GMT x",
                                                    "2020-05-01GMT\tx",
                                                    "2020-05GMT",
                                                    "2020GMT",
                                                    "2020-02-30GMT"};
  auto const expected = test::fixed_width_column_wrapper<timestamp_D>(
    {18'383, 18'383, 0, 0, 0, 0, 0, 0, 0, 0, 18'383, 0, 18'383, 18'262, 0},
    {1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0});
  for (auto const& format :
       {std::optional<std::string>{}, std::optional<std::string>{"yyyy/MM/dd"}}) {
    auto const result = cudf_spark_jni::parse_csv_date_strings(
      strings_column_view{strings},
      format,
      {.enable_fallback = true, .trim_control_characters = true});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }
}

TEST_F(ParseCsvDateWithFormatTests, AsciiAndUnicodeWhitespace)
{
  // Character.isWhitespace's ASCII members, before Spark additionally trimmed ISO controls.
  std::vector<int> const old_whitespace{9, 10, 11, 12, 13, 28, 29, 30, 31, 32};
  std::vector<std::string> inputs;
  for (int byte = 0; byte < 128; ++byte) {
    inputs.push_back(std::string(1, static_cast<char>(byte)) + "2020-05-01" +
                     std::string(1, static_cast<char>(byte)));
  }
  // Spark's trimAll works on signed bytes, so even Unicode whitespace remains untrimmed.
  for (auto const& whitespace : {"\xc2\xa0", "\xe2\x80\x83", "\xe3\x80\x80"}) {
    inputs.push_back(std::string(whitespace) + "2020-05-01" + whitespace);
  }
  auto const strings = test::strings_column_wrapper(inputs.begin(), inputs.end());
  std::vector<int32_t> const days(inputs.size(), 18'383);
  for (bool const trim_controls : {false, true}) {
    std::vector<bool> validity(inputs.size(), false);
    for (auto const byte : old_whitespace) {
      validity[byte] = true;
    }
    if (trim_controls) {
      for (int byte = 0; byte <= 32; ++byte) {
        validity[byte] = true;
      }
      validity[127] = true;
    }
    auto const expected =
      test::fixed_width_column_wrapper<timestamp_D>(days.begin(), days.end(), validity.begin());
    auto const default_result = cudf_spark_jni::parse_csv_date_strings(
      strings_column_view{strings},
      std::nullopt,
      {.enable_fallback = false, .trim_control_characters = trim_controls});
    auto const fallback_result = cudf_spark_jni::parse_csv_date_strings(
      strings_column_view{strings},
      "yyyy/MM/dd",
      {.enable_fallback = true, .trim_control_characters = trim_controls});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(default_result->view(), expected);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(fallback_result->view(), expected);
  }
}

TEST_F(ParseCsvDateWithFormatTests, NullMaskWordBoundariesAndSlices)
{
  for (int const size : {1, 31, 32, 33, 63, 64, 65, 257, 1'025}) {
    for (int const offset : {0, 1, 31}) {
      for (int const layout : {0, 1, 2, 3}) {
        SCOPED_TRACE(::testing::Message()
                     << "size=" << size << ", offset=" << offset << ", layout=" << layout);
        std::vector<std::string> inputs(size + offset + 1, "2020-05-01");
        std::vector<bool> input_validity(inputs.size(), true);
        std::vector<int32_t> const days(size, 18'383);
        std::vector<bool> validity(size, true);
        for (int i = 0; i < size; ++i) {
          // All valid, all null, all invalid, or mixed with transitions across mask words.
          bool const is_null         = layout == 1 || (layout == 3 && i % 3 == 1);
          bool const invalid         = layout == 2 || (layout == 3 && i % 3 == 2);
          input_validity[offset + i] = !is_null;
          validity[i]                = !is_null && !invalid;
          if (invalid) { inputs[offset + i] = "2020-02-30"; }
        }
        auto const strings =
          test::strings_column_wrapper(inputs.begin(), inputs.end(), input_validity.begin());
        auto const slice = cudf::slice(strings, {offset, offset + size});
        auto const expected =
          test::fixed_width_column_wrapper<timestamp_D>(days.begin(), days.end(), validity.begin());
        for (auto const& format : {std::optional<std::string>{},
                                   std::optional<std::string>{"yyyy-MM-dd"},
                                   std::optional<std::string>{"yyyy/MM/dd"}}) {
          auto const result = cudf_spark_jni::parse_csv_date_strings(
            strings_column_view{slice[0]},
            format,
            {.enable_fallback = true, .trim_control_characters = true});
          CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected);
        }
      }
    }
  }
}

TEST_F(ParseCsvDateWithFormatTests, EmptyColumnsWithAndWithoutChildren)
{
  auto const strings   = test::strings_column_wrapper{"2020-05-01"};
  auto const slices    = cudf::slice(strings, {1, 1});
  auto const childless = cudf::make_empty_column(data_type{type_id::STRING});
  for (auto const& view : {slices[0], childless->view()}) {
    for (auto const& format :
         {std::optional<std::string>{}, std::optional<std::string>{"yyyy-MM-dd"}}) {
      for (bool const fallback : {false, true}) {
        auto const result = cudf_spark_jni::parse_csv_date_strings(
          strings_column_view{view},
          format,
          {.enable_fallback = fallback, .trim_control_characters = true});
        EXPECT_EQ(result->type(), data_type{type_id::TIMESTAMP_DAYS});
        EXPECT_EQ(result->size(), 0);
        EXPECT_EQ(result->null_count(), 0);
      }
    }
  }
}

TEST_F(ParseCsvDateWithFormatTests, RejectsUnsupportedFormatsEvenForEmptyInput)
{
  auto const empty = cudf::make_empty_column(data_type{type_id::STRING});
  std::vector<std::string> const formats{"",
                                         "---",
                                         "yyy-MM-dd",
                                         "yyyyy-MM-dd",
                                         "yyyyyyyyyy-MM-dd",
                                         "yyyy-M-dd",
                                         "yyyy-MM-d",
                                         "yyyy-MMM-dd",
                                         "yyyy-MM-dd HH:mm:SS",
                                         "yyyy\xc2\xa0MM",
                                         "yyyy" + std::string(256, 'M')};
  for (auto const& format : formats) {
    SCOPED_TRACE(format);
    EXPECT_THROW((void)cudf_spark_jni::parse_csv_date_strings(
                   strings_column_view{empty->view()},
                   format,
                   {.enable_fallback = false, .trim_control_characters = true}),
                 std::invalid_argument);
  }
}

TEST_F(ParseCsvDateWithFormatTests, ExpressionOnlyPartsReportCsvDiagnostic)
{
  auto const strings = test::strings_column_wrapper{"2024-01-02"};
  for (auto const* format : {"yyyy-MM-dd HH:mm:SS", "yyyy-MM-ddXXX", "yyyy-MM-dd'T'HH:mm:ss"}) {
    SCOPED_TRACE(format);
    try {
      static_cast<void>(cudf_spark_jni::parse_csv_date_strings(
        strings_column_view{strings},
        format,
        {.enable_fallback = false, .trim_control_characters = true}));
      FAIL() << "Expression-only parts must be rejected by the CSV date parser";
    } catch (std::invalid_argument const& error) {
      std::string const message = error.what();
      EXPECT_NE(message.find("unsupported in CSV date formats"), std::string::npos);
      EXPECT_EQ(message.find("CORRECTED"), std::string::npos);
    }
  }
}

TYPED_TEST(StringToIntegerTests, Simple)
{
  auto const strings = test::strings_column_wrapper{"1", "0", "42", "null"};
  strings_column_view scv{strings};

  auto const result = cudf_spark_jni::string_to_integer(
    data_type{type_to_id<TypeParam>()}, scv, false, true, cudf::get_default_stream());

  test::fixed_width_column_wrapper<TypeParam> expected({1, 0, 42, 0}, {1, 1, 1, 0});

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
}

TYPED_TEST(StringToIntegerTests, SlicedInput)
{
  auto const strings = test::strings_column_wrapper{"outside-before", "1", "2", "outside-after"};
  auto const sliced  = cudf::slice(strings, {1, 3})[0];
  auto const sliced_strings = strings_column_view{sliced};
  auto const result         = cudf_spark_jni::string_to_integer(
    data_type{type_to_id<TypeParam>()}, sliced_strings, false, true, cudf::get_default_stream());
  auto const expected = test::fixed_width_column_wrapper<TypeParam>({1, 2}, {1, 1});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
}

TYPED_TEST(StringToIntegerTests, Ansi)
{
  auto const strings = test::strings_column_wrapper(
    {"",       "null",  "+1",      "-0",           "4.2",
     "asdf",   "98fe",  "  00012", ".--e-37602.n", "\r\r\t\n11.12380",
     "-.2",    ".3",    ".",       "+1.2",         "\n123\n456\n",
     "1 2",    "123",   "",        "1. 2",         "+    7.6",
     "  12  ", "7.6.2", "15  ",    "7  2  ",       " 8.2  ",
     "3..14",  "c0",    "\r\r",    "    ",         "+\n"},
    {0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1});
  strings_column_view scv{strings};

  constexpr bool is_signed_type = cuda::std::is_signed_v<TypeParam>;

  try {
    cudf_spark_jni::string_to_integer(
      data_type{type_to_id<TypeParam>()}, scv, true, true, cudf::get_default_stream());
    JNI_EXPECTS(false, "expected exception!");
  } catch (cudf_spark_jni::cast_error& e) {
    auto const row = [&]() {
      if constexpr (is_signed_type) {
        return 4;
      } else {
        return 2;
      }
    }();
    auto const first_error_string = [&]() {
      if constexpr (is_signed_type) {
        return "4.2";
      } else {
        return "+1";
      }
    }();

    EXPECT_EQ(e.get_row_number(), row);
    EXPECT_EQ(e.get_string_with_error(), first_error_string);
  }

  auto const result = cudf_spark_jni::string_to_integer(
    data_type{type_to_id<TypeParam>()}, scv, false, true, cudf::get_default_stream());

  test::fixed_width_column_wrapper<TypeParam> expected = []() {
    if constexpr (is_signed_type) {
      return test::fixed_width_column_wrapper<TypeParam>(
        {0, 0,   1, 0, 4, 0,  0, 12, 0, 11, 0, 0, 0, 1, 0,
         0, 123, 0, 0, 0, 12, 0, 15, 0, 8,  0, 0, 0, 0, 0},
        {0, 0, 1, 1, 1, 0, 0, 1, 0, 1, 1, 1, 1, 1, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0});
    } else {
      return test::fixed_width_column_wrapper<TypeParam>(
        {0, 0,   0, 0, 4, 0,  0, 12, 0, 11, 0, 0, 0, 0, 0,
         0, 123, 0, 0, 0, 12, 0, 15, 0, 8,  0, 0, 0, 0, 0},
        {0, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0});
    }
  }();

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
}

TYPED_TEST(StringToIntegerTests, Overflow)
{
  auto const strings = test::strings_column_wrapper({"127",
                                                     "128",
                                                     "-128",
                                                     "-129",
                                                     "255",
                                                     "256",
                                                     "32767",
                                                     "32768",
                                                     "-32768",
                                                     "-32769",
                                                     "65525",
                                                     "65536",
                                                     "2147483647",
                                                     "2147483648",
                                                     "-2147483648",
                                                     "-2147483649",
                                                     "4294967295",
                                                     "4294967296",
                                                     "-9223372036854775808",
                                                     "-9223372036854775809",
                                                     "9223372036854775807",
                                                     "9223372036854775808",
                                                     "18446744073709551615",
                                                     "18446744073709551616"});
  strings_column_view scv{strings};

  auto result = cudf_spark_jni::string_to_integer(
    data_type{type_to_id<TypeParam>()}, scv, false, true, cudf::get_default_stream());

  auto const expected = [&]() {
    if constexpr (std::is_same_v<TypeParam, int8_t>) {
      return test::fixed_width_column_wrapper<int8_t>(
        {127, 0, -128, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
        {1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0});
    } else if constexpr (std::is_same_v<TypeParam, uint8_t>) {
      return test::fixed_width_column_wrapper<uint8_t>(
        {127, 128, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
        {1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0});
    } else if constexpr (std::is_same_v<TypeParam, int16_t>) {
      return test::fixed_width_column_wrapper<int16_t>(
        {127, 128, -128, -129, 255, 256, 32767, 0, -32768, 0, 0, 0,
         0,   0,   0,    0,    0,   0,   0,     0, 0,      0, 0, 0},
        {1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0});
    } else if constexpr (std::is_same_v<TypeParam, uint16_t>) {
      return test::fixed_width_column_wrapper<uint16_t>(
        {127, 128, 0, 0, 255, 256, 32767, 32768, 0, 0, 65525, 0,
         0,   0,   0, 0, 0,   0,   0,     0,     0, 0, 0,     0},
        {1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0});
    } else if constexpr (std::is_same_v<TypeParam, int32_t>) {
      auto ret = test::fixed_width_column_wrapper<int32_t>(
        {127,   128,   -128,       -129,   255,
         256,   32767, 32768,      -32768, -32769,
         65525, 65536, 2147483647, 0,      std::numeric_limits<int32_t>::min(),
         0,     0,     0,          0,      0,
         0,     0,     0,          0},
        {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0});
      return ret;
    } else if constexpr (std::is_same_v<TypeParam, uint32_t>) {
      return test::fixed_width_column_wrapper<uint32_t>(
        {127u,        128u, 0u,     0u,     255u,        256u,        32767u, 32768u,
         0u,          0u,   65525u, 65536u, 2147483647u, 2147483648u, 0u,     0u,
         4294967295u, 0u,   0u,     0u,     0u,          0u,          0u,     0u},
        {1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0});
    } else if constexpr (std::is_same_v<TypeParam, int64_t>) {
      return test::fixed_width_column_wrapper<int64_t>(
        {127L,
         128L,
         -128L,
         -129L,
         255L,
         256L,
         32767L,
         32768L,
         -32768L,
         -32769L,
         65525L,
         65536L,
         2147483647L,
         2147483648L,
         -2147483648L,
         -2147483649L,
         4294967295L,
         4294967296L,
         std::numeric_limits<int64_t>::min(),
         0L,
         9223372036854775807L,
         0L,
         0L,
         0L},
        {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 0, 0});
    } else if constexpr (std::is_same_v<TypeParam, uint64_t>) {
      return test::fixed_width_column_wrapper<uint64_t>(
        {127UL,
         128UL,
         0UL,
         0UL,
         255UL,
         256UL,
         32767UL,
         32768UL,
         0UL,
         0UL,
         65525UL,
         65536UL,
         2147483647UL,
         2147483648UL,
         0UL,
         0UL,
         4294967295UL,
         4294967296UL,
         0UL,
         0UL,
         9223372036854775807UL,
         9223372036854775808UL,
         18446744073709551615UL,
         0UL},
        {1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0});
    }
  }();

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
}

TYPED_TEST(StringToIntegerTests, Empty)
{
  auto empty =
    std::make_unique<column>(data_type{type_id::STRING},
                             0,
                             cuda::device_buffer<std::byte>{
                               cudf::get_default_stream(), cudf::get_current_device_resource_ref()},
                             cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED),
                             0);

  auto result = cudf_spark_jni::string_to_integer(data_type{type_to_id<TypeParam>()},
                                                  strings_column_view{empty->view()},
                                                  false,
                                                  true,
                                                  cudf::get_default_stream());

  EXPECT_EQ(result->size(), 0);
  EXPECT_EQ(result->type().id(), type_to_id<TypeParam>());
}

TYPED_TEST(StringToIntegerTests, NonEmptyNulls)
{
  auto const strings           = test::strings_column_wrapper{"123", "123", "123", "123"}.release();
  auto const valids            = std::vector<bool>{true, false, true, false};
  auto [null_mask, null_count] = cudf::test::detail::make_null_mask(valids.begin(), valids.end());
  strings->set_null_mask(null_mask, null_count);

  auto const scv = strings_column_view{*strings};
  EXPECT_EQ(scv.chars_size(cudf::get_default_stream()), 12);  // make sure it has non-empty null.

  auto const result = cudf_spark_jni::string_to_integer(
    data_type{type_to_id<TypeParam>()}, scv, false, true, cudf::get_default_stream());

  test::fixed_width_column_wrapper<TypeParam> expected({123, 0, 123, 0}, {1, 0, 1, 0});

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
}

TEST_F(StringToDecimalTests, Simple)
{
  auto const strings = test::strings_column_wrapper({"1", "0", "-1"});
  strings_column_view scv{strings};

  auto const result =
    cudf_spark_jni::string_to_decimal(1, 0, scv, false, true, cudf::get_default_stream());

  test::fixed_point_column_wrapper<int32_t> expected({1, 0, -1}, {1, 1, 1}, numeric::scale_type{0});

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
}

TEST_F(StringToDecimalTests, OverPrecise)
{
  auto const strings = test::strings_column_wrapper({"123456", "999999", "-123456", "-999999"});
  strings_column_view scv{strings};

  auto const result =
    cudf_spark_jni::string_to_decimal(5, 0, scv, false, true, cudf::get_default_stream());

  test::fixed_point_column_wrapper<int32_t> expected(
    {0, 0, 0, 0}, {0, 0, 0, 0}, numeric::scale_type{0});

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
}

TEST_F(StringToDecimalTests, Rounding)
{
  auto const strings = test::strings_column_wrapper({"1.23456", "9.99999", "-1.23456", "-9.99999"});
  strings_column_view scv{strings};

  auto const result =
    cudf_spark_jni::string_to_decimal(5, -4, scv, false, true, cudf::get_default_stream());

  test::fixed_point_column_wrapper<int32_t> expected(
    {12346, 100000, -12346, -100000}, {1, 0, 1, 0}, numeric::scale_type{-4});

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
}

TEST_F(StringToDecimalTests, DecimalValues)
{
  auto const strings =
    test::strings_column_wrapper({"1.234", "0.12345", "-1.034", "-0.001234567890123456"});
  strings_column_view scv{strings};

  auto const result =
    cudf_spark_jni::string_to_decimal(6, -5, scv, false, true, cudf::get_default_stream());

  test::fixed_point_column_wrapper<int32_t> expected(
    {123400, 12345, -103400, -123}, {1, 1, 1, 1}, numeric::scale_type{-5});

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
}

TEST_F(StringToDecimalTests, ExponentalNotation)
{
  auto const strings =
    test::strings_column_wrapper({"1.234e-1", "0.12345e1", "-1.034e-2", "-0.001234567890123456e2"});
  strings_column_view scv{strings};

  auto const result =
    cudf_spark_jni::string_to_decimal(6, -5, scv, false, true, cudf::get_default_stream());

  test::fixed_point_column_wrapper<int32_t> expected(
    {12340, 123450, -1034, -12346}, {1, 1, 1, 1}, numeric::scale_type{-5});

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
}

TEST_F(StringToDecimalTests, Overflow)
{
  auto const strings =
    test::strings_column_wrapper({"123456789", "+987651342", "-1.23e8", "-1256789012"});
  strings_column_view scv{strings};

  auto const result =
    cudf_spark_jni::string_to_decimal(4, 3, scv, false, true, cudf::get_default_stream());

  // overflow, all nulls.
  test::fixed_point_column_wrapper<int32_t> expected(
    {0, 0, 0, 0}, {0, 0, 0, 0}, numeric::scale_type{3});

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
}

TEST_F(StringToDecimalTests, PositiveScale)
{
  {
    auto const strings =
      test::strings_column_wrapper({"1234e-1", "12345e1", "-1234.5678", "-0.001234567890123456e6"});
    strings_column_view scv{strings};

    auto const result =
      cudf_spark_jni::string_to_decimal(6, 2, scv, false, true, cudf::get_default_stream());

    test::fixed_point_column_wrapper<int32_t> expected(
      {1, 1235, -12, -12}, {1, 1, 1, 1}, numeric::scale_type{2});

    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }

  {
    auto const strings = test::strings_column_wrapper(
      {"813847339", "043469773", "548977048", "985946604", "325679554", "null",      "957413342",
       "541903389", "150050891", "663968655", "976832602", "757172936", "968693314", "106046331",
       "965120263", "354546567", "108127101", "339513621", "980338159", "593267777"});
    strings_column_view scv{strings};

    auto const result =
      cudf_spark_jni::string_to_decimal(8, 3, scv, false, true, cudf::get_default_stream());

    test::fixed_point_column_wrapper<int32_t> expected(
      {813847, 43470,  548977, 985947, 325680, 0,      957413, 541903, 150051, 663969,
       976833, 757173, 968693, 106046, 965120, 354547, 108127, 339514, 980338, 593268},
      {1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
      numeric::scale_type{3});

    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }
}

TEST_F(StringToDecimalTests, Edges)
{
  {
    auto const str = test::strings_column_wrapper({"123456789012345678901234567890123456.01"});
    strings_column_view scv{str};

    auto const result =
      cudf_spark_jni::string_to_decimal(38, -2, scv, false, true, cudf::get_default_stream());
    test::fixed_point_column_wrapper<__int128_t> expected(
      {(static_cast<__int128_t>(123456789012345678ull) * 1000000000000000ull +
        static_cast<__int128_t>(901234567890123ull)) *
         100000 +
       45601},
      {1},
      numeric::scale_type{-2});

    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }
  {
    auto const str = test::strings_column_wrapper({"8.483315330475049E-4"});
    strings_column_view scv{str};

    auto const result =
      cudf_spark_jni::string_to_decimal(15, -1, scv, false, true, cudf::get_default_stream());
    test::fixed_point_column_wrapper<int64_t> expected({0}, {1}, numeric::scale_type{-1});

    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }

  {
    auto const str = test::strings_column_wrapper({"8.483315330475049E-2"});
    strings_column_view scv{str};

    auto const result =
      cudf_spark_jni::string_to_decimal(15, -1, scv, false, true, cudf::get_default_stream());
    test::fixed_point_column_wrapper<int64_t> expected({1}, {1}, numeric::scale_type{-1});

    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }

  {
    auto const str = test::strings_column_wrapper({"-1.0E14"});
    strings_column_view scv{str};

    auto const result =
      cudf_spark_jni::string_to_decimal(15, -1, scv, false, true, cudf::get_default_stream());
    test::fixed_point_column_wrapper<int64_t> expected({0}, {0}, numeric::scale_type{-1});

    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }

  {
    auto const str = test::strings_column_wrapper({"-1.0E14"});
    strings_column_view scv{str};

    auto const result =
      cudf_spark_jni::string_to_decimal(16, -1, scv, false, true, cudf::get_default_stream());
    test::fixed_point_column_wrapper<int64_t> expected(
      {-1'000'000'000'000'000}, {1}, numeric::scale_type{-1});

    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }

  {
    auto const str = test::strings_column_wrapper({"8.575859E8"});
    strings_column_view scv{str};

    auto const result =
      cudf_spark_jni::string_to_decimal(15, -1, scv, false, true, cudf::get_default_stream());
    test::fixed_point_column_wrapper<int64_t> expected({8575859000}, {1}, numeric::scale_type{-1});

    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }

  {
    auto const str = test::strings_column_wrapper({"10.0"});
    strings_column_view scv{str};

    auto const result =
      cudf_spark_jni::string_to_decimal(3, -1, scv, false, true, cudf::get_default_stream());
    test::fixed_point_column_wrapper<int32_t> expected({100}, {1}, numeric::scale_type{-1});

    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }

  {
    auto const str = test::strings_column_wrapper({"1.7142857343"});
    strings_column_view scv{str};

    auto const result =
      cudf_spark_jni::string_to_decimal(9, -8, scv, false, true, cudf::get_default_stream());
    test::fixed_point_column_wrapper<int32_t> expected({171428573}, {1}, numeric::scale_type{-8});

    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }

  {
    auto const str = test::strings_column_wrapper({"1.71428573437482136712623"});
    strings_column_view scv{str};

    auto const result =
      cudf_spark_jni::string_to_decimal(9, -8, scv, false, true, cudf::get_default_stream());
    test::fixed_point_column_wrapper<int32_t> expected({171428573}, {1}, numeric::scale_type{-8});

    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);

    auto const fail_result =
      cudf_spark_jni::string_to_decimal(9, -9, scv, false, true, cudf::get_default_stream());
    test::fixed_point_column_wrapper<int32_t> null_col({0}, {0}, numeric::scale_type{-9});

    CUDF_TEST_EXPECT_COLUMNS_EQUAL(fail_result->view(), null_col);
  }

  {
    auto const str = test::strings_column_wrapper({"12.345678901"});
    strings_column_view scv{str};

    auto const result =
      cudf_spark_jni::string_to_decimal(9, -8, scv, false, true, cudf::get_default_stream());
    test::fixed_point_column_wrapper<int32_t> expected({0}, {0}, numeric::scale_type{-8});

    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }

  {
    auto const str = test::strings_column_wrapper({"0.12345678901"});
    strings_column_view scv{str};

    auto const result =
      cudf_spark_jni::string_to_decimal(6, -6, scv, false, true, cudf::get_default_stream());
    test::fixed_point_column_wrapper<int32_t> expected({123457}, {1}, numeric::scale_type{-6});

    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }

  {
    auto const str = test::strings_column_wrapper({"1.2345678901"});
    strings_column_view scv{str};

    auto const result =
      cudf_spark_jni::string_to_decimal(6, -6, scv, false, true, cudf::get_default_stream());
    test::fixed_point_column_wrapper<int32_t> expected({0}, {0}, numeric::scale_type{-6});

    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }

  {
    auto const str = test::strings_column_wrapper({"NaN", "inf", "-inf", "0"});
    strings_column_view scv{str};

    auto const result =
      cudf_spark_jni::string_to_decimal(6, 0, scv, false, true, cudf::get_default_stream());
    test::fixed_point_column_wrapper<int32_t> expected(
      {0, 0, 0, 0}, {0, 0, 0, 1}, numeric::scale_type{0});

    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }
  {
    auto const str = test::strings_column_wrapper({"1234567809"});
    strings_column_view scv{str};

    auto const result =
      cudf_spark_jni::string_to_decimal(8, 3, scv, false, true, cudf::get_default_stream());
    test::fixed_point_column_wrapper<int32_t> expected({1234568}, {1}, numeric::scale_type{3});

    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }
  {
    auto const str = test::strings_column_wrapper({"4347202159", "4347802159"});
    strings_column_view scv{str};

    auto const result =
      cudf_spark_jni::string_to_decimal(4, 6, scv, false, true, cudf::get_default_stream());
    test::fixed_point_column_wrapper<int32_t> expected(
      {4347, 4348}, {1, 1}, numeric::scale_type{6});

    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }
}

TEST_F(StringToDecimalTests, Empty)
{
  auto empty =
    std::make_unique<column>(data_type{type_id::STRING},
                             0,
                             cuda::device_buffer<std::byte>{
                               cudf::get_default_stream(), cudf::get_current_device_resource_ref()},
                             cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED),
                             0);

  auto const result = cudf_spark_jni::string_to_decimal(
    8, 2, strings_column_view{empty->view()}, false, true, cudf::get_default_stream());

  EXPECT_EQ(result->size(), 0);
  EXPECT_EQ(result->type().id(), type_id::DECIMAL32);
  EXPECT_EQ(result->type().scale(), 2);
}

TEST_F(StringToDecimalTests, MismatchedJsonQuoteCountsThrows)
{
  auto const strings      = test::strings_column_wrapper{"0", "0"};
  auto const scv          = strings_column_view{strings};
  auto const stream       = cudf::get_default_stream();
  auto short_quote_counts = rmm::device_uvector<int8_t>(1, stream);
  auto long_quote_counts  = rmm::device_uvector<int8_t>(3, stream);

  EXPECT_THROW(
    static_cast<void>(cudf_spark_jni::string_to_decimal(
      1, 0, scv, false, false, cudf::device_span<int8_t const>{short_quote_counts}, stream)),
    cudf::logic_error);
  EXPECT_THROW(
    static_cast<void>(cudf_spark_jni::string_to_decimal(
      1, 0, scv, false, false, cudf::device_span<int8_t const>{long_quote_counts}, stream)),
    cudf::logic_error);
}

TEST_F(StringToDecimalTests, ExtremeExponentCarryDoesNotOverflowPosition)
{
  auto const stream  = cudf::get_default_stream();
  auto const strings = test::strings_column_wrapper{"9.9e2147483646"};
  auto const result =
    cudf_spark_jni::string_to_decimal(1, 0, strings_column_view{strings}, false, false, stream);
  auto const expected = test::fixed_point_column_wrapper<int32_t>({0}, {0}, numeric::scale_type{0});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
}

TEST_F(StringToDecimalTests, ZeroAtExtremeExponentMatchesSpark)
{
  auto const stream  = cudf::get_default_stream();
  auto const strings = test::strings_column_wrapper{"0e2147483647", "0e2147483646"};
  auto const result =
    cudf_spark_jni::string_to_decimal(1, 0, strings_column_view{strings}, false, false, stream);
  auto const expected =
    test::fixed_point_column_wrapper<int32_t>({0, 0}, {1, 1}, numeric::scale_type{0});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
}

TEST_F(StringToDecimalTests, DigitlessMantissaIsInvalid)
{
  auto const stream  = cudf::get_default_stream();
  auto const strings = test::strings_column_wrapper{".", "e", "E2"};
  auto const result =
    cudf_spark_jni::string_to_decimal(1, 0, strings_column_view{strings}, false, false, stream);
  auto const expected =
    test::fixed_point_column_wrapper<int32_t>({0, 0, 0}, {0, 0, 0}, numeric::scale_type{0});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
}

TEST_F(StringToDecimalTests, SlicedInput)
{
  auto const stream = cudf::get_default_stream();
  auto const strings =
    test::strings_column_wrapper{"outside-before", "0e2147483647", "7", "outside-after"};
  auto const sliced = cudf::slice(strings, {1, 3})[0];
  auto const result =
    cudf_spark_jni::string_to_decimal(1, 0, strings_column_view{sliced}, false, false, stream);
  auto const expected =
    test::fixed_point_column_wrapper<int32_t>({0, 7}, {1, 1}, numeric::scale_type{0});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
}

TEST_F(StringToDecimalTests, JsonZeroExponent)
{
  auto const stream = cudf::get_default_stream();
  std::vector<std::string> const string_values{"0e2147483647",
                                               "-0.00e2147483647",
                                               "0e2147483647",
                                               "+0e2147483647",
                                               "+0e2147483647",
                                               "0.e2147483647",
                                               ".0e2147483647",
                                               "0.01e2147483647"};
  auto const strings = test::strings_column_wrapper(string_values.begin(), string_values.end());
  auto const quote_counts = test::fixed_width_column_wrapper<int8_t>{0, 0, 2, 0, 2, 0, 0, 0};
  cudf::column_view const quote_counts_view = quote_counts;
  auto const quote_counts_span              = cudf::device_span<int8_t const>{
    quote_counts_view.data<int8_t>(), static_cast<std::size_t>(quote_counts_view.size())};
  auto const result = cudf_spark_jni::string_to_decimal(
    1, 0, strings_column_view{strings}, false, false, quote_counts_span, stream);
  auto const expected = test::fixed_point_column_wrapper<int32_t>(
    {0, 0, 0, 0, 0, 0, 0, 0}, {1, 1, 1, 0, 1, 0, 0, 0}, numeric::scale_type{0});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
}

TEST_F(StringToDecimalTests, NonEmptyNulls)
{
  auto const strings =
    test::strings_column_wrapper{"1.23456", "1.23456", "1.23456", "1.23456"}.release();
  auto const valids            = std::vector<bool>{true, false, true, false};
  auto [null_mask, null_count] = cudf::test::detail::make_null_mask(valids.begin(), valids.end());
  strings->set_null_mask(null_mask, null_count);

  auto const scv = strings_column_view{*strings};
  EXPECT_EQ(scv.chars_size(cudf::get_default_stream()), 28);  // make sure it has non-empty null.

  auto const result =
    cudf_spark_jni::string_to_decimal(6, -5, scv, false, true, cudf::get_default_stream());

  test::fixed_point_column_wrapper<int32_t> expected(
    {123456, 0, 123456, 0}, {1, 0, 1, 0}, numeric::scale_type{-5});

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
}

TYPED_TEST(StringToFloatTests, Simple)
{
  cudf::test::strings_column_wrapper in{"-1.8946e-10",
                                        "0001",
                                        "0000.123",
                                        "123",
                                        "123.45",
                                        "45.123",
                                        "-45.123",
                                        "0.45123",
                                        "-0.45123",
                                        "999999999999999999999",
                                        "99999999999999999999",
                                        "9999999999999999999",
                                        "18446744073709551609",
                                        "18446744073709551610",
                                        "18446744073709551619999999999999",
                                        "-18446744073709551609",
                                        "-18446744073709551610",
                                        "-184467440737095516199999999999997"};

  auto const valid_iter = cudf::test::iterators::no_nulls();
  auto expected =
    cudf::strings::to_floats(strings_column_view(in), cudf::data_type{type_to_id<TypeParam>()});
  auto [null_mask, null_count] =
    cudf::test::detail::make_null_mask(valid_iter, valid_iter + expected->size());
  expected->set_null_mask(std::move(null_mask), null_count);

  auto const result = cudf_spark_jni::string_to_float(
    data_type{type_to_id<TypeParam>()}, strings_column_view{in}, false, cudf::get_default_stream());

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected->view());
}

TYPED_TEST(StringToFloatTests, SlicedInput)
{
  auto const strings =
    test::strings_column_wrapper{"outside-before", "1.5", "-2.25", "outside-after"};
  auto const sliced         = cudf::slice(strings, {1, 3})[0];
  auto const sliced_strings = strings_column_view{sliced};
  auto const result         = cudf_spark_jni::string_to_float(
    data_type{type_to_id<TypeParam>()}, sliced_strings, false, cudf::get_default_stream());
  auto const expected = test::fixed_width_column_wrapper<TypeParam>(
    {static_cast<TypeParam>(1.5), static_cast<TypeParam>(-2.25)}, {1, 1});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
}

TYPED_TEST(StringToFloatTests, DecimalPointAfterTruncatedDigitsAcrossBatches)
{
  auto const make_value = [](std::size_t digits) { return std::string(digits, '9') + ".0"; };
  std::vector<std::string> const input{make_value(31),
                                       make_value(32),
                                       make_value(38),
                                       "-" + make_value(38),
                                       std::string(38, '9') + "." + std::string(100, '0') + "1",
                                       make_value(300),
                                       make_value(307),
                                       make_value(38) + "e-38"};
  auto const in = cudf::test::strings_column_wrapper{input.begin(), input.end()};

  auto const expected = []() {
    if constexpr (std::is_same_v<TypeParam, float>) {
      return test::fixed_width_column_wrapper<TypeParam>{static_cast<TypeParam>(1.0e31),
                                                         static_cast<TypeParam>(1.0e32),
                                                         static_cast<TypeParam>(1.0e38),
                                                         static_cast<TypeParam>(-1.0e38),
                                                         static_cast<TypeParam>(1.0e38),
                                                         std::numeric_limits<TypeParam>::infinity(),
                                                         std::numeric_limits<TypeParam>::infinity(),
                                                         static_cast<TypeParam>(1.0)};
    } else {
      return test::fixed_width_column_wrapper<TypeParam>{static_cast<TypeParam>(1.0e31),
                                                         static_cast<TypeParam>(1.0e32),
                                                         static_cast<TypeParam>(1.0e38),
                                                         static_cast<TypeParam>(-1.0e38),
                                                         static_cast<TypeParam>(1.0e38),
                                                         static_cast<TypeParam>(1.0e300),
                                                         static_cast<TypeParam>(1.0e307),
                                                         static_cast<TypeParam>(1.0)};
    }
  }();

  auto const result = cudf_spark_jni::string_to_float(
    data_type{type_to_id<TypeParam>()}, strings_column_view{in}, false, cudf::get_default_stream());

  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected);
}

TYPED_TEST(StringToFloatTests, InfNaN)
{
  cudf::test::strings_column_wrapper in{"NaN", "-Infinity", "inf", "Infinity", "-inf", "-nan"};

  auto const valid_iter = cudf::test::iterators::null_at(5);

  auto expected =
    cudf::strings::to_floats(strings_column_view(in), cudf::data_type{type_to_id<TypeParam>()});
  auto [null_mask, null_count] =
    cudf::test::detail::make_null_mask(valid_iter, valid_iter + expected->size());
  expected->set_null_mask(std::move(null_mask), null_count);

  auto const result = cudf_spark_jni::string_to_float(
    data_type{type_to_id<TypeParam>()}, strings_column_view{in}, false, cudf::get_default_stream());

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected->view());
}

TYPED_TEST(StringToFloatTests, InvalidValues)
{
  cudf::test::strings_column_wrapper in{"A", "null", "na7.62", "e", ".", "", "f", "E15"};

  auto const valid_iter = cudf::test::iterators::all_nulls();

  auto expected =
    cudf::strings::to_floats(strings_column_view(in), cudf::data_type{type_to_id<TypeParam>()});
  auto [null_mask, null_count] =
    cudf::test::detail::make_null_mask(valid_iter, valid_iter + expected->size());
  expected->set_null_mask(std::move(null_mask), null_count);

  auto const result = cudf_spark_jni::string_to_float(
    data_type{type_to_id<TypeParam>()}, strings_column_view{in}, false, cudf::get_default_stream());

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected->view());
}

TYPED_TEST(StringToFloatTests, ANSIInvalids)
{
  cudf::test::strings_column_wrapper in[] = {
    {"A"}, {"."}, {"e"}, {"infx"}, {"infinityx"}, {"INFINITY AND BEYOND"}, {std::string(40, ' ')}};

  for (auto& col : in) {
    try {
      auto const result = cudf_spark_jni::string_to_float(data_type{type_to_id<TypeParam>()},
                                                          strings_column_view{col},
                                                          true,
                                                          cudf::get_default_stream());
      JNI_EXPECTS(false, "expected exception!");
    } catch (cudf_spark_jni::cast_error& e) {
      EXPECT_EQ(e.get_row_number(), 0);
    }
  }
}

TYPED_TEST(StringToFloatTests, InfAndNoDigitAcrossWindows)
{
  std::vector<std::string> const valid_inputs{std::string(29, ' ') + "inf",
                                              std::string(31, ' ') + "inf",
                                              std::string(32, ' ') + "inf",
                                              std::string(40, ' ') + "inf",
                                              std::string(25, ' ') + "Infinity",
                                              std::string(28, ' ') + "Infinity",
                                              std::string(31, ' ') + "+inf",
                                              std::string(31, ' ') + "-Infinity",
                                              std::string(32, ' ') + "-Infinity",
                                              "inf" + std::string(30, ' '),
                                              "Infinity" + std::string(30, ' '),
                                              "+Infinity" + std::string(29, ' ')};
  auto const valid_in =
    cudf::test::strings_column_wrapper{valid_inputs.begin(), valid_inputs.end()};
  auto const pos_inf = std::numeric_limits<TypeParam>::infinity();
  auto const neg_inf = -std::numeric_limits<TypeParam>::infinity();
  test::fixed_width_column_wrapper<TypeParam> const expected_valid{
    {pos_inf,
     pos_inf,
     pos_inf,
     pos_inf,
     pos_inf,
     pos_inf,
     pos_inf,
     neg_inf,
     neg_inf,
     pos_inf,
     pos_inf,
     pos_inf},
    {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}};
  for (bool ansi : {false, true}) {
    auto const result = cudf_spark_jni::string_to_float(data_type{type_to_id<TypeParam>()},
                                                        strings_column_view{valid_in},
                                                        ansi,
                                                        cudf::get_default_stream());
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected_valid);
  }

  std::vector<std::string> const invalid_inputs{std::string(32, ' '),
                                                std::string(40, ' '),
                                                std::string(40, ' ') + "+",
                                                std::string(40, ' ') + "-",
                                                std::string(40, ' ') + "f",
                                                std::string(40, ' ') + ".",
                                                std::string(40, ' ') + "e5",
                                                std::string(31, ' ') + "+ ",
                                                std::string(31, ' ') + "infx",
                                                std::string(28, ' ') + "Infinityx",
                                                "inff",
                                                "infinityd",
                                                "naninf"};
  auto const invalid_in =
    cudf::test::strings_column_wrapper{invalid_inputs.begin(), invalid_inputs.end()};
  auto const result = cudf_spark_jni::string_to_float(data_type{type_to_id<TypeParam>()},
                                                      strings_column_view{invalid_in},
                                                      false,
                                                      cudf::get_default_stream());
  EXPECT_EQ(result->null_count(), static_cast<size_type>(invalid_inputs.size()));
}

TYPED_TEST(StringToFloatTests, TrickyValues)
{
  cudf::test::strings_column_wrapper in{"7f",
                                        "\riNf",
                                        "1.3e5ef",
                                        "1.3e+7f",
                                        "9\n",
                                        "46037e\t",
                                        "8d",
                                        "0\n",
                                        ".\r",
                                        "2F.",
                                        "                                    7d",
                                        "                            98392.5e-1f",
                                        ".",
                                        "e",
                                        "-1.6721969836937668E-304",
                                        "-2.21363921575273728E17",
                                        "0",
                                        "00000000000000000000",
                                        "-0000000000000000000E0",
                                        "0000000000000000000E0",
                                        "0000000000000000000000000000000017",
                                        "18446744073709551609"};

  test::fixed_width_column_wrapper<TypeParam> expected(
    {static_cast<TypeParam>(7),
     std::numeric_limits<TypeParam>::infinity(),
     static_cast<TypeParam>(0),
     static_cast<TypeParam>(13000000),
     static_cast<TypeParam>(9),
     static_cast<TypeParam>(0),
     static_cast<TypeParam>(8),
     static_cast<TypeParam>(0),
     static_cast<TypeParam>(0),
     static_cast<TypeParam>(0),
     static_cast<TypeParam>(7),
     static_cast<TypeParam>(9839.25),
     static_cast<TypeParam>(0),
     static_cast<TypeParam>(0),
     static_cast<TypeParam>(-1.6721969836937666E-304l),
     static_cast<TypeParam>(-2.21363921575273728E17),
     static_cast<TypeParam>(0),
     static_cast<TypeParam>(0),
     static_cast<TypeParam>(0),
     static_cast<TypeParam>(0),
     static_cast<TypeParam>(17),
     static_cast<TypeParam>(18446744073709551609.0)},
    {1, 1, 0, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1});

  auto const result = cudf_spark_jni::string_to_float(
    data_type{type_to_id<TypeParam>()}, strings_column_view{in}, false, cudf::get_default_stream());

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
}

TYPED_TEST(StringToFloatTests, Empty)
{
  auto empty =
    std::make_unique<column>(data_type{type_id::STRING},
                             0,
                             cuda::device_buffer<std::byte>{
                               cudf::get_default_stream(), cudf::get_current_device_resource_ref()},
                             cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED),
                             0);

  auto const result = cudf_spark_jni::string_to_float(data_type{type_to_id<TypeParam>()},
                                                      strings_column_view{empty->view()},
                                                      false,
                                                      cudf::get_default_stream());

  EXPECT_EQ(result->size(), 0);
}

TYPED_TEST(StringToFloatTests, NonEmptyNulls)
{
  auto const strings = test::strings_column_wrapper{"1.23", "1.23", "1.23", "1.23"}.release();
  auto const valids  = std::vector<bool>{true, false, true, false};
  auto [null_mask, null_count] = cudf::test::detail::make_null_mask(valids.begin(), valids.end());
  strings->set_null_mask(null_mask, null_count);

  auto const scv = strings_column_view{*strings};
  EXPECT_EQ(scv.chars_size(cudf::get_default_stream()), 16);  // make sure it has non-empty null.

  auto const result = cudf_spark_jni::string_to_float(
    data_type{type_to_id<TypeParam>()}, scv, false, cudf::get_default_stream());

  test::fixed_width_column_wrapper<TypeParam> expected({1.23, 0.0, 1.23, 0.0}, {1, 0, 1, 0});

  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected);
}

TYPED_TEST(StringToFloatTests, ANSIMultiRowWarpPositions)
{
  constexpr int num_rows = 24;
  for (int bad_row = 0; bad_row < num_rows; ++bad_row) {
    std::vector<std::string> rows(num_rows);
    for (int i = 0; i < num_rows; ++i) {
      rows[i] = (i == bad_row) ? std::format("bad_{}", i) : std::format("{}.5", i);
    }
    auto const in = cudf::test::strings_column_wrapper{rows.begin(), rows.end()};
    try {
      auto const result = cudf_spark_jni::string_to_float(data_type{type_to_id<TypeParam>()},
                                                          strings_column_view{in},
                                                          true,
                                                          cudf::get_default_stream());
      FAIL() << "expected cast_error at row " << bad_row;
    } catch (cudf_spark_jni::cast_error const& e) {
      EXPECT_EQ(e.get_row_number(), bad_row);
      EXPECT_EQ(e.get_string_with_error(), std::format("bad_{}", bad_row));
    }
  }

  std::vector<std::string> multi_bad(num_rows, "1.0");
  std::vector<bool> multi_valid(num_rows, true);
  multi_valid[0] = false;
  multi_bad[1]   = "bad_1";
  multi_bad[7]   = "+nAn";
  multi_bad[8]   = "abc";
  multi_bad[15]  = ".";
  auto const multi_in =
    cudf::test::strings_column_wrapper{multi_bad.begin(), multi_bad.end(), multi_valid.begin()};
  try {
    auto const result = cudf_spark_jni::string_to_float(data_type{type_to_id<TypeParam>()},
                                                        strings_column_view{multi_in},
                                                        true,
                                                        cudf::get_default_stream());
    FAIL() << "expected cast_error at earliest failing row";
  } catch (cudf_spark_jni::cast_error const& e) {
    EXPECT_EQ(e.get_row_number(), 1);
    EXPECT_EQ(e.get_string_with_error(), "bad_1");
  }

  auto const full =
    test::strings_column_wrapper{"outside_bad", "1.0", "bad_slice", "2.0", "outside_after"};
  auto const sliced = cudf::slice(full, {1, 4})[0];
  try {
    auto const result = cudf_spark_jni::string_to_float(data_type{type_to_id<TypeParam>()},
                                                        strings_column_view{sliced},
                                                        true,
                                                        cudf::get_default_stream());
    FAIL() << "expected cast_error on sliced input";
  } catch (cudf_spark_jni::cast_error const& e) {
    EXPECT_EQ(e.get_row_number(), 1);
    EXPECT_EQ(e.get_string_with_error(), "bad_slice");
  }
}

TYPED_TEST(StringToFloatTests, ParseCsvFloatDefaultOptions)
{
  constexpr TypeParam nan = std::numeric_limits<TypeParam>::quiet_NaN();
  constexpr TypeParam inf = std::numeric_limits<TypeParam>::infinity();

  cudf::test::strings_column_wrapper in{"NaN",
                                        "NAN",
                                        "nan",
                                        "+NaN",
                                        "-NaN",
                                        "+nan",
                                        "-nan",
                                        "Inf",
                                        "+Inf",
                                        "-Inf",
                                        "INF",
                                        "+INF",
                                        "-INF",
                                        "inf",
                                        "+inf",
                                        "-inf",
                                        "Infinity",
                                        "+Infinity",
                                        "-Infinity",
                                        "infinity",
                                        "INFINITY",
                                        "-infinity",
                                        " NaN ",
                                        " +NaN ",
                                        " -NaN ",
                                        " Inf ",
                                        " -Inf ",
                                        " Infinity ",
                                        " +Infinity ",
                                        " -Infinity ",
                                        "\t\r\nNaN\v\f",
                                        "\t-Infinity\r\n",
                                        "NaNf",
                                        "Infinityd",
                                        "1.25",
                                        "-0.0",
                                        " 1e500 ",
                                        " -1e500 ",
                                        "",
                                        "   ",
                                        "+",
                                        "-",
                                        ".",
                                        "invalid"};

  test::fixed_width_column_wrapper<TypeParam> expected(
    {nan,
     TypeParam{0},
     TypeParam{0},
     nan,
     nan,
     TypeParam{0},
     TypeParam{0},
     inf,
     TypeParam{0},
     -inf,
     TypeParam{0},
     TypeParam{0},
     TypeParam{0},
     TypeParam{0},
     TypeParam{0},
     TypeParam{0},
     inf,
     inf,
     -inf,
     TypeParam{0},
     TypeParam{0},
     TypeParam{0},
     nan,
     nan,
     nan,
     TypeParam{0},
     TypeParam{0},
     inf,
     inf,
     -inf,
     nan,
     -inf,
     TypeParam{0},
     TypeParam{0},
     static_cast<TypeParam>(1.25),
     static_cast<TypeParam>(-0.0),
     inf,
     -inf,
     TypeParam{0},
     TypeParam{0},
     TypeParam{0},
     TypeParam{0},
     TypeParam{0},
     TypeParam{0}},
    {1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0,
     1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0});

  auto const result = cudf_spark_jni::parse_csv_float_strings(
    data_type{type_to_id<TypeParam>()}, strings_column_view{in}, {}, cudf::get_default_stream());

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
}

TYPED_TEST(StringToFloatTests, ParseCsvFloatCustomTokensAndPrecedence)
{
  constexpr TypeParam nan = std::numeric_limits<TypeParam>::quiet_NaN();
  constexpr TypeParam inf = std::numeric_limits<TypeParam>::infinity();

  {
    cudf_spark_jni::csv_float_parse_options const opts{
      .nan_value = "NOT_A_NUM", .negative_inf = "NEG_INF", .positive_inf = "POS_INF"};
    cudf::test::strings_column_wrapper in{"NOT_A_NUM",
                                          " NOT_A_NUM ",
                                          "not_a_num",
                                          "NEG_INF",
                                          " NEG_INF ",
                                          "POS_INF",
                                          " POS_INF ",
                                          "Inf",
                                          "-Inf",
                                          "NaN",
                                          "Infinity",
                                          "-Infinity",
                                          "42.5"};
    test::fixed_width_column_wrapper<TypeParam> expected({nan,
                                                          TypeParam{0},
                                                          TypeParam{0},
                                                          -inf,
                                                          TypeParam{0},
                                                          inf,
                                                          TypeParam{0},
                                                          TypeParam{0},
                                                          TypeParam{0},
                                                          nan,
                                                          inf,
                                                          -inf,
                                                          static_cast<TypeParam>(42.5)},
                                                         {1, 0, 0, 1, 0, 1, 0, 0, 0, 1, 1, 1, 1});
    auto const result = cudf_spark_jni::parse_csv_float_strings(data_type{type_to_id<TypeParam>()},
                                                                strings_column_view{in},
                                                                opts,
                                                                cudf::get_default_stream());
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }

  // Precedence: nanValue > negativeInf > positiveInf > Java Float/Double.parse*.
  {
    cudf_spark_jni::csv_float_parse_options const opts{
      .nan_value = "1.0", .negative_inf = "Infinity", .positive_inf = "1.0"};
    cudf::test::strings_column_wrapper in{"1.0", " 1.0 ", "Infinity", " Infinity ", "2.0"};
    test::fixed_width_column_wrapper<TypeParam> expected(
      {nan, static_cast<TypeParam>(1.0), -inf, inf, static_cast<TypeParam>(2.0)}, {1, 1, 1, 1, 1});
    auto const result = cudf_spark_jni::parse_csv_float_strings(data_type{type_to_id<TypeParam>()},
                                                                strings_column_view{in},
                                                                opts,
                                                                cudf::get_default_stream());
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }

  // negativeInf takes precedence over positiveInf when both use the same token.
  {
    cudf_spark_jni::csv_float_parse_options const opts{
      .nan_value = "NA", .negative_inf = "SAME", .positive_inf = "SAME"};
    cudf::test::strings_column_wrapper in{"NA", "SAME"};
    test::fixed_width_column_wrapper<TypeParam> expected({nan, -inf}, {1, 1});
    auto const result = cudf_spark_jni::parse_csv_float_strings(data_type{type_to_id<TypeParam>()},
                                                                strings_column_view{in},
                                                                opts,
                                                                cudf::get_default_stream());
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }

  // Whitespace-containing, UTF-8, and empty custom tokens.
  {
    cudf_spark_jni::csv_float_parse_options const opts{
      .nan_value = "", .negative_inf = " -\xE2\x88\x9E ", .positive_inf = " +\xE2\x88\x9E "};
    cudf::test::strings_column_wrapper in{
      "", " ", " -\xE2\x88\x9E ", "-\xE2\x88\x9E", " +\xE2\x88\x9E ", "+\xE2\x88\x9E"};
    test::fixed_width_column_wrapper<TypeParam> expected(
      {nan, TypeParam{0}, -inf, TypeParam{0}, inf, TypeParam{0}}, {1, 0, 1, 0, 1, 0});
    auto const result = cudf_spark_jni::parse_csv_float_strings(data_type{type_to_id<TypeParam>()},
                                                                strings_column_view{in},
                                                                opts,
                                                                cudf::get_default_stream());
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }
}

TYPED_TEST(StringToFloatTests, ParseCsvFloatLongTokensAndWindowBoundaries)
{
  constexpr TypeParam nan = std::numeric_limits<TypeParam>::quiet_NaN();
  constexpr TypeParam inf = std::numeric_limits<TypeParam>::infinity();

  // Combined token length > 64 bytes forces device-buffer fallback, and individual tokens > 32
  // bytes exercise multi-window exact matching.
  std::string const long_nan(40, 'N');
  std::string const long_neg_inf = std::string(35, '-') + "INFINITY_TOKEN";
  std::string const long_pos_inf = std::string(35, '+') + "INFINITY_TOKEN";
  std::string const near_nan     = std::string(39, 'N') + "X";

  cudf_spark_jni::csv_float_parse_options const opts{
    .nan_value = long_nan, .negative_inf = long_neg_inf, .positive_inf = long_pos_inf};

  std::string const sp30(30, ' ');
  std::string const sp31(31, ' ');
  std::string const sp35(35, ' ');
  cudf::test::strings_column_wrapper in{
    long_nan,
    near_nan,
    long_neg_inf,
    long_pos_inf,
    sp30 + "NaN",           // "NaN" straddles byte 32 boundary
    sp30 + "-Infinity   ",  // '-' at 30, "Infinity" straddles 32
    sp31 + "-Infinity",     // '-' at 31 (end of first window)
    sp31 + "+NaN",          // '+' at 31 (end of first window)
    sp31 + "-1.5",          // '-' at 31 followed by number in next window
    sp31 + "-",             // lone sign at byte 31
    sp35 + ".",             // no digits after >32 leading spaces
    "." + sp35,             // no digits before >32 trailing spaces
    sp35 + "e10",           // exponent without mantissa after >32 spaces
    sp35 + "f",             // suffix without digits after >32 spaces
    sp35,                   // all whitespace >32 bytes
    sp30 + "Infinity!",     // trailing garbage across window boundary
    sp30 + "NaNfoo"         // trailing garbage after NaN across boundary
  };

  test::fixed_width_column_wrapper<TypeParam> expected(
    {nan,
     TypeParam{0},
     -inf,
     inf,
     nan,
     -inf,
     -inf,
     nan,
     static_cast<TypeParam>(-1.5),
     TypeParam{0},
     TypeParam{0},
     TypeParam{0},
     TypeParam{0},
     TypeParam{0},
     TypeParam{0},
     TypeParam{0},
     TypeParam{0}},
    {1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0});

  auto const result = cudf_spark_jni::parse_csv_float_strings(
    data_type{type_to_id<TypeParam>()}, strings_column_view{in}, opts, cudf::get_default_stream());

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
}

TYPED_TEST(StringToFloatTests, ParseCsvFloatInlineAndSpilledTokens)
{
  constexpr auto inf = std::numeric_limits<TypeParam>::infinity();
  constexpr auto nan = std::numeric_limits<TypeParam>::quiet_NaN();
  std::string const long_nan(40, 'N');
  std::string const near_nan = std::string(39, 'N') + "X";

  std::string const negative_inf(12, '-');
  rmm::cuda_stream stream{rmm::cuda_stream::flags::non_blocking};

  // The same multi-window token is stored inline at 64 total bytes and on device at 65.
  for (auto const total : {64, 65}) {
    SCOPED_TRACE(total);
    cudf_spark_jni::csv_float_parse_options const opts{
      .nan_value    = long_nan,
      .negative_inf = negative_inf,
      .positive_inf = std::string(total - long_nan.size() - negative_inf.size(), '+')};
    test::strings_column_wrapper in{long_nan, near_nan, opts.negative_inf, opts.positive_inf};
    test::fixed_width_column_wrapper<TypeParam> expected({nan, TypeParam{0}, -inf, inf},
                                                         {1, 0, 1, 1});
    cudf::get_default_stream().sync();
    auto const result = cudf_spark_jni::parse_csv_float_strings(
      data_type{type_to_id<TypeParam>()}, strings_column_view{in}, opts, stream);
    stream.synchronize();
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }
}

TYPED_TEST(StringToFloatTests, ParseCsvFloatInvalidTypes)
{
  test::strings_column_wrapper in{"1"};
  EXPECT_THROW((void)cudf_spark_jni::parse_csv_float_strings(data_type{type_id::INT32},
                                                             strings_column_view{in}),
               cudf::logic_error);

  auto const stream      = cudf::get_default_stream();
  constexpr char chars[] = "12";
  auto const wide        = make_strings_column(
    2,
    test::fixed_width_column_wrapper<int64_t>{0, 1, 2}.release(),
    cuda::device_buffer<char>{stream, cudf::get_current_device_resource_ref(), chars, chars + 2},
    0,
    cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  for (auto const& view : {wide->view(), cudf::slice(wide->view(), {1, 2})[0]}) {
    EXPECT_THROW((void)cudf_spark_jni::parse_csv_float_strings(data_type{type_to_id<TypeParam>()},
                                                               strings_column_view{view}),
                 cudf::logic_error);
  }
}

// Requires about 4 GiB each of host and device memory. Run with --gtest_also_run_disabled_tests.
TYPED_TEST(StringToFloatTests, DISABLED_ParseCsvFloatTokenNearInt32Max)
{
  // The first length for which advancing past the last 32-byte window overflows int32_t.
  constexpr size_type length = std::numeric_limits<size_type>::max() - 30;
  auto const stream          = cudf::get_default_stream();
  cuda::device_buffer<char> chars(
    stream, cudf::get_current_device_resource_ref(), length, cuda::no_init);
  JNI_CUDA_TRY(cudaMemsetAsync(chars.data(), 'x', length, stream.get()));
  auto const input =
    make_strings_column(1,
                        test::fixed_width_column_wrapper<size_type>{0, length}.release(),
                        std::move(chars),
                        0,
                        cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

  cudf_spark_jni::csv_float_parse_options const opts{.positive_inf = std::string(length, 'x')};
  auto const result = cudf_spark_jni::parse_csv_float_strings(
    data_type{type_to_id<TypeParam>()}, strings_column_view{input->view()}, opts, stream);
  test::fixed_width_column_wrapper<TypeParam> expected({std::numeric_limits<TypeParam>::infinity()},
                                                       {true});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
}

TYPED_TEST(StringToFloatTests, ParseCsvFloatEmptyNullsAndSliced)
{
  constexpr TypeParam inf = std::numeric_limits<TypeParam>::infinity();

  // Empty column.
  auto empty =
    std::make_unique<column>(data_type{type_id::STRING},
                             0,
                             cuda::device_buffer<std::byte>{
                               cudf::get_default_stream(), cudf::get_current_device_resource_ref()},
                             cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED),
                             0);
  auto const empty_res = cudf_spark_jni::parse_csv_float_strings(
    data_type{type_to_id<TypeParam>()}, strings_column_view{empty->view()});
  EXPECT_EQ(empty_res->size(), 0);

  // Non-empty underlying bytes on null rows must stay null even if bytes match special tokens.
  auto const raw =
    test::strings_column_wrapper{"outside", "NaN", "Inf", "-Inf", "+Inf", "2.5", "outside"}
      .release();
  std::vector<bool> const valids{true, false, true, false, true, true, true};
  auto [null_mask, null_count] = cudf::test::detail::make_null_mask(valids.begin(), valids.end());
  raw->set_null_mask(null_mask, null_count);

  // A prefix slice retains the parent's offsets and null mask without normalization.
  auto const prefix        = cudf::slice(raw->view(), {0, 4})[0];
  auto const prefix_result = cudf_spark_jni::parse_csv_float_strings(
    data_type{type_to_id<TypeParam>()}, strings_column_view{prefix});
  test::fixed_width_column_wrapper<TypeParam> prefix_expected(
    {TypeParam{0}, TypeParam{0}, inf, TypeParam{0}}, {0, 0, 1, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(prefix_result->view(), prefix_expected);

  auto const sliced = cudf::slice(raw->view(), {1, 6})[0];
  auto const actual = cudf_spark_jni::parse_csv_float_strings(data_type{type_to_id<TypeParam>()},
                                                              strings_column_view{sliced});

  test::fixed_width_column_wrapper<TypeParam> expected(
    {TypeParam{0}, inf, TypeParam{0}, TypeParam{0}, static_cast<TypeParam>(2.5)}, {0, 1, 0, 0, 1});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(actual->view(), expected);

  // Non-stream-0 execution.
  cudf::get_default_stream().sync();
  rmm::cuda_stream custom_stream{rmm::cuda_stream::flags::non_blocking};
  auto const stream_res = cudf_spark_jni::parse_csv_float_strings(
    data_type{type_to_id<TypeParam>()}, strings_column_view{sliced}, {}, custom_stream);
  custom_stream.synchronize();
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(stream_res->view(), expected);
}

struct StringToFloatRowIdOverflowTest : public test::BaseFixture {};

TEST_F(StringToFloatRowIdOverflowTest, LargeRowCountNoRowIdOverflow)
{
  // (1 << 26) + 1 = 67,108,865 rows is the first row count where threadIdx.x + blockDim.x *
  // blockIdx.x exceeds INT32_MAX in the final block (256 threads / 8 warps per block).
  constexpr size_type num_rows = (size_type{1} << 26) + 1;
  auto const stream            = cudf::get_default_stream();

  // First num_rows - 1 rows are empty (""); final row is "Inf".
  auto const mr = cudf::get_current_device_resource_ref();
  cuda::device_buffer<size_type> offsets(
    stream, mr, static_cast<size_t>(num_rows) + 1, cuda::no_init);
  JNI_CUDA_TRY(
    cudaMemsetAsync(offsets.data(), 0, offsets.size() * sizeof(size_type), stream.get()));
  size_type const last_offset = 3;
  JNI_CUDA_TRY(cudf_spark_jni::memcpy_async(
    offsets.data() + num_rows, &last_offset, sizeof(size_type), stream));
  auto offsets_col =
    std::make_unique<column>(data_type{type_id::INT32},
                             num_rows + 1,
                             std::move(offsets),
                             cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED),
                             0);

  constexpr char const chars_host[3] = {'I', 'n', 'f'};
  cuda::device_buffer<char> chars_buf(stream, mr, chars_host, chars_host + sizeof(chars_host));
  auto input = make_strings_column(num_rows,
                                   std::move(offsets_col),
                                   std::move(chars_buf),
                                   0,
                                   cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

  auto check_result = [&](std::unique_ptr<column> const& out) {
    ASSERT_EQ(out->size(), num_rows);
    ASSERT_EQ(out->null_count(), num_rows - 1);

    float last_val = 0.0f;
    JNI_CUDA_TRY(cudf_spark_jni::memcpy_async(
      &last_val, out->view().data<float>() + (num_rows - 1), sizeof(float), stream));
    bitmask_type last_word   = 0;
    size_type const word_idx = (num_rows - 1) / 32;
    JNI_CUDA_TRY(cudf_spark_jni::memcpy_async(
      &last_word, out->view().null_mask() + word_idx, sizeof(bitmask_type), stream));
    stream.sync();

    EXPECT_TRUE(std::isinf(last_val) && last_val > 0.0f);
    EXPECT_EQ((last_word >> ((num_rows - 1) % 32)) & 1u, 1u);
  };

  auto const csv_out = cudf_spark_jni::parse_csv_float_strings(
    data_type{type_id::FLOAT32}, strings_column_view{input->view()}, {}, stream);
  check_result(csv_out);

  auto const cast_out = cudf_spark_jni::string_to_float(
    data_type{type_id::FLOAT32}, strings_column_view{input->view()}, false, stream);
  check_result(cast_out);
}
