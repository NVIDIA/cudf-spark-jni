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

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/cudf_gtest.hpp>
#include <cudf_test/default_stream.hpp>
#include <cudf_test/memory_resource_utilities.hpp>
#include <cudf_test/stream_checking_resource_adaptor.hpp>

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/copying.hpp>
#include <cudf/fixed_point/fixed_point.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/table/table.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <cuda/devices>
#include <cuda/stream>

#include <cudf_spark/decimal_utils.hpp>
#include <cudf_spark/exception_with_row_index.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

namespace {
using decimal = cudf::test::fixed_point_column_wrapper<__int128_t>;
using flags   = cudf::test::fixed_width_column_wrapper<bool>;
using longs   = cudf::test::fixed_width_column_wrapper<int64_t>;
using cudf::jni::add_decimal128;
using cudf::jni::sub_decimal128;
using cudf_spark_jni::make_decimal;
using numeric::scale_type;

constexpr __int128_t ten19 = 10'000'000'000'000'000'000ULL;
constexpr __int128_t max38 = ten19 * ten19 - 1;

struct DecimalUtilsTest : cudf::test::BaseFixture {
  template <typename Operation, typename... Options>
  void check_operation(Operation operation,
                       cudf::column_view lhs,
                       cudf::column_view rhs,
                       int scale,
                       cudf::column_view expected_overflow,
                       std::optional<cudf::column_view> expected_result,
                       Options... options)
  {
    auto stream    = cuda::stream{cuda::device_ref{rmm::get_current_cuda_device().value()}};
    auto temp_mr   = cudf::test::stream_checking_resource_adaptor{mr(), true, true};
    auto output_mr = rmm::mr::statistics_resource_adaptor{
      cudf::test::stream_checking_resource_adaptor{mr(), true, true}};
    cudf::test::get_default_stream().sync();
    std::unique_ptr<cudf::table> result;
    {
      cudf::test::scoped_current_device_resource const scope{temp_mr};
      result = operation(lhs, rhs, scale, options..., stream, output_mr);
      stream.sync();
    }
    auto const bytes = output_mr.get_bytes_counter();
    ASSERT_EQ(result->num_columns(), 2);
    EXPECT_EQ(bytes.value, result->alloc_size());
    EXPECT_EQ(bytes.total, result->alloc_size());
    EXPECT_EQ(result->get_column(1).type().scale(), scale);
    EXPECT_EQ(result->get_column(0).nullable(), expected_overflow.nullable());
    EXPECT_EQ(result->get_column(1).nullable(), expected_overflow.nullable());
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->get_column(0), expected_overflow);
    if (expected_result.has_value()) {
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->get_column(1), *expected_result);
    }
    result.reset();
    stream.sync();
    EXPECT_EQ(output_mr.get_bytes_counter().value, 0);
  }

  void check(decltype(add_decimal128) op,
             cudf::column_view lhs,
             cudf::column_view rhs,
             int scale,
             cudf::column_view overflow,
             std::initializer_list<__int128_t> values = {})
  {
    if (values.size() != 0) {
      decimal expected(values, scale_type{scale});
      check_operation(op, lhs, rhs, scale, overflow, expected);
    } else {
      check_operation(op, lhs, rhs, scale, overflow, std::nullopt);
    }
  }

  template <typename Rep>
  void check_limits(cuda::stream& stream, int32_t precision, Rep bound)
  {
    using decimals = cudf::test::fixed_point_column_wrapper<Rep>;
    auto output_mr = rmm::mr::statistics_resource_adaptor{mr()};
    longs input(
      std::initializer_list<int64_t>{
        0, 1, INT64_MIN, bound - 1, 1 - bound, bound, -bound, INT64_MIN, INT64_MAX},
      std::initializer_list<bool>{true, true, false, true, true, true, true, true, true});
    auto slice = cudf::slice(input, {2, 9}).front();
    decimals expected({0, bound - 1, 1 - bound, 0, 0, 0, 0},
                      {false, true, true, false, false, false, false},
                      scale_type{1});
    cudf::test::get_default_stream().sync();
    auto result = cudf_spark_jni::make_decimal(slice, precision, -1, true, stream, output_mr);
    stream.sync();
    EXPECT_EQ(output_mr.get_bytes_counter().value, result->alloc_size());
    EXPECT_EQ(output_mr.get_bytes_counter().total, result->alloc_size());
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, expected);
    EXPECT_FALSE(cudf::copy_bitmask(*result, stream).empty());
    result.reset();
    stream.sync();
    EXPECT_EQ(output_mr.get_bytes_counter().value, 0);
    auto valid =
      cudf_spark_jni::make_decimal(cudf::slice(input, {2, 5}).front(), precision, -1, false);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*valid, cudf::slice(expected, {0, 3}).front());

    longs in_range({Rep{0}, bound - 1, 1 - bound});
    auto unmasked = cudf_spark_jni::make_decimal(in_range, precision, -1, false);
    EXPECT_FALSE(unmasked->nullable());
    EXPECT_EQ(unmasked->null_count(), 0);
    decimals expected_valid({0, bound - 1, 1 - bound}, scale_type{1});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*unmasked, expected_valid);
  }

  void check_wide(cuda::stream& stream, cudf::column_view col, cudf::column_view expected_col)
  {
    for (auto precision : {19, 38}) {
      for (auto null_on_overflow : {false, true}) {
        auto temp_mr = rmm::mr::statistics_resource_adaptor{
          cudf::test::stream_checking_resource_adaptor{mr(), true, true}};
        auto out_mr = rmm::mr::statistics_resource_adaptor{
          cudf::test::stream_checking_resource_adaptor{mr(), true, true}};
        cudf::test::get_default_stream().sync();
        std::unique_ptr<cudf::column> result;
        {
          cudf::test::scoped_current_device_resource const scope{temp_mr};
          result =
            cudf_spark_jni::make_decimal(col, precision, -38, null_on_overflow, stream, out_mr);
          stream.sync();
        }
        EXPECT_EQ(temp_mr.get_bytes_counter().total, 0);
        EXPECT_EQ(out_mr.get_bytes_counter().value, result->alloc_size());
        EXPECT_EQ(out_mr.get_bytes_counter().total, result->alloc_size());
        EXPECT_EQ(result->nullable(), expected_col.nullable());
        EXPECT_EQ(result->null_count(), expected_col.null_count());
        CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, expected_col);
        if (result->nullable()) { EXPECT_FALSE(cudf::copy_bitmask(*result, stream).empty()); }
        result.reset();
        stream.sync();
        EXPECT_EQ(out_mr.get_bytes_counter().value, 0);
      }
    }
  }
};

cudf::type_id expected_decimal_id(int32_t precision)
{
  if (precision <= 9) { return cudf::type_id::DECIMAL32; }
  if (precision <= 18) { return cudf::type_id::DECIMAL64; }
  return cudf::type_id::DECIMAL128;
}

TEST_F(DecimalUtilsTest, MakeDecimalValidation)
{
  longs empty{};
  EXPECT_THROW(make_decimal(flags{}, 1, 0, true), std::invalid_argument);
  EXPECT_THROW(make_decimal(empty, 0, 0, true), std::invalid_argument);
  EXPECT_THROW(make_decimal(empty, 39, 0, true), std::invalid_argument);
  EXPECT_THROW(make_decimal(empty, 9, std::numeric_limits<int32_t>::min(), true),
               std::invalid_argument);
  EXPECT_THROW(make_decimal(empty, 9, 10, true), std::invalid_argument);
  {
    rmm::mr::statistics_resource_adaptor empty_mr{mr()};
    cudf::test::scoped_current_device_resource const scope{empty_mr};
    for (auto precision : {1, 9, 10, 18, 19, 38}) {
      for (bool null_on_overflow : {false, true}) {
        auto result = make_decimal(empty, precision, precision, null_on_overflow);
        EXPECT_EQ(result->size(), 0);
        EXPECT_EQ(result->type().id(), expected_decimal_id(precision));
        EXPECT_EQ(result->type().scale(), -precision);
      }
    }
    auto min_scale = make_decimal(empty, 9, std::numeric_limits<int32_t>::min() + 1, false);
    EXPECT_EQ(min_scale->type().id(), cudf::type_id::DECIMAL32);
    EXPECT_EQ(min_scale->type().scale(), std::numeric_limits<int32_t>::max());
    EXPECT_EQ(empty_mr.get_allocations_counter().total, 0);
    EXPECT_EQ(empty_mr.get_bytes_counter().total, 0);
  }
  auto neg_scale = make_decimal(longs({1, -9, 10}), 1, -40, true);
  cudf::test::fixed_point_column_wrapper<int32_t> expected_neg(
    {1, -9, 0}, {true, true, false}, scale_type{40});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*neg_scale, expected_neg);
}

TEST_F(DecimalUtilsTest, MakeDecimalLimits)
{
  auto stream = cuda::stream{cuda::device_ref{rmm::get_current_cuda_device().value()}};
  check_limits(stream, 1, 10);
  check_limits(stream, 9, 1'000'000'000);
  check_limits(stream, 10, int64_t{10'000'000'000});
  check_limits(stream, 18, int64_t{1'000'000'000'000'000'000});

  longs wide({int64_t{1}, INT64_MIN, INT64_MAX});
  auto narrow = make_decimal(wide, 18, 2, true);
  cudf::test::fixed_point_column_wrapper<int64_t> expected(
    {1, 0, 0}, {true, false, false}, scale_type{-2});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*narrow, expected);
  EXPECT_THROW(make_decimal(wide, 18, 2, false), cudf_spark_jni::exception_with_row_index);
  check_wide(stream, wide, decimal({1, INT64_MIN, INT64_MAX}, scale_type{38}));
  check_wide(
    stream, cudf::slice(wide, {1, 3}).front(), decimal({INT64_MIN, INT64_MAX}, scale_type{38}));

  std::vector<int64_t> wide_vals(300);
  std::vector<__int128_t> expected_wide_vals(300);
  std::vector<bool> wide_valid(300, true);
  for (std::size_t i = 0; i < wide_vals.size(); ++i) {
    wide_valid[i] = i != 36 && i != 37 && i != 260 && i != 261;
    if (!wide_valid[i] || i == 297) {
      wide_vals[i] = INT64_MAX;
    } else if (i == 5) {
      wide_vals[i] = INT64_MIN;
    } else {
      wide_vals[i] = static_cast<int64_t>(i) - 150;
    }
    expected_wide_vals[i] = wide_valid[i] ? static_cast<__int128_t>(wide_vals[i]) : 0;
  }
  longs wide_nulls(wide_vals.begin(), wide_vals.end(), wide_valid.begin());
  decimal expected_wide(
    expected_wide_vals.begin(), expected_wide_vals.end(), wide_valid.begin(), scale_type{38});
  check_wide(stream, wide_nulls, expected_wide);
  check_wide(stream,
             cudf::slice(wide_nulls, {5, 298}).front(),
             cudf::slice(expected_wide, {5, 298}).front());

  auto padded_i64 = cudf::jni::integer_divide_decimal128(
    decimal({8, 10, 12, 14, 16, 18, 20, 22}, {1, 0, 1, 1, 1, 1, 0, 1}, scale_type{0}),
    decimal({2, 2, 3, 2, 4, 3, 5, 2}, scale_type{0}),
    0);
  check_wide(stream,
             padded_i64->get_column(1),
             decimal({4, 0, 4, 7, 4, 6, 0, 11}, {1, 0, 1, 1, 1, 1, 0, 1}, scale_type{38}));
}

TEST_F(DecimalUtilsTest, MakeDecimalFirstOverflow)
{
  std::vector<int64_t> values(523);
  for (size_t i = 0; i < values.size(); ++i) {
    values[i] = static_cast<int64_t>(i % 19) - 9;
  }
  std::vector<bool> valid(523, true);
  for (auto const idx : {3, 68, 258, 259, 516}) {
    valid[idx]  = false;
    values[idx] = 10;
  }
  values[36] = -10;
  for (size_t i = 37; i < 521; ++i) {
    if (i % 7 == 0) { values[i] = (i % 2 == 0) ? -10 : 10; }
  }
  values[521] = 10;

  longs input(values.begin(), values.end(), valid.begin());
  auto check_first = [](cudf::column_view col, int start, int expected_row) {
    auto slice = cudf::slice(col, {start, 522}).front();
    try {
      make_decimal(slice, 1, 0, false);
      FAIL() << "Expected overflow";
    } catch (cudf_spark_jni::exception_with_row_index const& error) {
      EXPECT_EQ(error.get_row_index(), expected_row);
    }
  };
  auto check_non_ansi = [&valid](cudf::column_view col, std::vector<int64_t> const& raw) {
    auto slice = cudf::slice(col, {3, 522}).front();
    std::vector<int32_t> expected_vals(slice.size());
    std::vector<bool> expected_valid(slice.size());
    for (int i = 0; i < slice.size(); ++i) {
      auto const val    = raw[3 + i];
      expected_valid[i] = valid[3 + i] && val > -10 && val < 10;
      expected_vals[i]  = expected_valid[i] ? static_cast<int32_t>(val) : 0;
    }
    cudf::test::fixed_point_column_wrapper<int32_t> expected(
      expected_vals.begin(), expected_vals.end(), expected_valid.begin(), scale_type{0});
    auto result = make_decimal(slice, 1, 0, true);
    EXPECT_EQ(result->null_count(),
              std::count(expected_valid.begin(), expected_valid.end(), false));
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, expected);
  };
  check_first(input, 3, 33);
  check_first(input, 36, 0);
  check_non_ansi(input, values);

  // The only error in this slice lies in the last, partially filled block.
  for (size_t i = 36; i < 521; ++i) {
    if (valid[i]) { values[i] = static_cast<int64_t>(i % 19) - 9; }
  }
  longs tail(values.begin(), values.end(), valid.begin());
  check_first(tail, 3, 518);
  check_non_ansi(tail, values);
}

TEST_F(DecimalUtilsTest, AlignmentOverflow)
{
  // #5699: floor(2^256 / 10^40) wraps to -33 after rounding; the next value crosses 2^256.
  constexpr auto x = 1157920892373161954 * ten19 + 2357098500868790785;
  decimal a({0, x, -x, x + 1, -x - 1, x, -x, 0, x}, {1, 1, 1, 1, 1, 1, 1, 1, 0}, scale_type{2});
  decimal b(
    {1, 2, 0, 0, 0, 0, max38, -max38, 1, 0}, {1, 1, 1, 1, 1, 1, 1, 1, 0, 1}, scale_type{-38});
  auto const lhs = cudf::slice(a, {1, 9}).front();
  auto const rhs = cudf::slice(b, {2, 10}).front();
  flags overflow({1, 1, 1, 1, 1, 1, 0, 0}, {1, 1, 1, 1, 1, 1, 0, 0});
  for (auto op : {add_decimal128, sub_decimal128}) {
    check(op, lhs, rhs, 0, overflow);
    check(op, rhs, lhs, 0, overflow);
  }
}

TEST_F(DecimalUtilsTest, SlicedNullableResults)
{
  // Eight rows use just one word of the padded mask. Run with initcheck to catch padding reads.
  constexpr auto scale = scale_type{0};
  decimal left({0, 8, 10, 12, 14, 16, 18, 20, 22},
               {true, true, false, true, true, true, true, true, true},
               scale);
  decimal right({0, 0, 2, 2, 3, 2, 4, 3, 5, 2},
                {true, true, true, true, true, true, true, true, false, true},
                scale);
  auto const lhs = cudf::slice(left, {1, 9}).front();
  auto const rhs = cudf::slice(right, {2, 10}).front();
  std::initializer_list<bool> const valid{true, false, true, true, true, true, false, true};
  std::array<bool, 8> const false_flags{};
  flags overflow(false_flags.begin(), false_flags.end(), valid.begin());

  check_operation(
    add_decimal128, lhs, rhs, 0, overflow, decimal({10, 0, 15, 16, 20, 21, 0, 24}, valid, scale));
  check_operation(
    sub_decimal128, lhs, rhs, 0, overflow, decimal({6, 0, 9, 12, 12, 15, 0, 20}, valid, scale));
  check_operation(cudf::jni::multiply_decimal128,
                  lhs,
                  rhs,
                  0,
                  overflow,
                  decimal({16, 0, 36, 28, 64, 54, 0, 44}, valid, scale),
                  false);
  check_operation(cudf::jni::divide_decimal128,
                  lhs,
                  rhs,
                  0,
                  overflow,
                  decimal({4, 0, 4, 7, 4, 6, 0, 11}, valid, scale));
  check_operation(
    cudf::jni::integer_divide_decimal128,
    lhs,
    rhs,
    0,
    overflow,
    cudf::test::fixed_width_column_wrapper<int64_t>({4, 0, 4, 7, 4, 6, 0, 11}, valid));
  check_operation(cudf::jni::remainder_decimal128,
                  lhs,
                  rhs,
                  0,
                  overflow,
                  decimal({0, 0, 0, 0, 0, 0, 0, 0}, valid, scale));
}

TEST_F(DecimalUtilsTest, PartialSecondMaskWord)
{
  constexpr std::size_t num_rows = 63;
  std::array<__int128_t, num_rows> zeros{};
  std::array<__int128_t, num_rows> ones{};
  std::array<__int128_t, num_rows> neg_ones{};
  std::array<int64_t, num_rows> int64_zeros{};
  std::array<bool, num_rows> false_flags{};
  std::array<bool, num_rows> valid{};
  ones.fill(1);
  neg_ones.fill(-1);
  for (std::size_t row = 0; row < num_rows; ++row) {
    valid[row] = row % 3 != 1;
  }
  constexpr auto scale = scale_type{0};
  decimal lhs(zeros.begin(), zeros.end(), valid.begin(), scale);
  decimal rhs(ones.begin(), ones.end(), scale);
  flags overflow(false_flags.begin(), false_flags.end(), valid.begin());
  decimal expected_zeros(zeros.begin(), zeros.end(), valid.begin(), scale);
  decimal expected_ones(ones.begin(), ones.end(), valid.begin(), scale);
  decimal expected_neg_ones(neg_ones.begin(), neg_ones.end(), valid.begin(), scale);
  cudf::test::fixed_width_column_wrapper<int64_t> expected_int64(
    int64_zeros.begin(), int64_zeros.end(), valid.begin());

  check_operation(add_decimal128, lhs, rhs, 0, overflow, expected_ones);
  check_operation(sub_decimal128, lhs, rhs, 0, overflow, expected_neg_ones);
  check_operation(cudf::jni::multiply_decimal128, lhs, rhs, 0, overflow, expected_zeros, false);
  check_operation(cudf::jni::divide_decimal128, lhs, rhs, 0, overflow, expected_zeros);
  check_operation(cudf::jni::integer_divide_decimal128, lhs, rhs, 0, overflow, expected_int64);
  check_operation(cudf::jni::remainder_decimal128, lhs, rhs, 0, overflow, expected_zeros);
}

TEST_F(DecimalUtilsTest, WideScaleGap)
{
  decimal a({1, -1}, scale_type{37});
  decimal b({1, 1}, scale_type{-38});
  flags ok({false, false});
  check(add_decimal128, a, b, 37, ok, {1, -1});
  check(sub_decimal128, b, a, 37, ok, {-1, 1});
  check(add_decimal128, a, b, 0, ok, {ten19 * ten19 / 10, -ten19 * ten19 / 10});

  decimal high({0, 1, -1}, scale_type{38});
  decimal low({0, 0, -max38, max38}, scale_type{-38});
  auto const c = cudf::slice(high, {1, 3}).front();
  auto const d = cudf::slice(low, {2, 4}).front();
  check(add_decimal128, c, d, 0, ok, {max38, -max38});
  check(sub_decimal128, c, d, 0, flags({true, true}));
  check(sub_decimal128, c, b, 38, ok, {1, -1});
  check(add_decimal128, d, c, 1, ok, {ten19 * ten19 / 10, -ten19 * ten19 / 10});
  check(
    add_decimal128, decimal({12}, scale_type{38}), decimal({1}, scale_type{-38}), 1, flags({true}));
  check(add_decimal128, decimal({}, scale_type{38}), decimal({}, scale_type{-38}), 37, flags({}));
}

TEST_F(DecimalUtilsTest, CarryBoundary)
{
  // For gaps >= 39 the distance to 2^256 is at least 2^256 % 10^39 > 2^127.
  // Even the closest multiple plus the largest 38-digit addend cannot carry out.
  constexpr auto x = 11579208923731619542ULL * ten19 + 3570985008687907853;
  decimal a({x, -x, x + 1, -x - 1, 0}, scale_type{1});
  decimal b({max38, -max38, 0, 0, 1}, scale_type{-38});
  flags overflow({true, true, true, true, false});
  check(add_decimal128, a, b, 0, overflow);
  decimal negated({-max38, max38, 0, 0, -1}, scale_type{-38});
  check(sub_decimal128, a, negated, 0, overflow);
}

TEST_F(DecimalUtilsTest, ResultScaleOverflow)
{
  // At gap 39 the aligned sum fits, but raising it by two more digits wraps near 2 * 2^256.
  decimal a({231584178474632390 * ten19 + 8471419700173758157}, scale_type{3});
  decimal b({6539969331281128078 * ten19 + 9151680158262592798}, scale_type{-36});
  check(add_decimal128, a, b, -38, flags({true}));
}
}  // namespace
