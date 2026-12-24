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

#include <cudf/copying.hpp>
#include <cudf/utilities/default_stream.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <cuda/stream>

#include <cudf_spark/decimal_utils.hpp>
#include <cudf_spark/exception_with_row_index.hpp>

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <vector>

namespace {
using decimal = cudf::test::fixed_point_column_wrapper<__int128_t>;
using flags   = cudf::test::fixed_width_column_wrapper<bool>;
using cudf::jni::add_decimal128;
using cudf::jni::sub_decimal128;
using numeric::scale_type;

constexpr __int128_t ten19 = 10000000000000000000ULL;
constexpr __int128_t max38 = ten19 * ten19 - 1;

struct DecimalUtilsTest : cudf::test::BaseFixture {
  void check(decltype(add_decimal128) op,
             cudf::column_view lhs,
             cudf::column_view rhs,
             int scale,
             cudf::column_view overflow,
             std::initializer_list<__int128_t> values = {})
  {
    auto stream    = cuda::stream{cuda::device_ref{rmm::get_current_cuda_device().value()}};
    auto output_mr = rmm::mr::statistics_resource_adaptor{mr()};
    cudf::get_default_stream().sync();
    auto result = op(lhs, rhs, scale, stream, output_mr);
    stream.sync();
    EXPECT_EQ(output_mr.get_bytes_counter().value, result->alloc_size());
    EXPECT_EQ(result->get_column(1).type().scale(), scale);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->get_column(0), overflow);
    if (values.size() != 0) {
      decimal expected(values, scale_type{scale});
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->get_column(1), expected);
    }
    result.reset();
    stream.sync();
    EXPECT_EQ(output_mr.get_bytes_counter().value, 0);
  }
};

using longs = cudf::test::fixed_width_column_wrapper<int64_t>;
using cudf::jni::make_decimal;

TEST_F(DecimalUtilsTest, MakeDecimalValidation)
{
  longs empty{};
  EXPECT_THROW(make_decimal(flags{}, 1, 0, true), std::invalid_argument);
  EXPECT_THROW(make_decimal(empty, 0, 0, true), std::invalid_argument);
  EXPECT_THROW(make_decimal(empty, 39, 0, true), std::invalid_argument);
  EXPECT_THROW(make_decimal(empty, 9, -39, true), std::invalid_argument);
  EXPECT_THROW(make_decimal(empty, 9, 10, true), std::invalid_argument);
  for (auto precision : {1, 9, 10, 18, 19, 38}) {
    auto const id = precision <= 9    ? cudf::type_id::DECIMAL32
                    : precision <= 18 ? cudf::type_id::DECIMAL64
                                      : cudf::type_id::DECIMAL128;
    auto result   = make_decimal(empty, precision, precision, false);
    EXPECT_EQ(result->size(), 0);
    EXPECT_EQ(result->type().id(), id);
    EXPECT_EQ(result->type().scale(), -precision);
  }
}

TEST_F(DecimalUtilsTest, MakeDecimalLimits)
{
  auto stream    = cuda::stream{cuda::device_ref{rmm::get_current_cuda_device().value()}};
  auto output_mr = rmm::mr::statistics_resource_adaptor{mr()};
  auto check     = [&stream, &output_mr](auto precision, auto bound) {
    using rep      = decltype(bound);
    using decimals = cudf::test::fixed_point_column_wrapper<rep>;
    longs input(
      std::initializer_list<int64_t>{
        0, 1, INT64_MIN, bound - 1, 1 - bound, bound, -bound, INT64_MIN, INT64_MAX},
      std::initializer_list<bool>{1, 1, 0, 1, 1, 1, 1, 1, 1});
    auto slice = cudf::slice(input, {2, 9}).front();
    decimals expected({0, bound - 1, 1 - bound, 0, 0, 0, 0}, {0, 1, 1, 0, 0, 0, 0}, scale_type{1});
    cudf::get_default_stream().sync();
    auto result = make_decimal(slice, precision, -1, true, stream, output_mr);
    stream.sync();
    EXPECT_EQ(output_mr.get_bytes_counter().value, result->alloc_size());
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, expected);
    auto valid = make_decimal(cudf::slice(input, {2, 5}).front(), precision, -1, false);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*valid, cudf::slice(expected, {0, 3}).front());
  };
  check(1, 10);
  check(9, 1000000000);
  check(10, int64_t{10000000000});
  check(18, int64_t{1000000000000000000});
  EXPECT_EQ(output_mr.get_bytes_counter().value, 0);

  longs wide({int64_t{1}, INT64_MIN, INT64_MAX});
  auto narrow = make_decimal(wide, 18, 2, true);
  cudf::test::fixed_point_column_wrapper<int64_t> expected({1, 0, 0}, {1, 0, 0}, scale_type{-2});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*narrow, expected);
  EXPECT_THROW(make_decimal(wide, 18, 2, false), cudf_spark_jni::exception_with_row_index);
  for (auto precision : {19, 38}) {
    auto result = make_decimal(cudf::slice(wide, {1, 3}).front(), precision, -38, false);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, decimal({INT64_MIN, INT64_MAX}, scale_type{38}));
  }
}

TEST_F(DecimalUtilsTest, MakeDecimalFirstOverflow)
{
  std::vector<int64_t> values(523, 10);
  std::vector<bool> valid(523, true);
  valid[3] = false;
  std::fill(values.begin() + 4, values.begin() + 36, -9);
  values[36] = -10;
  longs input(values.begin(), values.end(), valid.begin());
  auto check_first = [](cudf::column_view input, int start, int expected_row) {
    auto slice = cudf::slice(input, {start, 522}).front();
    try {
      make_decimal(slice, 1, 0, false);
      FAIL() << "Expected overflow";
    } catch (cudf_spark_jni::exception_with_row_index const& error) {
      EXPECT_EQ(error.get_row_index(), expected_row);
    }
  };
  check_first(input, 3, 33);
  check_first(input, 36, 0);
  // The only error in this slice lies in the last, partially filled block.
  std::fill(values.begin() + 36, values.begin() + 521, 9);
  longs tail(values.begin(), values.end(), valid.begin());
  check_first(tail, 3, 518);
  auto slice = cudf::slice(input, {3, 522}).front();
  EXPECT_EQ(make_decimal(slice, 1, 0, true)->null_count(), slice.size() - 32);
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
