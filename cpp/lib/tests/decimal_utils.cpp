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

#include <array>
#include <initializer_list>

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
  decimal a({0, 8, 10, 12, 14, 16, 18, 20, 22}, {1, 1, 0, 1, 1, 1, 1, 1, 1}, scale);
  decimal b({0, 0, 2, 2, 3, 2, 4, 3, 5, 2}, {1, 1, 1, 1, 1, 1, 1, 1, 0, 1}, scale);
  auto const lhs = cudf::slice(a, {1, 9}).front();
  auto const rhs = cudf::slice(b, {2, 10}).front();
  std::initializer_list<bool> const valid{1, 0, 1, 1, 1, 1, 0, 1};
  flags overflow({0, 0, 0, 0, 0, 0, 0, 0}, valid);
  auto const check_result = [&](auto const& result, cudf::column_view expected) {
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->get_column(0), overflow);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->get_column(1), expected);
  };

  check_result(add_decimal128(lhs, rhs, 0), decimal({10, 0, 15, 16, 20, 21, 0, 24}, valid, scale));
  check_result(sub_decimal128(lhs, rhs, 0), decimal({6, 0, 9, 12, 12, 15, 0, 20}, valid, scale));
  check_result(cudf::jni::multiply_decimal128(lhs, rhs, 0, false),
               decimal({16, 0, 36, 28, 64, 54, 0, 44}, valid, scale));
  check_result(cudf::jni::divide_decimal128(lhs, rhs, 0),
               decimal({4, 0, 4, 7, 4, 6, 0, 11}, valid, scale));
  check_result(cudf::jni::integer_divide_decimal128(lhs, rhs, 0),
               cudf::test::fixed_width_column_wrapper<int64_t>({4, 0, 4, 7, 4, 6, 0, 11}, valid));
  check_result(cudf::jni::remainder_decimal128(lhs, rhs, 0),
               decimal({0, 0, 0, 0, 0, 0, 0, 0}, valid, scale));
}

TEST_F(DecimalUtilsTest, PartialSecondMaskWord)
{
  std::array<__int128_t, 33> zeros{};
  std::array<bool, 33> valid;
  valid.fill(true);
  valid[31] = false;
  decimal lhs(zeros.begin(), zeros.end(), valid.begin(), scale_type{0});
  decimal rhs(zeros.begin(), zeros.end(), scale_type{0});
  flags overflow(zeros.begin(), zeros.end(), valid.begin());
  check(add_decimal128, lhs, rhs, 0, overflow);
  check(sub_decimal128, lhs, rhs, 0, overflow);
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
