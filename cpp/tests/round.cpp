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
#include <cudf_test/memory_resource_utilities.hpp>

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/fixed_point/fixed_point.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <cuda/stream>

#include <cudf_spark/exception_with_row_index.hpp>
#include <cudf_spark/round_float.hpp>

#include <cstdint>
#include <limits>

struct RoundTests : public cudf::test::BaseFixture {};

TEST_F(RoundTests, FloatsAndDoublesHalfUpAndHalfEven)
{
  cudf::test::fixed_width_column_wrapper<float> floats(
    {1.234f, 25.66f, 0.0f, 154.9f, 2346.0f, -1.5f, -2.5f}, {1, 1, 0, 1, 1, 1, 1});

  auto up0   = cudf_spark::round(floats, 0, cudf::rounding_method::HALF_UP);
  auto up1   = cudf_spark::round(floats, 1, cudf::rounding_method::HALF_UP);
  auto upm1  = cudf_spark::round(floats, -1, cudf::rounding_method::HALF_UP);
  auto even0 = cudf_spark::round(floats, 0, cudf::rounding_method::HALF_EVEN);

  cudf::test::fixed_width_column_wrapper<float> exp_up0(
    {1.0f, 26.0f, 0.0f, 155.0f, 2346.0f, -2.0f, -3.0f}, {1, 1, 0, 1, 1, 1, 1});
  cudf::test::fixed_width_column_wrapper<float> exp_up1(
    {1.2f, 25.7f, 0.0f, 154.9f, 2346.0f, -1.5f, -2.5f}, {1, 1, 0, 1, 1, 1, 1});
  cudf::test::fixed_width_column_wrapper<float> exp_upm1(
    {0.0f, 30.0f, 0.0f, 150.0f, 2350.0f, -0.0f, -0.0f}, {1, 1, 0, 1, 1, 1, 1});
  cudf::test::fixed_width_column_wrapper<float> exp_even0(
    {1.0f, 26.0f, 0.0f, 155.0f, 2346.0f, -2.0f, -2.0f}, {1, 1, 0, 1, 1, 1, 1});

  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*up0, exp_up0);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*up1, exp_up1);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*upm1, exp_upm1);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*even0, exp_even0);
}

TEST_F(RoundTests, IntegralAnsiOverflowBoundariesAllWidths)
{
  // INT8: max=127, min=-128; at scale=-1, HALF_UP overflows at >= 125 or <= -125, HALF_EVEN at >=
  // 125 or <= -126
  cudf::test::fixed_width_column_wrapper<int8_t> i8_safe({124, -124, 127}, {1, 1, 0});
  auto r_i8 = cudf_spark::round(i8_safe, -1, cudf::rounding_method::HALF_UP, /*is_ansi_mode=*/true);
  cudf::test::fixed_width_column_wrapper<int8_t> exp_i8({120, -120, 0}, {1, 1, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*r_i8, exp_i8);

  // Sliced view where underlying row 0 overflows (outside slice), row 1 is NULL, row 2 overflows
  cudf::test::fixed_width_column_wrapper<int16_t> i16_backing({32767, 32767, 32765}, {1, 0, 1});
  auto const i16_slice = cudf::slice(i16_backing, {1, 3}).front();
  try {
    (void)cudf_spark::round(i16_slice, -1, cudf::rounding_method::HALF_UP, /*is_ansi_mode=*/true);
    FAIL() << "Expected exception_with_row_index at slice row 1";
  } catch (cudf_spark::exception_with_row_index const& e) {
    EXPECT_EQ(e.get_row_index(), 1);
  }

  // INT64 scale = -19 boundary: HALF_UP safe in [-4999999999999999999, 4999999999999999999],
  // HALF_EVEN safe in [-5000000000000000000, 5000000000000000000]
  cudf::test::fixed_width_column_wrapper<int64_t> i64_boundary({5000000000000000000LL});
  EXPECT_NO_THROW((void)cudf_spark::round(
    i64_boundary, -19, cudf::rounding_method::HALF_EVEN, /*is_ansi_mode=*/true));
  try {
    (void)cudf_spark::round(
      i64_boundary, -19, cudf::rounding_method::HALF_UP, /*is_ansi_mode=*/true);
    FAIL() << "Expected exception_with_row_index for INT64 scale=-19 HALF_UP";
  } catch (cudf_spark::exception_with_row_index const& e) {
    EXPECT_EQ(e.get_row_index(), 0);
  }
}

TEST_F(RoundTests, FixedPointAndNonDefaultStreamMemoryResource)
{
  auto stream    = cuda::stream{cuda::device_ref{rmm::get_current_cuda_device().value()}};
  auto output_mr = rmm::mr::statistics_resource_adaptor{mr()};
  cudf::get_default_stream().sync();

  cudf::test::fixed_point_column_wrapper<int64_t> dec64(
    {1250L, 1350L, 0L}, {true, true, false}, numeric::scale_type{-3});
  auto res = cudf_spark::round(
    dec64, 1, cudf::rounding_method::HALF_EVEN, /*is_ansi_mode=*/true, stream, output_mr);
  stream.sync();

  EXPECT_EQ(output_mr.get_bytes_counter().value, res->alloc_size());
  EXPECT_EQ(res->type(), (cudf::data_type{cudf::type_id::DECIMAL64, numeric::scale_type{-1}}));
  cudf::test::fixed_point_column_wrapper<int64_t> exp_dec64(
    {12L, 14L, 0L}, {true, true, false}, numeric::scale_type{-1});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*res, exp_dec64);

  res.reset();
  stream.sync();
  EXPECT_EQ(output_mr.get_bytes_counter().value, 0);
}
