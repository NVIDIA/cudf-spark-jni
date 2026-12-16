/*
 * Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
#include <cudf_test/column_wrapper.hpp>

#include <cudf/copying.hpp>
#include <cudf/scalar/scalar_factories.hpp>

#include <cudf_spark/exception_with_row_index.hpp>
#include <cudf_spark/exception_with_row_index_utilities.hpp>

struct ErrorAtRowTests : public cudf::test::BaseFixture {};

TEST_F(ErrorAtRowTests, unary)
{
  cudf::test::fixed_width_column_wrapper<int64_t> input{{1, 2}, {1, 1}};
  cudf::test::fixed_width_column_wrapper<int64_t> input2{{1, 2}, {1, 0}};
  cudf::test::fixed_width_column_wrapper<int64_t> result{{1, 2}, {1, 0}};

  try {
    cudf_spark_jni::throw_row_error_if_any(input, result, cudf::get_default_stream());
    FAIL() << "Expected error_at_row exception to be thrown";
  } catch (cudf_spark_jni::exception_with_row_index const& e) {
    EXPECT_EQ(e.get_row_index(), 1);
  }

  // This should not throw an exception since input and result has the same nulls
  cudf_spark_jni::throw_row_error_if_any(input2, result, cudf::get_default_stream());
}

TEST_F(ErrorAtRowTests, binary)
{
  cudf::test::fixed_width_column_wrapper<int64_t> input1{{1, 2}, {1, 1}};
  cudf::test::fixed_width_column_wrapper<int64_t> input2{{1, 2}, {1, 1}};
  cudf::test::fixed_width_column_wrapper<int64_t> result{{1, 2}, {1, 0}};

  try {
    cudf_spark_jni::throw_row_error_if_any(input1, input2, result, cudf::get_default_stream());
    FAIL() << "Expected error_at_row exception to be thrown";
  } catch (cudf_spark_jni::exception_with_row_index const& e) {
    EXPECT_EQ(e.get_row_index(), 1);
  }

  // This should not throw an exception since inputs and result has the same nulls
  cudf_spark_jni::throw_row_error_if_any(input1, input1, input1, cudf::get_default_stream());
}

TEST_F(ErrorAtRowTests, ternary)
{
  cudf::test::fixed_width_column_wrapper<int64_t> input1{{1, 2}, {1, 1}};
  cudf::test::fixed_width_column_wrapper<int64_t> input2{{1, 2}, {1, 1}};
  cudf::test::fixed_width_column_wrapper<int64_t> input3{{1, 2}, {1, 1}};
  cudf::test::fixed_width_column_wrapper<int64_t> result{{1, 2}, {1, 0}};

  try {
    cudf_spark_jni::throw_row_error_if_any(
      input1, input2, input3, result, cudf::get_default_stream());
    FAIL() << "Expected error_at_row exception to be thrown";
  } catch (cudf_spark_jni::exception_with_row_index const& e) {
    EXPECT_EQ(e.get_row_index(), 1);
  }

  // This should not throw an exception since inputs and result has the same nulls
  cudf_spark_jni::throw_row_error_if_any(
    input1, input1, input1, input1, cudf::get_default_stream());
}

TEST_F(ErrorAtRowTests, sliced_views_with_nonzero_offset)
{
  // Row 0 is NULL in input (not an error); row 1 is valid in input but NULL in result (error at
  // slice row 0); row 2 is valid in both.
  cudf::test::fixed_width_column_wrapper<int32_t> full_in1{{10, 20, 30}, {0, 1, 1}};
  cudf::test::fixed_width_column_wrapper<int32_t> full_in2{{1, 2, 3}, {1, 1, 1}};
  cudf::test::fixed_width_column_wrapper<int32_t> full_in3{{4, 5, 6}, {1, 1, 1}};
  cudf::test::fixed_width_column_wrapper<int32_t> full_res{{0, 0, 30}, {0, 0, 1}};

  auto const in1_slice = cudf::slice(full_in1, {1, 3}).front();
  auto const in2_slice = cudf::slice(full_in2, {1, 3}).front();
  auto const in3_slice = cudf::slice(full_in3, {1, 3}).front();
  auto const res_slice = cudf::slice(full_res, {1, 3}).front();

  // Unary slice [1, 3): row 0 of the slice overflowed
  try {
    cudf_spark_jni::throw_row_error_if_any(in1_slice, res_slice);
    FAIL() << "Expected exception_with_row_index for unary slice";
  } catch (cudf_spark_jni::exception_with_row_index const& e) {
    EXPECT_EQ(e.get_row_index(), 0);
  }

  // Binary slice [1, 3): row 0 of the slice overflowed
  try {
    cudf_spark_jni::throw_row_error_if_any(in1_slice, in2_slice, res_slice);
    FAIL() << "Expected exception_with_row_index for binary slice";
  } catch (cudf_spark_jni::exception_with_row_index const& e) {
    EXPECT_EQ(e.get_row_index(), 0);
  }

  // Ternary slice [1, 3): row 0 of the slice overflowed
  try {
    cudf_spark_jni::throw_row_error_if_any(in1_slice, in2_slice, in3_slice, res_slice);
    FAIL() << "Expected exception_with_row_index for ternary slice";
  } catch (cudf_spark_jni::exception_with_row_index const& e) {
    EXPECT_EQ(e.get_row_index(), 0);
  }

  // Scalar + sliced column [1, 3)
  auto valid_scalar = cudf::make_numeric_scalar(cudf::data_type{cudf::type_id::INT32});
  static_cast<cudf::numeric_scalar<int32_t>*>(valid_scalar.get())->set_value(2);
  try {
    cudf_spark_jni::throw_row_error_if_any(in1_slice, *valid_scalar, res_slice);
    FAIL() << "Expected exception_with_row_index for scalar-column slice";
  } catch (cudf_spark_jni::exception_with_row_index const& e) {
    EXPECT_EQ(e.get_row_index(), 0);
  }

  // Bit 0 overflows (valid inputs, NULL result), bit 1 is valid: slice [1, 2) must not read bit 0.
  // (Unary is omitted here because it short-circuits on result.null_count() <= input.null_count().)
  cudf::test::fixed_width_column_wrapper<int32_t> err0_in{{10, 20}, {1, 1}};
  cudf::test::fixed_width_column_wrapper<int32_t> err0_res{{0, 20}, {0, 1}};
  auto const ok_in  = cudf::slice(err0_in, {1, 2}).front();
  auto const ok_res = cudf::slice(err0_res, {1, 2}).front();
  EXPECT_NO_THROW(cudf_spark_jni::throw_row_error_if_any(ok_in, ok_in, ok_res));
  EXPECT_NO_THROW(cudf_spark_jni::throw_row_error_if_any(ok_in, ok_in, ok_in, ok_res));
}

TEST_F(ErrorAtRowTests, each_operand_uses_its_own_offset)
{
  using wrapper = cudf::test::fixed_width_column_wrapper<int32_t>;
  wrapper shifted_backing{{0, 1, 1}, {0, 1, 1}};  // bit 0 NULL; [valid, valid] at offset 1
  auto const shifted = cudf::slice(shifted_backing, {1, 3}).front();
  wrapper plain{{1, 1}, {1, 1}};              // [valid, valid] at offset 0
  wrapper res_backing{{0, 0, 0}, {1, 0, 1}};  // bit 0 VALID; [NULL, valid] at offset 1
  auto const res = cudf::slice(res_backing, {1, 3}).front();

  auto expect_row_0 = [](auto&& check) {
    try {
      check();
      FAIL() << "Expected exception_with_row_index";
    } catch (cudf_spark_jni::exception_with_row_index const& e) {
      EXPECT_EQ(e.get_row_index(), 0);
    }
  };
  expect_row_0([&] { cudf_spark_jni::throw_row_error_if_any(shifted, res); });
  expect_row_0([&] { cudf_spark_jni::throw_row_error_if_any(shifted, plain, res); });
  expect_row_0([&] { cudf_spark_jni::throw_row_error_if_any(plain, shifted, res); });
  expect_row_0([&] { cudf_spark_jni::throw_row_error_if_any(shifted, plain, plain, res); });
  expect_row_0([&] { cudf_spark_jni::throw_row_error_if_any(plain, shifted, plain, res); });
  expect_row_0([&] { cudf_spark_jni::throw_row_error_if_any(plain, plain, shifted, res); });
}
