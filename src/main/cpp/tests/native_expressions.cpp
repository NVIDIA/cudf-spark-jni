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

#include <cudf/copying.hpp>
#include <cudf/fixed_point/fixed_point.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/strings/convert/convert_fixed_point.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <cuda/stream>

#include <spark_rapids_jni/decimal_utils.hpp>
#include <spark_rapids_jni/exception_with_row_index.hpp>
#include <spark_rapids_jni/exception_with_row_index_utilities.hpp>
#include <spark_rapids_jni/multiply.hpp>
#include <spark_rapids_jni/native_expressions.hpp>
#include <spark_rapids_jni/round_float.hpp>

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace {

std::unique_ptr<cudf::column> make_dec128_from_strings(std::vector<std::string> const& vals,
                                                       std::vector<bool> const& valid,
                                                       int32_t spark_scale)
{
  cudf::test::strings_column_wrapper str_col(vals.begin(), vals.end(), valid.begin());
  return cudf::strings::to_fixed_point(
    cudf::strings_column_view{str_col},
    cudf::data_type{cudf::type_id::DECIMAL128, numeric::scale_type{-spark_scale}});
}

std::unique_ptr<cudf::column> make_dec128_from_strings(std::vector<std::string> const& vals,
                                                       int32_t spark_scale)
{
  std::vector<bool> valid(vals.size(), true);
  return make_dec128_from_strings(vals, valid, spark_scale);
}

}  // namespace

struct NativeMultiplyTests : public cudf::test::BaseFixture {};

TEST_F(NativeMultiplyTests, IntegralLegacyTryAndAnsiModes)
{
  auto const max_i32 = std::numeric_limits<int32_t>::max();
  cudf::test::fixed_width_column_wrapper<int32_t> left({0, 3, max_i32, max_i32}, {1, 1, 0, 1});
  cudf::test::fixed_width_column_wrapper<int32_t> right({5, 7, 2, 2}, {1, 1, 1, 1});

  auto legacy =
    spark_rapids_jni::multiply(left, right, /*is_ansi_mode=*/false, /*is_try_mode=*/false);
  cudf::test::fixed_width_column_wrapper<int32_t> expected_legacy({0, 21, 0, -2}, {1, 1, 0, 1});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*legacy, expected_legacy);

  auto try_res =
    spark_rapids_jni::multiply(left, right, /*is_ansi_mode=*/false, /*is_try_mode=*/true);
  cudf::test::fixed_width_column_wrapper<int32_t> expected_try({0, 21, 0, 0}, {1, 1, 0, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*try_res, expected_try);

  try {
    (void)spark_rapids_jni::multiply(left, right, /*is_ansi_mode=*/true, /*is_try_mode=*/false);
    FAIL() << "Expected exception_with_row_index";
  } catch (spark_rapids_jni::exception_with_row_index const& e) {
    EXPECT_EQ(e.get_row_index(), 3);
  }
}

TEST_F(NativeMultiplyTests, ScalarOperands)
{
  auto const max_i64 = std::numeric_limits<int64_t>::max();
  cudf::test::fixed_width_column_wrapper<int64_t> col({0L, 4L, max_i64});
  auto two_scalar = cudf::make_numeric_scalar(cudf::data_type{cudf::type_id::INT64});
  static_cast<cudf::numeric_scalar<int64_t>*>(two_scalar.get())->set_value(2L);

  auto res_cs =
    spark_rapids_jni::multiply(col, *two_scalar, /*is_ansi_mode=*/false, /*is_try_mode=*/true);
  auto res_sc =
    spark_rapids_jni::multiply(*two_scalar, col, /*is_ansi_mode=*/false, /*is_try_mode=*/true);
  cudf::test::fixed_width_column_wrapper<int64_t> expected({0L, 8L, 0L}, {1, 1, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*res_cs, expected);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*res_sc, expected);

  try {
    (void)spark_rapids_jni::multiply(
      *two_scalar, col, /*is_ansi_mode=*/true, /*is_try_mode=*/false);
    FAIL() << "Expected exception_with_row_index";
  } catch (spark_rapids_jni::exception_with_row_index const& e) {
    EXPECT_EQ(e.get_row_index(), 2);
  }
}

TEST_F(NativeMultiplyTests, Decimal128InterimCastAndOverflow)
{
  auto lhs = make_dec128_from_strings(
    {"-8533444864753048107770677711.1312637916", "577694938495380589068894346.7625198736"}, 10);
  auto rhs =
    make_dec128_from_strings({"-12.0000000000", "-1258508260891400005608241690.1564700995"}, 10);

  auto tbl         = cudf::jni::multiply_decimal128(*lhs, *rhs, -6, /*cast_interim_result=*/true);
  auto cols        = tbl->release();
  auto overflow    = std::move(cols[0]);
  auto raw_product = std::move(cols[1]);

  auto null_dec = cudf::make_fixed_point_scalar<numeric::decimal128>(0, numeric::scale_type{-6});
  null_dec->set_valid_async(false);
  auto non_ansi_res = cudf::copy_if_else(*null_dec, raw_product->view(), overflow->view());

  auto expected = make_dec128_from_strings(
    {"102401338377036577293248132533.575166", "0.000000"}, {true, false}, 6);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*non_ansi_res, *expected);

  try {
    spark_rapids_jni::throw_row_error_if_any(*lhs, *rhs, non_ansi_res->view());
    FAIL() << "Expected exception_with_row_index on row 1";
  } catch (spark_rapids_jni::exception_with_row_index const& e) {
    EXPECT_EQ(e.get_row_index(), 1);
  }

  auto tbl_no_interim =
    cudf::jni::multiply_decimal128(*lhs, *rhs, -6, /*cast_interim_result=*/false);
  auto row0_no_interim = cudf::slice(tbl_no_interim->get_column(1).view(), {0, 1}).front();
  auto expected_exact  = make_dec128_from_strings({"102401338377036577293248132533.575165"}, 6);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(row0_no_interim, *expected_exact);
}

TEST_F(NativeMultiplyTests, NonDefaultStreamAndMemoryResource)
{
  auto lhs = make_dec128_from_strings({"1.50", "2.50"}, 2);
  auto rhs = make_dec128_from_strings({"2.00", "2.00"}, 2);

  auto stream       = cuda::stream{cuda::device_ref{rmm::get_current_cuda_device().value()}};
  auto output_mr    = rmm::mr::statistics_resource_adaptor{mr()};
  auto temporary_mr = rmm::mr::statistics_resource_adaptor{mr()};
  cudf::get_default_stream().sync();

  std::unique_ptr<cudf::column> product;
  {
    auto scoped = cudf::test::scoped_current_device_resource{temporary_mr};
    auto tbl    = cudf::jni::multiply_decimal128(*lhs, *rhs, -4, true, stream, output_mr);
    product     = std::move(tbl->release()[1]);
    stream.sync();
  }
  EXPECT_GT(output_mr.get_bytes_counter().value, 0);
  EXPECT_EQ(temporary_mr.get_bytes_counter().value, 0);

  auto expected = make_dec128_from_strings({"3.0000", "5.0000"}, 4);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*product, *expected);
  product.reset();
  stream.sync();
  EXPECT_EQ(output_mr.get_bytes_counter().value, 0);
}

struct NativeRoundTests : public cudf::test::BaseFixture {};

TEST_F(NativeRoundTests, IntegralHalfUpHalfEvenAndAnsiOverflow)
{
  cudf::test::fixed_width_column_wrapper<int8_t> bytes({10, 125, -50}, {1, 1, 1});

  try {
    (void)spark_rapids_jni::round(bytes, -1, cudf::rounding_method::HALF_UP, /*is_ansi_mode=*/true);
    FAIL() << "Expected exception_with_row_index at row 1";
  } catch (spark_rapids_jni::exception_with_row_index const& e) {
    EXPECT_EQ(e.get_row_index(), 1);
  }

  auto bround_ok =
    spark_rapids_jni::round(bytes, -1, cudf::rounding_method::HALF_EVEN, /*is_ansi_mode=*/true);
  cudf::test::fixed_width_column_wrapper<int8_t> expected({10, 120, -50}, {1, 1, 1});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*bround_ok, expected);
}

TEST_F(NativeRoundTests, FloatDoubleAndFixedPointRounding)
{
  cudf::test::fixed_width_column_wrapper<double> doubles({1.5, 2.5, 1.35, -1.5}, {1, 1, 0, 1});

  auto r_up   = spark_rapids_jni::round(doubles, 0, cudf::rounding_method::HALF_UP, false);
  auto r_even = spark_rapids_jni::round(doubles, 0, cudf::rounding_method::HALF_EVEN, false);

  cudf::test::fixed_width_column_wrapper<double> expected_up({2.0, 3.0, 0.0, -2.0}, {1, 1, 0, 1});
  cudf::test::fixed_width_column_wrapper<double> expected_even({2.0, 2.0, 0.0, -2.0}, {1, 1, 0, 1});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*r_up, expected_up);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*r_even, expected_even);

  cudf::test::fixed_point_column_wrapper<int32_t> dec({125, 135}, numeric::scale_type{-2});
  auto dec_even = spark_rapids_jni::round(dec, 1, cudf::rounding_method::HALF_EVEN, false);
  cudf::test::fixed_point_column_wrapper<int32_t> expected_dec({12, 14}, numeric::scale_type{-1});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*dec_even, expected_dec);
}

TEST_F(NativeRoundTests, HighLevelExprRoundAndDecimalMultiply)
{
  // Negative zero normalization at scale 0 & special float preservation at extreme negative scale
  auto const inf = std::numeric_limits<double>::infinity();
  cudf::test::fixed_width_column_wrapper<double> fp({-0.0, 2.5, inf, -inf});
  auto fp_r0   = spark_rapids_jni::expr::round(fp, 0, cudf::rounding_method::HALF_EVEN, false);
  auto host_r0 = cudf::test::to_host<double>(*fp_r0).first;
  EXPECT_FALSE(std::signbit(host_r0[0]));
  EXPECT_DOUBLE_EQ(host_r0[1], 2.0);
  EXPECT_TRUE(std::isinf(host_r0[2]) && host_r0[2] > 0);
  EXPECT_TRUE(std::isinf(host_r0[3]) && host_r0[3] < 0);

  // Int64 scale -19 wrap-around in non-ANSI mode vs exception in ANSI mode
  cudf::test::fixed_width_column_wrapper<int64_t> i64({100L, 5000000000000000001L});
  auto i64_wrap = spark_rapids_jni::expr::round(i64, -19, cudf::rounding_method::HALF_UP, false);
  cudf::test::fixed_width_column_wrapper<int64_t> expected_wrap(
    {int64_t{0}, int64_t{-8446744073709551616LL}});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*i64_wrap, expected_wrap);
  EXPECT_THROW((void)spark_rapids_jni::expr::round(i64, -19, cudf::rounding_method::HALF_UP, true),
               spark_rapids_jni::exception_with_row_index);

  // High-level decimal_multiply (regular path + 128-bit long path)
  cudf::test::fixed_point_column_wrapper<int32_t> da({12345, -200}, numeric::scale_type{-2});
  cudf::test::fixed_point_column_wrapper<int32_t> db({100, 350}, numeric::scale_type{-2});
  auto d_mul = spark_rapids_jni::expr::decimal_multiply(da, 5, db, 5, 11, 4, false, true);
  cudf::test::fixed_point_column_wrapper<int64_t> expected_dmul({1234500L, -70000L},
                                                                numeric::scale_type{-4});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*d_mul, expected_dmul);
}
