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

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/fixed_point/fixed_point.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/strings/convert/convert_fixed_point.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <cudf_spark/decimal_utils.hpp>
#include <cudf_spark/exception_with_row_index.hpp>
#include <cudf_spark/exception_with_row_index_utilities.hpp>
#include <cudf_spark/multiply.hpp>
#include <cudf_spark/round_float.hpp>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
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
    cudf_spark_jni::multiply(left, right, /*is_ansi_mode=*/false, /*is_try_mode=*/false);
  cudf::test::fixed_width_column_wrapper<int32_t> expected_legacy({0, 21, 0, -2}, {1, 1, 0, 1});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*legacy, expected_legacy);

  auto try_res =
    cudf_spark_jni::multiply(left, right, /*is_ansi_mode=*/false, /*is_try_mode=*/true);
  cudf::test::fixed_width_column_wrapper<int32_t> expected_try({0, 21, 0, 0}, {1, 1, 0, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*try_res, expected_try);

  try {
    (void)cudf_spark_jni::multiply(left, right, /*is_ansi_mode=*/true, /*is_try_mode=*/false);
    FAIL() << "Expected exception_with_row_index";
  } catch (cudf_spark_jni::exception_with_row_index const& e) {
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
    cudf_spark_jni::multiply(col, *two_scalar, /*is_ansi_mode=*/false, /*is_try_mode=*/true);
  auto res_sc =
    cudf_spark_jni::multiply(*two_scalar, col, /*is_ansi_mode=*/false, /*is_try_mode=*/true);
  cudf::test::fixed_width_column_wrapper<int64_t> expected({0L, 8L, 0L}, {1, 1, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*res_cs, expected);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*res_sc, expected);

  try {
    (void)cudf_spark_jni::multiply(*two_scalar, col, /*is_ansi_mode=*/true, /*is_try_mode=*/false);
    FAIL() << "Expected exception_with_row_index";
  } catch (cudf_spark_jni::exception_with_row_index const& e) {
    EXPECT_EQ(e.get_row_index(), 2);
  }
}

TEST_F(NativeMultiplyTests, SlicedColumnViewAnsiCheck)
{
  auto const max_i32 = std::numeric_limits<int32_t>::max();
  // Underlying bit 0 is NULL, bit 1 is valid and overflows; slicing [1, 3) shifts offset to 1.
  cudf::test::fixed_width_column_wrapper<int32_t> backing_left({0, max_i32, 5}, {0, 1, 1});
  cudf::test::fixed_width_column_wrapper<int32_t> right({2, 3}, {1, 1});
  auto const sliced_left = cudf::slice(backing_left, {1, 3}).front();

  try {
    (void)cudf_spark_jni::multiply(
      sliced_left, right, /*is_ansi_mode=*/true, /*is_try_mode=*/false);
    FAIL() << "Expected exception_with_row_index on sliced column view";
  } catch (cudf_spark_jni::exception_with_row_index const& e) {
    EXPECT_EQ(e.get_row_index(), 0);
  }

  // Underlying bit 0 overflows (outside slice), bit 1 is NULL, bit 2 is valid: slice [1, 3) must
  // not spuriously throw.
  cudf::test::fixed_width_column_wrapper<int32_t> backing_safe({max_i32, 0, 5}, {1, 0, 1});
  auto const sliced_safe = cudf::slice(backing_safe, {1, 3}).front();
  auto res =
    cudf_spark_jni::multiply(sliced_safe, right, /*is_ansi_mode=*/true, /*is_try_mode=*/false);
  cudf::test::fixed_width_column_wrapper<int32_t> expected({0, 15}, {0, 1});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*res, expected);
}

TEST_F(NativeMultiplyTests, ScalarValidityIsReadOnCallerStream)
{
  cudf::test::fixed_width_column_wrapper<int64_t> col({3L, -4L, 5L});
  cudf::test::fixed_width_column_wrapper<int64_t> all_null({0L, 0L, 0L}, {0, 0, 0});
  auto stream = cuda::stream{cuda::device_ref{rmm::get_current_cuda_device().value()}};
  auto s      = cudf::make_numeric_scalar(cudf::data_type{cudf::type_id::INT64}, stream);

  // Make `s` valid, then queue "make it null" on `stream` behind a 200 ms host callback.
  auto queue_set_null = [&] {
    static_cast<cudf::numeric_scalar<int64_t>*>(s.get())->set_value(10L, stream);
    stream.sync();
    ASSERT_EQ(
      cudaLaunchHostFunc(
        stream.get(),
        [](auto) { std::this_thread::sleep_for(std::chrono::milliseconds(200)); },  // NOSONAR
        nullptr),
      cudaSuccess);
    s->set_valid_async(false, stream);
  };

  queue_set_null();
  auto res_cs = cudf_spark_jni::multiply(col, *s, false, false, stream);
  stream.sync();
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*res_cs, all_null);

  queue_set_null();
  auto res_sc = cudf_spark_jni::multiply(*s, col, false, false, stream);
  stream.sync();
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*res_sc, all_null);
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
    cudf_spark_jni::throw_row_error_if_any(*lhs, *rhs, non_ansi_res->view());
    FAIL() << "Expected exception_with_row_index on row 1";
  } catch (cudf_spark_jni::exception_with_row_index const& e) {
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
  auto lhs = make_dec128_from_strings({"1.50", "2.50"}, {true, false}, 2);
  auto rhs = make_dec128_from_strings({"2.00", "2.00"}, {true, true}, 2);

  auto stream       = cuda::stream{cuda::device_ref{rmm::get_current_cuda_device().value()}};
  auto output_mr    = rmm::mr::statistics_resource_adaptor{mr()};
  auto temporary_mr = rmm::mr::statistics_resource_adaptor{mr()};
  cudf::get_default_stream().sync();

  std::unique_ptr<cudf::table> tbl;
  {
    auto scoped = cudf::test::scoped_current_device_resource{temporary_mr};
    tbl         = cudf::jni::multiply_decimal128(*lhs, *rhs, -4, true, stream, output_mr);
    stream.sync();
  }
  EXPECT_EQ(output_mr.get_bytes_counter().value, tbl->alloc_size());
  EXPECT_EQ(temporary_mr.get_bytes_counter().value, 0);

  auto expected_overflow = cudf::test::fixed_width_column_wrapper<bool>({false, false}, {1, 0});
  auto expected_product  = make_dec128_from_strings({"3.0000", "0.0000"}, {true, false}, 4);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(tbl->get_column(0), expected_overflow);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(tbl->get_column(1), *expected_product);
  tbl.reset();
  stream.sync();
  EXPECT_EQ(output_mr.get_bytes_counter().value, 0);
}

TEST_F(NativeMultiplyTests, Decimal128AllOpsAndFloatCastMemoryResource)
{
  auto lhs = make_dec128_from_strings({"7.50", "2.50"}, {true, false}, 2);
  auto rhs = make_dec128_from_strings({"2.00", "2.00"}, {true, true}, 2);

  auto stream       = cuda::stream{cuda::device_ref{rmm::get_current_cuda_device().value()}};
  auto output_mr    = rmm::mr::statistics_resource_adaptor{mr()};
  auto temporary_mr = rmm::mr::statistics_resource_adaptor{mr()};
  cudf::get_default_stream().sync();

  auto check_table_op = [&](auto op_fn, cudf::column_view const& expected_col) {
    std::unique_ptr<cudf::table> tbl;
    {
      auto scoped = cudf::test::scoped_current_device_resource{temporary_mr};
      tbl         = op_fn(stream, output_mr);
      stream.sync();
    }
    EXPECT_EQ(output_mr.get_bytes_counter().value, tbl->alloc_size());
    EXPECT_EQ(temporary_mr.get_bytes_counter().value, 0);
    auto expected_overflow = cudf::test::fixed_width_column_wrapper<bool>({false, false}, {1, 0});
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(tbl->get_column(0), expected_overflow);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(tbl->get_column(1), expected_col);
    tbl.reset();
    stream.sync();
    EXPECT_EQ(output_mr.get_bytes_counter().value, 0);
  };

  auto exp_div = make_dec128_from_strings({"3.7500", "0.0000"}, {true, false}, 4);
  check_table_op(
    [&](cuda::stream_ref s, auto& m) { return cudf::jni::divide_decimal128(*lhs, *rhs, -4, s, m); },
    *exp_div);

  cudf::test::fixed_width_column_wrapper<int64_t> exp_idiv({3L, 0L}, {1, 0});
  check_table_op([&](cuda::stream_ref s,
                     auto& m) { return cudf::jni::integer_divide_decimal128(*lhs, *rhs, 0, s, m); },
                 exp_idiv);

  auto exp_rem = make_dec128_from_strings({"1.50", "0.00"}, {true, false}, 2);
  check_table_op([&](cuda::stream_ref s,
                     auto& m) { return cudf::jni::remainder_decimal128(*lhs, *rhs, -2, s, m); },
                 *exp_rem);

  auto exp_add = make_dec128_from_strings({"9.50", "0.00"}, {true, false}, 2);
  check_table_op(
    [&](cuda::stream_ref s, auto& m) { return cudf::jni::add_decimal128(*lhs, *rhs, -2, s, m); },
    *exp_add);

  auto exp_sub = make_dec128_from_strings({"5.50", "0.00"}, {true, false}, 2);
  check_table_op(
    [&](cuda::stream_ref s, auto& m) { return cudf::jni::sub_decimal128(*lhs, *rhs, -2, s, m); },
    *exp_sub);

  // Verify floating_point_to_decimal mr allocation and row-index return contract (-1 vs >= 0)
  cudf::test::fixed_width_column_wrapper<double> fp_ok({1.25, -3.5}, {1, 0});
  auto [dec_ok, fail_ok] = cudf::jni::floating_point_to_decimal(
    fp_ok, cudf::data_type{cudf::type_id::DECIMAL64, -2}, /*precision=*/5, stream, output_mr);
  stream.sync();
  EXPECT_EQ(fail_ok, -1);
  EXPECT_EQ(output_mr.get_bytes_counter().value, dec_ok->alloc_size());
  dec_ok.reset();
  stream.sync();
  EXPECT_EQ(output_mr.get_bytes_counter().value, 0);

  cudf::test::fixed_width_column_wrapper<double> fp_overflow({999.99, 1.0});
  auto [dec_ovf, fail_ovf] = cudf::jni::floating_point_to_decimal(
    fp_overflow, cudf::data_type{cudf::type_id::DECIMAL32, -2}, /*precision=*/4, stream, output_mr);
  stream.sync();
  EXPECT_EQ(fail_ovf, 0);
  EXPECT_EQ(output_mr.get_bytes_counter().value, dec_ovf->alloc_size());
  dec_ovf.reset();
  stream.sync();
  EXPECT_EQ(output_mr.get_bytes_counter().value, 0);
}

TEST_F(NativeMultiplyTests, Decimal128RejectsUnsupportedScales)
{
  cudf::test::fixed_point_column_wrapper<__int128_t> s0({1}, numeric::scale_type{0});
  cudf::test::fixed_point_column_wrapper<__int128_t> s_neg20({1}, numeric::scale_type{-20});
  cudf::test::fixed_point_column_wrapper<__int128_t> s_pos20({1}, numeric::scale_type{20});
  cudf::test::fixed_point_column_wrapper<__int128_t> s_oob({1}, numeric::scale_type{39});

  // Target or input scales outside [-38, 38] (and non-zero integer_divide scale)
  EXPECT_THROW(cudf::jni::multiply_decimal128(s0, s0, 39, false), std::invalid_argument);
  EXPECT_THROW(cudf::jni::divide_decimal128(s0, s0, 40), std::invalid_argument);
  EXPECT_THROW(cudf::jni::integer_divide_decimal128(s0, s0, 1), std::invalid_argument);
  EXPECT_THROW(cudf::jni::remainder_decimal128(s0, s0, -39), std::invalid_argument);
  EXPECT_THROW(cudf::jni::add_decimal128(s0, s0, 39), std::invalid_argument);
  EXPECT_THROW(cudf::jni::sub_decimal128(s_oob, s0, 0), std::invalid_argument);

  // Individual scales in [-38, 38] whose rounding divisor exponent (40) exceeds 128-bit 10^38
  EXPECT_THROW(cudf::jni::multiply_decimal128(s_neg20, s_neg20, 0, false), std::invalid_argument);
  EXPECT_THROW(cudf::jni::divide_decimal128(s_neg20, s0, 20), std::invalid_argument);
  EXPECT_THROW(cudf::jni::integer_divide_decimal128(s_neg20, s_pos20, 0), std::invalid_argument);
  EXPECT_THROW(cudf::jni::remainder_decimal128(s_neg20, s0, 20), std::invalid_argument);
  EXPECT_THROW(cudf::jni::add_decimal128(s_neg20, s0, 20), std::invalid_argument);
  EXPECT_THROW(cudf::jni::sub_decimal128(s_neg20, s0, 20), std::invalid_argument);
}

struct NativeRoundTests : public cudf::test::BaseFixture {
  template <typename T>
  void check_rounded_zero_slice(cudf::column_view const& slice,
                                int32_t places,
                                cudf::rounding_method method,
                                cudf_spark_jni::negative_zero_policy zero_policy,
                                cuda::stream& stream)
  {
    rmm::mr::statistics_resource_adaptor output_mr{mr()};
    auto result =
      cudf_spark_jni::round(slice, places, method, true, zero_policy, stream, output_mr);
    stream.sync();
    EXPECT_EQ(output_mr.get_bytes_counter().value, result->alloc_size());
    EXPECT_EQ(output_mr.get_bytes_counter().total, result->alloc_size());
    auto [data, mask]    = cudf::test::to_host<T>(*result);
    bool const normalize = (zero_policy == cudf_spark_jni::negative_zero_policy::NORMALIZE);
    for (int i : {0, 1}) {
      EXPECT_EQ(data[i], T{0});
      EXPECT_EQ(std::signbit(data[i]), !normalize && (places == 0 || std::is_same_v<T, double>));
    }
    EXPECT_TRUE(std::isnan(data[2]));
    EXPECT_EQ(data[3], std::numeric_limits<T>::infinity());
    EXPECT_EQ(data[4], -std::numeric_limits<T>::infinity());
    EXPECT_EQ(data[5], T{-20});
    ASSERT_EQ(result->null_count(), 1);
    EXPECT_FALSE(cudf::bit_is_set(mask.data(), 6));
    cudf::test::get_default_stream().sync();
    result.reset();
    stream.sync();
    EXPECT_EQ(output_mr.get_bytes_counter().value, 0);
  }

  template <typename T>
  void check_normalize_negative_zero(cuda::stream& stream)
  {
    auto const inf = std::numeric_limits<T>::infinity();
    auto const nan = std::numeric_limits<T>::quiet_NaN();
    cudf::test::fixed_width_column_wrapper<T> input(
      {T{1}, -T{0}, T(-0.001), nan, inf, -inf, T{-20}, T{1}}, {1, 1, 1, 1, 1, 1, 1, 0});
    auto slice = cudf::slice(input, {1, 8}).front();
    for (auto method : {cudf::rounding_method::HALF_UP, cudf::rounding_method::HALF_EVEN}) {
      auto base = cudf_spark_jni::round(slice, 0, method);
      EXPECT_TRUE(std::signbit(cudf::test::to_host<T>(*base).first[0]));
      auto original = cudf_spark_jni::round(slice, 0, method, false);
      EXPECT_TRUE(std::signbit(cudf::test::to_host<T>(*original).first[0]));
      auto normalized = cudf_spark_jni::round(
        slice, 0, method, false, cudf_spark_jni::negative_zero_policy::NORMALIZE);
      EXPECT_FALSE(std::signbit(cudf::test::to_host<T>(*normalized).first[0]));
      cudf::test::get_default_stream().sync();

      {
        cudf::test::stream_checking_resource_adaptor raw_stream_mr{mr(), true, true};
        cudaStream_t const raw_stream = stream.get();
        std::unique_ptr<cudf::column> raw_res;
        {
          cudf::test::scoped_current_device_resource const scope{raw_stream_mr};
          raw_res = cudf_spark_jni::round(slice, 0, method, false, raw_stream);
          stream.sync();
        }
        EXPECT_TRUE(std::signbit(cudf::test::to_host<T>(*raw_res).first[0]));
        cudf::test::get_default_stream().sync();
        raw_res.reset();
        stream.sync();
      }

      for (auto places : {-1, 0, 2}) {
        for (auto policy : {cudf_spark_jni::negative_zero_policy::RETAIN,
                            cudf_spark_jni::negative_zero_policy::NORMALIZE}) {
          check_rounded_zero_slice<T>(slice, places, method, policy, stream);
        }
      }
    }
  }
};

TEST_F(NativeRoundTests, IntegralHalfUpHalfEvenAndAnsiOverflow)
{
  cudf::test::fixed_width_column_wrapper<int8_t> bytes({10, 125, -50}, {1, 1, 1});

  auto check_overflow = [&bytes](auto... options) {
    try {
      (void)cudf_spark_jni::round(
        bytes, -1, cudf::rounding_method::HALF_UP, /*is_ansi_mode=*/true, options...);
      FAIL() << "Expected exception_with_row_index at row 1";
    } catch (cudf_spark_jni::exception_with_row_index const& error) {
      EXPECT_EQ(error.get_row_index(), 1);
    }
  };
  check_overflow();
  check_overflow(
    cudf_spark_jni::negative_zero_policy::NORMALIZE, cudf::test::get_default_stream(), mr());
  EXPECT_THROW(cudf_spark_jni::round(bytes,
                                     0,
                                     cudf::rounding_method::HALF_UP,
                                     false,
                                     static_cast<cudf_spark_jni::negative_zero_policy>(99)),
               cudf::logic_error);

  auto bround_ok =
    cudf_spark_jni::round(bytes, -1, cudf::rounding_method::HALF_EVEN, /*is_ansi_mode=*/true);
  cudf::test::fixed_width_column_wrapper<int8_t> expected({10, 120, -50}, {1, 1, 1});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*bround_ok, expected);
}

TEST_F(NativeRoundTests, FloatDoubleAndFixedPointRounding)
{
  cudf::test::fixed_width_column_wrapper<double> doubles({1.5, 2.5, 1.35, -1.5}, {1, 1, 0, 1});

  auto r_up   = cudf_spark_jni::round(doubles, 0, cudf::rounding_method::HALF_UP, false);
  auto r_even = cudf_spark_jni::round(doubles, 0, cudf::rounding_method::HALF_EVEN, false);

  cudf::test::fixed_width_column_wrapper<double> expected_up({2.0, 3.0, 0.0, -2.0}, {1, 1, 0, 1});
  cudf::test::fixed_width_column_wrapper<double> expected_even({2.0, 2.0, 0.0, -2.0}, {1, 1, 0, 1});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*r_up, expected_up);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*r_even, expected_even);

  cudf::test::fixed_point_column_wrapper<int32_t> dec({125, 135}, numeric::scale_type{-2});
  auto dec_even = cudf_spark_jni::round(dec, 1, cudf::rounding_method::HALF_EVEN, false);
  cudf::test::fixed_point_column_wrapper<int32_t> expected_dec({12, 14}, numeric::scale_type{-1});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*dec_even, expected_dec);
  EXPECT_EQ(dec_even->type(), (cudf::data_type{cudf::type_id::DECIMAL32, numeric::scale_type{-1}}));
}

TEST_F(NativeRoundTests, NormalizeNegativeZero)
{
  auto stream = cuda::stream{cuda::device_ref{rmm::get_current_cuda_device().value()}};
  check_normalize_negative_zero<float>(stream);
  check_normalize_negative_zero<double>(stream);
}

TEST_F(NativeRoundTests, EmptyInputsPreserveExpectedOutputTypeAndScale)
{
  auto empty_dec128 =
    cudf::make_empty_column(cudf::data_type{cudf::type_id::DECIMAL128, numeric::scale_type{-4}});
  auto res_ansi =
    cudf_spark_jni::round(*empty_dec128, 1, cudf::rounding_method::HALF_UP, /*is_ansi_mode=*/true);
  auto res_non_ansi = cudf_spark_jni::round(
    *empty_dec128, -2, cudf::rounding_method::HALF_EVEN, /*is_ansi_mode=*/false);

  EXPECT_EQ(res_ansi->size(), 0);
  EXPECT_EQ(res_ansi->type(),
            (cudf::data_type{cudf::type_id::DECIMAL128, numeric::scale_type{-1}}));
  EXPECT_EQ(res_non_ansi->size(), 0);
  EXPECT_EQ(res_non_ansi->type(),
            (cudf::data_type{cudf::type_id::DECIMAL128, numeric::scale_type{2}}));

  auto empty_i32 = cudf::make_empty_column(cudf::data_type{cudf::type_id::INT32});
  auto res_i32 =
    cudf_spark_jni::round(*empty_i32, -1, cudf::rounding_method::HALF_UP, /*is_ansi_mode=*/true);
  EXPECT_EQ(res_i32->size(), 0);
  EXPECT_EQ(res_i32->type(), cudf::data_type{cudf::type_id::INT32});

  auto empty_f64 = cudf::make_empty_column(cudf::data_type{cudf::type_id::FLOAT64});
  auto res_f64 =
    cudf_spark_jni::round(*empty_f64, 2, cudf::rounding_method::HALF_EVEN, /*is_ansi_mode=*/true);
  EXPECT_EQ(res_f64->size(), 0);
  EXPECT_EQ(res_f64->type(), cudf::data_type{cudf::type_id::FLOAT64});
}
