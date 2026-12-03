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

#include "native_expressions.hpp"

#include "decimal_utils.hpp"
#include "exception_with_row_index.hpp"
#include "exception_with_row_index_utilities.hpp"
#include "multiply.hpp"
#include "nvtx_ranges.hpp"
#include "round_float.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/fixed_point/fixed_point.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/traits.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <utility>

namespace spark_rapids_jni::expr {

namespace {

constexpr int32_t max_decimal128_precision = 38;
constexpr int32_t max_decimal64_precision  = 18;
constexpr int32_t max_decimal32_precision  = 9;

cudf::data_type make_decimal_dtype(int32_t precision, int32_t scale)
{
  CUDF_EXPECTS(precision >= 0 && precision <= max_decimal128_precision,
               "Decimal precision out of range [0, 38]",
               std::invalid_argument);
  auto const cudf_scale = numeric::scale_type{-scale};
  if (precision <= max_decimal32_precision) {
    return cudf::data_type{cudf::type_id::DECIMAL32, cudf_scale};
  }
  if (precision <= max_decimal64_precision) {
    return cudf::data_type{cudf::type_id::DECIMAL64, cudf_scale};
  }
  return cudf::data_type{cudf::type_id::DECIMAL128, cudf_scale};
}

__int128_t max_unscaled_for_precision(int32_t precision)
{
  __int128_t bound = 1;
  for (int32_t i = 0; i < precision; ++i) {
    bound *= 10;
  }
  return bound - 1;
}

std::unique_ptr<cudf::scalar> make_decimal_bound_scalar(cudf::data_type dtype,
                                                        __int128_t unscaled_val,
                                                        cuda::stream_ref stream)
{
  auto const scale = numeric::scale_type{dtype.scale()};
  switch (dtype.id()) {
    case cudf::type_id::DECIMAL32:
      return cudf::make_fixed_point_scalar<numeric::decimal32>(
        static_cast<int32_t>(unscaled_val), scale, stream);
    case cudf::type_id::DECIMAL64:
      return cudf::make_fixed_point_scalar<numeric::decimal64>(
        static_cast<int64_t>(unscaled_val), scale, stream);
    case cudf::type_id::DECIMAL128:
      return cudf::make_fixed_point_scalar<numeric::decimal128>(unscaled_val, scale, stream);
    default: CUDF_FAIL("Expected fixed-point data type", cudf::data_type_error);
  }
}

std::unique_ptr<cudf::scalar> make_null_scalar_like(cudf::data_type dtype, cuda::stream_ref stream)
{
  if (cudf::is_fixed_point(dtype)) {
    auto s = make_decimal_bound_scalar(dtype, 0, stream);
    s->set_valid_async(false, stream);
    return s;
  }
  auto s = cudf::make_numeric_scalar(dtype, stream);
  s->set_valid_async(false, stream);
  return s;
}

std::unique_ptr<cudf::column> cast_decimal_with_bounds(cudf::column_view const& input,
                                                       int32_t from_precision,
                                                       int32_t from_scale,
                                                       int32_t to_precision,
                                                       int32_t to_scale,
                                                       bool ansi_mode,
                                                       cuda::stream_ref stream,
                                                       rmm::device_async_resource_ref mr)
{
  auto const temp_mr    = cudf::get_current_device_resource_ref();
  auto const to_dtype   = make_decimal_dtype(to_precision, to_scale);
  auto const from_whole = from_precision - from_scale;
  auto const to_whole   = to_precision - to_scale;

  bool const is_whole_upcast = from_whole <= to_whole;
  bool const is_scale_upcast = from_scale <= to_scale;

  if (input.type() == to_dtype && to_precision >= from_precision) {
    return std::make_unique<cudf::column>(input, stream, mr);
  }

  std::unique_ptr<cudf::column> rounded_owner;
  if (!is_scale_upcast) {
    rounded_owner = spark_rapids_jni::round(
      input, to_scale, cudf::rounding_method::HALF_UP, false, stream, temp_mr);
  }
  cudf::column_view const rounded_view = rounded_owner ? rounded_owner->view() : input;

  std::unique_ptr<cudf::column> checked_owner;
  if (!is_whole_upcast || !is_scale_upcast) {
    auto const max_unscaled = max_unscaled_for_precision(to_precision);
    auto const upper_s      = make_decimal_bound_scalar(rounded_view.type(), max_unscaled, stream);
    auto const lower_s      = make_decimal_bound_scalar(rounded_view.type(), -max_unscaled, stream);
    auto const bool_type    = cudf::data_type{cudf::type_id::BOOL8};

    auto const over = cudf::binary_operation(
      rounded_view, *upper_s, cudf::binary_operator::GREATER, bool_type, stream, temp_mr);
    auto const under = cudf::binary_operation(
      rounded_view, *lower_s, cudf::binary_operator::LESS, bool_type, stream, temp_mr);
    auto const oob = cudf::binary_operation(
      over->view(), under->view(), cudf::binary_operator::BITWISE_OR, bool_type, stream, temp_mr);

    auto const null_s = make_null_scalar_like(rounded_view.type(), stream);
    auto const out_mr = (rounded_view.type() == to_dtype) ? mr : temp_mr;
    checked_owner     = cudf::copy_if_else(*null_s, rounded_view, oob->view(), stream, out_mr);

    if (ansi_mode) {
      spark_rapids_jni::throw_row_error_if_any(input, checked_owner->view(), stream);
    }
  }

  cudf::column_view const checked_view = checked_owner ? checked_owner->view() : rounded_view;
  if (checked_view.type() == to_dtype) {
    if (checked_owner && to_dtype == rounded_view.type()) { return checked_owner; }
    return std::make_unique<cudf::column>(checked_view, stream, mr);
  }
  return cudf::cast(checked_view, to_dtype, stream, mr);
}

int32_t max_digits_for_int(cudf::type_id id)
{
  switch (id) {
    case cudf::type_id::INT8: return 3;
    case cudf::type_id::INT16: return 5;
    case cudf::type_id::INT32: return 10;
    case cudf::type_id::INT64: return 19;
    default: CUDF_FAIL("Unsupported integral type for round", cudf::data_type_error);
  }
}

std::unique_ptr<cudf::scalar> make_zero_numeric_scalar(cudf::data_type dtype,
                                                       cuda::stream_ref stream)
{
  auto s = cudf::make_numeric_scalar(dtype, stream);
  switch (dtype.id()) {
    case cudf::type_id::INT8:
      static_cast<cudf::numeric_scalar<int8_t>*>(s.get())->set_value(0, stream);
      break;
    case cudf::type_id::INT16:
      static_cast<cudf::numeric_scalar<int16_t>*>(s.get())->set_value(0, stream);
      break;
    case cudf::type_id::INT32:
      static_cast<cudf::numeric_scalar<int32_t>*>(s.get())->set_value(0, stream);
      break;
    case cudf::type_id::INT64:
      static_cast<cudf::numeric_scalar<int64_t>*>(s.get())->set_value(0, stream);
      break;
    case cudf::type_id::FLOAT32:
      static_cast<cudf::numeric_scalar<float>*>(s.get())->set_value(0.0f, stream);
      break;
    case cudf::type_id::FLOAT64:
      static_cast<cudf::numeric_scalar<double>*>(s.get())->set_value(0.0, stream);
      break;
    default: CUDF_FAIL("Unsupported numeric type", cudf::data_type_error);
  }
  return s;
}

std::unique_ptr<cudf::column> make_zero_preserving_nulls(cudf::column_view const& input,
                                                         cuda::stream_ref stream,
                                                         rmm::device_async_resource_ref mr)
{
  auto const zero_s = make_zero_numeric_scalar(input.type(), stream);
  auto zero_col     = cudf::make_column_from_scalar(*zero_s, input.size(), stream, mr);
  if (input.has_nulls()) {
    zero_col->set_null_mask(cudf::copy_bitmask(input, stream, mr), input.null_count());
  }
  return zero_col;
}

std::unique_ptr<cudf::column> fix_up_int64_on_scale_neg19(cudf::column_view const& lhs,
                                                          cudf::rounding_method method,
                                                          bool is_ansi_mode,
                                                          cuda::stream_ref stream,
                                                          rmm::device_async_resource_ref mr)
{
  auto const temp_mr   = cudf::get_current_device_resource_ref();
  auto const i64_type  = cudf::data_type{cudf::type_id::INT64};
  auto const bool_type = cudf::data_type{cudf::type_id::BOOL8};

  if (is_ansi_mode) {
    int64_t const max_safe =
      (method == cudf::rounding_method::HALF_UP) ? 4999999999999999999LL : 5000000000000000000LL;
    cudf::numeric_scalar<int64_t> hi_s(max_safe, true, stream, temp_mr);
    cudf::numeric_scalar<int64_t> lo_s(-max_safe, true, stream, temp_mr);
    auto const over =
      cudf::binary_operation(lhs, hi_s, cudf::binary_operator::GREATER, bool_type, stream, temp_mr);
    auto const under =
      cudf::binary_operation(lhs, lo_s, cudf::binary_operator::LESS, bool_type, stream, temp_mr);
    auto const oob = cudf::binary_operation(
      over->view(), under->view(), cudf::binary_operator::BITWISE_OR, bool_type, stream, temp_mr);
    auto const null_s = make_null_scalar_like(i64_type, stream);
    auto const zero_s = make_zero_numeric_scalar(i64_type, stream);
    auto res          = cudf::copy_if_else(*null_s, *zero_s, oob->view(), stream, mr);
    spark_rapids_jni::throw_row_error_if_any(lhs, res->view(), stream);
    return res;
  }

  // Non-ANSI: 1e19 wraps in 64-bit signed two's complement to -8446744073709551616L,
  // and -1e19 wraps to +8446744073709551616L.
  cudf::numeric_scalar<int64_t> base_s(1000000000000000000LL, true, stream, temp_mr);
  cudf::numeric_scalar<int64_t> four_s(4LL, true, stream, temp_mr);
  cudf::numeric_scalar<int64_t> neg_four_s(-4LL, true, stream, temp_mr);

  auto const head =
    cudf::binary_operation(lhs, base_s, cudf::binary_operator::DIV, i64_type, stream, temp_mr);
  auto const pos_rep = cudf::binary_operation(
    head->view(), four_s, cudf::binary_operator::GREATER, bool_type, stream, temp_mr);
  auto const neg_rep = cudf::binary_operation(
    head->view(), neg_four_s, cudf::binary_operator::LESS, bool_type, stream, temp_mr);

  cudf::numeric_scalar<int64_t> zero_s(0LL, true, stream, temp_mr);
  cudf::numeric_scalar<int64_t> up_lit(8446744073709551616LL, true, stream, temp_mr);
  cudf::numeric_scalar<int64_t> neg_up_lit(-8446744073709551616LL, true, stream, temp_mr);

  auto const neg_branch = cudf::copy_if_else(up_lit, zero_s, neg_rep->view(), stream, temp_mr);
  auto res = cudf::copy_if_else(neg_up_lit, neg_branch->view(), pos_rep->view(), stream, mr);
  if (lhs.has_nulls()) {
    res->set_null_mask(cudf::copy_bitmask(lhs, stream, mr), lhs.null_count());
  }
  return res;
}

template <typename FloatT>
std::unique_ptr<cudf::column> round_fp_underflow_to_zero(cudf::column_view const& lhs,
                                                         cuda::stream_ref stream,
                                                         rmm::device_async_resource_ref mr)
{
  auto const temp_mr   = cudf::get_current_device_resource_ref();
  auto const bool_type = cudf::data_type{cudf::type_id::BOOL8};
  cudf::numeric_scalar<FloatT> zero_s(FloatT{0}, true, stream, temp_mr);
  cudf::numeric_scalar<FloatT> pos_inf_s(
    std::numeric_limits<FloatT>::infinity(), true, stream, temp_mr);
  cudf::numeric_scalar<FloatT> neg_inf_s(
    -std::numeric_limits<FloatT>::infinity(), true, stream, temp_mr);

  auto const is_nan_col = cudf::is_nan(lhs, stream, temp_mr);
  auto const eq_pos_inf = cudf::binary_operation(
    lhs, pos_inf_s, cudf::binary_operator::EQUAL, bool_type, stream, temp_mr);
  auto const eq_neg_inf = cudf::binary_operation(
    lhs, neg_inf_s, cudf::binary_operator::EQUAL, bool_type, stream, temp_mr);
  auto const nan_or_pos = cudf::binary_operation(is_nan_col->view(),
                                                 eq_pos_inf->view(),
                                                 cudf::binary_operator::BITWISE_OR,
                                                 bool_type,
                                                 stream,
                                                 temp_mr);
  auto const is_special = cudf::binary_operation(nan_or_pos->view(),
                                                 eq_neg_inf->view(),
                                                 cudf::binary_operator::BITWISE_OR,
                                                 bool_type,
                                                 stream,
                                                 temp_mr);

  return cudf::copy_if_else(lhs, zero_s, is_special->view(), stream, mr);
}

}  // namespace

std::unique_ptr<cudf::column> multiply(cudf::column_view const& left,
                                       cudf::column_view const& right,
                                       bool is_ansi_mode,
                                       bool is_try_mode,
                                       cuda::stream_ref stream,
                                       rmm::device_async_resource_ref mr)
{
  SRJ_FUNC_RANGE();
  return spark_rapids_jni::multiply(left, right, is_ansi_mode, is_try_mode, stream, mr);
}

std::unique_ptr<cudf::column> multiply(cudf::column_view const& left,
                                       cudf::scalar const& right,
                                       bool is_ansi_mode,
                                       bool is_try_mode,
                                       cuda::stream_ref stream,
                                       rmm::device_async_resource_ref mr)
{
  SRJ_FUNC_RANGE();
  return spark_rapids_jni::multiply(left, right, is_ansi_mode, is_try_mode, stream, mr);
}

std::unique_ptr<cudf::column> multiply(cudf::scalar const& left,
                                       cudf::column_view const& right,
                                       bool is_ansi_mode,
                                       bool is_try_mode,
                                       cuda::stream_ref stream,
                                       rmm::device_async_resource_ref mr)
{
  SRJ_FUNC_RANGE();
  return spark_rapids_jni::multiply(left, right, is_ansi_mode, is_try_mode, stream, mr);
}

std::unique_ptr<cudf::column> decimal_multiply(cudf::column_view const& lhs,
                                               int32_t lhs_precision,
                                               cudf::column_view const& rhs,
                                               int32_t rhs_precision,
                                               int32_t output_precision,
                                               int32_t output_scale,
                                               bool fail_on_error,
                                               bool cast_interim_result,
                                               cuda::stream_ref stream,
                                               rmm::device_async_resource_ref mr)
{
  SRJ_FUNC_RANGE();
  CUDF_EXPECTS(lhs.size() == rhs.size(), "Input columns must have the same size");
  auto const target_dtype = make_decimal_dtype(output_precision, output_scale);
  if (lhs.is_empty()) { return cudf::make_empty_column(target_dtype); }

  auto const temp_mr         = cudf::get_current_device_resource_ref();
  int32_t const lhs_s        = cudf::is_fixed_point(lhs.type()) ? -lhs.type().scale() : 0;
  int32_t const rhs_s        = cudf::is_fixed_point(rhs.type()) ? -rhs.type().scale() : 0;
  int32_t needed_lhs_s       = lhs_s;
  int32_t needed_rhs_s       = rhs_s;
  int32_t const cudf_inter_s = lhs_s + rhs_s;
  int32_t const req_inter_s  = output_scale + 1;

  if (req_inter_s > cudf_inter_s) {
    int32_t const needed_diff = req_inter_s - cudf_inter_s;
    int32_t const prec_diff   = lhs_precision - rhs_precision;
    int32_t add_lhs           = 0;
    int32_t add_rhs           = 0;
    if (prec_diff > 0) {
      add_rhs = std::min(prec_diff, needed_diff);
    } else {
      add_lhs = std::min(std::abs(prec_diff), needed_diff);
    }
    int32_t const still = needed_diff - (add_lhs + add_rhs);
    if (still > 0) {
      int32_t const l = still / 2;
      int32_t const r = still - l;
      add_lhs += l;
      add_rhs += r;
    }
    needed_lhs_s += add_lhs;
    needed_rhs_s += add_rhs;
  }

  int32_t const lhs_inter_p         = lhs_precision - lhs_s + needed_lhs_s;
  int32_t const rhs_inter_p         = rhs_precision - rhs_s + needed_rhs_s;
  int32_t const non_rounded_inter_p = std::max({lhs_inter_p, rhs_inter_p, output_precision + 1});

  if (non_rounded_inter_p > max_decimal128_precision) {
    auto const lhs_dec128_type = cudf::data_type{cudf::type_id::DECIMAL128, -lhs_s};
    auto const rhs_dec128_type = cudf::data_type{cudf::type_id::DECIMAL128, -rhs_s};
    std::unique_ptr<cudf::column> lhs_cast;
    std::unique_ptr<cudf::column> rhs_cast;
    if (lhs.type() != lhs_dec128_type) {
      lhs_cast = cudf::cast(lhs, lhs_dec128_type, stream, temp_mr);
    }
    if (rhs.type() != rhs_dec128_type) {
      rhs_cast = cudf::cast(rhs, rhs_dec128_type, stream, temp_mr);
    }
    cudf::column_view const lhs_128 = lhs_cast ? lhs_cast->view() : lhs;
    cudf::column_view const rhs_128 = rhs_cast ? rhs_cast->view() : rhs;

    auto tbl = cudf::jni::multiply_decimal128(
      lhs_128, rhs_128, -output_scale, cast_interim_result, stream, temp_mr);
    auto cols         = tbl->release();
    auto overflow_col = std::move(cols[0]);
    auto prod_col     = std::move(cols[1]);

    auto const null_s = make_null_scalar_like(prod_col->type(), stream);
    auto const out_mr = (target_dtype.id() == cudf::type_id::DECIMAL128) ? mr : temp_mr;
    auto checked =
      cudf::copy_if_else(*null_s, prod_col->view(), overflow_col->view(), stream, out_mr);

    if (fail_on_error) {
      spark_rapids_jni::throw_row_error_if_any(lhs_128, rhs_128, checked->view(), stream);
    }
    if (checked->type() != target_dtype) {
      return cudf::cast(checked->view(), target_dtype, stream, mr);
    }
    return checked;
  }

  int32_t const inter_p     = std::min(non_rounded_inter_p, max_decimal128_precision);
  int32_t const inter_res_s = std::min(output_scale + 1, max_decimal128_precision);
  auto const inter_lhs_type = make_decimal_dtype(inter_p, needed_lhs_s);
  auto const inter_rhs_type = make_decimal_dtype(inter_p, needed_rhs_s);
  auto const inter_res_type = make_decimal_dtype(inter_p, inter_res_s);

  std::unique_ptr<cudf::column> lhs_cast;
  std::unique_ptr<cudf::column> rhs_cast;
  if (lhs.type() != inter_lhs_type) { lhs_cast = cudf::cast(lhs, inter_lhs_type, stream, temp_mr); }
  if (rhs.type() != inter_rhs_type) { rhs_cast = cudf::cast(rhs, inter_rhs_type, stream, temp_mr); }
  cudf::column_view const cast_lhs = lhs_cast ? lhs_cast->view() : lhs;
  cudf::column_view const cast_rhs = rhs_cast ? rhs_cast->view() : rhs;

  auto const mul_col = cudf::binary_operation(
    cast_lhs, cast_rhs, cudf::binary_operator::MUL, inter_res_type, stream, temp_mr);

  return cast_decimal_with_bounds(mul_col->view(),
                                  inter_p,
                                  inter_res_s,
                                  output_precision,
                                  output_scale,
                                  fail_on_error,
                                  stream,
                                  mr);
}

std::unique_ptr<cudf::column> round(cudf::column_view const& input,
                                    int32_t decimal_places,
                                    cudf::rounding_method method,
                                    cudf::data_type output_type,
                                    bool is_ansi_mode,
                                    cuda::stream_ref stream,
                                    rmm::device_async_resource_ref mr)
{
  SRJ_FUNC_RANGE();
  auto const in_type = input.type();
  auto const temp_mr = cudf::get_current_device_resource_ref();

  if (cudf::is_fixed_point(in_type)) {
    CUDF_EXPECTS(cudf::is_fixed_point(output_type),
                 "Expected fixed-point output_type for fixed-point input",
                 cudf::data_type_error);
    if (input.is_empty()) { return cudf::make_empty_column(output_type); }
    int32_t const input_scale = -in_type.scale();
    if (decimal_places < input_scale) {
      auto const round_mr =
        (cudf::data_type{in_type.id(), numeric::scale_type{-decimal_places}} == output_type)
          ? mr
          : temp_mr;
      auto rounded =
        spark_rapids_jni::round(input, decimal_places, method, false, stream, round_mr);
      if (rounded->type() == output_type) { return rounded; }
      return cudf::cast(rounded->view(), output_type, stream, mr);
    }
    if (in_type == output_type) { return std::make_unique<cudf::column>(input, stream, mr); }
    return cudf::cast(input, output_type, stream, mr);
  }

  CUDF_EXPECTS(in_type == output_type,
               "Non-decimal round requires output_type equal to input.type()",
               cudf::data_type_error);
  if (input.is_empty()) { return cudf::make_empty_column(output_type); }

  if (cudf::is_floating_point(in_type)) {
    int32_t const max_digits = (in_type.id() == cudf::type_id::FLOAT32) ? 39 : 309;
    if (-static_cast<int64_t>(decimal_places) >= max_digits) {
      return (in_type.id() == cudf::type_id::FLOAT32)
               ? round_fp_underflow_to_zero<float>(input, stream, mr)
               : round_fp_underflow_to_zero<double>(input, stream, mr);
    }
    auto const zero_s = make_zero_numeric_scalar(in_type, stream);
    if (decimal_places >= max_digits) {
      return cudf::binary_operation(
        input, *zero_s, cudf::binary_operator::ADD, in_type, stream, mr);
    }
    auto const rounded =
      spark_rapids_jni::round(input, decimal_places, method, false, stream, temp_mr);
    return cudf::binary_operation(
      rounded->view(), *zero_s, cudf::binary_operator::ADD, in_type, stream, mr);
  }

  if (cudf::is_integral_not_bool(in_type)) {
    int32_t const max_digits = max_digits_for_int(in_type.id());
    int64_t const neg_scale  = -static_cast<int64_t>(decimal_places);
    if (neg_scale == 19 && in_type.id() == cudf::type_id::INT64) {
      return fix_up_int64_on_scale_neg19(input, method, is_ansi_mode, stream, mr);
    }
    if (neg_scale >= max_digits) { return make_zero_preserving_nulls(input, stream, mr); }
    return spark_rapids_jni::round(input, decimal_places, method, is_ansi_mode, stream, mr);
  }

  CUDF_FAIL("Unsupported input type for round", cudf::data_type_error);
}

std::unique_ptr<cudf::column> round(cudf::column_view const& input,
                                    int32_t decimal_places,
                                    cudf::rounding_method method,
                                    bool is_ansi_mode,
                                    cuda::stream_ref stream,
                                    rmm::device_async_resource_ref mr)
{
  return round(input, decimal_places, method, input.type(), is_ansi_mode, stream, mr);
}

}  // namespace spark_rapids_jni::expr
