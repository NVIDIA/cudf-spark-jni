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

#pragma once

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/memory_resource>
#include <cuda/stream>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>

namespace cudf_spark_jni {

/**
 * @brief Construct Spark decimals from unscaled INT64 values, preserving nulls.
 *
 * @param input Unscaled INT64 values
 * @param precision Number of digits, from 1 to 38
 * @param scale Spark scale, greater than INT32_MIN and at most precision (negated for cuDF)
 * @param null_on_overflow If true, replace out-of-range values with nulls
 * @param stream CUDA stream for allocations and computation
 * @param mr Device memory resource for the returned column
 * @return DECIMAL32 for up to 9 digits, DECIMAL64 through 18, otherwise DECIMAL128
 * @throws std::invalid_argument for invalid input type, precision or scale
 * @throws exception_with_row_index at the first overflow if null_on_overflow is false
 */
std::unique_ptr<cudf::column> make_decimal(
  cudf::column_view const& input,
  int32_t precision,
  int32_t scale,
  bool null_on_overflow,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

}  // namespace cudf_spark_jni

namespace cudf::jni {

/**
 * Spark-compatible DECIMAL128 arithmetic operations returning a 2-column table
 * `(BOOL8 overflow, result)`.
 *
 * Scale preconditions (throwing `std::invalid_argument` if violated):
 * - Input column scales (`a.type().scale()`, `b.type().scale()`) and target output scales must be
 *   in `[-38, 38]` (`integer_divide_decimal128` requires `quotient_scale == 0`).
 * - Any right-shift / rounding divisor exponent must not exceed 38 (`10^38` max signed 128-bit
 *   divisor): `product_scale - (a_scale + b_scale) <= 38` for multiply,
 *   `quotient_scale - (a_scale - b_scale) <= 38` for divide / integer_divide,
 *   `remainder_scale - b_scale <= 38` and `max(b_scale, remainder_scale) - a_scale <= 38` for
 *   remainder, and `target_scale - min(a_scale, b_scale) <= 38` for add / sub unless
 *   `target_scale <= max(a_scale, b_scale)` (no rounding divisor needed for larger gaps).
 */
std::unique_ptr<cudf::table> multiply_decimal128(
  cudf::column_view const& a,
  cudf::column_view const& b,
  int32_t product_scale,
  bool const cast_interim_result,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

std::unique_ptr<cudf::table> divide_decimal128(
  cudf::column_view const& a,
  cudf::column_view const& b,
  int32_t quotient_scale,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

std::unique_ptr<cudf::table> integer_divide_decimal128(
  cudf::column_view const& a,
  cudf::column_view const& b,
  int32_t quotient_scale,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

std::unique_ptr<cudf::table> remainder_decimal128(
  cudf::column_view const& a,
  cudf::column_view const& b,
  int32_t remainder_scale,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

std::unique_ptr<cudf::table> add_decimal128(
  cudf::column_view const& a,
  cudf::column_view const& b,
  int32_t target_scale,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

std::unique_ptr<cudf::table> sub_decimal128(
  cudf::column_view const& a,
  cudf::column_view const& b,
  int32_t target_scale,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Cast floating point values to decimals, matching the behavior of Spark.
 *
 * @param input The input column, which is either FLOAT32 or FLOAT64 type
 * @param output_type The output decimal type
 * @param precision The maximum number of digits that will be preserved in the output
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned column's device memory
 * @return A pair of the cast result column (with out-of-range, NaN, or infinite rows set to null)
 *         and the row index (`>= 0`) of an input row that overflowed the target precision, or `-1`
 *         if no input row overflowed
 */
std::pair<std::unique_ptr<cudf::column>, cudf::size_type> floating_point_to_decimal(
  cudf::column_view const& input,
  cudf::data_type output_type,
  int32_t precision,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

}  // namespace cudf::jni
