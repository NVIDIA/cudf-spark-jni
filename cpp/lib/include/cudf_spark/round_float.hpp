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

#pragma once

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/round.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/memory_resource>
#include <cuda/stream>

#include <cstdint>
#include <memory>

namespace cudf_spark_jni {

/**
 * @brief Rounds all the values in a column to the specified number of decimal places.
 *
 * This currently supports HALF_UP and HALF_EVEN rounding for integer, floating point and
 * `decimal32` and `decimal64` numbers. For `decimal32` and `decimal64` numbers, negated
 * `numeric::scale` is equivalent to `decimal_places`.
 *
 * For integer and decimal types this calls cudf::round_decimal().
 * Floating point rounding is handled here directly.
 *
 * Example:
 * ```
 * cudf::column_view a; // contains { 1.729, 17.29, 172.9, 1729 };
 *
 * auto result1 = round(a);     // { 2,   17,   173,   1729 }
 * auto result2 = round(a, 1);  // { 1.7, 17.3, 172.9, 1729 }
 * auto result3 = round(a, -1); // { 0,   20,   170,   1730 }
 *
 * cudf::column_view b; // contains { 1.5, 2.5, 1.35, 1.45, 15, 25 };
 *
 * auto result4 = round(b,  0, cudf::rounding_method::HALF_EVEN); // { 2,   2,   1,   1,   15, 25};
 * auto result5 = round(b,  1, cudf::rounding_method::HALF_EVEN); // { 1.5, 2.5, 1.4, 1.4, 15, 25};
 * auto result6 = round(b, -1, cudf::rounding_method::HALF_EVEN); // { 0,   0,   0,   0,   20, 20};
 * ```
 *
 * @param input          Column of values to be rounded
 * @param decimal_places Number of decimal places to round to (default 0). If negative, this
 * specifies the number of positions to the left of the decimal point.
 * @param method         Rounding method
 * @param stream         CUDA stream used for device memory operations and kernel launches
 * @param mr             Device memory resource used to allocate the returned column's device memory
 *
 * @return Column with each of the values rounded
 */
std::unique_ptr<cudf::column> round(
  cudf::column_view const& input,
  int32_t decimal_places           = 0,
  cudf::rounding_method method     = cudf::rounding_method::HALF_UP,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Rounds all the values in a column to the specified number of decimal places with
 * optional ANSI mode overflow checking.
 *
 * Behavior for integral types (int8, int16, int32, int64) with negative decimal_places:
 * - ANSI mode: Checks if rounding would cause overflow. If so, throws exception_with_row_index
 *   with the first row index where overflow would occur. Otherwise, performs rounding normally.
 * - Non-ANSI mode: Performs rounding normally
 *
 * For non-integral types or non-negative decimal_places, the shared round_impl performs
 * rounding without an overflow check. Scaled FLOAT32 rounding already returns positive zero.
 *
 * Examples:
 *   - round(127, -2) for ByteType = 100 (OK)
 *   - round(125, -1) for ByteType = 130, which overflows (throws in ANSI mode, wraps in non-ANSI)
 *
 * @param input          Column of values to be rounded
 * @param decimal_places Number of decimal places to round to (negative values round left of
 * decimal)
 * @param method         Rounding method (HALF_UP or HALF_EVEN)
 * @param is_ansi_mode   If true, throws exception on overflow; if false, allows overflow wrapping
 * @param stream         CUDA stream used for device memory operations and kernel launches
 * @param mr             Device memory resource used to allocate the returned column's device memory
 *
 * @return Column with each of the values rounded
 * @throws exception_with_row_index in ANSI mode if overflow would occur for any row
 */
std::unique_ptr<cudf::column> round(
  cudf::column_view const& input,
  int32_t decimal_places,
  cudf::rounding_method method,
  bool is_ansi_mode,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Policy for floating-point negative-zero results after rounding.
 */
enum class negative_zero_policy : uint8_t {
  RETAIN,     ///< Retain the rounding kernel's zero sign (preserving -0.0 for unscaled FLOAT32 and
              ///< both unscaled and scaled FLOAT64, while scaled FLOAT32 already returns +0.0)
  NORMALIZE,  ///< Return +0.0 for any floating-point result equal to zero
};

/**
 * @brief Round with optional ANSI overflow checks and floating-point negative-zero handling.
 *
 * @param input Column to round
 * @param decimal_places Number of decimal places, negative to round left of the decimal point
 * @param method HALF_UP or HALF_EVEN
 * @param is_ansi_mode Throw on integral overflow
 * @param zero_policy Whether floating-point zero results retain their sign or normalize to +0.0
 * @param stream CUDA stream for allocations and computation
 * @param mr Device memory resource for the returned column
 * @return Rounded values
 * @throws cudf::logic_error for unsupported input types, rounding methods, or zero policies
 * @throws exception_with_row_index on integral overflow in ANSI mode
 */
std::unique_ptr<cudf::column> round(
  cudf::column_view const& input,
  int32_t decimal_places,
  cudf::rounding_method method,
  bool is_ansi_mode,
  negative_zero_policy zero_policy,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

}  // namespace cudf_spark_jni
