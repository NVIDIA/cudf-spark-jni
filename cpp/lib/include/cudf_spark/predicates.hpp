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

#pragma once

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/memory_resource>
#include <cuda/stream>

#include <memory>

namespace cudf_spark_jni {

/// Spark SQL binary expressions supported by spark_binary_operation.
enum class spark_binary_operator {
  EQUAL,
  EQUAL_NULL_SAFE,
  LESS,
  LESS_EQUAL,
  GREATER,
  GREATER_EQUAL,
  SHIFT_LEFT,
  SHIFT_RIGHT,
  SHIFT_RIGHT_UNSIGNED,
  COALESCE
};

/// Right-hand scalar paired with its host-known validity to avoid host readback synchronization.
struct spark_scalar {
  cudf::scalar const& value;
  bool is_valid;
};

/**
 * @brief Evaluate a Spark expression row by row.
 *
 * Comparisons require matching FLOAT32 or FLOAT64 operands. NaNs compare equal and above
 * infinity, and signed zeros compare equal. Shifts take INT32 or INT64 values and use the
 * low five or six bits of an INT32 distance. COALESCE selects the first non-null operand
 * of matching INT8/16/32/64 or FLOAT32/64 types. Other operations propagate nulls except
 * EQUAL_NULL_SAFE, which returns a non-nullable result and considers two nulls equal.
 *
 * When both `lhs` and `rhs` have nulls, null-propagating operations synchronize `stream`
 * to compute the output `null_count`, so that path cannot run under CUDA graph capture.
 *
 * @param lhs Left column
 * @param rhs Right column of the same length
 * @param kind Expression to evaluate
 * @param stream CUDA stream for all work
 * @param mr Output memory resource
 * @return A new BOOL8 column for comparisons, otherwise a column of the left type
 * @throws cudf::logic_error for unsupported operators, types or mismatched sizes
 */
std::unique_ptr<cudf::column> spark_binary_operation(
  cudf::column_view const& lhs,
  cudf::column_view const& rhs,
  spark_binary_operator kind,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Broadcast the right scalar (possibly null) to every row.
 *
 * `EQUAL_NULL_SAFE` evaluates `rhs.validity_data()` on device and stays asynchronous.
 * Other non-empty operations read `rhs.is_valid(stream)` when scalar validity can affect
 * output nullability; pass `spark_scalar{rhs, is_valid}` to avoid that synchronization.
 *
 * @param lhs Left column
 * @param rhs Right scalar
 * @param kind Expression to evaluate
 * @param stream CUDA stream for all work
 * @param mr Output memory resource
 * @return A new BOOL8 column for comparisons, otherwise a column of the left type
 * @throws cudf::logic_error for unsupported operators or types
 */
std::unique_ptr<cudf::column> spark_binary_operation(
  cudf::column_view const& lhs,
  cudf::scalar const& rhs,
  spark_binary_operator kind,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Broadcast the right scalar to every row using caller-supplied scalar validity.
 *
 * Supplying `rhs.is_valid` avoids reading `rhs.value.is_valid(stream)` on the host so
 * scalar comparisons, shifts and COALESCE remain asynchronous on `stream`. `rhs.is_valid`
 * must match the validity of `rhs.value` on `stream`; when `rhs.is_valid` is true,
 * `rhs.value` must hold an initialized value on `stream`.
 *
 * @param lhs Left column
 * @param rhs Right scalar and its host-known validity
 * @param kind Expression to evaluate
 * @param stream CUDA stream for all work
 * @param mr Output memory resource
 * @return A new BOOL8 column for comparisons, otherwise a column of the left type
 * @throws cudf::logic_error for unsupported operators or types
 */
std::unique_ptr<cudf::column> spark_binary_operation(
  cudf::column_view const& lhs,
  spark_scalar rhs,
  spark_binary_operator kind,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

}  // namespace cudf_spark_jni
