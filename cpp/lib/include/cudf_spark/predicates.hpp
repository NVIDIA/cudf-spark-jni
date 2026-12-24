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
#include <cuda/stream_ref>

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

/**
 * @brief Evaluate a Spark expression row by row.
 *
 * Comparisons require matching FLOAT32 or FLOAT64 operands. NaNs compare equal and above
 * infinity, and signed zeros compare equal. Shifts take INT32 or INT64 values and use the
 * low five or six bits of an INT32 distance. COALESCE selects the first non-null operand
 * of matching INT8/16/32/64 or FLOAT32/64 types. Other operations propagate nulls except
 * EQUAL_NULL_SAFE, which returns a non-nullable result and considers two nulls equal.
 *
 * @param lhs Left column
 * @param rhs Right column of the same length or a scalar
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

/// @overload Broadcast the right scalar (possibly null) to every row.
std::unique_ptr<cudf::column> spark_binary_operation(
  cudf::column_view const& lhs,
  cudf::scalar const& rhs,
  spark_binary_operator kind,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

}  // namespace cudf_spark_jni
