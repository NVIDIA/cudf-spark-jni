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
#include <cudf/scalar/scalar.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/stream>

#include <memory>

namespace cudf_spark {

/**
 * @brief Multiply two columns with overflow check if ANSI or TRY mode is enabled.
 * Only supports Spark data types: byte, short, integer, long, float32 and float64.
 *
 * @throws cudf_spark::exception_with_row_index if ANSI mode is enabled and overflow occurs.
 */
std::unique_ptr<cudf::column> multiply(
  cudf::column_view const& left_input,
  cudf::column_view const& right_input,
  bool is_ansi_mode,
  bool is_try_mode,
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Multiply a column and a scalar with overflow check if ANSI or TRY mode is enabled.
 * Only supports Spark data types: byte, short, integer, long, float32 and float64.
 *
 * @throws cudf_spark::exception_with_row_index if ANSI mode is enabled and overflow occurs.
 */
std::unique_ptr<cudf::column> multiply(
  cudf::column_view const& left_input,
  cudf::scalar const& right_input,
  bool is_ansi_mode,
  bool is_try_mode,
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Multiply a scalar and a column with overflow check if ANSI or TRY mode is enabled.
 * Only supports Spark data types: byte, short, integer, long, float32 and float64.
 *
 * @throws cudf_spark::exception_with_row_index if ANSI mode is enabled and overflow occurs.
 */
std::unique_ptr<cudf::column> multiply(
  cudf::scalar const& left_input,
  cudf::column_view const& right_input,
  bool is_ansi_mode,
  bool is_try_mode,
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

}  // namespace cudf_spark
