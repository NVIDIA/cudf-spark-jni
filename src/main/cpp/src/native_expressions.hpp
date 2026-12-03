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
#include <cudf/round.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/stream>

#include <cstdint>
#include <memory>

namespace spark_rapids_jni::expr {

[[nodiscard]] std::unique_ptr<cudf::column> multiply(
  cudf::column_view const& left,
  cudf::column_view const& right,
  bool is_ansi_mode,
  bool is_try_mode                  = false,
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

[[nodiscard]] std::unique_ptr<cudf::column> multiply(
  cudf::column_view const& left,
  cudf::scalar const& right,
  bool is_ansi_mode,
  bool is_try_mode                  = false,
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

[[nodiscard]] std::unique_ptr<cudf::column> multiply(
  cudf::scalar const& left,
  cudf::column_view const& right,
  bool is_ansi_mode,
  bool is_try_mode                  = false,
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

[[nodiscard]] std::unique_ptr<cudf::column> decimal_multiply(
  cudf::column_view const& lhs,
  int32_t lhs_precision,
  cudf::column_view const& rhs,
  int32_t rhs_precision,
  int32_t output_precision,
  int32_t output_scale,
  bool fail_on_error,
  bool cast_interim_result,
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

[[nodiscard]] std::unique_ptr<cudf::column> round(
  cudf::column_view const& input,
  int32_t decimal_places,
  cudf::rounding_method method,
  cudf::data_type output_type,
  bool is_ansi_mode,
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

[[nodiscard]] std::unique_ptr<cudf::column> round(
  cudf::column_view const& input,
  int32_t decimal_places            = 0,
  cudf::rounding_method method      = cudf::rounding_method::HALF_UP,
  bool is_ansi_mode                 = false,
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

}  // namespace spark_rapids_jni::expr
