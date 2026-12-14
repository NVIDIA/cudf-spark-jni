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

#include <rmm/resource_ref.hpp>

#include <cuda/stream>

#include <cstdint>
#include <memory>

namespace cudf_spark {

/**
 * @brief Rounds all the values in a column to the specified number of decimal places.
 */
std::unique_ptr<cudf::column> round(
  cudf::column_view const& input,
  int32_t decimal_places            = 0,
  cudf::rounding_method method      = cudf::rounding_method::HALF_UP,
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Rounds all the values in a column to the specified number of decimal places with
 * optional ANSI mode overflow checking.
 *
 * @throws cudf_spark::exception_with_row_index in ANSI mode if overflow would occur for any row.
 */
std::unique_ptr<cudf::column> round(
  cudf::column_view const& input,
  int32_t decimal_places,
  cudf::rounding_method method,
  bool is_ansi_mode,
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

}  // namespace cudf_spark
