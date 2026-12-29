/*
 * Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>

#include <cuda/buffer>
#include <cuda/memory_resource>
#include <cuda/stream>

#include <cstdint>
#include <memory>
#include <type_traits>
#include <vector>

namespace cudf_spark_jni {

template <typename T>
constexpr inline bool is_basic_spark_numeric()
{
  return std::is_same_v<T, int8_t> || std::is_same_v<T, int16_t> || std::is_same_v<T, int32_t> ||
         std::is_same_v<T, int64_t> || std::is_same_v<T, float> || std::is_same_v<T, double>;
}

bool is_basic_spark_numeric(cudf::data_type type);

/**
 * @brief Bitwise-or an array of equally-sized bitmask buffers into a single output buffer
 *
 * @param input The array of input bitmask buffers.
 * @param stream CUDA stream used for device memory operations and kernel launches.
 * @param mr Device memory resource used to allocate the returned buffer's memory.
 *
 * @return A buffer containing the bitwise-or of all the input bitmasks.
 */
std::unique_ptr<cuda::device_buffer<cudf::bitmask_type>> bitmask_bitwise_or(
  std::vector<cudf::device_span<cudf::bitmask_type const>> const& input,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Construct an all-null STRING column asynchronously without scalar host synchronization.
 *
 * @param num_rows Number of rows in the returned column.
 * @param stream CUDA stream used for device memory operations.
 * @param mr Device memory resource used to allocate the returned column's memory.
 *
 * @return An empty STRING column when `num_rows == 0`, or an all-null STRING column of
 *         `num_rows` rows with zeroed INT32 offsets and an empty chars buffer.
 * @throws cudf::logic_error When `num_rows < 0`
 * @throws std::overflow_error When `num_rows` reaches
 *         `cuda::std::numeric_limits<cudf::size_type>::max()`
 */
std::unique_ptr<cudf::column> make_all_null_strings_column(
  cudf::size_type num_rows,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

}  // namespace cudf_spark_jni
