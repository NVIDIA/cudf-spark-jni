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
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/stream>

namespace cudf_spark_jni {

/**
 * @brief Generate a column of UUIDs (String type) with `row_count` rows.
 * Spark uses `Truly Random or Pseudo-Random` UUID type which is described in
 * the section 4.4 of [RFC4122](https://datatracker.ietf.org/doc/html/rfc4122),
 * The variant in UUID is 2 and the version in UUID is 4. This implementation
 * generates UUIDs in the same format, but does not generate the same UUIDs as
 * Spark. This function uses a stateless counter-based PRNG keyed by `(seed, row_offset + i)`,
 * so it is deterministic and independent of batch boundaries for the same seed and row offsets.
 *
 * E.g.: "123e4567-e89b-12d3-a456-426614174000"
 *
 * @param row_count Number of UUIDs to generate
 * @param seed Seed for random number generation
 * @param row_offset Starting row offset within the sequence (must be non-negative)
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned column's device memory
 * @return Column containing UUIDs
 */
std::unique_ptr<cudf::column> random_uuids(
  int row_count,
  long seed,
  long row_offset,
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Overload of `random_uuids` starting at `row_offset = 0`.
 */
inline std::unique_ptr<cudf::column> random_uuids(
  int row_count,
  long seed,
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref())
{
  return random_uuids(row_count, seed, 0L, stream, mr);
}

}  // namespace cudf_spark_jni
