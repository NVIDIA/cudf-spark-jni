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

#include <cuda/memory_resource>
#include <cuda/stream>

namespace cudf_spark_jni {

/**
 * @brief Generate a column of RFC 4122 v4 UUID strings with `row_count` rows.
 * Uses a stateless counter-based PRNG keyed by `(seed, start_index + i)`, so output is
 * deterministic and independent of batch boundaries (does not match Spark CPU values).
 *
 * @param row_count Number of UUIDs to generate (must be positive)
 * @param seed Seed for random number generation
 * @param start_index Non-negative starting index in the deterministic UUID sequence; must satisfy
 *   `start_index + row_count - 1 <= std::numeric_limits<long>::max()`
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned column's device memory
 * @return Column containing UUIDs
 */
std::unique_ptr<cudf::column> random_uuids(
  int row_count,
  long seed,
  long start_index                 = 0L,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

}  // namespace cudf_spark_jni
