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

#include <cudf/strings/strings_column_view.hpp>

#include <cuda/memory_resource>
#include <cuda/stream>

#include <cudf_spark/get_json_object.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

namespace cudf_spark_jni {

namespace detail {

// Scan work selected for the request; offset sizing is exact in all three modes.
enum class gjo_scan_mode { offset_only, sampled, exact };

// The optional test observers record first-pass behavior without changing admission. Route codes
// are per path in request order: 0 general, 1 shallow; higher codes are reserved for deeper
// families. Rows per warp reports the merged launch's instantiated R (1 or 2; 0 if none ran).
std::vector<std::unique_ptr<cudf::column>> get_json_object(
  cudf::strings_column_view const& input,
  std::vector<std::vector<std::tuple<path_instruction_type, std::string, int32_t>>> const&
    json_paths,
  int64_t memory_budget_bytes,
  int32_t parallel_override,
  bool use_last_non_null,
  cuda::stream_ref stream,
  cuda::mr::device_resource_ref mr,
  std::vector<char>* merged_routed_out = nullptr,
  int* merged_rows_per_warp            = nullptr,
  gjo_scan_mode* scan_mode             = nullptr);

}  // namespace detail

}  // namespace cudf_spark_jni
