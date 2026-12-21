/*
 * Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/memory_resource>
#include <cuda/stream>

#include <cudf_spark/json_path.hpp>

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace cudf_spark_jni {

// Whether each UTF-16 code unit can continue a Java identifier: the table holds one bit per
// code unit, seeded at link time with a compile-time default and overwritten by
// `initialize_identifier_part_table`.
constexpr unsigned int identifier_part_table_size  = 1U << 16;
constexpr unsigned int identifier_part_table_bytes = identifier_part_table_size / 8;

// Uploads the JVM-supplied identifier-part table (one byte per UTF-16 code unit: nonzero marks a
// `Character.isJavaIdentifierPart` match) over the parser's constant-memory bitmap's link-time
// default, then synchronizes `stream` so a parse on another stream cannot read a partial upload.
// The JVM calls this once per process. A repeat call issues a fresh upload into the constant
// memory, so callers must not race it against in-flight parses or concurrent uploads. Callers
// pass values that stay stable for the process lifetime, mirroring the decimal digit table
// contract.
void initialize_identifier_part_table(std::span<int8_t const> values, cuda::stream_ref stream);

// Test-only seeding of the parser's identifier-part bitmap with caller-provided bytes. The
// default bitmap is seeded at link time (see `identifier_part_bits_device`), so tests use this
// to overwrite and later restore it. `values` holds one bit per UTF-16 code unit (8192 bytes:
// code unit >> 3 selects the byte, & 7 the bit).
void set_identifier_part_bits_for_test(std::span<uint8_t const> values, cuda::stream_ref stream);

// Test-only host copy of the parser's linked-default identifier-part bitmap (8192 bytes, one
// bit per UTF-16 code unit), so a test that zeroes the bitmap can restore the default. Must be
// called while the bitmap still holds the default.
std::array<uint8_t, identifier_part_table_bytes> default_identifier_part_bits();

/// @brief Named-field selection policy for Spark `json_tuple`
/// @note With LAST_NON_NULL, a lone surrogate in a requested scalar string nulls every
/// output for that row, even when a later duplicate supplies a valid value.
enum class named_field_match_policy : int32_t { LAST_NON_NULL = 1 };

/**
 * @brief Extracts one JSON path per input row.
 *
 * Invalid JSON, missing values and null rows return null, regardless of retained bytes.
 * @param[in] input        JSON strings
 * @param[in] instructions Path instructions
 * @param[in] stream       CUDA stream
 * @param[in] mr           Output memory resource
 * @return One strings column in input row order
 * @throws cudf::logic_error If the offsets child has a nonzero offset
 */
std::unique_ptr<cudf::column> get_json_object(
  cudf::strings_column_view const& input,
  std::vector<std::tuple<path_instruction_type, std::string, int32_t>> const& instructions,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Extracts JSON paths in parallel batches, trading scratch memory for throughput.
 *
 * Null input rows return null for every path, regardless of retained bytes.
 * @param[in] input               JSON strings
 * @param[in] json_paths          Path instructions
 * @param[in] memory_budget_bytes Soft scratch budget if positive
 * @param[in] parallel_override   Paths per batch if positive; overrides the budget
 * @param[in] stream              CUDA stream
 * @param[in] mr                  Output memory resource
 * @return One strings column per path, in path order
 * @throws cudf::logic_error If the offsets child has a nonzero offset
 */
std::vector<std::unique_ptr<cudf::column>> get_json_object_multiple_paths(
  cudf::strings_column_view const& input,
  std::vector<std::vector<std::tuple<path_instruction_type, std::string, int32_t>>> const&
    json_paths,
  int64_t memory_budget_bytes,
  int32_t parallel_override,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Extracts the last non-null occurrence of each named field for Spark `json_tuple`.
 *
 * A lone surrogate in any requested scalar string nulls the entire tuple, even if a later
 * duplicate replaces that value. Strings inside arrays and objects remain JSON-escaped.
 * Each path must be one `NAMED` instruction. Null rows return null regardless of retained bytes.
 * @param[in] input               JSON strings
 * @param[in] json_paths          Top-level named paths
 * @param[in] memory_budget_bytes Soft scratch budget if positive
 * @param[in] parallel_override   Paths per batch if positive; overrides the budget
 * @param[in] match_policy        Duplicate-field policy (`LAST_NON_NULL`)
 * @param[in] stream              CUDA stream
 * @param[in] mr                  Output memory resource
 * @return One strings column per path, in path order
 * @throws cudf::logic_error Unsupported policy or path shape
 * @throws cudf::logic_error If the offsets child has a nonzero offset
 */
std::vector<std::unique_ptr<cudf::column>> get_json_object_multiple_paths(
  cudf::strings_column_view const& input,
  std::vector<std::vector<std::tuple<path_instruction_type, std::string, int32_t>>> const&
    json_paths,
  int64_t memory_budget_bytes,
  int32_t parallel_override,
  named_field_match_policy match_policy,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

/// @brief Extracts a Spark JSONPath from each input row.
/// @param[in] input JSON strings
/// @param[in] json_path Spark JSONPath string
/// @param[in] stream CUDA stream
/// @param[in] mr Output memory resource
/// @param[in] allow_quoted_question_mark Accept `?` in quoted names (default true)
/// @return Strings in row order, all null for malformed or always-null paths
/// @throws cudf::logic_error If the offsets child has a nonzero offset
/// @throws std::invalid_argument If path depth exceeds `MAX_JSON_PATH_DEPTH`
std::unique_ptr<cudf::column> get_json_object_from_path(
  cudf::strings_column_view const& input,
  std::string_view json_path,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref(),
  bool allow_quoted_question_mark  = true);

/// @brief Extracts a batch of Spark JSONPaths from each input row.
/// @param[in] input JSON strings
/// @param[in] json_paths Spark JSONPath strings
/// @param[in] memory_budget_bytes Soft scratch budget in bytes (-1 for unlimited)
/// @param[in] parallel_override Positive batch width overrides the budget (-1 for automatic)
/// @param[in] stream CUDA stream
/// @param[in] mr Output memory resource
/// @param[in] allow_quoted_question_mark Accept `?` in quoted names (default true)
/// @return One strings column per request in order, all null for malformed or always-null paths
/// @throws cudf::logic_error If the offsets child has a nonzero offset
/// @throws std::invalid_argument If any path depth exceeds `MAX_JSON_PATH_DEPTH`
std::vector<std::unique_ptr<cudf::column>> get_json_object_from_paths(
  cudf::strings_column_view const& input,
  std::span<std::string_view const> json_paths,
  int64_t memory_budget_bytes      = -1,
  int32_t parallel_override        = -1,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref(),
  bool allow_quoted_question_mark  = true);

}  // namespace cudf_spark_jni
