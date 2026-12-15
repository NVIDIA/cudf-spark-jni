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
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda/stream>

#include <concepts>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace cudf_spark {

/// @brief Maximum supported Spark JSON path depth on GPU
inline constexpr int MAX_JSON_PATH_DEPTH = 16;

/// @brief JSON path instruction kind
enum class path_instruction_type : int8_t { WILDCARD, INDEX, NAMED };

/// @brief Named-field selection policy for Spark `json_tuple`
enum class named_field_match_policy : int32_t { LAST_NON_NULL = 1 };

/// @brief Pre-parsed JSON path instruction `(type, field_name, array_index)`
using json_path_instruction = std::tuple<path_instruction_type, std::string, int32_t>;

/// @brief Classification of a Spark `JSONPath` string
enum class json_path_parse_status : uint8_t {
  /// Valid Spark JSONPath within `MAX_JSON_PATH_DEPTH`; `instructions` is ready to execute.
  OK,
  /// Malformed path, object wildcard (`.*` / `['*']`), or out-of-range subscript that Spark
  /// evaluates to all-NULL without throwing.
  ALWAYS_NULL,
  /// Syntactically valid path whose filtered depth exceeds `MAX_JSON_PATH_DEPTH`
  /// (`instructions` still holds the parsed sequence so callers can inspect or fall back).
  DEPTH_EXCEEDED
};

/// @brief Non-throwing result of `inspect_json_path`
struct parsed_json_path {
  json_path_parse_status status{json_path_parse_status::ALWAYS_NULL};
  std::vector<json_path_instruction> instructions{};
};

/**
 * @brief Inspect and parse a Spark `get_json_object` JSONPath string without throwing.
 *
 * Mirrors Apache Spark's `JsonPathParser` (and `GpuGetJsonObject` filtering):
 * - Root `$`, dotted fields `.name`, single-quoted bracket fields `['name']`, array subscripts
 *   `[N]`, and array wildcards `[*]`.
 * - Object wildcards (`.*` / `['*']`), recursive descent (`$..x`), and malformed syntax return
 *   `json_path_parse_status::ALWAYS_NULL`.
 * - Valid paths exceeding `MAX_JSON_PATH_DEPTH` return `json_path_parse_status::DEPTH_EXCEEDED`.
 *
 * @param json_path Raw Spark JSONPath string
 * @param allow_quoted_question_mark Accept `'?'` inside `['...']` (true in Spark 4.0+ /
 *        SPARK-46761; false in vanilla Spark 3.x)
 * @return Parsed status and instruction sequence
 */
parsed_json_path inspect_json_path(std::string_view json_path,
                                   bool allow_quoted_question_mark = true);

/**
 * @brief Parse a Spark `get_json_object` JSONPath string into GPU kernel instructions.
 *
 * @param json_path Raw Spark JSONPath string
 * @param allow_quoted_question_mark Accept `'?'` inside `['...']` (true in Spark 4.0+ /
 *        SPARK-46761; false in vanilla Spark 3.x)
 * @return Instruction sequence when executable, or `std::nullopt` when Spark evaluates the path to
 *         all-NULL without throwing
 * @throws std::invalid_argument If a valid path exceeds `MAX_JSON_PATH_DEPTH`
 */
std::optional<std::vector<json_path_instruction>> parse_json_path(
  std::string_view json_path, bool allow_quoted_question_mark = true);

namespace detail {
std::unique_ptr<cudf::column> get_json_object_from_path(cudf::strings_column_view const& input,
                                                        std::string_view json_path,
                                                        cuda::stream_ref stream,
                                                        rmm::device_async_resource_ref mr);
}  // namespace detail

/**
 * @brief Extracts one Spark JSONPath string per input row.
 *
 * Malformed paths and object-wildcard paths (`$.*`, `$['*']`) return an all-NULL `STRING` column
 * matching Spark behavior. Valid paths exceeding `MAX_JSON_PATH_DEPTH` throw
 * `std::invalid_argument`.
 *
 * @param input     JSON strings
 * @param json_path Raw Spark JSONPath string (e.g. `"$.a.b[0]"`)
 * @param stream    CUDA stream
 * @param mr        Output memory resource
 * @return One strings column in input row order
 */
template <std::convertible_to<std::string_view> StringLike>
std::unique_ptr<cudf::column> get_json_object(
  cudf::strings_column_view const& input,
  StringLike&& json_path,
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref())
{
  return detail::get_json_object_from_path(
    input, std::string_view{std::forward<StringLike>(json_path)}, stream, mr);
}

/**
 * @brief Extracts one pre-parsed JSON path per input row.
 *
 * Invalid JSON, missing values and null rows return null, regardless of retained bytes.
 * @param[in] input        JSON strings
 * @param[in] instructions Path instructions
 * @param[in] stream       CUDA stream
 * @param[in] mr           Output memory resource
 * @return One strings column in input row order
 */
std::unique_ptr<cudf::column> get_json_object(
  cudf::strings_column_view const& input,
  std::vector<json_path_instruction> const& instructions,
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Extracts multiple raw Spark JSONPath strings in bounded-memory parallel batches.
 *
 * Malformed or object-wildcard entries produce all-NULL `STRING` columns at their corresponding
 * positions while valid paths share scan/evaluation batches. Any valid path exceeding
 * `MAX_JSON_PATH_DEPTH` throws `std::invalid_argument`.
 *
 * @param input               JSON strings
 * @param json_paths          Raw Spark JSONPath strings
 * @param memory_budget_bytes Soft scratch budget if positive (`<= 0` runs all valid paths together)
 * @param parallel_override   Paths per batch if positive; overrides `memory_budget_bytes`
 * @param stream              CUDA stream
 * @param mr                  Output memory resource
 * @return One strings column per path, in path order
 */
std::vector<std::unique_ptr<cudf::column>> get_json_object_multiple_paths(
  cudf::strings_column_view const& input,
  std::vector<std::string> const& json_paths,
  int64_t memory_budget_bytes       = -1,
  int32_t parallel_override         = -1,
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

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
 */
std::vector<std::unique_ptr<cudf::column>> get_json_object_multiple_paths(
  cudf::strings_column_view const& input,
  std::vector<std::vector<json_path_instruction>> const& json_paths,
  int64_t memory_budget_bytes,
  int32_t parallel_override,
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Extracts the last non-null occurrence of each named field for Spark `json_tuple`.
 *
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
 */
std::vector<std::unique_ptr<cudf::column>> get_json_object_multiple_paths(
  cudf::strings_column_view const& input,
  std::vector<std::vector<json_path_instruction>> const& json_paths,
  int64_t memory_budget_bytes,
  int32_t parallel_override,
  named_field_match_policy match_policy,
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Evaluates Spark `json_tuple(json_col, f1, f2, ...)` using `LAST_NON_NULL` top-level field
 * matching with optional scratch-memory budgeting.
 *
 * @param input               JSON strings (non-object or malformed rows yield NULL across all
 *                            fields)
 * @param field_names         Literal top-level JSON field names (unescaped, as passed to
 *                            `json_tuple`)
 * @param memory_budget_bytes Soft scratch budget if positive (`<= 0` runs all fields together)
 * @param parallel_override   Fields per batch if positive; overrides `memory_budget_bytes`
 * @param stream              CUDA stream
 * @param mr                  Output memory resource
 * @return One strings column per requested field, in `field_names` order
 */
std::vector<std::unique_ptr<cudf::column>> json_tuple(
  cudf::strings_column_view const& input,
  std::vector<std::string> const& field_names,
  int64_t memory_budget_bytes       = -1,
  int32_t parallel_override         = -1,
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

}  // namespace cudf_spark
