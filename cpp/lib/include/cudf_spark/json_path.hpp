/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace cudf_spark_jni {

// MAX_JSON_PATH_DEPTH and path_instruction_type also exist in src/main/cpp/src/get_json_object.hpp.
// Deduplicate these temporary mirrors when migrating get_json_object to cpp/lib/ (#5702).

/// @brief Maximum supported Spark JSON path depth on GPU
inline constexpr int MAX_JSON_PATH_DEPTH = 16;

/// @brief JSON path instruction kind
enum class path_instruction_type : int8_t { WILDCARD, INDEX, NAMED };

/// @brief Pre-parsed JSON path instruction `(type, field_name, array_index)`
using json_path_instruction = std::tuple<path_instruction_type, std::string, int32_t>;

/// @brief Classification of a Spark `get_json_object` JSONPath string
enum class json_path_status : uint8_t {
  /// Valid Spark JSONPath within `MAX_JSON_PATH_DEPTH`; `instructions` is ready to execute.
  OK,
  /// Malformed syntax (or subscript `> INT64_MAX` overflowing Spark's 64-bit `Long.parseLong`).
  MALFORMED,
  /// `GpuGetJsonObject` routes bare object wildcards `.*` / `['*']` and subscripts in
  /// `(INT32_MAX, INT64_MAX]` to an all-null GPU column. Spark CPU can match object
  /// wildcards (see `GpuGetJsonObject.hasSeparateWildcard` and NVIDIA/spark-rapids#11172).
  ALWAYS_NULL,
  /// Syntactically valid Spark JSONPath whose filtered depth exceeds `MAX_JSON_PATH_DEPTH`.
  DEPTH_EXCEEDED
};

/// @brief Non-throwing result of `inspect_json_path`
struct parsed_json_path {
  json_path_status status{json_path_status::MALFORMED};
  std::size_t filtered_depth{0};
  std::vector<json_path_instruction> instructions{};
};

/**
 * @brief Inspect and parse a Spark `get_json_object` JSONPath string without throwing.
 *
 * @param json_path Raw Spark JSONPath string
 * @param allow_quoted_question_mark Accept `'?'` inside `['...']` (`true` in Spark 4.0+ /
 *        SPARK-46761; `false` in vanilla Spark 3.x)
 * @return Parsed status, filtered instruction count, and GPU instruction sequence
 */
parsed_json_path inspect_json_path(std::string_view json_path,
                                   bool allow_quoted_question_mark = true);

/**
 * @brief Parse a Spark `get_json_object` JSONPath string into GPU kernel instructions.
 *
 * @param json_path Raw Spark JSONPath string
 * @param allow_quoted_question_mark Accept `'?'` inside `['...']`
 * @return Instructions when executable (`OK`), or `std::nullopt` for `MALFORMED` paths or
 *         `GpuGetJsonObject` all-null GPU routing (`ALWAYS_NULL`: bare object wildcards
 *         `.*` / `['*']` or subscripts in `(INT32_MAX, INT64_MAX]`).
 * @throws std::invalid_argument If `status == json_path_status::DEPTH_EXCEEDED`
 */
std::optional<std::vector<json_path_instruction>> parse_json_path(
  std::string_view json_path, bool allow_quoted_question_mark = true);

}  // namespace cudf_spark_jni
