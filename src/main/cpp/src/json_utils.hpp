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

#include "definitions.hpp"

#include <cudf/strings/strings_column_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/buffer>
#include <cuda/memory_resource>
#include <cuda/std/limits>
#include <cuda/stream>

#include <cstdint>
#include <memory>
#include <span>

namespace cudf_spark_jni {
namespace detail {

/**
 * @brief Clamp a rendered-string byte count at the maximum @c size_type.
 *
 * A nested cell's rendered byte count is summed in a 64-bit accumulator -- a single token can
 * re-escape past the 32-bit range (a ~720MB string of 4-byte UTF-8 chars re-escapes to ~2.16GB)
 * -- so the sum itself cannot wrap; only the hand-off to the 32-bit strings-column offsets needs
 * bounding. The clamp returns the saturation value at the representability limit; the strings
 * builder then fails its own column-size-limit check before any buffer is sized from it.
 * Precondition: @p size is non-negative -- the saturating renderers never produce a negative
 * count, and a negative input would wrap on the narrow cast.
 *
 * @param size The accumulated render size in 64 bits (non-negative).
 * @return The true count if representable, else the saturation value.
 */
JNI_HOST_DEVICE constexpr cudf::size_type clamp_render_size(int64_t const size)
{
  return size >= static_cast<int64_t>(cuda::std::numeric_limits<cudf::size_type>::max())
           ? cuda::std::numeric_limits<cudf::size_type>::max()
           : static_cast<cudf::size_type>(size);
}

}  // namespace detail

/**
 * @brief Leniency options for the raw-map JSON extraction functions
 */
struct json_parse_options {
  bool normalize_single_quotes  = false;
  bool allow_leading_zeros      = false;
  bool allow_nonnumeric_numbers = false;
  bool allow_unquoted_control   = false;
};

/**
 * @brief Extract a map column from the JSON strings given by an input strings column.
 *
 * Keys and values are rendered to match Spark's `from_json` for the schema
 * `MapType[StringType, StringType]` (Jackson semantics): string keys/values are de-quoted and
 * JSON-unescaped; floats re-render via Java `Double.toString`; integer leading zeros and `-0` are
 * stripped; the `NaN`/`Infinity` spellings become their quoted canonical forms; a nested
 * object/array value is re-serialized to Spark's compact form (whitespace dropped, inner strings
 * re-escaped, inner numbers re-rendered). A value that is the JSON `null` literal
 * keeps its pair but nulls the corresponding entry of the values child.
 *
 * A row is nullified when the input row is null, empty, whitespace only, or not a valid JSON
 * object, or when any of its values is a number the JSON parser refuses. The parser caps a number's
 * digit count -- signs, `.`, `e`/`E`, and leading zeros excluded -- and applies that cap to
 * integers and floats alike; a number past it makes the record a Spark bad record, so the whole row
 * becomes null instead of that value rendering.
 */
std::unique_ptr<cudf::column> from_json_to_raw_map(
  cudf::strings_column_view const& input,
  json_parse_options options,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Extract a map-of-array column from the JSON strings given by an input strings column.
 *
 * This targets the Spark schema `MapType[StringType, ArrayType[StringType]]`: each JSON object's
 * keys are strings and each value is a JSON array of strings. The output is a
 * `List<Struct<String, List<String>>>` column in which the struct's value child is a
 * `List<String>` holding the array elements.
 *
 * A value that is the JSON `null` literal produces a null inner list (the map row is kept). A value
 * that is non-null but not a JSON array (a scalar or an object) is a row-level bad record: the
 * entire outer map row is nullified, matching Spark `from_json`. An array element that is the
 * literal `null` produces a null element; every other element is rendered like the
 * `from_json_to_raw_map` values (strings de-quoted and unescaped, numbers re-rendered, nested
 * objects/arrays re-serialized to Spark's compact form). A number the JSON parser refuses nullifies
 * the whole row as an array element just as it does as a direct value. Row-level
 * null/empty/invalid handling is otherwise identical to `from_json_to_raw_map`.
 */
std::unique_ptr<cudf::column> from_json_to_raw_map_array_values(
  cudf::strings_column_view const& input,
  json_parse_options options,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Parse JSON strings into a struct column followed by a given data schema.
 *
 * The data schema is specified as data arrays flattened by depth-first-search order.
 *
 * @param decimal_digit_values Digit value for every UTF-16 code unit (65,536 entries), or a
 *                             negative value for a code unit rejected by the active JVM. The
 *                             values must remain stable for the process lifetime.
 */
std::unique_ptr<cudf::column> from_json_to_structs(
  cudf::strings_column_view const& input,
  std::vector<std::string> const& col_names,
  std::vector<int> const& num_children,
  std::vector<int> const& types,
  std::vector<int> const& scales,
  std::vector<int> const& precisions,
  bool normalize_single_quotes,
  bool allow_leading_zeros,
  bool allow_nonnumeric_numbers,
  bool allow_unquoted_control,
  bool is_us_locale,
  std::span<int8_t const> decimal_digit_values,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Convert from a strings column to a column with the desired type given by a data schema.
 *
 * The given column schema is specified as data arrays flattened by depth-first-search order.
 *
 * @param decimal_digit_values Digit value for every UTF-16 code unit (65,536 entries), or a
 *                             negative value for a code unit rejected by the active JVM. The
 *                             values must remain stable for the process lifetime.
 */
std::unique_ptr<cudf::column> convert_from_strings(
  cudf::strings_column_view const& input,
  std::vector<int> const& num_children,
  std::vector<int> const& types,
  std::vector<int> const& scales,
  std::vector<int> const& precisions,
  bool allow_nonnumeric_numbers,
  bool is_us_locale,
  std::span<int8_t const> decimal_digit_values,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Remove quotes from each string in the given strings column.
 *
 * If `nullify_if_not_quoted` is true, an input string that is not quoted will result in a null.
 * Otherwise, the output will be the same as the unquoted input.
 */
std::unique_ptr<cudf::column> remove_quotes(
  cudf::strings_column_view const& input,
  bool nullify_if_not_quoted,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Concatenate the JSON objects given by a strings column into one single character buffer,
 * in which each JSON objects is delimited by a special character that does not exist in the input.
 *
 * Beyond returning the concatenated buffer with delimiter, the function also returns a BOOL8
 * column indicating which rows should be nullified after parsing the concatenated buffer. Each
 * row of this column is a `true` value if the corresponding input row is either empty, containing
 * only whitespaces, or invalid JSON object depending on the `nullify_invalid_rows` parameter.
 *
 * Note that an invalid JSON object in this context is a string that does not start with the `{`
 * character after whitespaces.
 *
 * @param input The strings column containing input JSON objects
 * @param nullify_invalid_rows Whether to nullify rows containing invalid JSON objects
 * @param stream The CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate device memory of the table in the returned
 * @return A tuple containing the concatenated JSON objects as a single buffer, the delimiter
 *         character, and a BOOL8 column indicating which rows should be nullified after parsing
 *         the concatenated buffer
 */
std::tuple<std::unique_ptr<cuda::device_buffer<std::byte>>, char, std::unique_ptr<cudf::column>>
concat_json(cudf::strings_column_view const& input,
            bool nullify_invalid_rows        = false,
            cuda::stream_ref stream          = cudf::get_default_stream(),
            cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

}  // namespace cudf_spark_jni
