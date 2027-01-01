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
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/memory_resource>
#include <cuda/stream>

#include <memory>

namespace cudf_spark_jni {

/**
 * @brief Unary result for STRING dictionaries. Keep both this result and the input column alive
 * through the last use of `output`. When `0 < keys_size() <= size()` and
 * `keys_size() <= max_retained_keys`, `storage` owns the transformed STRING keys and `output` is a
 * DICTIONARY32 view borrowing the input indices and validity mask (keys may collide or change
 * order). Otherwise—above `max_retained_keys`, when `keys_size() > size()`, or for empty or
 * zero-key all-null inputs—`storage` owns a flat STRING column and `output` views `storage`.
 */
struct dictionary_string_result {
  cudf::column_view output;
  std::unique_ptr<cudf::column> storage;
};

/**
 * @brief Convert dictionary strings to uppercase using cuDF's context-free BMP (`<= U+FFFF`)
 * per-code-point case mapping (`cudf::strings::to_upper`; code points above `U+FFFF` pass through
 * unchanged).
 * @param input Dictionary with STRING keys
 * @param max_retained_keys Inclusive key count limit for retaining DICTIONARY32 when
 *        `keys_size() <= size()`
 * @param stream CUDA stream for this operation
 * @param mr Device resource for the returned storage
 * @return DICTIONARY32 borrowing input indices and validity when `0 < keys_size() <= size()` and
 *         `keys_size() <= max_retained_keys`, or owned flat STRING otherwise (above the limit, when
 *         `keys_size() > size()`, or for empty or keyless input). See `dictionary_string_result`.
 * @throws cudf::logic_error For non-string keys or missing keys for valid rows
 * @throws std::overflow_error When the row count reaches the `cudf::size_type` limit on the flat
 *         all-null path
 */
dictionary_string_result dictionary_to_upper(
  cudf::dictionary_column_view const& input,
  cudf::size_type max_retained_keys,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Convert dictionary strings to lowercase using cuDF's context-free BMP (`<= U+FFFF`)
 * per-code-point case mapping (`cudf::strings::to_lower`, without conditional casing such as Greek
 * final sigma; code points above `U+FFFF` pass through unchanged).
 * @param input Dictionary with STRING keys
 * @param max_retained_keys Inclusive key count limit for retaining DICTIONARY32 when
 *        `keys_size() <= size()`
 * @param stream CUDA stream for this operation
 * @param mr Device resource for the returned storage
 * @return DICTIONARY32 borrowing input indices and validity when `0 < keys_size() <= size()` and
 *         `keys_size() <= max_retained_keys`, or owned flat STRING otherwise (above the limit, when
 *         `keys_size() > size()`, or for empty or keyless input). See `dictionary_string_result`.
 * @throws cudf::logic_error For non-string keys or missing keys for valid rows
 * @throws std::overflow_error When the row count reaches the `cudf::size_type` limit on the flat
 *         all-null path
 */
dictionary_string_result dictionary_to_lower(
  cudf::dictionary_column_view const& input,
  cudf::size_type max_retained_keys,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Strip leading and trailing ASCII spaces (' ', 0x20) from dictionary strings, preserving
 * tabs, newlines, and other non-space characters.
 * @param input Dictionary with STRING keys
 * @param max_retained_keys Inclusive key count limit for retaining DICTIONARY32 when
 *        `keys_size() <= size()`
 * @param stream CUDA stream for this operation (synchronized when invoking `cudf::strings::strip`;
 *        empty and flat all-null inputs do not synchronize)
 * @param mr Device resource for the returned storage
 * @return DICTIONARY32 borrowing input indices and validity when `0 < keys_size() <= size()` and
 *         `keys_size() <= max_retained_keys`, or owned flat STRING otherwise (above the limit, when
 *         `keys_size() > size()`, or for empty or keyless input). See `dictionary_string_result`.
 * @throws cudf::logic_error For non-string keys or missing keys for valid rows
 * @throws std::overflow_error When the row count reaches the `cudf::size_type` limit on the flat
 *         all-null path
 */
dictionary_string_result dictionary_trim(
  cudf::dictionary_column_view const& input,
  cudf::size_type max_retained_keys,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Check whether each string starts with the target.
 * @param input Dictionary with STRING keys
 * @param target String to search for, required to be valid for nonempty input
 * @param stream CUDA stream for this operation (synchronized on nonempty input to validate
 *        `target`)
 * @param mr Device resource for the returned storage
 * @return Owning BOOL8 column with the input nulls
 * @throws cudf::logic_error For non-string keys, missing keys for valid rows,
 *         non-signed-integral dictionary indices, or an invalid target on nonempty input
 */
std::unique_ptr<cudf::column> dictionary_starts_with(
  cudf::dictionary_column_view const& input,
  cudf::string_scalar const& target,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Check whether each string ends with the target.
 * @param input Dictionary with STRING keys
 * @param target String to search for, required to be valid for nonempty input
 * @param stream CUDA stream for this operation (synchronized on nonempty input to validate
 *        `target`)
 * @param mr Device resource for the returned storage
 * @return Owning BOOL8 column with the input nulls
 * @throws cudf::logic_error For non-string keys, missing keys for valid rows,
 *         non-signed-integral dictionary indices, or an invalid target on nonempty input
 */
std::unique_ptr<cudf::column> dictionary_ends_with(
  cudf::dictionary_column_view const& input,
  cudf::string_scalar const& target,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Check whether each string contains the target.
 * @param input Dictionary with STRING keys
 * @param target String to search for, required to be valid for nonempty input
 * @param stream CUDA stream for this operation (synchronized on nonempty input to validate
 *        `target`)
 * @param mr Device resource for the returned storage
 * @return Owning BOOL8 column with the input nulls
 * @throws cudf::logic_error For non-string keys, missing keys for valid rows,
 *         non-signed-integral dictionary indices, or an invalid target on nonempty input
 */
std::unique_ptr<cudf::column> dictionary_contains(
  cudf::dictionary_column_view const& input,
  cudf::string_scalar const& target,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

}  // namespace cudf_spark_jni
