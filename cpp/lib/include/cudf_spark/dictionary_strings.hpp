/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/column/column.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <memory>

namespace cudf_spark_jni {

/**
 * @brief Unary result for STRING dictionaries. Keep this result and the input alive through
 * the last use of output. Storage owns transformed keys when K <= max_retained_keys.
 * The DICTIONARY32 view borrows input indices and validity. Keys may collide or reorder.
 * Otherwise storage owns flat STRING output, also used for empty or zero-key all-null inputs.
 * Trim strips whitespace from both ends. Predicates return owning nullable BOOL8 columns.
 */
struct dictionary_string_result {
  cudf::column_view output;
  std::unique_ptr<cudf::column> storage;
};

dictionary_string_result dictionary_to_upper(
  cudf::dictionary_column_view const& input,
  cudf::size_type max_retained_keys,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());
dictionary_string_result dictionary_to_lower(
  cudf::dictionary_column_view const& input,
  cudf::size_type max_retained_keys,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());
dictionary_string_result dictionary_trim(
  cudf::dictionary_column_view const& input,
  cudf::size_type max_retained_keys,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());
std::unique_ptr<cudf::column> dictionary_starts_with(
  cudf::dictionary_column_view const& input,
  cudf::string_scalar const& target,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());
std::unique_ptr<cudf::column> dictionary_ends_with(
  cudf::dictionary_column_view const& input,
  cudf::string_scalar const& target,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());
std::unique_ptr<cudf::column> dictionary_contains(
  cudf::dictionary_column_view const& input,
  cudf::string_scalar const& target,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

}  // namespace cudf_spark_jni
