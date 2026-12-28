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

#include "definitions.hpp"
#include "nvtx_ranges.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/case.hpp>
#include <cudf/strings/find.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/strings/strip.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/exec_policy.hpp>

#include <cuda/buffer>
#include <cuda/memory_resource>
#include <cuda/std/limits>
#include <cuda/stream>
#include <cuda_runtime_api.h>
#include <thrust/tabulate.h>

#include <cudf_spark/dictionary_strings.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <utility>

namespace cudf_spark_jni {
namespace {
using resource = cuda::mr::device_resource_ref;
using cudf::column_view, cudf::size_type, cudf::string_scalar, cudf::type_id;
using dict = cudf::dictionary_column_view;
using cuda::stream_ref;
using pattern    = string_scalar const&;
using projection = dictionary_string_result;
using result     = std::unique_ptr<cudf::column>;

void validate_key_type(dict const& input)
{
  JNI_EXPECTS(input.parent().num_children() == 0 || input.keys_type().id() == type_id::STRING,
              "Expected STRING dictionary keys");
}

bool has_keys(dict const& input)
{
  JNI_EXPECTS(input.keys_size() || input.size() == input.null_count(), "Missing dictionary keys");
  return input.keys_size() != 0;
}

// decode applies the parent offset to the indices head. Fold any independent child slice into it.
column_view with_keys(dict const& input, column_view keys)
{
  auto const indices_view = input.indices();
  auto const data =
    indices_view.head<int8_t>() + indices_view.offset() * cudf::size_of(indices_view.type());
  column_view child{indices_view.type(), indices_view.size(), data, nullptr, 0};
  return {input.parent().type(),
          input.size(),
          nullptr,
          input.null_mask(),
          input.null_count(),
          input.offset(),
          {child, keys}};
}

result make_all_null_strings_column(size_type num_rows, stream_ref stream, resource mr)
{
  JNI_EXPECTS(num_rows < cuda::std::numeric_limits<size_type>::max(),
              "Too many string offsets",
              std::overflow_error);
  auto offsets = cudf::make_numeric_column(
    cudf::data_type{type_id::INT32}, num_rows + 1, cudf::mask_state::UNALLOCATED, stream, mr);
  JNI_CUDA_TRY(cudaMemsetAsync(offsets->mutable_view().data<int32_t>(),
                               0,
                               static_cast<std::size_t>(num_rows + 1) * sizeof(int32_t),
                               stream.get()));
  auto null_mask = cudf::create_null_mask(num_rows, cudf::mask_state::ALL_NULL, stream, mr);
  return cudf::make_strings_column(num_rows,
                                   std::move(offsets),
                                   cuda::device_buffer<char>{stream, mr},
                                   num_rows,
                                   std::move(null_mask));
}

projection transform(
  dict const& input, size_type max_retained_keys, stream_ref stream, resource mr, auto op)
{
  validate_key_type(input);
  result storage;
  if (input.is_empty()) {
    storage = cudf::make_empty_column(type_id::STRING);
  } else if (!has_keys(input)) {
    storage = make_all_null_strings_column(input.size(), stream, mr);
  } else if (input.keys_size() <= max_retained_keys) {
    storage = op(input.keys(), stream, mr);
    return {with_keys(input, storage->view()), std::move(storage)};
  } else if (input.keys_size() <= input.size()) {
    auto const keys_out = op(input.keys(), stream, cudf::get_current_device_resource_ref());
    storage             = cudf::dictionary::decode(with_keys(input, keys_out->view()), stream, mr);
  } else {
    auto const decoded = cudf::dictionary::decode(
      with_keys(input, input.keys()), stream, cudf::get_current_device_resource_ref());
    storage = op(decoded->view(), stream, mr);
  }
  return {storage->view(), std::move(storage)};
}

using predicate = result(cudf::strings_column_view const&,
                         pattern,
                         stream_ref,
                         cudf::memory_resources);

result gather(dict const& input, pattern target, stream_ref stream, resource mr, predicate op)
{
  validate_key_type(input);
  if (input.is_empty()) { return cudf::make_empty_column(type_id::BOOL8); }

  auto const keyed = has_keys(input);
  // Validate the target ourselves when we skip the cuDF lookup.
  if (!keyed) { JNI_EXPECTS(target.is_valid(stream), "Parameter target must be valid."); }
  if (keyed && input.keys_size() > input.size()) {
    auto const decoded = cudf::dictionary::decode(
      with_keys(input, input.keys()), stream, cudf::get_current_device_resource_ref());
    return op(decoded->view(), target, stream, mr);
  }
  auto const lookup =
    keyed ? op(input.keys(), target, stream, cudf::get_current_device_resource_ref()) : nullptr;
  auto mask = cudf::copy_bitmask(input.parent(), stream, mr);
  auto out  = cudf::make_numeric_column(
    cudf::data_type{type_id::BOOL8}, input.size(), std::move(mask), input.null_count(), stream, mr);
  if (!lookup) { return out; }
  auto const device_input = cudf::column_device_view::create(input.parent(), stream);
  auto const values       = lookup->view().data<bool>();
  auto const data         = out->mutable_view().data<bool>();
  thrust::tabulate(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                   data,
                   data + input.size(),
                   [col = *device_input, values] __device__(size_type row) -> bool {
                     return col.is_valid(row) &&
                            values[col.element<cudf::dictionary32>(row).value()];
                   });
  return out;
}
}  // namespace

projection dictionary_to_upper(dict const& input,
                               size_type max_retained_keys,
                               stream_ref stream,
                               resource mr)
{
  SRJ_FUNC_RANGE();
  return transform(input, max_retained_keys, stream, mr, cudf::strings::to_upper);
}

projection dictionary_to_lower(dict const& input,
                               size_type max_retained_keys,
                               stream_ref stream,
                               resource mr)
{
  SRJ_FUNC_RANGE();
  return transform(input, max_retained_keys, stream, mr, cudf::strings::to_lower);
}

projection dictionary_trim(dict const& input,
                           size_type max_retained_keys,
                           stream_ref stream,
                           resource mr)
{
  SRJ_FUNC_RANGE();
  return transform(
    input, max_retained_keys, stream, mr, [](column_view keys, auto op_stream, auto op_mr) {
      return cudf::strings::strip(keys,
                                  cudf::strings::side_type::BOTH,
                                  cudf::string_scalar{" ", true, op_stream},
                                  op_stream,
                                  op_mr);
    });
}

result dictionary_starts_with(dict const& input, pattern target, stream_ref stream, resource mr)
{
  SRJ_FUNC_RANGE();
  return gather(input, target, stream, mr, cudf::strings::starts_with);
}

result dictionary_ends_with(dict const& input, pattern target, stream_ref stream, resource mr)
{
  SRJ_FUNC_RANGE();
  return gather(input, target, stream, mr, cudf::strings::ends_with);
}

result dictionary_contains(dict const& input, pattern target, stream_ref stream, resource mr)
{
  SRJ_FUNC_RANGE();
  return gather(input, target, stream, mr, cudf::strings::contains);
}

}  // namespace cudf_spark_jni
