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

#include "cuda_memcpy.hpp"
#include "definitions.hpp"
#include "nvtx_ranges.hpp"
#include "utilities.hpp"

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
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <rmm/exec_policy.hpp>

#include <cuda/memory_resource>
#include <cuda/std/concepts>
#include <cuda/stream>
#include <cuda_runtime_api.h>
#include <thrust/tabulate.h>

#include <cudf_spark/dictionary_strings.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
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

void check_keys_present(dict const& input)
{
  JNI_EXPECTS(input.keys_size() != 0 || input.size() == input.null_count(),
              "Missing dictionary keys");
}

int8_t const* folded_indices_data(column_view indices_view)
{
  return indices_view.head<int8_t>() +
         static_cast<std::ptrdiff_t>(indices_view.offset()) * cudf::size_of(indices_view.type());
}

// decode applies the parent offset to the indices head. Fold any independent child slice into it.
column_view with_keys(dict const& input, column_view keys)
{
  auto const indices_view = input.indices();
  column_view child{
    indices_view.type(), indices_view.size(), folded_indices_data(indices_view), nullptr, 0};
  return {input.parent().type(),
          input.size(),
          nullptr,
          input.null_mask(),
          input.null_count(),
          input.offset(),
          {child, keys}};
}

result decode_keys(dict const& input, stream_ref stream)
{
  return cudf::dictionary::decode(
    with_keys(input, input.keys()), stream, cudf::get_current_device_resource_ref());
}

column_view folded_indices(dict const& input)
{
  auto const indices_view = input.indices();
  return {indices_view.type(),
          input.size(),
          folded_indices_data(indices_view),
          input.null_mask(),
          input.null_count(),
          input.offset()};
}

struct gather_lookup_fn {
  template <cuda::std::signed_integral IndexType>
  void operator()(cudf::column_device_view const& indices,
                  bool const* values,
                  bool* out_data,
                  size_type num_rows,
                  stream_ref stream) const
  {
    thrust::tabulate(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                     out_data,
                     out_data + num_rows,
                     [indices, values] __device__(size_type row) -> bool {
                       return indices.is_valid(row) &&
                              values[static_cast<size_type>(indices.element<IndexType>(row))];
                     });
  }

  template <typename IndexType, typename... Args>
    requires(not cuda::std::signed_integral<IndexType>)
  void operator()(Args&&...) const
  {
    JNI_FAIL("Dictionary indices must be a signed integral type");
  }
};

projection transform(
  dict const& input, size_type max_retained_keys, stream_ref stream, resource mr, auto op)
{
  validate_key_type(input);
  if (input.is_empty()) {
    auto storage = cudf::make_empty_column(type_id::STRING);
    return {storage->view(), std::move(storage)};
  }
  check_keys_present(input);
  if (input.keys_size() > 0 && input.keys_size() <= input.size() &&
      input.keys_size() <= max_retained_keys) {
    auto storage = op(input.keys(), stream, mr);
    return {with_keys(input, storage->view()), std::move(storage)};
  }
  result storage;
  if (input.null_count() == input.size()) {
    storage = make_all_null_strings_column(input.size(), stream, mr);
  } else if (input.keys_size() > input.size()) {
    auto const decoded = decode_keys(input, stream);
    storage            = op(decoded->view(), stream, mr);
  } else {
    auto const keys_out = op(input.keys(), stream, cudf::get_current_device_resource_ref());
    storage             = cudf::dictionary::decode(with_keys(input, keys_out->view()), stream, mr);
  }
  return {storage->view(), std::move(storage)};
}

using predicate = result(cudf::strings_column_view const&,
                         pattern,
                         stream_ref,
                         cudf::memory_resources);

auto gather_mask(column_view input, stream_ref stream, resource mr)
{
  if (!input.nullable() || input.offset() != 0) { return cudf::copy_bitmask(input, stream, mr); }
  // copy_bitmask at offset zero also reads padding that bitmask_and need not initialize.
  auto mask = cudf::create_null_mask(input.size(), cudf::mask_state::UNINITIALIZED, stream, mr);
  auto const words = static_cast<std::size_t>(cudf::num_bitmask_words(input.size()));
  JNI_CUDA_TRY(
    memcpy_async(mask.data(), input.null_mask(), words * sizeof(cudf::bitmask_type), stream));
  if (words < mask.size()) {
    JNI_CUDA_TRY(cudaMemsetAsync(
      mask.data() + words, 0, (mask.size() - words) * sizeof(cudf::bitmask_type), stream.get()));
  }
  return mask;
}

result gather(dict const& input, pattern target, stream_ref stream, resource mr, predicate op)
{
  validate_key_type(input);
  JNI_EXPECTS(input.parent().num_children() == 0 || (cudf::is_signed(input.indices().type()) &&
                                                     cudf::is_index_type(input.indices().type())),
              "Dictionary indices must be a signed integral type");
  if (input.is_empty()) { return cudf::make_empty_column(type_id::BOOL8); }
  check_keys_present(input);
  if (input.null_count() == input.size()) {
    // Synchronizes stream to match cuDF's synchronous logic_error validation on target.
    JNI_EXPECTS(target.is_valid(stream), "Parameter target must be valid.");
    return cudf::make_numeric_column(
      cudf::data_type{type_id::BOOL8}, input.size(), cudf::mask_state::ALL_NULL, stream, mr);
  }
  if (input.keys_size() > int64_t{2} * input.size()) {
    auto const decoded = decode_keys(input, stream);
    return op(decoded->view(), target, stream, mr);
  }
  auto const lookup = op(input.keys(), target, stream, cudf::get_current_device_resource_ref());
  auto mask         = gather_mask(input.parent(), stream, mr);
  auto out          = cudf::make_numeric_column(
    cudf::data_type{type_id::BOOL8}, input.size(), std::move(mask), input.null_count(), stream, mr);
  auto const indices        = folded_indices(input);
  auto const device_indices = cudf::column_device_view::create(indices, stream);
  cudf::type_dispatcher(indices.type(),
                        gather_lookup_fn{},
                        *device_indices,
                        lookup->view().data<bool>(),
                        out->mutable_view().data<bool>(),
                        input.size(),
                        stream);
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
