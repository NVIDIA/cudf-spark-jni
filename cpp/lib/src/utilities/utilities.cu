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

#include "definitions.hpp"
#include "utilities.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/device_vector.hpp>
#include <rmm/exec_policy.hpp>

#include <cuda/buffer>
#include <cuda/functional>
#include <cuda/memory_resource>
#include <cuda/std/limits>
#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <utility>

namespace cudf_spark_jni {

bool is_basic_spark_numeric(cudf::data_type type)
{
  return type.id() == cudf::type_id::INT8 || type.id() == cudf::type_id::INT16 ||
         type.id() == cudf::type_id::INT32 || type.id() == cudf::type_id::INT64 ||
         type.id() == cudf::type_id::FLOAT32 || type.id() == cudf::type_id::FLOAT64;
}

std::unique_ptr<cuda::device_buffer<cudf::bitmask_type>> bitmask_bitwise_or(
  std::vector<cudf::device_span<cudf::bitmask_type const>> const& input,
  cuda::stream_ref stream,
  cuda::mr::device_resource_ref mr)
{
  JNI_EXPECTS(input.size() > 0, "Empty input");
  auto const mask_size = (*input.begin()).size();
  JNI_EXPECTS(
    std::all_of(
      input.begin(), input.end(), [mask_size](auto mask) { return mask.size() == mask_size; }),
    "Encountered size mismatch in inputs");
  if (mask_size == 0) {
    return std::make_unique<cuda::device_buffer<cudf::bitmask_type>>(
      cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, mr));
  }

  // move the pointers to the gpu
  std::vector<cudf::bitmask_type const*> h_input(input.size());
  std::transform(
    input.begin(), input.end(), h_input.begin(), [](auto mask) { return mask.data(); });
  auto d_input = cudf::detail::make_device_uvector_async(
    h_input, stream, cudf::get_current_device_resource_ref());

  std::unique_ptr<cuda::device_buffer<cudf::bitmask_type>> out =
    std::make_unique<cuda::device_buffer<cudf::bitmask_type>>(stream, mr, mask_size, cuda::no_init);
  thrust::transform(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                    thrust::make_counting_iterator(0),
                    thrust::make_counting_iterator(0) + mask_size,
                    out->data(),
                    cuda::proclaim_return_type<cudf::bitmask_type>(
                      [buffers     = d_input.data(),
                       num_buffers = input.size()] __device__(cudf::size_type word_index) {
                        cudf::bitmask_type out = buffers[0][word_index];
                        for (auto idx = 1; idx < num_buffers; idx++) {
                          out |= buffers[idx][word_index];
                        }
                        return out;
                      }));

  return out;
}

std::unique_ptr<cudf::column> make_all_null_strings_column(cudf::size_type num_rows,
                                                           cuda::stream_ref stream,
                                                           cuda::mr::device_resource_ref mr)
{
  JNI_EXPECTS(num_rows >= 0, "Column size cannot be negative");
  if (num_rows == 0) { return cudf::make_empty_column(cudf::type_id::STRING); }
  JNI_EXPECTS(num_rows < cuda::std::numeric_limits<cudf::size_type>::max(),
              "Too many string offsets",
              std::overflow_error);
  auto offsets = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT32}, num_rows + 1, cudf::mask_state::UNALLOCATED, stream, mr);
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

}  // namespace cudf_spark_jni
