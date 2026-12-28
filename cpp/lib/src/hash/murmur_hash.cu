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
#include "murmur_hash.cuh"
#include "nvtx_ranges.hpp"

#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/lists/lists_column_device_view.cuh>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/structs/structs_column_device_view.cuh>
#include <cudf/table/table_device_view.cuh>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <rmm/exec_policy.hpp>

#include <cuda/memory_resource>
#include <cuda/std/functional>
#include <cuda/std/type_traits>
#include <cuda/stream>
#include <thrust/tabulate.h>

#include <cudf_spark/murmur_hash.hpp>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace cudf_spark_jni {

namespace {

template <typename Type>
__device__ Type floor_mod_positive_divisor(Type x, Type y)
  requires(cuda::std::is_integral_v<Type> and cuda::std::is_signed_v<Type>)
{
  auto const remainder = x % y;
  return remainder < 0 ? remainder + y : remainder;
}

// Spark folds struct fields into the running seed in declaration order. Project one
// root-to-leaf path per field, retaining each parent's mask and slice offset. This
// only copies view metadata and avoids a fixed-size traversal stack on the GPU.
void append_hash_columns(cudf::column_view const& col, std::vector<cudf::column_view>& columns)
{
  if (col.type().id() == cudf::type_id::STRUCT) {
    for (auto it = col.child_begin(); it != col.child_end(); ++it) {
      auto const first = columns.size();
      append_hash_columns(*it, columns);
      for (auto i = first; i < columns.size(); ++i) {
        columns[i] = cudf::column_view{col.type(),
                                       col.size(),
                                       nullptr,
                                       col.null_mask(),
                                       col.null_count(),
                                       col.offset(),
                                       {columns[i]}};
      }
    }
    // An empty struct contributes no fields and leaves the seed unchanged.
    return;
  }

  auto const* leaf = &col;
  while (leaf->type().id() == cudf::type_id::LIST) {
    leaf = &leaf->child_begin()[cudf::lists_column_view::child_column_index];
    JNI_EXPECTS(leaf->type().id() != cudf::type_id::STRUCT,
                "Cannot compute hash of a table with a LIST of STRUCT columns.");
  }
  JNI_EXPECTS(leaf->type().id() != cudf::type_id::EMPTY, "Cannot hash an EMPTY column.");
  columns.push_back(col);
}

struct leaf_murmur_hasher {
  murmur_hash_value_type seed;

  template <typename T>
  __device__ murmur_hash_value_type operator()(cudf::column_device_view const& col,
                                               cudf::size_type row_index) const noexcept
    requires(not cudf::concepts::nested<T> and not cuda::std::is_same_v<T, cudf::dictionary32> and
             cudf::column_device_view::has_element_accessor<T>())
  {
    if constexpr (cuda::std::is_same_v<T, bool>) {
      uint8_t const raw_byte = col.data<uint8_t>()[row_index];
      return MurmurHash3_32<bool>{static_cast<uint32_t>(seed)}(raw_byte != 0);
    } else {
      return MurmurHash3_32<T>{static_cast<uint32_t>(seed)}(col.element<T>(row_index));
    }
  }

  template <typename T>
  __device__ murmur_hash_value_type operator()(cudf::column_device_view const&,
                                               cudf::size_type) const noexcept
    requires(cudf::concepts::nested<T> or cuda::std::is_same_v<T, cudf::dictionary32> or
             not cudf::column_device_view::has_element_accessor<T>())
  {
    JNI_UNREACHABLE("Nested or unsupported type dispatched to leaf_murmur_hasher.");
  }
};

__device__ __forceinline__ murmur_hash_value_type hash_leaf(cudf::column_device_view const& col,
                                                            cudf::size_type row,
                                                            murmur_hash_value_type seed)
{
  if (col.is_null(row)) { return seed; }
  // Hash the decoded value. Dictionary keys are unique and non-null.
  auto const encoded = col.type().id() == cudf::type_id::DICTIONARY32;
  auto const values  = encoded ? col.child(cudf::dictionary_column_view::keys_column_index) : col;
  auto const index   = encoded ? col.element<cudf::dictionary32>(row).value() : row;
  return cudf::type_dispatcher(values.type(), leaf_murmur_hasher{seed}, values, index);
}

// Each projected column has zero or more unary structs followed by zero or
// more lists. cuDF stores null lists with an empty child range, so a list of
// lists can be reduced to one contiguous range of leaf elements.
__device__ murmur_hash_value_type hash_column(cudf::column_device_view col,
                                              cudf::size_type row,
                                              murmur_hash_value_type seed)
{
  while (col.type().id() == cudf::type_id::STRUCT) {
    if (col.is_null(row)) { return seed; }
    col = cudf::structs_column_device_view{col}.get_sliced_child(0);
  }
  auto begin = row;
  auto end   = row + 1;
  while (col.type().id() == cudf::type_id::LIST) {
    cudf::lists_column_device_view const lists{col};
    begin = lists.offset_at(begin);
    end   = lists.offset_at(end);
    if (begin == end) { return seed; }
    col = lists.child();
  }
  for (auto i = begin; i < end; ++i) {
    seed = hash_leaf(col, i, seed);
  }
  return seed;
}

template <bool Nested, typename OutputTransform>
void launch_hash(cudf::table_device_view table,
                 int32_t seed,
                 OutputTransform transform,
                 cudf::mutable_column_view output,
                 cuda::stream_ref stream)
{
  thrust::tabulate(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                   output.begin<murmur_hash_value_type>(),
                   output.end<murmur_hash_value_type>(),
                   [table, seed, transform] __device__(cudf::size_type row) {
                     auto h = seed;
                     for (cudf::size_type i = 0; i < table.num_columns(); ++i) {
                       if constexpr (Nested) {
                         h = hash_column(table.column(i), row, h);
                       } else {
                         h = hash_leaf(table.column(i), row, h);
                       }
                     }
                     return transform(h);
                   });
}

template <typename OutputTransform>
std::unique_ptr<cudf::column> murmur_hash3_32_impl(cudf::table_view const& input,
                                                   uint32_t seed,
                                                   OutputTransform transform,
                                                   cuda::stream_ref stream,
                                                   cuda::mr::device_resource_ref mr)
{
  if (input.num_columns() == 0 || input.num_rows() == 0) {
    return cudf::make_numeric_column(cudf::data_type(cudf::type_to_id<murmur_hash_value_type>()),
                                     input.num_rows(),
                                     cudf::mask_state::UNALLOCATED,
                                     stream,
                                     mr);
  }

  auto const nested  = std::any_of(input.begin(), input.end(), [](auto const& col) {
    return col.type().id() == cudf::type_id::STRUCT || col.type().id() == cudf::type_id::LIST;
  });
  auto const d_table = [&] {
    auto const tmp_mr = cudf::get_current_device_resource_ref();
    if (!nested) {
      for (auto const& col : input) {
        JNI_EXPECTS(col.type().id() != cudf::type_id::EMPTY, "Cannot hash an EMPTY column.");
      }
      return cudf::table_device_view::create(input, stream, tmp_mr);
    }
    std::vector<cudf::column_view> columns;
    for (auto const& col : input) {
      append_hash_columns(col, columns);
    }
    return cudf::table_device_view::create(cudf::table_view{columns}, stream, tmp_mr);
  }();
  auto output =
    cudf::make_numeric_column(cudf::data_type(cudf::type_to_id<murmur_hash_value_type>()),
                              input.num_rows(),
                              cudf::mask_state::UNALLOCATED,
                              stream,
                              mr);
  auto output_view       = output->mutable_view();
  auto const signed_seed = static_cast<murmur_hash_value_type>(seed);
  if (nested) {
    launch_hash<true>(*d_table, signed_seed, transform, output_view, stream);
  } else {
    launch_hash<false>(*d_table, signed_seed, transform, output_view, stream);
  }
  return output;
}

}  // namespace

std::unique_ptr<cudf::column> murmur_hash3_32(cudf::table_view const& input,
                                              uint32_t seed,
                                              cuda::stream_ref stream,
                                              cuda::mr::device_resource_ref mr)
{
  SRJ_FUNC_RANGE();
  return murmur_hash3_32_impl(input, seed, cuda::std::identity{}, stream, mr);
}

std::unique_ptr<cudf::column> murmur_hash3_32_pmod(cudf::table_view const& input,
                                                   cudf::size_type num_partitions,
                                                   uint32_t seed,
                                                   cuda::stream_ref stream,
                                                   cuda::mr::device_resource_ref mr)
{
  SRJ_FUNC_RANGE();
  JNI_EXPECTS(num_partitions > 0, "Number of partitions must be positive");
  JNI_EXPECTS(input.num_columns() > 0, "Murmur3 hashing requires at least 1 column of input");
  return murmur_hash3_32_impl(
    input,
    seed,
    [num_partitions] __device__(int32_t hash) {
      return floor_mod_positive_divisor(hash, num_partitions);
    },
    stream,
    mr);
}

}  // namespace cudf_spark_jni
