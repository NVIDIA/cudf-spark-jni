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
#include <cudf/copying.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/lists/lists_column_device_view.cuh>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/table/table_device_view.cuh>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <rmm/exec_policy.hpp>

#include <cuda/iterator>
#include <cuda/memory_resource>
#include <cuda/std/functional>
#include <cuda/std/type_traits>
#include <cuda/stream>
#include <cuda_runtime_api.h>
#include <thrust/logical.h>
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

void validate_leaf_column(cudf::column_view const& col)
{
  JNI_EXPECTS(col.type().id() != cudf::type_id::EMPTY, "Cannot hash an EMPTY column.");
  if (col.type().id() == cudf::type_id::DICTIONARY32) {
    if (col.size() == 0 && col.num_children() == 0) { return; }
    JNI_EXPECTS(col.num_children() == 2, "Dictionary column must have indices and keys children.");
    auto const keys_type = col.child(cudf::dictionary_column_view::keys_column_index).type().id();
    JNI_EXPECTS(keys_type != cudf::type_id::EMPTY && keys_type != cudf::type_id::STRUCT &&
                  keys_type != cudf::type_id::LIST && keys_type != cudf::type_id::DICTIONARY32,
                "Cannot hash a DICTIONARY32 column with EMPTY, nested, or dictionary keys.");
  }
}

cudf::column_view slice_view(cudf::column_view const& col,
                             cudf::size_type offset,
                             cudf::size_type size)
{
  if (offset == 0 && size == col.size()) { return col; }
  std::vector<cudf::column_view> children(col.child_begin(), col.child_end());
  auto const null_count = col.nullable() ? std::min(col.null_count(), size) : 0;
  return cudf::column_view{col.type(),
                           size,
                           col.head(),
                           col.null_mask(),
                           null_count,
                           col.offset() + offset,
                           children};
}

bool has_nonempty_null_rows(cudf::column_view const& col,
                            cudf::size_type range_begin,
                            cudf::size_type range_end,
                            cuda::stream_ref stream,
                            cuda::mr::device_resource_ref tmp_mr)
{
  if (!col.nullable() || col.null_count() == 0 || range_begin >= range_end) { return false; }
  auto const d_col = cudf::column_device_view::create(col, stream, tmp_mr);
  auto const begin = cuda::counting_iterator<cudf::size_type>{range_begin};
  auto const end   = cuda::counting_iterator<cudf::size_type>{range_end};
  return thrust::any_of(
    rmm::exec_policy(stream, tmp_mr),
    begin,
    end,
    [lists = cudf::lists_column_device_view{*d_col}] __device__(cudf::size_type i) {
      return lists.is_null(i) && (lists.offset_at(i) != lists.offset_at(i + 1));
    });
}

bool has_nonempty_null_in_inner_lists(cudf::column_view const& col,
                                      cuda::stream_ref stream,
                                      cuda::mr::device_resource_ref tmp_mr)
{
  auto range_begin = cudf::size_type{0};
  auto range_end   = col.size();
  auto current     = col;
  int depth        = 0;
  while (current.type().id() == cudf::type_id::LIST) {
    if (range_begin >= range_end) { return false; }
    if (depth > 0 && has_nonempty_null_rows(current, range_begin, range_end, stream, tmp_mr)) {
      return true;
    }
    auto const child = current.child(cudf::lists_column_view::child_column_index);
    if (child.type().id() != cudf::type_id::LIST) { return false; }
    auto const offsets = current.child(cudf::lists_column_view::offsets_column_index);
    JNI_EXPECTS(offsets.type().id() == cudf::type_id::INT32, "LIST offsets column must be INT32.");
    auto const* const d_offsets = offsets.data<cudf::size_type>() + current.offset();
    cudf::size_type next_begin{};
    cudf::size_type next_end{};
    if (range_begin + 1 == range_end) {
      cudf::size_type pair[2]{};
      CUDF_CUDA_TRY(cudaMemcpyAsync(
        pair, d_offsets + range_begin, sizeof(pair), cudaMemcpyDeviceToHost, stream.get()));
      stream.sync();
      next_begin = pair[0];
      next_end   = pair[1];
    } else {
      CUDF_CUDA_TRY(cudaMemcpyAsync(&next_begin,
                                    d_offsets + range_begin,
                                    sizeof(next_begin),
                                    cudaMemcpyDeviceToHost,
                                    stream.get()));
      CUDF_CUDA_TRY(cudaMemcpyAsync(&next_end,
                                    d_offsets + range_end,
                                    sizeof(next_end),
                                    cudaMemcpyDeviceToHost,
                                    stream.get()));
      stream.sync();
    }
    range_begin = next_begin;
    range_end   = next_end;
    current     = child;
    ++depth;
  }
  return false;
}

// Spark folds struct fields into the running seed in declaration order. Project one
// root-to-leaf path per field, applying each struct's slice offset onto its child on host
// so downstream list sanitization and GPU traversal only operate on active rows.
void append_hash_columns(cudf::column_view const& col,
                         bool allow_empty_list_without_children,
                         std::vector<cudf::column_view>& columns,
                         std::vector<std::unique_ptr<cudf::column>>& sanitized_columns,
                         cuda::stream_ref stream,
                         cuda::mr::device_resource_ref tmp_mr)
{
  if (col.type().id() == cudf::type_id::STRUCT) {
    for (auto it = col.child_begin(); it != col.child_end(); ++it) {
      auto const first = columns.size();
      auto const child = slice_view(*it, col.offset(), col.size());
      append_hash_columns(
        child, allow_empty_list_without_children, columns, sanitized_columns, stream, tmp_mr);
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

  auto leaf                    = col;
  int list_depth               = 0;
  bool has_nullable_inner_list = false;
  while (leaf.type().id() == cudf::type_id::LIST) {
    if (allow_empty_list_without_children && leaf.size() == 0 && leaf.num_children() == 0) {
      columns.push_back(col);
      return;
    }
    JNI_EXPECTS(leaf.num_children() == 2, "LIST column must have offsets and child columns.");
    if (list_depth > 0 && leaf.nullable() && leaf.null_count() != 0) {
      has_nullable_inner_list = true;
    }
    ++list_depth;
    leaf = leaf.child(cudf::lists_column_view::child_column_index);
    JNI_EXPECTS(leaf.type().id() != cudf::type_id::STRUCT,
                "Cannot compute hash of a table with a LIST of STRUCT columns.");
  }
  validate_leaf_column(leaf);

  auto projected = col;
  if (!allow_empty_list_without_children && list_depth >= 3 && has_nullable_inner_list &&
      has_nonempty_null_in_inner_lists(col, stream, tmp_mr)) {
    auto to_purge = col;
    if (col.nullable() && col.null_count() > 0) {
      std::vector<cudf::column_view> children(col.child_begin(), col.child_end());
      auto const exact_null_count =
        cudf::null_count(col.null_mask(), col.offset(), col.offset() + col.size(), stream, tmp_mr);
      to_purge = cudf::column_view{col.type(),
                                   col.size(),
                                   col.head(),
                                   col.null_mask(),
                                   exact_null_count,
                                   col.offset(),
                                   children};
    }
    sanitized_columns.push_back(cudf::purge_nonempty_nulls(to_purge, stream, tmp_mr));
    projected = sanitized_columns.back()->view();
  }
  columns.push_back(projected);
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
// more lists. Depth 1 and depth 2 lists check nullability directly on device;
// deeper lists with nullable inner levels have non-empty nulls purged on host.
__device__ murmur_hash_value_type hash_column(cudf::column_device_view col,
                                              cudf::size_type row,
                                              murmur_hash_value_type seed)
{
  while (col.type().id() == cudf::type_id::STRUCT) {
    if (col.is_null(row)) { return seed; }
    col = col.child(0);
  }
  if (col.type().id() != cudf::type_id::LIST) { return hash_leaf(col, row, seed); }
  if (col.is_null(row)) { return seed; }

  cudf::lists_column_device_view const outer{col};
  auto begin = outer.offset_at(row);
  auto end   = outer.offset_at(row + 1);
  if (begin == end) { return seed; }
  col = outer.child();

  if (col.type().id() == cudf::type_id::LIST) {
    cudf::lists_column_device_view const inner{col};
    auto const inner_child = inner.child();
    if (inner_child.type().id() != cudf::type_id::LIST) {
      for (auto i = begin; i < end; ++i) {
        if (inner.is_null(i)) { continue; }
        auto const inner_begin = inner.offset_at(i);
        auto const inner_end   = inner.offset_at(i + 1);
        for (auto j = inner_begin; j < inner_end; ++j) {
          seed = hash_leaf(inner_child, j, seed);
        }
      }
      return seed;
    }
    while (col.type().id() == cudf::type_id::LIST) {
      cudf::lists_column_device_view const lists{col};
      begin = lists.offset_at(begin);
      end   = lists.offset_at(end);
      if (begin == end) { return seed; }
      col = lists.child();
    }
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
  auto const tmp_mr = cudf::get_current_device_resource_ref();
  auto const nested = std::any_of(input.begin(), input.end(), [](auto const& col) {
    return col.type().id() == cudf::type_id::STRUCT || col.type().id() == cudf::type_id::LIST;
  });

  std::vector<cudf::column_view> projected_columns;
  std::vector<std::unique_ptr<cudf::column>> sanitized_columns;
  if (!nested) {
    for (auto const& col : input) {
      validate_leaf_column(col);
    }
  } else {
    bool const allow_empty_list = input.num_rows() == 0;
    for (auto const& col : input) {
      append_hash_columns(
        col, allow_empty_list, projected_columns, sanitized_columns, stream, tmp_mr);
    }
  }

  if (input.num_rows() == 0) {
    return cudf::make_numeric_column(cudf::data_type(cudf::type_to_id<murmur_hash_value_type>()),
                                     0,
                                     cudf::mask_state::UNALLOCATED,
                                     stream,
                                     mr);
  }

  auto const signed_seed = static_cast<murmur_hash_value_type>(seed);
  if (input.num_columns() == 0 || (nested && projected_columns.empty())) {
    auto output =
      cudf::make_numeric_column(cudf::data_type(cudf::type_to_id<murmur_hash_value_type>()),
                                input.num_rows(),
                                cudf::mask_state::UNALLOCATED,
                                stream,
                                mr);
    auto output_view = output->mutable_view();
    thrust::tabulate(
      rmm::exec_policy_nosync(stream, tmp_mr),
      output_view.begin<murmur_hash_value_type>(),
      output_view.end<murmur_hash_value_type>(),
      [signed_seed, transform] __device__(cudf::size_type) { return transform(signed_seed); });
    return output;
  }

  auto const d_table = nested
                         ? cudf::table_device_view::create(
                             cudf::table_view{projected_columns}, stream, tmp_mr)
                         : cudf::table_device_view::create(input, stream, tmp_mr);
  auto output =
    cudf::make_numeric_column(cudf::data_type(cudf::type_to_id<murmur_hash_value_type>()),
                              input.num_rows(),
                              cudf::mask_state::UNALLOCATED,
                              stream,
                              mr);
  auto output_view = output->mutable_view();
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
