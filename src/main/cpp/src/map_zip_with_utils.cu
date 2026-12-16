/*
 * Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
#include "map_zip_with_utils.hpp"
#include "nvtx_ranges.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/detail/labeling/label_segments.cuh>
#include <cudf/detail/row_operator/equality.cuh>
#include <cudf/lists/combine.hpp>
#include <cudf/lists/count_elements.hpp>
#include <cudf/lists/gather.hpp>
#include <cudf/lists/stream_compaction.hpp>
#include <cudf/structs/structs_column_view.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>
#include <cudf/utilities/type_checks.hpp>

#include <cuda/functional>
#include <cuda/memory_resource>
#include <cuda/stream>
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>

#include <cstdint>
#include <limits>
#include <stdexcept>

using namespace cudf;

namespace cudf_spark_jni {

namespace {

/**
 * Taken from CUDF at cpp/src/lists/utilities.cu
 * @brief Generate list labels for elements in the child column of the input lists column.
 *
 * @param input The input lists column
 * @param n_elements The number of elements in the child column of the input lists column
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned object
 * @return A column containing list labels corresponding to each element in the child column
 */
std::unique_ptr<column> generate_labels(
  lists_column_view const& input,
  size_type n_elements,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref())
{
  auto labels = make_numeric_column(
    data_type(type_to_id<size_type>()), n_elements, cudf::mask_state::UNALLOCATED, stream, mr);
  auto const labels_begin = labels->mutable_view().template begin<size_type>();
  cudf::detail::label_segments(input.offsets_begin(),
                               input.offsets_end(),
                               labels_begin,
                               labels_begin + n_elements,
                               stream,
                               cudf::get_current_device_resource_ref());
  return labels;
}

/**
 * @brief Compare every generated key/value pair and record the last matching
 *        value index for each key.
 *
 * Runs `total_compares` comparisons. Comparison `idx` compares the search_values
 * element `local_idx + d_values_offsets[row]` against key `k`, where
 * `k = d_key_index[idx]`, `local_idx = idx - d_values_sizes_offsets[k]`, and
 * `row = d_keys_labels[k]`. Matching indices are combined with atomicMax so the
 * largest (last) matching index wins.
 *
 * @tparam has_nested_columns compile-time optimization for primitive types; must
 *         match `cudf::has_nested_columns` of the compared columns
 */
template <bool has_nested_columns>
void find_key_matches(cuda::stream_ref stream,
                      cudf::detail::row::equality::two_table_comparator const& comparator,
                      bool const has_nulls,
                      size_type const total_compares,
                      size_type const* d_key_index,
                      size_type const* d_values_sizes_offsets,
                      size_type const* d_keys_labels,
                      size_type const* d_values_offsets,
                      size_type* d_results)
{
  auto const d_comp = comparator.equal_to<has_nested_columns>(cudf::nullate::DYNAMIC{has_nulls});
  thrust::for_each(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                   thrust::make_counting_iterator<size_type>(0),
                   thrust::make_counting_iterator<size_type>(total_compares),
                   [d_key_index,
                    d_values_sizes_offsets,
                    d_keys_labels,
                    d_values_offsets,
                    d_comp,
                    d_results] __device__(auto const idx) {
                     auto const k         = d_key_index[idx];
                     auto const local_idx = idx - d_values_sizes_offsets[k];
                     auto const row       = d_keys_labels[k];
                     auto const val_idx   = local_idx + d_values_offsets[row];
                     if (d_comp(static_cast<cudf::detail::row::lhs_index_type>(val_idx),
                                static_cast<cudf::detail::row::rhs_index_type>(k))) {
                       atomicMax(&d_results[k], local_idx);
                     }
                   });
}

/**
 * @brief Find the indices of search keys within their corresponding search value lists.
 *
 * This function performs a parallel search operation where each key from search_keys
 * is compared against all values in the corresponding search_values list. The algorithm
 * works by generating all possible key-value comparisons and then finding matches.
 * When multiple matches exist for the same key, the last match is returned (following
 * Spark's behavior where repeated keys use the last key/value in the output).
 *
 * This function takes two LISTS columns:
 * 1. a `search_keys` column (keys being searched *for*)
 * 2. a `search_space` column (the space being searched)
 *
 * `search_keys` is expected to contain unique keys within each list row, while
 * `search_space` may contain repeated keys; when it does, the index of the last
 * matching element is returned (via atomicMax).
 *
 * The function's output is a LISTS column, where each row[i] contains the list
 * indices of all matches between `search_keys[i]` and `search_space[i]`.
 * i.e.
 * For each row (i.e. list) in the search-space,
 * 1. If an element matches with an element in the search-keys,
 *    its list index is included in the output row.
 * 2. If there are repeated values in the search-space row,
 *    the last element's index is returned.
 * 3. If there are values that simply aren't in the search-space row,
 *    an out of bounds index is returned.
 *
 * For example, consider the following rows at index `i`:
 *
 * auto const ∅ = -OuB; // Out of Bounds index
 * search_keys[i]    == { B, C, D, Z};
 * search_space[i]   == { A, B, C, C, D, E, F };
 *
 *
 * results[i]        == { 1, 3, 4, ∅};
 *
 * The results column has as many (list) rows as search_keys or search_space.
 * Note that each result (list) row has as many indices as values in the search_keys row.
 *
 * @param search_keys Column containing lists of keys to search for
 * @param search_values Column containing lists of values to search through (i.e. search space)
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned object
 * @return A flat column containing the matching value index for each key in
 *         `search_keys`, or -std::numeric_limits<size_type>::max() if no match
 *         is found (guaranteed out-of-bounds for cudf::lists::segmented_gather,
 *         unlike -1 which references the last element)
 *
 * @note Both input list columns must have the same number of rows
 */
std::unique_ptr<column> indices_of(
  lists_column_view const& search_keys,    // Column containing lists of keys to search for
  lists_column_view const& search_values,  // Column containing lists of values to search through
  cuda::stream_ref stream = cudf::get_default_stream(),  // CUDA stream for asynchronous execution
  cuda::mr::device_resource_ref mr =
    cudf::get_current_device_resource_ref())  // Memory resource for allocations
{
  /*
  * Example using two list columns and indexing
  *
  * search_keys     | search_values
  * [1, 2, 3]       | [10, 2, 3]
  * [4, 5]          | [4, 14, 5, 16]
  * [6, 7, 8, 9]    | [6, 8]

  * search_keys child:      1, 2, 3, 4,  5,  6, 7, 8, 9
  * search_values child:   10, 2, 3, 4, 14, 16, 6, 8
  *
  *
  * keys_labels:                     0, 0, 0, 1, 1, 2, 2, 2, 2
  * search_key_to_num_search_values: 3, 3, 3, 4, 4, 2, 2, 2, 2
  * values_sizes_offsets:         0, 3, 6, 9, 13, 17, 19, 21, 23, 25
  * key_index:   0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8
  *
  * total_compares_per_row:       9, 8, 8   (keys_sizes[row] * values_sizes[row])
  * total_compares:              25
  *
  * For comparison idx: k = key_index[idx], local_idx = idx - values_sizes_offsets[k],
  * row = keys_labels[k], and the compared search_values element is
  * local_idx + search_values.offsets_begin()[row].
  *
  */
  JNI_EXPECTS(search_keys.size() == search_values.size(),
              "Number of search keys lists must match search values lists.");

  // Get the number of lists (rows) in the input columns
  auto const num_lists = search_values.size();

  // Extract the child columns containing the actual key and value data
  auto const all_keys   = search_keys.child();
  auto const num_keys   = all_keys.size();
  auto const all_values = search_values.child();

  if (num_keys == 0) {
    return make_numeric_column(
      data_type(type_to_id<size_type>()), 0, cudf::mask_state::UNALLOCATED, stream, mr);
  }

  // Calculate the number of elements in each list for both keys and values
  auto const values_sizes =
    cudf::lists::count_elements(search_values, stream, cudf::get_current_device_resource_ref());
  auto const values_nulls =
    cudf::is_null(*values_sizes, stream, cudf::get_current_device_resource_ref());
  auto const keys_sizes =
    cudf::lists::count_elements(search_keys, stream, cudf::get_current_device_resource_ref());
  auto const keys_nulls =
    cudf::is_null(*keys_sizes, stream, cudf::get_current_device_resource_ref());
  // Calculate the total number of comparisons needed across all rows
  // For each list row in search_keys, we need: number_of_keys * number_of_values comparisons
  // The product is computed in 64 bits to avoid 32-bit overflow before the bounds check.
  // This is done before allocating offsets/key_index so that an oversized input fails
  // here instead of overflowing the 32-bit exclusive_scan below, and so that the
  // empty-comparison path skips the remaining allocations entirely.
  auto total_compares_per_row = thrust::make_transform_iterator(
    thrust::make_counting_iterator(0),
    cuda::proclaim_return_type<int64_t>(
      [keys_sizes   = keys_sizes->view().begin<size_type>(),
       values_sizes = values_sizes->view().begin<size_type>(),
       keys_nulls   = keys_nulls->view().begin<bool>(),
       values_nulls = values_nulls->view().begin<bool>()] __device__(auto const row) {
        if (keys_nulls[row] || values_nulls[row]) { return int64_t{0}; }
        return static_cast<int64_t>(keys_sizes[row]) * static_cast<int64_t>(values_sizes[row]);
      }));
  // Sum up all comparisons across all rows
  auto const total_compares_64 =
    thrust::reduce(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                   total_compares_per_row,
                   total_compares_per_row + num_lists,
                   int64_t{0});
  JNI_EXPECTS(total_compares_64 <= std::numeric_limits<size_type>::max(),
              "Input Maps are too large to process",
              std::overflow_error);
  auto const total_compares = static_cast<size_type>(total_compares_64);

  // Results are pre-filled with an out-of-bounds index; any valid match
  // index is >= 0 so atomicMax keeps the last (largest) matching index.
  auto results = make_numeric_column(
    data_type(type_to_id<size_type>()), num_keys, cudf::mask_state::UNALLOCATED, stream, mr);
  thrust::fill(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
               results->mutable_view().template begin<size_type>(),
               results->mutable_view().template end<size_type>(),
               -std::numeric_limits<size_type>::max());
  if (total_compares == 0) { return results; }

  // Generate labels to map each key back to its corresponding row index
  // This helps us know which list-row each key belongs to
  auto const keys_labels = generate_labels(search_keys, num_keys, stream);

  // For each key, get the size of the associated values list
  // This tells us how many values we need to compare against for each key
  auto search_key_to_num_search_values = thrust::make_transform_iterator(
    thrust::make_counting_iterator(0),
    cuda::proclaim_return_type<size_type>([values_sizes = values_sizes->view().begin<size_type>(),
                                           keys_labels  = keys_labels->view().begin<size_type>(),
                                           keys_nulls   = keys_nulls->view().begin<bool>(),
                                           values_nulls = values_nulls->view().begin<bool>(),
                                           num_keys] __device__(auto const idx) {
      if (idx >= num_keys) { return size_type{0}; }
      auto const keys_label = keys_labels[idx];
      if (keys_nulls[keys_label] || values_nulls[keys_label]) { return size_type{0}; }
      return values_sizes[keys_label];
    }));

  JNI_EXPECTS(num_keys < std::numeric_limits<size_type>::max(),
              "Input Maps are too large to process",
              std::overflow_error);

  // Calculate cumulative offsets for the associated list sizes
  // This gives us the starting position for each key's value comparisons
  auto values_sizes_offsets   = make_numeric_column(data_type(type_to_id<size_type>()),
                                                  num_keys + 1,
                                                  cudf::mask_state::UNALLOCATED,
                                                  stream,
                                                  cudf::get_current_device_resource_ref());
  auto d_values_sizes_offsets = values_sizes_offsets->mutable_view().template data<size_type>();
  thrust::exclusive_scan(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                         search_key_to_num_search_values,
                         search_key_to_num_search_values + num_keys + 1,
                         d_values_sizes_offsets);

  // Create an array that maps each comparison to its corresponding key
  // This tells us which key we're comparing in each comparison operation.
  auto key_index   = make_numeric_column(data_type(type_to_id<size_type>()),
                                       total_compares,
                                       cudf::mask_state::UNALLOCATED,
                                       stream,
                                       cudf::get_current_device_resource_ref());
  auto d_key_index = key_index->mutable_view().template data<size_type>();

  // Use label_segments to expand the key indices based on the list size offsets
  cudf::detail::label_segments(values_sizes_offsets->view().begin<size_type>(),
                               values_sizes_offsets->view().end<size_type>(),
                               d_key_index,
                               d_key_index + total_compares,
                               stream,
                               cudf::get_current_device_resource_ref());

  // Use row comparator to allow nested/NULL/NaN comparisons
  auto const keys_tview   = cudf::table_view{{all_keys}};
  auto const values_tview = cudf::table_view{{all_values}};
  auto const has_nulls    = has_nested_nulls(values_tview) || has_nested_nulls(keys_tview);
  auto const comparator   = cudf::detail::row::equality::two_table_comparator(
    values_tview, keys_tview, stream, cudf::get_current_device_resource_ref());

  // Perform the actual key-value comparisons
  // For each comparison: if key == value, record the value index; otherwise leave the
  // out-of-bounds index that was filled in above
  if (cudf::has_nested_columns(values_tview) || cudf::has_nested_columns(keys_tview)) {
    find_key_matches<true>(stream,
                           comparator,
                           has_nulls,
                           total_compares,
                           d_key_index,
                           d_values_sizes_offsets,
                           keys_labels->view().begin<size_type>(),
                           search_values.offsets_begin(),
                           results->mutable_view().template begin<size_type>());
  } else {
    find_key_matches<false>(stream,
                            comparator,
                            has_nulls,
                            total_compares,
                            d_key_index,
                            d_values_sizes_offsets,
                            keys_labels->view().begin<size_type>(),
                            search_values.offsets_begin(),
                            results->mutable_view().template begin<size_type>());
  }
  return results;
}

/**
 * @brief Return the `idx`-th child of a struct column view, avoiding the
 *        popcount/stream synchronization inside `get_sliced_child` when the
 *        struct view already covers the entire unsliced child.
 */
column_view get_struct_child(column_view const& struct_col, size_type idx, cuda::stream_ref stream)
{
  auto const child = struct_col.child(idx);
  if (struct_col.offset() == 0 && struct_col.size() == child.size() && child.offset() == 0) {
    return child;
  }
  return cudf::structs_column_view(struct_col).get_sliced_child(idx, stream);
}
}  // namespace

std::unique_ptr<cudf::column> map_zip(
  cudf::lists_column_view const& col1,  // First map column containing key-value pairs
  cudf::lists_column_view const& col2,  // Second map column containing key-value pairs
  cuda::stream_ref stream,              // CUDA stream for asynchronous execution
  cuda::mr::device_resource_ref mr)     // Memory resource for allocations
{
  SRJ_FUNC_RANGE();
  JNI_EXPECTS(col1.child().type().id() == cudf::type_id::STRUCT,
              "col1 must have exactly 1 child (STRUCT) column.");
  JNI_EXPECTS(col1.child().num_children() == 2,
              "col1 key-value struct must have exactly 2 children.");
  JNI_EXPECTS(col2.child().type().id() == cudf::type_id::STRUCT,
              "col2 must have exactly 1 child (STRUCT) column.");
  JNI_EXPECTS(col2.child().num_children() == 2,
              "col2 key-value struct must have exactly 2 children.");
  JNI_EXPECTS(col1.size() == col2.size(), "Input columns must have the same number of rows.");
  JNI_EXPECTS(cudf::have_same_types(col1.child().child(0), col2.child().child(0)),
              "Input map columns must have the same key type.");

  if (col1.is_empty()) {
    std::vector<std::unique_ptr<column>> value_pair_children;
    value_pair_children.push_back(cudf::empty_like(col1.child().child(1)));
    value_pair_children.push_back(cudf::empty_like(col2.child().child(1)));
    auto value_pair =
      make_structs_column(0,
                          std::move(value_pair_children),
                          0,
                          cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, mr),
                          stream,
                          mr);
    std::vector<std::unique_ptr<column>> map_structs_children;
    map_structs_children.push_back(cudf::empty_like(col1.child().child(0)));
    map_structs_children.push_back(std::move(value_pair));
    auto map_structs =
      make_structs_column(0,
                          std::move(map_structs_children),
                          0,
                          cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, mr),
                          stream,
                          mr);
    return make_lists_column(0,
                             cudf::make_empty_column(data_type{type_to_id<size_type>()}),
                             std::move(map_structs),
                             0,
                             cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, mr));
  }

  // Extract keys and values from the first map column (col1)
  // Create a column view that represents the keys and values part of col1
  auto const map1_keys   = column_view{data_type{type_id::LIST},
                                     col1.size(),
                                     nullptr,
                                     col1.null_mask(),
                                     col1.null_count(),
                                     col1.offset(),
                                       {col1.offsets(), get_struct_child(col1.child(), 0, stream)}};
  auto const map1_values = column_view{data_type{type_id::LIST},
                                       col1.size(),
                                       nullptr,
                                       col1.null_mask(),
                                       col1.null_count(),
                                       col1.offset(),
                                       {col1.offsets(), get_struct_child(col1.child(), 1, stream)}};

  // Extract keys and values from the second map column (col2)
  // Create a column view that represents the keys and values part of col2
  auto const map2_keys   = column_view{data_type{type_id::LIST},
                                     col2.size(),
                                     nullptr,
                                     col2.null_mask(),
                                     col2.null_count(),
                                     col2.offset(),
                                       {col2.offsets(), get_struct_child(col2.child(), 0, stream)}};
  auto const map2_values = column_view{data_type{type_id::LIST},
                                       col2.size(),
                                       nullptr,
                                       col2.null_mask(),
                                       col2.null_count(),
                                       col2.offset(),
                                       {col2.offsets(), get_struct_child(col2.child(), 1, stream)}};

  // Find the union of all unique keys from both maps, keeping the first
  // occurrence so the output preserves map1 keys followed by map2-only keys.
  // Although <cudf/lists/stream_compaction.hpp> does not guarantee intra-list
  // element order in its public contract, cudf::lists::distinct currently
  // delegates to cudf::detail::stable_distinct, preserving KEEP_FIRST order
  // (guarded by DeterministicOrderRepeatedCallsTest).
  auto const concat_keys =
    cudf::lists::concatenate_rows(cudf::table_view{{map1_keys, map2_keys}},
                                  cudf::lists::concatenate_null_policy::NULLIFY_OUTPUT_ROW,
                                  stream,
                                  cudf::get_current_device_resource_ref());
  auto search_keys            = cudf::lists::distinct(cudf::lists_column_view{concat_keys->view()},
                                           cudf::null_equality::EQUAL,
                                           cudf::nan_equality::ALL_EQUAL,
                                           cudf::duplicate_keep_option::KEEP_FIRST,
                                           stream,
                                           mr);
  auto const search_keys_list = cudf::lists_column_view(*search_keys);

  // Find the indices of each key in the first map
  // This tells us where each key appears in the first map, or if it doesn't exist
  auto map1_indices = indices_of(search_keys_list, cudf::lists_column_view(map1_keys), stream);
  auto map2_indices = indices_of(search_keys_list, cudf::lists_column_view(map2_keys), stream);

  // Wrap the per-key indices in zero-copy list views sharing the search_keys offsets;
  // each output row has one index per union key in that row.
  auto const map1_indices_list = column_view{data_type{type_id::LIST},
                                             search_keys_list.size(),
                                             nullptr,
                                             nullptr,
                                             0,
                                             0,
                                             {search_keys_list.offsets(), map1_indices->view()}};
  auto const map2_indices_list = column_view{data_type{type_id::LIST},
                                             search_keys_list.size(),
                                             nullptr,
                                             nullptr,
                                             0,
                                             0,
                                             {search_keys_list.offsets(), map2_indices->view()}};

  // Gather the values from map1 and map2 using the calculated indices
  // This extracts the values corresponding to each key in the union
  auto map1_values_list_gather =
    cudf::lists::segmented_gather(cudf::lists_column_view(map1_values),
                                  cudf::lists_column_view(map1_indices_list),
                                  cudf::out_of_bounds_policy::NULLIFY,
                                  stream,
                                  mr);

  auto map2_values_list_gather =
    cudf::lists::segmented_gather(cudf::lists_column_view(map2_values),
                                  cudf::lists_column_view(map2_indices_list),
                                  cudf::out_of_bounds_policy::NULLIFY,
                                  stream,
                                  mr);

  auto const search_keys_size       = search_keys_list.size();
  auto const num_zipped_elements    = search_keys_list.child().size();
  auto const search_keys_null_count = search_keys->null_count();

  // Move the gathered value children and the search_keys offsets/child out of their
  // parent columns to assemble the result without deep copies. The gathered lists
  // share the search_keys row lengths, so the search_keys offsets describe them.
  auto map1_gathered        = map1_values_list_gather->release();
  auto map2_gathered        = map2_values_list_gather->release();
  auto search_keys_contents = search_keys->release();

  std::vector<std::unique_ptr<column>> value_pair_children;
  value_pair_children.push_back(
    std::move(map1_gathered.children[cudf::lists_column_view::child_column_index]));
  value_pair_children.push_back(
    std::move(map2_gathered.children[cudf::lists_column_view::child_column_index]));

  auto value_pair =
    make_structs_column(num_zipped_elements,
                        std::move(value_pair_children),
                        0,
                        cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, mr),
                        stream,
                        mr);
  std::vector<std::unique_ptr<column>> map_structs_children;
  map_structs_children.push_back(
    std::move(search_keys_contents.children[cudf::lists_column_view::child_column_index]));
  map_structs_children.push_back(std::move(value_pair));

  auto map_structs =
    make_structs_column(num_zipped_elements,
                        std::move(map_structs_children),
                        0,
                        cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, mr),
                        stream,
                        mr);
  // concat_keys used NULLIFY_OUTPUT_ROW and lists::distinct copied that exact
  // bitmask, so the result row validity is exactly the search_keys null mask.
  auto result_mask = search_keys_contents.null_mask != nullptr
                       ? std::move(*search_keys_contents.null_mask)
                       : cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, mr);
  return make_lists_column(
    search_keys_size,
    std::move(search_keys_contents.children[cudf::lists_column_view::offsets_column_index]),
    std::move(map_structs),
    search_keys_null_count,
    std::move(result_mask));
}

}  // namespace cudf_spark_jni
