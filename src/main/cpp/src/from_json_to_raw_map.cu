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

#include "cuda_memcpy.hpp"
#include "definitions.hpp"
#include "dto_java.cuh"
#include "from_json_to_raw_map_debug.cuh"
#include "ftos_converter.cuh"
#include "json_parser.cuh"
#include "json_utils.hpp"
#include "nvtx_ranges.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/detail/valid_if.cuh>
#include <cudf/io/detail/json.hpp>
#include <cudf/io/detail/tokenize_json.hpp>
#include <cudf/strings/detail/strings_children.cuh>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_select.cuh>
#include <cuda/atomic>
#include <cuda/buffer>
#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/memory_resource>
#include <cuda/std/functional>
#include <cuda/std/limits>
#include <cuda/std/utility>
#include <cuda/stream>
#include <thrust/binary_search.h>
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/permutation_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/transform.h>
#include <thrust/uninitialized_fill.h>

namespace cudf_spark_jni {

using namespace cudf::io::json;

namespace {

template <typename InputIterator,
          typename StencilIterator,
          typename OutputIterator,
          typename Predicate>
OutputIterator copy_if(InputIterator begin,
                       InputIterator end,
                       StencilIterator stencil,
                       OutputIterator result,
                       Predicate predicate,
                       cuda::stream_ref stream)
{
  auto const num_items = cuda::std::distance(begin, end);

  auto num_selected =
    cudf::detail::device_scalar<cuda::std::size_t>(stream, cudf::get_current_device_resource_ref());

  auto temp_storage_bytes = std::size_t{0};
  JNI_CUDA_TRY(cub::DeviceSelect::FlaggedIf(nullptr,
                                            temp_storage_bytes,
                                            begin,
                                            stencil,
                                            result,
                                            num_selected.data(),
                                            num_items,
                                            predicate,
                                            stream.get()));

  auto d_temp_storage =
    rmm::device_buffer(temp_storage_bytes, stream, cudf::get_current_device_resource_ref());

  JNI_CUDA_TRY(cub::DeviceSelect::FlaggedIf(d_temp_storage.data(),
                                            temp_storage_bytes,
                                            begin,
                                            stencil,
                                            result,
                                            num_selected.data(),
                                            num_items,
                                            predicate,
                                            stream.get()));

  return result + num_selected.value(stream);
}

template <typename Predicate, typename InputIterator, typename OutputIterator>
OutputIterator copy_if(InputIterator begin,
                       InputIterator end,
                       OutputIterator output,
                       Predicate predicate,
                       cuda::stream_ref stream)
{
  auto const num_items = cuda::std::distance(begin, end);

  // Device scalar to store the number of selected elements
  auto num_selected =
    cudf::detail::device_scalar<cuda::std::size_t>(stream, cudf::get_current_device_resource_ref());

  // First call to get temporary storage size
  size_t temp_storage_bytes = 0;
  JNI_CUDA_TRY(cub::DeviceSelect::If(nullptr,
                                     temp_storage_bytes,
                                     begin,
                                     output,
                                     num_selected.data(),
                                     num_items,
                                     predicate,
                                     stream.get()));

  // Allocate temporary storage
  rmm::device_buffer d_temp_storage(
    temp_storage_bytes, stream, cudf::get_current_device_resource_ref());

  // Run copy_if
  JNI_CUDA_TRY(cub::DeviceSelect::If(d_temp_storage.data(),
                                     temp_storage_bytes,
                                     begin,
                                     output,
                                     num_selected.data(),
                                     num_items,
                                     predicate,
                                     stream.get()));

  // Copy number of selected elements back to host via pinned memory
  return output + num_selected.value(stream);
}

// Build a zero-row `List<Struct<String, V>>` from an already-constructed empty value child. The
// value-child type selects the map flavor: an empty `STRING` gives `make_empty_map`'s output, an
// empty `List<String>` gives `make_empty_map_array`'s.
std::unique_ptr<cudf::column> make_empty_map_from_value(std::unique_ptr<cudf::column> value_child,
                                                        cuda::stream_ref stream,
                                                        cuda::mr::device_resource_ref mr)
{
  JNI_EXPECTS(value_child->size() == 0, "value_child must be an empty column.");
  auto keys = cudf::make_empty_column(cudf::data_type{cudf::type_id::STRING});
  std::vector<std::unique_ptr<cudf::column>> out_keys_vals;
  out_keys_vals.emplace_back(std::move(keys));
  out_keys_vals.emplace_back(std::move(value_child));
  auto child   = cudf::make_structs_column(0,
                                         std::move(out_keys_vals),
                                         0,
                                         cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED),
                                         stream,
                                         mr);
  auto offsets = cudf::make_empty_column(cudf::data_type(cudf::type_id::INT32));
  return cudf::make_lists_column(0,
                                 std::move(offsets),
                                 std::move(child),
                                 0,
                                 cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
}

std::unique_ptr<cudf::column> make_empty_map(cuda::stream_ref stream,
                                             cuda::mr::device_resource_ref mr)
{
  return make_empty_map_from_value(
    cudf::make_empty_column(cudf::data_type{cudf::type_id::STRING}), stream, mr);
}

// Concatenate all input strings into one string, appending to each input string a delimiter
// character that does not occur in the input column.
std::tuple<cuda::device_buffer<char>, char, std::unique_ptr<cudf::column>> unify_json_strings(
  cudf::strings_column_view const& input, cuda::stream_ref stream)
{
  auto const default_mr = cudf::get_current_device_resource_ref();
  auto [concatenated_buff, delimiter, should_be_nullified] =
    concat_json(input, /*nullify_invalid_rows*/ true, stream, default_mr);

  if (concatenated_buff->size() == 0) {
    return {
      cuda::device_buffer<char>{stream, default_mr}, delimiter, std::move(should_be_nullified)};
  }

  // Append the delimiter to the end of the concatenated buffer.
  // This is to fix a bug when the last string is invalid
  // (https://github.com/nvidia/cudf/issues/16999).
  // The bug was fixed in libcudf's JSON reader by the same way like this.
  auto unified_buff =
    cuda::device_buffer<char>(stream, default_mr, concatenated_buff->size() + 1, cuda::no_init);
  // Device-to-device: no host endpoint, so there is nothing for sync_on_throw to drain.
  JNI_CUDA_TRY(memcpy_async(
    unified_buff.data(), concatenated_buff->data(), concatenated_buff->size(), stream));
  JNI_CUDA_TRY(cudaMemsetAsync(unified_buff.data() + concatenated_buff->size(),
                               static_cast<unsigned char>(delimiter),
                               1,
                               stream.get()));

  return {std::move(unified_buff), delimiter, std::move(should_be_nullified)};
}

// Check if a token is a JSON node.
struct is_node {
  __host__ __device__ bool operator()(PdaTokenT token) const
  {
    switch (token) {
      case token_t::StructBegin:
      case token_t::ListBegin:
      case token_t::StringBegin:
      case token_t::ValueBegin:
      case token_t::FieldNameBegin:
      case token_t::ErrorBegin: return true;
      default: return false;
    };
  }
};

// Whether the token pops from the parent node stack.
__device__ inline bool does_token_pop(PdaTokenT const token)
{
  switch (token) {
    case token_t::StructMemberEnd:
    case token_t::StructEnd:
    case token_t::ListEnd: return true;
    default: return false;
  };
}

// Whether the token pushes onto the parent node stack.
__device__ inline bool does_token_push(PdaTokenT const token)
{
  switch (token) {
    case token_t::FieldNameBegin:
    case token_t::StructBegin:
    case token_t::ListBegin: return true;
    default: return false;
  };
}

// The largest level an int8 `TreeDepthT` slot holds unambiguously. Levels above it wrap
// modulo 256, but 128..255 land in distinct negative slots the level sort still separates;
// the first real collision is level 256, which reads back as 0 (a shallow level).
// `compute_node_levels` raises its out-of-range flag exactly when a level passes this bound.
constexpr cudf::size_type max_stored_level{255};

// Guards the int32->TreeDepthT (int8_t) narrowing of the exclusive-scan output: a level past
// `max_stored_level` (or negative, which a legal token stream never produces) raises the flag.
// The wrapped value is still stored, so the caller can switch to a raw int32 recompute instead
// of failing: `compute_parent_node_ids` re-keys the sibling fold on the raw levels. The check
// runs on the raw token level only: the list-nested-range weights (+/-256 offsets) are a
// separate mechanism and never pass through here. Sticky one-way device int -- racing scan
// workers store through a relaxed atomic_ref; read back once.
struct checked_token_level_output {
  int32_t* depth_out_of_range;

  __device__ TreeDepthT operator()(cudf::size_type level) const
  {
    if (level < 0 || level > max_stored_level) {
      cuda::atomic_ref<int32_t, cuda::thread_scope_device> flag{*depth_out_of_range};
      flag.store(1, cuda::std::memory_order_relaxed);
    }
    return static_cast<TreeDepthT>(level);
  }
};

// Sums the token stream's push/pop deltas into each token's nesting level, storing the
// narrowing int32->TreeDepthT result through `checked_token_level_output` so an out-of-range
// level raises `depth_out_of_range` instead of wrapping silently.
rmm::device_uvector<TreeDepthT> compute_node_levels(std::size_t num_nodes,
                                                    cudf::device_span<PdaTokenT const> tokens,
                                                    cuda::stream_ref stream,
                                                    int32_t* depth_out_of_range)
{
  auto token_levels = rmm::device_uvector<TreeDepthT>(tokens.size(), stream);

  auto const push_pop_it =
    thrust::make_transform_iterator(tokens.begin(),
                                    cuda::proclaim_return_type<cudf::size_type>(
                                      [] __device__(PdaTokenT const token) -> cudf::size_type {
                                        return does_token_push(token) - does_token_pop(token);
                                      }));
  // Every produced level passes through the check; a level the int8 buffer cannot hold
  // unambiguously raises the flag, and `compute_parent_node_ids` then recomputes the raw
  // int32 levels and keys the sibling fold on those instead of trusting the wrapped tree.
  auto const checked_level_output_it = cuda::make_transform_output_iterator(
    token_levels.begin(), checked_token_level_output{depth_out_of_range});
  thrust::exclusive_scan(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                         push_pop_it,
                         push_pop_it + tokens.size(),
                         checked_level_output_it);

  auto node_levels    = rmm::device_uvector<TreeDepthT>(num_nodes, stream);
  auto const copy_end = copy_if(token_levels.begin(),
                                token_levels.end(),
                                tokens.begin(),
                                node_levels.begin(),
                                is_node{},
                                stream);
  JNI_EXPECTS(cuda::std::distance(node_levels.begin(), copy_end) == static_cast<int64_t>(num_nodes),
              "Node level count mismatch.");

  if (debug_from_json) { print_debug(node_levels, "Node levels", ", ", stream); }
  return node_levels;
}

// Compute the map from nodes to their indices in the list of all tokens.
rmm::device_uvector<NodeIndexT> compute_node_to_token_index_map(
  std::size_t num_nodes, cudf::device_span<PdaTokenT const> tokens, cuda::stream_ref stream)
{
  auto node_token_ids   = rmm::device_uvector<NodeIndexT>(num_nodes, stream);
  auto const node_id_it = thrust::counting_iterator<NodeIndexT>(0);
  auto const copy_end   = copy_if(node_id_it,
                                node_id_it + tokens.size(),
                                tokens.begin(),
                                node_token_ids.begin(),
                                is_node{},
                                stream);
  JNI_EXPECTS(
    cuda::std::distance(node_token_ids.begin(), copy_end) == static_cast<int64_t>(num_nodes),
    "Invalid computation for node-to-token-index map.");

  if (debug_from_json) { print_map_debug(node_token_ids, "Node-to-token-index map", stream); }
  return node_token_ids;
}

// This is copied from cudf's `json_tree.cu`.
template <typename KeyType, typename IndexType = cudf::size_type>
std::pair<rmm::device_uvector<KeyType>, rmm::device_uvector<IndexType>> stable_sorted_key_order(
  cudf::device_span<KeyType const> keys, cuda::stream_ref stream)
{
  // Buffers used for storing intermediate results during sorting.
  rmm::device_uvector<KeyType> keys_buffer1(keys.size(), stream);
  rmm::device_uvector<KeyType> keys_buffer2(keys.size(), stream);
  rmm::device_uvector<IndexType> order_buffer1(keys.size(), stream);
  rmm::device_uvector<IndexType> order_buffer2(keys.size(), stream);
  cub::DoubleBuffer<KeyType> keys_buffer(keys_buffer1.data(), keys_buffer2.data());
  cub::DoubleBuffer<IndexType> order_buffer(order_buffer1.data(), order_buffer2.data());

  thrust::copy(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
               keys.begin(),
               keys.end(),
               keys_buffer1.begin());
  thrust::sequence(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                   order_buffer1.begin(),
                   order_buffer1.end());

  size_t temp_storage_bytes = 0;
  cub::DeviceRadixSort::SortPairs(
    nullptr, temp_storage_bytes, keys_buffer, order_buffer, keys.size());
  rmm::device_buffer d_temp_storage(temp_storage_bytes, stream);
  cub::DeviceRadixSort::SortPairs(d_temp_storage.data(),
                                  temp_storage_bytes,
                                  keys_buffer,
                                  order_buffer,
                                  keys.size(),
                                  0,
                                  sizeof(KeyType) * 8,
                                  stream.get());

  return std::pair{keys_buffer.Current() == keys_buffer1.data() ? std::move(keys_buffer1)
                                                                : std::move(keys_buffer2),
                   order_buffer.Current() == order_buffer1.data() ? std::move(order_buffer1)
                                                                  : std::move(order_buffer2)};
}

// This is copied from cudf's `json_tree.cu`.
//
// `LevelT` is the level type the sibling fold keys on: the narrowed `TreeDepthT` on the common
// path, `cudf::size_type` on the rare out-of-range path, where only the wide levels separate
// every sibling group exactly (see `compute_parent_node_ids`).
template <typename LevelT = TreeDepthT>
void propagate_parent_to_siblings(cudf::device_span<LevelT const> node_levels,
                                  cudf::device_span<NodeIndexT> parent_node_ids,
                                  cuda::stream_ref stream)
{
  auto const [sorted_node_levels, sorted_order] = stable_sorted_key_order(node_levels, stream);

  // Instead of gather, using permutation_iterator, which is ~17% faster.
  thrust::inclusive_scan_by_key(
    rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
    sorted_node_levels.begin(),
    sorted_node_levels.end(),
    thrust::make_permutation_iterator(parent_node_ids.begin(), sorted_order.begin()),
    thrust::make_permutation_iterator(parent_node_ids.begin(), sorted_order.begin()),
    cuda::std::equal_to<LevelT>{},
    cuda::maximum<NodeIndexT>{});
}

// This is copied from cudf's `json_tree.cu`.
//
// On the rare path where a token level exceeded the int8 `TreeDepthT` range (the checked scan
// raised `depth_out_of_range`), the stored levels wrap and the narrowed fold above would
// corrupt the parent map. The raw int32 levels are recomputed here (their exclusive scan is the
// same one `compute_node_levels` already ran, minus the narrowing write) and the sibling fold
// keys on them instead, so the returned parent map stays exact for any input the tokenizer
// accepts. The flag read and the node-level count readback in `compute_node_levels` are the
// synchronizations on the narrow path; the fold itself reads only device buffers and needs no
// readback of its own.
rmm::device_uvector<NodeIndexT> compute_parent_node_ids(
  cudf::device_span<PdaTokenT const> tokens,
  cudf::device_span<NodeIndexT const> node_token_ids,
  cuda::stream_ref stream)
{
  auto const first_childs_parent_token_id =
    cuda::proclaim_return_type<NodeIndexT>([tokens] __device__(auto i) -> NodeIndexT {
      if (i <= 0) { return -1; }
      if (tokens[i - 1] == token_t::StructBegin || tokens[i - 1] == token_t::ListBegin) {
        return i - 1;
      } else if (tokens[i - 1] == token_t::FieldNameEnd) {
        return i - 2;
      } else if (tokens[i - 1] == token_t::StructMemberBegin &&
                 (tokens[i - 2] == token_t::StructBegin || tokens[i - 2] == token_t::ListBegin)) {
        return i - 2;
      } else {
        return -1;
      }
    });

  auto const num_nodes = node_token_ids.size();
  auto parent_node_ids = rmm::device_uvector<NodeIndexT>(num_nodes, stream);
  thrust::transform(
    rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
    node_token_ids.begin(),
    node_token_ids.end(),
    parent_node_ids.begin(),
    cuda::proclaim_return_type<NodeIndexT>(
      [node_ids_gpu = node_token_ids.begin(), num_nodes, first_childs_parent_token_id] __device__(
        NodeIndexT const tid) -> NodeIndexT {
        auto const pid = first_childs_parent_token_id(tid);
        return pid < 0
                 ? cudf::io::json::parent_node_sentinel
                 : thrust::lower_bound(thrust::seq, node_ids_gpu, node_ids_gpu + num_nodes, pid) -
                     node_ids_gpu;
      }));

  // Propagate parent node to siblings from first sibling - inplace. On the rare
  // out-of-range path the narrowed levels are untrustworthy, so recompute the raw int32
  // levels and key the fold on those (see the comment above the function).
  auto depth_out_of_range =
    rmm::device_scalar<int32_t>(stream, cudf::get_current_device_resource_ref());
  depth_out_of_range.set_value_to_zero_async(stream);
  auto const node_levels =
    compute_node_levels(num_nodes, tokens, stream, depth_out_of_range.data());
  if (depth_out_of_range.value(stream) != 0) {
    auto raw_token_levels = rmm::device_uvector<cudf::size_type>(tokens.size(), stream);
    auto const push_pop_it =
      thrust::make_transform_iterator(tokens.begin(),
                                      cuda::proclaim_return_type<cudf::size_type>(
                                        [] __device__(PdaTokenT const token) -> cudf::size_type {
                                          return does_token_push(token) - does_token_pop(token);
                                        }));
    thrust::exclusive_scan(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                           push_pop_it,
                           push_pop_it + tokens.size(),
                           raw_token_levels.begin());
    auto raw_node_levels = rmm::device_uvector<cudf::size_type>(num_nodes, stream);
    // Count not rechecked: `compute_node_levels` already asserted the same `is_node` count on
    // this token span.
    copy_if(raw_token_levels.begin(),
            raw_token_levels.end(),
            tokens.begin(),
            raw_node_levels.begin(),
            is_node{},
            stream);
    propagate_parent_to_siblings<cudf::size_type>(raw_node_levels, parent_node_ids, stream);
  } else {
    // Explicit level type: a `device_uvector` argument cannot deduce `LevelT` from the
    // `device_span` parameter.
    propagate_parent_to_siblings<TreeDepthT>(node_levels, parent_node_ids, stream);
  }

  if (debug_from_json) { print_debug(parent_node_ids, "Parent node ids", ", ", stream); }
  return parent_node_ids;
}

// Node classification for the key/value/element extraction passes; stored in device arrays and the
// element flag, int8_t-backed to keep the arrays compact. `extract_keys_or_values` selects the
// nodes of a given kind (key, value, or a direct element of a value array).
enum class node_kind : int8_t { none = 0, key = 1, value = 2, element = 3 };

// Predicates over `node_kind` so the classification passes read as intent, not magic comparisons.
__device__ inline bool is_key_node(node_kind const k) { return k == node_kind::key; }
__device__ inline bool is_value_node(node_kind const k) { return k == node_kind::value; }
__device__ inline bool is_element_node(node_kind const k) { return k == node_kind::element; }

// How the materializer emits a selected node. Anything but `verbatim` re-renders to match Spark's
// `from_json` StringType conversion.
enum class token_category : int8_t {
  verbatim = 0,     // bytes already match (escape-free string/key, canonical int, bool)
  string_unescape,  // string or key containing a backslash: JSON-unescape
  int_strip,        // integer with leading zeros or -0: textual strip
  float_norm,       // float: parse and re-render via Java `Double.toString` semantics
  nonnumeric,       // NaN/Infinity spelling: fixed quoted canonical form
  rejected,         // number past the parser's digit cap: renders 0 bytes and nullifies its row
  nested,           // object/array value or element: compact re-render from tokens
  null_value        // JSON `null` value in the string map: SQL NULL (empty span)
};

// Per-token nesting weights for the nested-range balance scan. The magnitudes differ (list
// weight 256, struct weight 1) so a list close cannot cancel a struct open; on a balanced
// subtree the running sum is nonnegative inside the subtree and returns to exactly zero at the
// matching close, which is what `matching_close_index` relies on -- no depth bound involved.
constexpr int32_t struct_nesting_weight{1};
constexpr int32_t list_nesting_weight{1 << 8};

// Check for each node if it is a key or a value field.
rmm::device_uvector<node_kind> check_key_or_value_nodes(
  cudf::device_span<NodeIndexT const> parent_node_ids, cuda::stream_ref stream)
{
  auto key_or_value       = rmm::device_uvector<node_kind>(parent_node_ids.size(), stream);
  auto const transform_it = thrust::counting_iterator<int>(0);
  thrust::transform(
    rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
    transform_it,
    transform_it + parent_node_ids.size(),
    key_or_value.begin(),
    cuda::proclaim_return_type<node_kind>(
      [parent_ids = parent_node_ids.begin()] __device__(auto const node_id) -> node_kind {
        if (parent_ids[node_id] >= 0) {
          auto const grand_parent = parent_ids[parent_ids[node_id]];
          if (grand_parent < 0) {
            return node_kind::key;
          } else if (parent_ids[grand_parent] < 0) {
            return node_kind::value;
          }
        }

        return node_kind::none;
      }));

  if (debug_from_json) {
    print_debug(key_or_value, "Nodes are key/value (1==key, 2==value)", ", ", stream);
  }
  return key_or_value;
}

// The tokenize + tree-classify prelude shared by both raw-map variants. Owns every buffer it
// produces with the correct lifetimes: `preprocessed_input` is a span into the device memory held
// by `concat_buff_wrapper`, so the wrapper must outlive the span -- the struct keeps both, and
// both public functions keep the struct alive for the remainder of their bodies. The wrapper's
// move preserves the underlying device allocation (no realloc), so the span stays valid across the
// struct's move out of the helper.
struct tokenized_input {
  cudf::io::datasource::owning_buffer<cuda::device_buffer<char>> concat_buff_wrapper;
  cudf::device_span<char const> preprocessed_input;
  cuda::device_buffer<PdaTokenT> tokens;
  cuda::device_buffer<SymbolOffsetT> token_positions;
  std::unique_ptr<cudf::column> should_be_nullified;
  cudf::size_type num_nodes;
  rmm::device_uvector<NodeIndexT> node_token_ids;
  rmm::device_uvector<NodeIndexT> parent_node_ids;
  rmm::device_uvector<node_kind> is_key_or_value_node;
};

// Run the shared prelude: concatenate + optionally normalize the input, tokenize it, then build
// the node-to-token map, parent-node ids, and key/value classification. Both public functions call
// this and diverge only after it returns.
tokenized_input tokenize_and_classify(cudf::strings_column_view const& input,
                                      json_parse_options const& options,
                                      cuda::stream_ref stream)
{
  auto [concat_json_buff, delimiter, should_be_nullified] = unify_json_strings(input, stream);
  auto concat_buff_wrapper =
    cudf::io::datasource::owning_buffer<cuda::device_buffer<char>>(std::move(concat_json_buff));
  if (options.normalize_single_quotes) {
    cudf::io::json::detail::normalize_single_quotes(
      concat_buff_wrapper, delimiter, stream, cudf::get_current_device_resource_ref());
  }
  auto const preprocessed_input = cudf::device_span<char const>(
    reinterpret_cast<char const*>(concat_buff_wrapper.data()), concat_buff_wrapper.size());

  // Tokenize the input JSON strings.
  static_assert(sizeof(SymbolT) == sizeof(char),
                "Invalid internal data for nested json tokenizer.");
  auto [tokens, token_positions] = cudf::io::json::detail::get_token_stream(
    preprocessed_input,
    cudf::io::json_reader_options_builder{}
      .lines(true)
      .normalize_whitespace(false)  // don't need it
      .experimental(true)
      .mixed_types_as_string(true)
      .recovery_mode(cudf::io::json_recovery_mode_t::RECOVER_WITH_NULL)
      .strict_validation(true)
      .delimiter(delimiter)
      .numeric_leading_zeros(options.allow_leading_zeros)
      .nonnumeric_numbers(options.allow_nonnumeric_numbers)
      .unquoted_control_chars(options.allow_unquoted_control)
      .build(),
    stream,
    cudf::get_current_device_resource_ref());

  if (debug_from_json) {
    print_debug(tokens, "Tokens", ", ", stream);
    print_debug(token_positions, "Token positions", ", ", stream);
    std::cerr << "normalize_single_quotes: " << options.normalize_single_quotes << std::endl;
    std::cerr << "allow_leading_zeros: " << options.allow_leading_zeros << std::endl;
    std::cerr << "allow_nonnumeric_numbers: " << options.allow_nonnumeric_numbers << std::endl;
    std::cerr << "allow_unquoted_control: " << options.allow_unquoted_control << std::endl;
  }

  auto const num_nodes = static_cast<cudf::size_type>(
    thrust::count_if(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                     tokens.begin(),
                     tokens.end(),
                     is_node{}));

  // Compute the map from nodes to their indices in the list of all tokens.
  auto node_token_ids = compute_node_to_token_index_map(num_nodes, tokens, stream);

  // A map from each node to the index of its parent node. Exact for any input the tokenizer
  // accepts: a nesting level past the int8 storage range takes the wide-level rare path inside.
  auto parent_node_ids = compute_parent_node_ids(tokens, node_token_ids, stream);

  // Check for each node if it is a map key or a map value to extract.
  auto is_key_or_value_node = check_key_or_value_nodes(parent_node_ids, stream);

  return {std::move(concat_buff_wrapper),
          preprocessed_input,
          std::move(tokens),
          std::move(token_positions),
          std::move(should_be_nullified),
          num_nodes,
          std::move(node_token_ids),
          std::move(parent_node_ids),
          std::move(is_key_or_value_node)};
}

// The end-of-* partner token for a given begin-of-* token.
__device__ inline token_t end_of_partner(PdaTokenT const tk)
{
  switch (tk) {
    case token_t::StructBegin: return token_t::StructEnd;
    case token_t::ListBegin: return token_t::ListEnd;
    case token_t::StringBegin: return token_t::StringEnd;
    case token_t::ValueBegin: return token_t::ValueEnd;
    case token_t::FieldNameBegin: return token_t::FieldNameEnd;
    default: return token_t::ErrorBegin;
  };
}

// Per-token nesting-depth delta (struct +/-struct_nesting_weight, list +/-list_nesting_weight) so a
// running sum hits 0 at a nested node's matching close; the distinct magnitudes stop a struct close
// balancing a list open.
__device__ inline int32_t nested_node_to_value(PdaTokenT const tk)
{
  switch (tk) {
    case token_t::StructBegin: return struct_nesting_weight;
    case token_t::StructEnd: return -struct_nesting_weight;
    case token_t::ListBegin: return list_nesting_weight;
    case token_t::ListEnd: return -list_nesting_weight;
    default: return 0;
  };
}

// Walk from the begin token at `token_idx` to its matching close, using the per-token nesting-depth
// delta so a running sum returns to zero at the matching close. Returns the close token's index, or
// `tokens.size()` if the tokens are unbalanced (debug builds assert). The caller dequotes the
// returned token to obtain the range end.
__device__ inline NodeIndexT matching_close_index(cudf::device_span<PdaTokenT const> tokens,
                                                  NodeIndexT const token_idx)
{
  auto nested_range_value = nested_node_to_value(tokens[token_idx]);
  for (auto end_idx = token_idx + 1; end_idx < tokens.size(); ++end_idx) {
    nested_range_value += nested_node_to_value(tokens[end_idx]);
    if (nested_range_value == 0) {
      cudf_assert((end_idx + 1 < tokens.size()) && "Nested close must be followed by more tokens.");
      return end_idx;
    }
  }
  cudf_assert(false && "Nested range never closed (unbalanced tokens).");
  return static_cast<NodeIndexT>(tokens.size());
}

// De-quote a token's start position; shared by node_classify_fn and element_classify_fn so the
// two paths can't drift apart. With include_quote_char == false, StringEnd matches default (return
// pos); with include_quote_char == true it keeps the trailing quote, which default would not.
__device__ inline SymbolOffsetT dequote_token_position(PdaTokenT const token,
                                                       SymbolOffsetT const token_index,
                                                       bool const include_quote_char)
{
  constexpr SymbolOffsetT quote_char_size = 1;
  switch (token) {
    case token_t::StringBegin: return token_index + (include_quote_char ? 0 : quote_char_size);
    case token_t::StringEnd: return token_index + (include_quote_char ? quote_char_size : 0);
    case token_t::FieldNameBegin: return token_index + quote_char_size;
    default: return token_index;
  };
}

// Byte range [begin, end) for the node at `token_idx`: the de-quoted begin, and the end taken from
// the adjacent partner close, or the matching close for a nested ([/{) node. Shared by both
// functors.
__device__ inline cuda::std::pair<SymbolOffsetT, SymbolOffsetT> compute_token_range(
  cudf::device_span<PdaTokenT const> tokens,
  cudf::device_span<SymbolOffsetT const> token_positions,
  NodeIndexT const token_idx,
  bool const include_quote_char)
{
  auto const token = tokens[token_idx];
  auto const range_begin =
    dequote_token_position(token, token_positions[token_idx], include_quote_char);
  auto range_end = range_begin + 1;
  if ((token_idx + 1) < tokens.size() && end_of_partner(token) == tokens[token_idx + 1]) {
    range_end = dequote_token_position(
      tokens[token_idx + 1], token_positions[token_idx + 1], include_quote_char);
  } else {
    auto const end_idx = matching_close_index(tokens, token_idx);
    if (end_idx < tokens.size()) {
      range_end =
        dequote_token_position(tokens[end_idx], token_positions[end_idx], include_quote_char) + 1;
    }
  }
  return {range_begin, range_end};
}

// True iff the byte range `[begin, end)` of `json` is exactly the 4-byte literal `null`. Callers
// gate on a `ValueBegin` token first, so a JSON STRING "null" (a `StringBegin`) never reaches here;
// the length-4 guard separates the literal from a 4-byte number like `1000`.
__device__ inline bool is_json_null_literal(char const* json,
                                            SymbolOffsetT begin,
                                            SymbolOffsetT end)
{
  if (end - begin != 4) { return false; }
  auto const* p = json + begin;
  return p[0] == 'n' && p[1] == 'u' && p[2] == 'l' && p[3] == 'l';
}

__device__ inline bool is_ascii_digit(char const c) { return c >= '0' && c <= '9'; }

// Advance past leading zero digits in [digits_begin, end); a '0' is skipped only while another
// digit follows, so the returned position is the first byte the caller keeps.
__device__ inline SymbolOffsetT skip_leading_zeros(char const* json,
                                                   SymbolOffsetT const digits_begin,
                                                   SymbolOffsetT const end)
{
  auto pos = digits_begin;
  while (pos + 1 < end && json[pos] == '0' && is_ascii_digit(json[pos + 1])) {
    ++pos;
  }
  return pos;
}

// A string/key without a backslash is byte-identical to Jackson's unescaped text (the range is
// already de-quoted); one with a backslash needs the JSON unescape.
__device__ inline bool contains_backslash(char const* json,
                                          SymbolOffsetT const begin,
                                          SymbolOffsetT const end)
{
  for (auto pos = begin; pos < end; ++pos) {
    if (json[pos] == '\\') { return true; }
  }
  return false;
}

// Mirrors the private `json_parser::check_max_num_len`, reusing its `max_num_len` so the threshold
// has one definition. Digits MUST be counted the way `try_unsigned_number` counts them, which the
// 1000/1001 boundary test pins.
__device__ inline bool within_max_num_len(int const number_digits_length)
{
  return max_num_len <= 0 || number_digits_length <= max_num_len;
}

// First-byte dispatch is total here: strict validation already reduced a `ValueBegin` scalar to a
// `null`/`true`/`false` literal, one of the six non-numeric spellings, or a valid number.
__device__ token_category classify_value_bytes(char const* json,
                                               SymbolOffsetT const begin,
                                               SymbolOffsetT const end)
{
  char const c0 = json[begin];
  // `true`/`false` render as their own text.
  if (c0 == 't' || c0 == 'f') { return token_category::verbatim; }
  if (is_json_null_literal(json, begin, end)) { return token_category::null_value; }
  // Non-numeric spellings: 'N'/'I'/'+' can only start NaN/Infinity/+INF/+Infinity, and a '-' is
  // non-numeric exactly when followed by 'I' (-INF/-Infinity); otherwise it starts a number.
  if (c0 == 'N' || c0 == 'I' || c0 == '+' ||
      (c0 == '-' && begin + 1 < end && json[begin + 1] == 'I')) {
    return token_category::nonnumeric;
  }
  // A number. Both the parser and Jackson skip the sign and the leading zeros before counting
  // digits, so the tally below starts where they start.
  auto const digits_begin = begin + (c0 == '-' ? 1 : 0);
  auto const digits_pos   = skip_leading_zeros(json, digits_begin, end);
  // One pass decides float-ness and the digit tally. The tally must stay in step with
  // `json_parser::try_unsigned_number`: every ASCII digit counts, no sign, '.' or 'e'/'E'.
  bool is_float            = false;
  int number_digits_length = 0;
  for (auto p = digits_pos; p < end; ++p) {
    char const c = json[p];
    if (c == '.') {
      // The tokenizer accepts `1.e2`, but `json_parser::parse_number_from_fraction` refuses a '.'
      // with no digit after it; reject rather than render the parser's zero-byte fragment (`""`,
      // or the sign-only `"-"` on a negative spelling).
      if (p + 1 >= end || !is_ascii_digit(json[p + 1])) { return token_category::rejected; }
      is_float = true;
    } else if (c == 'e' || c == 'E') {
      is_float = true;
    } else if (is_ascii_digit(c)) {
      ++number_digits_length;
    }
  }
  // Past the cap the parser refuses the number, which makes the record a Spark bad record: the
  // value renders nothing and nullifies its whole row. Integers reject as well as floats -- Jackson
  // length-checks both token kinds against the same limit.
  if (!within_max_num_len(number_digits_length)) { return token_category::rejected; }
  if (is_float) { return token_category::float_norm; }
  // An integer: re-render (strip) when it has leading zeros (tokenizer-valid only with
  // `allow_leading_zeros`) or is `-0` (Jackson renders it as `0`).
  if (json[digits_begin] == '0' && (digits_begin + 1 < end || c0 == '-')) {
    return token_category::int_strip;
  }
  return token_category::verbatim;
}

// Rendering category of a selected node/element from its begin token and de-quoted byte range.
// Escapes, nested values, and a value's own bytes each pick a renderer; an escape-free string or
// key and a bool stay `verbatim`.
__device__ inline token_category classify_token(char const* json,
                                                PdaTokenT const token,
                                                SymbolOffsetT const range_begin,
                                                SymbolOffsetT const range_end)
{
  switch (token) {
    case token_t::StringBegin:
    case token_t::FieldNameBegin:
      return contains_backslash(json, range_begin, range_end) ? token_category::string_unescape
                                                              : token_category::verbatim;
    case token_t::StructBegin:
    case token_t::ListBegin: return token_category::nested;
    case token_t::ValueBegin: return classify_value_bytes(json, range_begin, range_end);
    default: return token_category::verbatim;
  }
}

// Does this nested value hold a number the parser refuses? Jackson throws while tokenizing such a
// number at any depth, so one buried in a nested value makes the record a Spark bad record exactly
// as a top-level value does. Walks the same token subrange `render_nested` renders, keeping the
// nesting balance the same way, and stops at the first offender.
__device__ inline bool nested_has_rejected_scalar(
  cudf::device_span<PdaTokenT const> tokens,
  cudf::device_span<SymbolOffsetT const> token_positions,
  char const* json,
  NodeIndexT const begin_token_idx)
{
  int32_t depth = 0;
  for (auto i = begin_token_idx; i < static_cast<NodeIndexT>(tokens.size()); ++i) {
    depth += nested_node_to_value(tokens[i]);
    // The partner `ValueEnd` position is one past the scalar's last byte, as in `render_nested`.
    if (tokens[i] == token_t::ValueBegin &&
        classify_value_bytes(json, token_positions[i], token_positions[i + 1]) ==
          token_category::rejected) {
      return true;
    }
    if (depth == 0) { break; }  // the matching close was just consumed
  }
  return false;
}

// The two-pass write convention shared by all renderers below (and `make_strings_children`):
// a null destination means the sizing pass -- compute and return the byte count, write nothing.

// First byte of the bulk plain run in the word: the span's own delimiter (which closes the token),
// a backslash, or a C0 control. Matches the stop set of the parser's copy loop (`swar_safe_run`
// with `stop_on_plain_quote`), so no byte the decoder would special-case reaches the bulk copy.
__device__ inline int plain_run_stop_offset(uint64_t const w, char const quote)
{
  uint64_t const quote_fill = static_cast<uint8_t>(quote) * 0x0101010101010101ULL;
  uint64_t const stop       = swar_zero_byte_flags64(w ^ quote_fill) |
                        swar_zero_byte_flags64(w ^ 0x5C5C5C5C5C5C5C5CULL) |
                        swar_zero_byte_flags64(w & 0xE0E0E0E0E0E0E0E0ULL);
  return stop == 0 ? 8 : swar_lowest_flag_offset64(stop);
}

__device__ inline int plain_run_stop_offset32(uint32_t const w, char const quote)
{
  uint32_t const quote_fill = static_cast<uint8_t>(quote) * 0x01010101u;
  uint32_t const stop       = swar_zero_byte_flags32(w ^ quote_fill) |
                        swar_zero_byte_flags32(w ^ 0x5C5C5C5Cu) |
                        swar_zero_byte_flags32(w & 0xE0E0E0E0u);
  return stop == 0 ? 4 : swar_lowest_flag_offset32(stop);
}

// JSON-unescape one validated QUOTED string/field-name token, replacing the shared UNESCAPED
// writer here: its Unicode arm encodes an unpaired surrogate as CESU-8 (`ED A0 80`-style, invalid
// UTF-8), which would poison an otherwise-ASCII column. The map-local policy derives the lone-unit
// handling from the RAW ESCAPE TOKENS, not the parser's decoded bytes: a valid high+low escape
// pair still becomes its 4-byte UTF-8 character, while an unpaired high or low surrogate escape
// becomes one ASCII `?` (0x3F, matching Spark's Reader/JDK UTF-8 conversion of the code unit);
// every other escape decodes exactly as the parser's UNESCAPED writer does, so escaped literal
// backslashes and all short escapes are untouched. No re-parsing, no extra pass: one two-pass walk
// (a null `out` only sizes) of the already-validated span, with the plain bytes bulk-copied by the
// same SWAR the copy gate already runs. The span is a validated quoted token: `json[begin]` is the
// delimiter and `json[end - 1]` the matching close.
__device__ cudf::size_type render_unescaped_json_string(char const* json,
                                                        SymbolOffsetT const begin,
                                                        SymbolOffsetT const end,
                                                        char* out)
{
  if (begin >= end) { return 0; }
  char const quote     = json[begin];
  cudf::size_type size = 0;
  auto const put       = [&](char const c) {
    if (out != nullptr) { out[size] = c; }
    ++size;
  };
  auto const put_utf8 = [&](uint32_t const unit) {
    // A valid surrogate escape pair decodes to an astral code point (>= 0x10000) and needs the
    // 4-byte form; unpaired units never reach here (they take the '?' path).
    if (unit >= 0x10000) {
      put(static_cast<char>(0xF0 | (unit >> 18)));
      put(static_cast<char>(0x80 | ((unit >> 12) & 0x3F)));
      put(static_cast<char>(0x80 | ((unit >> 6) & 0x3F)));
      put(static_cast<char>(0x80 | (unit & 0x3F)));
    } else if (unit < 0x800) {
      put(static_cast<char>(0xC0 | (unit >> 6)));
      put(static_cast<char>(0x80 | (unit & 0x3F)));
    } else {
      put(static_cast<char>(0xE0 | (unit >> 12)));
      put(static_cast<char>(0x80 | ((unit >> 6) & 0x3F)));
      put(static_cast<char>(0x80 | (unit & 0x3F)));
    }
  };
  auto const put_escaped_unit = [&](uint32_t const unit) {
    // A lone surrogate escape renders as one ASCII `?` (Spark's Reader/JDK conversion), never the
    // parser's CESU-8 bytes.
    if (unit >= 0xD800 && unit <= 0xDFFF) {
      put('?');
      return;
    }
    if (unit < 0x80) {
      put(static_cast<char>(unit));
    } else {
      put_utf8(unit);
    }
  };

  auto pos = begin + 1;
  while (pos < end) {
    auto const remaining = static_cast<std::size_t>(end - pos);
    if (remaining >= 8) {
      int const misalign = static_cast<int>(reinterpret_cast<uintptr_t>(json + pos) & 7);
      uint64_t const w   = swar_masked_head64(json + pos);
      int const stop_off = plain_run_stop_offset(w, quote);
      int const run      = stop_off - misalign;
      if (run > 0) {
        if (out != nullptr) { memcpy(out + size, json + pos, run); }
        pos += run;
        size += run;
      }
      if (stop_off != 8) { break; }
      continue;
    }
    if (remaining >= 4) {
      int const misalign = static_cast<int>(reinterpret_cast<uintptr_t>(json + pos) & 3);
      uint32_t const w   = swar_masked_head32(json + pos);
      int const stop_off = plain_run_stop_offset32(w, quote);
      int const run      = stop_off - misalign;
      if (run > 0) {
        if (out != nullptr) { memcpy(out + size, json + pos, run); }
        pos += run;
        size += run;
      }
      if (stop_off != 4) { break; }
      continue;
    }
    unsigned char const c = static_cast<unsigned char>(json[pos]);
    if (c == static_cast<unsigned char>(quote) || c == 0x5C || c < 0x20) { break; }
    if (out != nullptr) { out[size] = json[pos]; }
    ++pos;
    ++size;
  }

  while (pos < end) {
    unsigned char const c = static_cast<unsigned char>(json[pos]);
    if (c == static_cast<unsigned char>(quote)) { return size; }
    if (c == 0x5C) {
      auto const esc = pos + 1 < end ? json[pos + 1] : '\0';
      switch (esc) {
        case '"':
        case '\'':
        case '\\':
        case '/':
          put(esc);
          pos += 2;
          break;
        case 'b':
          put('\b');
          pos += 2;
          break;
        case 'f':
          put('\f');
          pos += 2;
          break;
        case 'n':
          put('\n');
          pos += 2;
          break;
        case 'r':
          put('\r');
          pos += 2;
          break;
        case 't':
          put('\t');
          pos += 2;
          break;
        case 'u': {
          if (pos + 6 > end) { return size; }  // validated input keeps this unreachable
          uint32_t const unit = (json_parser::hex_value(json[pos + 2]) << 12) |
                                (json_parser::hex_value(json[pos + 3]) << 8) |
                                (json_parser::hex_value(json[pos + 4]) << 4) |
                                json_parser::hex_value(json[pos + 5]);
          pos += 6;
          if (unit >= 0xD800 && unit <= 0xDBFF) {
            // Pair only with an immediately following valid low escape, reading the raw escape
            // tokens -- never the parser's decoded bytes, which are CESU-8 for a lone unit.
            if (pos + 6 <= end && json[pos] == '\\' && json[pos + 1] == 'u' &&
                json_parser::is_hex_digit(json[pos + 2]) &&
                json_parser::is_hex_digit(json[pos + 3]) &&
                json_parser::is_hex_digit(json[pos + 4]) &&
                json_parser::is_hex_digit(json[pos + 5])) {
              uint32_t const low = (json_parser::hex_value(json[pos + 2]) << 12) |
                                   (json_parser::hex_value(json[pos + 3]) << 8) |
                                   (json_parser::hex_value(json[pos + 4]) << 4) |
                                   json_parser::hex_value(json[pos + 5]);
              if (low >= 0xDC00 && low <= 0xDFFF) {
                put_utf8(0x10000 + ((unit - 0xD800) << 10) + (low - 0xDC00));
                pos += 6;
                break;
              }
            }
            put('?');
          } else {
            put_escaped_unit(unit);
          }
          break;
        }
        default: return size;  // validated input keeps this unreachable; mirror the shared stop
      }
      continue;
    }
    // A raw C0 control inside the span stays its raw byte, as the UNESCAPED writer emits it.
    if (out != nullptr) { out[size] = json[pos]; }
    ++pos;
    ++size;
  }
  // No closing quote: a validated token cannot end here, but stay consistent with the shared
  // writer's tolerance and return the partial size so both passes agree.
  return size;
}

// Strip integer leading zeros and `-0` textually. Jackson re-renders integers from the parsed
// value (BigInteger beyond int64), which equals dropping zeros while another digit follows and
// collapsing an all-zero run to `0` with the sign dropped. Textual stripping stays exact where an
// int64 parse would overflow; a run past the parser's digit cap never arrives here, because
// `classify_value_bytes` gives it `token_category::rejected` and nullifies its row instead.
__device__ cudf::size_type render_stripped_int(char const* json,
                                               SymbolOffsetT const begin,
                                               SymbolOffsetT const end,
                                               char* out)
{
  bool const negative = json[begin] == '-';
  auto const pos      = skip_leading_zeros(json, begin + (negative ? 1 : 0), end);
  if (json[pos] == '0' && pos + 1 == end) {  // 0, -0, 000, -000, ...: all render as plain `0`.
    if (out != nullptr) { *out = '0'; }
    return 1;
  }
  auto const num_digits = static_cast<cudf::size_type>(end - pos);
  if (out != nullptr) {
    if (negative) { *out++ = '-'; }
    memcpy(out, json + pos, num_digits);
  }
  return num_digits + (negative ? 1 : 0);
}

// Exact powers of ten for the gated fast float path: 10^k is exactly representable in double
// up to k = 22, so scaling an exact <= 15-digit mantissa with a table multiply (or an
// exact-operand divide for negative exponents) rounds once -- Java's correctly rounded parse
// bits by construction. (The legacy `stod` path is NOT used here: its `exp10` scaling and
// > 2^53 accumulator are not provably single-rounding.)
__constant__ double const fast_pow10[23] = {1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,
                                            1e8,  1e9,  1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
                                            1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22};

// Re-render a float to Java `Double.toString` parity. The shape gate
// (`dto_java::ftos_fast_path`) routes plain short decimals -- significant mantissa digits
// <= 15 and scale exponent within [-22, 22] -- to the legacy `ftos_converter` render of a
// directly-constructed value: `round(M * 10^E)` via one exact table multiply/divide, which is
// Java's correctly rounded parse bits by construction (the user-ruled fast path; the render
// divergence left inside the zone, shortest-repr vs legacy dtoa on that class, is accepted and
// oracle-enumerated). Every other lexeme (deep mantissas, the 1e23-class, the 1e-24-and-below
// inexact-scale band, subnormal/overflow boundaries) renders via the `dto_java` engine: the
// decimal lexeme parses exactly (bignum single-rounding, matching `Double.parseDouble`) and
// renders through the legacy JDK `FloatingDecimal.dtoa` port, so map values match the JVM
// byte for byte. Overflow renders `"Infinity"`/`"-Infinity"` and NaN inputs render `"NaN"`,
// all quoted like the non-numeric specials. Leading zeros (`allow_leading_zeros`) need no
// stripping: the scanner mirrors Java's own zero bookkeeping. `out == nullptr` sizes;
// specials include their quotes in the returned length.
__device__ cudf::size_type render_normalized_float(char const* json,
                                                   SymbolOffsetT const begin,
                                                   SymbolOffsetT const end,
                                                   char* out)
{
  uint64_t mant = 0;
  int scale     = 0;
  if (dto_java::ftos_fast_path(json + begin, json + end, &mant, &scale)) {
    assert(mant < (1ull << 53) && "zone gate keeps the mantissa exactly representable");
    bool const negative    = json[begin] == '-';
    double const magnitude = scale >= 0 ? static_cast<double>(mant) * fast_pow10[scale]
                                        : static_cast<double>(mant) / fast_pow10[-scale];
    return ftos_converter::double_normalization(negative ? -magnitude : magnitude, out);
  }
  double value      = 0.0;
  bool const parsed = dto_java::parse_decimal_java(json + begin, json + end, &value);
  assert(parsed && "tokenizer-validated float lexeme must parse");
  (void)parsed;
  return dto_java::dtoa_java_json(value, out);
}

// Float arm shared by the map-value and nested-element renderers: both go through
// `render_normalized_float`, so the shape gate routes identically at every depth.
__device__ cudf::size_type render_float(char const* json,
                                        SymbolOffsetT const begin,
                                        SymbolOffsetT const end,
                                        char* out)
{
  return render_normalized_float(json, begin, end, out);
}

// Render a non-numeric spelling as its fixed quoted canonical form, selected by the first byte:
// 'N' -> "NaN"; '-' -> "-Infinity"; '+'/'I' -> "Infinity". Emitting through
// `double_normalization` reuses the exact bytes the float path produces for the same values.
__device__ cudf::size_type render_nonnumeric(char const* json, SymbolOffsetT const begin, char* out)
{
  char const c0      = json[begin];
  double const value = c0 == 'N'   ? cuda::std::numeric_limits<double>::quiet_NaN()
                       : c0 == '-' ? -cuda::std::numeric_limits<double>::infinity()
                                   : cuda::std::numeric_limits<double>::infinity();
  return ftos_converter::double_normalization(value, out);
}

// Render one scalar (`ValueBegin` text) inside a nested value: lenient ints/floats/non-numerics
// re-render; `true`/`false` and a nested `null` stay their literal bytes (Jackson keeps a nested
// `null` literal -- only a top-level map value `null` becomes a SQL NULL).
__device__ cudf::size_type render_scalar(char const* json,
                                         SymbolOffsetT const begin,
                                         SymbolOffsetT const end,
                                         char* out)
{
  switch (classify_value_bytes(json, begin, end)) {
    case token_category::int_strip: return render_stripped_int(json, begin, end, out);
    case token_category::float_norm: return render_float(json, begin, end, out);
    case token_category::nonnumeric: return render_nonnumeric(json, begin, out);
    default: {
      auto const size = static_cast<cudf::size_type>(end - begin);
      if (out != nullptr) { memcpy(out, json + begin, size); }
      return size;
    }
  }
}

// First byte of the bulk plain run in the word: '"', '\\', a C0 control, or an astral UTF-8 lead
// (0xF8-masked 0xF0, i.e. F0-F7); `quote` is the span's own delimiter, which closes the token.
__device__ inline int escaped_run_stop_offset(uint64_t const w, char const quote)
{
  uint64_t const quote_fill = static_cast<uint8_t>(quote) * 0x0101010101010101ULL;
  uint64_t const stop       = swar_zero_byte_flags64(w ^ 0x2222222222222222ULL) |
                        swar_zero_byte_flags64(w ^ 0x5C5C5C5C5C5C5C5CULL) |
                        swar_zero_byte_flags64(w & 0xE0E0E0E0E0E0E0E0ULL) |
                        swar_zero_byte_flags64((w & 0xF8F8F8F8F8F8F8F8ULL) ^ 0xF0F0F0F0F0F0F0F0ULL);
  uint64_t const quote_flags = quote == '"' ? 0ULL : swar_zero_byte_flags64(w ^ quote_fill);
  uint64_t const all_stop    = stop | quote_flags;
  return all_stop == 0 ? 8 : swar_lowest_flag_offset64(all_stop);
}

__device__ inline int escaped_run_stop_offset32(uint32_t const w, char const quote)
{
  uint32_t const quote_fill = static_cast<uint8_t>(quote) * 0x01010101u;
  uint32_t const stop       = swar_zero_byte_flags32(w ^ 0x22222222u) |
                        swar_zero_byte_flags32(w ^ 0x5C5C5C5Cu) |
                        swar_zero_byte_flags32(w & 0xE0E0E0E0u) |
                        swar_zero_byte_flags32((w & 0xF8F8F8F8u) ^ 0xF0F0F0F0u);
  uint32_t const quote_flags = quote == '"' ? 0u : swar_zero_byte_flags32(w ^ quote_fill);
  uint32_t const all_stop    = stop | quote_flags;
  return all_stop == 0 ? 4 : swar_lowest_flag_offset32(all_stop);
}

// Re-escape one validated QUOTED string/field-name token for nested emission, replacing the shared
// `ESCAPED` writer here: its Unicode arm decodes escapes without re-escaping, which emits raw
// quotes/backslashes/controls (invalid JSON) and CESU-8 for lone surrogates (invalid UTF-8). The
// map-local policy matches Jackson's writer: `"`, `\`, C0 controls and astral code points are
// escaped; short escapes and `\/` collapse; BMP text and non-escape BMP units stay raw UTF-8;
// astral code points -- raw UTF-8 or a valid surrogate escape pair -- render as the uppercase
// surrogate escape pair, and a lone unit keeps its own `\uXXXX`. A null `out` only sizes; the
// two passes walk identical byte dispatches, so sizes and writes always agree. The span is a
// validated quoted token: `json[begin]` is the delimiter and `json[end - 1]` the matching close.
// The size accumulates in 64 bits: one span can re-escape past the 32-bit range (a ~720MB
// 4-byte-UTF-8 string re-escapes to ~2.16GB), so a 32-bit accumulator would overflow -- wrap
// negative before the caller's clamp ever sees it. Callers clamp via `clamp_render_size`.
__device__ int64_t render_escaped_json_string(char const* json,
                                              SymbolOffsetT const begin,
                                              SymbolOffsetT const end,
                                              char* out)
{
  if (begin >= end) { return 0; }
  char const quote = json[begin];
  int64_t size     = 0;
  auto const emit  = [&](char const c) {
    if (out != nullptr) { out[size] = c; }
    ++size;
  };
  auto const emit_u_escape = [&](uint32_t const unit) {
    constexpr char hex[] = "0123456789ABCDEF";
    emit('\\');
    emit('u');
    emit(hex[(unit >> 12) & 0xF]);
    emit(hex[(unit >> 8) & 0xF]);
    emit(hex[(unit >> 4) & 0xF]);
    emit(hex[unit & 0xF]);
  };
  // An astral code point renders as its uppercase surrogate escape pair, not raw UTF-8.
  auto const emit_surrogate_pair = [&](uint32_t const code_point) {
    uint32_t const v = code_point - 0x10000;
    emit_u_escape(0xD800 + (v >> 10));
    emit_u_escape(0xDC00 + (v & 0x3FF));
  };

  emit('"');
  auto pos = begin + 1;
  while (pos < end) {
    // Bulk copy of plain bytes (SWAR like the shared writer): stop bytes fall to the dispatch
    // below, so ASCII runs keep byte-at-a-time work out of the common path.
    auto const remaining = static_cast<std::size_t>(end - pos);
    if (remaining >= 8) {
      int const misalign = static_cast<int>(reinterpret_cast<uintptr_t>(json + pos) & 7);
      uint64_t const w   = swar_masked_head64(json + pos);
      int const stop_off = escaped_run_stop_offset(w, quote);
      int const run      = stop_off - misalign;
      if (run > 0) {
        if (out != nullptr) { memcpy(out + size, json + pos, run); }
        pos += run;
        size += run;
      }
      if (stop_off != 8) { break; }
      continue;
    }
    if (remaining >= 4) {
      int const misalign = static_cast<int>(reinterpret_cast<uintptr_t>(json + pos) & 3);
      uint32_t const w   = swar_masked_head32(json + pos);
      int const stop_off = escaped_run_stop_offset32(w, quote);
      int const run      = stop_off - misalign;
      if (run > 0) {
        if (out != nullptr) { memcpy(out + size, json + pos, run); }
        pos += run;
        size += run;
      }
      if (stop_off != 4) { break; }
      continue;
    }
    unsigned char const c = static_cast<unsigned char>(json[pos]);
    if (c == static_cast<unsigned char>(quote) || c == 0x22 || c == 0x5C || c < 0x20 || c >= 0xF0) {
      break;
    }
    if (out != nullptr) { out[size] = json[pos]; }
    ++pos;
    ++size;
  }

  while (pos < end) {
    unsigned char const c = static_cast<unsigned char>(json[pos]);
    if (c == static_cast<unsigned char>(quote)) {
      emit('"');
      return size;
    }
    if (c == 0x22) {  // a double quote inside a single-quoted span still needs escaping
      emit('\\');
      emit('"');
      ++pos;
      continue;
    }
    if (c == 0x5C) {
      auto const esc = pos + 1 < end ? json[pos + 1] : '\0';
      switch (esc) {
        case '"':
          emit('\\');
          emit('"');
          pos += 2;
          break;
        case '\\':
          emit('\\');
          emit('\\');
          pos += 2;
          break;
        // Jackson decodes `\/` and never re-escapes the slash.
        case '/':
          emit('/');
          pos += 2;
          break;
        case 'b':
          emit('\\');
          emit('b');
          pos += 2;
          break;
        case 'f':
          emit('\\');
          emit('f');
          pos += 2;
          break;
        case 'n':
          emit('\\');
          emit('n');
          pos += 2;
          break;
        case 'r':
          emit('\\');
          emit('r');
          pos += 2;
          break;
        case 't':
          emit('\\');
          emit('t');
          pos += 2;
          break;
        case '\'':
          emit('\'');
          pos += 2;
          break;
        case 'u': {
          if (pos + 6 > end) { return size; }  // validated input keeps this unreachable
          uint32_t const unit = (json_parser::hex_value(json[pos + 2]) << 12) |
                                (json_parser::hex_value(json[pos + 3]) << 8) |
                                (json_parser::hex_value(json[pos + 4]) << 4) |
                                json_parser::hex_value(json[pos + 5]);
          pos += 6;
          if (unit >= 0xD800 && unit <= 0xDBFF) {
            // Pair only with an immediately following valid low escape; otherwise the high unit
            // stays its own `\uXXXX`, which is valid JSON where decoded CESU-8 is not.
            if (pos + 6 <= end && json[pos] == '\\' && json[pos + 1] == 'u' &&
                json_parser::is_hex_digit(json[pos + 2]) &&
                json_parser::is_hex_digit(json[pos + 3]) &&
                json_parser::is_hex_digit(json[pos + 4]) &&
                json_parser::is_hex_digit(json[pos + 5])) {
              uint32_t const low = (json_parser::hex_value(json[pos + 2]) << 12) |
                                   (json_parser::hex_value(json[pos + 3]) << 8) |
                                   (json_parser::hex_value(json[pos + 4]) << 4) |
                                   json_parser::hex_value(json[pos + 5]);
              if (low >= 0xDC00 && low <= 0xDFFF) {
                emit_surrogate_pair(0x10000 + ((unit - 0xD800) << 10) + (low - 0xDC00));
                pos += 6;
                break;
              }
            }
            emit_u_escape(unit);
          } else if (unit >= 0xDC00 && unit <= 0xDFFF) {
            emit_u_escape(unit);
          } else if (unit < 0x20) {
            switch (unit) {
              case 0x08:
                emit('\\');
                emit('b');
                break;
              case 0x09:
                emit('\\');
                emit('t');
                break;
              case 0x0A:
                emit('\\');
                emit('n');
                break;
              case 0x0C:
                emit('\\');
                emit('f');
                break;
              case 0x0D:
                emit('\\');
                emit('r');
                break;
              default: emit_u_escape(unit); break;
            }
          } else if (unit == 0x22) {
            emit('\\');
            emit('"');
          } else if (unit == 0x5C) {
            emit('\\');
            emit('\\');
          } else if (unit < 0x80) {
            emit(static_cast<char>(unit));
          } else {
            // BMP non-surrogate: raw UTF-8, 2-3 bytes.
            if (unit < 0x800) {
              emit(static_cast<char>(0xC0 | (unit >> 6)));
              emit(static_cast<char>(0x80 | (unit & 0x3F)));
            } else {
              emit(static_cast<char>(0xE0 | (unit >> 12)));
              emit(static_cast<char>(0x80 | ((unit >> 6) & 0x3F)));
              emit(static_cast<char>(0x80 | (unit & 0x3F)));
            }
          }
          break;
        }
        default: return size;  // validated input keeps this unreachable; mirror the shared stop
      }
      continue;
    }
    if (c < 0x20) {
      // Same decoded-control decision as the `\uXXXX` arm below: Spark renders the five short
      // escapes for either spelling, and other C0 bytes keep their uppercase `\uXXXX`.
      switch (c) {
        case 0x08:
          emit('\\');
          emit('b');
          break;
        case 0x09:
          emit('\\');
          emit('t');
          break;
        case 0x0A:
          emit('\\');
          emit('n');
          break;
        case 0x0C:
          emit('\\');
          emit('f');
          break;
        case 0x0D:
          emit('\\');
          emit('r');
          break;
        default: emit_u_escape(c); break;
      }
      ++pos;
      continue;
    }
    // Raw astral lead (F0-F7 stop): decode the 4-byte sequence; F0-F4 well-formed and in range
    // renders the escape pair, anything else copies the lead raw (validated-input unreachable).
    if (c >= 0xF0 && c <= 0xF4 && pos + 3 < end) {
      unsigned char const b1 = static_cast<unsigned char>(json[pos + 1]);
      unsigned char const b2 = static_cast<unsigned char>(json[pos + 2]);
      unsigned char const b3 = static_cast<unsigned char>(json[pos + 3]);
      bool const conts       = (b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 && (b3 & 0xC0) == 0x80;
      if (conts) {
        uint32_t const code_point =
          ((c & 0x07) << 18) | ((b1 & 0x3F) << 12) | ((b2 & 0x3F) << 6) | (b3 & 0x3F);
        if (code_point >= 0x10000 && code_point <= 0x10FFFF) {
          emit_surrogate_pair(code_point);
          pos += 4;
          continue;
        }
      }
    }
    emit(json[pos]);
    ++pos;
  }
  // No closing quote: a validated token cannot end here, but stay consistent with the shared
  // writer's tolerance and return the partial size so both passes agree.
  return size;
}

// Compact re-render of a nested (object/array) node from its token subrange, matching Jackson's
// `copyCurrentStructure`: structural bytes come from the tokens (whitespace vanishes by
// construction), keys and inner strings are re-escaped, scalars re-rendered via `render_scalar`.
// Walking the lenient libcudf token stream makes lenient scalars correct by construction and
// imposes no nesting-depth limit (the per-string re-parses are flat root scalars). Begin/end
// token pairs of terminal tokens are adjacent in the stream, so `i + 1` addresses each partner.
__device__ cudf::size_type render_nested(cudf::device_span<PdaTokenT const> tokens,
                                         cudf::device_span<SymbolOffsetT const> token_positions,
                                         char const* json,
                                         NodeIndexT const begin_token_idx,
                                         char* out)
{
  // 64-bit accumulator: every structural token emits a byte (the closing `}`/`]` is guaranteed),
  // so once a string contribution saturates the 32-bit range a 32-bit `emit`'s `++size` would
  // wrap past INT32_MAX (UB, negative) and defeat the strings builder's size-limit check. The
  // single clamp at the return keeps all in-range sums exact.
  int64_t size    = 0;
  auto const emit = [&](char const c) {
    if (out != nullptr) { out[size] = c; }
    ++size;
  };
  // Write a quoted key or string value re-escaped, via a root-scalar parse of its quoted bytes.
  auto const emit_escaped_string = [&](SymbolOffsetT const quoted_begin,
                                       SymbolOffsetT const quoted_end) {
    size += render_escaped_json_string(
      json, quoted_begin, quoted_end, out != nullptr ? out + size : nullptr);
  };

  // A just-closed value makes a following sibling need a ',' separator.
  bool prev_closed_value = false;
  // The render loop keeps the nesting balance itself rather than paying a separate matching-close
  // pre-scan, which would double the token walk in each of the two passes. The first token is
  // always an open (only `StructBegin`/`ListBegin` classify `nested`) and every partner token the
  // loop skips has weight 0, so the balance reaches 0 exactly at the matching close. An unbalanced
  // stream cannot occur in a validated one; if it did, both passes would render the same partial
  // text, so their sizes still agree.
  int32_t depth = 0;
  for (auto i = begin_token_idx; i < static_cast<NodeIndexT>(tokens.size()); ++i) {
    depth += nested_node_to_value(tokens[i]);
    switch (tokens[i]) {
      case token_t::StructBegin:
      case token_t::ListBegin:
        if (prev_closed_value) { emit(','); }
        emit(tokens[i] == token_t::StructBegin ? '{' : '[');
        prev_closed_value = false;
        break;
      case token_t::StructEnd:
      case token_t::ListEnd:
        emit(tokens[i] == token_t::StructEnd ? '}' : ']');
        prev_closed_value = true;
        break;
      case token_t::FieldNameBegin:
        if (prev_closed_value) { emit(','); }
        // Quoted key = [pos, partner pos + 1); the partner `FieldNameEnd` sits on the close quote.
        emit_escaped_string(token_positions[i], token_positions[i + 1] + 1);
        emit(':');
        prev_closed_value = false;
        ++i;  // skip the FieldNameEnd partner
        break;
      case token_t::StringBegin:
        if (prev_closed_value) { emit(','); }
        emit_escaped_string(token_positions[i], token_positions[i + 1] + 1);
        prev_closed_value = true;
        ++i;  // skip the StringEnd partner
        break;
      case token_t::ValueBegin:
        if (prev_closed_value) { emit(','); }
        // The partner `ValueEnd` position is one past the scalar's last byte.
        size += render_scalar(
          json, token_positions[i], token_positions[i + 1], out != nullptr ? out + size : nullptr);
        prev_closed_value = true;
        ++i;  // skip the ValueEnd partner
        break;
      default: break;  // StructMemberBegin/StructMemberEnd contribute no bytes
    }
    if (depth == 0) { break; }  // the matching close was just emitted
  }
  return cudf_spark_jni::detail::clamp_render_size(size);
}

// Convert token positions to node ranges and rendering categories for each valid node, fused in
// one pass (the category classification reads the same token and, for strings/scalars, scans the
// just-computed byte range). Unselected nodes stay `{0, 0}`/`verbatim` and are never scanned.
struct node_classify_fn {
  cudf::device_span<char const> input_json;
  cudf::device_span<PdaTokenT const> tokens;
  cudf::device_span<SymbolOffsetT const> token_positions;
  cudf::device_span<NodeIndexT const> node_token_ids;
  cudf::device_span<node_kind const> key_or_value;
  // Only the map path folds a value node's category into the row-null decision. The array path
  // reads these categories for keys alone and catches a refused number through its own element
  // classifier, so walking every array value's subtree there would be pure waste.
  bool classify_nested_reject;

  cuda::std::pair<SymbolOffsetT, SymbolOffsetT>* node_ranges;
  token_category* node_categories;

  // Whether the extracted string values of the JSON map keep the quote character.
  static bool const include_quote_char{false};

  __device__ void operator()(cudf::size_type node_id) const
  {
    [[maybe_unused]] auto const is_begin_of_section =
      cuda::proclaim_return_type<bool>([] __device__(PdaTokenT const token) {
        switch (token) {
          case token_t::StructBegin:
          case token_t::ListBegin:
          case token_t::StringBegin:
          case token_t::ValueBegin:
          case token_t::FieldNameBegin: return true;
          default: return false;
        };
      });

    // Locals so each output is written exactly once, leaving unselected nodes at the defaults.
    auto range    = cuda::std::pair<SymbolOffsetT, SymbolOffsetT>{0, 0};
    auto category = token_category::verbatim;
    if (is_key_node(key_or_value[node_id]) || is_value_node(key_or_value[node_id])) {
      auto const token_idx = node_token_ids[node_id];
      cudf_assert(is_begin_of_section(tokens[token_idx]) && "Invalid node category.");

      range    = compute_token_range(tokens, token_positions, token_idx, include_quote_char);
      category = classify_token(input_json.data(), tokens[token_idx], range.first, range.second);
      // A refused number anywhere inside a nested value nullifies the row just as a top-level one
      // does, so on the map path the nested node inherits `rejected` and the shared sink does the
      // rest.
      if (classify_nested_reject && category == token_category::nested &&
          nested_has_rejected_scalar(tokens, token_positions, input_json.data(), token_idx)) {
        category = token_category::rejected;
      }
    }
    node_ranges[node_id]     = range;
    node_categories[node_id] = category;
  }
};

// Both vectors are indexed by node id.
struct classified_nodes {
  rmm::device_uvector<cuda::std::pair<SymbolOffsetT, SymbolOffsetT>> ranges;
  rmm::device_uvector<token_category> categories;
};

classified_nodes compute_node_ranges_and_categories(
  cudf::device_span<char const> input_json,
  cudf::device_span<PdaTokenT const> tokens,
  cudf::device_span<SymbolOffsetT const> token_positions,
  cudf::device_span<NodeIndexT const> node_token_ids,
  cudf::device_span<node_kind const> key_or_value,
  bool classify_nested_reject,
  cuda::stream_ref stream)
{
  auto const num_nodes = node_token_ids.size();
  auto node_ranges =
    rmm::device_uvector<cuda::std::pair<SymbolOffsetT, SymbolOffsetT>>(num_nodes, stream);
  auto node_categories    = rmm::device_uvector<token_category>(num_nodes, stream);
  auto const transform_it = thrust::counting_iterator<cudf::size_type>(0);
  thrust::for_each(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                   transform_it,
                   transform_it + num_nodes,
                   node_classify_fn{input_json,
                                    tokens,
                                    token_positions,
                                    node_token_ids,
                                    key_or_value,
                                    classify_nested_reject,
                                    node_ranges.begin(),
                                    node_categories.begin()});

  if (debug_from_json) { print_pair_debug(node_ranges, "Node ranges", stream); }
  return {std::move(node_ranges), std::move(node_categories)};
}

// The substring operation: each invocation either sizes (when `d_chars` is null) or copies
// the already-sized output, so the caller drives it twice for the two-pass sizing/write
// convention. No bound check is performed; the substring bounds are assumed valid.
struct substring_fn {
  cudf::device_span<char const> d_string;
  cudf::device_span<cuda::std::pair<SymbolOffsetT, SymbolOffsetT> const> d_ranges;

  cudf::size_type* d_sizes;
  char* d_chars;
  cudf::detail::input_offsetalator d_offsets;

  __device__ void operator()(cudf::size_type idx)
  {
    auto const range = d_ranges[idx];
    auto const size  = range.second - range.first;
    if (d_chars) {
      memcpy(d_chars + d_offsets[idx], d_string.data() + range.first, size);
    } else {
      d_sizes[idx] = size;
    }
  }
};

// Spark-render materializer used when the extraction holds at least one non-verbatim node. Same
// two-pass sizing/write convention as `substring_fn`, dispatching per compacted category. The
// stored ranges are assumed in-bounds for `d_string`; no bound check is performed. The `verbatim`
// arm keeps `substring_fn`'s zero-read sizing and raw memcpy, so canonical tokens in a flagged
// column still take the raw copy; a `null_value` slot writes nothing (its null mask is attached by
// the caller from the same categories).
struct transform_fn {
  cudf::device_span<char const> d_string;
  cudf::device_span<PdaTokenT const> tokens;
  cudf::device_span<SymbolOffsetT const> token_positions;
  cudf::device_span<cuda::std::pair<SymbolOffsetT, SymbolOffsetT> const> d_ranges;
  cudf::device_span<token_category const> d_categories;
  cudf::device_span<NodeIndexT const> d_token_ids;

  cudf::size_type* d_sizes;
  char* d_chars;
  cudf::detail::input_offsetalator d_offsets;

  __device__ void operator()(cudf::size_type idx)
  {
    auto const range = d_ranges[idx];
    auto* const out  = d_chars ? d_chars + d_offsets[idx] : nullptr;
    auto const* json = d_string.data();

    cudf::size_type size = 0;
    switch (d_categories[idx]) {
      case token_category::verbatim:
        size = range.second - range.first;
        if (out != nullptr) { memcpy(out, json + range.first, size); }
        break;
      case token_category::string_unescape:
        // `render_unescaped_json_string` requires the quoted-inclusive span (its contract reads
        // `json[begin]` as the delimiter), so widen the de-quoted range by one byte per side.
        size = render_unescaped_json_string(json, range.first - 1, range.second + 1, out);
        break;
      case token_category::int_strip:
        size = render_stripped_int(json, range.first, range.second, out);
        break;
      case token_category::float_norm:
        size = render_float(json, range.first, range.second, out);
        break;
      case token_category::nonnumeric: size = render_nonnumeric(json, range.first, out); break;
      // The parser refuses this number, so the whole row is nullified: write nothing, in BOTH
      // passes, and never invoke the parser on bytes it already rejected.
      case token_category::rejected: break;
      case token_category::nested:
        // `render_nested` accumulates in 64 bits and clamps its returned size at
        // `size_type::max()`, so an oversized cell makes the strings builder's own size-limit
        // check throw before any buffer is allocated or written.
        size = render_nested(tokens, token_positions, json, d_token_ids[idx], out);
        break;
      case token_category::null_value: break;  // SQL NULL: empty span, write nothing
    }
    if (out == nullptr) { d_sizes[idx] = size; }
  }
};

// Raise a sticky flag that only ever goes 0 -> 1. Re-reading before the store keeps every node
// after the first from serializing a redundant atomic onto the same 4-byte address.
__device__ inline void raise_gate(int32_t* gate)
{
  cuda::atomic_ref<int32_t, cuda::thread_scope_device> ref{*gate};
  if (ref.load(cuda::memory_order_relaxed) == 0) { ref.store(1, cuda::memory_order_relaxed); }
}

// What one extraction selects and how it renders: the nodes tagged `sentinel` in `selector`, each
// materialized per its `categories` entry. All three are indexed by node id and must travel
// together -- pairing a selector with another extraction's categories reads the wrong node.
struct extraction_spec {
  node_kind sentinel;
  cudf::device_span<node_kind const> selector;
  cudf::device_span<token_category const> categories;
};

// Binding the gate to its extraction in one value is what stops a gate reaching the extraction it
// was not computed for.
struct gated_extraction {
  extraction_spec spec;
  bool needs_transform;
};

// Every host flag of one map conversion, read back in one transfer: each extraction already bound
// to the gate computed for it, plus the two conversion-level flags that only a number-rejecting or
// `null`-valued input raises. `any_rejected` is true when either extraction selected a `rejected`
// number, and gates the row-nullification work that only such an input needs.
// `second_has_null_value` is true when the SECOND extraction selected a JSON `null` value, and
// gates building that column's validity.
struct conversion_gates {
  gated_extraction first;
  gated_extraction second;
  bool any_rejected;
  bool second_has_null_value;
};

// Compute all host flags of one map conversion in a single fused pass and a single device-to-host
// copy, instead of one blocking `thrust::any_of` round trip per flag. Both specs are indexed by the
// same node ids, and each is returned already bound to its own gate.
conversion_gates compute_transform_gates(extraction_spec first,
                                         extraction_spec second,
                                         cuda::stream_ref stream)
{
  auto const num_nodes = first.selector.size();
  JNI_EXPECTS(first.categories.size() == num_nodes && second.selector.size() == num_nodes &&
                second.categories.size() == num_nodes,
              "Transform gates require equally sized node metadata.");
  static constexpr int num_gates = 4;
  auto gates                     = rmm::device_uvector<int32_t>(num_gates, stream);
  JNI_CUDA_TRY(cudaMemsetAsync(gates.data(), 0, num_gates * sizeof(int32_t), stream.get()));
  auto const node_id_it = thrust::make_counting_iterator<cudf::size_type>(0);
  thrust::for_each(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                   node_id_it,
                   node_id_it + num_nodes,
                   [first, second, gates = gates.data()] __device__(auto const node_id) {
                     // Each selected node's category is loaded once and answers every question.
                     bool rejected = false;
                     if (first.selector[node_id] == first.sentinel) {
                       auto const category = first.categories[node_id];
                       if (category != token_category::verbatim) { raise_gate(&gates[0]); }
                       rejected = category == token_category::rejected;
                     }
                     if (second.selector[node_id] == second.sentinel) {
                       auto const category = second.categories[node_id];
                       if (category != token_category::verbatim) { raise_gate(&gates[1]); }
                       rejected = rejected || category == token_category::rejected;
                       if (category == token_category::null_value) { raise_gate(&gates[3]); }
                     }
                     if (rejected) { raise_gate(&gates[2]); }
                   });

  int32_t gates_host[num_gates];
  // No sync_on_throw: nothing throws between this copy and the stream.sync() that follows it.
  JNI_CUDA_TRY(cudf_spark_jni::memcpy_async(gates_host, gates.data(), sizeof(gates_host), stream));
  stream.sync();
  return {{first, gates_host[0] != 0},
          {second, gates_host[1] != 0},
          gates_host[2] != 0,
          gates_host[3] != 0};
}

// Extract key-value string pairs from the input JSON string, rendered to match Spark. When every
// selected node classified `verbatim` (`needs_transform == false`, precomputed by
// `compute_transform_gates` and carried on the extraction itself), the extraction is exactly the
// raw byte-range gather; otherwise the compaction additionally carries each node's category and
// token id and materializes through `transform_fn`. `attach_null_value_mask` turns each
// `null_value` slot into a null entry of the returned strings column (the compacted categories
// provide the validity); the caller passes it for the string-map VALUES extraction, and only when
// the gate pass actually found such a value -- an all-valid mask would cost an allocation, a pass,
// and a `bools_to_mask` only to be discarded.
std::unique_ptr<cudf::column> extract_keys_or_values(
  gated_extraction const& extraction,
  cudf::device_span<cuda::std::pair<SymbolOffsetT, SymbolOffsetT> const> node_ranges,
  cudf::device_span<NodeIndexT const> node_token_ids,
  cudf::device_span<PdaTokenT const> tokens,
  cudf::device_span<SymbolOffsetT const> token_positions,
  cudf::device_span<char const> input_json,
  bool attach_null_value_mask,
  cuda::stream_ref stream,
  cuda::mr::device_resource_ref mr)
{
  auto const& spec = extraction.spec;
  JNI_EXPECTS(spec.selector.size() == node_ranges.size() &&
                spec.categories.size() == node_ranges.size() &&
                node_token_ids.size() == node_ranges.size(),
              "Extraction requires equally sized node metadata.");
  auto const is_key_or_value = cuda::proclaim_return_type<bool>(
    [selector = spec.selector, sentinel = spec.sentinel] __device__(auto const node_id) {
      return selector[node_id] == sentinel;
    });

  // With every selected node `verbatim` (escape-free strings/keys, canonical numbers, bools), the
  // raw copy below is already byte-identical to Spark's rendering.
  if (!extraction.needs_transform) {
    auto extracted_ranges = rmm::device_uvector<cuda::std::pair<SymbolOffsetT, SymbolOffsetT>>(
      node_ranges.size(), stream);
    auto const range_end = copy_if(node_ranges.begin(),
                                   node_ranges.end(),
                                   thrust::make_counting_iterator(0),
                                   extracted_ranges.begin(),
                                   is_key_or_value,
                                   stream);
    auto const num_extract =
      static_cast<cudf::size_type>(cuda::std::distance(extracted_ranges.begin(), range_end));
    if (num_extract == 0) {
      return cudf::make_empty_column(cudf::data_type{cudf::type_id::STRING});
    }

    auto [offsets, chars] = cudf::strings::detail::make_strings_children(
      substring_fn{input_json, extracted_ranges}, num_extract, stream, mr);
    return cudf::make_strings_column(num_extract,
                                     std::move(offsets),
                                     std::move(chars),
                                     0,
                                     cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  }

  // Transform path: compact (range, category, token id) with the same stencil in one pass, then
  // materialize through the category dispatch.
  auto const num_nodes = node_ranges.size();
  auto extracted_ranges =
    rmm::device_uvector<cuda::std::pair<SymbolOffsetT, SymbolOffsetT>>(num_nodes, stream);
  auto extracted_categories = rmm::device_uvector<token_category>(num_nodes, stream);
  auto extracted_token_ids  = rmm::device_uvector<NodeIndexT>(num_nodes, stream);
  auto const zip_in =
    thrust::make_zip_iterator(node_ranges.begin(), spec.categories.begin(), node_token_ids.begin());
  auto const zip_out = thrust::make_zip_iterator(
    extracted_ranges.begin(), extracted_categories.begin(), extracted_token_ids.begin());
  auto const zip_end     = copy_if(zip_in,
                               zip_in + num_nodes,
                               thrust::make_counting_iterator(0),
                               zip_out,
                               is_key_or_value,
                               stream);
  auto const num_extract = static_cast<cudf::size_type>(zip_end - zip_out);
  if (num_extract == 0) { return cudf::make_empty_column(cudf::data_type{cudf::type_id::STRING}); }

  auto [offsets, chars] =
    cudf::strings::detail::make_strings_children(transform_fn{input_json,
                                                              tokens,
                                                              token_positions,
                                                              extracted_ranges,
                                                              extracted_categories,
                                                              extracted_token_ids},
                                                 num_extract,
                                                 stream,
                                                 mr);
  auto output = cudf::make_strings_column(num_extract,
                                          std::move(offsets),
                                          std::move(chars),
                                          0,
                                          cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

  if (attach_null_value_mask) {
    // Validity is derivable from the compacted categories: exactly the `null_value` slots are
    // null. The raw path never reaches here -- a `null_value` node forces the transform gate.
    auto validity = rmm::device_uvector<bool>(num_extract, stream);
    thrust::transform(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                      extracted_categories.begin(),
                      extracted_categories.begin() + num_extract,
                      validity.begin(),
                      cuda::proclaim_return_type<bool>([] __device__(token_category const cat) {
                        return cat != token_category::null_value;
                      }));
    auto [null_mask, null_count] =
      cudf::bools_to_mask(cudf::device_span<bool const>(validity), stream, mr);
    if (null_count > 0) { output->set_null_mask(std::move(*null_mask), null_count); }
  }
  return output;
}

// Compute the offsets for the final lists of Struct<String,String>.
std::unique_ptr<cudf::column> compute_list_offsets(
  cudf::size_type n_lists,
  cudf::device_span<NodeIndexT const> parent_node_ids,
  cudf::device_span<node_kind const> key_or_value,
  cuda::stream_ref stream,
  cuda::mr::device_resource_ref mr)
{
  // Count the number of children nodes for the JSON object nodes.
  // These object nodes are given as one row of the input JSON strings column.
  auto node_child_counts = rmm::device_uvector<NodeIndexT>(parent_node_ids.size(), stream);

  // For nodes with parent_id < 0 (they are JSON objects given by one input row), set their child
  // counts to zero. Otherwise, set the child counts to a negative sentinel number.
  thrust::transform(
    rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
    parent_node_ids.begin(),
    parent_node_ids.end(),
    node_child_counts.begin(),
    cuda::proclaim_return_type<NodeIndexT>([] __device__(auto const parent_id) -> NodeIndexT {
      return parent_id < 0 ? 0 : cuda::std::numeric_limits<NodeIndexT>::lowest();
    }));

  auto const is_key = cuda::proclaim_return_type<bool>(
    [key_or_value = key_or_value.begin()] __device__(auto const node_id) {
      return is_key_node(key_or_value[node_id]);
    });

  // Count the number of keys for each JSON object using `atomicAdd`.
  auto const transform_it = thrust::counting_iterator<int>(0);
  thrust::for_each(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                   transform_it,
                   transform_it + parent_node_ids.size(),
                   [is_key,
                    child_counts = node_child_counts.begin(),
                    parent_ids   = parent_node_ids.begin()] __device__(auto const node_id) {
                     if (is_key(node_id)) {
                       auto const parent_id = parent_ids[node_id];
                       atomicAdd(&child_counts[parent_id], 1);
                     }
                   });
  if (debug_from_json) { print_debug(node_child_counts, "Nodes' child keys counts", ", ", stream); }

  auto list_offsets = cuda::device_buffer<cudf::size_type>(stream, mr, n_lists + 1, cuda::no_init);
  auto const copy_end = copy_if(
    node_child_counts.begin(),
    node_child_counts.end(),
    list_offsets.begin(),
    cuda::proclaim_return_type<bool>([] __device__(auto const count) { return count >= 0; }),
    stream);
  JNI_EXPECTS(cuda::std::distance(list_offsets.begin(), copy_end) == static_cast<int64_t>(n_lists),
              "Invalid list size computation.");
  if (debug_from_json) {
    print_debug(list_offsets, "Output list sizes (except the last one)", ", ", stream);
  }

  thrust::exclusive_scan(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                         list_offsets.begin(),
                         list_offsets.end(),
                         list_offsets.begin());
  if (debug_from_json) { print_debug(list_offsets, "Output list offsets", ", ", stream); }
  return std::make_unique<cudf::column>(
    std::move(list_offsets), cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED), 0);
}

// If a JSON line is invalid, the tokens corresponding to that line are output as
// [StructBegin, StructEnd] but their locations in the unified JSON string are all set to 0.
struct is_invalid_struct_begin {
  cudf::device_span<PdaTokenT const> tokens;
  cudf::device_span<NodeIndexT const> node_token_ids;
  cudf::device_span<SymbolOffsetT const> token_positions;

  __device__ bool operator()(int node_idx) const
  {
    auto const node_token_id = node_token_ids[node_idx];
    auto const node_token    = tokens[node_token_id];
    if (node_token != token_t::StructBegin) { return false; }

    // The next token in the token stream after node_token.
    // Since the token stream has been post-processed, there should always be one more token.
    auto const next_token = tokens[node_token_id + 1];
    if (next_token != token_t::StructEnd) { return false; }

    return token_positions[node_token_id] == 0 && token_positions[node_token_id + 1] == 0;
  }
};

// A line begins with a `StructBegin` token that has no parent.
struct is_line_begin {
  cudf::device_span<PdaTokenT const> tokens;
  cudf::device_span<NodeIndexT const> node_token_ids;
  cudf::device_span<NodeIndexT const> parent_node_ids;

  __device__ bool operator()(int node_idx) const
  {
    return tokens[node_token_ids[node_idx]] == token_t::StructBegin &&
           parent_node_ids[node_idx] < 0;
  }
};

// A node's row is the last line-begin `StructBegin` id not exceeding it. Every row-nullifying fold
// shares this one lookup so they cannot drift apart.
__device__ inline cudf::size_type row_of_node(NodeIndexT const* line_begin,
                                              cudf::size_type const num_rows,
                                              NodeIndexT const node_id)
{
  return static_cast<cudf::size_type>(
    thrust::upper_bound(thrust::seq, line_begin, line_begin + num_rows, node_id) - line_begin - 1);
}

// Publishes a sticky bad-record row flag. Several reject/type-mismatch nodes can fold into the
// same row, so concurrent writers may address the same bool; the device-scope relaxed atomic store
// keeps those same-value writes race-free (matching the precedent in `protobuf_kernels.cu`).
__device__ inline void nullify_row_flag(bool* should_be_nullified, cudf::size_type const row_idx)
{
  cuda::atomic_ref<bool, cuda::thread_scope_device> ref{should_be_nullified[row_idx]};
  ref.store(true, cuda::memory_order_relaxed);
}

std::pair<cuda::device_buffer<cudf::bitmask_type>, cudf::size_type> create_null_mask(
  cudf::size_type num_rows,
  std::unique_ptr<cudf::column> const& should_be_nullified,
  cudf::device_span<PdaTokenT const> tokens,
  cudf::device_span<SymbolOffsetT const> token_positions,
  cudf::device_span<NodeIndexT const> node_token_ids,
  cudf::device_span<NodeIndexT const> parent_node_ids,
  cudf::device_span<NodeIndexT const> precomputed_line_begin,
  cuda::stream_ref stream,
  cuda::mr::device_resource_ref mr)
{
  auto const num_nodes = node_token_ids.size();

  // Store the indices of the StructBegin nodes detected as invalid JSON objects.
  rmm::device_uvector<NodeIndexT> invalid_indices(num_nodes, stream);

  auto const node_id_it = thrust::counting_iterator<NodeIndexT>(0);
  auto const invalid_copy_end =
    copy_if(node_id_it,
            node_id_it + node_token_ids.size(),
            invalid_indices.begin(),
            is_invalid_struct_begin{tokens, node_token_ids, token_positions},
            stream);
  auto const num_invalid = cuda::std::distance(invalid_indices.begin(), invalid_copy_end);
  if (debug_from_json) {
    print_debug(invalid_indices,
                "Invalid StructBegin nodes' indices (size = " + std::to_string(num_invalid) + ")",
                ", ",
                stream);
  }

  // In addition to `should_be_nullified`, which identifies the null and empty rows, the rows
  // containing invalid JSON objects must also be identified.
  if (num_invalid > 0) {
    // The per-row line-begin StructBegin indices. A caller that already computed this identical
    // list (same predicate, same node range) passes it in to skip the redundant device scan;
    // otherwise compute it here.
    rmm::device_uvector<NodeIndexT> computed_line_begin(0, stream);
    NodeIndexT const* line_begin_indices = precomputed_line_begin.data();
    if (precomputed_line_begin.empty()) {
      // Build a list of StructBegin tokens that start a line.
      // The list must have one entry per original input JSON string.
      computed_line_begin.resize(num_nodes, stream);
      auto const line_begin_copy_end =
        copy_if(node_id_it,
                node_id_it + node_token_ids.size(),
                computed_line_begin.begin(),
                is_line_begin{tokens, node_token_ids, parent_node_ids},
                stream);
      auto const num_line_begin =
        cuda::std::distance(computed_line_begin.begin(), line_begin_copy_end);
      JNI_EXPECTS(num_line_begin == num_rows, "Incorrect count of JSON objects.");
      line_begin_indices = computed_line_begin.data();
      if (debug_from_json) {
        print_debug(
          computed_line_begin,
          "Line begin StructBegin indices (size = " + std::to_string(num_line_begin) + ")",
          ", ",
          stream);
      }
    }

    // Scatter the indices of the invalid StructBegin nodes into `should_be_nullified`.
    thrust::for_each(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                     invalid_indices.begin(),
                     invalid_indices.begin() + num_invalid,
                     [should_be_nullified = should_be_nullified->mutable_view().begin<bool>(),
                      line_begin_indices,
                      num_rows] __device__(auto node_idx) {
                       auto const row_idx = thrust::lower_bound(thrust::seq,
                                                                line_begin_indices,
                                                                line_begin_indices + num_rows,
                                                                node_idx) -
                                            line_begin_indices;
                       should_be_nullified[row_idx] = true;
                     });
  }

  auto const valid_it          = should_be_nullified->view().begin<bool>();
  auto [null_mask, null_count] = cudf::detail::valid_if(
    valid_it, valid_it + should_be_nullified->size(), thrust::logical_not<bool>{}, stream, mr);
  return {null_count > 0 ? std::move(null_mask)
                         : cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, mr),
          null_count};
}

// Array-value path: parse `Map[String, Array[String]]` JSON into
// `List<Struct<String, List<String>>>`, reusing the shared device helpers above.

// Zero-row `List<Struct<String, List<String>>>` for empty input. Sibling of `make_empty_map`;
// the struct's value child is an empty `List<String>` instead of an empty `STRING`.
std::unique_ptr<cudf::column> make_empty_map_array(cuda::stream_ref stream,
                                                   cuda::mr::device_resource_ref mr)
{
  return make_empty_map_from_value(
    cudf::make_empty_lists_column(cudf::data_type{cudf::type_id::STRING}), stream, mr);
}

// Fused into one pass so the element extraction, inner offsets, and masks need no second
// classification. Range logic is shared with `node_classify_fn` so elements and values agree.
struct element_classify_fn {
  cudf::device_span<char const> input_json;
  cudf::device_span<PdaTokenT const> tokens;
  cudf::device_span<SymbolOffsetT const> token_positions;
  cudf::device_span<NodeIndexT const> node_token_ids;
  cudf::device_span<NodeIndexT const> parent_node_ids;
  cudf::device_span<node_kind const> key_or_value;

  node_kind* element_flag;
  cuda::std::pair<SymbolOffsetT, SymbolOffsetT>* element_ranges;
  bool* element_valid;
  token_category* element_categories;

  __device__ void operator()(cudf::size_type node_id) const
  {
    // Locals so each output is written exactly once, leaving non-element nodes at the defaults.
    auto flag     = node_kind::none;
    auto range    = cuda::std::pair<SymbolOffsetT, SymbolOffsetT>{0, 0};
    auto valid    = true;
    auto category = token_category::verbatim;

    auto const token_idx = node_token_ids[node_id];
    auto const token     = tokens[token_idx];
    auto const parent    = parent_node_ids[node_id];

    // An element is a non-error node whose parent is the value array's `ListBegin`. The value
    // guard is required: a nested inner `[` is also a `ListBegin`, but its parent is not
    // value-tagged.
    if (token != token_t::ErrorBegin && parent >= 0 && is_value_node(key_or_value[parent]) &&
        tokens[node_token_ids[parent]] == token_t::ListBegin) {
      auto const [range_begin, range_end] =
        compute_token_range(tokens, token_positions, token_idx, /*include_quote_char=*/false);

      flag  = node_kind::element;
      range = {range_begin, range_end};

      // Mask #2: a literal `null` element is a null element, and gets an empty byte span -- it
      // materializes as a null string with no non-empty-null payload, which the manual list
      // assembly requires. Its category stays `verbatim` (the empty span copies zero bytes),
      // keeping all-clean-but-nulls columns on the raw fast path.
      if (token == token_t::ValueBegin &&
          is_json_null_literal(input_json.data(), range_begin, range_end)) {
        valid = false;
        range = {range_begin, range_begin};
      } else {
        category = classify_token(input_json.data(), token, range_begin, range_end);
        // Same sink as the value path: a refused number inside a nested ELEMENT nullifies its row.
        if (category == token_category::nested &&
            nested_has_rejected_scalar(tokens, token_positions, input_json.data(), token_idx)) {
          category = token_category::rejected;
        }
      }
    }

    element_flag[node_id]       = flag;
    element_ranges[node_id]     = range;
    element_valid[node_id]      = valid;
    element_categories[node_id] = category;
  }
};

}  // namespace

std::unique_ptr<cudf::column> from_json_to_raw_map(cudf::strings_column_view const& input,
                                                   json_parse_options options,
                                                   cuda::stream_ref stream,
                                                   cuda::mr::device_resource_ref mr)
{
  SRJ_FUNC_RANGE();
  if (input.is_empty()) { return make_empty_map(stream, mr); }

  // Concatenate, optionally normalize, tokenize, and classify the input JSON strings. The returned
  // struct owns the concatenated buffer that `preprocessed_input` points into, so it must stay
  // alive for the rest of this function. When testing/debugging, the output can be validated using
  // https://jsonformatter.curiousconcept.com.
  auto const tok                   = tokenize_and_classify(input, options, stream);
  auto const& preprocessed_input   = tok.preprocessed_input;
  auto const& tokens               = tok.tokens;
  auto const& token_positions      = tok.token_positions;
  auto const& should_be_nullified  = tok.should_be_nullified;
  auto const& node_token_ids       = tok.node_token_ids;
  auto const& parent_node_ids      = tok.parent_node_ids;
  auto const& is_key_or_value_node = tok.is_key_or_value_node;

  // Compute the byte range and rendering category for each node. The ranges identify positions to
  // extract nodes from the unified JSON string; the categories drive the Spark-render dispatch.
  auto const classified       = compute_node_ranges_and_categories(preprocessed_input,
                                                             tokens,
                                                             token_positions,
                                                             node_token_ids,
                                                             is_key_or_value_node,
                                                             /*classify_nested_reject=*/true,
                                                             stream);
  auto const& node_ranges     = classified.ranges;
  auto const& node_categories = classified.categories;

  // Both extractions' transform gates, plus the reject and null-value flags, in one fused pass and
  // one sync.
  auto const [keys, values, any_rejected, values_have_null_value] =
    compute_transform_gates({node_kind::key, is_key_or_value_node, node_categories},
                            {node_kind::value, is_key_or_value_node, node_categories},
                            stream);

  auto extracted_keys = extract_keys_or_values(keys,
                                               node_ranges,
                                               node_token_ids,
                                               tokens,
                                               token_positions,
                                               preprocessed_input,
                                               /*attach_null_value_mask=*/false,
                                               stream,
                                               mr);
  // A JSON `null` VALUE keeps its pair but nulls the values-child entry (SQL NULL), so the values
  // extraction attaches the null mask derived from its `null_value` categories -- only when the
  // gate pass saw such a value, since otherwise the mask would be all-valid and thrown away.
  auto extracted_values = extract_keys_or_values(values,
                                                 node_ranges,
                                                 node_token_ids,
                                                 tokens,
                                                 token_positions,
                                                 preprocessed_input,
                                                 values_have_null_value,
                                                 stream,
                                                 mr);
  JNI_EXPECTS(extracted_keys->size() == extracted_values->size(),
              "Invalid key-value pair extraction.");

  // Compute the offsets of the final output lists column.
  auto list_offsets =
    compute_list_offsets(input.size(), parent_node_ids, is_key_or_value_node, stream, mr);

  if (debug_from_json) {
    print_output_spark_map(list_offsets, extracted_keys, extracted_values, stream);
  }

  auto const num_pairs = extracted_keys->size();
  std::vector<std::unique_ptr<cudf::column>> out_keys_vals;
  out_keys_vals.emplace_back(std::move(extracted_keys));
  out_keys_vals.emplace_back(std::move(extracted_values));
  auto structs_col =
    cudf::make_structs_column(num_pairs,
                              std::move(out_keys_vals),
                              0,
                              cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED),
                              stream,
                              mr);

  // The children need no `purge_nonempty_nulls` sanitization: their only nulls are the SQL-NULL
  // value slots, written with empty byte spans by construction. The one row shape that can leave a
  // NON-empty null is a row nullified for a rejected number, and the outer list is sanitized for
  // that case after assembly below.
  std::vector<std::unique_ptr<cudf::column>> list_children;
  list_children.emplace_back(std::move(list_offsets));
  list_children.emplace_back(std::move(structs_col));

  // Row-level bad-record semantics (Spark `from_json`): a value the JSON parser refuses -- a number
  // past its digit cap -- makes the whole record a bad record, so the entire output row is
  // nullified. Folding this into `should_be_nullified` before `create_null_mask` lets the shared
  // row null-mask computation absorb it with the correct `null_count`. Every step is behind
  // `any_rejected`, so an input that rejects nothing launches nothing extra here.
  rmm::device_uvector<NodeIndexT> line_begin_indices(0, stream);
  // Stays empty unless the fold runs, in which case `create_null_mask` computes the list itself.
  auto line_begin_span = cudf::device_span<NodeIndexT const>{};
  if (any_rejected) {
    auto const num_nodes  = node_token_ids.size();
    auto const node_id_it = thrust::counting_iterator<NodeIndexT>(0);

    // Line-begin `StructBegin` node ids, one per input row, sorted by construction. Also handed to
    // `create_null_mask` below so it skips its own identical scan.
    line_begin_indices.resize(num_nodes, stream);
    auto const line_begin_copy_end = copy_if(node_id_it,
                                             node_id_it + num_nodes,
                                             line_begin_indices.begin(),
                                             is_line_begin{tokens, node_token_ids, parent_node_ids},
                                             stream);
    auto const num_line_begin =
      cuda::std::distance(line_begin_indices.begin(), line_begin_copy_end);
    JNI_EXPECTS(num_line_begin == input.size(), "Incorrect count of JSON objects.");
    line_begin_span = cudf::device_span<NodeIndexT const>{line_begin_indices.data(),
                                                          static_cast<std::size_t>(input.size())};

    // A rejected value's row is the last line-begin `StructBegin` id not exceeding it.
    thrust::for_each(
      rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
      node_id_it,
      node_id_it + num_nodes,
      [key_or_value       = is_key_or_value_node.begin(),
       node_categories    = node_categories.begin(),
       line_begin_indices = line_begin_indices.begin(),
       num_rows           = input.size(),
       should_be_nullified =
         should_be_nullified->mutable_view().begin<bool>()] __device__(NodeIndexT const node_id) {
        if (!is_value_node(key_or_value[node_id]) ||
            node_categories[node_id] != token_category::rejected) {
          return;
        }
        nullify_row_flag(should_be_nullified, row_of_node(line_begin_indices, num_rows, node_id));
      });
  }

  auto [null_mask, null_count] = create_null_mask(input.size(),
                                                  should_be_nullified,
                                                  tokens,
                                                  token_positions,
                                                  node_token_ids,
                                                  parent_node_ids,
                                                  line_begin_span,
                                                  stream,
                                                  mr);

  auto result = std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::LIST},
                                               input.size(),
                                               cuda::device_buffer<std::byte>{stream, mr},
                                               std::move(null_mask),
                                               null_count,
                                               std::move(list_children));

  // A row nulled for a rejected number is a well-formed object whose pairs were already
  // materialized, so the outer list can carry non-empty nulls and must be sanitized here. No other
  // row shape this path nullifies has any pairs, which is what keeps the check behind
  // `any_rejected` and the common paths at zero cost.
  if (any_rejected && null_count > 0 && cudf::has_nonempty_nulls(result->view(), stream)) {
    return cudf::purge_nonempty_nulls(result->view(), stream, mr);
  }
  return result;
}

std::unique_ptr<cudf::column> from_json_to_raw_map_array_values(
  cudf::strings_column_view const& input,
  json_parse_options options,
  cuda::stream_ref stream,
  cuda::mr::device_resource_ref mr)
{
  SRJ_FUNC_RANGE();
  if (input.is_empty()) { return make_empty_map_array(stream, mr); }

  // Concatenate, optionally normalize, tokenize, and classify the input JSON (same shared prelude
  // as the string-map path). The returned struct owns the concatenated buffer that
  // `preprocessed_input` points into, so it must stay alive for the rest of this function.
  auto const tok                   = tokenize_and_classify(input, options, stream);
  auto const& preprocessed_input   = tok.preprocessed_input;
  auto const& tokens               = tok.tokens;
  auto const& token_positions      = tok.token_positions;
  auto const& should_be_nullified  = tok.should_be_nullified;
  auto const num_nodes             = tok.num_nodes;
  auto const& node_token_ids       = tok.node_token_ids;
  auto const& parent_node_ids      = tok.parent_node_ids;
  auto const& is_key_or_value_node = tok.is_key_or_value_node;

  // Keys use the shared node-range/category computation; element ranges and categories come from
  // the fused classifier below. Value nodes need no nested-reject walk here: a refused number
  // inside an array element is caught by `element_classify_fn`, and one that IS the value makes it
  // a non-array, which the type-mismatch rule below already nullifies.
  auto const classified       = compute_node_ranges_and_categories(preprocessed_input,
                                                             tokens,
                                                             token_positions,
                                                             node_token_ids,
                                                             is_key_or_value_node,
                                                             /*classify_nested_reject=*/false,
                                                             stream);
  auto const& node_ranges     = classified.ranges;
  auto const& node_categories = classified.categories;

  // Fused classification pass: per node emit the element flag, the de-quoted element byte range,
  // element validity (mask #2), and the rendering category in one transform. Runs before both
  // extractions so their transform gates can be read back with a single sync.
  auto element_flag = rmm::device_uvector<node_kind>(num_nodes, stream);
  auto element_ranges =
    rmm::device_uvector<cuda::std::pair<SymbolOffsetT, SymbolOffsetT>>(num_nodes, stream);
  auto element_valid      = rmm::device_uvector<bool>(num_nodes, stream);
  auto element_categories = rmm::device_uvector<token_category>(num_nodes, stream);
  {
    auto const node_id_it = thrust::counting_iterator<cudf::size_type>(0);
    thrust::for_each(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                     node_id_it,
                     node_id_it + num_nodes,
                     element_classify_fn{preprocessed_input,
                                         tokens,
                                         token_positions,
                                         node_token_ids,
                                         parent_node_ids,
                                         is_key_or_value_node,
                                         element_flag.begin(),
                                         element_ranges.begin(),
                                         element_valid.begin(),
                                         element_categories.begin()});
  }

  // Both extractions' transform gates, plus the reject and null-value flags, in one fused pass and
  // one sync.
  auto const [keys, elements, any_rejected, elements_have_null_value] =
    compute_transform_gates({node_kind::key, is_key_or_value_node, node_categories},
                            {node_kind::element, element_flag, element_categories},
                            stream);
  // `element_classify_fn` records a `null` element in `element_valid` and leaves its category
  // `verbatim`, so the element categories carry no `null_value` and mask #2 below is the only
  // element validity source.
  JNI_EXPECTS(!elements_have_null_value, "Unexpected null-value category on the element path.");

  auto extracted_keys = extract_keys_or_values(keys,
                                               node_ranges,
                                               node_token_ids,
                                               tokens,
                                               token_positions,
                                               preprocessed_input,
                                               /*attach_null_value_mask=*/false,
                                               stream,
                                               mr);

  // Extract element strings with the shared extractor (a 0-null STRING column); attach mask #2.
  auto extracted_elements = extract_keys_or_values(elements,
                                                   element_ranges,
                                                   node_token_ids,
                                                   tokens,
                                                   token_positions,
                                                   preprocessed_input,
                                                   /*attach_null_value_mask=*/false,
                                                   stream,
                                                   mr);
  {
    // Mask #2 over only the selected (element-flagged) nodes, in element document order, matching
    // the order `extract_keys_or_values` emits.
    auto element_validity = rmm::device_uvector<bool>(extracted_elements->size(), stream);
    auto const is_element = cuda::proclaim_return_type<bool>(
      [element_flag = element_flag.begin()] __device__(auto const node_id) {
        return is_element_node(element_flag[node_id]);
      });
    auto const valid_end    = copy_if(element_valid.begin(),
                                   element_valid.end(),
                                   thrust::make_counting_iterator(0),
                                   element_validity.begin(),
                                   is_element,
                                   stream);
    auto const num_elements = cuda::std::distance(element_validity.begin(), valid_end);
    JNI_EXPECTS(num_elements == extracted_elements->size(), "Invalid element validity extraction.");
    if (num_elements > 0) {
      auto [el_mask, el_null_count] = cudf::bools_to_mask(
        cudf::device_span<bool const>(element_validity.data(), num_elements), stream, mr);
      if (el_null_count > 0) {
        extracted_elements->set_null_mask(std::move(*el_mask), el_null_count);
      }
    }
  }

  // Outer list offsets: one slot per input row (shared list-offset computation).
  auto outer_offsets =
    compute_list_offsets(input.size(), parent_node_ids, is_key_or_value_node, stream, mr);

  // Struct/inner-list row count = number of value nodes (one per map pair). In a well-formed map
  // this equals the key count, which is already known on the host for free (column::size() is a
  // noexcept O(1) accessor). The device value-node count is computed only as a debug-build check of
  // that parser invariant, since the equality is the only consumer of the reduction.
  auto const num_values = extracted_keys->size();
#ifndef NDEBUG
  auto const num_value_nodes = static_cast<cudf::size_type>(
    thrust::count_if(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                     is_key_or_value_node.begin(),
                     is_key_or_value_node.end(),
                     cuda::proclaim_return_type<bool>(
                       [] __device__(node_kind const kv) { return is_value_node(kv); })));
  JNI_EXPECTS(num_value_nodes == num_values,
              "Invalid key-value pair extraction for map of arrays.");
#endif

  // Value-node ordinal map: exclusive scan of the value-tagged flag over nodes. A value node's
  // ordinal is its position among value nodes in document order, which matches the key/value
  // extraction order.
  auto value_ordinals = rmm::device_uvector<cudf::size_type>(num_nodes, stream);
  {
    auto const value_flag_it =
      thrust::make_transform_iterator(is_key_or_value_node.begin(),
                                      cuda::proclaim_return_type<cudf::size_type>(
                                        [] __device__(node_kind const kv) -> cudf::size_type {
                                          return is_value_node(kv) ? 1 : 0;
                                        }));
    thrust::exclusive_scan(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                           value_flag_it,
                           value_flag_it + num_nodes,
                           value_ordinals.begin());
  }

  // Inner offsets: per value node, the number of its array elements. Length is `num_values + 1`;
  // a null/scalar/object value is still a value node and contributes a 0-count slot (its inner
  // list is masked null below, but the offset slot must exist).
  auto inner_offsets =
    cuda::device_buffer<cudf::size_type>(stream, mr, num_values + 1, cuda::no_init);
  thrust::uninitialized_fill(
    rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
    inner_offsets.begin(),
    inner_offsets.end(),
    0);
  {
    auto const node_id_it = thrust::counting_iterator<cudf::size_type>(0);
    thrust::for_each(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                     node_id_it,
                     node_id_it + num_nodes,
                     [element_flag   = element_flag.begin(),
                      parent_ids     = parent_node_ids.begin(),
                      value_ordinals = value_ordinals.begin(),
                      counts         = inner_offsets.begin()] __device__(auto const node_id) {
                       if (!is_element_node(element_flag[node_id])) { return; }
                       // The element's parent is the value array's `ListBegin` node.
                       auto const value_node = parent_ids[node_id];
                       auto ref = cuda::atomic_ref<cudf::size_type, cuda::thread_scope_device>{
                         counts[value_ordinals[value_node]]};
                       ref.fetch_add(1, cuda::memory_order_relaxed);
                     });
    thrust::exclusive_scan(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                           inner_offsets.begin(),
                           inner_offsets.end(),
                           inner_offsets.begin());
  }

  // Mask #1 (inner-list validity): per value node, null iff its token is not `ListBegin`
  // (null/scalar/object value). Indexed by value-node ordinal, matching the keys/values order.
  auto inner_valid = rmm::device_uvector<bool>(num_values, stream);
  {
    auto const node_id_it = thrust::counting_iterator<cudf::size_type>(0);
    thrust::for_each(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                     node_id_it,
                     node_id_it + num_nodes,
                     [key_or_value   = is_key_or_value_node.begin(),
                      tokens         = tokens.begin(),
                      node_token_ids = node_token_ids.begin(),
                      value_ordinals = value_ordinals.begin(),
                      inner_valid    = inner_valid.begin()] __device__(auto const node_id) {
                       if (!is_value_node(key_or_value[node_id])) { return; }
                       inner_valid[value_ordinals[node_id]] =
                         tokens[node_token_ids[node_id]] == token_t::ListBegin;
                     });
  }

  // Assemble the inner `List<String>` (the struct's value child) by hand: the public factory would
  // launch a `purge_nonempty_nulls` scan, but the inner list carries nulls by design (mask #1) and
  // its element child has no non-empty nulls.
  auto [inner_mask, inner_null_count] =
    cudf::bools_to_mask(cudf::device_span<bool const>(inner_valid), stream, mr);
  auto inner_offsets_col = std::make_unique<cudf::column>(
    std::move(inner_offsets), cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED), 0);
  std::vector<std::unique_ptr<cudf::column>> inner_list_children;
  inner_list_children.emplace_back(std::move(inner_offsets_col));
  inner_list_children.emplace_back(std::move(extracted_elements));
  auto inner_list = std::make_unique<cudf::column>(
    cudf::data_type{cudf::type_id::LIST},
    num_values,
    cuda::device_buffer<std::byte>{stream, mr},
    inner_null_count > 0 ? std::move(*inner_mask)
                         : cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED),
    inner_null_count > 0 ? inner_null_count : 0,
    std::move(inner_list_children));

  // Struct child: <key STRING, value List<String>>.
  std::vector<std::unique_ptr<cudf::column>> out_keys_vals;
  out_keys_vals.emplace_back(std::move(extracted_keys));
  out_keys_vals.emplace_back(std::move(inner_list));
  auto structs_col =
    cudf::make_structs_column(num_values,
                              std::move(out_keys_vals),
                              0,
                              cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED),
                              stream,
                              mr);

  // Assemble the outer list (row offsets + struct child).
  std::vector<std::unique_ptr<cudf::column>> list_children;
  list_children.emplace_back(std::move(outer_offsets));
  list_children.emplace_back(std::move(structs_col));

  // Line-begin StructBegin node ids, one per input row, sorted by construction. Computed once here
  // and reused by `create_null_mask` below (passed in to skip its identical recomputation).
  rmm::device_uvector<NodeIndexT> line_begin_indices(num_nodes, stream);
  {
    auto const node_id_it          = thrust::counting_iterator<NodeIndexT>(0);
    auto const line_begin_copy_end = copy_if(node_id_it,
                                             node_id_it + num_nodes,
                                             line_begin_indices.begin(),
                                             is_line_begin{tokens, node_token_ids, parent_node_ids},
                                             stream);
    auto const num_line_begin =
      cuda::std::distance(line_begin_indices.begin(), line_begin_copy_end);
    JNI_EXPECTS(num_line_begin == input.size(), "Incorrect count of JSON objects.");
  }

  // Row-level bad-record semantics (Spark `from_json`): a row is nullified if any of its value
  // nodes is a hard type mismatch -- a value that is neither a `ListBegin` (valid array) nor the
  // JSON `null` literal (kept, with a null inner list) -- or if any of its ARRAY ELEMENTS is a
  // number the JSON parser refuses, which makes the whole record a bad record. Folding both into
  // `should_be_nullified` before `create_null_mask` lets the shared row null-mask computation
  // absorb them with the correct `null_count`. A node's row is the last line-begin `StructBegin`
  // id not exceeding it. A rejected number sitting directly as a scalar map VALUE needs no case of
  // its own: it is already a hard type mismatch, and both rules store the same `true`.
  {
    auto const node_id_it = thrust::counting_iterator<NodeIndexT>(0);
    thrust::for_each(
      rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
      node_id_it,
      node_id_it + num_nodes,
      [key_or_value       = is_key_or_value_node.begin(),
       tokens             = tokens.begin(),
       node_token_ids     = node_token_ids.begin(),
       node_ranges        = node_ranges.begin(),
       input_json         = preprocessed_input.data(),
       line_begin_indices = line_begin_indices.begin(),
       num_rows           = input.size(),
       // Init-capture, not a plain capture: `any_rejected` is a structured binding, which not
       // every supported compiler lets a lambda capture directly.
       any_rejected       = any_rejected,
       element_flag       = element_flag.begin(),
       element_categories = element_categories.begin(),
       should_be_nullified =
         should_be_nullified->mutable_view().begin<bool>()] __device__(NodeIndexT const node_id) {
        // `any_rejected` is a host flag, uniform across every thread, so this costs nothing but a
        // predicted branch on the far more common input that rejects no number at all.
        if (any_rejected && is_element_node(element_flag[node_id]) &&
            element_categories[node_id] == token_category::rejected) {
          nullify_row_flag(should_be_nullified, row_of_node(line_begin_indices, num_rows, node_id));
        }
        if (!is_value_node(key_or_value[node_id])) { return; }
        auto const token = tokens[node_token_ids[node_id]];
        if (token == token_t::ListBegin) { return; }  // valid array.
        // Keep the row for a JSON `null` literal value (its inner list becomes null). A JSON STRING
        // "null" is a `StringBegin`, not a `ValueBegin`, so it is a hard mismatch like any other
        // scalar, matching Spark.
        if (token == token_t::ValueBegin) {
          auto const range = node_ranges[node_id];
          if (is_json_null_literal(input_json, range.first, range.second)) { return; }
        }
        // Hard type mismatch (scalar string/number/bool, object, or any non-array, non-null value):
        // nullify the entire row.
        nullify_row_flag(should_be_nullified, row_of_node(line_begin_indices, num_rows, node_id));
      });
  }

  auto [null_mask, null_count] =
    create_null_mask(input.size(),
                     should_be_nullified,
                     tokens,
                     token_positions,
                     node_token_ids,
                     parent_node_ids,
                     cudf::device_span<NodeIndexT const>{line_begin_indices.data(),
                                                         static_cast<std::size_t>(input.size())},
                     stream,
                     mr);

  auto result = std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::LIST},
                                               input.size(),
                                               cuda::device_buffer<std::byte>{stream, mr},
                                               std::move(null_mask),
                                               null_count,
                                               std::move(list_children));

  // A row nulled for a hard value type mismatch, or for a rejected number in one of its arrays,
  // still spans the key/value pairs that were materialized before the fold ran, so the outer list
  // can carry non-empty nulls and must be sanitized here (the children are already empty under
  // their nulls by construction). Gated on a cheap check so the common all-valid / empty-null paths
  // keep the zero-copy build.
  if (null_count > 0 && cudf::has_nonempty_nulls(result->view(), stream)) {
    return cudf::purge_nonempty_nulls(result->view(), stream, mr);
  }
  return result;
}

}  // namespace cudf_spark_jni
