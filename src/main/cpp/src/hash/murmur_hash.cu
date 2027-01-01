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
#include "integer_utils.cuh"
#include "murmur_hash.cuh"
#include "nvtx_ranges.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/detail/row_operator/hashing.cuh>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/table/table_device_view.cuh>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/exec_policy.hpp>

#include <cuda/functional>
#include <cuda/memory_resource>
#include <cuda/std/functional>
#include <cuda/std/numeric>
#include <cuda/std/type_traits>
#include <cuda/stream>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/tabulate.h>

namespace cudf_spark_jni {

namespace {

/**
 * @brief Computes the hash value of a row in the given table.
 *
 * This functor uses Spark conventions for Murmur hashing, which differs from
 * the Murmur implementation used in the rest of libcudf. These differences
 * include:
 * - Serially using the output hash as an input seed for the next item
 * - Ignorance of null values
 *
 * The serial use of hashes as seeds means that data of different nested types
 * can exhibit hash collisions. For example, a row of an integer column
 * containing a 1 will have the same hash as a lists column of integers
 * containing a list of [1] and a struct column of a single integer column
 * containing a struct of {1}.
 *
 * As a consequence of ignoring null values, inputs like [1], [1, null], and
 * [null, 1] have the same hash (an expected hash collision). This kind of
 * collision can also occur across a table of nullable columns and with nulls
 * in structs ({1, null} and {null, 1} have the same hash). The seed value (the
 * previous element's hash value) is returned as the hash if an element is
 * null.
 *
 * For additional differences such as special tail processing and decimal type
 * handling, refer to the SparkMurmurHash3_32 functor.
 *
 * @tparam hash_function Hash functor to use for hashing elements. Must be SparkMurmurHash3_32.
 * @tparam Nullate A cudf::nullate type describing whether to check for nulls.
 */
template <template <typename> class hash_function, typename Nullate>
class murmur_device_row_hasher {
  friend class cudf::detail::row::hash::row_hasher;  ///< Allow row_hasher to access private
                                                     ///< members.

 public:
  /**
   * @brief Return the hash value of a row in the given table.
   *
   * @param row_index The row index to compute the hash value of
   * @return The hash value of the row
   */
  __device__ auto operator()(cudf::size_type row_index) const noexcept
  {
    return cuda::std::accumulate(
      _table.begin(),
      _table.end(),
      _seed,
      cuda::proclaim_return_type<murmur_hash_value_type>(
        [row_index, nulls = this->_check_nulls] __device__(auto hash, auto column) {
          return cudf::type_dispatcher(
            column.type(), element_hasher_adapter<hash_function>{nulls, hash}, column, row_index);
        }));
  }

 private:
  /**
   * @brief Computes the hash value of an element in the given column.
   *
   * When the column is non-nested, this is a simple wrapper around the element hasher.
   * When the column is nested, this uses a seed value to serially compute each
   * nested element, with the output hash becoming the seed for the next value.
   * This requires constructing a new hash functor for each nested element,
   * using the new seed from the previous element's hash. The hash of a null
   * element is the input seed (the previous element's hash). A DICTIONARY32 element, at the top
   * level or nested, is hashed as its STRING key.
   */
  template <template <typename> class hash_fn>
  class element_hasher_adapter {
   public:
    using hash_functor = dictionary_aware_element_hasher<hash_fn, Nullate>;
    using result_type  = typename hash_functor::result_type;

    __device__ element_hasher_adapter(Nullate check_nulls, result_type seed) noexcept
      : _check_nulls(check_nulls), _seed(seed)
    {
    }

    template <typename T>
      requires(not cudf::concepts::nested<T>)
    __device__ murmur_hash_value_type operator()(cudf::column_device_view const& col,
                                                 cudf::size_type row_index) const noexcept
    {
      auto const hasher = hash_functor{_check_nulls, _seed, _seed};
      return hasher.template operator()<T>(col, row_index);
    }

    template <cudf::concepts::nested T>
    __device__ murmur_hash_value_type operator()(cudf::column_device_view const& col,
                                                 cudf::size_type row_index) const noexcept
    {
      cudf::column_device_view curr_col = col.slice(row_index, 1);
      while (curr_col.type().id() == cudf::type_id::STRUCT ||
             curr_col.type().id() == cudf::type_id::LIST) {
        if (curr_col.type().id() == cudf::type_id::STRUCT) {
          if (curr_col.num_child_columns() == 0) { return _seed; }
          // Non-empty structs are assumed to be decomposed and contain only one child
          curr_col = cudf::structs_column_device_view(curr_col).get_sliced_child(0);
        } else if (curr_col.type().id() == cudf::type_id::LIST) {
          curr_col = cudf::lists_column_device_view(curr_col).get_sliced_child();
        }
      }

      return cuda::std::accumulate(
        thrust::counting_iterator(0),
        thrust::counting_iterator(curr_col.size()),
        _seed,
        [curr_col, nulls = this->_check_nulls] __device__(auto hash, auto element_index) {
          auto const hasher = hash_functor{nulls, hash, hash};
          return cudf::type_dispatcher<cudf::detail::dispatch_void_if_nested>(
            curr_col.type(), hasher, curr_col, element_index);
        });
    }

    Nullate const _check_nulls;  ///< Whether to check for nulls
    result_type const _seed;     ///< The seed to use for hashing, also returned for null elements
  };

  using result_type = typename element_hasher_adapter<hash_function>::result_type;

  JNI_HOST_DEVICE murmur_device_row_hasher(Nullate check_nulls,
                                           cudf::table_device_view t,
                                           result_type seed = cudf::DEFAULT_HASH_SEED) noexcept
    : _check_nulls{check_nulls}, _table{t}, _seed(seed)
  {
    // Error out if passed an unsupported hash_function
    static_assert(cuda::std::is_base_of_v<MurmurHash3_32<int>, hash_function<int>>,
                  "murmur_device_row_hasher only supports the MurmurHash3_32 hash function");
  }

  Nullate const _check_nulls;
  cudf::table_device_view const _table;
  result_type const _seed;
};

void check_hash_compatibility(cudf::table_view const& input)
{
  using column_checker_fn_t = std::function<void(cudf::column_view const&)>;

  column_checker_fn_t check_column = [&](cudf::column_view const& c) {
    if (c.type().id() == cudf::type_id::LIST) {
      auto const& list_col = cudf::lists_column_view(c);
      JNI_EXPECTS(list_col.child().type().id() != cudf::type_id::STRUCT,
                  "Cannot compute hash of a table with a LIST of STRUCT columns.");
      check_column(list_col.child());
    } else if (c.type().id() == cudf::type_id::STRUCT) {
      for (auto child = c.child_begin(); child != c.child_end(); ++child) {
        check_column(*child);
      }
    }
  };

  for (cudf::column_view const& c : input) {
    check_column(c);
  }
}

template <typename OutputTransform>
std::unique_ptr<cudf::column> murmur_hash3_32_impl(cudf::table_view const& input,
                                                   uint32_t seed,
                                                   OutputTransform transform,
                                                   cuda::stream_ref stream,
                                                   cuda::mr::device_resource_ref mr)
{
  auto output =
    cudf::make_numeric_column(cudf::data_type(cudf::type_to_id<murmur_hash_value_type>()),
                              input.num_rows(),
                              cudf::mask_state::UNALLOCATED,
                              stream,
                              mr);

  // Non-STRING dictionary keys are rejected even when there is nothing to hash
  check_dictionaries_hashable(input);

  // Return early if there's nothing to hash
  if (input.num_columns() == 0 || input.num_rows() == 0) { return output; }

  // Lists of structs are not supported
  check_hash_compatibility(input);

  bool const nullable = has_nested_nulls(input);
  auto const row_hasher =
    cudf::detail::row::hash::row_hasher(input, stream, cudf::get_current_device_resource_ref());
  auto output_view = output->mutable_view();

  auto const hasher =
    row_hasher.device_hasher<MurmurHash3_32, murmur_device_row_hasher>(nullable, seed);
  thrust::tabulate(
    rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
    output_view.begin<murmur_hash_value_type>(),
    output_view.end<murmur_hash_value_type>(),
    [hasher, transform] __device__(cudf::size_type row) { return transform(hasher(row)); });

  return output;
}

}  // namespace

std::unique_ptr<cudf::column> murmur_hash3_32(cudf::table_view const& input,
                                              uint32_t seed,
                                              cuda::stream_ref stream,
                                              cuda::mr::device_resource_ref mr)
{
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
      return integer_utils::floor_mod(hash, num_partitions);
    },
    stream,
    mr);
}

}  // namespace cudf_spark_jni
