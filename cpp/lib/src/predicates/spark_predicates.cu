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
#include <cudf/null_mask.hpp>
#include <cudf/replace.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/types.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/pinned_memory.hpp>

#include <rmm/device_scalar.hpp>

#include <cuda/atomic>
#include <cuda/buffer>
#include <cuda/hierarchy>
#include <cuda/memory_resource>
#include <cuda/std/cmath>
#include <cuda/std/optional>
#include <cuda/std/type_traits>
#include <cuda/stream>

#include <cudf_spark/predicates.hpp>

#include <cstdint>
#include <memory>
#include <optional>

namespace cudf_spark_jni {
namespace {
using op        = spark_binary_operator;
using id        = cudf::type_id;
using state     = cudf::mask_state;
using resource  = cuda::mr::device_resource_ref;
using view_type = cudf::column_view;

// Scalar validity is checked once on the caller's stream before launch.
template <typename T>
struct broadcast {
  T const* value;
  __device__ cuda::std::optional<T> operator[](cudf::thread_index_type) const { return *value; }
};

template <typename T>
auto input(auto const& operand, cuda::stream_ref stream)
{
  if constexpr (cuda::std::is_same_v<decltype(operand), cudf::scalar const&>) {
    return broadcast<T>{static_cast<cudf::numeric_scalar<T> const&>(operand).data()};
  } else {
    auto view = cudf::column_device_view::create(operand, stream);
    return view->template optional_begin<T>(cudf::nullate::DYNAMIC{operand.has_nulls()});
  }
}

template <typename T>
__device__ auto evaluate(T left, auto right, op kind)
{
  if constexpr (cuda::std::is_floating_point_v<T>) {
    // Spark places every NaN above all numbers and treats all NaNs as equal.
    auto const less = [](T lhs, T rhs) {
      return lhs < rhs || (!cuda::std::isnan(lhs) && cuda::std::isnan(rhs));
    };
    switch (kind) {
      case op::LESS: return less(left, right);
      case op::LESS_EQUAL: return !less(right, left);
      case op::GREATER: return less(right, left);
      case op::GREATER_EQUAL: return !less(left, right);
      default: return left == right || (cuda::std::isnan(left) && cuda::std::isnan(right));
    }
  } else {
    auto const bits     = static_cast<cuda::std::make_unsigned_t<T>>(left);
    auto const distance = right & (sizeof(T) * 8 - 1);
    if (kind == op::SHIFT_LEFT) return static_cast<T>(bits << distance);
    if (kind == op::SHIFT_RIGHT_UNSIGNED) return static_cast<T>(bits >> distance);
    return left >> distance;
  }
}

JNI_KERNEL void compute(
  auto lhs, auto rhs, op kind, int size, auto* out, cudf::bitmask_type* mask, int* valid_count)
{
  auto const i = cuda::gpu_thread.index_as<cudf::thread_index_type>(cuda::grid).x;
  bool valid   = false;
  if (i < size) {
    auto const left  = lhs[i];
    auto const right = rhs[i];
    valid            = left && right;
    if (valid) {
      out[i] = evaluate(*left, *right, kind);
    } else if (kind == op::EQUAL_NULL_SAFE) {
      out[i] = !left && !right;
    }
  }
  if (mask) {
    auto const word = __ballot_sync(0xffffffff, valid);
    if (i < size && i % 32 == 0) { mask[i / 32] = word; }
    int const count = __syncthreads_count(valid);
    if (cuda::gpu_thread.index_as<int>(cuda::block).x == 0) {
      cuda::atomic_ref<int, cuda::thread_scope_device>{*valid_count}.fetch_add(
        count, cuda::memory_order_relaxed);
    }
  }
}

template <typename RHS>
std::unique_ptr<cudf::column> apply(
  view_type const& lhs, RHS const& rhs, op kind, cuda::stream_ref stream, resource mr)
{
  auto const type = lhs.type();
  if (kind == op::COALESCE) {
    JNI_EXPECTS(type == rhs.type() && is_basic_spark_numeric(type), "Expected matching numbers");
    return cudf::replace_nulls(lhs, rhs, stream, mr);
  }
  bool const compare = kind >= op::EQUAL && kind <= op::GREATER_EQUAL;
  if (compare) {
    JNI_EXPECTS(type == rhs.type() && (type.id() == id::FLOAT32 || type.id() == id::FLOAT64),
                "Expected matching floating-point types");
  } else {
    JNI_EXPECTS(kind >= op::SHIFT_LEFT && kind <= op::SHIFT_RIGHT_UNSIGNED &&
                  (type.id() == id::INT32 || type.id() == id::INT64) &&
                  rhs.type().id() == id::INT32,
                "Expected INT32 or INT64 shift with INT32 distance");
  }
  auto const result = compare ? cudf::data_type{id::BOOL8} : type;
  int const size    = lhs.size();
  if (!size) return cudf::make_empty_column(result);
  if constexpr (cuda::std::is_same_v<RHS, cudf::scalar>) {
    if (!rhs.is_valid(stream)) {
      if (kind == op::EQUAL_NULL_SAFE) return cudf::is_null(lhs, stream, mr);
      return cudf::make_numeric_column(result, size, state::ALL_NULL, stream, mr);
    }
  }
  bool const lhs_nulls         = kind != op::EQUAL_NULL_SAFE && lhs.has_nulls();
  bool rhs_nulls               = false;
  view_type const* mask_source = lhs_nulls ? &lhs : nullptr;
  if constexpr (!cuda::std::is_same_v<RHS, cudf::scalar>) {
    rhs_nulls = kind != op::EQUAL_NULL_SAFE && rhs.has_nulls();
    if (rhs_nulls) { mask_source = lhs_nulls ? nullptr : &rhs; }
  }
  bool const count_nulls = lhs_nulls && rhs_nulls;
  auto out               = cudf::make_numeric_column(
    result, size, count_nulls ? state::UNINITIALIZED : state::UNALLOCATED, stream, mr);
  auto view = out->mutable_view();
  std::optional<rmm::device_scalar<int>> count;
  if (count_nulls) { count.emplace(stream).set_value_to_zero_async(stream); }
  auto* valid_count = count ? count->data() : nullptr;
  auto launch =
    [&lhs, &rhs, stream, kind, size, &view, valid_count]<typename T, typename R, typename Out>() {
      auto left  = input<T>(lhs, stream);
      auto right = input<R>(rhs, stream);
      compute<<<(size - 1) / 256 + 1, 256, 0, stream.get()>>>(
        left, right, kind, size, view.data<Out>(), view.null_mask(), valid_count);
      JNI_CHECK_CUDA(stream.get());
    };
  switch (type.id()) {
    case id::FLOAT32: launch.template operator()<float, float, bool>(); break;
    case id::FLOAT64: launch.template operator()<double, double, bool>(); break;
    case id::INT32: launch.template operator()<int32_t, int32_t, int32_t>(); break;
    default: launch.template operator()<int64_t, int32_t, int64_t>();
  }
  if (mask_source) {
    out->set_null_mask(cudf::copy_bitmask(*mask_source, stream, mr), mask_source->null_count());
  } else if (count) {
    // Keep the count readback off pageable host memory.
    cuda::host_buffer<int> host_count(stream, cudf::get_pinned_memory_resource(), 1, cuda::no_init);
    JNI_CUDA_TRY(memcpy_async(host_count.data(), valid_count, sizeof(int), stream));
    stream.sync();
    out->set_null_count(size - host_count[0]);
  }
  return out;
}
}  // namespace

std::unique_ptr<cudf::column> spark_binary_operation(
  view_type const& lhs, view_type const& rhs, op kind, cuda::stream_ref stream, resource mr)
{
  SRJ_FUNC_RANGE();
  JNI_EXPECTS(lhs.size() == rhs.size(), "Mismatched column sizes");
  return apply(lhs, rhs, kind, stream, mr);
}

std::unique_ptr<cudf::column> spark_binary_operation(
  view_type const& lhs, cudf::scalar const& rhs, op kind, cuda::stream_ref stream, resource mr)
{
  SRJ_FUNC_RANGE();
  return apply(lhs, rhs, kind, stream, mr);
}
}  // namespace cudf_spark_jni
