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
#include <cudf/utilities/type_dispatcher.hpp>

#include <rmm/device_scalar.hpp>

#include <cuda/atomic>
#include <cuda/buffer>
#include <cuda/hierarchy>
#include <cuda/memory_resource>
#include <cuda/std/cmath>
#include <cuda/std/optional>
#include <cuda/std/type_traits>
#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <cudf_spark/predicates.hpp>

#include <cstddef>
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
using sp_scalar = spark_scalar;

template <typename T>
struct broadcast {
  T const* value;
  bool const* valid;
  __device__ cuda::std::optional<T> operator[](cudf::thread_index_type) const
  {
    return !valid || *valid ? cuda::std::optional<T>{*value} : cuda::std::nullopt;
  }
};

template <typename T>
auto input(auto const& operand, cuda::stream_ref stream, bool check_device_validity = false)
{
  if constexpr (cuda::std::is_same_v<decltype(operand), cudf::scalar const&>) {
    auto const& scalar = static_cast<cudf::numeric_scalar<T> const&>(operand);
    return broadcast<T>{scalar.data(), check_device_validity ? scalar.validity_data() : nullptr};
  } else {
    auto view = cudf::column_device_view::create(operand, stream);
    return view->template optional_begin<T>(cudf::nullate::DYNAMIC{operand.has_nulls()});
  }
}

void zero_bitmask_padding(cudf::bitmask_type* mask, int size, cuda::stream_ref stream)
{
  auto const logical_words = static_cast<std::size_t>(cudf::num_bitmask_words(size));
  auto const logical_bytes = logical_words * sizeof(cudf::bitmask_type);
  auto const total_bytes   = cudf::bitmask_allocation_size_bytes(size);
  if (total_bytes > logical_bytes) {
    JNI_CUDA_TRY(
      cudaMemsetAsync(mask + logical_words, 0, total_bytes - logical_bytes, stream.get()));
  }
}

cuda::device_buffer<cudf::bitmask_type> copy_null_mask(view_type const& source,
                                                       cuda::stream_ref stream,
                                                       resource mr)
{
  int const size = source.size();
  if (source.offset() != 0) {
    auto mask = cudf::copy_bitmask(source, stream, mr);
    zero_bitmask_padding(mask.data(), size, stream);
    return mask;
  }
  auto mask = cudf::create_null_mask(size, state::UNINITIALIZED, stream, mr);
  auto const logical =
    static_cast<std::size_t>(cudf::num_bitmask_words(size)) * sizeof(cudf::bitmask_type);
  JNI_CUDA_TRY(memcpy_async(mask.data(), source.null_mask(), logical, stream));
  zero_bitmask_padding(mask.data(), size, stream);
  return mask;
}

std::unique_ptr<cudf::column> copy_numeric_column(view_type const& source,
                                                  cuda::stream_ref stream,
                                                  resource mr)
{
  int const size = source.size();
  auto out       = cudf::make_numeric_column(source.type(), size, state::UNALLOCATED, stream, mr);
  auto const elem_bytes  = cudf::size_of(source.type());
  auto const byte_offset = static_cast<std::size_t>(source.offset()) * elem_bytes;
  JNI_CUDA_TRY(memcpy_async(out->mutable_view().head<uint8_t>(),
                            source.head<uint8_t>() + byte_offset,
                            static_cast<std::size_t>(size) * elem_bytes,
                            stream));
  if (source.has_nulls()) {
    out->set_null_mask(copy_null_mask(source, stream, mr), source.null_count());
  }
  return out;
}

template <typename T>
JNI_KERNEL void coalesce_scalar_kernel(auto lhs, T const* rhs, int size, T* out)
{
  auto const i = cuda::gpu_thread.index_as<cudf::thread_index_type>(cuda::grid).x;
  if (i < size) {
    auto const left = lhs[i];
    out[i]          = left ? *left : *rhs;
  }
}

struct coalesce_scalar_dispatcher {
  template <typename T>
    requires(is_basic_spark_numeric<T>())
  void operator()(view_type const& lhs,
                  cudf::scalar const& rhs,
                  int size,
                  cudf::mutable_column_view& view,
                  cuda::stream_ref stream) const
  {
    auto device_lhs   = cudf::column_device_view::create(lhs, stream);
    auto left         = device_lhs->template optional_begin<T>(cudf::nullate::YES{});
    auto const* right = static_cast<cudf::numeric_scalar<T> const&>(rhs).data();
    coalesce_scalar_kernel<<<(size - 1) / 256 + 1, 256, 0, stream.get()>>>(
      left, right, size, view.data<T>());
    JNI_CHECK_CUDA(stream.get());
  }

  template <typename T, typename... Args>
    requires(!is_basic_spark_numeric<T>())
  void operator()(Args&&...) const
  {
    JNI_FAIL("Unsupported type for spark_binary_operation");
  }
};

std::unique_ptr<cudf::column> coalesce_with_valid_scalar(view_type const& lhs,
                                                         cudf::scalar const& rhs,
                                                         cuda::stream_ref stream,
                                                         resource mr)
{
  int const size = lhs.size();
  auto out       = cudf::make_numeric_column(lhs.type(), size, state::UNALLOCATED, stream, mr);
  auto view      = out->mutable_view();
  cudf::type_dispatcher(lhs.type(), coalesce_scalar_dispatcher{}, lhs, rhs, size, view, stream);
  return out;
}

template <typename RHS>
std::unique_ptr<cudf::column> apply_coalesce(view_type const& lhs,
                                             RHS const& rhs,
                                             std::optional<bool> rhs_validity,
                                             cuda::stream_ref stream,
                                             resource mr)
{
  auto const type = lhs.type();
  JNI_EXPECTS(type == rhs.type() && is_basic_spark_numeric(type), "Expected matching numbers");
  if (lhs.is_empty()) { return cudf::make_empty_column(type); }
  if (!lhs.has_nulls()) { return copy_numeric_column(lhs, stream, mr); }
  if constexpr (cuda::std::is_same_v<RHS, cudf::scalar>) {
    bool const rhs_valid = rhs_validity ? *rhs_validity : rhs.is_valid(stream);
    if (!rhs_valid) { return copy_numeric_column(lhs, stream, mr); }
    return coalesce_with_valid_scalar(lhs, rhs, stream, mr);
  } else {
    auto out = cudf::replace_nulls(lhs, rhs, stream, mr);
    if (out->nullable()) {
      zero_bitmask_padding(out->mutable_view().null_mask(), lhs.size(), stream);
    }
    return out;
  }
}

template <typename T>
__device__ auto evaluate(T left, auto right, op kind)
{
  if constexpr (cuda::std::is_floating_point_v<T>) {
    // Spark places every NaN above all numbers and treats all NaNs as equal.
    auto const less = [](T lhs, T rhs) -> bool {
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

JNI_KERNEL void compute(auto lhs,
                        auto rhs,
                        op kind,
                        int size,
                        int mask_words,
                        auto* out,
                        cudf::bitmask_type* mask,
                        int* valid_count)
{
  auto const i = cuda::gpu_thread.index_as<cudf::thread_index_type>(cuda::grid).x;
  bool valid   = false;
  if (i < size) {
    auto const left  = lhs[i];
    auto const right = rhs[i];
    valid            = left && right;
    using out_type   = cuda::std::remove_pointer_t<decltype(out)>;
    out[i]           = valid ? evaluate(*left, *right, kind)
                             : static_cast<out_type>(kind == op::EQUAL_NULL_SAFE && !left && !right);
  }
  if (!mask) { return; }
  auto const word = __ballot_sync(0xFFFF'FFFFU, valid);
  if (i < size && i % 32 == 0) { mask[i / 32] = word; }
  if (int const pad = (size - 1) / 32 + 1 + static_cast<int>(i); i < 256 && pad < mask_words) {
    mask[pad] = 0;
  }
  if (valid_count) {
    int const count = __syncthreads_count(valid);
    if (cuda::gpu_thread.index_as<int>(cuda::block).x == 0) {
      cuda::atomic_ref<int, cuda::thread_scope_device>{*valid_count}.fetch_add(
        count, cuda::memory_order_relaxed);
    }
  }
}

template <typename T>
constexpr bool is_compute_lhs_type()
{
  return is_basic_spark_numeric<T>() && sizeof(T) >= sizeof(int32_t);
}

struct compute_dispatcher {
  template <typename T, typename RHS>
    requires(is_compute_lhs_type<T>())
  void operator()(view_type const& lhs,
                  RHS const& rhs,
                  op kind,
                  cudf::mutable_column_view& view,
                  int* valid_count,
                  bool check_device_rhs_validity,
                  cuda::stream_ref stream) const
  {
    using right_type      = cuda::std::conditional_t<cuda::std::is_floating_point_v<T>, T, int32_t>;
    using out_type        = cuda::std::conditional_t<cuda::std::is_floating_point_v<T>, bool, T>;
    int const size        = lhs.size();
    auto const mask_words = static_cast<int>(cudf::bitmask_allocation_size_words(size));
    auto left             = input<T>(lhs, stream);
    auto right            = input<right_type>(rhs, stream, check_device_rhs_validity);
    compute<<<(size - 1) / 256 + 1, 256, 0, stream.get()>>>(
      left, right, kind, size, mask_words, view.data<out_type>(), view.null_mask(), valid_count);
    JNI_CHECK_CUDA(stream.get());
  }

  template <typename T, typename... Args>
    requires(!is_compute_lhs_type<T>())
  void operator()(Args&&...) const
  {
    JNI_FAIL("Unsupported type for spark_binary_operation");
  }
};

cudf::data_type validate_compute_types(cudf::data_type lhs_type, cudf::data_type rhs_type, op kind)
{
  if (kind >= op::EQUAL && kind <= op::GREATER_EQUAL) {
    JNI_EXPECTS(
      lhs_type == rhs_type && (lhs_type.id() == id::FLOAT32 || lhs_type.id() == id::FLOAT64),
      "Expected matching floating-point types");
    return cudf::data_type{id::BOOL8};
  }
  JNI_EXPECTS(kind >= op::SHIFT_LEFT && kind <= op::SHIFT_RIGHT_UNSIGNED &&
                (lhs_type.id() == id::INT32 || lhs_type.id() == id::INT64) &&
                rhs_type.id() == id::INT32,
              "Expected INT32 or INT64 shift with INT32 distance");
  return lhs_type;
}

enum class scalar_rhs_mode { VALID, DEVICE_VALIDITY, KNOWN_NULL };

scalar_rhs_mode classify_scalar_rhs(cudf::scalar const& rhs,
                                    op kind,
                                    std::optional<bool> rhs_validity,
                                    cuda::stream_ref stream)
{
  if (kind == op::EQUAL_NULL_SAFE && !rhs_validity.has_value()) {
    return scalar_rhs_mode::DEVICE_VALIDITY;
  }
  bool const rhs_valid = rhs_validity ? *rhs_validity : rhs.is_valid(stream);
  return rhs_valid ? scalar_rhs_mode::VALID : scalar_rhs_mode::KNOWN_NULL;
}

std::unique_ptr<cudf::column> resolve_null_scalar_output(
  view_type const& lhs, cudf::data_type result, op kind, cuda::stream_ref stream, resource mr)
{
  if (kind == op::EQUAL_NULL_SAFE) { return cudf::is_null(lhs, stream, mr); }
  return cudf::make_numeric_column(result, lhs.size(), state::ALL_NULL, stream, mr);
}

cudf::size_type single_operand_null_count(view_type const& lhs, auto const& rhs, bool lhs_nulls)
{
  if constexpr (cuda::std::is_same_v<decltype(rhs), cudf::scalar const&>) {
    return lhs.null_count();
  } else {
    return lhs_nulls ? lhs.null_count() : rhs.null_count();
  }
}

template <typename RHS>
std::unique_ptr<cudf::column> apply(view_type const& lhs,
                                    RHS const& rhs,
                                    op kind,
                                    std::optional<bool> rhs_validity,
                                    cuda::stream_ref stream,
                                    resource mr)
{
  if (kind == op::COALESCE) { return apply_coalesce(lhs, rhs, rhs_validity, stream, mr); }
  auto const result = validate_compute_types(lhs.type(), rhs.type(), kind);
  int const size    = lhs.size();
  if (!size) { return cudf::make_empty_column(result); }
  bool check_device_rhs_validity = false;
  if constexpr (cuda::std::is_same_v<RHS, cudf::scalar>) {
    auto const mode = classify_scalar_rhs(rhs, kind, rhs_validity, stream);
    if (mode == scalar_rhs_mode::KNOWN_NULL) {
      return resolve_null_scalar_output(lhs, result, kind, stream, mr);
    }
    check_device_rhs_validity = (mode == scalar_rhs_mode::DEVICE_VALIDITY);
  }
  bool const lhs_nulls = kind != op::EQUAL_NULL_SAFE && lhs.has_nulls();
  bool rhs_nulls       = false;
  if constexpr (!cuda::std::is_same_v<RHS, cudf::scalar>) {
    rhs_nulls = kind != op::EQUAL_NULL_SAFE && rhs.has_nulls();
  }
  bool const has_nulls   = lhs_nulls || rhs_nulls;
  bool const count_nulls = lhs_nulls && rhs_nulls;
  auto out               = cudf::make_numeric_column(
    result, size, has_nulls ? state::UNINITIALIZED : state::UNALLOCATED, stream, mr);
  auto view = out->mutable_view();
  std::optional<rmm::device_scalar<int>> count;
  if (count_nulls) { count.emplace(stream).set_value_to_zero_async(stream); }
  auto* valid_count = count ? count->data() : nullptr;
  cudf::type_dispatcher(lhs.type(),
                        compute_dispatcher{},
                        lhs,
                        rhs,
                        kind,
                        view,
                        valid_count,
                        check_device_rhs_validity,
                        stream);
  if (count) {
    // Keep the count readback off pageable host memory.
    cuda::host_buffer<int> host_count(stream, cudf::get_pinned_memory_resource(), 1, cuda::no_init);
    JNI_CUDA_TRY(memcpy_async(host_count.data(), valid_count, sizeof(int), stream));
    stream.sync();
    out->set_null_count(size - host_count[0]);
  } else if (has_nulls) {
    out->set_null_count(single_operand_null_count(lhs, rhs, lhs_nulls));
  }
  return out;
}
}  // namespace

std::unique_ptr<cudf::column> spark_binary_operation(
  view_type const& lhs, view_type const& rhs, op kind, cuda::stream_ref stream, resource mr)
{
  SRJ_FUNC_RANGE();
  JNI_EXPECTS(lhs.size() == rhs.size(), "Mismatched column sizes");
  return apply(lhs, rhs, kind, std::nullopt, stream, mr);
}

std::unique_ptr<cudf::column> spark_binary_operation(
  view_type const& lhs, cudf::scalar const& rhs, op kind, cuda::stream_ref stream, resource mr)
{
  SRJ_FUNC_RANGE();
  return apply(lhs, rhs, kind, std::nullopt, stream, mr);
}

std::unique_ptr<cudf::column> spark_binary_operation(
  view_type const& lhs, sp_scalar rhs, op kind, cuda::stream_ref stream, resource mr)
{
  SRJ_FUNC_RANGE();
  return apply(lhs, rhs.value, kind, rhs.is_valid, stream, mr);
}
}  // namespace cudf_spark_jni
