// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "definitions.hpp"
#include "utilities.hpp"

#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/detail/device_scalar.hpp>
#include <cudf/detail/iterator.cuh>
#include <cudf/detail/operators/comparison.cuh>
#include <cudf/replace.hpp>
#include <cudf/unary.hpp>

#include <cuda/std/type_traits>

#include <cudf_spark/predicates.hpp>

#include <optional>

namespace cudf_spark_jni {
namespace {
using op        = spark_binary_operator;
using id        = cudf::type_id;
using state     = cudf::mask_state;
using resource  = cuda::mr::device_resource_ref;
using view_type = cudf::column_view;

template <typename T>
auto input(auto const& c, cuda::stream_ref stream)
{
  if constexpr (cuda::std::is_same_v<decltype(c), cudf::scalar const&>) {
    return cudf::detail::make_optional_iterator<T>(c, cudf::nullate::NO{});
  } else {
    auto view = cudf::column_device_view::create(c, stream);
    return view->template optional_begin<T>(cudf::nullate::DYNAMIC{c.has_nulls()});
  }
}

template <typename T>
__device__ auto evaluate(T x, auto y, op kind)
{
  if constexpr (cuda::std::is_floating_point_v<T>) {
    using cudf::detail::ops::totally_ordered_less;
    switch (kind) {
      case op::LESS: return totally_ordered_less(x, y);
      case op::LESS_EQUAL: return !totally_ordered_less(y, x);
      case op::GREATER: return totally_ordered_less(y, x);
      case op::GREATER_EQUAL: return !totally_ordered_less(x, y);
      default: return cudf::detail::ops::totally_ordered_equal(x, y);
    }
  } else {
    auto const bits     = static_cast<cuda::std::make_unsigned_t<T>>(x);
    auto const distance = y & (sizeof(T) * 8 - 1);
    if (kind == op::SHIFT_LEFT) return static_cast<T>(bits << distance);
    if (kind == op::SHIFT_RIGHT_UNSIGNED) return static_cast<T>(bits >> distance);
    return x >> distance;
  }
}

JNI_KERNEL void compute(
  auto a, auto b, op kind, int n, auto* out, cudf::bitmask_type* mask, int* valid_count)
{
  int const i = blockIdx.x * blockDim.x + threadIdx.x;
  bool valid  = false;
  if (i < n) {
    auto const x = a[i];
    auto const y = b[i];
    valid        = x && y;
    if (valid) {
      out[i] = evaluate(*x, *y, kind);
    } else if (kind == op::EQUAL_NULL_SAFE) {
      out[i] = !x && !y;
    }
  }
  if (mask) {
    auto const word = __ballot_sync(0xffffffff, valid);
    if (i < n && i % 32 == 0) { mask[i / 32] = word; }
    int const count = __syncthreads_count(valid);
    if (threadIdx.x == 0) { atomicAdd(valid_count, count); }
  }
}

template <typename RHS>
std::unique_ptr<cudf::column> apply(
  view_type const& a, RHS const& b, op kind, cuda::stream_ref stream, resource mr)
{
  auto const type = a.type();
  if (kind == op::COALESCE) {
    JNI_EXPECTS(type == b.type() && is_basic_spark_numeric(type), "Expected matching numbers");
    return cudf::replace_nulls(a, b, stream, mr);
  }
  bool const compare = kind >= op::EQUAL && kind <= op::GREATER_EQUAL;
  if (compare) {
    JNI_EXPECTS(type == b.type() && (type.id() == id::FLOAT32 || type.id() == id::FLOAT64),
                "Expected matching floating-point types");
  } else {
    JNI_EXPECTS(kind >= op::SHIFT_LEFT && kind <= op::SHIFT_RIGHT_UNSIGNED &&
                  (type.id() == id::INT32 || type.id() == id::INT64) && b.type().id() == id::INT32,
                "Expected INT32 or INT64 shift with INT32 distance");
  }
  auto const result = compare ? cudf::data_type{id::BOOL8} : type;
  int const n       = a.size();
  if (!n) return cudf::make_empty_column(result);
  bool nullable = a.has_nulls();
  if constexpr (cuda::std::is_same_v<RHS, cudf::scalar>) {
    if (!b.is_valid(stream)) {
      if (kind == op::EQUAL_NULL_SAFE) return cudf::is_null(a, stream, mr);
      return cudf::make_numeric_column(result, n, state::ALL_NULL, stream, mr);
    }
  } else {
    nullable = nullable || b.has_nulls();
  }
  nullable = nullable && kind != op::EQUAL_NULL_SAFE;
  auto out = cudf::make_numeric_column(
    result, n, nullable ? state::UNINITIALIZED : state::UNALLOCATED, stream, mr);
  auto view = out->mutable_view();
  std::optional<cudf::detail::device_scalar<int>> count;
  if (nullable) count.emplace(stream);
  auto launch = [&]<typename T, typename R, typename Out>() {
    auto x = input<T>(a, stream);
    auto y = input<R>(b, stream);
    if (count) JNI_CUDA_TRY(cudaMemsetAsync(count->data(), 0, sizeof(int), stream.get()));
    compute<<<(n - 1) / 256 + 1, 256, 0, stream.get()>>>(
      x, y, kind, n, view.data<Out>(), view.null_mask(), nullable ? count->data() : nullptr);
    JNI_CHECK_CUDA(stream.get());
  };
  switch (type.id()) {
    case id::FLOAT32: launch.template operator()<float, float, bool>(); break;
    case id::FLOAT64: launch.template operator()<double, double, bool>(); break;
    case id::INT32: launch.template operator()<int32_t, int32_t, int32_t>(); break;
    default: launch.template operator()<int64_t, int32_t, int64_t>();
  }
  if (nullable) out->set_null_count(n - count->value(stream));
  return out;
}
}  // namespace

std::unique_ptr<cudf::column> spark_binary_operation(
  view_type const& lhs, view_type const& rhs, op kind, cuda::stream_ref stream, resource mr)
{
  JNI_EXPECTS(lhs.size() == rhs.size(), "Mismatched column sizes");
  return apply(lhs, rhs, kind, stream, mr);
}

std::unique_ptr<cudf::column> spark_binary_operation(
  view_type const& lhs, cudf::scalar const& rhs, op kind, cuda::stream_ref stream, resource mr)
{
  return apply(lhs, rhs, kind, stream, mr);
}
}  // namespace cudf_spark_jni
