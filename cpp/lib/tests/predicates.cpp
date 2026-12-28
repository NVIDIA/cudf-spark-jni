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

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/cudf_gtest.hpp>
#include <cudf_test/default_stream.hpp>
#include <cudf_test/memory_resource_utilities.hpp>
#include <cudf_test/type_list_utilities.hpp>

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/copying.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/utilities/error.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/mr/callback_memory_resource.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <cuda/std/type_traits>
#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <cudf_spark/predicates.hpp>

#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

namespace {
using op = cudf_spark_jni::spark_binary_operator;
using cudf_spark_jni::spark_binary_operation;
template <typename T>
using col = cudf::test::fixed_width_column_wrapper<T>;

struct Predicates : cudf::test::BaseFixture {
  rmm::cuda_stream stream{rmm::cuda_stream::flags::non_blocking};

  void check(cudf::column_view lhs, auto const& rhs, op kind, cudf::column_view expected)
  {
    cudf::test::get_default_stream().sync();
    auto output_mr = rmm::mr::statistics_resource_adaptor{mr()};
    auto result    = spark_binary_operation(lhs, rhs, kind, stream, output_mr);
    stream.synchronize();
    EXPECT_EQ(expected.null_count(), result->null_count());
    EXPECT_EQ(output_mr.get_bytes_counter().value, result->alloc_size());
    if (!expected.nullable() && kind != op::COALESCE) { EXPECT_FALSE(result->nullable()); }
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, *result);
  }

  // Each run of the Cartesian product is also one scalar broadcast. Last entries are null.
  template <typename Out, typename T, typename R>
  void matrix(std::vector<T> left_values, std::vector<R> right_values, op kind, auto oracle)
  {
    int const width = left_values.size();
    std::vector<T> left(1);
    std::vector<R> right(3);
    std::vector<bool> left_valid(1);
    std::vector<bool> right_valid(3);
    std::vector<bool> valid;
    std::vector<Out> values;
    for (int j = 0; j < int(right_values.size()); ++j) {
      for (int i = 0; i < width; ++i) {
        left.push_back(left_values[i]);
        right.push_back(right_values[j]);
        left_valid.push_back(i != width - 1);
        right_valid.push_back(j != int(right_values.size()) - 1);
        valid.push_back(left_valid.back() && right_valid.back());
        values.push_back(oracle(i, j));
      }
    }
    col<T> lhs(left.begin(), left.end(), left_valid.begin());
    col<R> rhs(right.begin(), right.end(), right_valid.begin());
    auto expected  = kind == op::EQUAL_NULL_SAFE
                       ? col<Out>(values.begin(), values.end())
                       : col<Out>(values.begin(), values.end(), valid.begin());
    int const size = values.size();
    auto lhs_view  = cudf::slice(lhs, {1, size + 1}).front();
    check(lhs_view, cudf::slice(rhs, {3, size + 3}).front(), kind, expected);
    check(col<T>{}, col<R>{}, kind, col<Out>{});
    for (int j = 0; j < int(right_values.size()); ++j) {
      cudf::numeric_scalar<R> scalar(right_values[j], j != int(right_values.size()) - 1, stream);
      auto rows = cudf::slice(expected, {j * width, (j + 1) * width});
      check(cudf::slice(lhs_view, {0, width}).front(), scalar, kind, rows.front());
      check(col<T>{}, scalar, kind, col<Out>{});
    }
  }

  template <typename T>
  void comparisons()
  {
    using limits   = std::numeric_limits<T>;
    auto const inf = limits::infinity();
    std::vector<T> data{
      -inf, -1.5, -0., 0., 1.5, inf, limits::quiet_NaN(), limits::signaling_NaN(), 0};
    static constexpr std::array rank{0, 1, 2, 2, 3, 4, 5, 5, 6};
    auto const equal = [](int i, int j) { return rank[i] == rank[j]; };
    matrix<bool>(data, data, op::EQUAL, equal);
    matrix<bool>(data, data, op::EQUAL_NULL_SAFE, equal);
    matrix<bool>(data, data, op::LESS, [](int i, int j) { return rank[i] < rank[j]; });
    matrix<bool>(data, data, op::LESS_EQUAL, [](int i, int j) { return rank[i] <= rank[j]; });
    matrix<bool>(data, data, op::GREATER, [](int i, int j) { return rank[i] > rank[j]; });
    matrix<bool>(data, data, op::GREATER_EQUAL, [](int i, int j) { return rank[i] >= rank[j]; });
  }

  template <typename T>
  void shifts()
  {
    using enum op;
    using U = cuda::std::make_unsigned_t<T>;
    std::vector<T> inputs{std::numeric_limits<T>::min(), -3, 5, 0};
    std::vector<int> steps{0, 1, 31, 32, 33, 63, 64, -1, INT32_MIN, INT32_MAX, 0};
    for (auto kind : {SHIFT_LEFT, SHIFT_RIGHT, SHIFT_RIGHT_UNSIGNED}) {
      matrix<T>(inputs, steps, kind, [&inputs, &steps, kind](int i, int j) -> T {
        auto const distance = unsigned(steps[j]) % std::numeric_limits<U>::digits;
        if (kind == SHIFT_LEFT) return U(inputs[i]) << distance;
        if (kind == SHIFT_RIGHT) return inputs[i] >> distance;
        return U(inputs[i]) >> distance;
      });
    }
  }
};

TEST_F(Predicates, NonNullable)
{
  col<float> floats{1, 3};
  check(floats, col<float>{2, 2}, op::LESS, col<bool>{true, false});
  check(floats, cudf::numeric_scalar<float>{2, true, stream}, op::LESS, col<bool>{true, false});
  col<int> integers{1, 3};
  check(integers, col<int>{1, 2}, op::SHIFT_LEFT, col<int>{2, 12});
  check(integers, cudf::numeric_scalar<int>{1, true, stream}, op::SHIFT_LEFT, col<int>{2, 6});
}

TEST_F(Predicates, CartesianProducts)
{
  comparisons<float>();
  comparisons<double>();
  shifts<int32_t>();
  shifts<int64_t>();
  check(col<int>{1, 2}, col<int>{{1, 0}, {1, 0}}, op::SHIFT_LEFT, col<int>{{2, 0}, {1, 0}});
}

TEST_F(Predicates, MultiBlockValidity)
{
  for (int const size : {257, 513}) {
    SCOPED_TRACE(size);
    std::vector<int> values(size);
    std::vector<int> distances(size, 1);
    std::vector<int> shifted(size);
    std::vector<bool> left_valid(size, true);
    std::vector<bool> right_valid(size, true);
    std::vector<bool> both_valid(size, true);
    for (int i = 0; i < size; ++i) {
      values[i]  = i;
      shifted[i] = i * 2;
    }
    // Straddle warp and block boundaries, including the last partial block.
    for (int const i : {31, 32, 255, 256, 257, 512}) {
      if (i < size) { left_valid[i] = false; }
    }
    for (int const i : {0, 31, 64, 255, 256, 300}) {
      if (i < size) { right_valid[i] = false; }
    }
    for (int i = 0; i < size; ++i) {
      both_valid[i] = left_valid[i] && right_valid[i];
    }
    col<int> input(values.begin(), values.end(), left_valid.begin());
    col<int> rhs(distances.begin(), distances.end(), right_valid.begin());
    col<int> single_expected(shifted.begin(), shifted.end(), left_valid.begin());
    col<int> pair_expected(shifted.begin(), shifted.end(), both_valid.begin());
    check(input, cudf::numeric_scalar<int>{1, true, stream}, op::SHIFT_LEFT, single_expected);
    check(input, rhs, op::SHIFT_LEFT, pair_expected);
  }
}

TEST_F(Predicates, SingleOperandMaskSkipsCounting)
{
  col<float> nullable_raw({9, 1, 2, 3, 4}, {0, 1, 0, 1, 0});
  auto const nullable = cudf::slice(nullable_raw, {1, 5}).front();
  col<float> non_null{2, 2, 2, 2};
  col<float> valid_masked({2, 2, 2, 2}, {1, 1, 1, 1});
  cudf::numeric_scalar<float> scalar{2, true, stream};
  col<bool> lhs_expected({true, false, false, false}, {1, 0, 1, 0});
  col<bool> rhs_expected({false, false, true, false}, {1, 0, 1, 0});
  col<bool> both_expected({false, false, false, false}, {1, 0, 1, 0});
  cudf::test::get_default_stream().sync();
  stream.synchronize();

  rmm::mr::cuda_async_memory_resource upstream;
  cuda::stream_ref const expected_stream{stream};
  auto allocate = [&upstream, expected_stream](
                    cuda::stream_ref active, auto bytes, auto align, auto) {
    EXPECT_EQ(active.get(), expected_stream.get());
    auto ptr = upstream.allocate(active, bytes, align);
    EXPECT_CUDA_SUCCEEDED(cudaMemsetAsync(ptr, 0xff, bytes, active.get()));
    return ptr;
  };
  auto deallocate = [&upstream, expected_stream](
                      cuda::stream_ref active, auto ptr, auto bytes, auto align, auto) {
    EXPECT_EQ(active.get(), expected_stream.get());
    upstream.deallocate(active, ptr, bytes, align);
  };
  auto verify =
    [&allocate, &deallocate, this](
      cudf::column_view lhs, auto const& rhs, cudf::column_view expected, bool expect_counting) {
      rmm::mr::callback_memory_resource temporary_checked{allocate, deallocate};
      rmm::mr::callback_memory_resource output_checked{allocate, deallocate};
      auto temporary_mr = rmm::mr::statistics_resource_adaptor{temporary_checked};
      auto output_mr    = rmm::mr::statistics_resource_adaptor{output_checked};
      std::unique_ptr<cudf::column> result;
      {
        cudf::test::scoped_current_device_resource scope{temporary_mr};
        result = spark_binary_operation(lhs, rhs, op::LESS, stream, output_mr);
        stream.synchronize();
      }
      if (expect_counting) {
        EXPECT_GT(temporary_mr.get_bytes_counter().total, 0);
      } else {
        EXPECT_EQ(temporary_mr.get_bytes_counter().total, 0);
      }
      EXPECT_EQ(temporary_mr.get_bytes_counter().value, 0);
      EXPECT_EQ(output_mr.get_bytes_counter().value, result->alloc_size());
      EXPECT_EQ(expected.null_count(), result->null_count());
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, *result);
      result.reset();
      stream.synchronize();
      EXPECT_EQ(output_mr.get_bytes_counter().value, 0);
    };

  verify(nullable, scalar, lhs_expected, false);
  verify(nullable, non_null, lhs_expected, false);
  verify(nullable, valid_masked, lhs_expected, false);
  verify(non_null, nullable, rhs_expected, false);
  verify(nullable, nullable, both_expected, true);
}

template <typename T>
struct Coalesce : Predicates {};
using NumericTypes = cudf::test::Types<int8_t, int16_t, int32_t, int64_t, float, double>;
TYPED_TEST_SUITE(Coalesce, NumericTypes);

TYPED_TEST(Coalesce, ColumnAndScalar)
{
  using T = TypeParam;
  col<T> lhs{{1, 2, 3}, {1, 0, 0}};
  col<T> rhs{{4, 5, 6}, {1, 1, 0}};
  cudf::numeric_scalar<T> fallback{7, true, this->stream};
  this->check(lhs, rhs, op::COALESCE, col<T>{{1, 5, 0}, {1, 1, 0}});
  this->check(lhs, fallback, op::COALESCE, col<T>{1, 7, 7});
  this->check(lhs, cudf::numeric_scalar<T>{0, false, this->stream}, op::COALESCE, lhs);
  this->check(col<T>{}, col<T>{}, op::COALESCE, col<T>{});
  this->check(col<T>{}, fallback, op::COALESCE, col<T>{});
}

TEST_F(Predicates, Validation)
{
  col<int> integers;
  col<float> floats;
  EXPECT_THROW(spark_binary_operation(col<bool>{}, col<bool>{}, op::COALESCE), cudf::logic_error);
  EXPECT_THROW(spark_binary_operation(integers, col<int>{1}, op::SHIFT_LEFT), cudf::logic_error);
  EXPECT_THROW(spark_binary_operation(integers, integers, op::LESS), cudf::logic_error);
  EXPECT_THROW(spark_binary_operation(floats, integers, op::LESS), cudf::logic_error);
  EXPECT_THROW(spark_binary_operation(integers, floats, op::SHIFT_LEFT), cudf::logic_error);
  EXPECT_THROW(spark_binary_operation(floats, integers, op::SHIFT_LEFT), cudf::logic_error);
  EXPECT_THROW(spark_binary_operation(integers, integers, op{-1}), cudf::logic_error);
  EXPECT_THROW(spark_binary_operation(integers, cudf::numeric_scalar<float>{0}, op::COALESCE),
               cudf::logic_error);
}
}  // namespace
