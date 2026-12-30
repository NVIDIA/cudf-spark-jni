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
#include <cudf/null_mask.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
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
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <semaphore>
#include <vector>

namespace {
using op = cudf_spark_jni::spark_binary_operator;
using cudf_spark_jni::spark_binary_operation;
using cudf_spark_jni::spark_scalar;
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
    auto const bytes = output_mr.get_bytes_counter();
    EXPECT_EQ(expected.null_count(), result->null_count());
    EXPECT_EQ(expected.nullable(), result->nullable());
    EXPECT_EQ(bytes.value, result->alloc_size());
    EXPECT_EQ(bytes.peak, result->alloc_size());
    EXPECT_EQ(bytes.total, result->alloc_size());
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
      bool const scalar_valid = j != int(right_values.size()) - 1;
      cudf::numeric_scalar<R> scalar(right_values[j], scalar_valid, stream);
      auto const slice = cudf::slice(lhs_view, {0, width}).front();
      auto const rows  = cudf::slice(expected, {j * width, (j + 1) * width}).front();
      check(slice, scalar, kind, rows);
      check(col<T>{}, scalar, kind, col<Out>{});
      check(slice, spark_scalar{scalar, scalar_valid}, kind, rows);
      check(col<T>{}, spark_scalar{scalar, scalar_valid}, kind, col<Out>{});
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
  cudf::numeric_scalar<float> float_scalar{2, true, stream};
  check(floats, col<float>{2, 2}, op::LESS, col<bool>{true, false});
  check(floats, float_scalar, op::LESS, col<bool>{true, false});
  check(floats, spark_scalar{float_scalar, true}, op::LESS, col<bool>{true, false});
  col<int> integers{1, 3};
  cudf::numeric_scalar<int> shift_scalar{1, true, stream};
  check(integers, col<int>{1, 2}, op::SHIFT_LEFT, col<int>{2, 12});
  check(integers, shift_scalar, op::SHIFT_LEFT, col<int>{2, 6});
  check(integers, spark_scalar{shift_scalar, true}, op::SHIFT_LEFT, col<int>{2, 6});
}

TEST_F(Predicates, EqualNullSafeUninitializedNullScalar)
{
  col<float> lhs({1.0f, 0.0f, 3.0f}, {1, 0, 1});
  auto null_scalar = cudf::make_numeric_scalar(cudf::data_type{cudf::type_id::FLOAT32}, stream);
  col<bool> expected{false, true, false};
  check(lhs, *null_scalar, op::EQUAL_NULL_SAFE, expected);
  check(lhs, spark_scalar{*null_scalar, false}, op::EQUAL_NULL_SAFE, expected);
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

struct AsyncOperationChecker {
  rmm::cuda_stream& stream;
  rmm::mr::cuda_async_memory_resource upstream{};
  bool launch_blocking = std::getenv("CUDA_LAUNCH_BLOCKING") != nullptr ||
                         std::getenv("NV_SANITIZER_INJECTION_TRANSPORT_TYPE") != nullptr ||
                         std::getenv("CUDA_INJECTION64_PATH") != nullptr;

  rmm::mr::callback_memory_resource make_checked_resource()
  {
    cuda::stream_ref const expected_stream{stream};
    auto allocate = [this, expected_stream](cuda::stream_ref active, auto bytes, auto align, auto) {
      EXPECT_EQ(active.get(), expected_stream.get());
      auto ptr = upstream.allocate(active, bytes, align);
      EXPECT_CUDA_SUCCEEDED(cudaMemsetAsync(ptr, 0xff, bytes, active.get()));
      return ptr;
    };
    auto deallocate = [this, expected_stream](
                        cuda::stream_ref active, auto ptr, auto bytes, auto align, auto) {
      EXPECT_EQ(active.get(), expected_stream.get());
      upstream.deallocate(active, ptr, bytes, align);
    };
    return {allocate, deallocate};
  }

  std::unique_ptr<cudf::column> run_operation(cudf::column_view lhs,
                                              auto const& rhs,
                                              op kind,
                                              cuda::mr::device_resource_ref output_mr,
                                              [[maybe_unused]] bool expect_async)
  {
#ifdef NDEBUG
    if (expect_async && !launch_blocking) {
      struct gate_state {
        std::binary_semaphore ready{0};
        std::atomic<bool> finished{false};
        std::atomic<bool> acquired{false};
      } gate;
      EXPECT_CUDA_SUCCEEDED(cudaLaunchHostFunc(
        stream.value(),
        [](auto raw_state) {
          auto& state = *static_cast<gate_state*>(raw_state);
          state.acquired.store(state.ready.try_acquire_for(std::chrono::seconds{2}),
                               std::memory_order_relaxed);
          state.finished.store(true, std::memory_order_release);
        },
        &gate));
      std::unique_ptr<cudf::column> result;
      bool returned_before_gate = false;
      try {
        result               = spark_binary_operation(lhs, rhs, kind, stream, output_mr);
        returned_before_gate = !gate.finished.load(std::memory_order_acquire);
        cudf::test::get_default_stream().sync();
      } catch (...) {
        gate.ready.release();
        stream.synchronize();
        throw;
      }
      gate.ready.release();
      stream.synchronize();
      EXPECT_TRUE(returned_before_gate);
      EXPECT_TRUE(gate.acquired.load(std::memory_order_relaxed));
      return result;
    }
#endif
    auto result = spark_binary_operation(lhs, rhs, kind, stream, output_mr);
    stream.synchronize();
    return result;
  }

  void verify(cudf::column_view lhs,
              auto const& rhs,
              op kind,
              cudf::column_view expected,
              bool expect_counting,
              bool expect_async)
  {
    auto temporary_checked = make_checked_resource();
    auto output_checked    = make_checked_resource();
    auto temporary_mr      = rmm::mr::statistics_resource_adaptor{temporary_checked};
    auto output_mr         = rmm::mr::statistics_resource_adaptor{output_checked};
    std::unique_ptr<cudf::column> result;
    {
      cudf::test::scoped_current_device_resource scope{temporary_mr};
      result = run_operation(lhs, rhs, kind, output_mr, expect_async);
    }
    if (expect_counting) {
      EXPECT_GT(temporary_mr.get_bytes_counter().total, 0);
    } else {
      EXPECT_EQ(temporary_mr.get_bytes_counter().total, 0);
    }
    EXPECT_EQ(temporary_mr.get_bytes_counter().value, 0);
    auto const bytes = output_mr.get_bytes_counter();
    EXPECT_EQ(bytes.value, result->alloc_size());
    EXPECT_EQ(bytes.peak, result->alloc_size());
    EXPECT_EQ(bytes.total, result->alloc_size());
    EXPECT_EQ(expected.null_count(), result->null_count());
    EXPECT_EQ(expected.nullable(), result->nullable());
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, *result);
    result.reset();
    stream.synchronize();
    EXPECT_EQ(output_mr.get_bytes_counter().value, 0);
  }
};

TEST_F(Predicates, SingleOperandMaskSkipsCounting)
{
  col<float> nullable_raw({9, 1, 2, 3, 4}, {0, 1, 0, 1, 0});
  auto const nullable = cudf::slice(nullable_raw, {1, 5}).front();
  col<float> nullable_unsliced({1, 2, 3, 4}, {1, 0, 1, 0});
  col<float> non_null{2, 2, 2, 2};
  col<float> valid_masked({2, 2, 2, 2}, {1, 1, 1, 1});
  cudf::numeric_scalar<float> scalar{2, true, stream};
  cudf::numeric_scalar<float> null_scalar{0, false, stream};
  col<bool> lhs_expected({true, false, false, false}, {1, 0, 1, 0});
  col<bool> rhs_expected({false, false, true, false}, {1, 0, 1, 0});
  col<bool> both_expected({false, false, false, false}, {1, 0, 1, 0});
  col<bool> valid_eq_expected{false, false, false, false};
  col<bool> null_eq_expected{false, true, false, true};
  col<bool> all_null_expected({false, false, false, false}, {0, 0, 0, 0});
  col<float> coalesce_valid_expected{1, 2, 3, 2};

  // Warm up kernel instantiations before holding the stream with a host callback.
  (void)spark_binary_operation(nullable, non_null, op::LESS, stream);
  (void)spark_binary_operation(nullable, scalar, op::EQUAL_NULL_SAFE, stream);
  (void)spark_binary_operation(nullable, spark_scalar{scalar, true}, op::LESS, stream);
  (void)spark_binary_operation(
    nullable, spark_scalar{null_scalar, false}, op::EQUAL_NULL_SAFE, stream);
  (void)spark_binary_operation(nullable, spark_scalar{scalar, true}, op::COALESCE, stream);
  cudf::test::get_default_stream().sync();
  stream.synchronize();

  AsyncOperationChecker checker{stream};
  checker.verify(nullable, non_null, op::LESS, lhs_expected, false, true);
  checker.verify(nullable_unsliced, non_null, op::LESS, lhs_expected, false, true);
  checker.verify(nullable, valid_masked, op::LESS, lhs_expected, false, true);
  checker.verify(valid_masked, non_null, op::LESS, valid_eq_expected, false, true);
  checker.verify(non_null, valid_masked, op::LESS, valid_eq_expected, false, true);
  checker.verify(non_null, nullable, op::LESS, rhs_expected, false, true);
  checker.verify(non_null, nullable_unsliced, op::LESS, rhs_expected, false, true);
  checker.verify(non_null, nullable, op::COALESCE, non_null, false, true);
  checker.verify(valid_masked, nullable, op::COALESCE, non_null, false, true);
  checker.verify(nullable, nullable, op::LESS, both_expected, true, false);

  checker.verify(nullable, scalar, op::EQUAL_NULL_SAFE, valid_eq_expected, false, true);
  checker.verify(nullable, null_scalar, op::EQUAL_NULL_SAFE, null_eq_expected, false, true);

  checker.verify(non_null, spark_scalar{scalar, true}, op::LESS, valid_eq_expected, false, true);
  checker.verify(nullable, spark_scalar{scalar, true}, op::LESS, lhs_expected, false, true);
  checker.verify(
    nullable_unsliced, spark_scalar{scalar, true}, op::LESS, lhs_expected, false, true);
  checker.verify(
    nullable, spark_scalar{null_scalar, false}, op::LESS, all_null_expected, false, true);
  checker.verify(
    nullable, spark_scalar{null_scalar, false}, op::EQUAL_NULL_SAFE, null_eq_expected, false, true);
  checker.verify(
    nullable, spark_scalar{scalar, true}, op::COALESCE, coalesce_valid_expected, false, true);
  checker.verify(nullable, spark_scalar{null_scalar, false}, op::COALESCE, nullable, false, true);
}

TEST_F(Predicates, UninitializedMaskPaddingOffsetZero)
{
  // bitmask_and and the both-nullable path only populate logical words of a 64-byte mask.
  col<float> raw_a({1, 2, 3, 4}, {1, 0, 1, 1});
  col<float> raw_b({4, 3, 2, 1}, {1, 1, 1, 0});
  col<float> non_null{2, 2, 2, 2};
  cudf::test::get_default_stream().sync();

  auto [and_mask, and_nulls] = cudf::bitmask_and(cudf::table_view{{raw_a, raw_b}}, stream);
  cudf::column_view bitmask_and_col(cudf::data_type{cudf::type_id::FLOAT32},
                                    4,
                                    cudf::column_view{raw_a}.head(),
                                    and_mask.data(),
                                    and_nulls,
                                    0);
  col<bool> expected({true, false, false, false}, {1, 0, 1, 0});
  cudf::numeric_scalar<float> null_float{0.0f, false, stream};
  auto from_bitmask_and = spark_binary_operation(bitmask_and_col, non_null, op::LESS, stream);
  auto coalesce_null_scalar =
    spark_binary_operation(bitmask_and_col, spark_scalar{null_float, false}, op::COALESCE, stream);
  auto coalesce_nullable_rhs = spark_binary_operation(bitmask_and_col, raw_b, op::COALESCE, stream);
  // Copying the returned offset-0 column reads its full 64-byte mask buffer under initcheck.
  cudf::column copied_from_bitmask_and(*from_bitmask_and, stream);
  cudf::column copied_coalesce_null_scalar(*coalesce_null_scalar, stream);
  cudf::column copied_coalesce_nullable_rhs(*coalesce_nullable_rhs, stream);
  stream.synchronize();
  col<float> expected_bitmask_and({1, 2, 3, 4}, {1, 0, 1, 0});
  col<float> expected_coalesce_rhs({1, 3, 3, 1}, {1, 1, 1, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, copied_from_bitmask_and);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_bitmask_and, copied_coalesce_null_scalar);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_coalesce_rhs, copied_coalesce_nullable_rhs);

  col<int> shift_lhs({1, 2, 3, 4}, {1, 0, 1, 1});
  col<int> shift_rhs({1, 1, 1, 1}, {1, 1, 1, 0});
  col<int> zero_shifts{0, 0, 0, 0};
  cudf::numeric_scalar<int> zero_scalar{0, true, stream};
  cudf::test::get_default_stream().sync();
  auto both_nullable_shifted = spark_binary_operation(shift_lhs, shift_rhs, op::SHIFT_LEFT, stream);
  auto chained =
    spark_binary_operation(*both_nullable_shifted, zero_shifts, op::SHIFT_LEFT, stream);
  auto chained_scalar = spark_binary_operation(
    *both_nullable_shifted, spark_scalar{zero_scalar, true}, op::SHIFT_LEFT, stream);
  cudf::column copied_chained(*chained, stream);
  cudf::column copied_chained_scalar(*chained_scalar, stream);
  stream.synchronize();
  col<int> expected_shifted({2, 0, 6, 0}, {1, 0, 1, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_shifted, copied_chained);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_shifted, copied_chained_scalar);

  // Two partial logical words (63 rows) catch single-word copy regressions even without initcheck.
  constexpr std::size_t rows = 63;
  std::array<float, rows> values{};
  std::array<float, rows> twos{};
  std::array<bool, rows> valid{};
  std::array<bool, rows> less_out{};
  twos.fill(2.0f);
  for (std::size_t i = 0; i < rows; ++i) {
    values[i]   = static_cast<float>(i % 4);
    valid[i]    = i % 3 != 1;
    less_out[i] = values[i] < 2.0f;
  }
  col<float> wide_lhs(values.begin(), values.end(), valid.begin());
  col<float> wide_rhs(twos.begin(), twos.end());
  col<bool> wide_expected(less_out.begin(), less_out.end(), valid.begin());
  check(wide_lhs, wide_rhs, op::LESS, wide_expected);
}

template <typename T>
struct Coalesce : Predicates {};
using NumericTypes = cudf::test::Types<int8_t, int16_t, int32_t, int64_t, float, double>;
TYPED_TEST_SUITE(Coalesce, NumericTypes);

TYPED_TEST(Coalesce, ColumnAndScalar)
{
  using T = TypeParam;
  col<T> raw_lhs{{9, 1, 2, 3}, {0, 1, 0, 0}};
  auto const lhs = cudf::slice(raw_lhs, {1, 4}).front();
  col<T> rhs{{4, 5, 6}, {1, 1, 0}};
  cudf::numeric_scalar<T> fallback{7, true, this->stream};
  cudf::numeric_scalar<T> null_fallback{0, false, this->stream};
  this->check(lhs, rhs, op::COALESCE, col<T>{{1, 5, 0}, {1, 1, 0}});
  this->check(lhs, col<T>{4, 5, 6}, op::COALESCE, col<T>{1, 5, 6});
  this->check(lhs, fallback, op::COALESCE, col<T>{1, 7, 7});
  this->check(lhs, spark_scalar{fallback, true}, op::COALESCE, col<T>{1, 7, 7});
  this->check(lhs, null_fallback, op::COALESCE, lhs);
  this->check(lhs, spark_scalar{null_fallback, false}, op::COALESCE, lhs);
  this->check(col<T>{}, col<T>{}, op::COALESCE, col<T>{});
  this->check(col<T>{}, fallback, op::COALESCE, col<T>{});
  this->check(col<T>{}, spark_scalar{fallback, true}, op::COALESCE, col<T>{});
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
  EXPECT_THROW(spark_binary_operation(
                 integers, spark_scalar{cudf::numeric_scalar<float>{0}, true}, op::COALESCE),
               cudf::logic_error);
  EXPECT_THROW(spark_binary_operation(
                 col<int16_t>{1}, spark_scalar{cudf::numeric_scalar<int>{1}, true}, op::SHIFT_LEFT),
               cudf::logic_error);
}
}  // namespace
