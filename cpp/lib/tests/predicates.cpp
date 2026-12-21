// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>

#include <cudf/copying.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <cuda/std/type_traits>

#include <cudf_spark/predicates.hpp>

#include <array>
#include <limits>
#include <vector>

namespace {
using op = cudf_spark_jni::spark_binary_operator;
using cudf_spark_jni::spark_binary_operation;
template <typename T>
using col = cudf::test::fixed_width_column_wrapper<T>;

struct Predicates : cudf::test::BaseFixture {
  rmm::cuda_stream stream{rmm::cuda_stream::flags::non_blocking};

  void check(cudf::column_view a, auto const& b, op kind, cudf::column_view expected)
  {
    cudf::get_default_stream().sync();
    auto output_mr = rmm::mr::statistics_resource_adaptor{mr()};
    auto result    = spark_binary_operation(a, b, kind, stream, output_mr);
    stream.synchronize();
    EXPECT_EQ(expected.null_count(), result->null_count());
    EXPECT_EQ(output_mr.get_bytes_counter().value, result->alloc_size());
    if (kind == op::EQUAL_NULL_SAFE) { EXPECT_FALSE(result->nullable()); }
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, *result);
  }

  // Each run of the Cartesian product is also one scalar broadcast. Last entries are null.
  template <typename Out, typename T, typename R>
  void matrix(std::vector<T> x, std::vector<R> y, op kind, auto oracle)
  {
    int const width = x.size();
    std::vector<T> left(1);
    std::vector<R> right(3);
    std::vector<bool> lv(1);
    std::vector<bool> rv(3);
    std::vector<bool> valid;
    std::vector<Out> values;
    for (int j = 0; j < int(y.size()); ++j) {
      for (int i = 0; i < width; ++i) {
        left.push_back(x[i]);
        right.push_back(y[j]);
        lv.push_back(i != width - 1);
        rv.push_back(j != int(y.size()) - 1);
        valid.push_back(lv.back() && rv.back());
        values.push_back(oracle(i, j));
      }
    }
    col<T> lhs(left.begin(), left.end(), lv.begin());
    col<R> rhs(right.begin(), right.end(), rv.begin());
    auto expected = kind == op::EQUAL_NULL_SAFE
                      ? col<Out>(values.begin(), values.end())
                      : col<Out>(values.begin(), values.end(), valid.begin());
    int const n   = values.size();
    auto a        = cudf::slice(lhs, {1, n + 1}).front();
    auto b        = cudf::slice(rhs, {3, n + 3}).front();
    check(a, b, kind, expected);
    check(col<T>{}, col<R>{}, kind, col<Out>{});
    for (int j = 0; j < int(y.size()); ++j) {
      cudf::numeric_scalar<R> s(y[j], j != int(y.size()) - 1, stream);
      auto rows = cudf::slice(expected, {j * width, (j + 1) * width});
      check(cudf::slice(a, {0, width}).front(), s, kind, rows.front());
      check(col<T>{}, s, kind, col<Out>{});
    }
  }

  template <typename T>
  void comparisons()
  {
    using limits   = std::numeric_limits<T>;
    auto const inf = limits::infinity();
    auto const q   = limits::quiet_NaN();
    auto const sn  = limits::signaling_NaN();
    std::vector<T> x{-inf, -1.5, -0., 0., 1.5, inf, q, sn, 0};
    static constexpr std::array rank{0, 1, 2, 2, 3, 4, 5, 5, 6};
    auto const equal = [](int i, int j) { return rank[i] == rank[j]; };
    matrix<bool>(x, x, op::EQUAL, equal);
    matrix<bool>(x, x, op::EQUAL_NULL_SAFE, equal);
    matrix<bool>(x, x, op::LESS, [](int i, int j) { return rank[i] < rank[j]; });
    matrix<bool>(x, x, op::LESS_EQUAL, [](int i, int j) { return rank[i] <= rank[j]; });
    matrix<bool>(x, x, op::GREATER, [](int i, int j) { return rank[i] > rank[j]; });
    matrix<bool>(x, x, op::GREATER_EQUAL, [](int i, int j) { return rank[i] >= rank[j]; });
  }

  template <typename T>
  void shifts()
  {
    using enum op;
    using U = cuda::std::make_unsigned_t<T>;
    std::vector<T> x{std::numeric_limits<T>::min(), -3, 5, 0};
    std::vector<int> y{0, 1, 31, 32, 33, 63, 64, -1, INT32_MIN, INT32_MAX, 0};
    for (auto kind : {SHIFT_LEFT, SHIFT_RIGHT, SHIFT_RIGHT_UNSIGNED}) {
      matrix<T>(x, y, kind, [&x, &y, kind](int i, int j) -> T {
        auto const n = unsigned(y[j]) % std::numeric_limits<U>::digits;
        if (kind == SHIFT_LEFT) return U(x[i]) << n;
        if (kind == SHIFT_RIGHT) return x[i] >> n;
        return U(x[i]) >> n;
      });
    }
  }
};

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
  for (int const n : {257, 513}) {
    SCOPED_TRACE(n);
    std::vector<int> values(n);
    std::vector<int> shifted(n);
    std::vector<bool> valid(n, true);
    for (int i = 0; i < n; ++i) {
      values[i]  = i;
      shifted[i] = i * 2;
    }
    // Straddle warp and block boundaries, including the last partial block.
    for (int const i : {31, 32, 255, 256, 257, 512}) {
      if (i < n) { valid[i] = false; }
    }
    col<int> input(values.begin(), values.end(), valid.begin());
    col<int> expected(shifted.begin(), shifted.end(), valid.begin());
    check(input, cudf::numeric_scalar<int>{1, true, stream}, op::SHIFT_LEFT, expected);
  }
}

TEST_F(Predicates, Coalesce)
{
  col<int> a{{1, 2, 3}, {1, 0, 0}};
  col<int> b{{4, 5, 6}, {1, 1, 0}};
  check(a, b, op::COALESCE, col<int>{{1, 5, 0}, {1, 1, 0}});
  check(a, cudf::numeric_scalar<int>{7, true, stream}, op::COALESCE, col<int>{1, 7, 7});
  check(a, cudf::numeric_scalar<int>{0, false, stream}, op::COALESCE, a);
}

TEST_F(Predicates, Validation)
{
  col<int> i;
  col<float> f;
  EXPECT_THROW(spark_binary_operation(col<bool>{}, col<bool>{}, op::COALESCE), cudf::logic_error);
  EXPECT_THROW(spark_binary_operation(i, col<int>{1}, op::SHIFT_LEFT), cudf::logic_error);
  EXPECT_THROW(spark_binary_operation(i, i, op::LESS), cudf::logic_error);
  EXPECT_THROW(spark_binary_operation(f, i, op::LESS), cudf::logic_error);
  EXPECT_THROW(spark_binary_operation(i, f, op::SHIFT_LEFT), cudf::logic_error);
  EXPECT_THROW(spark_binary_operation(f, i, op::SHIFT_LEFT), cudf::logic_error);
  EXPECT_THROW(spark_binary_operation(i, i, op{-1}), cudf::logic_error);
  EXPECT_THROW(spark_binary_operation(i, cudf::numeric_scalar<float>{0}, op::COALESCE),
               cudf::logic_error);
}
}  // namespace
