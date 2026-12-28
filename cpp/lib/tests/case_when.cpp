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
#include <cudf_test/memory_resource_utilities.hpp>

#include <cudf/copying.hpp>
#include <cudf/utilities/error.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/mr/callback_memory_resource.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <cudf_spark/case_when.hpp>

#include <array>
#include <chrono>
#include <semaphore>

namespace {
using predicates = cudf::test::fixed_width_column_wrapper<bool>;
using indices    = cudf::test::fixed_width_column_wrapper<cudf::size_type>;

struct CaseWhenTest : public cudf::test::BaseFixture {};

TEST_F(CaseWhenTest, SlicedNullablePredicates)
{
  // Both data and validity differ at the unsliced positions. A null true must not win.
  predicates first({0, 1, 1, 0, 0, 1}, {0, 1, 0, 1, 1, 1});
  predicates second({1, 0, 1, 1, 1, 0, 0}, {1, 0, 1, 1, 0, 1, 1});
  predicates third({0, 1, 0, 1, 0, 1, 1, 0}, {1, 1, 0, 1, 1, 1, 0, 1});
  auto const result =
    cudf_spark_jni::select_first_true_index(cudf::table_view{{cudf::slice(first, {1, 6}).front(),
                                                              cudf::slice(second, {2, 7}).front(),
                                                              cudf::slice(third, {3, 8}).front()}});
  indices expected{0, 1, 2, 3, 0};
  EXPECT_FALSE(result->nullable());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, *result);
}

TEST_F(CaseWhenTest, NullablePredicatesAcrossWarpBoundaries)
{
  constexpr cudf::size_type rows = 100;
  std::array<bool, rows> first_data{}, second_data{}, first_valid{}, second_valid{};
  first_valid.fill(true);
  second_valid.fill(true);

  // Both match at 32. At 64 the first true is null, and at 96 the only true is null.
  first_data[32]       = true;
  first_data[64]       = true;
  first_data[rows - 1] = true;
  second_data[32]      = true;
  second_data[64]      = true;
  second_data[96]      = true;
  first_valid[64]      = false;
  second_valid[96]     = false;

  predicates first(first_data.begin(), first_data.end(), first_valid.begin());
  predicates second(second_data.begin(), second_data.end(), second_valid.begin());
  std::array<cudf::size_type, rows> expected_indices{};
  expected_indices.fill(2);
  expected_indices[32]       = 0;
  expected_indices[64]       = 1;
  expected_indices[rows - 1] = 0;
  indices expected(expected_indices.begin(), expected_indices.end());

  auto const result = cudf_spark_jni::select_first_true_index(cudf::table_view{{first, second}});
  EXPECT_FALSE(result->nullable());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, *result);
}

TEST_F(CaseWhenTest, NoMatch)
{
  predicates all_false{false, false};
  predicates all_null({true, true}, {false, false});
  indices expected{1, 1};
  for (auto const& col : cudf::table_view{{all_false, all_null}}) {
    auto const result = cudf_spark_jni::select_first_true_index(cudf::table_view{{col}});
    EXPECT_FALSE(result->nullable());
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, *result);
  }
}

TEST_F(CaseWhenTest, EmptyAndInvalidInputs)
{
  predicates empty{};
  auto const result = cudf_spark_jni::select_first_true_index(cudf::table_view{{empty}});
  EXPECT_EQ(result->size(), 0);
  EXPECT_EQ(result->type(), cudf::data_type{cudf::type_id::INT32});
  EXPECT_FALSE(result->nullable());

  indices wrong_type{};
  EXPECT_THROW(cudf_spark_jni::select_first_true_index(cudf::table_view{}), cudf::logic_error);
  EXPECT_THROW(cudf_spark_jni::select_first_true_index(cudf::table_view{{empty, wrong_type}}),
               cudf::logic_error);
}

TEST_F(CaseWhenTest, CallerStreamAndOutputResource)
{
  predicates input{true, false};
  indices expected{0, 1};
  // Load the kernel before blocking the stream. Lazy loading can synchronize the device
  // when this test runs in isolation.
  auto const warmup = cudf_spark_jni::select_first_true_index(cudf::table_view{{input}});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, *warmup);
  cudf::test::get_default_stream().sync();
  auto stream = cuda::stream{cuda::device_ref{rmm::get_current_cuda_device().value()}};
  rmm::mr::cuda_async_memory_resource upstream;
  auto allocate = [&](cuda::stream_ref s, auto bytes, auto alignment, auto) {
    EXPECT_EQ(s.get(), stream.get());
    return upstream.allocate(s, bytes, alignment);
  };
  auto deallocate = [&](cuda::stream_ref s, auto ptr, auto bytes, auto alignment, auto) {
    EXPECT_EQ(s.get(), stream.get());
    upstream.deallocate(s, ptr, bytes, alignment);
  };
  rmm::mr::callback_memory_resource temporary{allocate, deallocate};
  // Hold the output fill until the default stream drains. A transform launched there
  // would finish before the fill and leave the sentinel instead of the indices.
  std::binary_semaphore gate{0};
  rmm::mr::callback_memory_resource output{
    [&](cuda::stream_ref s, auto bytes, auto alignment, auto arg) {
      auto ptr = allocate(s, bytes, alignment, arg);
      EXPECT_EQ(cudaLaunchHostFunc(
                  s.get(),
                  [](auto state) {
                    auto& semaphore = *static_cast<std::binary_semaphore*>(state);
                    EXPECT_TRUE(semaphore.try_acquire_for(std::chrono::seconds{10}));
                  },
                  &gate),
                cudaSuccess);
      EXPECT_EQ(cudaMemsetAsync(ptr, 0xff, bytes, s.get()), cudaSuccess);
      return ptr;
    },
    deallocate};
  auto output_mr = rmm::mr::statistics_resource_adaptor{output};
  std::unique_ptr<cudf::column> res;
  {
    cudf::test::scoped_current_device_resource scope{temporary};
    try {
      res = cudf_spark_jni::select_first_true_index(cudf::table_view{{input}}, stream, output_mr);
      cudf::get_default_stream().sync();
    } catch (...) {
      // The queued callback must finish before the local gate is destroyed.
      gate.release();
      stream.sync();
      throw;
    }
    gate.release();
    stream.sync();
  }
  EXPECT_EQ(output_mr.get_bytes_counter().value, res->alloc_size());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, *res);
  res.reset();
  EXPECT_EQ(output_mr.get_bytes_counter().value, 0);
}
}  // namespace
