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

#include "uuid.hpp"

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/memory_resource_utilities.hpp>

#include <cudf/concatenate.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/error.hpp>

#include <rmm/aligned.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/mr/callback_memory_resource.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>

#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

struct UuidTests : public cudf::test::BaseFixture {};

TEST_F(UuidTests, InvalidInputs)
{
  EXPECT_THROW(cudf_spark_jni::random_uuids(0, 42L), cudf::logic_error);
  EXPECT_THROW(cudf_spark_jni::random_uuids(-1, 42L), cudf::logic_error);
  EXPECT_THROW(cudf_spark_jni::random_uuids(10, 42L, -1L), cudf::logic_error);
  EXPECT_THROW(cudf_spark_jni::random_uuids(2, 42L, std::numeric_limits<long>::max()),
               cudf::logic_error);
  EXPECT_THROW(cudf_spark_jni::random_uuids(3, 42L, std::numeric_limits<long>::max() - 1L),
               cudf::logic_error);
  int const overflow_rows = (std::numeric_limits<cudf::size_type>::max() / 36) + 1;
  EXPECT_THROW(cudf_spark_jni::random_uuids(overflow_rows, 42L), std::overflow_error);
}

TEST_F(UuidTests, DeterministicBatchIndependentAndValidFormat)
{
  std::vector<long> const seeds = {
    0L, 1123L, -1L, std::numeric_limits<long>::min(), std::numeric_limits<long>::max()};
  std::vector<int> const chunks = {1, 17, 128, 256, 257, 366};
  for (long const seed : seeds) {
    auto const full = cudf_spark_jni::random_uuids(1025, seed);
    std::vector<std::unique_ptr<cudf::column>> parts;
    std::vector<cudf::column_view> views;
    long start_index = 0L;
    for (int const sz : chunks) {
      parts.push_back(cudf_spark_jni::random_uuids(sz, seed, start_index));
      views.push_back(parts.back()->view());
      start_index += sz;
    }
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*full, *cudf::concatenate(views));
  }

  // Batch independence across a 32-bit carry boundary in start_index + idx.
  long const cross_32bit_start = (1L << 32) - 4L;
  auto const cross_full        = cudf_spark_jni::random_uuids(8, 1123L, cross_32bit_start);
  auto const cross_p0          = cudf_spark_jni::random_uuids(4, 1123L, cross_32bit_start);
  auto const cross_p1          = cudf_spark_jni::random_uuids(4, 1123L, 1L << 32);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    *cross_full,
    *cudf::concatenate(std::vector<cudf::column_view>{cross_p0->view(), cross_p1->view()}));

  constexpr int count = 32;
  long const s1       = 1234567890123456789L;
  auto const c0       = cudf_spark_jni::random_uuids(count, s1, 0L);
  auto const c1       = cudf_spark_jni::random_uuids(count, s1 + 1L, 0L);
  auto const c2       = cudf_spark_jni::random_uuids(count, s1 ^ (1L << 32), 0L);
  auto const c3       = cudf_spark_jni::random_uuids(count, s1, 1L << 40);
  auto const c4 =
    cudf_spark_jni::random_uuids(count, s1, std::numeric_limits<long>::max() - (count - 1));
  std::set<std::string, std::less<>> seen;
  for (auto const* col : {c0.get(), c1.get(), c2.get(), c3.get(), c4.get()}) {
    EXPECT_FALSE(col->nullable());
    EXPECT_EQ(col->null_count(), 0);
    for (auto const& s : cudf::test::to_host<std::string>(col->view()).first) {
      ASSERT_EQ(s.size(), 36u);
      EXPECT_EQ(s[14], '4');
      EXPECT_NE(std::string("89ab").find(s[19]), std::string::npos);
      for (size_t i = 0; i < s.size(); ++i) {
        if (i == 8 || i == 13 || i == 18 || i == 23) {
          EXPECT_EQ(s[i], '-');
        } else {
          EXPECT_TRUE((s[i] >= '0' && s[i] <= '9') || (s[i] >= 'a' && s[i] <= 'f'));
        }
      }
      seen.insert(s);
    }
  }
  EXPECT_EQ(seen.size(), static_cast<size_t>(count * 5));
}

TEST_F(UuidTests, CustomStreamAndMemoryResource)
{
  constexpr int count    = 300;
  long const seed        = 1123L;
  long const start_index = 1L << 32;
  auto const expected    = cudf_spark_jni::random_uuids(count, seed, start_index);

  rmm::cuda_stream stream{rmm::cuda_stream::flags::non_blocking};
  auto const min_bytes = static_cast<std::size_t>(count + 1) * sizeof(cudf::size_type) +
                         static_cast<std::size_t>(count) * 36u;
  auto const max_bytes =
    rmm::align_up(static_cast<std::size_t>(count + 1) * sizeof(cudf::size_type),
                  rmm::CUDA_ALLOCATION_ALIGNMENT) +
    rmm::align_up(static_cast<std::size_t>(count) * 36u, rmm::CUDA_ALLOCATION_ALIGNMENT);
  rmm::mr::limiting_resource_adaptor bounded_mr{rmm::mr::cuda_async_memory_resource{}, max_bytes};
  int alloc_count   = 0;
  int dealloc_count = 0;
  rmm::mr::callback_memory_resource output_mr{
    [&stream, &bounded_mr, &alloc_count](
      cuda::stream_ref allocation_stream, std::size_t bytes, std::size_t alignment, auto) {
      EXPECT_EQ(allocation_stream.get(), stream.value());
      ++alloc_count;
      return bounded_mr.allocate(allocation_stream, bytes, alignment);
    },
    [&stream, &bounded_mr, &dealloc_count](cuda::stream_ref allocation_stream,
                                           auto ptr,
                                           std::size_t bytes,
                                           std::size_t alignment,
                                           auto) {
      EXPECT_EQ(allocation_stream.get(), stream.value());
      ++dealloc_count;
      bounded_mr.deallocate(allocation_stream, ptr, bytes, alignment);
    }};
  rmm::mr::limiting_resource_adaptor zero_mr{rmm::mr::cuda_async_memory_resource{}, 0};

  std::unique_ptr<cudf::column> actual;
  {
    cudf::test::scoped_current_device_resource current_scope{zero_mr};
    actual = cudf_spark_jni::random_uuids(count, seed, start_index, stream, output_mr);
  }
  stream.synchronize();
  EXPECT_EQ(alloc_count, 2);
  EXPECT_GE(bounded_mr.get_allocated_bytes(), min_bytes);
  EXPECT_EQ(zero_mr.get_allocated_bytes(), 0u);
  EXPECT_FALSE(actual->nullable());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*expected, *actual);

  actual.reset();
  stream.synchronize();
  EXPECT_EQ(dealloc_count, 2);
  EXPECT_EQ(bounded_mr.get_allocated_bytes(), 0u);
  EXPECT_EQ(zero_mr.get_allocated_bytes(), 0u);
}
