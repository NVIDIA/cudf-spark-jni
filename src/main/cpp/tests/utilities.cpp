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

#include "utilities.hpp"

#include "cuda_memcpy.hpp"
#include "gtest/gtest.h"
#include "utilities/integer_utils.hpp"

#include <cudf_test/base_fixture.hpp>

#include <cudf/types.hpp>

#include <rmm/device_uvector.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

template <std::size_t N>
void copy_host_to_device_batch_sync(std::array<void*, N> const& raw_dsts,
                                    std::array<void const*, N> const& raw_srcs,
                                    std::array<std::size_t, N> const& raw_sizes,
                                    cuda::stream_ref stream)
{
  std::array<void*, N> dsts{};
  std::array<void const*, N> srcs{};
  std::array<std::size_t, N> sizes{};
  std::size_t count = 0;
  for (std::size_t i = 0; i < N; ++i) {
    if (raw_sizes[i] > 0) {
      dsts[count]  = raw_dsts[i];
      srcs[count]  = raw_srcs[i];
      sizes[count] = raw_sizes[i];
      ++count;
    }
  }
  if (count > 0) {
    CUDF_CUDA_TRY(
      spark_rapids_jni::memcpy_batch_async(dsts.data(), srcs.data(), sizes.data(), count, stream));
    stream.sync();
  }
}

}  // namespace

class UtilitiesTest : public cudf::test::BaseFixture {};

TEST_F(UtilitiesTest, RoundUpSafe)
{
  auto const check = [](auto zero) {
    using T              = decltype(zero);
    constexpr T multiple = 8;
    constexpr T largest  = std::numeric_limits<T>::max() / multiple * multiple;

    using spark_rapids_jni::util::round_up_safe;
    EXPECT_EQ(round_up_safe(zero, multiple), zero);
    EXPECT_EQ(round_up_safe(multiple, multiple), multiple);
    EXPECT_EQ(round_up_safe(largest - T{1}, multiple), largest);
    EXPECT_THROW(round_up_safe(largest + T{1}, multiple), cudf::data_type_error);
  };
  check(int64_t{0});
  check(uint64_t{0});
}

TEST_F(UtilitiesTest, BitwiseOr)
{
  auto stream = cudf::get_default_stream();

  // 2 buffers
  {
    std::vector<cudf::bitmask_type> a{0x10011001, 0x0000ffff, 0xffff0000, 0x01010101, 0xab000000};
    std::vector<cudf::bitmask_type> b{0x01100000, 0xffff0000, 0xffff0000, 0xf000000f, 0x000100ab};
    std::vector<cudf::bitmask_type> expect{
      0x11111001, 0xffffffff, 0xffff0000, 0xf101010f, 0xab0100ab};
    std::vector<cudf::bitmask_type> result(expect.size());
    rmm::device_uvector<cudf::bitmask_type> da(a.size(), stream);
    rmm::device_uvector<cudf::bitmask_type> db(b.size(), stream);
    copy_host_to_device_batch_sync<2>(
      {da.data(), db.data()},
      {a.data(), b.data()},
      {sizeof(cudf::bitmask_type) * a.size(), sizeof(cudf::bitmask_type) * b.size()},
      stream);
    auto d_result = spark_rapids_jni::bitmask_bitwise_or({{da}, {db}}, stream);
    CUDF_EXPECTS(d_result->size() == expect.size(), "Unexpected output size");
    CUDF_CUDA_TRY(spark_rapids_jni::memcpy_async(
      result.data(), d_result->data(), result.size() * sizeof(cudf::bitmask_type), stream));
    // Wait for the D2H readback before checking `result`.
    stream.sync();
    CUDF_EXPECTS(std::equal(result.begin(), result.end(), expect.begin()),
                 "Results do not match expected");
  }

  // 4 buffers
  {
    std::vector<cudf::bitmask_type> a{0x10000000, 0x0000f000, 0xf0000000, 0x01000000, 0xa0000000};
    std::vector<cudf::bitmask_type> b{0x00010000, 0x00000f00, 0x0f000000, 0x00010000, 0x0b000000};
    std::vector<cudf::bitmask_type> c{0x00001000, 0x000000f0, 0x00f00000, 0x00000100, 0x000000a0};
    std::vector<cudf::bitmask_type> d{0x00000001, 0x0000000f, 0x000f0000, 0x00000001, 0x0000000b};
    std::vector<cudf::bitmask_type> expect{
      0x10011001, 0x0000ffff, 0xffff0000, 0x01010101, 0xab0000ab};
    std::vector<cudf::bitmask_type> result(expect.size());
    rmm::device_uvector<cudf::bitmask_type> da(a.size(), stream);
    rmm::device_uvector<cudf::bitmask_type> db(b.size(), stream);
    rmm::device_uvector<cudf::bitmask_type> dc(c.size(), stream);
    rmm::device_uvector<cudf::bitmask_type> dd(d.size(), stream);
    copy_host_to_device_batch_sync<4>({da.data(), db.data(), dc.data(), dd.data()},
                                      {a.data(), b.data(), c.data(), d.data()},
                                      {sizeof(cudf::bitmask_type) * a.size(),
                                       sizeof(cudf::bitmask_type) * b.size(),
                                       sizeof(cudf::bitmask_type) * c.size(),
                                       sizeof(cudf::bitmask_type) * d.size()},
                                      stream);
    auto d_result = spark_rapids_jni::bitmask_bitwise_or({{da}, {db}, {dc}, {dd}}, stream);
    CUDF_EXPECTS(d_result->size() == expect.size(), "Unexpected output size");
    CUDF_CUDA_TRY(spark_rapids_jni::memcpy_async(
      result.data(), d_result->data(), result.size() * sizeof(cudf::bitmask_type), stream));
    // Wait for the D2H readback before checking `result`.
    stream.sync();
    CUDF_EXPECTS(std::equal(result.begin(), result.end(), expect.begin()),
                 "Results do not match expected");
  }
}

TEST_F(UtilitiesTest, BitwiseOrEmptyInput)
{
  auto stream = cudf::get_default_stream();

  rmm::device_uvector<cudf::bitmask_type> da(0, stream);
  rmm::device_uvector<cudf::bitmask_type> db(0, stream);
  auto result = spark_rapids_jni::bitmask_bitwise_or({{da}, {db}}, stream);
  CUDF_EXPECTS(result->size() == 0, "Expected empty output");
}

TEST_F(UtilitiesTest, BitwiseOrExpectedFailures)
{
  auto stream = cudf::get_default_stream();

  {
    std::vector<cudf::bitmask_type> a{10, 20, 30, 40};
    std::vector<cudf::bitmask_type> b{50, 60, 70};
    rmm::device_uvector<cudf::bitmask_type> da(a.size(), stream);
    rmm::device_uvector<cudf::bitmask_type> db(b.size(), stream);
    copy_host_to_device_batch_sync<2>(
      {da.data(), db.data()},
      {a.data(), b.data()},
      {sizeof(cudf::bitmask_type) * a.size(), sizeof(cudf::bitmask_type) * b.size()},
      stream);

    EXPECT_THROW(spark_rapids_jni::bitmask_bitwise_or({{da}, {db}}, stream), cudf::logic_error);
  }

  {
    EXPECT_THROW(spark_rapids_jni::bitmask_bitwise_or({}, stream), cudf::logic_error);
  }
}
