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

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/memory_resource_utilities.hpp>

#include <cudf/types.hpp>
#include <cudf/utilities/error.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <cuda/stream>

#include <cudf_spark/utilities.hpp>

#include <algorithm>
#include <cstdint>
#include <vector>

struct UtilitiesBitmaskTest : public cudf::test::BaseFixture {};

TEST_F(UtilitiesBitmaskTest, IsBasicSparkNumeric)
{
  EXPECT_TRUE(cudf_spark::is_basic_spark_numeric<int8_t>());
  EXPECT_TRUE(cudf_spark::is_basic_spark_numeric<int16_t>());
  EXPECT_TRUE(cudf_spark::is_basic_spark_numeric<int32_t>());
  EXPECT_TRUE(cudf_spark::is_basic_spark_numeric<int64_t>());
  EXPECT_TRUE(cudf_spark::is_basic_spark_numeric<float>());
  EXPECT_TRUE(cudf_spark::is_basic_spark_numeric<double>());
  EXPECT_FALSE(cudf_spark::is_basic_spark_numeric<bool>());

  EXPECT_TRUE(cudf_spark::is_basic_spark_numeric(cudf::data_type{cudf::type_id::INT32}));
  EXPECT_TRUE(cudf_spark::is_basic_spark_numeric(cudf::data_type{cudf::type_id::FLOAT64}));
  EXPECT_FALSE(cudf_spark::is_basic_spark_numeric(cudf::data_type{cudf::type_id::STRING}));
}

TEST_F(UtilitiesBitmaskTest, BitwiseOrTwoAndFourBuffersWithMemoryResource)
{
  auto stream    = cuda::stream{cuda::device_ref{rmm::get_current_cuda_device().value()}};
  auto output_mr = rmm::mr::statistics_resource_adaptor{mr()};

  auto upload = [&](std::vector<cudf::bitmask_type> const& host_vals) {
    rmm::device_uvector<cudf::bitmask_type> dev(host_vals.size(), stream);
    CUDF_CUDA_TRY(cudaMemcpyAsync(dev.data(),
                                  host_vals.data(),
                                  host_vals.size() * sizeof(cudf::bitmask_type),
                                  cudaMemcpyDefault,
                                  stream.get()));
    stream.sync();
    return dev;
  };

  {
    auto da = upload({0x10011001, 0x0000ffff, 0xffff0000, 0x01010101, 0xab000000});
    auto db = upload({0x01100000, 0xffff0000, 0xffff0000, 0xf000000f, 0x000100ab});
    std::vector<cudf::bitmask_type> expect{
      0x11111001, 0xffffffff, 0xffff0000, 0xf101010f, 0xab0100ab};

    auto d_result = cudf_spark::bitmask_bitwise_or({{da}, {db}}, stream, output_mr);
    stream.sync();
    ASSERT_EQ(d_result->size(), expect.size());
    EXPECT_GT(output_mr.get_bytes_counter().value, 0);

    std::vector<cudf::bitmask_type> result(expect.size());
    CUDF_CUDA_TRY(cudaMemcpy(result.data(),
                             d_result->data(),
                             result.size() * sizeof(cudf::bitmask_type),
                             cudaMemcpyDefault));
    EXPECT_EQ(result, expect);

    d_result.reset();
    stream.sync();
    EXPECT_EQ(output_mr.get_bytes_counter().value, 0);
  }

  {
    auto da = upload({0x10000000, 0x0000f000, 0xf0000000, 0x01000000, 0xa0000000});
    auto db = upload({0x00010000, 0x00000f00, 0x0f000000, 0x00010000, 0x0b000000});
    auto dc = upload({0x00001000, 0x000000f0, 0x00f00000, 0x00000100, 0x000000a0});
    auto dd = upload({0x00000001, 0x0000000f, 0x000f0000, 0x00000001, 0x0000000b});
    std::vector<cudf::bitmask_type> expect{
      0x10011001, 0x0000ffff, 0xffff0000, 0x01010101, 0xab0000ab};

    auto d_result = cudf_spark::bitmask_bitwise_or({{da}, {db}, {dc}, {dd}}, stream, output_mr);
    stream.sync();
    ASSERT_EQ(d_result->size(), expect.size());

    std::vector<cudf::bitmask_type> result(expect.size());
    CUDF_CUDA_TRY(cudaMemcpy(result.data(),
                             d_result->data(),
                             result.size() * sizeof(cudf::bitmask_type),
                             cudaMemcpyDefault));
    EXPECT_EQ(result, expect);
  }
}

TEST_F(UtilitiesBitmaskTest, EmptyAndInvalidInputs)
{
  auto stream = cudf::get_default_stream();
  rmm::device_uvector<cudf::bitmask_type> da(0, stream);
  rmm::device_uvector<cudf::bitmask_type> db(0, stream);
  auto empty_res = cudf_spark::bitmask_bitwise_or({{da}, {db}}, stream);
  EXPECT_EQ(empty_res->size(), 0);

  rmm::device_uvector<cudf::bitmask_type> d4(4, stream);
  rmm::device_uvector<cudf::bitmask_type> d3(3, stream);
  EXPECT_THROW(cudf_spark::bitmask_bitwise_or({{d4}, {d3}}, stream), cudf::logic_error);
  EXPECT_THROW(cudf_spark::bitmask_bitwise_or({}, stream), cudf::logic_error);
}
