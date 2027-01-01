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

#include "definitions.hpp"

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/cudf_gtest.hpp>

#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

class UtilitiesTest : public cudf::test::BaseFixture {};

TEST_F(UtilitiesTest, IsBasicSparkNumeric)
{
  EXPECT_TRUE(cudf_spark_jni::is_basic_spark_numeric<int8_t>());
  EXPECT_TRUE(cudf_spark_jni::is_basic_spark_numeric<int16_t>());
  EXPECT_TRUE(cudf_spark_jni::is_basic_spark_numeric<int32_t>());
  EXPECT_TRUE(cudf_spark_jni::is_basic_spark_numeric<int64_t>());
  EXPECT_TRUE(cudf_spark_jni::is_basic_spark_numeric<float>());
  EXPECT_TRUE(cudf_spark_jni::is_basic_spark_numeric<double>());
  EXPECT_FALSE(cudf_spark_jni::is_basic_spark_numeric<uint32_t>());

  EXPECT_TRUE(cudf_spark_jni::is_basic_spark_numeric(cudf::data_type{cudf::type_id::INT32}));
  EXPECT_TRUE(cudf_spark_jni::is_basic_spark_numeric(cudf::data_type{cudf::type_id::FLOAT64}));
  EXPECT_FALSE(cudf_spark_jni::is_basic_spark_numeric(cudf::data_type{cudf::type_id::STRING}));
  EXPECT_FALSE(cudf_spark_jni::is_basic_spark_numeric(cudf::data_type{cudf::type_id::DECIMAL128}));
}

TEST_F(UtilitiesTest, BitwiseOr)
{
  auto stream = cudf::get_default_stream();

  // 2 buffers
  {
    std::vector<cudf::bitmask_type> a{0x10011001, 0x0000ffff, 0xffff0000, 0x01010101, 0xab000000};
    rmm::device_uvector<cudf::bitmask_type> da(a.size(), stream);
    JNI_CUDA_TRY(cudaMemcpyAsync(
      da.data(), a.data(), sizeof(cudf::bitmask_type) * a.size(), cudaMemcpyDefault, stream.get()));
    std::vector<cudf::bitmask_type> b{0x01100000, 0xffff0000, 0xffff0000, 0xf000000f, 0x000100ab};
    rmm::device_uvector<cudf::bitmask_type> db(b.size(), stream);
    JNI_CUDA_TRY(cudaMemcpyAsync(
      db.data(), b.data(), sizeof(cudf::bitmask_type) * b.size(), cudaMemcpyDefault, stream.get()));
    std::vector<cudf::bitmask_type> expect{
      0x11111001, 0xffffffff, 0xffff0000, 0xf101010f, 0xab0100ab};
    auto d_result = cudf_spark_jni::bitmask_bitwise_or({{da}, {db}}, stream);
    JNI_EXPECTS(d_result->size() == expect.size(), "Unexpected output size");
    std::vector<cudf::bitmask_type> result(expect.size());
    JNI_CUDA_TRY(cudaMemcpy(result.data(),
                            d_result->data(),
                            result.size() * sizeof(cudf::bitmask_type),
                            cudaMemcpyDefault));
    JNI_EXPECTS(std::equal(result.begin(), result.end(), expect.begin()),
                "Results do not match expected");
    // Ensure async copies from host sources `a` and `b` complete before scope exit.
    stream.sync();
  }

  // 4 buffers
  {
    std::vector<cudf::bitmask_type> a{0x10000000, 0x0000f000, 0xf0000000, 0x01000000, 0xa0000000};
    rmm::device_uvector<cudf::bitmask_type> da(a.size(), stream);
    JNI_CUDA_TRY(cudaMemcpyAsync(
      da.data(), a.data(), sizeof(cudf::bitmask_type) * a.size(), cudaMemcpyDefault, stream.get()));

    std::vector<cudf::bitmask_type> b{0x00010000, 0x00000f00, 0x0f000000, 0x00010000, 0x0b000000};
    rmm::device_uvector<cudf::bitmask_type> db(b.size(), stream);
    JNI_CUDA_TRY(cudaMemcpyAsync(
      db.data(), b.data(), sizeof(cudf::bitmask_type) * b.size(), cudaMemcpyDefault, stream.get()));

    std::vector<cudf::bitmask_type> c{0x00001000, 0x000000f0, 0x00f00000, 0x00000100, 0x000000a0};
    rmm::device_uvector<cudf::bitmask_type> dc(c.size(), stream);
    JNI_CUDA_TRY(cudaMemcpyAsync(
      dc.data(), c.data(), sizeof(cudf::bitmask_type) * c.size(), cudaMemcpyDefault, stream.get()));

    std::vector<cudf::bitmask_type> d{0x00000001, 0x0000000f, 0x000f0000, 0x00000001, 0x0000000b};
    rmm::device_uvector<cudf::bitmask_type> dd(c.size(), stream);
    JNI_CUDA_TRY(cudaMemcpyAsync(
      dd.data(), d.data(), sizeof(cudf::bitmask_type) * d.size(), cudaMemcpyDefault, stream.get()));

    std::vector<cudf::bitmask_type> expect{
      0x10011001, 0x0000ffff, 0xffff0000, 0x01010101, 0xab0000ab};
    auto d_result = cudf_spark_jni::bitmask_bitwise_or({{da}, {db}, {dc}, {dd}}, stream);
    JNI_EXPECTS(d_result->size() == expect.size(), "Unexpected output size");
    std::vector<cudf::bitmask_type> result(expect.size());
    JNI_CUDA_TRY(cudaMemcpy(result.data(),
                            d_result->data(),
                            result.size() * sizeof(cudf::bitmask_type),
                            cudaMemcpyDefault));
    JNI_EXPECTS(std::equal(result.begin(), result.end(), expect.begin()),
                "Results do not match expected");
    // Ensure async copies from host sources `a` through `d` complete before scope exit.
    stream.sync();
  }
}

TEST_F(UtilitiesTest, BitwiseOrEmptyInput)
{
  auto stream = cudf::get_default_stream();

  rmm::device_uvector<cudf::bitmask_type> da(0, stream);
  rmm::device_uvector<cudf::bitmask_type> db(0, stream);
  auto result = cudf_spark_jni::bitmask_bitwise_or({{da}, {db}}, stream);
  JNI_EXPECTS(result->size() == 0, "Expected empty output");
}

TEST_F(UtilitiesTest, BitwiseOrExpectedFailures)
{
  auto stream = cudf::get_default_stream();

  {
    std::vector<cudf::bitmask_type> a{10, 20, 30, 40};
    rmm::device_uvector<cudf::bitmask_type> da(a.size(), stream);
    JNI_CUDA_TRY(cudaMemcpyAsync(
      da.data(), a.data(), sizeof(cudf::bitmask_type) * a.size(), cudaMemcpyDefault, stream.get()));

    std::vector<cudf::bitmask_type> b{50, 60, 70};
    rmm::device_uvector<cudf::bitmask_type> db(b.size(), stream);
    JNI_CUDA_TRY(cudaMemcpyAsync(
      db.data(), b.data(), sizeof(cudf::bitmask_type) * b.size(), cudaMemcpyDefault, stream.get()));

    EXPECT_THROW(cudf_spark_jni::bitmask_bitwise_or({{da}, {db}}, stream), cudf::logic_error);
    stream.sync();
  }

  {
    EXPECT_THROW(cudf_spark_jni::bitmask_bitwise_or({}, stream), cudf::logic_error);
  }
}

TEST_F(UtilitiesTest, MakeAllNullStringsColumn)
{
  auto stream = cudf::get_default_stream();
  rmm::mr::statistics_resource_adaptor output_mr{cudf::get_current_device_resource_ref()};

  auto empty = cudf_spark_jni::make_all_null_strings_column(0, stream, output_mr);
  EXPECT_EQ(empty->type().id(), cudf::type_id::STRING);
  EXPECT_EQ(empty->size(), 0);
  EXPECT_EQ(output_mr.get_bytes_counter().total, 0);

  cudf::test::strings_column_wrapper expected{{"", "", "", "", ""}, {0, 0, 0, 0, 0}};
  auto nulls = cudf_spark_jni::make_all_null_strings_column(5, stream, output_mr);
  stream.sync();
  EXPECT_EQ(output_mr.get_bytes_counter().value, nulls->alloc_size());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, *nulls);

  EXPECT_THROW(cudf_spark_jni::make_all_null_strings_column(-1, stream, output_mr),
               cudf::logic_error);
  EXPECT_THROW(cudf_spark_jni::make_all_null_strings_column(
                 std::numeric_limits<cudf::size_type>::max(), stream, output_mr),
               std::overflow_error);
}
