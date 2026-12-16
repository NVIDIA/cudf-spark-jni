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

// Tests for the macros in `definitions.hpp`. This file is compiled as CUDA so that the
// `__CUDACC__` branch of `JNI_KERNEL` and `JNI_HOST_DEVICE` is also covered.

#include "definitions.hpp"

#include <cudf_test/base_fixture.hpp>

#include <cudf/utilities/default_stream.hpp>

#include <rmm/device_buffer.hpp>

#include <cuda_runtime_api.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace {

JNI_HOST_DEVICE int add_one(int x) { return x + 1; }

JNI_KERNEL void add_one_kernel(int* data) { data[threadIdx.x] = add_one(data[threadIdx.x]); }

struct DefinitionsTest : public cudf::test::BaseFixture {};

}  // namespace

TEST_F(DefinitionsTest, ExpectsDoesNotThrowWhenConditionHolds)
{
  EXPECT_NO_THROW(JNI_EXPECTS(1 + 1 == 2, "should not throw"));
}

TEST_F(DefinitionsTest, ExpectsThrowsLogicErrorByDefault)
{
  EXPECT_THROW(JNI_EXPECTS(false, "boom"), cudf::logic_error);
}

TEST_F(DefinitionsTest, ExpectsThrowsCustomException)
{
  EXPECT_THROW(JNI_EXPECTS(false, "boom", std::invalid_argument), std::invalid_argument);
}

TEST_F(DefinitionsTest, ExpectsBuildsMessageOnlyOnFailure)
{
  int calls     = 0;
  auto make_msg = [&]() {
    ++calls;
    return std::string{"lazy"};
  };
  JNI_EXPECTS(true, make_msg());
  EXPECT_EQ(calls, 0);
  EXPECT_THROW(JNI_EXPECTS(false, make_msg()), cudf::logic_error);
  EXPECT_EQ(calls, 1);
}

TEST_F(DefinitionsTest, FailMessageContainsLocationAndReason)
{
  try {
    JNI_FAIL("bad value");
    FAIL() << "JNI_FAIL should have thrown";
  } catch (cudf::logic_error const& e) {
    std::string const what = e.what();
    EXPECT_NE(what.find("CUDF failure at: "), std::string::npos);
    EXPECT_NE(what.find("definitions.cu"), std::string::npos);
    EXPECT_NE(what.find("bad value"), std::string::npos);
  }
}

TEST_F(DefinitionsTest, FailThrowsCustomException)
{
  EXPECT_THROW(JNI_FAIL("overflow", std::overflow_error), std::overflow_error);
}

TEST_F(DefinitionsTest, EmptyMessageIsReplaced)
{
  try {
    JNI_FAIL("");
    FAIL() << "JNI_FAIL should have thrown";
  } catch (cudf::logic_error const& e) {
    EXPECT_NE(std::string{e.what()}.find("(no message)"), std::string::npos);
  }
}

TEST_F(DefinitionsTest, KernelAndHostDeviceMacros)
{
  // JNI_HOST_DEVICE function called on the host.
  EXPECT_EQ(add_one(41), 42);

  // JNI_KERNEL calling the same JNI_HOST_DEVICE function on the device.
  auto const stream = cudf::get_default_stream();
  std::vector<int> host{1, 2, 3, 4};
  auto const bytes = host.size() * sizeof(int);
  rmm::device_buffer data(bytes, stream);
  auto* const d_data = static_cast<int*>(data.data());

  ASSERT_EQ(cudaMemcpyAsync(d_data, host.data(), bytes, cudaMemcpyDefault, stream.get()),
            cudaSuccess);
  add_one_kernel<<<1, static_cast<unsigned int>(host.size()), 0, stream.get()>>>(d_data);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaMemcpyAsync(host.data(), d_data, bytes, cudaMemcpyDefault, stream.get()),
            cudaSuccess);
  stream.sync();

  EXPECT_EQ(host, (std::vector<int>{2, 3, 4, 5}));
}

TEST_F(DefinitionsTest, CudaTryDoesNotThrowOnSuccess)
{
  int calls       = 0;
  auto calls_cuda = [&]() {
    ++calls;
    return cudaSuccess;
  };
  EXPECT_NO_THROW(JNI_CUDA_TRY(calls_cuda()));
  EXPECT_EQ(calls, 1);
}

TEST_F(DefinitionsTest, CudaTryThrowsAndClearsRecoverableError)
{
  // An impossible allocation fails with a recoverable error that stays pending.
  void* ptr                     = nullptr;
  std::size_t const huge_size   = std::size_t{1} << 62;
  cudaError_t const alloc_error = cudaMalloc(&ptr, huge_size);
  ASSERT_NE(alloc_error, cudaSuccess);
  ASSERT_EQ(cudaPeekAtLastError(), alloc_error);

  try {
    JNI_CUDA_TRY(cudaMalloc(&ptr, huge_size));
    FAIL() << "JNI_CUDA_TRY should have thrown";
  } catch (cudf::fatal_cuda_error const&) {
    FAIL() << "A recoverable error must not be reported as fatal";
  } catch (cudf::cuda_error const& e) {
    EXPECT_EQ(e.error_code(), alloc_error);
    std::string const what = e.what();
    EXPECT_EQ(what.rfind("CUDA error encountered at: ", 0), 0u);
    EXPECT_NE(what.find("definitions.cu"), std::string::npos);
    EXPECT_NE(what.find(cudaGetErrorName(alloc_error)), std::string::npos);
  }
  // JNI_CUDA_TRY must have cleared the pending error.
  EXPECT_EQ(cudaPeekAtLastError(), cudaSuccess);
}

TEST_F(DefinitionsTest, CheckCudaDoesNotThrowAfterValidWork)
{
  auto const stream = cudf::get_default_stream();
  rmm::device_buffer data(sizeof(int), stream);
  JNI_CUDA_TRY(cudaMemsetAsync(data.data(), 0, sizeof(int), stream.get()));
  add_one_kernel<<<1, 1, 0, stream.get()>>>(static_cast<int*>(data.data()));
  EXPECT_NO_THROW(JNI_CHECK_CUDA(stream.get()));
}
