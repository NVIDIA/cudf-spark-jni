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
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/memory_resource_utilities.hpp>

#include <cudf/strings/strings_column_view.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/mr/callback_memory_resource.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>

#include <cuda/memory_resource>
#include <cuda/stream>

#include <cudf_spark/case_when.hpp>
#include <cudf_spark/decimal_utils.hpp>
#include <cudf_spark/get_json_object.hpp>
#include <cudf_spark/multiply.hpp>
#include <cudf_spark/round_float.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <new>

namespace {

// The callbacks share this state even when cuDF copies the resource into an
// owning buffer.
struct fail_on_nth_alloc_resource {
  cuda::mr::device_resource_ref upstream;
  cuda::stream_ref stream;
  int nth;
  int calls     = 0;
  bool injected = false;

  struct allocation {
    std::size_t bytes;
    std::size_t alignment;
  };
  std::map<std::uintptr_t, allocation> live{};

  std::size_t live_bytes() const
  {
    std::size_t bytes = 0;
    for (auto const& [ptr, alloc] : live) {
      bytes += alloc.bytes;
    }
    return bytes;
  }

  rmm::mr::callback_memory_resource resource()
  {
    auto allocate = [this](cuda::stream_ref s, auto bytes, auto alignment, auto) {
      EXPECT_EQ(s.get(), stream.get());
      if (bytes == 0) { return upstream.allocate(s, 0, alignment); }
      if (++calls == nth) {
        injected = true;
        throw std::bad_alloc{};
      }
      auto ptr = upstream.allocate(s, bytes, alignment);
      try {
        EXPECT_TRUE(
          live.emplace(reinterpret_cast<std::uintptr_t>(ptr), allocation{bytes, alignment}).second);
      } catch (...) {
        upstream.deallocate(s, ptr, bytes, alignment);
        throw;
      }
      return ptr;
    };
    auto deallocate = [this](cuda::stream_ref s, auto ptr, auto bytes, auto alignment, auto) {
      EXPECT_EQ(s.get(), stream.get());
      if (bytes == 0) { return; }
      auto const it = live.find(reinterpret_cast<std::uintptr_t>(ptr));
      ASSERT_NE(it, live.end());
      auto const alloc = it->second;
      EXPECT_EQ(bytes, alloc.bytes);
      EXPECT_EQ(alignment, alloc.alignment);
      live.erase(it);
      upstream.deallocate(s, ptr, alloc.bytes, alloc.alignment);
    };
    return {allocate, deallocate};
  }
};

struct OomFaultInjection : cudf::test::BaseFixture {
  cuda::stream stream{cuda::device_ref{rmm::get_current_cuda_device().value()}};
  rmm::mr::cuda_async_memory_resource upstream;

  template <typename Operation>
  void sweep(Operation run)
  {
    // Finish input construction before switching streams and replacing the
    // current resource.
    cudf::test::get_default_stream().sync();
    for (bool explicit_mr : {true, false}) {
      SCOPED_TRACE(explicit_mr ? "explicit mr" : "current mr");
      constexpr int limit = 20;
      int allocations     = 0;
      for (int nth = 0; nth <= limit; ++nth) {
        SCOPED_TRACE(nth);
        // With an explicit output resource, track temporaries separately.
        // Omitting the argument makes both output and temporary allocations
        // eligible for injection.
        fail_on_nth_alloc_resource output{upstream, stream, nth};
        fail_on_nth_alloc_resource temporary{upstream, stream, 0};
        auto output_mr = output.resource();
        cudf::test::scoped_current_device_resource scope{explicit_mr ? temporary.resource()
                                                                     : output_mr};
        bool caught = false;
        try {
          auto result = explicit_mr ? run(cuda::mr::device_resource_ref{output_mr}) : run();
          EXPECT_EQ(output.live_bytes(), result->alloc_size());
        } catch (std::bad_alloc const&) {
          caught = true;
        } catch (...) {
          stream.sync();
          throw;
        }
        stream.sync();
        EXPECT_EQ(output.live_bytes(), 0);
        EXPECT_EQ(temporary.live_bytes(), 0);

        // Measure K on a successful call, then require failures exactly
        // at 1..K.
        if (nth == 0) {
          allocations = output.calls;
          ASSERT_GT(allocations, 0);
          ASSERT_LE(allocations, limit);
        }
        bool const should_fail = nth > 0 && nth <= allocations;
        EXPECT_EQ(output.injected, should_fail);
        EXPECT_EQ(caught, should_fail);
        EXPECT_EQ(output.calls, should_fail ? nth : allocations);
      }
    }
  }
};

TEST_F(OomFaultInjection, Multiply)
{
  cudf::test::fixed_width_column_wrapper<int32_t> input({2, 3, 4}, {1, 0, 1});
  sweep(
    [&](auto... mr) { return cudf_spark_jni::multiply(input, input, false, true, stream, mr...); });
}

TEST_F(OomFaultInjection, Round)
{
  cudf::test::fixed_width_column_wrapper<double> input({1.125, 0.0, -2.75}, {1, 0, 1});
  sweep([&](auto... mr) {
    return cudf_spark_jni::round(input, 2, cudf::rounding_method::HALF_UP, stream, mr...);
  });
}

cudf::test::fixed_point_column_wrapper<__int128_t> decimal_input()
{
  // Decimal kernels copy the whole 64-byte mask into the overflow column. Use a
  // full mask so that the copy reads only words written by bitmask_and, with no
  // padding.
  constexpr int rows = 512;
  std::array<__int128_t, rows> values{};
  std::array<bool, rows> valid{};
  values.fill(123);
  valid.fill(true);
  valid[0] = false;
  return {values.begin(), values.end(), valid.begin(), numeric::scale_type{-2}};
}

TEST_F(OomFaultInjection, AddDecimal128)
{
  auto input = decimal_input();
  sweep([&](auto... mr) { return cudf::jni::add_decimal128(input, input, -2, stream, mr...); });
}

TEST_F(OomFaultInjection, SubDecimal128)
{
  auto input = decimal_input();
  sweep([&](auto... mr) { return cudf::jni::sub_decimal128(input, input, -2, stream, mr...); });
}

TEST_F(OomFaultInjection, MultiplyDecimal128)
{
  auto input = decimal_input();
  sweep([&](auto... mr) {
    return cudf::jni::multiply_decimal128(input, input, -2, true, stream, mr...);
  });
}

TEST_F(OomFaultInjection, GetJsonObjectFromMalformedPath)
{
  cudf::test::strings_column_wrapper input{R"({"a":1})", R"({"b":2})"};
  sweep([&](auto... mr) {
    return cudf_spark_jni::get_json_object_from_path(
      cudf::strings_column_view{input}, "$[", stream, mr...);
  });
}

TEST_F(OomFaultInjection, SelectFirstTrueIndex)
{
  cudf::test::fixed_width_column_wrapper<bool> input({true, true, false}, {1, 0, 1});
  cudf::table_view const predicates{{input}};
  sweep(
    [&](auto... mr) { return cudf_spark_jni::select_first_true_index(predicates, stream, mr...); });
}

}  // namespace
