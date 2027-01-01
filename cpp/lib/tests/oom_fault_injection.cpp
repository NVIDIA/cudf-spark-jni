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
#include <cudf_test/cudf_gtest.hpp>
#include <cudf_test/default_stream.hpp>
#include <cudf_test/memory_resource_utilities.hpp>

#include <cudf/column/column.hpp>
#include <cudf/dictionary/dictionary_factories.hpp>
#include <cudf/fixed_point/fixed_point.hpp>
#include <cudf/round.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/mr/callback_memory_resource.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>

#include <cuda/devices>
#include <cuda/memory_resource>
#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <cudf_spark/case_when.hpp>
#include <cudf_spark/decimal_utils.hpp>
#include <cudf_spark/dictionary_strings.hpp>
#include <cudf_spark/get_json_object.hpp>
#include <cudf_spark/multiply.hpp>
#include <cudf_spark/round_float.hpp>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <map>
#include <new>

namespace {

// The callbacks share this state even when cuDF copies the resource into an
// owning buffer.
struct fail_on_nth_alloc_resource {
  cuda::mr::device_resource_ref upstream;
  cuda::stream_ref stream;
  int nth_alloc;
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
    for (auto const& [address, alloc] : live) {
      bytes += alloc.bytes;
    }
    return bytes;
  }

  template <typename Pointer>
  Pointer record_allocation(cuda::stream_ref alloc_stream,
                            Pointer ptr,
                            std::size_t bytes,
                            std::size_t alignment)
  {
    try {
      auto const address = std::bit_cast<std::uintptr_t>(ptr);
      EXPECT_TRUE(live.try_emplace(address, allocation{bytes, alignment}).second);
    } catch (...) {
      upstream.deallocate(alloc_stream, ptr, bytes, alignment);
      throw;
    }
    return ptr;
  }

  auto allocate_impl(cuda::stream_ref alloc_stream, std::size_t bytes, std::size_t alignment)
  {
    EXPECT_EQ(alloc_stream.get(), stream.get());
    if (bytes == 0) { return upstream.allocate(alloc_stream, 0, alignment); }
    if (++calls == nth_alloc) {
      injected = true;
      throw std::bad_alloc{};
    }
    return record_allocation(
      alloc_stream, upstream.allocate(alloc_stream, bytes, alignment), bytes, alignment);
  }

  template <typename Pointer>
  void deallocate_impl(cuda::stream_ref alloc_stream,
                       Pointer ptr,
                       std::size_t bytes,
                       std::size_t alignment)
  {
    EXPECT_EQ(alloc_stream.get(), stream.get());
    if (bytes == 0) { return; }
    auto const it = live.find(std::bit_cast<std::uintptr_t>(ptr));
    ASSERT_NE(it, live.end());
    auto const alloc = it->second;
    EXPECT_EQ(bytes, alloc.bytes);
    EXPECT_EQ(alignment, alloc.alignment);
    live.erase(it);
    upstream.deallocate(alloc_stream, ptr, alloc.bytes, alloc.alignment);
  }

  rmm::mr::callback_memory_resource resource()
  {
    auto allocate = [this](cuda::stream_ref alloc_stream, auto bytes, auto alignment, auto) {
      return allocate_impl(alloc_stream, bytes, alignment);
    };
    auto deallocate = [this](
                        cuda::stream_ref alloc_stream, auto ptr, auto bytes, auto alignment, auto) {
      deallocate_impl(alloc_stream, ptr, bytes, alignment);
    };
    return {allocate, deallocate};
  }
};

struct OomFaultInjection : cudf::test::BaseFixture {
  cuda::stream stream{cuda::device_ref{rmm::get_current_cuda_device().value()}};
  rmm::mr::cuda_async_memory_resource upstream;

  struct outcome {
    int calls;
    bool injected;
    bool caught;
  };

  template <typename Operation>
  auto call_operation(Operation const& run,
                      bool explicit_mr,
                      rmm::mr::callback_memory_resource& output_mr)
  {
    if (explicit_mr) { return run(cuda::mr::device_resource_ref{output_mr}); }
    return run();
  }

  template <typename Operation>
  bool invoke(Operation const& run, fail_on_nth_alloc_resource const& output)
  {
    try {
      auto result = run();
      EXPECT_EQ(output.live_bytes(), result->alloc_size());
      return false;
    } catch (std::bad_alloc const&) {
      return true;
    } catch (cudf::cuda_error const& error) {
      // CUB C-style entry points (e.g. DeviceMemcpy::Batched) translate bad_alloc into
      // cudaErrorMemoryAllocation, which libcudf rethrows as cudf::cuda_error.
      if (error.error_code() == cudaErrorMemoryAllocation) { return true; }
      stream.sync();
      throw;
    } catch (...) {
      stream.sync();
      throw;
    }
  }

  template <typename Operation>
  outcome run_once(Operation const& run, bool explicit_mr, int nth_alloc)
  {
    // Track temporaries separately only when the caller supplies an output resource.
    fail_on_nth_alloc_resource output{upstream, stream, nth_alloc};
    fail_on_nth_alloc_resource temporary{upstream, stream, 0};
    auto output_mr = output.resource();
    cudf::test::scoped_current_device_resource const scope{explicit_mr ? temporary.resource()
                                                                       : output_mr};
    auto const caught = invoke(
      [this, &run, explicit_mr, &output_mr] { return call_operation(run, explicit_mr, output_mr); },
      output);
    stream.sync();
    EXPECT_EQ(output.live_bytes(), 0);
    EXPECT_EQ(temporary.live_bytes(), 0);
    return {output.calls, output.injected, caught};
  }

  template <typename Operation>
  void sweep_resource(Operation const& run, bool explicit_mr)
  {
    constexpr int limit = 32;
    auto const baseline = run_once(run, explicit_mr, 0);
    ASSERT_FALSE(baseline.injected);
    ASSERT_FALSE(baseline.caught);
    auto const allocations = baseline.calls;
    ASSERT_GT(allocations, 0);
    // Reserve at least one iteration for success past the last allocation.
    ASSERT_LT(allocations, limit);
    for (int nth_alloc = 1; nth_alloc <= limit; ++nth_alloc) {
      SCOPED_TRACE(nth_alloc);
      auto const result      = run_once(run, explicit_mr, nth_alloc);
      bool const should_fail = nth_alloc <= allocations;
      EXPECT_EQ(result.injected, should_fail);
      EXPECT_EQ(result.caught, should_fail);
      EXPECT_EQ(result.calls, should_fail ? nth_alloc : allocations);
    }
  }

  template <typename Operation>
  void sweep(Operation const& run)
  {
    // Finish input construction before switching streams and replacing the current resource.
    cudf::test::get_default_stream().sync();
    for (bool const explicit_mr : {true, false}) {
      SCOPED_TRACE(explicit_mr ? "explicit mr" : "current mr");
      sweep_resource(run, explicit_mr);
    }
  }
};

TEST_F(OomFaultInjection, Multiply)
{
  cudf::test::fixed_width_column_wrapper<int32_t> input({2, 3, 4}, {true, false, true});
  sweep([this, &input](auto... output_mr) {
    return cudf_spark_jni::multiply(input, input, false, true, stream, output_mr...);
  });
}

TEST_F(OomFaultInjection, Round)
{
  cudf::test::fixed_width_column_wrapper<double> input({1.125, 0.0, -2.75}, {true, false, true});
  sweep([this, &input](auto... output_mr) {
    return cudf_spark_jni::round(input, 2, cudf::rounding_method::HALF_UP, stream, output_mr...);
  });
}

cudf::test::fixed_point_column_wrapper<__int128_t> decimal_input()
{
  // Decimal kernels copy the whole 64-byte mask into the overflow column. Use a
  // full mask so that the copy reads only words written by bitmask_and, with no
  // padding.
  constexpr std::size_t num_rows = 512;
  std::array<__int128_t, num_rows> values{};
  std::array<bool, num_rows> valid{};
  values.fill(123);
  valid.fill(true);
  valid[0] = false;
  return {values.begin(), values.end(), valid.begin(), numeric::scale_type{-2}};
}

TEST_F(OomFaultInjection, AddDecimal128)
{
  auto input = decimal_input();
  sweep([this, &input](auto... output_mr) {
    return cudf::jni::add_decimal128(input, input, -2, stream, output_mr...);
  });
}

TEST_F(OomFaultInjection, SubDecimal128)
{
  auto input = decimal_input();
  sweep([this, &input](auto... output_mr) {
    return cudf::jni::sub_decimal128(input, input, -2, stream, output_mr...);
  });
}

TEST_F(OomFaultInjection, MultiplyDecimal128)
{
  auto input = decimal_input();
  sweep([this, &input](auto... output_mr) {
    return cudf::jni::multiply_decimal128(input, input, -2, true, stream, output_mr...);
  });
}

TEST_F(OomFaultInjection, GetJsonObjectFromMalformedPath)
{
  cudf::test::strings_column_wrapper input{R"({"a":1})", R"({"b":2})"};
  sweep([this, &input](auto... output_mr) {
    return cudf_spark_jni::get_json_object_from_path(
      cudf::strings_column_view{input}, "$[", stream, output_mr...);
  });
}

TEST_F(OomFaultInjection, SelectFirstTrueIndex)
{
  std::array<bool, 3> const values{true, true, false};
  std::array<bool, 3> const valid{true, false, true};
  cudf::test::fixed_width_column_wrapper<bool> input(values.begin(), values.end(), valid.begin());
  cudf::table_view const predicates{{input}};
  sweep([this, &predicates](auto... output_mr) {
    return cudf_spark_jni::select_first_true_index(predicates, stream, output_mr...);
  });
}

TEST_F(OomFaultInjection, DictionaryStringsAllNull)
{
  cudf::test::strings_column_wrapper empty_keys{};
  cudf::test::strings_column_wrapper one_key{"unused"};
  cudf::test::fixed_width_column_wrapper<int32_t> indices({-1, -1}, {false, false});
  auto keyless = cudf::make_dictionary_column(empty_keys, indices);
  auto keyed   = cudf::make_dictionary_column(one_key, indices);
  cudf::string_scalar target{"u", true, stream};
  stream.sync();
  for (cudf::column_view const& dict_view : {keyless->view(), keyed->view()}) {
    for (auto transform : {cudf_spark_jni::dictionary_to_upper,
                           cudf_spark_jni::dictionary_to_lower,
                           cudf_spark_jni::dictionary_trim}) {
      sweep([this, &dict_view, transform](cuda::mr::device_resource_ref output_mr =
                                            cudf::get_current_device_resource_ref()) {
        return transform(dict_view, 0, stream, output_mr).storage;
      });
    }
    for (auto predicate : {cudf_spark_jni::dictionary_starts_with,
                           cudf_spark_jni::dictionary_ends_with,
                           cudf_spark_jni::dictionary_contains}) {
      sweep([this, &dict_view, &target, predicate](cuda::mr::device_resource_ref output_mr =
                                                     cudf::get_current_device_resource_ref()) {
        return predicate(dict_view, target, stream, output_mr);
      });
    }
  }
}

TEST_F(OomFaultInjection, DictionaryStringsTransform)
{
  cudf::test::strings_column_wrapper two_keys{" alpha ", "BETA"};
  cudf::test::fixed_width_column_wrapper<int32_t> three_rows({0, -1, 1}, {true, false, true});
  auto small_keys = cudf::make_dictionary_column(two_keys, three_rows);

  cudf::test::strings_column_wrapper five_keys{" a ", "b", "c", "d", " e "};
  cudf::test::fixed_width_column_wrapper<int32_t> two_rows({0, -1}, {true, false});
  auto many_keys = cudf::make_dictionary_column(five_keys, two_rows);

  for (auto transform : {cudf_spark_jni::dictionary_to_upper,
                         cudf_spark_jni::dictionary_to_lower,
                         cudf_spark_jni::dictionary_trim}) {
    for (cudf::size_type const limit : {1, 2}) {
      sweep([this, &small_keys, transform, limit](cuda::mr::device_resource_ref output_mr =
                                                    cudf::get_current_device_resource_ref()) {
        return transform(small_keys->view(), limit, stream, output_mr).storage;
      });
    }
    sweep([this, &many_keys, transform](cuda::mr::device_resource_ref output_mr =
                                          cudf::get_current_device_resource_ref()) {
      return transform(many_keys->view(), 5, stream, output_mr).storage;
    });
  }
}

TEST_F(OomFaultInjection, DictionaryStringsPredicate)
{
  cudf::test::strings_column_wrapper two_keys{"alpha", "beta"};
  cudf::test::fixed_width_column_wrapper<int32_t> three_rows({0, -1, 1}, {true, false, true});
  auto gather_dict = cudf::make_dictionary_column(two_keys, three_rows);

  cudf::test::strings_column_wrapper five_keys{"alpha", "beta", "gamma", "delta", "era"};
  cudf::test::fixed_width_column_wrapper<int32_t> two_rows({0, -1}, {true, false});
  auto decode_dict = cudf::make_dictionary_column(five_keys, two_rows);

  cudf::string_scalar target{"a", true, stream};
  stream.sync();
  for (cudf::column_view const& dict_view : {gather_dict->view(), decode_dict->view()}) {
    for (auto predicate : {cudf_spark_jni::dictionary_starts_with,
                           cudf_spark_jni::dictionary_ends_with,
                           cudf_spark_jni::dictionary_contains}) {
      sweep([this, &dict_view, &target, predicate](cuda::mr::device_resource_ref output_mr =
                                                     cudf::get_current_device_resource_ref()) {
        return predicate(dict_view, target, stream, output_mr);
      });
    }
  }
}

}  // namespace
