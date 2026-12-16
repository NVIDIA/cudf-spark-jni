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

#include "cuda_memcpy.hpp"
#include "definitions.hpp"
#include "protobuf/protobuf.hpp"
#include "protobuf/protobuf_host_helpers.hpp"
#include "protobuf/protobuf_kernels.cuh"

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/memory_resource_utilities.hpp>

#include <cudf/detail/utilities/buffer_factories.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/utilities.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/pinned_memory.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/error.hpp>
#include <rmm/mr/callback_memory_resource.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>

#include <cuda/iterator>
#include <cuda/memory_resource>
#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

class ProtobufHelpersTest : public cudf::test::BaseFixture {};

namespace {

namespace protobuf = cudf_spark_jni::protobuf;

protobuf::protobuf_decode_context make_numeric_enum_context(int64_t default_value)
{
  auto const stream = cudf::get_default_stream();

  std::vector<cudf::detail::host_vector<uint8_t>> default_strings;
  default_strings.emplace_back(cudf::detail::make_pinned_vector_async<uint8_t>(0, stream));

  std::vector<cudf::detail::host_vector<int32_t>> enum_valid_values;
  auto& values =
    enum_valid_values.emplace_back(cudf::detail::make_pinned_vector_async<int32_t>(3, stream));
  std::iota(values.begin(), values.end(), 0);

  std::vector<std::vector<cudf::detail::host_vector<uint8_t>>> enum_names(1);
  return {{{.field_number      = 1,
            .parent_idx        = -1,
            .wire_type         = protobuf::proto_wire_type::VARINT,
            .output_type       = cudf::type_id::INT32,
            .encoding          = protobuf::proto_encoding::DEFAULT,
            .has_default_value = true}},
          {default_value},
          {0.0},
          {false},
          std::move(default_strings),
          std::move(enum_valid_values),
          std::move(enum_names),
          true};
}

}  // namespace

TEST_F(ProtobufHelpersTest, NumericEnumDefaultMustFitInt32)
{
  EXPECT_NO_THROW(make_numeric_enum_context(2));
  EXPECT_THROW(make_numeric_enum_context(int64_t{1} << 42), std::invalid_argument);
}

TEST_F(ProtobufHelpersTest, StructAndRepeatedBytesDefaultsAreRejected)
{
  auto make_context = [](cudf::type_id type, bool repeated) {
    return protobuf::protobuf_decode_context{{{.field_number      = 1,
                                               .parent_idx        = -1,
                                               .wire_type         = protobuf::proto_wire_type::LEN,
                                               .output_type       = type,
                                               .is_repeated       = repeated,
                                               .has_default_value = true}},
                                             true,
                                             cudf::get_default_stream()};
  };
  EXPECT_THROW(make_context(cudf::type_id::STRUCT, false), std::invalid_argument);
  EXPECT_THROW(make_context(cudf::type_id::LIST, true), std::invalid_argument);
}

TEST_F(ProtobufHelpersTest, VisibleFieldUnderHiddenParentIsRejected)
{
  auto make_context = [](std::vector<bool> output_fields) {
    std::vector<protobuf::nested_field_descriptor> schema{
      {.field_number = 1,
       .parent_idx   = -1,
       .wire_type    = protobuf::proto_wire_type::LEN,
       .output_type  = cudf::type_id::STRUCT,
       .encoding     = protobuf::proto_encoding::DEFAULT},
      {.field_number = 1,
       .parent_idx   = 0,
       .depth        = 1,
       .wire_type    = protobuf::proto_wire_type::VARINT,
       .output_type  = cudf::type_id::INT32,
       .encoding     = protobuf::proto_encoding::DEFAULT}};
    return protobuf::protobuf_decode_context{
      std::move(schema), true, cudf::get_default_stream(), std::move(output_fields)};
  };
  EXPECT_NO_THROW(make_context({true, false}));
  EXPECT_THROW(make_context({false, true}), std::invalid_argument);
}

TEST_F(ProtobufHelpersTest, AtomicFlagBufferIsPaddedAndZeroed)
{
  auto const stream = cudf::get_default_stream();
  for (std::size_t num_rows : {0, 1, 2, 3, 4, 5, 7, 8, 9}) {
    SCOPED_TRACE(num_rows);
    auto flags = protobuf::detail::make_zeroed_atomic_flag_buffer(
      num_rows, stream, cudf::get_current_device_resource_ref());
    EXPECT_EQ(num_rows == 0, flags.is_empty());
    EXPECT_GE(flags.alignment(), alignof(uint32_t));
    EXPECT_EQ(0u, flags.size() % sizeof(uint32_t));
    EXPECT_GE(flags.size(), num_rows);
    EXPECT_LT(flags.size() - num_rows, sizeof(uint32_t));
    if (num_rows == 0) {
      EXPECT_EQ(nullptr, flags.data());
      continue;
    }
    EXPECT_EQ(0u, reinterpret_cast<std::uintptr_t>(flags.data()) % alignof(uint32_t));
    std::vector<uint8_t> bytes(flags.size());
    CUDF_CUDA_TRY(cudf_spark_jni::memcpy_async(bytes.data(), flags.data(), bytes.size(), stream));
    stream.sync();
    EXPECT_EQ(std::vector<uint8_t>(bytes.size(), 0), bytes);
  }
}

TEST_F(ProtobufHelpersTest, NullMaskFromPaddedValidUsesZeroLogicalRows)
{
  cuda::stream_ref stream = cudf::get_default_stream();

  std::array<bool, 1> h_valid{false};
  rmm::device_uvector<bool> valid(h_valid.size(), stream);
  CUDF_CUDA_TRY(cudf_spark_jni::memcpy_async(
    valid.data(), h_valid.data(), h_valid.size() * sizeof(bool), stream));

  auto [mask, null_count] = cudf_spark_jni::protobuf::detail::make_null_mask_from_valid(
    valid, 0, stream, cudf::get_current_device_resource_ref());

  EXPECT_EQ(0u, mask.size());
  EXPECT_EQ(nullptr, mask.data());
  EXPECT_EQ(0, null_count);
  // The batch API defers reading `h_valid`; the sync guarantees that deferred read completes
  // before `h_valid` is destroyed at scope exit.
  stream.sync();
}

TEST_F(ProtobufHelpersTest, NullMaskFromPaddedValidIgnoresTail)
{
  cuda::stream_ref stream = cudf::get_default_stream();

  std::array<bool, 3> h_valid{true, false, false};
  rmm::device_uvector<bool> valid(h_valid.size(), stream);
  CUDF_CUDA_TRY(cudf_spark_jni::memcpy_async(
    valid.data(), h_valid.data(), h_valid.size() * sizeof(bool), stream));

  auto [mask, null_count] = cudf_spark_jni::protobuf::detail::make_null_mask_from_valid(
    valid, 2, stream, cudf::get_current_device_resource_ref());

  EXPECT_EQ(cudf::bitmask_allocation_size_words(2), mask.size());
  EXPECT_EQ(1, null_count);

  std::vector<cudf::bitmask_type> h_mask(mask.size());
  CUDF_CUDA_TRY(cudf_spark_jni::memcpy_async(
    h_mask.data(), mask.data(), mask.size() * sizeof(cudf::bitmask_type), stream));
  // The batch API defers both operations: the H2D source read of `h_valid` above, and the D2H
  // destination write into `h_mask` here. The sync completes both before `h_valid` is destroyed
  // at scope exit and before the EXPECT_TRUE reads of `h_mask` below.
  stream.sync();

  EXPECT_TRUE(cudf::bit_is_set(h_mask.data(), 0));
  EXPECT_FALSE(cudf::bit_is_set(h_mask.data(), 1));
}

TEST_F(ProtobufHelpersTest, NullMaskFromAllValidRowsIsEmpty)
{
  cuda::stream_ref stream = cudf::get_default_stream();

  std::array<bool, 2> h_valid{true, true};
  rmm::device_uvector<bool> valid(h_valid.size(), stream);
  CUDF_CUDA_TRY(cudf_spark_jni::memcpy_async(
    valid.data(), h_valid.data(), h_valid.size() * sizeof(bool), stream));

  auto [mask, null_count] = cudf_spark_jni::protobuf::detail::make_null_mask_from_valid(
    valid, h_valid.size(), stream, cudf::get_current_device_resource_ref());

  EXPECT_EQ(0u, mask.size());
  EXPECT_EQ(nullptr, mask.data());
  EXPECT_EQ(0, null_count);
  // The batch API defers reading `h_valid`; the sync guarantees that deferred read completes
  // before `h_valid` is destroyed at scope exit.
  stream.sync();
}

namespace cudf_spark_jni::protobuf::detail {

std::ostream& operator<<(std::ostream& out, field_location const& location)
{
  return out << "{offset=" << location.offset << ", length=" << location.length << "}";
}

}  // namespace cudf_spark_jni::protobuf::detail

namespace {

namespace protobuf_detail = cudf_spark_jni::protobuf::detail;
using protobuf_detail::field_location;

// Named accessors avoid member-pointer template arguments in NVCC's generated host stubs.
struct input_location_accessor {
  template <typename Provider>
  __device__ field_location operator()(Provider const& provider, int row) const
  {
    return provider.input_location(row);
  }
};

struct row_location_accessor {
  __device__ field_location operator()(protobuf_detail::nested_location_provider const& provider,
                                       int row,
                                       protobuf_detail::protobuf_error* error) const
  {
    return provider.row_location(row, error);
  }
};

template <typename Accessor, typename Provider, typename Output, typename... Args>
JNI_KERNEL void invoke_provider_kernel(Provider const* providers,
                                       int num_probes,
                                       Output* output,
                                       Args... args)
{
  auto const idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx < num_probes) { output[idx] = Accessor{}(providers[idx], args...); }
}

template <typename Accessor, typename Provider, typename... Args>
auto invoke_provider(std::vector<Provider> const& providers, Args... args)
{
  using result_t        = std::invoke_result_t<Accessor, Provider const&, Args...>;
  auto const stream     = cudf::get_default_stream();
  auto const mr         = cudf::get_current_device_resource_ref();
  auto const num_probes = static_cast<int>(providers.size());
  if (num_probes == 0) { return std::vector<result_t>{}; }
  auto const d_providers = cudf::detail::make_device_uvector_async(providers, stream, mr);
  rmm::device_uvector<result_t> d_output(num_probes, stream, mr);
  invoke_provider_kernel<Accessor>
    <<<1, num_probes, 0, stream.get()>>>(d_providers.data(), num_probes, d_output.data(), args...);
  CUDF_CHECK_CUDA(stream.get());
  return cudf::detail::make_std_vector(d_output, stream);
}

struct rebase_probe {
  field_location location;
  int64_t base;
  protobuf_detail::protobuf_error* error;
};

JNI_KERNEL void rebase_locations_kernel(rebase_probe const* probes,
                                        int num_probes,
                                        field_location* output)
{
  auto const idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= num_probes) return;
  auto const& probe = probes[idx];
  output[idx]       = protobuf_detail::rebase_location(probe.location, probe.base, probe.error);
}

template <typename Actual, typename Expected>
void expect_locations(Actual const& actual, Expected const& expected)
{
  ASSERT_EQ(actual.size(), expected.size());
  for (size_t i = 0; i < expected.size(); ++i) {
    SCOPED_TRACE(i);
    EXPECT_EQ(actual[i], expected[i]);
  }
}

}  // namespace

TEST_F(ProtobufHelpersTest, FieldLocationPresence)
{
  EXPECT_FALSE(field_location::missing().is_present());
  EXPECT_FALSE((field_location{field_location::INVALID_OFFSET, 7}.is_present()));
  EXPECT_TRUE((field_location{0, 0}.is_present()));
  EXPECT_TRUE((field_location{0, 7}.is_present()));
  EXPECT_TRUE((field_location{std::numeric_limits<int32_t>::max(), 0}.is_present()));
  EXPECT_TRUE((field_location{field_location::INVALID_OFFSET - 1, 0}.is_present()));
}

TEST_F(ProtobufHelpersTest, TopLevelInputLocationsRebaseSlices)
{
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();
  auto const offsets =
    cudf::detail::make_device_uvector(std::vector<int32_t>{100, 120}, stream, mr);
  auto const locations = cudf::detail::make_device_uvector(
    std::vector<field_location>{
      {2, 3}, {4, 0}, field_location::missing(), {std::numeric_limits<int32_t>::max(), 0}},
    stream,
    mr);
  std::vector<protobuf_detail::top_level_location_provider> const probes{
    {offsets.data(), 100, locations.data(), 0, 4},
    {offsets.data(), 100, locations.data(), 1, 4},
    {offsets.data(), 100, locations.data(), 2, 4},
    {offsets.data(), 101, locations.data(), 0, 4},
    {offsets.data(), 99, locations.data(), 3, 4}};
  auto const expected = std::to_array<field_location>({{2, 3},
                                                       {4, 0},
                                                       field_location::missing(),
                                                       field_location::missing(),
                                                       field_location::missing()});
  expect_locations(invoke_provider<input_location_accessor>(probes, 0), expected);
}

TEST_F(ProtobufHelpersTest, NestedRowLocationsPreservePresenceAndCheckOverflow)
{
  auto const stream  = cudf::get_default_stream();
  auto const mr      = cudf::get_current_device_resource_ref();
  auto const parents = cudf::detail::make_device_uvector(
    std::vector<field_location>{
      {5, 10}, field_location::missing(), {std::numeric_limits<int32_t>::max(), 0}},
    stream,
    mr);
  auto const children = cudf::detail::make_device_uvector(
    std::vector<field_location>{{2, 3}, {4, 0}, field_location::missing()}, stream, mr);
  std::vector<protobuf_detail::nested_location_provider> const probes{
    {nullptr, 0, parents.data(), children.data(), 0, 3},
    {nullptr, 0, parents.data(), children.data(), 1, 3},
    {nullptr, 0, parents.data(), children.data(), 2, 3},
    {nullptr, 0, parents.data() + 1, children.data(), 0, 3},
    {nullptr, 0, parents.data() + 2, children.data(), 0, 3}};
  auto const expected = std::to_array<field_location>({{7, 3},
                                                       {9, 0},
                                                       field_location::missing(),
                                                       field_location::missing(),
                                                       field_location::missing()});
  expect_locations(invoke_provider<row_location_accessor>(probes, 0, nullptr), expected);
}

TEST_F(ProtobufHelpersTest, NestedInputLocationsRebaseSlices)
{
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();
  auto const offsets =
    cudf::detail::make_device_uvector(std::vector<int32_t>{100, 120}, stream, mr);
  auto const parents = cudf::detail::make_device_uvector(
    std::vector<field_location>{{5, 10}, field_location::missing()}, stream, mr);
  auto const children = cudf::detail::make_device_uvector(
    std::vector<field_location>{{2, 3}, {std::numeric_limits<int32_t>::max() - 5, 0}}, stream, mr);
  std::vector<protobuf_detail::nested_location_provider> const probes{
    {offsets.data(), 90, parents.data(), children.data(), 0, 2},
    {offsets.data(), 90, parents.data() + 1, children.data(), 0, 2},
    {offsets.data(), 101, parents.data(), children.data(), 0, 2},
    {offsets.data(), 99, parents.data(), children.data(), 1, 2}};
  auto const expected = std::to_array<field_location>(
    {{17, 3}, field_location::missing(), field_location::missing(), field_location::missing()});
  expect_locations(invoke_provider<input_location_accessor>(probes, 0), expected);
}

TEST_F(ProtobufHelpersTest, OccurrenceInputLocationsRebaseRowsAndParents)
{
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();
  auto const offsets =
    cudf::detail::make_device_uvector(std::vector<int32_t>{100, 120}, stream, mr);
  auto const parents = cudf::detail::make_device_uvector(
    std::vector<field_location>{
      {5, 10}, field_location::missing(), {std::numeric_limits<int32_t>::max(), 0}},
    stream,
    mr);
  auto const occurrences = cudf::detail::make_device_uvector(
    std::vector<protobuf_detail::field_occurrence>{{0, 2, 3},
                                                   {0, std::numeric_limits<int32_t>::max(), 0}},
    stream,
    mr);
  protobuf_detail::protobuf_input_view const input{nullptr, 30, offsets.data(), 90, 1};
  auto negative_base        = input;
  negative_base.base_offset = 101;
  std::vector<protobuf_detail::field_occurrence_location_provider> const probes{
    {input, {parents.data(), 1, nullptr}, occurrences.data()},
    {input, {nullptr, 0, nullptr}, occurrences.data()},
    {input, {parents.data() + 1, 1, nullptr}, occurrences.data()},
    {input, {parents.data() + 2, 1, nullptr}, occurrences.data()},
    {negative_base, {parents.data(), 1, nullptr}, occurrences.data()},
    {input, {nullptr, 0, nullptr}, occurrences.data() + 1}};
  auto const expected = std::to_array<field_location>({{17, 3},
                                                       {12, 3},
                                                       field_location::missing(),
                                                       field_location::missing(),
                                                       field_location::missing(),
                                                       field_location::missing()});
  expect_locations(invoke_provider<input_location_accessor>(probes, 0), expected);
}

TEST_F(ProtobufHelpersTest, OccurrenceInputLocationsUseOwningRow)
{
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();
  std::vector<int32_t> const h_offsets{100, 120, 150};
  std::vector<field_location> const h_parents{{5, 10}, {7, 12}};
  std::vector<protobuf_detail::field_occurrence> const h_occurrences{{1, 2, 3}, {0, 4, 2}};
  auto const offsets     = cudf::detail::make_device_uvector_async(h_offsets, stream, mr);
  auto const parents     = cudf::detail::make_device_uvector_async(h_parents, stream, mr);
  auto const occurrences = cudf::detail::make_device_uvector_async(h_occurrences, stream, mr);
  protobuf_detail::protobuf_input_view const input{nullptr, 50, offsets.data(), 100, 2};
  std::vector<protobuf_detail::field_occurrence_location_provider> const probes{
    {input, {parents.data(), 2, nullptr}, occurrences.data()},
    {input, {nullptr, 0, nullptr}, occurrences.data()}};
  expect_locations(invoke_provider<input_location_accessor>(probes, 0),
                   std::to_array<field_location>({{29, 3}, {22, 3}}));
  expect_locations(invoke_provider<input_location_accessor>(probes, 1),
                   std::to_array<field_location>({{9, 2}, {4, 2}}));
}

TEST_F(ProtobufHelpersTest, RebaseLocationChecksBoundsAndReportsOverflow)
{
  using protobuf_detail::protobuf_error;
  auto const stream     = cudf::get_default_stream();
  auto const mr         = cudf::get_current_device_resource_ref();
  auto const max_offset = static_cast<uint32_t>(std::numeric_limits<int32_t>::max());
  auto const expected   = std::to_array<field_location>({{max_offset, 0},
                                                         field_location::missing(),
                                                         field_location::missing(),
                                                         field_location::missing(),
                                                         field_location::missing(),
                                                         field_location::missing(),
                                                         field_location::missing()});
  auto errors =
    cudf::detail::make_zeroed_device_uvector_async<protobuf_error>(expected.size(), stream, mr);
  std::vector<rebase_probe> const probes{
    {{max_offset, 0}, 0, errors.data()},
    {{max_offset, 0}, 1, errors.data() + 1},
    {{2, 0}, -1, errors.data() + 2},
    {{1, 0}, std::numeric_limits<int64_t>::max(), errors.data() + 3},
    {field_location::missing(), 0, errors.data() + 4},
    {{max_offset + 1, 0}, 0, errors.data() + 5},
    {{field_location::INVALID_OFFSET - 1, 0}, 0, errors.data() + 6}};
  auto const d_probes = cudf::detail::make_device_uvector_async(probes, stream, mr);
  rmm::device_uvector<field_location> output(probes.size(), stream, mr);
  auto const num_probes = static_cast<int>(probes.size());
  rebase_locations_kernel<<<1, num_probes, 0, stream.get()>>>(
    d_probes.data(), num_probes, output.data());
  CUDF_CHECK_CUDA(stream.get());
  expect_locations(cudf::detail::make_std_vector(output, stream), expected);
  std::vector<protobuf_error> const expected_errors{protobuf_error::NONE,
                                                    protobuf_error::OVERFLOW,
                                                    protobuf_error::OVERFLOW,
                                                    protobuf_error::OVERFLOW,
                                                    protobuf_error::NONE,
                                                    protobuf_error::OVERFLOW,
                                                    protobuf_error::OVERFLOW};
  EXPECT_EQ(cudf::detail::make_std_vector(errors, stream), expected_errors);
}

TEST_F(ProtobufHelpersTest, ByteLengthsUseDefaultOnlyForMissingFields)
{
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();
  auto const offsets =
    cudf::detail::make_device_uvector(std::vector<int32_t>{0, 10, 20, 20}, stream, mr);
  auto const locations = cudf::detail::make_device_uvector(
    std::vector<field_location>{{0, 3}, field_location::missing(), {0, 0}}, stream, mr);
  protobuf_detail::top_level_location_provider const provider{
    offsets.data(), 0, locations.data(), 0, 1};
  rmm::device_uvector<int32_t> lengths(3, stream, mr);
  protobuf_detail::extract_lengths_kernel<<<1, 3, 0, stream.get()>>>(provider, 3, lengths.data());
  CUDF_CHECK_CUDA(stream.get());
  EXPECT_EQ(cudf::detail::make_std_vector(lengths, stream), (std::vector<int32_t>{3, 0, 0}));
  protobuf_detail::extract_lengths_kernel<<<1, 3, 0, stream.get()>>>(
    provider, 3, lengths.data(), {.length = 7});
  CUDF_CHECK_CUDA(stream.get());
  EXPECT_EQ(cudf::detail::make_std_vector(lengths, stream), (std::vector<int32_t>{3, 7, 0}));
}

TEST_F(ProtobufHelpersTest, UnsignedFragmentLengthsRetainSignedOffsetLimit)
{
  auto const stream     = cudf::get_default_stream();
  auto const mr         = cudf::get_current_device_resource_ref();
  auto const max_length = static_cast<uint32_t>(std::numeric_limits<int32_t>::max());
  auto make_offsets     = [&](uint32_t length, int count) {
    return protobuf_detail::make_list_offsets_from_counts(
      cuda::make_constant_iterator(length), count, "Merged singular message", stream, mr, mr);
  };
  auto const empty = make_offsets(0, 0);
  EXPECT_EQ(empty.total_count, 0);
  EXPECT_EQ(cudf::detail::make_std_vector(empty.offsets, stream), (std::vector<int32_t>{0}));
  auto const zero = make_offsets(0, 1);
  EXPECT_EQ(zero.total_count, 0);
  EXPECT_EQ(cudf::detail::make_std_vector(zero.offsets, stream), (std::vector<int32_t>{0, 0}));
  auto const boundary = make_offsets(max_length, 1);
  EXPECT_EQ(boundary.total_count, std::numeric_limits<int32_t>::max());
  EXPECT_EQ(cudf::detail::make_std_vector(boundary.offsets, stream),
            (std::vector<int32_t>{0, std::numeric_limits<int32_t>::max()}));

  auto const lengths   = std::to_array<uint32_t>({0, 1, max_length - 1});
  auto const d_lengths = cudf::detail::make_device_uvector_async(lengths, stream, mr);
  auto const offsets   = protobuf_detail::make_list_offsets_from_counts(
    d_lengths.begin(), lengths.size(), "Merged singular message", stream, mr, mr);
  EXPECT_EQ(offsets.total_count, std::numeric_limits<int32_t>::max());
  EXPECT_EQ(cudf::detail::make_std_vector(offsets.offsets, stream),
            (std::vector<int32_t>{0, 0, 1, std::numeric_limits<int32_t>::max()}));
  EXPECT_THROW(make_offsets(max_length + 1, 1), cudf::logic_error);
  EXPECT_THROW(make_offsets(max_length, 2), cudf::logic_error);
  EXPECT_THROW(make_offsets(std::numeric_limits<uint32_t>::max(), 1), cudf::logic_error);
}

TEST_F(ProtobufHelpersTest, FragmentValidationRejectsUnsupportedLocations)
{
  using protobuf_detail::protobuf_error;
  auto const stream    = cudf::get_default_stream();
  auto const mr        = cudf::get_current_device_resource_ref();
  auto const oversized = static_cast<uint32_t>(std::numeric_limits<int32_t>::max()) + 1;
  struct validation_case {
    field_location parent;
    field_location fragment;
    protobuf_error expected;
  };
  auto const cases = std::to_array<validation_case>(
    {{{0, 8}, {0, 0}, protobuf_error::NONE},
     {{0, 8}, {0, oversized}, protobuf_error::BOUNDS},
     {{0, 8}, {0, std::numeric_limits<uint32_t>::max()}, protobuf_error::BOUNDS},
     {{0, 8}, {oversized, 0}, protobuf_error::BOUNDS},
     {{0, 8}, {7, 2}, protobuf_error::BOUNDS},
     {field_location::missing(), {0, 0}, protobuf_error::BOUNDS},
     {{0, 8}, field_location::missing(), protobuf_error::BOUNDS},
     {field_location::missing(), {0, oversized}, protobuf_error::BOUNDS}});
  auto const bytes   = cudf::detail::make_zeroed_device_uvector_async<uint8_t>(8, stream, mr);
  auto const offsets = cudf::detail::make_device_uvector(std::vector<int32_t>{0, 8, 8}, stream, mr);
  auto const top_rows = cudf::detail::make_device_uvector(std::vector<int32_t>{1, 0}, stream, mr);
  protobuf_detail::protobuf_input_view const input{bytes.data(), 8, offsets.data(), 0, 2};
  for (size_t i = 0; i < cases.size(); ++i) {
    SCOPED_TRACE(i);
    auto const& test   = cases[i];
    auto const parents = cudf::detail::make_device_uvector(
      std::vector<field_location>{test.parent, {0, 0}}, stream, mr);
    auto const occurrences = cudf::detail::make_device_uvector(
      std::vector<protobuf_detail::field_occurrence>{
        {0, test.fragment.offset, test.fragment.length}},
      stream,
      mr);
    auto invalid_rows     = cudf::detail::make_zeroed_device_uvector_async<bool>(2, stream, mr);
    auto invalid_top_rows = cudf::detail::make_zeroed_device_uvector_async<bool>(2, stream, mr);
    auto error = cudf::detail::make_zeroed_device_uvector_async<protobuf_error>(1, stream, mr);
    protobuf_detail::launch_validate_message_fragments(
      {input, {parents.data(), 2, top_rows.data()}, occurrences.data()},
      {},
      1,
      invalid_rows.data(),
      invalid_top_rows.data(),
      error.data(),
      0,
      stream);
    EXPECT_EQ(cudf::detail::make_std_vector(error, stream)[0], test.expected);
    auto const failed     = test.expected != protobuf_error::NONE;
    auto const row_errors = cudf::detail::make_host_vector(invalid_rows, stream);
    auto const top_errors = cudf::detail::make_host_vector(invalid_top_rows, stream);
    EXPECT_EQ(row_errors[0], failed);
    EXPECT_FALSE(row_errors[1]);
    EXPECT_FALSE(top_errors[0]);
    EXPECT_EQ(top_errors[1], failed);
  }
}

namespace protobuf_test_detail {

class tracking_pinned_resource {
 public:
  explicit tracking_pinned_resource(
    cuda::mr::host_device_resource_ref upstream,
    std::atomic<int>& alloc_count,
    std::function<void(void*, std::size_t, cuda::stream_ref)> on_free = {})
    : upstream_(upstream), alloc_count_(&alloc_count), on_free_(std::move(on_free))
  {
  }

  void* allocate_sync(std::size_t bytes, std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT)
  {
    alloc_count_->fetch_add(1);
    return upstream_.allocate_sync(bytes, alignment);
  }

  void* allocate(cuda::stream_ref stream,
                 std::size_t bytes,
                 std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT)
  {
    alloc_count_->fetch_add(1);
    return upstream_.allocate(stream, bytes, alignment);
  }

  void deallocate_sync(void* ptr,
                       std::size_t bytes,
                       std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) noexcept
  {
    upstream_.deallocate_sync(ptr, bytes, alignment);
  }

  void deallocate(cuda::stream_ref stream,
                  void* ptr,
                  std::size_t bytes,
                  std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) noexcept
  {
    if (on_free_) { on_free_(ptr, bytes, stream); }
    upstream_.deallocate(stream, ptr, bytes, alignment);
  }

  bool operator==(tracking_pinned_resource const& other) const { return this == &other; }

  friend void get_property(tracking_pinned_resource const&, cuda::mr::host_accessible) noexcept {}
  friend void get_property(tracking_pinned_resource const&, cuda::mr::device_accessible) noexcept {}

 private:
  cuda::mr::host_device_resource_ref upstream_;
  std::atomic<int>* alloc_count_;
  std::function<void(void*, std::size_t, cuda::stream_ref)> on_free_;
};

class scoped_pinned_memory_resource {
 public:
  explicit scoped_pinned_memory_resource(cuda::mr::host_device_resource_ref mr)
    : previous_(cudf::set_pinned_memory_resource(mr))
  {
  }

  ~scoped_pinned_memory_resource() { cudf::set_pinned_memory_resource(previous_); }

  scoped_pinned_memory_resource(scoped_pinned_memory_resource const&)            = delete;
  scoped_pinned_memory_resource& operator=(scoped_pinned_memory_resource const&) = delete;

 private:
  cuda::mr::host_device_resource_ref previous_;
};

void enqueue_delay_marker(cuda::stream_ref stream, std::atomic<int>& completed)
{
  CUDF_CUDA_TRY(cudaLaunchHostFunc(
    stream.get(),
    [](void* state) {
      std::this_thread::sleep_for(std::chrono::milliseconds{40});
      static_cast<std::atomic<int>*>(state)->fetch_add(1);
    },
    &completed));
}

cudf::detail::host_vector<uint8_t> make_pinned_bytes(std::string const& s, cuda::stream_ref stream)
{
  auto vec = cudf::detail::make_pinned_vector_async<uint8_t>(s.size(), stream);
  std::copy(s.begin(), s.end(), vec.begin());
  return vec;
}

std::unique_ptr<cudf::column> make_repeated_binary_column(std::vector<uint8_t> const& row,
                                                          int num_rows,
                                                          cuda::stream_ref stream,
                                                          cuda::mr::device_resource_ref mr)
{
  std::vector<int32_t> h_offsets(static_cast<std::size_t>(num_rows) + 1);
  std::vector<uint8_t> h_bytes;
  h_bytes.reserve(static_cast<std::size_t>(num_rows) * row.size());
  for (int i = 0; i < num_rows; ++i) {
    h_offsets[i] = static_cast<int32_t>(h_bytes.size());
    h_bytes.insert(h_bytes.end(), row.begin(), row.end());
  }
  h_offsets[num_rows] = static_cast<int32_t>(h_bytes.size());
  auto d_offsets      = cudf::detail::make_device_buffer(h_offsets, stream, mr);
  auto d_bytes        = cudf::detail::make_device_buffer(h_bytes, stream, mr);
  auto offsets_col    = protobuf_detail::make_offsets_column(num_rows, std::move(d_offsets));
  auto child_col =
    std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::UINT8},
                                   static_cast<cudf::size_type>(h_bytes.size()),
                                   std::move(d_bytes),
                                   cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED),
                                   0);
  return cudf::make_lists_column(num_rows,
                                 std::move(offsets_col),
                                 std::move(child_col),
                                 0,
                                 cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
}

}  // namespace protobuf_test_detail

using namespace protobuf_test_detail;

TEST_F(ProtobufHelpersTest, StringAndBytesDefaultsRequirePresentParent)
{
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();
  protobuf::protobuf_decode_context ctx{{{.field_number = 1,
                                          .parent_idx   = -1,
                                          .wire_type    = protobuf::proto_wire_type::LEN,
                                          .output_type  = cudf::type_id::STRUCT},
                                         {.field_number      = 1,
                                          .parent_idx        = 0,
                                          .depth             = 1,
                                          .wire_type         = protobuf::proto_wire_type::LEN,
                                          .output_type       = cudf::type_id::LIST,
                                          .has_default_value = true},
                                         {.field_number      = 2,
                                          .parent_idx        = 0,
                                          .depth             = 1,
                                          .wire_type         = protobuf::proto_wire_type::LEN,
                                          .output_type       = cudf::type_id::STRING,
                                          .has_default_value = true}},
                                        true,
                                        stream};
  // Expanding either default for all absent parents would overflow 32-bit offsets.
  std::string const large_default(1 << 16, 'x');
  ctx.default_strings[1] = make_pinned_bytes(large_default, stream);
  ctx.default_strings[2] = make_pinned_bytes(large_default, stream);
  constexpr int rows     = 1 << 15;
  auto const absent      = make_repeated_binary_column({}, rows, stream, mr);
  auto const result      = protobuf::decode_protobuf_to_struct(*absent, ctx, stream, mr);
  EXPECT_EQ(result->view().child(0).null_count(), rows);

  ctx.default_strings[1] = make_pinned_bytes("abc", stream);
  ctx.default_strings[2] = make_pinned_bytes("text", stream);
  cudf::test::lists_column_wrapper<uint8_t> const mixed{{}, {0x0a, 0x00}, {}};
  auto const valid = std::to_array<bool>({false, true, false});
  cudf::test::lists_column_wrapper<uint8_t> const expected_bytes{{{}, {'a', 'b', 'c'}, {}},
                                                                 valid.begin()};
  cudf::test::strings_column_wrapper const expected_strings({"", "text", ""}, valid.begin());
  auto const decoded = protobuf::decode_protobuf_to_struct(mixed, ctx, stream, mr);
  auto const parent  = decoded->view().child(0);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(parent.child(0), expected_bytes);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(parent.child(1), expected_strings);
}

TEST_F(ProtobufHelpersTest, BytesDefaultOverflowWithLargeStrings)
{
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();
  protobuf::protobuf_decode_context ctx{{{.field_number      = 1,
                                          .parent_idx        = -1,
                                          .wire_type         = protobuf::proto_wire_type::LEN,
                                          .output_type       = cudf::type_id::LIST,
                                          .has_default_value = true}},
                                        true,
                                        stream};
  ctx.default_strings[0] = make_pinned_bytes(std::string(1 << 16, 'x'), stream);
  constexpr int rows     = 1 << 15;
  auto const input       = make_repeated_binary_column({}, rows, stream, mr);

  // Force 64-bit offsets without disabling large strings on exit if already enabled.
  std::optional<cudf::test::large_strings_enabler> enable_large_strings;
  if (!cudf::strings::is_large_strings_enabled()) { enable_large_strings.emplace(); }
  EXPECT_THROW(protobuf::decode_protobuf_to_struct(*input, ctx, stream, mr), std::overflow_error);

  input->set_null_mask(cudf::create_null_mask(rows, cudf::mask_state::ALL_NULL, stream, mr), rows);
  auto const result = protobuf::decode_protobuf_to_struct(*input, ctx, stream, mr);
  EXPECT_EQ(result->null_count(), rows);
}

TEST_F(ProtobufHelpersTest, MetadataUploadsCompleteOnReturnWithoutPinnedStaging)
{
  rmm::cuda_stream stream{rmm::cuda_stream::flags::non_blocking};
  rmm::mr::cuda_async_memory_resource upstream;

  std::atomic<int> completed{0};
  int submitted = 0;
  int allocs    = 0;
  std::atomic<int> pinned_allocs{0};

  auto reset_counters = [&] {
    stream.synchronize();
    completed.store(0);
    submitted = 0;
    allocs    = 0;
    pinned_allocs.store(0);
  };

  rmm::mr::callback_memory_resource delayed_mr{
    [&](cuda::stream_ref alloc_stream, std::size_t bytes, std::size_t alignment, void*) {
      auto* ptr = upstream.allocate(alloc_stream, bytes, alignment);
      ++allocs;
      if (bytes > 0 && alloc_stream.get() == stream.value()) {
        enqueue_delay_marker(alloc_stream, completed);
        ++submitted;
      }
      return ptr;
    },
    [&](cuda::stream_ref alloc_stream, void* ptr, std::size_t bytes, std::size_t alignment, void*) {
      upstream.deallocate(alloc_stream, ptr, bytes, alignment);
    }};

  tracking_pinned_resource pinned_mr{cudf::get_pinned_memory_resource(), pinned_allocs};
  scoped_pinned_memory_resource pinned_scope{pinned_mr};

  auto make_enum_context = [&](int field_number) {
    std::vector<cudf::detail::host_vector<uint8_t>> default_strings;
    default_strings.emplace_back(cudf::detail::make_pinned_vector_async<uint8_t>(0, stream));
    std::vector<cudf::detail::host_vector<int32_t>> enum_values;
    auto& vals =
      enum_values.emplace_back(cudf::detail::make_pinned_vector_async<int32_t>(2, stream));
    vals[0] = 1;
    vals[1] = 3;
    std::vector<std::vector<cudf::detail::host_vector<uint8_t>>> enum_names(1);
    enum_names[0].push_back(make_pinned_bytes("ONE", stream));
    enum_names[0].push_back(make_pinned_bytes("THREE", stream));
    return protobuf::protobuf_decode_context{{{.field_number = field_number,
                                               .parent_idx   = -1,
                                               .wire_type    = protobuf::proto_wire_type::VARINT,
                                               .output_type  = cudf::type_id::STRING,
                                               .encoding = protobuf::proto_encoding::ENUM_STRING}},
                                             {0},
                                             {0.0},
                                             {false},
                                             std::move(default_strings),
                                             std::move(enum_values),
                                             std::move(enum_names),
                                             true};
  };

  auto const ctx_small = make_enum_context(3);
  auto const ctx_large = make_enum_context(5000);
  protobuf_detail::protobuf_schema const schema_small{ctx_small};
  protobuf_detail::protobuf_schema const schema_large{ctx_large};

  {
    cudf::test::scoped_current_device_resource current_scope{delayed_mr};

    // 1. make_field_descriptors: direct lookup (<= 4096), fallback (> 4096), and no lookup.
    reset_counters();
    auto small_descs =
      protobuf_detail::make_field_descriptors({0}, schema_small, stream, delayed_mr, {}, true);
    EXPECT_GT(submitted, 0);
    EXPECT_EQ(completed.load(), submitted);
    EXPECT_EQ(pinned_allocs.load(), 0);
    EXPECT_EQ(small_descs.field_number_lookup.size(), 4u);

    reset_counters();
    auto large_descs =
      protobuf_detail::make_field_descriptors({0}, schema_large, stream, delayed_mr, {}, true);
    EXPECT_GT(submitted, 0);
    EXPECT_EQ(completed.load(), submitted);
    EXPECT_EQ(pinned_allocs.load(), 0);
    EXPECT_TRUE(large_descs.field_number_lookup.is_empty());

    reset_counters();
    auto no_lookup_descs =
      protobuf_detail::make_field_descriptors({0}, schema_small, stream, delayed_mr, {}, false);
    EXPECT_GT(submitted, 0);
    EXPECT_EQ(completed.load(), submitted);
    EXPECT_EQ(pinned_allocs.load(), 0);
    EXPECT_TRUE(no_lookup_descs.field_number_lookup.is_empty());

    // 2. make_field_occurrence_scan_bundle: non-empty (small & large field_number) and empty.
    std::vector<protobuf_detail::field_occurrence_scan_desc> const occ_small{
      {3, protobuf::proto_wire_type::VARINT, nullptr, nullptr}};
    reset_counters();
    auto occ_bundle_small =
      protobuf_detail::make_field_occurrence_scan_bundle(occ_small, stream, delayed_mr);
    EXPECT_GT(submitted, 0);
    EXPECT_EQ(completed.load(), submitted);
    EXPECT_EQ(pinned_allocs.load(), 0);
    EXPECT_EQ(occ_bundle_small.field_number_lookup.size(), 4u);

    std::vector<protobuf_detail::field_occurrence_scan_desc> const occ_large{
      {5000, protobuf::proto_wire_type::VARINT, nullptr, nullptr}};
    reset_counters();
    auto occ_bundle_large =
      protobuf_detail::make_field_occurrence_scan_bundle(occ_large, stream, delayed_mr);
    EXPECT_GT(submitted, 0);
    EXPECT_EQ(completed.load(), submitted);
    EXPECT_EQ(pinned_allocs.load(), 0);
    EXPECT_TRUE(occ_bundle_large.field_number_lookup.is_empty());

    reset_counters();
    auto occ_bundle_empty =
      protobuf_detail::make_field_occurrence_scan_bundle({}, stream, delayed_mr);
    EXPECT_EQ(submitted, 0);
    EXPECT_EQ(pinned_allocs.load(), 0);
    EXPECT_TRUE(occ_bundle_empty.descriptors.is_empty());

    // Multi-batch launch_occurrence_scan_batches slices host_span without pinned staging.
    std::vector<protobuf_detail::field_occurrence_scan_desc> multi_occ;
    multi_occ.reserve(protobuf_detail::MAX_REPEATED_FIELDS_PER_KERNEL + 1);
    for (int i = 0; i < protobuf_detail::MAX_REPEATED_FIELDS_PER_KERNEL + 1; ++i) {
      multi_occ.push_back({i + 1, protobuf::proto_wire_type::VARINT, nullptr, nullptr});
    }
    reset_counters();
    int batch_count = 0;
    int total_descs = 0;
    protobuf_detail::launch_occurrence_scan_batches(
      multi_occ, stream, delayed_mr, [&](protobuf_detail::field_occurrence_scan_view view) {
        EXPECT_GT(submitted, 0);
        EXPECT_EQ(completed.load(), submitted);
        ++batch_count;
        total_descs += view.size;
      });
    EXPECT_EQ(batch_count, 2);
    EXPECT_EQ(total_descs, static_cast<int>(multi_occ.size()));
    EXPECT_EQ(pinned_allocs.load(), 0);

    // 3. make_enum_string_lookup_tables uploads valid_enums, offsets, and chars synchronously.
    reset_counters();
    auto enum_lookup = schema_small.enum_lookup(0, stream);
    EXPECT_GT(submitted, 0);
    EXPECT_EQ(completed.load(), submitted);
    EXPECT_EQ(pinned_allocs.load(), 0);
    EXPECT_EQ(enum_lookup.d_valid_enums.size(), 2u);

    // 4. validate_enum_values uploads pinned valid_enums synchronously.
    auto d_vals = cudf::detail::make_device_uvector(std::vector<int32_t>{1, 2}, stream, upstream);
    std::array<bool, 2> const h_valid{true, true};
    auto d_valid = cudf::detail::make_device_uvector(
      cudf::host_span<bool const>{h_valid.data(), h_valid.size()}, stream, upstream);
    reset_counters();
    protobuf_detail::validate_enum_values(d_vals, d_valid, ctx_small.enum_valid_values[0], stream);
    EXPECT_GT(submitted, 0);
    EXPECT_EQ(completed.load(), submitted);
    EXPECT_EQ(pinned_allocs.load(), 0);

    // 5. maybe_check_required_fields: zero allocations/syncs when no field is required,
    //    synchronous non-pinned upload when a field is required.
    auto d_locs =
      cudf::detail::make_device_uvector(std::vector<field_location>{{0, 1}}, stream, upstream);
    auto d_error = cudf::detail::make_zeroed_device_uvector_async<protobuf_detail::protobuf_error>(
      1, stream, upstream);
    protobuf_detail::required_field_input_view const req_input{
      d_locs.data(), {1, nullptr}, nullptr, 0, nullptr};
    protobuf_detail::protobuf_decode_runtime_context const runtime_ctx{{}, &d_error};

    std::vector<protobuf::nested_field_descriptor> optional_schema{
      {.field_number = 1,
       .parent_idx   = -1,
       .wire_type    = protobuf::proto_wire_type::VARINT,
       .output_type  = cudf::type_id::INT32,
       .is_required  = false}};
    reset_counters();
    protobuf_detail::maybe_check_required_fields(
      req_input, {0}, optional_schema, runtime_ctx, stream);
    EXPECT_EQ(allocs, 0);
    EXPECT_EQ(submitted, 0);
    EXPECT_EQ(pinned_allocs.load(), 0);

    optional_schema[0].is_required = true;
    reset_counters();
    protobuf_detail::maybe_check_required_fields(
      req_input, {0}, optional_schema, runtime_ctx, stream);
    EXPECT_GT(submitted, 0);
    EXPECT_EQ(completed.load(), submitted);
    EXPECT_EQ(pinned_allocs.load(), 0);

    stream.synchronize();
  }
}

TEST_F(ProtobufHelpersTest, DecodeUploadsCompleteBeforeRetryableOom)
{
  // Row 0 encodes: field 1 = 7 (0x08 0x07), field 2 = "hi" (0x12 0x02 'h' 'i'),
  // field 3 = 1 (0x18 0x01), field 5000 = 9 (0xc0 0xb8 0x02 0x09). Row 1 is empty.
  std::vector<uint8_t> const row0{
    0x08, 0x07, 0x12, 0x02, 'h', 'i', 0x18, 0x01, 0xc0, 0xb8, 0x02, 0x09};
  cudf::test::lists_column_wrapper<uint8_t> const input{
    {0x08, 0x07, 0x12, 0x02, 'h', 'i', 0x18, 0x01, 0xc0, 0xb8, 0x02, 0x09}, {}};
  cudf::detail::sync_stream(cudf::get_default_stream());

  rmm::cuda_stream stream{rmm::cuda_stream::flags::non_blocking};
  rmm::mr::cuda_async_memory_resource upstream;

  // Subcase A: batched scalar launch_decoder OOM in make_null_mask_from_valid (output alloc #2).
  {
    std::atomic<int> completed{0};
    int submitted     = 0;
    int output_allocs = 0;
    std::atomic<int> pinned_allocs{0};

    rmm::mr::callback_memory_resource temporary_mr{
      [&](cuda::stream_ref alloc_stream, std::size_t bytes, std::size_t alignment, void*) {
        auto* ptr = upstream.allocate(alloc_stream, bytes, alignment);
        if (bytes > 0 && alloc_stream.get() == stream.value()) {
          enqueue_delay_marker(alloc_stream, completed);
          ++submitted;
        }
        return ptr;
      },
      [&](
        cuda::stream_ref alloc_stream, void* ptr, std::size_t bytes, std::size_t alignment, void*) {
        upstream.deallocate(alloc_stream, ptr, bytes, alignment);
      }};

    rmm::mr::callback_memory_resource output_mr{
      [&](cuda::stream_ref alloc_stream, std::size_t bytes, std::size_t alignment, void*) {
        ++output_allocs;
        if (output_allocs == 2) {
          EXPECT_GT(submitted, 0);
          EXPECT_EQ(completed.load(), submitted);
          throw rmm::out_of_memory{"injected OOM during valid_if"};
        }
        return upstream.allocate(alloc_stream, bytes, alignment);
      },
      [&](
        cuda::stream_ref alloc_stream, void* ptr, std::size_t bytes, std::size_t alignment, void*) {
        upstream.deallocate(alloc_stream, ptr, bytes, alignment);
      }};

    protobuf::protobuf_decode_context const ctx{{{.field_number = 1,
                                                  .parent_idx   = -1,
                                                  .wire_type    = protobuf::proto_wire_type::VARINT,
                                                  .output_type  = cudf::type_id::INT32}},
                                                true,
                                                stream};
    tracking_pinned_resource pinned_mr{cudf::get_pinned_memory_resource(), pinned_allocs};
    scoped_pinned_memory_resource pinned_scope{pinned_mr};
    cudf::test::scoped_current_device_resource current_scope{temporary_mr};

    EXPECT_THROW(
      static_cast<void>(protobuf::decode_protobuf_to_struct(input, ctx, stream, output_mr)),
      rmm::out_of_memory);
    EXPECT_EQ(output_allocs, 2);
    // At most 1 pinned allocation from libcudf's column_device_view::create; protobuf adds 0.
    EXPECT_LE(pinned_allocs.load(), 1);
    stream.synchronize();
  }

  // Subcase B: pinned protobuf_decode_context metadata (default_strings, numeric enum,
  // enum-as-string) completes its H2D upload before a subsequent OOM unwinds and poisons the pinned
  // blocks.
  for (int mode = 0; mode < 3; ++mode) {
    SCOPED_TRACE(mode);
    std::atomic<int> completed{0};
    int submitted     = 0;
    int temp_allocs   = 0;
    int output_allocs = 0;
    bool oom_injected = false;
    std::atomic<int> pinned_allocs{0};
    std::atomic<int> poisoned_frees{0};
    bool poison_on_free = false;

    tracking_pinned_resource pinned_mr{cudf::get_pinned_memory_resource(),
                                       pinned_allocs,
                                       [&](void* ptr, std::size_t bytes, cuda::stream_ref) {
                                         if (poison_on_free && ptr != nullptr && bytes > 0) {
                                           EXPECT_EQ(completed.load(), submitted);
                                           std::memset(ptr, 0xAA, bytes);
                                           poisoned_frees.fetch_add(1);
                                         }
                                       }};
    scoped_pinned_memory_resource pinned_scope{pinned_mr};

    auto const num_oom_rows = 4096;
    auto const big_input =
      make_repeated_binary_column(row0, num_oom_rows, cudf::get_default_stream(), upstream);
    cudf::detail::sync_stream(cudf::get_default_stream());

    int int32_row_allocs = 0;
    rmm::mr::callback_memory_resource temporary_mr{
      [&](cuda::stream_ref alloc_stream, std::size_t bytes, std::size_t alignment, void*) {
        ++temp_allocs;
        // In mode 0 (string default), the 1st `num_oom_rows * 4` scratch buffer is `lengths`
        // right after `d_default`. In mode 2 (enum-as-string), the 1st is `values` and the 2nd
        // is `lengths` right after `make_enum_string_lookup_tables`.
        if ((mode == 0 || mode == 2) && bytes == static_cast<std::size_t>(num_oom_rows) * 4) {
          ++int32_row_allocs;
          int const target_alloc = mode == 0 ? 1 : 2;
          if (int32_row_allocs == target_alloc) {
            EXPECT_GT(submitted, 0);
            EXPECT_EQ(completed.load(), submitted);
            oom_injected = true;
            throw rmm::out_of_memory{"injected OOM on lengths"};
          }
        }
        auto* ptr = upstream.allocate(alloc_stream, bytes, alignment);
        if (bytes > 0 && alloc_stream.get() == stream.value()) {
          enqueue_delay_marker(alloc_stream, completed);
          ++submitted;
        }
        return ptr;
      },
      [&](
        cuda::stream_ref alloc_stream, void* ptr, std::size_t bytes, std::size_t alignment, void*) {
        upstream.deallocate(alloc_stream, ptr, bytes, alignment);
      }};

    rmm::mr::callback_memory_resource output_mr{
      [&](cuda::stream_ref alloc_stream, std::size_t bytes, std::size_t alignment, void*) {
        ++output_allocs;
        if (mode == 1 && output_allocs == 2) {
          EXPECT_GT(submitted, 0);
          EXPECT_EQ(completed.load(), submitted);
          oom_injected = true;
          throw rmm::out_of_memory{"injected OOM on enum valid_if"};
        }
        return upstream.allocate(alloc_stream, bytes, alignment);
      },
      [&](
        cuda::stream_ref alloc_stream, void* ptr, std::size_t bytes, std::size_t alignment, void*) {
        upstream.deallocate(alloc_stream, ptr, bytes, alignment);
      }};

    int frees_during_decode = 0;
    {
      std::vector<cudf::detail::host_vector<uint8_t>> default_strings;
      std::vector<cudf::detail::host_vector<int32_t>> enum_values;
      std::vector<std::vector<cudf::detail::host_vector<uint8_t>>> enum_names(1);
      std::vector<protobuf::nested_field_descriptor> schema;

      if (mode == 0) {
        schema.push_back({.field_number      = 2,
                          .parent_idx        = -1,
                          .wire_type         = protobuf::proto_wire_type::LEN,
                          .output_type       = cudf::type_id::STRING,
                          .has_default_value = true});
        default_strings.push_back(make_pinned_bytes("fallback", stream));
        enum_values.emplace_back(cudf::detail::make_pinned_vector_async<int32_t>(0, stream));
      } else if (mode == 1) {
        schema.push_back({.field_number = 3,
                          .parent_idx   = -1,
                          .wire_type    = protobuf::proto_wire_type::VARINT,
                          .output_type  = cudf::type_id::INT32});
        default_strings.emplace_back(cudf::detail::make_pinned_vector_async<uint8_t>(0, stream));
        auto& vals =
          enum_values.emplace_back(cudf::detail::make_pinned_vector_async<int32_t>(3, stream));
        std::iota(vals.begin(), vals.end(), 0);
      } else {
        schema.push_back({.field_number = 3,
                          .parent_idx   = -1,
                          .wire_type    = protobuf::proto_wire_type::VARINT,
                          .output_type  = cudf::type_id::STRING,
                          .encoding     = protobuf::proto_encoding::ENUM_STRING});
        default_strings.emplace_back(cudf::detail::make_pinned_vector_async<uint8_t>(0, stream));
        auto& vals =
          enum_values.emplace_back(cudf::detail::make_pinned_vector_async<int32_t>(2, stream));
        vals[0] = 0;
        vals[1] = 1;
        enum_names[0].push_back(make_pinned_bytes("ZERO", stream));
        enum_names[0].push_back(make_pinned_bytes("ONE", stream));
      }

      protobuf::protobuf_decode_context const ctx{std::move(schema),
                                                  {0},
                                                  {0.0},
                                                  {false},
                                                  std::move(default_strings),
                                                  std::move(enum_values),
                                                  std::move(enum_names),
                                                  true};
      stream.synchronize();
      pinned_allocs.store(0);
      poison_on_free = true;

      cudf::test::scoped_current_device_resource current_scope{temporary_mr};
      EXPECT_THROW(static_cast<void>(protobuf::decode_protobuf_to_struct(
                     big_input->view(), ctx, stream, output_mr)),
                   rmm::out_of_memory);
      // At most 1 pinned allocation from libcudf's column_device_view::create; protobuf adds 0.
      EXPECT_LE(pinned_allocs.load(), 1);
      frees_during_decode = poisoned_frees.load();
    }

    EXPECT_TRUE(oom_injected);
    EXPECT_GT(poisoned_frees.load(), frees_during_decode);
    stream.synchronize();
  }

  // Subcase C: repeated fields (<= 4096 direct lookup and > 4096 linear fallback) decode
  // correctly on a non-blocking stream without pinned staging for descriptors or lookup tables.
  for (auto const& [field_number, expected_val] :
       std::array<std::pair<int, int32_t>, 2>{{{1, 7}, {5000, 9}}}) {
    SCOPED_TRACE(field_number);
    protobuf::protobuf_decode_context const ctx{{{.field_number = field_number,
                                                  .parent_idx   = -1,
                                                  .wire_type    = protobuf::proto_wire_type::VARINT,
                                                  .output_type  = cudf::type_id::INT32,
                                                  .is_repeated  = true}},
                                                true,
                                                stream};
    auto result = protobuf::decode_protobuf_to_struct(input, ctx, stream, upstream);
    stream.synchronize();
    cudf::test::lists_column_wrapper<int32_t> expected_list{{expected_val}, {}};
    cudf::test::structs_column_wrapper const expected_struct({expected_list});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected_struct);
  }
}
