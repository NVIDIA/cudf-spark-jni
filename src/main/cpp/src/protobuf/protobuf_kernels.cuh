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

#pragma once

#include "definitions.hpp"
#include "protobuf/protobuf_device_helpers.cuh"
#include "protobuf/protobuf_host_helpers.hpp"

#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/detail/valid_if.cuh>
#include <cudf/null_mask.hpp>
#include <cudf/strings/detail/strings_children.cuh>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <cub/device/device_memcpy.cuh>
#include <cuda/buffer>
#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/memory_resource>
#include <cuda/std/bit>
#include <cuda/std/limits>
#include <cuda/std/type_traits>
#include <cuda/std/utility>
#include <cuda/stream>
#include <thrust/fill.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/scan.h>
#include <thrust/transform.h>

#include <array>
#include <cstdint>
#include <exception>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace cudf_spark_jni::protobuf::detail {

// ============================================================================
// Pass 2: Extract data kernels
// ============================================================================

// ============================================================================
// Data Extraction Location Providers
// ============================================================================

__device__ inline field_location rebase_location(field_location location,
                                                 int64_t base,
                                                 protobuf_error* error = nullptr)
{
  if (!location.is_present()) { return field_location::missing(); }
  // Widen before subtraction: presence alone does not guarantee a cuDF-supported offset.
  if (base < 0 || base > int64_t{cuda::std::numeric_limits<int32_t>::max()} - location.offset) {
    set_error_once(error, protobuf_error::OVERFLOW);
    return field_location::missing();
  }
  return {static_cast<uint32_t>(base) + location.offset, location.length};
}

struct top_level_location_provider {
  cudf::size_type const* offsets;
  cudf::size_type base_offset;
  field_location const* locations;
  int field_idx;
  int num_fields;

  __device__ inline field_location input_location(int thread_idx) const
  {
    return rebase_location(locations[flat_index(thread_idx, num_fields, field_idx)],
                           static_cast<int64_t>(offsets[thread_idx]) - base_offset);
  }
};

struct field_occurrence_location_provider {
  protobuf_input_view input;
  nested_parent_view parent;
  field_occurrence const* occurrences;

  __device__ inline field_location input_location(int thread_idx) const
  {
    auto const occurrence = occurrences[thread_idx];
    auto const parent_location =
      parent.locations == nullptr ? field_location{0, 0} : parent.locations[occurrence.row_idx];
    if (!parent_location.is_present()) { return field_location::missing(); }
    auto const row_location =
      rebase_location({occurrence.offset, occurrence.length}, parent_location.offset);
    return rebase_location(
      row_location,
      static_cast<int64_t>(input.row_offsets[occurrence.row_idx]) - input.base_offset);
  }
};

struct nested_location_provider {
  cudf::size_type const* row_offsets;
  cudf::size_type base_offset;
  field_location const* parent_locations;
  field_location const* child_locations;
  int field_idx;
  int num_fields;

  // Recursive STRUCT decode stores locations relative to the row, not the input buffer.
  __device__ inline field_location row_location(int thread_idx,
                                                protobuf_error* error = nullptr) const
  {
    auto const parent = parent_locations[thread_idx];
    if (!parent.is_present()) { return field_location::missing(); }
    return rebase_location(
      child_locations[flat_index(thread_idx, num_fields, field_idx)], parent.offset, error);
  }

  __device__ inline field_location input_location(int thread_idx) const
  {
    return rebase_location(row_location(thread_idx),
                           static_cast<int64_t>(row_offsets[thread_idx]) - base_offset);
  }

  __device__ inline bool valid(int thread_idx) const
  {
    return row_location(thread_idx).is_present();
  }
};

__device__ inline scalar_value_input resolve_scalar_value(uint8_t const* message_data,
                                                          field_location location)
{
  return {location.is_present() ? message_data + location.offset : nullptr,
          location.length,
          location.is_present()};
}

template <typename OutputType, bool ZigZag = false>
  requires cuda::std::is_integral_v<OutputType>
__device__ inline void decode_varint_value(scalar_value_input input,
                                           int index,
                                           scalar_decode_options<OutputType> options,
                                           scalar_value_output<OutputType> output)
{
  if (!input.present) {
    if (options.has_default) {
      write_varint_value(&output.values[index], static_cast<uint64_t>(options.default_value));
      if (output.valid) output.valid[index] = true;
    } else {
      if (output.valid) output.valid[index] = false;
    }
    return;
  }

  uint8_t const* cur     = input.data;
  uint8_t const* cur_end = cur + input.length;

  using varint_type = cuda::std::conditional_t<sizeof(OutputType) == 4, uint32_t, uint64_t>;
  varint_type v;
  uint32_t n;
  bool decoded;
  if constexpr (sizeof(OutputType) == 4) {
    decoded = read_varint32(cur, cur_end, v, n);
  } else {
    decoded = read_varint64(cur, cur_end, v, n);
  }
  if (!decoded) {
    set_error_once(output.error, protobuf_error::VARINT);
    if (output.valid) output.valid[index] = false;
    return;
  }

  // protobuf-java applies ZigZag after width-specific raw-varint decoding.
  if constexpr (ZigZag) { v = (v >> 1) ^ (-(v & 1)); }
  write_varint_value(&output.values[index], v);
  if (output.valid) output.valid[index] = true;
}

template <typename OutputType>
__device__ inline void decode_fixed_value(scalar_value_input input,
                                          int index,
                                          scalar_decode_options<OutputType> options,
                                          scalar_value_output<OutputType> output)
{
  static_assert(sizeof(OutputType) == 4 || sizeof(OutputType) == 8,
                "Fixed-width protobuf extraction requires a 32-bit or 64-bit output type");
  if (!input.present) {
    if (options.has_default) {
      output.values[index] = options.default_value;
      if (output.valid) output.valid[index] = true;
    } else {
      if (output.valid) output.valid[index] = false;
    }
    return;
  }

  if (input.length < sizeof(OutputType)) {
    set_error_once(output.error, protobuf_error::FIXED_LEN);
    if (output.valid) output.valid[index] = false;
    return;
  }

  using raw_type       = cuda::std::conditional_t<sizeof(OutputType) == 4, uint32_t, uint64_t>;
  auto const raw       = load_le<raw_type>(input.data);
  output.values[index] = cuda::std::bit_cast<OutputType>(raw);
  if (output.valid) output.valid[index] = true;
}

enum class scalar_decode_kind : uint8_t { FIXED, VARINT, ZIGZAG };

struct scalar_kind {
  cudf::type_id type;
  scalar_decode_kind decode;
  bool operator==(scalar_kind const&) const = default;
};

inline constexpr auto SCALAR_KINDS = std::to_array<scalar_kind>({
  {cudf::type_id::INT32, scalar_decode_kind::VARINT},
  {cudf::type_id::UINT32, scalar_decode_kind::VARINT},
  {cudf::type_id::INT64, scalar_decode_kind::VARINT},
  {cudf::type_id::UINT64, scalar_decode_kind::VARINT},
  {cudf::type_id::BOOL8, scalar_decode_kind::VARINT},
  {cudf::type_id::INT32, scalar_decode_kind::ZIGZAG},
  {cudf::type_id::INT64, scalar_decode_kind::ZIGZAG},
  {cudf::type_id::FLOAT32, scalar_decode_kind::FIXED},
  {cudf::type_id::FLOAT64, scalar_decode_kind::FIXED},
  {cudf::type_id::INT32, scalar_decode_kind::FIXED},
  {cudf::type_id::UINT32, scalar_decode_kind::FIXED},
  {cudf::type_id::INT64, scalar_decode_kind::FIXED},
  {cudf::type_id::UINT64, scalar_decode_kind::FIXED},
});

constexpr scalar_decode_kind get_scalar_decode_kind(cudf::type_id type, proto_encoding encoding)
{
  using enum cudf::type_id;
  using enum proto_encoding;
  return type == FLOAT32 || type == FLOAT64 || encoding == FIXED ? scalar_decode_kind::FIXED
         : encoding == ZIGZAG                                    ? scalar_decode_kind::ZIGZAG
                                                                 : scalar_decode_kind::VARINT;
}

template <typename T>
inline scalar_decode_kind get_scalar_decode_kind(proto_encoding encoding)
{
  if constexpr (cuda::std::is_floating_point_v<T>) {
    JNI_EXPECTS(encoding == proto_encoding::DEFAULT || encoding == proto_encoding::FIXED,
                "Floating-point protobuf extraction requires default or fixed encoding");
  } else if (encoding == proto_encoding::FIXED) {
    JNI_EXPECTS(sizeof(T) == 4 || sizeof(T) == 8,
                "Fixed-width protobuf extraction requires a 32-bit or 64-bit output type");
  } else if constexpr (cuda::std::is_signed_v<T>) {
    JNI_EXPECTS(encoding == proto_encoding::DEFAULT || encoding == proto_encoding::ZIGZAG,
                "Signed varint protobuf extraction requires default or zigzag encoding");
  } else if constexpr (cuda::std::is_integral_v<T>) {
    JNI_EXPECTS(encoding == proto_encoding::DEFAULT,
                "Unsigned varint protobuf extraction requires default encoding");
  } else {
    JNI_FAIL("Varint protobuf extraction requires an integral output type");
  }
  return get_scalar_decode_kind(
    cuda::std::is_floating_point_v<T> ? cudf::type_id::FLOAT32 : cudf::type_id::INT32, encoding);
}

template <typename T, scalar_decode_kind Decode, typename F>
constexpr void dispatch_scalar_decoder(F&& f)
{
  using enum scalar_decode_kind;
  if constexpr (Decode == FIXED) {
    static_assert(sizeof(T) == 4 || sizeof(T) == 8);
    std::forward<F>(f).template operator()<decode_fixed_value<T>>();
  } else {
    static_assert(Decode == VARINT || Decode == ZIGZAG);
    static_assert(cuda::std::is_integral_v<T>);
    constexpr bool zigzag = Decode == ZIGZAG;
    if constexpr (zigzag) { static_assert(cuda::std::is_signed_v<T>); }
    std::forward<F>(f).template operator()<decode_varint_value<T, zigzag>>();
  }
}

template <typename T, typename F>
inline void dispatch_scalar_decoder(scalar_decode_kind decode, F&& f)
{
  switch (decode) {
    case scalar_decode_kind::FIXED:
      if constexpr (sizeof(T) == 4 || sizeof(T) == 8) {
        return dispatch_scalar_decoder<T, scalar_decode_kind::FIXED>(std::forward<F>(f));
      }
      break;
    case scalar_decode_kind::VARINT:
      if constexpr (cuda::std::is_integral_v<T>) {
        return dispatch_scalar_decoder<T, scalar_decode_kind::VARINT>(std::forward<F>(f));
      }
      break;
    case scalar_decode_kind::ZIGZAG:
      if constexpr (cuda::std::is_integral_v<T> && cuda::std::is_signed_v<T>) {
        return dispatch_scalar_decoder<T, scalar_decode_kind::ZIGZAG>(std::forward<F>(f));
      }
      break;
  }
  JNI_UNREACHABLE("Invalid protobuf scalar decode kind/type combination");
}

template <typename OutputType, auto DecodeFn, typename LocationProvider>
__device__ void extract_scalar_kernel_impl(uint8_t const* message_data,
                                           LocationProvider loc_provider,
                                           int total_items,
                                           scalar_value_output<OutputType> output,
                                           scalar_decode_options<OutputType> options)
{
  auto idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= total_items) return;

  auto loc = loc_provider.input_location(idx);
  DecodeFn(resolve_scalar_value(message_data, loc), idx, options, output);
}

// Kernel parameters stay by value because forwarding references preserve host lvalue references.
template <typename OutputType, auto DecodeFn, typename... Args>
JNI_KERNEL void extract_scalar_kernel(Args... args)
{
  extract_scalar_kernel_impl<OutputType, DecodeFn>(cuda::std::forward<Args>(args)...);
}

// ============================================================================
// Batched scalar extraction — one 2D kernel for N fields of the same type
// ============================================================================

template <typename OutputType, auto DecodeFn>
JNI_KERNEL void extract_scalar_batched_kernel(batched_scalar_input_view<OutputType> input)
{
  int fi = static_cast<int>(blockIdx.y);
  if (fi >= input.num_descriptors) return;

  auto const& desc = input.descriptors[fi];
  top_level_location_provider loc_provider{input.input.row_offsets,
                                           input.input.base_offset,
                                           input.locations,
                                           desc.loc_field_idx,
                                           input.num_location_fields};
  extract_scalar_kernel_impl<OutputType, DecodeFn>(input.input.message_data,
                                                   loc_provider,
                                                   input.input.num_rows,
                                                   {desc.output, desc.valid, input.error},
                                                   desc.options);
}

// ============================================================================

struct string_or_bytes_default {
  uint8_t const* data;
  uint32_t length;
  bool const* valid;

  // An absent message has no child defaults to materialize.
  __device__ uint32_t size(int row) const { return valid == nullptr || valid[row] ? length : 0; }
};

template <typename LocationProvider>
JNI_KERNEL void extract_lengths_kernel(LocationProvider loc_provider,
                                       int total_items,
                                       int32_t* out_lengths,
                                       string_or_bytes_default default_value = {})
{
  auto idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= total_items) return;

  auto loc = loc_provider.input_location(idx);
  // cuDF bounds the input length and the host checks the default length.
  out_lengths[idx] = static_cast<int32_t>(loc.is_present() ? loc.length : default_value.size(idx));
}

template <typename LocationProvider>
JNI_KERNEL void extract_utf8_lengths_kernel(uint8_t const* message_data,
                                            LocationProvider loc_provider,
                                            int total_items,
                                            int32_t* out_lengths,
                                            protobuf_error* error,
                                            string_or_bytes_default default_value = {})
{
  auto idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= total_items) return;

  auto const loc   = loc_provider.input_location(idx);
  auto const* data = loc.is_present() ? message_data + loc.offset : default_value.data;
  auto const size  = loc.is_present() ? loc.length : default_value.size(idx);
  if (data == nullptr || size == 0) {
    out_lengths[idx] = 0;
    return;
  }

  auto const repaired_length = repaired_utf8_length(data, size);
  if (!cuda::std::in_range<int32_t>(repaired_length)) {
    out_lengths[idx] = 0;
    set_error_once(error, protobuf_error::OVERFLOW);
    return;
  }
  out_lengths[idx] = static_cast<int32_t>(repaired_length);
}

template <typename LocationProvider>
JNI_KERNEL void copy_repaired_utf8_kernel(uint8_t const* message_data,
                                          LocationProvider loc_provider,
                                          int total_items,
                                          int32_t const* output_offsets,
                                          char* output,
                                          string_or_bytes_default default_value = {})
{
  auto idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= total_items) return;

  auto const loc   = loc_provider.input_location(idx);
  auto const* data = loc.is_present() ? message_data + loc.offset : default_value.data;
  auto const size  = loc.is_present() ? loc.length : default_value.size(idx);
  if (data != nullptr && size > 0) { copy_repaired_utf8(data, size, output + output_offsets[idx]); }
}

// ============================================================================
// Host wrapper declarations for kernel launches (repeated + nested)
// ============================================================================

void launch_count_repeated_fields(cudf::column_device_view const& d_in,
                                  field_scan_view fields,
                                  protobuf_error* error_flag,
                                  protobuf_error* deferred_enum_error,
                                  bool* row_has_invalid_data,
                                  cuda::stream_ref stream);

void launch_scan_all_field_occurrences(cudf::column_device_view const& d_in,
                                       field_occurrence_scan_view fields,
                                       protobuf_error* error_flag,
                                       cuda::stream_ref stream);

void launch_scan_singular_message_occurrences(cudf::column_device_view const& d_in,
                                              field_occurrence_scan_view fields,
                                              protobuf_error* error_flag,
                                              cuda::stream_ref stream);

void launch_extract_strided_locations(field_location const* nested_locations,
                                      int field_idx,
                                      int num_fields,
                                      field_location* parent_locs,
                                      int num_rows,
                                      cuda::stream_ref stream);

void launch_scan_nested_message_fields(protobuf_input_view input,
                                       nested_parent_view parent,
                                       field_scan_view fields,
                                       protobuf_error* error_flag,
                                       bool* row_has_invalid_data,
                                       int recursion_depth,
                                       cuda::stream_ref stream);

void launch_scan_all_field_occurrences_in_nested(protobuf_input_view input,
                                                 nested_parent_view parent,
                                                 field_occurrence_scan_view fields,
                                                 protobuf_error* error_flag,
                                                 int recursion_depth,
                                                 cuda::stream_ref stream);

void launch_validate_message_fragments(field_occurrence_location_provider locations,
                                       message_validation_view fields,
                                       int num_fragments,
                                       bool* invalid_rows,
                                       bool* row_has_invalid_data,
                                       protobuf_error* error_flag,
                                       int recursion_depth,
                                       cuda::stream_ref stream);

void launch_compute_grandchild_parent_locations(nested_location_provider loc_provider,
                                                field_location* gc_parent_locs,
                                                int num_rows,
                                                protobuf_error* error_flag,
                                                cuda::stream_ref stream);

void launch_compute_virtual_parents_for_nested_repeated(protobuf_input_view input,
                                                        nested_parent_view parent,
                                                        repeated_field_work const& work,
                                                        cudf::size_type* virtual_row_offsets,
                                                        field_location* virtual_parent_locs,
                                                        protobuf_decode_runtime_context decode_ctx,
                                                        cuda::stream_ref stream);

void launch_compute_msg_locations_from_occurrences(protobuf_input_view input,
                                                   repeated_field_work const& work,
                                                   field_location* msg_locs,
                                                   cudf::size_type* msg_row_offsets,
                                                   protobuf_decode_runtime_context decode_ctx,
                                                   cuda::stream_ref stream);

// ============================================================================
// Host-side template helpers that launch CUDA kernels
// ============================================================================

// Build a row-aligned null mask from `valid[row]` boolean flags.
template <typename T>
inline std::pair<cuda::device_buffer<cudf::bitmask_type>, cudf::size_type>
make_null_mask_from_valid(rmm::device_uvector<T> const& valid,
                          cudf::size_type num_rows,
                          cuda::stream_ref stream,
                          cuda::mr::device_resource_ref mr)
{
  JNI_EXPECTS(num_rows >= 0, "num_rows must be non-negative");
  JNI_EXPECTS(valid.size() >= static_cast<size_t>(num_rows),
              "valid buffer smaller than requested null mask");
  auto begin = thrust::make_counting_iterator<cudf::size_type>(0);
  auto end   = begin + num_rows;
  auto pred  = [ptr = valid.data()] __device__(cudf::size_type i) {
    return static_cast<bool>(ptr[i]);
  };
  auto [mask, null_count] = cudf::detail::valid_if(begin, end, pred, stream, mr);
  // Discarding an all-valid mask keeps the resulting column non-nullable.
  if (null_count == 0) { mask = cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED); }
  return {std::move(mask), null_count};
}

template <typename T, typename LocationProvider>
inline void extract_scalar_into_buffers(uint8_t const* message_data,
                                        LocationProvider const& loc_provider,
                                        int num_rows,
                                        proto_encoding encoding,
                                        scalar_decode_options<T> options,
                                        scalar_value_output<T> output,
                                        cuda::stream_ref stream)
{
  auto constexpr threads = THREADS_PER_BLOCK;
  auto const blocks      = static_cast<int>((num_rows + threads - 1u) / threads);
  dispatch_scalar_decoder<T>(get_scalar_decode_kind<T>(encoding), [&]<auto DecodeFn>() {
    extract_scalar_kernel<T, DecodeFn>
      <<<blocks, threads, 0, stream.get()>>>(message_data, loc_provider, num_rows, output, options);
    JNI_CHECK_CUDA(stream.get());
  });
}

template <typename T>
inline scalar_decode_options<T> make_scalar_decode_options(protobuf_field_meta_view field)
{
  if constexpr (std::is_same_v<T, uint8_t>) {
    return {field.schema.has_default_value, static_cast<uint8_t>(field.default_bool ? 1 : 0)};
  } else if constexpr (cuda::std::is_integral_v<T>) {
    return {field.schema.has_default_value, static_cast<T>(field.default_int)};
  } else if constexpr (cuda::std::is_floating_point_v<T>) {
    return {field.schema.has_default_value, static_cast<T>(field.default_float)};
  } else {
    static_assert(cuda::std::is_arithmetic_v<T>, "Unsupported protobuf scalar output type");
  }
}

template <typename T, typename LocationProvider>
std::unique_ptr<cudf::column> extract_and_build_scalar_field_column(
  protobuf_field_meta_view field,
  uint8_t const* message_data,
  LocationProvider const& loc_provider,
  int num_values,
  protobuf_decode_runtime_context decode_ctx,
  cuda::stream_ref stream,
  cuda::mr::device_resource_ref mr)
{
  auto const num_rows = num_values;
  if (num_rows == 0) { return cudf::make_empty_column(field.output_type); }
  cuda::device_buffer<T> out(stream, mr, num_rows, cuda::no_init);
  // Validity is temporary extraction state; only output data and its null mask use the caller MR.
  auto const scratch_mr = cudf::get_current_device_resource_ref();
  rmm::device_uvector<bool> valid(num_rows, stream, scratch_mr);
  extract_scalar_into_buffers<T, LocationProvider>(
    message_data,
    loc_provider,
    num_rows,
    field.schema.encoding,
    make_scalar_decode_options<T>(field),
    {out.data(), valid.data(), decode_ctx.error->data()},
    stream);
  if constexpr (std::is_same_v<T, int32_t>) {
    if (!field.enum_valid_values.empty()) {
      validate_enum_values(out, valid, field.enum_valid_values, stream);
    }
  }
  auto [mask, null_count] = make_null_mask_from_valid(valid, num_rows, stream, mr);
  return std::make_unique<cudf::column>(
    field.output_type, num_rows, std::move(out), std::move(mask), null_count);
}

template <typename LocationProvider, typename ValidityFn>
inline std::unique_ptr<cudf::column> extract_and_build_string_or_bytes_column(
  protobuf_field_meta_view field,
  uint8_t const* message_data,
  int num_rows,
  LocationProvider const& loc_provider,
  ValidityFn validity_fn,
  cuda::stream_ref stream,
  cuda::mr::device_resource_ref mr)
{
  auto const as_bytes       = field.output_type.id() == cudf::type_id::LIST;
  auto const has_default    = field.schema.has_default_value;
  auto const& default_bytes = field.default_string;
  JNI_EXPECTS(!has_default || std::in_range<int32_t>(default_bytes.size()),
              "protobuf string or bytes default exceeds supported length");
  auto const def_len    = has_default ? static_cast<uint32_t>(default_bytes.size()) : 0u;
  auto const scratch_mr = cudf::get_current_device_resource_ref();
  rmm::device_uvector<uint8_t> d_default(0, stream, scratch_mr);
  if (def_len > 0) {
    d_default = cudf::detail::make_device_uvector(default_bytes, stream, scratch_mr);
  }

  rmm::device_uvector<int32_t> lengths(num_rows, stream, scratch_mr);
  rmm::device_uvector<bool> valid(num_rows, stream, scratch_mr);
  thrust::transform(rmm::exec_policy_nosync(stream, scratch_mr),
                    thrust::make_counting_iterator<cudf::size_type>(0),
                    thrust::make_counting_iterator<cudf::size_type>(num_rows),
                    valid.data(),
                    validity_fn);
  string_or_bytes_default const default_value{
    d_default.data(), def_len, def_len > 0 ? valid.data() : nullptr};

  auto const threads = THREADS_PER_BLOCK;
  auto const blocks  = static_cast<int>((num_rows + threads - 1u) / threads);
  if (num_rows > 0) {
    if (!as_bytes) {
      extract_utf8_lengths_kernel<LocationProvider><<<blocks, threads, 0, stream.get()>>>(
        message_data, loc_provider, num_rows, lengths.data(), nullptr, default_value);
    } else {
      extract_lengths_kernel<LocationProvider><<<blocks, threads, 0, stream.get()>>>(
        loc_provider, num_rows, lengths.data(), default_value);
    }
    JNI_CHECK_CUDA(stream.get());
  }

  auto [offsets_col, total_size] =
    cudf::strings::detail::make_offsets_child_column(lengths.begin(), lengths.end(), stream, mr);
  // Defaults can expand a small input past 2 GiB. Both copy paths require 32-bit offsets.
  JNI_EXPECTS(offsets_col->type().id() == cudf::type_id::INT32,
              "Protobuf string or bytes output requires 32-bit offsets",
              std::overflow_error);

  cuda::device_buffer<char> chars(stream, mr, total_size, cuda::no_init);
  if (total_size > 0) {
    auto const* offsets_data = offsets_col->view().data<cudf::size_type>();
    auto* chars_ptr          = chars.data();

    if (!as_bytes) {
      copy_repaired_utf8_kernel<LocationProvider><<<blocks, threads, 0, stream.get()>>>(
        message_data, loc_provider, num_rows, offsets_data, chars_ptr, default_value);
      JNI_CHECK_CUDA(stream.get());
    } else {
      auto const* default_ptr = d_default.data();
      auto src_iter           = cuda::transform_iterator(
        cuda::counting_iterator{0},
        cuda::proclaim_return_type<void const*>(
          [message_data, loc_provider, default_ptr] __device__(int idx) -> void const* {
            auto loc = loc_provider.input_location(idx);
            if (!loc.is_present()) { return static_cast<void const*>(default_ptr); }
            return static_cast<void const*>(message_data + loc.offset);
          }));
      auto dst_iter = cuda::transform_iterator(
        cuda::counting_iterator{0},
        cuda::proclaim_return_type<void*>([chars_ptr, offsets_data] __device__(int idx) -> void* {
          return static_cast<void*>(chars_ptr + offsets_data[idx]);
        }));
      size_t temp_storage_bytes = 0;
      JNI_CUDA_TRY(cub::DeviceMemcpy::Batched(
        nullptr, temp_storage_bytes, src_iter, dst_iter, lengths.data(), num_rows, stream.get()));
      rmm::device_buffer temp_storage(temp_storage_bytes, stream, scratch_mr);
      JNI_CUDA_TRY(cub::DeviceMemcpy::Batched(temp_storage.data(),
                                              temp_storage_bytes,
                                              src_iter,
                                              dst_iter,
                                              lengths.data(),
                                              num_rows,
                                              stream.get()));
    }
  }

  if (num_rows == 0) {
    if (as_bytes) {
      auto bytes_child =
        std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::UINT8},
                                       0,
                                       cuda::device_buffer<std::byte>{stream, mr},
                                       cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED),
                                       0);
      return cudf::make_lists_column(0,
                                     std::move(offsets_col),
                                     std::move(bytes_child),
                                     0,
                                     cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
    }
    return cudf::make_strings_column(0,
                                     std::move(offsets_col),
                                     std::move(chars),
                                     0,
                                     cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  }

  auto [mask, null_count] = make_null_mask_from_valid(valid, num_rows, stream, mr);
  if (as_bytes) {
    auto bytes_child =
      std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::UINT8},
                                     total_size,
                                     std::move(chars).template as_bytes<std::byte>(),
                                     cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED),
                                     0);
    return cudf::make_lists_column(
      num_rows, std::move(offsets_col), std::move(bytes_child), null_count, std::move(mask));
  }

  return cudf::make_strings_column(
    num_rows, std::move(offsets_col), std::move(chars), null_count, std::move(mask));
}

template <typename LocationProvider>
inline std::unique_ptr<cudf::column> extract_typed_column(protobuf_field_decode_request request,
                                                          LocationProvider const& loc_provider,
                                                          cuda::stream_ref stream,
                                                          cuda::mr::device_resource_ref mr)
{
  auto const field        = request.context.schema.field(request.schema_idx);
  auto const message_data = request.message_data;
  auto const decode_ctx   = request.context.runtime;
  auto const num_items    = request.num_values;
  auto const dt           = field.output_type;

  switch (dt.id()) {
    case cudf::type_id::BOOL8:
      return extract_and_build_scalar_field_column<uint8_t>(
        field, message_data, loc_provider, num_items, decode_ctx, stream, mr);
    case cudf::type_id::INT32:
      return extract_and_build_scalar_field_column<int32_t>(
        field, message_data, loc_provider, num_items, decode_ctx, stream, mr);
    case cudf::type_id::UINT32:
      return extract_and_build_scalar_field_column<uint32_t>(
        field, message_data, loc_provider, num_items, decode_ctx, stream, mr);
    case cudf::type_id::INT64:
      return extract_and_build_scalar_field_column<int64_t>(
        field, message_data, loc_provider, num_items, decode_ctx, stream, mr);
    case cudf::type_id::UINT64:
      return extract_and_build_scalar_field_column<uint64_t>(
        field, message_data, loc_provider, num_items, decode_ctx, stream, mr);
    case cudf::type_id::FLOAT32:
      return extract_and_build_scalar_field_column<float>(
        field, message_data, loc_provider, num_items, decode_ctx, stream, mr);
    case cudf::type_id::FLOAT64:
      return extract_and_build_scalar_field_column<double>(
        field, message_data, loc_provider, num_items, decode_ctx, stream, mr);
    default:
      JNI_FAIL("Protobuf decode internal error: unsupported scalar type " + cudf::type_to_name(dt));
  }
}

template <typename LocationProvider, typename ValidityFn>
inline std::unique_ptr<cudf::column> build_protobuf_field_values_column_shared(
  protobuf_field_decode_request request,
  LocationProvider const& loc_provider,
  ValidityFn validity_fn,
  cuda::stream_ref stream,
  cuda::mr::device_resource_ref mr)
{
  auto const message_data = request.message_data;
  auto const field        = request.context.schema.field(request.schema_idx);
  auto const decode_ctx   = request.context.runtime;
  auto const num_values   = request.num_values;
  JNI_EXPECTS(num_values > 0, std::string{__func__} + ": value count must be positive");
  auto const value_type  = field.output_type;
  auto const has_default = field.schema.has_default_value;

  switch (value_type.id()) {
    case cudf::type_id::BOOL8:
    case cudf::type_id::INT32:
    case cudf::type_id::UINT32:
    case cudf::type_id::INT64:
    case cudf::type_id::UINT64:
    case cudf::type_id::FLOAT32:
    case cudf::type_id::FLOAT64: {
      return extract_typed_column(request, loc_provider, stream, mr);
    }
    case cudf::type_id::STRING:
    case cudf::type_id::LIST: {
      bool const is_enum_string = value_type.id() == cudf::type_id::STRING &&
                                  field.schema.encoding == proto_encoding::ENUM_STRING;
      if (is_enum_string) {
        auto const scratch_mr = cudf::get_current_device_resource_ref();
        rmm::device_uvector<int32_t> values(num_values, stream, scratch_mr);
        rmm::device_uvector<bool> valid(num_values, stream, scratch_mr);
        extract_scalar_into_buffers<int32_t>(
          message_data,
          loc_provider,
          num_values,
          proto_encoding::DEFAULT,
          {has_default, static_cast<int32_t>(field.default_int)},
          {values.data(), valid.data(), decode_ctx.error->data()},
          stream);
        return build_enum_string_column(values, valid, request, stream, mr);
      }
      try {
        return extract_and_build_string_or_bytes_column(
          field, message_data, num_values, loc_provider, validity_fn, stream, mr);
      } catch (std::overflow_error const&) {
        // A later sibling can invalidate the row whose defaults overflowed this column.
        // Keep the schema intact while we finish validating the remaining fields.
        auto* overflow = request.context.deferred_overflow;
        if (overflow == nullptr || !has_default || field.default_string.empty()) { throw; }
        if (!*overflow) { *overflow = std::current_exception(); }
        return make_null_column_with_schema(
          request.context.schema, request.schema_idx, num_values, stream, mr);
      }
    }
    default:
      JNI_FAIL("Protobuf decode: unsupported child output type id=" +
               std::to_string(static_cast<int>(value_type.id())));
  }
}

template <typename T>
inline std::unique_ptr<cudf::column> build_repeated_scalar_column(
  cudf::column_view const& binary_input,
  protobuf_input_view input,
  recursive_decode_context context,
  repeated_field_work work,
  cuda::stream_ref stream,
  cuda::mr::device_resource_ref mr)
{
  validate_nonempty_repeated_field_work(work, input.num_rows);

  auto const field       = context.schema.field(work.schema_idx);
  auto const total_count = work.total_count;
  auto& occurrences      = work.occurrences;
  field_occurrence_location_provider loc_provider{input, {}, occurrences.data()};

  std::unique_ptr<cudf::column> child_col;
  if constexpr (std::is_same_v<T, int32_t>) {
    if (!field.enum_valid_values.empty()) {
      auto const request =
        protobuf_field_decode_request{context, input.message_data, work.schema_idx, total_count};
      child_col = extract_typed_column(request, loc_provider, stream, mr);
    }
  }

  if (child_col == nullptr) {
    cuda::device_buffer<T> values(stream, mr, total_count, cuda::no_init);
    extract_scalar_into_buffers<T, field_occurrence_location_provider>(
      input.message_data,
      loc_provider,
      total_count,
      field.schema.encoding,
      {false, T{}},
      {values.data(), nullptr, context.runtime.error->data()},
      stream);
    child_col =
      std::make_unique<cudf::column>(field.output_type,
                                     total_count,
                                     std::move(values),
                                     cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED),
                                     0);
  }

  auto offsets_col = make_offsets_column(input.num_rows, std::move(work.offsets));
  auto result      = make_list_column_with_input_nulls(
    input.num_rows, std::move(offsets_col), std::move(child_col), binary_input, stream, mr);
  if constexpr (std::is_same_v<T, int32_t>) {
    if (!field.enum_valid_values.empty()) {
      return drop_unknown_repeated_enum_values(std::move(result), stream, mr);
    }
  }
  return result;
}

// ============================================================================
// Host wrapper declarations for kernel launches
// ============================================================================

void launch_scan_all_fields(cudf::column_device_view const& d_in,
                            field_scan_view fields,
                            protobuf_error* error_flag,
                            protobuf_error* deferred_enum_error,
                            bool* row_has_invalid_data,
                            cuda::stream_ref stream);

void launch_validate_enum_values(enum_value_device_view input,
                                 enum_domain_device_view domain,
                                 cuda::stream_ref stream);

void launch_compute_enum_string_lengths(enum_value_device_view input,
                                        enum_string_lookup_device_view lookup,
                                        int32_t* lengths,
                                        cuda::stream_ref stream);

void launch_copy_enum_string_chars(enum_value_device_view input,
                                   enum_string_lookup_device_view lookup,
                                   int32_t const* output_offsets,
                                   char* out_chars,
                                   cuda::stream_ref stream);

}  // namespace cudf_spark_jni::protobuf::detail
