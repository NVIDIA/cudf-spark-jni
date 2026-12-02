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

#include <cudf/column/column_view.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace spark_rapids_jni::lshf {

// Little-endian inner LSHF frame magic ("LSHF") and format version.
constexpr uint32_t kLshfMagic   = 0x4648534Cu;
constexpr uint32_t kLshfVersion = 1u;

// Big-endian outer Kudo framing discriminator ("KLSH") written when include_kudo_header is true,
// distinguishing LSHF frames unambiguously from standard "KUD0" (0x4B554430) Kudo frames.
constexpr uint32_t kKudoLshfMagic = 0x4B4C5348u;

struct lshf_split_result {
  std::unique_ptr<rmm::device_buffer> data;
  rmm::device_uvector<int64_t> offsets;
};

struct lshf_assemble_result {
  rmm::device_buffer shared_buffer;
  std::vector<std::unique_ptr<cudf::column_view>> column_views;

  explicit lshf_assemble_result(rmm::device_buffer&& buf) : shared_buffer(std::move(buf)) {}
  lshf_assemble_result(lshf_assemble_result&&)                 = default;
  lshf_assemble_result& operator=(lshf_assemble_result&&)      = default;
  lshf_assemble_result(lshf_assemble_result const&)            = delete;
  lshf_assemble_result& operator=(lshf_assemble_result const&) = delete;
};

// Returns true if the logical data type is supported by LSHF v1.
bool is_type_supported(cudf::data_type dtype) noexcept;

// Returns true if the physical column (including 32-bit string offsets and string-key
// DICTIONARY32 constraints) is supported by LSHF v1.
bool is_column_supported(cudf::column_view const& col) noexcept;

// Returns true if every column in the table is supported by LSHF v1.
bool is_table_supported(cudf::table_view const& table) noexcept;

// Splits `table` at row indices `splits` and encodes each partition into a single contiguous
// device buffer using LSHF v1.
// When `include_kudo_header` is true, each non-empty partition is prefixed with a KLSH
// KudoTableHeader (28 + ceil(ncols / 8) bytes) followed by the LshfHeader and column payloads.
// When `include_kudo_header` is false (UCX path), each non-empty partition begins directly at
// an 8-byte aligned LshfHeader.
lshf_split_result split_and_encode(
  cudf::table_view const& table,
  std::vector<cudf::size_type> const& splits,
  bool include_kudo_header,
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

// Coalesces and decodes `num_tables` LSHF frames staged at `host_offsets[0..num_tables]` in
// `h_data` (length `host_data_len`) and mirrored on device at `d_data` (length `dev_data_len`).
// Throws `std::overflow_error` if legitimate coalesced row count, string offsets child length,
// or string character byte total exceeds INT32_MAX, and `cudf::logic_error` on malformed input.
lshf_assemble_result assemble_and_decode_from_device(
  uint8_t const* h_data,
  size_t host_data_len,
  uint8_t const* d_data,
  size_t dev_data_len,
  int64_t const* host_offsets,
  size_t num_tables,
  std::vector<cudf::data_type> const& dtypes,
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

// Decodes and coalesces a sequence of device-resident LSHF frames (UCX path, no Kudo header)
// into a single shared output buffer.
// Throws `std::overflow_error` on legitimate coalesced INT32_MAX overflow and `cudf::logic_error`
// on malformed input.
lshf_assemble_result decode_device_buffers(
  std::vector<uint8_t const*> const& d_bufs,
  std::vector<size_t> const& d_lens,
  std::vector<cudf::data_type> const& dtypes,
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

}  // namespace spark_rapids_jni::lshf
