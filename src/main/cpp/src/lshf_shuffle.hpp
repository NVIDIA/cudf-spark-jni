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
#include <rmm/resource_ref.hpp>

#include <cuda/stream_ref>

#include <cstdint>
#include <memory>
#include <vector>

namespace spark_rapids_jni::lshf {

/**
 * Magic identifier ("LSHF" little-endian) stored at the start of every LSHF payload frame.
 */
constexpr uint32_t kLshfMagic   = 0x4648534Cu;
constexpr uint32_t kLshfVersion = 1u;

/**
 * Aggregate result of GPU LSHF split-and-encode (avoids GCC 14 + CUDA 12.9 std::pair issues).
 */
struct lshf_split_result {
  std::unique_ptr<rmm::device_buffer> data{};
  rmm::device_uvector<int64_t> offsets{0, cudf::get_default_stream()};
};

/**
 * Result of GPU LSHF assemble-and-decode using a single shared device allocation
 * with non-owning column_views pointing into slices of that allocation.
 */
struct lshf_assemble_result {
  rmm::device_buffer shared_buffer;
  std::vector<std::unique_ptr<cudf::column_view>> column_views;

  explicit lshf_assemble_result(rmm::device_buffer&& buf)
    : shared_buffer(std::move(buf)), column_views{}
  {
  }
};

/**
 * Returns true if the given column data type is supported by LSHF encoding/decoding.
 */
bool is_type_supported(cudf::data_type dtype) noexcept;

/**
 * Splits `table` at `splits` and compresses every non-empty partition on the GPU using
 * column-level lightweight encodings (FOR256, DICT_BITPACK, exact lossless FLOAT_ALP,
 * and batched nvCOMP LZ4).
 *
 * When `include_kudo_header` is true (MULTITHREADED / Kudo shuffle path), each non-empty
 * partition is prefixed with a standard KudoTableHeader framing header followed by the
 * LSHF payload. When false (UCX GPU shuffle path), each non-empty partition begins
 * directly at the 8-byte aligned LshfHeader.
 */
lshf_split_result split_and_encode(
  cudf::table_view const& table,
  std::vector<cudf::size_type> const& splits,
  bool include_kudo_header          = true,
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * Decodes and concatenates `num_tables` LSHF frames staged contiguously in `d_data`
 * (with host-side copy `h_data` for zero-D2H header parsing) into a single shared-buffer
 * cuDF table representation.
 */
lshf_assemble_result assemble_and_decode_from_device(
  uint8_t const* h_data,
  uint8_t const* d_data,
  size_t total_data_len,
  int64_t const* host_offsets,
  size_t num_tables,
  std::vector<cudf::data_type> const& dtypes,
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * Decodes and concatenates N GPU-resident LSHF DeviceMemoryBuffers (e.g. received via
 * UCX cuda_ipc / RDMA) directly into a single shared-buffer cuDF table representation
 * with zero full-buffer D2H/H2D transfers.
 */
lshf_assemble_result decode_device_buffers(
  std::vector<uint8_t const*> const& d_bufs,
  std::vector<size_t> const& d_lens,
  std::vector<cudf::data_type> const& dtypes,
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

}  // namespace spark_rapids_jni::lshf
