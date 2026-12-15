/*
 * Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "nvtx_ranges.hpp"
#include "uuid.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/cmath>
#include <cuda/hierarchy>
#include <cuda/stream>

#include <curand_kernel.h>

#include <cstdint>
#include <limits>

namespace cudf_spark_jni {

namespace {

// 36 chars per UUID, e.g.: 123e4567-e89b-12d3-a456-426614174000
constexpr cudf::size_type CHAR_COUNT_PER_UUID = 36;

__device__ void byte_to_hex(uint8_t byte, char* hex)
{
  uint8_t const nibble = byte >> 4;
  hex[0]               = static_cast<char>(nibble < 10 ? '0' + nibble : 'a' + (nibble - 10));
  byte                 = (byte & 0x0F);
  hex[1]               = byte < 10 ? '0' + byte : 'a' + (byte - 10);
}

/**
 * @brief Converts the most and least significant bits of a UUID into a string format.
 * E.g.: 123e4567-e89b-12d3-a456-426614174000
 */
__device__ void convert_uuid_to_chars(uint64_t most_sig_bits,
                                      uint64_t least_sig_bits,
                                      char* uuid_ptr)
{
  uint64_t tmp = most_sig_bits;
  int idx;
  for (int i = 0; i < 16; i++) {
    if (i == 4 || i == 6 || i == 8 || i == 10) {
      *uuid_ptr = '-';
      uuid_ptr++;
    }

    if (i >= 8) {
      tmp = least_sig_bits;
      idx = i - 8;
    } else {
      idx = i;
    }

    int shift    = (7 - idx) * 8;
    uint8_t byte = static_cast<uint8_t>((tmp >> shift) & 0xFF);
    byte_to_hex(byte, uuid_ptr);
    uuid_ptr += 2;
  }
}

template <int block_size>
__launch_bounds__(block_size) CUDF_KERNEL
  void generate_uuids_kernel(cudf::size_type const row_count,
                             uint64_t const seed,
                             uint64_t const row_offset,
                             cudf::size_type* offsets,
                             char* uuid_chars)
{
  auto const row_idx = cuda::gpu_thread.index_as<cudf::thread_index_type>(cuda::grid).x;
  if (row_idx >= row_count) { return; }

  auto const idx = static_cast<cudf::size_type>(row_idx);
  offsets[idx]   = idx * CHAR_COUNT_PER_UUID;
  if (idx == 0) { offsets[row_count] = row_count * CHAR_COUNT_PER_UUID; }

  // Stateless counter-based Philox4x32-10 keyed by (seed, row_offset + idx) so
  // each row's UUID depends only on its seed and logical row index, independent of
  // batch boundaries or GPU SM count.
  uint2 const key = make_uint2(static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32));
  uint64_t const row_id = row_offset + static_cast<uint64_t>(idx);
  uint4 const ctr =
    make_uint4(static_cast<uint32_t>(row_id), static_cast<uint32_t>(row_id >> 32), 0u, 0u);
  uint4 const rand_vals = curand_Philox4x32_10(ctr, key);

  uint64_t const most =
    (static_cast<uint64_t>(rand_vals.x) << 32) | static_cast<uint64_t>(rand_vals.y);
  uint64_t const least =
    (static_cast<uint64_t>(rand_vals.z) << 32) | static_cast<uint64_t>(rand_vals.w);

  // set the version bits to 4 (UUID version 4): Truly Random or Pseudo-Random
  uint64_t const most_sig_bits = (most & 0xFFFFFFFFFFFF0FFFULL) | 0x0000000000004000ULL;

  // set the variant bits to 2
  uint64_t const least_sig_bits = (least | 0x8000000000000000ULL) & 0xBFFFFFFFFFFFFFFFULL;

  // convert the most and least significant bits to a string format
  char* uuid_ptr = uuid_chars + static_cast<size_t>(idx) * CHAR_COUNT_PER_UUID;
  convert_uuid_to_chars(most_sig_bits, least_sig_bits, uuid_ptr);
}

std::unique_ptr<cudf::column> generate_uuids(cudf::size_type row_count,
                                             long seed,
                                             long row_offset,
                                             cuda::stream_ref stream,
                                             rmm::device_async_resource_ref mr)
{
  // Check if row_count is positive, row_offset is non-negative, and row_count does not exceed
  // the maximum limit for a column.
  CUDF_EXPECTS(row_count > 0, "Row count must be positive.");
  CUDF_EXPECTS(row_offset >= 0, "Row offset must be non-negative.");
  CUDF_EXPECTS(row_count <= std::numeric_limits<cudf::size_type>::max() / CHAR_COUNT_PER_UUID,
               "Row count exceeds the maximum limit for UUID generation.",
               std::overflow_error);

  constexpr int block_size = 256;
  cuda::device_buffer<cudf::size_type> offsets(stream, mr, row_count + 1, cuda::no_init);
  auto const num_chars = row_count * CHAR_COUNT_PER_UUID;
  cuda::device_buffer<char> chars(stream, mr, num_chars, cuda::no_init);

  auto const num_blocks =
    cuda::ceil_div(static_cast<cudf::thread_index_type>(row_count), block_size);
  CUDF_EXPECTS(num_blocks > 0, "num_blocks must be > 0");
  generate_uuids_kernel<block_size>
    <<<num_blocks, block_size, 0, stream.get()>>>(row_count,
                                                  static_cast<uint64_t>(seed),
                                                  static_cast<uint64_t>(row_offset),
                                                  offsets.data(),
                                                  chars.data());
  CUDF_CHECK_CUDA(stream.get());

  return cudf::make_strings_column(
    row_count,
    std::make_unique<cudf::column>(
      std::move(offsets), cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED), 0),
    std::move(chars),
    0,                                                        // null count
    cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED)  // all UUIDs are non-null
  );
}

}  // namespace

std::unique_ptr<cudf::column> random_uuids(int row_count,
                                           long seed,
                                           long row_offset,
                                           cuda::stream_ref stream,
                                           rmm::device_async_resource_ref mr)
{
  SRJ_FUNC_RANGE();
  return generate_uuids(row_count, seed, row_offset, stream, mr);
}

}  // namespace cudf_spark_jni
