/*
 * Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include <cudf/column/column.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/memory_resource>
#include <cuda/stream>

#include <cstdint>
#include <memory>

namespace cudf_spark_jni {

/**
 * @brief Compute signed Spark Murmur3 32-bit hashes for each row of `input`.
 *
 * Implements Spark's Murmur3 row-hashing semantics (serial seed chaining across columns and
 * nested elements, null ignorance, non-canonical BOOL8 normalization, quiet-NaN canonicalization,
 * signed tail-byte extension, and Java BigDecimal two's-complement minimal-byte encoding for
 * DECIMAL128).
 *
 * Physical type conventions for Spark parity:
 * - Pass seed 42 for Spark SQL, and for Spark SQL 3.2+ normalize negative floating-point zeros to
 *   positive zeros (including inside nested columns) before calling.
 * - Timestamps and dates hash their raw tick count without unit conversion: pass Spark
 *   `TimestampType` as `TIMESTAMP_MICROSECONDS` and Spark `DateType` as `TIMESTAMP_DAYS`.
 * - Pass Spark `DecimalType` with precision <= 18 as `DECIMAL32`/`DECIMAL64` (hashed as 64-bit
 *   integers) and precision > 18 as `DECIMAL128` (hashed as Java `BigDecimal` bytes).
 * - `STRING` hashes its raw byte sequence; `LIST<UINT8>` hashes element-by-element as a list and
 *   is not equivalent to Spark `BinaryType`.
 *
 * @param input The table of columns to hash.
 * @param seed Initial 32-bit Murmur3 seed (default 0).
 * @param stream CUDA stream used for device memory operations and kernel launches.
 * @param mr Device memory resource used to allocate the returned column.
 * @return Non-nullable INT32 column of row hash values.
 * @throws cudf::logic_error If `input` contains unsupported `LIST` of `STRUCT` columns, an EMPTY
 * leaf, a malformed `LIST`/`DICTIONARY32` column (missing children), or a `DICTIONARY32` column
 * with `EMPTY`, nested, or dictionary keys.
 */
std::unique_ptr<cudf::column> murmur_hash3_32(
  cudf::table_view const& input,
  uint32_t seed                    = 0,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Compute signed Spark Murmur3 hashes and positive modulo (`pmod`) in one fused pass.
 *
 * Uses the same input normalization and seed conventions as murmur_hash3_32.
 * No intermediate hash column is allocated.
 *
 * @param input Table of partition keys (must have at least 1 column).
 * @param num_partitions Positive partition divisor.
 * @param seed Initial 32-bit Murmur3 seed (default 0).
 * @param stream CUDA stream used for device memory operations and kernel launches.
 * @param mr Device memory resource used to allocate the returned column.
 * @return Non-nullable INT32 column of partition IDs in `[0, num_partitions)`.
 * @throws cudf::logic_error If `num_partitions <= 0`, `input.num_columns() == 0`, or `input`
 *         contains unsupported `LIST` of `STRUCT` columns, an EMPTY leaf, a malformed
 *         `LIST`/`DICTIONARY32` column (missing children), or a `DICTIONARY32` column with
 *         `EMPTY`, nested, or dictionary keys.
 */
std::unique_ptr<cudf::column> murmur_hash3_32_pmod(
  cudf::table_view const& input,
  cudf::size_type num_partitions,
  uint32_t seed                    = 0,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

}  // namespace cudf_spark_jni
