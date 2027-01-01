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

#include "host_table_view.hpp"

#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>

#include <cuda/stream>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace cudf_spark_jni {

/**
 * @brief Where the rows of a column come from, when they are not known on the host.
 */
enum class row_source : uint8_t {
  KNOWN,          ///< Known on the host.
  STRUCT_PARENT,  ///< The rows of the parent STRUCT, from the column's own offset.
  LIST_PARENT,    ///< The child rows covered by the parent LIST's offsets.
};

/**
 * @brief What copying one column to the host needs beyond its view: the rows it covers, the
 * offsets values bounding them, and their null count.
 *
 * A table has one per copied column, in depth-first pre-order. The offsets child of a `read_range`
 * column has none: its rows follow from the parent's.
 */
struct column_layout {
  /// The offsets child's data, from its own offset, when `read_range`.
  void const* offsets{};
  /// The column's null mask, when `count_nulls`.
  cudf::bitmask_type const* null_mask{};
  /// Index of the parent's layout, when `source != KNOWN`.
  int32_t parent{-1};
  /// Index past the last layout of this column's subtree.
  int32_t end{};
  /// The column's own offset, from which rows derived from the parent start.
  cudf::size_type offset{};
  row_source source{row_source::KNOWN};
  /// Whether this is a top-level column of the table.
  bool is_root{};
  /// Whether only the offsets range covered by the rows is copied, rebased to start at 0, along
  /// with the chars or child rows it covers.
  bool read_range{};
  /// Whether the offsets are INT64, when `read_range`.
  bool offsets_int64{};
  /// Whether the null count is counted on the device.
  bool count_nulls{};
  /// First row, counted from the start of the column's buffers (so it includes the offset).
  int64_t begin{};
  /// Number of rows.
  int64_t rows{};
  /// Offsets values at `begin` and `begin + rows`, when `read_range`.
  int64_t first{};
  int64_t last{};
  cudf::size_type null_count{};
};

/**
 * @brief How a table is placed in a host buffer.
 */
struct host_table_layout {
  std::vector<column_layout> columns;
  /// Size of the host buffer the table needs, in bytes.
  std::size_t size{};
};

/**
 * @brief Computes how `table` is placed in a host buffer.
 *
 * Everything read from the device (the offsets values bounding the rows of STRING and sliced LIST
 * columns, and the null counts of sliced nullable columns) is read in one round trip that
 * synchronizes `stream` once. A table that needs nothing from the device does not touch `stream`.
 *
 * @param table Device table
 * @param stream Stream on which to read from the device
 * @return The table's layout
 */
std::unique_ptr<host_table_layout> compute_host_table_layout(cudf::table_view const& table,
                                                             cuda::stream_ref stream);

/**
 * @brief Copies `table` into `buffer` asynchronously, as placed by `layout`.
 *
 * Only the rows each column covers are copied, and every host column has offset 0. Enqueues on
 * `stream` the kernels that build small temporaries (null masks shifted to start at a word
 * boundary, offsets rebased to start at 0), then every copy in a single batch; does not synchronize
 * `stream`. If this throws, no copy into `buffer` is pending.
 *
 * @param table Device table, the one `layout` was computed for
 * @param layout Layout computed by `compute_host_table_layout`
 * @param buffer Host buffer of at least `layout.size` bytes
 * @param buffer_size Size of `buffer` in bytes
 * @param stream Stream on which to copy
 * @return View of the host table in `buffer`, valid once `stream` completes the copies
 */
std::unique_ptr<host_table_view> to_host_table_async(cudf::table_view const& table,
                                                     host_table_layout const& layout,
                                                     uint8_t* buffer,
                                                     std::size_t buffer_size,
                                                     cuda::stream_ref stream);

}  // namespace cudf_spark_jni
