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
#include "host_table_layout.hpp"
#include "nvtx_ranges.hpp"

#include <cudf/column/column_view.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/pinned_memory.hpp>
#include <cudf/utilities/traits.hpp>

#include <rmm/aligned.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <cub/block/block_reduce.cuh>
#include <cuda/functional>
#include <cuda/memory_resource>
#include <cuda/std/bit>
#include <cuda/stream>
#include <thrust/transform.h>

#include <algorithm>
#include <bit>
#include <climits>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <type_traits>

namespace cudf_spark_jni {

namespace {

static_assert(std::is_trivially_copyable_v<column_layout>,
              "column_layout is copied to and from the device as bytes");

// Padding sizes to 64-byte for compatibility with Arrow
std::size_t pad_size(std::size_t size) { return rmm::align_up(size, 64); }

// ---------------------------------------------------------------------------------------------
// Layout: what each column covers, read from the device in one round trip.
// ---------------------------------------------------------------------------------------------

// Appends the layouts of `col` and its subtree to `layouts`, in depth-first pre-order. `begin` and
// `rows` are the column's rows when `source` is KNOWN; otherwise the device derives them from the
// parent at index `parent`.
void add_layouts(cudf::column_view const& col,
                 row_source source,
                 int32_t parent,
                 int64_t begin,
                 int64_t rows,
                 bool is_root,
                 std::vector<column_layout>& layouts)
{
  auto const index = static_cast<int32_t>(layouts.size());
  auto const id    = col.type().id();
  bool const known = source == row_source::KNOWN;

  // STRING and LIST rows cover a range of offsets values. A LIST whose offsets child holds exactly
  // its rows' offsets keeps them as they are, with its child column whole, and needs nothing from
  // the device. When the rows are only known on the device, the range is always read.
  bool const has_offsets = (id == cudf::type_id::STRING || id == cudf::type_id::LIST) &&
                           col.num_children() > 0 && col.child(0).size() > 0;
  bool const list_as_is = known && id == cudf::type_id::LIST && has_offsets && begin == 0 &&
                          col.child(0).offset() == 0 && col.child(0).size() == rows + 1;
  bool const own_rows = known && begin == col.offset() && rows == col.size();

  column_layout layout{};
  layout.parent     = parent;
  layout.offset     = col.offset();
  layout.source     = source;
  layout.is_root    = is_root;
  layout.read_range = has_offsets && !list_as_is;
  layout.begin      = begin;
  layout.rows       = rows;
  if (layout.read_range) {
    auto const& offsets = col.child(0);
    auto const type     = offsets.type().id();
    JNI_EXPECTS(type == cudf::type_id::INT32 || type == cudf::type_id::INT64,
                "Unexpected offsets type");
    layout.offsets = offsets.head<uint8_t>() + cudf::size_of(offsets.type()) * offsets.offset();
    layout.offsets_int64 = type == cudf::type_id::INT64;
  }
  if (col.nullable()) {
    if (own_rows) {
      layout.null_count = col.null_count();
    } else {
      layout.count_nulls = true;
      layout.null_mask   = col.null_mask();
    }
  }
  layouts.push_back(layout);

  if (layout.read_range) {
    // The offsets child has no layout: its rows follow from this column's.
    if (id == cudf::type_id::LIST) {
      add_layouts(col.child(cudf::lists_column_view::child_column_index),
                  row_source::LIST_PARENT,
                  index,
                  0,
                  0,
                  false,
                  layouts);
    }
  } else if (id == cudf::type_id::STRUCT) {
    // A STRUCT's offset and row count apply to its children.
    std::for_each(col.child_begin(), col.child_end(), [&](cudf::column_view const& child) {
      if (known) {
        add_layouts(child, row_source::KNOWN, -1, child.offset() + begin, rows, false, layouts);
      } else {
        add_layouts(child, row_source::STRUCT_PARENT, index, 0, 0, false, layouts);
      }
    });
  } else {
    std::for_each(col.child_begin(), col.child_end(), [&](cudf::column_view const& child) {
      add_layouts(child, row_source::KNOWN, -1, child.offset(), child.size(), false, layouts);
    });
  }
  layouts[index].end = static_cast<int32_t>(layouts.size());
}

__device__ int64_t read_offset(column_layout const& layout, int64_t index)
{
  return layout.offsets_int64 ? static_cast<int64_t const*>(layout.offsets)[index]
                              : static_cast<int32_t const*>(layout.offsets)[index];
}

// One thread per top-level column resolves the rows and offsets ranges of its subtree. In
// pre-order, a parent comes before its children, so one pass resolves the whole subtree.
JNI_KERNEL void resolve_rows_kernel(column_layout* layouts, int32_t count)
{
  auto const root = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (root >= count || !layouts[root].is_root) { return; }
  for (auto i = root; i < layouts[root].end; ++i) {
    auto& layout = layouts[i];
    if (layout.source == row_source::STRUCT_PARENT) {
      auto const& parent = layouts[layout.parent];
      layout.begin       = layout.offset + parent.begin;
      layout.rows        = parent.rows;
    } else if (layout.source == row_source::LIST_PARENT) {
      // The parent's offsets values index its child from the child's offset.
      auto const& parent = layouts[layout.parent];
      layout.begin       = layout.offset + parent.first;
      layout.rows        = parent.last - parent.first;
    }
    if (layout.read_range) {
      layout.first = read_offset(layout, layout.begin);
      layout.last  = read_offset(layout, layout.begin + layout.rows);
    }
  }
}

constexpr int count_block_size = 256;

// One block per column counts the nulls in its rows, for the columns that need it.
JNI_KERNEL void __launch_bounds__(count_block_size) count_nulls_kernel(column_layout* layouts)
{
  auto& layout = layouts[blockIdx.x];
  if (!layout.count_nulls) { return; }
  constexpr int64_t word_bits = sizeof(cudf::bitmask_type) * CHAR_BIT;
  auto const begin            = layout.begin;
  auto const end              = layout.begin + layout.rows;
  cudf::size_type valid       = 0;
  for (int64_t word = begin / word_bits + threadIdx.x; word * word_bits < end;
       word += count_block_size) {
    auto bits             = layout.null_mask[word];
    auto const word_begin = word * word_bits;
    // Drop the bits before `begin` and from `end` on.
    if (word_begin < begin) { bits &= ~cudf::bitmask_type{0} << (begin - word_begin); }
    if (word_begin + word_bits > end) {
      bits &= ~cudf::bitmask_type{0} >> (word_begin + word_bits - end);
    }
    valid += cuda::std::popcount(bits);
  }
  using block_reduce = cub::BlockReduce<cudf::size_type, count_block_size>;
  __shared__ typename block_reduce::TempStorage temp_storage;
  auto const total = block_reduce(temp_storage).Sum(valid);
  if (threadIdx.x == 0) { layout.null_count = static_cast<cudf::size_type>(layout.rows) - total; }
}

// Pinned host memory from cuDF's pinned memory resource, freed on `stream`. Allocating from the
// resource directly, rather than through a pinned host_vector, does not synchronize `stream`.
class pinned_buffer {
 public:
  pinned_buffer(std::size_t bytes, cuda::stream_ref stream)
    : _mr{cudf::get_pinned_memory_resource()},
      _bytes{bytes},
      _stream{stream},
      _data{_mr.allocate(stream, bytes, alignof(column_layout))}
  {
  }
  pinned_buffer(pinned_buffer const&)            = delete;
  pinned_buffer& operator=(pinned_buffer const&) = delete;
  ~pinned_buffer() { _mr.deallocate(_stream, _data, _bytes, alignof(column_layout)); }

  [[nodiscard]] void* data() const { return _data; }

 private:
  cuda::mr::host_device_resource_ref _mr;
  std::size_t _bytes;
  cuda::stream_ref _stream;
  void* _data;
};

// Resolves on the device what the layouts need from it: the rows of columns under a sliced LIST
// or sliced STRUCT, the offsets values bounding the rows, and the null counts. Synchronizes
// `stream` once.
void resolve_on_device(std::vector<column_layout>& layouts, cuda::stream_ref stream)
{
  auto const count = layouts.size();
  auto const bytes = count * sizeof(column_layout);
  JNI_EXPECTS(count <= static_cast<std::size_t>(std::numeric_limits<int32_t>::max()),
              "Too many columns");
  pinned_buffer staging{bytes, stream};
  std::memcpy(staging.data(), layouts.data(), bytes);
  rmm::device_uvector<column_layout> d_layouts(count, stream);
  sync_on_throw(stream, [&] {
    JNI_CUDA_TRY(memcpy_async(d_layouts.data(), staging.data(), bytes, stream));
    constexpr int resolve_block_size = 128;
    auto const resolve_blocks =
      static_cast<unsigned int>((count + resolve_block_size - 1) / resolve_block_size);
    resolve_rows_kernel<<<resolve_blocks, resolve_block_size, 0, stream.get()>>>(
      d_layouts.data(), static_cast<int32_t>(count));
    JNI_CUDA_TRY(cudaGetLastError());
    count_nulls_kernel<<<static_cast<unsigned int>(count), count_block_size, 0, stream.get()>>>(
      d_layouts.data());
    JNI_CUDA_TRY(cudaGetLastError());
    JNI_CUDA_TRY(memcpy_async(staging.data(), d_layouts.data(), bytes, stream));
    JNI_CUDA_TRY(cudaStreamSynchronize(stream.get()));
  });
  std::memcpy(layouts.data(), staging.data(), bytes);

  constexpr int64_t max_rows = std::numeric_limits<cudf::size_type>::max();
  for (auto const& layout : layouts) {
    JNI_EXPECTS(layout.begin >= 0 && layout.rows >= 0 && layout.begin + layout.rows <= max_rows,
                "Column rows out of range");
    if (layout.read_range) {
      JNI_EXPECTS(layout.rows < max_rows && layout.first >= 0 && layout.first <= layout.last,
                  "Invalid offsets");
    }
  }
}

// ---------------------------------------------------------------------------------------------
// Placement: measuring the host buffer, or copying into it.
// ---------------------------------------------------------------------------------------------

template <typename T>
rmm::device_buffer rebase_offsets(T const* offsets,
                                  cudf::size_type count,
                                  T base,
                                  cuda::stream_ref stream)
{
  auto const mr = cudf::get_current_device_resource_ref();
  rmm::device_buffer rebased(count * sizeof(T), stream, mr);
  thrust::transform(rmm::exec_policy_nosync(stream, mr),
                    offsets,
                    offsets + count,
                    static_cast<T*>(rebased.data()),
                    cuda::proclaim_return_type<T>([base] __device__(T value) { return value - base; }));
  return rebased;
}

// Places columns in a host buffer, as their layouts say: for each column its data (padded to 64
// bytes), then its null mask if it has nulls, then its children, depth first. Without a buffer it
// only measures the size; with one it records the copies, then submits them in one batch with
// flush(). Both make the same decisions, so the measured size is the size the copy needs.
//
// Host columns always have offset 0, and only the rows a column covers are copied, straight from
// the device buffers they are in:
//  - fixed-width data and null masks are copied from the first row; a null mask whose first row is
//    not at a word boundary is first shifted into a temporary device buffer;
//  - for `read_range` columns, the offsets are rebased to start at 0, in a temporary device buffer
//    when they do not already, and only the chars or child rows they cover are copied.
// Temporaries are built by kernels enqueued before the copies, and freed on the stream when the
// builder is destroyed, after the copies that read them have been enqueued.
class host_buffer_builder {
 public:
  // Measures the size only.
  explicit host_buffer_builder(std::span<column_layout const> layouts)
    : _layouts{layouts}, _measuring{true}
  {
  }

  // Copies into `buffer`, which holds `capacity` bytes. `buffer` may be null when `capacity` is 0.
  host_buffer_builder(std::span<column_layout const> layouts,
                      uint8_t* buffer,
                      std::size_t capacity,
                      cuda::stream_ref stream)
    : _layouts{layouts}, _measuring{false}, _buffer{buffer}, _capacity{capacity}, _stream{stream}
  {
    // About two copies per column: data and mask, or data and offsets.
    _dsts.reserve(2 * layouts.size());
    _srcs.reserve(2 * layouts.size());
    _sizes.reserve(2 * layouts.size());
  }

  [[nodiscard]] std::size_t size() const { return _size; }

  // Whether every layout has been used.
  [[nodiscard]] bool done() const { return _next == _layouts.size(); }

  // Adds the next column. Returns its host view, or an empty view when measuring.
  host_column_view add(cudf::column_view const& col)
  {
    JNI_EXPECTS(_next < _layouts.size(), "Layout does not match the table");
    auto const& layout = _layouts[_next++];
    auto const id      = col.type().id();
    auto const begin   = static_cast<cudf::size_type>(layout.begin);
    auto const rows    = static_cast<cudf::size_type>(layout.rows);

    void const* data = nullptr;
    if (col.head() != nullptr) {
      if (cudf::is_fixed_width(col.type())) {
        auto const width = cudf::size_of(col.type());
        data             = add_data(col.head<uint8_t>() + width * begin, width * rows);
      } else if (id == cudf::type_id::STRING) {
        // The offsets values index the chars from the start of the parent's data.
        data = add_data(col.head<uint8_t>() + layout.first, layout.last - layout.first);
      } else {
        JNI_FAIL("Unexpected data type: " + std::to_string(static_cast<int>(id)));
      }
    }

    auto const mask = layout.null_count > 0 ? add_mask(col.null_mask(), begin, rows) : nullptr;

    std::vector<host_column_view> children;
    children.reserve(col.num_children());
    if (layout.read_range) {
      children.push_back(add_offsets(layout, col.child(0).type(), rows));
      if (id == cudf::type_id::LIST) {
        children.push_back(add(col.child(cudf::lists_column_view::child_column_index)));
      }
    } else {
      std::for_each(col.child_begin(), col.child_end(), [&](cudf::column_view const& child) {
        children.push_back(add(child));
      });
    }

    if (_measuring) { return {}; }
    return host_column_view(col.type(), rows, data, mask, layout.null_count, children);
  }

  // Submits every recorded copy in one batch.
  void flush()
  {
    JNI_CUDA_TRY(memcpy_batch_async(_dsts.data(), _srcs.data(), _sizes.data(), _dsts.size(), _stream));
  }

 private:
  // Reserves `bytes` of the buffer. Returns where they start, or nullptr when measuring.
  uint8_t* reserve(std::size_t bytes)
  {
    auto const start = _size;
    _size += bytes;
    if (_measuring) { return nullptr; }
    JNI_EXPECTS(_size <= _capacity, "buffer overflow");
    return _buffer + start;
  }

  // Records a copy of `bytes` from device memory at `src` to `dst`.
  void record(uint8_t* dst, void const* src, std::size_t bytes)
  {
    if (bytes == 0) { return; }
    _dsts.push_back(dst);
    _srcs.push_back(src);
    _sizes.push_back(bytes);
  }

  // Copies `bytes` from device memory at `src`, padded with zeros to 64 bytes.
  void const* add_data(void const* src, std::size_t bytes)
  {
    auto const padded = pad_size(bytes);
    auto* const dst   = reserve(padded);
    if (_measuring) { return nullptr; }
    std::fill(dst + bytes, dst + padded, uint8_t{0});
    record(dst, src, bytes);
    return dst;
  }

  // Copies bits [begin, begin + rows) of `mask` into a mask that starts at bit 0.
  cudf::bitmask_type const* add_mask(cudf::bitmask_type const* mask,
                                     cudf::size_type begin,
                                     cudf::size_type rows)
  {
    auto const bytes = cudf::bitmask_allocation_size_bytes(rows);
    auto* const dst  = reserve(bytes);
    if (_measuring) { return nullptr; }
    // Copy only the words the rows need: the source may end right after them.
    auto const used = cudf::num_bitmask_words(rows) * sizeof(cudf::bitmask_type);
    std::fill(dst + used, dst + bytes, uint8_t{0});
    auto const* src = mask + cudf::word_index(begin);
    if (cudf::intra_word_index(begin) != 0) {
      _masks.push_back(cudf::copy_bitmask(mask, begin, begin + rows, _stream));
      src = _masks.back().data();
    }
    record(dst, src, used);
    return std::bit_cast<cudf::bitmask_type const*>(dst);
  }

  // Copies the `rows + 1` offsets of a `read_range` column from its first row, rebased so that the
  // first is 0.
  host_column_view add_offsets(column_layout const& layout,
                               cudf::data_type type,
                               cudf::size_type rows)
  {
    auto const count = rows + 1;
    auto const width = cudf::size_of(type);
    void const* src  = static_cast<uint8_t const*>(layout.offsets) + width * layout.begin;
    if (!_measuring && layout.first != 0) {
      if (layout.offsets_int64) {
        _offsets.push_back(
          rebase_offsets(static_cast<int64_t const*>(src), count, layout.first, _stream));
      } else {
        _offsets.push_back(rebase_offsets(static_cast<int32_t const*>(src),
                                          count,
                                          static_cast<int32_t>(layout.first),
                                          _stream));
      }
      src = _offsets.back().data();
    }
    auto const data = add_data(src, width * count);
    if (_measuring) { return {}; }
    return host_column_view(type, count, data, nullptr, 0);
  }

  std::span<column_layout const> _layouts;
  std::size_t _next{};
  bool _measuring;
  uint8_t* _buffer{};
  std::size_t _capacity{};
  std::size_t _size{};
  cuda::stream_ref _stream{cudaStreamLegacy};
  std::vector<void*> _dsts;
  std::vector<void const*> _srcs;
  std::vector<std::size_t> _sizes;
  std::vector<cuda::device_buffer<cudf::bitmask_type>> _masks;
  std::vector<rmm::device_buffer> _offsets;
};

}  // anonymous namespace

std::unique_ptr<host_table_layout> compute_host_table_layout(cudf::table_view const& table,
                                                             cuda::stream_ref stream)
{
  SRJ_FUNC_RANGE();
  auto layout   = std::make_unique<host_table_layout>();
  auto& columns = layout->columns;
  for (auto const& col : table) {
    add_layouts(col, row_source::KNOWN, -1, col.offset(), col.size(), true, columns);
  }
  if (std::any_of(columns.begin(), columns.end(), [](column_layout const& c) {
        return c.read_range || c.count_nulls;
      })) {
    resolve_on_device(columns, stream);
  }
  host_buffer_builder measure{columns};
  for (auto const& col : table) {
    measure.add(col);
  }
  layout->size = measure.size();
  return layout;
}

std::unique_ptr<host_table_view> to_host_table_async(cudf::table_view const& table,
                                                     host_table_layout const& layout,
                                                     uint8_t* buffer,
                                                     std::size_t buffer_size,
                                                     cuda::stream_ref stream)
{
  SRJ_FUNC_RANGE();
  host_buffer_builder builder{layout.columns, buffer, buffer_size, stream};
  std::vector<host_column_view> cols;
  cols.reserve(table.num_columns());
  for (auto const& col : table) {
    cols.push_back(builder.add(col));
  }
  JNI_EXPECTS(builder.done(), "Layout does not match the table");
  // Nothing has been copied into `buffer` yet, so a failure so far leaves no copy pending. Build
  // the host table view before submitting the copies, so that nothing can fail after.
  auto host_table = std::make_unique<host_table_view>(cols);
  // memcpy_batch_async drains the stream on failure before returning, so unwinding to Java (which
  // closes the host buffer) is safe.
  builder.flush();
  return host_table;
}

}  // namespace cudf_spark_jni
