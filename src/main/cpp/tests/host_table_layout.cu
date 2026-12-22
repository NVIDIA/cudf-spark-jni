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

// Checks that copying a table to the host, and computing the layout of a table that needs nothing
// from the device, do not synchronize the stream: the stream is held by a host callback while they
// run, so a synchronization would block until the callback times out. Correctness of the copies is
// covered by HostTableTest.

#include "definitions.hpp"
#include "host_table_layout.hpp"

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_wrapper.hpp>

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/detail/iterator.cuh>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>

#include <cuda/memory_resource>
#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace {

// Holds `stream` in a host callback until released, or for at most 10 seconds.
class stream_gate {
 public:
  explicit stream_gate(cuda::stream_ref stream)
  {
    JNI_CUDA_TRY(cudaLaunchHostFunc(stream.get(), &stream_gate::hold, this));
  }

  void release()
  {
    {
      std::lock_guard<std::mutex> lock{_mutex};
      _released = true;
    }
    _cv.notify_all();
  }

  [[nodiscard]] bool timed_out() const { return _timed_out.load(); }

 private:
  static void hold(void* self)
  {
    auto* gate = static_cast<stream_gate*>(self);
    std::unique_lock<std::mutex> lock{gate->_mutex};
    if (!gate->_cv.wait_for(lock, std::chrono::seconds{10}, [gate] { return gate->_released; })) {
      gate->_timed_out = true;
    }
  }

  std::mutex _mutex;
  std::condition_variable _cv;
  bool _released{};
  std::atomic<bool> _timed_out{};
};

// Temporaries freed through cudaFree would synchronize the device, as no production pool does.
class async_resource_scope {
 public:
  async_resource_scope()
    : _previous{cudf::set_current_device_resource(rmm::mr::cuda_async_memory_resource{})}
  {
  }
  ~async_resource_scope() { cudf::set_current_device_resource(std::move(_previous)); }

 private:
  cuda::mr::any_device_resource _previous;
};

class pinned_host_buffer {
 public:
  explicit pinned_host_buffer(std::size_t size)
  {
    JNI_CUDA_TRY(cudaMallocHost(&_data, std::max<std::size_t>(size, 1)));
  }
  ~pinned_host_buffer() { static_cast<void>(cudaFreeHost(_data)); }
  [[nodiscard]] uint8_t* data() const { return static_cast<uint8_t*>(_data); }

 private:
  void* _data{};
};

struct HostTableLayoutTest : public cudf::test::BaseFixture {};

constexpr cudf::size_type num_rows = 70;

auto validity(int every)
{
  return cudf::detail::make_counting_transform_iterator(0,
                                                        [every](auto i) { return i % every != 0; });
}

}  // namespace

TEST_F(HostTableLayoutTest, CopyDoesNotSynchronize)
{
  async_resource_scope resource;

  auto const values = cudf::detail::make_counting_transform_iterator(0, [](auto i) { return i; });
  cudf::test::fixed_width_column_wrapper<int32_t> ints(values, values + num_rows, validity(5));

  std::vector<std::string> words;
  for (int i = 0; i < num_rows; ++i) {
    words.push_back(std::string(i % 4, 'a' + i % 26));
  }
  cudf::test::strings_column_wrapper strings(words.begin(), words.end(), validity(7));

  // LIST<STRING> whose row i holds i % 3 strings.
  std::vector<int32_t> offsets{0};
  for (int i = 0; i < num_rows; ++i) {
    offsets.push_back(offsets.back() + i % 3);
  }
  std::vector<std::string> list_words(offsets.back());
  for (std::size_t i = 0; i < list_words.size(); ++i) {
    list_words[i] = std::to_string(i);
  }
  cudf::test::strings_column_wrapper list_child(list_words.begin(), list_words.end(), validity(4));
  auto [list_mask, list_nulls] =
    cudf::test::detail::make_null_mask(validity(6), validity(6) + num_rows);
  auto const lists = cudf::make_lists_column(
    num_rows,
    cudf::test::fixed_width_column_wrapper<int32_t>(offsets.begin(), offsets.end()).release(),
    list_child.release(),
    list_nulls,
    std::move(list_mask));

  cudf::test::fixed_width_column_wrapper<int64_t> struct_ints(
    values, values + num_rows, validity(3));
  cudf::test::strings_column_wrapper struct_strings(words.begin(), words.end(), validity(9));
  cudf::test::structs_column_wrapper structs({struct_ints, struct_strings}, validity(8));

  auto const full = cudf::table_view{{ints, strings, lists->view(), structs}};
  // Starts inside a null mask word, so masks are shifted and offsets rebased on the device.
  auto const sliced = cudf::slice(full, {3, 61})[0];
  cudf::get_default_stream().sync();

  rmm::cuda_stream stream{rmm::cuda_stream::flags::non_blocking};
  auto const layout = cudf_spark_jni::compute_host_table_layout(sliced, stream);
  pinned_host_buffer buffer{layout->size};

  stream_gate gate{stream};
  auto const host_table =
    cudf_spark_jni::to_host_table_async(sliced, *layout, buffer.data(), layout->size, stream);
  gate.release();
  stream.synchronize();
  EXPECT_FALSE(gate.timed_out());
  EXPECT_EQ(host_table->num_columns(), 4);
  EXPECT_EQ(host_table->column(0).size(), 58);
}

TEST_F(HostTableLayoutTest, LayoutWithoutDeviceReadsDoesNotSynchronize)
{
  // Fixed-width columns, nullable or not, covering their own rows: nothing to read from the
  // device.
  auto const values = cudf::detail::make_counting_transform_iterator(0, [](auto i) { return i; });
  cudf::test::fixed_width_column_wrapper<int32_t> ints(values, values + num_rows, validity(5));
  cudf::test::fixed_width_column_wrapper<double> doubles(values, values + num_rows);
  auto const table = cudf::table_view{{ints, doubles}};
  cudf::get_default_stream().sync();

  rmm::cuda_stream stream{rmm::cuda_stream::flags::non_blocking};
  stream_gate gate{stream};
  auto const layout = cudf_spark_jni::compute_host_table_layout(table, stream);
  gate.release();
  stream.synchronize();
  EXPECT_FALSE(gate.timed_out());
  // INT32 data, its null mask, and FLOAT64 data, each padded to 64 bytes.
  EXPECT_EQ(layout->size, 320 + 64 + 576);
}
