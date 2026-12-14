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

// Tests for `cudf_spark_jni::memcpy_batch_async`, `memcpy_async`, and
// `sync_on_throw`: batched D2D copies, sizes spanning the 128 KiB size
// boundary, zero-count no-ops, invalid-entry filtering, raw cudaError_t error
// propagation and failure-path draining on the legacy default-stream fallback
// path, host-destination synchronization, exception-only stream draining, and
// primary-exception preservation when unwind draining fails.

#include "cuda_memcpy.hpp"

#include <cudf_test/base_fixture.hpp>

#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/error.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstring>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>

using cudf_spark_jni::memcpy_async;
using cudf_spark_jni::memcpy_batch_async;
using cudf_spark_jni::sync_on_throw;

namespace {

// Aligned 4 KiB blocks make it easy to confirm each copy landed in the right
// destination slice.
constexpr std::size_t kBlock = 4096;

struct callback_gate {
  std::mutex mu;
  std::condition_variable cv;
  bool release{false};
  bool work_exited{false};
  std::atomic<bool> timed_out{false};
  std::atomic<bool> done{false};
};

struct stream_drain_cleanup {
  cuda::stream_ref stream;

  ~stream_drain_cleanup() noexcept { static_cast<void>(cudaStreamSynchronize(stream.get())); }
};

struct watchdog_cleanup {
  callback_gate& gate;
  cuda::stream_ref stream;
  std::thread watchdog;

  ~watchdog_cleanup() noexcept
  {
    {
      std::lock_guard<std::mutex> lock{gate.mu};
      gate.work_exited = true;
      gate.release     = true;
    }
    gate.cv.notify_all();
    if (watchdog.joinable()) { watchdog.join(); }
    static_cast<void>(cudaStreamSynchronize(stream.get()));
  }
};

cudaError_t launch_gated_host_callback(cuda::stream_ref stream_ref, callback_gate& gate)
{
  return cudaLaunchHostFunc(
    stream_ref.get(),
    [](void* arg) {
      auto* gate_ptr = static_cast<callback_gate*>(arg);
      {
        std::unique_lock<std::mutex> lock{gate_ptr->mu};
        gate_ptr->cv.wait(lock, [gate_ptr] { return gate_ptr->release; });
      }
      gate_ptr->done.store(true, std::memory_order_release);
    },
    &gate);
}

std::thread start_gate_watchdog(callback_gate& gate)
{
  return std::thread{[&gate] {
    std::unique_lock<std::mutex> lock{gate.mu};
    gate.cv.wait_for(
      lock, std::chrono::seconds(5), [&gate] { return gate.work_exited || gate.release; });
    if (!gate.work_exited) {
      gate.timed_out.store(true, std::memory_order_release);
      gate.release = true;
      lock.unlock();
      gate.cv.notify_all();
    }
  }};
}

struct CudaMemcpyTests : public cudf::test::BaseFixture {};

}  // namespace

TEST_F(CudaMemcpyTests, BatchD2DCopiesMultipleBuffers)
{
  auto const stream = cudf::get_default_stream();

  std::vector<std::vector<char>> src_patterns;
  src_patterns.emplace_back(3 * kBlock, 'a');
  src_patterns.emplace_back(1 * kBlock, 'b');
  src_patterns.emplace_back(7 * kBlock, 'c');
  src_patterns.emplace_back(2 * kBlock, 'd');
  auto const total =
    std::accumulate(src_patterns.begin(),
                    src_patterns.end(),
                    std::size_t{0},
                    [](std::size_t sum, auto const& pattern) { return sum + pattern.size(); });

  std::vector<char> src_host(total);
  std::vector<char> dst_host(total, '\0');
  std::vector<std::size_t> offsets;
  offsets.reserve(src_patterns.size() + 1);
  std::size_t offset = 0;
  for (auto const& pattern : src_patterns) {
    std::memcpy(src_host.data() + offset, pattern.data(), pattern.size());
    offsets.push_back(offset);
    offset += pattern.size();
  }
  offsets.push_back(total);

  rmm::device_buffer src(src_host.data(), total, stream);
  rmm::device_buffer dst(total, stream);
  auto* src_base = static_cast<char*>(src.data());
  auto* dst_base = static_cast<char*>(dst.data());

  std::vector<void*> dsts;
  std::vector<void const*> srcs;
  std::vector<std::size_t> sizes;
  for (std::size_t i = 0; i < src_patterns.size(); ++i) {
    dsts.push_back(dst_base + offsets[i]);
    srcs.push_back(src_base + offsets[i]);
    sizes.push_back(src_patterns[i].size());
  }

  ASSERT_EQ(memcpy_batch_async(dsts.data(), srcs.data(), sizes.data(), dsts.size(), stream),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(dst_host.data(), dst_base, total, cudaMemcpyDefault), cudaSuccess);

  for (std::size_t i = 0; i < src_patterns.size(); ++i) {
    EXPECT_EQ(std::vector<char>(dst_host.begin() + offsets[i],
                                dst_host.begin() + offsets[i] + src_patterns[i].size()),
              src_patterns[i])
      << "copy " << i << " landed at the wrong offset";
  }
}

TEST_F(CudaMemcpyTests, SmallCopyBatchSizeBoundary)
{
  auto const stream = cudf::get_default_stream();

  // Exercises batch copies at and below the 128 KiB size boundary.
  std::vector<std::size_t> const sizes = {kBlock, 128 * 1024 - kBlock, 128 * 1024};
  auto const total = std::accumulate(sizes.begin(), sizes.end(), std::size_t{0});

  std::vector<char> src_host(total);
  std::iota(src_host.begin(), src_host.end(), 0);
  std::vector<char> dst_host(total, '\0');

  rmm::device_buffer src(src_host.data(), total, stream);
  rmm::device_buffer dst(total, stream);
  auto* src_base = static_cast<char*>(src.data());
  auto* dst_base = static_cast<char*>(dst.data());

  std::vector<void*> dsts;
  std::vector<void const*> srcs;
  std::size_t offset = 0;
  for (auto const size : sizes) {
    dsts.push_back(dst_base + offset);
    srcs.push_back(src_base + offset);
    offset += size;
  }

  ASSERT_EQ(memcpy_batch_async(dsts.data(), srcs.data(), sizes.data(), sizes.size(), stream),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(dst_host.data(), dst_base, total, cudaMemcpyDefault), cudaSuccess);
  EXPECT_EQ(dst_host, src_host);
}

TEST_F(CudaMemcpyTests, MixedCopyBatchSizeBoundary)
{
  auto const stream = cudf::get_default_stream();

  // Exercises a mixed-size batch spanning the 128 KiB size boundary.
  std::vector<std::size_t> const sizes = {kBlock, 128 * 1024 + 1};
  auto const total = std::accumulate(sizes.begin(), sizes.end(), std::size_t{0});

  std::vector<char> src_host(total);
  std::iota(src_host.begin(), src_host.end(), 0);
  std::vector<char> dst_host(total, '\0');

  rmm::device_buffer src(src_host.data(), total, stream);
  rmm::device_buffer dst(total, stream);
  auto* src_base = static_cast<char*>(src.data());
  auto* dst_base = static_cast<char*>(dst.data());

  std::vector<void*> dsts;
  std::vector<void const*> srcs;
  std::size_t offset = 0;
  for (auto const size : sizes) {
    dsts.push_back(dst_base + offset);
    srcs.push_back(src_base + offset);
    offset += size;
  }

  ASSERT_EQ(memcpy_batch_async(dsts.data(), srcs.data(), sizes.data(), sizes.size(), stream),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(dst_host.data(), dst_base, total, cudaMemcpyDefault), cudaSuccess);
  EXPECT_EQ(dst_host, src_host);
}

TEST_F(CudaMemcpyTests, BatchFallbackLoopCopiesOnLegacyStream)
{
  // The CUDA 13 batch path is skipped on the legacy default stream, exercising
  // the per-copy cudaMemcpyAsync fallback loop for data integrity.
  auto const stream = cuda::stream_ref{cudaStreamLegacy};

  std::vector<std::size_t> const sizes = {kBlock, 3 * kBlock, 2 * kBlock};
  auto const total = std::accumulate(sizes.begin(), sizes.end(), std::size_t{0});

  std::vector<char> src_host(total);
  std::iota(src_host.begin(), src_host.end(), 0);
  std::vector<char> dst_host(total, '\0');

  rmm::device_buffer src(src_host.data(), total, stream);
  rmm::device_buffer dst(total, stream);
  auto* src_base = static_cast<char*>(src.data());
  auto* dst_base = static_cast<char*>(dst.data());

  std::vector<void*> dsts;
  std::vector<void const*> srcs;
  std::size_t offset = 0;
  for (auto const size : sizes) {
    dsts.push_back(dst_base + offset);
    srcs.push_back(src_base + offset);
    offset += size;
  }

  ASSERT_EQ(memcpy_batch_async(dsts.data(), srcs.data(), sizes.data(), sizes.size(), stream),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(dst_host.data(), dst_base, total, cudaMemcpyDefault), cudaSuccess);
  EXPECT_EQ(dst_host, src_host);
}

TEST_F(CudaMemcpyTests, BatchZeroCountIsNoOp)
{
  auto const stream = cudf::get_default_stream();
  void* bogus_dst   = reinterpret_cast<void*>(0xdeadbeef);
  EXPECT_EQ(memcpy_batch_async(&bogus_dst, &bogus_dst, nullptr, 0, stream), cudaSuccess);
}

TEST_F(CudaMemcpyTests, BatchAllInvalidEntriesCopiesNothing)
{
#if CUDART_VERSION < 13000
  GTEST_SKIP() << "batch filtering requires CUDA 13+; the fallback loop rejects invalid entries";
#else
  if (cudf::get_default_stream().get() == nullptr and not cudf::is_ptds_enabled()) {
    GTEST_SKIP()
      << "batch filtering requires a non-legacy stream; the fallback loop rejects invalid entries";
  }
#endif
  auto const stream = cudf::get_default_stream();

  rmm::device_buffer dst(2 * kBlock, stream);
  // Sentinel-fill: the test asserts the batch left the buffer untouched, so any
  // stray write (including RMM pool reuse handing back dirty memory) fails
  // loudly instead of passing by luck.
  CUDF_CUDA_TRY(cudaMemsetAsync(dst.data(), 0x5A, dst.size(), stream.get()));
  std::vector<char> dst_host(2 * kBlock, '\x5A');

  // Every entry is invalid: one with a null destination, one with a null
  // source, one with size 0.
  auto* dst_mid = static_cast<char*>(dst.data()) + kBlock;
  std::vector<void*> dsts{nullptr, dst.data(), dst_mid};
  std::vector<void const*> srcs{dst.data(), nullptr, dst_mid};
  std::vector<std::size_t> sizes{kBlock, kBlock, 0};

  EXPECT_EQ(memcpy_batch_async(dsts.data(), srcs.data(), sizes.data(), dsts.size(), stream),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(dst_host.data(), dst.data(), dst_host.size(), cudaMemcpyDefault),
            cudaSuccess);
  EXPECT_EQ(dst_host, std::vector<char>(dst_host.size(), '\x5A'));
}

TEST_F(CudaMemcpyTests, BatchFiltersInvalidEntries)
{
#if CUDART_VERSION < 13000
  GTEST_SKIP() << "batch filtering requires CUDA 13+; the fallback loop rejects invalid entries";
#else
  if (cudf::get_default_stream().get() == nullptr and not cudf::is_ptds_enabled()) {
    GTEST_SKIP()
      << "batch filtering requires a non-legacy stream; the fallback loop rejects invalid entries";
  }
#endif
  auto const stream = cudf::get_default_stream();

  std::vector<char> src_host(3 * kBlock, 'x');

  rmm::device_buffer src(src_host.data(), src_host.size(), stream);
  std::vector<char> dst_host(3 * kBlock, '\x5A');
  rmm::device_buffer dst(dst_host.size(), stream);
  // Sentinel-fill so the skipped middle slice proves the batch skipped it
  // rather than the allocation happening to be zero.
  CUDF_CUDA_TRY(cudaMemsetAsync(dst.data(), 0x5A, dst.size(), stream.get()));
  auto* dst_base = static_cast<char*>(dst.data());

  // The middle entry is invalid and must be skipped; the surrounding valid
  // copies still run.
  std::vector<void*> dsts{dst_base, nullptr, dst_base + 2 * kBlock};
  std::vector<void const*> srcs{
    src.data(), dst_base + kBlock, static_cast<char const*>(src.data()) + 2 * kBlock};
  std::vector<std::size_t> sizes{kBlock, kBlock, kBlock};

  ASSERT_EQ(memcpy_batch_async(dsts.data(), srcs.data(), sizes.data(), dsts.size(), stream),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(dst_host.data(), dst_base, dst_host.size(), cudaMemcpyDefault), cudaSuccess);
  EXPECT_EQ(std::vector<char>(dst_host.begin(), dst_host.begin() + kBlock),
            std::vector<char>(kBlock, 'x'));
  EXPECT_EQ(std::vector<char>(dst_host.begin() + kBlock, dst_host.begin() + 2 * kBlock),
            std::vector<char>(kBlock, '\x5A'));
  EXPECT_EQ(std::vector<char>(dst_host.begin() + 2 * kBlock, dst_host.end()),
            std::vector<char>(kBlock, 'x'));
}

TEST_F(CudaMemcpyTests, SingleBufferMemcpyAsync)
{
  auto const stream = cudf::get_default_stream();

  std::vector<char> src_host(kBlock + 123, 'z');
  std::vector<char> dst_host(src_host.size(), '\0');

  rmm::device_buffer src(src_host.data(), src_host.size(), stream);
  rmm::device_buffer dst(dst_host.size(), stream);

  ASSERT_EQ(memcpy_async(dst.data(), src.data(), src_host.size(), stream), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(dst_host.data(), dst.data(), dst_host.size(), cudaMemcpyDefault),
            cudaSuccess);
  EXPECT_EQ(dst_host, src_host);
}

TEST_F(CudaMemcpyTests, SingleBufferZeroCountIsNoOp)
{
  auto const stream = cudf::get_default_stream();
  rmm::device_buffer dst(kBlock, stream);
  void* bogus_src = reinterpret_cast<void*>(0xdeadbeef);
  EXPECT_EQ(memcpy_async(dst.data(), bogus_src, 0, stream), cudaSuccess);
}

TEST_F(CudaMemcpyTests, BatchErrorPropagatesAsRawErrorCode)
{
  // The batch path filters null entries (and an unmapped pointer wedges the
  // CUDA 13 driver in every API), so the raw-error contract is exercised on the
  // documented default-stream fallback path: the per-copy cudaMemcpyAsync loop
  // surfaces a null source as a raw cudaError_t, not a C++ exception; callers
  // wrap this function in CUDF_CUDA_TRY themselves.
  auto const stream = cuda::stream_ref{cudaStreamLegacy};
  rmm::device_buffer dst(kBlock, stream);
  std::vector<void*> dsts{dst.data()};
  std::vector<void const*> srcs{nullptr};
  std::vector<std::size_t> sizes{kBlock};
  auto const status = memcpy_batch_async(dsts.data(), srcs.data(), sizes.data(), 1, stream);
  EXPECT_EQ(status, cudaErrorInvalidValue);

  // The fallback path fails atomically — nothing is enqueued — so the stream is idle;
  // the batch-path failure drain (Fix C) is separate and exercised by inspection only in
  // this suite.
  EXPECT_EQ(cudaStreamQuery(stream.get()), cudaSuccess);

  // A failed async copy leaves the error state sticky; clear it so later tests are unaffected.
  static_cast<void>(cudaGetLastError());
}

TEST_F(CudaMemcpyTests, FallbackErrorDrainsEarlierPendingCopy)
{
  // The fallback loop's drain matters only when an earlier copy was enqueued before the
  // failing one: a valid device-to-device entry followed by a null-source entry. The drain
  // must complete the first copy before returning the error, or the caller freeing the
  // destination while unwinding would race the pending write. Device-resident source + a
  // large copy keep the first copy pending at error time (a pageable legacy-stream copy
  // completes synchronously and would mask a missing drain), and the cudaStreamQuery right
  // after the error is the direct assertion that the drain ran.
#if CUDART_VERSION >= 13000
  // On CUDA 13+ the batch path filters the null source out and succeeds, so the fallback
  // loop is only reachable on a legacy default stream.
  if (cudf::get_default_stream().get() != nullptr and cudf::is_ptds_enabled()) {
    GTEST_SKIP() << "fallback loop unreachable on CUDA 13+ with a non-legacy stream";
  }
#endif
  auto const stream            = cuda::stream_ref{cudaStreamLegacy};
  constexpr std::size_t kLarge = 64u * 1024u * 1024u;
  rmm::device_buffer dst(2 * kLarge, stream);
  rmm::device_buffer src(kLarge, stream);
  CUDF_CUDA_TRY(cudaMemsetAsync(dst.data(), 0, dst.size(), stream.get()));
  // Prepare host staging, readback, and descriptor buffers before enqueue so no throwing
  // allocation sits between async submission and stream drain.
  std::vector<char> src_host(kLarge, 'b');
  std::vector<char> dst_host(2 * kLarge, '\0');
  std::vector<void*> dsts{dst.data(), dst.data()};
  std::vector<void const*> srcs{src.data(), nullptr};
  std::vector<std::size_t> sizes{kLarge, kLarge};
  stream_drain_cleanup const drain_cleanup{stream};
  // Fill the device source asynchronously on the same stream so the bytes are resident
  // before the copies below are ordered after it.
  ASSERT_EQ(cudaMemcpyAsync(src.data(), src_host.data(), kLarge, cudaMemcpyDefault, stream.get()),
            cudaSuccess);

  ASSERT_EQ(cudaMemcpy(dst_host.data(), dst.data(), dst_host.size(), cudaMemcpyDefault),
            cudaSuccess);
  EXPECT_EQ(dst_host[0], '\0');

  auto const status = memcpy_batch_async(dsts.data(), srcs.data(), sizes.data(), 2, stream);
  EXPECT_EQ(status, cudaErrorInvalidValue);

  // Direct drain assertion: the fallback loop synchronized the stream before returning the
  // error, so the first copy's pending write has completed.
  EXPECT_EQ(cudaStreamQuery(stream.get()), cudaSuccess);

  // The first copy's bytes are observable without any further synchronization.
  ASSERT_EQ(cudaMemcpy(dst_host.data(), dst.data(), dst_host.size(), cudaMemcpyDefault),
            cudaSuccess);
  EXPECT_EQ(dst_host[0], 'b');
  EXPECT_EQ(dst_host[kLarge], '\0');

  // A failed async copy leaves the error state sticky; clear it so later tests are unaffected.
  static_cast<void>(cudaGetLastError());
}

TEST_F(CudaMemcpyTests, SingleBufferHostDestinationIsNotDeferred)
{
  // memcpy_async into a plain pageable host destination: the copy must complete and leave
  // the stream idle, so syncing before freeing the destination is sufficient for safe
  // destruction. The success path routes through cudaMemcpyBatchAsync, which may still
  // defer the write under the hood — the sync (not enqueue-time semantics) is what makes
  // freeing safe here; memcheck under compute-sanitizer guards this contract.
  auto const stream = cudf::get_default_stream();

  std::vector<char> src_host(kBlock + 123, 'q');
  rmm::device_buffer src(src_host.data(), src_host.size(), stream);

  {
    std::vector<char> dst_host(src_host.size(), '\0');
    ASSERT_EQ(memcpy_async(dst_host.data(), src.data(), src_host.size(), stream), cudaSuccess);
    // The sync is what makes the free below safe regardless of any internal deferral.
    stream.sync();
    EXPECT_EQ(dst_host, src_host);
  }
  // The stream is idle; nothing may write into the freed destination after this point.
  EXPECT_EQ(cudaStreamQuery(stream.get()), cudaSuccess);
}

TEST_F(CudaMemcpyTests, SyncOnThrowDrainsOnException)
{
  rmm::cuda_stream stream;
  auto const stream_ref = cuda::stream_ref{stream.value()};
  std::atomic<bool> done{false};
  stream_drain_cleanup const drain_cleanup{stream_ref};
  ASSERT_EQ(cudaLaunchHostFunc(
              stream_ref.get(),
              [](void* arg) {
                std::this_thread::sleep_for(std::chrono::milliseconds(30));
                static_cast<std::atomic<bool>*>(arg)->store(true, std::memory_order_release);
              },
              &done),
            cudaSuccess);

  bool caught = false;
  try {
    sync_on_throw(stream_ref, [] { throw std::runtime_error("test unwind"); });
  } catch (std::runtime_error const&) {
    caught = true;
    EXPECT_TRUE(done.load(std::memory_order_acquire));
  }
  EXPECT_TRUE(caught);
  EXPECT_EQ(cudaStreamQuery(stream_ref.get()), cudaSuccess);
}

TEST_F(CudaMemcpyTests, SyncOnThrowIsNoOpOnNormalExit)
{
  rmm::cuda_stream stream;
  auto const stream_ref = cuda::stream_ref{stream.value()};
  callback_gate gate;
  // Arm release/drain cleanup before enqueuing so thread-creation failure leaves nothing queued
  // and any exit after enqueue drains before `gate` is destroyed.
  watchdog_cleanup cleanup{gate, stream_ref, start_gate_watchdog(gate)};
  ASSERT_EQ(launch_gated_host_callback(stream_ref, gate), cudaSuccess);

  bool ran = false;
  sync_on_throw(stream_ref, [&] { ran = true; });
  {
    std::lock_guard<std::mutex> lock{gate.mu};
    gate.work_exited = true;
  }
  gate.cv.notify_all();

  EXPECT_TRUE(ran);
  EXPECT_FALSE(gate.timed_out.load(std::memory_order_acquire));
  EXPECT_FALSE(gate.done.load(std::memory_order_acquire));

  {
    std::lock_guard<std::mutex> lock{gate.mu};
    gate.release = true;
  }
  gate.cv.notify_all();
  cleanup.watchdog.join();
  stream.synchronize();
  EXPECT_TRUE(gate.done.load(std::memory_order_acquire));
}

TEST_F(CudaMemcpyTests, SyncOnThrowForwardsReturnValue)
{
  rmm::cuda_stream stream;
  auto const stream_ref = cuda::stream_ref{stream.value()};

  auto const value = sync_on_throw(stream_ref, [] { return 42; });
  EXPECT_EQ(value, 42);

  auto ptr = sync_on_throw(stream_ref, [] { return std::make_unique<int>(7); });
  ASSERT_NE(ptr, nullptr);
  EXPECT_EQ(*ptr, 7);

  int target = 11;
  int& ref   = sync_on_throw(stream_ref, [ptr = &target]() -> int& { return *ptr; });
  EXPECT_EQ(&ref, &target);
  ref = 99;
  EXPECT_EQ(target, 99);
}

TEST_F(CudaMemcpyTests, SyncOnThrowPreservesPrimaryExceptionWhenDrainFails)
{
  rmm::cuda_stream stream;
  auto const stream_ref = cuda::stream_ref{stream.value()};

  struct capture_cleanup {
    cuda::stream_ref stream;
    bool active{false};

    ~capture_cleanup() noexcept
    {
      if (active) {
        cudaGraph_t graph = nullptr;
        static_cast<void>(cudaStreamEndCapture(stream.get(), &graph));
        if (graph != nullptr) { static_cast<void>(cudaGraphDestroy(graph)); }
        static_cast<void>(cudaGetLastError());
      }
    }
  } cleanup{stream_ref, false};

  ASSERT_EQ(cudaStreamBeginCapture(stream_ref.get(), cudaStreamCaptureModeThreadLocal),
            cudaSuccess);
  cleanup.active = true;

  // Synchronizing a capturing stream fails and invalidates capture without poisoning the CUDA
  // context. sync_on_throw must swallow the drain error and propagate the primary exception.
  bool caught_primary = false;
  try {
    sync_on_throw(stream_ref, [] { throw std::runtime_error("primary unwind error"); });
  } catch (std::runtime_error const& e) {
    caught_primary = std::string_view{e.what()} == "primary unwind error";
  }
  EXPECT_TRUE(caught_primary);

  cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
  ASSERT_EQ(cudaStreamIsCapturing(stream_ref.get(), &capture_status), cudaSuccess);
  EXPECT_EQ(capture_status, cudaStreamCaptureStatusInvalidated);

  cudaGraph_t graph     = nullptr;
  auto const end_status = cudaStreamEndCapture(stream_ref.get(), &graph);
  cleanup.active        = false;
  EXPECT_NE(end_status, cudaSuccess);
  EXPECT_EQ(graph, nullptr);
  if (graph != nullptr) { static_cast<void>(cudaGraphDestroy(graph)); }
  static_cast<void>(cudaGetLastError());

  ASSERT_EQ(cudaStreamSynchronize(stream_ref.get()), cudaSuccess);
}
