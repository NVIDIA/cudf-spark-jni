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

#include <cudf/logger.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/error.hpp>

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <exception>

namespace spark_rapids_jni {

/**
 * @brief Wrapper around cudaMemcpyBatchAsync
 *
 * Uses `cudaMemcpyBatchAsync` on CUDA 13.0+ with
 * `cudaMemcpySrcAccessOrderStream`, which defers reading the source buffers
 * until the stream reaches each copy. The source buffers must therefore remain
 * valid until the stream has executed the copies; for device memory this is
 * naturally satisfied, but for host memory the caller must ensure the source is
 * not freed before the stream is synchronized.
 *
 * A batch uses `cudaMemcpyFlagPreferOverlapWithCompute` when every copy is 128
 * KiB or less. If any copy is larger, the batch uses `cudaMemcpyFlagDefault`.
 *
 * Entries with a null destination or source, or a zero size, are filtered out
 * and skipped; if every entry is invalid the call is a no-op. The fallback path
 * (see the note below) does not filter; a null source or destination there
 * surfaces as the raw error from the corresponding `cudaMemcpyAsync` call.
 *
 * On failure both paths make a best-effort drain of the stream before returning:
 * a successful same-stream wait covers all work already submitted to that
 * stream, but a failed or unsupported sync (e.g. on an invalid or capturing
 * stream) is not a completion certificate. Any sticky CUDA error (from the
 * failed copy or a failed drain) is cleared with `cudaGetLastError()`, a drain
 * failure is logged via `CUDF_LOG_ERROR`, and the original submission status is
 * still returned. The failure-path drains are this project's addition and
 * diverge from the cudf upstream wrapper on the failure path.
 *
 * @param dsts Host pointer to a list of destination pointers.
 * @param srcs Host pointer to a list of source pointers.
 * @param sizes Host pointer to a list of sizes.
 * @param count Size of dsts, srcs, sizes arrays
 * @param stream CUDA stream on which copies are enqueued
 *
 * @note if \p stream is the default stream, this function will fallback to
 * `cudaMemcpyAsync` for each copy. The fallback is also used on CUDA releases
 * before 13.0.
 */
[[nodiscard]] cudaError_t memcpy_batch_async(void* const* dsts,
                                             void const* const* srcs,
                                             std::size_t const* sizes,
                                             std::size_t count,
                                             cuda::stream_ref stream);

/**
 * @brief Asynchronously copies a single buffer, wrapping `memcpy_batch_async`.
 *
 * Carries the same source-lifetime requirement as `memcpy_batch_async`: the
 * source buffer must remain valid until the stream has executed the copy.
 *
 * Use this function for device-to-device copies or when a raw `void*` interface
 * is required. The copy direction is inferred from the pointer types
 * (`cudaMemcpyDefault`).
 *
 * @param dst Destination memory address
 * @param src Source memory address
 * @param count Size in bytes to copy
 * @param stream CUDA stream on which the copy is enqueued
 * @return cudaError_t CUDA error code
 */
[[nodiscard]] cudaError_t memcpy_async(void* dst,
                                       void const* src,
                                       size_t count,
                                       cuda::stream_ref stream);

/**
 * @brief RAII guard that synchronizes a CUDA stream if the enclosing scope exits via an exception.
 *
 * @par Where to construct
 * Construct this guard in the same scope as any host buffer (pinned or pageable) whose address may
 * be enqueued into an H2D or D2H copy (`memcpy_async` / `memcpy_batch_async`) on @p stream,
 * whenever throwing operations (such as allocations, stream forks/joins, or kernel launches) can
 * run between submitting the copy and synchronizing @p stream. Do not construct this guard when
 * `stream.sync()` runs immediately after the copy with no throwing work in between, because
 * `memcpy_batch_async` already drains @p stream internally before returning an error.
 *
 * @par Declaration-order invariant
 * Declare the guard immediately *after* the host buffers it protects (and before enqueuing the
 * copy). Because C++ destroys local objects in reverse declaration order, the guard's destructor
 * drains @p stream during stack unwinding before those host buffers are destroyed.
 *
 * @par Exception-only drain semantics
 * Normal scope exit is a zero-cost no-op (no manual disarm is required), so the guard works for
 * both synchronous and asynchronous functions. Only when an active exception unwinds the scope
 * (`std::uncaught_exceptions()` increased since construction) does the destructor call
 * `cudaStreamSynchronize`. The destructor does not catch or swallow the active exception, so it
 * continues propagating out of the scope unchanged. If synchronization itself fails, the secondary
 * CUDA error is cleared with `cudaGetLastError()` and logged via `CUDF_LOG_ERROR` without throwing
 * (throwing during stack unwinding would call `std::terminate()`).
 *
 * @par Example
 * Keeping the guard separate lets a single instance protect multiple local staging buffers and
 * caller-owned host buffers on the same stream without wrapping each buffer individually:
 * @code{.cpp}
 * {
 *   auto staging_a = std::vector<char>(size_a);
 *   auto staging_b = std::vector<char>(size_b);
 *   // No-op on normal exit; on exception, drains pending copies of `staging_a`, `staging_b`, and
 *   // caller-owned `host_dst` before cleanup.
 *   spark_rapids_jni::stream_sync_on_exception const sync_guard{stream};
 *   fill(staging_a);
 *   fill(staging_b);
 *   CUDF_CUDA_TRY(spark_rapids_jni::memcpy_async(d_buf_a, staging_a.data(), size_a, stream));
 *   CUDF_CUDA_TRY(spark_rapids_jni::memcpy_async(d_buf_b, staging_b.data(), size_b, stream));
 *   CUDF_CUDA_TRY(spark_rapids_jni::memcpy_async(host_dst, d_out, out_size, stream));
 *   do_throwing_work(d_buf_a, d_buf_b, stream);
 *   stream.sync();  // normal-path sync; sync_guard is a no-op on normal exit
 * }
 * @endcode
 */
class stream_sync_on_exception {
 public:
  explicit stream_sync_on_exception(cuda::stream_ref stream) noexcept : stream_{stream} {}

  stream_sync_on_exception(stream_sync_on_exception const&)            = delete;
  stream_sync_on_exception& operator=(stream_sync_on_exception const&) = delete;
  stream_sync_on_exception(stream_sync_on_exception&&)                 = delete;
  stream_sync_on_exception& operator=(stream_sync_on_exception&&)      = delete;

  ~stream_sync_on_exception() noexcept
  {
    if (std::uncaught_exceptions() > uncaught_) {
      auto const status = cudaStreamSynchronize(stream_.get());
      if (status != cudaSuccess) {
        // Clear only when synchronizing fails: unlike drain_stream_on_error (which follows a failed
        // copy inside the library), a successful sync here produced no CUDA error, and calling
        // cudaGetLastError() unconditionally could silently discard an unrelated unchecked error in
        // the caller's thread-local CUDA error slot.
        static_cast<void>(cudaGetLastError());
        try {
          CUDF_LOG_ERROR("Failed to synchronize stream during exception unwind: %s",
                         cudaGetErrorString(status));
        } catch (...) {
        }
      }
    }
  }

 private:
  cuda::stream_ref stream_;
  int uncaught_{std::uncaught_exceptions()};
};

}  // namespace spark_rapids_jni
