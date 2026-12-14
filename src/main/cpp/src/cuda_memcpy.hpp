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

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <concepts>
#include <cstddef>
#include <utility>

namespace cudf_spark_jni {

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

namespace detail {

/**
 * @brief Synchronizes `stream` during exception unwind, logging any failure without throwing.
 *
 * Kept out of line so callers including `cuda_memcpy.hpp` do not pull in `<cudf/logger.hpp>`.
 */
void drain_stream_on_unwind(cuda::stream_ref stream) noexcept;

}  // namespace detail

/**
 * @brief Runs `work()` and synchronizes `stream` if it exits via an exception.
 *
 * On normal return this performs no synchronization and forwards `work()`'s return value (if any).
 * If `work()` throws, `stream` is synchronized before the exception propagates so deferred
 * asynchronous copies reading or writing host buffers finish before stack unwinding destroys those
 * buffers. On a failed synchronization, the sticky CUDA error is cleared and logged via
 * `CUDF_LOG_ERROR` without masking the original exception.
 *
 * All host buffers accessed asynchronously on `stream` must be declared before calling
 * `sync_on_throw`, because objects declared inside `work` are destroyed before the catch block
 * drains `stream`.
 *
 * @tparam Work Invocable type executed inside the guarded region
 * @param stream CUDA stream to synchronize if `work` throws
 * @param work Callable performing asynchronous stream work
 * @return The result of invoking `work()`, if non-void
 */
template <std::invocable Work>
decltype(auto) sync_on_throw(cuda::stream_ref stream, Work&& work)
{
  try {
    return std::forward<Work>(work)();
  } catch (...) {
    detail::drain_stream_on_unwind(stream);
    throw;
  }
}

}  // namespace cudf_spark_jni
