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

#include <cudf/logger.hpp>
#include <cudf/utilities/default_stream.hpp>

#include <algorithm>
#include <ranges>
#include <vector>

namespace cudf_spark_jni {

namespace {

#if CUDART_VERSION >= 13000
/**
 * @brief Whether the specified stream is the legacy default stream
 *
 * The null stream is the legacy default stream unless per-thread
 * default stream is enabled.
 */
bool is_default_stream(cuda::stream_ref stream)
{
  auto const cstream = stream.get();
  return cstream == cudaStreamLegacy or (cstream == nullptr and not cudf::is_ptds_enabled());
}
#endif  // CUDART_VERSION >= 13000

void drain_stream_on_error(cuda::stream_ref stream) noexcept
{
  auto const sync_status = cudaStreamSynchronize(stream.get());
  // Clear unconditionally, even if synchronizing succeeds: this helper only runs immediately after
  // a failed copy inside this library, which already recorded the error in this library's static
  // libcudart thread-local error slot. Returning cudaError_t directly lets callers in another
  // shared library handle the error without clearing this library's slot, which would poison later
  // calls inside this library.
  static_cast<void>(cudaGetLastError());
  if (sync_status != cudaSuccess) {
    // Guard against first-use logger initialization throwing inside noexcept cleanup.
    try {
      CUDF_LOG_ERROR("Failed to wait for copies after a copy error: %s",
                     cudaGetErrorString(sync_status));
    } catch (...) {
      // Best-effort logging after a copy error; preserve the original copy status.
    }
  }
}

}  // namespace

namespace detail {

void drain_stream_on_unwind(cuda::stream_ref stream) noexcept
{
  auto const sync_status = cudaStreamSynchronize(stream.get());
  if (sync_status != cudaSuccess) {
    // Clear only when synchronizing fails: unlike drain_stream_on_error (which follows a failed
    // copy inside the library), a successful sync here produced no CUDA error, and calling
    // cudaGetLastError() unconditionally could silently discard an unrelated unchecked error in
    // the caller's thread-local CUDA error slot.
    static_cast<void>(cudaGetLastError());
    // Guard against first-use logger initialization throwing inside noexcept cleanup.
    try {
      CUDF_LOG_ERROR("Failed to synchronize stream during exception unwind: %s",
                     cudaGetErrorString(sync_status));
    } catch (...) {
      // Best-effort logging during unwind; never mask the original exception.
    }
  }
}

}  // namespace detail

cudaError_t memcpy_batch_async(void* const* dsts,
                               void const* const* srcs,
                               std::size_t const* sizes,
                               std::size_t count,
                               cuda::stream_ref stream)
{
// Uses cudaMemcpyBatchAsync for CUDA 13.0+ to avoid driver-side locking
// overhead. cudaMemcpyBatchAsync does not support the legacy default stream.
#if CUDART_VERSION >= 13000
  if (!is_default_stream(stream)) {
    // An empty batch must return early: CUDA 13 rejects count == 0 with
    // cudaErrorInvalidValue (violating the numAttrs <= count requirement), and
    // callers expect a no-op, not an error.
    if (count == 0) { return cudaSuccess; }
    constexpr std::size_t prefer_overlap_threshold = 128 * 1024;

    // Filter out invalid copies (nullptr dst/src or size==0);
    // cudaMemcpyBatchAsync does not support these inputs
    auto is_invalid = [&](auto i) {
      return dsts[i] == nullptr || srcs[i] == nullptr || sizes[i] == 0;
    };
    std::vector<void*> valid_dsts;
    std::vector<void const*> valid_srcs;
    std::vector<std::size_t> valid_sizes;

    if (std::ranges::any_of(std::ranges::views::iota(std::size_t{0}, count), is_invalid)) {
      valid_dsts.reserve(count);
      valid_srcs.reserve(count);
      valid_sizes.reserve(count);
      for (std::size_t i = 0; i < count; ++i) {
        if (dsts[i] != nullptr && srcs[i] != nullptr && sizes[i] != 0) {
          valid_dsts.push_back(dsts[i]);
          valid_srcs.push_back(srcs[i]);
          valid_sizes.push_back(sizes[i]);
        }
      }
      if (valid_dsts.empty()) { return cudaSuccess; }
      dsts  = valid_dsts.data();
      srcs  = valid_srcs.data();
      sizes = valid_sizes.data();
      count = valid_dsts.size();
    }

    unsigned int const flags =
      std::any_of(sizes, sizes + count, [&](auto size) { return size > prefer_overlap_threshold; })
        ? cudaMemcpyFlagDefault
        : cudaMemcpyFlagPreferOverlapWithCompute;
    cudaMemcpyAttributes attrs = {.srcAccessOrder = cudaMemcpySrcAccessOrderStream, .flags = flags};
    std::size_t attrs_idx      = 0;
    auto const status =
      cudaMemcpyBatchAsync(dsts, srcs, sizes, count, &attrs, &attrs_idx, 1, stream.get());
    if (status != cudaSuccess) {
      // A failed batch submission can leave earlier copies of this batch pending while
      // the caller unwinds and frees the buffers; drain so no deferred access lands on
      // freed memory. (Vendoring delta: cudf upstream returns the status without this drain.)
      drain_stream_on_error(stream);
    }
    return status;
  }
#endif  // CUDART_VERSION >= 13000
  for (std::size_t i = 0; i < count; ++i) {
    cudaError_t status =
      cudaMemcpyAsync(dsts[i], srcs[i], sizes[i], cudaMemcpyDefault, stream.get());
    if (status != cudaSuccess) {
      // Earlier copies of this loop are still pending; drain so they cannot
      // access buffers the caller frees while unwinding.
      drain_stream_on_error(stream);
      return status;
    }
  }
  return cudaSuccess;
}

cudaError_t memcpy_async(void* dst, void const* src, size_t count, cuda::stream_ref stream)
{
  if (count == 0) { return cudaSuccess; }

  // Use batch API with size 1 to prefer cudaMemcpyBatchAsync over
  // cudaMemcpyAsync. The batched API is more efficient.
  return memcpy_batch_async(&dst, &src, &count, 1, stream);
}

}  // namespace cudf_spark_jni
