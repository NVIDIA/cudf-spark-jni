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

#include "host_buffer_copy.hpp"

#include <cstdint>
#include <cstring>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace cudf_spark_jni {
namespace {

#if defined(__x86_64__)
// Stream only complete, aligned cache lines to limit cache pollution and avoid fetching
// old destination data on a write miss (read for ownership). Use memcpy for partial lines.
// The caller guarantees at least 4 KiB of disjoint data.
__attribute__((target("avx2"))) void stream_copy(char* dst, char const* src, std::size_t size)
{
  constexpr std::size_t line = 64;
  auto const prefix          = -reinterpret_cast<std::uintptr_t>(dst) % line;
  std::memcpy(dst, src, prefix);
  for (auto i = prefix; i + line <= size; i += line) {
    auto const lo = _mm256_loadu_si256(reinterpret_cast<__m256i const*>(src + i));
    auto const hi = _mm256_loadu_si256(reinterpret_cast<__m256i const*>(src + i + 32));
    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i), lo);
    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 32), hi);
  }
  auto const tail = (size - prefix) % line;
  std::memcpy(dst + size - tail, src + size - tail, tail);
  // A consumer may publish the completed buffer to another thread immediately on return.
  _mm_sfence();
}
#endif

}  // namespace

bool copy_bytes(char* dst, char const* src, std::size_t size)
{
#if defined(__x86_64__)
  // Amortize alignment and fence costs across large transfers.
  constexpr std::size_t min_stream_size = 4096;
  auto const dst_addr                   = reinterpret_cast<std::uintptr_t>(dst);
  auto const src_addr                   = reinterpret_cast<std::uintptr_t>(src);
  auto const distance = dst_addr > src_addr ? dst_addr - src_addr : src_addr - dst_addr;
  if (size >= min_stream_size && distance >= size && __builtin_cpu_supports("avx2")) {
    stream_copy(dst, src, size);
    return true;
  }
#endif
  // On AArch64, use the platform's optimized memmove. CPUs such as
  // Neoverse V2 can automatically detect streaming writes and avoid
  // unnecessary cache line allocation. Explicit STNP and SVE STNT1B
  // showed no consistent advantage over ordinary stores on Grace.
  std::memmove(dst, src, size);
  return false;
}

}  // namespace cudf_spark_jni
