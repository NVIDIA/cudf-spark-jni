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

#include <jni.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace {

char* checked_address(JNIEnv* env, jobject buffer, jint offset, jint length)
{
  if (buffer != nullptr && offset >= 0 && length > 0) {
    auto const size = env->GetDirectBufferCapacity(buffer);
    if (env->ExceptionCheck()) { return nullptr; }
    if (static_cast<jlong>(offset) + length <= size) {
      auto base = static_cast<char*>(env->GetDirectBufferAddress(buffer));
      if (env->ExceptionCheck()) { return nullptr; }
      if (base != nullptr) { return base + offset; }
    }
  }
  auto error = env->FindClass("java/lang/IllegalArgumentException");
  if (error != nullptr) { env->ThrowNew(error, "Invalid direct byte buffer range"); }
  return nullptr;
}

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

bool copy_bytes(char* dst, char const* src, std::size_t size)
{
#if defined(__x86_64__)
  // Amortize alignment and fence costs across large transfers.
  constexpr std::size_t min_stream_size = 4096;
  auto const d                          = reinterpret_cast<std::uintptr_t>(dst);
  auto const s                          = reinterpret_cast<std::uintptr_t>(src);
  if (size >= min_stream_size && (d > s ? d - s : s - d) >= size &&
      __builtin_cpu_supports("avx2")) {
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

}  // namespace

extern "C" JNIEXPORT jboolean JNICALL
Java_com_nvidia_spark_rapids_jni_HostBufferCopy_copyDirect(JNIEnv* env,
                                                           jclass,
                                                           jobject destination,
                                                           jint dst_offset,
                                                           jobject source,
                                                           jint src_offset,
                                                           jint length)
{
  auto dst = checked_address(env, destination, dst_offset, length);
  if (dst == nullptr) { return JNI_FALSE; }
  auto src = checked_address(env, source, src_offset, length);
  if (src == nullptr) { return JNI_FALSE; }
  return copy_bytes(dst, src, static_cast<std::size_t>(length)) ? JNI_TRUE : JNI_FALSE;
}
