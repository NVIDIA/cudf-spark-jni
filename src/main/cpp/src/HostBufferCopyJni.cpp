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

#include <jni.h>

#include <cstddef>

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
  return cudf_spark_jni::copy_bytes(dst, src, static_cast<std::size_t>(length)) ? JNI_TRUE
                                                                                : JNI_FALSE;
}
