/*
 * Copyright (c) 2026, NVIDIA CORPORATION.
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

#ifndef ZSTD_STATIC_LINKING_ONLY
#define ZSTD_STATIC_LINKING_ONLY
#endif
#include <jni.h>
#include <zstd.h>

extern "C" {
JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_ZstdMemoryEstimator_estimateDStreamSize(
  JNIEnv* env, jclass, jbyteArray bytes, jint length)
{
  if (bytes == nullptr) {
    env->ThrowNew(env->FindClass("java/lang/NullPointerException"), "header");
    return 0;
  }
  if (length < 0 || length > ZSTD_FRAMEHEADERSIZE_MAX || length > env->GetArrayLength(bytes)) {
    env->ThrowNew(env->FindClass("java/lang/IllegalArgumentException"), "Invalid header length");
    return 0;
  }
  unsigned char header[ZSTD_FRAMEHEADERSIZE_MAX]{};
  env->GetByteArrayRegion(bytes, 0, length, reinterpret_cast<jbyte*>(header));
  if (env->ExceptionCheck()) { return 0; }
  ZSTD_frameHeader parsed{};
  auto result = ZSTD_getFrameHeader(&parsed, header, length);
  if (!ZSTD_isError(result) && result != 0) { return -static_cast<jlong>(result); }
  if (!ZSTD_isError(result)) { result = ZSTD_estimateDStreamSize_fromFrame(header, length); }
  if (ZSTD_isError(result)) {
    env->ThrowNew(env->FindClass("java/io/IOException"), ZSTD_getErrorName(result));
    return 0;
  }
  return static_cast<jlong>(result);
}

JNIEXPORT jint JNICALL Java_com_nvidia_spark_rapids_jni_ZstdMemoryEstimator_versionNumber(JNIEnv*,
                                                                                          jclass)
{
  return ZSTD_versionNumber();
}
}
