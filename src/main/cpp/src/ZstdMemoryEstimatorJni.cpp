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

#include "error.hpp"

#ifndef ZSTD_STATIC_LINKING_ONLY
#define ZSTD_STATIC_LINKING_ONLY
#endif
#include <jni.h>
#include <zstd.h>

extern "C" {
JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_ZstdMemoryEstimator_estimateDStreamSize(
  JNIEnv* env, jclass, jbyteArray bytes, jint length)
{
  JNI_NULL_CHECK(env, bytes, "header", 0);
  JNI_ARG_CHECK(
    env,
    length >= 0 && length <= ZSTD_FRAMEHEADERSIZE_MAX && length <= env->GetArrayLength(bytes),
    "Invalid header length",
    0);
  jbyte header[ZSTD_FRAMEHEADERSIZE_MAX]{};
  env->GetByteArrayRegion(bytes, 0, length, header);
  ZSTD_frameHeader parsed{};
  size_t const headerStatus = ZSTD_getFrameHeader(&parsed, header, length);
  if (ZSTD_isError(headerStatus)) {
    JNI_THROW_NEW(env, "java/io/IOException", ZSTD_getErrorName(headerStatus), 0);
  }
  if (headerStatus != 0) {
    // Incomplete header: zstd returns the prefix length it needs (zstd.h:1525-1529).
    return -static_cast<jlong>(headerStatus);
  }
  if (parsed.frameType == ZSTD_skippableFrame) {
    // A skippable frame allocates no decoder workspace; estimating it would report only
    // the bare DCtx (~96 KB) and mislead persistent-memory accounting.
    JNI_THROW_NEW(
      env, "java/io/IOException", "skippable frame: no streaming workspace to estimate", 0);
  }

  // Re-parse via _fromFrame instead of estimating from parsed.windowSize: single-segment
  // frames set windowSize = frameContentSize (zstd_decompress.c:541) and bypass the
  // window-log check inside getFrameHeader (zstd_decompress.c:517), so _fromFrame's own
  // windowSize > (1 << ZSTD_WINDOWLOG_MAX) guard (zstd_decompress.c:2008) is still needed.
  size_t const estimate = ZSTD_estimateDStreamSize_fromFrame(header, length);
  if (ZSTD_isError(estimate)) {
    JNI_THROW_NEW(env, "java/io/IOException", ZSTD_getErrorName(estimate), 0);
  }
  return static_cast<jlong>(estimate);
}

JNIEXPORT jint JNICALL Java_com_nvidia_spark_rapids_jni_ZstdMemoryEstimator_versionNumber(JNIEnv*,
                                                                                          jclass)
{
  return ZSTD_versionNumber();
}
}
