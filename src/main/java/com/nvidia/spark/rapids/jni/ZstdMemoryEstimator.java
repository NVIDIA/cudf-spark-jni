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
package com.nvidia.spark.rapids.jni;

import ai.rapids.cudf.NativeDepsLoader;
import java.io.IOException;

/** Header-only native workspace estimation; does not construct a Zstd decoder. */
public final class ZstdMemoryEstimator {
  static {
    NativeDepsLoader.loadNativeDeps();
  }

  private ZstdMemoryEstimator() {}

  /**
   * Estimate streaming decoder memory for the first frame, including the native context.
   * Returns a negative required header length if more header bytes are needed. Invalid
   * headers throw IOException. Only the first {@code length} bytes are inspected.
   *
   * This estimates the Zstd build linked into RAPIDS JNI, not necessarily Spark's build.
   * It excludes Java buffers and dictionaries and is not a bound for later concatenated
   * frames with larger windows. Callers must account for those assumptions explicitly.
   *
   * @param header bytes containing a prefix of the first Zstd frame
   * @param length number of prefix bytes to inspect, from 0 to 18 inclusive and no greater
   *               than {@code header.length}
   * @return estimated native workspace size in bytes, or the negative required header length
   *         if more header bytes are needed
   * @throws NullPointerException if {@code header} is null
   * @throws IllegalArgumentException if {@code length} is outside the accepted range or exceeds
   *                                  {@code header.length}
   * @throws IOException if the frame header is invalid
   */
  public static native long estimateDStreamSize(byte[] header, int length) throws IOException;

  /** The native Zstd version used by the estimator, for runtime validation/provenance. */
  public static native int versionNumber();
}
