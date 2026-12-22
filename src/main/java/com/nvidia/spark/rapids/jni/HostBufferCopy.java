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

import java.nio.Buffer;
import java.nio.BufferOverflowException;
import java.nio.ByteBuffer;
import java.nio.ReadOnlyBufferException;
import java.util.Objects;

/** Synchronous copies between caller-owned host buffers. */
public final class HostBufferCopy {
  private static final int MIN_STREAM_SIZE;

  static {
    NativeDepsLoader.loadNativeDeps();
    MIN_STREAM_SIZE = minStreamSize();
  }

  private HostBufferCopy() {}

  /**
   * Copies all remaining source bytes, advancing both positions as in
   * {@link ByteBuffer#put(ByteBuffer)}. Prefer this method when the CPU is unlikely to
   * read the destination soon, for example when the next consumer is a GPU.
   *
   * <p>For large, disjoint direct buffers, non-temporal stores can reduce cache pollution
   * and memory traffic by avoiding reads of destination cache lines that will be overwritten.
   * Overlapping views of a single mapping are supported. Separate mappings of overlapping
   * file regions are unsupported: their virtual addresses can be disjoint even when the
   * underlying bytes overlap.
   *
   * <p>Keep both buffers and their backing storage valid and exclusively accessible until return.
   * No buffer or address is retained.
   *
   * @param destination writable buffer with space for all remaining source bytes
   * @param source buffer to read, which may be read-only
   * @return true if the JNI non-temporal path was selected; false if the copy completed
   *     via {@code memmove} or {@code ByteBuffer.put}
   * @throws NullPointerException if either buffer is null
   * @throws IllegalArgumentException if the buffers are the same object
   * @throws ReadOnlyBufferException if the destination is read-only
   * @throws BufferOverflowException if the destination has insufficient space
   */
  public static boolean copyPreferNonTemporal(ByteBuffer destination, ByteBuffer source) {
    Objects.requireNonNull(destination, "destination");
    Objects.requireNonNull(source, "source");
    if (source == destination) {
      throw new IllegalArgumentException("Source and destination must be different buffers");
    }
    if (destination.isReadOnly()) {
      throw new ReadOnlyBufferException();
    }
    int src = source.position();
    int dst = destination.position();
    int length = source.limit() - src;
    if (length > destination.limit() - dst) {
      throw new BufferOverflowException();
    }
    if (MIN_STREAM_SIZE == 0 || length < MIN_STREAM_SIZE ||
        !source.isDirect() || !destination.isDirect()) {
      destination.put(source);
      return false;
    }
    boolean streamed = copyDirect(destination, dst, source, src, length);
    ((Buffer) destination).position(dst + length);
    ((Buffer) source).position(src + length);
    return streamed;
  }

  private static native int minStreamSize();

  private static native boolean copyDirect(ByteBuffer destination, int dstOffset,
      ByteBuffer source, int srcOffset, int length);
}
