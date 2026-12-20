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

/** Synchronous host copies for data that is not expected to be reused in the CPU cache. */
public final class HostBufferCopy {
  static {
    NativeDepsLoader.loadNativeDeps();
  }

  private HostBufferCopy() {}

  /**
   * Copies all remaining source bytes, advancing both positions as in {@link ByteBuffer#put(ByteBuffer)}.
   * Both buffers and any external owners must remain valid and exclusively accessible until return.
   * Distinct views may overlap. No buffer or address is retained.
   *
   * @return true if the copy used non-temporal stores; false if it completed with ordinary stores
   */
  public static boolean copy(ByteBuffer destination, ByteBuffer source) {
    if (source == destination) {
      throw new IllegalArgumentException("Source and destination must be different buffers");
    }
    if (destination.isReadOnly()) {
      throw new ReadOnlyBufferException();
    }
    int length = source.remaining();
    if (length > destination.remaining()) {
      throw new BufferOverflowException();
    }
    if (length == 0 || !source.isDirect() || !destination.isDirect()) {
      destination.put(source);
      return false;
    }
    int dst = destination.position();
    int src = source.position();
    boolean streamed = copyDirect(destination, dst, source, src, length);
    ((Buffer) destination).position(dst + length);
    ((Buffer) source).position(src + length);
    return streamed;
  }

  private static native boolean copyDirect(ByteBuffer destination, int dstOffset,
      ByteBuffer source, int srcOffset, int length);
}
