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

import ai.rapids.cudf.HostMemoryBuffer;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledOnOs;
import org.junit.jupiter.api.condition.OS;

import java.io.IOException;
import java.nio.Buffer;
import java.nio.BufferOverflowException;
import java.nio.ByteBuffer;
import java.nio.ReadOnlyBufferException;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.Arrays;
import java.util.Random;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

@Tag("noSanitizer")
class HostBufferCopyTest {
  private static final int THRESHOLD = 16 * 1024;

  private static boolean supportsStreaming() throws IOException {
    // Check CPU capabilities independently of the native dispatch and JVM vectorization flags.
    String arch = System.getProperty("os.arch");
    if ("amd64".equals(arch) || "x86_64".equals(arch)) {
      try (Stream<String> lines = Files.lines(Paths.get("/proc/cpuinfo"))) {
        String flags = lines.filter(line -> line.startsWith("flags")).findFirst()
            .orElseThrow(() -> new AssertionError("Missing x86 CPU flags in /proc/cpuinfo"));
        return flags.matches(".*\\bavx2\\b.*");
      }
    }

    return false;
  }

  @Test
  @EnabledOnOs(OS.LINUX)
  void selectsStreamingStoresForDisjointDirectCopies() throws IOException {
    boolean avx2 = supportsStreaming();
    for (int length : new int[] {4096, 8192, THRESHOLD - 1, THRESHOLD, THRESHOLD + 1, 65536}) {
      ByteBuffer src = ByteBuffer.allocateDirect(length);
      ByteBuffer dst = ByteBuffer.allocateDirect(length);
      assertEquals(avx2 && length >= THRESHOLD, HostBufferCopy.copyPreferNonTemporal(dst, src),
          "Streaming selection for " + length + " bytes");
    }
  }

  @Test
  void copiesOnlyRemainingBytes() {
    byte[] data = new byte[65728];
    new Random(42).nextBytes(data);
    ByteBuffer original = ByteBuffer.allocateDirect(data.length);
    original.put(data);
    for (int length : new int[] {0, 1, 63, 64, 4095, 4096, 4097,
        THRESHOLD - 1, THRESHOLD, THRESHOLD + 1, 65536}) {
      for (int offset = 0; offset < 64; offset++) {
        ((Buffer) original).position(6);
        ByteBuffer src = original.slice().asReadOnlyBuffer();
        ((Buffer) src).position(3).limit(3 + length);
        byte[] expected = new byte[length + 128];
        Arrays.fill(expected, (byte) 0x5a);
        ByteBuffer backing = ByteBuffer.allocateDirect(expected.length);
        backing.put(expected);
        ((Buffer) backing).position(5);
        ByteBuffer dst = backing.slice();
        ((Buffer) dst).position(offset).limit(offset + length);
        boolean streamed = HostBufferCopy.copyPreferNonTemporal(dst, src);
        if (length < THRESHOLD) {
          assertFalse(streamed);
        }
        assertEquals(3 + length, src.position());
        assertEquals(offset + length, dst.position());
        assertEquals(3 + length, src.limit());
        assertEquals(offset + length, dst.limit());
        System.arraycopy(data, 9, expected, 5 + offset, length);
        ((Buffer) backing).clear();
        assertEquals(ByteBuffer.wrap(expected), backing);
      }
    }
  }

  @Test
  void copiesIntoHostMemoryView() {
    byte[] data = new byte[THRESHOLD + 1];
    new Random(8).nextBytes(data);
    ByteBuffer src = ByteBuffer.allocateDirect(data.length);
    src.put(data);
    ((Buffer) src).flip();
    try (HostMemoryBuffer host = HostMemoryBuffer.allocate(data.length + 2, false)) {
      host.setMemory(0, host.getLength(), (byte) 0x5a);
      ByteBuffer dst = host.asByteBuffer(1, data.length);
      HostBufferCopy.copyPreferNonTemporal(dst, src);
      assertEquals(data.length, dst.position());
      assertEquals(ByteBuffer.wrap(data), host.asByteBuffer(1, data.length));
      assertEquals(0x5a, host.getByte(0));
      assertEquals(0x5a, host.getByte(data.length + 1));
    }
  }

  private static void checkViews(int length, int srcOffset, int dstOffset, boolean streaming) {
    byte[] expected = new byte[Math.max(srcOffset, dstOffset) + length + 7];
    new Random(19).nextBytes(expected);
    ByteBuffer dst = ByteBuffer.allocateDirect(expected.length);
    dst.put(expected);
    ByteBuffer src = dst.duplicate();
    ((Buffer) src).position(srcOffset).limit(srcOffset + length);
    ((Buffer) dst).position(dstOffset);
    System.arraycopy(expected, srcOffset, expected, dstOffset, length);
    assertEquals(streaming, HostBufferCopy.copyPreferNonTemporal(dst, src),
        "src=" + srcOffset + ", dst=" + dstOffset + ", length=" + length);
    assertEquals(dstOffset + length, dst.position());
    assertEquals(srcOffset + length, src.position());
    ((Buffer) dst).clear();
    assertEquals(ByteBuffer.wrap(expected), dst);
  }

  @Test
  void overlappingViewsHaveMemmoveSemantics() {
    for (int length : new int[] {8192, THRESHOLD}) {
      for (int srcOffset : new int[] {0, 7, 14}) {
        checkViews(length, srcOffset, 7, false);
      }
      checkViews(length, 0, length - 1, false);
      checkViews(length, length - 1, 0, false);
    }
  }

  @Test
  @EnabledOnOs(OS.LINUX)
  void adjacentViewsAreDisjoint() throws IOException {
    boolean avx2 = supportsStreaming();
    checkViews(THRESHOLD, 0, THRESHOLD, avx2);
    checkViews(THRESHOLD, THRESHOLD, 0, avx2);
  }

  @Test
  void rejectsInvalidArgumentsBeforeWriting() {
    ByteBuffer src = ByteBuffer.allocateDirect(16);
    src.put(0, (byte) 1);
    ByteBuffer dst = ByteBuffer.allocateDirect(16);
    assertThrows(NullPointerException.class, () -> HostBufferCopy.copyPreferNonTemporal(null, src));
    assertThrows(NullPointerException.class, () -> HostBufferCopy.copyPreferNonTemporal(dst, null));
    assertThrows(NullPointerException.class, () -> HostBufferCopy.copyPreferNonTemporal(null, null));
    assertThrows(NullPointerException.class,
        () -> HostBufferCopy.copyPreferNonTemporal(dst.asReadOnlyBuffer(), null));
    assertThrows(ReadOnlyBufferException.class,
        () -> HostBufferCopy.copyPreferNonTemporal(dst.asReadOnlyBuffer(), ByteBuffer.allocate(0)));
    ((Buffer) dst).limit(15);
    assertThrows(BufferOverflowException.class,
        () -> HostBufferCopy.copyPreferNonTemporal(dst, src));
    ((Buffer) dst).clear();
    assertThrows(ReadOnlyBufferException.class,
        () -> HostBufferCopy.copyPreferNonTemporal(dst.asReadOnlyBuffer(), src));
    assertThrows(IllegalArgumentException.class,
        () -> HostBufferCopy.copyPreferNonTemporal(src, src));
    assertEquals(0, dst.position());
    assertEquals(0, src.position());
    assertEquals(ByteBuffer.allocate(16), dst);
  }

  @Test
  void copiesBetweenHeapAndDirect() {
    for (int length : new int[] {3, THRESHOLD}) {
      byte[] data = new byte[length];
      new Random(27).nextBytes(data);
      ByteBuffer src = ByteBuffer.wrap(data);
      ByteBuffer direct = ByteBuffer.allocateDirect(length);
      assertFalse(HostBufferCopy.copyPreferNonTemporal(direct, src));
      ((Buffer) direct).flip();
      ByteBuffer dst = ByteBuffer.allocate(length);
      assertFalse(HostBufferCopy.copyPreferNonTemporal(dst, direct));
      assertArrayEquals(data, dst.array());
      assertEquals(length, src.position());
      assertEquals(length, dst.position());
      ((Buffer) dst).flip();
      ByteBuffer heap = ByteBuffer.allocate(length);
      assertFalse(HostBufferCopy.copyPreferNonTemporal(heap, dst));
      assertArrayEquals(data, heap.array());
    }
  }
}
