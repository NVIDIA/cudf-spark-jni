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

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledOnOs;
import org.junit.jupiter.api.condition.OS;

import java.io.IOException;
import java.nio.BufferOverflowException;
import java.nio.ByteBuffer;
import java.nio.ReadOnlyBufferException;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.Random;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

class HostBufferCopyTest {
  @Test
  @EnabledOnOs(OS.LINUX)
  void selectsStreamingStoresForDisjointDirectCopies() throws IOException {
    // Check CPU capabilities independently of the native dispatch and JVM vectorization flags.
    String arch = System.getProperty("os.arch");
    boolean avx2 = false;
    if ("amd64".equals(arch) || "x86_64".equals(arch)) {
      try (Stream<String> lines = Files.lines(Paths.get("/proc/cpuinfo"))) {
        String flags = lines.filter(line -> line.startsWith("flags")).findFirst()
            .orElseThrow(() -> new AssertionError("Missing x86 CPU flags in /proc/cpuinfo"));
        avx2 = flags.matches(".*\\bavx2\\b.*");
      }
    }

    for (int length : new int[] {4095, 4096, 4097, 65536}) {
      ByteBuffer src = ByteBuffer.allocateDirect(length);
      ByteBuffer dst = ByteBuffer.allocateDirect(length);
      assertEquals(avx2 && length >= 4096, HostBufferCopy.copyPreferNonTemporal(dst, src),
          "Streaming selection for " + length + " bytes on " + arch);
    }
  }

  @Test
  void copiesOnlyRemainingBytes() {
    byte[] data = new byte[65728];
    new Random(42).nextBytes(data);
    ByteBuffer original = ByteBuffer.allocateDirect(data.length);
    original.put(data);
    for (int length : new int[] {0, 1, 63, 64, 4095, 4096, 4097, 65536}) {
      for (int offset = 0; offset < 64; offset++) {
        original.position(5);
        ByteBuffer src = original.slice().asReadOnlyBuffer();
        src.position(3);
        src.limit(3 + length);
        ByteBuffer dst = ByteBuffer.allocateDirect(length + 128);
        dst.position(offset);
        dst.limit(offset + length);
        boolean streamed = HostBufferCopy.copyPreferNonTemporal(dst, src);
        if (length < 4096) {
          assertFalse(streamed);
        }
        assertEquals(3 + length, src.position());
        assertEquals(offset + length, dst.position());
        assertEquals(3 + length, src.limit());
        assertEquals(offset + length, dst.limit());
        byte[] expected = new byte[dst.capacity()];
        System.arraycopy(data, 8, expected, offset, length);
        dst.clear();
        assertEquals(ByteBuffer.wrap(expected), dst);
      }
    }
  }

  @Test
  void overlappingViewsHaveMemmoveSemantics() {
    for (int srcOffset : new int[] {0, 7, 14}) {
      byte[] expected = new byte[8206];
      new Random(19).nextBytes(expected);
      ByteBuffer dst = ByteBuffer.allocateDirect(expected.length);
      dst.put(expected);
      ByteBuffer src = dst.duplicate();
      src.position(srcOffset);
      src.limit(srcOffset + 8192);
      dst.position(7);
      System.arraycopy(expected, srcOffset, expected, 7, 8192);
      assertFalse(HostBufferCopy.copyPreferNonTemporal(dst, src));
      assertEquals(7 + 8192, dst.position());
      assertEquals(srcOffset + 8192, src.position());
      dst.clear();
      assertEquals(ByteBuffer.wrap(expected), dst);
    }
  }

  @Test
  void rejectsInvalidArgumentsBeforeWriting() {
    ByteBuffer src = ByteBuffer.allocateDirect(16);
    src.put(0, (byte) 1);
    ByteBuffer dst = ByteBuffer.allocateDirect(16);
    dst.limit(15);
    assertThrows(BufferOverflowException.class,
        () -> HostBufferCopy.copyPreferNonTemporal(dst, src));
    dst.clear();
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
    ByteBuffer src = ByteBuffer.wrap(new byte[]{1, 2, 3});
    ByteBuffer direct = ByteBuffer.allocateDirect(3);
    assertFalse(HostBufferCopy.copyPreferNonTemporal(direct, src));
    direct.flip();
    ByteBuffer dst = ByteBuffer.allocate(3);
    assertFalse(HostBufferCopy.copyPreferNonTemporal(dst, direct));
    assertArrayEquals(src.array(), dst.array());
    assertEquals(3, src.position());
    assertEquals(3, dst.position());
  }
}
