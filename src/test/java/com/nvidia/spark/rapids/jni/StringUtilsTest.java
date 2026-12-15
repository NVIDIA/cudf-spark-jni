/*
 * Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import ai.rapids.cudf.*;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

import static ai.rapids.cudf.AssertUtils.assertColumnsAreEqual;

import java.util.Arrays;
import java.util.List;
import java.util.HashSet;
import java.util.UUID;

public class StringUtilsTest {

  @Test
  void testUuidInvalidInput() {
    // row count must be positive
    assertThrows(CudfException.class, () -> {
      StringUtils.randomUUIDs(0);
    });

    // row count must be positive
    assertThrows(CudfException.class, () -> {
      StringUtils.randomUUIDs(-1);
    });

    // throws ColumnsizeOverflowException
    // 36 is the number of chars in a UUID
    int numRows = (Integer.MAX_VALUE / 36) + 1;
    assertThrows(CudfColumnSizeOverflowException.class, () -> {
      StringUtils.randomUUIDs(numRows);
    });

    // row offset must be non-negative
    assertThrows(CudfException.class, () -> {
      StringUtils.randomUUIDsWithSeed(10, 42L, -1L);
    });
  }

  /**
   * @brief Run two rounds with the same row count, MUST generate different UUIDs.
   */
  @Test
  void testUuid() {
    List<Integer> rowCounts = Arrays.asList(1, 2, 3, 5, 17, 33, 65, 129, 515, 1025);
    for (Integer rowCount : rowCounts) {
      try (
          ColumnVector round1 = StringUtils.randomUUIDs(rowCount);
          ColumnVector round2 = StringUtils.randomUUIDs(rowCount);
          HostColumnVector h1 = round1.copyToHost();
          HostColumnVector h2 = round2.copyToHost()) {
        HashSet<String> set = new HashSet<>();
        for (int i = 0; i < rowCount; i++) {
          String uuidStr1 = h1.getJavaString(i);
          String uuidStr2 = h2.getJavaString(i);
          UUID uuid1 = UUID.fromString(uuidStr1);
          UUID uuid2 = UUID.fromString(uuidStr2);
          assertEquals(uuid1.version(), 4);
          assertEquals(uuid2.version(), 4);
          assertEquals(uuid1.variant(), 2);
          assertEquals(uuid2.variant(), 2);
          set.add(uuidStr1);
          set.add(uuidStr2);
        }
        // The UUIDs in two rounds must be different.
        assertEquals(set.size(), rowCount * 2);
      }
    }
  }

  @Test
  void testUuidSameSeed() {
    int rowCount = 128;
    long seed = 1123L;
    try (
        ColumnVector round1 = StringUtils.randomUUIDsWithSeed(rowCount, seed);
        ColumnVector round2 = StringUtils.randomUUIDsWithSeed(rowCount, seed)) {
      // Same seed should generate the same UUIDs.
      assertColumnsAreEqual(round1, round2);
    }
  }

  @Test
  void testUuidRowOffsetBatchIndependence() {
    int totalRows = 1025;
    long[] seeds = new long[]{0L, 1123L, -1L, Long.MIN_VALUE, Long.MAX_VALUE};
    int[] chunkSizes = new int[]{1, 17, 128, 233, 646};
    for (long seed : seeds) {
      try (ColumnVector full = StringUtils.randomUUIDsWithSeed(totalRows, seed, 0L)) {
        ColumnVector[] parts = new ColumnVector[chunkSizes.length];
        try {
          long offset = 0L;
          for (int i = 0; i < chunkSizes.length; i++) {
            parts[i] = StringUtils.randomUUIDsWithSeed(chunkSizes[i], seed, offset);
            offset += chunkSizes[i];
          }
          assertEquals(totalRows, offset);
          try (ColumnVector combined = ColumnVector.concatenate(parts)) {
            assertColumnsAreEqual(full, combined);
          }
        } finally {
          for (ColumnVector part : parts) {
            if (part != null) {
              part.close();
            }
          }
        }
      }
    }
  }

  @Test
  void testUuidLargeRowOffsetAndDistinctSeeds() {
    long seed1 = 1234567890123456789L;
    long seed2 = seed1 + 1L;
    long largeOffset = (1L << 40) + 12345L;
    long maxNearOffset = Long.MAX_VALUE - 16L;
    try (
        ColumnVector c0 = StringUtils.randomUUIDsWithSeed(16, seed1, 0L);
        ColumnVector c1 = StringUtils.randomUUIDsWithSeed(16, seed2, 0L);
        ColumnVector c2 = StringUtils.randomUUIDsWithSeed(16, seed1, largeOffset);
        ColumnVector c2Repeat = StringUtils.randomUUIDsWithSeed(16, seed1, largeOffset);
        ColumnVector c3 = StringUtils.randomUUIDsWithSeed(16, seed1, maxNearOffset);
        HostColumnVector h0 = c0.copyToHost();
        HostColumnVector h1 = c1.copyToHost();
        HostColumnVector h2 = c2.copyToHost();
        HostColumnVector h3 = c3.copyToHost()) {
      assertColumnsAreEqual(c2, c2Repeat);
      HashSet<String> all = new HashSet<>();
      for (HostColumnVector h : new HostColumnVector[]{h0, h1, h2, h3}) {
        for (int i = 0; i < 16; i++) {
          String s = h.getJavaString(i);
          UUID u = UUID.fromString(s);
          assertEquals(4, u.version());
          assertEquals(2, u.variant());
          all.add(s);
        }
      }
      assertEquals(64, all.size());
    }
  }

  @Test
  void testReverseStringsWellFormed() {
    try (ColumnVector input = ColumnVector.fromUTF8Strings(
            "ABC".getBytes(),
            new byte[]{0x41, (byte) 0xC3, (byte) 0xA9},
            new byte[]{0x41, (byte) 0xE4, (byte) 0xB8, (byte) 0x96});
         ColumnVector expected = ColumnVector.fromUTF8Strings(
            "CBA".getBytes(),
            new byte[]{(byte) 0xC3, (byte) 0xA9, 0x41},
            new byte[]{(byte) 0xE4, (byte) 0xB8, (byte) 0x96, 0x41});
         ColumnVector result = StringUtils.reverseStrings(input)) {
      assertColumnsAreEqual(expected, result);
    }
  }

  @Test
  void testReverseStringsTruncatedTrailingNoOverread() {
    // Neighbor rows use sentinel bytes so an over-read would change the first-row result.
    try (ColumnVector input = ColumnVector.fromUTF8Strings(
            new byte[]{0x41, (byte) 0xCE},
            new byte[]{(byte) 0xA9, 0x42},
            new byte[]{0x41, (byte) 0xE4, (byte) 0xB8},
            new byte[]{(byte) 0x96, 0x43},
            new byte[]{0x41, (byte) 0xF0, (byte) 0x90},
            new byte[]{(byte) 0x8D, (byte) 0x88, 0x44},
            new byte[]{(byte) 0xE4, (byte) 0xB8, (byte) 0x96, (byte) 0xCE},
            new byte[]{0x45});
         ColumnVector expected = ColumnVector.fromUTF8Strings(
            new byte[]{(byte) 0xCE, 0x41},
            new byte[]{0x42, (byte) 0xA9},
            new byte[]{(byte) 0xE4, (byte) 0xB8, 0x41},
            new byte[]{0x43, (byte) 0x96},
            new byte[]{(byte) 0xF0, (byte) 0x90, 0x41},
            new byte[]{0x44, (byte) 0x88, (byte) 0x8D},
            new byte[]{(byte) 0xCE, (byte) 0xE4, (byte) 0xB8, (byte) 0x96},
            new byte[]{0x45});
         ColumnVector result = StringUtils.reverseStrings(input)) {
      assertColumnsAreEqual(expected, result);
    }
  }

  @Test
  void testLikeWithColumnPatterns() {
    try (ColumnVector input = ColumnVector.fromStrings(
            "azaa", "ababaabba", "aaxa", "abc_def", "abc1def", "", "éclair", null, "x");
         ColumnVector patterns = ColumnVector.fromStrings(
            "%a", "a%b%", "a__a", "abc\\_d%", "abc\\_d%", "", "é%", "%", null);
         Scalar escape = Scalar.fromString("\\");
         ColumnVector expected = ColumnVector.fromBoxedBooleans(
            true, true, true, true, false, true, true, null, null);
         ColumnVector result = StringUtils.like(input, patterns, escape)) {
      assertColumnsAreEqual(expected, result);
    }
  }

  @Test
  void testLikeWithCustomEscape() {
    try (ColumnVector input = ColumnVector.fromStrings("abc_def", "abc1def", "20%", "20x");
         ColumnVector patterns = ColumnVector.fromStrings("abc#_d%", "abc#_d%", "20#%", "20#%");
         Scalar escape = Scalar.fromString("#");
         ColumnVector expected = ColumnVector.fromBoxedBooleans(true, false, true, false);
         ColumnVector result = StringUtils.like(input, patterns, escape)) {
      assertColumnsAreEqual(expected, result);
    }
  }

  @Test
  void testLikeInvalidPatternReportsFirstActiveRow() {
    try (ColumnVector input = ColumnVector.fromStrings(null, "abc", "def");
         ColumnVector patterns = ColumnVector.fromStrings("bad\\x", "bad\\x", "trailing\\");
         Scalar escape = Scalar.fromString("\\")) {
      ExceptionWithRowIndex error = assertThrows(
          ExceptionWithRowIndex.class, () -> StringUtils.like(input, patterns, escape).close());
      assertEquals(1, error.getRowIndex());
    }
  }

  @Test
  void testLikeEmptyColumns() {
    try (ColumnVector input = ColumnVector.fromStrings();
         ColumnVector patterns = ColumnVector.fromStrings();
         Scalar escape = Scalar.fromString("\\");
         ColumnVector expected = ColumnVector.fromBoxedBooleans();
         ColumnVector result = StringUtils.like(input, patterns, escape)) {
      assertColumnsAreEqual(expected, result);
    }
  }
}
