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

package com.nvidia.spark.rapids.jni;

import ai.rapids.cudf.ColumnVector;
import ai.rapids.cudf.CudfColumnSizeOverflowException;
import ai.rapids.cudf.DType;
import ai.rapids.cudf.HostColumnVector;
import ai.rapids.cudf.Scalar;

import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static ai.rapids.cudf.AssertUtils.assertColumnsAreEqual;
import static org.junit.jupiter.api.Assertions.assertThrowsExactly;

/**
 * Tests for {@link GpuMapZipWithUtils#mapZip} covering the regressions in
 * NVIDIA/cudf-spark#17281 (values attached to wrong keys on uneven multi-row
 * maps) and NVIDIA/cudf-spark#16858 (nested/binary map keys).
 *
 * Map column schema: LIST(STRUCT<key, value>). The zipped result schema is
 * LIST(STRUCT<key, STRUCT<v1, v2>>) where v1/v2 are null when the key is
 * absent from the corresponding input map.
 */
public class GpuMapZipWithUtilsTest {

  private static final HostColumnVector.BasicType INT32 =
      new HostColumnVector.BasicType(true, DType.INT32);
  private static final HostColumnVector.BasicType UINT8 =
      new HostColumnVector.BasicType(true, DType.UINT8);
  private static final HostColumnVector.ListType BINARY_TYPE =
      new HostColumnVector.ListType(true, UINT8);

  /** LIST<STRUCT<keyType, valueType>> — a single map column. */
  private static HostColumnVector.ListType mapType(HostColumnVector.DataType keyType,
                                                   HostColumnVector.DataType valueType) {
    return new HostColumnVector.ListType(
        true, new HostColumnVector.StructType(true, keyType, valueType));
  }

  /** LIST<STRUCT<keyType, STRUCT<INT32, INT32>>> — the mapZip result type. */
  private static HostColumnVector.ListType zipResultType(HostColumnVector.DataType keyType) {
    HostColumnVector.StructType valuePair =
        new HostColumnVector.StructType(true, INT32, INT32);
    HostColumnVector.StructType entry =
        new HostColumnVector.StructType(true, keyType, valuePair);
    return new HostColumnVector.ListType(true, entry);
  }

  /** One zipped entry: key -> (v1, v2). Null v1/v2 become null struct fields. */
  private static HostColumnVector.StructData zippedEntry(Object key, Object v1, Object v2) {
    return new HostColumnVector.StructData(
        key, new HostColumnVector.StructData(v1, v2));
  }

  private static List<Byte> bytes(int... values) {
    List<Byte> result = new ArrayList<>(values.length);
    for (int value : values) {
      result.add((byte) value);
    }
    return result;
  }

  @Test
  void unevenMultiRowMapsAttachValuesToRightKeys() {
    // Row 0 has a single key/value while row 1 has five in both maps; the old
    // per-comparison index math attached row 1's values to the wrong keys.
    HostColumnVector.ListType mapType = mapType(INT32, INT32);
    List<HostColumnVector.StructData> map1Row0 =
        Arrays.asList(new HostColumnVector.StructData(1, 10));
    List<HostColumnVector.StructData> map1Row1 =
        Arrays.asList(new HostColumnVector.StructData(10, 1),
            new HostColumnVector.StructData(20, 2),
            new HostColumnVector.StructData(30, 3),
            new HostColumnVector.StructData(40, 4),
            new HostColumnVector.StructData(50, 5));
    List<HostColumnVector.StructData> map2Row0 =
        Arrays.asList(new HostColumnVector.StructData(1, 100));
    List<HostColumnVector.StructData> map2Row1 =
        Arrays.asList(new HostColumnVector.StructData(50, 50),
            new HostColumnVector.StructData(30, 30),
            new HostColumnVector.StructData(10, 10),
            new HostColumnVector.StructData(60, 60),
            new HostColumnVector.StructData(20, 20));

    try (ColumnVector col1 = ColumnVector.fromLists(mapType, map1Row0, map1Row1);
         ColumnVector col2 = ColumnVector.fromLists(mapType, map2Row0, map2Row1);
         ColumnVector result = GpuMapZipWithUtils.mapZip(col1, col2);
         ColumnVector expected = ColumnVector.fromLists(
             zipResultType(INT32),
             Arrays.asList(zippedEntry(1, 10, 100)),
             Arrays.asList(zippedEntry(10, 1, 10),
                 zippedEntry(20, 2, 20),
                 zippedEntry(30, 3, 30),
                 zippedEntry(40, 4, null),
                 zippedEntry(50, 5, 50),
                 zippedEntry(60, null, 60)))) {
      assertColumnsAreEqual(expected, result);
    }
  }

  @Test
  void nullRowFollowedByNonEmptyRow() {
    // Row 0 of col1 is null while col2's row 0 is non-empty; row 1 has multiple
    // keys in both maps. This exercises the missing row-offset path in
    // indices_of where a later row's first key has a zero comparison prefix but
    // a non-zero source offset.
    HostColumnVector.ListType mapType = mapType(INT32, INT32);
    List<HostColumnVector.StructData> map1Row1 =
        Arrays.asList(new HostColumnVector.StructData(7, 70),
            new HostColumnVector.StructData(8, 80));
    List<HostColumnVector.StructData> map2Row0 =
        Arrays.asList(new HostColumnVector.StructData(99, 999));
    List<HostColumnVector.StructData> map2Row1 =
        Arrays.asList(new HostColumnVector.StructData(8, 800),
            new HostColumnVector.StructData(9, 900));

    try (ColumnVector col1 = ColumnVector.fromLists(mapType, null, map1Row1);
         ColumnVector col2 = ColumnVector.fromLists(mapType, map2Row0, map2Row1);
         ColumnVector result = GpuMapZipWithUtils.mapZip(col1, col2);
         ColumnVector expected = ColumnVector.fromLists(
             zipResultType(INT32),
             null,
             Arrays.asList(zippedEntry(7, 70, null),
                 zippedEntry(8, 80, 800),
                 zippedEntry(9, null, 900)))) {
      assertColumnsAreEqual(expected, result);
    }
  }

  @Test
  void emptyMapRowFollowedByNonEmptyRow() {
    // Row 0's first map is empty while the second map's row 0 is non-empty.
    HostColumnVector.ListType mapType = mapType(INT32, INT32);
    List<HostColumnVector.StructData> empty = Arrays.asList();
    List<HostColumnVector.StructData> map1Row1 =
        Arrays.asList(new HostColumnVector.StructData(2, 20),
            new HostColumnVector.StructData(3, 30));
    List<HostColumnVector.StructData> map2Row0 =
        Arrays.asList(new HostColumnVector.StructData(1, 10));
    List<HostColumnVector.StructData> map2Row1 =
        Arrays.asList(new HostColumnVector.StructData(3, 300),
            new HostColumnVector.StructData(4, 400));

    try (ColumnVector col1 = ColumnVector.fromLists(mapType, empty, map1Row1);
         ColumnVector col2 = ColumnVector.fromLists(mapType, map2Row0, map2Row1);
         ColumnVector result = GpuMapZipWithUtils.mapZip(col1, col2);
         ColumnVector expected = ColumnVector.fromLists(
             zipResultType(INT32),
             Arrays.asList(zippedEntry(1, null, 10)),
             Arrays.asList(zippedEntry(2, 20, null),
                 zippedEntry(3, 30, 300),
                 zippedEntry(4, null, 400)))) {
      assertColumnsAreEqual(expected, result);
    }
  }

  @Test
  void nestedBinaryKeysZipCorrectly() {
    // Reproduces https://github.com/NVIDIA/cudf-spark/issues/16858: map keys are
    // LIST<UINT8> (binary) values.
    HostColumnVector.ListType mapType = mapType(BINARY_TYPE, INT32);
    List<HostColumnVector.StructData> map1Row0 =
        Arrays.asList(new HostColumnVector.StructData(bytes(0x01, 0x02), 4),
            new HostColumnVector.StructData(bytes(0x02, 0x01), 5),
            new HostColumnVector.StructData(bytes(0x01, 0x03), 8));
    List<HostColumnVector.StructData> map2Row0 =
        Arrays.asList(new HostColumnVector.StructData(bytes(0x02, 0x01), 7),
            new HostColumnVector.StructData(bytes(0x01, 0x02), 3),
            new HostColumnVector.StructData(bytes(0x01, 0x01), 6));

    try (ColumnVector col1 = ColumnVector.fromLists(mapType, map1Row0);
         ColumnVector col2 = ColumnVector.fromLists(mapType, map2Row0);
         ColumnVector result = GpuMapZipWithUtils.mapZip(col1, col2);
         ColumnVector expected = ColumnVector.fromLists(
             zipResultType(BINARY_TYPE),
             Arrays.asList(zippedEntry(bytes(0x01, 0x02), 4, 3),
                 zippedEntry(bytes(0x02, 0x01), 5, 7),
                 zippedEntry(bytes(0x01, 0x03), 8, null),
                 zippedEntry(bytes(0x01, 0x01), null, 6)))) {
      assertColumnsAreEqual(expected, result);
    }
  }

  @Test
  void emptyZeroRowInput() {
    HostColumnVector.ListType mapType = mapType(INT32, INT32);
    try (ColumnVector col1 = ColumnVector.fromLists(mapType);
         ColumnVector col2 = ColumnVector.fromLists(mapType);
         ColumnVector result = GpuMapZipWithUtils.mapZip(col1, col2);
         ColumnVector expected = ColumnVector.fromLists(zipResultType(INT32))) {
      assertColumnsAreEqual(expected, result);
    }
  }

  @Test
  void repeatedCallsAreDeterministic() {
    // 20 overlapping keys plus 2 map2-only keys; map2 lists keys in reverse
    // order. KEEP_FIRST must keep map1's key order then append map2-only keys,
    // identically across repeated calls.
    HostColumnVector.ListType mapType = mapType(INT32, INT32);
    List<HostColumnVector.StructData> map1Row0 = new ArrayList<>();
    List<HostColumnVector.StructData> map2Row0 = new ArrayList<>();
    for (int i = 1; i <= 20; i++) {
      map1Row0.add(new HostColumnVector.StructData(i, i * 10));
    }
    for (int i = 20; i >= 1; i--) {
      map2Row0.add(new HostColumnVector.StructData(i, i * 100));
    }
    map2Row0.add(new HostColumnVector.StructData(21, 2100));
    map2Row0.add(new HostColumnVector.StructData(22, 2200));

    List<HostColumnVector.StructData> expectedRow0 = new ArrayList<>();
    for (int i = 1; i <= 20; i++) {
      expectedRow0.add(zippedEntry(i, i * 10, i * 100));
    }
    expectedRow0.add(zippedEntry(21, null, 2100));
    expectedRow0.add(zippedEntry(22, null, 2200));

    try (ColumnVector col1 = ColumnVector.fromLists(mapType, map1Row0);
         ColumnVector col2 = ColumnVector.fromLists(mapType, map2Row0);
         ColumnVector expected = ColumnVector.fromLists(
             zipResultType(INT32), expectedRow0)) {
      for (int i = 0; i < 5; i++) {
        try (ColumnVector result = GpuMapZipWithUtils.mapZip(col1, col2)) {
          assertColumnsAreEqual(expected, result);
        }
      }
    }
  }

  @Test
  void comparisonCountOverflowThrowsColumnSizeOverflowException() {
    // A single row with 65536 keys and 65536 values needs 2^32 comparisons,
    // which overflows the 32-bit size_type arithmetic; mapZip must surface
    // CudfColumnSizeOverflowException instead of wrapping the count.
    try (Scalar zero = Scalar.fromInt(0);
         ColumnVector keys1 = ColumnVector.sequence(zero, 65536);
         ColumnVector vals1 = ColumnVector.sequence(zero, 65536);
         ColumnVector entries1 = ColumnVector.makeStruct(keys1, vals1);
         ColumnVector offsets1 = ColumnVector.fromInts(0, 65536);
         ColumnVector col1 = entries1.makeListFromOffsets(1, offsets1);
         ColumnVector keys2 = ColumnVector.sequence(zero, 65536);
         ColumnVector vals2 = ColumnVector.sequence(zero, 65536);
         ColumnVector entries2 = ColumnVector.makeStruct(keys2, vals2);
         ColumnVector offsets2 = ColumnVector.fromInts(0, 65536);
         ColumnVector col2 = entries2.makeListFromOffsets(1, offsets2)) {
      assertThrowsExactly(CudfColumnSizeOverflowException.class, () -> {
        try (ColumnVector ignored = GpuMapZipWithUtils.mapZip(col1, col2)) {
          // never reached
        }
      });
    }
  }
}
