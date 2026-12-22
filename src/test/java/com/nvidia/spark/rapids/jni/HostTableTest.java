/*
 *  Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 *  Licensed under the Apache License, Version 2.0 (the "License");
 *  you may not use this file except in compliance with the License.
 *  You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 *  Unless required by applicable law or agreed to in writing, software
 *  distributed under the License is distributed on an "AS IS" BASIS,
 *  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *  See the License for the specific language governing permissions and
 *  limitations under the License.
 */

package com.nvidia.spark.rapids.jni;

import ai.rapids.cudf.AssertUtils;
import ai.rapids.cudf.ColumnView;
import ai.rapids.cudf.Cuda;
import ai.rapids.cudf.DType;
import ai.rapids.cudf.ColumnVector;
import ai.rapids.cudf.DefaultHostMemoryAllocator;
import ai.rapids.cudf.DeviceMemoryBuffer;
import ai.rapids.cudf.HostMemoryAllocator;
import ai.rapids.cudf.HostMemoryBuffer;
import ai.rapids.cudf.Table;
import ai.rapids.cudf.HostColumnVector.BasicType;
import ai.rapids.cudf.HostColumnVector.DataType;
import ai.rapids.cudf.HostColumnVector.ListType;
import ai.rapids.cudf.HostColumnVector.StructData;
import ai.rapids.cudf.HostColumnVector.StructType;
import java.lang.reflect.Field;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

@Isolated("Padding test temporarily wraps the default host memory allocator")
public class HostTableTest {
  @Test
  public void testRoundTripSync() {
    try (Table expected = buildTable()) {
      try (HostTable ht = HostTable.fromTable(expected, Cuda.DEFAULT_STREAM)) {
        try (Table actual = ht.toTable(Cuda.DEFAULT_STREAM)) {
          AssertUtils.assertTablesAreEqual(expected, actual);
        }
      }
    }
  }

  @Test
  public void testRoundTripSyncDefault() {
    try (Table expected = buildTable()) {
      try (HostTable ht = HostTable.fromTable(expected)) {
        try (Table actual = ht.toTable()) {
          AssertUtils.assertTablesAreEqual(expected, actual);
        }
      }
    }
  }

  @Test
  public void testRoundTripAsync() {
    testRoundTripAsync(buildTable());
  }

  @Test
  public void testRoundTripAsyncEmpty() {
    testRoundTripAsync(buildEmptyTable());
  }

  @Test
  public void testRoundTripAsyncNonDefaultStream() {
    try (Cuda.Stream stream = new Cuda.Stream(true);
         Table expected = buildTable()) {
      // buildTable() populates device buffers on DEFAULT_STREAM; synchronize it before
      // reading expected on a non-blocking stream. Use fromTable so D2H finishes before
      // testing toTableAsync's non-default-stream H2D and assertion event ordering.
      Cuda.DEFAULT_STREAM.sync();
      try (HostTable ht = HostTable.fromTable(expected, stream);
           Table actual = ht.toTableAsync(stream)) {
        stream.sync();
        AssertUtils.assertTablesAreEqual(expected, actual);
      }
    }
  }

  @Test
  public void testRoundTripSliced() {
    // Covers sliced fixed-width, STRING, LIST, map and STRUCT columns, with nulls.
    try (Table full = buildTable();
         Table sliced = sliceTable(3, 17, columnsOf(full));
         Table expected = subTable(full, 3, 17);
         HostTable ht = HostTable.fromTable(sliced);
         Table actual = ht.toTable()) {
      AssertUtils.assertTablesAreEqual(expected, actual);
    }
  }

  @Test
  public void testRoundTripSlicedAsync() {
    try (Table full = buildTable();
         Table sliced = sliceTable(5, 21, columnsOf(full));
         Table expected = subTable(full, 5, 21);
         HostTable ht = HostTable.fromTableAsync(sliced, Cuda.DEFAULT_STREAM);
         Table actual = ht.toTableAsync(Cuda.DEFAULT_STREAM)) {
      AssertUtils.assertTablesAreEqual(expected, actual);
    }
  }

  @Test
  public void testRoundTripSlicedBoundaries() {
    // A prefix (offset 0 but fewer rows than its buffers and children hold), an empty slice, and
    // the last row.
    int[][] ranges = {{0, 9}, {7, 7}, {20, 21}};
    try (Table full = buildTable()) {
      for (int[] range : ranges) {
        try (Table sliced = sliceTable(range[0], range[1], columnsOf(full));
             Table expected = subTable(full, range[0], range[1]);
             HostTable ht = HostTable.fromTable(sliced);
             Table actual = ht.toTable()) {
          AssertUtils.assertTablesAreEqual(expected, actual);
        }
      }
    }
  }

  @Test
  public void testRoundTripSlicedChildren() {
    // A STRUCT with offset 0 whose children are slices, so every offset is below the top level.
    // The children are sliced fixed-width, STRING, LIST, map and STRUCT columns, with nulls.
    try (Table full = buildTable();
         Table slicedChildren = sliceTable(3, 17, columnsOf(full));
         Table expectedChildren = subTable(full, 3, 17);
         ColumnVector expectedStruct = ColumnVector.makeStruct(columnsOf(expectedChildren));
         Table expected = new Table(expectedStruct);
         Table input = structTable(columnsOf(slicedChildren));
         HostTable ht = HostTable.fromTable(input);
         Table actual = ht.toTable()) {
      AssertUtils.assertTablesAreEqual(expected, actual);
    }
  }

  @Test
  public void testRoundTripSlicedNested() {
    // LIST<LIST<STRING>> and LIST<STRUCT<INT32, LIST<INT32>>>, with nulls at every level and null
    // masks spanning several words, sliced at word boundaries and within words. The rows of every
    // column below the top level are only known once the offsets above them are read.
    int[][] ranges = {{3, 67}, {0, 64}, {31, 33}, {32, 64}, {33, 34}, {40, 40}, {69, 70}};
    try (Table full = buildNestedTable(70)) {
      for (int[] range : ranges) {
        try (Table sliced = sliceTable(range[0], range[1], columnsOf(full));
             Table expected = subTable(full, range[0], range[1]);
             HostTable ht = HostTable.fromTable(sliced);
             Table actual = ht.toTable()) {
          AssertUtils.assertTablesAreEqual(expected, actual);
        }
        // The same slices under a STRUCT, whose rows propagate to its children.
        try (Table sliced = sliceTable(range[0], range[1], columnsOf(full));
             Table expectedChildren = subTable(full, range[0], range[1]);
             ColumnVector expectedStruct = ColumnVector.makeStruct(columnsOf(expectedChildren));
             Table expected = new Table(expectedStruct);
             Table input = structTable(columnsOf(sliced));
             HostTable ht = HostTable.fromTable(input);
             Table actual = ht.toTable()) {
          AssertUtils.assertTablesAreEqual(expected, actual);
        }
      }
    }
  }

  @Test
  public void testFromTableAsyncZeroPadsUnalignedColumns() {
    HostMemoryAllocator originalAllocator = DefaultHostMemoryAllocator.get();
    DefaultHostMemoryAllocator.set(new DefaultHostMemoryAllocator() {
      @Override
      public HostMemoryBuffer allocate(long size, boolean preferPinned) {
        HostMemoryBuffer buf = originalAllocator.allocate(size, preferPinned);
        if (size > 0) {
          buf.setMemory(0, size, (byte) 0x5A);
        }
        return buf;
      }
    });
    try {
      byte[] expectedBytes = new byte[]{(byte) 11, (byte) -22, (byte) 33};
      try (ColumnVector cv = ColumnVector.fromBytes(expectedBytes);
           Table expected = new Table(cv);
           HostTable ht = HostTable.fromTableAsync(expected, Cuda.DEFAULT_STREAM)) {
        Cuda.DEFAULT_STREAM.sync();
        HostMemoryBuffer buf = ht.getHostBuffer();
        assertEquals(64L, buf.getLength());
        byte[] actualBytes = new byte[expectedBytes.length];
        buf.getBytes(actualBytes, 0, 0, actualBytes.length);
        assertArrayEquals(expectedBytes, actualBytes);
        for (long i = expectedBytes.length; i < 64L; i++) {
          assertEquals((byte) 0, buf.getByte(i), "non-zero padding byte at offset " + i);
        }
        try (Table actual = ht.toTableAsync(Cuda.DEFAULT_STREAM)) {
          Cuda.DEFAULT_STREAM.sync();
          AssertUtils.assertTablesAreEqual(expected, actual);
        }
      }

      byte[] expectedChars = "abcdefg".getBytes(StandardCharsets.UTF_8);
      int[] expectedOffsets = new int[]{0, 2, 5, 7};
      try (ColumnVector cv = ColumnVector.fromStrings("ab", "cde", "fg");
           Table expected = new Table(cv);
           HostTable ht = HostTable.fromTableAsync(expected, Cuda.DEFAULT_STREAM)) {
        Cuda.DEFAULT_STREAM.sync();
        HostMemoryBuffer buf = ht.getHostBuffer();
        assertEquals(128L, buf.getLength());
        byte[] actualChars = new byte[expectedChars.length];
        buf.getBytes(actualChars, 0, 0, actualChars.length);
        assertArrayEquals(expectedChars, actualChars);
        for (long i = expectedChars.length; i < 64L; i++) {
          assertEquals((byte) 0, buf.getByte(i), "non-zero string chars padding byte at offset " + i);
        }
        int[] actualOffsets = new int[expectedOffsets.length];
        buf.getInts(actualOffsets, 0, 64L, actualOffsets.length);
        assertArrayEquals(expectedOffsets, actualOffsets);
        for (long i = 64L + (long) expectedOffsets.length * Integer.BYTES; i < 128L; i++) {
          assertEquals((byte) 0, buf.getByte(i), "non-zero string offsets padding byte at offset " + i);
        }
        try (Table actual = ht.toTableAsync(Cuda.DEFAULT_STREAM)) {
          Cuda.DEFAULT_STREAM.sync();
          AssertUtils.assertTablesAreEqual(expected, actual);
        }
      }
    } finally {
      DefaultHostMemoryAllocator.set(originalAllocator);
    }
  }

  @Test
  public void testFromTableAsyncUnalignedHostBufferMultiColumn() {
    HostMemoryAllocator originalAllocator = DefaultHostMemoryAllocator.get();
    DefaultHostMemoryAllocator.set(new DefaultHostMemoryAllocator() {
      @Override
      public HostMemoryBuffer allocate(long size, boolean preferPinned) {
        if (size <= 0) {
          return originalAllocator.allocate(size, preferPinned);
        }
        try (HostMemoryBuffer raw = originalAllocator.allocate(size + 64L, preferPinned)) {
          raw.setMemory(0, size + 64L, (byte) 0x5A);
          long offset = (16L - (raw.getAddress() & 63L)) & 63L;
          return raw.slice(offset, size);
        }
      }
    });
    try {
      // 8 INT64 values (64 bytes) followed by 8 INT8 values (8 bytes + 56 bytes padding).
      // With the host buffer starting at 16 mod 64, bytes 48..63 of col0 share a 64-byte
      // cache line with col1's data (64..71) and padding tail (72..111).
      long[] expectedLongs = new long[]{1L, -2L, 3L, -4L, 5L, -6L, 7L, -8L};
      byte[] expectedBytes = new byte[]{11, -22, 33, -44, 55, -66, 77, -88};
      try (ColumnVector c0 = ColumnVector.fromLongs(expectedLongs);
           ColumnVector c1 = ColumnVector.fromBytes(expectedBytes);
           Table expected = new Table(c0, c1);
           HostTable ht = HostTable.fromTableAsync(expected, Cuda.DEFAULT_STREAM)) {
        Cuda.DEFAULT_STREAM.sync();
        HostMemoryBuffer buf = ht.getHostBuffer();
        assertEquals(16L, buf.getAddress() & 63L);
        assertEquals(128L, buf.getLength());
        long[] actualLongs = new long[expectedLongs.length];
        buf.getLongs(actualLongs, 0, 0, actualLongs.length);
        assertArrayEquals(expectedLongs, actualLongs);
        byte[] actualBytes = new byte[expectedBytes.length];
        buf.getBytes(actualBytes, 0, 64L, actualBytes.length);
        assertArrayEquals(expectedBytes, actualBytes);
        for (long i = 64L + expectedBytes.length; i < 128L; i++) {
          assertEquals((byte) 0, buf.getByte(i), "non-zero padding byte at offset " + i);
        }
        try (Table actual = ht.toTableAsync(Cuda.DEFAULT_STREAM)) {
          Cuda.DEFAULT_STREAM.sync();
          AssertUtils.assertTablesAreEqual(expected, actual);
        }
      }
    } finally {
      DefaultHostMemoryAllocator.set(originalAllocator);
    }
  }

  /**
   * Forces column construction in toTableAsync to throw under -ea: the string column's
   * offsets in the host buffer are corrupted so a null row gains non-zero length, which
   * the ColumnView constructor rejects with an AssertionError. Verifies that the original
   * exception surfaces and cleanup frees un-adopted view handles without double-freeing
   * the throwing column's handle or leaving stream work referencing freed memory.
   */
  @Test
  public void testToTableAsyncCleanupDrainsStream() {
    try (Table t = buildTable()) {
      HostTable ht = HostTable.fromTableAsync(t, Cuda.DEFAULT_STREAM);
      try {
        // fromTableAsync's D2H copies may still be in flight; the sync makes the corruption
        // walk below deterministic instead of racing them.
        Cuda.DEFAULT_STREAM.sync();
        // Offsets of the string column produced by buildTable (byte lengths per row).
        int[] offsets = {0, 1, 2, 3, 4, 4, 11, 12, 13, 14, 15, 16, 17, 18, 18, 19, 21, 23,
            25, 27, 27, 29};
        long offStart = findFirstIntPattern(ht.getHostBuffer(), offsets);
        // Row 4 is null; give its offsets entry a different value than its neighbor so the
        // non-empty-nulls check fails. The row's bytes are zero, so no out-of-bounds string
        // data can be read before the assert fires.
        ht.getHostBuffer().setInt(offStart + 4L * Integer.BYTES, 0);
        AtomicInteger syncCalls = new AtomicInteger();
        AtomicInteger syncCallsAtDevBufferClose = new AtomicInteger(-1);
        Runnable spySync = () -> {
          syncCalls.incrementAndGet();
          Cuda.DEFAULT_STREAM.sync();
        };
        AssertionError err = assertThrows(AssertionError.class,
            () -> ht.toTableAsync(Cuda.DEFAULT_STREAM,
                (size, stream) -> {
                  DeviceMemoryBuffer buf = DeviceMemoryBuffer.allocate(size, stream);
                  buf.setEventHandler(refCount -> {
                    if (refCount == 0) {
                      syncCallsAtDevBufferClose.set(syncCalls.get());
                    }
                  });
                  return buf;
                },
                spySync));
        assertTrue(err.getMessage().contains("non-empty nulls"),
            "unexpected exception: " + err);
        assertEquals(1, syncCalls.get());
        assertEquals(1, syncCallsAtDevBufferClose.get());
      } finally {
        ht.close();
      }
      // Confirm no pending stream work references the closed HostTable or freed device buffer.
      Cuda.DEFAULT_STREAM.sync();
    }
  }

  @Test
  public void testToTableAsyncCleanupDrainsDefaultStreamAfterNonDefaultOrdering() {
    try (Cuda.Stream stream = new Cuda.Stream(true);
         Table t = buildTable()) {
      // buildTable() populates device buffers on DEFAULT_STREAM; synchronize before reading on
      // a non-blocking stream. Use fromTable so D2H finishes before corrupting the host buffer.
      Cuda.DEFAULT_STREAM.sync();
      HostTable ht = HostTable.fromTable(t, stream);
      try {
        int[] offsets = {0, 1, 2, 3, 4, 4, 11, 12, 13, 14, 15, 16, 17, 18, 18, 19, 21, 23,
            25, 27, 27, 29};
        long offStart = findFirstIntPattern(ht.getHostBuffer(), offsets);
        // Row 4 is null; corrupt its offset so AssertEmptyNulls throws on Cuda.DEFAULT_STREAM
        // after non-default stream event ordering has already run.
        ht.getHostBuffer().setInt(offStart + 4L * Integer.BYTES, 0);
        AtomicInteger streamSyncCalls = new AtomicInteger();
        AtomicInteger defaultSyncCalls = new AtomicInteger();
        AtomicInteger streamSyncsAtDevBufferClose = new AtomicInteger(-1);
        AtomicInteger defaultSyncsAtDevBufferClose = new AtomicInteger(-1);
        Runnable spyStreamSync = () -> {
          streamSyncCalls.incrementAndGet();
          stream.sync();
        };
        Runnable spyDefaultSync = () -> {
          defaultSyncCalls.incrementAndGet();
          Cuda.DEFAULT_STREAM.sync();
        };
        AssertionError err = assertThrows(AssertionError.class,
            () -> ht.toTableAsync(stream,
                (size, s) -> {
                  DeviceMemoryBuffer buf = DeviceMemoryBuffer.allocate(size, s);
                  buf.setEventHandler(refCount -> {
                    if (refCount == 0) {
                      streamSyncsAtDevBufferClose.set(streamSyncCalls.get());
                      defaultSyncsAtDevBufferClose.set(defaultSyncCalls.get());
                    }
                  });
                  return buf;
                },
                spyStreamSync,
                spyDefaultSync));
        assertTrue(err.getMessage().contains("non-empty nulls"),
            "unexpected exception: " + err);
        assertEquals(1, streamSyncCalls.get());
        assertEquals(1, defaultSyncCalls.get());
        assertEquals(1, streamSyncsAtDevBufferClose.get());
        assertEquals(1, defaultSyncsAtDevBufferClose.get());
      } finally {
        ht.close();
      }
      stream.sync();
      Cuda.DEFAULT_STREAM.sync();
    }
  }

  /**
   * Reflectively zeroes {@code nativeTableView} before {@code toTableAsync} is invoked so
   * {@code toDeviceColumnViews} rejects the null table handle while the H2D copy is pending.
   * Verifies that the original exception surfaces and cleanup drains {@code stream} before
   * releasing {@code devBuffer}.
   */
  @Test
  public void testToTableAsyncCleanupDrainsStreamWithH2DPending() {
    try (Table t = buildTable()) {
      HostTable ht = HostTable.fromTableAsync(t, Cuda.DEFAULT_STREAM);
      Field nativeTableViewField = null;
      long savedHandle = 0L;
      boolean restored = true;
      try {
        nativeTableViewField = HostTable.class.getDeclaredField("nativeTableView");
        nativeTableViewField.setAccessible(true);
        savedHandle = nativeTableViewField.getLong(ht);
        nativeTableViewField.setLong(ht, 0L);
        AtomicInteger syncCalls = new AtomicInteger();
        AtomicInteger syncCallsAtDevBufferClose = new AtomicInteger(-1);
        Runnable spySync = () -> {
          syncCalls.incrementAndGet();
          Cuda.DEFAULT_STREAM.sync();
        };
        // copyFromHostBufferAsync runs first; the zeroed handle then makes native view
        // construction throw while H2D may still be in flight.
        RuntimeException err = assertThrows(RuntimeException.class,
            () -> ht.toTableAsync(Cuda.DEFAULT_STREAM,
                (size, stream) -> {
                  DeviceMemoryBuffer buf = DeviceMemoryBuffer.allocate(size, stream);
                  buf.setEventHandler(refCount -> {
                    if (refCount == 0) {
                      syncCallsAtDevBufferClose.set(syncCalls.get());
                    }
                  });
                  return buf;
                },
                spySync));
        assertTrue(err.getMessage().contains("table is null"),
            "unexpected exception: " + err);
        assertEquals(1, syncCalls.get());
        assertEquals(1, syncCallsAtDevBufferClose.get());
      } catch (NoSuchFieldException | IllegalAccessException e) {
        throw new IllegalStateException("reflection setup failed", e);
      } finally {
        try {
          if (nativeTableViewField != null) {
            // Restore the real handle so close() frees the native host_table_view.
            nativeTableViewField.setLong(ht, savedHandle);
          }
        } catch (Throwable t2) {
          restored = false;
        }
        ht.close();
      }
      assertTrue(restored, "failed to restore nativeTableView");
      // Confirm no pending stream work references the closed HostTable or freed device buffer.
      Cuda.DEFAULT_STREAM.sync();
    }
  }

  @Test
  public void testToTableAsyncDrainsStreamOnAllocationFailure() {
    try (Table t = buildTable();
         HostTable ht = HostTable.fromTableAsync(t, Cuda.DEFAULT_STREAM)) {
      RuntimeException allocFailure = new RuntimeException("simulated allocation failure");
      AtomicInteger syncCalls = new AtomicInteger();
      AtomicBoolean hostBufOpenDuringSync = new AtomicBoolean();
      Runnable spySync = () -> {
        hostBufOpenDuringSync.set(ht.getHostBuffer().getRefCount() > 0);
        syncCalls.incrementAndGet();
        Cuda.DEFAULT_STREAM.sync();
      };
      RuntimeException thrown = assertThrows(RuntimeException.class,
          () -> ht.toTableAsync(Cuda.DEFAULT_STREAM,
              (size, stream) -> {
                throw allocFailure;
              },
              spySync));
      assertSame(allocFailure, thrown);
      assertEquals(1, syncCalls.get());
      assertTrue(hostBufOpenDuringSync.get());
      assertEquals(0, thrown.getSuppressed().length);
    }
  }

  @Test
  public void testToTableAsyncAllocationFailureNotMaskedBySyncFailure() {
    try (Table t = buildTable();
         HostTable ht = HostTable.fromTableAsync(t, Cuda.DEFAULT_STREAM)) {
      RuntimeException allocFailure = new RuntimeException("simulated allocation failure");
      RuntimeException syncFailure = new RuntimeException("simulated sync failure");
      AtomicInteger syncCalls = new AtomicInteger();
      Runnable spySync = () -> {
        syncCalls.incrementAndGet();
        // Drain the real stream before simulating a sync failure so close() is safe.
        Cuda.DEFAULT_STREAM.sync();
        throw syncFailure;
      };
      RuntimeException thrown = assertThrows(RuntimeException.class,
          () -> ht.toTableAsync(Cuda.DEFAULT_STREAM,
              (size, stream) -> {
                throw allocFailure;
              },
              spySync));
      assertSame(allocFailure, thrown);
      assertEquals(1, syncCalls.get());
      assertEquals(1, thrown.getSuppressed().length);
      assertSame(syncFailure, thrown.getSuppressed()[0]);
    }
  }

  @Test
  public void testToTableAsyncDoesNotSyncDefaultStream() {
    try (Table expected = buildTable();
         HostTable ht = HostTable.fromTable(expected, Cuda.DEFAULT_STREAM)) {
      AtomicInteger syncCalls = new AtomicInteger();
      Runnable spySync = () -> {
        syncCalls.incrementAndGet();
        Cuda.DEFAULT_STREAM.sync();
      };
      try (Table actual = ht.toTableAsync(Cuda.DEFAULT_STREAM,
          DeviceMemoryBuffer::allocate, spySync)) {
        assertEquals(0, syncCalls.get());
        Cuda.DEFAULT_STREAM.sync();
        AssertUtils.assertTablesAreEqual(expected, actual);
      }
    }
  }

  @Test
  public void testToTableAsyncDoesNotSyncNonDefaultStream() {
    try (Cuda.Stream stream = new Cuda.Stream(true);
         Table expected = buildTable()) {
      Cuda.DEFAULT_STREAM.sync();
      try (HostTable ht = HostTable.fromTable(expected, stream)) {
        AtomicInteger syncCalls = new AtomicInteger();
        AtomicInteger defaultSyncCalls = new AtomicInteger();
        Runnable spySync = () -> {
          syncCalls.incrementAndGet();
          stream.sync();
        };
        Runnable spyDefaultSync = () -> {
          defaultSyncCalls.incrementAndGet();
          Cuda.DEFAULT_STREAM.sync();
        };
        try (Table actual = ht.toTableAsync(
            stream, DeviceMemoryBuffer::allocate, spySync, spyDefaultSync)) {
          assertEquals(0, syncCalls.get());
          assertEquals(0, defaultSyncCalls.get());
          stream.sync();
          AssertUtils.assertTablesAreEqual(expected, actual);
        }
      }
    }
  }

  @Test
  public void testToTableSyncsOnceOnHappyPath() {
    try (Table expected = buildTable();
         HostTable ht = HostTable.fromTable(expected, Cuda.DEFAULT_STREAM)) {
      AtomicInteger syncCalls = new AtomicInteger();
      AtomicBoolean devBufferClosedToZero = new AtomicBoolean();
      Runnable spySync = () -> {
        syncCalls.incrementAndGet();
        Cuda.DEFAULT_STREAM.sync();
      };
      try (Table actual = ht.toTable(Cuda.DEFAULT_STREAM,
          (size, stream) -> {
            DeviceMemoryBuffer buf = DeviceMemoryBuffer.allocate(size, stream);
            buf.setEventHandler(refCount -> {
              if (refCount == 0) {
                devBufferClosedToZero.set(true);
              }
            });
            return buf;
          },
          spySync)) {
        assertEquals(1, syncCalls.get());
        AssertUtils.assertTablesAreEqual(expected, actual);
      }
      assertTrue(devBufferClosedToZero.get());
    }
  }

  @Test
  public void testToTableClosesTableWhenSyncThrows() {
    try (Table expected = buildTable();
         HostTable ht = HostTable.fromTable(expected, Cuda.DEFAULT_STREAM)) {
      RuntimeException syncFailure = new RuntimeException("simulated sync failure");
      AtomicInteger syncCalls = new AtomicInteger();
      AtomicBoolean devBufferClosedToZero = new AtomicBoolean();
      Runnable spySync = () -> {
        syncCalls.incrementAndGet();
        // Drain the real stream before simulating a sync failure so table.close() is safe.
        Cuda.DEFAULT_STREAM.sync();
        throw syncFailure;
      };
      RuntimeException thrown = assertThrows(RuntimeException.class,
          () -> ht.toTable(Cuda.DEFAULT_STREAM,
              (size, stream) -> {
                DeviceMemoryBuffer buf = DeviceMemoryBuffer.allocate(size, stream);
                buf.setEventHandler(refCount -> {
                  if (refCount == 0) {
                    devBufferClosedToZero.set(true);
                  }
                });
                return buf;
              },
              spySync));
      assertSame(syncFailure, thrown);
      assertEquals(1, syncCalls.get());
      assertTrue(devBufferClosedToZero.get());
      assertEquals(0, thrown.getSuppressed().length);
    }
  }

  @Test
  public void testToTablePreservesSyncFailureWhenTableCloseThrows() {
    try (Table expected = buildTable();
         HostTable ht = HostTable.fromTable(expected, Cuda.DEFAULT_STREAM)) {
      RuntimeException syncFailure = new RuntimeException("simulated sync failure");
      RuntimeException closeFailure = new RuntimeException("simulated table close failure");
      AtomicInteger syncCalls = new AtomicInteger();
      Runnable spySync = () -> {
        syncCalls.incrementAndGet();
        // Drain the real stream before simulating a sync failure so table.close() is safe.
        Cuda.DEFAULT_STREAM.sync();
        throw syncFailure;
      };
      RuntimeException thrown = assertThrows(RuntimeException.class,
          () -> ht.toTable(Cuda.DEFAULT_STREAM,
              (size, stream) -> {
                DeviceMemoryBuffer buf = DeviceMemoryBuffer.allocate(size, stream);
                buf.setEventHandler(refCount -> {
                  if (refCount == 0) {
                    throw closeFailure;
                  }
                });
                return buf;
              },
              spySync));
      assertSame(syncFailure, thrown);
      assertEquals(1, syncCalls.get());
      assertEquals(1, thrown.getSuppressed().length);
      Throwable cur = thrown.getSuppressed()[0];
      boolean found = false;
      while (cur != null) {
        if (cur == closeFailure) {
          found = true;
          break;
        }
        cur = cur.getCause();
      }
      assertTrue(found,
          "expected closeFailure in suppressed cause chain: " + thrown.getSuppressed()[0]);
    }
  }

  @Test
  public void testToTableAsyncDrainsStreamBeforeDevBufferCloseOnCopyFailure() {
    try (Table expected = buildTable();
         HostTable ht = HostTable.fromTableAsync(expected, Cuda.DEFAULT_STREAM)) {
      AtomicInteger syncCalls = new AtomicInteger();
      AtomicInteger syncCallsAtDevBufferClose = new AtomicInteger(-1);
      Runnable spySync = () -> {
        syncCalls.incrementAndGet();
        Cuda.DEFAULT_STREAM.sync();
      };
      // Returning a 0-byte buffer forces copyFromHostBufferAsync to fail its bounds check.
      Throwable thrown = assertThrows(Throwable.class,
          () -> ht.toTableAsync(Cuda.DEFAULT_STREAM,
              (size, stream) -> {
                DeviceMemoryBuffer buf = DeviceMemoryBuffer.allocate(0, stream);
                buf.setEventHandler(refCount -> {
                  if (refCount == 0) {
                    syncCallsAtDevBufferClose.set(syncCalls.get());
                  }
                });
                return buf;
              },
              spySync));
      assertTrue(thrown instanceof AssertionError || thrown instanceof IllegalArgumentException,
          "unexpected exception: " + thrown);
      assertEquals(1, syncCalls.get());
      assertEquals(1, syncCallsAtDevBufferClose.get());
      assertEquals(0, thrown.getSuppressed().length);
    }
  }

  @Test
  public void testToTableAsyncDrainsStreamBeforeTableCloseOnCleanupFailure() {
    try (Table expected = buildTable();
         HostTable ht = HostTable.fromTable(expected, Cuda.DEFAULT_STREAM)) {
      RuntimeException closeFailure = new RuntimeException("simulated devBuffer close failure");
      AtomicInteger syncCalls = new AtomicInteger();
      AtomicInteger syncCallsAtFirstClose = new AtomicInteger(-1);
      AtomicInteger syncCallsAtFinalClose = new AtomicInteger(-1);
      AtomicBoolean closeThrown = new AtomicBoolean();
      Runnable spySync = () -> {
        syncCalls.incrementAndGet();
        Cuda.DEFAULT_STREAM.sync();
      };
      RuntimeException thrown = assertThrows(RuntimeException.class,
          () -> ht.toTableAsync(Cuda.DEFAULT_STREAM,
              (size, stream) -> {
                DeviceMemoryBuffer buf = DeviceMemoryBuffer.allocate(size, stream);
                buf.setEventHandler(refCount -> {
                  if (refCount > 0 && closeThrown.compareAndSet(false, true)) {
                    syncCallsAtFirstClose.set(syncCalls.get());
                    throw closeFailure;
                  }
                  if (refCount == 0) {
                    syncCallsAtFinalClose.set(syncCalls.get());
                  }
                });
                return buf;
              },
              spySync));
      assertSame(closeFailure, thrown);
      assertEquals(0, syncCallsAtFirstClose.get());
      assertEquals(1, syncCalls.get());
      assertEquals(1, syncCallsAtFinalClose.get());
      assertEquals(0, thrown.getSuppressed().length);
    }
  }

  /**
   * Finds the first 4-byte-aligned offset matching {@code pattern} to locate the plain STRING
   * column's offsets without duplicating native layout math. Earlier columns have no offsets
   * buffers, and later list-of-strings columns repeat the same sequence, so later matches are
   * intentionally ignored.
   */
  private long findFirstIntPattern(HostMemoryBuffer buffer, int[] pattern) {
    long length = buffer.getLength();
    long lastStart = length - (long) pattern.length * Integer.BYTES;
    for (long start = 0; start <= lastStart; start += Integer.BYTES) {
      boolean matches = true;
      for (int i = 0; i < pattern.length && matches; i++) {
        matches = buffer.getInt(start + (long) i * Integer.BYTES) == pattern[i];
      }
      if (matches) {
        return start;
      }
    }
    throw new IllegalStateException("offsets pattern not found in host buffer");
  }

  private void testRoundTripAsync(Table expected) {
    try (Table t = expected) {
      try (HostTable ht = HostTable.fromTableAsync(t, Cuda.DEFAULT_STREAM)) {
        try (Table actual = ht.toTableAsync(Cuda.DEFAULT_STREAM)) {
          Cuda.DEFAULT_STREAM.sync();
          AssertUtils.assertTablesAreEqual(expected, actual);
        }
      }
    }
  }

  private static ColumnVector[] columnsOf(Table table) {
    ColumnVector[] columns = new ColumnVector[table.getNumberOfColumns()];
    for (int i = 0; i < columns.length; i++) {
      columns[i] = table.getColumn(i);
    }
    return columns;
  }

  /** Returns a table of copies of rows [start, end) of the given table. */
  private static Table subTable(Table table, int start, int end) {
    ColumnVector[] columns = new ColumnVector[table.getNumberOfColumns()];
    try {
      for (int i = 0; i < columns.length; i++) {
        columns[i] = table.getColumn(i).subVector(start, end);
      }
      return new Table(columns);
    } finally {
      for (ColumnVector c : columns) {
        if (c != null) {
          c.close();
        }
      }
    }
  }

  /**
   * Returns a table of zero-copy slices [start, end) of the given columns, so the native column
   * views have a non-zero offset and, for compound types, unsliced children. The table does not
   * own the data: the given columns must outlive it.
   */
  private static Table sliceTable(int start, int end, ColumnVector... columns) {
    ColumnVector[] slices = new ColumnVector[columns.length];
    // Table only takes ColumnVectors, so each slice's view handle is handed to a ColumnVector.
    // The placeholder only satisfies the buffer argument; the given columns own the memory.
    try (DeviceMemoryBuffer placeholder = DeviceMemoryBuffer.allocate(1)) {
      for (int i = 0; i < columns.length; i++) {
        ColumnView[] views = columns[i].splitAsViews(start, end);
        views[0].close();
        views[2].close();
        try {
          slices[i] = ColumnVector.fromViewWithContiguousAllocation(views[1].getNativeView(),
              placeholder);
        } catch (Throwable t) {
          views[1].close();
          throw t;
        }
        // slices[i] now owns the view handle, so views[1] must not be closed.
      }
      return new Table(slices);
    } finally {
      for (ColumnVector c : slices) {
        if (c != null) {
          c.close();
        }
      }
    }
  }

  /**
   * Returns a single-column table holding a zero-copy STRUCT view of the given columns. The
   * STRUCT itself has offset 0. The table does not own the data: the given columns must outlive
   * it.
   */
  private static Table structTable(ColumnVector... children) {
    // As in sliceTable, the view handle is handed to a ColumnVector so it can go in a Table.
    try (DeviceMemoryBuffer placeholder = DeviceMemoryBuffer.allocate(1)) {
      ColumnView struct = ColumnView.makeStructView(children);
      ColumnVector structVector;
      try {
        structVector = ColumnVector.fromViewWithContiguousAllocation(struct.getNativeView(),
            placeholder);
      } catch (Throwable t) {
        struct.close();
        throw t;
      }
      // structVector now owns the view handle, so struct must not be closed.
      try (ColumnVector v = structVector) {
        return new Table(v);
      }
    }
  }

  /**
   * Returns a LIST<LIST<STRING>> column and a LIST<STRUCT<INT32, LIST<INT32>>> column of the
   * given number of rows, with nulls at every level.
   */
  private static Table buildNestedTable(int rows) {
    ListType listsOfStrings = new ListType(true,
        new ListType(true, new BasicType(true, DType.STRING)));
    StructType intAndInts = new StructType(true,
        new BasicType(true, DType.INT32),
        new ListType(true, new BasicType(true, DType.INT32)));
    List<?>[] lists = new List<?>[rows];
    StructData[][] structLists = new StructData[rows][];
    for (int i = 0; i < rows; i++) {
      if (i % 7 == 3) {
        continue;
      }
      List<List<String>> inner = new ArrayList<>();
      for (int j = 0; j < i % 4; j++) {
        if ((i + j) % 5 == 0) {
          inner.add(null);
          continue;
        }
        List<String> strings = new ArrayList<>();
        for (int k = 0; k <= (i + j) % 3; k++) {
          strings.add((i + j + k) % 6 == 0 ? null : "s" + i + "_" + j + "_" + k);
        }
        inner.add(strings);
      }
      lists[i] = inner;
      StructData[] structs = new StructData[i % 3 + 1];
      for (int j = 0; j < structs.length; j++) {
        if ((i + j) % 4 == 1) {
          continue;
        }
        List<Integer> ints = (i + j) % 5 == 2 ? null
            : Arrays.asList(i, (i + j) % 6 == 0 ? null : j, i + j);
        structs[j] = struct((i + j) % 3 == 0 ? null : i * 10 + j, ints);
      }
      structLists[i] = structs;
    }
    return new Table.TestBuilder()
        .column(listsOfStrings, lists)
        .column(intAndInts, structLists)
        .build();
  }

  private Table buildEmptyTable() {
    DataType listStringsType = new ListType(true, new BasicType(true, DType.STRING));
    DataType mapType = new ListType(true,
        new StructType(true,
            new BasicType(false, DType.STRING),
            new BasicType(false, DType.STRING)));
    DataType structType = new StructType(true,
        new BasicType(true, DType.INT8),
        new BasicType(false, DType.FLOAT32));
    try (ColumnVector emptyInt = ColumnVector.fromInts();
         ColumnVector emptyDouble = ColumnVector.fromDoubles();
         ColumnVector emptyString = ColumnVector.fromStrings();
         ColumnVector emptyListString = ColumnVector.fromLists(listStringsType);
         ColumnVector emptyMap = ColumnVector.fromLists(mapType);
         ColumnVector emptyStruct = ColumnVector.fromStructs(structType)) {
      return new Table(emptyInt, emptyInt, emptyDouble, emptyString,
          emptyListString, emptyMap, emptyStruct);
    }
  }

  private Table buildTable() {
    StructType mapStructType = new StructType(true,
        new BasicType(false, DType.STRING),
        new BasicType(false, DType.STRING));
    StructType structType = new StructType(true,
        new BasicType(true, DType.INT32),
        new BasicType(false, DType.FLOAT32));
    return new Table.TestBuilder()
        .column(     100,      202,      3003,    40004,        5,      -60,    1, null,    3,  null,     5, null,    7, null,   9,   null,    11, null,   13, null,  15)
        .column(    true,     true,     false,    false,     true,     null, true, true, null, false, false, null, true, true, null, false, false, null, true, true, null)
        .column( (byte)1,  (byte)2,      null,  (byte)4,  (byte)5,  (byte)6, (byte)1, (byte)2, (byte)3, null, (byte)5, (byte)6, (byte)7, null, (byte)9, (byte)10, (byte)11, null, (byte)13, (byte)14, (byte)15)
        .column((short)6, (short)5,  (short)4,     null, (short)2, (short)1, (short)1, (short)2, (short)3, null, (short)5, (short)6, (short)7, null, (short)9, (short)10, null, (short)12, (short)13, (short)14, null)
        .column(      1L,     null,     1001L,      50L,   -2000L,     null, 1L, 2L, 3L, 4L, null, 6L, 7L, 8L, 9L, null, 11L, 12L, 13L, 14L, null)
        .column(   10.1f,      20f, Float.NaN,  3.1415f,     -60f,     null, 1f, 2f, 3f, 4f, 5f, null, 7f, 8f, 9f, 10f, 11f, null, 13f, 14f, 15f)
        .column(   10.1f,      20f, Float.NaN,  3.1415f,     -60f,     -50f, 1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f, 9f, 10f, 11f, 12f, 13f, 14f, 15f)
        .column(    10.1,     20.0,      33.1,   3.1415,    -60.5,     null, 1., 2., 3., 4., 5., 6., null, 8., 9., 10., 11., 12., null, 14., 15.)
        .timestampDayColumn(99,      100,      101,      102,      103,      104, 1, 2, 3, 4, 5, 6, 7, null, 9, 10, 11, 12, 13, null, 15)
        .timestampMillisecondsColumn(9L,    1006L,     101L,    5092L,     null,      88L, 1L, 2L, 3L, 4L, 5L ,6L, 7L, 8L, null, 10L, 11L, 12L, 13L, 14L, 15L)
        .timestampSecondsColumn(1L, null, 3L, 4L, 5L, 6L, 1L, 2L, 3L, 4L, 5L ,6L, 7L, 8L, 9L, null, 11L, 12L, 13L, 14L, 15L)
        .decimal32Column(-3, 100,      202,      3003,    40004,        5,      -60,    1, null,    3,  null,     5, null,    7, null,   9,   null,    11, null,   13, null,  15)
        .decimal64Column(-8,      1L,     null,     1001L,      50L,   -2000L,     null, 1L, 2L, 3L, 4L, null, 6L, 7L, 8L, 9L, null, 11L, 12L, 13L, 14L, null)
        .column(     "A",      "B",      "C",      "D",     null,   "TESTING", "1", "2", "3", "4", "5", "6", "7", null, "9", "10", "11", "12", "13", null, "15")
        .column(
            strings("1", "2", "3"), strings("4"), strings("5"), strings("6, 7"),
            strings("", "9", null), strings("11"), strings(""), strings(null, null),
            strings("15", null), null, null, strings("18", "19", "20"),
            null, strings("22"), strings("23", ""), null,
            null, null, null, strings(),
            strings("the end"))
        .column(mapStructType,
            structs(struct("1", "2")), structs(struct("3", "4")),
            null, null,
            structs(struct("key", "value"), struct("a", "b")), null,
            null, structs(struct("3", "4"), struct("1", "2")),
            structs(), structs(null, struct("foo", "bar")),
            structs(null, null, null), null,
            null, null,
            null, null,
            null, null,
            null, null,
            structs(struct("the", "end")))
        .column(structType,
            struct(1, 1f), null, struct(2, 3f), null, struct(8, 7f),
            struct(0, 0f), null, null, struct(-1, -1f), struct(-100, -100f),
            struct(Integer.MAX_VALUE, Float.MAX_VALUE), null, null, null, null,
            null, null, null, null, null,
            struct(Integer.MIN_VALUE, Float.MIN_VALUE))
        .column(     "A",      "A",      "C",      "C",     null,   "TESTING", "1", "2", "3", "4", "5", "6", "7", null, "9", "10", "11", "12", "13", null, "15")
        .build();
  }

  private static StructData struct(Object... values) {
    return new StructData(values);
  }

  private static StructData[] structs(StructData... values) {
    return values;
  }

  private static String[] strings(String... values) {
    return values;
  }
}
