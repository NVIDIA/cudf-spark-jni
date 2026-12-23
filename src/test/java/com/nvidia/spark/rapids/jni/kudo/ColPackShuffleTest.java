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

package com.nvidia.spark.rapids.jni.kudo;

import ai.rapids.cudf.ColumnVector;
import ai.rapids.cudf.Cuda;
import ai.rapids.cudf.CudfColumnSizeOverflowException;
import ai.rapids.cudf.DType;
import ai.rapids.cudf.DeviceMemoryBuffer;
import ai.rapids.cudf.HostMemoryBuffer;
import ai.rapids.cudf.Table;
import org.junit.jupiter.api.Test;

import java.io.ByteArrayInputStream;
import java.io.DataInputStream;
import java.io.IOException;
import java.math.BigInteger;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Optional;

import static ai.rapids.cudf.AssertUtils.assertTablesAreEqual;
import static org.junit.jupiter.api.Assertions.*;

public class ColPackShuffleTest {

  private static Table buildTestTable(int numRows) {
    Integer[] ints = new Integer[numRows];
    Long[] longs = new Long[numRows];
    Double[] doubles = new Double[numRows];
    String[] lowCardStrs = new String[numRows];
    String[] highCardStrs = new String[numRows];
    BigInteger[] dec128 = new BigInteger[numRows];

    for (int i = 0; i < numRows; i++) {
      ints[i] = (i % 7 == 0) ? null : (10000 + (i % 200));
      longs[i] = (i == 0) ? Long.MIN_VALUE : (i == 1 ? Long.MAX_VALUE : (1000000L + i));
      doubles[i] = (i % 50) * 0.25;
      lowCardStrs[i] = (i % 11 == 0) ? null : ("CAT_" + (i % 10));
      highCardStrs[i] = (i % 13 == 0) ? null
          : ("compressible_payload_string_row_" + i + "_suffix_value");
      dec128[i] = (i % 9 == 0) ? null
          : BigInteger.valueOf(i * 123L - 50000L);
    }

    try (ColumnVector c0 = ColumnVector.fromBoxedInts(ints);
         ColumnVector c1 = ColumnVector.fromBoxedLongs(longs);
         ColumnVector c2 = ColumnVector.fromBoxedDoubles(doubles);
         ColumnVector c3 = ColumnVector.fromStrings(lowCardStrs);
         ColumnVector c4 = ColumnVector.fromStrings(highCardStrs);
         ColumnVector c5 = ColumnVector.decimalFromBigInt(-2, dec128)) {
      return new Table(c0, c1, c2, c3, c4, c5);
    }
  }

  @Test
  public void testRoundtripKudoFramedWithRealHeaderReadAndUcxDeviceBuffers() throws IOException {
    int numRows = 4096;
    int[] splits = new int[]{0, 513, 513, 2048, 3500};
    try (Table input = buildTestTable(numRows)) {
      assertTrue(ColPackShuffle.isTableSupported(input));
      ColumnVector[] inputCols = new ColumnVector[input.getNumberOfColumns()];
      DType[] dtypes = new DType[input.getNumberOfColumns()];
      for (int i = 0; i < dtypes.length; i++) {
        inputCols[i] = input.getColumn(i);
        dtypes[i] = inputCols[i].getType();
      }
      assertTrue(ColPackShuffle.areColumnsSupported(inputCols));

      // 1. Kudo-framed MULTITHREADED path parsed through real KudoTableHeader.readFrom
      DeviceMemoryBuffer[] kudoBufs = ColPackShuffle.splitAndEncodeToDevice(input, true, splits);
      try {
        DeviceMemoryBuffer dData = kudoBufs[0];
        DeviceMemoryBuffer dOffs = kudoBufs[1];
        int nParts = splits.length + 1;
        long[] hOffs = new long[nParts + 1];
        try (HostMemoryBuffer hOffBuf = HostMemoryBuffer.allocate(dOffs.getLength());
             HostMemoryBuffer hDataBuf = HostMemoryBuffer.allocate(dData.getLength())) {
          hOffBuf.copyFromDeviceBuffer(dOffs);
          hDataBuf.copyFromDeviceBuffer(dData);
          for (int i = 0; i <= nParts; i++) {
            hOffs[i] = hOffBuf.getLong(i * 8L);
          }

          List<byte[]> payloads = new ArrayList<>();
          long alignedTotal = 0L;
          int prevRow = 0;
          for (int p = 0; p < nParts; p++) {
            int endRow = (p < splits.length) ? splits[p] : numRows;
            int expectedRows = endRow - prevRow;
            long plen = hOffs[p + 1] - hOffs[p];
            if (expectedRows == 0) {
              assertEquals(0L, plen);
            } else {
              byte[] rawPart = new byte[(int) plen];
              hDataBuf.getBytes(rawPart, 0, hOffs[p], (int) plen);
              DataInputStream din = new DataInputStream(new ByteArrayInputStream(rawPart));
              Optional<KudoTableHeader> optHdr = KudoTableHeader.readFrom(din);
              assertTrue(optHdr.isPresent());
              KudoTableHeader hdr = optHdr.get();
              assertTrue(hdr.isColPack(), "Expected KCPK outer framing on ColPack partition");
              assertEquals(expectedRows, hdr.getNumRows());
              assertEquals(dtypes.length, hdr.getNumColumns());
              assertEquals(plen - hdr.getSerializedSize(), hdr.getTotalDataLen());
              byte[] payload = new byte[hdr.getTotalDataLen()];
              din.readFully(payload);
              payloads.add(payload);
              alignedTotal += (payload.length + 7L) & ~7L;
            }
            prevRow = endRow;
          }

          long[] frameOffs = new long[payloads.size() + 1];
          long cur = 0L;
          for (int i = 0; i < payloads.size(); i++) {
            frameOffs[i] = cur;
            cur += (payloads.get(i).length + 7L) & ~7L;
          }
          frameOffs[payloads.size()] = cur;
          assertEquals(alignedTotal, cur);

          try (HostMemoryBuffer stagedHost = HostMemoryBuffer.allocate(alignedTotal);
               DeviceMemoryBuffer stagedDev = DeviceMemoryBuffer.allocate(alignedTotal)) {
            for (int i = 0; i < payloads.size(); i++) {
              byte[] pl = payloads.get(i);
              stagedHost.setBytes(frameOffs[i], pl, 0, pl.length);
            }
            stagedDev.copyFromHostBuffer(stagedHost);
            try (Table decoded = ColPackShuffle.assembleAndDecodeFromDevice(
                stagedHost, stagedDev, frameOffs, dtypes)) {
              assertTablesAreEqual(input, decoded);
            }
          }
        }
      } finally {
        kudoBufs[0].close();
        kudoBufs[1].close();
      }

      // 2. Unframed UCX device buffers path
      DeviceMemoryBuffer[] ucxBufs = ColPackShuffle.splitAndEncodeToDevice(input, false, splits);
      List<DeviceMemoryBuffer> partBufs = new ArrayList<>();
      try {
        DeviceMemoryBuffer dData = ucxBufs[0];
        DeviceMemoryBuffer dOffs = ucxBufs[1];
        int nParts = splits.length + 1;
        try (HostMemoryBuffer hOffBuf = HostMemoryBuffer.allocate(dOffs.getLength())) {
          hOffBuf.copyFromDeviceBuffer(dOffs);
          for (int p = 0; p < nParts; p++) {
            long start = hOffBuf.getLong(p * 8L);
            long end = hOffBuf.getLong((p + 1) * 8L);
            long len = end - start;
            if (len > 0) {
              DeviceMemoryBuffer pb = DeviceMemoryBuffer.allocate(len);
              pb.copyFromDeviceBufferAsync(0L, dData, start, len, Cuda.DEFAULT_STREAM);
              partBufs.add(pb);
            }
          }
          Cuda.DEFAULT_STREAM.sync();
        }
        try (Table decoded = ColPackShuffle.decodeDeviceBuffers(
            partBufs.toArray(new DeviceMemoryBuffer[0]), dtypes)) {
          assertTablesAreEqual(input, decoded);
        }
      } finally {
        for (DeviceMemoryBuffer pb : partBufs) {
          pb.close();
        }
        ucxBufs[0].close();
        ucxBufs[1].close();
      }
    }
  }

  @Test
  public void testCoalescedStringOverflowThrowsCudfColumnSizeOverflowException() {
    // 1,048,576 rows of a constant 1 KiB string compresses via DICT_BITPACK to ~18 KiB per frame;
    // coalescing 2 copies overflows INT32_MAX chars and must throw CudfColumnSizeOverflowException.
    int n = 1 << 20;
    char[] chars = new char[1024];
    Arrays.fill(chars, 'X');
    String oneKib = new String(chars);
    try (ai.rapids.cudf.Scalar s = ai.rapids.cudf.Scalar.fromString(oneKib);
         ColumnVector col = ColumnVector.fromScalar(s, n);
         Table tbl = new Table(col)) {
      DeviceMemoryBuffer[] enc = ColPackShuffle.splitAndEncodeToDevice(tbl, false);
      try {
        DeviceMemoryBuffer dData = enc[0];
        DeviceMemoryBuffer dOffs = enc[1];
        long frameLen;
        try (HostMemoryBuffer hOff = HostMemoryBuffer.allocate(dOffs.getLength())) {
          hOff.copyFromDeviceBuffer(dOffs);
          frameLen = hOff.getLong(8L);
        }
        try (DeviceMemoryBuffer frame = DeviceMemoryBuffer.allocate(frameLen)) {
          frame.copyFromDeviceBufferAsync(0L, dData, 0L, frameLen, Cuda.DEFAULT_STREAM);
          Cuda.DEFAULT_STREAM.sync();
          assertThrows(CudfColumnSizeOverflowException.class, () -> {
            try (Table ignored = ColPackShuffle.decodeDeviceBuffers(
                new DeviceMemoryBuffer[]{frame, frame}, new DType[]{DType.STRING})) {
              fail("Expected CudfColumnSizeOverflowException");
            }
          });
        }
      } finally {
        enc[0].close();
        enc[1].close();
      }
    }
  }

  @Test
  public void testIsTableSupportedRejectsNested() {
    try (ColumnVector ints = ColumnVector.fromInts(1, 2, 3);
         ColumnVector listCol = ColumnVector.fromLists(
             new ai.rapids.cudf.HostColumnVector.ListType(true,
                 new ai.rapids.cudf.HostColumnVector.BasicType(true, DType.INT32)),
             Arrays.asList(1, 2), Arrays.asList(3), Arrays.asList());
         Table nested = new Table(ints, listCol)) {
      assertFalse(ColPackShuffle.isTableSupported(nested));
      assertFalse(ColPackShuffle.areColumnsSupported(new ColumnVector[]{ints, listCol}));
    }
  }
}
