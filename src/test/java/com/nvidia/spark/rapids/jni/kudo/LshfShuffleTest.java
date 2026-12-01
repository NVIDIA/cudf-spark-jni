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
import ai.rapids.cudf.DType;
import ai.rapids.cudf.DeviceMemoryBuffer;
import ai.rapids.cudf.HostMemoryBuffer;
import ai.rapids.cudf.Table;
import org.junit.jupiter.api.Test;

import java.math.BigInteger;
import java.util.ArrayList;
import java.util.List;

import static ai.rapids.cudf.AssertUtils.assertTablesAreEqual;
import static org.junit.jupiter.api.Assertions.*;

public class LshfShuffleTest {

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
  public void testRoundtripKudoFramedAndUcxDeviceBuffers() {
    int numRows = 4096;
    int[] splits = new int[]{0, 513, 513, 2048, 3500};
    try (Table input = buildTestTable(numRows)) {
      assertTrue(LshfShuffle.isTableSupported(input));
      DType[] dtypes = new DType[input.getNumberOfColumns()];
      for (int i = 0; i < dtypes.length; i++) {
        dtypes[i] = input.getColumn(i).getType();
      }

      // 1. Kudo-framed MULTITHREADED path
      DeviceMemoryBuffer[] kudoBufs = LshfShuffle.splitAndEncodeToDevice(input, true, splits);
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
          int kudoHdr = 28 + (dtypes.length + 7) / 8;
          long[] frameOffs = new long[nParts + 1];
          long alignedTotal = 0L;
          for (int p = 0; p < nParts; p++) {
            frameOffs[p] = alignedTotal;
            long plen = hOffs[p + 1] - hOffs[p];
            if (plen > kudoHdr) {
              long lshfLen = plen - kudoHdr;
              alignedTotal += (lshfLen + 7L) & ~7L;
            }
          }
          frameOffs[nParts] = alignedTotal;
          try (HostMemoryBuffer stagedHost = HostMemoryBuffer.allocate(alignedTotal);
               DeviceMemoryBuffer stagedDev = DeviceMemoryBuffer.allocate(alignedTotal)) {
            for (int p = 0; p < nParts; p++) {
              long plen = hOffs[p + 1] - hOffs[p];
              if (plen > kudoHdr) {
                long lshfLen = plen - kudoHdr;
                stagedHost.copyFromHostBuffer(frameOffs[p], hDataBuf, hOffs[p] + kudoHdr, lshfLen);
                assertEquals(LshfShuffle.MAGIC, stagedHost.getInt(frameOffs[p]));
              }
            }
            stagedDev.copyFromHostBuffer(stagedHost);
            try (Table decoded = LshfShuffle.assembleAndDecodeFromDevice(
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
      DeviceMemoryBuffer[] ucxBufs = LshfShuffle.splitAndEncodeToDevice(input, false, splits);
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
        try (Table decoded = LshfShuffle.decodeDeviceBuffers(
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
  public void testIsTableSupportedRejectsNested() {
    try (ColumnVector ints = ColumnVector.fromInts(1, 2, 3);
         ColumnVector listCol = ColumnVector.fromLists(
             new ai.rapids.cudf.HostColumnVector.ListType(true,
                 new ai.rapids.cudf.HostColumnVector.BasicType(true, DType.INT32)),
             java.util.Arrays.asList(1, 2), java.util.Arrays.asList(3), java.util.Arrays.asList());
         Table nested = new Table(ints, listCol)) {
      assertFalse(LshfShuffle.isTableSupported(nested));
    }
  }
}
