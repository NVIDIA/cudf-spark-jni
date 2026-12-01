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
import ai.rapids.cudf.DType;
import ai.rapids.cudf.DeviceMemoryBuffer;
import ai.rapids.cudf.HostMemoryBuffer;
import ai.rapids.cudf.NativeDepsLoader;
import ai.rapids.cudf.Table;

/**
 * GPU-native Lightweight Shuffle Format (LSHF) serializer and deserializer.
 * Compresses shuffle partitions column-by-column on the GPU (FOR256 bitpacking,
 * dictionary bitpacking, lossless decimal-scaled float ALP, and batched nvCOMP LZ4)
 * and decodes/coalesces multiple frames back into a single shared-buffer cuDF Table.
 */
public final class LshfShuffle {
  /** Little-endian "LSHF" magic word at the start of every LSHF payload frame. */
  public static final int MAGIC = 0x4648534C;

  static {
    NativeDepsLoader.loadNativeDeps();
  }

  private LshfShuffle() {}

  /**
   * Returns true if the given non-nested DType is supported by LSHF encoding/decoding.
   */
  public static boolean isTypeSupported(DType dtype) {
    if (dtype == null || dtype.isNestedType()) {
      return false;
    }
    switch (dtype.getTypeId()) {
      case INT8:
      case UINT8:
      case BOOL8:
      case INT16:
      case UINT16:
      case INT32:
      case UINT32:
      case INT64:
      case UINT64:
      case FLOAT32:
      case FLOAT64:
      case TIMESTAMP_DAYS:
      case TIMESTAMP_SECONDS:
      case TIMESTAMP_MILLISECONDS:
      case TIMESTAMP_MICROSECONDS:
      case TIMESTAMP_NANOSECONDS:
      case DURATION_DAYS:
      case DURATION_SECONDS:
      case DURATION_MILLISECONDS:
      case DURATION_MICROSECONDS:
      case DURATION_NANOSECONDS:
      case DECIMAL32:
      case DECIMAL64:
      case DECIMAL128:
      case STRING:
        return true;
      default:
        return false;
    }
  }

  /**
   * Returns true if every column in the table is supported by LSHF (including 32-bit string offsets).
   */
  public static boolean isTableSupported(Table table) {
    int numCols = table.getNumberOfColumns();
    for (int i = 0; i < numCols; i++) {
      ColumnVector cv = table.getColumn(i);
      DType dt = cv.getType();
      if (!isTypeSupported(dt)) {
        return false;
      }
      if (dt.equals(DType.STRING) && cv.getRowCount() > 0 && cv.getNumChildren() > 0) {
        try (ai.rapids.cudf.ColumnView offsets = cv.getChildColumnView(0)) {
          if (!offsets.getType().equals(DType.INT32)) {
            return false;
          }
        }
      }
    }
    return true;
  }

  /**
   * Splits {@code table} at {@code splits} and compresses each non-empty partition on the GPU.
   *
   * @param table input table to split and compress
   * @param includeKudoHeader if true, prepend a KudoTableHeader before each LSHF frame
   *                          (for MULTITHREADED / Kudo shuffle); if false, emit raw 8B-aligned
   *                          LSHF frames directly (for UCX GPU shuffle)
   * @param splits monotonically non-decreasing row split indices
   * @return array of 2 DeviceMemoryBuffers: [0] packed partition bytes, [1] int64 partition offsets
   */
  public static DeviceMemoryBuffer[] splitAndEncodeToDevice(
      Table table, boolean includeKudoHeader, int... splits) {
    DeviceMemoryBuffer[] ret = new DeviceMemoryBuffer[2];
    boolean success = false;
    try {
      long[] values = splitAndEncodeNative(table.getNativeView(), splits, includeKudoHeader);
      ret[0] = DeviceMemoryBuffer.fromRmm(values[0], values[1], values[2]);
      ret[1] = DeviceMemoryBuffer.fromRmm(values[3], values[4], values[5]);
      success = true;
      return ret;
    } finally {
      if (!success) {
        if (ret[0] != null) {
          ret[0].close();
        }
        if (ret[1] != null) {
          ret[1].close();
        }
      }
    }
  }

  /**
   * Decodes and concatenates LSHF frames staged in {@code dataDev} (with host mirror
   * {@code dataHost} for header parsing) into a single shared-buffer cuDF Table.
   */
  public static Table assembleAndDecodeFromDevice(
      HostMemoryBuffer dataHost,
      DeviceMemoryBuffer dataDev,
      long[] hostOffsets,
      DType[] dtypes) {
    int[] typeIds = new int[dtypes.length];
    int[] scales = new int[dtypes.length];
    for (int i = 0; i < dtypes.length; i++) {
      typeIds[i] = dtypes[i].getTypeId().getNativeId();
      scales[i] = dtypes[i].getScale();
    }
    KudoGpuSerializer.AssembleResult result = assembleAndDecodeNative(
        dataHost.getAddress(),
        dataDev.getAddress(),
        dataDev.getLength(),
        hostOffsets,
        typeIds,
        scales);
    return tableFromAssembleResult(result);
  }

  /**
   * Decodes and concatenates GPU-resident LSHF DeviceMemoryBuffers (e.g. received via UCX)
   * directly into a single shared-buffer cuDF Table with zero full-buffer D2H/H2D copies.
   */
  public static Table decodeDeviceBuffers(DeviceMemoryBuffer[] devBufs, DType[] dtypes) {
    long[] addrs = new long[devBufs.length];
    long[] lens = new long[devBufs.length];
    for (int i = 0; i < devBufs.length; i++) {
      addrs[i] = devBufs[i].getAddress();
      lens[i] = devBufs[i].getLength();
    }
    int[] typeIds = new int[dtypes.length];
    int[] scales = new int[dtypes.length];
    for (int i = 0; i < dtypes.length; i++) {
      typeIds[i] = dtypes[i].getTypeId().getNativeId();
      scales[i] = dtypes[i].getScale();
    }
    KudoGpuSerializer.AssembleResult result = decodeDeviceBuffersNative(addrs, lens, typeIds, scales);
    return tableFromAssembleResult(result);
  }

  private static Table tableFromAssembleResult(KudoGpuSerializer.AssembleResult result) {
    DeviceMemoryBuffer singleBuffer = DeviceMemoryBuffer.fromRmm(
        result.getBufferAddress(), result.getBufferSize(), result.getBufferHandle());
    ColumnVector[] columnVectors = new ColumnVector[result.getNumColumns()];
    try {
      long[] columnHandles = result.getColumnHandles();
      for (int i = 0; i < columnHandles.length; i++) {
        columnVectors[i] = ColumnVector.fromViewWithContiguousAllocation(
            columnHandles[i], singleBuffer);
      }
      return new Table(columnVectors);
    } finally {
      for (ColumnVector cv : columnVectors) {
        if (cv != null) {
          cv.close();
        }
      }
      if (singleBuffer != null) {
        singleBuffer.close();
      }
    }
  }

  private static native long[] splitAndEncodeNative(
      long tableView, int[] splits, boolean includeKudoHeader);

  private static native KudoGpuSerializer.AssembleResult assembleAndDecodeNative(
      long hostAddr,
      long dataDevAddr,
      long dataDevLen,
      long[] hostOffsets,
      int[] typeIds,
      int[] scales);

  private static native KudoGpuSerializer.AssembleResult decodeDeviceBuffersNative(
      long[] devAddrs, long[] devLens, int[] typeIds, int[] scales);
}
