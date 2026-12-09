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
 * GPU-native Columnar Pack (ColPack v1) columnar compression and coalescing
 * decompression for flat (non-nested) Spark shuffle tables.
 *
 * Supports both Kudo-framed (MULTITHREADED, outer magic "KCPK") and unframed device-buffer
 * (UCX) shuffle paths without modifying Kudo's core split/assemble wire format ("KUD0").
 */
public final class ColPackShuffle {
  /** Little-endian inner ColPack frame magic ("CPK1"). */
  public static final int MAGIC = 0x314B5043;

  /** Current ColPack wire format version. */
  public static final int VERSION = 1;

  static {
    NativeDepsLoader.loadNativeDeps();
  }

  private ColPackShuffle() {}

  /**
   * Returns true if {@code dtype} is supported by ColPack v1.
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
   * Returns true if every column in {@code table} (including physical 32-bit string offsets) is
   * supported by ColPack v1.
   */
  public static boolean isTableSupported(Table table) {
    if (table == null || table.getNumberOfColumns() <= 0) {
      return false;
    }
    return isTableSupportedNative(table.getNativeView());
  }

  /**
   * Returns true if every column in {@code columns} (including physical 32-bit string offsets) is
   * supported by ColPack v1.
   */
  public static boolean areColumnsSupported(ColumnVector[] columns) {
    if (columns == null || columns.length == 0) {
      return false;
    }
    long[] views = new long[columns.length];
    for (int i = 0; i < columns.length; i++) {
      if (columns[i] == null) {
        return false;
      }
      views[i] = columns[i].getNativeView();
    }
    return areColumnsSupportedNative(views);
  }

  /**
   * Splits {@code table} at row indices {@code splits} and encodes each partition into a single
   * contiguous GPU buffer using ColPack v1.
   *
   * @param table               input table on GPU
   * @param includeKudoHeader   if true, prefix each non-empty partition with a KCPK KudoTableHeader
   * @param splits              sorted partition split row indices
   * @return array of 2 DeviceMemoryBuffers: [encodedData, partitionByteOffsets(int64)]
   */
  public static DeviceMemoryBuffer[] splitAndEncodeToDevice(Table table,
                                                            boolean includeKudoHeader,
                                                            int... splits) {
    DeviceMemoryBuffer[] ret = new DeviceMemoryBuffer[2];
    long[] values = splitAndEncodeToDeviceNative(table.getNativeView(), includeKudoHeader, splits);
    boolean own0 = false;
    boolean own1 = false;
    try {
      ret[0] = DeviceMemoryBuffer.fromRmm(values[0], values[1], values[2]);
      own0 = true;
      ret[1] = DeviceMemoryBuffer.fromRmm(values[3], values[4], values[5]);
      own1 = true;
      return ret;
    } catch (Throwable t) {
      if (own0 && ret[0] != null) {
        ret[0].close();
      } else if (!own0) {
        destroyDeviceBufferNative(values[2]);
      }
      if (own1 && ret[1] != null) {
        ret[1].close();
      } else if (!own1) {
        destroyDeviceBufferNative(values[5]);
      }
      throw t;
    }
  }

  /**
   * Coalesces and decodes ColPack frames staged in {@code hostData} and mirrored on GPU in
   * {@code devData} at byte offsets {@code hostOffsets} into a cuDF {@link Table}.
   */
  public static Table assembleAndDecodeFromDevice(HostMemoryBuffer hostData,
                                                  DeviceMemoryBuffer devData,
                                                  long[] hostOffsets,
                                                  DType[] dtypes) {
    int[] typeIds = new int[dtypes.length];
    int[] scales = new int[dtypes.length];
    for (int i = 0; i < dtypes.length; i++) {
      typeIds[i] = dtypes[i].getTypeId().getNativeId();
      scales[i] = dtypes[i].getScale();
    }
    KudoGpuSerializer.AssembleResult result = assembleAndDecodeFromDeviceNative(
        hostData.getAddress(), hostData.getLength(),
        devData.getAddress(), devData.getLength(),
        hostOffsets, typeIds, scales);
    return wrapAssembleResult(result);
  }

  /**
   * Decodes and coalesces a list of device-resident ColPack buffers (UCX path, no Kudo header)
   * directly into a cuDF {@link Table}.
   */
  public static Table decodeDeviceBuffers(DeviceMemoryBuffer[] buffers, DType[] dtypes) {
    long[] addrs = new long[buffers.length];
    long[] lens = new long[buffers.length];
    for (int i = 0; i < buffers.length; i++) {
      addrs[i] = buffers[i].getAddress();
      lens[i] = buffers[i].getLength();
    }
    int[] typeIds = new int[dtypes.length];
    int[] scales = new int[dtypes.length];
    for (int i = 0; i < dtypes.length; i++) {
      typeIds[i] = dtypes[i].getTypeId().getNativeId();
      scales[i] = dtypes[i].getScale();
    }
    KudoGpuSerializer.AssembleResult result = decodeDeviceBuffersNative(
        addrs, lens, typeIds, scales);
    return wrapAssembleResult(result);
  }

  private static Table wrapAssembleResult(KudoGpuSerializer.AssembleResult result) {
    long[] columnHandles = result.getColumnHandles();
    DeviceMemoryBuffer singleBuffer = null;
    ColumnVector[] columnVectors = new ColumnVector[columnHandles.length];
    int wrappedCount = 0;
    try {
      singleBuffer = DeviceMemoryBuffer.fromRmm(
          result.getBufferAddress(), result.getBufferSize(), result.getBufferHandle());
      for (int i = 0; i < columnHandles.length; i++) {
        columnVectors[i] =
            ColumnVector.fromViewWithContiguousAllocation(columnHandles[i], singleBuffer);
        wrappedCount = i + 1;
      }
      return new Table(columnVectors);
    } catch (Throwable t) {
      if (singleBuffer == null) {
        destroyDeviceBufferNative(result.getBufferHandle());
      }
      if (wrappedCount < columnHandles.length) {
        destroyColumnViewsNative(columnHandles, wrappedCount);
      }
      throw t;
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

  private static native boolean isTableSupportedNative(long tableNativeView);

  private static native boolean areColumnsSupportedNative(long[] columnNativeViews);

  private static native void destroyDeviceBufferNative(long rmmHandle);

  private static native void destroyColumnViewsNative(long[] columnHandles, int startIndex);

  private static native long[] splitAndEncodeToDeviceNative(long tableNativeView,
                                                            boolean includeKudoHeader,
                                                            int[] splits);

  private static native KudoGpuSerializer.AssembleResult assembleAndDecodeFromDeviceNative(
      long hostDataAddr, long hostDataLen,
      long devDataAddr, long devDataLen,
      long[] hostOffsets,
      int[] typeIds, int[] scales);

  private static native KudoGpuSerializer.AssembleResult decodeDeviceBuffersNative(
      long[] addrs, long[] lens, int[] typeIds, int[] scales);
}
