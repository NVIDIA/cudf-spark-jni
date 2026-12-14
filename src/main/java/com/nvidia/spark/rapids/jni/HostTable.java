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

import ai.rapids.cudf.ColumnVector;
import ai.rapids.cudf.Cuda;
import ai.rapids.cudf.DeviceMemoryBuffer;
import ai.rapids.cudf.HostMemoryBuffer;
import ai.rapids.cudf.NativeDepsLoader;
import ai.rapids.cudf.Table;

/**
 * Represents a cudf Table but in host memory instead of device memory.
 * Table is tracked in native code as a host_table_view.
 */
public class HostTable implements AutoCloseable {

  static {
    NativeDepsLoader.loadNativeDeps();
  }

  private long nativeTableView;
  private HostMemoryBuffer hostBuffer;

  /**
   * Copies a device table to a host table asynchronously.
   * NOTE: The caller must synchronize on the stream before examining the data,
   * and equally before closing or reusing this HostTable or its host buffer, or
   * a pending D2H copy may still write into the freed or recycled memory.
   * @param table device table to copy
   * @param stream stream to use for the copy
   * @return host table
   */
  public static HostTable fromTableAsync(Table table, Cuda.Stream stream) {
    long size = bufferSize(table.getNativeView(), stream.getStream());
    long tableHandle = 0;
    HostMemoryBuffer hostBuffer = HostMemoryBuffer.allocate(size);
    try {
      tableHandle = copyFromTableAsync(table.getNativeView(),
          hostBuffer.getAddress(), hostBuffer.getLength(), stream.getStream());
    } catch (Throwable t) {
      try {
        hostBuffer.close();
      } catch (Throwable t2) {
        t.addSuppressed(t2);
      }
      throw t;
    }
    return new HostTable(tableHandle, hostBuffer);
  }

  /**
   * Copies a device table to a host table synchronously.
   * @param table device table to copy
   * @param stream stream to use for the copy
   * @return host table
   */
  public static HostTable fromTable(Table table, Cuda.Stream stream) {
    HostTable hostTable = fromTableAsync(table, stream);
    stream.sync();
    return hostTable;
  }

  /**
   * Copies a device table to a host table synchronously on the default stream.
   * @param table device table to copy
   * @return host table
   */
  public static HostTable fromTable(Table table) {
    return fromTable(table, Cuda.DEFAULT_STREAM);
  }

  private HostTable(long tableHandle, HostMemoryBuffer hostBuffer) {
    this.nativeTableView = tableHandle;
    this.hostBuffer = hostBuffer;
  }

  /**
   * Gets the address of the host_table_view for this host table.
   * NOTE: This is only valid as long as the HostTable instance is valid.
   */
  public long getNativeTableView() {
    return nativeTableView;
  }

  /**
   * Gets the host memory buffer containing the data for this host table.
   */
  public HostMemoryBuffer getHostBuffer() {
    return hostBuffer;
  }

  /**
   * Copies the host table to a device table asynchronously.
   * NOTE: The caller must synchronize on the stream before closing this instance,
   * or the copy could still be in-flight when the host memory is invalidated or reused.
   * NOTE: With Java assertions enabled, column construction validates nested/string
   * offsets and null masks on cudf's default stream, so a caller-supplied non-default
   * stream must be synchronized (or the table built on the default stream) before
   * construction when nullable nested/string columns are present.
   * @param stream stream to use for the copy
   * @return device table
   */
  public Table toTableAsync(Cuda.Stream stream) {
    long size = hostBuffer.getLength();
    Table table = null;
    // Set just before the H2D copy is submitted: once true, every unwinding path
    // must drain the stream before freeing device memory or letting the caller
    // free the host source.
    boolean submitted = false;
    try (DeviceMemoryBuffer devBuffer = DeviceMemoryBuffer.allocate(size, stream)) {
      long[] columnViewHandles = null;
      ColumnVector[] columns = null;
      boolean done = false;
      Throwable primary = null;
      try {
        submitted = true;
        devBuffer.copyFromHostBufferAsync(hostBuffer, stream);
        long hostToDevPtrOffset = devBuffer.getAddress() - hostBuffer.getAddress();
        columnViewHandles = toDeviceColumnViews(nativeTableView, hostToDevPtrOffset);
        // The handles are owned by this cleanup from here on; each slot is zeroed
        // right before the constructor adopts it, so the frees below only see
        // handles no column took over. Never free a slot unconditionally on
        // failure - the constructor may have already consumed it.
        columns = new ColumnVector[columnViewHandles.length];
        for (int i = 0; i < columnViewHandles.length; i++) {
          long viewHandle = columnViewHandles[i];
          // setting address to zero, so we don't clean it in case of an exception as it
          // will be cleaned up by the ColumnView  constructor
          columnViewHandles[i] = 0;
          columns[i] = ColumnVector.fromViewWithContiguousAllocation(viewHandle, devBuffer);
        }
        table = new Table(columns);
        // Need to synchronize before returning to ensure host copy completed, otherwise caller may
        // free and reuse the host buffer before device copy completes.
        stream.sync();
        done = true;
      } catch (Throwable t) {
        primary = t;
        throw t;
      } finally {
        if (submitted && !done) {
          // The try block threw while its own H2D copy of the host buffer is still pending
          // on the stream (fromTableAsync's D2H copies may also be in flight in general
          // usage); the frees below and the caller closing the host buffer must wait until
          // those writes complete. A failed sync must not mask the original throw.
          try {
            stream.sync();
          } catch (Throwable ignored) {
          }
        }
        // always close columns because Table incremented refcounts
        if (columns != null) {
          for (ColumnVector c : columns) {
            if (c != null) {
              try {
                c.close();
              } catch (Throwable t2) {
                if (primary != null) {
                  primary.addSuppressed(t2);
                } else {
                  throw t2;
                }
              }
            }
          }
        }
        if (!done && columnViewHandles != null) {
          for (long viewHandle : columnViewHandles) {
            if (viewHandle != 0) {
              try {
                freeDeviceColumnView(viewHandle);
              } catch (Throwable t2) {
                primary.addSuppressed(t2);
              }
            }
          }
        }
      }
    }
    return table;
  }

  /**
   * Copies the host table to a device table synchronously.
   * @param stream stream to use for the copy
   * @return device table
   */
  public Table toTable(Cuda.Stream stream) {
    Table table = toTableAsync(stream);
    stream.sync();
    return table;
  }

  /**
   * Copies the host table to a device table synchronously on the default stream.
   * @return device table
   */
  public Table toTable() {
    return toTable(Cuda.DEFAULT_STREAM);
  }

  @Override
  public void close() {
    try {
      freeHostTable(nativeTableView);
    } finally {
      nativeTableView = 0;
      hostBuffer.close();
      hostBuffer = null;
    }
  }

  private static native long bufferSize(long tableHandle, long stream);

  private static native long copyFromTableAsync(long tableHandle, long hostAddress, long hostSize,
                                                long stream);

  private static native long[] toDeviceColumnViews(long tableHandle, long hostToDevPtrOffset);

  private static native void freeDeviceColumnView(long columnHandle);

  private static native void freeHostTable(long tableHandle);
}
