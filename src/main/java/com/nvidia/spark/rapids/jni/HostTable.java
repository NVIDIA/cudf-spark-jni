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

import ai.rapids.cudf.AssertEmptyNulls;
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
   * NOTE: The caller must keep both the input device {@code table} and the returned
   * {@link HostTable} (and its host buffer) alive and unmodified until {@code stream} is
   * synchronized; otherwise a pending D2H copy may read freed device memory or write into freed
   * or recycled host memory.
   * <p>
   * Only the rows of each column are copied, so sliced columns are not copied whole. Sizing the
   * host buffer reads back from the device the offsets bounds of STRING columns and of sliced LIST
   * columns, and the null counts of sliced nullable columns, all in one round trip that
   * synchronizes {@code stream} once; a table needing none of these does not synchronize. The copy
   * itself does not synchronize {@code stream}: it enqueues all host copies as one batch, after
   * small temporary device buffers for sliced columns (a shifted null mask, or offsets rebased to
   * start at 0).
   * @param table device table to copy
   * @param stream stream to use for the copy
   * @return host table
   */
  public static HostTable fromTableAsync(Table table, Cuda.Stream stream) {
    long tableView = table.getNativeView();
    long[] layout = computeLayout(tableView, stream.getStream());
    long layoutHandle = layout[0];
    try {
      HostMemoryBuffer hostBuffer = HostMemoryBuffer.allocate(layout[1]);
      long tableHandle;
      try {
        tableHandle = copyFromTableAsync(tableView, layoutHandle,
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
    } finally {
      freeLayout(layoutHandle);
    }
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

  @FunctionalInterface
  interface DeviceBufferAllocator {
    DeviceMemoryBuffer allocate(long size, Cuda.Stream stream);
  }

  /**
   * Copies the host table to a device table asynchronously on the given stream.
   * NOTE: Keep this {@link HostTable} (and its host buffer), the returned {@link Table}, and
   * {@code stream} alive until {@code stream} is synchronized (on the producer thread under
   * per-thread default streams) before closing or reusing this {@link HostTable}, reading the
   * returned {@link Table} on another stream, or closing it from another thread. On failure,
   * makes a best-effort {@code stream.sync()} (plus {@code Cuda.DEFAULT_STREAM.sync()} when
   * assertions ordered validation work onto the default stream) before releasing the device
   * buffer.
   * @param stream stream to use for the copy
   * @return device table
   */
  public Table toTableAsync(Cuda.Stream stream) {
    return toTableAsync(
        stream, DeviceMemoryBuffer::allocate, stream::sync, Cuda.DEFAULT_STREAM::sync);
  }

  Table toTableAsync(Cuda.Stream stream, DeviceBufferAllocator allocator, Runnable syncStream) {
    return toTableAsync(stream, allocator, syncStream, Cuda.DEFAULT_STREAM::sync);
  }

  Table toTableAsync(Cuda.Stream stream, DeviceBufferAllocator allocator, Runnable syncStream,
                     Runnable syncDefaultStream) {
    long size = hostBuffer.getLength();
    Table table = null;
    DeviceMemoryBuffer devBuffer = null;
    long[] columnViewHandles = null;
    ColumnVector[] columns = null;
    Throwable primary = null;
    boolean orderedDefaultStream = false;
    try {
      devBuffer = allocator.allocate(size, stream);
      devBuffer.copyFromHostBufferAsync(hostBuffer, stream);
      if (AssertEmptyNulls.class.desiredAssertionStatus()
          && stream.getStream() != Cuda.DEFAULT_STREAM.getStream()) {
        // Under -ea, ColumnView.<init> runs AssertEmptyNulls.assertNullsAreEmpty on
        // Cuda.DEFAULT_STREAM; order the default stream after stream on the GPU without
        // host synchronization.
        try (Cuda.Event event = new Cuda.Event()) {
          event.record(stream);
          Cuda.DEFAULT_STREAM.waitOn(event);
          orderedDefaultStream = true;
        }
      }
      long hostToDevPtrOffset = devBuffer.getAddress() - hostBuffer.getAddress();
      columnViewHandles = toDeviceColumnViews(nativeTableView, hostToDevPtrOffset);
      columns = new ColumnVector[columnViewHandles.length];
      for (int i = 0; i < columnViewHandles.length; i++) {
        long viewHandle = columnViewHandles[i];
        // The factory may free the view before throwing; never free a handed-off handle here.
        columnViewHandles[i] = 0;
        columns[i] = ColumnVector.fromViewWithContiguousAllocation(viewHandle, devBuffer);
      }
      table = new Table(columns);
    } catch (Throwable t) {
      primary = t;
      // Even allocation failure can leave an earlier device-to-host copy pending on this stream.
      Arms.runAndSuppress(syncStream, primary);
      if (orderedDefaultStream) {
        // Under -ea, ColumnView construction may have submitted AssertEmptyNulls reads on
        // Cuda.DEFAULT_STREAM; drain it before releasing devBuffer.
        Arms.runAndSuppress(syncDefaultStream, primary);
      }
    }

    // A completed table holds its own column references.
    if (columns != null) {
      for (ColumnVector column : columns) {
        primary = Arms.closeAndCollect(column, primary);
      }
    }
    if (table == null && columnViewHandles != null) {
      for (long viewHandle : columnViewHandles) {
        if (viewHandle != 0) {
          try {
            freeDeviceColumnView(viewHandle);
          } catch (Throwable t) {
            primary = Arms.collectFailure(primary, t);
          }
        }
      }
    }
    primary = Arms.closeAndCollect(devBuffer, primary);
    if (primary != null) {
      if (table != null) {
        // A temporary close failed; drain the copy (and any -ea validation work on
        // Cuda.DEFAULT_STREAM) before table.close() drops the final buffer reference.
        Arms.runAndSuppress(syncStream, primary);
        if (orderedDefaultStream) {
          Arms.runAndSuppress(syncDefaultStream, primary);
        }
        Arms.closeAndCollect(table, primary);
      }
      Arms.rethrowUnchecked(primary);
    }
    return table;
  }

  /**
   * Copies the host table to a device table synchronously.
   * @param stream stream to use for the copy
   * @return device table
   */
  public Table toTable(Cuda.Stream stream) {
    return toTable(stream, DeviceMemoryBuffer::allocate, stream::sync);
  }

  Table toTable(Cuda.Stream stream, DeviceBufferAllocator allocator, Runnable syncStream) {
    Table table = toTableAsync(stream, allocator, syncStream);
    try {
      syncStream.run();
      return table;
    } catch (Throwable t) {
      Arms.closeAndCollect(table, t);
      throw t;
    }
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

  /** Returns {layout handle, host buffer size}. */
  private static native long[] computeLayout(long tableHandle, long stream);

  private static native long copyFromTableAsync(long tableHandle, long layoutHandle,
                                                long hostAddress, long hostSize, long stream);

  private static native void freeLayout(long layoutHandle);

  private static native long[] toDeviceColumnViews(long tableHandle, long hostToDevPtrOffset);

  private static native void freeDeviceColumnView(long columnHandle);

  private static native void freeHostTable(long tableHandle);
}
