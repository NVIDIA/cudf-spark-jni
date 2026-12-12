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

  @FunctionalInterface
  interface DeviceBufferAllocator {
    DeviceMemoryBuffer allocate(long size, Cuda.Stream stream);
  }

  /**
   * Copies the host table to a device table asynchronously on the given stream.
   * NOTE: The caller must synchronize {@code stream} before closing or reusing this
   * {@link HostTable} (or its host buffer), and before reading the returned {@link Table}
   * on any other stream. On failure, this method attempts a best-effort {@code stream.sync()}
   * before releasing the device buffer and unwinding.
   * @param stream stream to use for the copy
   * @return device table
   */
  public Table toTableAsync(Cuda.Stream stream) {
    return toTableAsync(stream, DeviceMemoryBuffer::allocate, stream::sync);
  }

  Table toTableAsync(Cuda.Stream stream, DeviceBufferAllocator allocator, Runnable syncStream) {
    long size = hostBuffer.getLength();
    Table table = null;
    DeviceMemoryBuffer devBuffer = null;
    long[] columnViewHandles = null;
    ColumnVector[] columns = null;
    boolean done = false;
    Throwable primary = null;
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
        }
      }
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
        // will be cleaned up by the ColumnView constructor
        columnViewHandles[i] = 0;
        columns[i] = ColumnVector.fromViewWithContiguousAllocation(viewHandle, devBuffer);
      }
      table = new Table(columns);
      done = true;
    } catch (Throwable t) {
      primary = t;
      throw t;
    } finally {
      Throwable cleanupErr = null;
      if (!done) {
        // Allocation, H2D submission, event ordering, or table construction threw; drain
        // any pending work on stream before freeing devBuffer or unwinding. Never mask
        // the primary throw.
        try {
          syncStream.run();
        } catch (Throwable t2) {
          cleanupErr = recordCleanupError(primary, cleanupErr, t2);
        }
      }
      // always close columns because Table incremented refcounts
      if (columns != null) {
        for (ColumnVector c : columns) {
          if (c != null) {
            try {
              c.close();
            } catch (Throwable t2) {
              cleanupErr = recordCleanupError(primary, cleanupErr, t2);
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
              cleanupErr = recordCleanupError(primary, cleanupErr, t2);
            }
          }
        }
      }
      if (devBuffer != null) {
        try {
          devBuffer.close();
        } catch (Throwable t2) {
          cleanupErr = recordCleanupError(primary, cleanupErr, t2);
        }
      }
      if (primary == null && cleanupErr != null) {
        // done == true succeeded, so the H2D copy may still be in flight; drain stream
        // before table.close() drops the final refcount on devBuffer.
        try {
          syncStream.run();
        } catch (Throwable t2) {
          cleanupErr = recordCleanupError(primary, cleanupErr, t2);
        }
        if (table != null) {
          try {
            table.close();
          } catch (Throwable t2) {
            cleanupErr = recordCleanupError(primary, cleanupErr, t2);
          }
        }
        if (cleanupErr instanceof Error) {
          throw (Error) cleanupErr;
        }
        throw (RuntimeException) cleanupErr;
      }
    }
    return table;
  }

  /**
   * Attaches a cleanup failure to {@code primary} when one is already propagating, or otherwise
   * records it as (or suppresses it onto) {@code cleanupErr}. Ignores self-suppression.
   */
  private static Throwable recordCleanupError(
      Throwable primary, Throwable cleanupErr, Throwable err) {
    if (primary != null) {
      if (err != primary) {
        primary.addSuppressed(err);
      }
      return cleanupErr;
    }
    if (cleanupErr == null) {
      return err;
    }
    if (err != cleanupErr) {
      cleanupErr.addSuppressed(err);
    }
    return cleanupErr;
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
      try {
        table.close();
      } catch (Throwable t2) {
        t.addSuppressed(t2);
      }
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

  private static native long bufferSize(long tableHandle, long stream);

  private static native long copyFromTableAsync(long tableHandle, long hostAddress, long hostSize,
                                                long stream);

  private static native long[] toDeviceColumnViews(long tableHandle, long hostToDevPtrOffset);

  private static native void freeDeviceColumnView(long columnHandle);

  private static native void freeHostTable(long tableHandle);
}
