/*
 * Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import ai.rapids.cudf.*;
import com.nvidia.spark.rapids.jni.Arms;
import com.nvidia.spark.rapids.jni.schema.Visitors;


import static java.util.Objects.requireNonNull;

/**
 * The result of merging several kudo tables into one contiguous table on the host.
 */
public class KudoHostMergeResult implements AutoCloseable {
  private final Schema schema;
  private final ColumnViewInfo[] columnInfoList;
  private HostMemoryBuffer hostBuf;

  public Schema getSchema() {
    return schema;
  }

  public ColumnViewInfo[] getColumnInfoList() {
    return columnInfoList;
  }

  public HostMemoryBuffer getHostBuf() {
    return hostBuf;
  }

  KudoHostMergeResult(Schema schema, HostMemoryBuffer hostBuf, ColumnViewInfo[] columnInfoList) {
    requireNonNull(schema, "schema is null");
    requireNonNull(columnInfoList, "columnInfoList is null");
    assert schema.getFlattenedColumnNames().length == columnInfoList.length :
        "Column offsets size does not match flattened schema size, column offsets size: " +
                columnInfoList.length + ", flattened schema size: " +
                schema.getFlattenedColumnNames().length;
    this.schema = schema;
    this.columnInfoList = columnInfoList;
    this.hostBuf = requireNonNull(hostBuf, "hostBuf is null");
  }

  @Override
  public void close() throws Exception {
    hostBuf.close();
    hostBuf = null;
  }

  /**
   * Get the length of the data in the host buffer.
   * @return the length of the data in the host buffer
   */
  public long getDataLength() {
    return hostBuf.getLength();
  }

  /**
   * Convert the host buffer into a cudf table.
   * @return the cudf table
   */
  public Table toTable() {
    return toTableStatic(hostBuf, schema, columnInfoList);
  }

  /**
   * Convert the host buffer into a cudf table synchronously on {@link Cuda#DEFAULT_STREAM}.
   * Does not close {@code hostBuf}; on failure, drains the stream before releasing device memory.
   * @param hostBuf the host buffer to convert
   * @param schema the schema of the table
   * @param columnInfoList the column info list
   * @return the cudf table
   */
  public static Table toTableStatic(HostMemoryBuffer hostBuf,
      Schema schema, ColumnViewInfo[] columnInfoList) {
    return toTableStatic(hostBuf, schema, columnInfoList, Cuda.DEFAULT_STREAM::sync);
  }

  static Table toTableStatic(HostMemoryBuffer hostBuf,
      Schema schema, ColumnViewInfo[] columnInfoList, Runnable syncStream) {
    long bytes = hostBuf.getLength();
    DeviceMemoryBuffer deviceMemBuf = DeviceMemoryBuffer.allocate(bytes);
    Table table = null;
    try {
      if (bytes > 0) {
        deviceMemBuf.copyFromHostBufferAsync(hostBuf, Cuda.DEFAULT_STREAM);
      }
      try (TableBuilder builder = new TableBuilder(columnInfoList, deviceMemBuf)) {
        table = Visitors.visitSchema(schema, builder);
      } catch (Exception e) {
        throw new RuntimeException(e);
      }
    } catch (Throwable failure) {
      if (bytes > 0) {
        // Even a failed copy submission may leave work pending; drain before freeing device memory
        // or reusing hostBuf.
        Arms.runAndSuppress(syncStream, failure);
      }
      Arms.closeAndCollect(table, failure);
      Arms.closeAndCollect(deviceMemBuf, failure);
      throw failure;
    }

    try {
      syncStream.run();
    } catch (Throwable failure) {
      Arms.closeAndCollect(table, failure);
      Arms.closeAndCollect(deviceMemBuf, failure);
      throw failure;
    }

    try {
      deviceMemBuf.close();
    } catch (Throwable failure) {
      Arms.closeAndCollect(table, failure);
      throw failure;
    }
    return table;
  }

  @Override
  public String toString() {
    return "HostMergeResult{" +
        "columnOffsets=" + columnInfoList +
        ", hostBuf length =" + hostBuf.getLength() +
        '}';
  }
}
