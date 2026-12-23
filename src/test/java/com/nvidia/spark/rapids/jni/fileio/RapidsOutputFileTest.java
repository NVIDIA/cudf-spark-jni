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

package com.nvidia.spark.rapids.jni.fileio;

import ai.rapids.cudf.HostMemoryBuffer;
import org.junit.jupiter.api.Test;

import java.io.IOException;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;

public class RapidsOutputFileTest {
  @Test
  public void createHostBufferConsumerDefaultsToStreamPath() throws IOException {
    RapidsOutputFile outputFile = new RapidsOutputFile() {
      @Override
      public RapidsOutputStream create(boolean overwrite) {
        throw new AssertionError("an empty consumer result must not create the file");
      }

      @Override
      public String getPath() {
        return "test";
      }
    };
    assertFalse(outputFile.createHostBufferConsumer(true).isPresent());
    assertFalse(outputFile.createHostBufferConsumer(false).isPresent());
  }

  @Test
  public void hostBufferConsumerMetricsDefaultToZero() {
    RapidsHostBufferConsumer consumer = new RapidsHostBufferConsumer() {
      @Override
      public void handleBuffer(HostMemoryBuffer buffer, long len) {
        buffer.close();
      }

      @Override
      public void close() {
      }

      @Override
      public void abort() {
      }
    };
    assertEquals(0L, consumer.getBytesWritten());
    assertEquals(0L, consumer.getWaitTimeNanos());
    assertEquals(0L, consumer.getRequestTimeNanos());
    assertEquals(0L, consumer.getRetryCount());
    assertEquals(0L, consumer.getFailureCount());
    assertEquals(0L, consumer.getPeakRetainedBytes());
  }
}
