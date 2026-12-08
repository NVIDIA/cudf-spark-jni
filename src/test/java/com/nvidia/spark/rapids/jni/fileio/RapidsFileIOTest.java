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

import org.junit.jupiter.api.Test;

import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.assertEquals;

public class RapidsFileIOTest {
  @Test
  public void defaultCloseIsNoOp() throws Exception {
    RapidsFileIO fileIO = path -> {
      throw new UnsupportedOperationException("not used");
    };
    try (RapidsFileIO io = fileIO) {
      assertEquals(fileIO, io);
    }
    fileIO.close();
  }

  @Test
  public void tryWithResourcesClosesImplementation() throws Exception {
    AtomicInteger closed = new AtomicInteger();
    try (RapidsFileIO io = new RapidsFileIO() {
      @Override
      public RapidsInputFile newInputFile(String path) {
        throw new UnsupportedOperationException("not used");
      }

      @Override
      public void close() {
        closed.incrementAndGet();
      }
    }) {
      assertEquals(0, closed.get());
    }
    assertEquals(1, closed.get());
  }
}
