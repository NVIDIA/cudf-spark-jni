/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
package com.nvidia.spark.rapids.jni;

import java.io.IOException;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class ZstdMemoryEstimatorTest {
  @Test void estimatesHeaderWithoutPayload() throws IOException {
    // Standard magic, unknown content size, 512 KiB history window.
    byte[] header = {0x28, (byte) 0xb5, 0x2f, (byte) 0xfd, 0, 0x48};
    assertEquals(-5, ZstdMemoryEstimator.estimateDStreamSize(header, 0));
    assertEquals(-6, ZstdMemoryEstimator.estimateDStreamSize(header, 5));
    long small = ZstdMemoryEstimator.estimateDStreamSize(header, 6);
    assertTrue(small > 512 * 1024);
    header[5] = 0x58; // 2 MiB window; no decompressed data is needed for this estimate.
    assertTrue(ZstdMemoryEstimator.estimateDStreamSize(header, 6) > small);
    assertTrue(ZstdMemoryEstimator.versionNumber() > 0);
  }

  @Test void rejectsInvalidArgumentsAndMagic() {
    assertThrows(NullPointerException.class,
        () -> ZstdMemoryEstimator.estimateDStreamSize(null, 0));
    assertThrows(IllegalArgumentException.class,
        () -> ZstdMemoryEstimator.estimateDStreamSize(new byte[18], 19));
    assertThrows(IllegalArgumentException.class,
        () -> ZstdMemoryEstimator.estimateDStreamSize(new byte[1], 6));
    assertThrows(IOException.class,
        () -> ZstdMemoryEstimator.estimateDStreamSize(new byte[18], 18));
  }
}
