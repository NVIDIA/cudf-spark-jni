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

package ai.rapids.cudf;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;

import java.util.concurrent.CountDownLatch;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

public class PageableMemoryPoolTest {
  @AfterEach
  public void tearDown() {
    PageableMemoryPool.shutdown();
  }

  @Test
  public void allocationAndExhaustion() {
    assertFalse(PageableMemoryPool.isInitialized());
    assertNull(PageableMemoryPool.tryAllocate(1));
    PageableMemoryPool.initialize(1024 * 1024, 2);
    assertTrue(PageableMemoryPool.isInitialized());
    assertEquals(1024 * 1024, PageableMemoryPool.getTotalPoolSizeBytes());
    try (HostMemoryBuffer buffer = PageableMemoryPool.tryAllocate(1024)) {
      assertNotNull(buffer);
      assertNull(PageableMemoryPool.tryAllocate(2 * 1024 * 1024));
    }
  }

  @Test
  public void alignedAllocationsAreAlignedAndFreeTheirPadding() {
    long poolSize = 1024 * 1024;
    PageableMemoryPool.initialize(poolSize, 2);

    // Push the next free block off a 4 KiB boundary.
    try (HostMemoryBuffer small = PageableMemoryPool.tryAllocate(256);
         HostMemoryBuffer a = PageableMemoryPool.tryAllocate(5000, 4096);
         HostMemoryBuffer b = PageableMemoryPool.tryAllocate(8192, 4096)) {
      assertNotNull(a);
      assertNotNull(b);
      assertEquals(0, a.getAddress() % 4096);
      assertEquals(0, b.getAddress() % 4096);
    }

    // Everything was returned, padding included.
    try (HostMemoryBuffer whole = PageableMemoryPool.tryAllocate(poolSize)) {
      assertNotNull(whole);
    }
    assertThrows(IllegalArgumentException.class, () -> PageableMemoryPool.tryAllocate(10, 3000));
  }

  @Test
  @Timeout(60)
  public void shutdownWhileAllocatingAndFreeing() throws InterruptedException {
    PageableMemoryPool.initialize(64 * 1024 * 1024, 2);
    assertTrue(PageableMemoryPool.isInitialized());
    AtomicReference<Throwable> failure = new AtomicReference<>();
    Thread[] workers = new Thread[8];

    // Each worker counts down after its first allocate and free, so shutdown runs while every
    // worker is using the pool.
    CountDownLatch allUsingThePool = new CountDownLatch(workers.length);
    for (int i = 0; i < workers.length; i++) {
      workers[i] = new Thread(() -> {
        boolean counted = false;
        try {
          HostMemoryBuffer buffer;
          while ((buffer = PageableMemoryPool.tryAllocate(4096)) != null) {
            buffer.close();
            if (!counted) {
              allUsingThePool.countDown();
              counted = true;
            }
          }
        } catch (IllegalStateException closed) {

          // An allocate or free that reached the pool after close().
        } catch (Throwable t) {
          failure.compareAndSet(null, t);
        } finally {
          if (!counted) {
            failure.compareAndSet(null,
                new AssertionError("a worker exited before its first allocate and free"));
            allUsingThePool.countDown();
          }
        }
      });

      // A deadlocked worker must not keep the test JVM alive after the timeout fails the test.
      workers[i].setDaemon(true);
      workers[i].start();
    }
    allUsingThePool.await();
    PageableMemoryPool.shutdown();
    for (Thread worker : workers) {
      worker.join();
    }
    assertNull(failure.get());
  }

  @Test
  public void rejectsInvalidAllocationSize() {
    assertThrows(IllegalArgumentException.class, () -> PageableMemoryPool.tryAllocate(0));
    assertThrows(IllegalArgumentException.class, () -> PageableMemoryPool.tryAllocate(-1));
  }
}
