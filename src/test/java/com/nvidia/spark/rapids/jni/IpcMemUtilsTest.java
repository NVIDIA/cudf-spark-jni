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

import ai.rapids.cudf.DeviceMemoryBuffer;
import ai.rapids.cudf.HostMemoryBuffer;
import ai.rapids.cudf.RmmCudaAsyncMemoryResource;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.net.SocketTimeoutException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

public class IpcMemUtilsTest {

  @TempDir
  Path dir;

  /** What {@code fd} refers to in this process, e.g. "socket:[1234]". */
  private static String target(int fd) throws IOException {
    return Files.readSymbolicLink(Paths.get("/proc/self/fd/" + fd)).toString();
  }

  private static boolean isOpen(int fd) {
    return Files.exists(Paths.get("/proc/self/fd/" + fd));
  }

  /** How many fds this process has open, from /proc/self/fd. */
  private static long openFdCount() throws IOException {
    try (Stream<Path> fds = Files.list(Paths.get("/proc/self/fd"))) {
      return fds.count();
    }
  }

  /** This process's uid and gid, from /proc/self/status. */
  private static int[] uidGid() throws IOException {
    int uid = -1;
    int gid = -1;
    for (String line : Files.readAllLines(Paths.get("/proc/self/status"))) {
      if (line.startsWith("Uid:")) {
        uid = Integer.parseInt(line.split("\\s+")[1]);
      } else if (line.startsWith("Gid:")) {
        gid = Integer.parseInt(line.split("\\s+")[1]);
      }
    }
    return new int[] {uid, gid};
  }

  @Test
  void sentFdArrivesWithItsPayloadAndTheSendersCredentials() throws Exception {
    String path = dir.resolve("recv.sock").toString();
    IpcMemUtils.FdReceiver listener = IpcMemUtils.listenFdReceiver(path, 16);
    try {

      // Any open fd will do as the fd to send: another listening socket.
      String otherPath = dir.resolve("other.sock").toString();
      int toSend = IpcMemUtils.listenFdReceiver(otherPath, 1).fd;
      String toSendTarget = target(toSend);
      byte[] payload = "app-1/exec-7/nonce".getBytes(StandardCharsets.UTF_8);

      IpcMemUtils.sendFd(path, payload, toSend);
      assertTrue(isOpen(toSend), "sendFd leaves the sent fd open");
      IpcMemUtils.closeFd(toSend);

      // The receiver gets its own copy, so closing the sender's fd does not affect it.
      IpcMemUtils.ReceivedFd got = IpcMemUtils.acceptFd(listener.fd, 10_000);
      assertEquals(toSendTarget, target(got.fd));
      assertArrayEquals(payload, got.payload);
      int[] ids = uidGid();
      assertEquals(Integer.parseInt(Files.readSymbolicLink(Paths.get("/proc/self")).toString()),
          got.pid);
      assertEquals(ids[0], got.uid);
      assertEquals(ids[1], got.gid);
      IpcMemUtils.closeFd(got.fd);
    } finally {
      IpcMemUtils.closeFdReceiver(listener);
    }
    assertFalse(Files.exists(Paths.get(path)), "closeFdReceiver removes the socket");
  }

  @Test
  void oneListenerAcceptsSeveralSenders() throws Exception {
    String path = dir.resolve("recv.sock").toString();
    IpcMemUtils.FdReceiver listener = IpcMemUtils.listenFdReceiver(path, 16);
    try {
      for (int i = 0; i < 3; i++) {
        String otherPath = dir.resolve("other" + i + ".sock").toString();
        int toSend = IpcMemUtils.listenFdReceiver(otherPath, 1).fd;
        try {
          IpcMemUtils.sendFd(path, new byte[] {(byte) i}, toSend);
        } finally {
          IpcMemUtils.closeFd(toSend);
        }
        IpcMemUtils.ReceivedFd got = IpcMemUtils.acceptFd(listener.fd, 10_000);
        assertArrayEquals(new byte[] {(byte) i}, got.payload);
        IpcMemUtils.closeFd(got.fd);
      }
    } finally {
      IpcMemUtils.closeFdReceiver(listener);
    }
  }

  /**
   * Send {@code ROUNDS} messages each carrying {@code numFds} fds, check that acceptFd rejects
   * every one and that the process gained fewer than {@code ROUNDS} open fds, then check that the
   * listener still accepts a valid message. Other JVM threads open and close files while this
   * runs, so the count is compared against a bound: one fd left open per rejected message would
   * exceed it.
   */
  private void rejectedMessagesLeaveNoReceivedFdOpen(int numFds) throws Exception {
    final int rounds = 32;
    String path = dir.resolve("recv.sock").toString();
    IpcMemUtils.FdReceiver listener = IpcMemUtils.listenFdReceiver(path, 1);
    IpcMemUtils.FdReceiver[] toSend = new IpcMemUtils.FdReceiver[numFds + 1];
    try {
      for (int i = 0; i < toSend.length; i++) {
        toSend[i] = IpcMemUtils.listenFdReceiver(dir.resolve("other" + i + ".sock").toString(), 1);
      }
      int[] fds = new int[numFds];
      for (int i = 0; i < numFds; i++) {
        fds[i] = toSend[i].fd;
      }
      long before = openFdCount();
      for (int r = 0; r < rounds; r++) {
        IpcMemUtils.sendFdsForTest(path, new byte[] {1}, fds);
        assertThrows(IOException.class, () -> IpcMemUtils.acceptFd(listener.fd, 10_000));
      }
      long gained = openFdCount() - before;
      assertTrue(gained < rounds,
          "acceptFd left received fds open: " + gained + " more after " + rounds + " messages");

      IpcMemUtils.sendFd(path, new byte[] {2}, toSend[numFds].fd);
      IpcMemUtils.ReceivedFd got = IpcMemUtils.acceptFd(listener.fd, 10_000);
      IpcMemUtils.closeFd(got.fd);
      assertArrayEquals(new byte[] {2}, got.payload);
    } finally {
      for (IpcMemUtils.FdReceiver r : toSend) {
        if (r != null) {
          IpcMemUtils.closeFdReceiver(r);
        }
      }
      IpcMemUtils.closeFdReceiver(listener);
    }
  }

  @Test
  void messageWithNoFdIsRejected() throws Exception {
    rejectedMessagesLeaveNoReceivedFdOpen(0);
  }

  @Test
  void messageWithTwoFdsIsRejected() throws Exception {
    rejectedMessagesLeaveNoReceivedFdOpen(2);
  }

  @Test
  void messageWithThreeFdsIsRejected() throws Exception {
    rejectedMessagesLeaveNoReceivedFdOpen(3);
  }

  @Test
  void closeIsIdempotent() throws Exception {
    IpcMemUtils.FdReceiver first =
        IpcMemUtils.listenFdReceiver(dir.resolve("a.sock").toString(), 1);
    IpcMemUtils.FdReceiver second = null;
    try {
      first.close();
      // The kernel reuses the lowest free fd number, so a second close of first would close this.
      second = IpcMemUtils.listenFdReceiver(dir.resolve("b.sock").toString(), 1);
      assumeTrue(second.fd == first.fd, "another thread took the closed fd number");
      first.close();
      IpcMemUtils.closeFdReceiver(first);
      assertTrue(isOpen(second.fd), "a repeated close closed an fd it no longer owned");
    } finally {
      if (second != null) {
        second.close();
      }
    }
  }

  @Test
  void closeWakesAThreadInAcceptFd() throws Exception {
    IpcMemUtils.FdReceiver listener =
        IpcMemUtils.listenFdReceiver(dir.resolve("recv.sock").toString(), 1);
    AtomicReference<Throwable> thrown = new AtomicReference<>();
    Thread receiver = new Thread(() -> {
      try {
        IpcMemUtils.ReceivedFd got = IpcMemUtils.acceptFd(listener.fd, -1);
        IpcMemUtils.closeFd(got.fd);
        thrown.set(new AssertionError("acceptFd returned an fd"));
      } catch (Throwable t) {
        thrown.set(t);
      }
    });
    // A receiver that never wakes does not keep the JVM alive.
    receiver.setDaemon(true);
    receiver.start();
    try {
      // Time for the receiver to block in poll, with no timeout.
      Thread.sleep(500);
      assertTrue(receiver.isAlive(), "acceptFd returned before closeFdReceiver: " + thrown.get());
      long start = System.nanoTime();
      IpcMemUtils.closeFdReceiver(listener);
      receiver.join(10_000);
      long ms = (System.nanoTime() - start) / 1_000_000;
      assertFalse(receiver.isAlive(), "acceptFd still waiting 10 s after closeFdReceiver");
      assertTrue(thrown.get() instanceof IOException,
          "acceptFd ended with " + thrown.get() + " after " + ms + " ms");
    } finally {
      listener.close();
    }
  }

  @Test
  void acceptTimesOutWhenNoSenderConnects() throws Exception {
    String path = dir.resolve("recv.sock").toString();
    IpcMemUtils.FdReceiver listener = IpcMemUtils.listenFdReceiver(path, 1);
    try {
      assertThrows(SocketTimeoutException.class, () -> IpcMemUtils.acceptFd(listener.fd, 100));
    } finally {
      IpcMemUtils.closeFdReceiver(listener);
    }
  }

  @Test
  void acceptTimeoutCoversTheConnectionAndTheMessage() throws Exception {
    String path = dir.resolve("recv.sock").toString();
    IpcMemUtils.FdReceiver listener = IpcMemUtils.listenFdReceiver(path, 1);
    // Connects 400 ms into a 600 ms timeout and never sends, so the message never arrives.
    AtomicInteger conn = new AtomicInteger(-1);
    Thread sender = new Thread(() -> {
      try {
        Thread.sleep(400);
        conn.set(IpcMemUtils.connectForTest(path));
      } catch (Exception e) {
        throw new RuntimeException(e);
      }
    });
    sender.start();
    try {
      long start = System.nanoTime();
      assertThrows(SocketTimeoutException.class, () -> IpcMemUtils.acceptFd(listener.fd, 600));
      long ms = (System.nanoTime() - start) / 1_000_000;
      assertTrue(ms < 900, "acceptFd with a 600 ms timeout returned after " + ms + " ms");
    } finally {
      sender.join();
      if (conn.get() >= 0) {
        IpcMemUtils.closeFd(conn.get());
      }
      IpcMemUtils.closeFdReceiver(listener);
    }
  }

  @Test
  void acceptTimeoutMakesNoCudaContextCurrent() throws Exception {
    // The fd functions make no CUDA calls, so a thread that only receives fds, and whose accept
    // times out, still has no CUDA context afterwards.
    IpcMemUtils.FdReceiver listener =
        IpcMemUtils.listenFdReceiver(dir.resolve("recv.sock").toString(), 1);
    AtomicLong ctx = new AtomicLong(-1);
    AtomicReference<Throwable> failure = new AtomicReference<>();
    Thread receiver = new Thread(() -> {
      try {
        assertThrows(SocketTimeoutException.class, () -> IpcMemUtils.acceptFd(listener.fd, 50));
        ctx.set(IpcMemUtils.currentCudaContextForTest());
      } catch (Throwable t) {
        failure.set(t);
      }
    });
    receiver.start();
    receiver.join();
    try {
      assertNull(failure.get());
      assertEquals(0L, ctx.get(), "a timed-out acceptFd left a CUDA context current");
    } finally {
      IpcMemUtils.closeFdReceiver(listener);
    }
  }

  @Test
  void acceptThatLosesTheConnectionToAnotherThreadTimesOut() throws Exception {
    // Two threads wait on one listener and one connection arrives. Both are woken, one accepts
    // it, and the other must still return when its timeout passes.
    String path = dir.resolve("recv.sock").toString();
    IpcMemUtils.FdReceiver listener = IpcMemUtils.listenFdReceiver(path, 4);
    IpcMemUtils.FdReceiver other =
        IpcMemUtils.listenFdReceiver(dir.resolve("other.sock").toString(), 1);
    AtomicInteger received = new AtomicInteger();
    AtomicInteger timedOut = new AtomicInteger();
    AtomicReference<Throwable> failure = new AtomicReference<>();
    Runnable accept = () -> {
      try {
        IpcMemUtils.ReceivedFd got = IpcMemUtils.acceptFd(listener.fd, 1000);
        IpcMemUtils.closeFd(got.fd);
        received.incrementAndGet();
      } catch (SocketTimeoutException e) {
        timedOut.incrementAndGet();
      } catch (Throwable t) {
        failure.set(t);
      }
    };
    Thread first = new Thread(accept);
    Thread second = new Thread(accept);
    first.start();
    second.start();
    try {
      Thread.sleep(200);
      IpcMemUtils.sendFd(path, new byte[] {1}, other.fd);
      first.join(3000);
      second.join(3000);
      boolean hung = first.isAlive() || second.isAlive();
      if (hung) {
        // Unblock the thread stuck in accept so the test can finish.
        IpcMemUtils.sendFd(path, new byte[] {2}, other.fd);
        first.join();
        second.join();
      }
      assertFalse(hung, "an acceptFd that lost the connection did not return by its timeout");
      assertNull(failure.get());
      assertEquals(1, received.get());
      assertEquals(1, timedOut.get());
    } finally {
      IpcMemUtils.closeFdReceiver(other);
      IpcMemUtils.closeFdReceiver(listener);
    }
  }

  @Test
  void listenReplacesAStaleSocketThisUserLeftBehind() throws Exception {
    String path = dir.resolve("recv.sock").toString();

    // Closing the listener without closeFdReceiver leaves its socket file behind, as a crash would.
    IpcMemUtils.FdReceiver first = IpcMemUtils.listenFdReceiver(path, 1);
    IpcMemUtils.closeFd(first.fd);
    assertTrue(Files.exists(Paths.get(path)));

    IpcMemUtils.FdReceiver second = IpcMemUtils.listenFdReceiver(path, 1);
    try {
      String otherPath = dir.resolve("other.sock").toString();
      int toSend = IpcMemUtils.listenFdReceiver(otherPath, 1).fd;
      try {
        IpcMemUtils.sendFd(path, new byte[] {1}, toSend);
      } finally {
        IpcMemUtils.closeFd(toSend);
      }
      IpcMemUtils.ReceivedFd got = IpcMemUtils.acceptFd(second.fd, 10_000);
      IpcMemUtils.closeFd(got.fd);
    } finally {
      IpcMemUtils.closeFdReceiver(second);
    }
  }

  @Test
  void closingAReplacedListenerLeavesTheNewSocketInPlace() throws Exception {
    String path = dir.resolve("recv.sock").toString();
    IpcMemUtils.FdReceiver first = IpcMemUtils.listenFdReceiver(path, 1);
    // A second listener at the same path replaces the first one's socket file.
    IpcMemUtils.FdReceiver second = IpcMemUtils.listenFdReceiver(path, 1);
    try {
      IpcMemUtils.closeFdReceiver(first);
      assertTrue(Files.exists(Paths.get(path)),
          "closing the first listener removed the second's socket");

      int toSend = IpcMemUtils.listenFdReceiver(dir.resolve("other.sock").toString(), 1).fd;
      try {
        IpcMemUtils.sendFd(path, new byte[] {1}, toSend);
      } finally {
        IpcMemUtils.closeFd(toSend);
      }
      IpcMemUtils.ReceivedFd got = IpcMemUtils.acceptFd(second.fd, 10_000);
      IpcMemUtils.closeFd(got.fd);
    } finally {
      IpcMemUtils.closeFdReceiver(second);
    }
    assertFalse(Files.exists(Paths.get(path)), "closing the second listener removes its socket");
  }

  @Test
  void listenDoesNotRemoveAFileThatIsNotASocket() throws Exception {
    Path p = dir.resolve("data.bin");
    Files.write(p, new byte[] {1, 2, 3});
    assertThrows(IOException.class, () -> IpcMemUtils.listenFdReceiver(p.toString(), 1));
    assertArrayEquals(new byte[] {1, 2, 3}, Files.readAllBytes(p));
  }

  @Test
  void sendWithNoListenerThrowsAndLeavesTheFdOpen() throws Exception {
    String otherPath = dir.resolve("other.sock").toString();
    int toSend = IpcMemUtils.listenFdReceiver(otherPath, 1).fd;
    String before = target(toSend);
    assertThrows(IOException.class,
        () -> IpcMemUtils.sendFd(dir.resolve("nobody.sock").toString(), new byte[] {1}, toSend));
    assertEquals(before, target(toSend));
    IpcMemUtils.closeFd(toSend);
  }

  @Test
  void sendRejectsANegativeFdWithoutConnecting() throws Exception {
    String path = dir.resolve("recv.sock").toString();
    IpcMemUtils.FdReceiver listener = IpcMemUtils.listenFdReceiver(path, 1);
    try {
      assertThrows(IllegalArgumentException.class,
          () -> IpcMemUtils.sendFd(path, new byte[] {1}, -1));
      // Nothing connected, so the listener has nothing to accept.
      assertThrows(SocketTimeoutException.class, () -> IpcMemUtils.acceptFd(listener.fd, 100));
    } finally {
      IpcMemUtils.closeFdReceiver(listener);
    }
  }

  @Test
  void closeFdClosesTheFdAndRejectsOneThatIsNotOpen() throws Exception {
    int fd = IpcMemUtils.listenFdReceiver(dir.resolve("other.sock").toString(), 1).fd;
    assertTrue(isOpen(fd));
    IpcMemUtils.closeFd(fd);
    assertFalse(isOpen(fd));
    assertThrows(IOException.class, () -> IpcMemUtils.closeFd(fd));
  }

  @Test
  void invalidArgumentsAreRejected() {
    StringBuilder sb = new StringBuilder(dir.toString()).append('/');
    while (sb.length() < 200) {
      sb.append('x');
    }
    String path = dir.resolve("recv.sock").toString();
    assertThrows(IllegalArgumentException.class, () -> IpcMemUtils.listenFdReceiver(sb.toString(), 1));
    assertThrows(IllegalArgumentException.class,
        () -> IpcMemUtils.sendFd(sb.toString(), new byte[] {1}, 0));
    assertThrows(IllegalArgumentException.class, () -> IpcMemUtils.sendFd(path, new byte[0], 0));
    assertThrows(IllegalArgumentException.class,
        () -> IpcMemUtils.sendFd(path, new byte[IpcMemUtils.MAX_PAYLOAD + 1], 0));
    assertThrows(IllegalArgumentException.class,
        () -> IpcMemUtils.sendFdsForTest(path, new byte[] {1}, new int[] {0, 0, 0, 0}));
  }

  @Test
  void listenRejectsABacklogBelowOne() {
    String path = dir.resolve("recv.sock").toString();
    assertThrows(IllegalArgumentException.class, () -> IpcMemUtils.listenFdReceiver(path, 0));
    assertThrows(IllegalArgumentException.class, () -> IpcMemUtils.listenFdReceiver(path, -1));
  }

  @Test
  void emptyPathAndPathWithNulAreRejected() {
    // An empty path would bind an abstract-namespace socket, and a NUL would cut the path short.
    String withNul = dir + "/a\0b.sock";
    assertThrows(IllegalArgumentException.class, () -> IpcMemUtils.listenFdReceiver("", 1));
    assertThrows(IllegalArgumentException.class, () -> IpcMemUtils.listenFdReceiver(withNul, 1));
    assertThrows(IllegalArgumentException.class, () -> IpcMemUtils.sendFd("", new byte[] {1}, 0));
    assertThrows(IllegalArgumentException.class,
        () -> IpcMemUtils.sendFd(withNul, new byte[] {1}, 0));
  }

  @Test
  void pointerAttributesOfDeviceAndUnregisteredHostMemory() {
    try (DeviceMemoryBuffer dev = DeviceMemoryBuffer.allocate(256);
         HostMemoryBuffer host = HostMemoryBuffer.allocate(256, false)) {
      long[] d = IpcMemUtils.pointerAttributes(dev.getAddress());
      assertEquals(0L, d[0]);
      assertEquals(2L, d[1]);
      assertTrue(d[2] >= 0);
      long[] h = IpcMemUtils.pointerAttributes(host.getAddress());
      assertEquals(0L, h[0]);
      assertEquals(0L, h[1]);
      // h[2] is not asserted: CUDA leaves device undefined for unregistered memory and reports
      // -1 or -2 depending on pageable memory access support (HMM/ATS) on the host.
    }
  }

  @Test
  void memPoolAttributeRejectsANullPoolAndAttributesThatAreNot64Bit() {
    long size = 64L << 20;
    try (RmmCudaAsyncMemoryResource mr = new RmmCudaAsyncMemoryResource(size, size,
        RmmCudaAsyncMemoryResource.HandleType.NONE)) {
      long pool = mr.getPoolHandle();
      assertThrows(IllegalArgumentException.class,
          () -> IpcMemUtils.getMemPoolAttribute(0L, IpcMemUtils.MEM_POOL_ATTR_USED_MEM_HIGH));
      // cudaMemPoolReuseFollowEventDependencies, cudaMemPoolReuseAllowInternalDependencies and
      // cudaMemPoolAttrLocationId are int attributes.
      for (int attr : new int[] {1, 3, 11}) {
        assertThrows(IllegalArgumentException.class,
            () -> IpcMemUtils.getMemPoolAttribute(pool, attr));
      }
    }
  }

  @Test
  void memPoolAttributes() {
    long size = 64L << 20;
    try (RmmCudaAsyncMemoryResource mr = new RmmCudaAsyncMemoryResource(size, size,
        RmmCudaAsyncMemoryResource.HandleType.NONE)) {
      long pool = mr.getPoolHandle();
      assertNotEquals(0L, pool);

      // RMM allocates the initial size and frees it, and the release threshold of the same size
      // keeps it reserved. So the pool holds at least size bytes, uses none, and once used size.
      long releaseThreshold =
          IpcMemUtils.getMemPoolAttribute(pool, IpcMemUtils.MEM_POOL_ATTR_RELEASE_THRESHOLD);
      long reservedCurrent =
          IpcMemUtils.getMemPoolAttribute(pool, IpcMemUtils.MEM_POOL_ATTR_RESERVED_MEM_CURRENT);
      long reservedHigh =
          IpcMemUtils.getMemPoolAttribute(pool, IpcMemUtils.MEM_POOL_ATTR_RESERVED_MEM_HIGH);
      long usedCurrent =
          IpcMemUtils.getMemPoolAttribute(pool, IpcMemUtils.MEM_POOL_ATTR_USED_MEM_CURRENT);
      long usedHigh =
          IpcMemUtils.getMemPoolAttribute(pool, IpcMemUtils.MEM_POOL_ATTR_USED_MEM_HIGH);
      assertEquals(size, releaseThreshold);
      assertTrue(reservedCurrent >= size);
      assertTrue(reservedHigh >= reservedCurrent);
      assertEquals(0L, usedCurrent);
      assertTrue(usedHigh >= size);
    }
  }
}
