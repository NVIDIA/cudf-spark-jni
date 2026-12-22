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

import ai.rapids.cudf.NativeDepsLoader;

import java.io.IOException;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Utilities for sharing device memory between processes on the same host.
 *
 * <ul>
 *   <li>File descriptor passing over a Unix domain socket. A CUDA memory pool is shared this
 *       way: the exporting process gets a POSIX fd from {@code Cuda.memPoolExportToPosixFd}, and
 *       the importing process needs its own copy of that fd for
 *       {@code Cuda.memPoolImportFromPosixFd}. An fd number has no meaning in another process,
 *       so it is sent with {@code SCM_RIGHTS}, and the kernel installs a duplicate in the
 *       receiver. The receiver keeps one {@code SOCK_SEQPACKET} listening socket open with
 *       {@link #listenFdReceiver} and takes one fd per connection with {@link #acceptFd}. Each
 *       sender connects with {@link #sendFd} and sends a payload and an fd in one message.
 *       {@link #acceptFd} returns the payload and the sender's pid, uid and gid
 *       ({@code SO_PEERCRED}). Whether to accept the fd is the caller's decision.</li>
 *   <li>Memory pool and pointer attributes, for diagnostics.</li>
 * </ul>
 *
 * <p><b>Caller contract.</b> Every fd this class returns or takes is a plain POSIX fd. The caller
 * owns it and closes it exactly once. After an fd is closed, the process can reuse its number for
 * any file it opens next, so closing the same number again can close an unrelated file.
 * <ul>
 *   <li>{@link #listenFdReceiver} returns an {@link FdReceiver}: a listening socket and the socket
 *       file it created at the path. The caller owns both and releases them with
 *       {@link #closeFdReceiver}.</li>
 *   <li>{@link #acceptFd} returns a {@link ReceivedFd} whose fd the caller owns. The caller
 *       either closes it with {@link #closeFd} or passes it to a call that takes ownership, such
 *       as {@code Cuda.memPoolImportFromPosixFd}, which closes it. When {@link #acceptFd}
 *       throws, no received fd is left open.</li>
 *   <li>{@link #sendFd} does not close the fd it sends, whether or not it throws. The caller
 *       closes it with {@link #closeFd} after {@link #sendFd} returns or throws, for example in
 *       a {@code finally} block. The receiver gets its own copy, so closing the sender's fd does
 *       not affect the receiver.</li>
 *   <li>{@link #closeFd} releases the fd even when it throws, so the caller does not retry it.</li>
 * </ul>
 *
 * <p><b>Security.</b> This class passes fds between processes. Which fds to trust is the
 * caller's decision.
 * <ul>
 *   <li>Directory. Create the socket in a directory that only the receiver's user can write.
 *       To connect, a sender needs search permission on every directory in the path and write
 *       permission on the socket file ({@code unix(7)}). A new socket file has mode 0777 minus the
 *       umask; the receiver sets its mode or group to let senders of other users connect.</li>
 *   <li>{@link #listenFdReceiver} checks the path, removes a stale socket of this user and
 *       binds. These steps are not atomic, and {@link #closeFdReceiver} also checks the socket
 *       file before removing it. Only a process that can write the directory can race them, and
 *       under the rule above that is a process of the receiver's own user.</li>
 *   <li>Sender. {@link #sendFd} does not check which process listens at the path: whoever
 *       listens there receives the fd. The sender takes the path from a source it trusts, for
 *       example a reply on an authenticated channel, and the directory rule keeps other users
 *       from listening at it.</li>
 *   <li>Receiver. {@link #acceptFd} reports the sender's pid, uid and gid as the kernel recorded
 *       them at connect ({@code SO_PEERCRED}). Comparing the uid or gid with an expected value
 *       tells senders apart only when they run as a different user than other local processes.
 *       The pid does not identify a sender, because pids are reused. To tie a received fd to one
 *       request, the receiver can require a payload that only that request's sender knows, such
 *       as a nonce it sent the sender over an authenticated channel.</li>
 * </ul>
 */
public final class IpcMemUtils {
  static {
    NativeDepsLoader.loadNativeDeps();
  }

  private IpcMemUtils() {}

  // ---- File descriptor passing ----

  /** Largest payload {@link #sendFd} sends and {@link #acceptFd} receives. */
  public static final int MAX_PAYLOAD = 4096;

  /** An fd received by {@link #acceptFd}, with the payload and the sender's credentials. */
  public static final class ReceivedFd {
    /** The received fd. The caller owns it. */
    public final int fd;
    /** The bytes sent with the fd. */
    public final byte[] payload;
    /** The sender's pid, as the kernel recorded it at connect. */
    public final int pid;
    /**
     * The sender's uid, as the kernel recorded it at connect. The kernel's uid is an unsigned
     * 32-bit value, so a uid of 2^31 or more appears here as a negative int; use
     * {@link Integer#toUnsignedLong} to read it.
     */
    public final int uid;
    /**
     * The sender's gid, as the kernel recorded it at connect. The kernel's gid is an unsigned
     * 32-bit value, so a gid of 2^31 or more appears here as a negative int; use
     * {@link Integer#toUnsignedLong} to read it.
     */
    public final int gid;

    // Called from native code by acceptFd.
    ReceivedFd(int fd, byte[] payload, int pid, int uid, int gid) {
      this.fd = fd;
      this.payload = payload;
      this.pid = pid;
      this.uid = uid;
      this.gid = gid;
    }
  }

  /**
   * A listening socket from {@link #listenFdReceiver} and the socket file it created. Pass
   * {@link #fd} to {@link #acceptFd}, and release both with {@link #close} or
   * {@link #closeFdReceiver}.
   */
  public static final class FdReceiver implements AutoCloseable {
    /** The listening socket's fd. */
    public final int fd;
    /** The path of the socket file. */
    public final String path;
    // The device and inode of the socket file this listener created, so closeFdReceiver
    // removes only that file.
    final long dev;
    final long ino;
    private final AtomicBoolean closed = new AtomicBoolean();

    FdReceiver(int fd, String path, long dev, long ino) {
      this.fd = fd;
      this.path = path;
      this.dev = dev;
      this.ino = ino;
    }

    /**
     * Same as {@link IpcMemUtils#closeFdReceiver}. A second call does nothing.
     *
     * @throws IOException if the socket file cannot be checked or removed
     */
    @Override
    public void close() throws IOException {
      if (closed.compareAndSet(false, true)) {
        closeFdReceiver0(fd, path, dev, ino);
      }
    }
  }

  /**
   * Create an {@code AF_UNIX} {@code SOCK_SEQPACKET} socket listening at {@code path}. A socket
   * at {@code path} owned by this process's user is removed first, without checking whether a
   * process is still listening on it: the caller chooses a path no other live listener uses. Any
   * other file at {@code path} is left in place and the call fails. Permissions on the socket file
   * are the caller's to set. See the Security section of the class documentation.
   *
   * @param path the socket path: not empty, without NUL, and shorter than {@code sun_path} (108
   *     bytes on Linux)
   * @param backlog the {@code listen(2)} backlog, at least 1: the number of connections that can
   *     wait between a sender's {@code connect} and {@link #acceptFd} taking them. When the queue
   *     is full, {@link #sendFd} blocks in {@code connect} until a connection is accepted. The
   *     kernel caps it at {@code net.core.somaxconn}.
   * @return the listening socket and the socket file it created, for {@link #acceptFd} and
   *     {@link #closeFdReceiver}
   * @throws java.io.IOException if a file other than this user's socket is at {@code path}, or
   *     the socket cannot be created, bound or put in listening state
   */
  public static FdReceiver listenFdReceiver(String path, int backlog) throws IOException {
    long[] r = listenFdReceiver0(path, backlog);
    try {
      return new FdReceiver((int) r[0], path, r[1], r[2]);
    } catch (Throwable t) {
      try {
        closeFdReceiver0((int) r[0], path, r[1], r[2]);
      } catch (Throwable suppressed) {
        t.addSuppressed(suppressed);
      }
      throw t;
    }
  }

  private static native long[] listenFdReceiver0(String path, int backlog)
      throws IOException;

  /**
   * Remove the socket file of {@code receiver} if the file at {@code receiver.path} is still the
   * one {@link #listenFdReceiver} created, then close the listening socket. A socket another
   * listener created at the same path since then is left in place. The file is identified by the
   * device and inode recorded when it was created, compared again just before it is removed. No
   * system call removes a file only if it is a given inode, so a file replaced between that
   * comparison and the removal is still removed. To rule this out, run at most one listener per
   * path at a time. A second call on the same receiver does nothing. See the Security section of
   * the class documentation.
   *
   * @param receiver the listener to close
   * @throws java.io.IOException if the socket file cannot be checked or removed. The listening
   *     socket is closed regardless.
   */
  public static void closeFdReceiver(FdReceiver receiver) throws IOException {
    receiver.close();
  }

  private static native void closeFdReceiver0(int listenFd, String path, long dev, long ino)
      throws IOException;

  /**
   * Accept one connection on {@code listenFd} and receive one message carrying a payload and
   * exactly one fd. The connection is closed before this returns. A connection that fails, for
   * example one closed without a message, throws and leaves {@code listenFd} listening, so a
   * caller serving many senders logs the failure and calls this again. See the Security section
   * of the class documentation.
   *
   * @param listenFd the {@link FdReceiver#fd} of a listener from {@link #listenFdReceiver}
   * @param timeoutMs the most this call waits in total, for a connection and then for its
   *     message. Negative waits without a limit.
   * @return the fd, the payload and the sender's credentials
   * @throws java.net.SocketTimeoutException if no connection or message arrives in time
   * @throws java.io.IOException if the message carries no fd or more than one, its payload is
   *     longer than {@link #MAX_PAYLOAD}, or the peer closes without sending
   */
  public static native ReceivedFd acceptFd(int listenFd, int timeoutMs) throws IOException;

  /**
   * Connect to the socket listening at {@code path} and send {@code payload} and {@code fd} in one
   * message. Does not close {@code fd}: the caller owns it whether or not this throws, and closes
   * it, for example with {@link #closeFd} in a {@code finally} block. Once this returns, the fd is
   * queued to the receiver, which gets its own copy when it calls {@link #acceptFd}, so closing
   * {@code fd} does not affect the receiver. See the Security section of the class documentation.
   *
   * @param path the path the receiver listens at, with the same limits as in
   *     {@link #listenFdReceiver}
   * @param payload 1 to {@link #MAX_PAYLOAD} bytes
   * @param fd the fd to send. It stays open.
   * @throws java.io.IOException if the connect or send fails
   */
  public static native void sendFd(String path, byte[] payload, int fd) throws IOException;

  /**
   * Test-only: connect to the socket listening at {@code path} and send {@code payload} with all
   * of {@code fds} in one message, or with no fd when {@code fds} is empty. At most three fds, so a
   * test can send more than {@link #acceptFd} takes. The fds are not closed.
   */
  static native void sendFdsForTest(String path, byte[] payload, int[] fds) throws IOException;

  /**
   * Test-only: connect to the socket listening at {@code path} without sending anything, and
   * return the connected socket's fd, which the caller closes.
   */
  static native int connectForTest(String path) throws IOException;

  /** Test-only: the CUDA context current on the calling thread, or 0 if there is none. */
  static native long currentCudaContextForTest();

  /**
   * Close {@code fd}, for example an fd from {@link #acceptFd} that the caller does not use, or an
   * fd the caller passed to {@link #sendFd}. The fd is released even if this throws.
   *
   * @param fd the fd to close
   * @throws java.io.IOException if close fails, for example because {@code fd} is not open
   */
  public static native void closeFd(int fd) throws IOException;

  // ---- Attributes ----

  /** {@code cudaMemPoolAttrReleaseThreshold}. */
  public static final int MEM_POOL_ATTR_RELEASE_THRESHOLD = 4;
  /** {@code cudaMemPoolAttrReservedMemCurrent}. */
  public static final int MEM_POOL_ATTR_RESERVED_MEM_CURRENT = 5;
  /** {@code cudaMemPoolAttrReservedMemHigh}. */
  public static final int MEM_POOL_ATTR_RESERVED_MEM_HIGH = 6;
  /** {@code cudaMemPoolAttrUsedMemCurrent}. */
  public static final int MEM_POOL_ATTR_USED_MEM_CURRENT = 7;
  /** {@code cudaMemPoolAttrUsedMemHigh}. */
  public static final int MEM_POOL_ATTR_USED_MEM_HIGH = 8;

  /**
   * {@code cudaMemPoolGetAttribute} for a 64-bit attribute of the pool at {@code memPoolHandle},
   * one of the {@code MEM_POOL_ATTR_*} values.
   */
  public static native long getMemPoolAttribute(long memPoolHandle, int attr);

  /**
   * {@code cudaPointerGetAttributes(ptr)} as {@code {rc, type, device}}. {@code rc} is the
   * {@code cudaError_t} (0 is success), {@code type} the {@code cudaMemoryType} (0 unregistered,
   * 1 host, 2 device, 3 managed) and {@code device} the device CUDA reports. CUDA does not define
   * {@code device} for unregistered memory: it reports -1 ({@code cudaCpuDeviceId}) where pageable
   * memory access is supported (HMM or ATS) and -2 ({@code cudaInvalidDeviceId}) where it is not.
   * A failed lookup is returned in {@code rc}, not thrown, with {@code type} 0 and {@code device}
   * -2. Because a successful lookup can also return {@code device} -2, check {@code rc} to detect
   * failure.
   */
  public static native long[] pointerAttributes(long ptr);
}
