/*
 *
 *  SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *  SPDX-License-Identifier: Apache-2.0
 *
 */

package ai.rapids.cudf;


import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.concurrent.Future;
import java.util.concurrent.FutureTask;
import java.util.concurrent.locks.ReentrantReadWriteLock;

/**
 * JNI interface to a rmm::pool_memory_resource backed by a host memory resource that
 * pre-touches each allocated page in parallel. Intended as a fallback when the pinned
 * pool is exhausted: a pre-touched pageable destination reaches a much higher fraction
 * of pinned DtoH bandwidth than freshly-malloc'd pageable, because the page faults are
 * paid at pool growth time rather than at DtoH copy time.
 */
public final class PageableMemoryPool implements AutoCloseable {
  private static final Logger log = LoggerFactory.getLogger(PageableMemoryPool.class);

  // These static fields should only ever be accessed when class-synchronized.
  // Do NOT use singleton_ directly!  Use the getSingleton accessor instead.
  private static volatile PageableMemoryPool singleton_ = null;
  private static volatile Future<PageableMemoryPool> initFuture = null;

  // Allocate and free hold the read lock across their native call, so they run concurrently with
  // each other (the native pool has its own mutex). close() takes the write lock before it deletes
  // the native pool, so no allocate or free is inside the pool when it is deleted.
  private final ReentrantReadWriteLock handleLock = new ReentrantReadWriteLock();

  // Guarded by handleLock.
  private long poolHandle;
  private long poolSize;

  // Every pool allocation starts on a multiple of this (rmm::CUDA_ALLOCATION_ALIGNMENT).
  private static final long POOL_ALIGNMENT;

  static {
    NativeDepsLoader.loadNativeDeps();
    POOL_ALIGNMENT = getPoolAlignment();
  }

  private static native long newPageablePoolMemoryResource(long poolSize, int pretouchThreads);

  private static native void releasePageablePoolMemoryResource(long poolPtr);

  private static native long getPoolAlignment();

  private static native long allocFromPageablePool(long poolPtr, long size, long alignment);

  private static native void freeFromPageablePool(long poolPtr, long ptr, long size);

  private static final class PageableHostBufferCleaner extends MemoryBuffer.MemoryBufferCleaner {
    private long address;
    private final long origLength;

    PageableHostBufferCleaner(long address, long length) {
      this.address = address;
      this.origLength = length;
    }

    @Override
    protected synchronized boolean cleanImpl(boolean logErrorIfNotClean) {
      boolean neededCleanup = false;
      final long origAddress = address;
      if (address != -1) {
        try {
          PageableMemoryPool.freeInternal(address, origLength);
        } finally {
          // Always mark the resource as freed even if an exception is thrown.
          // We cannot know how far it progressed before the exception, and
          // therefore it is unsafe to retry.
          address = -1;
        }
        neededCleanup = true;
      }
      if (neededCleanup && logErrorIfNotClean) {
        log.error("A PAGEABLE HOST BUFFER WAS LEAKED (ID: " + id + " "
            + Long.toHexString(origAddress) + ")");
        logRefCountDebug("Leaked pageable host buffer");
      }
      return neededCleanup;
    }

    @Override
    public boolean isClean() {
      return address == -1;
    }
  }

  private static PageableMemoryPool getSingleton() {
    if (singleton_ == null) {
      if (initFuture == null) {
        return null;
      }
      synchronized (PageableMemoryPool.class) {
        if (singleton_ == null && initFuture != null) {
          try {
            singleton_ = initFuture.get();
          } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new RuntimeException("Interrupted waiting for pageable memory pool initialization", e);
          } catch (Exception e) {
            initFuture = null;
            throw new RuntimeException("Error initializing pageable memory pool", e);
          }
          initFuture = null;
        }
      }
    }
    return singleton_;
  }

  private static void freeInternal(long address, long origLength) {
    PageableMemoryPool pool = getSingleton();
    if (pool == null) {
      throw new IllegalStateException(
          "Cannot free pageable host buffer after pageable pool shutdown: address="
              + Long.toHexString(address) + " length=" + origLength);
    }
    pool.free(address, origLength);
  }

  /**
   * Initialize the pool. The backing buffer is allocated and pre-touched (each system page
   * written to force the kernel to map physical pages) using the given thread count.
   * Pre-touching parallelizes the page-fault work so it amortizes to a few hundred ms
   * for multi-GB pools instead of several seconds serially.
   *
   * @param poolSize        size of the pool in bytes
   * @param pretouchThreads number of worker threads to use for the parallel pre-touch
   */
  public static synchronized void initialize(long poolSize, int pretouchThreads) {
    if (isInitialized()) {
      throw new IllegalStateException("Can only initialize the pageable pool once.");
    }
    FutureTask<PageableMemoryPool> task =
        new FutureTask<>(() -> new PageableMemoryPool(poolSize, pretouchThreads));
    Thread initThread = new Thread(task, "pageable pool init");
    initThread.setDaemon(true);
    initThread.start();
    initFuture = task;
  }

  /**
   * Check if the pool has been initialized or not. If initialization is in progress,
   * this waits for it to finish.
   */
  public static boolean isInitialized() {
    return getSingleton() != null;
  }

  /**
   * Shut down the pool, nulling out our reference. Any in-flight allocation or free
   * will fail after this.
   */
  public static synchronized void shutdown() {
    PageableMemoryPool pool = getSingleton();
    if (pool != null) {
      pool.close();
    }
    initFuture = null;
    singleton_ = null;
  }

  /**
   * Factory method to create a pageable host memory buffer.
   *
   * @param bytes size in bytes to allocate
   * @return newly created buffer, or null if the pool is uninitialized or exhausted
   *         (caller should fall back to a regular malloc'd buffer)
   */
  public static HostMemoryBuffer tryAllocate(long bytes) {
    return tryAllocate(bytes, POOL_ALIGNMENT);
  }

  /**
   * As {@link #tryAllocate(long)}, with the buffer's address a multiple of {@code alignment}
   * (a power of two).
   *
   * @return newly created buffer, or null if the pool is uninitialized or exhausted
   */
  public static HostMemoryBuffer tryAllocate(long bytes, long alignment) {
    if (bytes <= 0) {
      throw new IllegalArgumentException("bytes must be positive");
    }
    if (alignment <= 0 || (alignment & (alignment - 1)) != 0) {
      throw new IllegalArgumentException("alignment must be a power of two: " + alignment);
    }
    PageableMemoryPool pool = getSingleton();
    if (pool != null) {
      return pool.tryAllocateInternal(bytes, alignment);
    }
    return null;
  }

  /**
   * Get the number of bytes that the pageable memory pool was allocated with.
   */
  public static long getTotalPoolSizeBytes() {
    PageableMemoryPool pool = getSingleton();
    if (pool != null) {
      return pool.poolSize;
    }
    return 0;
  }

  private PageableMemoryPool(long poolSize, int pretouchThreads) {
    this.poolHandle = newPageablePoolMemoryResource(poolSize, pretouchThreads);
    this.poolSize = poolSize;
  }

  @Override
  public void close() {
    handleLock.writeLock().lock();
    try {
      if (this.poolHandle != -1) {
        releasePageablePoolMemoryResource(this.poolHandle);
        this.poolHandle = -1;
      }
    } finally {
      handleLock.writeLock().unlock();
    }
  }

  /**
   * Attempts to allocate from the pageable pool. Returns null rather than throwing if
   * the pool is exhausted, so callers can fall back gracefully.
   */
  private HostMemoryBuffer tryAllocateInternal(long bytes, long alignment) {
    long allocated;
    handleLock.readLock().lock();
    try {
      if (this.poolHandle == -1) {
        throw new IllegalStateException("Pageable memory pool has been closed");
      }
      allocated = allocFromPageablePool(this.poolHandle, bytes, alignment);
    } finally {
      handleLock.readLock().unlock();
    }
    if (allocated == -1) {
      return null;
    }
    return new HostMemoryBuffer(allocated, bytes,
            new PageableHostBufferCleaner(allocated, bytes));
  }

  private void free(long address, long size) {
    handleLock.readLock().lock();
    try {
      if (this.poolHandle == -1) {
        throw new IllegalStateException("Pageable memory pool has been closed");
      }
      freeFromPageablePool(this.poolHandle, address, size);
    } finally {
      handleLock.readLock().unlock();
    }
  }
}
