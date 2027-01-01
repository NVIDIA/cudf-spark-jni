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

import java.io.IOException;

/**
 * Consumes encoded file data directly from cuDF host buffers.
 *
 * <p>Ownership of {@code buffer} transfers to the consumer as soon as
 * {@link #handleBuffer(HostMemoryBuffer, long)} is called, including when that method throws.
 * The caller must not close or access the buffer after the call.</p>
 *
 * <p>The caller passes buffers in file order to {@code handleBuffer}, then ends the output with
 * {@link #close()} to publish the file or {@link #abort()} to discard it. If
 * {@code handleBuffer} or {@code close()} throws, the output has failed: the caller calls
 * {@code abort()}, and the file is never published. A {@code close()} after a failure throws
 * instead of publishing a partial file, so try-with-resources is safe. Both {@code close()} and
 * {@code abort()} release every retained buffer, even when they throw.</p>
 *
 * <p>A consumer has a single writer: the caller does not call {@code handleBuffer},
 * {@code close()} or {@code abort()} concurrently. The metric getters may be called from any
 * thread at any time, including after the output has ended.</p>
 */
public interface RapidsHostBufferConsumer extends AutoCloseable {
  /**
   * Accept ownership of an encoded host buffer.
   *
   * @param buffer buffer whose ownership transfers to this consumer
   * @param len number of valid bytes starting at offset zero
   * @throws IOException if the data cannot be accepted, or the output has already ended
   */
  void handleBuffer(HostMemoryBuffer buffer, long len) throws IOException;

  /**
   * Complete and publish the output, and release all retained buffers. Calling this again after
   * it succeeded does nothing.
   *
   * <p>This overrides {@link AutoCloseable#close()} only to narrow {@code throws Exception} to
   * {@code IOException}.</p>
   *
   * @throws IOException if the output cannot be completed, or was aborted or failed earlier;
   *     the file is not published
   */
  @Override
  void close() throws IOException;

  /**
   * Discard the output and release all retained buffers. Data already sent to storage is
   * removed, and the file is not published. Calling this after a successful {@code close()} or
   * an earlier {@code abort()} does nothing.
   *
   * @throws IOException if removing data already sent to storage fails; the retained buffers
   *     are still released
   */
  void abort() throws IOException;

  /** @return number of encoded bytes accepted by this consumer */
  default long getBytesWritten() {
    return 0L;
  }

  /** @return nanoseconds spent waiting for upload capacity */
  default long getWaitTimeNanos() {
    return 0L;
  }

  /** @return cumulative nanoseconds spent in storage requests */
  default long getRequestTimeNanos() {
    return 0L;
  }

  /** @return number of request-body replay attempts */
  default long getRetryCount() {
    return 0L;
  }

  /** @return number of storage requests that ultimately failed */
  default long getFailureCount() {
    return 0L;
  }

  /** @return peak bytes retained from host buffers */
  default long getPeakRetainedBytes() {
    return 0L;
  }
}
