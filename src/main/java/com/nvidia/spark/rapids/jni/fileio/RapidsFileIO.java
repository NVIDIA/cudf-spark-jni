/*
 * Copyright (c) 2025-2026, NVIDIA CORPORATION.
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

import org.apache.hadoop.fs.Path;

import java.io.IOException;

/**
 * An io layer to access different underlying storages such as hdfs, aws s3, etc.
 *
 * <p><b>Usage.</b> The cuDF plugin for Apache Spark uses a {@code RapidsFileIO} on executors to
 * open data files for GPU reads with {@link #newInputFile(String)} and to create data files for
 * GPU writes with {@link #newOutputFile(String)}. One instance can serve every file that a Spark
 * task reads or writes, including paths with different URI schemes.</p>
 *
 * <p><b>Initialization.</b> The component that creates an instance owns it and is responsible
 * for closing it. When the plugin loads an implementation from its configuration, the class
 * must be public and concrete, and must expose a public constructor that takes a
 * {@code java.util.Map<String, String>} of the implementation's string options. The plugin
 * validates the class on the driver, then constructs the instance lazily on the executor, at
 * most once per Spark task, instead of serializing a driver-side instance, so implementations do
 * not need to be serializable. Constructors should be inexpensive and defer costly work, such as
 * creating storage clients, until it is needed.</p>
 *
 * <p><b>Destruction.</b> {@code RapidsFileIO} extends {@link AutoCloseable} so that
 * implementations can release resources they allocate, such as storage clients, connection
 * pools, or thread pools. The owner calls {@link #close()} once it no longer needs the
 * instance. The plugin closes the instances it creates when the Spark task that created them
 * finishes; a write task closes its instance before committing its output, so a failure in
 * {@link #close()} fails the task instead of leaving committed output behind. Callers should
 * close the input files, output files, and streams obtained from an instance before closing
 * the instance.</p>
 *
 * <p><b>Thread safety.</b> Implementations must be thread-safe. A Spark task can share one
 * instance across several threads, such as a multithreaded reader's thread pool or an
 * asynchronous writer, so any method can be called concurrently with other calls on the same
 * instance. The {@link RapidsInputFile} and {@link RapidsOutputFile} instances it returns must
 * also be thread-safe. {@link #close()} can run while a call from a cancelled background thread
 * is still in progress, so it must be safe to call concurrently with other methods, and
 * implementations may reject calls that start after it.</p>
 */
public interface RapidsFileIO extends AutoCloseable {
  /**
   * Creates a new {@link RapidsInputFile} for the given path.
   * @param path The absolute path to the file.
   * @return a new {@link RapidsInputFile} for the given path
   * @throws IOException If the underlying file system throws IOException
   */
  RapidsInputFile newInputFile(String path) throws IOException;

  /**
   * Creates a new {@link RapidsInputFile} with a known file length.
   * Implementations must override this method to support a known file length.
   * The default implementation throws {@link UnsupportedOperationException} to avoid
   * silently ignoring the supplied length.
   * @param path The absolute path to the file.
   * @param length The known file length in bytes.
   * @return a new {@link RapidsInputFile} for the given path
   * @throws IOException If the underlying file system throws IOException
   * @throws UnsupportedOperationException If known file lengths are not supported
   */
  default RapidsInputFile newInputFile(String path, long length) throws IOException {
    throw new UnsupportedOperationException("Input files with a known length are not supported");
  }

  /**
   * Creates a new {@link RapidsOutputFile} for the given path.
   * @param path The absolute path to the file.
   * @return a new {@link RapidsOutputFile} for the given path
   * @throws IOException If the underlying file system throws IOException
   */
  default RapidsOutputFile newOutputFile(String path) throws IOException {
    // To void breaking downstream, we provide a default implementation that throws
    throw new UnsupportedOperationException("Output file not supported");
  }


  /**
   * Creates a new {@link RapidsInputFile} for the given path.
   * @param path The absolute path to the file.
   * @return a new {@link RapidsInputFile} for the given path
   * @throws IOException If the underlying file system throws IOException
   */
  default RapidsInputFile newInputFile(Path path) throws IOException {
    return newInputFile(path.toString());
  }

  /**
   * Creates a new {@link RapidsInputFile} with a known file length.
   * Delegates to {@link #newInputFile(String, long)}.
   * @param path The absolute path to the file.
   * @param length The known file length in bytes.
   * @return a new {@link RapidsInputFile} for the given path
   * @throws IOException If the underlying file system throws IOException
   * @throws UnsupportedOperationException If known file lengths are not supported
   */
  default RapidsInputFile newInputFile(Path path, long length) throws IOException {
    return newInputFile(path.toString(), length);
  }

  /**
   * Creates a new {@link RapidsOutputFile} for the given path.
   * @param path The absolute path to the file.
   * @return a new {@link RapidsOutputFile} for the given path
   * @throws IOException If the underlying file system throws IOException
   */
  default RapidsOutputFile newOutputFile(Path path) throws IOException {
    return newOutputFile(path.toString());
  }

  /**
   * Releases resources held by this instance, such as storage clients or thread pools.
   *
   * <p>The owner calls this method once it no longer needs the instance, after closing the
   * files and streams obtained from it. Implementations should make this method idempotent.
   * The default implementation does nothing, so implementations that hold no resources do not
   * need to override it.</p>
   *
   * @throws Exception If the underlying resources cannot be released
   */
  @Override
  default void close() throws Exception {
  }
}
