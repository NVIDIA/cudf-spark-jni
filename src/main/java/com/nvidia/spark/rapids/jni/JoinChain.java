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

import ai.rapids.cudf.ColumnVector;
import ai.rapids.cudf.DeviceMemoryBuffer;
import ai.rapids.cudf.NativeDepsLoader;
import ai.rapids.cudf.Table;

/**
 * An owning join-chain row-selection state: the accumulated mapping from a join pipeline's
 * output rows back to one fact source and one dim source per joined table.
 *
 * A chain starts from an axis over the fact table ({@link Axis}), then each join appends a
 * dim axis through {@link #probe} + {@link #advance}. The probe output is held natively as
 * a {@link ChainLink} because {@link #advance} consumes its device buffers by move; a link
 * that is never advanced must be closed ({@link ChainLink#close()}) or explicitly
 * materialized into Java buffers with {@link ChainLink#materialize()}. {@link #materialize}
 * gathers bound columns once at the consumer boundary: absent rows read as SQL NULL in
 * every bound column, present rows gather their source values.
 *
 * Axis buffers passed to {@link #create} are copied into the chain, so the caller may close
 * them right after the call.
 */
public final class JoinChain implements AutoCloseable {
  /** Axis kind: output row i addresses source row i. */
  public static final int AXIS_IDENTITY = 0;
  /** Axis kind: output row i addresses source row map[i]; absent rows per presence bits. */
  public static final int AXIS_EXPLICIT = 1;
  /** Axis kind: output row i addresses source row offset + i * stride. */
  public static final int AXIS_STRIDED = 2;

  /** Join kind for a chain link: one output row per match (duplicate-producing). */
  public static final int JOIN_INNER = 0;
  /** Join kind preserving the fact axis 1:1 and appending an absence-carrying dim axis. */
  public static final int JOIN_LEFT_OUTER = 1;
  /** Join kind valid only as a chain's last link (right-major output). */
  public static final int JOIN_RIGHT_OUTER = 2;
  /** Join kind valid only as a chain's last link (three-population output). */
  public static final int JOIN_FULL_OUTER = 3;

  static {
    NativeDepsLoader.loadNativeDeps();
  }

  private long nativeHandle;
  private boolean closed = false;

  private JoinChain(long nativeHandle) {
    this.nativeHandle = nativeHandle;
  }

  /**
   * Creates a chain seeded with a fact-table axis.
   * @param numRows number of output rows the chain state starts with
   * @param kind one of {@link #AXIS_IDENTITY}, {@link #AXIS_EXPLICIT}, {@link #AXIS_STRIDED};
   *        an identity axis must carry no presence buffer (its seed installs an identity
   *        fact axis without a presence slot)
   * @param map device buffer of INT32 entries for an explicit axis (output row to source
   *        row), or null for identity/strided
   * @param presence device buffer of 32-bit presence words for an explicit axis (bit i set
   *        means output row i is present), or null when every row is present
   * @param offset source row addressed by output row 0 of a strided axis
   * @param stride source-row increment per output row of a strided axis
   * @return a new chain over the given fact axis
   */
  public static JoinChain create(int numRows, int kind, DeviceMemoryBuffer map,
                                 DeviceMemoryBuffer presence, int offset, int stride) {
    if (numRows < 0) {
      throw new IllegalArgumentException("chain row count must not be negative");
    }
    long mapAddr = map == null ? 0 : map.getAddress();
    long mapLen = map == null ? 0 : map.getLength();
    long presenceAddr = presence == null ? 0 : presence.getAddress();
    long presenceLen = presence == null ? 0 : presence.getLength();
    long handle = nativeChainCreate(numRows, kind, mapAddr, mapLen, presenceAddr, presenceLen,
        offset, stride);
    if (handle == 0) {
      throw new IllegalStateException("native chain creation failed without an exception");
    }
    return new JoinChain(handle);
  }

  /**
   * Creates a chain seeded with an identity axis over numRows rows.
   * @param numRows number of fact rows
   * @return a new chain whose fact axis is the identity
   */
  public static JoinChain createIdentity(int numRows) {
    return create(numRows, AXIS_IDENTITY, null, null, 0, 1);
  }

  /**
   * Creates an unseeded chain: the first {@link #advance} installs the fact axis from the
   * link itself. This is the only way to drive RIGHT_OUTER or FULL_OUTER over a 0-row
   * fact table (a 0-row seed is rejected by the seeded constructor).
   * @return a new unseeded chain
   */
  public static JoinChain createEmpty() {
    long handle = nativeChainCreateEmpty();
    if (handle == 0) {
      throw new IllegalStateException("native chain creation failed without an exception");
    }
    return new JoinChain(handle);
  }

  /**
   * Probes one join against the chain's current fact axis, producing a link that
   * {@link #advance} consumes.
   * <p>
   * {@code factKeys} holds the join's probe-side key columns: the rows the chain's fact
   * axis resolves to (the fact table's keys for the first join). {@code buildKeys} holds
   * the join's build-side key columns (the dimension table's keys); the hash table is
   * built over them. An INNER link emits one output row per match (duplicates preserved);
   * LEFT_OUTER emits one output row per present fact row with an absence-carrying right
   * map; RIGHT_OUTER and FULL_OUTER are chain-final: after advancing one, no further link
   * may be advanced.
   * @param factKeys the join's probe-side key columns, over the chain's fact table
   * @param buildKeys the join's build-side key columns
   * @param joinKind one of {@link #JOIN_INNER}, {@link #JOIN_LEFT_OUTER},
   *        {@link #JOIN_RIGHT_OUTER}, {@link #JOIN_FULL_OUTER}
   * @param nullsEqual whether null join keys match
   * @return the link to advance into this chain
   */
  public ChainLink probe(Table factKeys, Table buildKeys, int joinKind, boolean nullsEqual) {
    ensureOpen();
    if (factKeys == null) {
      throw new IllegalArgumentException("fact keys must not be null");
    }
    if (buildKeys == null) {
      throw new IllegalArgumentException("build keys must not be null");
    }
    long link = nativeChainProbe(nativeHandle, factKeys.getNativeView(),
        buildKeys.getNativeView(), joinKind, nullsEqual);
    if (link == 0) {
      throw new IllegalStateException("native probe failed without an exception");
    }
    return new ChainLink(link, joinKind);
  }

  /**
   * Probes one join against the chain's current fact axis using a prebuilt hash table,
   * producing a link that {@link #advance} consumes. Stream-batch fact tables reuse the
   * same {@link HashBuild} instead of rebuilding the hash table per batch.
   * @param factKeys the join's probe-side key columns, over the chain's fact table
   * @param build the prebuilt hash table over the join's build-side key columns
   * @param joinKind one of {@link #JOIN_INNER}, {@link #JOIN_LEFT_OUTER},
   *        {@link #JOIN_RIGHT_OUTER}, {@link #JOIN_FULL_OUTER}
   * @return the link to advance into this chain
   */
  public ChainLink probe(Table factKeys, HashBuild build, int joinKind) {
    ensureOpen();
    if (factKeys == null) {
      throw new IllegalArgumentException("fact keys must not be null");
    }
    if (build == null) {
      throw new IllegalArgumentException("hash build must not be null");
    }
    long link = nativeChainProbeBuilt(nativeHandle, factKeys.getNativeView(),
        build.nativeHandle, joinKind);
    if (link == 0) {
      throw new IllegalStateException("native probe failed without an exception");
    }
    return new ChainLink(link, joinKind);
  }

  /**
   * Applies one join's link to the chain state. The link is consumed: its device buffers
   * move into the chain and the link must not be used afterwards (its close is a no-op).
   * The handle transfers only after the native advance succeeds, so a failed advance
   * leaves the link open and closable — the buffers stay natively owned and no leak
   * escapes the failed call.
   * @param link the probe output to consume, from this chain's {@link #probe}
   * @param joinKind the same join kind the link was probed with
   * @throws ai.rapids.cudf.CudfException if the link is malformed, the row counts
   *         disagree, or a link follows the chain-final RIGHT_OUTER/FULL_OUTER link
   */
  public void advance(ChainLink link, int joinKind) {
    ensureOpen();
    if (link == null) {
      throw new IllegalArgumentException("chain link must not be null");
    }
    if (link.joinKind != joinKind) {
      throw new IllegalArgumentException(
          "advance join kind does not match the link's probe kind");
    }
    long linkHandle = link.peekHandle();
    nativeChainAdvance(nativeHandle, linkHandle, joinKind);
    link.markConsumed();
  }

  /**
   * Probes one join against a prebuilt hash table and advances the link into this chain in
   * a single JNI crossing, returning the chain's new row count. The semantics are exactly
   * {@link #probe(Table, HashBuild, int)} followed by {@link #advance(ChainLink, int)} —
   * the probe output never surfaces as a {@link ChainLink}; on failure the probe's device
   * buffers are freed natively and the chain state is left intact. A return value of
   * {@code -1} means the native call failed without an exception.
   * @param factKeys the join's probe-side key columns, over the chain's fact table
   * @param build the prebuilt hash table over the join's build-side key columns
   * @param joinKind one of {@link #JOIN_INNER}, {@link #JOIN_LEFT_OUTER},
   *        {@link #JOIN_RIGHT_OUTER}, {@link #JOIN_FULL_OUTER}
   * @return the chain's row count after the advance (a legit 0 is a real result)
   */
  public int probeAdvance(Table factKeys, HashBuild build, int joinKind) {
    ensureOpen();
    if (factKeys == null) {
      throw new IllegalArgumentException("fact keys must not be null");
    }
    if (build == null) {
      throw new IllegalArgumentException("hash build must not be null");
    }
    int rows = nativeChainProbeBuiltAdvance(nativeHandle, factKeys.getNativeView(),
        build.nativeHandle, joinKind);
    if (rows < 0) {
      throw new IllegalStateException("native probe+advance failed without an exception");
    }
    return rows;
  }

  /** Returns the number of output rows of the chain state. */
  public int size() {
    ensureOpen();
    return nativeChainSize(nativeHandle);
  }

  /**
   * Materializes the chain state through the boundary gather.
   * @param sources the source tables the chain's axes resolve against, one per axis
   * @param bindingSources source index of each output column, in output order
   * @param bindingColumns column index within that source of each output column, in
   *        output order
   * @return the materialized table: present rows gather their bound values, absent rows
   *         read as SQL NULL in every bound column
   */
  public Table materialize(Table[] sources, int[] bindingSources, int[] bindingColumns) {
    ensureOpen();
    if (sources == null || sources.length == 0) {
      throw new IllegalArgumentException("sources must not be empty");
    }
    if (bindingSources == null || bindingColumns == null ||
        bindingSources.length != bindingColumns.length) {
      throw new IllegalArgumentException("binding arrays must be the same non-null length");
    }
    long[] sourceHandles = new long[sources.length];
    for (int i = 0; i < sources.length; i++) {
      if (sources[i] == null) {
        throw new IllegalArgumentException("source table " + i + " must not be null");
      }
      sourceHandles[i] = sources[i].getNativeView();
    }
    long[] result = nativeChainMaterialize(nativeHandle, sourceHandles,
        bindingSources, bindingColumns);
    if (result == null) {
      throw new IllegalStateException("native materialization failed without an exception");
    }
    // A zero-bound-column materialize (e.g. COUNT(*) over the chain) returns just the row
    // count; the row-count-first ctor accepts it, others take the column handles. The
    // Table ctor increments the reference count of every column it adopts, so the
    // reference this method created for each column must be released on BOTH paths:
    // after a successful adoption the Table holds the surviving reference, and closing
    // the creator reference leaves exactly one refcount per column (the Table's).
    if (result.length == 1) {
      return new Table(result[0]);
    }
    ColumnVector[] columns = new ColumnVector[result.length - 1];
    Table table = null;
    Throwable failure = null;
    try {
      for (int i = 0; i < columns.length; i++) {
        columns[i] = new ColumnVector(result[i + 1]);
      }
      table = new Table(result[0], columns);
      // The Table took its own reference above; releasing the creator references here
      // (idempotent close per ColumnVector) is what leaves exactly one refcount per
      // column for the returned Table to hold.
      for (ColumnVector column : columns) {
        column.close();
      }
      return table;
    } catch (Throwable t) {
      failure = t;
      if (table != null) {
        try {
          table.close();
        } catch (Throwable suppressed) {
          failure.addSuppressed(suppressed);
        }
      }
      // Fall through to the per-column release below.
    }
    for (ColumnVector column : columns) {
      if (column != null) {
        try {
          column.close();
        } catch (Throwable suppressed) {
          failure.addSuppressed(suppressed);
        }
      }
    }
    if (failure instanceof RuntimeException) {
      throw (RuntimeException) failure;
    }
    if (failure instanceof Error) {
      throw (Error) failure;
    }
    throw new IllegalStateException(failure);
  }

  private void ensureOpen() {
    if (closed) {
      throw new IllegalStateException("join chain is closed");
    }
  }

  @Override
  public synchronized void close() {
    if (closed) {
      return;
    }
    closed = true;
    if (nativeHandle != 0) {
      nativeChainDestroy(nativeHandle);
      nativeHandle = 0;
    }
  }

  /**
   * One join's probe output held natively until it is advanced into a chain.
   *
   * {@link JoinChain#advance} consumes the link's device buffers by move, after which the
   * link is dead and closing it is a no-op. A link that is not advanced must be closed or
   * {@link #materialize}d so its device buffers are released.
   */
  public static final class ChainLink implements AutoCloseable {
    // Recorded at probe time and re-checked by advance: a mismatched advance kind would
    // bypass the chain-final finalize contract.
    final int joinKind;

    private long nativeHandle;
    private boolean closed = false;

    private ChainLink(long nativeHandle, int joinKind) {
      this.nativeHandle = nativeHandle;
      this.joinKind = joinKind;
    }

    /**
     * Destroys the link and transfers its axis buffers to Java ownership.
     * @return the materialized axis buffers: [numRows, positionsIdentity(0/1), then per
     *         buffer (positions, rightMap, positionsPresence, rightMapPresence) 4 entries
     *         (byteLength, deviceAddress, owningHandle, isNull)] — each {@code owningHandle}
     *         is wrapped with {@link DeviceMemoryBuffer#fromCuda} and closed with it
     */
    public LinkBuffers materialize() {
      ensureOpen();
      long linkHandle = peekHandle();
      long[] data = nativeLinkMaterialize(linkHandle);
      if (data == null) {
        throw new IllegalStateException("native link materialization failed");
      }
      markConsumed();
      return LinkBuffers.fromRaw(data);
    }

    // The handle stays on the link until the consumer reports success (markConsumed), so
    // a failed advance or materialize leaves the buffers natively owned and closable.
    private synchronized long peekHandle() {
      ensureOpen();
      return nativeHandle;
    }

    private synchronized void markConsumed() {
      closed = true;
      nativeHandle = 0;
    }

    private void ensureOpen() {
      if (closed) {
        throw new IllegalStateException("chain link is closed");
      }
    }

    @Override
    public synchronized void close() {
      if (closed) {
        return;
      }
      closed = true;
      if (nativeHandle != 0) {
        nativeLinkDestroy(nativeHandle);
        nativeHandle = 0;
      }
    }
  }

  /**
   * A hash table built once over one join's build-side key columns and reused across
   * probes. The build keys are ref-counted into this object, so the native hash table
   * never outlives them; close releases both. The null-equality policy is fixed at build
   * time, matching the build's hash table.
   */
  public static final class HashBuild implements AutoCloseable {
    private final Table buildKeys;
    private long nativeHandle;
    private boolean closed = false;

    private HashBuild(Table buildKeys, long nativeHandle) {
      this.buildKeys = buildKeys;
      this.nativeHandle = nativeHandle;
    }

    /**
     * Builds a hash table over the build-side key columns.
     * @param buildKeys the build-side key columns, retained by the returned build
     * @param nullsEqual whether null join keys match
     * @return a reusable hash-table build
     */
    public static HashBuild build(Table buildKeys, boolean nullsEqual) {
      if (buildKeys == null) {
        throw new IllegalArgumentException("build keys must not be null");
      }
      // The Table ctor takes its own reference to every column it adopts, and that is
      // the reference this build keeps: no manual incRef here, or close would leave one
      // refcount behind per column. The ctor-incremented adoption refs are the ONLY
      // references the catch path may release — the getColumn(i) results are borrowed
      // (no incRef), so closing them here would eat the caller's refcount and the
      // caller's own close would throw "Close called too many times". The ctor closes
      // the columns it already adopted if it throws midway, so closing the constructed
      // Table (or skipping it when null) releases exactly the adoption refs, and
      // retained.close() also runs when the native create fails after a successful
      // adoption.
      ColumnVector[] columns = new ColumnVector[buildKeys.getNumberOfColumns()];
      Table retained = null;
      long handle = 0;
      try {
        for (int i = 0; i < columns.length; i++) {
          columns[i] = buildKeys.getColumn(i);
        }
        retained = new Table(columns);
        handle = nativeHashBuildCreate(retained.getNativeView(), nullsEqual);
      } catch (Throwable t) {
        if (retained != null) {
          try {
            retained.close();
          } catch (Throwable suppressed) {
            t.addSuppressed(suppressed);
          }
        }
        throw t;
      }
      if (handle == 0) {
        retained.close();
        throw new IllegalStateException("native hash build failed without an exception");
      }
      return new HashBuild(retained, handle);
    }

    @Override
    public synchronized void close() {
      if (closed) {
        return;
      }
      closed = true;
      if (nativeHandle != 0) {
        nativeHashBuildDestroy(nativeHandle);
        nativeHandle = 0;
      }
      if (buildKeys != null) {
        buildKeys.close();
      }
    }
  }

  /**
   * The materialized axis buffers of one chain link, each a Java-owned device buffer.
   */
  public static final class LinkBuffers implements AutoCloseable {
    /** Output row count of the link. */
    public final int numRows;
    /** True when the positions axis is the identity over numRows (buffer omitted). */
    public final boolean positionsIdentity;
    /** Output row to chain-row map, or null when {@link #positionsIdentity} is true. */
    public final DeviceMemoryBuffer positions;
    /** Output row to matched dim-build row map. */
    public final DeviceMemoryBuffer rightMap;
    /** Presence bits for {@link #positions}, or null when every row is present. */
    public final DeviceMemoryBuffer positionsPresence;
    /** Presence bits for {@link #rightMap}, or null when every row is present. */
    public final DeviceMemoryBuffer rightMapPresence;

    private LinkBuffers(int numRows, boolean positionsIdentity, DeviceMemoryBuffer positions,
                        DeviceMemoryBuffer rightMap, DeviceMemoryBuffer positionsPresence,
                        DeviceMemoryBuffer rightMapPresence) {
      this.numRows = numRows;
      this.positionsIdentity = positionsIdentity;
      this.positions = positions;
      this.rightMap = rightMap;
      this.positionsPresence = positionsPresence;
      this.rightMapPresence = rightMapPresence;
    }

    static LinkBuffers fromRaw(long[] data) {
      if (data.length != 18) {
        throw new IllegalStateException("malformed link data: expected 18 entries, got "
                                        + data.length);
      }
      int numRows = (int) data[0];
      boolean positionsIdentity = data[1] != 0;
      // A failed wrap must not orphan buffers wrapped earlier or native handles not yet
      // wrapped: close what was wrapped and free the unwrapped owning handles.
      DeviceMemoryBuffer positions = null;
      DeviceMemoryBuffer rightMap = null;
      DeviceMemoryBuffer positionsPresence = null;
      DeviceMemoryBuffer rightMapPresence = null;
      try {
        positions = wrap(data, 2);
        rightMap = wrap(data, 6);
        positionsPresence = wrap(data, 10);
        rightMapPresence = wrap(data, 14);
      } catch (Throwable t) {
        for (DeviceMemoryBuffer wrapped : new DeviceMemoryBuffer[] {
               positions, rightMap, positionsPresence, rightMapPresence}) {
          if (wrapped != null) {
            try {
              wrapped.close();
            } catch (Throwable suppressed) {
              t.addSuppressed(suppressed);
            }
          }
        }
        for (int base = 2; base <= 14; base += 4) {
          if (data[base + 2] != 0) {
            nativeFreeDeviceBuffer(data[base + 2]);
            data[base + 2] = 0;
          }
        }
        throw t;
      }
      return new LinkBuffers(numRows, positionsIdentity, positions, rightMap,
          positionsPresence, rightMapPresence);
    }

    // Each buffer block is [byteLength, deviceAddress, owningHandle, isNull]; a null buffer
    // carries no handle to wrap.
    private static DeviceMemoryBuffer wrap(long[] data, int base) {
      if (data[base + 3] != 0) {
        return null;
      }
      long byteLength = data[base];
      long address = data[base + 1];
      long handle = data[base + 2];
      if (handle == 0) {
        return null;
      }
      return DeviceMemoryBuffer.fromCuda(address, byteLength, handle);
    }

    private boolean closed = false;

    @Override
    public synchronized void close() {
      if (closed) {
        return;
      }
      closed = true;
      Throwable failure = null;
      for (DeviceMemoryBuffer buffer : new DeviceMemoryBuffer[] {
             positions, rightMap, positionsPresence, rightMapPresence}) {
        if (buffer == null) {
          continue;
        }
        try {
          buffer.close();
        } catch (Throwable t) {
          if (failure == null) {
            failure = t;
          } else {
            failure.addSuppressed(t);
          }
        }
      }
      if (failure != null) {
        if (failure instanceof RuntimeException) {
          throw (RuntimeException) failure;
        }
        throw new RuntimeException(failure);
      }
    }
  }

  private static native long nativeChainCreate(
      int numRows, int kind, long mapAddr, long mapLen, long presenceAddr, long presenceLen,
      int offset, int stride);

  private static native long nativeChainCreateEmpty();

  private static native void nativeChainDestroy(long chainHandle);

  private static native long nativeChainProbe(
      long chainHandle, long factKeys, long buildKeys, int joinKind, boolean nullsEqual);

  private static native long nativeChainProbeBuilt(
      long chainHandle, long factKeys, long hashBuild, int joinKind);

  private static native long nativeHashBuildCreate(long buildKeys, boolean nullsEqual);

  private static native void nativeHashBuildDestroy(long hashBuild);

  private static native void nativeFreeDeviceBuffer(long handle);

  private static native void nativeChainAdvance(
      long chainHandle, long linkHandle, int joinKind);

  private static native int nativeChainProbeBuiltAdvance(
      long chainHandle, long factKeys, long hashBuild, int joinKind);

  private static native void nativeLinkDestroy(long linkHandle);

  private static native long[] nativeLinkMaterialize(long linkHandle);

  private static native int nativeChainSize(long chainHandle);

  private static native long[] nativeChainMaterialize(
      long chainHandle, long[] sources, int[] bindingSources, int[] bindingColumns);
}
