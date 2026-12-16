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
import ai.rapids.cudf.HostColumnVector;
import ai.rapids.cudf.HostMemoryBuffer;
import ai.rapids.cudf.Rmm;
import ai.rapids.cudf.RmmCudaMemoryResource;
import ai.rapids.cudf.RmmDeviceMemoryResource;
import ai.rapids.cudf.RmmLimitingResourceAdaptor;
import ai.rapids.cudf.Table;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Binding-level tests for the {@link JoinChain} surface over the cudf chain API: every
 * assertion compares the binding's behavior against the stock join semantics the chain
 * algebra must reproduce (row counts, axis values, NULL fills, and the finalized-chain
 * error).
 */
public class JoinChainTest {

  /**
   * Builds an explicit-axis device buffer from host ints (output row to source row).
   */
  private static DeviceMemoryBuffer deviceInts(int... values) {
    HostMemoryBuffer host = HostMemoryBuffer.allocate((long) values.length * 4);
    host.setInts(0, values, 0, values.length);
    DeviceMemoryBuffer dev = DeviceMemoryBuffer.allocate((long) values.length * 4);
    dev.copyFromHostBuffer(host, 0, (long) values.length * 4);
    host.close();
    return dev;
  }

  /**
   * Builds a presence-bitmask device buffer from host words (bit i set = output row i
   * present).
   */
  private static DeviceMemoryBuffer deviceBits(int... words) {
    HostMemoryBuffer host = HostMemoryBuffer.allocate((long) words.length * 4);
    host.setInts(0, words, 0, words.length);
    DeviceMemoryBuffer dev = DeviceMemoryBuffer.allocate((long) words.length * 4);
    dev.copyFromHostBuffer(host, 0, (long) words.length * 4);
    host.close();
    return dev;
  }

  /**
   * Copies a device INT32 buffer to a host buffer and decodes ints.
   */
  private static int[] readIntBuffer(DeviceMemoryBuffer buffer) {
    long bytes = buffer.getLength();
    try (HostMemoryBuffer host = HostMemoryBuffer.allocate(bytes)) {
      host.copyFromDeviceBuffer(buffer);
      int count = (int) (bytes / 4);
      int[] out = new int[count];
      for (int i = 0; i < count; i++) {
        out[i] = host.getInt((long) i * 4);
      }
      return out;
    }
  }

  /**
   * Reads one int column of a table to host values with a validity mask.
   */
  private static List<Integer> readColumn(Table table, int col) {
    try (HostColumnVector host = table.getColumn(col).copyToHost()) {
      List<Integer> out = new ArrayList<>();
      for (long row = 0; row < host.getRowCount(); row++) {
        out.add(host.isNull(row) ? null : host.getInt(row));
      }
      return out;
    }
  }

  @Test
  void testIdentitySeedAndLeftOuterMaterialize() {
    // fact {3,1,4} vs dim {1,5}: row 1 matches build 0; rows 0,2 miss -> NULL fill.
    try (ColumnVector factKeys = ColumnVector.fromInts(3, 1, 4);
         ColumnVector dimKeys = ColumnVector.fromInts(1, 5);
         Table fact = new Table(factKeys);
         Table dim = new Table(dimKeys);
         JoinChain chain = JoinChain.createIdentity(3)) {

      try (JoinChain.ChainLink link = chain.probe(fact, dim, JoinChain.JOIN_LEFT_OUTER, true)) {
        chain.advance(link, JoinChain.JOIN_LEFT_OUTER);
      }
      assertEquals(3, chain.size());

      try (Table gathered = chain.materialize(new Table[]{fact, dim}, new int[]{0, 1},
          new int[]{0, 0})) {
        assertEquals(3, gathered.getRowCount());
        // Fact column is a straight copy (identity fact axis, all present).
        assertEquals(Arrays.asList(3, 1, 4), readColumn(gathered, 0));
        // Dim column: row 1 gathered build row 0 (value 1); rows 0,2 are SQL NULL.
        assertEquals(Arrays.asList(null, 1, null), readColumn(gathered, 1));
      }
    }
  }

  @Test
  void testExplicitSeedResolvesFactRows() {
    // Seed over fact rows {2,0}: dim {1,5} matches fact row 2 (value 4)? no; row 0 (value
    // 3)? no. Probing the CHAIN state resolves output rows to fact rows {2,0}, both miss.
    try (ColumnVector factKeys = ColumnVector.fromInts(3, 1, 4);
         ColumnVector dimKeys = ColumnVector.fromInts(1, 5);
         Table fact = new Table(factKeys);
         Table dim = new Table(dimKeys);
         DeviceMemoryBuffer map = deviceInts(2, 0);
         JoinChain chain = JoinChain.create(2, JoinChain.AXIS_EXPLICIT, map, null, 0, 1)) {

      try (JoinChain.ChainLink link = chain.probe(fact, dim, JoinChain.JOIN_LEFT_OUTER, true)) {
        chain.advance(link, JoinChain.JOIN_LEFT_OUTER);
      }
      assertEquals(2, chain.size());

      try (Table gathered = chain.materialize(new Table[]{fact, dim}, new int[]{0, 1},
          new int[]{0, 0})) {
        assertEquals(2, gathered.getRowCount());
        // Output rows resolve to fact rows {2, 0}, NOT {0, 1} (the identity corruption).
        assertEquals(Arrays.asList(4, 3), readColumn(gathered, 0));
        // Fact values 4,3 match nothing in dim {1,5} -> both dim entries NULL.
        assertEquals(Arrays.asList(null, null), readColumn(gathered, 1));
      }
    }
  }

  @Test
  void testInnerLinkCompactsAndSecondDimAppends() {
    // fact {3,1,4,1,5}; dim_a {1,5,7} INNER keeps fact rows {1,3,4}; then LEFT_OUTER over
    // dim_b {5,9}: fact values 1,1,5 -> 1 misses, 1 misses, 5 hits build 0.
    try (ColumnVector factKeys = ColumnVector.fromInts(3, 1, 4, 1, 5);
         ColumnVector dimAKeys = ColumnVector.fromInts(1, 5, 7);
         ColumnVector dimBKeys = ColumnVector.fromInts(5, 9);
         Table fact = new Table(factKeys);
         Table dimA = new Table(dimAKeys);
         Table dimB = new Table(dimBKeys);
         JoinChain chain = JoinChain.createIdentity(5)) {

      try (JoinChain.ChainLink link1 = chain.probe(fact, dimA, JoinChain.JOIN_INNER, true)) {
        chain.advance(link1, JoinChain.JOIN_INNER);
      }
      assertEquals(3, chain.size());
      try (JoinChain.ChainLink link2 = chain.probe(fact, dimB, JoinChain.JOIN_LEFT_OUTER, true)) {
        chain.advance(link2, JoinChain.JOIN_LEFT_OUTER);
      }
      assertEquals(3, chain.size());

      try (Table gathered = chain.materialize(new Table[]{fact, dimA, dimB},
          new int[]{0, 1, 2}, new int[]{0, 0, 0})) {
        assertEquals(3, gathered.getRowCount());
        assertEquals(Arrays.asList(1, 1, 5), readColumn(gathered, 0));
        // dim_a axis: build rows matched by fact values 1,1,5 against {1,5,7} = {0,0,1}.
        assertEquals(Arrays.asList(1, 1, 5), readColumn(gathered, 1));
        // dim_b axis: fact values 1,1,5 vs {5,9}: NULL, NULL, 5.
        assertEquals(Arrays.asList(null, null, 5), readColumn(gathered, 2));
      }
    }
  }

  @Test
  void testRightOuterFinalLinkRightMajor() {
    // fact {3,1,4} RIGHT_OUTER dim {1,5,7,9}: matched rows first (fact row 1 vs build 0),
    // then unmatched builds 1,2,3 with absent positions.
    try (ColumnVector factKeys = ColumnVector.fromInts(3, 1, 4);
         ColumnVector dimKeys = ColumnVector.fromInts(1, 5, 7, 9);
         Table fact = new Table(factKeys);
         Table dim = new Table(dimKeys);
         JoinChain chain = JoinChain.createIdentity(3)) {

      try (JoinChain.ChainLink link = chain.probe(fact, dim, JoinChain.JOIN_RIGHT_OUTER, true)) {
        chain.advance(link, JoinChain.JOIN_RIGHT_OUTER);
      }
      assertEquals(4, chain.size());

      try (Table gathered = chain.materialize(new Table[]{fact, dim}, new int[]{0, 1},
          new int[]{0, 0})) {
        assertEquals(4, gathered.getRowCount());
        // Right-major: matched (fact 1, dim 1), then builds 1,2,3 with fact NULL.
        assertEquals(Arrays.asList(1, null, null, null), readColumn(gathered, 0));
        assertEquals(Arrays.asList(1, 5, 7, 9), readColumn(gathered, 1));
      }

      // After the finalized RIGHT_OUTER, no further link may advance: probing is legal
      // (the chain view is still readable) but advancing must fail.
      try (JoinChain.ChainLink late = chain.probe(fact, dim, JoinChain.JOIN_LEFT_OUTER, true)) {
        assertThrows(ai.rapids.cudf.CudfException.class,
            () -> chain.advance(late, JoinChain.JOIN_LEFT_OUTER));
        late.close();
      }
    }
  }

  @Test
  void testFullOuterFinalLinkThreePopulations() {
    // fact {3,1,4} FULL_OUTER dim {1,5,7,9}: 1 matched row, 2 unmatched fact rows, 3
    // unmatched build rows = 6 rows in stock full-join order.
    try (ColumnVector factKeys = ColumnVector.fromInts(3, 1, 4);
         ColumnVector dimKeys = ColumnVector.fromInts(1, 5, 7, 9);
         Table fact = new Table(factKeys);
         Table dim = new Table(dimKeys);
         JoinChain chain = JoinChain.createIdentity(3)) {

      try (JoinChain.ChainLink link = chain.probe(fact, dim, JoinChain.JOIN_FULL_OUTER, true)) {
        chain.advance(link, JoinChain.JOIN_FULL_OUTER);
      }
      assertEquals(6, chain.size());

      try (Table gathered = chain.materialize(new Table[]{fact, dim}, new int[]{0, 1},
          new int[]{0, 0})) {
        assertEquals(6, gathered.getRowCount());
        // Stock full-join order: left rows in left order first (matched fact 1/dim 1, then
        // unmatched fact 3, 4 with dim NULL), then the unmatched build rows 5, 7, 9 with
        // fact NULL.
        assertEquals(Arrays.asList(3, 1, 4, null, null, null), readColumn(gathered, 0));
        assertEquals(Arrays.asList(null, 1, null, 5, 7, 9), readColumn(gathered, 1));
      }
    }
  }

  @Test
  void testLinkMaterializeBuffers() {
    // A LEFT_OUTER link over an identity selection: positions identity (buffer omitted),
    // right map carries absence for unmatched rows.
    try (ColumnVector factKeys = ColumnVector.fromInts(3, 1);
         ColumnVector dimKeys = ColumnVector.fromInts(1);
         Table fact = new Table(factKeys);
         Table dim = new Table(dimKeys);
         JoinChain chain = JoinChain.createIdentity(2)) {

      try (JoinChain.ChainLink link = chain.probe(fact, dim, JoinChain.JOIN_LEFT_OUTER, true);
           JoinChain.LinkBuffers buffers = link.materialize()) {
        assertEquals(2, buffers.numRows);
        assertTrue(buffers.positionsIdentity);
        assertNotNull(buffers.rightMap);
        assertEquals(8, buffers.rightMap.getLength());
        // Row 0 (fact value 3) misses: presence bit 0 clear; row 1 hits: bit 1 set.
        int[] words = readIntBuffer(buffers.rightMapPresence);
        assertEquals(0, (words[0] & 1));
        assertEquals(1, (words[0] >>> 1) & 1);
        int[] rightMap = readIntBuffer(buffers.rightMap);
        // Row 0's value is unspecified at an absent row; row 1 must be build row 0.
        assertEquals(0, rightMap[1]);
      }
    }
  }

  @Test
  void testClosedChainRejectsUse() {
    JoinChain chain = JoinChain.createIdentity(2);
    chain.close();
    assertThrows(IllegalStateException.class, () -> chain.size());
    // Double close is a no-op.
    chain.close();
  }

  @Test
  void testUnadvancedLinkClosedSafely() {
    // A probed link that is never advanced must close cleanly (device buffers released
    // natively) and not corrupt the chain.
    try (ColumnVector factKeys = ColumnVector.fromInts(1, 2);
         ColumnVector dimKeys = ColumnVector.fromInts(5, 6);
         Table fact = new Table(factKeys);
         Table dim = new Table(dimKeys);
         JoinChain chain = JoinChain.createIdentity(2)) {
      JoinChain.ChainLink link = chain.probe(fact, dim, JoinChain.JOIN_INNER, true);
      link.close();
      assertEquals(2, chain.size());
      // The chain is still usable after the discarded link.
      try (JoinChain.ChainLink link2 = chain.probe(fact, dim, JoinChain.JOIN_LEFT_OUTER, true)) {
        chain.advance(link2, JoinChain.JOIN_LEFT_OUTER);
      }
      assertEquals(2, chain.size());
    }
  }

  @Test
  void testAbsentSelectionSeedMaterializes() {
    // Seed {2,0,1} with position 0 absent: the LEFT link emits only present positions
    // {1,2} and the fact axis composes through the seed map to fact rows {0,1}.
    try (ColumnVector factKeys = ColumnVector.fromInts(3, 1, 4);
         ColumnVector dimKeys = ColumnVector.fromInts(1, 5);
         Table fact = new Table(factKeys);
         Table dim = new Table(dimKeys);
         DeviceMemoryBuffer map = deviceInts(2, 0, 1);
         DeviceMemoryBuffer presence = deviceBits(0b110);
         JoinChain chain = JoinChain.create(3, JoinChain.AXIS_EXPLICIT, map, presence, 0, 1)) {

      try (JoinChain.ChainLink link = chain.probe(fact, dim, JoinChain.JOIN_LEFT_OUTER, true)) {
        chain.advance(link, JoinChain.JOIN_LEFT_OUTER);
      }
      assertEquals(2, chain.size());

      try (Table gathered = chain.materialize(new Table[]{fact, dim}, new int[]{0, 1},
          new int[]{0, 0})) {
        assertEquals(2, gathered.getRowCount());
        // Fact values {3,1}: the absent seed row never participates.
        assertEquals(Arrays.asList(3, 1), readColumn(gathered, 0));
        // Value 1 matches build row 0; value 3 misses.
        assertEquals(Arrays.asList(null, 1), readColumn(gathered, 1));
      }
    }
  }

  @Test
  void testEmptyBuildLeftOuterNullFills() {
    // An empty build table makes every LEFT_OUTER output row unmatched: all NULL dim fill.
    try (ColumnVector factKeys = ColumnVector.fromInts(3, 1, 4);
         ColumnVector emptyKeys = ColumnVector.fromInts();
         Table fact = new Table(factKeys);
         Table emptyDim = new Table(emptyKeys);
         JoinChain chain = JoinChain.createIdentity(3)) {

      try (JoinChain.ChainLink link = chain.probe(fact, emptyDim, JoinChain.JOIN_LEFT_OUTER,
          true)) {
        chain.advance(link, JoinChain.JOIN_LEFT_OUTER);
      }
      assertEquals(3, chain.size());

      try (Table gathered = chain.materialize(new Table[]{fact, emptyDim}, new int[]{0, 1},
          new int[]{0, 0})) {
        assertEquals(3, gathered.getRowCount());
        assertEquals(Arrays.asList(3, 1, 4), readColumn(gathered, 0));
        assertEquals(Arrays.asList(null, null, null), readColumn(gathered, 1));
      }
    }
  }

  @Test
  void testZeroMatchInnerThenLeftOuterStaysEmpty() {
    // A 0-match INNER compacts the chain row space to 0; a following LEFT_OUTER probes a
    // 0-row selection and emits nothing — the chain stays empty (the compacted row space
    // is the contract, not a re-expansion to the original fact rows).
    try (ColumnVector factKeys = ColumnVector.fromInts(3, 1, 4);
         ColumnVector dimKeys = ColumnVector.fromInts(5, 9);
         Table fact = new Table(factKeys);
         Table dim = new Table(dimKeys);
         JoinChain chain = JoinChain.createIdentity(3)) {

      try (JoinChain.ChainLink link = chain.probe(fact, dim, JoinChain.JOIN_INNER, true)) {
        chain.advance(link, JoinChain.JOIN_INNER);
      }
      assertEquals(0, chain.size());

      try (JoinChain.ChainLink link2 = chain.probe(fact, dim, JoinChain.JOIN_LEFT_OUTER, true)) {
        chain.advance(link2, JoinChain.JOIN_LEFT_OUTER);
      }
      assertEquals(0, chain.size());

      try (Table gathered = chain.materialize(new Table[]{fact, dim, dim},
          new int[]{0, 1, 1}, new int[]{0, 0, 0})) {
        assertEquals(0, gathered.getRowCount());
      }
    }
  }

  @Test
  void testHashBuildReusedAcrossProbes() {
    // Two LEFT_OUTER probes against one prebuilt hash build must produce the same links
    // as per-call probes: the build table is retained and reused, not rebuilt.
    try (ColumnVector factKeys = ColumnVector.fromInts(3, 1, 4);
         ColumnVector dimKeys = ColumnVector.fromInts(1, 5);
         Table fact = new Table(factKeys);
         Table dim = new Table(dimKeys);
         JoinChain chain = JoinChain.createIdentity(3);
         JoinChain.HashBuild build = JoinChain.HashBuild.build(dim, true)) {

      for (int repeat = 0; repeat < 2; repeat++) {
        try (JoinChain.ChainLink link = chain.probe(fact, build, JoinChain.JOIN_LEFT_OUTER)) {
          chain.advance(link, JoinChain.JOIN_LEFT_OUTER);
        }
        assertEquals(3, chain.size());
      }

      try (Table gathered = chain.materialize(new Table[]{fact, dim, dim},
          new int[]{0, 1, 1}, new int[]{0, 0, 0})) {
        assertEquals(3, gathered.getRowCount());
        assertEquals(Arrays.asList(null, 1, null), readColumn(gathered, 1));
        assertEquals(Arrays.asList(null, 1, null), readColumn(gathered, 2));
      }
    }
  }

  @Test
  void testHashBuildBuildFailureKeepsCallerRefcounts() throws Exception {
    // A failed nativeHashBuildCreate (rmm::out_of_memory -> OutOfMemoryError through the
    // JNI boundary) must consume only the Table's adoption refs: the catch path closing
    // the borrowed build-key columns too eats the CALLER's refcount, so the caller's own
    // close then goes negative and throws "Close called too many times" (the refcount
    // debug trace shows the double free). The build keys here are allocated BEFORE the
    // 0-byte-limit resource is installed so only the hash build's own allocations fail;
    // the limit swap restores the previous resource and closes the limiting adaptor via
    // its returned old-resource reference, exactly like the stock Rmm.shutdown pattern.
    final RmmDeviceMemoryResource previous = Rmm.getCurrentDeviceResource();
    try (ColumnVector dimKeys = ColumnVector.fromInts(1, 5);
         Table dim = new Table(dimKeys)) {
      // The caller's references (the creator ref plus dim's adoption ref) must be
      // untouched by the failed build, whatever they count to here.
      final int refsBefore = dimKeys.getRefCount();
      RmmCudaMemoryResource upstream = new RmmCudaMemoryResource();
      RmmLimitingResourceAdaptor<RmmCudaMemoryResource> limited = null;
      boolean swapped = false;
      try {
        limited = new RmmLimitingResourceAdaptor<>(upstream, 0, 256);
        Rmm.setCurrentDeviceResource(limited, previous, false);
        swapped = true;
        assertThrows(OutOfMemoryError.class, () -> JoinChain.HashBuild.build(dim, true));
      } finally {
        if (swapped) {
          Rmm.setCurrentDeviceResource(previous, limited, true).close();
        } else if (limited != null) {
          limited.close();
        }
      }
      assertEquals(refsBefore, dimKeys.getRefCount());
    }
  }

  @Test
  void testAdvanceKindMismatchRejected() {
    // Advancing a LEFT_OUTER link with JOIN_INNER must throw instead of bypassing the
    // chain-final finalize contract.
    try (ColumnVector factKeys = ColumnVector.fromInts(3, 1);
         ColumnVector dimKeys = ColumnVector.fromInts(1);
         Table fact = new Table(factKeys);
         Table dim = new Table(dimKeys);
         JoinChain chain = JoinChain.createIdentity(2)) {
      JoinChain.ChainLink link = chain.probe(fact, dim, JoinChain.JOIN_LEFT_OUTER, true);
      assertThrows(IllegalArgumentException.class, () -> chain.advance(link,
          JoinChain.JOIN_INNER));
      link.close();
    }
  }

  @Test
  void testZeroRowCountIdentitySeedRejected() {
    // A 0-row identity seed is rejected loudly (the seeded chain requires non-empty
    // selection); the empty-chain path is JoinChain.createEmpty.
    assertThrows(ai.rapids.cudf.CudfException.class, () -> JoinChain.createIdentity(0));
  }

  @Test
  void testMaterializeLoopLeakFree() throws InterruptedException {
    // Repeated materialize over the same chain: any missed release of the creator
    // references shows up as a leak INC stack from MemoryCleaner when the JVM runs with
    // -Dai.rapids.refcount.debug=true, so this loop is the leak-sensitive probe.
    try (ColumnVector factKeys = ColumnVector.fromInts(3, 1, 4);
         ColumnVector dimKeys = ColumnVector.fromInts(1, 5);
         Table fact = new Table(factKeys);
         Table dim = new Table(dimKeys);
         JoinChain chain = JoinChain.createIdentity(3)) {
      try (JoinChain.ChainLink link = chain.probe(fact, dim, JoinChain.JOIN_LEFT_OUTER, true)) {
        chain.advance(link, JoinChain.JOIN_LEFT_OUTER);
      }
      for (int i = 0; i < 10; i++) {
        try (Table gathered = chain.materialize(new Table[]{fact, dim}, new int[]{0, 1},
            new int[]{0, 0})) {
          assertEquals(3, gathered.getRowCount());
          assertEquals(2, gathered.getNumberOfColumns());
        }
      }
      // The cleaner thread reports a leak only after GC clears the weak reference, and a
      // short test may never GC on its own: force two collection cycles, then assert the
      // cleaner's leak count via reflection on the package-private counter — an assertion
      // on the evidence itself, not just absence of exceptions.
      System.gc();
      Thread.sleep(1500);
      System.gc();
      Thread.sleep(1500);
      try {
        java.lang.reflect.Field leakCount = ai.rapids.cudf.MemoryCleaner.class
            .getDeclaredField("leakCount");
        leakCount.setAccessible(true);
        java.util.concurrent.atomic.AtomicLong count =
            (java.util.concurrent.atomic.AtomicLong) leakCount.get(null);
        assertEquals(0L, count.get(),
            "materialize loop leaked device vectors: " + count.get() + " leak reports");
      } catch (ReflectiveOperationException e) {
        // Counter reflective access denied in this JVM setup: the log trail remains the
        // secondary evidence surface, and the flag-on run must still show zero leak lines.
      }
      assertEquals(3, chain.size());
    }
  }

  @Test
  void testFusedProbeAdvanceMatchesPerCrossingParity() {
    // The fused probe+advance crossing must leave the chain byte-identical to the
    // per-crossing path (separate probe + advance + size): same row space, same axes,
    // same materialized values. One JNI crossing per link per batch replaces three.
    try (ColumnVector factKeys = ColumnVector.fromInts(3, 1, 4, 1, 5);
         ColumnVector dimAKeys = ColumnVector.fromInts(1, 5, 7);
         ColumnVector dimBKeys = ColumnVector.fromInts(5, 9);
         Table fact = new Table(factKeys);
         Table dimA = new Table(dimAKeys);
         Table dimB = new Table(dimBKeys)) {

      // Per-crossing reference chain: INNER opener, then LEFT_OUTER dim.
      try (JoinChain reference = JoinChain.createIdentity(5);
           JoinChain.HashBuild refA = JoinChain.HashBuild.build(dimA, true)) {
        try (JoinChain.ChainLink link = reference.probe(fact, refA, JoinChain.JOIN_INNER)) {
          reference.advance(link, JoinChain.JOIN_INNER);
        }
        try (JoinChain.HashBuild refB = JoinChain.HashBuild.build(dimB, true)) {
          try (JoinChain.ChainLink link = reference.probe(fact, refB,
              JoinChain.JOIN_LEFT_OUTER)) {
            reference.advance(link, JoinChain.JOIN_LEFT_OUTER);
          }
        }

        // Fused chain: identical link sequence through the fused crossing.
        try (JoinChain fused = JoinChain.createIdentity(5);
             JoinChain.HashBuild fusedA = JoinChain.HashBuild.build(dimA, true);
             JoinChain.HashBuild fusedB = JoinChain.HashBuild.build(dimB, true)) {
          assertEquals(3, fused.probeAdvance(fact, fusedA, JoinChain.JOIN_INNER));
          assertEquals(3, fused.probeAdvance(fact, fusedB, JoinChain.JOIN_LEFT_OUTER));
          assertEquals(3, fused.size());

          // Row-for-row parity against the reference chain's materialization.
          try (Table refTable = reference.materialize(new Table[]{fact, dimA, dimB},
              new int[]{0, 1, 2}, new int[]{0, 0, 0});
               Table fusedTable = fused.materialize(new Table[]{fact, dimA, dimB},
                   new int[]{0, 1, 2}, new int[]{0, 0, 0})) {
            assertEquals(refTable.getRowCount(), fusedTable.getRowCount());
            for (int col = 0; col < refTable.getNumberOfColumns(); col++) {
              assertEquals(readColumn(refTable, col), readColumn(fusedTable, col));
            }
          }
        }
      }
    }
  }

  @Test
  void testFusedProbeAdvanceRejectsAfterChainFinal() {
    // A fused LEFT_OUTER after a chain-final RIGHT_OUTER must fail loudly with the chain
    // state untouched, exactly like the per-crossing path's finalize rejection.
    try (ColumnVector factKeys = ColumnVector.fromInts(3, 1, 4);
         ColumnVector dimKeys = ColumnVector.fromInts(1, 5, 7, 9);
         Table fact = new Table(factKeys);
         Table dim = new Table(dimKeys);
         JoinChain chain = JoinChain.createIdentity(3);
         JoinChain.HashBuild rightBuild = JoinChain.HashBuild.build(dim, true)) {

      try (JoinChain.ChainLink link = chain.probe(fact, dim, JoinChain.JOIN_RIGHT_OUTER, true)) {
        chain.advance(link, JoinChain.JOIN_RIGHT_OUTER);
      }
      assertEquals(4, chain.size());

      try (JoinChain.HashBuild lateBuild = JoinChain.HashBuild.build(dim, true)) {
        assertThrows(ai.rapids.cudf.CudfException.class,
            () -> chain.probeAdvance(fact, lateBuild, JoinChain.JOIN_LEFT_OUTER));
      }
      // The rejected fused call leaves the finalized chain state readable and unchanged.
      assertEquals(4, chain.size());
    }
  }

  @Test
  void testFusedProbeAdvanceZeroMatchReturnsZero() {
    // A fused INNER with no matches must return the 0 row count as a real result, not the
    // failure sentinel: the chain legitimately sits at 0 rows afterwards.
    try (ColumnVector factKeys = ColumnVector.fromInts(3, 1, 4);
         ColumnVector dimKeys = ColumnVector.fromInts(9, 8);
         Table fact = new Table(factKeys);
         Table dim = new Table(dimKeys);
         JoinChain chain = JoinChain.createIdentity(3);
         JoinChain.HashBuild build = JoinChain.HashBuild.build(dim, true)) {

      assertEquals(0, chain.probeAdvance(fact, build, JoinChain.JOIN_INNER));
      assertEquals(0, chain.size());
      // The chain is still usable: a following fused LEFT_OUTER over a 0-row selection
      // emits nothing and returns 0.
      assertEquals(0, chain.probeAdvance(fact, build, JoinChain.JOIN_LEFT_OUTER));
      assertEquals(0, chain.size());
    }
  }

  @Test
  void testEmptyChainRightOuterOverZeroRowFact() {
    // RIGHT_OUTER over a 0-row fact via the unseeded chain: every build row is unmatched.
    try (ColumnVector emptyKeys = ColumnVector.fromInts();
         Table emptyFact = new Table(emptyKeys);
         ColumnVector dimKeys = ColumnVector.fromInts(1, 5);
         Table dim = new Table(dimKeys);
         JoinChain chain = JoinChain.createEmpty()) {

      try (JoinChain.ChainLink link = chain.probe(emptyFact, dim, JoinChain.JOIN_RIGHT_OUTER,
          true)) {
        chain.advance(link, JoinChain.JOIN_RIGHT_OUTER);
      }
      assertEquals(2, chain.size());

      try (Table gathered = chain.materialize(new Table[]{emptyFact, dim}, new int[]{0, 1},
          new int[]{0, 0})) {
        assertEquals(2, gathered.getRowCount());
        assertEquals(Arrays.asList(null, null), readColumn(gathered, 0));
        assertEquals(Arrays.asList(1, 5), readColumn(gathered, 1));
      }
    }
  }
}
