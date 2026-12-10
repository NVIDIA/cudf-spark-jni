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


package bench;

import ai.rapids.cudf.HostMemoryBuffer;
import com.nvidia.spark.rapids.jni.ParquetFooter;
import org.apache.parquet.format.ColumnChunk;
import org.apache.parquet.format.ColumnMetaData;
import org.apache.parquet.format.CompressionCodec;
import org.apache.parquet.format.Encoding;
import org.apache.parquet.format.FieldRepetitionType;
import org.apache.parquet.format.FileMetaData;
import org.apache.parquet.format.RowGroup;
import org.apache.parquet.format.SchemaElement;
import org.apache.parquet.format.Type;
import org.apache.parquet.format.Util;
import org.openjdk.jmh.annotations.Benchmark;
import org.openjdk.jmh.annotations.BenchmarkMode;
import org.openjdk.jmh.annotations.Level;
import org.openjdk.jmh.annotations.Mode;
import org.openjdk.jmh.annotations.OutputTimeUnit;
import org.openjdk.jmh.annotations.Param;
import org.openjdk.jmh.annotations.Scope;
import org.openjdk.jmh.annotations.Setup;
import org.openjdk.jmh.annotations.State;
import org.openjdk.jmh.annotations.TearDown;

import java.io.ByteArrayOutputStream;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.TimeUnit;

@State(Scope.Thread)
@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.MICROSECONDS)
public class FooterPruningBenchmark {
  @Param({"16", "128"})
  public int columns;

  @Param({"ASCII", "ONE_UNICODE", "MOSTLY_UNICODE"})
  public String names;

  private final ParquetFooter.StructElement projection = ParquetFooter.StructElement.builder()
      .addChild("selected", new ParquetFooter.ValueElement())
      .build();
  private HostMemoryBuffer footerBuffer;

  @Setup(Level.Trial)
  public void setup() throws Exception {
    String footerLibrary = System.getProperty("footer.library");
    if (footerLibrary != null) {
      System.load(footerLibrary);
    }
    List<SchemaElement> schema = new ArrayList<>();
    List<ColumnChunk> chunks = new ArrayList<>();
    SchemaElement root = new SchemaElement("schema");
    root.setNum_children(columns);
    schema.add(root);
    for (int i = 0; i < columns; i++) {
      boolean unicode = i > 0 &&
          (names.equals("MOSTLY_UNICODE") || (i == 1 && names.equals("ONE_UNICODE")));
      // These markers have the same length in UTF-8. Both implementations lowercase Ä identically.
      String name = i == 0 ? "Selected" : "Column" + (unicode ? "\u00c4" : "AA") + i;
      schema.add(new SchemaElement(name).setType(Type.INT32)
          .setRepetition_type(FieldRepetitionType.OPTIONAL));
      long offset = 4L + 100L * i;
      ColumnMetaData meta = new ColumnMetaData(Type.INT32, Collections.singletonList(Encoding.PLAIN),
          Collections.singletonList(name), CompressionCodec.UNCOMPRESSED, 10, 100, 100, offset);
      chunks.add(new ColumnChunk(offset).setMeta_data(meta));
    }
    RowGroup group = new RowGroup(chunks, columns * 100L, 10);
    FileMetaData metadata = new FileMetaData(1, schema, 10, Collections.singletonList(group));
    ByteArrayOutputStream bytes = new ByteArrayOutputStream();
    Util.writeFileMetaData(metadata, bytes);
    byte[] footer = bytes.toByteArray();
    footerBuffer = HostMemoryBuffer.allocate(footer.length);
    footerBuffer.setBytes(0, footer, 0, footer.length);
    if (prune() != 1) {
      throw new IllegalStateException("Expected exactly one selected column");
    }
  }

  @TearDown(Level.Trial)
  public void tearDown() {
    if (footerBuffer != null) {
      footerBuffer.close();
    }
  }

  @Benchmark
  public long prune() throws Exception {
    try (ParquetFooter footer = ParquetFooter.readAndFilter(footerBuffer, 0, -1, projection, true)) {
      return footer.getNumColumns();
    }
  }
}
