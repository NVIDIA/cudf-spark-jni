# Native Parquet footer Unicode benchmark

[Issue #16931](https://github.com/NVIDIA/cudf-spark/issues/16931) covers two native footer
failures in case-insensitive reads. The C locale can cause an exception even when the projection
excludes the non-ASCII fields. Under a UTF-8 locale, Greek final sigma and dotted capital I can
silently be treated as missing columns.

## Reproduce the read

From this directory, run the script with a cuDF for Spark distribution jar and Spark 3.5.5
on JDK 17. Repeat with the baseline and patched plugin jars.

```sh
for locale in C en_US.utf8; do
  LANG="$locale" LC_ALL="$locale" "$SPARK_HOME/bin/spark-shell" \
    --master 'local[2]' \
    --jars "$PLUGIN_JAR" \
    --conf spark.plugins=com.nvidia.spark.SQLPlugin \
    --conf spark.cudf.memory.pinnedPool.size=0 \
    -i Reproduce.scala </dev/null
done
```

The baseline GPU read fails under the C locale and returns nulls for the two projected Unicode
fields under UTF-8. With the patch, both GPU projections match CPU in both locales.

## Run the JMH benchmark

Use two CUDA-classified JNI jars built with the same build settings or two matching cuDF for
Spark distribution jars. For this comparison the baseline revision was
`de678210775657adf70b9b2b6a204dd6b2242c89`.
Set BASE_JAR and FIXED_JAR to absolute paths and SPARK_HOME to a Spark 3.5.5 distribution
with a jars directory. The Spark jars supply the runtime logging and compression dependencies.

```sh
for artifact in org.openjdk.jmh:jmh-core:1.37 \
    org.openjdk.jmh:jmh-generator-annprocess:1.37 \
    org.apache.parquet:parquet-format-structures:1.15.2; do
  mvn -q dependency:get -Dartifact="$artifact"
done

m2="$HOME/.m2/repository"
deps="$m2/org/openjdk/jmh/jmh-core/1.37/jmh-core-1.37.jar"
deps="$deps:$m2/org/openjdk/jmh/jmh-generator-annprocess/1.37/jmh-generator-annprocess-1.37.jar"
deps="$deps:$m2/org/apache/parquet/parquet-format-structures/1.15.2/parquet-format-structures-1.15.2.jar"
deps="$deps:$m2/net/sf/jopt-simple/jopt-simple/5.0.4/jopt-simple-5.0.4.jar"
deps="$deps:$m2/org/apache/commons/commons-math3/3.6.1/commons-math3-3.6.1.jar"

mkdir -p classes
javac -encoding UTF-8 -cp "$BASE_JAR:$deps:$SPARK_HOME/jars/*" \
  -d classes FooterPruningBenchmark.java

for variant in before after; do
  jar="$BASE_JAR"
  if [ "$variant" = after ]; then jar="$FIXED_JAR"; fi
  LANG=en_US.utf8 LC_ALL=en_US.utf8 \
    java -cp "classes:$jar:$deps:$SPARK_HOME/jars/*" org.openjdk.jmh.Main \
    'bench.FooterPruningBenchmark.prune' -f 3 -t 1 -wi 3 -i 5 -w 500ms -r 500ms \
    -foe true -prof gc -jvmArgsAppend '-Xms512m -Xmx512m' \
    -rf json -rff "$variant.json"
done
```

The measurements below used an equivalent setup with a shared cuDF runtime and separately
compiled baseline and patched footer JNI libraries. For that setup, append
`-Dfooter.library=/absolute/path/libfooter.so` to the fork JVM options for each variant.
Each operation parses an in-memory footer with one row group, projects one ASCII column, and
closes the filtered footer. The name variants use equal UTF-8 byte lengths. The fixture uses
non-ASCII names that both implementations can lowercase under UTF-8.

## Results

JMH 1.37 on OpenJDK 8u514 and AMD Ryzen Threadripper PRO 5975WX. One benchmark thread,
three forks per case, three 500 ms warmup iterations and five 500 ms measurement iterations.
The JVMs were pinned to CPUs 4–7. The errors are JMH's 99.9% confidence interval half-widths.

| Columns | Non-ASCII names | Before (µs/footer) | After (µs/footer) | Change |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 0 | 7.17 ± 0.08 | 5.30 ± 0.09 | −26% |
| 16 | 1 | 7.24 ± 0.04 | 5.94 ± 0.16 | −18% |
| 16 | 15 | 7.33 ± 0.04 | 10.17 ± 0.07 | +39% |
| 128 | 0 | 48.45 ± 0.40 | 32.78 ± 0.58 | −32% |
| 128 | 1 | 48.95 ± 1.11 | 33.96 ± 0.33 | −31% |
| 128 | 127 | 49.76 ± 0.92 | 72.47 ± 1.14 | +46% |

The comparison measures the complete patch, including removal of a SchemaElement copy.
Comparing the one-name and mostly non-ASCII cases within the patched build gives about
0.30–0.31 µs per additional non-ASCII name, including JNI, conversion, and byte-array copies.
The measurements cover the footer workload on one thread.
