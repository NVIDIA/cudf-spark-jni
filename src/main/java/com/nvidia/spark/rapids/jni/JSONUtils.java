/*
 * Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import ai.rapids.cudf.*;

import java.util.List;

public class JSONUtils {
  // Loads libcudfjni.so for the native getMaxJSONPathDepth call below, which runs during
  // <clinit> before the lazy holder below ever initializes.
  static {
    NativeDepsLoader.loadNativeDeps();
  }

  public static final int MAX_PATH_DEPTH = getMaxJSONPathDepth();

  // One upload of the active JVM's identifier-part table per process, deferred to the first
  // getJsonObject* call: an eager static-initializer upload would run during executor startup
  // before Spark selects the GPU (or on CPU-only executors), targeting the wrong CUDA device or
  // crashing. The holder's class initialization (JLS 12.4.2) runs exactly once, under the JVM's
  // class-init lock, on the thread already holding a GPU ColumnVector.
  private static final class IdentifierPartTableHolder {
    static {
      initIdentifierPartTable(createIdentifierPartValues());
    }
    static void ensureInitialized() {}
  }

  // BigDecimal parses UTF-16 code units using the active JVM's digit table. Unicode versions
  // differ across Java releases, so the native decimal conversion must use this same table.
  private static final byte[] DECIMAL_DIGIT_VALUES = createDecimalDigitValues();

  private static byte[] createDecimalDigitValues() {
    byte[] values = new byte[Character.MAX_VALUE + 1];
    for (int codeUnit = Character.MIN_VALUE; codeUnit <= Character.MAX_VALUE; ++codeUnit) {
      char character = (char) codeUnit;
      values[codeUnit] = (byte) (Character.isDigit(character)
          ? Character.digit(character, 10) : -1);
    }
    return values;
  }

  // Root-level keywords end at a byte that cannot continue a Java identifier. Unicode versions
  // differ across Java releases, so the native tokenizer must consult the active JVM's
  // identifier-part table, built here from `Character.isJavaIdentifierPart` over all UTF-16
  // code units (1 = identifier part, 0 = not) and uploaded once by the holder above.
  private static byte[] createIdentifierPartValues() {
    byte[] values = new byte[Character.MAX_VALUE + 1];
    for (int codeUnit = Character.MIN_VALUE; codeUnit <= Character.MAX_VALUE; ++codeUnit) {
      values[codeUnit] = (byte) (Character.isJavaIdentifierPart((char) codeUnit) ? 1 : 0);
    }
    return values;
  }

  public enum PathInstructionType {
    WILDCARD,
    INDEX,
    NAMED
  }

  /**
   * Additional named-field selection policy for Spark json_tuple.
   * {@link #LAST_NON_NULL} selects the last non-null occurrence of a top-level field and
   * requires paths containing exactly one {@code NAMED} instruction. A lone surrogate in
   * any requested scalar string nulls the entire tuple, including for earlier duplicates.
   */
  public enum NamedFieldMatchPolicy {
    LAST_NON_NULL(1);

    private final int nativeId;

    NamedFieldMatchPolicy(int nativeId) {
      this.nativeId = nativeId;
    }
  }

  public static class PathInstructionJni {
    // type: byte, name: String, index: int
    private final byte type;
    private final String name;
    private final int index;

    public PathInstructionJni(PathInstructionType type, String name, long index) {
      this.type = (byte) type.ordinal();
      this.name = name;
      if (index > Integer.MAX_VALUE) {
        throw new IllegalArgumentException("index is too large " + index);
      }
      this.index = (int) index;
    }

    public PathInstructionJni(PathInstructionType type, String name, int index) {
      this.type = (byte) type.ordinal();
      this.name = name;
      this.index = index;
    }
  }

  /**
   * Extract a Spark JSONPath, optionally allowing '?' in quoted names (SPARK-46761).
   * Malformed paths produce nulls. The caller owns the returned column.
   * @throws CudfException if the path exceeds MAX_PATH_DEPTH
   */
  public static ColumnVector getJsonObject(ColumnView input, String path,
      boolean allowQuotedQuestionMark) {
    IdentifierPartTableHolder.ensureInitialized();
    assert input.getType().equals(DType.STRING) : "Input must be of STRING type";
    return new ColumnVector(getJsonObjectRaw(input.getNativeView(), path, allowQuotedQuestionMark));
  }

  /**
   * Extract a nonempty array of Spark JSONPaths in order, with the same syntax and depth
   * limit as the single-path overload. A positive memoryBudgetBytes limits temporary memory
   * unless a positive parallelOverride sets the batch size. The caller owns the returned table.
   * @throws CudfException if any path exceeds MAX_PATH_DEPTH
   */
  public static Table getJsonObjectMultiplePaths(ColumnView input, String[] paths,
      long memoryBudgetBytes, int parallelOverride, boolean allowQuotedQuestionMark) {
    if (paths.length == 0) {
      throw new IllegalArgumentException("Expected at least one JSON path");
    }
    IdentifierPartTableHolder.ensureInitialized();
    assert input.getType().equals(DType.STRING) : "Input must be of STRING type";
    return new Table(getJsonObjectRawPaths(input.getNativeView(), paths,
        memoryBudgetBytes, parallelOverride, allowQuotedQuestionMark));
  }

  private static native long getJsonObjectRaw(long input, String path,
      boolean allowQuotedQuestionMark);

  private static native long[] getJsonObjectRawPaths(long input, String[] paths,
      long memoryBudgetBytes, int parallelOverride, boolean allowQuotedQuestionMark);

  /**
   * Extract a JSON path from a JSON column. The path is processed in a Spark compatible way.
   * @param input the string column containing JSON
   * @param pathInstructions the instructions for the path processing
   * @return the result of processing the path
   */
  public static ColumnVector getJsonObject(ColumnVector input, PathInstructionJni[] pathInstructions) {
    IdentifierPartTableHolder.ensureInitialized();
    assert (input.getType().equals(DType.STRING)) : "Input must be of STRING type";
    int numTotalInstructions = pathInstructions.length;
    byte[] typeNums = new byte[numTotalInstructions];
    String[] names = new String[numTotalInstructions];
    int[] indexes = new int[numTotalInstructions];

    for (int i = 0; i < pathInstructions.length; i++) {
      PathInstructionJni current = pathInstructions[i];
      typeNums[i] = current.type;
      names[i] = current.name;
      indexes[i] = current.index;
    }
    return new ColumnVector(
        getJsonObject(input.getNativeView(), typeNums, names, indexes));
  }

  /**
   * Extract multiple JSON paths from a JSON column. The paths are processed in a Spark
   * compatible way.
   * @param input the string column containing JSON
   * @param paths the instructions for multiple paths
   * @return the result of processing each path in the order that they were passed in
   */
  public static ColumnVector[] getJsonObjectMultiplePaths(ColumnVector input,
                                                          List<List<PathInstructionJni>> paths) {
    return getJsonObjectMultiplePaths(input, paths, -1, -1);
  }

  /**
   * Extract multiple JSON paths from a JSON column using the requested named-field match policy.
   * {@link NamedFieldMatchPolicy#LAST_NON_NULL} supports paths containing exactly one
   * {@code NAMED} instruction and implements Spark json_tuple field selection.
   *
   * @param input the string column containing JSON
   * @param paths the instructions for multiple paths
   * @param matchPolicy the policy for selecting duplicate named fields
   * @return the result of processing each path in the order that they were passed in
   * @throws IllegalArgumentException if {@code matchPolicy} is null or does not support a path
   */
  public static ColumnVector[] getJsonObjectMultiplePaths(
      ColumnVector input,
      List<List<PathInstructionJni>> paths,
      NamedFieldMatchPolicy matchPolicy) {
    return getJsonObjectMultiplePaths(input, paths, -1, -1, matchPolicy);
  }

  /**
   * Extract multiple JSON paths from a JSON column. The paths are processed in a Spark
   * compatible way.
   * @param input the string column containing JSON
   * @param paths the instructions for multiple paths
   * @param memoryBudgetBytes a budget that is used to limit the amount of memory
   *                          that is used when processing the paths. This is a soft limit.
   *                          A value <= 0 disables this and all paths will be processed in parallel.
   * @param parallelOverride Set a maximum number of paths to be processed in parallel. The memory
   *                         budget can limit how many paths can be processed in parallel. This overrides
   *                         that automatically calculated value with a set value for benchmarking purposes.
   *                         A value <= 0 disables this.
   * @return the result of processing each path in the order that they were passed in
   */
  public static ColumnVector[] getJsonObjectMultiplePaths(ColumnVector input,
                                                          List<List<PathInstructionJni>> paths,
                                                          long memoryBudgetBytes,
                                                          int parallelOverride) {
    return getJsonObjectMultiplePathsInternal(
        input, paths, memoryBudgetBytes, parallelOverride, null);
  }

  /**
   * Extract multiple JSON paths from a JSON column using the requested named-field match policy.
   * {@link NamedFieldMatchPolicy#LAST_NON_NULL} supports paths containing exactly one
   * {@code NAMED} instruction and implements Spark json_tuple field selection.
   *
   * @param input the string column containing JSON
   * @param paths the instructions for multiple paths
   * @param memoryBudgetBytes a soft limit on temporary memory use, or a value {@code <= 0} to
   *                          process all paths in parallel
   * @param parallelOverride maximum paths to process in parallel, or a value {@code <= 0} to
   *                         disable the override
   * @param matchPolicy the policy for selecting duplicate named fields
   * @return the result of processing each path in the order that they were passed in
   * @throws IllegalArgumentException if {@code matchPolicy} is null or does not support a path
   */
  public static ColumnVector[] getJsonObjectMultiplePaths(
      ColumnVector input,
      List<List<PathInstructionJni>> paths,
      long memoryBudgetBytes,
      int parallelOverride,
      NamedFieldMatchPolicy matchPolicy) {
    if (matchPolicy == null) {
      throw new IllegalArgumentException("matchPolicy must not be null");
    }
    validateLastNonNullPaths(paths);
    return getJsonObjectMultiplePathsInternal(
        input, paths, memoryBudgetBytes, parallelOverride, matchPolicy);
  }

  private static void validateLastNonNullPaths(List<List<PathInstructionJni>> paths) {
    for (List<PathInstructionJni> path : paths) {
      if (path.size() != 1 ||
          path.get(0).type != (byte) PathInstructionType.NAMED.ordinal()) {
        throw new IllegalArgumentException(
            "LAST_NON_NULL requires paths containing exactly one named instruction");
      }
    }
  }

  private static ColumnVector[] getJsonObjectMultiplePathsInternal(
      ColumnVector input,
      List<List<PathInstructionJni>> paths,
      long memoryBudgetBytes,
      int parallelOverride,
      NamedFieldMatchPolicy matchPolicy) {
    IdentifierPartTableHolder.ensureInitialized();
    assert (input.getType().equals(DType.STRING)) : "Input must be of STRING type";
    int[] pathOffsets = new int[paths.size() + 1];
    int offset = 0;
    for (int i = 0; i < paths.size(); i++) {
      pathOffsets[i] = offset;
      offset += paths.get(i).size();
    }
    pathOffsets[paths.size()] = offset;
    int numTotalInstructions = offset;
    byte[] typeNums = new byte[numTotalInstructions];
    String[] names = new String[numTotalInstructions];
    int[] indexes = new int[numTotalInstructions];

    for (int i = 0; i < paths.size(); i++) {
      for (int j = 0; j < paths.get(i).size(); j++) {
        PathInstructionJni current = paths.get(i).get(j);
        typeNums[pathOffsets[i] + j] = current.type;
        names[pathOffsets[i] + j] = current.name;
        indexes[pathOffsets[i] + j] = current.index;
      }
    }
    long[] ptrs;
    if (matchPolicy != null) {
      ptrs = getJsonObjectMultiplePathsWithMatchPolicy(input.getNativeView(), typeNums,
          names, indexes, pathOffsets, memoryBudgetBytes, parallelOverride, matchPolicy.nativeId);
    } else {
      ptrs = getJsonObjectMultiplePaths(input.getNativeView(), typeNums,
          names, indexes, pathOffsets, memoryBudgetBytes, parallelOverride);
    }
    ColumnVector[] ret = new ColumnVector[ptrs.length];
    for (int i = 0; i < ptrs.length; i++) {
      ret[i] = new ColumnVector(ptrs[i]);
    }
    return ret;
  }


  /**
   * The type of the map values produced by {@link #extractRawMapFromJsonString(ColumnView,
   * JSONOptions, MapValueType)}, selecting how each JSON value is interpreted.
   */
  public enum MapValueType {
    /** Map values are scalar strings, producing a {@code List<Struct<String,String>>} column. */
    STRING,
    /**
     * Map values are JSON arrays of strings, producing a
     * {@code List<Struct<String,List<String>>>} column.
     */
    ARRAY_OF_STRING
  }

  /**
   * Extract key-value pairs for each output map from the given json strings. Keys and values are
   * rendered to match Spark's `from_json` for the schema {@code MapType[StringType, StringType]}
   * (Jackson semantics): string keys/values are de-quoted and JSON-unescaped; floats re-render via
   * Java `Double.toString`; integer leading zeros and `-0` are stripped; the `NaN`/`Infinity`
   * spellings become their quoted canonical forms; a nested object/array value is re-serialized to
   * Spark's compact form (whitespace dropped, inner strings re-escaped, inner numbers
   * re-rendered). A JSON `null` value keeps its pair but nulls the corresponding entry of the
   * values child.
   * <p/>
   * A row is nullified when the input row is null, empty, whitespace only, or not a valid JSON
   * object, or when any of its values is a number the JSON parser refuses. The parser caps a
   * number's digit count (signs, `.`, `e`/`E`, and leading zeros excluded) and applies that cap to
   * integers and floats alike; a number past it makes the record a Spark bad record, so the whole
   * row becomes null instead of that value rendering.
   *
   * @param input The input strings column in which each row specifies a json object
   * @param opts The options for parsing JSON strings
   * @return A map column (i.e., a column of type {@code List<Struct<String,String>>}) in
   *         which the key-value pairs are extracted from the input json strings
   * This overload is retained temporarily for backward compatibility. Use
   * {@link #extractRawMapFromJsonString(ColumnView, JSONOptions, MapValueType)} with
   * {@link MapValueType#STRING}, or {@link MapValueType#ARRAY_OF_STRING} for the array-valued
   * variant that produces {@code List<Struct<String,List<String>>>}; remove this overload after
   * all callers migrate.
   */
  public static ColumnVector extractRawMapFromJsonString(ColumnView input, JSONOptions opts) {
    return extractRawMapFromJsonString(input, opts, MapValueType.STRING);
  }

  /**
   * Extract key-value pairs for each output map from the given json strings. Keys and values are
   * rendered to match Spark's `from_json` StringType conversion (Jackson semantics): string
   * keys/values/elements are de-quoted and JSON-unescaped; floats re-render via Java
   * `Double.toString`; integer leading zeros and `-0` are stripped; the `NaN`/`Infinity` spellings
   * become their quoted canonical forms; nested objects/arrays are re-serialized to Spark's
   * compact form (whitespace dropped, inner strings re-escaped, inner numbers re-rendered).
   * <p/>
   * For BOTH value types, a row is nullified when the input row is null, empty, whitespace only, or
   * not a valid JSON object, or when any number in it is one the JSON parser refuses. The parser
   * caps a number's digit count (signs, `.`, `e`/`E`, and leading zeros excluded) and applies that
   * cap to integers and floats alike; a number past it makes the record a Spark bad record, so the
   * whole row becomes null instead of that number rendering -- as an array element just as much as
   * a direct value. This is independent of the array-schema type-mismatch rule described below.
   * <p/>
   * The {@code valueType} parameter selects how each JSON value is interpreted and therefore the
   * shape of the output map column:<br>
   * - {@link MapValueType#STRING}: values are scalar strings, producing a column of type
   *   {@code List<Struct<String,String>>}. A JSON {@code null} value keeps its pair but nulls the
   *   corresponding entry of the values child.<br>
   * - {@link MapValueType#ARRAY_OF_STRING}: values are JSON arrays of strings, producing a column of
   *   type {@code List<Struct<String,List<String>>>} (targets Spark's `from_json` for the schema
   *   {@code MapType[StringType, ArrayType[StringType]]}).
   * <p/>
   * For {@link MapValueType#ARRAY_OF_STRING}, each value is expected to be a JSON array. A value
   * that is the JSON {@code null} literal yields a null inner list while keeping the map row,
   * whereas a value that is non-null but not an array (a scalar or an object) is treated as a bad
   * record and nullifies the entire output map row, matching Spark's `from_json`. Array elements
   * are rendered like the map values above, and a literal {@code null} element produces a null
   * element.
   *
   * @param input The input strings column in which each row specifies a json object
   * @param opts The options for parsing JSON strings
   * @param valueType The interpretation of the map values, selecting the output column shape
   * @return A map column whose value type is determined by {@code valueType}, in which the keys and
   *         values are extracted from the input json strings
   */
  public static ColumnVector extractRawMapFromJsonString(ColumnView input, JSONOptions opts,
                                                         MapValueType valueType) {
    assert (input.getType().equals(DType.STRING)) : "Input must be of STRING type";
    switch (valueType) {
      case STRING:
        return new ColumnVector(extractRawMapFromJsonString(input.getNativeView(),
            opts.isNormalizeSingleQuotes(),
            opts.leadingZerosAllowed(),
            opts.nonNumericNumbersAllowed(),
            opts.unquotedControlChars()));
      case ARRAY_OF_STRING:
        return new ColumnVector(extractRawMapArrayFromJsonString(input.getNativeView(),
            opts.isNormalizeSingleQuotes(),
            opts.leadingZerosAllowed(),
            opts.nonNumericNumbersAllowed(),
            opts.unquotedControlChars()));
      default:
        throw new IllegalArgumentException("Unsupported map value type: " + valueType);
    }
  }

  /**
   * Parse a JSON string into a struct column following by the given data schema.
   * <p/>
   * Many JSON options in the given {@code opts} parameter are ignored from passing down to the
   * native code. That is because these options are hard-coded with the same values in both the
   * plugin code and native code. Specifically:<br>
   * - {@code RecoverWithNull: true}<br>
   * - {@code MixedTypesAsStrings: true}<br>
   * - {@code NormalizeWhitespace: true}<br>
   * - {@code KeepQuotes: true}<br>
   * - {@code StrictValidation: true}<br>
   * - {@code Experimental: true}
   * <p/>
   * If a descendant JSON value has a category that does not match the schema, only its affected
   * depth-one parent is null for that input row. Other top-level fields in the row are preserved.
   *
   * @param input The input strings column in which each row specifies a json object
   * @param schema The schema of the output struct column
   * @param opts The options for parsing JSON strings
   * @param isUSLocale Whether the current local is US locale, used when converting strings to
   *        decimal types
   * @return A struct column in which each row is parsed from the corresponding json string
   */
  public static ColumnVector fromJSONToStructs(ColumnView input, Schema schema, JSONOptions opts,
                                               boolean isUSLocale) {
    assert (input.getType().equals(DType.STRING)) : "Input must be of STRING type";
    return new ColumnVector(fromJSONToStructs(input.getNativeView(),
        schema.getFlattenedColumnNames(),
        schema.getFlattenedNumChildren(),
        schema.getFlattenedTypeIds(),
        schema.getFlattenedTypeScales(),
        schema.getFlattenedDecimalPrecisions(),
        opts.isNormalizeSingleQuotes(),
        opts.leadingZerosAllowed(),
        opts.nonNumericNumbersAllowed(),
        opts.unquotedControlChars(),
        isUSLocale,
        DECIMAL_DIGIT_VALUES));
  }

  /**
   * Convert from a strings column to a column with the desired type given by a data schema.
   *
   * @param input The input strings column
   * @param schema The schema of the output column
   * @param allowedNonNumericNumbers Whether non-numeric numbers are allowed, used when converting
   *        strings to float types
   * @param isUSLocale Whether the current local is US locale, used when converting strings to
   *        decimal types
   * @return A column with the desired data type
   */
  public static ColumnVector convertFromStrings(ColumnView input, Schema schema,
                                                boolean allowedNonNumericNumbers,
                                                boolean isUSLocale) {
    assert (input.getType().equals(DType.STRING)) : "Input must be of STRING type";
    return new ColumnVector(convertFromStrings(input.getNativeView(),
        schema.getFlattenedNumChildren(),
        schema.getFlattenedTypeIds(),
        schema.getFlattenedTypeScales(),
        schema.getFlattenedDecimalPrecisions(),
        allowedNonNumericNumbers,
        isUSLocale,
        DECIMAL_DIGIT_VALUES));
  }

  /**
   * Remove quotes from each string in the given strings column.
   * <p/>
   * If `nullifyIfNotQuoted` is true, an input string that is not quoted will result in a null.
   * Otherwise, the output will be the same as the unquoted input.
   *
   * @param input The input strings column
   * @param nullifyIfNotQuoted Whether to output a null row if the input string is not quoted
   * @return A strings column in which quotes are removed from all strings
   */
  public static ColumnVector removeQuotes(ColumnView input, boolean nullifyIfNotQuoted) {
    assert (input.getType().equals(DType.STRING)) : "Input must be of STRING type";
    return new ColumnVector(removeQuotes(input.getNativeView(), nullifyIfNotQuoted));
  }

  private static native int getMaxJSONPathDepth();

  private static native void initIdentifierPartTable(byte[] identifierPartValues);

  private static native long getJsonObject(long input,
                                           byte[] typeNums,
                                           String[] names,
                                           int[] indexes);

  private static native long[] getJsonObjectMultiplePaths(long input,
                                                          byte[] typeNums,
                                                          String[] names,
                                                          int[] indexes,
                                                          int[] pathOffsets,
                                                          long memoryBudgetBytes,
                                                          int parallelOverride);

  private static native long[] getJsonObjectMultiplePathsWithMatchPolicy(
      long input,
      byte[] typeNums,
      String[] names,
      int[] indexes,
      int[] pathOffsets,
      long memoryBudgetBytes,
      int parallelOverride,
      int matchPolicy);

  private static native long extractRawMapFromJsonString(long input,
                                                         boolean normalizeSingleQuotes,
                                                         boolean leadingZerosAllowed,
                                                         boolean nonNumericNumbersAllowed,
                                                         boolean unquotedControlChars);

  private static native long extractRawMapArrayFromJsonString(long input,
                                                              boolean normalizeSingleQuotes,
                                                              boolean leadingZerosAllowed,
                                                              boolean nonNumericNumbersAllowed,
                                                              boolean unquotedControlChars);

  private static native long fromJSONToStructs(long input,
                                               String[] names,
                                               int[] numChildren,
                                               int[] typeIds,
                                               int[] typeScales,
                                               int[] typePrecision,
                                               boolean normalizeSingleQuotes,
                                               boolean leadingZerosAllowed,
                                               boolean nonNumericNumbersAllowed,
                                               boolean unquotedControlChars,
                                               boolean isUSLocale,
                                               byte[] decimalDigitValues);

  private static native long convertFromStrings(long input,
                                                int[] numChildren,
                                                int[] typeIds,
                                                int[] typeScales,
                                                int[] typePrecision,
                                                boolean nonNumericNumbersAllowed,
                                                boolean isUSLocale,
                                                byte[] decimalDigitValues);

  private static native long removeQuotes(long input, boolean nullifyIfNotQuoted);
}
