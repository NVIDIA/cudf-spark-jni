/*
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import java.time.LocalDate;
import java.time.ZoneId;
import java.time.ZoneOffset;
import java.time.format.DateTimeFormatter;
import java.time.format.DateTimeFormatterBuilder;
import java.time.format.SignStyle;
import java.time.temporal.ChronoField;
import java.text.ParsePosition;
import java.util.Objects;

import ai.rapids.cudf.*;

/** Utility class for casting between string columns and native type columns */
public class CastStrings {
  static {
    NativeDepsLoader.loadNativeDeps();
  }

  /** Corrected time parser policy. */
  public static final int TIME_PARSER_POLICY_CORRECTED = 0;

  /** Legacy time parser policy. */
  public static final int TIME_PARSER_POLICY_LEGACY = 1;

  /** Exception time parser policy. */
  public static final int TIME_PARSER_POLICY_EXCEPTION = 2;

  // Older JDKs also accept optional offset seconds for XX/XXX. Match the running
  // formatter instead of assuming every supported Spark runtime has the same behavior.
  private static final boolean OPTIONAL_OFFSET_SECONDS = accepts(
      DateTimeFormatter.ofPattern("XXX"), "+00:00:01");
  private static final boolean EMPTY_FRACTION = accepts(new DateTimeFormatterBuilder()
      .appendFraction(ChronoField.NANO_OF_SECOND, 1, 3, false).appendLiteral('Z').toFormatter(), "Z");
  private static final boolean ADJACENT_SINGLE_FRACTION = accepts(new DateTimeFormatterBuilder()
      .appendValue(ChronoField.YEAR, 4, 19, SignStyle.EXCEEDS_PAD)
      .appendFraction(ChronoField.NANO_OF_SECOND, 1, 1, false).toFormatter(), "20241");

  private static boolean accepts(DateTimeFormatter formatter, String input) {
    ParsePosition position = new ParsePosition(0);
    formatter.parseUnresolved(input, position);
    return position.getIndex() == input.length();
  }

  /**
   * Convert a string column to an integer column of a specified type stripping away leading and
   * trailing spaces.
   *
   * @param cv the column data to process.
   * @param ansiMode true if invalid data are errors, false if they should be nulls.
   * @param type the type of the return column.
   * @return the converted column.
   */
  public static ColumnVector toInteger(ColumnView cv, boolean ansiMode, DType type) {
    return toInteger(cv, ansiMode, true, type);
  }

  /**
   * Convert a string column to an integer column of a specified type.
   *
   * @param cv the column data to process.
   * @param ansiMode true if invalid data are errors, false if they should be nulls.
   * @param strip true if leading and trailing spaces should be ignored when parsing.
   * @param type the type of the return column.
   * @return the converted column.
   */
  public static ColumnVector toInteger(ColumnView cv, boolean ansiMode, boolean strip, DType type) {
    return new ColumnVector(toInteger(cv.getNativeView(), ansiMode, strip,
        type.getTypeId().getNativeId()));
  }

  /**
   * Convert a string column to an integer column of a specified type stripping away leading and
   * trailing whitespace.
   *
   * @param cv the column data to process.
   * @param ansiMode true if invalid data are errors, false if they should be nulls.
   * @param precision the output precision.
   * @param scale the output scale.
   * @return the converted column.
   */
  public static ColumnVector toDecimal(ColumnView cv, boolean ansiMode, int precision, int scale) {
    return toDecimal(cv, ansiMode, true, precision, scale);
  }

  /**
   * Convert a string column to an integer column of a specified type.
   *
   * @param cv the column data to process.
   * @param ansiMode true if invalid data are errors, false if they should be nulls.
   * @param strip true if leading and trailing white space should be stripped.
   * @param precision the output precision.
   * @param scale the output scale.
   * @return the converted column.
   */
  public static ColumnVector toDecimal(ColumnView cv, boolean ansiMode, boolean strip,
      int precision, int scale) {
    return new ColumnVector(toDecimal(cv.getNativeView(), ansiMode, strip, precision, scale));
  }

  /**
   * Convert a float column to a formatted string column.
   *
   * @param cv the column data to process
   * @param digits the number of digits to display after the decimal point
   * @return the converted column
   */
  public static ColumnVector fromFloatWithFormat(ColumnView cv, int digits) {
    return new ColumnVector(fromFloatWithFormat(cv.getNativeView(), digits));
  }

  /**
   * Convert a float or double column to a string column.
   *
   * @param cv the column data to process
   * @return the converted column
   */
  public static ColumnVector fromFloat(ColumnView cv) {
    return fromFloat(cv, false);
  }

  /**
   * Convert a float or double column to a string column.
   *
   * @param cv the column data to process
   * @param jsonString true if non-finite values should include JSON quotes, e.g. {@code "NaN"}.
   * @return the converted column
   */
  public static ColumnVector fromFloat(ColumnView cv, boolean jsonString) {
    return new ColumnVector(fromFloat(cv.getNativeView(), jsonString));
  }

  /**
   * Convert a decimal column to a string column.
   *
   * @param cv the column data to process
   * @return the converted column
   */
  public static ColumnVector fromDecimal(ColumnView cv) {
    return new ColumnVector(fromDecimal(cv.getNativeView()));
  }

  public static ColumnVector fromLongToBinary(ColumnView cv) {
    return new ColumnVector(fromLongToBinary(cv.getNativeView()));
  }

  /**
   * Convert a string column to a given floating-point type column.
   *
   * @param cv the column data to process.
   * @param ansiMode true if invalid data are errors, false if they should be nulls.
   * @param type the type of the return column.
   * @return the converted column.
   */
  public static ColumnVector toFloat(ColumnView cv, boolean ansiMode, DType type) {
    return new ColumnVector(toFloat(cv.getNativeView(), ansiMode, type.getTypeId().getNativeId()));
  }

  /**
   * Parse CSV floating-point strings according to Apache Spark's {@code UnivocityParser}
   * semantics for {@code FloatType} and {@code DoubleType}.
   *
   * <p>Each non-null input string is first compared byte-for-byte (case-sensitively and without
   * whitespace trimming) against {@code nanValue}, {@code negativeInf}, and {@code positiveInf},
   * in that precedence order. If none match, leading and trailing ASCII characters {@code <= 0x20}
   * are trimmed, an optional leading {@code +} or {@code -} is accepted, special literals are
   * restricted to exact case-sensitive {@code NaN} and {@code Infinity}, and decimal numeric
   * strings delegate to the shared {@link #toFloat} decimal parser (inheriting its decimal-only
   * syntax and rounding behavior). Input nulls and invalid strings produce nulls.
   *
   * @param input the input string column (non-empty columns require 32-bit offsets)
   * @param type the output floating-point type ({@code DType.FLOAT32} or {@code DType.FLOAT64})
   * @param nanValue the CSV {@code nanValue} option (Spark default {@code "NaN"})
   * @param negativeInf the CSV {@code negativeInf} option (Spark default {@code "-Inf"})
   * @param positiveInf the CSV {@code positiveInf} option (Spark default {@code "Inf"})
   * @return a {@code FLOAT32} or {@code FLOAT64} column with nulls for null or invalid inputs
   */
  public static ColumnVector parseCsvFloat(ColumnView input, DType type,
      String nanValue, String negativeInf, String positiveInf) {
    Objects.requireNonNull(input, "input must not be null");
    Objects.requireNonNull(type, "type must not be null");
    Objects.requireNonNull(nanValue, "nanValue must not be null");
    Objects.requireNonNull(negativeInf, "negativeInf must not be null");
    Objects.requireNonNull(positiveInf, "positiveInf must not be null");
    return new ColumnVector(parseCsvFloat(input.getNativeView(), type.getTypeId().getNativeId(),
        nanValue, negativeInf, positiveInf));
  }


  public static ColumnVector toIntegersWithBase(ColumnView cv, int base,
    boolean ansiEnabled, DType type) {
    return new ColumnVector(toIntegersWithBase(cv.getNativeView(), base, ansiEnabled,
      type.getTypeId().getNativeId()));
  }

  /**
   * Converts an integer column to a string column by converting the underlying integers to the
   * specified base.
   *
   * Note: Right now we only support base 10 and 16. The hexadecimal values will be
   * returned without leading zeros or padding at the end
   * 
   * Example:
   * input = [123, -1, 0, 27, 342718233]
   * s = fromIntegersWithBase(input, 16)
   * s is [ '7B', 'FFFFFFFF', '0', '1B', '146D7719']
   * s = fromIntegersWithBase(input, 10)
   * s is ['123', '-1', '0', '27', '342718233']
   *
   * @param cv The input integer column to be converted.
   * @param base base that we want to convert to (currently only 10/16)
   * @return a new String ColumnVector
   */
  public static ColumnVector fromIntegersWithBase(ColumnView cv, int base) {
    return new ColumnVector(fromIntegersWithBase(cv.getNativeView(), base));
  }

  /**
   * Convert a strings/binary column to its hexadecimal representation.
   * Each byte is converted to a 2-character uppercase hex string.
   * For example, "AB" (bytes 0x41, 0x42) becomes "4142".
   *
   * @param cv The input strings column
   * @return a new String ColumnVector with hex representation
   */
  public static ColumnVector bytesToHex(ColumnView cv) {
    return new ColumnVector(bytesToHex(cv.getNativeView()));
  }

  /**
   * Decode hexadecimal strings into binary values. Invalid strings become null.
   *
   * @param cv The input strings column
   * @return a new LIST<UINT8> ColumnVector containing the decoded bytes
   */
  public static ColumnVector hexToBytes(ColumnView cv) {
    return new ColumnVector(hexToBytes(cv.getNativeView()));
  }

  /**
   * Trims and parses strings to intermediate result.
   * This is the first phase of casting string with timezone to timestamp.
   *
   * Intermediate result is a struct column with 6 sub-columns:
   * - Parse Result type: 0 Success, 1 invalid e.g. year is 7 digits 1234567
   * - seconds part of parsed UTC timestamp, it's from yyyy-mm-dd hh:mm:ss part of input string
   * - microseconds part of parsed UTC timestamp, it's from sub-second part of input string
   * - Timezone type: 0 unspecified, 1 fixed type, 2 other type, 3 invalid
   * - Timezone offset for fixed type, only applies to fixed type
   * - Timezone index to `GpuTimeZoneDB.getTimezoneInfo` table
   *
   * Note, need to use two columns (seconds and microseconds) to represent
   * the parsed timestamp string for a corner case:
   * The parsed timestamp is overflow for int64 integer, but after
   * rebasing according to timezone, it is not overflow.
   * This is a very rare case, but we need to handle it.
   *
   * @param input The input String column contains timestamp strings
   * @param defaultTimeZoneIndex The default timezone index to `GpuTimeZoneDB`
   *   timezone info table.
   * @param defaultEpochDay Default epoch day to use if just time, it's current date.
   * @param tzNameToIndexMap Timezone name to row index of timezone info table.
   *   Refer to `GpuTimeZoneDB.getTimezoneInfo` for more details.
   * @param timezoneInfo Timezone info table contains fixed-transitions and DST rules.
   * @param sparkVersion Spark version
   * @return a struct column contains 6 columns described above.
   */
  static ColumnVector parseTimestampStrings(
      ColumnView input,
      int defaultTimeZoneIndex,
      long defaultEpochDay,
      ColumnView tzNameToIndexMap,
      Table timezoneInfo,
      Version sparkVersion) {

    return new ColumnVector(parseTimestampStringsToIntermediate(
        input.getNativeView(), defaultTimeZoneIndex,
        defaultEpochDay, tzNameToIndexMap.getNativeView(), timezoneInfo.getNativeView(),
        sparkVersion.getPlatformOrdinal(), sparkVersion.getMajor(),
        sparkVersion.getMinor(), sparkVersion.getPatch()));
  }

  private static ColumnVector convertToTimestamp(
      long originInputNullCount,
      ColumnView invalid,
      ColumnView ts_seconds,
      ColumnView ts_microseconds,
      ColumnView tzType,
      ColumnView tzOffset,
      ColumnView tzIndex,
      boolean ansi_enabled) {
    ColumnVector result = GpuTimeZoneDB.fromTimestampToUtcTimestampWithTzCv(
          invalid, ts_seconds, ts_microseconds, tzType, tzOffset, tzIndex);

    try (ColumnVector tmp = result) {
      if (ansi_enabled && result.getNullCount() > originInputNullCount) {
        // has new nulls, means has any invalid data,
        // e.g.: format is invalid, year is not supported 7 digits
        // protocol: if ansi mode and has any invalid data, return null
        return null;
      } else {
        return tmp.incRefCount();
      }
    }
  }

  /**
   * Trims and parses a string column with timezones to timestamp.
   *
   * Refer to: https://github.com/apache/spark/blob/v3.5.0/sql/api/src/main/scala/
   * org/apache/spark/sql/catalyst/util/SparkDateTimeUtils.scala#L544
   *
   * Use the default timezone if timestamp string does not contain timezone.
   *
   * Supports the following formats:
   * `[+-]yyyy[y][y]`
   * `[+-]yyyy[y][y]-m[m]`
   * `[+-]yyyy[y][y]-m[m]-d[d]`
   * `[+-]yyyy[y][y]-m[m]-d[d] `
   * `[+-]yyyy[y][y]-m[m]-d[d] [h]h:[m]m:[s]s.[ms][ms][ms][us][us][us][zone_id]`
   * `[+-]yyyy[y][y]-m[m]-d[d]T[h]h:[m]m:[s]s.[ms][ms][ms][us][us][us][zone_id]`
   *
   * The max length of yyyy[y][y] is 6 digits.
   *
   * Supports the following zone id forms:
   * - Z - Zulu timezone UTC+0
   * - +|-[h]h:[m]m
   * - A short id, see
   * https://docs.oracle.com/javase/8/docs/api/java/time/ZoneId.html#SHORT_IDS
   * - An id with one of the prefixes UTC+, UTC-, GMT+, GMT-, UT+ or UT-,
   * and a suffix in the formats:
   * - +|-h[h]
   * - +|-hh[:]mm
   * - +|-hh:mm:ss
   * - +|-hhmmss
   * - Region-based zone IDs in the form `area/city`, such as `Europe/Paris`
   *
   * @param input The input String column contains timestamp strings
   * @param defaultTimeZone The default timezone to be used. If there is no timezone in string,
   *   use this default timezone
   * @param ansi_enabled Throw exception if has any invalid data and ansi_enabled is true,
   * otherwise return null
   * @param sparkVersion Spark version
   * @return a timestamp column, or null if it has any invalid data and ansi_enabled is true
   */
  public static ColumnVector toTimestamp(
      ColumnView input,
      String defaultTimeZone,
      boolean ansi_enabled,
      Version sparkVersion) {

    // 1. check default timezone is valid
    Integer defaultTimeZoneIndex = GpuTimeZoneDB.getIndexToTransitionTable(defaultTimeZone);
    if (defaultTimeZoneIndex == null) {
      throw new IllegalArgumentException("Invalid default timezone: " + defaultTimeZone);
    }
    // Get the epoch day of today in default timezone, when the input string is just
    // time, e.g.: "T00:00:00", use this epoch day
    long defaultEpochDay = LocalDate.now(ZoneId.of(defaultTimeZone)).toEpochDay();

    // 2. parse to intermediate result
    try (ColumnVector tzNameToIndexMap = GpuTimeZoneDB.getTzNameToIndexMap();
        Table timezoneInfo = GpuTimeZoneDB.getTimezoneInfo();
        ColumnVector parseResult = parseTimestampStrings(
            input, defaultTimeZoneIndex, defaultEpochDay, tzNameToIndexMap,
            timezoneInfo, sparkVersion);
        ColumnView invalid = parseResult.getChildColumnView(0);
        ColumnView tsSeconds = parseResult.getChildColumnView(1);
        ColumnView tsMicroseconds = parseResult.getChildColumnView(2);
        ColumnView tzType = parseResult.getChildColumnView(3);
        ColumnView tzOffset = parseResult.getChildColumnView(4);
        ColumnView tzIndex = parseResult.getChildColumnView(5)) {

      // 3. convert to timestamp on GPU
      return convertToTimestamp(input.getNullCount(), invalid, tsSeconds, tsMicroseconds,
          tzType, tzOffset, tzIndex, ansi_enabled);
    }
  }

  /**
   * Parse date string column to date column, first trim the input strings.
   * Refer to https://github.com/apache/spark/blob/v3.5.0/sql/api/src/main/scala/
   * org/apache/spark/sql/catalyst/util/SparkDateTimeUtils.scala#L298
   *
   * Allowed formats:
   *   `[+-]yyyy*`
   *   `[+-]yyyy*-[m]m`
   *   `[+-]yyyy*-[m]m-[d]d`
   *   `[+-]yyyy*-[m]m-[d]d `
   *   `[+-]yyyy*-[m]m-[d]d *`
   *   `[+-]yyyy*-[m]m-[d]dT*`
   *
   * @param input        the input date strings
   * @param ansiEnabled is Ansi mode enabled
   * @return date column, or null if it's ansi mode and has invalid input values.
   */
  public static ColumnVector toDate(ColumnView input, boolean ansiEnabled) {
    try (ColumnVector result = new ColumnVector(parseDateStringsToDate(input.getNativeView()))) {
      if (ansiEnabled && result.getNullCount() > input.getNullCount()) {
        // has new nulls, means has any invalid data,
        // e.g.: format is invalid, year is out of range.
        // protocol: if ansi mode and has any invalid data, return null
        return null;
      } else {
        return result.incRefCount();
      }
    }
  }

  /**
   * Parse a string column into a {@code timestamp_us} column for a Spark date/timestamp
   * format pattern. The pattern is compiled into a token stream on the host and
   * walked per-row on the device, mirroring how Spark's {@code DateTimeFormatter} /
   * {@code SimpleDateFormat} represent a parser internally.
   *
   * <p>Pattern letters follow JDK conventions: {@code y}, {@code M}, {@code d}, {@code H},
   * {@code m}, {@code s}, and {@code a}. Lowercase {@code m} is minute, not month. Non-year
   * numeric letter runs must have length 2; other lengths (e.g. {@code MMM} for month name) are
   * rejected because this kernel does not implement text forms. {@code a} is case-insensitive,
   * must have width one, may appear at most once, and is supported only when an explicit hour
   * field is absent; it resolves Spark's missing hour to 0 for AM or 12 for PM. Formats combining
   * {@code a} with repeated numeric fields are rejected. Unsupported letters, including lowercase
   * {@code h} for 12-hour clock, are rejected. CORRECTED additionally supports fractional seconds
   * ({@code S} through nine {@code S}s), the quoted literal {@code 'T'}, and offsets {@code X},
   * {@code XX}, {@code XXX}. Fractions accept one to the specified number of digits and truncate
   * beyond microseconds. X accepts optional minutes, XX requires minutes without a colon, and XXX
   * requires a colon; all three accept Z for UTC.
   * Parsing T and Z is case-insensitive, as in Spark. XX/XXX also accept optional offset
   * seconds when the running JDK's formatter does (including JDK 8).
   * An empty fraction before an offset is likewise accepted on JDK 8 and 11.
   * These additional tokens are rejected under LEGACY and EXCEPTION.
   * Patterns containing these tokens use strict field assignment: repeated year, month,
   * day, time, fraction or offset fields must agree. Fractions are compared before
   * truncation to microseconds. Patterns using only the original parts retain their
   * existing width and repeated-field behavior.
   * Space matches exactly one space. Pattern literals must be ASCII. Under CORRECTED and
   * EXCEPTION, non-year digit fields require exactly two digits, and {@code yyy} is rejected.
   * In LEGACY mode, a field
   * immediately followed by another numeric field uses a raw input window of its pattern width,
   * including any skipped space or tab, and the window must fit within the input. Other fields
   * skip space or tab and accept one or more digits, including arbitrary leading zeroes, keeping
   * the low 32 bits of the value like {@code SimpleDateFormat}'s {@code Number.intValue()}. One- and
   * two-letter year patterns are rejected under every policy because their two-digit year
   * interpretation is not implemented. LEGACY marks dates after the timestamp range invalid; for
   * years up to 292278994, Spark CPU fails the query instead. LEGACY reads only ASCII digits,
   * while {@code SimpleDateFormat} reads any Unicode decimal digit. LEGACY ignores any text after
   * the pattern, while CORRECTED requires the input to end with it.
   * Without an offset token, parsed values are wall-clock UTC and timezone rebasing remains
   * the caller's responsibility. With an offset token, the result is already UTC.
   *
   * <p>This compatibility overload is retained for existing callers. New callers should use
   * {@link #parseTimestampWithFormat(ColumnView, String, int, boolean)}.
   *
   * @param input the input string column.
   * @param format Spark format pattern (e.g. {@code "yyyy-MM-dd HH:mm:ss"}).
   * @param legacy true for {@code LegacyTimeParserPolicy}, false for CORRECTED.
   * @return a timestamp_us column where invalid rows have nulls.
   */
  public static ColumnVector parseTimestampWithFormat(ColumnView input, String format,
      boolean legacy) {
    return parseTimestampWithFormat(input, format,
        legacy ? TIME_PARSER_POLICY_LEGACY : TIME_PARSER_POLICY_CORRECTED);
  }

  /**
   * Parse a string column using the selected time parser policy.
   *
   * @param input the input string column.
   * @param format Spark format pattern (e.g. {@code "yyyy-MM-dd HH:mm:ss"}).
   * @param timeParserPolicy one of {@link #TIME_PARSER_POLICY_CORRECTED},
   *                         {@link #TIME_PARSER_POLICY_LEGACY}, or
   *                         {@link #TIME_PARSER_POLICY_EXCEPTION}.
   * @throws CastException if CORRECTED rejects a row that LEGACY accepts under EXCEPTION policy.
   *                       Rows with a multi-byte character are never reported; see
   *                       {@link #parseTimestampWithFormat(ColumnView, String, int, boolean)}.
   * @throws IllegalArgumentException if {@code timeParserPolicy} is invalid.
   * @throws ai.rapids.cudf.CudfException if the format is unsupported for the selected policy.
   * @return a timestamp_us column where invalid rows have nulls.
   */
  public static ColumnVector parseTimestampWithFormat(ColumnView input, String format,
      int timeParserPolicy) {
    return parseTimestampWithFormat(input, format, timeParserPolicy, false);
  }

  /**
   * Parse a string column using the selected time parser policy and invalid-input behavior.
   * {@link #parseTimestampWithFormat(ColumnView, String, boolean)} describes the supported
   * patterns and how each policy parses them. With {@code failOnError}, a LEGACY date after the
   * timestamp range is invalid input and throws.
   *
   * @param input the input string column.
   * @param format Spark format pattern (e.g. {@code "yyyy-MM-dd HH:mm:ss"}).
   * @param timeParserPolicy one of {@link #TIME_PARSER_POLICY_CORRECTED},
   *                         {@link #TIME_PARSER_POLICY_LEGACY}, or
   *                         {@link #TIME_PARSER_POLICY_EXCEPTION}.
   * @param failOnError whether a non-null input that cannot be parsed should throw.
   * @throws CastException for invalid non-null input when {@code failOnError} is true, or when
   *                       CORRECTED rejects a row that LEGACY accepts under EXCEPTION policy.
   *                       Rows with a multi-byte UTF-8 character, that is, a continuation byte,
   *                       are never reported as disagreements, because {@code SimpleDateFormat}
   *                       reads any Unicode decimal digit; for such a row
   *                       {@link CastException#isTimeParserPolicyDisagreement()} is false.
   *                       Callers must check those rows on the JVM. They are exactly the rows
   *                       whose byte count differs from their character count.
   * @throws IllegalArgumentException if {@code timeParserPolicy} is invalid.
   * @throws ai.rapids.cudf.CudfException if the format is unsupported for the selected policy.
   * @return a timestamp_us column where invalid rows have nulls when {@code failOnError} is false.
   */
  public static ColumnVector parseTimestampWithFormat(ColumnView input, String format,
      int timeParserPolicy, boolean failOnError) {
    if (timeParserPolicy < TIME_PARSER_POLICY_CORRECTED ||
        timeParserPolicy > TIME_PARSER_POLICY_EXCEPTION) {
      throw new IllegalArgumentException("Invalid time parser policy: " + timeParserPolicy);
    }
    return new ColumnVector(
        parseTimestampWithFormat(input.getNativeView(), format, timeParserPolicy, failOnError,
            OPTIONAL_OFFSET_SECONDS, EMPTY_FRACTION, ADJACENT_SINGLE_FRACTION));
  }

  /**
   * Parse CORRECTED expression timestamps, resolving the timezone before checked arithmetic.
   *
   * <p>An explicit X/XX/XXX offset overrides {@code zoneId}. Otherwise local date/time fields
   * are resolved in {@code zoneId} at second precision, before checked multiplication by one
   * million and addition of fractional microseconds. Malformed rows produce nulls; valid dates
   * that overflow that arithmetic throw regardless of the caller's ANSI setting.
   * The timezone database is initialized on demand only for region timezones.
   *
   * <p>Supports the numeric fields, fractions, offsets and literals documented by
   * {@link #parseTimestampWithFormat(ColumnView, String, boolean)} under CORRECTED.
   * Every year field must use exactly {@code yyyy} and supports signed/extended years
   * with {@code DateTimeFormatter}'s {@code EXCEEDS_PAD} rules, including patterns without
   * fractions or offsets. Month/day/hour/minute/second fields require exactly two digits.
   * A width-one {@code a} without an hour field resolves case-insensitive AM to hour 0 and PM
   * to hour 12 and may appear at most once. Formats combining {@code a} with repeated numeric
   * fields are rejected. Otherwise, repeated fields must agree, with fractions compared before
   * truncation to microseconds.
   *
   * @param input the input string column
   * @param format Spark format pattern
   * @param zoneId session timezone used when the pattern has no explicit offset
   * @return UTC timestamps with nulls for malformed inputs
   * @throws ArithmeticException if a valid timestamp overflows checked microsecond arithmetic
   * @throws IllegalArgumentException if the region timezone is absent from the GPU database
   * @throws ai.rapids.cudf.CudfException if the format is unsupported
   */
  public static ColumnVector parseTimestampWithFormatChecked(ColumnView input, String format,
      ZoneId zoneId) {
    ZoneId normalized = format.indexOf('X') >= 0 ? ZoneOffset.UTC : zoneId.normalized();
    if (normalized instanceof ZoneOffset) {
      return new ColumnVector(parseTimestampWithFormatChecked(input.getNativeView(), format,
          OPTIONAL_OFFSET_SECONDS, EMPTY_FRACTION, ADJACENT_SINGLE_FRACTION, 0, 0,
          ((ZoneOffset) normalized).getTotalSeconds()));
    }
    GpuTimeZoneDB.cacheDatabase();
    Integer timezoneIndex = GpuTimeZoneDB.getIndexToTransitionTable(normalized.getId());
    if (timezoneIndex == null) {
      throw new IllegalArgumentException("Timezone is absent from the GPU database: " + zoneId);
    }
    try (Table timezoneInfo = GpuTimeZoneDB.getTimezoneInfo(timezoneIndex)) {
      return new ColumnVector(parseTimestampWithFormatChecked(input.getNativeView(), format,
          OPTIONAL_OFFSET_SECONDS, EMPTY_FRACTION, ADJACENT_SINGLE_FRACTION,
          timezoneInfo.getNativeView(), 0, 0));
    }
  }

  /**
   * Parse CORRECTED CSV dates with an optional numeric Spark pattern using yyyy, MM, dd, HH,
   * mm and ss. With an explicit pattern, the first attempt requires exact field widths and
   * complete input consumption without trimming whitespace. The yyyy field supports signed
   * and extended years using {@code DateTimeFormatter}'s {@code EXCEEDS_PAD} sign rules.
   * Missing date fields default to 1970/1/1.
   *
   * <p>The explicit-format attempt range-checks all parsed time fields, including incomplete
   * patterns such as {@code HH:ss}. Spark may accept out-of-range values for these patterns.
   * The plugin excludes them from GPU CSV parsing and falls back to CPU; their behavior is
   * outside this API's Spark compatibility guarantee.
   *
   * <p>If {@code format} is null, the first attempt uses Spark's CAST-style
   * {@code DefaultDateFormatter} grammar. It trims surrounding whitespace and accepts partial
   * dates such as {@code 2020} and {@code 2020-05}. For example, {@code 2020} directly produces
   * {@code 2020-01-01}; that success does not require a fallback retry.
   *
   * <p>If the first attempt fails and {@code enableFallback} is true, remove all original
   * {@code GMT} occurrences, as {@code DateTimeUtils.cleanLegacyTimestampStr} does, and retry
   * with the shared CAST-style {@code stringToDate} grammar. For example, an explicit
   * {@code yyyy/MM/dd} pattern rejects {@code 2020-05-01}, but the retry accepts it. This is
   * Spark's backward-compatible parsing retry: it does not switch execution to CPU, change
   * {@code timeParserPolicy} to {@code LEGACY}, or invoke the LEGACY date formatter. Both
   * attempts run on the GPU in the same device pass.
   *
   * <p>The caller resolves {@code enableFallback} from Spark's version and CSV options.
   * Spark 3.3 always enables the retry. Under CORRECTED in Spark 3.4+, the read option
   * {@code enableDateTimeParsingFallback} takes precedence over
   * {@code spark.sql.legacy.csv.enableDateTimeParsingFallback}; if neither is set, enable it
   * when the CSV {@code dateFormat} option is absent and disable it when that option is present.
   *
   * <p>Input nulls, dates outside the epoch-day range, and values rejected by all applicable
   * parsing attempts produce null elements. This API does not implement CSV record-handling
   * modes. Spark's {@code PERMISSIVE} mode retains a malformed record with null for the invalid
   * date field, {@code DROPMALFORMED} drops the record, and {@code FAILFAST} throws a parsing
   * exception. Parsing retry enablement is independent of these modes: even {@code FAILFAST}
   * does not fail if a configured retry succeeds. The caller must enforce the required
   * record-level behavior.
   *
   * @param input the input string column
   * @param format the CSV date format, or null for DefaultDateFormatter
   * @param enableFallback caller-resolved flag for Spark's CAST-style parsing retry after the
   *                       first attempt fails; this does not control CPU execution fallback
   * @param trimControlCharacters whether UTF8String.trimAll also trims ISO control characters
   *                              during default-format parsing and the optional retry
   * @throws CudfException if the format pattern is unsupported.
   * @return a TIMESTAMP_DAYS column, with nulls for invalid inputs
   */
  public static ColumnVector parseCsvDate(ColumnView input, String format,
      boolean enableFallback, boolean trimControlCharacters) {
    return new ColumnVector(parseCsvDate(
        input.getNativeView(), format, enableFallback, trimControlCharacters));
  }

  private static native long parseCsvDate(long input, String format,
      boolean enableFallback, boolean trimControlCharacters);
  private static native long parseCsvFloat(long input, int dtype,
      String nanValue, String negativeInf, String positiveInf);

  private static native long toInteger(long nativeColumnView, boolean ansi_enabled, boolean strip,
      int dtype);
  private static native long toDecimal(long nativeColumnView, boolean ansi_enabled, boolean strip,
      int precision, int scale);
  private static native long toFloat(long nativeColumnView, boolean ansi_enabled, int dtype);
  private static native long fromDecimal(long nativeColumnView);
  private static native long fromFloatWithFormat(long nativeColumnView, int digits);
  private static native long fromFloat(long nativeColumnView, boolean jsonString);
  private static native long fromLongToBinary(long nativeColumnView);
  private static native long toIntegersWithBase(long nativeColumnView, int base,
    boolean ansiEnabled, int dtype);
  private static native long fromIntegersWithBase(long nativeColumnView, int base);
  private static native long bytesToHex(long nativeColumnView);
  private static native long hexToBytes(long nativeColumnView);

  private static native long parseTimestampStringsToIntermediate(
      long input, int defaultTimezoneIndex,
      long defaultEpochDay, long tzNameToIndexMap, long tzInfo, int platformOrdinal,
      int sparkMajor, int sparkMinor, int sparkPatch);

  private static native long parseDateStringsToDate(long input);

  private static native long parseTimestampWithFormat(
      long input, String format, int timeParserPolicy, boolean failOnError,
      boolean allowOffsetSeconds, boolean allowEmptyFraction, boolean adjacentSingleFraction);

  private static native long parseTimestampWithFormatChecked(
      long input, String format, boolean allowOffsetSeconds, boolean allowEmptyFraction,
      boolean adjacentSingleFraction,
      long timezoneInfo, int timezoneIndex, int defaultOffsetSeconds);

}
