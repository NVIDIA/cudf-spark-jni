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

#pragma once

#include "version.hpp"

#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>

#include <cuda/memory_resource>
#include <cuda/stream>

#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>

namespace cudf_spark_jni {

struct cast_error : public std::runtime_error {
  /**
   * @brief Constructs a cast_error with the error message.
   *
   * @param row_number Row containing the value that could not be cast.
   * @param string_with_error Value that could not be cast.
   * @param time_parser_policy_disagreement Whether CORRECTED rejected the value while LEGACY
   *                                        accepted it.
   */
  cast_error(cudf::size_type row_number,
             std::string const& string_with_error,
             bool time_parser_policy_disagreement = false)
    : std::runtime_error("casting error"),
      _row_number(row_number),
      _string_with_error(string_with_error),
      _time_parser_policy_disagreement(time_parser_policy_disagreement)
  {
  }

  /**
   * @brief Get the row number of the error
   *
   * @return cudf::size_type row number
   */
  [[nodiscard]] cudf::size_type get_row_number() const { return _row_number; }

  /**
   * @brief Get the string that caused a parsing error
   *
   * @return std::string const& problematic string
   */
  [[nodiscard]] std::string const& get_string_with_error() const { return _string_with_error; }

  /**
   * @brief Whether the error is a CORRECTED/LEGACY parser-policy disagreement.
   */
  [[nodiscard]] bool is_time_parser_policy_disagreement() const
  {
    return _time_parser_policy_disagreement;
  }

 private:
  cudf::size_type _row_number;
  std::string _string_with_error;
  bool _time_parser_policy_disagreement;
};

/**
 * @brief Convert a string column into an integer column.
 *
 * @param dtype Type of column to return.
 * @param string_col Incoming string column to convert to integers.
 * @param ansi_mode If true, strict conversion and throws on erorr.
 *                  If false, null invalid entries.
 * @param strip if true leading and trailing white space is ignored.
 * @param stream Stream on which to operate.
 * @param mr Memory resource for returned column
 * @return std::unique_ptr<column> Integer column that was created from string_col.
 */
std::unique_ptr<cudf::column> string_to_integer(
  cudf::data_type dtype,
  cudf::strings_column_view const& string_col,
  bool ansi_mode,
  bool strip,
  cuda::stream_ref stream,
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Convert a string column into an decimal column.
 *
 * @param precision precision of input data
 * @param scale scale of input data
 * @param string_col Incoming string column to convert to decimals.
 * @param ansi_mode If true, strict conversion and throws on erorr.
 *                  If false, null invalid entries.
 * @param strip if true leading and trailing white space is ignored.
 * @param stream Stream on which to operate.
 * @param mr Memory resource for returned column
 * @return std::unique_ptr<column> Decimal column that was created from string_col.
 */
std::unique_ptr<cudf::column> string_to_decimal(
  int32_t precision,
  int32_t scale,
  cudf::strings_column_view const& string_col,
  bool ansi_mode,
  bool strip,
  cuda::stream_ref stream,
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Convert a string column into a decimal column with JSON-specific zero handling.
 *
 * @throws cudf::logic_error If precision cannot be represented by a supported decimal type, or if
 *                           a non-empty @p json_quote_counts span has a different size than
 *                           @p string_col.
 * @param[in] precision Precision of the output decimal type.
 * @param[in] scale Scale of the output decimal type, using the cuDF scale convention.
 * @param[in] string_col Incoming string column to convert to decimals. Sliced views are supported.
 * @param[in] ansi_mode If true, strict conversion and throws on error. If false, null invalid
 *                      entries.
 * @param[in] strip If true, leading and trailing white space is ignored.
 * @param[in] json_quote_counts Number of quote characters in each original JSON value. The span
 *                              must be empty for ordinary CAST or contain one entry per input row.
 *                              Quoted or valid unquoted JSON zeros remain zero when their exponent
 *                              is in the inclusive range [-Integer.MAX_VALUE, Integer.MAX_VALUE]
 *                              and the resulting java.math.BigDecimal scale fits a signed Java int,
 *                              including when applying the exponent would overflow the int decimal
 *                              location. Integer.MIN_VALUE is not accepted as an exponent because
 *                              its negation is not representable as a signed Java int. The span
 *                              must reference device-accessible storage that remains alive and
 *                              unchanged until work enqueued on @p stream completes; writes that
 *                              populate it must be ordered before this call on the same stream.
 * @param[in] stream Stream on which to operate and on which @p json_quote_counts is ordered.
 * @param[in] mr Memory resource for returned column.
 * @return std::unique_ptr<column> Decimal column that was created from string_col.
 */
[[nodiscard]] std::unique_ptr<cudf::column> string_to_decimal(
  int32_t precision,
  int32_t scale,
  cudf::strings_column_view const& string_col,
  bool ansi_mode,
  bool strip,
  cudf::device_span<int8_t const> json_quote_counts,
  cuda::stream_ref stream   = cudf::get_default_stream(),
  cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/**
 * @brief Convert a string column into an float column.
 *
 * @param dtype Type of column to return.
 * @param string_col Incoming string column to convert to floating point.
 * @param ansi_mode If true, strict conversion and throws on error.
 *                  If false, null invalid entries.
 * @param stream Stream on which to operate.
 * @param mr Memory resource for returned column
 * @return std::unique_ptr<column> Floating point column that was created from string_col.
 */
std::unique_ptr<cudf::column> string_to_float(
  cudf::data_type dtype,
  cudf::strings_column_view const& string_col,
  bool ansi_mode,
  cuda::stream_ref stream,
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Configurable special floating-point literal tokens for Apache Spark CSV parsing.
 *
 * Matches Apache Spark's `CSVOptions` defaults (`nanValue`, `negativeInf`, `positiveInf`).
 */
struct csv_float_parse_options {
  std::string nan_value    = "NaN";
  std::string negative_inf = "-Inf";
  std::string positive_inf = "Inf";
};

/**
 * @brief Parse a CSV string column into a floating-point column matching Apache Spark's
 *        `UnivocityParser` semantics for `FloatType` and `DoubleType`.
 *
 * Each non-null input string is first compared byte-for-byte (case-sensitively and without
 * whitespace trimming) against `options.nan_value`, `options.negative_inf`, and
 * `options.positive_inf`, in that precedence order. If none match, leading and trailing ASCII
 * characters `<= 0x20` are trimmed, an optional leading `+` or `-` sign is accepted, special
 * literals are restricted to exact case-sensitive `NaN` and `Infinity`, and decimal numeric
 * strings are parsed with the shared `string_to_float` decimal parser (inheriting its existing
 * decimal-only syntax and rounding behavior rather than hexadecimal float literals or exact
 * arbitrary-precision Java rounding). Input nulls and invalid strings produce nulls.
 *
 * @throws cudf::logic_error If dtype is not FLOAT32 or FLOAT64, a non-empty input has
 *         non-INT32 offsets, or the combined token size exceeds INT32_MAX.
 *
 * @param dtype Output floating-point data type (`FLOAT32` or `FLOAT64`).
 * @param string_col Input CSV string column (sliced views are supported).
 * @param options Configurable CSV `nanValue`, `negativeInf`, and `positiveInf` tokens.
 * @param stream Stream on which to operate.
 * @param mr Memory resource for returned column.
 * @return A `FLOAT32` or `FLOAT64` column with nulls for null or invalid inputs.
 */
[[nodiscard]] std::unique_ptr<cudf::column> parse_csv_float_strings(
  cudf::data_type dtype,
  cudf::strings_column_view const& string_col,
  csv_float_parse_options const& options = {},
  cuda::stream_ref stream                = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr       = cudf::get_current_device_resource_ref());

std::unique_ptr<cudf::column> format_float(
  cudf::column_view const& input,
  int const digits,
  cuda::stream_ref stream,
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

std::unique_ptr<cudf::column> float_to_string(
  cudf::column_view const& input,
  cuda::stream_ref stream,
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

[[nodiscard]] std::unique_ptr<cudf::column> float_to_string(
  cudf::column_view const& input,
  bool json_string,
  cuda::stream_ref stream,
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

std::unique_ptr<cudf::column> decimal_to_non_ansi_string(
  cudf::column_view const& input,
  cuda::stream_ref stream,
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

std::unique_ptr<cudf::column> long_to_binary_string(
  cudf::column_view const& input,
  cuda::stream_ref stream,
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Parse a timestamp string column into an intermediate struct column.
 * The intermediate column has 6 children:
 * - Parse Result type: 0 Success, 1 invalid e.g. year is 7 digits 1234567
 * - seconds part of parsed UTC timestamp, from part: yyyy-mm-dd hh:mm:ss
 * - microseconds part of parsed UTC timestamp, from part: sub-seconds
 * - Timezone type: 0 unspecified, 1 fixed type, 2 other type, 3 invalid
 * - Timezone offset for fixed type, only applies to fixed type
 * - Timezone index to `GpuTimeZoneDB.transitions` table
 *
 * @param input The input String column contains timestamp strings
 * @param default_tz_index The default timezone index to `GpuTimeZoneDB` transition table.
 * @param default_epoch_day Default epoch day to use if just time, e.g.:
 *   "T00:00:00Z" will use the default_epoch_day, which is the current date.
 * @param tz_name_to_index_map Timezone name to row index in the timezone info table
 * @param tz_info_table Timezone info table from `GpuTimeZoneDB`, first column is fixed
 * offsets, second column is DST rules.
 * @param stream Stream on which to operate.
 * @param mr Memory resource for returned column
 * @return a struct column constains 7 columns described above.
 */
std::unique_ptr<cudf::column> parse_timestamp_strings(
  cudf::strings_column_view const& input,
  cudf::size_type default_tz_index,
  int64_t default_epoch_day,
  cudf::column_view const& tz_name_to_index_map,
  cudf::table_view const& tz_info_table,
  cudf_spark_jni::spark_system const& spark_system,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Parse date string column to date column, first trim the input strings.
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
 * @param input The input String column contains date strings
 * @param stream Stream on which to operate.
 * @param mr Memory resource for returned column
 */
std::unique_ptr<cudf::column> parse_strings_to_date(
  cudf::strings_column_view const& input,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Caller-resolved JDK compatibility options for timestamp formats.
 *
 * All options default to false.
 */
struct timestamp_format_parse_options {
  bool allow_offset_seconds     = false;  ///< Accept optional seconds for XX/XXX offsets only.
  bool allow_empty_fraction     = false;  ///< Allow zero fraction digits when input remains.
  bool adjacent_single_fraction = false;  ///< Include a single S in adjacent-value parsing.
};

/** @brief A valid formatted timestamp overflows Spark's checked microsecond conversion. */
struct timestamp_parse_overflow : public std::runtime_error {
  timestamp_parse_overflow() : std::runtime_error("long overflow") {}
};

/**
 * @brief Session timezone used before converting parsed seconds to microseconds.
 *
 * Region tables use the GpuTimeZoneDB layout: LIST<STRUCT<INT64, INT64, INT32>> for
 * UTC seconds, local seconds and offsets, followed by LIST<INT32> for DST rules.
 * The selected transition list is nonempty and ordered; its first entry covers all earlier
 * times. The DST list contains zero values or two six-integer rules. Nested types, non-null
 * contents and valid transition/rule values are caller preconditions. Fixed offsets are
 * within [-64800, 64800] seconds, as in java.time.ZoneOffset.
 */
struct timestamp_parse_timezone {
  cudf::table_view const* transitions = nullptr;  ///< Region transitions, or null for fixed offset.
  cudf::size_type index               = 0;        ///< Region timezone row in the transition table.
  int32_t offset_seconds              = 0;        ///< Fixed UTC offset when transitions is null.
};

/**
 * @brief Parse a string column into a `timestamp_us` column for a Spark date/timestamp
 *        format pattern, with optional fractional seconds and an explicit UTC offset.
 *
 * The pattern is compiled host-side into a token stream (mirroring how Spark's
 * `DateTimeFormatter`/`SimpleDateFormat` represent a parser internally), then a generic
 * device-side walker consumes the tokens against each row. Replaces the cuDF
 * regex-validate + regex-rewrite + asTimestamp chain previously used by
 * `GpuToTimestamp` for compatible patterns; the legacy `REMOVE_WHITESPACE_FROM_MONTH_DAY`
 * rewrite is folded into the state machine.
 *
 * Pattern letters follow JDK conventions: `y`/`M`/`d`/`H`/`m`/`s`/`a`. Lowercase
 * `m` is minute, not month. Non-year numeric letter runs must have length 2; other
 * lengths (e.g. `MMM` for month name) are rejected because this kernel does not
 * implement text forms. `a` has width one, matches AM/PM case-insensitively, and is
 * supported at most once and only without an explicit hour field; it resolves Spark's
 * missing hour to 0 for AM or 12 for PM. Formats combining `a` with repeated numeric
 * fields are rejected. A space in the pattern matches exactly one ' ' in the input;
 * 'T' is rejected as the date/time separator under both policies (unlike the format-less
 * cast). CORRECTED additionally supports the quoted literal `'T'`, fractional seconds
 * (`S` through nine `S`s), and offsets `X`, `XX`, `XXX`.
 * By default, fractions accept 1 to the specified number of digits,
 * truncated to microseconds. Compatibility options may relax the minimum width
 * and permit offset seconds. X permits optional minutes, XX requires minutes
 * without a colon, and XXX requires a colon. All accept Z for zero offset. These
 * additional tokens require CORRECTED (not EXCEPTION) policy. With an offset
 * token, the result is already UTC and must not be rebased by the caller.
 * Patterns containing additional tokens require every repeated field to agree; fractions
 * are compared before truncating to microseconds. Patterns using only the original parts
 * preserve their existing width and repeated-field behavior.
 * Pattern literals must be ASCII. Under CORRECTED and EXCEPTION, non-year digit
 * fields require exactly two digits, and `yyy` is rejected. In LEGACY mode, space and tab are
 * skipped before every numeric field. A field followed by another numeric field uses a raw input
 * window of its pattern width, including skipped whitespace, and that window must fit within the
 * input; terminal and delimited fields accept variable width digits narrowed like Java's
 * `Number.intValue()`. Every policy rejects `y` and `yy` patterns because their two-digit year
 * interpretation is unsupported. LEGACY marks dates after the timestamp range invalid; for
 * years up to 292278994, Spark CPU fails the query instead. LEGACY reads only ASCII digits, while
 * SimpleDateFormat reads any Unicode decimal digit. Parsed values are wall-clock UTC; timezone
 * rebasing remains the caller's responsibility — LEGACY accepts and discards any suffix,
 * including 'Z', so callers must not infer a UTC offset from a trailing 'Z'.
 *
 * @throws cudf_spark_jni::cast_error If CORRECTED rejects a row that LEGACY accepts while
 *                                     exception policy is enabled, or any non-null row fails
 *                                     when fail_on_error is enabled. Its disagreement flag is
 *                                     false for a row with a multi-byte character, which the
 *                                     caller must still check.
 * @throws std::invalid_argument If legacy and exception policies are both enabled, or the
 *                              format is unsupported for the selected policy.
 *
 * @param input The input string column.
 * @param format Spark format pattern (e.g. `"yyyy-MM-dd HH:mm:ss"`).
 * @param legacy True for `LegacyTimeParserPolicy`, false for CORRECTED/EXCEPTION.
 * @param exception_policy If true, throw `cast_error` when CORRECTED rejects a row that LEGACY
 *                         accepts. Rows with a multi-byte UTF-8 character, that is, a
 *                         continuation byte, are never reported as disagreements: Spark's
 *                         LEGACY parser reads any Unicode decimal digit, so callers must check
 *                         those rows with SimpleDateFormat. They are exactly the rows whose byte
 *                         count differs from their character count.
 * @param fail_on_error If true, throw `cast_error` for any invalid non-null input.
 * @param options Compatibility options resolved from the caller's JDK formatter behavior.
 * @param stream Stream on which to operate.
 * @param mr Memory resource for the returned column.
 * @return A timestamp_us column, with nulls for invalid inputs.
 */
[[nodiscard]] std::unique_ptr<cudf::column> parse_timestamp_strings_with_format(
  cudf::strings_column_view const& input,
  std::string const& format,
  bool legacy,
  bool exception_policy,
  bool fail_on_error,
  timestamp_format_parse_options options,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Overload that leaves invalid rows null unless EXCEPTION reports a disagreement.
 *
 * Same as the overload above with `fail_on_error` set to false.
 */
[[nodiscard]] std::unique_ptr<cudf::column> parse_timestamp_strings_with_format(
  cudf::strings_column_view const& input,
  std::string const& format,
  bool legacy,
  bool exception_policy,
  timestamp_format_parse_options options,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Compatibility overload using default timestamp format options.
 *
 * Retains the original explicit-stream and memory-resource call signatures.
 */
[[nodiscard]] std::unique_ptr<cudf::column> parse_timestamp_strings_with_format(
  cudf::strings_column_view const& input,
  std::string const& format,
  bool legacy,
  bool exception_policy,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Parse CORRECTED expression timestamps with checked arithmetic after timezone resolution.
 *
 * An explicit X/XX/XXX offset overrides the session timezone. Otherwise the session timezone
 * resolves the local date/time at second precision before multiplying by one million and adding
 * fractional microseconds. Malformed inputs produce nulls; arithmetic overflow throws.
 *
 * Supports the numeric fields, fractions, offsets and literals of the non-checked CORRECTED
 * parser. Every year field must use exactly yyyy and supports signed/extended years with
 * DateTimeFormatter's EXCEEDS_PAD rules, including patterns without fractions or offsets.
 * Month/day/hour/minute/second fields require exactly two digits. A width-one `a` without
 * an hour field may appear at most once and resolves case-insensitive AM to hour 0 and PM
 * to hour 12. Formats combining `a` with repeated numeric fields are rejected. Otherwise,
 * every repeated field must agree; fractions are compared before microsecond truncation.
 *
 * @param input The input string column.
 * @param format Spark format pattern.
 * @param options Caller-resolved JDK compatibility options.
 * @param timezone Session timezone; its transition data must outlive the call's stream work.
 * @param stream Stream on which to operate.
 * @param mr Memory resource for the returned column.
 * @throws std::invalid_argument If the format uses unsupported tokens, field widths or literals,
 *                              including year fields other than yyyy, even for empty input.
 * @throws cudf::logic_error If a nonempty input without an explicit offset uses a region timezone
 *                           table with other than two LIST columns or an out-of-range row index.
 * @throws timestamp_parse_overflow If a valid date/time overflows checked microsecond arithmetic.
 * @return A UTC timestamp_us column, with nulls for malformed inputs.
 */
[[nodiscard]] std::unique_ptr<cudf::column> parse_timestamp_strings_with_format_checked(
  cudf::strings_column_view const& input,
  std::string const& format,
  timestamp_format_parse_options options,
  timestamp_parse_timezone timezone,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

struct csv_date_parse_options {
  bool enable_fallback;
  bool trim_control_characters;
};

/**
 * @brief Parse CORRECTED CSV dates using the default grammar or strict Spark format tokens.
 *
 * With an explicit format, the first attempt requires exact field widths, preserves whitespace
 * and consumes the entire input. It accepts signed/extended yyyy years and validates parsed
 * time fields.
 *
 * The explicit-format attempt range-checks all parsed time fields, including incomplete patterns
 * such as HH:ss. Spark may accept out-of-range values for these patterns. The plugin excludes
 * them from GPU CSV parsing and falls back to CPU; their behavior is outside this API's Spark
 * compatibility guarantee.
 *
 * When format is absent, the first attempt uses the shared CAST grammar. If the first attempt
 * fails, optional fallback removes all original GMT occurrences and retries that grammar. CAST
 * trims whitespace according to options.trim_control_characters, accepts partial dates, and
 * ignores a suffix starting with a space or T after a complete date without validating its time
 * fields.
 *
 * Results are returned as days directly without a microsecond intermediate. Missing date fields
 * default to 1970/1/1. Null inputs and values rejected by all enabled attempts, including invalid
 * calendar dates or epoch-day overflows, produce nulls.
 *
 * @param input Input strings.
 * @param format Optional numeric Spark pattern using yyyy, MM, dd, HH, mm and ss.
 * @param options Fallback policy and the runtime's UTF8String.trimAll whitespace semantics.
 * @param stream Stream on which to operate.
 * @param mr Memory resource for the returned column.
 * @return A timestamp_D column, with nulls for invalid inputs.
 */
[[nodiscard]] std::unique_ptr<cudf::column> parse_csv_date_strings(
  cudf::strings_column_view const& input,
  std::optional<std::string> const& format,
  csv_date_parse_options options,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Convert a strings column to its hexadecimal representation.
 *
 * Each byte of each string is converted to a 2-character hex string (uppercase).
 * For example, "AB" (bytes 0x41, 0x42) becomes "4142".
 *
 * @param input The input strings column
 * @param stream Stream on which to operate.
 * @param mr Memory resource for returned column
 * @return A new strings column with hex representation
 */
std::unique_ptr<cudf::column> bytes_to_hex(
  cudf::strings_column_view const& input,
  cuda::stream_ref stream,
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Decode hexadecimal strings into binary lists of bytes.
 *
 * Odd-length strings are decoded with a leading zero nibble. Invalid strings become null.
 *
 * @param input The input strings column
 * @param stream Stream on which to operate.
 * @param mr Memory resource for returned column
 * @return A LIST<UINT8> column containing the decoded bytes
 */
std::unique_ptr<cudf::column> hex_to_bytes(
  cudf::strings_column_view const& input,
  cuda::stream_ref stream,
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

}  // namespace cudf_spark_jni
