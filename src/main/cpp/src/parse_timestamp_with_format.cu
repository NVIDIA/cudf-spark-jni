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

#include "cast_string.hpp"
#include "date_parse.cuh"
#include "datetime_utils.cuh"
#include "definitions.hpp"
#include "nvtx_ranges.hpp"

#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/lists/lists_column_device_view.cuh>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/string_view.hpp>
#include <cudf/table/table_device_view.cuh>
#include <cudf/transform.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>
#include <cudf/wrappers/timestamps.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <cuda/atomic>
#include <cuda/buffer>
#include <cuda/memory_resource>
#include <cuda/std/bit>
#include <cuda/std/limits>
#include <cuda/stream>
#include <cuda_runtime_api.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

// This kernel mirrors the formatters Spark uses for to_timestamp / unix_timestamp /
// ParseToTimestamp: java.text.SimpleDateFormat for LEGACY, and java.time.DateTimeFormatter with a
// STRICT resolver for CORRECTED. CSV dates have a separate entry point below: they require
// strict widths, signed/extended years and date output, without expression whitespace rules.
// The JSON read path has different format and whitespace rules;
// this parser is not a drop-in replacement for it.
namespace cudf_spark_jni {

namespace {

// ---- Low-level string-parsing primitives. ------------------------------------------------------

// LEGACY SimpleDateFormat parses a numeric field as a long and narrows it with Number.intValue(),
// so the value keeps only its low 32 bits; a value beyond the long range becomes a double whose
// intValue() saturates to an invalid field value. Thus `4294969320` reads as 2024, while
// `9223372036854777832` is rejected. Reads one or more digits before `end`.
__device__ bool read_legacy_digits(date_parse::cursor<>& input, int end, int& value)
{
  constexpr auto max = cuda::std::numeric_limits<int64_t>::max();
  int64_t acc        = 0;
  int digits         = 0;
  while (input.pos < end) {
    int const c = input.peek() - '0';
    if (c < 0 || c > 9) { break; }
    if (acc > max / 10 || (acc == max / 10 && c > max % 10)) { return false; }
    acc = acc * 10 + c;
    ++digits;
    ++input.pos;
  }
  value = static_cast<int32_t>(static_cast<uint32_t>(acc));
  return digits > 0;
}

// SimpleDateFormat reads any Unicode decimal digit, but the device LEGACY parser reads only ASCII
// digits, so it cannot decide a row with a multi-byte UTF-8 character in either direction. Such a
// row has a continuation byte, so its byte count differs from cudf's character count. A stray
// lead byte has no continuation byte; it decodes to U+FFFD on the JVM, which SimpleDateFormat
// reads as a non-digit with JDK 9+ default locale data, as the device parser does. JDK 8 locale
// data reads it as NaN (NVIDIA/cudf-spark#16433).
__device__ bool has_utf8_continuation_byte(unsigned char const* data, int end)
{
  for (int i = 0; i < end; ++i) {
    if ((data[i] & 0xC0) == 0x80) { return true; }
  }
  return false;
}

// Year/month/day/hour/minute/second; defaults match cuDF strftime missing-field semantics.
struct parsed_dt {
  int year           = 1970;
  int month          = 1;
  int day            = 1;
  int hour           = 0;
  int minute         = 0;
  int second         = 0;
  int nanosecond     = 0;
  int offset_seconds = 0;
};

// ---- Token model. ------------------------------------------------------------------------------

// Token kinds used by the per-row walker. Mirrors how Spark's DateTimeFormatter / SimpleDateFormat
// internally model a pattern as a sequence of printer-parser steps: each step consumes a
// well-defined chunk of the input and either succeeds or fails the row.
enum tok_kind : uint8_t {
  TOK_DIGITS,  // a = field, b = min_digits, c = max_digits
  // STRICT DateTimeFormatter year with SignStyle.EXCEEDS_PAD.
  TOK_STRICT_YEAR,    // a = reserved adjacent digits, b = min_digits, c = max_digits
  TOK_FRACTION,       // a = fixed-width adjacency, b = allow empty, c = max digits (1-9)
  TOK_OFFSET,         // a = X run length (1-3), b = allow optional offset seconds
  TOK_LEGACY_DIGITS,  // a = field, b = obeyCount width (0 means unbounded)
  TOK_AM_PM,          // case-insensitive AM/PM; resolves a missing hour to 0/12
  TOK_LITERAL,        // a = literal char
  // SimpleDateFormat greedily consumes a digit literal immediately after a numeric field.
  TOK_LEGACY_CONSUMED_DIGIT_LITERAL,
  TOK_TRAIL_EOF,  // pos must equal end
};

// `parsed_dt` slot for a digit token to write into.
enum field : uint8_t {
  FLD_YEAR = 0,
  FLD_MONTH,
  FLD_DAY,
  FLD_HOUR,
  FLD_MINUTE,
  FLD_SECOND,
  FLD_NANOSECOND,
  FLD_OFFSET
};

struct format_token {
  uint8_t kind;
  uint8_t a;
  uint8_t b;
  uint8_t c;
};

// ---- Host-side: compile a Spark-style pattern string to a token stream. -------------------------
//
// Pattern letters follow JDK SimpleDateFormat / DateTimeFormatter conventions:
//   y → year (run length determines digit width, e.g. yyyy = 4)
//   M → month (uppercase)        m → minute (lowercase, NOT month)
//   d → day                      H → hour-of-day
//   s → second                   a → AM/PM when the hour is missing
// A numeric letter run must have length 2 for non-year fields; year is whatever its run length
// says. AM/PM has width one and may appear at most once.
// Width policy:
//   - CORRECTED and EXCEPTION use exact width, including packed runs.
//   - LEGACY mirrors SimpleDateFormat's `obeyCount` rule: a field uses a raw input window of its
//     pattern width when the next field is numeric with no delimiter. Skipped space/tab consumes
//     that window, and the field fails when the window extends past the end of the input.
//     Otherwise it parses one or more digits after skipping space/tab, permitting arbitrary
//     leading zeroes and narrowing the value like Number.intValue().
//     Thus `MMyyyy` reads `12024` as month 12/year 24, while `yyyyMMdd` reads `2024101` as
//     year 2024/month 10/day 1.
//   - Every policy rejects one- and two-letter year patterns. SimpleDateFormat interprets an
//     exactly two-digit input through a moving 80-year window, and DateTimeFormatter reads `yy`
//     as a reduced year based at 2000 and `y` as a variable-width year. This kernel implements
//     neither. The cudf-spark compatibility allowlists use four-letter years.
//   - CORRECTED and EXCEPTION also reject `yyy`: DateTimeFormatter reads it as a 3- to 19-digit
//     unsigned year, which this kernel does not implement.
//   - LEGACY marks dates after the timestamp range invalid. For years up to 292278994, Spark CPU
//     fails the query with an ArithmeticException from millisToMicros instead; later years are
//     invalid on both. This is a known deviation; EXCEPTION and CORRECTED match Spark.
//   - LEGACY reads only ASCII digits, while SimpleDateFormat reads any Unicode decimal digit.
//     Thus `yyyy-MM-dd` reads `2024-05-06` + U+0663 as 2024-05-06, where Spark CPU reads day 063.
//   - LEGACY rejects year 0. Non-lenient SimpleDateFormat parses `y` as year-of-era, whose
//     GregorianCalendar minimum is 1, so `MMyyyy` input `010` is null rather than 0000-01-01.
// Literal handling:
//   - A space matches exactly one ' '. Spark rejects 'T' as the separator for a space pattern
//     under both policies (unlike the format-less cast, which accepts 'T').
//   - LEGACY: SimpleDateFormat skips [ \t] before every numeric field, including packed fields,
//     but not before AM/PM text or a literal. A digit literal right after a numeric field never
//     matches, because the field consumes it.
// CORRECTED ends with TOK_TRAIL_EOF. LEGACY has no trailing token: SimpleDateFormat.parse(String)
// ignores any text after the pattern.

uint8_t letter_to_field(char c)
{
  switch (c) {
    case 'y': return FLD_YEAR;
    case 'M': return FLD_MONTH;
    case 'd': return FLD_DAY;
    case 'H': return FLD_HOUR;
    case 'm': return FLD_MINUTE;
    case 's': return FLD_SECOND;
    default: throw std::invalid_argument(std::string("unsupported pattern letter: ") + c);
  }
}

enum class format_dialect {
  compatible_expression,
  corrected_expression,
  legacy_expression,
  exception_expression,
  csv_date
};

// Parsing semantics are independent of the caller's arithmetic-overflow handling.
// The compatibility dialect preserves existing expression formats; new parts and the
// CORRECTED entry point use one strict contract for every field.
struct compiled_format {
  std::vector<format_token> tokens;
  bool check_conflicts     = false;
  bool has_explicit_offset = false;
  bool always_fails        = false;
};

format_token compile_extended_timestamp_token(char letter,
                                              uint8_t width,
                                              timestamp_format_parse_options options)
{
  if (letter == 'S') {
    return {TOK_FRACTION,
            static_cast<uint8_t>(width == 1 && options.adjacent_single_fraction),
            static_cast<uint8_t>(options.allow_empty_fraction),
            width};
  }
  JNI_EXPECTS(width <= 3, "offset pattern must be X, XX or XXX", std::invalid_argument);
  return {TOK_OFFSET, width, static_cast<uint8_t>(options.allow_offset_seconds), 0};
}

std::vector<format_token> parse_format_parts(std::string const& fmt,
                                             timestamp_format_parse_options options)
{
  std::vector<format_token> out;
  size_t const n                  = fmt.size();
  bool saw_datetime_field         = false;
  bool saw_hour_field             = false;
  bool saw_am_pm                  = false;
  bool saw_repeated_numeric_field = false;
  uint8_t seen_numeric_fields     = 0;
  for (size_t i = 0; i < n;) {
    char const c = fmt[i];
    if (c == '\'') {
      // Restrict quoted literals to the ISO date/time separator supported by the caller.
      JNI_EXPECTS(fmt.compare(i, 3, "'T'") == 0,
                  "only the quoted literal 'T' is supported",
                  std::invalid_argument);
      out.push_back({TOK_LITERAL, 'T', 0, 0});
      i += 3;
    } else if (std::isalpha(static_cast<unsigned char>(c))) {
      size_t j = i;
      while (j < n && fmt[j] == c) {
        ++j;
      }
      if (j - i > 9) {
        throw std::invalid_argument(std::string("pattern letter run too long: ") + c);
      }
      if (c == 'S' || c == 'X') {
        out.push_back(compile_extended_timestamp_token(c, static_cast<uint8_t>(j - i), options));
        i = j;
        continue;
      }
      if (c == 'a') {
        JNI_EXPECTS(j - i == 1, "AM/PM pattern letter must have length 1", std::invalid_argument);
        JNI_EXPECTS(!saw_am_pm, "repeated AM/PM field is unsupported", std::invalid_argument);
        JNI_EXPECTS(!saw_hour_field,
                    "AM/PM with an explicit hour field is unsupported",
                    std::invalid_argument);
        out.push_back({TOK_AM_PM, 0, 0, 0});
        saw_datetime_field = true;
        saw_am_pm          = true;
        i                  = j;
        continue;
      }
      // Non-year fields must have a 2-letter run. JDK uses run length 3+ to mean text forms
      // (e.g. MMM = month name) which this kernel does not implement; silently treating them
      // as N-digit fields would mask caller bugs.
      if (c != 'y' && (j - i) != 2) {
        throw std::invalid_argument(std::string("non-year pattern letter run must be length 2: ") +
                                    c);
      }
      auto const run   = static_cast<uint8_t>(j - i);
      auto const field = letter_to_field(c);
      JNI_EXPECTS(field != FLD_HOUR || !saw_am_pm,
                  "AM/PM with an explicit hour field is unsupported",
                  std::invalid_argument);
      auto const field_mask = static_cast<uint8_t>(1 << field);
      saw_repeated_numeric_field |= (seen_numeric_fields & field_mask) != 0;
      seen_numeric_fields |= field_mask;
      out.push_back({TOK_DIGITS, field, run, run});
      saw_datetime_field = true;
      saw_hour_field |= field == FLD_HOUR;
      i = j;
    } else {
      // A space is an ordinary literal (matches one ' '). Reject non-ASCII: it would alias
      // UTF-8 continuation bytes against the input.
      if (static_cast<unsigned char>(c) >= 0x80) {
        throw std::invalid_argument("non-ASCII literal in pattern is not supported");
      }
      out.push_back({TOK_LITERAL, static_cast<uint8_t>(c), 0, 0});
      ++i;
    }
  }
  if (!saw_datetime_field) {
    throw std::invalid_argument("timestamp format has no datetime fields");
  }
  JNI_EXPECTS(!saw_am_pm || !saw_repeated_numeric_field,
              "AM/PM with repeated numeric fields is unsupported",
              std::invalid_argument);
  return out;
}

// A part participates in adjacent-value parsing only when it is a fixed-width unsigned
// number. Fraction adjacency is resolved once from the running JDK's capabilities.
int adjacent_width(format_token part)
{
  if (part.kind == TOK_DIGITS && part.b == part.c) { return part.c; }
  if (part.kind == TOK_FRACTION && part.a != 0) { return part.c; }
  return 0;
}

uint8_t written_fields(format_token part)
{
  switch (part.kind) {
    case TOK_DIGITS:
    case TOK_LEGACY_DIGITS: return 1 << part.a;
    case TOK_STRICT_YEAR: return 1 << FLD_YEAR;
    case TOK_FRACTION: return 1 << FLD_NANOSECOND;
    case TOK_OFFSET: return 1 << FLD_OFFSET;
    case TOK_AM_PM: return 1 << FLD_HOUR;
    default: return 0;
  }
}

void compile_adjacent_widths(std::vector<format_token>& tokens)
{
  format_token* year = nullptr;
  for (auto& part : tokens) {
    if (part.kind == TOK_STRICT_YEAR) {
      // A new variable-width numeric parser ends the preceding parser's reservation,
      // just as DateTimeFormatterBuilder.appendValue does.
      if (year != nullptr) { year->a = 0; }
      year = &part;
    } else if (auto const width = adjacent_width(part); width != 0) {
      if (year != nullptr) {
        int const reserved = year->a + width;
        JNI_EXPECTS(reserved <= 255, "too many adjacent datetime digits", std::invalid_argument);
        year->a = static_cast<uint8_t>(reserved);
      }
    } else {
      year = nullptr;
    }
  }
}

compiled_format compile_format(std::string const& fmt,
                               format_dialect dialect,
                               timestamp_format_parse_options options = {})
{
  auto const parts    = parse_format_parts(fmt, options);
  bool const extended = std::any_of(parts.begin(), parts.end(), [](auto part) {
    return part.kind == TOK_FRACTION || part.kind == TOK_OFFSET ||
           (part.kind == TOK_LITERAL && part.a == 'T');
  });
  JNI_EXPECTS(
    !extended || dialect == format_dialect::compatible_expression ||
      dialect == format_dialect::corrected_expression,
    dialect == format_dialect::csv_date
      ? "fractional seconds, offsets and quoted literals are unsupported in CSV date formats"
      : "fractional seconds, offsets and quoted literals require CORRECTED policy",
    std::invalid_argument);
  JNI_EXPECTS(
    dialect != format_dialect::csv_date ||
      std::none_of(parts.begin(), parts.end(), [](auto part) { return part.kind == TOK_AM_PM; }),
    "AM/PM is unsupported in CSV date formats",
    std::invalid_argument);
  bool const legacy = dialect == format_dialect::legacy_expression;
  bool const strict = extended || dialect == format_dialect::corrected_expression ||
                      dialect == format_dialect::csv_date;
  compiled_format result;
  auto& tokens        = result.tokens;
  uint8_t seen_fields = 0;
  for (size_t i = 0; i < parts.size(); ++i) {
    auto part = parts[i];
    if (part.kind == TOK_DIGITS) {
      bool const next_numeric = i + 1 < parts.size() && parts[i + 1].kind == TOK_DIGITS;
      if (part.a == FLD_YEAR && strict) {
        JNI_EXPECTS(part.b == 4, "strict year pattern must be yyyy", std::invalid_argument);
        part = {TOK_STRICT_YEAR, 0, 4, 19};
      } else if (part.a == FLD_YEAR && part.b <= 2) {
        throw std::invalid_argument("one- and two-letter year patterns are not supported");
      } else if (part.a == FLD_YEAR && part.b == 3 && !legacy) {
        throw std::invalid_argument("three-letter year patterns require LEGACY policy");
      } else if (legacy) {
        part = {TOK_LEGACY_DIGITS, part.a, static_cast<uint8_t>(next_numeric ? part.c : 0), 0};
      }
    } else if (legacy && part.kind == TOK_LITERAL && part.a >= '0' && part.a <= '9' && i > 0 &&
               parts[i - 1].kind == TOK_DIGITS) {
      part.kind = TOK_LEGACY_CONSUMED_DIGIT_LITERAL;
    }
    // The contract applies to all fields, but formats without repetitions need no
    // per-row bookkeeping. Select the walker specialization from these part traits.
    auto const fields = written_fields(part);
    result.check_conflicts |= strict && (seen_fields & fields) != 0;
    seen_fields |= fields;
    result.has_explicit_offset |= part.kind == TOK_OFFSET;
    result.always_fails |= part.kind == TOK_LEGACY_CONSUMED_DIGIT_LITERAL;
    tokens.push_back(part);
  }
  if (strict) { compile_adjacent_widths(tokens); }
  if (!legacy) { tokens.push_back({TOK_TRAIL_EOF, 0, 0, 0}); }
  return result;
}

rmm::device_uvector<format_token> upload_tokens(std::vector<format_token> const& tokens,
                                                cuda::stream_ref stream,
                                                cuda::mr::device_resource_ref mr)
{
  // Complete the host read before a later allocation can throw and release the source.
  return cudf::detail::make_device_uvector(tokens, stream, mr);
}

// ---- Device-side: per-row walker over the compiled token stream. --------------------------------

__device__ bool read_strict_year(date_parse::cursor<>& input, format_token token, int& year)
{
  bool const negative = input.consume('-');
  bool const positive = !negative && input.consume('+');
  auto probe          = input;
  int digits          = 0;
  while (digits < token.c + token.a && probe.peek() >= '0' && probe.peek() <= '9') {
    ++digits;
    ++probe.pos;
  }
  // Preserve the minimum year width when an adjacent single S may be empty (JDK 11).
  // Following tokens still reject genuinely truncated numeric fields.
  digits = digits - token.a < token.b ? token.b : digits - token.a;
  if (input.read_digits(digits, year) != digits) { return false; }
  // Spark converts yyyy to proleptic uuuu. EXCEEDS_PAD requires '+' beyond four positive
  // digits, forbids it for four digits, and rejects negative zero.
  if (positive ? digits <= token.b : (!negative && digits != token.b)) { return false; }
  if (negative && year == 0) { return false; }
  if (negative) { year = -year; }
  return true;
}

__device__ int read_optional_offset_component(date_parse::cursor<>& input, bool colon)
{
  auto probe = input;
  int value  = 0;
  if ((!colon || probe.consume(':')) && probe.read_digits(2, value) == 2 && value <= 59) {
    input = probe;
    return value;
  }
  // An incomplete or out-of-range optional component may belong to a following literal.
  return 0;
}

__device__ bool read_offset(date_parse::cursor<>& input,
                            int width,
                            bool allow_seconds,
                            int& offset_seconds)
{
  if (input.consume('Z') || input.consume('z')) {
    offset_seconds = 0;
    return true;
  }
  bool const negative = input.consume('-');
  if (!negative && !input.consume('+')) { return false; }
  int hour   = 0;
  int minute = 0;
  if (input.read_digits(2, hour) != 2) { return false; }
  if (width == 3 && !input.consume(':')) { return false; }
  // X has optional minutes; XX and XXX require them.
  if (width == 1) {
    minute = read_optional_offset_component(input, false);
  } else if (input.read_digits(2, minute) != 2) {
    return false;
  }
  int const second =
    allow_seconds && width > 1 ? read_optional_offset_component(input, width == 3) : 0;
  if (minute > 59 || second > 59 || hour > 18 || (hour == 18 && (minute != 0 || second != 0))) {
    return false;
  }
  offset_seconds = (hour * 3'600 + minute * 60 + second) * (negative ? -1 : 1);
  return true;
}

__device__ bool read_fraction(date_parse::cursor<>& input, format_token token, int& nanosecond)
{
  int digits = input.read_digits(token.c, nanosecond);
  // JDK 8 and 11 allow an empty fraction only when another character follows.
  if (digits == 0 && (!token.b || input.eof())) { return false; }
  for (; digits < 9; ++digits) {
    nanosecond *= 10;
  }
  return true;
}

__device__ bool read_am_pm(date_parse::cursor<>& input, int& hour)
{
  if (input.end - input.pos < 2) { return false; }
  auto const first  = static_cast<unsigned char>(input.data[input.pos] | 0x20);
  auto const second = static_cast<unsigned char>(input.data[input.pos + 1] | 0x20);
  if (second != 'm' || (first != 'a' && first != 'p')) { return false; }
  hour = first == 'p' ? 12 : 0;
  input.pos += 2;
  return true;
}

template <bool CheckConflicts>
__device__ bool store_field_value(int& target, int value, uint8_t mask, uint8_t& seen_fields)
{
  if constexpr (CheckConflicts) {
    if ((seen_fields & mask) != 0 && target != value) { return false; }
    seen_fields |= mask;
  }
  target = value;
  return true;
}

template <bool CheckConflicts>
__device__ bool store_field(parsed_dt& d, uint8_t field, int v, uint8_t& seen_fields)
{
  switch (field) {
    case FLD_YEAR: return store_field_value<CheckConflicts>(d.year, v, 1 << FLD_YEAR, seen_fields);
    case FLD_MONTH:
      return store_field_value<CheckConflicts>(d.month, v, 1 << FLD_MONTH, seen_fields);
    case FLD_DAY: return store_field_value<CheckConflicts>(d.day, v, 1 << FLD_DAY, seen_fields);
    case FLD_HOUR: return store_field_value<CheckConflicts>(d.hour, v, 1 << FLD_HOUR, seen_fields);
    case FLD_MINUTE:
      return store_field_value<CheckConflicts>(d.minute, v, 1 << FLD_MINUTE, seen_fields);
    case FLD_SECOND:
      return store_field_value<CheckConflicts>(d.second, v, 1 << FLD_SECOND, seen_fields);
    case FLD_NANOSECOND:
      return store_field_value<CheckConflicts>(d.nanosecond, v, 1 << FLD_NANOSECOND, seen_fields);
    case FLD_OFFSET:
      return store_field_value<CheckConflicts>(d.offset_seconds, v, 1 << FLD_OFFSET, seen_fields);
    default: return false;
  }
}

template <bool CheckConflicts>
__device__ bool walk_tokens(unsigned char const* p,
                            int pos,
                            int end,
                            format_token const* __restrict__ tokens,
                            int num_tokens,
                            parsed_dt& d)
{
  date_parse::cursor<> input{p, pos, end};
  // Every part uses the same assignment contract. Keep fractions at nanosecond precision
  // until resolution: conflicting nanoseconds may truncate to identical microseconds.
  uint8_t seen_fields = 0;
  for (int i = 0; i < num_tokens; ++i) {
    auto const& t = tokens[i];
    bool ok       = true;
    switch (t.kind) {
      case TOK_STRICT_YEAR: {
        int year = 0;
        ok       = read_strict_year(input, t, year) &&
             store_field<CheckConflicts>(d, FLD_YEAR, year, seen_fields);
        break;
      }
      case TOK_DIGITS: {
        int v = 0;
        ok    = input.read_digits(t.c, v) >= t.b;
        if (ok) { ok = store_field<CheckConflicts>(d, t.a, v, seen_fields); }
        break;
      }
      case TOK_FRACTION: {
        int fraction = 0;
        ok           = read_fraction(input, t, fraction) &&
             store_field<CheckConflicts>(d, FLD_NANOSECOND, fraction, seen_fields);
        break;
      }
      case TOK_OFFSET: {
        int offset = 0;
        ok         = read_offset(input, t.a, t.b, offset) &&
             store_field<CheckConflicts>(d, FLD_OFFSET, offset, seen_fields);
        break;
      }
      case TOK_LEGACY_DIGITS: {
        // SimpleDateFormat skips only ' ' and '\t' before each numeric field. It captures the
        // packed field's input limit before skipping, so skipped characters count against the
        // pattern width, and it fails the field when that limit is past the end of the input.
        // Thus " 12024" with MMyyyy has only one month digit inside the two-character window,
        // and "2 1" with yyyyMM is rejected.
        if (t.b != 0 && input.end - input.pos < t.b) {
          ok = false;
          break;
        }
        int const field_end = t.b == 0 ? input.end : input.pos + t.b;
        while (input.pos < field_end && (input.peek() == ' ' || input.peek() == '\t')) {
          ++input.pos;
        }
        int value = 0;
        ok        = read_legacy_digits(input, field_end, value);
        if (ok) { ok = store_field<CheckConflicts>(d, t.a, value, seen_fields); }
        break;
      }
      case TOK_AM_PM: {
        int hour = 0;
        ok = read_am_pm(input, hour) && store_field<CheckConflicts>(d, FLD_HOUR, hour, seen_fields);
        break;
      }
      case TOK_LITERAL: ok = input.consume(t.a) || (t.a == 'T' && input.consume('t')); break;
      case TOK_LEGACY_CONSUMED_DIGIT_LITERAL: ok = false; break;
      case TOK_TRAIL_EOF: ok = input.eof(); break;
      default: ok = false; break;
    }
    if (!ok) { return false; }
  }
  return true;
}

struct timestamp_timezone_view {
  cudf::column_device_view const* timezone_columns;
  cudf::size_type timezone_index;
  int32_t default_offset_seconds;
  bool has_explicit_offset;

  template <bool UseRegion>
  __device__ int64_t to_utc_seconds(int64_t seconds, int32_t explicit_offset_seconds) const
  {
    if constexpr (UseRegion) {
      return convert_timestamp<cudf::timestamp_s>(
               cudf::timestamp_s{cudf::duration_s{seconds}},
               cudf::lists_column_device_view{timezone_columns[0]},
               cudf::lists_column_device_view{timezone_columns[1]},
               timezone_index,
               true)
        .time_since_epoch()
        .count();
    } else {
      return seconds - (has_explicit_offset ? explicit_offset_seconds : default_offset_seconds);
    }
  }
};

struct timestamp_device_views {
  std::unique_ptr<cuda::device_buffer<std::byte>> storage;
  cudf::column_device_view const* input;
  timestamp_timezone_view timezone;
};

timestamp_device_views make_timestamp_device_views(cudf::strings_column_view const& input,
                                                   timestamp_parse_timezone timezone,
                                                   bool has_explicit_offset,
                                                   cuda::stream_ref stream,
                                                   cuda::mr::device_resource_ref mr)
{
  bool const use_region = timezone.transitions != nullptr && !has_explicit_offset;
  std::vector<cudf::column_view> views{input.parent()};
  if (use_region) {
    JNI_EXPECTS(timezone.transitions->num_columns() == 2, "timezone table must have two columns");
    JNI_EXPECTS(timezone.transitions->column(0).type().id() == cudf::type_id::LIST &&
                  timezone.transitions->column(1).type().id() == cudf::type_id::LIST,
                "timezone table columns must be LIST columns");
    JNI_EXPECTS(timezone.index >= 0 && timezone.index < timezone.transitions->num_rows(),
                "timezone index is out of range");
    views.push_back(timezone.transitions->column(0));
    views.push_back(timezone.transitions->column(1));
  }
  // A span permits the input and timezone columns to have different row counts.
  // The synchronous helper completes the single metadata upload before staging is released.
  auto [storage, columns] =
    cudf::create_column_device_views<cudf::column_device_view,
                                     cudf::host_span<cudf::column_view const>>(
      {views.data(), views.size()}, stream, mr);
  return {std::move(storage),
          columns,
          {use_region ? columns + 1 : nullptr,
           timezone.index,
           timezone.offset_seconds,
           has_explicit_offset}};
}

// Records `row` in `slot` when `predicate` holds, unless an earlier row is already recorded. The
// relaxed load skips the contended update once an earlier row has won; fetch_min still orders
// concurrent writers. The predicate runs first: most rows that reach the LEGACY probe fail it,
// and reading the slot before the probe would delay each of them.
template <typename Predicate>
__device__ void record_first_row(uint32_t* slot, uint32_t row, Predicate predicate)
{
  if (slot == nullptr || !predicate()) { return; }
  cuda::atomic_ref<uint32_t, cuda::thread_scope_device> first_row{*slot};
  if (row < first_row.load(cuda::memory_order_relaxed)) {
    first_row.fetch_min(row, cuda::memory_order_relaxed);
  }
}

template <bool UseRegion, bool CheckConflicts>
struct parse_with_format_fn {
  cudf::column_device_view const* d_strings;
  cudf::device_span<format_token const> tokens;
  bool legacy;
  cudf::device_span<format_token const> legacy_tokens;
  uint32_t* first_error_row;
  uint32_t* first_disagreement_row;
  bool* validity;
  cudf::timestamp_us* output;
  uint32_t* arithmetic_overflow;
  timestamp_timezone_view timezone;

  // Sets the row's null bit. The output value is left uninitialized — under cuDF's null mask
  // convention, masked-off positions are not read by downstream consumers.
  __device__ void set_invalid(cudf::size_type idx) const { validity[idx] = false; }

  __device__ bool set_overflow() const
  {
    if (arithmetic_overflow != nullptr) {
      cuda::atomic_ref<uint32_t, cuda::thread_scope_device>{*arithmetic_overflow}.store(
        0, cuda::memory_order_relaxed);
    }
    return false;
  }

  template <bool ParseConflicts>
  __device__ bool parse(unsigned char const* p,
                        int size,
                        cudf::device_span<format_token const> parse_tokens,
                        bool parse_legacy,
                        cudf::timestamp_us& parsed) const
  {
    int pos = 0;
    int end = size;

    parsed_dt d{};
    if (!walk_tokens<ParseConflicts>(
          p, pos, end, parse_tokens.data(), static_cast<int>(parse_tokens.size()), d) ||
        d.year < -999'999'999 || d.year > 999'999'999 || (parse_legacy && d.year < 1) ||
        !date_time_utils::is_valid_month_day(d.year, d.month, d.day) ||
        !date_time_utils::is_valid_time(d.hour, d.minute, d.second, d.nanosecond / 1'000)) {
      return false;
    }
    // A valid JDK date outside this coarse range cannot be rescued by any UTC offset.
    // Reject it before the timezone helper's epoch-day conversion, which uses int32 days.
    if (d.year < -300'000 || d.year > 300'000) { return set_overflow(); }

    int64_t const days    = date_time_utils::to_epoch_day(d.year, d.month, d.day);
    int64_t const seconds = timezone.to_utc_seconds<UseRegion>(
      days * 86'400L + d.hour * 3'600L + d.minute * 60L + d.second, d.offset_seconds);
    // Match Spark's checked seconds-to-microseconds multiplication before adding the fraction.
    constexpr int64_t micros_per_second = 1'000'000;
    constexpr auto min                  = cuda::std::numeric_limits<int64_t>::min();
    constexpr auto max                  = cuda::std::numeric_limits<int64_t>::max();
    constexpr auto min_seconds          = min / micros_per_second;
    auto const microsecond              = d.nanosecond / 1'000;
    if (seconds < min_seconds || seconds > max / micros_per_second ||
        (seconds == max / micros_per_second && microsecond > max % micros_per_second)) {
      return set_overflow();
    }
    int64_t const result_us = seconds * micros_per_second + microsecond;
    parsed                  = cudf::timestamp_us{cudf::duration_us{result_us}};
    return true;
  }

  __device__ void operator()(cudf::size_type idx) const
  {
    if (d_strings->is_null(idx)) {
      set_invalid(idx);
      return;
    }
    auto const sv = d_strings->element<cudf::string_view>(idx);
    auto const* p = reinterpret_cast<unsigned char const*>(sv.data());

    cudf::timestamp_us parsed;
    if (parse<CheckConflicts>(p, sv.size_bytes(), tokens, legacy, parsed)) {
      validity[idx] = true;
      output[idx]   = parsed;
      return;
    }

    set_invalid(idx);
    auto const row = static_cast<uint32_t>(idx);
    record_first_row(first_error_row, row, [] { return true; });
    // Rows with multi-byte characters are left to the caller's SimpleDateFormat check. The scan
    // runs last because LEGACY usually rejects a row within a few bytes.
    record_first_row(first_disagreement_row, row, [&] {
      return parse<false>(p, sv.size_bytes(), legacy_tokens, true, parsed) &&
             !has_utf8_continuation_byte(p, sv.size_bytes());
    });
  }
};

struct csv_date_parser {
  cudf::device_span<format_token const> tokens;
  csv_date_parse_options options;

  __device__ bool operator()(cudf::string_view input, cudf::timestamp_D& result) const
  {
    auto const* p   = cuda::std::bit_cast<unsigned char const*>(input.data());
    auto const size = input.size_bytes();
    if (tokens.empty()) {
      if (date_parse::parse_cast(
            date_parse::cursor<>{p, 0, size}, options.trim_control_characters, result)) {
        return true;
      }
    } else {
      parsed_dt d{};
      if (walk_tokens<true>(p, 0, size, tokens.data(), static_cast<int>(tokens.size()), d) &&
          date_time_utils::is_valid_time(d.hour, d.minute, d.second, 0) &&
          date_parse::to_days(d.year, d.month, d.day, result)) {
        return true;
      }
    }
    return options.enable_fallback &&
           date_parse::parse_cast(
             date_parse::cursor<true>{p, 0, size}, options.trim_control_characters, result);
  }
};

}  // namespace

std::unique_ptr<cudf::column> parse_csv_date_strings(cudf::strings_column_view const& input,
                                                     std::optional<std::string> const& format,
                                                     csv_date_parse_options options,
                                                     cuda::stream_ref stream,
                                                     cuda::mr::device_resource_ref mr)
{
  SRJ_FUNC_RANGE();
  auto const host_tokens =
    format ? compile_format(*format, format_dialect::csv_date).tokens : std::vector<format_token>{};
  if (input.size() == 0 || !format) {
    return date_parse::parse_dates(input, csv_date_parser{{}, options}, stream, mr);
  }

  auto tokens = upload_tokens(host_tokens, stream, cudf::get_current_device_resource_ref());
  return date_parse::parse_dates(
    input,
    csv_date_parser{cudf::device_span<format_token const>{tokens.data(), tokens.size()}, options},
    stream,
    mr);
}

namespace {

// How a call reports rows it cannot return. Invalid rows are null except with fail_on_error.
// check_overflow is the checked CORRECTED entry point: it throws for a valid date outside the
// timestamp range.
enum class error_mode { null_row, fail_on_error, check_overflow };

std::unique_ptr<cudf::column> parse_timestamp_strings_with_format_impl(
  cudf::strings_column_view const& input,
  std::string const& format,
  format_dialect dialect,
  error_mode mode,
  timestamp_format_parse_options options,
  timestamp_parse_timezone timezone,
  cuda::stream_ref stream,
  cuda::mr::device_resource_ref mr)
{
  bool const legacy           = dialect == format_dialect::legacy_expression;
  bool const exception_policy = dialect == format_dialect::exception_expression;
  bool const check_overflow   = mode == error_mode::check_overflow;
  bool const fail_on_error    = mode == error_mode::fail_on_error;
  auto compiled               = compile_format(format, dialect, options);
  auto const num_tokens       = compiled.tokens.size();
  bool probe_legacy           = exception_policy;
  if (exception_policy) {
    auto const legacy_compiled = compile_format(format, format_dialect::legacy_expression);
    probe_legacy               = !legacy_compiled.always_fails;
    if (probe_legacy) {
      compiled.tokens.insert(
        compiled.tokens.end(), legacy_compiled.tokens.begin(), legacy_compiled.tokens.end());
    }
  }
  auto const num_rows = input.size();
  if (num_rows == 0) {
    return cudf::make_empty_column(cudf::data_type{cudf::type_to_id<cudf::timestamp_us>()});
  }
  // With fail_on_error, the parser still has to find the first non-null row.
  if (compiled.always_fails && !fail_on_error) {
    return cudf::make_timestamp_column(cudf::data_type{cudf::type_to_id<cudf::timestamp_us>()},
                                       num_rows,
                                       cudf::mask_state::ALL_NULL,
                                       stream,
                                       mr);
  }

  auto const temp_mr = cudf::get_current_device_resource_ref();
  auto const views =
    make_timestamp_device_views(input, timezone, compiled.has_explicit_offset, stream, temp_mr);
  // All-ones means no error. Checked overflow excludes EXCEPTION, so it shares the disagreement
  // slot and stores zero there; EXCEPTION records the first parser-policy disagreement row, and
  // fail_on_error records the first invalid row. Device initialization needs no host source.
  constexpr auto no_error               = cuda::std::numeric_limits<uint32_t>::max();
  constexpr std::size_t disagreement    = 0;
  constexpr std::size_t overflow        = disagreement;
  constexpr std::size_t first_invalid   = 1;
  constexpr std::size_t num_error_slots = 2;
  JNI_EXPECTS(!(check_overflow && exception_policy),
              "checked overflow cannot be combined with EXCEPTION policy",
              std::invalid_argument);
  rmm::device_uvector<uint32_t> error(
    check_overflow || probe_legacy || fail_on_error ? num_error_slots : 0, stream, temp_mr);
  if (!error.is_empty()) {
    JNI_CUDA_TRY(
      cudaMemsetAsync(error.data(), 0xff, error.size() * sizeof(uint32_t), stream.get()));
  }
  auto device_tokens = upload_tokens(compiled.tokens, stream, temp_mr);

  auto result = cudf::make_timestamp_column(cudf::data_type{cudf::type_to_id<cudf::timestamp_us>()},
                                            num_rows,
                                            cudf::mask_state::UNALLOCATED,
                                            stream,
                                            mr);
  // Every code path in parse_with_format_fn::operator() writes validity[idx], so leaving the
  // buffer uninitialized is safe.
  auto validity = rmm::device_uvector<bool>(num_rows, stream, temp_mr);

  auto launch = [&](auto region_tag, auto conflicts_tag) {
    thrust::for_each_n(
      rmm::exec_policy_nosync(stream, temp_mr),
      thrust::make_counting_iterator(0),
      num_rows,
      parse_with_format_fn<decltype(region_tag)::value, decltype(conflicts_tag)::value>{
        views.input,
        cudf::device_span<format_token const>{device_tokens.data(), num_tokens},
        legacy,
        cudf::device_span<format_token const>{device_tokens.data() + num_tokens,
                                              device_tokens.size() - num_tokens},
        fail_on_error ? error.data() + first_invalid : nullptr,
        probe_legacy ? error.data() + disagreement : nullptr,
        validity.begin(),
        result->mutable_view().begin<cudf::timestamp_us>(),
        check_overflow ? error.data() + overflow : nullptr,
        views.timezone});
  };
  auto dispatch = [&](auto conflicts_tag) {
    if (views.timezone.timezone_columns != nullptr) {
      launch(std::true_type{}, conflicts_tag);
    } else {
      launch(std::false_type{}, conflicts_tag);
    }
  };
  if (compiled.check_conflicts) {
    dispatch(std::true_type{});
  } else {
    dispatch(std::false_type{});
  }

  auto [output_bitmask, null_count] =
    cudf::bools_to_mask(cudf::device_span<bool const>(validity), stream, mr);
  // Every recorded error marks a non-null input row invalid, so a batch without new nulls needs
  // no readback. Otherwise one copy and one stream synchronization read both slots.
  if (!error.is_empty() && null_count > input.null_count()) {
    auto const slots = cudf::detail::make_pinned_vector(error, stream);
    if (check_overflow) {
      if (slots[overflow] != no_error) { throw timestamp_parse_overflow{}; }
    } else if (auto const error_row = std::min(slots[disagreement], slots[first_invalid]);
               error_row != no_error) {
      // An unused slot keeps its all-ones value, so the minimum is the first reported row.
      auto const row           = static_cast<cudf::size_type>(error_row);
      auto const bad_value     = cudf::get_element(input.parent(), row, stream, temp_mr);
      auto const& string_error = static_cast<cudf::string_scalar const&>(*bad_value);
      throw cast_error(row, string_error.to_string(stream), error_row == slots[disagreement]);
    }
  }
  if (null_count) { result->set_null_mask(std::move(*output_bitmask), null_count); }

  return result;
}

}  // namespace

std::unique_ptr<cudf::column> parse_timestamp_strings_with_format(
  cudf::strings_column_view const& input,
  std::string const& format,
  bool legacy,
  bool exception_policy,
  bool fail_on_error,
  timestamp_format_parse_options options,
  cuda::stream_ref stream,
  cuda::mr::device_resource_ref mr)
{
  SRJ_FUNC_RANGE();
  JNI_EXPECTS(!(legacy && exception_policy),
              "LEGACY and EXCEPTION policies cannot both be enabled",
              std::invalid_argument);
  auto const dialect = legacy ? format_dialect::legacy_expression
                              : (exception_policy ? format_dialect::exception_expression
                                                  : format_dialect::compatible_expression);
  return parse_timestamp_strings_with_format_impl(
    input,
    format,
    dialect,
    fail_on_error ? error_mode::fail_on_error : error_mode::null_row,
    options,
    {},
    stream,
    mr);
}

std::unique_ptr<cudf::column> parse_timestamp_strings_with_format(
  cudf::strings_column_view const& input,
  std::string const& format,
  bool legacy,
  bool exception_policy,
  timestamp_format_parse_options options,
  cuda::stream_ref stream,
  cuda::mr::device_resource_ref mr)
{
  return parse_timestamp_strings_with_format(
    input, format, legacy, exception_policy, false, options, stream, mr);
}

std::unique_ptr<cudf::column> parse_timestamp_strings_with_format(
  cudf::strings_column_view const& input,
  std::string const& format,
  bool legacy,
  bool exception_policy,
  cuda::stream_ref stream,
  cuda::mr::device_resource_ref mr)
{
  return parse_timestamp_strings_with_format(
    input, format, legacy, exception_policy, {}, stream, mr);
}

std::unique_ptr<cudf::column> parse_timestamp_strings_with_format_checked(
  cudf::strings_column_view const& input,
  std::string const& format,
  timestamp_format_parse_options options,
  timestamp_parse_timezone timezone,
  cuda::stream_ref stream,
  cuda::mr::device_resource_ref mr)
{
  SRJ_FUNC_RANGE();
  return parse_timestamp_strings_with_format_impl(input,
                                                  format,
                                                  format_dialect::corrected_expression,
                                                  error_mode::check_overflow,
                                                  options,
                                                  timezone,
                                                  stream,
                                                  mr);
}

}  // namespace cudf_spark_jni
