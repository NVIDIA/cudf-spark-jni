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

#include "cast_string.hpp"
#include "cudf_jni_apis.hpp"
#include "definitions.hpp"
#include "dtype_utils.hpp"
#include "jni_utils.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/replace.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/strings/contains.hpp>
#include <cudf/strings/convert/convert_integers.hpp>
#include <cudf/strings/extract.hpp>
#include <cudf/strings/find.hpp>
#include <cudf/strings/regex/regex_program.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/unary.hpp>

#include <bit>
#include <optional>

constexpr char const* JNI_CAST_ERROR_CLASS = "com/nvidia/spark/rapids/jni/CastException";
// Keep these values synchronized with CastStrings.TIME_PARSER_POLICY_*.
constexpr jint TIME_PARSER_POLICY_CORRECTED = 0;
constexpr jint TIME_PARSER_POLICY_LEGACY    = 1;
constexpr jint TIME_PARSER_POLICY_EXCEPTION = 2;

#define CATCH_CAST_EXCEPTION(env, ret_val)                                                     \
  JNI_CATCH_BEGIN(env, ret_val)                                                                \
  catch (cudf_spark_jni::cast_error const& e)                                                  \
  {                                                                                            \
    if (env->ExceptionOccurred()) { return ret_val; }                                          \
    jclass ex_class = env->FindClass(JNI_CAST_ERROR_CLASS);                                    \
    if (ex_class != NULL) {                                                                    \
      jmethodID ctor_id = env->GetMethodID(ex_class, "<init>", "([BIZ)V");                     \
      if (ctor_id != NULL) {                                                                   \
        std::string const& n_msg = e.get_string_with_error();                                  \
        auto const j_msg_size    = static_cast<jsize>(n_msg.size());                           \
        jbyteArray j_msg         = env->NewByteArray(j_msg_size);                              \
        if (env->ExceptionCheck()) { return ret_val; }                                         \
        if (j_msg == NULL) {                                                                   \
          jclass oom_class = env->FindClass(cudf::jni::OOM_ERROR_CLASS);                       \
          if (oom_class != NULL) {                                                             \
            env->ThrowNew(oom_class, "Unable to allocate cast error message");                 \
          }                                                                                    \
          return ret_val;                                                                      \
        }                                                                                      \
        env->SetByteArrayRegion(                                                               \
          j_msg, 0, j_msg_size, reinterpret_cast<jbyte const*>(n_msg.data()));                 \
        if (env->ExceptionCheck()) { return ret_val; }                                         \
        jint e_row = static_cast<jint>(e.get_row_number());                                    \
        jboolean const is_disagreement =                                                       \
          static_cast<jboolean>(e.is_time_parser_policy_disagreement());                       \
        jobject cuda_error = env->NewObject(ex_class, ctor_id, j_msg, e_row, is_disagreement); \
        if (cuda_error != NULL) { env->Throw((jthrowable)cuda_error); }                        \
      }                                                                                        \
    }                                                                                          \
    return ret_val;                                                                            \
  }                                                                                            \
  CATCH_SPECIAL_EXCEPTION(env, ret_val)                                                        \
  CATCH_STD_EXCEPTION(env, ret_val)

extern "C" {

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_CastStrings_toInteger(
  JNIEnv* env, jclass, jlong input_column, jboolean ansi_enabled, jboolean strip, jint j_dtype)
{
  JNI_NULL_CHECK(env, input_column, "input column is null", 0);

  JNI_TRY
  {
    cudf::jni::auto_set_device(env);

    cudf::strings_column_view scv{*std::bit_cast<cudf::column_view const*>(input_column)};
    return cudf::jni::release_as_jlong(cudf_spark_jni::string_to_integer(
      cudf::jni::make_data_type(j_dtype, 0), scv, ansi_enabled, strip, cudf::get_default_stream()));
  }
  CATCH_CAST_EXCEPTION(env, 0);
}

JNIEXPORT jlong JNICALL
Java_com_nvidia_spark_rapids_jni_CastStrings_toDecimal(JNIEnv* env,
                                                       jclass,
                                                       jlong input_column,
                                                       jboolean ansi_enabled,
                                                       jboolean strip,
                                                       jint precision,
                                                       jint scale)
{
  JNI_NULL_CHECK(env, input_column, "input column is null", 0);

  JNI_TRY
  {
    cudf::jni::auto_set_device(env);

    cudf::strings_column_view scv{*std::bit_cast<cudf::column_view const*>(input_column)};
    return cudf::jni::release_as_jlong(cudf_spark_jni::string_to_decimal(
      precision, scale, scv, ansi_enabled, strip, cudf::get_default_stream()));
  }
  CATCH_CAST_EXCEPTION(env, 0);
}

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_CastStrings_toFloat(
  JNIEnv* env, jclass, jlong input_column, jboolean ansi_enabled, jint j_dtype)
{
  JNI_NULL_CHECK(env, input_column, "input column is null", 0);

  JNI_TRY
  {
    cudf::jni::auto_set_device(env);

    cudf::strings_column_view scv{*std::bit_cast<cudf::column_view const*>(input_column)};
    return cudf::jni::release_as_jlong(cudf_spark_jni::string_to_float(
      cudf::jni::make_data_type(j_dtype, 0), scv, ansi_enabled, cudf::get_default_stream()));
  }
  CATCH_CAST_EXCEPTION(env, 0);
}

JNIEXPORT jlong JNICALL
Java_com_nvidia_spark_rapids_jni_CastStrings_parseCsvFloat(JNIEnv* env,
                                                           jclass,
                                                           jlong input_column,
                                                           jint j_dtype,
                                                           jstring j_nan_value,
                                                           jstring j_negative_inf,
                                                           jstring j_positive_inf)
{
  JNI_NULL_CHECK(env, input_column, "input column is null", 0);
  JNI_NULL_CHECK(env, j_nan_value, "nanValue is null", 0);
  JNI_NULL_CHECK(env, j_negative_inf, "negativeInf is null", 0);
  JNI_NULL_CHECK(env, j_positive_inf, "positiveInf is null", 0);

  JNI_TRY
  {
    cudf::jni::auto_set_device(env);

    auto const nan_jstr      = cudf::jni::native_jstring(env, j_nan_value);
    auto const neg_inf_jstr  = cudf::jni::native_jstring(env, j_negative_inf);
    auto const pos_inf_jstr  = cudf::jni::native_jstring(env, j_positive_inf);
    auto const to_std_string = [](cudf::jni::native_jstring const& jstr) {
      return jstr.size_bytes() == 0 ? std::string{} : std::string(jstr.get(), jstr.size_bytes());
    };
    cudf_spark_jni::csv_float_parse_options const options{
      .nan_value    = to_std_string(nan_jstr),
      .negative_inf = to_std_string(neg_inf_jstr),
      .positive_inf = to_std_string(pos_inf_jstr),
    };
    cudf::strings_column_view const scv{*std::bit_cast<cudf::column_view const*>(input_column)};
    return cudf::jni::release_as_jlong(cudf_spark_jni::parse_csv_float_strings(
      cudf::jni::make_data_type(j_dtype, 0), scv, options, cudf::get_default_stream()));
  }
  CATCH_CAST_EXCEPTION(env, 0);
}

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_CastStrings_fromFloat(JNIEnv* env,
                                                                               jclass,
                                                                               jlong input_column,
                                                                               jboolean json_string)
{
  JNI_NULL_CHECK(env, input_column, "input column is null", 0);

  JNI_TRY
  {
    cudf::jni::auto_set_device(env);

    auto const& cv = *std::bit_cast<cudf::column_view const*>(input_column);
    return cudf::jni::release_as_jlong(cudf_spark_jni::float_to_string(
      cv, json_string, cudf::get_default_stream(), cudf::get_current_device_resource_ref()));
  }
  CATCH_CAST_EXCEPTION(env, 0);
}

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_CastStrings_fromFloatWithFormat(
  JNIEnv* env, jclass, jlong input_column, jint digits)
{
  JNI_NULL_CHECK(env, input_column, "input column is null", 0);

  JNI_TRY
  {
    cudf::jni::auto_set_device(env);

    auto const& cv = *std::bit_cast<cudf::column_view const*>(input_column);
    return cudf::jni::release_as_jlong(
      cudf_spark_jni::format_float(cv, digits, cudf::get_default_stream()));
  }
  CATCH_CAST_EXCEPTION(env, 0);
}

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_CastStrings_fromDecimal(JNIEnv* env,
                                                                                 jclass,
                                                                                 jlong input_column)
{
  JNI_NULL_CHECK(env, input_column, "input column is null", 0);

  JNI_TRY
  {
    cudf::jni::auto_set_device(env);

    auto const& cv = *std::bit_cast<cudf::column_view const*>(input_column);
    return cudf::jni::release_as_jlong(
      cudf_spark_jni::decimal_to_non_ansi_string(cv, cudf::get_default_stream()));
  }
  CATCH_CAST_EXCEPTION(env, 0);
}

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_CastStrings_fromLongToBinary(
  JNIEnv* env, jclass, jlong input_column)
{
  JNI_NULL_CHECK(env, input_column, "input column is null", 0);

  JNI_TRY
  {
    cudf::jni::auto_set_device(env);

    auto const& cv = *std::bit_cast<cudf::column_view const*>(input_column);
    return cudf::jni::release_as_jlong(
      cudf_spark_jni::long_to_binary_string(cv, cudf::get_default_stream()));
  }
  CATCH_CAST_EXCEPTION(env, 0);
}

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_CastStrings_toIntegersWithBase(
  JNIEnv* env, jclass, jlong input_column, jint base, jboolean ansi_enabled, jint j_dtype)
{
  JNI_NULL_CHECK(env, input_column, "input column is null", 0);
  using namespace cudf;
  JNI_TRY
  {
    if (base != 10 && base != 16) {
      auto const error_msg = "Bases supported 10, 16; Actual: " + std::to_string(base);
      throw cudf_spark_jni::cast_error(0, error_msg);
    }

    jni::auto_set_device(env);
    auto const zero_scalar   = numeric_scalar<uint64_t>(0);
    auto const res_data_type = jni::make_data_type(j_dtype, 0);
    auto const input_view{*std::bit_cast<column_view const*>(input_column)};
    auto const validity_regex_str = [&] {
      switch (base) {
        case 10: return R"(^\s*(-?[0-9]+).*)"; break;
        case 16: return R"(^\s*(-?[0-9a-fA-F]+).*)"; break;
        default: throw cudf_spark_jni::cast_error(0, "INFEASIBLE"); break;
      }
    }();

    auto const validity_regex = strings::regex_program::create(validity_regex_str);
    auto const valid_rows     = strings::matches_re(input_view, *validity_regex);
    auto const int_col        = [&] {
      auto const prepped_table = strings::extract(input_view, *validity_regex);
      strings_column_view const prepped_view{prepped_table->get_column(0)};
      switch (base) {
        case 10: {
          return strings::to_integers(prepped_view, res_data_type);
        } break;
        case 16: {
          auto const is_negative = strings::starts_with(prepped_view, string_scalar("-"));
          auto const pos_vals    = strings::hex_to_integers(prepped_view, res_data_type);
          auto neg_vals =
            binary_operation(zero_scalar, *pos_vals, binary_operator::SUB, res_data_type);
          return copy_if_else(*neg_vals, *pos_vals, *is_negative);
        }
        default: {
          throw cudf_spark_jni::cast_error(0, "INFEASIBLE");
          break;
        }
      }
    }();

    auto unmatched_implies_zero = copy_if_else(*int_col, zero_scalar, *valid_rows);

    // output nulls: original + all rows matching \s*
    auto const space_only_regex = strings::regex_program::create(R"(^\s*$)");
    auto const new_mask         = [&] {
      auto const extra_null_rows = strings::matches_re(input_view, *space_only_regex);
      auto extra_mask            = unary_operation(*extra_null_rows, unary_operator::NOT);
      if (input_view.null_count() > 0) {
        return binary_operation(*mask_to_bools(input_view.null_mask(), 0, input_view.size()),
                                *extra_mask,
                                binary_operator::BITWISE_AND,
                                data_type(type_id::BOOL8));
      } else {
        return extra_mask;
      }
    }();

    auto const [null_mask, null_count] = bools_to_mask(*new_mask);
    unmatched_implies_zero->set_null_mask(*null_mask, null_count);
    return jni::release_as_jlong(unmatched_implies_zero);
  }
  CATCH_CAST_EXCEPTION(env, 0);
}

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_CastStrings_fromIntegersWithBase(
  JNIEnv* env, jclass, jlong input_column, jint base)
{
  JNI_NULL_CHECK(env, input_column, "input column is null", 0);
  using namespace cudf;
  JNI_TRY
  {
    jni::auto_set_device(env);
    auto input_view{*std::bit_cast<column_view const*>(input_column)};
    auto result = [&] {
      switch (base) {
        case 10: {
          return strings::from_integers(input_view);
        } break;
        case 16: {
          auto pre_res                = strings::integers_to_hex(input_view);
          auto const regex            = strings::regex_program::create("^0?([0-9a-fA-F]+)$");
          auto const wo_leading_zeros = strings::extract(strings_column_view(*pre_res), *regex);
          return std::move(wo_leading_zeros->release()[0]);
        }
        default: {
          auto const error_msg = "Bases supported 10, 16; Actual: " + std::to_string(base);
          throw cudf_spark_jni::cast_error(0, error_msg);
        }
      }
    }();
    return jni::release_as_jlong(result);
  }
  CATCH_CAST_EXCEPTION(env, 0);
}

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_CastStrings_bytesToHex(JNIEnv* env,
                                                                                jclass,
                                                                                jlong input_column)
{
  JNI_NULL_CHECK(env, input_column, "input column is null", 0);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const col = *std::bit_cast<cudf::column_view const*>(input_column);
    // BinaryType arrives as LIST<INT8>. Reinterpret as STRING for the kernel.
    // STRING layout: data=chars bytes, children=[offsets]  (1 child)
    // LIST<INT8> layout: data=nullptr, children=[offsets, child_int8]  (2 children)
    auto const str_col = [&]() -> cudf::column_view {
      switch (col.type().id()) {
        case cudf::type_id::LIST: {
          auto const lv = cudf::lists_column_view(col);
          JNI_EXPECTS(lv.child().type().id() == cudf::type_id::UINT8,
                      "bytesToHex: LIST child must be UINT8 (BinaryType)");
          return cudf::column_view(cudf::data_type{cudf::type_id::STRING},
                                   col.size(),
                                   lv.child().head<char>(),
                                   col.null_mask(),
                                   col.null_count(),
                                   col.offset(),
                                   {lv.offsets()});
        }
        case cudf::type_id::STRING: return col;
        default: JNI_FAIL("bytesToHex: unsupported input type, expected STRING or LIST<INT8>");
      }
    }();
    auto const input = cudf::strings_column_view{str_col};
    auto result      = cudf_spark_jni::bytes_to_hex(input, cudf::get_default_stream());
    return cudf::jni::release_as_jlong(result);
  }
  CATCH_CAST_EXCEPTION(env, 0);
}

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_CastStrings_hexToBytes(JNIEnv* env,
                                                                                jclass,
                                                                                jlong input_column)
{
  JNI_NULL_CHECK(env, input_column, "input column is null", 0);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const input =
      cudf::strings_column_view{*std::bit_cast<cudf::column_view const*>(input_column)};
    auto result = cudf_spark_jni::hex_to_bytes(input, cudf::get_default_stream());
    return cudf::jni::release_as_jlong(result);
  }
  CATCH_CAST_EXCEPTION(env, 0);
}

JNIEXPORT jlong JNICALL
Java_com_nvidia_spark_rapids_jni_CastStrings_parseTimestampStringsToIntermediate(
  JNIEnv* env,
  jclass,
  jlong input_column,
  int default_timezone_index,
  long default_epoch_day,
  jlong tz_name_to_index_map,
  jlong timezone_info_table,
  int platform,
  int majorVersion,
  int minorVersion,
  int patchVersion)
{
  JNI_NULL_CHECK(env, input_column, "input column is null", 0);
  JNI_NULL_CHECK(env, tz_name_to_index_map, "timezone name to index column is null", 0);
  JNI_NULL_CHECK(env, timezone_info_table, "timezone info table is null", 0);

  JNI_TRY
  {
    cudf::jni::auto_set_device(env);

    auto const input_view =
      cudf::strings_column_view(*std::bit_cast<cudf::column_view const*>(input_column));
    auto const* tz_name_to_index = std::bit_cast<cudf::column_view const*>(tz_name_to_index_map);
    auto const* timezone_info    = std::bit_cast<cudf::table_view const*>(timezone_info_table);
    auto const spark_system =
      cudf_spark_jni::spark_system(platform, majorVersion, minorVersion, patchVersion);
    return cudf::jni::release_as_jlong(
      cudf_spark_jni::parse_timestamp_strings(input_view,
                                              default_timezone_index,
                                              default_epoch_day,
                                              *tz_name_to_index,
                                              *timezone_info,
                                              spark_system));
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_CastStrings_parseDateStringsToDate(
  JNIEnv* env, jclass, jlong input_column)
{
  JNI_NULL_CHECK(env, input_column, "input column is null", 0);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);

    auto const input_view =
      cudf::strings_column_view(*std::bit_cast<cudf::column_view const*>(input_column));
    return cudf::jni::release_as_jlong(cudf_spark_jni::parse_strings_to_date(input_view));
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT jlong JNICALL
Java_com_nvidia_spark_rapids_jni_CastStrings_parseCsvDate(JNIEnv* env,
                                                          jclass,
                                                          jlong input_column,
                                                          jstring j_format,
                                                          jboolean fallback,
                                                          jboolean trim_control_characters)
{
  JNI_NULL_CHECK(env, input_column, "input column is null", 0);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const input =
      cudf::strings_column_view(*std::bit_cast<cudf::column_view const*>(input_column));
    std::optional<std::string> format;
    if (j_format != nullptr) {
      auto const text = cudf::jni::native_jstring(env, j_format);
      format.emplace(text.get(), text.size_bytes());
    }
    return cudf::jni::release_as_jlong(cudf_spark_jni::parse_csv_date_strings(
      input,
      format,
      {.enable_fallback         = static_cast<bool>(fallback),
       .trim_control_characters = static_cast<bool>(trim_control_characters)}));
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_CastStrings_parseTimestampWithFormat(
  JNIEnv* env,
  jclass,
  jlong input_column,
  jstring j_format,
  jint time_parser_policy,
  jboolean fail_on_error,
  jboolean allow_offset_seconds,
  jboolean allow_empty_fraction,
  jboolean adjacent_single_fraction)
{
  JNI_NULL_CHECK(env, input_column, "input column is null", 0);
  JNI_NULL_CHECK(env, j_format, "format is null", 0);
  JNI_ARG_CHECK(env,
                time_parser_policy >= TIME_PARSER_POLICY_CORRECTED &&
                  time_parser_policy <= TIME_PARSER_POLICY_EXCEPTION,
                "invalid time parser policy",
                0);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);

    auto const input_view =
      cudf::strings_column_view(*std::bit_cast<cudf::column_view const*>(input_column));
    auto const format_jstr      = cudf::jni::native_jstring(env, j_format);
    auto const format           = std::string(format_jstr.get(), format_jstr.size_bytes());
    auto const legacy           = time_parser_policy == TIME_PARSER_POLICY_LEGACY;
    auto const exception_policy = time_parser_policy == TIME_PARSER_POLICY_EXCEPTION;
    return cudf::jni::release_as_jlong(cudf_spark_jni::parse_timestamp_strings_with_format(
      input_view,
      format,
      legacy,
      exception_policy,
      static_cast<bool>(fail_on_error),
      {.allow_offset_seconds     = static_cast<bool>(allow_offset_seconds),
       .allow_empty_fraction     = static_cast<bool>(allow_empty_fraction),
       .adjacent_single_fraction = static_cast<bool>(adjacent_single_fraction)},
      cudf::get_default_stream()));
  }
  CATCH_CAST_EXCEPTION(env, 0);
}

JNIEXPORT jlong JNICALL
Java_com_nvidia_spark_rapids_jni_CastStrings_parseTimestampWithFormatChecked(
  JNIEnv* env,
  jclass,
  jlong input_column,
  jstring j_format,
  jboolean allow_offset_seconds,
  jboolean allow_empty_fraction,
  jboolean adjacent_single_fraction,
  jlong timezone_info,
  jint timezone_index,
  jint default_offset_seconds)
{
  JNI_NULL_CHECK(env, input_column, "input column is null", 0);
  JNI_NULL_CHECK(env, j_format, "format is null", 0);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const input_view =
      cudf::strings_column_view(*std::bit_cast<cudf::column_view const*>(input_column));
    auto const format_jstr = cudf::jni::native_jstring(env, j_format);
    auto const format      = std::string(format_jstr.get(), format_jstr.size_bytes());
    return cudf::jni::release_as_jlong(cudf_spark_jni::parse_timestamp_strings_with_format_checked(
      input_view,
      format,
      {.allow_offset_seconds     = static_cast<bool>(allow_offset_seconds),
       .allow_empty_fraction     = static_cast<bool>(allow_empty_fraction),
       .adjacent_single_fraction = static_cast<bool>(adjacent_single_fraction)},
      {.transitions    = std::bit_cast<cudf::table_view const*>(timezone_info),
       .index          = static_cast<cudf::size_type>(timezone_index),
       .offset_seconds = static_cast<int32_t>(default_offset_seconds)}));
  }
  JNI_CATCH_BEGIN(env, 0)
  catch (cudf_spark_jni::timestamp_parse_overflow const& e)
  {
    JNI_EXCEPTION_OCCURRED_CHECK(env, 0);
    JNI_THROW_NEW(env, "java/lang/ArithmeticException", e.what(), 0);
  }
  CATCH_SPECIAL_EXCEPTION(env, 0)
  CATCH_STD_EXCEPTION(env, 0)
}
}
