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

#include "cudf_jni_apis.hpp"
#include "dtype_utils.hpp"
#include "exception_with_row_index.hpp"
#include "jni_utils.hpp"
#include "native_expressions.hpp"

#include <bit>

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_nvidia_spark_rapids_jni_NativeExpressions_multiply(JNIEnv* env,
                                                            jclass,
                                                            jlong left,
                                                            jboolean is_left_cv,
                                                            jlong right,
                                                            jboolean is_right_cv,
                                                            jboolean ansi_enabled,
                                                            jboolean is_try_mode)
{
  JNI_NULL_CHECK(env, left, "left input is null", 0);
  JNI_NULL_CHECK(env, right, "right input is null", 0);

  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    if (is_left_cv && is_right_cv) {
      auto const& left_cv  = *std::bit_cast<cudf::column_view const*>(left);
      auto const& right_cv = *std::bit_cast<cudf::column_view const*>(right);
      return cudf::jni::release_as_jlong(
        spark_rapids_jni::expr::multiply(left_cv, right_cv, ansi_enabled, is_try_mode));
    }
    if (is_left_cv && !is_right_cv) {
      auto const& left_cv      = *std::bit_cast<cudf::column_view const*>(left);
      auto const& right_scalar = *std::bit_cast<cudf::scalar const*>(right);
      return cudf::jni::release_as_jlong(
        spark_rapids_jni::expr::multiply(left_cv, right_scalar, ansi_enabled, is_try_mode));
    }
    if (!is_left_cv && is_right_cv) {
      auto const& left_scalar = *std::bit_cast<cudf::scalar const*>(left);
      auto const& right_cv    = *std::bit_cast<cudf::column_view const*>(right);
      return cudf::jni::release_as_jlong(
        spark_rapids_jni::expr::multiply(left_scalar, right_cv, ansi_enabled, is_try_mode));
    }
    throw cudf::logic_error("Unsupported: Both left and right are scalars");
  }
  CATCH_EXCEPTION_WITH_ROW_INDEX(env, 0);
}

JNIEXPORT jlong JNICALL
Java_com_nvidia_spark_rapids_jni_NativeExpressions_decimalMultiply(JNIEnv* env,
                                                                   jclass,
                                                                   jlong lhs_handle,
                                                                   jint lhs_precision,
                                                                   jlong rhs_handle,
                                                                   jint rhs_precision,
                                                                   jint output_precision,
                                                                   jint output_scale,
                                                                   jboolean fail_on_error,
                                                                   jboolean cast_interim_result)
{
  JNI_NULL_CHECK(env, lhs_handle, "lhs input is null", 0);
  JNI_NULL_CHECK(env, rhs_handle, "rhs input is null", 0);

  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const& lhs = *std::bit_cast<cudf::column_view const*>(lhs_handle);
    auto const& rhs = *std::bit_cast<cudf::column_view const*>(rhs_handle);
    return cudf::jni::release_as_jlong(
      spark_rapids_jni::expr::decimal_multiply(lhs,
                                               lhs_precision,
                                               rhs,
                                               rhs_precision,
                                               output_precision,
                                               output_scale,
                                               fail_on_error,
                                               cast_interim_result));
  }
  CATCH_EXCEPTION_WITH_ROW_INDEX(env, 0);
}

JNIEXPORT jlong JNICALL
Java_com_nvidia_spark_rapids_jni_NativeExpressions_round(JNIEnv* env,
                                                         jclass,
                                                         jlong input_handle,
                                                         jint decimal_places,
                                                         jint rounding_method,
                                                         jint out_dtype_id,
                                                         jint out_scale,
                                                         jboolean is_ansi_mode)
{
  JNI_NULL_CHECK(env, input_handle, "input is null", 0);

  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const& input = *std::bit_cast<cudf::column_view const*>(input_handle);
    auto const method = static_cast<cudf::rounding_method>(rounding_method);
    auto const out_dt = cudf::jni::make_data_type(out_dtype_id, out_scale);
    return cudf::jni::release_as_jlong(
      spark_rapids_jni::expr::round(input, decimal_places, method, out_dt, is_ansi_mode));
  }
  CATCH_EXCEPTION_WITH_ROW_INDEX(env, 0);
}

}  // extern "C"
