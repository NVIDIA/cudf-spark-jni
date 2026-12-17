/*
 * Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "cudf_jni_apis.hpp"

#include <cudf_spark/exception_with_row_index.hpp>
#include <jni.h>

namespace cudf_spark_jni {

constexpr char const* JNI_EXCEPTION_WITH_ROW_INDEX_CLASS =
  "com/nvidia/spark/rapids/jni/ExceptionWithRowIndex";

// Catch an exception_with_row_index exception and throw a Java ExceptionWithRowIndex containing the
// offending row number.
#define CATCH_EXCEPTION_WITH_ROW_INDEX(env, ret_val)                                      \
  JNI_CATCH_BEGIN(env, ret_val)                                                           \
  catch (cudf_spark_jni::exception_with_row_index const& e)                               \
  {                                                                                       \
    if (env->ExceptionOccurred()) { return ret_val; }                                     \
    jclass ex_class = env->FindClass(cudf_spark_jni::JNI_EXCEPTION_WITH_ROW_INDEX_CLASS); \
    if (ex_class != NULL) {                                                               \
      jmethodID ctor_id = env->GetMethodID(ex_class, "<init>", "(I)V");                   \
      if (ctor_id != NULL) {                                                              \
        jint e_row_index  = static_cast<jint>(e.get_row_index());                         \
        jobject jni_error = env->NewObject(ex_class, ctor_id, e_row_index);               \
        if (jni_error != NULL) { env->Throw((jthrowable)jni_error); }                     \
      }                                                                                   \
    }                                                                                     \
    return ret_val;                                                                       \
  }                                                                                       \
  CATCH_SPECIAL_EXCEPTION(env, ret_val)                                                   \
  CATCH_STD_EXCEPTION(env, ret_val)

}  // namespace cudf_spark_jni
