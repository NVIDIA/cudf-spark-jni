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

#include "cudf_jni_apis.hpp"
#include "host_table_layout.hpp"
#include "host_table_view.hpp"
#include "jni_utils.hpp"

#include <cudf/column/column_view.hpp>
#include <cudf/types.hpp>

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <bit>
#include <memory>
#include <vector>

namespace {

using cudf_spark_jni::host_column_view;
using cudf_spark_jni::host_table_view;

cudf::column_view to_device_column(host_column_view const& host_col, jlong host_to_dev_offset)
{
  auto data = host_col.data<uint8_t>();
  if (data != nullptr) { data += host_to_dev_offset; }
  auto mask = host_col.null_mask();
  if (mask != nullptr) { mask += host_to_dev_offset / sizeof(*mask); }
  std::vector<cudf::column_view> children;
  std::transform(host_col.child_begin(),
                 host_col.child_end(),
                 std::back_inserter(children),
                 [host_to_dev_offset](host_column_view const& c) {
                   return to_device_column(c, host_to_dev_offset);
                 });
  return cudf::column_view(
    host_col.type(), host_col.size(), data, mask, host_col.null_count(), 0, children);
}

std::vector<std::unique_ptr<cudf::column_view>> to_device_column_views(
  host_table_view const& host_table, jlong host_to_dev_offset)
{
  std::vector<std::unique_ptr<cudf::column_view>> cv_ptrs;
  cv_ptrs.reserve(host_table.num_columns());
  std::transform(
    host_table.begin(),
    host_table.end(),
    std::back_inserter(cv_ptrs),
    [host_to_dev_offset](host_column_view const& host_col) {
      return std::make_unique<cudf::column_view>(to_device_column(host_col, host_to_dev_offset));
    });
  return cv_ptrs;
}

}  // anonymous namespace

extern "C" {

// Returns {layout handle, host buffer size}.
JNIEXPORT jlongArray JNICALL Java_com_nvidia_spark_rapids_jni_HostTable_computeLayout(
  JNIEnv* env, jclass, jlong table_handle, jlong jstream)
{
  JNI_NULL_CHECK(env, table_handle, "table is null", nullptr);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto table  = std::bit_cast<cudf::table_view const*>(table_handle);
    auto stream = std::bit_cast<cudaStream_t>(jstream);
    auto layout = cudf_spark_jni::compute_host_table_layout(*table, cuda::stream_ref{stream});
    cudf::jni::native_jlongArray result(env, 2);
    result[1] = static_cast<jlong>(layout->size);
    result[0] = cudf::jni::release_as_jlong(layout);
    return result.get_jArray();
  }
  JNI_CATCH(env, nullptr);
}

JNIEXPORT jlong JNICALL
Java_com_nvidia_spark_rapids_jni_HostTable_copyFromTableAsync(JNIEnv* env,
                                                              jclass,
                                                              jlong table_handle,
                                                              jlong layout_handle,
                                                              jlong host_address,
                                                              jlong host_size,
                                                              jlong jstream)
{
  JNI_NULL_CHECK(env, table_handle, "table is null", 0);
  JNI_NULL_CHECK(env, layout_handle, "layout is null", 0);
  JNI_ARG_CHECK(env, host_size >= 0, "negative host buffer size", 0);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto table           = std::bit_cast<cudf::table_view const*>(table_handle);
    auto layout          = std::bit_cast<cudf_spark_jni::host_table_layout const*>(layout_handle);
    auto buffer          = std::bit_cast<uint8_t*>(host_address);
    auto buffer_size     = static_cast<std::size_t>(host_size);
    auto stream          = std::bit_cast<cudaStream_t>(jstream);
    auto host_table_view = cudf_spark_jni::to_host_table_async(
      *table, *layout, buffer, buffer_size, cuda::stream_ref{stream});
    return std::bit_cast<jlong>(host_table_view.release());
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT void JNICALL Java_com_nvidia_spark_rapids_jni_HostTable_freeLayout(JNIEnv* env,
                                                                             jclass,
                                                                             jlong layout_handle)
{
  JNI_NULL_CHECK(env, layout_handle, "layout is null", );
  JNI_TRY { cudf::jni::safe_delete<cudf_spark_jni::host_table_layout>(layout_handle); }
  JNI_CATCH(env, );
}

JNIEXPORT jlongArray JNICALL Java_com_nvidia_spark_rapids_jni_HostTable_toDeviceColumnViews(
  JNIEnv* env, jclass, jlong table_handle, jlong host_to_dev_offset)
{
  JNI_NULL_CHECK(env, table_handle, "table is null", nullptr);
  JNI_ARG_CHECK(
    env, host_to_dev_offset % sizeof(cudf::bitmask_type) == 0, "invalid offset", nullptr);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto host_table       = std::bit_cast<cudf_spark_jni::host_table_view const*>(table_handle);
    auto column_view_ptrs = to_device_column_views(*host_table, host_to_dev_offset);
    cudf::jni::native_jlongArray handles(env, static_cast<int>(column_view_ptrs.size()));
    std::transform(
      column_view_ptrs.begin(),
      column_view_ptrs.end(),
      handles.begin(),
      [](std::unique_ptr<cudf::column_view>& p) { return cudf::jni::release_as_jlong(p); });
    return handles.get_jArray();
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT void JNICALL Java_com_nvidia_spark_rapids_jni_HostTable_freeDeviceColumnView(
  JNIEnv* env, jclass, jlong dev_column_view_handle)
{
  JNI_NULL_CHECK(env, dev_column_view_handle, "view is null", );
  JNI_TRY { cudf::jni::safe_delete<cudf::column_view>(dev_column_view_handle); }
  JNI_CATCH(env, );
}

JNIEXPORT void JNICALL Java_com_nvidia_spark_rapids_jni_HostTable_freeHostTable(JNIEnv* env,
                                                                                jclass,
                                                                                jlong table_handle)
{
  JNI_NULL_CHECK(env, table_handle, "table is null", );
  JNI_TRY { cudf::jni::safe_delete<host_table_view>(table_handle); }
  JNI_CATCH(env, );
}

}  // extern "C"
