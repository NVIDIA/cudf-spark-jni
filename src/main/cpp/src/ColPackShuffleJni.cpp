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

#include "colpack/colpack_shuffle.hpp"
#include "cudf_jni_apis.hpp"

#include <bit>
#include <memory>
#include <vector>

namespace {

std::vector<cudf::data_type> build_dtypes(JNIEnv* env, jintArray j_type_ids, jintArray j_scales)
{
  cudf::jni::native_jintArray nti(env, j_type_ids);
  cudf::jni::native_jintArray ns(env, j_scales);
  CUDF_EXPECTS(nti.size() == ns.size(), "typeIds and scales length mismatch");
  std::vector<cudf::data_type> dtypes;
  dtypes.reserve(static_cast<size_t>(nti.size()));
  for (int i = 0; i < nti.size(); ++i) {
    auto const tid = static_cast<cudf::type_id>(nti[i]);
    if (tid == cudf::type_id::DECIMAL32 || tid == cudf::type_id::DECIMAL64 ||
        tid == cudf::type_id::DECIMAL128) {
      dtypes.emplace_back(tid, ns[i]);
    } else {
      dtypes.emplace_back(tid);
    }
  }
  return dtypes;
}

// Constructs a KudoGpuSerializer$AssembleResult without releasing native ownership until the
// Java object is successfully created, preventing leaks on Java OOM or JNI exceptions.
jobject build_assemble_result_jobject(
  JNIEnv* env, spark_rapids_jni::colpack::colpack_assemble_result&& assemble_result)
{
  auto shared_buf_ptr =
    std::make_unique<rmm::device_buffer>(std::move(assemble_result.shared_buffer));
  jlong const buffer_addr   = std::bit_cast<jlong>(shared_buf_ptr->data());
  jlong const buffer_size   = static_cast<jlong>(shared_buf_ptr->size());
  jlong const buffer_handle = std::bit_cast<jlong>(shared_buf_ptr.get());

  size_t const ncols = assemble_result.column_views.size();
  cudf::jni::native_jlongArray col_handles(env, static_cast<jsize>(ncols));
  for (size_t i = 0; i < ncols; ++i) {
    col_handles[static_cast<jsize>(i)] =
      std::bit_cast<jlong>(assemble_result.column_views[i].get());
  }

  jclass result_class =
    env->FindClass("com/nvidia/spark/rapids/jni/kudo/KudoGpuSerializer$AssembleResult");
  if (result_class == nullptr) { return nullptr; }
  jmethodID ctor = env->GetMethodID(result_class, "<init>", "(JJJ[J)V");
  if (ctor == nullptr) { return nullptr; }

  jobject j_result = env->NewObject(
    result_class, ctor, buffer_addr, buffer_size, buffer_handle, col_handles.get_jArray());
  if (j_result == nullptr || env->ExceptionCheck()) { return nullptr; }

  // Java now owns the shared buffer and every column_view handle.
  shared_buf_ptr.release();
  for (auto& cv : assemble_result.column_views) {
    cv.release();
  }
  return j_result;
}

}  // namespace

extern "C" {

JNIEXPORT jboolean JNICALL
Java_com_nvidia_spark_rapids_jni_kudo_ColPackShuffle_isTableSupportedNative(JNIEnv* env,
                                                                            jclass,
                                                                            jlong j_table_view)
{
  JNI_NULL_CHECK(env, j_table_view, "table is null", JNI_FALSE);
  JNI_TRY
  {
    auto const* table = std::bit_cast<cudf::table_view const*>(j_table_view);
    return spark_rapids_jni::colpack::is_table_supported(*table) ? JNI_TRUE : JNI_FALSE;
  }
  JNI_CATCH(env, JNI_FALSE);
}

JNIEXPORT jboolean JNICALL
Java_com_nvidia_spark_rapids_jni_kudo_ColPackShuffle_areColumnsSupportedNative(
  JNIEnv* env, jclass, jlongArray j_col_views)
{
  JNI_NULL_CHECK(env, j_col_views, "colViews is null", JNI_FALSE);
  JNI_TRY
  {
    cudf::jni::native_jlongArray const views(env, j_col_views);
    if (views.size() <= 0) { return JNI_FALSE; }
    for (int i = 0; i < views.size(); ++i) {
      if (views[i] == 0) { return JNI_FALSE; }
      auto const* cv = std::bit_cast<cudf::column_view const*>(views[i]);
      if (!spark_rapids_jni::colpack::is_column_supported(*cv)) { return JNI_FALSE; }
    }
    return JNI_TRUE;
  }
  JNI_CATCH(env, JNI_FALSE);
}

JNIEXPORT void JNICALL
Java_com_nvidia_spark_rapids_jni_kudo_ColPackShuffle_destroyDeviceBufferNative(JNIEnv* env,
                                                                               jclass,
                                                                               jlong rmm_handle)
{
  if (rmm_handle == 0) { return; }
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    delete std::bit_cast<rmm::device_buffer*>(rmm_handle);
  }
  JNI_CATCH(env, );
}

JNIEXPORT void JNICALL
Java_com_nvidia_spark_rapids_jni_kudo_ColPackShuffle_destroyColumnViewsNative(JNIEnv* env,
                                                                              jclass,
                                                                              jlongArray j_handles,
                                                                              jint start_index)
{
  if (j_handles == nullptr) { return; }
  JNI_TRY
  {
    cudf::jni::native_jlongArray const handles(env, j_handles);
    for (int i = start_index; i < handles.size(); ++i) {
      if (handles[i] != 0) { delete std::bit_cast<cudf::column_view*>(handles[i]); }
    }
  }
  JNI_CATCH(env, );
}

JNIEXPORT jlongArray JNICALL
Java_com_nvidia_spark_rapids_jni_kudo_ColPackShuffle_splitAndEncodeToDeviceNative(
  JNIEnv* env, jclass, jlong j_table_view, jboolean j_include_kudo_header, jintArray j_splits)
{
  JNI_NULL_CHECK(env, j_table_view, "table is null", nullptr);
  JNI_NULL_CHECK(env, j_splits, "splits is null", nullptr);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);

    auto const* table = std::bit_cast<cudf::table_view const*>(j_table_view);
    cudf::jni::native_jintArray const n_splits(env, j_splits);
    std::vector<cudf::size_type> splits = n_splits.to_vector<int>();

    auto enc = spark_rapids_jni::colpack::split_and_encode(*table,
                                                           splits,
                                                           j_include_kudo_header == JNI_TRUE,
                                                           cudf::get_default_stream(),
                                                           cudf::get_current_device_resource_ref());

    auto offsets = std::make_unique<rmm::device_buffer>(std::move(enc.offsets.release()));

    cudf::jni::native_jlongArray result(env, 6);
    result[0] = std::bit_cast<jlong>(enc.data->data());
    result[1] = static_cast<jlong>(enc.data->size());
    result[2] = std::bit_cast<jlong>(enc.data.get());
    result[3] = std::bit_cast<jlong>(offsets->data());
    result[4] = static_cast<jlong>(offsets->size());
    result[5] = std::bit_cast<jlong>(offsets.get());

    jlongArray j_arr = result.get_jArray();
    if (j_arr == nullptr || env->ExceptionCheck()) { return nullptr; }

    // Transfer ownership only after Java array creation succeeds.
    enc.data.release();
    offsets.release();
    return j_arr;
  }
  JNI_CATCH(env, nullptr);
}

JNIEXPORT jobject JNICALL
Java_com_nvidia_spark_rapids_jni_kudo_ColPackShuffle_assembleAndDecodeFromDeviceNative(
  JNIEnv* env,
  jclass,
  jlong host_data_addr,
  jlong host_data_len,
  jlong dev_data_addr,
  jlong dev_data_len,
  jlongArray j_host_offsets,
  jintArray j_type_ids,
  jintArray j_scales)
{
  JNI_NULL_CHECK(env, host_data_addr, "host_data_addr is null", nullptr);
  JNI_NULL_CHECK(env, dev_data_addr, "dev_data_addr is null", nullptr);
  JNI_NULL_CHECK(env, j_host_offsets, "host_offsets is null", nullptr);
  JNI_NULL_CHECK(env, j_type_ids, "type_ids is null", nullptr);
  JNI_NULL_CHECK(env, j_scales, "scales is null", nullptr);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);

    CUDF_EXPECTS(host_data_len >= 0 && dev_data_len >= 0, "negative data buffer length");
    cudf::jni::native_jlongArray const n_offs(env, j_host_offsets);
    CUDF_EXPECTS(n_offs.size() >= 1, "host_offsets must have at least 1 element");
    std::vector<int64_t> h_offs(static_cast<size_t>(n_offs.size()));
    for (int i = 0; i < n_offs.size(); ++i) {
      h_offs[static_cast<size_t>(i)] = n_offs[i];
    }

    auto dtypes = build_dtypes(env, j_type_ids, j_scales);

    auto res = spark_rapids_jni::colpack::assemble_and_decode_from_device(
      std::bit_cast<uint8_t const*>(host_data_addr),
      static_cast<size_t>(host_data_len),
      std::bit_cast<uint8_t const*>(dev_data_addr),
      static_cast<size_t>(dev_data_len),
      h_offs.data(),
      h_offs.size() - 1u,
      dtypes,
      cudf::get_default_stream(),
      cudf::get_current_device_resource_ref());

    return build_assemble_result_jobject(env, std::move(res));
  }
  JNI_CATCH(env, nullptr);
}

JNIEXPORT jobject JNICALL
Java_com_nvidia_spark_rapids_jni_kudo_ColPackShuffle_decodeDeviceBuffersNative(JNIEnv* env,
                                                                               jclass,
                                                                               jlongArray j_addrs,
                                                                               jlongArray j_lens,
                                                                               jintArray j_type_ids,
                                                                               jintArray j_scales)
{
  JNI_NULL_CHECK(env, j_addrs, "addrs is null", nullptr);
  JNI_NULL_CHECK(env, j_lens, "lens is null", nullptr);
  JNI_NULL_CHECK(env, j_type_ids, "type_ids is null", nullptr);
  JNI_NULL_CHECK(env, j_scales, "scales is null", nullptr);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);

    cudf::jni::native_jlongArray const n_addrs(env, j_addrs);
    cudf::jni::native_jlongArray const n_lens(env, j_lens);
    CUDF_EXPECTS(n_addrs.size() == n_lens.size(), "addrs and lens length mismatch");

    std::vector<uint8_t const*> ptrs(static_cast<size_t>(n_addrs.size()));
    std::vector<size_t> lens(static_cast<size_t>(n_lens.size()));
    for (int i = 0; i < n_addrs.size(); ++i) {
      CUDF_EXPECTS(n_lens[i] >= 0, "negative buffer length");
      ptrs[static_cast<size_t>(i)] = std::bit_cast<uint8_t const*>(n_addrs[i]);
      lens[static_cast<size_t>(i)] = static_cast<size_t>(n_lens[i]);
    }

    auto dtypes = build_dtypes(env, j_type_ids, j_scales);

    auto res = spark_rapids_jni::colpack::decode_device_buffers(
      ptrs, lens, dtypes, cudf::get_default_stream(), cudf::get_current_device_resource_ref());

    return build_assemble_result_jobject(env, std::move(res));
  }
  JNI_CATCH(env, nullptr);
}

}  // extern "C"
