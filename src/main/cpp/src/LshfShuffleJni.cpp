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
#include "lshf_shuffle.hpp"

#include <bit>
#include <cstdint>
#include <memory>
#include <vector>

namespace {

std::vector<cudf::data_type> build_dtypes(JNIEnv* env, jintArray j_type_ids, jintArray j_scales)
{
  cudf::jni::native_jintArray const tids(env, j_type_ids);
  cudf::jni::native_jintArray const scs(env, j_scales);
  JNI_ARG_CHECK(env, tids.size() == scs.size(), "typeIds and scales length mismatch", {});
  std::vector<cudf::data_type> dtypes;
  dtypes.reserve(static_cast<size_t>(tids.size()));
  for (int i = 0; i < tids.size(); ++i) {
    auto const tid = static_cast<cudf::type_id>(tids[i]);
    if (tid == cudf::type_id::DECIMAL32 || tid == cudf::type_id::DECIMAL64 ||
        tid == cudf::type_id::DECIMAL128) {
      dtypes.emplace_back(tid, scs[i]);
    } else {
      dtypes.emplace_back(tid);
    }
  }
  return dtypes;
}

jobject wrap_assemble_result(JNIEnv* env, spark_rapids_jni::lshf::lshf_assemble_result&& res)
{
  auto shared_buffer         = std::make_unique<rmm::device_buffer>(std::move(res.shared_buffer));
  jlong const buffer_size    = static_cast<jlong>(shared_buffer->size());
  jlong const buffer_address = cudf::jni::ptr_as_jlong(shared_buffer->data());
  jlong const buffer_handle  = cudf::jni::release_as_jlong(std::move(shared_buffer));

  cudf::jni::native_jlongArray column_handles(env, res.column_views.size());
  for (size_t i = 0; i < res.column_views.size(); ++i) {
    column_handles[i] = cudf::jni::ptr_as_jlong(res.column_views[i].release());
  }

  jclass const result_class =
    env->FindClass("com/nvidia/spark/rapids/jni/kudo/KudoGpuSerializer$AssembleResult");
  jmethodID const constructor = env->GetMethodID(result_class, "<init>", "(JJJ[J)V");
  return env->NewObject(result_class,
                        constructor,
                        buffer_address,
                        buffer_size,
                        buffer_handle,
                        column_handles.get_jArray());
}

}  // namespace

extern "C" {

JNIEXPORT jlongArray JNICALL Java_com_nvidia_spark_rapids_jni_kudo_LshfShuffle_splitAndEncodeNative(
  JNIEnv* env, jclass, jlong j_table_view, jintArray j_splits, jboolean j_include_kudo_header)
{
  JNI_NULL_CHECK(env, j_table_view, "table is null", nullptr);
  JNI_NULL_CHECK(env, j_splits, "splits is null", nullptr);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const* tv = std::bit_cast<cudf::table_view const*>(j_table_view);
    cudf::jni::native_jintArray const sp(env, j_splits);
    std::vector<cudf::size_type> splits(sp.data(), sp.data() + sp.size());

    auto res =
      spark_rapids_jni::lshf::split_and_encode(*tv, splits, j_include_kudo_header == JNI_TRUE);

    auto offsets = std::make_unique<rmm::device_buffer>(res.offsets.release());

    cudf::jni::native_jlongArray ret(env, 6);
    ret[0] = std::bit_cast<jlong>(res.data->data());
    ret[1] = static_cast<jlong>(res.data->size());
    ret[2] = std::bit_cast<jlong>(res.data.release());
    ret[3] = std::bit_cast<jlong>(offsets->data());
    ret[4] = static_cast<jlong>(offsets->size());
    ret[5] = std::bit_cast<jlong>(offsets.release());
    return ret.get_jArray();
  }
  JNI_CATCH(env, nullptr);
}

JNIEXPORT jobject JNICALL
Java_com_nvidia_spark_rapids_jni_kudo_LshfShuffle_assembleAndDecodeNative(JNIEnv* env,
                                                                          jclass,
                                                                          jlong j_host_addr,
                                                                          jlong j_data_addr,
                                                                          jlong j_data_len,
                                                                          jlongArray j_offsets,
                                                                          jintArray j_type_ids,
                                                                          jintArray j_scales)
{
  JNI_NULL_CHECK(env, j_offsets, "offsets is null", nullptr);
  JNI_NULL_CHECK(env, j_type_ids, "typeIds is null", nullptr);
  JNI_NULL_CHECK(env, j_scales, "scales is null", nullptr);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const* h_data = std::bit_cast<uint8_t const*>(j_host_addr);
    auto const* d_data = std::bit_cast<uint8_t const*>(j_data_addr);
    cudf::jni::native_jlongArray const offs(env, j_offsets);
    size_t const n_tables = (offs.size() > 0) ? static_cast<size_t>(offs.size() - 1) : 0;

    auto dtypes = build_dtypes(env, j_type_ids, j_scales);
    if (env->ExceptionCheck()) { return nullptr; }

    auto res = spark_rapids_jni::lshf::assemble_and_decode_from_device(
      h_data, d_data, static_cast<size_t>(j_data_len), offs.data(), n_tables, dtypes);
    return wrap_assemble_result(env, std::move(res));
  }
  JNI_CATCH(env, nullptr);
}

JNIEXPORT jobject JNICALL
Java_com_nvidia_spark_rapids_jni_kudo_LshfShuffle_decodeDeviceBuffersNative(JNIEnv* env,
                                                                            jclass,
                                                                            jlongArray j_dev_addrs,
                                                                            jlongArray j_dev_lens,
                                                                            jintArray j_type_ids,
                                                                            jintArray j_scales)
{
  JNI_NULL_CHECK(env, j_dev_addrs, "devAddrs is null", nullptr);
  JNI_NULL_CHECK(env, j_dev_lens, "devLens is null", nullptr);
  JNI_NULL_CHECK(env, j_type_ids, "typeIds is null", nullptr);
  JNI_NULL_CHECK(env, j_scales, "scales is null", nullptr);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    cudf::jni::native_jlongArray const addrs(env, j_dev_addrs);
    cudf::jni::native_jlongArray const lens(env, j_dev_lens);
    JNI_ARG_CHECK(
      env, addrs.size() == lens.size(), "devAddrs and devLens length mismatch", nullptr);

    size_t const n = static_cast<size_t>(addrs.size());
    std::vector<uint8_t const*> d_bufs(n);
    std::vector<size_t> d_lens(n);
    for (size_t i = 0; i < n; ++i) {
      d_bufs[i] = std::bit_cast<uint8_t const*>(addrs[static_cast<int>(i)]);
      d_lens[i] = static_cast<size_t>(lens[static_cast<int>(i)]);
    }

    auto dtypes = build_dtypes(env, j_type_ids, j_scales);
    if (env->ExceptionCheck()) { return nullptr; }

    auto res = spark_rapids_jni::lshf::decode_device_buffers(d_bufs, d_lens, dtypes);
    return wrap_assemble_result(env, std::move(res));
  }
  JNI_CATCH(env, nullptr);
}

}  // extern "C"
