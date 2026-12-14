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

#include <cudf/join/hash_join.hpp>
#include <cudf/selection.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/buffer>

#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace {

// Axis kind constants mirror cudf::row_map_kind and ai.rapids.cudf.Selection.KIND_*.
constexpr jint AXIS_IDENTITY = 0;
constexpr jint AXIS_EXPLICIT = 1;
constexpr jint AXIS_STRIDED  = 2;

// Join kind constants mirror cudf::chain_join_type.
constexpr jint JOIN_INNER       = 0;
constexpr jint JOIN_LEFT_OUTER  = 1;
constexpr jint JOIN_RIGHT_OUTER = 2;
constexpr jint JOIN_FULL_OUTER  = 3;

// A probe result held natively until it is advanced into a chain or destroyed: `advance`
// consumes the output's buffers by move, so the link must stay addressable across the JNI
// boundary instead of shipping raw buffer handles Java could free mid-chain.
struct link_carrier {
  cudf::selected_join_output output;
};

// A seeded/advancing chain state. join_chain is neither copyable nor movable, so the
// member is constructed in place through the optional once the carrier owns its storage.
struct chain_carrier {
  std::optional<cudf::join_chain> chain;
};

/**
 * @brief Builds one axis row_map_view from the flattened Java-side axis fields.
 *
 * Zero copy: the map and presence addresses must stay valid for the duration of the call
 * that consumes the returned view (a probe reads them synchronously; a chain seed copies
 * them into owning buffers before returning). An identity axis must carry no presence
 * buffer: the chain seed installs an identity fact axis without a presence slot, so a
 * presence buffer there would be silently dropped.
 */
cudf::row_map_view make_axis_view(cudf::size_type num_rows,
                                  jint kind,
                                  jlong map_addr,
                                  jint map_len,
                                  jlong presence_addr,
                                  jint presence_len,
                                  jint offset,
                                  jint stride)
{
  CUDF_EXPECTS(kind == AXIS_IDENTITY || kind == AXIS_EXPLICIT || kind == AXIS_STRIDED,
               "Invalid axis kind");
  CUDF_EXPECTS((map_addr == 0) == (map_len == 0) && (presence_addr == 0) == (presence_len == 0),
               "A null buffer address must pair with a zero length");
  CUDF_EXPECTS(map_len % 4 == 0 && presence_len % 4 == 0,
               "Axis map and presence buffers must be INT32-aligned");
  CUDF_EXPECTS(kind != AXIS_IDENTITY || presence_len == 0,
               "An identity axis must be all-present: its seed installs an identity fact axis "
               "without a presence slot");
  switch (kind) {
    case AXIS_IDENTITY: {
      return cudf::row_map_view{cudf::row_map_kind::IDENTITY, 0, 1, {}, {}, false};
    }
    case AXIS_STRIDED: {
      CUDF_EXPECTS(stride >= 1, "Strided axis requires a positive stride");
      return cudf::row_map_view{cudf::row_map_kind::STRIDED,
                                static_cast<cudf::size_type>(offset),
                                static_cast<cudf::size_type>(stride),
                                {},
                                {},
                                false};
    }
    default: {
      CUDF_EXPECTS(static_cast<std::size_t>(map_len) / 4 == static_cast<std::size_t>(num_rows),
                   "Explicit axis map length must match the selection row count");
      CUDF_EXPECTS(presence_len == 0 || static_cast<std::size_t>(presence_len) * 8 >=
                                          static_cast<std::size_t>(num_rows),
                   "Axis presence buffer does not cover the selection row count");
      return cudf::row_map_view{
        cudf::row_map_kind::EXPLICIT,
        0,
        1,
        cudf::device_span<cudf::size_type const>(reinterpret_cast<cudf::size_type const*>(map_addr),
                                                 static_cast<std::size_t>(map_len) / 4),
        presence_len == 0 ? cudf::device_span<cudf::bitmask_type const>{}
                          : cudf::device_span<cudf::bitmask_type const>(
                              reinterpret_cast<cudf::bitmask_type const*>(presence_addr),
                              static_cast<std::size_t>(presence_len) / 4),
        false};
    }
  }
}

/**
 * @brief Builds the chain fact axis as a one-axis selection view over the chain's own axes.
 *
 * The view spans address the chain's own device buffers and row_map_view storage, which
 * live as long as the `chain_carrier`, so the view stays valid for the probe that consumes
 * it without any copy. The probes validate and consume only the first axis (`maps.front()`),
 * which is the fact axis, so a one-axis view over it is the exact probe input.
 */
cudf::selection_view chain_fact_view(cudf::join_chain const& chain)
{
  auto const full = chain.view();
  CUDF_EXPECTS(not full.maps.empty(), "A chain always carries at least one axis");
  return cudf::selection_view{
    full.num_rows, std::span<cudf::row_map_view const>{full.maps.data(), 1}, full.segments};
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_nvidia_spark_rapids_jni_JoinChain_nativeChainCreate(JNIEnv* env,
                                                             jclass,
                                                             jint j_num_rows,
                                                             jint j_kind,
                                                             jlong j_map_addr,
                                                             jint j_map_len,
                                                             jlong j_presence_addr,
                                                             jint j_presence_len,
                                                             jint j_offset,
                                                             jint j_stride)
{
  if (j_num_rows < 0) {
    JNI_THROW_NEW(env, cudf::jni::ILLEGAL_ARG_EXCEPTION_CLASS, "chain row count is negative", 0);
  }

  JNI_TRY
  {
    cudf::jni::auto_set_device(env);

    // The seed copies the axis into owning device buffers, so the caller's buffers may die
    // right after this call; a static row_map_view is safe only because make_axis_view's
    // spans are consumed inside the constructor below, on this same stack frame.
    auto const axis = make_axis_view(static_cast<cudf::size_type>(j_num_rows),
                                     j_kind,
                                     j_map_addr,
                                     j_map_len,
                                     j_presence_addr,
                                     j_presence_len,
                                     j_offset,
                                     j_stride);
    cudf::selection_view const seed{
      static_cast<cudf::size_type>(j_num_rows), std::span<cudf::row_map_view const>{&axis, 1}, {}};

    auto carrier = std::make_unique<chain_carrier>();
    carrier->chain.emplace(
      seed, cudf::get_default_stream(), cudf::get_current_device_resource_ref());
    return cudf::jni::release_as_jlong(std::move(carrier));
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT void JNICALL Java_com_nvidia_spark_rapids_jni_JoinChain_nativeChainDestroy(JNIEnv* env,
                                                                                     jclass,
                                                                                     jlong j_handle)
{
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    cudf::jni::safe_delete<chain_carrier>(j_handle);
  }
  JNI_CATCH(env, );
}

JNIEXPORT jlong JNICALL
Java_com_nvidia_spark_rapids_jni_JoinChain_nativeChainProbe(JNIEnv* env,
                                                            jclass,
                                                            jlong j_chain,
                                                            jlong j_left_keys,
                                                            jlong j_build_keys,
                                                            jint j_join_kind,
                                                            jboolean j_nulls_equal)
{
  JNI_NULL_CHECK(env, j_chain, "chain is null", 0);
  JNI_NULL_CHECK(env, j_left_keys, "left keys table is null", 0);
  JNI_NULL_CHECK(env, j_build_keys, "build keys table is null", 0);
  if (j_join_kind < JOIN_INNER || j_join_kind > JOIN_FULL_OUTER) {
    JNI_THROW_NEW(env, cudf::jni::ILLEGAL_ARG_EXCEPTION_CLASS, "invalid chain join kind", 0);
  }

  JNI_TRY
  {
    cudf::jni::auto_set_device(env);

    auto const left_keys  = std::bit_cast<cudf::table_view const*>(j_left_keys);
    auto const build_keys = std::bit_cast<cudf::table_view const*>(j_build_keys);
    auto const nulls_equal =
      j_nulls_equal ? cudf::null_equality::EQUAL : cudf::null_equality::UNEQUAL;
    auto const stream = cudf::get_default_stream();
    auto const mr     = cudf::get_current_device_resource_ref();

    auto const& carrier = *std::bit_cast<chain_carrier*>(j_chain);
    auto const fact     = chain_fact_view(*carrier.chain);

    // The build side is the joined table's keys; the probe side is the fact keys, which
    // the chain's fact axis selects rows of.
    cudf::hash_join joiner{*build_keys, nulls_equal, stream, mr};
    cudf::selected_join_output output;
    switch (j_join_kind) {
      case JOIN_INNER: output = joiner.probe_selected_chain(*left_keys, fact, stream, mr); break;
      case JOIN_LEFT_OUTER: output = joiner.left_join_selected(*left_keys, fact, stream, mr); break;
      case JOIN_RIGHT_OUTER:
        output = joiner.right_join_selected(*left_keys, fact, stream, mr);
        break;
      default: output = joiner.full_join_selected(*left_keys, fact, stream, mr); break;
    }

    auto link    = std::make_unique<link_carrier>();
    link->output = std::move(output);
    return cudf::jni::release_as_jlong(std::move(link));
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT void JNICALL Java_com_nvidia_spark_rapids_jni_JoinChain_nativeChainAdvance(
  JNIEnv* env, jclass, jlong j_chain, jlong j_link, jint j_join_kind)
{
  JNI_NULL_CHECK(env, j_chain, "chain is null", );
  JNI_NULL_CHECK(env, j_link, "chain link is null", );
  if (j_join_kind < JOIN_INNER || j_join_kind > JOIN_FULL_OUTER) {
    JNI_THROW_NEW(env, cudf::jni::ILLEGAL_ARG_EXCEPTION_CLASS, "invalid chain join kind", );
  }

  JNI_TRY
  {
    cudf::jni::auto_set_device(env);

    auto& chain  = *std::bit_cast<chain_carrier*>(j_chain)->chain;
    auto* holder = std::bit_cast<link_carrier*>(j_link);
    chain.advance(static_cast<cudf::chain_join_type>(j_join_kind),
                  std::move(holder->output),
                  cudf::get_default_stream(),
                  cudf::get_current_device_resource_ref());
    cudf::jni::safe_delete<link_carrier>(j_link);
  }
  JNI_CATCH(env, );
}

JNIEXPORT void JNICALL Java_com_nvidia_spark_rapids_jni_JoinChain_nativeLinkDestroy(JNIEnv* env,
                                                                                    jclass,
                                                                                    jlong j_link)
{
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    cudf::jni::safe_delete<link_carrier>(j_link);
  }
  JNI_CATCH(env, );
}

/**
 * @brief Destroys a chain link and returns its output as a Java long array.
 *
 * The layout is [num_rows, positions_identity, then per buffer (positions, right_map,
 * positions_presence, right_map_presence) 4 entries: bytes, device address, owning
 * `cuda::device_buffer<std::byte>` handle, is_null]. The buffers transfer to Java
 * ownership (`DeviceMemoryBuffer.fromCuda`); a null buffer is 4 zero entries with
 * is_null set.
 */
JNIEXPORT jlongArray JNICALL
Java_com_nvidia_spark_rapids_jni_JoinChain_nativeLinkMaterialize(JNIEnv* env, jclass, jlong j_link)
{
  JNI_NULL_CHECK(env, j_link, "chain link is null", nullptr);

  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto* holder = std::bit_cast<link_carrier*>(j_link);
    auto output  = std::move(holder->output);
    cudf::jni::safe_delete<link_carrier>(j_link);

    cudf::jni::native_jlongArray result(env, 18);
    jint slot      = 0;
    result[slot++] = static_cast<jlong>(output.num_rows);
    result[slot++] = output.positions_identity ? 1 : 0;

    auto emit_buffer = [&](auto& buffer) {
      if (buffer == nullptr) {
        result[slot++] = 0;
        result[slot++] = 0;
        result[slot++] = 0;
        result[slot++] = 1;
        return;
      }
      auto bytes = std::make_unique<cuda::device_buffer<std::byte>>(
        std::move(*std::exchange(buffer, nullptr)).template as_bytes<std::byte>());
      result[slot++] = static_cast<jlong>(bytes->size());
      result[slot++] = cudf::jni::ptr_as_jlong(bytes->data());
      result[slot++] = cudf::jni::release_as_jlong(std::move(bytes));
      result[slot++] = 0;
    };
    emit_buffer(output.positions);
    emit_buffer(output.right_map);
    emit_buffer(output.positions_presence);
    emit_buffer(output.right_map_presence);
    return result.get_jArray();
  }
  JNI_CATCH(env, nullptr);
}

JNIEXPORT jint JNICALL Java_com_nvidia_spark_rapids_jni_JoinChain_nativeChainSize(JNIEnv* env,
                                                                                  jclass,
                                                                                  jlong j_chain)
{
  JNI_NULL_CHECK(env, j_chain, "chain is null", 0);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    return static_cast<jint>(std::bit_cast<chain_carrier*>(j_chain)->chain->size());
  }
  JNI_CATCH(env, 0);
}

/**
 * @brief Materializes the chain state through the boundary gather.
 *
 * Output column j gathers source `j_binding_sources[j]`'s column `j_binding_columns[j]` at
 * the chain's rows: present rows gather their bound values, absent rows produce SQL NULL
 * in every bound column (the left-outer NULL fill). The sources are referenced, not owned.
 *
 * @return the row count followed by the native column handles, decoded with
 * `Table.fromRowCountAndColumns`.
 */
JNIEXPORT jlongArray JNICALL
Java_com_nvidia_spark_rapids_jni_JoinChain_nativeChainMaterialize(JNIEnv* env,
                                                                  jclass,
                                                                  jlong j_chain,
                                                                  jlongArray j_sources,
                                                                  jintArray j_binding_sources,
                                                                  jintArray j_binding_columns)
{
  JNI_NULL_CHECK(env, j_chain, "chain is null", nullptr);
  JNI_NULL_CHECK(env, j_sources, "sources are null", nullptr);
  JNI_NULL_CHECK(env, j_binding_sources, "binding_sources are null", nullptr);
  JNI_NULL_CHECK(env, j_binding_columns, "binding_columns are null", nullptr);

  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto& chain            = *std::bit_cast<chain_carrier*>(j_chain)->chain;
    auto sources           = cudf::jni::native_jpointerArray<cudf::table_view>(env, j_sources);
    auto n_binding_sources = cudf::jni::native_jintArray(env, j_binding_sources);
    auto n_binding_columns = cudf::jni::native_jintArray(env, j_binding_columns);

    auto const num_axes = static_cast<cudf::size_type>(sources.size());
    CUDF_EXPECTS(num_axes > 0, "At least one source table is required");
    CUDF_EXPECTS(n_binding_sources.size() == n_binding_columns.size(),
                 "binding_sources and binding_columns must have the same length");
    CUDF_EXPECTS(static_cast<cudf::size_type>(chain.view().maps.size()) == num_axes,
                 "Chain axis count must match the source count");
    for (int i = 0; i < n_binding_sources.size(); ++i) {
      CUDF_EXPECTS(n_binding_sources[i] >= 0 && n_binding_sources[i] < num_axes,
                   "Column binding source index out of range");
      CUDF_EXPECTS(sources[n_binding_sources[i]] != nullptr, "Source table handle is null");
      CUDF_EXPECTS(n_binding_columns[i] >= 0 && static_cast<cudf::size_type>(n_binding_columns[i]) <
                                                  sources[n_binding_sources[i]]->num_columns(),
                   "Column binding column index out of range");
    }

    auto bindings = std::vector<cudf::column_binding>{};
    bindings.reserve(n_binding_sources.size());
    for (int i = 0; i < n_binding_sources.size(); ++i) {
      bindings.push_back(cudf::column_binding{static_cast<cudf::size_type>(n_binding_sources[i]),
                                              static_cast<cudf::size_type>(n_binding_columns[i])});
    }
    auto source_views = std::vector<cudf::table_view>{};
    source_views.reserve(num_axes);
    for (cudf::size_type i = 0; i < num_axes; ++i) {
      source_views.push_back(*sources[i]);
    }

    auto const selected = cudf::selected_table_view{std::span<cudf::table_view const>{source_views},
                                                    std::span<cudf::column_binding const>{bindings},
                                                    chain.view()};
    auto gathered =
      cudf::gather(selected, cudf::get_default_stream(), cudf::get_current_device_resource_ref());
    return cudf::jni::convert_table_with_row_count_for_return(env, gathered);
  }
  JNI_CATCH(env, nullptr);
}

}  // extern "C"
