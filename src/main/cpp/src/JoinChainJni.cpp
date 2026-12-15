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

#include <climits>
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

// The Java constants must map one-to-one onto the cudf enum: a drift would silently
// dispatch the wrong join algebra.
static_assert(
  static_cast<cudf::chain_join_type>(JOIN_INNER) == cudf::chain_join_type::INNER &&
  static_cast<cudf::chain_join_type>(JOIN_LEFT_OUTER) == cudf::chain_join_type::LEFT_OUTER &&
  static_cast<cudf::chain_join_type>(JOIN_RIGHT_OUTER) == cudf::chain_join_type::RIGHT_OUTER &&
  static_cast<cudf::chain_join_type>(JOIN_FULL_OUTER) == cudf::chain_join_type::FULL_OUTER);

// A probe result held natively until it is advanced into a chain or destroyed: `advance`
// consumes the output's buffers by move, so the link must stay addressable across the JNI
// boundary instead of shipping raw buffer handles Java could free mid-chain.
struct link_carrier {
  cudf::selected_join_output output;
  jint join_kind = -1;  ///< Recorded at probe time; advance must agree with it.
};

// A built hash table reused across probes: stream-batch fact tables probe the same
// broadcast build without rebuilding per batch. The Java side owns a ref-counted copy of
// the build keys, so the build table view outlives every probe call.
struct hash_build_carrier {
  std::optional<cudf::hash_join> joiner;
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
                                  jlong map_len,
                                  jlong presence_addr,
                                  jlong presence_len,
                                  jint offset,
                                  jint stride)
{
  CUDF_EXPECTS(kind == AXIS_IDENTITY || kind == AXIS_EXPLICIT || kind == AXIS_STRIDED,
               "Invalid axis kind");
  // Lengths arrive as jlong byte counts from Java; a negative or >2GiB value must fail
  // loudly instead of truncating or wrapping through the std::size_t casts below.
  CUDF_EXPECTS(map_len >= 0 && presence_len >= 0, "Axis buffer length is negative");
  CUDF_EXPECTS(map_len <= INT32_MAX && presence_len <= INT32_MAX,
               "Axis buffer exceeds the 2GiB size_type range");
  CUDF_EXPECTS((map_addr != 0 || map_len == 0) && (presence_addr != 0 || presence_len == 0),
               "A non-empty buffer must carry a valid device address");
  CUDF_EXPECTS(map_len % 4 == 0 && presence_len % 4 == 0,
               "Axis map and presence buffers must be INT32-aligned");
  CUDF_EXPECTS(kind != AXIS_IDENTITY || (map_len == 0 && presence_len == 0),
               "An identity axis carries neither a map nor a presence buffer: its seed "
               "installs an identity fact axis, so either buffer would be silently dropped");
  CUDF_EXPECTS(kind != AXIS_STRIDED || (map_len == 0 && presence_len == 0),
               "A strided axis carries neither a map nor a presence buffer: its seed "
               "materializes the stride, so either buffer would be silently dropped");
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

// Stages one link buffer into its byte-typed owning wrapper without releasing anything.
// A failed stage destroys only that buffer's wrapper; earlier stages keep their buffers
// until every stage has succeeded, so a throw can never orphan a released handle.
template <typename T>
void stage_link_buffer(std::unique_ptr<cuda::device_buffer<T>>& buffer,
                       std::unique_ptr<cuda::device_buffer<std::byte>>& staged)
{
  if (buffer == nullptr) { return; }
  staged = std::make_unique<cuda::device_buffer<std::byte>>(
    std::move(*std::exchange(buffer, nullptr)).template as_bytes<std::byte>());
}

// The chain's fact axis for a probe. An unseeded chain (no axes yet) probes with a fresh
// identity axis over the fact keys — the first advance then installs the fact axis from
// the link itself, which is how RIGHT_OUTER/FULL_OUTER run over a 0-row fact table.
cudf::selection_view probe_fact_view(cudf::join_chain const& chain,
                                     cudf::table_view const& left_keys)
{
  if (chain.view().maps.empty()) {
    static cudf::row_map_view const identity{cudf::row_map_kind::IDENTITY, 0, 1, {}, {}, false};
    return cudf::selection_view{
      left_keys.num_rows(), std::span<cudf::row_map_view const>{&identity, 1}, {}};
  }
  return chain_fact_view(chain);
}

// Runs the requested chain probe against a prebuilt joiner and wraps the output in a
// link carrier: shared by the per-call and reusable-build probe entry points.
cudf::selected_join_output dispatch_chain_probe(cudf::hash_join const& joiner,
                                                cudf::table_view const& left_keys,
                                                cudf::selection_view const& fact,
                                                jint join_kind)
{
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();
  switch (join_kind) {
    case JOIN_INNER: return joiner.probe_selected_chain(left_keys, fact, stream, mr);
    case JOIN_LEFT_OUTER: return joiner.left_join_selected(left_keys, fact, stream, mr);
    case JOIN_RIGHT_OUTER: return joiner.right_join_selected(left_keys, fact, stream, mr);
    default: return joiner.full_join_selected(left_keys, fact, stream, mr);
  }
}

jlong release_probe_output(cudf::selected_join_output&& output, jint join_kind)
{
  auto link       = std::make_unique<link_carrier>();
  link->output    = std::move(output);
  link->join_kind = join_kind;
  return cudf::jni::release_as_jlong(std::move(link));
}

extern "C" {

JNIEXPORT void JNICALL Java_com_nvidia_spark_rapids_jni_JoinChain_nativeFreeDeviceBuffer(
  JNIEnv* env, jclass, jlong j_handle)
{
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    cudf::jni::safe_delete<cuda::device_buffer<std::byte>>(j_handle);
  }
  JNI_CATCH(env, );
}

JNIEXPORT jlong JNICALL
Java_com_nvidia_spark_rapids_jni_JoinChain_nativeChainCreate(JNIEnv* env,
                                                             jclass,
                                                             jint j_num_rows,
                                                             jint j_kind,
                                                             jlong j_map_addr,
                                                             jlong j_map_len,
                                                             jlong j_presence_addr,
                                                             jlong j_presence_len,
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

JNIEXPORT jlong JNICALL
Java_com_nvidia_spark_rapids_jni_JoinChain_nativeChainCreateEmpty(JNIEnv* env, jclass)
{
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto carrier = std::make_unique<chain_carrier>();
    carrier->chain.emplace();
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

    auto const& carrier = *std::bit_cast<chain_carrier*>(j_chain);
    auto const fact     = probe_fact_view(*carrier.chain, *left_keys);

    // The build side is the joined table's keys; the probe side is the fact keys, which
    // the chain's fact axis selects rows of.
    cudf::hash_join joiner{*build_keys,
                           nulls_equal,
                           cudf::get_default_stream(),
                           cudf::get_current_device_resource_ref()};
    return release_probe_output(dispatch_chain_probe(joiner, *left_keys, fact, j_join_kind),
                                j_join_kind);
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_JoinChain_nativeHashBuildCreate(
  JNIEnv* env, jclass, jlong j_build_keys, jboolean j_nulls_equal)
{
  JNI_NULL_CHECK(env, j_build_keys, "build keys table is null", 0);

  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const build_keys = std::bit_cast<cudf::table_view const*>(j_build_keys);
    auto const nulls_equal =
      j_nulls_equal ? cudf::null_equality::EQUAL : cudf::null_equality::UNEQUAL;

    auto carrier = std::make_unique<hash_build_carrier>();
    carrier->joiner.emplace(*build_keys,
                            nulls_equal,
                            cudf::get_default_stream(),
                            cudf::get_current_device_resource_ref());
    return cudf::jni::release_as_jlong(std::move(carrier));
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT void JNICALL Java_com_nvidia_spark_rapids_jni_JoinChain_nativeHashBuildDestroy(
  JNIEnv* env, jclass, jlong j_build)
{
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    cudf::jni::safe_delete<hash_build_carrier>(j_build);
  }
  JNI_CATCH(env, );
}

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_JoinChain_nativeChainProbeBuilt(
  JNIEnv* env, jclass, jlong j_chain, jlong j_left_keys, jlong j_build, jint j_join_kind)
{
  JNI_NULL_CHECK(env, j_chain, "chain is null", 0);
  JNI_NULL_CHECK(env, j_left_keys, "left keys table is null", 0);
  JNI_NULL_CHECK(env, j_build, "hash build is null", 0);
  if (j_join_kind < JOIN_INNER || j_join_kind > JOIN_FULL_OUTER) {
    JNI_THROW_NEW(env, cudf::jni::ILLEGAL_ARG_EXCEPTION_CLASS, "invalid chain join kind", 0);
  }

  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const left_keys = std::bit_cast<cudf::table_view const*>(j_left_keys);
    auto const& carrier  = *std::bit_cast<chain_carrier*>(j_chain);
    auto const& build    = *std::bit_cast<hash_build_carrier*>(j_build);
    auto const fact      = probe_fact_view(*carrier.chain, *left_keys);

    return release_probe_output(dispatch_chain_probe(*build.joiner, *left_keys, fact, j_join_kind),
                                j_join_kind);
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT jint JNICALL Java_com_nvidia_spark_rapids_jni_JoinChain_nativeChainProbeBuiltAdvance(
  JNIEnv* env, jclass, jlong j_chain, jlong j_left_keys, jlong j_build, jint j_join_kind)
{
  JNI_NULL_CHECK(env, j_chain, "chain is null", -1);
  JNI_NULL_CHECK(env, j_left_keys, "left keys table is null", -1);
  JNI_NULL_CHECK(env, j_build, "hash build is null", -1);
  if (j_join_kind < JOIN_INNER || j_join_kind > JOIN_FULL_OUTER) {
    JNI_THROW_NEW(env, cudf::jni::ILLEGAL_ARG_EXCEPTION_CLASS, "invalid chain join kind", -1);
  }

  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const left_keys = std::bit_cast<cudf::table_view const*>(j_left_keys);
    auto& chain          = *std::bit_cast<chain_carrier*>(j_chain)->chain;
    auto const& build    = *std::bit_cast<hash_build_carrier*>(j_build);

    // One crossing fuses the per-call probe + advance + size trio: the probe output moves
    // straight into advance on this stack frame, so no link carrier is allocated and no
    // handle ever escapes to Java. A failed advance destroys the probe's device buffers
    // here (the caller holds no handle to close) and leaves the chain state intact; the
    // chain-final rejection still throws through JNI_CATCH exactly as the split path does.
    auto const fact = probe_fact_view(chain, *left_keys);
    auto output     = dispatch_chain_probe(*build.joiner, *left_keys, fact, j_join_kind);
    chain.advance(static_cast<cudf::chain_join_type>(j_join_kind),
                  std::move(output),
                  cudf::get_default_stream(),
                  cudf::get_current_device_resource_ref());
    return static_cast<jint>(chain.size());
  }
  JNI_CATCH(env, -1);
}

JNIEXPORT void JNICALL Java_com_nvidia_spark_rapids_jni_JoinChain_nativeChainAdvance(
  JNIEnv* env, jclass, jlong j_chain, jlong j_link, jint j_join_kind)
{
  JNI_NULL_CHECK(env, j_chain, "chain is null", );
  JNI_NULL_CHECK(env, j_link, "chain link is null", );
  if (j_join_kind < JOIN_INNER || j_join_kind > JOIN_FULL_OUTER) {
    JNI_THROW_NEW(env, cudf::jni::ILLEGAL_ARG_EXCEPTION_CLASS, "invalid chain join kind", );
  }
  // The link's probe kind must agree: a mismatched kind would bypass the chain-final
  // finalize contract (RIGHT_OUTER/FULL_OUTER reject any later link).
  if (std::bit_cast<link_carrier*>(j_link)->join_kind != j_join_kind) {
    JNI_THROW_NEW(env,
                  cudf::jni::ILLEGAL_ARG_EXCEPTION_CLASS,
                  "advance join kind does not match the link's probe kind", );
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
    auto output = std::move(std::bit_cast<link_carrier*>(j_link)->output);

    // Single ownership end to end. The staging phase performs every throwing operation
    // (the array pin, each as_bytes conversion) while nothing has been released: a throw
    // there leaves the moved-out buffers owned by the staging wrappers, which destroy
    // them, and the link intact for the caller's close path. The write phase performs
    // only non-throwing moves into the preallocated array, and the link carrier is
    // destroyed after the array is complete — no path can double-free or leak a handle.
    cudf::jni::native_jlongArray result(env, 18);
    auto positions_staged          = std::unique_ptr<cuda::device_buffer<std::byte>>{};
    auto right_map_staged          = std::unique_ptr<cuda::device_buffer<std::byte>>{};
    auto positions_presence_staged = std::unique_ptr<cuda::device_buffer<std::byte>>{};
    auto right_map_presence_staged = std::unique_ptr<cuda::device_buffer<std::byte>>{};
    if (not output.positions_identity) { stage_link_buffer(output.positions, positions_staged); }
    stage_link_buffer(output.right_map, right_map_staged);
    stage_link_buffer(output.positions_presence, positions_presence_staged);
    stage_link_buffer(output.right_map_presence, right_map_presence_staged);

    jint slot      = 0;
    result[slot++] = static_cast<jlong>(output.num_rows);
    result[slot++] = output.positions_identity ? 1 : 0;
    auto emit      = [&](std::unique_ptr<cuda::device_buffer<std::byte>>& bytes) {
      if (bytes == nullptr) {
        result[slot++] = 0;
        result[slot++] = 0;
        result[slot++] = 0;
        result[slot++] = 1;
        return;
      }
      result[slot++] = static_cast<jlong>(bytes->size());
      result[slot++] = cudf::jni::ptr_as_jlong(bytes->data());
      result[slot++] = cudf::jni::release_as_jlong(std::move(bytes));
      result[slot++] = 0;
    };
    emit(positions_staged);
    emit(right_map_staged);
    emit(positions_presence_staged);
    emit(right_map_presence_staged);
    cudf::jni::safe_delete<link_carrier>(j_link);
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
 * @return the row count followed by the native column handles; the returned columns
 * transfer to Java ownership exactly once, so a failed decode must not re-free them.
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
    sources.assert_no_nulls();
    for (int i = 0; i < n_binding_sources.size(); ++i) {
      CUDF_EXPECTS(n_binding_sources[i] >= 0 && n_binding_sources[i] < num_axes,
                   "Column binding source index out of range");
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
