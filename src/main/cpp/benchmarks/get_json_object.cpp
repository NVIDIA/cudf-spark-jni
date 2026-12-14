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

#include "common/gjo_input_cache.hpp"
#include "common/gjo_scenario_generators.hpp"
#include "definitions.hpp"

#include <cudf_test/column_wrapper.hpp>

#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/error.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/stream>

#include <get_json_object.hpp>
#include <nvbench/nvbench.cuh>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

using namespace cudf_spark_jni::gjo_scenarios;

namespace {

constexpr std::size_t ki_b = 1'024;

// Stable NVBench scenario IDs. FLAT_MIXED_16 probes mixed-depth admission; FLAT_WIDE_124
// probes the flat merged route. FLAT_WIDE_768 reaches the shared-memory record cap.
enum class scenario_id : int32_t {
  NESTED_135         = 0,
  NESTED_33          = 1,
  FLAT_MIXED_16      = 2,
  FLAT_WIDE_124      = 3,
  VALUE_KINDS        = 4,
  FLAT_MIXED_64      = 5,
  FLAT_600           = 6,
  FLAT_WIDE_150      = 7,
  FLAT_WIDE_600      = 8,
  FLAT_WIDE_2R       = 9,
  FLAT_WIDE_768      = 10,
  SIBLING_RICH       = 11,
  NESTED_DENSE       = 12,
  PARTITIONED_CAP_2R = 13,
  PARTITIONED_CAP_3R = 14,
  SINGLE_ROOT_768    = 15,
  SIG_COLLIDE_2R     = 16,
  ESCAPED_KEYS_256   = 17,
  MOSTLY_NULL_WIDE   = 18
};

// Only nested tables tile; 8-path wide and sibling-rich cells cover single-root denial.
inline std::span<int64_t const> scenario_num_paths(scenario_id scenario)
{
  static constexpr int64_t nested[]{1, 8, 32, 33, 50, 135};
  static constexpr int64_t paths_15[]{15}, paths_16[]{16}, paths_64[]{64}, paths_124[]{124};
  static constexpr int64_t paths_256[]{256};
  static constexpr int64_t wide_150[]{8, 124}, wide_2r[]{16, 64}, wide_768[]{768};
  static constexpr int64_t single_root_768[]{64, 256, 512, 768};
  static constexpr int64_t sibling_rich[]{8, 16, 124}, nested_dense[]{8, 16};
  switch (scenario) {
    case scenario_id::NESTED_135:
    case scenario_id::NESTED_33: return nested;
    case scenario_id::FLAT_MIXED_16:
    case scenario_id::VALUE_KINDS: return paths_16;
    case scenario_id::FLAT_MIXED_64: return paths_64;
    case scenario_id::FLAT_600: return paths_15;
    case scenario_id::FLAT_WIDE_124:
    case scenario_id::FLAT_WIDE_600: return paths_124;
    case scenario_id::FLAT_WIDE_150: return wide_150;
    case scenario_id::FLAT_WIDE_2R: return wide_2r;
    case scenario_id::FLAT_WIDE_768:
    case scenario_id::PARTITIONED_CAP_2R:
    case scenario_id::PARTITIONED_CAP_3R:
    case scenario_id::SIG_COLLIDE_2R: return wide_768;
    case scenario_id::SINGLE_ROOT_768: return single_root_768;
    case scenario_id::ESCAPED_KEYS_256: return paths_256;
    case scenario_id::SIBLING_RICH: return sibling_rich;
    case scenario_id::NESTED_DENSE:
    case scenario_id::MOSTLY_NULL_WIDE: return nested_dense;
  }
  JNI_FAIL("unhandled scenario");
}

constexpr std::uint64_t k_last_non_null_cache_scenario = 100;

// Pool allocation avoids synchronizing cudaFree costs absent from deployment.
rmm::mr::pool_memory_resource pool_mr{rmm::mr::cuda_memory_resource{},
                                      rmm::percent_of_free_device_memory(50)};
auto* pool_guard = [] {
  cudf::set_current_device_resource(pool_mr);
  return &pool_mr;
}();

bool is_valid_member_count(scenario_id scenario, std::size_t member_count)
{
  // Only dense families and the mixed-16 layout consume nonzero member counts.
  switch (scenario) {
    case scenario_id::FLAT_MIXED_16: return member_count == 50 || member_count == 150;
    case scenario_id::SIBLING_RICH:
    case scenario_id::NESTED_DENSE: return member_count != 0;
    default: return member_count == 0;
  }
}

bool validate_scenario_axes(nvbench::state& state,
                            scenario_id scenario,
                            std::size_t member_count,
                            int64_t nested_dense_deep)
{
  auto const consumed = scenario_num_paths(scenario);
  if (std::find(consumed.begin(), consumed.end(), state.get_int64("num_paths")) == consumed.end()) {
    state.skip("num_paths value does not apply to this scenario");
    return false;
  }
  if (!is_valid_member_count(scenario, member_count)) {
    state.skip("member_count value does not apply to this scenario");
    return false;
  }
  // Skip unused depth values to avoid duplicate cells.
  if (scenario != scenario_id::NESTED_DENSE && nested_dense_deep != 0) {
    state.skip("nested_dense_deep value does not apply to this scenario");
    return false;
  }
  return true;
}

std::pair<std::size_t, std::size_t> rooted_layout(scenario_id scenario)
{
  switch (scenario) {
    case scenario_id::FLAT_WIDE_150: return {1, 150};
    case scenario_id::FLAT_WIDE_600: return {1, 600};
    case scenario_id::FLAT_WIDE_2R: return {2, 150};
    case scenario_id::FLAT_WIDE_768: return {4, 200};
    default: return {};
  }
}

// Unpadded regression shapes size row counts from natural byte width so rows stay below the
// 12,288 B sample window without diluting key density.
std::size_t natural_row_bytes_for(scenario_id scenario)
{
  switch (scenario) {
    case scenario_id::PARTITIONED_CAP_2R: return 9'231;
    case scenario_id::PARTITIONED_CAP_3R: return 9'238;
    case scenario_id::SINGLE_ROOT_768: return 9'224;
    case scenario_id::SIG_COLLIDE_2R: return 11'535;
    case scenario_id::ESCAPED_KEYS_256: return 3'585;
    case scenario_id::MOSTLY_NULL_WIDE: return dense_band_row_bytes(600) / 10;
    default: return 0;
  }
}

multi_paths tile_nested_paths(scenario_id scenario, std::size_t num_paths)
{
  auto const is_135     = scenario == scenario_id::NESTED_135;
  auto const& table     = is_135 ? nested_table_135() : nested_table_33();
  auto const base_paths = nested_build_paths(table, is_135 ? 135 : 33);
  multi_paths tiled;
  tiled.reserve(num_paths);
  for (std::size_t i = 0; i < num_paths; ++i) {
    tiled.push_back(base_paths[i % base_paths.size()]);
  }
  return tiled;
}

std::pair<multi_paths, std::size_t> build_scenario_paths(scenario_id scenario,
                                                         std::size_t num_paths,
                                                         std::size_t member_count,
                                                         bool deep)
{
  switch (scenario) {
    case scenario_id::NESTED_135:
    case scenario_id::NESTED_33: return {tile_nested_paths(scenario, num_paths), 0};
    case scenario_id::FLAT_MIXED_16: return {flat_mixed_build_paths(), member_count};
    case scenario_id::FLAT_WIDE_124: return {flat_wide_124_build_paths(), 0};
    case scenario_id::VALUE_KINDS: return {value_kinds_build_paths(), 0};
    case scenario_id::FLAT_MIXED_64: return {flat_mixed_64_build_paths(), 150};
    case scenario_id::FLAT_600: return {flat_600_build_paths(), 600};
    case scenario_id::FLAT_WIDE_150:
    case scenario_id::FLAT_WIDE_600:
    case scenario_id::FLAT_WIDE_2R:
    case scenario_id::FLAT_WIDE_768: {
      auto const [num_roots, rooted_members] = rooted_layout(scenario);
      return {flat_wide_rooted_build_paths(num_paths, num_roots), rooted_members};
    }
    case scenario_id::PARTITIONED_CAP_2R: return {partitioned_cap_build_paths(num_paths, 2), 0};
    case scenario_id::PARTITIONED_CAP_3R: return {partitioned_cap_build_paths(num_paths, 3), 0};
    case scenario_id::SINGLE_ROOT_768: return {partitioned_cap_build_paths(num_paths, 1), 0};
    case scenario_id::SIG_COLLIDE_2R: return {sig_collide_2r_build_paths(), 0};
    case scenario_id::ESCAPED_KEYS_256: return {escaped_keys_256_build_paths(), 0};
    case scenario_id::SIBLING_RICH:
    case scenario_id::MOSTLY_NULL_WIDE: return {sibling_rich_build_paths(num_paths), 0};
    case scenario_id::NESTED_DENSE: return {nested_dense_build_paths(num_paths, deep), 0};
  }
  JNI_FAIL("unhandled scenario");
}

// Cache flavor identifies row variants: rooted widths by path count, dense widths by member
// and path counts (plus depth for NESTED_DENSE), and other layouts by member count.
std::size_t cache_flavor_for(scenario_id scenario,
                             std::size_t member_count,
                             std::size_t num_paths,
                             std::size_t members,
                             bool deep)
{
  switch (scenario) {
    case scenario_id::SIBLING_RICH: return member_count * 1024 + num_paths;
    case scenario_id::NESTED_DENSE:
      return member_count * 2048 + num_paths * 2 + static_cast<std::size_t>(deep);
    case scenario_id::MOSTLY_NULL_WIDE:
    case scenario_id::FLAT_WIDE_150:
    case scenario_id::FLAT_WIDE_600:
    case scenario_id::FLAT_WIDE_2R:
    case scenario_id::FLAT_WIDE_768: return num_paths;
    default: return members;
  }
}

std::vector<std::string> build_scenario_rows(scenario_id scenario,
                                             std::mt19937_64& rng,
                                             std::uint64_t seed,
                                             std::size_t num_rows,
                                             std::size_t row_bytes,
                                             std::size_t member_count,
                                             std::size_t members,
                                             std::size_t num_paths,
                                             bool deep,
                                             multi_paths const& tiled)
{
  switch (scenario) {
    case scenario_id::NESTED_135:
      return nested_build_rows(rng, nested_table_135(), num_rows, row_bytes, seed);
    case scenario_id::NESTED_33:
      return nested_build_rows(rng, nested_table_33(), num_rows, row_bytes, seed);
    case scenario_id::FLAT_MIXED_16:
      return flat_mixed_build_rows(rng, num_rows, members, row_bytes, seed);
    case scenario_id::FLAT_WIDE_124:
      return flat_wide_124_build_rows(rng, num_rows, row_bytes, seed);
    case scenario_id::VALUE_KINDS: return value_kinds_build_rows(rng, num_rows, row_bytes, seed);
    case scenario_id::FLAT_MIXED_64:
      return flat_mixed_64_build_rows(rng, num_rows, members, row_bytes, seed);
    case scenario_id::FLAT_600: return flat_600_build_rows(rng, num_rows, members, row_bytes, seed);
    case scenario_id::FLAT_WIDE_150:
    case scenario_id::FLAT_WIDE_600:
    case scenario_id::FLAT_WIDE_2R:
    case scenario_id::FLAT_WIDE_768:
      return flat_wide_rooted_build_rows(
        rng, num_rows, members, rooted_layout(scenario).first, tiled, row_bytes);
    case scenario_id::PARTITIONED_CAP_2R: return partitioned_cap_build_rows(num_rows, 2);
    case scenario_id::PARTITIONED_CAP_3R: return partitioned_cap_build_rows(num_rows, 3);
    case scenario_id::SINGLE_ROOT_768: return partitioned_cap_build_rows(num_rows, 1);
    case scenario_id::SIG_COLLIDE_2R: return sig_collide_2r_build_rows(num_rows);
    case scenario_id::ESCAPED_KEYS_256: return escaped_keys_256_build_rows(num_rows);
    case scenario_id::SIBLING_RICH:
      return sibling_rich_build_rows(rng, num_rows, member_count, num_paths, row_bytes);
    case scenario_id::NESTED_DENSE:
      return nested_dense_build_rows(rng, num_rows, member_count, num_paths, row_bytes, deep);
    case scenario_id::MOSTLY_NULL_WIDE: JNI_FAIL("handled by build_scenario_input");
  }
  JNI_FAIL("unhandled scenario");
}

std::unique_ptr<cudf::column> build_scenario_input(scenario_id scenario,
                                                   std::uint64_t seed,
                                                   std::size_t num_rows,
                                                   std::size_t row_bytes,
                                                   std::size_t member_count,
                                                   std::size_t members,
                                                   std::size_t num_paths,
                                                   bool deep,
                                                   multi_paths const& tiled)
{
  std::mt19937_64 rng{seed};
  if (scenario == scenario_id::MOSTLY_NULL_WIDE) {
    auto [vals, valid] = mostly_null_wide_build_rows(rng, num_rows, num_paths);
    return cudf::test::strings_column_wrapper(vals.begin(), vals.end(), valid.begin()).release();
  }
  auto const rows = build_scenario_rows(
    scenario, rng, seed, num_rows, row_bytes, member_count, members, num_paths, deep, tiled);
  return cudf::test::strings_column_wrapper(rows.begin(), rows.end()).release();
}

}  // namespace

void BM_get_json_object_multiple_paths(nvbench::state& state)
{
  auto const size_bytes        = static_cast<std::size_t>(state.get_int64("size_bytes"));
  auto const num_paths         = static_cast<std::size_t>(state.get_int64("num_paths"));
  auto const seed              = static_cast<uint64_t>(state.get_int64("seed"));
  auto const scenario          = static_cast<scenario_id>(state.get_int64("scenario"));
  auto const budget            = state.get_int64("memory_budget_bytes");
  auto const override_r        = state.get_int64("parallel_override");
  auto const member_count      = static_cast<std::size_t>(state.get_int64("member_count"));
  auto const nested_dense_deep = state.get_int64("nested_dense_deep");

  if (!validate_scenario_axes(state, scenario, member_count, nested_dense_deep)) { return; }

  auto const dense = scenario == scenario_id::SIBLING_RICH || scenario == scenario_id::NESTED_DENSE;
  auto const deep  = scenario == scenario_id::NESTED_DENSE && nested_dense_deep != 0;
  auto const [tiled, members] = build_scenario_paths(scenario, num_paths, member_count, deep);

  auto const natural_row_bytes = natural_row_bytes_for(scenario);
  // Dense bands size by member count: padding to ~10 KiB could admit rows meant to deny.
  // For other shapes, keep small requests parseable with minimum row count and width.
  auto const num_rows = natural_row_bytes != 0
                          ? std::max<std::size_t>(size_bytes / natural_row_bytes, 64)
                          : std::max<std::size_t>(size_bytes / (10 * ki_b), 8);
  auto const row_bytes =
    dense ? dense_band_row_bytes(member_count) : std::max<std::size_t>(size_bytes / num_rows, 16);
  if (dense) { expect_dense_band_row_bytes(member_count, row_bytes); }

  auto const flavor = cache_flavor_for(scenario, member_count, num_paths, members, deep);
  auto const input  = cudf_spark_jni::bench::get_or_generate_input(
    cudf_spark_jni::bench::make_input_cache_key(
      static_cast<std::uint64_t>(scenario), size_bytes, seed, flavor),
    [&] {
      return build_scenario_input(
        scenario, seed, num_rows, row_bytes, member_count, members, num_paths, deep, tiled);
    });
  // Natural row widths can exceed the sizing target.
  auto const input_bytes = cudf::strings_column_view{input}.chars_size(cudf::get_default_stream());

  state.set_cuda_stream(nvbench::make_cuda_stream_view(cudf::get_default_stream().get()));
  state.add_global_memory_reads<nvbench::int8_t>(input_bytes);
  state.add_element_count(num_rows, "rows");
  state.add_element_count(tiled.size(), "paths");
  state.exec(nvbench::exec_tag::sync, [&](nvbench::launch&) {
    [[maybe_unused]] auto const output = cudf_spark_jni::get_json_object_multiple_paths(
      cudf::strings_column_view{input}, tiled, budget, override_r);
  });
}

NVBENCH_BENCH(BM_get_json_object_multiple_paths)
  .set_name("get_json_object_multiple_paths")
  .add_int64_axis("scenario",
                  {static_cast<nvbench::int64_t>(scenario_id::NESTED_135),
                   static_cast<nvbench::int64_t>(scenario_id::NESTED_33),
                   static_cast<nvbench::int64_t>(scenario_id::FLAT_MIXED_16),
                   static_cast<nvbench::int64_t>(scenario_id::FLAT_WIDE_124),
                   static_cast<nvbench::int64_t>(scenario_id::FLAT_MIXED_64),
                   static_cast<nvbench::int64_t>(scenario_id::FLAT_600),
                   static_cast<nvbench::int64_t>(scenario_id::VALUE_KINDS),
                   static_cast<nvbench::int64_t>(scenario_id::FLAT_WIDE_150),
                   static_cast<nvbench::int64_t>(scenario_id::FLAT_WIDE_600),
                   static_cast<nvbench::int64_t>(scenario_id::FLAT_WIDE_2R),
                   static_cast<nvbench::int64_t>(scenario_id::FLAT_WIDE_768),
                   static_cast<nvbench::int64_t>(scenario_id::SIBLING_RICH),
                   static_cast<nvbench::int64_t>(scenario_id::NESTED_DENSE),
                   static_cast<nvbench::int64_t>(scenario_id::PARTITIONED_CAP_2R),
                   static_cast<nvbench::int64_t>(scenario_id::PARTITIONED_CAP_3R),
                   static_cast<nvbench::int64_t>(scenario_id::SINGLE_ROOT_768),
                   static_cast<nvbench::int64_t>(scenario_id::SIG_COLLIDE_2R),
                   static_cast<nvbench::int64_t>(scenario_id::ESCAPED_KEYS_256),
                   static_cast<nvbench::int64_t>(scenario_id::MOSTLY_NULL_WIDE)})
  .add_int64_axis("member_count", {0, 50, 150, 169, 340, 600})
  .add_int64_axis("nested_dense_deep", {0, 1})
  .add_int64_axis("size_bytes", {10 * 1'024 * 1'024, 100 * 1'024 * 1'024})
  .add_int64_axis("num_paths", {1, 8, 15, 16, 32, 33, 50, 64, 124, 135, 150, 256, 512, 768})
  .add_int64_axis("seed", {1, 2})
  .add_int64_axis("memory_budget_bytes", {-1, 4LL * 1'024 * 1'024 * 1'024})
  // -1 uses the scratch budget (one batch if nonpositive); 123 forces 123-path batches.
  // At 135 paths, the split may change routing; this is not a route-identical A/B.
  .add_int64_axis("parallel_override", {-1, 123});

void BM_get_json_object_last_non_null(nvbench::state& state)
{
  auto const size_bytes = static_cast<std::size_t>(state.get_int64("size_bytes"));
  auto const num_paths  = static_cast<std::size_t>(state.get_int64("num_paths"));
  auto const seed       = static_cast<uint64_t>(state.get_int64("seed"));
  auto const budget     = state.get_int64("memory_budget_bytes");

  // LAST_NON_NULL accepts only single-segment NAMED paths; select top-level NESTED_135 fields.
  multi_paths top_level;
  top_level.reserve(num_paths);
  for (auto const& e : nested_table_135()) {
    if (!e.queried || e.segments.size() != 1) { continue; }
    top_level.push_back(
      path_list{path_tuple{instruction_t::NAMED, std::string(e.segments[0]), -1}});
    if (top_level.size() == num_paths) { break; }
  }
  CUDF_EXPECTS(top_level.size() == num_paths, "NESTED_135 top-level path count drifted");

  auto const num_rows  = std::max<std::size_t>(size_bytes / (10 * ki_b), 8);
  auto const row_bytes = std::max<std::size_t>(size_bytes / num_rows, 16);
  auto const input     = cudf_spark_jni::bench::get_or_generate_input(
    cudf_spark_jni::bench::make_input_cache_key(k_last_non_null_cache_scenario, size_bytes, seed),
    [&] {
      std::mt19937_64 rng{seed};
      auto rows = nested_build_rows(rng, nested_table_135(), num_rows, row_bytes, seed);
      return cudf::test::strings_column_wrapper(rows.begin(), rows.end()).release();
    });

  auto const input_bytes = cudf::strings_column_view{input}.chars_size(cudf::get_default_stream());

  state.set_cuda_stream(nvbench::make_cuda_stream_view(cudf::get_default_stream().get()));
  state.add_global_memory_reads<nvbench::int8_t>(input_bytes);
  state.add_element_count(num_rows, "rows");
  state.add_element_count(top_level.size(), "paths");
  state.exec(nvbench::exec_tag::sync, [&](nvbench::launch&) {
    [[maybe_unused]] auto const output = cudf_spark_jni::get_json_object_multiple_paths(
      cudf::strings_column_view{input},
      top_level,
      budget,
      -1,
      cudf_spark_jni::named_field_match_policy::LAST_NON_NULL);
  });
}

NVBENCH_BENCH(BM_get_json_object_last_non_null)
  .set_name("get_json_object_last_non_null")
  .add_int64_axis("size_bytes", {10 * 1'024 * 1'024, 100 * 1'024 * 1'024})
  .add_int64_axis("num_paths", {1, 8, 32})
  .add_int64_axis("seed", {1})
  .add_int64_axis("memory_budget_bytes", {-1});
