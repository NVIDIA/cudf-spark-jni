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

#include "definitions.hpp"

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/table_utilities.hpp>

#include <cudf/join/hash_join.hpp>
#include <cudf/selection.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/buffer>
#include <cuda/stream_ref>
#include <cuda_runtime_api.h>

#include <memory>
#include <vector>

// JNI-surface parity tests: the exact axis shapes JoinChainJni builds from Java-side
// buffers (identity / explicit-with-presence / strided seeds, and the one-axis fact view
// the probes receive) must drive the same chain results the cudf-level oracle tests
// already prove. The Java binding constructs those views and passes them through the JNI
// layer; these tests replay the identical native shapes against the same API.

namespace {

auto const test_stream = cudf::get_default_stream();

std::unique_ptr<cudf::selection> explicit_selection(
  std::vector<cudf::size_type> const& host_map,
  std::vector<cudf::size_type> const& absent_rows = {})
{
  auto map = cuda::device_buffer<cudf::size_type>(
    test_stream, cudf::get_current_device_resource_ref(), host_map.size(), cuda::no_init);
  JNI_CUDA_TRY(cudaMemcpyAsync(map.data(),
                               host_map.data(),
                               host_map.size() * sizeof(cudf::size_type),
                               cudaMemcpyDefault,
                               test_stream.get()));
  auto presence =
    cuda::device_buffer<cudf::bitmask_type>(test_stream, cudf::get_current_device_resource_ref());
  if (not absent_rows.empty()) {
    auto const num_rows = static_cast<cudf::size_type>(host_map.size());
    auto words = std::vector<cudf::bitmask_type>((num_rows + 31) / 32, ~cudf::bitmask_type{0});
    for (auto const row : absent_rows) {
      words[row / 32] &= ~(cudf::bitmask_type{1} << (row % 32));
    }
    presence = cuda::device_buffer<cudf::bitmask_type>(
      test_stream, cudf::get_current_device_resource_ref(), words.size(), cuda::no_init);
    JNI_CUDA_TRY(cudaMemcpyAsync(presence.data(),
                                 words.data(),
                                 words.size() * sizeof(cudf::bitmask_type),
                                 cudaMemcpyDefault,
                                 test_stream.get()));
  }
  JNI_CUDA_TRY(cudaStreamSynchronize(test_stream.get()));
  return std::make_unique<cudf::selection>(std::move(map), std::move(presence));
}

// The JNI one-axis fact view: axis 0 of a chain state, exactly what a probe consumes.
cudf::selection_view fact_view_of(cudf::join_chain const& chain)
{
  auto const full = chain.view();
  return cudf::selection_view{
    full.num_rows, std::span<cudf::row_map_view const>{full.maps.data(), 1}, {}};
}

class JoinChainJniSurfaceTest : public cudf::test::BaseFixture {};

}  // namespace

// The JNI seed path: JoinChain.create maps an identity seed to selection(num_rows) and an
// explicit seed to selection(map, presence). Both must seed chains whose LEFT_OUTER probe
// resolves to the same fact rows the Java tests assert through materialize.
TEST_F(JoinChainJniSurfaceTest, SeedShapesProbeParity)
{
  cudf::test::fixed_width_column_wrapper<int32_t> fact_col{{3, 1, 4}};
  cudf::test::fixed_width_column_wrapper<int32_t> dim_col{{1, 5}};
  auto const fact = cudf::table_view{{fact_col}};
  auto const dim  = cudf::table_view{{dim_col}};

  auto joiner = cudf::hash_join(dim, cudf::null_equality::EQUAL);

  // Identity seed (the JNI AXIS_IDENTITY shape: no map, no presence).
  auto identity_seed = std::make_unique<cudf::selection>(fact.num_rows());
  auto chain_from_identity =
    cudf::join_chain(identity_seed->view(), test_stream, cudf::get_current_device_resource_ref());
  auto left_link = joiner.left_join_selected(fact, fact_view_of(chain_from_identity));
  chain_from_identity.advance(cudf::chain_join_type::LEFT_OUTER,
                              std::move(left_link),
                              test_stream,
                              cudf::get_current_device_resource_ref());
  EXPECT_EQ(chain_from_identity.size(), 3);
  EXPECT_EQ(chain_from_identity.view().maps.size(), std::size_t{2});

  // Explicit seed with an absent row (the JNI AXIS_EXPLICIT shape: map + presence words).
  auto explicit_seed = explicit_selection({2, 0, 1}, {0});
  auto chain_from_explicit =
    cudf::join_chain(explicit_seed->view(), test_stream, cudf::get_current_device_resource_ref());
  auto absent_link = joiner.left_join_selected(fact, fact_view_of(chain_from_explicit));
  // The seed has 3 rows with position 0 absent, so the LEFT link emits only the present
  // positions {1,2} (2 output rows) and advance reindexes the fact axis through the seed
  // map: selection row 1 -> fact row 0, row 2 -> fact row 1.
  chain_from_explicit.advance(cudf::chain_join_type::LEFT_OUTER,
                              std::move(absent_link),
                              test_stream,
                              cudf::get_current_device_resource_ref());
  EXPECT_EQ(chain_from_explicit.size(), 2);
  auto const view = chain_from_explicit.view();
  ASSERT_EQ(view.maps.size(), std::size_t{2});
  auto fact_axis = [&] {
    auto const& axis = view.maps[0];
    EXPECT_EQ(axis.kind, cudf::row_map_kind::EXPLICIT);
    auto host = std::vector<cudf::size_type>(axis.map.size());
    JNI_CUDA_TRY(cudaMemcpyAsync(host.data(),
                                 axis.map.data(),
                                 host.size() * sizeof(cudf::size_type),
                                 cudaMemcpyDefault,
                                 test_stream.get()));
    JNI_CUDA_TRY(cudaStreamSynchronize(test_stream.get()));
    return host;
  }();
  // The composed fact axis resolves through the seed ({2,0,1}, position 0 absent): the
  // surviving selection rows {1,2} are fact rows {0,1} — NOT the raw selection rows and
  // NOT an identity over the compacted output (the identity corruption this pins).
  EXPECT_EQ(fact_axis, (std::vector<cudf::size_type>{0, 1}));
  // Dim axis: fact rows {0,1} hold values {3,1}; value 3 misses dim {1,5}, value 1 hits
  // build row 0 -> presence bits {false, true}.
  auto dim_bits = [&] {
    auto const& axis = view.maps[1];
    EXPECT_EQ(axis.kind, cudf::row_map_kind::EXPLICIT);
    EXPECT_EQ(axis.presence.size(), std::size_t{1});
    auto host = std::vector<cudf::bitmask_type>(axis.presence.size());
    JNI_CUDA_TRY(cudaMemcpyAsync(host.data(),
                                 axis.presence.data(),
                                 host.size() * sizeof(cudf::bitmask_type),
                                 cudaMemcpyDefault,
                                 test_stream.get()));
    JNI_CUDA_TRY(cudaStreamSynchronize(test_stream.get()));
    return host;
  }();
  EXPECT_EQ(dim_bits[0] & cudf::bitmask_type{1}, cudf::bitmask_type{0});
  EXPECT_EQ((dim_bits[0] >> 1) & cudf::bitmask_type{1}, cudf::bitmask_type{1});
}

// The JNI advance path: a probe output produced against the one-axis fact view must advance
// cleanly, and the finalized RIGHT_OUTER state must reject a further advance with
// logic_error (surfacing as CudfException through the JNI boundary).
TEST_F(JoinChainJniSurfaceTest, AdvanceAndFinalizedRejection)
{
  cudf::test::fixed_width_column_wrapper<int32_t> fact_col{{3, 1, 4}};
  cudf::test::fixed_width_column_wrapper<int32_t> dim_col{{1, 5, 7, 9}};
  auto const fact = cudf::table_view{{fact_col}};
  auto const dim  = cudf::table_view{{dim_col}};

  auto joiner    = cudf::hash_join(dim, cudf::null_equality::EQUAL);
  auto selection = std::make_unique<cudf::selection>(fact.num_rows());

  auto chain = cudf::join_chain{};
  chain.advance(cudf::chain_join_type::RIGHT_OUTER,
                joiner.right_join_selected(fact, selection->view()),
                test_stream,
                cudf::get_current_device_resource_ref());
  EXPECT_EQ(chain.size(), 4);  // 1 matched + 3 unmatched builds

  auto late = joiner.left_join_selected(fact, fact_view_of(chain));
  EXPECT_THROW(chain.advance(cudf::chain_join_type::LEFT_OUTER,
                             std::move(late),
                             test_stream,
                             cudf::get_current_device_resource_ref()),
               cudf::logic_error);
  // The rejected link's buffers stay intact: dropping it must not double-free or crash.
}
