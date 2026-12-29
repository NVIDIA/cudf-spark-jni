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

#include "colpack/colpack_format.cuh"
#include "colpack/colpack_shuffle.hpp"

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/table_utilities.hpp>

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/mr/callback_memory_resource.hpp>

#include <cuda_runtime_api.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace spark_rapids_jni::colpack;
using namespace spark_rapids_jni::colpack::detail;

struct ColPackShuffleTest : public cudf::test::BaseFixture {};

cudf::table_view make_view(colpack_assemble_result const& res)
{
  std::vector<cudf::column_view> views;
  views.reserve(res.column_views.size());
  for (auto const& cv : res.column_views) {
    views.push_back(*cv);
  }
  return cudf::table_view{views};
}

std::vector<cudf::data_type> extract_wire_dtypes(cudf::table_view const& tv)
{
  std::vector<cudf::data_type> dtypes;
  dtypes.reserve(static_cast<size_t>(tv.num_columns()));
  for (cudf::size_type c = 0; c < tv.num_columns(); ++c) {
    auto dt = tv.column(c).type();
    if (dt.id() == cudf::type_id::DICTIONARY32) {
      dtypes.emplace_back(cudf::type_id::STRING);
    } else {
      dtypes.push_back(dt);
    }
  }
  return dtypes;
}

uint32_t read_be32(uint8_t const* p) noexcept
{
  return (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16) |
         (static_cast<uint32_t>(p[2]) << 8) | static_cast<uint32_t>(p[3]);
}

// Roundtrips through BOTH include_kudo_header=true (KCPK) and include_kudo_header=false (UCX),
// and verifies each individual partition against cudf::slice as well as reversed-order decoding.
void verify_roundtrip(cudf::table_view const& input,
                      cudf::table_view const& expected,
                      std::vector<cudf::size_type> const& splits)
{
  auto const stream     = cudf::get_default_stream();
  auto const mr         = cudf::get_current_device_resource_ref();
  auto const dtypes     = extract_wire_dtypes(input);
  size_t const n_parts  = splits.size() + 1u;
  size_t const kudo_hdr = kudo_header_size(static_cast<uint32_t>(input.num_columns()));

  // Path 1: KCPK Kudo-framed (MULTITHREADED)
  {
    auto enc = split_and_encode(input, splits, /*include_kudo_header=*/true, stream, mr);
    ASSERT_EQ(enc.offsets.size(), n_parts + 1u);
    std::vector<int64_t> h_offs(n_parts + 1u);
    CUDF_CUDA_TRY(cudaMemcpy(
      h_offs.data(), enc.offsets.data(), (n_parts + 1u) * sizeof(int64_t), cudaMemcpyDefault));
    std::vector<uint8_t> h_raw(static_cast<size_t>(h_offs.back()));
    if (!h_raw.empty()) {
      CUDF_CUDA_TRY(cudaMemcpy(h_raw.data(), enc.data->data(), h_raw.size(), cudaMemcpyDefault));
    }

    std::vector<int64_t> frame_offs(n_parts + 1u, 0);
    std::vector<uint8_t> staged;
    cudf::size_type prev_row = 0;
    for (size_t p = 0; p < n_parts; ++p) {
      cudf::size_type const end_row = (p < splits.size()) ? splits[p] : input.num_rows();
      cudf::size_type const p_rows  = end_row - prev_row;
      frame_offs[p]                 = static_cast<int64_t>(staged.size());
      size_t const plen             = static_cast<size_t>(h_offs[p + 1u] - h_offs[p]);
      if (p_rows == 0) {
        EXPECT_EQ(plen, 0u);
      } else {
        ASSERT_GT(plen, kudo_hdr);
        uint8_t const* hp = h_raw.data() + h_offs[p];
        EXPECT_EQ(read_be32(hp + 0), kKudoColPackMagic);
        EXPECT_EQ(read_be32(hp + 8), static_cast<uint32_t>(p_rows));
        EXPECT_EQ(read_be32(hp + 20), static_cast<uint32_t>(plen - kudo_hdr));
        EXPECT_EQ(read_be32(hp + 24), static_cast<uint32_t>(input.num_columns()));
        size_t const colpack_len = plen - kudo_hdr;
        size_t const start       = staged.size();
        size_t const aligned_len = static_cast<size_t>(align8(colpack_len));
        staged.resize(start + aligned_len, 0u);
        std::memcpy(staged.data() + start, hp + kudo_hdr, colpack_len);
      }
      prev_row = end_row;
    }
    frame_offs[n_parts] = static_cast<int64_t>(staged.size());

    rmm::device_buffer d_staged(std::max<size_t>(staged.size(), 8u), stream, mr);
    if (!staged.empty()) {
      CUDF_CUDA_TRY(cudaMemcpy(d_staged.data(), staged.data(), staged.size(), cudaMemcpyDefault));
    }
    auto dec = assemble_and_decode_from_device(staged.data(),
                                               staged.size(),
                                               static_cast<uint8_t const*>(d_staged.data()),
                                               d_staged.size(),
                                               frame_offs.data(),
                                               n_parts,
                                               dtypes,
                                               stream,
                                               mr);
    CUDF_TEST_EXPECT_TABLES_EQUAL(expected, make_view(dec));
  }

  // Path 2: Unframed device buffers (UCX) + per-partition slice equality + reversed-order decode
  {
    auto enc = split_and_encode(input, splits, /*include_kudo_header=*/false, stream, mr);
    ASSERT_EQ(enc.offsets.size(), n_parts + 1u);
    std::vector<int64_t> h_offs(n_parts + 1u);
    CUDF_CUDA_TRY(cudaMemcpy(
      h_offs.data(), enc.offsets.data(), (n_parts + 1u) * sizeof(int64_t), cudaMemcpyDefault));
    std::vector<rmm::device_buffer> part_bufs;
    std::vector<uint8_t const*> ptrs;
    std::vector<size_t> lens;
    std::vector<std::pair<cudf::size_type, cudf::size_type>> non_empty_ranges;
    cudf::size_type prev_row = 0;
    for (size_t p = 0; p < n_parts; ++p) {
      cudf::size_type const end_row = (p < splits.size()) ? splits[p] : input.num_rows();
      size_t const plen             = static_cast<size_t>(h_offs[p + 1u] - h_offs[p]);
      if (end_row == prev_row) {
        EXPECT_EQ(plen, 0u);
      } else {
        ASSERT_GT(plen, 0u);
        part_bufs.emplace_back(plen, stream, mr);
        CUDF_CUDA_TRY(cudaMemcpyAsync(part_bufs.back().data(),
                                      static_cast<uint8_t const*>(enc.data->data()) + h_offs[p],
                                      plen,
                                      cudaMemcpyDefault,
                                      stream.get()));
        ptrs.push_back(static_cast<uint8_t const*>(part_bufs.back().data()));
        lens.push_back(plen);
        non_empty_ranges.emplace_back(prev_row, end_row);
      }
      prev_row = end_row;
    }
    stream.sync();

    // Full decode
    auto dec = decode_device_buffers(ptrs, lens, dtypes, stream, mr);
    CUDF_TEST_EXPECT_TABLES_EQUAL(expected, make_view(dec));

    // Per-partition slice equivalence (catches off-by-one partition boundaries while allowing
    // null_count==0 slices to omit an all-valid null mask).
    for (size_t i = 0; i < ptrs.size(); ++i) {
      auto part_dec = decode_device_buffers({ptrs[i]}, {lens[i]}, dtypes, stream, mr);
      auto exp_slice =
        cudf::slice(expected, {non_empty_ranges[i].first, non_empty_ranges[i].second})[0];
      CUDF_TEST_EXPECT_TABLES_EQUIVALENT(exp_slice, make_view(part_dec));
    }

    // Reversed-order decode across non-empty partitions
    if (ptrs.size() >= 2u) {
      std::vector<uint8_t const*> rev_ptrs(ptrs.rbegin(), ptrs.rend());
      std::vector<size_t> rev_lens(lens.rbegin(), lens.rend());
      auto rev_dec = decode_device_buffers(rev_ptrs, rev_lens, dtypes, stream, mr);
      std::vector<cudf::table_view> exp_views;
      for (auto it = non_empty_ranges.rbegin(); it != non_empty_ranges.rend(); ++it) {
        exp_views.push_back(cudf::slice(expected, {it->first, it->second})[0]);
      }
      auto rev_exp = cudf::concatenate(exp_views, stream, mr);
      CUDF_TEST_EXPECT_TABLES_EQUAL(rev_exp->view(), make_view(rev_dec));
    }
  }
}

rmm::mr::callback_memory_resource make_poisoning_mr(rmm::device_async_resource_ref upstream)
{
  return rmm::mr::callback_memory_resource(
    [upstream](cuda::stream_ref s, std::size_t bytes, std::size_t align, void*) mutable -> void* {
      void* ptr = upstream.allocate(s, bytes, align);
      if (bytes > 0u) { CUDF_CUDA_TRY(cudaMemsetAsync(ptr, 0xA5, bytes, s.get())); }
      return ptr;
    },
    [upstream](cuda::stream_ref s, void* ptr, std::size_t bytes, std::size_t align, void*) mutable {
      upstream.deallocate(s, ptr, bytes, align);
    });
}

TEST_F(ColPackShuffleTest, AllFixedWidthTypesAndNulls)
{
  constexpr int N = 2000;
  std::vector<int8_t> i8(N);
  std::vector<uint8_t> u8(N);
  std::vector<bool> b8(N);
  std::vector<int16_t> i16(N);
  std::vector<uint16_t> u16(N);
  std::vector<int32_t> i32(N);
  std::vector<uint32_t> u32(N);
  std::vector<int64_t> i64(N);
  std::vector<uint64_t> u64(N);
  std::vector<float> f32_alp(N);
  std::vector<double> f64_alp(N);
  std::vector<int32_t> dec32(N);
  std::vector<int64_t> dec64(N);
  std::vector<__int128_t> dec128(N);
  std::vector<bool> valids(N);

  for (int i = 0; i < N; ++i) {
    i8[i]      = static_cast<int8_t>((i % 100) - 50);
    u8[i]      = static_cast<uint8_t>(i % 250);
    b8[i]      = (i % 3) == 0;
    i16[i]     = static_cast<int16_t>((i * 7) % 10000 - 5000);
    u16[i]     = static_cast<uint16_t>((i * 13) % 60000);
    i32[i]     = 100000 + (i % 500);
    u32[i]     = 3000000000u + static_cast<uint32_t>(i % 1000);
    i64[i]     = 1000000000000LL + (i % 4096);
    u64[i]     = 18000000000000000000ULL + static_cast<uint64_t>(i);
    f32_alp[i] = static_cast<float>((i % 500) * 0.25);
    f64_alp[i] = static_cast<double>((i % 1000) * 0.01);
    dec32[i]   = i * 10 - 5000;
    dec64[i]   = static_cast<int64_t>(i) * 100LL - 50000LL;
    dec128[i]  = static_cast<__int128_t>(i) * 1000 - 500000;
    valids[i]  = (i % 7) != 0;
  }

  cudf::test::fixed_width_column_wrapper<int8_t> c_i8(i8.begin(), i8.end(), valids.begin());
  cudf::test::fixed_width_column_wrapper<uint8_t> c_u8(u8.begin(), u8.end());
  cudf::test::fixed_width_column_wrapper<bool> c_b8(b8.begin(), b8.end(), valids.begin());
  cudf::test::fixed_width_column_wrapper<int16_t> c_i16(i16.begin(), i16.end(), valids.begin());
  cudf::test::fixed_width_column_wrapper<uint16_t> c_u16(u16.begin(), u16.end());
  cudf::test::fixed_width_column_wrapper<int32_t> c_i32(i32.begin(), i32.end(), valids.begin());
  cudf::test::fixed_width_column_wrapper<uint32_t> c_u32(u32.begin(), u32.end(), valids.begin());
  cudf::test::fixed_width_column_wrapper<int64_t> c_i64(i64.begin(), i64.end(), valids.begin());
  cudf::test::fixed_width_column_wrapper<uint64_t> c_u64(u64.begin(), u64.end(), valids.begin());
  cudf::test::fixed_width_column_wrapper<float> c_f32(f32_alp.begin(), f32_alp.end());
  cudf::test::fixed_width_column_wrapper<double> c_f64(f64_alp.begin(), f64_alp.end());
  cudf::test::fixed_width_column_wrapper<cudf::timestamp_D, int32_t> c_tsd(i32.begin(), i32.end());
  cudf::test::fixed_width_column_wrapper<cudf::timestamp_us, int64_t> c_tsus(
    i64.begin(), i64.end(), valids.begin());
  cudf::test::fixed_width_column_wrapper<cudf::duration_us, int64_t> c_durus(
    i64.begin(), i64.end(), valids.begin());
  cudf::test::fixed_width_column_wrapper<cudf::duration_D, int32_t> c_durd(i32.begin(), i32.end());
  cudf::test::fixed_point_column_wrapper<int32_t> c_d32(
    dec32.begin(), dec32.end(), valids.begin(), numeric::scale_type{-2});
  cudf::test::fixed_point_column_wrapper<int64_t> c_d64(
    dec64.begin(), dec64.end(), valids.begin(), numeric::scale_type{-2});
  cudf::test::fixed_point_column_wrapper<__int128_t> c_d128(
    dec128.begin(), dec128.end(), valids.begin(), numeric::scale_type{-4});

  cudf::table_view tv({c_i8,
                       c_u8,
                       c_b8,
                       c_i16,
                       c_u16,
                       c_i32,
                       c_u32,
                       c_i64,
                       c_u64,
                       c_f32,
                       c_f64,
                       c_tsd,
                       c_tsus,
                       c_durus,
                       c_durd,
                       c_d32,
                       c_d64,
                       c_d128});
  EXPECT_TRUE(is_table_supported(tv));
  verify_roundtrip(tv, tv, {0, 257, 257, 1024, 1999, 2000});
}

TEST_F(ColPackShuffleTest, Int64ExtremeRangeNoOverflowAndAllNullBlocks)
{
  constexpr int N = 768;
  std::vector<int64_t> vals(N, 0);
  std::vector<bool> valids(N, true);

  vals[0]   = std::numeric_limits<int64_t>::min();
  vals[1]   = std::numeric_limits<int64_t>::max();
  vals[2]   = -1;
  vals[3]   = 0;
  vals[4]   = 1;
  vals[255] = std::numeric_limits<int64_t>::max() - 7;

  for (int i = 256; i < 512; ++i) {
    vals[i]   = 12345;
    valids[i] = false;
  }
  for (int i = 512; i < 768; ++i) {
    vals[i] = std::numeric_limits<int64_t>::min();
  }

  cudf::test::fixed_width_column_wrapper<int64_t> col(vals.begin(), vals.end(), valids.begin());
  cudf::table_view tv({col});
  verify_roundtrip(tv, tv, {256, 512});
}

TEST_F(ColPackShuffleTest, FloatUnsampledNegZeroAndNullableAnsEncoding)
{
  // 16384 doubles = 128 KiB (> kMinLz4TotalBytes = 64 KiB) so nullable sparse doubles hit LZ4,
  // and dense ALP column puts -0.0 at row 1 (skipped by stride=8 probe!) to exercise full-pass
  // verification fallback to RAW_FIXED.
  constexpr int N = 16384;
  std::vector<double> alp_unsampled_negzero(N);
  std::vector<double> alp_clean(N);
  std::vector<double> sparse_nullable(N, 0.0);
  std::vector<bool> sparse_valid(N, false);

  for (int i = 0; i < N; ++i) {
    alp_unsampled_negzero[i] = static_cast<double>(i % 97) * 0.25;
    alp_clean[i]             = static_cast<double>(i % 97) * 0.25;
    if (i % 10 == 0) {
      sparse_nullable[i] = static_cast<double>(i % 64) * 0.125;
      sparse_valid[i]    = true;
    }
  }
  alp_unsampled_negzero[1] = -0.0;  // Unsampled by odd stride=7 probe!

  cudf::test::fixed_width_column_wrapper<double> c_negz(alp_unsampled_negzero.begin(),
                                                        alp_unsampled_negzero.end());
  cudf::test::fixed_width_column_wrapper<double> c_alp(alp_clean.begin(), alp_clean.end());
  cudf::test::fixed_width_column_wrapper<double> c_sparse(
    sparse_nullable.begin(), sparse_nullable.end(), sparse_valid.begin());

  cudf::table_view tv({c_negz, c_alp, c_sparse});
  verify_roundtrip(tv, tv, {4096, 8192, 12288});

  // Assert exact encodings chosen in wire header AND bit-exact -0.0 sign bit preservation.
  auto enc = split_and_encode(tv, {4096, 8192, 12288}, false);
  std::vector<int64_t> h_offs(5);
  CUDF_CUDA_TRY(
    cudaMemcpy(h_offs.data(), enc.offsets.data(), 5 * sizeof(int64_t), cudaMemcpyDefault));
  std::vector<uint8_t> h_frame0(static_cast<size_t>(h_offs[1]));
  CUDF_CUDA_TRY(cudaMemcpy(h_frame0.data(), enc.data->data(), h_frame0.size(), cudaMemcpyDefault));
  auto const* metas = reinterpret_cast<ShufColMeta const*>(h_frame0.data() + sizeof(ColPackHeader));
  EXPECT_EQ(metas[0].encoding, static_cast<uint8_t>(ShufEnc::RAW_FIXED));
  EXPECT_EQ(metas[1].encoding, static_cast<uint8_t>(ShufEnc::FLOAT_ALP));
  EXPECT_EQ(metas[2].encoding, static_cast<uint8_t>(ShufEnc::NVCOMP_ANS));

  auto dec     = decode_device_buffers({static_cast<uint8_t const*>(enc.data->data())},
                                       {static_cast<size_t>(h_offs[1])},
                                   extract_wire_dtypes(tv));
  double h_val = 0.0;
  CUDF_CUDA_TRY(
    cudaMemcpy(&h_val, dec.column_views[0]->data<double>() + 1, sizeof(double), cudaMemcpyDefault));
  EXPECT_TRUE(h_val == 0.0 && std::signbit(h_val));
}

TEST_F(ColPackShuffleTest, StringDictAnsAndNonEmptyNullPhysicalPreservation)
{
  constexpr int N = 4096;
  std::vector<std::string> low_card(N);
  std::vector<std::string> high_card(N);
  std::vector<std::string> empty_strs(N, "");
  std::vector<bool> low_valid(N);
  std::vector<bool> high_valid(N);

  for (int i = 0; i < N; ++i) {
    low_card[i]   = "BRAND_" + std::to_string(i % 17);
    low_valid[i]  = (i % 5) != 0;
    high_card[i]  = "order_comment_repeated_prefix_payload_" + std::to_string(i) + "_tail";
    high_valid[i] = (i % 3) != 0;
  }

  cudf::test::strings_column_wrapper c_low(low_card.begin(), low_card.end(), low_valid.begin());
  cudf::test::strings_column_wrapper c_high_clean(
    high_card.begin(), high_card.end(), high_valid.begin());
  cudf::test::strings_column_wrapper c_empty(empty_strs.begin(), empty_strs.end());

  cudf::table_view input({c_low, c_high_clean, c_empty});
  verify_roundtrip(input, input, {13, 1021, 2777});

  // Attach a null mask onto non-null compressible strings WITHOUT stripping underlying chars,
  // assert STRING_LZ4 was selected, and directly observe physical null-row offset delta & adjacent
  // valid row BEFORE purge_nonempty_nulls.
  cudf::test::strings_column_wrapper c_high_raw(high_card.begin(), high_card.end());
  auto c_dirty       = std::make_unique<cudf::column>(c_high_raw);
  auto [nmask, ncnt] = cudf::test::detail::make_null_mask(high_valid.begin(), high_valid.end());
  c_dirty->set_null_mask(std::move(nmask), ncnt);
  cudf::table_view dirty_tv({c_dirty->view()});

  auto enc = split_and_encode(dirty_tv, {13, 1021, 2777}, false);
  std::vector<int64_t> h_offs(5);
  CUDF_CUDA_TRY(
    cudaMemcpy(h_offs.data(), enc.offsets.data(), 5 * sizeof(int64_t), cudaMemcpyDefault));

  // Verify partition 1 (rows 13..1021) actually used STRING_LZ4
  std::vector<uint8_t> h_p1(static_cast<size_t>(h_offs[2] - h_offs[1]));
  CUDF_CUDA_TRY(cudaMemcpy(h_p1.data(),
                           static_cast<uint8_t const*>(enc.data->data()) + h_offs[1],
                           h_p1.size(),
                           cudaMemcpyDefault));
  auto const* m1 = reinterpret_cast<ShufColMeta const*>(h_p1.data() + sizeof(ColPackHeader));
  EXPECT_EQ(m1[0].encoding, static_cast<uint8_t>(ShufEnc::STRING_ANS));

  std::vector<uint8_t const*> ptrs;
  std::vector<size_t> lens;
  for (int p = 0; p < 4; ++p) {
    ptrs.push_back(static_cast<uint8_t const*>(enc.data->data()) + h_offs[p]);
    lens.push_back(static_cast<size_t>(h_offs[p + 1] - h_offs[p]));
  }
  auto dec = decode_device_buffers(ptrs, lens, {cudf::data_type{cudf::type_id::STRING}});

  // Directly inspect row 15 (null in partition 1) and row 16 (valid) BEFORE purge_nonempty_nulls.
  cudf::strings_column_view const dscv(*dec.column_views[0]);
  std::vector<int32_t> check_offs(3, 0);
  CUDF_CUDA_TRY(cudaMemcpy(check_offs.data(),
                           dscv.offsets().data<int32_t>() + 15,
                           3 * sizeof(int32_t),
                           cudaMemcpyDefault));
  EXPECT_EQ(static_cast<size_t>(check_offs[1] - check_offs[0]), high_card[15].size());
  EXPECT_EQ(static_cast<size_t>(check_offs[2] - check_offs[1]), high_card[16].size());
  std::string row16(high_card[16].size(), '\0');
  CUDF_CUDA_TRY(cudaMemcpy(row16.data(),
                           dscv.chars_begin(cudf::get_default_stream()) + check_offs[1],
                           row16.size(),
                           cudaMemcpyDefault));
  EXPECT_EQ(row16, high_card[16]);

  auto sanitized = cudf::purge_nonempty_nulls(*dec.column_views[0]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(c_high_clean, sanitized->view());
}

TEST_F(ColPackShuffleTest, ZeroFilledPaddingAndNoUninitializedLeak)
{
  // Pre-fill every output buffer allocation with 0xA5 and encode a 1-row nullable partition
  // with an odd 3-byte RAW_STRING payload so both payload alignment gaps and bitmask padding
  // are exercised.
  auto poison_mr = make_poisoning_mr(cudf::get_current_device_resource_ref());
  cudf::test::fixed_width_column_wrapper<int8_t> c_i8({7, 9}, {true, false});
  cudf::test::strings_column_wrapper c_str({"abc", "xy"}, {true, false});
  cudf::table_view tv({c_i8, c_str});

  auto enc = split_and_encode(tv, {1}, false, cudf::get_default_stream(), poison_mr);
  std::vector<int64_t> h_offs(3);
  CUDF_CUDA_TRY(
    cudaMemcpy(h_offs.data(), enc.offsets.data(), 3 * sizeof(int64_t), cudaMemcpyDefault));
  std::vector<uint8_t> h_buf(static_cast<size_t>(h_offs[2]));
  CUDF_CUDA_TRY(cudaMemcpy(h_buf.data(), enc.data->data(), h_buf.size(), cudaMemcpyDefault));

  // Verify padding gaps in partition 0 (between c_i8 payload & null mask, and c_str payload & null
  // mask) are zero-filled and never retain 0xA5.
  auto const* metas = reinterpret_cast<ShufColMeta const*>(h_buf.data() + sizeof(ColPackHeader));
  for (int c = 0; c < 2; ++c) {
    size_t const pay_end     = static_cast<size_t>(metas[c].payload_offset + metas[c].payload_size);
    size_t const pay_aligned = static_cast<size_t>(align8(pay_end));
    for (size_t i = pay_end; i < pay_aligned; ++i) {
      EXPECT_EQ(h_buf[i], 0u);
    }
    size_t const mask_end     = static_cast<size_t>(metas[c].null_offset + metas[c].null_size);
    size_t const mask_aligned = static_cast<size_t>(align8(mask_end));
    for (size_t i = mask_end; i < mask_aligned; ++i) {
      EXPECT_EQ(h_buf[i], 0u);
    }
  }
}

TEST_F(ColPackShuffleTest, SkewedPartitionsAndSlicedInput)
{
  constexpr int N = 20000;
  std::vector<__int128_t> dec128(N);
  std::vector<std::string> strs(N);
  for (int i = 0; i < N; ++i) {
    dec128[i] = static_cast<__int128_t>(i % 1000) * 100;
    strs[i]   = "skew_compressible_text_segment_number_" + std::to_string(i);
  }
  cudf::test::fixed_point_column_wrapper<__int128_t> c_d128(
    dec128.begin(), dec128.end(), numeric::scale_type{-2});
  cudf::test::strings_column_wrapper c_str(strs.begin(), strs.end());
  cudf::table_view full({c_d128, c_str});

  auto sliced  = cudf::slice(full, {73, N})[0];
  int const sn = sliced.num_rows();
  std::vector<cudf::size_type> splits;
  splits.reserve(199);
  int cur = sn - 199 * 8;
  splits.push_back(cur);
  for (int p = 1; p < 199; ++p) {
    cur += 8;
    splits.push_back(cur);
  }
  verify_roundtrip(sliced, sliced, splits);
}

TEST_F(ColPackShuffleTest, DictionaryInputRejected)
{
  cudf::test::fixed_width_column_wrapper<int32_t> ints({1, 2, 1, 3, 2});
  auto int_dict = cudf::dictionary::encode(ints);
  EXPECT_FALSE(is_column_supported(int_dict->view()));
  EXPECT_FALSE(is_table_supported(cudf::table_view({int_dict->view()})));
  EXPECT_THROW(split_and_encode(cudf::table_view({int_dict->view()}), {}, false),
               cudf::logic_error);

  cudf::test::strings_column_wrapper strs({"a", "b", "a"});
  auto str_dict = cudf::dictionary::encode(strs);
  EXPECT_FALSE(is_column_supported(str_dict->view()));
  EXPECT_THROW(split_and_encode(cudf::table_view({str_dict->view()}), {}, false),
               cudf::logic_error);
}

TEST_F(ColPackShuffleTest, MalformedFramesSingleFieldMutationsRejected)
{
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();

  auto decode_mutated = [&](std::vector<uint8_t> const& frame,
                            std::vector<cudf::data_type> const& dtypes,
                            size_t host_len_override = SIZE_MAX) {
    rmm::device_buffer d_buf(frame.data(), frame.size(), stream, mr);
    int64_t offs[2]   = {0, static_cast<int64_t>(frame.size())};
    size_t const hlen = (host_len_override == SIZE_MAX) ? frame.size() : host_len_override;
    return assemble_and_decode_from_device(frame.data(),
                                           hlen,
                                           static_cast<uint8_t const*>(d_buf.data()),
                                           d_buf.size(),
                                           offs,
                                           1u,
                                           dtypes,
                                           stream,
                                           mr);
  };

  // 1. Wrong target type (UINT64 decoded as DECIMAL128) & wrong decimal scale
  {
    cudf::test::fixed_width_column_wrapper<uint64_t> c_u64({1, 2, 3, 4});
    cudf::test::fixed_point_column_wrapper<int32_t> c_d32({10, 20, 30, 40},
                                                          numeric::scale_type{-2});
    cudf::table_view tv({c_u64, c_d32});
    auto enc = split_and_encode(tv, {}, false, stream, mr);
    int64_t h_offs[2];
    CUDF_CUDA_TRY(cudaMemcpy(h_offs, enc.offsets.data(), sizeof(h_offs), cudaMemcpyDefault));
    std::vector<uint8_t> frame(static_cast<size_t>(h_offs[1]));
    CUDF_CUDA_TRY(cudaMemcpy(frame.data(), enc.data->data(), frame.size(), cudaMemcpyDefault));

    EXPECT_THROW(decode_mutated(frame,
                                {cudf::data_type{cudf::type_id::DECIMAL128, -2},
                                 cudf::data_type{cudf::type_id::DECIMAL32, -2}}),
                 cudf::logic_error);
    EXPECT_THROW(decode_mutated(frame,
                                {cudf::data_type{cudf::type_id::UINT64},
                                 cudf::data_type{cudf::type_id::DECIMAL32, -4}}),
                 cudf::logic_error);
    // Shorter host mirror buffer must be rejected before reading host memory
    EXPECT_THROW(decode_mutated(frame, extract_wire_dtypes(tv), frame.size() - 4u),
                 cudf::logic_error);
  }

  // 2. Short null mask rejected
  {
    cudf::test::fixed_width_column_wrapper<int32_t> c_i32({1, 2, 3, 4}, {true, false, true, true});
    auto enc = split_and_encode(cudf::table_view({c_i32}), {}, false, stream, mr);
    int64_t h_offs[2];
    CUDF_CUDA_TRY(cudaMemcpy(h_offs, enc.offsets.data(), sizeof(h_offs), cudaMemcpyDefault));
    std::vector<uint8_t> frame(static_cast<size_t>(h_offs[1]));
    CUDF_CUDA_TRY(cudaMemcpy(frame.data(), enc.data->data(), frame.size(), cudaMemcpyDefault));

    auto* meta      = reinterpret_cast<ShufColMeta*>(frame.data() + sizeof(ColPackHeader));
    meta->null_size = 2u;  // Too short for 4 rows (needs >= 4 bytes)
    EXPECT_THROW(decode_mutated(frame, {cudf::data_type{cudf::type_id::INT32}}), cudf::logic_error);
  }

  // 3. Non-monotonic RAW_STRING offsets [0, 128, 2] wrap-around OOB write attack rejected
  {
    cudf::test::strings_column_wrapper c_str({"ab", "cd"});
    auto enc = split_and_encode(cudf::table_view({c_str}), {}, false, stream, mr);
    int64_t h_offs[2];
    CUDF_CUDA_TRY(cudaMemcpy(h_offs, enc.offsets.data(), sizeof(h_offs), cudaMemcpyDefault));
    std::vector<uint8_t> frame(static_cast<size_t>(h_offs[1]));
    CUDF_CUDA_TRY(cudaMemcpy(frame.data(), enc.data->data(), frame.size(), cudaMemcpyDefault));

    auto const* meta = reinterpret_cast<ShufColMeta const*>(frame.data() + sizeof(ColPackHeader));
    auto* s_offs     = reinterpret_cast<int32_t*>(frame.data() + meta->payload_offset);
    s_offs[0]        = 0;
    s_offs[1]        = 128;
    s_offs[2]        = 2;
    EXPECT_THROW(decode_mutated(frame, {cudf::data_type{cudf::type_id::STRING}}),
                 cudf::logic_error);
  }

  // 4. Out-of-range FOR bit width (bw = 65) rejected on device
  {
    std::vector<int64_t> vals(512);
    for (int i = 0; i < 512; ++i) {
      vals[i] = 1000 + (i % 16);
    }
    cudf::test::fixed_width_column_wrapper<int64_t> c_i64(vals.begin(), vals.end());
    auto enc = split_and_encode(cudf::table_view({c_i64}), {}, false, stream, mr);
    int64_t h_offs[2];
    CUDF_CUDA_TRY(cudaMemcpy(h_offs, enc.offsets.data(), sizeof(h_offs), cudaMemcpyDefault));
    std::vector<uint8_t> frame(static_cast<size_t>(h_offs[1]));
    CUDF_CUDA_TRY(cudaMemcpy(frame.data(), enc.data->data(), frame.size(), cudaMemcpyDefault));

    auto const* meta = reinterpret_cast<ShufColMeta const*>(frame.data() + sizeof(ColPackHeader));
    ASSERT_EQ(meta->encoding, static_cast<uint8_t>(ShufEnc::FOR_BITPACK));
    For256Layout const fl                   = For256Layout::compute(2u);
    frame[meta->payload_offset + fl.off_bw] = 65u;
    EXPECT_THROW(decode_mutated(frame, {cudf::data_type{cudf::type_id::INT64}}), cudf::logic_error);
  }

  // 5. Out-of-range dictionary code (cid >= dict_size) rejected on device
  {
    std::vector<std::string> strs(512);
    for (int i = 0; i < 512; ++i) {
      strs[i] = "KEY_" + std::to_string(i % 4);
    }
    cudf::test::strings_column_wrapper c_str(strs.begin(), strs.end());
    auto enc = split_and_encode(cudf::table_view({c_str}), {}, false, stream, mr);
    int64_t h_offs[2];
    CUDF_CUDA_TRY(cudaMemcpy(h_offs, enc.offsets.data(), sizeof(h_offs), cudaMemcpyDefault));
    std::vector<uint8_t> frame(static_cast<size_t>(h_offs[1]));
    CUDF_CUDA_TRY(cudaMemcpy(frame.data(), enc.data->data(), frame.size(), cudaMemcpyDefault));

    auto const* meta = reinterpret_cast<ShufColMeta const*>(frame.data() + sizeof(ColPackHeader));
    ASSERT_EQ(meta->encoding, static_cast<uint8_t>(ShufEnc::DICT_BITPACK));
    auto const* dh =
      reinterpret_cast<DictPayloadHeader const*>(frame.data() + meta->payload_offset);
    auto* block0_min =
      reinterpret_cast<int64_t*>(frame.data() + meta->payload_offset + dh->codes_offset);
    *block0_min = static_cast<int64_t>(dh->dict_size + 5u);
    EXPECT_THROW(decode_mutated(frame, {cudf::data_type{cudf::type_id::STRING}}),
                 cudf::logic_error);
  }

  // 6. Truncated UCX frame followed by valid frame must be rejected (no staging padding bleed!)
  {
    cudf::test::fixed_width_column_wrapper<int32_t> c_i32({1, 2, 3, 4});
    auto enc = split_and_encode(cudf::table_view({c_i32}), {}, false, stream, mr);
    int64_t h_offs[2];
    CUDF_CUDA_TRY(cudaMemcpy(h_offs, enc.offsets.data(), sizeof(h_offs), cudaMemcpyDefault));
    size_t const full_len = static_cast<size_t>(h_offs[1]);
    rmm::device_buffer d_full(full_len, stream, mr);
    CUDF_CUDA_TRY(cudaMemcpy(d_full.data(), enc.data->data(), full_len, cudaMemcpyDefault));
    auto const* ptr = static_cast<uint8_t const*>(d_full.data());
    EXPECT_THROW(decode_device_buffers(
                   {ptr, ptr}, {full_len - 3u, full_len}, {cudf::data_type{cudf::type_id::INT32}}),
                 cudf::logic_error);
  }
}

TEST_F(ColPackShuffleTest, CoalescedStringOverflowThrowsStdOverflowError)
{
  // Two identical dictionary-encoded frames of 1,048,576 rows x 1 KiB constant string:
  // each frame is tiny (~18 KiB compressed) and decodes to 1 GiB, so coalescing 2 frames produces
  // 2,147,483,648 chars (> INT32_MAX) and must throw std::overflow_error (not cudf::logic_error).
  constexpr int N = 1 << 20;
  std::string const one_kib(1024u, 'A');
  cudf::string_scalar const scalar(one_kib);
  auto str_col = cudf::make_column_from_scalar(scalar, N);

  auto enc = split_and_encode(cudf::table_view({str_col->view()}), {}, false);
  int64_t h_offs[2];
  CUDF_CUDA_TRY(cudaMemcpy(h_offs, enc.offsets.data(), sizeof(h_offs), cudaMemcpyDefault));
  size_t const frame_len = static_cast<size_t>(h_offs[1]);
  EXPECT_LT(frame_len, 65536u);

  auto const* d_ptr = static_cast<uint8_t const*>(enc.data->data());
  EXPECT_THROW(decode_device_buffers(
                 {d_ptr, d_ptr}, {frame_len, frame_len}, {cudf::data_type{cudf::type_id::STRING}}),
               std::overflow_error);
}

TEST_F(ColPackShuffleTest, MultiChunkAnsRoundtripAndCorruptSubChunkRejected)
{
  // Single partition > 256 KiB exercises 64 KiB multi-chunk NVCOMP_LZ4 and STRING_LZ4 on both
  // KCPK (host-mirrored) and UCX (device-only) decode paths.
  constexpr int N = 20000;
  std::vector<__int128_t> dec128(N);
  std::vector<std::string> strs(N);
  for (int i = 0; i < N; ++i) {
    dec128[i] = static_cast<__int128_t>(i % 256) * 100;
    strs[i]   = "multi_chunk_lz4_compressible_payload_entry_" + std::to_string(i) + "_suffix";
  }
  cudf::test::fixed_point_column_wrapper<__int128_t> c_d128(
    dec128.begin(), dec128.end(), numeric::scale_type{-2});
  cudf::test::strings_column_wrapper c_str(strs.begin(), strs.end());
  cudf::table_view tv({c_d128, c_str});
  verify_roundtrip(tv, tv, {});

  // Mutate a sub-chunk length header in the >64 KiB DECIMAL128 partition and verify rejection.
  auto enc = split_and_encode(tv, {}, false);
  int64_t h_offs[2];
  CUDF_CUDA_TRY(cudaMemcpy(h_offs, enc.offsets.data(), sizeof(h_offs), cudaMemcpyDefault));
  std::vector<uint8_t> frame(static_cast<size_t>(h_offs[1]));
  CUDF_CUDA_TRY(cudaMemcpy(frame.data(), enc.data->data(), frame.size(), cudaMemcpyDefault));
  auto const* metas = reinterpret_cast<ShufColMeta const*>(frame.data() + sizeof(ColPackHeader));
  ASSERT_EQ(metas[0].encoding, static_cast<uint8_t>(ShufEnc::NVCOMP_ANS));
  ASSERT_EQ(metas[1].encoding, static_cast<uint8_t>(ShufEnc::STRING_ANS));
  auto* sub0_len = reinterpret_cast<uint32_t*>(frame.data() + metas[0].payload_offset);
  *sub0_len += 1u;  // Breaks sum(sub_lens) == payload_size - k * 4
  rmm::device_buffer d_bad(frame.data(), frame.size(), cudf::get_default_stream());
  EXPECT_THROW(
    decode_device_buffers(
      {static_cast<uint8_t const*>(d_bad.data())}, {d_bad.size()}, extract_wire_dtypes(tv)),
    cudf::logic_error);
}

TEST_F(ColPackShuffleTest, EmptyTableRoundtrip)
{
  cudf::test::fixed_width_column_wrapper<int32_t> empty_i32{};
  cudf::test::strings_column_wrapper empty_str{};
  cudf::table_view empty_tv({empty_i32, empty_str});
  verify_roundtrip(empty_tv, empty_tv, {0, 0});
}

}  // namespace
