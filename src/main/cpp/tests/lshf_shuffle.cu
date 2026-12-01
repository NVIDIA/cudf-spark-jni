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

#include "lshf_shuffle.hpp"

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/table_utilities.hpp>

#include <cudf/copying.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda_runtime_api.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace spark_rapids_jni::lshf;

struct LshfShuffleTest : public cudf::test::BaseFixture {};

cudf::table_view make_view(lshf_assemble_result const& res)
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

// Roundtrips through BOTH include_kudo_header=true (MULTITHREADED) and include_kudo_header=false
// (UCX)
void verify_roundtrip(cudf::table_view const& input,
                      cudf::table_view const& expected,
                      std::vector<cudf::size_type> const& splits)
{
  auto const stream     = cudf::get_default_stream();
  auto const mr         = cudf::get_current_device_resource_ref();
  auto const dtypes     = extract_wire_dtypes(input);
  size_t const n_parts  = splits.size() + 1u;
  size_t const kudo_hdr = 28u + ((static_cast<size_t>(input.num_columns()) + 7u) / 8u);

  // Path 1: Kudo-framed (MULTITHREADED)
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
    // Strip KudoTableHeader per non-empty partition and align each LSHF frame to 8 bytes
    std::vector<int64_t> frame_offs(n_parts + 1u, 0);
    std::vector<uint8_t> staged;
    for (size_t p = 0; p < n_parts; ++p) {
      frame_offs[p]     = static_cast<int64_t>(staged.size());
      size_t const plen = static_cast<size_t>(h_offs[p + 1u] - h_offs[p]);
      if (plen > kudo_hdr) {
        size_t const lshf_len    = plen - kudo_hdr;
        size_t const start       = staged.size();
        size_t const aligned_len = (lshf_len + 7u) & ~7u;
        staged.resize(start + aligned_len, 0u);
        std::memcpy(staged.data() + start, h_raw.data() + h_offs[p] + kudo_hdr, lshf_len);
      }
    }
    frame_offs[n_parts] = static_cast<int64_t>(staged.size());

    rmm::device_buffer d_staged(std::max<size_t>(staged.size(), 8u), stream, mr);
    if (!staged.empty()) {
      CUDF_CUDA_TRY(cudaMemcpy(d_staged.data(), staged.data(), staged.size(), cudaMemcpyDefault));
    }
    auto dec = assemble_and_decode_from_device(staged.data(),
                                               static_cast<uint8_t const*>(d_staged.data()),
                                               staged.size(),
                                               frame_offs.data(),
                                               n_parts,
                                               dtypes,
                                               stream,
                                               mr);
    CUDF_TEST_EXPECT_TABLES_EQUAL(expected, make_view(dec));
  }

  // Path 2: Unframed device buffers (UCX)
  {
    auto enc = split_and_encode(input, splits, /*include_kudo_header=*/false, stream, mr);
    ASSERT_EQ(enc.offsets.size(), n_parts + 1u);
    std::vector<int64_t> h_offs(n_parts + 1u);
    CUDF_CUDA_TRY(cudaMemcpy(
      h_offs.data(), enc.offsets.data(), (n_parts + 1u) * sizeof(int64_t), cudaMemcpyDefault));
    std::vector<rmm::device_buffer> part_bufs;
    std::vector<uint8_t const*> ptrs;
    std::vector<size_t> lens;
    for (size_t p = 0; p < n_parts; ++p) {
      size_t const plen = static_cast<size_t>(h_offs[p + 1u] - h_offs[p]);
      if (plen == 0u) { continue; }
      part_bufs.emplace_back(plen, stream, mr);
      CUDF_CUDA_TRY(cudaMemcpyAsync(part_bufs.back().data(),
                                    static_cast<uint8_t const*>(enc.data->data()) + h_offs[p],
                                    plen,
                                    cudaMemcpyDefault,
                                    stream.get()));
      ptrs.push_back(static_cast<uint8_t const*>(part_bufs.back().data()));
      lens.push_back(plen);
    }
    stream.sync();
    auto dec = decode_device_buffers(ptrs, lens, dtypes, stream, mr);
    CUDF_TEST_EXPECT_TABLES_EQUAL(expected, make_view(dec));
  }
}

TEST_F(LshfShuffleTest, AllFixedWidthTypesAndNulls)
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
  verify_roundtrip(tv, tv, {0, 257, 257, 1024, 1999, 2000});
}

TEST_F(LshfShuffleTest, Int64ExtremeRangeNoOverflowAndAllNullBlocks)
{
  constexpr int N = 768;  // 3 full 256-row blocks
  std::vector<int64_t> vals(N, 0);
  std::vector<bool> valids(N, true);

  // Block 0: spans full [INT64_MIN, INT64_MAX] range (bw = 64)
  vals[0]   = std::numeric_limits<int64_t>::min();
  vals[1]   = std::numeric_limits<int64_t>::max();
  vals[2]   = -1;
  vals[3]   = 0;
  vals[4]   = 1;
  vals[255] = std::numeric_limits<int64_t>::max() - 7;

  // Block 1: ALL NULL
  for (int i = 256; i < 512; ++i) {
    vals[i]   = 12345;
    valids[i] = false;
  }

  // Block 2: constant single value INT64_MIN (bw = 0)
  for (int i = 512; i < 768; ++i) {
    vals[i] = std::numeric_limits<int64_t>::min();
  }

  cudf::test::fixed_width_column_wrapper<int64_t> col(vals.begin(), vals.end(), valids.begin());
  cudf::table_view tv({col});
  verify_roundtrip(tv, tv, {256, 512});
}

TEST_F(LshfShuffleTest, FloatSpecialValuesBitExactAndNullableLz4)
{
  constexpr int N = 4096;
  std::vector<double> dense_special(N);
  std::vector<double> sparse_nullable(N, 0.0);
  std::vector<bool> sparse_valid(N, false);

  for (int i = 0; i < N; ++i) {
    dense_special[i] = static_cast<double>(i % 100) * 0.5;
    if (i % 10 == 0) {
      sparse_nullable[i] = static_cast<double>(i) * 0.125;
      sparse_valid[i]    = true;
    }
  }
  // Inject -0.0, NaN, +Inf, -Inf, subnormal into dense column -> must preserve exact bits!
  dense_special[5]  = -0.0;
  dense_special[10] = 0.0;
  dense_special[15] = std::numeric_limits<double>::infinity();
  dense_special[20] = -std::numeric_limits<double>::infinity();
  dense_special[25] = std::numeric_limits<double>::denorm_min();
  dense_special[30] = std::numeric_limits<double>::quiet_NaN();

  cudf::test::fixed_width_column_wrapper<double> c_dense(dense_special.begin(),
                                                         dense_special.end());
  cudf::test::fixed_width_column_wrapper<double> c_sparse(
    sparse_nullable.begin(), sparse_nullable.end(), sparse_valid.begin());
  cudf::table_view tv({c_dense, c_sparse});
  verify_roundtrip(tv, tv, {1024, 2048, 3072});

  // Explicitly verify -0.0 sign bit is preserved bit-for-bit
  auto enc = split_and_encode(tv, {1024, 2048, 3072}, false);
  std::vector<int64_t> h_offs(5);
  CUDF_CUDA_TRY(
    cudaMemcpy(h_offs.data(), enc.offsets.data(), 5 * sizeof(int64_t), cudaMemcpyDefault));
  std::vector<uint8_t const*> ptrs;
  std::vector<size_t> lens;
  for (int p = 0; p < 4; ++p) {
    ptrs.push_back(static_cast<uint8_t const*>(enc.data->data()) + h_offs[p]);
    lens.push_back(static_cast<size_t>(h_offs[p + 1] - h_offs[p]));
  }
  auto dec     = decode_device_buffers(ptrs, lens, extract_wire_dtypes(tv));
  double h_val = 0.0;
  CUDF_CUDA_TRY(
    cudaMemcpy(&h_val, dec.column_views[0]->data<double>() + 5, sizeof(double), cudaMemcpyDefault));
  EXPECT_TRUE(h_val == 0.0 && std::signbit(h_val));
}

TEST_F(LshfShuffleTest, StringDictLz4AndNullWithNonEmptyUnderlyingChars)
{
  // Build >= 100 KiB of high-cardinality compressible strings so STRING_LZ4 is triggered,
  // AND mark half of the rows NULL via set_null_mask WITHOUT stripping their underlying chars!
  constexpr int N = 4096;
  std::vector<std::string> low_card(N);
  std::vector<std::string> high_card(N);
  std::vector<std::string> empty_strs(N, "");
  std::vector<bool> low_valid(N);

  for (int i = 0; i < N; ++i) {
    low_card[i]  = "BRAND_" + std::to_string(i % 17);
    low_valid[i] = (i % 5) != 0;
    // Unique compressible string (~45B each -> ~180 KiB total -> triggers nvCOMP STRING_LZ4!)
    high_card[i] = "order_comment_repeated_prefix_payload_" + std::to_string(i) + "_tail";
  }

  cudf::test::strings_column_wrapper c_low(low_card.begin(), low_card.end(), low_valid.begin());
  std::vector<bool> high_valid(N);
  for (int i = 0; i < N; ++i) {
    high_valid[i] = (i % 3) != 0;
  }
  cudf::test::strings_column_wrapper c_high_clean(
    high_card.begin(), high_card.end(), high_valid.begin());
  cudf::test::strings_column_wrapper c_empty(empty_strs.begin(), empty_strs.end());

  // Also test DICTIONARY32 pass-through -> decoded as STRING
  auto c_dict = cudf::dictionary::encode(c_low);

  // Unaligned split boundaries (e.g. 13, 1021, 2777) test unaligned string char offsets in nvCOMP!
  cudf::table_view input({c_low, c_high_clean, c_empty, c_dict->view()});
  cudf::table_view expected({c_low, c_high_clean, c_empty, c_low});
  verify_roundtrip(input, expected, {13, 1021, 2777});

  // P0-1 torture test: attach a null mask onto a non-null compressible strings column WITHOUT
  // stripping underlying char bytes under null slots. Must NOT overflow out_ch or corrupt offsets!
  cudf::test::strings_column_wrapper c_high_raw(high_card.begin(), high_card.end());
  auto c_high_nonempty_nulls = std::make_unique<cudf::column>(c_high_raw);
  auto [nmask, ncnt] = cudf::test::detail::make_null_mask(high_valid.begin(), high_valid.end());
  c_high_nonempty_nulls->set_null_mask(std::move(nmask), ncnt);
  cudf::table_view dirty_tv({c_high_nonempty_nulls->view()});
  auto enc = split_and_encode(dirty_tv, {13, 1021, 2777}, false);
  std::vector<int64_t> h_offs(5);
  CUDF_CUDA_TRY(
    cudaMemcpy(h_offs.data(), enc.offsets.data(), 5 * sizeof(int64_t), cudaMemcpyDefault));
  std::vector<uint8_t const*> ptrs;
  std::vector<size_t> lens;
  for (int p = 0; p < 4; ++p) {
    ptrs.push_back(static_cast<uint8_t const*>(enc.data->data()) + h_offs[p]);
    lens.push_back(static_cast<size_t>(h_offs[p + 1] - h_offs[p]));
  }
  auto dec           = decode_device_buffers(ptrs, lens, {cudf::data_type{cudf::type_id::STRING}});
  auto sanitized_dec = cudf::purge_nonempty_nulls(*dec.column_views[0]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(c_high_clean, sanitized_dec->view());
}

TEST_F(LshfShuffleTest, SkewedPartitionsLz4AndSlicedInput)
{
  // 1 huge partition + 199 tiny partitions: verifies O(total_raw_b) LZ4 output allocation
  // (old bn * max_out_b would have tried allocating 200 * 4 MiB = 800 MiB!).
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

  // Also slice off the first 73 rows to test non-zero cv.offset()!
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

TEST_F(LshfShuffleTest, EmptyTableAndCorruptHeaderRejection)
{
  cudf::test::fixed_width_column_wrapper<int32_t> empty_i32{};
  cudf::test::strings_column_wrapper empty_str{};
  cudf::table_view empty_tv({empty_i32, empty_str});
  verify_roundtrip(empty_tv, empty_tv, {0, 0});

  // Corrupt magic must throw cleanly rather than segfaulting or reading invalid GPU memory
  std::vector<uint8_t> bad_frame(64, 0u);
  int64_t offs[2] = {0, 64};
  rmm::device_buffer d_bad(bad_frame.data(), bad_frame.size(), cudf::get_default_stream());
  std::vector<cudf::data_type> dtypes{cudf::data_type{cudf::type_id::INT32}};
  EXPECT_THROW(assemble_and_decode_from_device(bad_frame.data(),
                                               static_cast<uint8_t const*>(d_bad.data()),
                                               bad_frame.size(),
                                               offs,
                                               1u,
                                               dtypes),
               cudf::logic_error);
}

}  // namespace
