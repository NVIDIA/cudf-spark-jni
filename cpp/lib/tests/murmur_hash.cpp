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

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/iterator_utilities.hpp>
#include <cudf_test/memory_resource_utilities.hpp>

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/fixed_point/fixed_point.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/wrappers/timestamps.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/mr/callback_memory_resource.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <cudf_spark/murmur_hash.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <limits>
#include <semaphore>
#include <string>
#include <vector>

namespace {

int32_t positive_modulo(int32_t hash, int32_t partitions)
{
  auto const wide = static_cast<int64_t>(hash);
  return static_cast<int32_t>((wide % partitions + partitions) % partitions);
}

void expect_hash_and_pmod_parity(cudf::table_view input, uint32_t seed)
{
  auto const hashes      = cudf_spark_jni::murmur_hash3_32(input, seed);
  auto const host_hashes = cudf::test::to_host<int32_t>(*hashes).first;
  // Exercise both power-of-two (1, 64, 256) and non-power-of-two (100, 200, INT32_MAX) divisors
  for (auto const partitions : {1, 64, 100, 200, 256, std::numeric_limits<int32_t>::max()}) {
    SCOPED_TRACE(partitions);
    std::vector<int32_t> expected_values(host_hashes.size());
    std::transform(host_hashes.begin(), host_hashes.end(), expected_values.begin(), [&](auto h) {
      return positive_modulo(h, partitions);
    });
    cudf::test::fixed_width_column_wrapper<int32_t> expected(expected_values.begin(),
                                                             expected_values.end());
    auto const actual = cudf_spark_jni::murmur_hash3_32_pmod(input, partitions, seed);
    EXPECT_FALSE(actual->nullable());
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, actual->view());
  }
}

struct MurmurHashLibTest : public cudf::test::BaseFixture {};

TEST_F(MurmurHashLibTest, SparkReferenceAndSlicedKeys)
{
  cudf::test::fixed_width_column_wrapper<int32_t> const first{999, 0, 1, -1, 42, 123456789, -999};
  cudf::test::fixed_width_column_wrapper<int32_t> const second{
    999, 10, 20, 30, -40, -987654321, -999};
  auto const sliced =
    cudf::table_view{{cudf::slice(first, {1, 6}).front(), cudf::slice(second, {1, 6}).front()}};

  cudf::test::fixed_width_column_wrapper<int32_t> const expected_hash{
    -1721723333, 1151116018, 1549484878, -1287750896, -1980733329};
  auto const actual_hash = cudf_spark_jni::murmur_hash3_32(sliced, 42);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_hash, actual_hash->view());
  expect_hash_and_pmod_parity(sliced, 42);
}

TEST_F(MurmurHashLibTest, SparkGoldenAllTypesAndNestedStruct)
{
  using double_limits = std::numeric_limits<double>;
  using long_limits   = std::numeric_limits<int64_t>;
  using float_limits  = std::numeric_limits<float>;
  using int_limits    = std::numeric_limits<int32_t>;

  cudf::test::fixed_width_column_wrapper<int32_t> a_col{0, 100, -100, 0x1234'5678, -0x7654'3210};
  cudf::test::strings_column_wrapper b_col{"a", "bc", "def", "ghij", "klmno"};
  cudf::test::fixed_width_column_wrapper<float> x_col{
    0.f, 100.f, -100.f, float_limits::infinity(), -float_limits::infinity()};
  cudf::test::fixed_width_column_wrapper<int64_t> y_col{
    0L, 100L, -100L, 0x0123'4567'89ab'cdefL, -0x0123'4567'89ab'cdefL};
  cudf::test::structs_column_wrapper c_col{{x_col, y_col}};
  cudf::test::structs_column_wrapper const structs_col{{a_col, b_col, c_col}};

  cudf::test::strings_column_wrapper const strings_col(
    {"",
     "The quick brown fox",
     "jumps over the lazy dog.",
     "All work and no play makes Jack a dull boy",
     "!\"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~\ud720\ud721"});
  cudf::test::fixed_width_column_wrapper<double> const doubles_col(
    {0., -0., -double_limits::quiet_NaN(), double_limits::lowest(), double_limits::max()});
  cudf::test::fixed_width_column_wrapper<cudf::timestamp_ms, cudf::timestamp_ms::rep> const
    timestamps_col({0L, 100L, -100L, long_limits::min() / 1000000, long_limits::max() / 1000000});
  cudf::test::fixed_point_column_wrapper<int64_t> const decimal64_col(
    {0L, 100L, -100L, -999999999999999999L, 999999999999999999L}, numeric::scale_type{-7});
  cudf::test::fixed_width_column_wrapper<int64_t> const longs_col(
    {0L, 100L, -100L, long_limits::min(), long_limits::max()});
  cudf::test::fixed_width_column_wrapper<float> const floats_col(
    {0.f, -0.f, -float_limits::quiet_NaN(), float_limits::lowest(), float_limits::max()});
  cudf::test::fixed_width_column_wrapper<cudf::timestamp_D, cudf::timestamp_D::rep> const dates_col(
    {0, 100, -100, int_limits::min() / 100, int_limits::max() / 100});
  cudf::test::fixed_point_column_wrapper<int32_t> const decimal32_col(
    {0, 100, -100, -999999999, 999999999}, numeric::scale_type{-3});
  cudf::test::fixed_width_column_wrapper<int32_t> const ints_col(
    {0, 100, -100, int_limits::min(), int_limits::max()});
  cudf::test::fixed_width_column_wrapper<int16_t> const shorts_col({0, 100, -100, -32768, 32767});
  cudf::test::fixed_width_column_wrapper<int8_t> const bytes_col({0, 100, -100, -128, 127});

  // Non-canonical BOOL8 bytes {0, 1, 2, 255, 0}
  cudf::test::fixed_width_column_wrapper<uint8_t> const raw_bools{0, 1, 2, 255, 0};
  cudf::column_view const bool_col{cudf::data_type{cudf::type_id::BOOL8},
                                   5,
                                   cudf::column_view{raw_bools}.data<uint8_t>(),
                                   nullptr,
                                   0};

  cudf::test::fixed_point_column_wrapper<__int128_t> const decimal128_col(
    {static_cast<__int128>(0),
     static_cast<__int128>(100),
     static_cast<__int128>(-1),
     (static_cast<__int128>(0xFFFF'FFFF'FCC4'D1C3u) << 64 | 0x602F'7FC3'1800'0001u),
     (static_cast<__int128>(0x0785'EE10'D5DA'46D9u) << 64 | 0x00F4'369F'FFFF'FFFFu)},
    numeric::scale_type{-11});

  cudf::test::fixed_width_column_wrapper<int32_t> const hash_combined_expected(
    {401603227, 588162166, 552160517, 1132537411, -326043017});
  auto const combined_table = cudf::table_view({structs_col,
                                                strings_col,
                                                doubles_col,
                                                timestamps_col,
                                                decimal64_col,
                                                longs_col,
                                                floats_col,
                                                dates_col,
                                                decimal32_col,
                                                ints_col,
                                                shorts_col,
                                                bytes_col,
                                                bool_col,
                                                decimal128_col});
  auto const hash_combined  = cudf_spark_jni::murmur_hash3_32(combined_table, 42);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*hash_combined, hash_combined_expected);

  // Dictionary-encoded strings must hash identically to flat strings
  auto const dict_strings = cudf::dictionary::encode(strings_col);
  auto const hash_dict =
    cudf_spark_jni::murmur_hash3_32(cudf::table_view({dict_strings->view()}), 42);
  auto const hash_flat = cudf_spark_jni::murmur_hash3_32(cudf::table_view({strings_col}), 42);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*hash_dict, *hash_flat);
}

TEST_F(MurmurHashLibTest, NestedListsStructOfListsAndErrorChecks)
{
  cudf::test::lists_column_wrapper<int32_t> col1({{},
                                                  {0},
                                                  {{1, -1}, cudf::test::iterators::nulls_at({1})},
                                                  {{1, -1}, cudf::test::iterators::nulls_at({1})},
                                                  {},
                                                  {},
                                                  {2, 3}},
                                                 cudf::test::iterators::nulls_at({5}));
  cudf::test::lists_column_wrapper<int32_t> col2(
    {{}, {0}, {}, {}, {{-1, 1}, cudf::test::iterators::nulls_at({0})}, {1}, {4, 5}},
    cudf::test::iterators::nulls_at({2}));
  cudf::test::structs_column_wrapper struct_of_lists{{col1, col2}};
  cudf::test::fixed_width_column_wrapper<int32_t> const expected{
    42, 59727262, -559580957, -559580957, -559580957, -559580957, 170038658};
  auto const out = cudf_spark_jni::murmur_hash3_32(cudf::table_view({struct_of_lists}), 42);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, out->view());

  // 2-level List(List(Int)) with outer and inner nulls + sliced nullable Struct
  cudf::test::lists_column_wrapper<int32_t> nested_list(
    {{},
     {1},
     {1, 2},
     {1, 2, 3},
     {1, 2},
     {3},
     {1},
     {2, 3},
     {1},
     {{-1, 2, 3}, cudf::test::iterators::nulls_at({0})},
     {1, 2},
     {3},
     {{-1}, cudf::test::iterators::nulls_at({0})},
     {1, 2},
     {99, 100},
     {3}},
    cudf::test::iterators::nulls_at({0, 14}));
  cudf::test::fixed_width_column_wrapper<cudf::size_type> offsets{
    0, 0, 0, 1, 2, 3, 4, 6, 8, 10, 13, 16};
  auto outer_null_mask = cudf::create_null_mask(11, cudf::mask_state::ALL_VALID);
  cudf::set_null_mask(outer_null_mask.data(), 0, 1, false);
  auto list_of_lists = cudf::make_lists_column(
    11, offsets.release(), nested_list.release(), 1, std::move(outer_null_mask));
  cudf::test::fixed_width_column_wrapper<int32_t> const expected_lol{42,
                                                                     42,
                                                                     42,
                                                                     -559580957,
                                                                     -222940379,
                                                                     -912918097,
                                                                     -912918097,
                                                                     -912918097,
                                                                     -912918097,
                                                                     -912918097,
                                                                     -912918097};
  auto const actual_lol =
    cudf_spark_jni::murmur_hash3_32(cudf::table_view{{list_of_lists->view()}}, 42);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_lol, actual_lol->view());

  // Sliced nullable Struct: null row must return seed (42)
  cudf::test::fixed_width_column_wrapper<int32_t> sf0{99, 1, 777, 2};
  cudf::test::strings_column_wrapper sf1{"skip", "x", "ignored_null", "y"};
  cudf::test::structs_column_wrapper nullable_struct{{sf0, sf1}, {1, 1, 0, 1}};
  auto const sliced_struct = cudf::slice(nullable_struct, {1, 4}).front();
  auto const s_out         = cudf_spark_jni::murmur_hash3_32(cudf::table_view({sliced_struct}), 42);
  auto const s_host        = cudf::test::to_host<int32_t>(*s_out).first;
  EXPECT_EQ(s_host[1], 42);

  EXPECT_THROW(cudf_spark_jni::murmur_hash3_32_pmod(cudf::table_view{}, 16, 42), cudf::logic_error);
  EXPECT_THROW(cudf_spark_jni::murmur_hash3_32_pmod(cudf::table_view({struct_of_lists}), 0, 42),
               cudf::logic_error);

  cudf::test::fixed_width_column_wrapper<int32_t> child{1, 2};
  auto list_of_struct =
    cudf::make_lists_column(1,
                            cudf::test::fixed_width_column_wrapper<int32_t>{0, 2}.release(),
                            cudf::test::structs_column_wrapper{{child}}.release(),
                            0,
                            cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  EXPECT_THROW(cudf_spark_jni::murmur_hash3_32(cudf::table_view{{*list_of_struct}}, 42),
               cudf::logic_error);
}

TEST_F(MurmurHashLibTest, SlicedListsAndSlicedDictionaries)
{
  // Sliced LIST<INT32> must not double-apply the parent slice offset into the child column.
  cudf::test::lists_column_wrapper<int32_t> const list_col(
    {{10, 20}, {30}, {{1, -1}, cudf::test::iterators::nulls_at({1})}, {}, {40, 50, 60}, {70}},
    cudf::test::iterators::nulls_at({3}));
  auto const full_list_hash = cudf_spark_jni::murmur_hash3_32(cudf::table_view{{list_col}}, 42);
  auto const sliced_list    = cudf::slice(list_col, {2, 5}).front();
  auto const sliced_list_hash =
    cudf_spark_jni::murmur_hash3_32(cudf::table_view{{sliced_list}}, 42);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(cudf::slice(full_list_hash->view(), {2, 5}).front(),
                                 sliced_list_hash->view());

  // Sliced 2-level LIST<LIST<INT32>>
  cudf::test::lists_column_wrapper<int32_t> const lol_col{
    {{1, 2}, {3}}, {{4}}, {{}, {5, 6}}, {{7, 8, 9}}};
  auto const full_lol_hash   = cudf_spark_jni::murmur_hash3_32(cudf::table_view{{lol_col}}, 42);
  auto const sliced_lol      = cudf::slice(lol_col, {1, 4}).front();
  auto const sliced_lol_hash = cudf_spark_jni::murmur_hash3_32(cudf::table_view{{sliced_lol}}, 42);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(cudf::slice(full_lol_hash->view(), {1, 4}).front(),
                                 sliced_lol_hash->view());

  // Sliced nullable DICTIONARY32
  cudf::test::strings_column_wrapper const strings(
    {"skip", "alpha", "beta", "alpha", "gamma", "tail"}, {1, 1, 0, 1, 1, 1});
  auto const dict        = cudf::dictionary::encode(strings);
  auto const sliced_dict = cudf::slice(dict->view(), {1, 5}).front();
  auto const sliced_flat = cudf::slice(strings, {1, 5}).front();
  auto const dict_hash   = cudf_spark_jni::murmur_hash3_32(cudf::table_view{{sliced_dict}}, 42);
  auto const flat_hash   = cudf_spark_jni::murmur_hash3_32(cudf::table_view{{sliced_flat}}, 42);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(flat_hash->view(), dict_hash->view());
}

TEST_F(MurmurHashLibTest, CallerStreamAndOutputResource)
{
  cudf::test::fixed_width_column_wrapper<int32_t> const ints({10, 20, 30, 40}, {1, 0, 1, 1});
  cudf::test::strings_column_wrapper const strings({"a", "bc", "def", "ghij"}, {1, 0, 1, 1});

  auto const run_stream_check = [&](cudf::table_view input, bool use_pmod) {
    auto const expected = use_pmod ? cudf_spark_jni::murmur_hash3_32_pmod(input, 64, 42)
                                   : cudf_spark_jni::murmur_hash3_32(input, 42);
    cudf::test::get_default_stream().sync();

    auto stream = cuda::stream{cuda::device_ref{rmm::get_current_cuda_device().value()}};
    rmm::mr::cuda_async_memory_resource upstream;
    auto allocate = [&](cuda::stream_ref s, auto bytes, auto alignment, auto) {
      EXPECT_EQ(s.get(), stream.get());
      return upstream.allocate(s, bytes, alignment);
    };
    auto deallocate = [&](cuda::stream_ref s, auto ptr, auto bytes, auto alignment, auto) {
      EXPECT_EQ(s.get(), stream.get());
      upstream.deallocate(s, ptr, bytes, alignment);
    };
    rmm::mr::callback_memory_resource temporary{allocate, deallocate};
    std::binary_semaphore gate{0};
    rmm::mr::callback_memory_resource output{
      [&](cuda::stream_ref s, auto bytes, auto alignment, auto arg) {
        auto ptr = allocate(s, bytes, alignment, arg);
      // In debug builds JNI_CHECK_CUDA synchronizes the launch stream before
      // returning. Only block that stream when launches are asynchronous.
#ifdef NDEBUG
        EXPECT_EQ(cudaLaunchHostFunc(
                    s.get(),
                    [](auto state) {
                      auto& semaphore = *static_cast<std::binary_semaphore*>(state);
                      EXPECT_TRUE(semaphore.try_acquire_for(std::chrono::seconds{10}));
                    },
                    &gate),
                  cudaSuccess);
#endif
        EXPECT_EQ(cudaMemsetAsync(ptr, 0xff, bytes, s.get()), cudaSuccess);
        return ptr;
      },
      deallocate};
    auto output_mr = rmm::mr::statistics_resource_adaptor{output};
    std::unique_ptr<cudf::column> res;
    {
      cudf::test::scoped_current_device_resource scope{temporary};
      try {
        res = use_pmod ? cudf_spark_jni::murmur_hash3_32_pmod(input, 64, 42, stream, output_mr)
                       : cudf_spark_jni::murmur_hash3_32(input, 42, stream, output_mr);
        cudf::get_default_stream().sync();
      } catch (...) {
        gate.release();
        stream.sync();
        throw;
      }
      gate.release();
      stream.sync();
    }
    EXPECT_EQ(output_mr.get_bytes_counter().value, res->alloc_size());
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*expected, *res);
    res.reset();
    EXPECT_EQ(output_mr.get_bytes_counter().value, 0);
  };

  run_stream_check(cudf::table_view{{ints}}, false);
  run_stream_check(cudf::table_view{{ints}}, true);
  run_stream_check(cudf::table_view{{strings}}, false);
  run_stream_check(cudf::table_view{{strings}}, true);
  run_stream_check(cudf::table_view{{strings, strings, strings}}, false);
  run_stream_check(cudf::table_view{{strings, strings, strings}}, true);
}

TEST_F(MurmurHashLibTest, EmptyStructAndDeeplyNestedFields)
{
  auto const empty =
    cudf::make_structs_column(2, {}, 0, cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  auto const empty_hash = cudf_spark_jni::murmur_hash3_32(cudf::table_view{{*empty}}, 42);
  cudf::test::fixed_width_column_wrapper<int32_t> const seed{42, 42};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(seed, *empty_hash);

  auto nested         = cudf::test::fixed_width_column_wrapper<int32_t>{1, 2}.release();
  auto const expected = cudf_spark_jni::murmur_hash3_32(cudf::table_view{{*nested}}, 42);
  for (int i = 0; i < 16; ++i) {
    std::vector<std::unique_ptr<cudf::column>> fields;
    fields.push_back(std::move(nested));
    nested = cudf::make_structs_column(
      2, std::move(fields), 0, cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  }
  cudf::table_view const input{{*empty, *nested, *empty}};
  auto const actual = cudf_spark_jni::murmur_hash3_32(input, 42);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*expected, *actual);
  expect_hash_and_pmod_parity(input, 42);
}

TEST_F(MurmurHashLibTest, RejectEmptyTypeBeforeLaunch)
{
  cudf::column_view const empty{cudf::data_type{cudf::type_id::EMPTY}, 2, nullptr, nullptr, 2};
  cudf::table_view const input{{empty}};
  EXPECT_THROW(cudf_spark_jni::murmur_hash3_32(input, 42), cudf::logic_error);
  EXPECT_THROW(cudf_spark_jni::murmur_hash3_32_pmod(input, 64, 42), cudf::logic_error);
}

TEST_F(MurmurHashLibTest, CommonShuffleKeysMatchGeneralPath)
{
  cudf::test::fixed_width_column_wrapper<int64_t> const longs(
    {10L, -20L, 0L, 999999999999L, -888888888888L}, {1, 0, 1, 1, 0});
  cudf::test::fixed_point_column_wrapper<int32_t> const decimals(
    {0, 100, -100, -999999999, 999999999}, {1, 1, 0, 1, 1}, numeric::scale_type{-3});
  cudf::test::strings_column_wrapper const strings({"", "a", "xyz", "abcd", "é中"},
                                                   {1, 1, 0, 1, 1});
  // An all-null INT8 column forces the generic dispatcher without changing the hash.
  cudf::test::fixed_width_column_wrapper<int8_t> const nulls({0, 0, 0, 0, 0}, {0, 0, 0, 0, 0});
  auto const check = [&](std::vector<cudf::column_view> columns) {
    auto const input = cudf::table_view{columns};
    columns.push_back(nulls);
    auto const general = cudf::table_view{columns};
    for (uint32_t seed : {42u, 0xffff'ffffu}) {
      auto const expected = cudf_spark_jni::murmur_hash3_32(general, seed);
      auto const actual   = cudf_spark_jni::murmur_hash3_32(input, seed);
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(*expected, *actual);
      expect_hash_and_pmod_parity(input, seed);
    }
  };
  check({longs});
  check({longs, decimals});
  check({decimals, longs, decimals});
  check({strings, longs});
  check({strings, strings});
}

TEST_F(MurmurHashLibTest, SlicedNullableStringFastPathParity)
{
  cudf::test::strings_column_wrapper const raw(
    {"prefix_ignored", "", "alpha", "null_ignored", "0123456789abcdef", "tail"},
    {1, 1, 1, 0, 1, 1});
  auto const sliced = cudf::slice(raw, {1, 5}).front();
  cudf::test::strings_column_wrapper const materialized(
    {"", "alpha", "null_ignored", "0123456789abcdef"}, {1, 1, 0, 1});

  auto const sliced_hash = cudf_spark_jni::murmur_hash3_32(cudf::table_view{{sliced}}, 42);
  auto const mat_hash    = cudf_spark_jni::murmur_hash3_32(cudf::table_view{{materialized}}, 42);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*mat_hash, *sliced_hash);

  auto const sliced_pmod = cudf_spark_jni::murmur_hash3_32_pmod(cudf::table_view{{sliced}}, 64, 42);
  auto const mat_pmod =
    cudf_spark_jni::murmur_hash3_32_pmod(cudf::table_view{{materialized}}, 64, 42);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*mat_pmod, *sliced_pmod);
}

}  // namespace
