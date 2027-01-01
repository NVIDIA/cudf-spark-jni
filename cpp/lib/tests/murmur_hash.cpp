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

  // Sliced nullable Struct: verify both valid rows and null row (returns seed 42)
  cudf::test::fixed_width_column_wrapper<int32_t> sf0{99, 1, 777, 2};
  cudf::test::strings_column_wrapper sf1{"skip", "x", "ignored_null", "y"};
  cudf::test::structs_column_wrapper nullable_struct{{sf0, sf1}, {1, 1, 0, 1}};
  auto const full_s_out =
    cudf_spark_jni::murmur_hash3_32(cudf::table_view({nullable_struct}), 42);
  auto const sliced_struct = cudf::slice(nullable_struct, {1, 4}).front();
  auto const s_out         = cudf_spark_jni::murmur_hash3_32(cudf::table_view({sliced_struct}), 42);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(cudf::slice(full_s_out->view(), {1, 4}).front(), s_out->view());
  auto const s_host = cudf::test::to_host<int32_t>(*s_out).first;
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
  cudf::test::fixed_width_column_wrapper<int32_t> ints({10, 20, 30, 40}, {1, 0, 1, 1});
  cudf::test::strings_column_wrapper strings({"a", "bc", "def", "ghij"}, {1, 0, 1, 1});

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
        EXPECT_EQ(cudaLaunchHostFunc(
                    s.get(),
                    [](auto state) {
                      auto& semaphore = *static_cast<std::binary_semaphore*>(state);
                      EXPECT_TRUE(semaphore.try_acquire_for(std::chrono::seconds{10}));
                    },
                    &gate),
                  cudaSuccess);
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

  cudf::test::lists_column_wrapper<int32_t> const list_col(
    {{1, 2}, {}, {3, 4, 5}, {6}}, cudf::test::iterators::nulls_at({1}));
  cudf::test::lists_column_wrapper<int32_t> const lol_col{
    {{1, 2}, {3}}, {{}}, {{4, 5}}, {{6, 7}}};
  cudf::test::structs_column_wrapper struct_col{{ints, strings}, {1, 0, 1, 1}};
  auto const sliced_struct = cudf::slice(struct_col, {1, 4}).front();

  // 3-level nullable LIST<LIST<LIST<INT32>>> with real inner null but no non-empty nulls
  // (exercises inner-list check and skip-purge path)
  auto clean_l2_mask = cudf::create_null_mask(4, cudf::mask_state::ALL_VALID);
  cudf::set_null_mask(clean_l2_mask.data(), 1, 2, false);
  auto clean_l2 = cudf::make_lists_column(
    4,
    cudf::test::fixed_width_column_wrapper<cudf::size_type>{0, 2, 2, 3, 5}.release(),
    cudf::test::fixed_width_column_wrapper<int32_t>{1, 2, 4, 5, 6}.release(),
    1,
    std::move(clean_l2_mask));
  auto clean_l1 = cudf::make_lists_column(
    4,
    cudf::test::fixed_width_column_wrapper<cudf::size_type>{0, 1, 2, 3, 4}.release(),
    std::move(clean_l2),
    0,
    cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  auto clean_3d_col = cudf::make_lists_column(
    4,
    cudf::test::fixed_width_column_wrapper<cudf::size_type>{0, 1, 2, 3, 4}.release(),
    std::move(clean_l1),
    0,
    cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  auto const clean_l2_view = clean_3d_col->view().child(1).child(1);
  ASSERT_TRUE(clean_l2_view.has_nulls());
  ASSERT_FALSE(cudf::has_nonempty_nulls(clean_3d_col->view()));

  // 3-level nullable LIST<LIST<LIST<INT32>>> with non-empty null (sanitized_columns purge path)
  auto dirty_l2_mask = cudf::create_null_mask(2, cudf::mask_state::ALL_VALID);
  cudf::set_null_mask(dirty_l2_mask.data(), 0, 1, false);
  auto dirty_l2 = cudf::make_lists_column(
    2,
    cudf::test::fixed_width_column_wrapper<cudf::size_type>{0, 1, 2}.release(),
    cudf::test::fixed_width_column_wrapper<int32_t>{999, 5}.release(),
    1,
    std::move(dirty_l2_mask));
  auto dirty_l1 = cudf::make_lists_column(
    1,
    cudf::test::fixed_width_column_wrapper<cudf::size_type>{0, 2}.release(),
    std::move(dirty_l2),
    0,
    cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  auto dirty_3d_col = cudf::make_lists_column(
    1,
    cudf::test::fixed_width_column_wrapper<cudf::size_type>{0, 1}.release(),
    std::move(dirty_l1),
    0,
    cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  ASSERT_TRUE(cudf::has_nonempty_nulls(dirty_3d_col->view()));

  run_stream_check(cudf::table_view{{ints}}, false);
  run_stream_check(cudf::table_view{{ints}}, true);
  run_stream_check(cudf::table_view{{strings}}, false);
  run_stream_check(cudf::table_view{{strings}}, true);
  run_stream_check(cudf::table_view{{strings, strings, strings}}, false);
  run_stream_check(cudf::table_view{{strings, strings, strings}}, true);
  run_stream_check(cudf::table_view{{struct_col}}, false);
  run_stream_check(cudf::table_view{{struct_col}}, true);
  run_stream_check(cudf::table_view{{sliced_struct}}, false);
  run_stream_check(cudf::table_view{{sliced_struct}}, true);
  run_stream_check(cudf::table_view{{list_col}}, false);
  run_stream_check(cudf::table_view{{list_col}}, true);
  run_stream_check(cudf::table_view{{lol_col}}, false);
  run_stream_check(cudf::table_view{{lol_col}}, true);
  run_stream_check(cudf::table_view{{*clean_3d_col}}, false);
  run_stream_check(cudf::table_view{{*clean_3d_col}}, true);
  run_stream_check(cudf::table_view{{*dirty_3d_col}}, false);
  run_stream_check(cudf::table_view{{*dirty_3d_col}}, true);
  run_stream_check(cudf::table_view{{}, 4}, false);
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

TEST_F(MurmurHashLibTest, NonEmptyNullLists)
{
  // 1-level LIST<INT32> with non-empty null at row 1 (hidden elements {100, 200, 300})
  auto mask_1d = cudf::create_null_mask(3, cudf::mask_state::ALL_VALID);
  cudf::set_null_mask(mask_1d.data(), 1, 2, false);
  auto list_1d = cudf::make_lists_column(
    3,
    cudf::test::fixed_width_column_wrapper<cudf::size_type>{0, 2, 5, 6}.release(),
    cudf::test::fixed_width_column_wrapper<int32_t>{10, 20, 100, 200, 300, 30}.release(),
    1,
    std::move(mask_1d));
  ASSERT_TRUE(cudf::has_nonempty_nulls(list_1d->view()));

  cudf::test::lists_column_wrapper<int32_t> const clean_1d(
    {{10, 20}, {}, {30}}, cudf::test::iterators::nulls_at({1}));
  auto const actual_1d   = cudf_spark_jni::murmur_hash3_32(cudf::table_view{{*list_1d}}, 42);
  auto const expected_1d = cudf_spark_jni::murmur_hash3_32(cudf::table_view{{clean_1d}}, 42);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*expected_1d, *actual_1d);
  expect_hash_and_pmod_parity(cudf::table_view{{*list_1d}}, 42);

  // Sliced 1-level LIST<INT32> with non-empty null
  auto const sliced_1d = cudf::slice(list_1d->view(), {1, 3}).front();
  auto const actual_sliced_1d =
    cudf_spark_jni::murmur_hash3_32(cudf::table_view{{sliced_1d}}, 42);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(cudf::slice(expected_1d->view(), {1, 3}).front(),
                                 actual_sliced_1d->view());

  // 2-level LIST<LIST<INT32>> with non-empty null at both outer row 0 and inner index 1
  auto inner_mask_2d = cudf::create_null_mask(3, cudf::mask_state::ALL_VALID);
  cudf::set_null_mask(inner_mask_2d.data(), 1, 2, false);
  auto inner_2d = cudf::make_lists_column(
    3,
    cudf::test::fixed_width_column_wrapper<cudf::size_type>{0, 1, 3, 4}.release(),
    cudf::test::fixed_width_column_wrapper<int32_t>{11, 77, 88, 42}.release(),
    1,
    std::move(inner_mask_2d));
  auto outer_mask_2d = cudf::create_null_mask(2, cudf::mask_state::ALL_VALID);
  cudf::set_null_mask(outer_mask_2d.data(), 0, 1, false);
  auto list_2d = cudf::make_lists_column(
    2,
    cudf::test::fixed_width_column_wrapper<cudf::size_type>{0, 1, 3}.release(),
    std::move(inner_2d),
    1,
    std::move(outer_mask_2d));
  ASSERT_TRUE(cudf::has_nonempty_nulls(list_2d->view()));

  cudf::test::lists_column_wrapper<int32_t> const clean_2d(
    {{{}}, {{42}}}, cudf::test::iterators::nulls_at({0}));
  auto const actual_2d   = cudf_spark_jni::murmur_hash3_32(cudf::table_view{{*list_2d}}, 42);
  auto const expected_2d = cudf_spark_jni::murmur_hash3_32(cudf::table_view{{clean_2d}}, 42);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*expected_2d, *actual_2d);
  expect_hash_and_pmod_parity(cudf::table_view{{*list_2d}}, 42);

  // 3-level LIST<LIST<LIST<INT32>>> with non-empty null at depth 2 (hidden {999})
  auto l2_mask = cudf::create_null_mask(2, cudf::mask_state::ALL_VALID);
  cudf::set_null_mask(l2_mask.data(), 0, 1, false);
  auto l2 = cudf::make_lists_column(
    2,
    cudf::test::fixed_width_column_wrapper<cudf::size_type>{0, 1, 2}.release(),
    cudf::test::fixed_width_column_wrapper<int32_t>{999, 5}.release(),
    1,
    std::move(l2_mask));
  auto l1 = cudf::make_lists_column(
    1,
    cudf::test::fixed_width_column_wrapper<cudf::size_type>{0, 2}.release(),
    std::move(l2),
    0,
    cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  auto list_3d = cudf::make_lists_column(
    1,
    cudf::test::fixed_width_column_wrapper<cudf::size_type>{0, 1}.release(),
    std::move(l1),
    0,
    cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  ASSERT_TRUE(cudf::has_nonempty_nulls(list_3d->view()));

  cudf::test::lists_column_wrapper<int32_t> const clean_3d{{{{5}}}};
  auto const actual_3d   = cudf_spark_jni::murmur_hash3_32(cudf::table_view{{*list_3d}}, 42);
  auto const expected_3d = cudf_spark_jni::murmur_hash3_32(cudf::table_view{{clean_3d}}, 42);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*expected_3d, *actual_3d);
  expect_hash_and_pmod_parity(cudf::table_view{{*list_3d}}, 42);

  // Sliced STRUCT containing non-canonical BOOL8 and 3-level LIST<LIST<LIST<INT32>>> with
  // non-empty null
  cudf::test::fixed_width_column_wrapper<uint8_t> const raw_bool_bytes{0, 2, 255};
  cudf::column_view const non_canon_bool{cudf::data_type{cudf::type_id::BOOL8},
                                         3,
                                         cudf::column_view{raw_bool_bytes}.data<uint8_t>(),
                                         nullptr,
                                         0};
  cudf::test::fixed_width_column_wrapper<bool> const canon_bool{false, true, true};
  auto s_l2_mask = cudf::create_null_mask(4, cudf::mask_state::ALL_VALID);
  cudf::set_null_mask(s_l2_mask.data(), 1, 2, false);
  auto s_l2 = cudf::make_lists_column(
    4,
    cudf::test::fixed_width_column_wrapper<cudf::size_type>{0, 1, 3, 4, 5}.release(),
    cudf::test::fixed_width_column_wrapper<int32_t>{10, 888, 999, 20, 30}.release(),
    1,
    std::move(s_l2_mask));
  auto s_l1 = cudf::make_lists_column(
    3,
    cudf::test::fixed_width_column_wrapper<cudf::size_type>{0, 1, 3, 4}.release(),
    std::move(s_l2),
    0,
    cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  auto s_list_3d = cudf::make_lists_column(
    3,
    cudf::test::fixed_width_column_wrapper<cudf::size_type>{0, 1, 2, 3}.release(),
    std::move(s_l1),
    0,
    cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  ASSERT_TRUE(cudf::has_nonempty_nulls(s_list_3d->view()));

  cudf::test::lists_column_wrapper<int32_t> const s_clean_3d{
    {{{10}}}, {{{20}}}, {{{30}}}};
  auto s_mask = cudf::create_null_mask(3, cudf::mask_state::ALL_VALID);
  cudf::set_null_mask(s_mask.data(), 2, 3, false);
  cudf::column_view const dirty_struct{cudf::data_type{cudf::type_id::STRUCT},
                                       3,
                                       nullptr,
                                       static_cast<cudf::bitmask_type const*>(s_mask.data()),
                                       1,
                                       0,
                                       {non_canon_bool, s_list_3d->view()}};
  cudf::column_view const clean_struct{cudf::data_type{cudf::type_id::STRUCT},
                                       3,
                                       nullptr,
                                       static_cast<cudf::bitmask_type const*>(s_mask.data()),
                                       1,
                                       0,
                                       {canon_bool, s_clean_3d}};
  auto const sliced_dirty_struct = cudf::slice(dirty_struct, {1, 3}).front();
  auto const sliced_clean_struct = cudf::slice(clean_struct, {1, 3}).front();
  auto const actual_sliced_struct =
    cudf_spark_jni::murmur_hash3_32(cudf::table_view{{sliced_dirty_struct}}, 42);
  auto const expected_sliced_struct =
    cudf_spark_jni::murmur_hash3_32(cudf::table_view{{sliced_clean_struct}}, 42);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*expected_sliced_struct, *actual_sliced_struct);
  expect_hash_and_pmod_parity(cudf::table_view{{sliced_dirty_struct}}, 42);

  // Sliced STRUCT<LIST<LIST<LIST<INT32>>>> with a non-empty null only in row 0:
  // slicing to the last row must neither purge nor copy the full 4096-row child column.
  constexpr cudf::size_type n_rows = 4096;
  std::vector<cudf::size_type> big_l2_offsets(n_rows + 1);
  std::vector<cudf::size_type> big_l1_offsets(n_rows + 1);
  std::vector<cudf::size_type> big_l0_offsets(n_rows + 1);
  std::vector<int32_t> big_leaves(n_rows);
  for (cudf::size_type i = 0; i < n_rows; ++i) {
    big_l2_offsets[i] = i;
    big_l1_offsets[i] = i;
    big_l0_offsets[i] = i;
    big_leaves[i]     = i + 1;
  }
  big_l2_offsets[n_rows] = n_rows;
  big_l1_offsets[n_rows] = n_rows;
  big_l0_offsets[n_rows] = n_rows;
  auto big_l2_mask       = cudf::create_null_mask(n_rows, cudf::mask_state::ALL_VALID);
  cudf::set_null_mask(big_l2_mask.data(), 0, 1, false);
  auto big_l2 = cudf::make_lists_column(
    n_rows,
    cudf::test::fixed_width_column_wrapper<cudf::size_type>(
      big_l2_offsets.begin(), big_l2_offsets.end())
      .release(),
    cudf::test::fixed_width_column_wrapper<int32_t>(big_leaves.begin(), big_leaves.end()).release(),
    1,
    std::move(big_l2_mask));
  auto big_l1 = cudf::make_lists_column(
    n_rows,
    cudf::test::fixed_width_column_wrapper<cudf::size_type>(
      big_l1_offsets.begin(), big_l1_offsets.end())
      .release(),
    std::move(big_l2),
    0,
    cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  auto big_l0 = cudf::make_lists_column(
    n_rows,
    cudf::test::fixed_width_column_wrapper<cudf::size_type>(
      big_l0_offsets.begin(), big_l0_offsets.end())
      .release(),
    std::move(big_l1),
    0,
    cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  ASSERT_TRUE(cudf::has_nonempty_nulls(big_l0->view()));

  cudf::column_view const big_struct{
    cudf::data_type{cudf::type_id::STRUCT}, n_rows, nullptr, nullptr, 0, 0, {big_l0->view()}};
  auto const last_row_slice  = cudf::slice(big_struct, {n_rows - 1, n_rows}).front();
  auto const first_row_slice = cudf::slice(big_struct, {0, 1}).front();

  rmm::mr::cuda_async_memory_resource upstream;
  auto stats_mr = rmm::mr::statistics_resource_adaptor{upstream};
  auto const last_row_hash = [&] {
    cudf::test::scoped_current_device_resource scope{stats_mr};
    return cudf_spark_jni::murmur_hash3_32(
      cudf::table_view{{last_row_slice}}, 42, cudf::get_default_stream(), upstream);
  }();
  // Full-column purge of 4096 rows allocates >64 KB; skipping purge stays under 4 KB.
  EXPECT_LT(stats_mr.get_bytes_counter().peak, 4096);
  cudf::test::lists_column_wrapper<int32_t> const expected_last_col{{{{n_rows}}}};
  auto const expected_last_hash =
    cudf_spark_jni::murmur_hash3_32(cudf::table_view{{expected_last_col}}, 42);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*expected_last_hash, *last_row_hash);

  // Slicing to row 0 (containing the non-empty null) must purge only 1 row and return seed (42).
  auto stats_mr_row0        = rmm::mr::statistics_resource_adaptor{upstream};
  auto const first_row_hash = [&] {
    cudf::test::scoped_current_device_resource scope{stats_mr_row0};
    return cudf_spark_jni::murmur_hash3_32(
      cudf::table_view{{first_row_slice}}, 42, cudf::get_default_stream(), upstream);
  }();
  EXPECT_LT(stats_mr_row0.get_bytes_counter().peak, 16384);
  cudf::test::fixed_width_column_wrapper<int32_t> const expected_seed_one{42};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_seed_one, *first_row_hash);
}

TEST_F(MurmurHashLibTest, ZeroColumnTableAndZeroRowSchemaValidation)
{
  // Zero columns with nonzero rows must fill output with seed (not uninitialized memory)
  cudf::table_view const zero_col_four_rows{{}, 4};
  auto const zero_col_hash = cudf_spark_jni::murmur_hash3_32(zero_col_four_rows, 42);
  cudf::test::fixed_width_column_wrapper<int32_t> const expected_seed{42, 42, 42, 42};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_seed, *zero_col_hash);
  EXPECT_THROW(cudf_spark_jni::murmur_hash3_32_pmod(zero_col_four_rows, 16, 42), cudf::logic_error);

  // Zero-row unsupported schemas must still be rejected
  auto const empty_zero = cudf::make_empty_column(cudf::type_id::EMPTY);
  EXPECT_THROW(cudf_spark_jni::murmur_hash3_32(cudf::table_view{{*empty_zero}}, 42),
               cudf::logic_error);

  auto const empty_list_of_struct = cudf::make_lists_column(
    0,
    cudf::make_empty_column(cudf::type_id::INT32),
    cudf::make_structs_column(0, {}, 0, cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED)),
    0,
    cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  EXPECT_THROW(cudf_spark_jni::murmur_hash3_32(cudf::table_view{{*empty_list_of_struct}}, 42),
               cudf::logic_error);

  auto const empty_list_of_empty =
    cudf::make_lists_column(0,
                            cudf::make_empty_column(cudf::type_id::INT32),
                            cudf::make_empty_column(cudf::type_id::EMPTY),
                            0,
                            cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  EXPECT_THROW(cudf_spark_jni::murmur_hash3_32(cudf::table_view{{*empty_list_of_empty}}, 42),
               cudf::logic_error);

  // Valid 0-row LIST / DICTIONARY32 with 0 children returns 0-row INT32 output
  cudf::column_view const empty_list{cudf::data_type{cudf::type_id::LIST}, 0, nullptr, nullptr, 0};
  cudf::column_view const empty_dict{
    cudf::data_type{cudf::type_id::DICTIONARY32}, 0, nullptr, nullptr, 0};
  auto const res_empty_list = cudf_spark_jni::murmur_hash3_32(cudf::table_view{{empty_list}}, 42);
  auto const res_empty_dict = cudf_spark_jni::murmur_hash3_32(cudf::table_view{{empty_dict}}, 42);
  EXPECT_EQ(res_empty_list->size(), 0);
  EXPECT_EQ(res_empty_dict->size(), 0);
}

TEST_F(MurmurHashLibTest, RejectMalformedListAndDictionaryColumns)
{
  // Non-empty LIST column missing children
  cudf::column_view const malformed_list{
    cudf::data_type{cudf::type_id::LIST}, 2, nullptr, nullptr, 0};
  EXPECT_THROW(cudf_spark_jni::murmur_hash3_32(cudf::table_view{{malformed_list}}, 42),
               cudf::logic_error);

  // Outer LIST with 2 rows whose inner LIST child has 0 children
  cudf::test::fixed_width_column_wrapper<cudf::size_type> const zero_offsets{0, 0, 0};
  cudf::column_view const empty_inner_list{
    cudf::data_type{cudf::type_id::LIST}, 0, nullptr, nullptr, 0};
  cudf::column_view const outer_with_empty_inner{cudf::data_type{cudf::type_id::LIST},
                                                 2,
                                                 nullptr,
                                                 nullptr,
                                                 0,
                                                 0,
                                                 {zero_offsets, empty_inner_list}};
  EXPECT_THROW(cudf_spark_jni::murmur_hash3_32(cudf::table_view{{outer_with_empty_inner}}, 42),
               cudf::logic_error);

  // Non-empty DICTIONARY32 missing children
  cudf::column_view const malformed_dict{
    cudf::data_type{cudf::type_id::DICTIONARY32}, 2, nullptr, nullptr, 0};
  EXPECT_THROW(cudf_spark_jni::murmur_hash3_32(cudf::table_view{{malformed_dict}}, 42),
               cudf::logic_error);

  // DICTIONARY32 with EMPTY keys
  cudf::test::fixed_width_column_wrapper<int32_t> const indices{0, 0};
  cudf::column_view const empty_keys{cudf::data_type{cudf::type_id::EMPTY}, 1, nullptr, nullptr, 1};
  cudf::column_view const dict_empty_keys{cudf::data_type{cudf::type_id::DICTIONARY32},
                                          2,
                                          nullptr,
                                          nullptr,
                                          0,
                                          0,
                                          {indices, empty_keys}};
  EXPECT_THROW(cudf_spark_jni::murmur_hash3_32(cudf::table_view{{dict_empty_keys}}, 42),
               cudf::logic_error);

  // DICTIONARY32 with STRUCT keys
  cudf::test::fixed_width_column_wrapper<int32_t> k_int{1};
  cudf::test::structs_column_wrapper struct_keys{{k_int}};
  cudf::column_view const dict_struct_keys{cudf::data_type{cudf::type_id::DICTIONARY32},
                                           2,
                                           nullptr,
                                           nullptr,
                                           0,
                                           0,
                                           {indices, struct_keys}};
  EXPECT_THROW(cudf_spark_jni::murmur_hash3_32(cudf::table_view{{dict_struct_keys}}, 42),
               cudf::logic_error);
}

}  // namespace
