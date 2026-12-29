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
#include <cudf_test/cudf_gtest.hpp>
#include <cudf_test/default_stream.hpp>
#include <cudf_test/iterator_utilities.hpp>
#include <cudf_test/memory_resource_utilities.hpp>
#include <cudf_test/stream_checking_resource_adaptor.hpp>

#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/copying.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/dictionary/dictionary_factories.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/case.hpp>
#include <cudf/strings/find.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/strings/strip.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/mr/callback_memory_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <cuda/devices>
#include <cuda/stream>

#include <cudf_spark/dictionary_strings.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace cudf_spark_jni;
using namespace cudf::strings;
using cudf::type_id;
using cudf::test::fixed_width_column_wrapper;
struct DictionaryStrings : cudf::test::BaseFixture {};

template <typename Index>
void check_slice()
{
  cudf::test::strings_column_wrapper keys{" \ta\n ", "ABéa", "\raB ", " ab\t", "unused"};
  // Fill a complete 64-byte validity mask so libcudf need not copy unused mask padding, and place
  // poisoned null indices across warp and block boundaries.
  std::array<Index, 515> ids{};
  for (std::size_t idx = 0; idx < ids.size(); ++idx) {
    ids[idx] = static_cast<Index>((idx + 1) % 5);
  }
  ids[0]   = 4;
  ids[1]   = 4;
  ids[2]   = 4;
  ids[3]   = 2;
  ids[4]   = std::numeric_limits<Index>::max();
  ids[5]   = 1;
  ids[6]   = 0;
  ids[7]   = 3;
  ids[34]  = std::numeric_limits<Index>::max();
  ids[258] = std::numeric_limits<Index>::max();
  ids[513] = std::numeric_limits<Index>::max();
  fixed_width_column_wrapper<Index> indices(
    ids.begin() + 1, ids.end(), cudf::test::iterators::nulls_at({3, 33, 257, 512}));
  auto dict  = cudf::make_dictionary_column(keys, indices);
  auto slice = cudf::slice(dict->view(), {2, 514})[0];
  auto flat  = cudf::dictionary::decode(slice);
  fixed_width_column_wrapper<Index> padded(ids.begin(), ids.end());
  auto child = cudf::slice(padded, {1, 515})[0];
  cudf::column_view input{slice.type(), 512, nullptr, slice.null_mask(), 4, 2, {child, keys}};
  cudf::string_scalar target{"a"};
  cudf::get_default_stream().sync();
  cudf::test::get_default_stream().sync();
  cuda::stream stream{cuda::device_ref{rmm::get_current_cuda_device().value()}};
  auto upstream = cudf::get_current_device_resource_ref();
  rmm::mr::callback_memory_resource resource{
    [&stream, &upstream](auto alloc_stream, auto bytes, auto alignment, auto) {
      EXPECT_EQ(alloc_stream.get(), stream.get());
      return upstream.allocate(alloc_stream, bytes, alignment);
    },
    [&upstream](auto alloc_stream, auto ptr, auto bytes, auto alignment, auto) {
      upstream.deallocate(alloc_stream, ptr, bytes, alignment);
    }};
  rmm::mr::statistics_resource_adaptor output_mr{resource};
  auto unary = [&input, &stream, &output_mr, &slice, &child](auto fn, auto expected) {
    for (int limit : {4, 5}) {
      auto result = fn(input, limit, stream, output_mr);
      stream.sync();
      EXPECT_EQ(output_mr.get_bytes_counter().value, result.storage->alloc_size());
      ASSERT_EQ(result.output.type().id(), limit == 5 ? type_id::DICTIONARY32 : type_id::STRING);
      if (limit == 5) {
        EXPECT_EQ(result.output.null_mask(), slice.null_mask());
        EXPECT_EQ(result.output.child(0).head(), child.template data<Index>());
        CUDF_TEST_EXPECT_COLUMNS_EQUAL(*expected, *cudf::dictionary::decode(result.output));
      } else {
        CUDF_TEST_EXPECT_COLUMNS_EQUAL(*expected, result.output);
      }
    }
  };
  unary(dictionary_to_upper, to_upper(flat->view()));
  unary(dictionary_to_lower, to_lower(flat->view()));
  unary(dictionary_trim, strip(flat->view(), side_type::BOTH, cudf::string_scalar{" "}));
  auto predicate = [&slice, &input, &keys, &target, &stream, &resource, &output_mr](
                     auto fn, auto key_op, auto expected) {
    std::size_t lookup_allocs = 0;
    std::size_t lookup_bytes  = 0;
    {
      rmm::mr::statistics_resource_adaptor lookup_mr{resource};
      cudf::test::scoped_current_device_resource const scoped_lookup{lookup_mr};
      auto const key_lookup = key_op(
        cudf::strings_column_view{keys}, target, stream, cudf::get_current_device_resource_ref());
      stream.sync();
      lookup_allocs = lookup_mr.get_allocations_counter().total;
      lookup_bytes  = lookup_mr.get_bytes_counter().total;
    }
    for (cudf::column_view dict_view : {slice, input}) {
      std::unique_ptr<cudf::column> result;
      {
        rmm::mr::statistics_resource_adaptor temp_mr{resource};
        cudf::test::scoped_current_device_resource const scoped_temp{temp_mr};
        result = fn(dict_view, target, stream, output_mr);
        stream.sync();
        // Zero-child folded indices view adds zero device allocations beyond the key lookup.
        EXPECT_EQ(temp_mr.get_allocations_counter().total, lookup_allocs);
        EXPECT_EQ(temp_mr.get_bytes_counter().total, lookup_bytes);
        EXPECT_EQ(temp_mr.get_bytes_counter().value, 0);
      }
      EXPECT_EQ(output_mr.get_bytes_counter().value, result->alloc_size());
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(*expected, *result);
    }
  };
  predicate(
    dictionary_starts_with,
    [](auto const& str_col, auto const& pat, cuda::stream_ref op_stream, auto op_mr) {
      return starts_with(str_col, pat, op_stream, op_mr);
    },
    starts_with(flat->view(), target));
  predicate(
    dictionary_ends_with,
    [](auto const& str_col, auto const& pat, cuda::stream_ref op_stream, auto op_mr) {
      return ends_with(str_col, pat, op_stream, op_mr);
    },
    ends_with(flat->view(), target));
  predicate(
    dictionary_contains,
    [](auto const& str_col, auto const& pat, cuda::stream_ref op_stream, auto op_mr) {
      return contains(str_col, pat, op_stream, op_mr);
    },
    contains(flat->view(), target));
  EXPECT_EQ(output_mr.get_bytes_counter().value, 0);
}

TEST_F(DictionaryStrings, SlicedNullable)
{
  check_slice<int8_t>();
  check_slice<int16_t>();
  check_slice<int32_t>();
  check_slice<int64_t>();
}

TEST_F(DictionaryStrings, EmptyAndAllNull)
{
  auto empty = cudf::make_empty_column(type_id::DICTIONARY32);
  cudf::test::strings_column_wrapper keys{};
  auto encoded = cudf::dictionary::encode(keys);
  fixed_width_column_wrapper<int32_t> indices{{-1, -1, -1, -1}, {0, 0, 0, 0}};
  auto nulls = cudf::make_dictionary_column(keys, indices);
  cudf::column_view invalid{nulls->type(), 4, nullptr, nullptr, 0, 0, {indices, keys}};
  cudf::string_scalar target{"x"};
  EXPECT_THROW(dictionary_to_upper(invalid, 0), cudf::logic_error);
  EXPECT_THROW(dictionary_to_lower(invalid, 0), cudf::logic_error);
  EXPECT_THROW(dictionary_trim(invalid, 0), cudf::logic_error);
  EXPECT_THROW(dictionary_starts_with(invalid, target), cudf::logic_error);
  EXPECT_THROW(dictionary_ends_with(invalid, target), cudf::logic_error);
  EXPECT_THROW(dictionary_contains(invalid, target), cudf::logic_error);
  cudf::test::strings_column_wrapper all_null_strings{{"", "", "", ""}, {0, 0, 0, 0}};
  cudf::get_default_stream().sync();
  cudf::test::get_default_stream().sync();
  cuda::stream stream{cuda::device_ref{rmm::get_current_cuda_device().value()}};
  for (auto dict_col : {empty->view(), encoded->view(), nulls->view()}) {
    cudf::column_view const expected_strings =
      dict_col.is_empty() ? cudf::column_view{keys} : cudf::column_view{all_null_strings};
    for (auto fn : {dictionary_to_upper, dictionary_to_lower, dictionary_trim}) {
      rmm::mr::statistics_resource_adaptor temp_mr{
        cudf::test::stream_checking_resource_adaptor{mr(), true, true}};
      rmm::mr::statistics_resource_adaptor output_mr{
        cudf::test::stream_checking_resource_adaptor{mr(), true, true}};
      dictionary_string_result result;
      {
        cudf::test::scoped_current_device_resource const scoped_temp{temp_mr};
        result = fn(dict_col, 0, stream, output_mr);
        stream.sync();
      }
      EXPECT_EQ(temp_mr.get_bytes_counter().total, 0);
      auto const bytes = output_mr.get_bytes_counter();
      EXPECT_EQ(bytes.value, result.storage->alloc_size());
      EXPECT_EQ(bytes.total, result.storage->alloc_size());
      EXPECT_EQ(result.output.type().id(), type_id::STRING);
      EXPECT_EQ(result.output.size(), dict_col.size());
      EXPECT_EQ(result.output.null_count(), dict_col.size());
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_strings, result.output);
    }
    for (auto fn : {dictionary_starts_with, dictionary_ends_with, dictionary_contains}) {
      auto result = fn(dict_col, target, stream, cudf::get_current_device_resource_ref());
      stream.sync();
      EXPECT_EQ(result->type().id(), type_id::BOOL8);
      EXPECT_EQ(result->size(), dict_col.size());
      EXPECT_EQ(result->null_count(), dict_col.size());
    }
  }

  auto const max_rows = std::numeric_limits<cudf::size_type>::max();
  cudf::column_view max_all_null{
    nulls->type(), max_rows, nullptr, nulls->view().null_mask(), max_rows, 0, {indices, keys}};
  EXPECT_THROW(dictionary_to_upper(max_all_null, 0, stream), std::overflow_error);
  EXPECT_THROW(dictionary_to_lower(max_all_null, 0, stream), std::overflow_error);
  EXPECT_THROW(dictionary_trim(max_all_null, 0, stream), std::overflow_error);

  cudf::string_scalar invalid_target{"X", false};
  cudf::test::strings_column_wrapper unused{"unused"};
  auto keyed = cudf::make_dictionary_column(unused, indices);
  for (auto dict_col : {nulls->view(), keyed->view()}) {
    SCOPED_TRACE(testing::Message()
                 << "keys = " << cudf::dictionary_column_view{dict_col}.keys_size());
    auto flat = cudf::dictionary::decode(dict_col);
    EXPECT_THROW(starts_with(flat->view(), invalid_target), cudf::logic_error);
    EXPECT_THROW(ends_with(flat->view(), invalid_target), cudf::logic_error);
    EXPECT_THROW(contains(flat->view(), invalid_target), cudf::logic_error);
    EXPECT_THROW(dictionary_starts_with(dict_col, invalid_target), cudf::logic_error);
    EXPECT_THROW(dictionary_ends_with(dict_col, invalid_target), cudf::logic_error);
    EXPECT_THROW(dictionary_contains(dict_col, invalid_target), cudf::logic_error);
  }

  cudf::test::strings_column_wrapper strings{"a", "b"};
  auto populated = cudf::dictionary::encode(strings);
  cudf::dictionary_column_view slice{cudf::slice(populated->view(), {1, 1})[0]};
  ASSERT_TRUE(slice.is_empty());
  ASSERT_GT(slice.keys().size(), 0);

  // Decode before slicing because decoding an empty dictionary yields type EMPTY.
  auto decoded = cudf::dictionary::decode(populated->view());
  auto flat    = cudf::slice(decoded->view(), {1, 1})[0];
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*to_upper(flat), dictionary_to_upper(slice, 2).output);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*to_lower(flat), dictionary_to_lower(slice, 2).output);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*strip(flat, side_type::BOTH, cudf::string_scalar{" "}),
                                 dictionary_trim(slice, 2).output);
  for (auto const* pattern : {&target, &invalid_target}) {
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*starts_with(flat, *pattern),
                                   *dictionary_starts_with(slice, *pattern));
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*ends_with(flat, *pattern),
                                   *dictionary_ends_with(slice, *pattern));
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*contains(flat, *pattern),
                                   *dictionary_contains(slice, *pattern));
  }

  cudf::column_view empty_strings = keys;
  for (auto dict_col : {empty->view(), encoded->view()}) {
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*starts_with(empty_strings, invalid_target),
                                   *dictionary_starts_with(dict_col, invalid_target));
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*ends_with(empty_strings, invalid_target),
                                   *dictionary_ends_with(dict_col, invalid_target));
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*contains(empty_strings, invalid_target),
                                   *dictionary_contains(dict_col, invalid_target));
  }
}

TEST_F(DictionaryStrings, SupplementaryCaseMapping)
{
  // Deseret letters have case pairs in Spark, but are outside cuDF's BMP tables.
  cudf::test::strings_column_wrapper keys{"a\U00010428", "B\U00010400"};
  fixed_width_column_wrapper<int32_t> indices{0, 1, 0};
  auto dict = cudf::make_dictionary_column(keys, indices);
  cudf::test::strings_column_wrapper upper{"A\U00010428", "B\U00010400", "A\U00010428"};
  cudf::test::strings_column_wrapper lower{"a\U00010428", "b\U00010400", "a\U00010428"};
  auto retained = dictionary_to_upper(dict->view(), 2);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(upper, *cudf::dictionary::decode(retained.output));
  auto flat = dictionary_to_lower(dict->view(), 1);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(lower, flat.output);
}

TEST_F(DictionaryStrings, TrimPreservesControlWhitespace)
{
  cudf::test::strings_column_wrapper keys{" \t hello \n ", "  \r\n  ", "\tworld\r ", "   "};
  fixed_width_column_wrapper<int32_t> indices{0, 1, 2, 3, 0};
  auto dict = cudf::make_dictionary_column(keys, indices);
  cudf::test::strings_column_wrapper expected{
    "\t hello \n", "\r\n", "\tworld\r", "", "\t hello \n"};

  auto retained = dictionary_trim(dict->view(), 4);
  ASSERT_EQ(retained.output.type().id(), type_id::DICTIONARY32);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, *cudf::dictionary::decode(retained.output));

  auto flat = dictionary_trim(dict->view(), 2);
  ASSERT_EQ(flat.output.type().id(), type_id::STRING);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, flat.output);
}

TEST_F(DictionaryStrings, CollidingRetainedKeys)
{
  cudf::test::strings_column_wrapper keys{
    "  Z ", "aB", "ab", "AB", "Éb", "éb", " a", "a ", "  a  "};
  fixed_width_column_wrapper<int32_t> indices{6, 3, 1, 2, 0, 5, 4, 7, 6, 8};
  auto dict  = cudf::make_dictionary_column(keys, indices);
  auto slice = cudf::slice(dict->view(), {1, 10})[0];

  cudf::get_default_stream().sync();
  cudf::test::get_default_stream().sync();
  cuda::stream stream{cuda::device_ref{rmm::get_current_cuda_device().value()}};
  rmm::mr::statistics_resource_adaptor output_mr{
    cudf::test::stream_checking_resource_adaptor{mr(), true, true}};

  auto check_retained = [&slice, &dict, &stream, &output_mr](auto fn, cudf::column_view expected) {
    auto result = fn(slice, 9, stream, output_mr);
    stream.sync();
    auto const bytes = output_mr.get_bytes_counter();
    EXPECT_EQ(bytes.value, result.storage->alloc_size());
    ASSERT_EQ(result.output.type().id(), type_id::DICTIONARY32);
    EXPECT_EQ(cudf::dictionary_column_view{result.output}.keys_size(), 9);
    EXPECT_EQ(result.output.offset(), slice.offset());
    EXPECT_EQ(result.output.child(0).head(), dict->view().child(0).head());
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, *cudf::dictionary::decode(result.output));
  };

  cudf::test::strings_column_wrapper expected_lower{
    "ab", "ab", "ab", "  z ", "éb", "éb", "a ", " a", "  a  "};
  cudf::test::strings_column_wrapper expected_upper{
    "AB", "AB", "AB", "  Z ", "ÉB", "ÉB", "A ", " A", "  A  "};
  cudf::test::strings_column_wrapper expected_trimmed{
    "AB", "aB", "ab", "Z", "éb", "Éb", "a", "a", "a"};

  check_retained(dictionary_to_lower, expected_lower);
  check_retained(dictionary_to_upper, expected_upper);
  check_retained(dictionary_trim, expected_trimmed);
  stream.sync();
  EXPECT_EQ(output_mr.get_bytes_counter().value, 0);
}

TEST_F(DictionaryStrings, SmallSliceOfLargeDictionary)
{
  constexpr int num_keys = 65536;
  std::vector<std::string> host_keys;
  host_keys.reserve(num_keys);
  host_keys.emplace_back(" \talpha_key_00\n ");
  host_keys.emplace_back("\rBETA_KEY_0001\t ");
  for (int i = 2; i < num_keys; ++i) {
    auto tag = std::to_string(10000 + (i % 89999));
    host_keys.emplace_back(" key_pad_" + tag + "  ");
  }
  cudf::test::strings_column_wrapper keys(host_keys.begin(), host_keys.end());

  // 512 sliced rows fill a 64-byte validity mask while staying 128x smaller than num_keys.
  std::array<int32_t, 515> ids{};
  ids.fill(2);
  ids[3] = 0;
  ids[4] = std::numeric_limits<int32_t>::max();
  ids[5] = 1;
  ids[6] = 30000;
  fixed_width_column_wrapper<int32_t> indices(
    ids.begin() + 1, ids.end(), cudf::test::iterators::null_at(3));
  auto dict  = cudf::make_dictionary_column(keys, indices);
  auto slice = cudf::slice(dict->view(), {2, 514})[0];
  auto flat  = cudf::dictionary::decode(slice);
  fixed_width_column_wrapper<int32_t> padded(ids.begin(), ids.end());
  auto child = cudf::slice(padded, {1, 515})[0];
  cudf::column_view input{slice.type(), 512, nullptr, slice.null_mask(), 1, 2, {child, keys}};

  auto exp_upper = to_upper(flat->view());
  auto exp_lower = to_lower(flat->view());
  auto exp_trim  = strip(flat->view(), side_type::BOTH, cudf::string_scalar{" "});
  cudf::string_scalar target{" \talpha"};
  auto exp_starts = starts_with(flat->view(), target);
  auto exp_ends   = ends_with(flat->view(), cudf::string_scalar{"\n "});
  auto exp_cont   = contains(flat->view(), cudf::string_scalar{"BETA_KEY"});

  cudf::string_scalar start_pat{" \talpha"};
  cudf::string_scalar end_pat{"\n "};
  cudf::string_scalar cont_pat{"BETA_KEY"};
  cudf::string_scalar invalid_target{"x", false};
  cudf::get_default_stream().sync();
  cudf::test::get_default_stream().sync();
  cuda::stream stream{cuda::device_ref{rmm::get_current_cuda_device().value()}};
  auto upstream = cudf::get_current_device_resource_ref();
  rmm::mr::callback_memory_resource checked{
    [&stream, &upstream](auto alloc_stream, auto bytes, auto alignment, auto) {
      EXPECT_EQ(alloc_stream.get(), stream.get());
      return upstream.allocate(alloc_stream, bytes, alignment);
    },
    [&upstream](auto alloc_stream, auto ptr, auto bytes, auto alignment, auto) {
      upstream.deallocate(alloc_stream, ptr, bytes, alignment);
    }};
  rmm::mr::statistics_resource_adaptor output_mr{checked};

  // Transforming or scanning all 65,536 keys would allocate >= 64 KiB (predicates) or >= 1.2 MiB
  // (transforms) of temporary or retained storage; decoding the 512-row slice first stays under
  // 48 KiB even when max_retained_keys >= num_keys.
  auto check_unary = [&input, &stream, &checked, &output_mr, num_keys](auto fn,
                                                                       cudf::column_view expected) {
    for (cudf::size_type const limit : {16, num_keys, num_keys + 1024}) {
      SCOPED_TRACE(limit);
      dictionary_string_result result;
      {
        rmm::mr::statistics_resource_adaptor temp_mr{checked};
        cudf::test::scoped_current_device_resource scoped_temp{temp_mr};
        result = fn(input, limit, stream, output_mr);
        stream.sync();
        EXPECT_LT(temp_mr.get_bytes_counter().peak, std::size_t{48 * 1024});
        EXPECT_EQ(temp_mr.get_bytes_counter().value, 0);
      }
      EXPECT_EQ(result.output.type().id(), type_id::STRING);
      EXPECT_LT(result.storage->alloc_size(), std::size_t{16 * 1024});
      EXPECT_EQ(output_mr.get_bytes_counter().value, result.storage->alloc_size());
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result.output);
    }
  };
  check_unary(dictionary_to_upper, exp_upper->view());
  check_unary(dictionary_to_lower, exp_lower->view());
  check_unary(dictionary_trim, exp_trim->view());

  auto check_pred = [&input, &stream, &checked, &output_mr](
                      auto fn, cudf::string_scalar const& pat, cudf::column_view expected) {
    std::unique_ptr<cudf::column> result;
    {
      rmm::mr::statistics_resource_adaptor temp_mr{checked};
      cudf::test::scoped_current_device_resource scoped_temp{temp_mr};
      result = fn(input, pat, stream, output_mr);
      stream.sync();
      EXPECT_LT(temp_mr.get_bytes_counter().peak, std::size_t{48 * 1024});
      EXPECT_EQ(temp_mr.get_bytes_counter().value, 0);
    }
    EXPECT_EQ(output_mr.get_bytes_counter().value, result->alloc_size());
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, *result);
  };
  check_pred(dictionary_starts_with, start_pat, exp_starts->view());
  check_pred(dictionary_ends_with, end_pat, exp_ends->view());
  check_pred(dictionary_contains, cont_pat, exp_cont->view());

  {
    rmm::mr::statistics_resource_adaptor temp_mr{checked};
    cudf::test::scoped_current_device_resource scoped_temp{temp_mr};
    EXPECT_THROW(dictionary_starts_with(input, invalid_target, stream, output_mr),
                 cudf::logic_error);
    stream.sync();
    EXPECT_EQ(temp_mr.get_bytes_counter().value, 0);
  }
  stream.sync();
  EXPECT_EQ(output_mr.get_bytes_counter().value, 0);
}

TEST_F(DictionaryStrings, UnpaddedPredicateMask)
{
  cudf::test::strings_column_wrapper keys{"alpha", "beta"};
  std::array<int32_t, 63> ids{};
  ids[32] = 1;
  fixed_width_column_wrapper<int32_t> indices(ids.begin(), ids.end());
  fixed_width_column_wrapper<int32_t> left(
    ids.begin(), ids.end(), cudf::test::iterators::nulls_at({31}));
  fixed_width_column_wrapper<int32_t> right(
    ids.begin(), ids.end(), cudf::test::iterators::nulls_at({62}));
  auto [mask, count] = cudf::bitmask_and(cudf::table_view{{left, right}});
  cudf::column_view input{
    cudf::data_type{type_id::DICTIONARY32}, 63, nullptr, mask.data(), count, 0, {indices, keys}};
  auto result = dictionary_starts_with(input, cudf::string_scalar{"b"});
  fixed_width_column_wrapper<bool> expected(
    ids.begin(), ids.end(), cudf::test::iterators::nulls_at({31, 62}));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, *result);
}

TEST_F(DictionaryStrings, AllValidKeyedPredicates)
{
  cudf::test::strings_column_wrapper keys{
    "alpha_start", "beta_mid_end", "alpha_end", "mid_beta_other", "other"};
  std::array<int32_t, 263> ids{};
  for (std::size_t idx = 0; idx < ids.size(); ++idx) {
    ids[idx] = static_cast<int32_t>((idx + 2) % 5);
  }
  ids[0] = 4;
  ids[1] = 4;
  ids[2] = 4;
  fixed_width_column_wrapper<int32_t> indices(ids.begin() + 1, ids.end());
  auto dict  = cudf::make_dictionary_column(keys, indices);
  auto slice = cudf::slice(dict->view(), {2, 262})[0];
  auto flat  = cudf::dictionary::decode(slice);
  fixed_width_column_wrapper<int32_t> padded(ids.begin(), ids.end());
  auto child = cudf::slice(padded, {1, 263})[0];
  cudf::column_view input{slice.type(), 260, nullptr, nullptr, 0, 2, {child, keys}};
  ASSERT_EQ(slice.null_count(), 0);
  ASSERT_FALSE(slice.nullable());
  ASSERT_EQ(input.null_count(), 0);
  ASSERT_FALSE(input.nullable());

  cudf::string_scalar start_pat{"alpha"};
  cudf::string_scalar end_pat{"_end"};
  cudf::string_scalar cont_pat{"beta"};
  auto exp_starts = starts_with(flat->view(), start_pat);
  auto exp_ends   = ends_with(flat->view(), end_pat);
  auto exp_cont   = contains(flat->view(), cont_pat);

  cudf::get_default_stream().sync();
  cudf::test::get_default_stream().sync();
  cuda::stream stream{cuda::device_ref{rmm::get_current_cuda_device().value()}};
  rmm::mr::statistics_resource_adaptor output_mr{
    cudf::test::stream_checking_resource_adaptor{mr(), true, true}};

  auto check_pred = [&slice, &input, &stream, &output_mr](
                      auto fn, cudf::string_scalar const& pat, cudf::column_view expected) {
    for (cudf::column_view dict_view : {slice, input}) {
      auto result = fn(dict_view, pat, stream, output_mr);
      stream.sync();
      EXPECT_EQ(result->null_count(), 0);
      EXPECT_FALSE(result->nullable());
      EXPECT_EQ(output_mr.get_bytes_counter().value, result->alloc_size());
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, *result);
    }
  };
  check_pred(dictionary_starts_with, start_pat, exp_starts->view());
  check_pred(dictionary_ends_with, end_pat, exp_ends->view());
  check_pred(dictionary_contains, cont_pat, exp_cont->view());
  EXPECT_EQ(output_mr.get_bytes_counter().value, 0);
}

TEST_F(DictionaryStrings, RejectNumericKeys)
{
  fixed_width_column_wrapper<int> numbers{1};
  for (auto rows : {0, 1}) {
    auto dict_col = cudf::dictionary::encode(cudf::slice(numbers, {0, rows})[0]);
    EXPECT_THROW(dictionary_to_lower(dict_col->view(), 1), cudf::logic_error);
    EXPECT_THROW(dictionary_contains(dict_col->view(), cudf::string_scalar{"x"}),
                 cudf::logic_error);
  }
  cudf::test::strings_column_wrapper str_keys{"a", "b"};
  fixed_width_column_wrapper<uint32_t> unsigned_indices{0};
  cudf::column_view unsigned_dict{cudf::data_type{type_id::DICTIONARY32},
                                  1,
                                  nullptr,
                                  nullptr,
                                  0,
                                  0,
                                  {unsigned_indices, str_keys}};
  cudf::string_scalar target{"a"};
  EXPECT_THROW(dictionary_starts_with(unsigned_dict, target), cudf::logic_error);
  EXPECT_THROW(dictionary_ends_with(unsigned_dict, target), cudf::logic_error);
  EXPECT_THROW(dictionary_contains(unsigned_dict, target), cudf::logic_error);
}
}  // namespace
