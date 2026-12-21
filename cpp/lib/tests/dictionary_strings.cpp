/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/iterator_utilities.hpp>

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/dictionary/dictionary_factories.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/strings/case.hpp>
#include <cudf/strings/find.hpp>
#include <cudf/strings/strip.hpp>

#include <rmm/mr/callback_memory_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <cudf_spark/dictionary_strings.hpp>

#include <array>
#include <limits>

namespace {
using namespace cudf_spark_jni;
using namespace cudf::strings;
using cudf::type_id;
using cudf::test::fixed_width_column_wrapper;
struct DictionaryStrings : cudf::test::BaseFixture {};

template <typename Index>
void check_slice()
{
  cudf::test::strings_column_wrapper keys{" a ", "ABéa", "aB", "ab", "unused"};
  // Fill a complete 64-byte validity mask so libcudf need not copy unused mask padding.
  std::array<Index, 515> ids{4, 4, 4, 2, std::numeric_limits<Index>::max(), 1, 0, 3};
  fixed_width_column_wrapper<Index> indices(
    ids.begin() + 1, ids.end(), cudf::test::iterators::null_at(3));
  auto dict  = cudf::make_dictionary_column(keys, indices);
  auto slice = cudf::slice(dict->view(), {2, 514})[0];
  auto flat  = cudf::dictionary::decode(slice);
  fixed_width_column_wrapper<Index> padded(ids.begin(), ids.end());
  auto child = cudf::slice(padded, {1, 515})[0];
  cudf::column_view input{slice.type(), 512, nullptr, slice.null_mask(), 1, 2, {child, keys}};
  cudf::string_scalar target{"a"};
  cudf::get_default_stream().sync();
  cudf::test::get_default_stream().sync();
  cuda::stream stream{cuda::device_ref{rmm::get_current_cuda_device().value()}};
  auto upstream = cudf::get_current_device_resource_ref();
  rmm::mr::callback_memory_resource resource{
    [&stream, &upstream](auto s, auto n, auto a, auto) {
      EXPECT_EQ(s.get(), stream.get());
      return upstream.allocate(s, n, a);
    },
    [&upstream](auto s, auto p, auto n, auto a, auto) { upstream.deallocate(s, p, n, a); }};
  rmm::mr::statistics_resource_adaptor output_mr{resource};
  auto unary = [&input, &stream, &output_mr, &slice, &child](auto fn, auto expected) {
    for (int limit : {4, 5}) {
      auto r = fn(input, limit, stream, output_mr);
      stream.sync();
      EXPECT_EQ(output_mr.get_bytes_counter().value, r.storage->alloc_size());
      ASSERT_EQ(r.output.type().id(), limit == 5 ? type_id::DICTIONARY32 : type_id::STRING);
      if (limit == 5) {
        EXPECT_EQ(r.output.null_mask(), slice.null_mask());
        EXPECT_EQ(r.output.child(0).head(), child.template data<Index>());
        CUDF_TEST_EXPECT_COLUMNS_EQUAL(*expected, *cudf::dictionary::decode(r.output));
      } else {
        CUDF_TEST_EXPECT_COLUMNS_EQUAL(*expected, r.output);
      }
    }
  };
  unary(dictionary_to_upper, to_upper(flat->view()));
  unary(dictionary_to_lower, to_lower(flat->view()));
  unary(dictionary_trim, strip(flat->view()));
  auto predicate = [&input, &target, &stream, &output_mr](auto fn, auto expected) {
    auto r = fn(input, target, stream, output_mr);
    stream.sync();
    EXPECT_EQ(output_mr.get_bytes_counter().value, r->alloc_size());
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*expected, *r);
  };
  predicate(dictionary_starts_with, starts_with(flat->view(), target));
  predicate(dictionary_ends_with, ends_with(flat->view(), target));
  predicate(dictionary_contains, contains(flat->view(), target));
  EXPECT_EQ(output_mr.get_bytes_counter().value, 0);
}

TEST_F(DictionaryStrings, SlicedNullable)
{
  check_slice<int8_t>();
  check_slice<int16_t>();
  check_slice<int32_t>();
}

TEST_F(DictionaryStrings, EmptyAndAllNull)
{
  auto empty = cudf::make_empty_column(type_id::DICTIONARY32);
  cudf::test::strings_column_wrapper keys{};
  auto encoded = cudf::dictionary::encode(keys);
  fixed_width_column_wrapper<int32_t> indices{{-1, -1, -1, -1}, {0, 0, 0, 0}};
  auto nulls = cudf::make_dictionary_column(keys, indices);
  cudf::column_view invalid{nulls->type(), 4, nullptr, nullptr, 0, 0, {indices, keys}};
  EXPECT_THROW(dictionary_trim(invalid, 0), cudf::logic_error);
  cudf::string_scalar target{"x"};
  for (auto d : {empty->view(), encoded->view(), nulls->view()}) {
    for (auto fn : {dictionary_to_upper, dictionary_to_lower, dictionary_trim}) {
      auto r = fn(d, 0, cudf::get_default_stream(), cudf::get_current_device_resource_ref());
      EXPECT_EQ(r.output.type().id(), type_id::STRING);
      EXPECT_EQ(r.output.size(), d.size());
      EXPECT_EQ(r.output.null_count(), d.size());
    }
    for (auto fn : {dictionary_starts_with, dictionary_ends_with, dictionary_contains}) {
      auto r = fn(d, target, cudf::get_default_stream(), cudf::get_current_device_resource_ref());
      EXPECT_EQ(r->type().id(), type_id::BOOL8);
      EXPECT_EQ(r->size(), d.size());
      EXPECT_EQ(r->null_count(), d.size());
    }
  }

  cudf::string_scalar invalid_target{"X", false};
  cudf::test::strings_column_wrapper unused{"unused"};
  auto keyed = cudf::make_dictionary_column(unused, indices);
  for (auto d : {nulls->view(), keyed->view()}) {
    SCOPED_TRACE(testing::Message() << "keys = " << cudf::dictionary_column_view{d}.keys_size());
    auto flat = cudf::dictionary::decode(d);
    EXPECT_THROW(starts_with(flat->view(), invalid_target), cudf::logic_error);
    EXPECT_THROW(ends_with(flat->view(), invalid_target), cudf::logic_error);
    EXPECT_THROW(contains(flat->view(), invalid_target), cudf::logic_error);
    EXPECT_THROW(dictionary_starts_with(d, invalid_target), cudf::logic_error);
    EXPECT_THROW(dictionary_ends_with(d, invalid_target), cudf::logic_error);
    EXPECT_THROW(dictionary_contains(d, invalid_target), cudf::logic_error);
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
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*strip(flat), dictionary_trim(slice, 2).output);
  for (auto const* t : {&target, &invalid_target}) {
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*starts_with(flat, *t), *dictionary_starts_with(slice, *t));
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*ends_with(flat, *t), *dictionary_ends_with(slice, *t));
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*contains(flat, *t), *dictionary_contains(slice, *t));
  }

  cudf::column_view empty_strings = keys;
  for (auto d : {empty->view(), encoded->view()}) {
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*starts_with(empty_strings, invalid_target),
                                   *dictionary_starts_with(d, invalid_target));
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*ends_with(empty_strings, invalid_target),
                                   *dictionary_ends_with(d, invalid_target));
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*contains(empty_strings, invalid_target),
                                   *dictionary_contains(d, invalid_target));
  }
}

TEST_F(DictionaryStrings, RejectNumericKeys)
{
  fixed_width_column_wrapper<int> numbers{1};
  for (auto n : {0, 1}) {
    auto d = cudf::dictionary::encode(cudf::slice(numbers, {0, n})[0]);
    EXPECT_THROW(dictionary_to_lower(d->view(), 1), cudf::logic_error);
    EXPECT_THROW(dictionary_contains(d->view(), cudf::string_scalar{"x"}), cudf::logic_error);
  }
}
}  // namespace
