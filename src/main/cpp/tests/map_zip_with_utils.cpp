/*
 * Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
#include <cudf_test/debug_utilities.hpp>

#include <cudf/column/column_view.hpp>
#include <cudf/copying.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/lists/lists_column_view.hpp>

#include <map_zip_with_utils.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>

using namespace cudf;
using indices_col = cudf::test::fixed_width_column_wrapper<cudf::size_type>;

constexpr test::debug_output_level verbosity{test::debug_output_level::ALL_ERRORS};

struct MapZipWithUtilsTests : public test::BaseFixture {};

TEST_F(MapZipWithUtilsTests, BasicMapZipTest)
{
  {
    auto keys1 = cudf::test::fixed_width_column_wrapper<int32_t>{1, 2, 3, 4, 5, 6};
    auto vals1 = cudf::test::fixed_width_column_wrapper<int32_t>{{48, 27, 25, 31, 351, 351},
                                                                 {1, 1, 1, 1, 1, 1}};
    auto struct_col1 =
      cudf::test::structs_column_wrapper({keys1, vals1}, {1, 1, 1, 1, 1, 1}).release();
    auto expected_unchanged_struct_col1 = cudf::column(*struct_col1);
    auto list_offsets_column =
      cudf::test::fixed_width_column_wrapper<size_type>{0, 2, 3, 5, 6}.release();
    auto num_list_rows = list_offsets_column->size() - 1;
    auto list_col1 =
      cudf::make_lists_column(num_list_rows,
                              std::move(list_offsets_column),
                              std::move(struct_col1),
                              0,
                              cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

    auto keys2 = cudf::test::fixed_width_column_wrapper<int32_t>{7, 8, 9, 10, 11, 12};
    auto vals2 = cudf::test::fixed_width_column_wrapper<int32_t>{{12, 35, 25, 31, 351, 351},
                                                                 {1, 1, 1, 1, 1, 1}};
    auto struct_col2 =
      cudf::test::structs_column_wrapper({keys2, vals2}, {1, 1, 1, 1, 1, 1}).release();
    auto expected_unchanged_struct_col2 = cudf::column(*struct_col2);
    auto list_offsets_column2 =
      cudf::test::fixed_width_column_wrapper<size_type>{0, 2, 3, 5, 6}.release();
    auto num_list_rows2 = list_offsets_column2->size() - 1;
    auto list_col2 =
      cudf::make_lists_column(num_list_rows2,
                              std::move(list_offsets_column2),
                              std::move(struct_col2),
                              0,
                              cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

    auto const k =
      cudf::test::fixed_width_column_wrapper<size_type>{1, 2, 7, 8, 3, 9, 4, 5, 10, 11, 6, 12};
    auto const v1 = cudf::test::fixed_width_column_wrapper<size_type>{
      {48, 27, 3, 4, 25, 6, 31, 351, 9, 10, 351, 12}, {1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0}};
    auto const v2 = cudf::test::fixed_width_column_wrapper<size_type>{
      {5, 6, 12, 35, 1, 25, 3, 3, 31, 351, 2, 351}, {0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1}};
    auto results = spark_rapids_jni::map_zip(cudf::lists_column_view(*list_col1),
                                             cudf::lists_column_view(*list_col2));
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
      k, cudf::lists_column_view(*results).child().child(0), verbosity);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
      v1, cudf::lists_column_view(*results).child().child(1).child(0), verbosity);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
      v2, cudf::lists_column_view(*results).child().child(1).child(1), verbosity);
  }
}

TEST_F(MapZipWithUtilsTests, NullMapTest)
{
  {
    auto keys1 = cudf::test::fixed_width_column_wrapper<int32_t>{1, 2, 3, 4, 5, 6};
    auto vals1 = cudf::test::fixed_width_column_wrapper<int32_t>{{48, 27, 25, 31, 351, 351},
                                                                 {1, 1, 1, 1, 1, 1}};
    auto struct_col1 =
      cudf::test::structs_column_wrapper({keys1, vals1}, {1, 1, 1, 1, 1, 1}).release();
    auto expected_unchanged_struct_col1 = cudf::column(*struct_col1);
    auto list_offsets_column =
      cudf::test::fixed_width_column_wrapper<size_type>{0, 2, 3, 5, 6}.release();
    auto num_list_rows = list_offsets_column->size() - 1;
    auto mask          = cudf::create_null_mask(4, cudf::mask_state::ALL_VALID);
    cudf::set_null_mask(reinterpret_cast<cudf::bitmask_type*>(mask.data()), 1, 2, false);
    auto list_col1 = cudf::make_lists_column(
      num_list_rows, std::move(list_offsets_column), std::move(struct_col1), 1, std::move(mask));

    auto keys2 = cudf::test::fixed_width_column_wrapper<int32_t>{7, 8, 9, 10, 11, 12};
    auto vals2 = cudf::test::fixed_width_column_wrapper<int32_t>{{12, 35, 25, 31, 351, 351},
                                                                 {1, 1, 1, 1, 1, 1}};
    auto struct_col2 =
      cudf::test::structs_column_wrapper({keys2, vals2}, {1, 1, 1, 1, 1, 1}).release();
    auto expected_unchanged_struct_col2 = cudf::column(*struct_col2);
    auto list_offsets_column2 =
      cudf::test::fixed_width_column_wrapper<size_type>{0, 2, 3, 5, 6}.release();
    auto num_list_rows2 = list_offsets_column2->size() - 1;
    auto list_col2 =
      cudf::make_lists_column(num_list_rows2,
                              std::move(list_offsets_column2),
                              std::move(struct_col2),
                              0,
                              cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

    auto const k = cudf::test::fixed_width_column_wrapper<size_type>{
      {1, 2, 7, 8, 4, 5, 10, 11, 6, 12}, {1, 1, 1, 1, 1, 1, 1, 1, 1, 1}};
    auto const v1 = cudf::test::fixed_width_column_wrapper<size_type>{
      {48, 27, 3, 4, 31, 351, 9, 10, 351, 12}, {1, 1, 0, 0, 1, 1, 0, 0, 1, 0}};
    auto const v2 = cudf::test::fixed_width_column_wrapper<size_type>{
      {5, 6, 12, 35, 3, 3, 31, 351, 2, 351}, {0, 0, 1, 1, 0, 0, 1, 1, 0, 1}};
    auto results = spark_rapids_jni::map_zip(cudf::lists_column_view(*list_col1),
                                             cudf::lists_column_view(*list_col2));
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
      k, cudf::lists_column_view(*results).child().child(0), verbosity);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
      v1, cudf::lists_column_view(*results).child().child(1).child(0), verbosity);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
      v2, cudf::lists_column_view(*results).child().child(1).child(1), verbosity);
    // check to see of results size and list_col1 size are the same
    EXPECT_EQ(cudf::lists_column_view(*list_col1).size(), cudf::lists_column_view(*results).size());
  }
}

TEST_F(MapZipWithUtilsTests, CharKeysTest)
{
  {
    std::initializer_list<std::string> names = {"a", "b", "c", "d", "e", "f"};
    auto keys1 = cudf::test::strings_column_wrapper{names.begin(), names.end()};
    auto vals1 = cudf::test::fixed_width_column_wrapper<int32_t>{{48, 27, 25, 31, 351, 351},
                                                                 {1, 1, 1, 1, 1, 1}};
    auto struct_col1 =
      cudf::test::structs_column_wrapper({keys1, vals1}, {1, 1, 1, 1, 1, 1}).release();
    auto list_offsets_column =
      cudf::test::fixed_width_column_wrapper<size_type>{0, 2, 3, 5, 6}.release();
    auto num_list_rows = list_offsets_column->size() - 1;
    auto list_col1 =
      cudf::make_lists_column(num_list_rows,
                              std::move(list_offsets_column),
                              std::move(struct_col1),
                              0,
                              cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

    std::initializer_list<std::string> names2 = {"g", "h", "i", "j", "k", "l"};
    auto keys2 = cudf::test::strings_column_wrapper{names2.begin(), names2.end()};
    auto vals2 = cudf::test::fixed_width_column_wrapper<int32_t>{{12, 35, 25, 31, 351, 351},
                                                                 {1, 1, 1, 1, 1, 1}};
    auto struct_col2 =
      cudf::test::structs_column_wrapper({keys2, vals2}, {1, 1, 1, 1, 1, 1}).release();
    auto expected_unchanged_struct_col2 = cudf::column(*struct_col2);
    auto list_offsets_column2 =
      cudf::test::fixed_width_column_wrapper<size_type>{0, 2, 3, 5, 6}.release();
    auto num_list_rows2 = list_offsets_column2->size() - 1;
    auto list_col2 =
      cudf::make_lists_column(num_list_rows2,
                              std::move(list_offsets_column2),
                              std::move(struct_col2),
                              0,
                              cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

    auto const k = cudf::test::strings_column_wrapper{
      "a", "b", "g", "h", "c", "i", "d", "e", "j", "k", "f", "l"};
    auto const v1 = cudf::test::fixed_width_column_wrapper<size_type>{
      {48, 27, 3, 4, 25, 6, 31, 351, 9, 31, 351, 351}, {1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0}};
    auto const v2 = cudf::test::fixed_width_column_wrapper<size_type>{
      {5, 6, 12, 35, 1, 25, 3, 3, 31, 351, 351, 351}, {0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1}};
    auto results = spark_rapids_jni::map_zip(cudf::lists_column_view(*list_col1),
                                             cudf::lists_column_view(*list_col2));
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
      k, cudf::lists_column_view(*results).child().child(0), verbosity);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
      v1, cudf::lists_column_view(*results).child().child(1).child(0), verbosity);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
      v2, cudf::lists_column_view(*results).child().child(1).child(1), verbosity);
  }
}

TEST_F(MapZipWithUtilsTests, StringKeysTest)
{
  {
    // Test with string keys and multiple rows in the list
    std::initializer_list<std::string> names1 = {
      "apple", "banana", "cherry", "date", "strawberry", "fig", "grape"};
    auto keys1 = cudf::test::strings_column_wrapper{names1.begin(), names1.end()};
    auto vals1 = cudf::test::fixed_width_column_wrapper<int32_t>{
      {100, 200, 300, 400, 500, 600, 700}, {1, 1, 1, 1, 1, 1, 1}};
    auto struct_col1 =
      cudf::test::structs_column_wrapper({keys1, vals1}, {1, 1, 1, 1, 1, 1, 1}).release();
    auto list_offsets_column1 =
      cudf::test::fixed_width_column_wrapper<size_type>{0, 2, 4, 7}.release();
    auto num_list_rows1 = list_offsets_column1->size() - 1;
    auto list_col1 =
      cudf::make_lists_column(num_list_rows1,
                              std::move(list_offsets_column1),
                              std::move(struct_col1),
                              0,
                              cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

    std::initializer_list<std::string> names2 = {
      "banana", "cherry", "date", "fig", "grape", "honeydew", "kiwi"};
    auto keys2 = cudf::test::strings_column_wrapper{names2.begin(), names2.end()};
    auto vals2 = cudf::test::fixed_width_column_wrapper<int32_t>{
      {250, 350, 450, 650, 750, 850, 950}, {1, 1, 1, 1, 1, 1, 1}};
    auto struct_col2 =
      cudf::test::structs_column_wrapper({keys2, vals2}, {1, 1, 1, 1, 1, 1, 1}).release();
    auto list_offsets_column2 =
      cudf::test::fixed_width_column_wrapper<size_type>{0, 3, 5, 7}.release();
    auto num_list_rows2 = list_offsets_column2->size() - 1;
    auto list_col2 =
      cudf::make_lists_column(num_list_rows2,
                              std::move(list_offsets_column2),
                              std::move(struct_col2),
                              0,
                              cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

    auto results  = spark_rapids_jni::map_zip(cudf::lists_column_view(*list_col1),
                                             cudf::lists_column_view(*list_col2));
    auto const k  = cudf::test::strings_column_wrapper{"apple",
                                                      "banana",
                                                      "cherry",
                                                      "date",
                                                      "cherry",
                                                      "date",
                                                      "fig",
                                                      "grape",
                                                      "strawberry",
                                                      "fig",
                                                      "grape",
                                                      "honeydew",
                                                      "kiwi"};
    auto const v1 = cudf::test::fixed_width_column_wrapper<int32_t>{
      {100, 200, 0, 0, 300, 400, 0, 0, 500, 600, 700, 0, 0},
      {1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0}};
    auto const v2 = cudf::test::fixed_width_column_wrapper<int32_t>{
      {0, 250, 350, 450, 0, 0, 650, 750, 0, 0, 0, 850, 950},
      {0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1}};
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
      k, cudf::lists_column_view(*results).child().child(0), verbosity);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
      v1, cudf::lists_column_view(*results).child().child(1).child(0), verbosity);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
      v2, cudf::lists_column_view(*results).child().child(1).child(1), verbosity);
  }
}

TEST_F(MapZipWithUtilsTests, OneEmptyMapTest)
{
  {
    // Test with one empty map and one non-empty map
    auto keys1       = cudf::test::fixed_width_column_wrapper<int32_t>{1, 2, 3};
    auto vals1       = cudf::test::fixed_width_column_wrapper<int32_t>{{10, 20, 30}, {1, 1, 1}};
    auto struct_col1 = cudf::test::structs_column_wrapper({keys1, vals1}, {1, 1, 1}).release();
    auto list_offsets_column1 =
      cudf::test::fixed_width_column_wrapper<size_type>{0, 2, 3}.release();
    auto list_col1 =
      cudf::make_lists_column(2,
                              std::move(list_offsets_column1),
                              std::move(struct_col1),
                              0,
                              cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

    auto keys2       = cudf::test::fixed_width_column_wrapper<int32_t>{};
    auto vals2       = cudf::test::fixed_width_column_wrapper<int32_t>{};
    auto struct_col2 = cudf::test::structs_column_wrapper({keys2, vals2}).release();
    auto list_offsets_column2 =
      cudf::test::fixed_width_column_wrapper<size_type>{0, 0, 0}.release();
    auto list_col2 =
      cudf::make_lists_column(2,
                              std::move(list_offsets_column2),
                              std::move(struct_col2),
                              0,
                              cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

    auto results = spark_rapids_jni::map_zip(cudf::lists_column_view(*list_col1),
                                             cudf::lists_column_view(*list_col2));

    auto const k  = cudf::test::fixed_width_column_wrapper<int32_t>{1, 2, 3};
    auto const v1 = cudf::test::fixed_width_column_wrapper<int32_t>{{10, 20, 30}, {1, 1, 1}};
    auto const v2 = cudf::test::fixed_width_column_wrapper<int32_t>{{0, 0, 0}, {0, 0, 0}};
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
      k, cudf::lists_column_view(*results).child().child(0), verbosity);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
      v1, cudf::lists_column_view(*results).child().child(1).child(0), verbosity);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
      v2, cudf::lists_column_view(*results).child().child(1).child(1), verbosity);
  }
}

TEST_F(MapZipWithUtilsTests, OverlappingKeysTest)
{
  {
    // Test with overlapping keys between maps
    auto keys1 = cudf::test::fixed_width_column_wrapper<int32_t>{1, 2, 3, 4};
    auto vals1 =
      cudf::test::fixed_width_column_wrapper<int32_t>{{100, 200, 300, 400}, {1, 1, 1, 1}};
    auto struct_col1 = cudf::test::structs_column_wrapper({keys1, vals1}, {1, 1, 1, 1}).release();
    auto list_offsets_column1 = cudf::test::fixed_width_column_wrapper<size_type>{0, 4}.release();
    auto list_col1 =
      cudf::make_lists_column(1,
                              std::move(list_offsets_column1),
                              std::move(struct_col1),
                              0,
                              cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

    auto keys2 = cudf::test::fixed_width_column_wrapper<int32_t>{2, 3, 5, 6};
    auto vals2 =
      cudf::test::fixed_width_column_wrapper<int32_t>{{250, 350, 500, 600}, {1, 1, 1, 1}};
    auto struct_col2 = cudf::test::structs_column_wrapper({keys2, vals2}, {1, 1, 1, 1}).release();
    auto list_offsets_column2 = cudf::test::fixed_width_column_wrapper<size_type>{0, 4}.release();
    auto list_col2 =
      cudf::make_lists_column(1,
                              std::move(list_offsets_column2),
                              std::move(struct_col2),
                              0,
                              cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

    auto results = spark_rapids_jni::map_zip(cudf::lists_column_view(*list_col1),
                                             cudf::lists_column_view(*list_col2));

    auto const k  = cudf::test::fixed_width_column_wrapper<int32_t>{1, 2, 3, 4, 5, 6};
    auto const v1 = cudf::test::fixed_width_column_wrapper<int32_t>{{100, 200, 300, 400, 0, 0},
                                                                    {1, 1, 1, 1, 0, 0}};
    auto const v2 = cudf::test::fixed_width_column_wrapper<int32_t>{{0, 250, 350, 0, 500, 600},
                                                                    {0, 1, 1, 0, 1, 1}};
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
      k, cudf::lists_column_view(*results).child().child(0), verbosity);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
      v1, cudf::lists_column_view(*results).child().child(1).child(0), verbosity);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
      v2, cudf::lists_column_view(*results).child().child(1).child(1), verbosity);
  }
}

TEST_F(MapZipWithUtilsTests, NonOverlappingKeysTest)
{
  {
    // Test with completely non-overlapping keys
    auto keys1       = cudf::test::fixed_width_column_wrapper<int32_t>{1, 2, 3};
    auto vals1       = cudf::test::fixed_width_column_wrapper<int32_t>{{10, 20, 30}, {1, 1, 1}};
    auto struct_col1 = cudf::test::structs_column_wrapper({keys1, vals1}, {1, 1, 1}).release();
    auto list_offsets_column1 = cudf::test::fixed_width_column_wrapper<size_type>{0, 3}.release();
    auto list_col1 =
      cudf::make_lists_column(1,
                              std::move(list_offsets_column1),
                              std::move(struct_col1),
                              0,
                              cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

    auto keys2       = cudf::test::fixed_width_column_wrapper<int32_t>{4, 5, 6};
    auto vals2       = cudf::test::fixed_width_column_wrapper<int32_t>{{40, 50, 60}, {1, 1, 1}};
    auto struct_col2 = cudf::test::structs_column_wrapper({keys2, vals2}, {1, 1, 1}).release();
    auto list_offsets_column2 = cudf::test::fixed_width_column_wrapper<size_type>{0, 3}.release();
    auto list_col2 =
      cudf::make_lists_column(1,
                              std::move(list_offsets_column2),
                              std::move(struct_col2),
                              0,
                              cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

    auto results = spark_rapids_jni::map_zip(cudf::lists_column_view(*list_col1),
                                             cudf::lists_column_view(*list_col2));

    auto const k = cudf::test::fixed_width_column_wrapper<int32_t>{1, 2, 3, 4, 5, 6};
    auto const v1 =
      cudf::test::fixed_width_column_wrapper<int32_t>{{10, 20, 30, 0, 0, 0}, {1, 1, 1, 0, 0, 0}};
    auto const v2 =
      cudf::test::fixed_width_column_wrapper<int32_t>{{0, 0, 0, 40, 50, 60}, {0, 0, 0, 1, 1, 1}};
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
      k, cudf::lists_column_view(*results).child().child(0), verbosity);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
      v1, cudf::lists_column_view(*results).child().child(1).child(0), verbosity);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
      v2, cudf::lists_column_view(*results).child().child(1).child(1), verbosity);
  }
}

TEST_F(MapZipWithUtilsTests, MultipleRowsTest)
{
  {
    // Test with multiple rows (multiple maps)
    auto keys1 = cudf::test::fixed_width_column_wrapper<int32_t>{1, 2, 3, 4, 5};
    auto vals1 =
      cudf::test::fixed_width_column_wrapper<int32_t>{{10, 20, 30, 40, 50}, {1, 1, 1, 1, 1}};
    auto struct_col1 =
      cudf::test::structs_column_wrapper({keys1, vals1}, {1, 1, 1, 1, 1}).release();
    auto list_offsets_column1 = cudf::test::fixed_width_column_wrapper<size_type>{0, 2, 5}
                                  .release();  // 2 rows: [1,2], [3,4,5]
    auto list_col1 =
      cudf::make_lists_column(2,
                              std::move(list_offsets_column1),
                              std::move(struct_col1),
                              0,
                              cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

    auto keys2 = cudf::test::fixed_width_column_wrapper<int32_t>{2, 3, 4, 6, 7};
    auto vals2 =
      cudf::test::fixed_width_column_wrapper<int32_t>{{25, 35, 45, 65, 75}, {1, 1, 1, 1, 1}};
    auto struct_col2 =
      cudf::test::structs_column_wrapper({keys2, vals2}, {1, 1, 1, 1, 1}).release();
    auto list_offsets_column2 = cudf::test::fixed_width_column_wrapper<size_type>{0, 3, 5}
                                  .release();  // 2 rows: [2,3,4], [6,7]
    auto list_col2 =
      cudf::make_lists_column(2,
                              std::move(list_offsets_column2),
                              std::move(struct_col2),
                              0,
                              cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

    auto results = spark_rapids_jni::map_zip(cudf::lists_column_view(*list_col1),
                                             cudf::lists_column_view(*list_col2));

    auto const k  = cudf::test::fixed_width_column_wrapper<int32_t>{1, 2, 3, 4, 3, 4, 5, 6, 7};
    auto const v1 = cudf::test::fixed_width_column_wrapper<int32_t>{
      {10, 20, 0, 0, 30, 40, 50, 0, 0}, {1, 1, 0, 0, 1, 1, 1, 0, 0}};
    auto const v2 = cudf::test::fixed_width_column_wrapper<int32_t>{
      {0, 25, 35, 45, 0, 0, 0, 65, 75}, {0, 1, 1, 1, 0, 0, 0, 1, 1}};
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
      k, cudf::lists_column_view(*results).child().child(0), verbosity);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
      v1, cudf::lists_column_view(*results).child().child(1).child(0), verbosity);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
      v2, cudf::lists_column_view(*results).child().child(1).child(1), verbosity);
  }
}

TEST_F(MapZipWithUtilsTests, SingleElementMapsTest)
{
  {
    // Test with single element maps
    auto keys1                = cudf::test::fixed_width_column_wrapper<int32_t>{1};
    auto vals1                = cudf::test::fixed_width_column_wrapper<int32_t>{{100}, {1}};
    auto struct_col1          = cudf::test::structs_column_wrapper({keys1, vals1}, {1}).release();
    auto list_offsets_column1 = cudf::test::fixed_width_column_wrapper<size_type>{0, 1}.release();
    auto list_col1 =
      cudf::make_lists_column(1,
                              std::move(list_offsets_column1),
                              std::move(struct_col1),
                              0,
                              cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

    auto keys2                = cudf::test::fixed_width_column_wrapper<int32_t>{2};
    auto vals2                = cudf::test::fixed_width_column_wrapper<int32_t>{{200}, {1}};
    auto struct_col2          = cudf::test::structs_column_wrapper({keys2, vals2}, {1}).release();
    auto list_offsets_column2 = cudf::test::fixed_width_column_wrapper<size_type>{0, 1}.release();
    auto list_col2 =
      cudf::make_lists_column(1,
                              std::move(list_offsets_column2),
                              std::move(struct_col2),
                              0,
                              cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

    auto results = spark_rapids_jni::map_zip(cudf::lists_column_view(*list_col1),
                                             cudf::lists_column_view(*list_col2));

    auto const k  = cudf::test::fixed_width_column_wrapper<int32_t>{1, 2};
    auto const v1 = cudf::test::fixed_width_column_wrapper<int32_t>{{100, 0}, {1, 0}};
    auto const v2 = cudf::test::fixed_width_column_wrapper<int32_t>{{0, 200}, {0, 1}};
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
      k, cudf::lists_column_view(*results).child().child(0), verbosity);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
      v1, cudf::lists_column_view(*results).child().child(1).child(0), verbosity);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
      v2, cudf::lists_column_view(*results).child().child(1).child(1), verbosity);
  }
}

TEST_F(MapZipWithUtilsTests, IdenticalKeysTest)
{
  {
    // Test with identical keys in both maps
    auto keys1       = cudf::test::fixed_width_column_wrapper<int32_t>{1, 2, 3};
    auto vals1       = cudf::test::fixed_width_column_wrapper<int32_t>{{100, 200, 300}, {1, 1, 1}};
    auto struct_col1 = cudf::test::structs_column_wrapper({keys1, vals1}, {1, 1, 1}).release();
    auto list_offsets_column1 = cudf::test::fixed_width_column_wrapper<size_type>{0, 3}.release();
    auto list_col1 =
      cudf::make_lists_column(1,
                              std::move(list_offsets_column1),
                              std::move(struct_col1),
                              0,
                              cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

    auto keys2       = cudf::test::fixed_width_column_wrapper<int32_t>{1, 2, 3};
    auto vals2       = cudf::test::fixed_width_column_wrapper<int32_t>{{150, 250, 350}, {1, 1, 1}};
    auto struct_col2 = cudf::test::structs_column_wrapper({keys2, vals2}, {1, 1, 1}).release();
    auto list_offsets_column2 = cudf::test::fixed_width_column_wrapper<size_type>{0, 3}.release();
    auto list_col2 =
      cudf::make_lists_column(1,
                              std::move(list_offsets_column2),
                              std::move(struct_col2),
                              0,
                              cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

    auto results = spark_rapids_jni::map_zip(cudf::lists_column_view(*list_col1),
                                             cudf::lists_column_view(*list_col2));

    auto const k  = cudf::test::fixed_width_column_wrapper<int32_t>{1, 2, 3};
    auto const v1 = cudf::test::fixed_width_column_wrapper<int32_t>{{100, 200, 300}, {1, 1, 1}};
    auto const v2 = cudf::test::fixed_width_column_wrapper<int32_t>{{150, 250, 350}, {1, 1, 1}};
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
      k, cudf::lists_column_view(*results).child().child(0), verbosity);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
      v1, cudf::lists_column_view(*results).child().child(1).child(0), verbosity);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
      v2, cudf::lists_column_view(*results).child().child(1).child(1), verbosity);
  }
}

TEST_F(MapZipWithUtilsTests, LargeMapsTest)
{
  {
    // Test with larger maps
    auto keys1 = cudf::test::fixed_width_column_wrapper<int32_t>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    auto vals1 =
      cudf::test::fixed_width_column_wrapper<int32_t>{{10, 20, 30, 40, 50, 60, 70, 80, 90, 100}};
    auto struct_col1 = cudf::test::structs_column_wrapper({keys1, vals1}).release();
    auto list_offsets_column1 =
      cudf::test::fixed_width_column_wrapper<size_type>{0, 3, 4, 6, 6, 10}.release();
    auto list_col1 =
      cudf::make_lists_column(5,
                              std::move(list_offsets_column1),
                              std::move(struct_col1),
                              0,
                              cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

    auto keys2 =
      cudf::test::fixed_width_column_wrapper<int32_t>{3, 11, 12, 13, 4, 5, 6, 7, 9, 8, 14, 15};
    auto vals2 = cudf::test::fixed_width_column_wrapper<int32_t>{
      {55, 66, 77, 88, 99, 110, 121, 132, 143, 154, 163, 189}};
    auto struct_col2 = cudf::test::structs_column_wrapper({keys2, vals2}).release();
    auto list_offsets_column2 =
      cudf::test::fixed_width_column_wrapper<size_type>{0, 4, 5, 8, 8, 12}.release();
    auto list_col2 =
      cudf::make_lists_column(5,
                              std::move(list_offsets_column2),
                              std::move(struct_col2),
                              0,
                              cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

    auto results = spark_rapids_jni::map_zip(cudf::lists_column_view(*list_col1),
                                             cudf::lists_column_view(*list_col2));

    auto const k = cudf::test::fixed_width_column_wrapper<int32_t>{
      1, 2, 3, 11, 12, 13, 4, 5, 6, 7, 7, 8, 9, 10, 14, 15};
    auto const v1 = cudf::test::fixed_width_column_wrapper<int32_t>{
      {10, 20, 30, 0, 0, 0, 40, 50, 60, 0, 70, 80, 90, 100, 0, 0},
      {1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 1, 1, 0, 0}};
    auto const v2 = cudf::test::fixed_width_column_wrapper<int32_t>{
      {0, 0, 55, 66, 77, 88, 99, 110, 121, 132, 0, 154, 143, 0, 163, 189},
      {0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 0, 1, 1}};
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
      k, cudf::lists_column_view(*results).child().child(0), verbosity);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
      v1, cudf::lists_column_view(*results).child().child(1).child(0), verbosity);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
      v2, cudf::lists_column_view(*results).child().child(1).child(1), verbosity);
  }
}

namespace {

// Builds a LIST<STRUCT<key,value>> column ("map") from flattened key/value
// children and per-row offsets. Non-empty `row_validity` marks which rows are
// valid; false entries produce null map rows.
std::unique_ptr<cudf::column> make_map_column(std::unique_ptr<cudf::column> keys_child,
                                              std::unique_ptr<cudf::column> vals_child,
                                              std::vector<cudf::size_type> const& offsets,
                                              std::vector<bool> const& row_validity = {})
{
  std::vector<std::unique_ptr<cudf::column>> struct_children;
  struct_children.push_back(std::move(keys_child));
  struct_children.push_back(std::move(vals_child));
  auto struct_col = cudf::test::structs_column_wrapper(std::move(struct_children)).release();
  auto offsets_col =
    cudf::test::fixed_width_column_wrapper<cudf::size_type>(offsets.begin(), offsets.end())
      .release();
  auto const num_rows =
    offsets.empty() ? cudf::size_type{0} : static_cast<cudf::size_type>(offsets.size()) - 1;
  auto [null_mask, null_count] = [&] {
    if (row_validity.empty()) {
      return std::make_pair(cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED),
                            cudf::size_type{0});
    }
    return cudf::test::detail::make_null_mask(row_validity.begin(), row_validity.end());
  }();
  return cudf::make_lists_column(
    num_rows, std::move(offsets_col), std::move(struct_col), null_count, std::move(null_mask));
}

// Builds a LIST<UINT8> column ("binary") from a vector of byte strings.
std::unique_ptr<cudf::column> make_binary_column(std::vector<std::vector<uint8_t>> const& values)
{
  std::vector<cudf::size_type> offsets{0};
  std::vector<uint8_t> data;
  for (auto const& value : values) {
    data.insert(data.end(), value.begin(), value.end());
    offsets.push_back(static_cast<cudf::size_type>(data.size()));
  }
  auto offsets_col =
    cudf::test::fixed_width_column_wrapper<cudf::size_type>(offsets.begin(), offsets.end())
      .release();
  auto data_col =
    cudf::test::fixed_width_column_wrapper<uint8_t>(data.begin(), data.end()).release();
  return cudf::make_lists_column(static_cast<cudf::size_type>(values.size()),
                                 std::move(offsets_col),
                                 std::move(data_col),
                                 0,
                                 cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
}

// Verifies a map_zip result column: the list offsets, the row validity mask,
// and the flattened keys / v1 / v2 children (including their own null masks).
void expect_map_result(cudf::column_view const& results,
                       std::vector<cudf::size_type> const& expected_offsets,
                       column_view const& expected_keys,
                       column_view const& expected_v1,
                       column_view const& expected_v2,
                       std::vector<bool> const& expected_row_validity = {})
{
  auto const result_list          = cudf::lists_column_view(results);
  auto const expected_offsets_col = cudf::test::fixed_width_column_wrapper<cudf::size_type>(
    expected_offsets.begin(), expected_offsets.end());
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result_list.offsets(), expected_offsets_col, verbosity);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result_list.child().child(0), expected_keys, verbosity);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
    result_list.child().child(1).child(0), expected_v1, verbosity);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
    result_list.child().child(1).child(1), expected_v2, verbosity);

  auto const expected_null_count = static_cast<cudf::size_type>(
    std::count(expected_row_validity.begin(), expected_row_validity.end(), false));
  EXPECT_EQ(results.null_count(), expected_null_count);
  if (!expected_row_validity.empty()) {
    auto const mask = cudf::test::bitmask_to_host(results);
    ASSERT_GE(mask.size() * 32, expected_row_validity.size())
      << "result column is missing a null mask";
    for (size_type i = 0; i < static_cast<size_type>(expected_row_validity.size()); ++i) {
      auto const actual = (mask[i / 32] & (bitmask_type{1} << (i % 32))) != 0;
      EXPECT_EQ(actual, expected_row_validity[i]) << "row " << i << " validity mismatch";
    }
  }
}

}  // namespace

TEST_F(MapZipWithUtilsTests, ModuloIndexBugTest)
{
  {
    // Regression test for https://github.com/NVIDIA/cudf-spark/issues/17281:
    // row 0 has a single key/value while row 1 has five in both maps. The old
    // index math (`idx % d_values_sizes_offsets[d_key_index[idx]]`) attached
    // row 1's values to the wrong keys.
    auto keys1     = cudf::test::fixed_width_column_wrapper<int32_t>{1, 10, 20, 30, 40, 50};
    auto vals1     = cudf::test::fixed_width_column_wrapper<int32_t>{10, 1, 2, 3, 4, 5};
    auto list_col1 = make_map_column(keys1.release(), vals1.release(), {0, 1, 6});

    auto keys2     = cudf::test::fixed_width_column_wrapper<int32_t>{1, 50, 30, 10, 60, 20};
    auto vals2     = cudf::test::fixed_width_column_wrapper<int32_t>{100, 50, 30, 10, 60, 20};
    auto list_col2 = make_map_column(keys2.release(), vals2.release(), {0, 1, 6});

    auto results = spark_rapids_jni::map_zip(cudf::lists_column_view(*list_col1),
                                             cudf::lists_column_view(*list_col2));

    auto const expected_keys =
      cudf::test::fixed_width_column_wrapper<int32_t>{1, 10, 20, 30, 40, 50, 60};
    auto const expected_v1 = cudf::test::fixed_width_column_wrapper<int32_t>{{10, 1, 2, 3, 4, 5, 0},
                                                                             {1, 1, 1, 1, 1, 1, 0}};
    auto const expected_v2 = cudf::test::fixed_width_column_wrapper<int32_t>{
      {100, 10, 20, 30, 0, 50, 60}, {1, 1, 1, 1, 0, 1, 1}};
    expect_map_result(results->view(), {0, 1, 7}, expected_keys, expected_v1, expected_v2);
  }
}

TEST_F(MapZipWithUtilsTests, ZeroOffsetRowFollowedByNonEmptyTest)
{
  {
    // Row 0's map1 is empty while row 1 is not: the first search key of row 1
    // gets a zero values_sizes_offsets prefix even though its row has compares.
    auto keys1     = cudf::test::fixed_width_column_wrapper<int32_t>{2, 3};
    auto vals1     = cudf::test::fixed_width_column_wrapper<int32_t>{20, 30};
    auto list_col1 = make_map_column(keys1.release(), vals1.release(), {0, 0, 2});

    auto keys2     = cudf::test::fixed_width_column_wrapper<int32_t>{1, 3, 4};
    auto vals2     = cudf::test::fixed_width_column_wrapper<int32_t>{10, 300, 400};
    auto list_col2 = make_map_column(keys2.release(), vals2.release(), {0, 1, 3});

    auto results = spark_rapids_jni::map_zip(cudf::lists_column_view(*list_col1),
                                             cudf::lists_column_view(*list_col2));

    auto const expected_keys = cudf::test::fixed_width_column_wrapper<int32_t>{1, 2, 3, 4};
    auto const expected_v1 =
      cudf::test::fixed_width_column_wrapper<int32_t>{{0, 20, 30, 0}, {0, 1, 1, 0}};
    auto const expected_v2 =
      cudf::test::fixed_width_column_wrapper<int32_t>{{10, 0, 300, 400}, {1, 0, 1, 1}};
    expect_map_result(results->view(), {0, 1, 4}, expected_keys, expected_v1, expected_v2);
  }
  {
    // Row 0's map1 is null while map2's row 0 is non-empty: for the map2 side of
    // indices_of, row 1's first key has values_sizes_offsets == 0 while
    // search_values.offsets[1] == 1, which used to index the wrong flattened row.
    auto keys1     = cudf::test::fixed_width_column_wrapper<int32_t>{7, 8};
    auto vals1     = cudf::test::fixed_width_column_wrapper<int32_t>{70, 80};
    auto list_col1 = make_map_column(keys1.release(), vals1.release(), {0, 0, 2}, {false, true});

    auto keys2     = cudf::test::fixed_width_column_wrapper<int32_t>{99, 8, 9};
    auto vals2     = cudf::test::fixed_width_column_wrapper<int32_t>{999, 800, 900};
    auto list_col2 = make_map_column(keys2.release(), vals2.release(), {0, 1, 3});

    auto results = spark_rapids_jni::map_zip(cudf::lists_column_view(*list_col1),
                                             cudf::lists_column_view(*list_col2));

    auto const expected_keys = cudf::test::fixed_width_column_wrapper<int32_t>{7, 8, 9};
    auto const expected_v1 =
      cudf::test::fixed_width_column_wrapper<int32_t>{{70, 80, 0}, {1, 1, 0}};
    auto const expected_v2 =
      cudf::test::fixed_width_column_wrapper<int32_t>{{0, 800, 900}, {0, 1, 1}};
    expect_map_result(
      results->view(), {0, 0, 3}, expected_keys, expected_v1, expected_v2, {false, true});
  }
}

TEST_F(MapZipWithUtilsTests, SlicedInputColumnsTest)
{
  {
    // Both inputs are 3-row maps sliced to rows [1, 3) before zipping; the
    // sliced offsets must still map keys to the right values.
    auto keys1     = cudf::test::fixed_width_column_wrapper<int32_t>{100, 1, 2, 3, 4};
    auto vals1     = cudf::test::fixed_width_column_wrapper<int32_t>{1, 10, 20, 30, 40};
    auto list_col1 = make_map_column(keys1.release(), vals1.release(), {0, 1, 3, 5});

    auto keys2     = cudf::test::fixed_width_column_wrapper<int32_t>{200, 2, 5, 4};
    auto vals2     = cudf::test::fixed_width_column_wrapper<int32_t>{2, 200, 500, 400};
    auto list_col2 = make_map_column(keys2.release(), vals2.release(), {0, 1, 3, 4});

    auto const sliced1 = cudf::slice(list_col1->view(), {1, 3})[0];
    auto const sliced2 = cudf::slice(list_col2->view(), {1, 3})[0];

    auto results =
      spark_rapids_jni::map_zip(cudf::lists_column_view(sliced1), cudf::lists_column_view(sliced2));

    auto const expected_keys = cudf::test::fixed_width_column_wrapper<int32_t>{1, 2, 5, 3, 4};
    auto const expected_v1 =
      cudf::test::fixed_width_column_wrapper<int32_t>{{10, 20, 0, 30, 40}, {1, 1, 0, 1, 1}};
    auto const expected_v2 =
      cudf::test::fixed_width_column_wrapper<int32_t>{{0, 200, 500, 0, 400}, {0, 1, 1, 0, 1}};
    expect_map_result(results->view(), {0, 3, 5}, expected_keys, expected_v1, expected_v2);
  }
}

TEST_F(MapZipWithUtilsTests, NestedBinaryKeysTest)
{
  {
    // Reproduces https://github.com/NVIDIA/cudf-spark/issues/16858: map keys are
    // LIST<UINT8> (binary) values.
    auto keys1_col = make_binary_column({{0x01, 0x02}, {0x02, 0x01}, {0x01, 0x03}});
    auto vals1     = cudf::test::fixed_width_column_wrapper<int32_t>{4, 5, 8};
    auto list_col1 = make_map_column(std::move(keys1_col), vals1.release(), {0, 3});

    auto keys2_col = make_binary_column({{0x02, 0x01}, {0x01, 0x02}, {0x01, 0x01}});
    auto vals2     = cudf::test::fixed_width_column_wrapper<int32_t>{7, 3, 6};
    auto list_col2 = make_map_column(std::move(keys2_col), vals2.release(), {0, 3});

    auto results = spark_rapids_jni::map_zip(cudf::lists_column_view(*list_col1),
                                             cudf::lists_column_view(*list_col2));

    auto expected_keys_col =
      make_binary_column({{0x01, 0x02}, {0x02, 0x01}, {0x01, 0x03}, {0x01, 0x01}});
    auto const expected_v1 =
      cudf::test::fixed_width_column_wrapper<int32_t>{{4, 5, 8, 0}, {1, 1, 1, 0}};
    auto const expected_v2 =
      cudf::test::fixed_width_column_wrapper<int32_t>{{3, 7, 0, 6}, {1, 1, 0, 1}};
    expect_map_result(results->view(), {0, 4}, expected_keys_col->view(), expected_v1, expected_v2);
  }
}

TEST_F(MapZipWithUtilsTests, NestedStructAndListKeysTest)
{
  {
    // STRUCT<INT32, STRING> keys across two rows with overlapping keys.
    auto keys1_int = cudf::test::fixed_width_column_wrapper<int32_t>{1, 2, 3};
    auto keys1_str = cudf::test::strings_column_wrapper{"a", "b", "c"};
    auto keys1_col = cudf::test::structs_column_wrapper({keys1_int, keys1_str}).release();
    auto vals1     = cudf::test::fixed_width_column_wrapper<int32_t>{10, 20, 30};
    auto list_col1 = make_map_column(std::move(keys1_col), vals1.release(), {0, 2, 3});

    auto keys2_int = cudf::test::fixed_width_column_wrapper<int32_t>{2, 4, 3, 5};
    auto keys2_str = cudf::test::strings_column_wrapper{"b", "d", "c", "e"};
    auto keys2_col = cudf::test::structs_column_wrapper({keys2_int, keys2_str}).release();
    auto vals2     = cudf::test::fixed_width_column_wrapper<int32_t>{200, 400, 300, 500};
    auto list_col2 = make_map_column(std::move(keys2_col), vals2.release(), {0, 2, 4});

    auto results = spark_rapids_jni::map_zip(cudf::lists_column_view(*list_col1),
                                             cudf::lists_column_view(*list_col2));

    auto exp_keys_int = cudf::test::fixed_width_column_wrapper<int32_t>{1, 2, 4, 3, 5};
    auto exp_keys_str = cudf::test::strings_column_wrapper{"a", "b", "d", "c", "e"};
    auto expected_keys_col =
      cudf::test::structs_column_wrapper({exp_keys_int, exp_keys_str}).release();
    auto const expected_v1 =
      cudf::test::fixed_width_column_wrapper<int32_t>{{10, 20, 0, 30, 0}, {1, 1, 0, 1, 0}};
    auto const expected_v2 =
      cudf::test::fixed_width_column_wrapper<int32_t>{{0, 200, 400, 300, 500}, {0, 1, 1, 1, 1}};
    expect_map_result(
      results->view(), {0, 3, 5}, expected_keys_col->view(), expected_v1, expected_v2);
  }
  {
    // LIST<INT32> keys across two rows with overlapping keys.
    auto keys1_col = cudf::make_lists_column(
      3,
      cudf::test::fixed_width_column_wrapper<cudf::size_type>{0, 2, 3, 5}.release(),
      cudf::test::fixed_width_column_wrapper<int32_t>{1, 2, 3, 4, 5}.release(),
      0,
      cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
    auto vals1     = cudf::test::fixed_width_column_wrapper<int32_t>{10, 20, 30};
    auto list_col1 = make_map_column(std::move(keys1_col), vals1.release(), {0, 2, 3});

    auto keys2_col = cudf::make_lists_column(
      3,
      cudf::test::fixed_width_column_wrapper<cudf::size_type>{0, 1, 3, 5}.release(),
      cudf::test::fixed_width_column_wrapper<int32_t>{3, 6, 7, 4, 5}.release(),
      0,
      cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
    auto vals2     = cudf::test::fixed_width_column_wrapper<int32_t>{200, 400, 300};
    auto list_col2 = make_map_column(std::move(keys2_col), vals2.release(), {0, 2, 3});

    auto results = spark_rapids_jni::map_zip(cudf::lists_column_view(*list_col1),
                                             cudf::lists_column_view(*list_col2));

    auto expected_keys_col = cudf::make_lists_column(
      4,
      cudf::test::fixed_width_column_wrapper<cudf::size_type>{0, 2, 3, 5, 7}.release(),
      cudf::test::fixed_width_column_wrapper<int32_t>{1, 2, 3, 6, 7, 4, 5}.release(),
      0,
      cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
    auto const expected_v1 =
      cudf::test::fixed_width_column_wrapper<int32_t>{{10, 20, 0, 30}, {1, 1, 0, 1}};
    auto const expected_v2 =
      cudf::test::fixed_width_column_wrapper<int32_t>{{0, 200, 400, 300}, {0, 1, 1, 1}};
    expect_map_result(
      results->view(), {0, 3, 4}, expected_keys_col->view(), expected_v1, expected_v2);
  }
}

TEST_F(MapZipWithUtilsTests, FloatingPointSpecialKeysTest)
{
  {
    // float keys: -0.0 and +0.0 compare equal, and NaN keys match each other.
    auto const nan_f = std::numeric_limits<float>::quiet_NaN();
    auto keys1       = cudf::test::fixed_width_column_wrapper<float>{-0.0f, 1.5f, nan_f};
    auto vals1       = cudf::test::fixed_width_column_wrapper<int32_t>{1, 3, 2};
    auto list_col1   = make_map_column(keys1.release(), vals1.release(), {0, 3});

    auto keys2     = cudf::test::fixed_width_column_wrapper<float>{0.0f, 2.5f, nan_f};
    auto vals2     = cudf::test::fixed_width_column_wrapper<int32_t>{10, 30, 20};
    auto list_col2 = make_map_column(keys2.release(), vals2.release(), {0, 3});

    auto results = spark_rapids_jni::map_zip(cudf::lists_column_view(*list_col1),
                                             cudf::lists_column_view(*list_col2));

    auto const expected_keys =
      cudf::test::fixed_width_column_wrapper<float>{-0.0f, 1.5f, nan_f, 2.5f};
    auto const expected_v1 =
      cudf::test::fixed_width_column_wrapper<int32_t>{{1, 3, 2, 0}, {1, 1, 1, 0}};
    auto const expected_v2 =
      cudf::test::fixed_width_column_wrapper<int32_t>{{10, 0, 20, 30}, {1, 0, 1, 1}};
    expect_map_result(results->view(), {0, 4}, expected_keys, expected_v1, expected_v2);
  }
  {
    // Same coverage with double keys.
    auto const nan_d = std::numeric_limits<double>::quiet_NaN();
    auto keys1       = cudf::test::fixed_width_column_wrapper<double>{-0.0, 1.5, nan_d};
    auto vals1       = cudf::test::fixed_width_column_wrapper<int32_t>{1, 3, 2};
    auto list_col1   = make_map_column(keys1.release(), vals1.release(), {0, 3});

    auto keys2     = cudf::test::fixed_width_column_wrapper<double>{0.0, 2.5, nan_d};
    auto vals2     = cudf::test::fixed_width_column_wrapper<int32_t>{10, 30, 20};
    auto list_col2 = make_map_column(keys2.release(), vals2.release(), {0, 3});

    auto results = spark_rapids_jni::map_zip(cudf::lists_column_view(*list_col1),
                                             cudf::lists_column_view(*list_col2));

    auto const expected_keys =
      cudf::test::fixed_width_column_wrapper<double>{-0.0, 1.5, nan_d, 2.5};
    auto const expected_v1 =
      cudf::test::fixed_width_column_wrapper<int32_t>{{1, 3, 2, 0}, {1, 1, 1, 0}};
    auto const expected_v2 =
      cudf::test::fixed_width_column_wrapper<int32_t>{{10, 0, 20, 30}, {1, 0, 1, 1}};
    expect_map_result(results->view(), {0, 4}, expected_keys, expected_v1, expected_v2);
  }
}

TEST_F(MapZipWithUtilsTests, EmptyColumnsAndAllNullMapsTest)
{
  {
    // 0-row inputs take the explicit empty path in map_zip.
    auto keys1     = cudf::make_empty_column(cudf::type_id::INT32);
    auto vals1     = cudf::make_empty_column(cudf::type_id::INT32);
    auto list_col1 = make_map_column(std::move(keys1), std::move(vals1), {});

    auto keys2     = cudf::make_empty_column(cudf::type_id::INT32);
    auto vals2     = cudf::make_empty_column(cudf::type_id::INT32);
    auto list_col2 = make_map_column(std::move(keys2), std::move(vals2), {});

    auto results = spark_rapids_jni::map_zip(cudf::lists_column_view(*list_col1),
                                             cudf::lists_column_view(*list_col2));

    ASSERT_EQ(results->size(), 0);
    EXPECT_EQ(results->null_count(), 0);
    ASSERT_EQ(results->view().num_children(), 2);
    auto const& map_structs = results->view().child(1);
    ASSERT_EQ(map_structs.type().id(), cudf::type_id::STRUCT);
    ASSERT_EQ(map_structs.num_children(), 2);
    EXPECT_EQ(map_structs.child(0).type(), cudf::data_type{cudf::type_id::INT32});
    ASSERT_EQ(map_structs.child(1).type().id(), cudf::type_id::STRUCT);
    ASSERT_EQ(map_structs.child(1).num_children(), 2);
    EXPECT_EQ(map_structs.child(1).child(0).type(), cudf::data_type{cudf::type_id::INT32});
    EXPECT_EQ(map_structs.child(1).child(1).type(), cudf::data_type{cudf::type_id::INT32});
  }
  {
    // 0-row inputs with heterogeneous value types must preserve each side's
    // value type inside the zipped STRUCT<V1, V2> child.
    auto keys1     = cudf::make_empty_column(cudf::type_id::INT32);
    auto vals1     = cudf::make_empty_column(cudf::type_id::STRING);
    auto list_col1 = make_map_column(std::move(keys1), std::move(vals1), {});

    auto keys2     = cudf::make_empty_column(cudf::type_id::INT32);
    auto vals2     = cudf::make_empty_column(cudf::type_id::INT64);
    auto list_col2 = make_map_column(std::move(keys2), std::move(vals2), {});

    auto results = spark_rapids_jni::map_zip(cudf::lists_column_view(*list_col1),
                                             cudf::lists_column_view(*list_col2));

    ASSERT_EQ(results->size(), 0);
    EXPECT_EQ(results->null_count(), 0);
    ASSERT_EQ(results->view().num_children(), 2);
    auto const& map_structs = results->view().child(1);
    ASSERT_EQ(map_structs.type().id(), cudf::type_id::STRUCT);
    ASSERT_EQ(map_structs.num_children(), 2);
    EXPECT_EQ(map_structs.child(0).type(), cudf::data_type{cudf::type_id::INT32});
    ASSERT_EQ(map_structs.child(1).type().id(), cudf::type_id::STRUCT);
    ASSERT_EQ(map_structs.child(1).num_children(), 2);
    EXPECT_EQ(map_structs.child(1).child(0).type(), cudf::data_type{cudf::type_id::STRING});
    EXPECT_EQ(map_structs.child(1).child(1).type(), cudf::data_type{cudf::type_id::INT64});
  }
  {
    // All rows are valid but every map is empty.
    auto keys1     = cudf::make_empty_column(cudf::type_id::INT32);
    auto vals1     = cudf::make_empty_column(cudf::type_id::INT32);
    auto list_col1 = make_map_column(std::move(keys1), std::move(vals1), {0, 0, 0});

    auto keys2     = cudf::make_empty_column(cudf::type_id::INT32);
    auto vals2     = cudf::make_empty_column(cudf::type_id::INT32);
    auto list_col2 = make_map_column(std::move(keys2), std::move(vals2), {0, 0, 0});

    auto results = spark_rapids_jni::map_zip(cudf::lists_column_view(*list_col1),
                                             cudf::lists_column_view(*list_col2));

    auto const expected_keys = cudf::make_empty_column(cudf::type_id::INT32);
    auto const expected_v1   = cudf::make_empty_column(cudf::type_id::INT32);
    auto const expected_v2   = cudf::make_empty_column(cudf::type_id::INT32);
    expect_map_result(
      results->view(), {0, 0, 0}, expected_keys->view(), expected_v1->view(), expected_v2->view());
  }
  {
    // Every row of both maps is null; the result rows must all be null.
    auto keys1     = cudf::make_empty_column(cudf::type_id::INT32);
    auto vals1     = cudf::make_empty_column(cudf::type_id::INT32);
    auto list_col1 = make_map_column(std::move(keys1), std::move(vals1), {0, 0, 0}, {false, false});

    auto keys2     = cudf::make_empty_column(cudf::type_id::INT32);
    auto vals2     = cudf::make_empty_column(cudf::type_id::INT32);
    auto list_col2 = make_map_column(std::move(keys2), std::move(vals2), {0, 0, 0}, {false, false});

    auto results = spark_rapids_jni::map_zip(cudf::lists_column_view(*list_col1),
                                             cudf::lists_column_view(*list_col2));

    auto const expected_keys = cudf::make_empty_column(cudf::type_id::INT32);
    auto const expected_v1   = cudf::make_empty_column(cudf::type_id::INT32);
    auto const expected_v2   = cudf::make_empty_column(cudf::type_id::INT32);
    expect_map_result(results->view(),
                      {0, 0, 0},
                      expected_keys->view(),
                      expected_v1->view(),
                      expected_v2->view(),
                      {false, false});
  }
  {
    // 0-row inputs must still enforce matching key types on the empty path.
    auto keys1     = cudf::make_empty_column(cudf::type_id::INT32);
    auto vals1     = cudf::make_empty_column(cudf::type_id::INT32);
    auto list_col1 = make_map_column(std::move(keys1), std::move(vals1), {});

    auto keys2     = cudf::make_empty_column(cudf::type_id::INT64);
    auto vals2     = cudf::make_empty_column(cudf::type_id::INT64);
    auto list_col2 = make_map_column(std::move(keys2), std::move(vals2), {});

    EXPECT_THROW(spark_rapids_jni::map_zip(cudf::lists_column_view(*list_col1),
                                           cudf::lists_column_view(*list_col2)),
                 cudf::logic_error);
  }
}

TEST_F(MapZipWithUtilsTests, DeterministicOrderRepeatedCallsTest)
{
  {
    // 20 overlapping keys in both maps plus 2 map2-only keys; map2 lists its
    // keys in reverse order. KEEP_FIRST must keep map1's key order and append
    // map2-only keys, deterministically across repeated calls.
    std::vector<int32_t> keys1_v(20), vals1_v(20), keys2_v, vals2_v;
    for (int32_t i = 0; i < 20; ++i) {
      keys1_v[i] = i + 1;
      vals1_v[i] = (i + 1) * 10;
    }
    for (int32_t i = 20; i >= 1; --i) {
      keys2_v.push_back(i);
      vals2_v.push_back(i * 100);
    }
    keys2_v.push_back(21);
    vals2_v.push_back(2100);
    keys2_v.push_back(22);
    vals2_v.push_back(2200);

    auto keys1 = cudf::test::fixed_width_column_wrapper<int32_t>(keys1_v.begin(), keys1_v.end());
    auto vals1 = cudf::test::fixed_width_column_wrapper<int32_t>(vals1_v.begin(), vals1_v.end());
    auto list_col1 = make_map_column(keys1.release(), vals1.release(), {0, 20});

    auto keys2 = cudf::test::fixed_width_column_wrapper<int32_t>(keys2_v.begin(), keys2_v.end());
    auto vals2 = cudf::test::fixed_width_column_wrapper<int32_t>(vals2_v.begin(), vals2_v.end());
    auto list_col2 = make_map_column(keys2.release(), vals2.release(), {0, 22});

    std::vector<std::unique_ptr<cudf::column>> results;
    for (int i = 0; i < 5; ++i) {
      results.push_back(spark_rapids_jni::map_zip(cudf::lists_column_view(*list_col1),
                                                  cudf::lists_column_view(*list_col2)));
    }
    for (size_t i = 1; i < results.size(); ++i) {
      CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(results[0]->view(), results[i]->view(), verbosity);
    }

    std::vector<int32_t> expected_keys_v(22), expected_v1_data(22), expected_v2_data(22);
    std::vector<bool> expected_v1_validity(22, true), expected_v2_validity(22, true);
    for (int32_t i = 0; i < 22; ++i) {
      expected_keys_v[i]  = i + 1;
      expected_v1_data[i] = (i + 1) * 10;
      expected_v2_data[i] = (i + 1) * 100;
    }
    expected_v1_validity[20] = false;
    expected_v1_validity[21] = false;
    auto const expected_keys = cudf::test::fixed_width_column_wrapper<int32_t>(
      expected_keys_v.begin(), expected_keys_v.end());
    auto const expected_v1 = cudf::test::fixed_width_column_wrapper<int32_t>(
      expected_v1_data.begin(), expected_v1_data.end(), expected_v1_validity.begin());
    auto const expected_v2 = cudf::test::fixed_width_column_wrapper<int32_t>(
      expected_v2_data.begin(), expected_v2_data.end(), expected_v2_validity.begin());
    expect_map_result(results[0]->view(), {0, 22}, expected_keys, expected_v1, expected_v2);
  }
}

TEST_F(MapZipWithUtilsTests, DuplicateKeysWithinInputMapTest)
{
  {
    // Row 0 repeats key 1 in both maps; the last value must win.
    // Row 1 repeats key 5 in map1 while map2 has a single entry for it.
    auto keys1     = cudf::test::fixed_width_column_wrapper<int32_t>{1, 1, 2, 5, 6, 5};
    auto vals1     = cudf::test::fixed_width_column_wrapper<int32_t>{10, 20, 30, 50, 60, 55};
    auto list_col1 = make_map_column(keys1.release(), vals1.release(), {0, 3, 6});

    auto keys2     = cudf::test::fixed_width_column_wrapper<int32_t>{1, 1, 3, 5};
    auto vals2     = cudf::test::fixed_width_column_wrapper<int32_t>{100, 200, 300, 500};
    auto list_col2 = make_map_column(keys2.release(), vals2.release(), {0, 3, 4});

    auto results = spark_rapids_jni::map_zip(cudf::lists_column_view(*list_col1),
                                             cudf::lists_column_view(*list_col2));

    auto const expected_keys = cudf::test::fixed_width_column_wrapper<int32_t>{1, 2, 3, 5, 6};
    auto const expected_v1 =
      cudf::test::fixed_width_column_wrapper<int32_t>({20, 30, 0, 55, 60}, {1, 1, 0, 1, 1});
    auto const expected_v2 =
      cudf::test::fixed_width_column_wrapper<int32_t>({200, 0, 300, 500, 0}, {1, 0, 1, 1, 0});
    expect_map_result(results->view(), {0, 3, 5}, expected_keys, expected_v1, expected_v2);
  }
}

TEST_F(MapZipWithUtilsTests, NestedKeysWithInternalNullsTest)
{
  {
    // STRUCT<INT32, STRING> keys whose string field is internally null; null
    // fields must compare equal across the two maps.
    auto keys1_int = cudf::test::fixed_width_column_wrapper<int32_t>{1, 1, 2};
    auto keys1_str = cudf::test::strings_column_wrapper({"", "a", ""}, {false, true, false});
    auto keys1_col = cudf::test::structs_column_wrapper({keys1_int, keys1_str}).release();
    auto vals1     = cudf::test::fixed_width_column_wrapper<int32_t>{10, 20, 30};
    auto list_col1 = make_map_column(std::move(keys1_col), vals1.release(), {0, 3});

    auto keys2_int = cudf::test::fixed_width_column_wrapper<int32_t>{1, 1, 2};
    auto keys2_str = cudf::test::strings_column_wrapper({"", "b", ""}, {false, true, false});
    auto keys2_col = cudf::test::structs_column_wrapper({keys2_int, keys2_str}).release();
    auto vals2     = cudf::test::fixed_width_column_wrapper<int32_t>{100, 200, 300};
    auto list_col2 = make_map_column(std::move(keys2_col), vals2.release(), {0, 3});

    auto results = spark_rapids_jni::map_zip(cudf::lists_column_view(*list_col1),
                                             cudf::lists_column_view(*list_col2));

    auto exp_keys_int = cudf::test::fixed_width_column_wrapper<int32_t>{1, 1, 2, 1};
    auto exp_keys_str =
      cudf::test::strings_column_wrapper({"", "a", "", "b"}, {false, true, false, true});
    auto expected_keys_col =
      cudf::test::structs_column_wrapper({exp_keys_int, exp_keys_str}).release();
    auto const expected_v1 =
      cudf::test::fixed_width_column_wrapper<int32_t>{{10, 20, 30, 0}, {1, 1, 1, 0}};
    auto const expected_v2 =
      cudf::test::fixed_width_column_wrapper<int32_t>{{100, 0, 300, 200}, {1, 0, 1, 1}};
    expect_map_result(results->view(), {0, 4}, expected_keys_col->view(), expected_v1, expected_v2);
  }
  {
    // LIST<INT32> keys whose elements are internally null.
    auto keys1_col = cudf::make_lists_column(
      2,
      cudf::test::fixed_width_column_wrapper<cudf::size_type>{0, 2, 4}.release(),
      cudf::test::fixed_width_column_wrapper<int32_t>({{1, 0, 1, 2}, {1, 0, 1, 1}}).release(),
      0,
      cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
    auto vals1     = cudf::test::fixed_width_column_wrapper<int32_t>{10, 20};
    auto list_col1 = make_map_column(std::move(keys1_col), vals1.release(), {0, 2});

    auto keys2_col = cudf::make_lists_column(
      2,
      cudf::test::fixed_width_column_wrapper<cudf::size_type>{0, 2, 4}.release(),
      cudf::test::fixed_width_column_wrapper<int32_t>({{1, 0, 0, 1}, {1, 0, 0, 1}}).release(),
      0,
      cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
    auto vals2     = cudf::test::fixed_width_column_wrapper<int32_t>{100, 200};
    auto list_col2 = make_map_column(std::move(keys2_col), vals2.release(), {0, 2});

    auto results = spark_rapids_jni::map_zip(cudf::lists_column_view(*list_col1),
                                             cudf::lists_column_view(*list_col2));

    auto expected_keys_col = cudf::make_lists_column(
      3,
      cudf::test::fixed_width_column_wrapper<cudf::size_type>{0, 2, 4, 6}.release(),
      cudf::test::fixed_width_column_wrapper<int32_t>({{1, 0, 1, 2, 0, 1}, {1, 0, 1, 1, 0, 1}})
        .release(),
      0,
      cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
    auto const expected_v1 =
      cudf::test::fixed_width_column_wrapper<int32_t>{{10, 20, 0}, {1, 1, 0}};
    auto const expected_v2 =
      cudf::test::fixed_width_column_wrapper<int32_t>{{100, 0, 200}, {1, 0, 1}};
    expect_map_result(results->view(), {0, 3}, expected_keys_col->view(), expected_v1, expected_v2);
  }
}

TEST_F(MapZipWithUtilsTests, SlicedInputWithNullsAndEmptySliceTest)
{
  {
    // Slicing rows [1, 4) of 4-row inputs keeps a null col1 row at position 0
    // and a null col2 row at position 2; only the middle row zips.
    auto keys1 = cudf::test::fixed_width_column_wrapper<int32_t>{10, 1, 2, 7};
    auto vals1 = cudf::test::fixed_width_column_wrapper<int32_t>{100, 10, 20, 70};
    auto list_col1 =
      make_map_column(keys1.release(), vals1.release(), {0, 1, 1, 3, 4}, {true, false, true, true});

    auto keys2 = cudf::test::fixed_width_column_wrapper<int32_t>{10, 1, 3, 2};
    auto vals2 = cudf::test::fixed_width_column_wrapper<int32_t>{1000, 100, 300, 200};
    auto list_col2 =
      make_map_column(keys2.release(), vals2.release(), {0, 1, 3, 4, 4}, {true, true, true, false});

    auto const sliced1 = cudf::slice(list_col1->view(), {1, 4})[0];
    auto const sliced2 = cudf::slice(list_col2->view(), {1, 4})[0];

    auto results =
      spark_rapids_jni::map_zip(cudf::lists_column_view(sliced1), cudf::lists_column_view(sliced2));

    auto const expected_keys = cudf::test::fixed_width_column_wrapper<int32_t>{1, 2};
    auto const expected_v1   = cudf::test::fixed_width_column_wrapper<int32_t>{10, 20};
    auto const expected_v2   = cudf::test::fixed_width_column_wrapper<int32_t>({0, 200}, {0, 1});
    expect_map_result(
      results->view(), {0, 0, 2, 2}, expected_keys, expected_v1, expected_v2, {false, true, false});
  }
  {
    // A 0-row slice takes the empty path and still returns a valid
    // LIST<STRUCT<K, STRUCT<V1, V2>>> column; heterogeneous value types
    // (STRING vs INT64) must be preserved in the result schema.
    auto keys1     = cudf::test::fixed_width_column_wrapper<int32_t>{1, 2};
    auto vals1     = cudf::test::strings_column_wrapper{"a", "b"};
    auto list_col1 = make_map_column(keys1.release(), vals1.release(), {0, 1, 2});

    auto keys2     = cudf::test::fixed_width_column_wrapper<int32_t>{1, 3};
    auto vals2     = cudf::test::fixed_width_column_wrapper<int64_t>{100, 300};
    auto list_col2 = make_map_column(keys2.release(), vals2.release(), {0, 1, 2});

    auto const sliced1 = cudf::slice(list_col1->view(), {1, 1})[0];
    auto const sliced2 = cudf::slice(list_col2->view(), {1, 1})[0];

    auto results =
      spark_rapids_jni::map_zip(cudf::lists_column_view(sliced1), cudf::lists_column_view(sliced2));

    ASSERT_EQ(results->size(), 0);
    EXPECT_EQ(results->null_count(), 0);
    ASSERT_EQ(results->view().num_children(), 2);
    auto const& map_structs = results->view().child(1);
    ASSERT_EQ(map_structs.type().id(), cudf::type_id::STRUCT);
    ASSERT_EQ(map_structs.num_children(), 2);
    EXPECT_EQ(map_structs.child(0).type(), cudf::data_type{cudf::type_id::INT32});
    ASSERT_EQ(map_structs.child(1).type().id(), cudf::type_id::STRUCT);
    ASSERT_EQ(map_structs.child(1).num_children(), 2);
    EXPECT_EQ(map_structs.child(1).child(0).type(), cudf::data_type{cudf::type_id::STRING});
    EXPECT_EQ(map_structs.child(1).child(1).type(), cudf::data_type{cudf::type_id::INT64});
  }
}

TEST_F(MapZipWithUtilsTests, NullMapRowsWithNonEmptyOffsetsAndNullValuesTest)
{
  {
    // Row 0 of col1 is null yet its offset span still covers two underlying
    // entries; the null row must produce an empty result span.
    auto keys1     = cudf::test::fixed_width_column_wrapper<int32_t>{99, 98, 1, 2};
    auto vals1     = cudf::test::fixed_width_column_wrapper<int32_t>{999, 998, 10, 20};
    auto list_col1 = make_map_column(keys1.release(), vals1.release(), {0, 2, 4}, {false, true});

    auto keys2     = cudf::test::fixed_width_column_wrapper<int32_t>{99, 2, 3};
    auto vals2     = cudf::test::fixed_width_column_wrapper<int32_t>{100, 200, 300};
    auto list_col2 = make_map_column(keys2.release(), vals2.release(), {0, 1, 3});

    auto results = spark_rapids_jni::map_zip(cudf::lists_column_view(*list_col1),
                                             cudf::lists_column_view(*list_col2));

    auto const expected_keys = cudf::test::fixed_width_column_wrapper<int32_t>{1, 2, 3};
    auto const expected_v1 =
      cudf::test::fixed_width_column_wrapper<int32_t>({10, 20, 0}, {1, 1, 0});
    auto const expected_v2 =
      cudf::test::fixed_width_column_wrapper<int32_t>({0, 200, 300}, {0, 1, 1});
    expect_map_result(
      results->view(), {0, 0, 3}, expected_keys, expected_v1, expected_v2, {false, true});
  }
  {
    // Valid map rows whose values are themselves null.
    auto keys1     = cudf::test::fixed_width_column_wrapper<int32_t>{1, 2, 4};
    auto vals1     = cudf::test::fixed_width_column_wrapper<int32_t>({0, 20, 0}, {0, 1, 0});
    auto list_col1 = make_map_column(keys1.release(), vals1.release(), {0, 2, 3});

    auto keys2     = cudf::test::fixed_width_column_wrapper<int32_t>{1, 2, 3, 4};
    auto vals2     = cudf::test::fixed_width_column_wrapper<int32_t>({100, 0, 0, 0}, {1, 0, 0, 0});
    auto list_col2 = make_map_column(keys2.release(), vals2.release(), {0, 3, 4});

    auto results = spark_rapids_jni::map_zip(cudf::lists_column_view(*list_col1),
                                             cudf::lists_column_view(*list_col2));

    auto const expected_keys = cudf::test::fixed_width_column_wrapper<int32_t>{1, 2, 3, 4};
    auto const expected_v1 =
      cudf::test::fixed_width_column_wrapper<int32_t>({0, 20, 0, 0}, {0, 1, 0, 0});
    auto const expected_v2 =
      cudf::test::fixed_width_column_wrapper<int32_t>({100, 0, 0, 0}, {1, 0, 0, 0});
    expect_map_result(results->view(), {0, 3, 4}, expected_keys, expected_v1, expected_v2);
  }
}

TEST_F(MapZipWithUtilsTests, ComparisonCountOverflowTest)
{
  {
    // A single row with 65536 keys and 65536 values needs 2^32 comparisons,
    // which overflows the 32-bit size_type arithmetic; the 64-bit guard must
    // reject the input with std::overflow_error instead of wrapping the
    // comparison count.
    std::vector<int32_t> entries_v(65536);
    std::iota(entries_v.begin(), entries_v.end(), 0);

    auto keys1 =
      cudf::test::fixed_width_column_wrapper<int32_t>(entries_v.begin(), entries_v.end());
    auto vals1 =
      cudf::test::fixed_width_column_wrapper<int32_t>(entries_v.begin(), entries_v.end());
    auto list_col1 = make_map_column(keys1.release(), vals1.release(), {0, 65536});

    auto keys2 =
      cudf::test::fixed_width_column_wrapper<int32_t>(entries_v.begin(), entries_v.end());
    auto vals2 =
      cudf::test::fixed_width_column_wrapper<int32_t>(entries_v.begin(), entries_v.end());
    auto list_col2 = make_map_column(keys2.release(), vals2.release(), {0, 65536});

    EXPECT_THROW(spark_rapids_jni::map_zip(cudf::lists_column_view(*list_col1),
                                           cudf::lists_column_view(*list_col2)),
                 std::overflow_error);
  }
}

TEST_F(MapZipWithUtilsTests, SlicedInnerStructChildTest)
{
  {
    // The outer LIST is unsliced (offset 0) but its STRUCT child is a slice
    // (child.offset() > 0): get_struct_child must take the get_sliced_child
    // path so keys/values line up with the sliced entries. The value children
    // carry nulls both inside and outside the slice so the recomputed
    // null_count is exercised as well.
    auto keys1 = cudf::test::fixed_width_column_wrapper<int32_t>{99, 1, 2, 3, 98};
    auto vals1 =
      cudf::test::fixed_width_column_wrapper<int32_t>({0, 10, 0, 30, 998}, {0, 1, 0, 1, 1});
    auto struct_col1          = cudf::test::structs_column_wrapper({keys1, vals1}).release();
    auto const sliced_struct1 = cudf::slice(struct_col1->view(), {1, 4})[0];

    auto keys2 = cudf::test::fixed_width_column_wrapper<int32_t>{88, 87, 2, 4, 3, 86};
    auto vals2 =
      cudf::test::fixed_width_column_wrapper<int32_t>({0, 877, 200, 0, 300, 0}, {0, 1, 1, 0, 1, 0});
    auto struct_col2          = cudf::test::structs_column_wrapper({keys2, vals2}).release();
    auto const sliced_struct2 = cudf::slice(struct_col2->view(), {2, 5})[0];

    auto const offsets1   = cudf::test::fixed_width_column_wrapper<cudf::size_type>{0, 2, 3};
    auto const list_view1 = column_view{
      data_type{type_id::LIST}, size_type{2}, nullptr, nullptr, 0, 0, {offsets1, sliced_struct1}};
    auto const offsets2   = cudf::test::fixed_width_column_wrapper<cudf::size_type>{0, 2, 3};
    auto const list_view2 = column_view{
      data_type{type_id::LIST}, size_type{2}, nullptr, nullptr, 0, 0, {offsets2, sliced_struct2}};

    ASSERT_EQ(list_view1.offset(), 0);
    ASSERT_GT(list_view1.child(1).offset(), 0);
    ASSERT_EQ(list_view2.offset(), 0);
    ASSERT_GT(list_view2.child(1).offset(), 0);

    auto results = spark_rapids_jni::map_zip(cudf::lists_column_view(list_view1),
                                             cudf::lists_column_view(list_view2));

    auto const expected_keys = cudf::test::fixed_width_column_wrapper<int32_t>{1, 2, 4, 3};
    auto const expected_v1 =
      cudf::test::fixed_width_column_wrapper<int32_t>({10, 0, 0, 30}, {1, 0, 0, 1});
    auto const expected_v2 =
      cudf::test::fixed_width_column_wrapper<int32_t>({0, 200, 0, 300}, {0, 1, 0, 1});
    expect_map_result(results->view(), {0, 3, 4}, expected_keys, expected_v1, expected_v2);
  }
  {
    // Both the outer LIST (offset > 0) and the inner STRUCT child
    // (child.offset() > 0) are sliced views.
    auto keys1       = cudf::test::fixed_width_column_wrapper<int32_t>{100, 1, 2, 3, 4, 101};
    auto vals1       = cudf::test::fixed_width_column_wrapper<int32_t>{0, 10, 20, 30, 40, 0};
    auto struct_col1 = cudf::test::structs_column_wrapper({keys1, vals1}).release();
    auto const sliced_struct1 = cudf::slice(struct_col1->view(), {1, 5})[0];
    auto const offsets1       = cudf::test::fixed_width_column_wrapper<cudf::size_type>{0, 1, 3, 4};
    auto const list_view1     = column_view{
      data_type{type_id::LIST}, size_type{3}, nullptr, nullptr, 0, 0, {offsets1, sliced_struct1}};
    auto const outer_sliced1 = cudf::slice(list_view1, {1, 3})[0];

    auto keys2       = cudf::test::fixed_width_column_wrapper<int32_t>{200, 2, 5, 3, 4, 201};
    auto vals2       = cudf::test::fixed_width_column_wrapper<int32_t>{0, 200, 500, 300, 400, 0};
    auto struct_col2 = cudf::test::structs_column_wrapper({keys2, vals2}).release();
    auto const sliced_struct2 = cudf::slice(struct_col2->view(), {1, 5})[0];
    auto const offsets2       = cudf::test::fixed_width_column_wrapper<cudf::size_type>{0, 1, 3, 4};
    auto const list_view2     = column_view{
      data_type{type_id::LIST}, size_type{3}, nullptr, nullptr, 0, 0, {offsets2, sliced_struct2}};
    auto const outer_sliced2 = cudf::slice(list_view2, {1, 3})[0];

    ASSERT_GT(outer_sliced1.offset(), 0);
    ASSERT_GT(outer_sliced1.child(1).offset(), 0);
    ASSERT_GT(outer_sliced2.offset(), 0);
    ASSERT_GT(outer_sliced2.child(1).offset(), 0);

    auto results = spark_rapids_jni::map_zip(cudf::lists_column_view(outer_sliced1),
                                             cudf::lists_column_view(outer_sliced2));

    auto const expected_keys = cudf::test::fixed_width_column_wrapper<int32_t>{2, 3, 5, 4};
    auto const expected_v1 =
      cudf::test::fixed_width_column_wrapper<int32_t>({20, 30, 0, 40}, {1, 1, 0, 1});
    auto const expected_v2 =
      cudf::test::fixed_width_column_wrapper<int32_t>({0, 300, 500, 400}, {0, 1, 1, 1});
    expect_map_result(results->view(), {0, 3, 4}, expected_keys, expected_v1, expected_v2);
  }
}
