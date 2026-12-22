/*
 * Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include <cudf/column/column_view.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/slice.hpp>
#include <cudf/strings/strings_column_view.hpp>

#include <thrust/host_vector.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/sequence.h>

#include <substring_index.hpp>

#include <limits>
#include <string>
#include <vector>

using namespace cudf;

struct SubstringIndexTests : public test::BaseFixture {};

TEST_F(SubstringIndexTests, ScalarDelimiter)
{
  auto col0 = test::strings_column_wrapper({"www.yahoo.com",
                                            "www.apache..org",
                                            "tennis...com",
                                            "nvidia....com",
                                            "google...........com",
                                            "microsoft...c.....co..m"});

  auto exp_results = test::strings_column_wrapper(
    {"www.yahoo.com", "www.apache.", "tennis..", "nvidia..", "google..", "microsoft.."});

  auto results = cudf_spark_jni::substring_index(strings_column_view{col0}, string_scalar("."), 3);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, exp_results);
}

TEST_F(SubstringIndexTests, OverlappingDelimiters)
{
  struct test_case {
    std::string input;
    std::string delimiter;
    size_type count;
    std::string expected;
  };
  test_case const cases[] = {
    {"aaa", "aa", 2, "a"},
    {"aaa", "aa", -2, "a"},
    {"aaaa", "aa", 3, "aa"},
    {"aaaa", "aa", -3, "aa"},
    {"abababa", "aba", 2, "ab"},
    {"abababa", "aba", -2, "ba"},
    {"||||||", "|||", 3, "||"},
    {"||||||", "|||", -4, "|||"},
    {"€€€", "€€", 2, "€"},
    {"€€€", "€€", -2, "€"},
    {"aaa", "aa", 3, "aaa"},
    {"aaa", "aa", -3, "aaa"},
  };

  for (auto const& [input, delimiter, count, expected] : cases) {
    SCOPED_TRACE(::testing::Message() << input << ", " << delimiter << ", " << count);
    auto const strings = test::strings_column_wrapper{input};
    auto const result  = cudf_spark_jni::substring_index(
      strings_column_view{strings}, string_scalar{delimiter}, count);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, test::strings_column_wrapper{expected});
  }
}

TEST_F(SubstringIndexTests, MinimumCountWithInvalidDelimiter)
{
  auto const strings = test::strings_column_wrapper{"a", "abc"};
  string_scalar const delimiter{"a", false};
  ASSERT_EQ(delimiter.size(), 1);
  ASSERT_FALSE(delimiter.is_valid());

  auto const result = cudf_spark_jni::substring_index(
    strings_column_view{strings}, delimiter, std::numeric_limits<size_type>::min());
  auto const expected = test::strings_column_wrapper{"", ""};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, expected);
}
