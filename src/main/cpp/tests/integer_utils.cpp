/*
 * Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "utilities/integer_utils.hpp"

#include <cudf_test/base_fixture.hpp>

#include <cudf/utilities/error.hpp>

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>

class IntegerUtilsTest : public cudf::test::BaseFixture {};

TEST_F(IntegerUtilsTest, RoundUpSafe)
{
  auto const check = [](auto zero) {
    using T              = decltype(zero);
    constexpr T multiple = 8;
    constexpr T largest  = std::numeric_limits<T>::max() / multiple * multiple;

    using cudf_spark_jni::util::round_up_safe;
    EXPECT_EQ(round_up_safe(zero, multiple), zero);
    EXPECT_EQ(round_up_safe(multiple, multiple), multiple);
    EXPECT_EQ(round_up_safe(largest - T{1}, multiple), largest);
    EXPECT_THROW(round_up_safe(largest + T{1}, multiple), cudf::data_type_error);
  };
  check(int64_t{0});
  check(uint64_t{0});
}
