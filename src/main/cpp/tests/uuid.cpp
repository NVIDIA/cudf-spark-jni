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

#include "uuid.hpp"

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>

#include <cudf/concatenate.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/error.hpp>

#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

bool is_lower_hex(char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); }

void expect_valid_uuid_v4(std::string const& uuid)
{
  ASSERT_EQ(uuid.size(), 36u);
  for (size_t i = 0; i < uuid.size(); ++i) {
    if (i == 8 || i == 13 || i == 18 || i == 23) {
      EXPECT_EQ(uuid[i], '-');
    } else {
      EXPECT_TRUE(is_lower_hex(uuid[i])) << "invalid char at " << i << " in " << uuid;
    }
  }
  // RFC 4122 version 4 and variant 2
  EXPECT_EQ(uuid[14], '4') << uuid;
  EXPECT_TRUE(uuid[19] == '8' || uuid[19] == '9' || uuid[19] == 'a' || uuid[19] == 'b') << uuid;
}

}  // namespace

struct UuidTests : public cudf::test::BaseFixture {};

TEST_F(UuidTests, InvalidInputs)
{
  EXPECT_THROW(cudf_spark_jni::random_uuids(0, 42L), cudf::logic_error);
  EXPECT_THROW(cudf_spark_jni::random_uuids(-1, 42L), cudf::logic_error);
  EXPECT_THROW(cudf_spark_jni::random_uuids(10, 42L, -1L), cudf::logic_error);
  int const overflow_rows = (std::numeric_limits<cudf::size_type>::max() / 36) + 1;
  EXPECT_THROW(cudf_spark_jni::random_uuids(overflow_rows, 42L), std::overflow_error);
}

TEST_F(UuidTests, DeterministicAndBatchBoundaryIndependent)
{
  std::vector<long> const seeds = {
    0L, 1123L, -1L, std::numeric_limits<long>::min(), std::numeric_limits<long>::max()};
  std::vector<int> const chunk_sizes = {1, 17, 128, 256, 257, 366};
  int const total_rows               = 1025;

  for (long const seed : seeds) {
    auto const full       = cudf_spark_jni::random_uuids(total_rows, seed);
    auto const full_again = cudf_spark_jni::random_uuids(total_rows, seed, 0L);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*full, *full_again);

    std::vector<std::unique_ptr<cudf::column>> chunks;
    std::vector<cudf::column_view> chunk_views;
    long offset = 0L;
    for (int const sz : chunk_sizes) {
      chunks.push_back(cudf_spark_jni::random_uuids(sz, seed, offset));
      chunk_views.push_back(chunks.back()->view());
      offset += sz;
    }
    ASSERT_EQ(offset, total_rows);

    auto const combined = cudf::concatenate(chunk_views);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*full, *combined);
  }
}

TEST_F(UuidTests, ValidFormatLargeOffsetAndUniqueness)
{
  constexpr int count     = 64;
  long const seed1        = 1234567890123456789L;
  long const seed2        = seed1 + 1L;
  long const large_offset = (1L << 40) + 12345L;
  long const near_max_off = std::numeric_limits<long>::max() - count;

  auto const c0 = cudf_spark_jni::random_uuids(count, seed1, 0L);
  auto const c1 = cudf_spark_jni::random_uuids(count, seed2, 0L);
  auto const c2 = cudf_spark_jni::random_uuids(count, seed1, large_offset);
  auto const c3 = cudf_spark_jni::random_uuids(count, seed1, near_max_off);

  std::unordered_set<std::string> seen;
  for (auto const* col : {c0.get(), c1.get(), c2.get(), c3.get()}) {
    auto const [host_vals, host_nulls] = cudf::test::to_host<std::string>(col->view());
    ASSERT_EQ(static_cast<int>(host_vals.size()), count);
    EXPECT_EQ(col->null_count(), 0);
    for (auto const& s : host_vals) {
      expect_valid_uuid_v4(s);
      seen.insert(s);
    }
  }
  EXPECT_EQ(seen.size(), static_cast<size_t>(count * 4));
}
