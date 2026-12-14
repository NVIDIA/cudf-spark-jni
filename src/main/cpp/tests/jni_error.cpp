/*
 * Copyright (c) 2026, NVIDIA CORPORATION.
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

#include "jni_error.hpp"

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>
#include <type_traits>

// cudf_spark_jni::logic_error must stay a std::logic_error, so that JNI_CATCH maps it to
// CudfException exactly like cudf::logic_error.
static_assert(std::is_base_of_v<std::logic_error, cudf_spark_jni::logic_error>);

TEST(JniErrorTest, ExpectsDoesNotThrowWhenConditionHolds)
{
  EXPECT_NO_THROW(JNI_EXPECTS(1 + 1 == 2, "should not throw"));
}

TEST(JniErrorTest, ExpectsThrowsLogicErrorByDefault)
{
  EXPECT_THROW(JNI_EXPECTS(false, "boom"), cudf_spark_jni::logic_error);
}

TEST(JniErrorTest, ExpectsThrowsCustomException)
{
  EXPECT_THROW(JNI_EXPECTS(false, "boom", std::invalid_argument), std::invalid_argument);
}

TEST(JniErrorTest, ExpectsBuildsMessageOnlyOnFailure)
{
  int calls     = 0;
  auto make_msg = [&]() {
    ++calls;
    return std::string{"lazy"};
  };
  JNI_EXPECTS(true, make_msg());
  EXPECT_EQ(calls, 0);
  EXPECT_THROW(JNI_EXPECTS(false, make_msg()), cudf_spark_jni::logic_error);
  EXPECT_EQ(calls, 1);
}

TEST(JniErrorTest, FailMessageContainsLocationAndReason)
{
  try {
    JNI_FAIL("bad value");
    FAIL() << "JNI_FAIL should have thrown";
  } catch (cudf_spark_jni::logic_error const& e) {
    std::string const what = e.what();
    EXPECT_NE(what.find("CUDF failure at: "), std::string::npos);
    EXPECT_NE(what.find("jni_error.cpp"), std::string::npos);
    EXPECT_NE(what.find("bad value"), std::string::npos);
  }
}

TEST(JniErrorTest, FailThrowsCustomException)
{
  EXPECT_THROW(JNI_FAIL("overflow", std::overflow_error), std::overflow_error);
}

TEST(JniErrorTest, EmptyMessageIsReplaced)
{
  try {
    JNI_FAIL("");
    FAIL() << "JNI_FAIL should have thrown";
  } catch (cudf_spark_jni::logic_error const& e) {
    EXPECT_NE(std::string{e.what()}.find("(no message)"), std::string::npos);
  }
}
