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

#pragma once

#include <cassert>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

/**
 * @file
 * @brief Error-checking and CUDA attribute macros for cudf-spark-jni.
 *
 * Copied from libcudf (cudf/utilities/error.hpp, cudf/types.hpp and
 * cudf/detail/utilities/assert.cuh) and renamed from CUDF_* to JNI_*, so that this
 * repository does not depend on the libcudf macros.
 */

#ifdef __CUDACC__
/**
 * @brief Indicates that the function or method is usable on host and device
 */
#define JNI_HOST_DEVICE __host__ __device__
/**
 * @brief Indicates that the function is a CUDA kernel
 */
#define JNI_KERNEL __global__ static
#else
/**
 * @brief Indicates that the function or method is usable on host and device
 */
#define JNI_HOST_DEVICE
/**
 * @brief Indicates that the function is a CUDA kernel
 */
#define JNI_KERNEL static
#endif

namespace cudf_spark_jni {

/**
 * @brief Exception thrown when logical precondition is violated.
 *
 * This exception should not be thrown directly and is instead thrown by the
 * JNI_EXPECTS and JNI_FAIL macros.
 */
struct logic_error : std::logic_error {
  /**
   * @brief Constructs a logic_error with the error message.
   *
   * @param message Message to be associated with the exception
   */
  explicit logic_error(char const* const message) : std::logic_error(message) {}

  /**
   * @brief Construct a new logic error object with error message
   *
   * @param message Message to be associated with the exception
   */
  explicit logic_error(std::string const& message) : std::logic_error(message) {}

  /// @brief Destroy the logic error object
  ~logic_error() override
  {
    // Needed so that the first instance of the implicit destructor for any TU isn't 'constructed'
    // from a host+device function marking the implicit version also as host+device
  }
};

namespace detail {

template <typename Exception, typename MsgFunc>
[[noreturn]] void jni_fail(MsgFunc&& msg_func, int line_number, char const* filename)
{
  std::string const msg = std::forward<MsgFunc>(msg_func)();
  throw Exception{std::string{"CUDF failure at: "} + filename + ":" + std::to_string(line_number) +
                  ": " + (msg.empty() ? "(no message)" : msg)};
}

}  // namespace detail
}  // namespace cudf_spark_jni

/**
 * @brief Macro for checking (pre-)conditions that throws an exception when
 * a condition is violated.
 *
 * Defaults to throwing `cudf_spark_jni::logic_error`, but a custom exception may also be
 * specified.
 *
 * Example usage:
 * ```
 * // throws cudf_spark_jni::logic_error
 * JNI_EXPECTS(p != nullptr, "Unexpected null pointer");
 *
 * // throws std::runtime_error
 * JNI_EXPECTS(p != nullptr, "Unexpected nullptr", std::runtime_error);
 * ```
 * @param ... This macro accepts either two or three arguments:
 *   - The first argument must be an expression that evaluates to true or
 *     false, and is the condition being checked.
 *   - The second argument is an expression that produces the error message used to construct the
 *     `what` of the exception. This can be a string literal or a dynamic expression (e.g.,
 *     `std::to_string(x) + " is invalid"`). The expression is only evaluated when the condition
 *     fails.
 *   - When given, the third argument is the exception to be thrown. When not
 *     specified, defaults to `cudf_spark_jni::logic_error`.
 * @throw `_exception_type` if the condition evaluates to 0 (false).
 */
#define JNI_EXPECTS(...)                                           \
  GET_JNI_EXPECTS_MACRO(__VA_ARGS__, JNI_EXPECTS_3, JNI_EXPECTS_2) \
  (__VA_ARGS__)

/// @cond

#define GET_JNI_EXPECTS_MACRO(_1, _2, _3, NAME, ...) NAME

#define JNI_EXPECTS_3(_condition, _reason, _exception_type)            \
  do {                                                                 \
    static_assert(std::is_base_of_v<std::exception, _exception_type>); \
    if (!(_condition)) {                                               \
      cudf_spark_jni::detail::jni_fail<_exception_type>(               \
        [&]() -> std::string { return _reason; }, __LINE__, __FILE__); \
    }                                                                  \
  } while (0)

#define JNI_EXPECTS_2(_condition, _reason) \
  JNI_EXPECTS_3(_condition, _reason, cudf_spark_jni::logic_error)

/// @endcond

/**
 * @brief Indicates that an erroneous code path has been taken.
 *
 * Example usage:
 * ```c++
 * // Throws `cudf_spark_jni::logic_error`
 * JNI_FAIL("Unsupported code path");
 *
 * // Throws `std::runtime_error`
 * JNI_FAIL("Unsupported code path", std::runtime_error);
 * ```
 *
 * @param ... This macro accepts either one or two arguments:
 *   - The first argument is an expression that produces the error message used to construct the
 *     `what` of the exception. This can be a string literal or a dynamic expression (e.g.,
 *     `std::to_string(x) + " is invalid"`).
 *   - When given, the second argument is the exception to be thrown. When not
 *     specified, defaults to `cudf_spark_jni::logic_error`.
 */
#define JNI_FAIL(...)                                     \
  GET_JNI_FAIL_MACRO(__VA_ARGS__, JNI_FAIL_2, JNI_FAIL_1) \
  (__VA_ARGS__)

/// @cond

#define GET_JNI_FAIL_MACRO(_1, _2, NAME, ...) NAME

#define JNI_FAIL_2(_what, _exception_type)           \
  cudf_spark_jni::detail::jni_fail<_exception_type>( \
    [&]() -> std::string { return _what; }, __LINE__, __FILE__)

#define JNI_FAIL_1(_what) JNI_FAIL_2(_what, cudf_spark_jni::logic_error)

/// @endcond

/**
 * @brief Macro indicating that a location in the code is unreachable.
 *
 * In debug builds, an assertion fails with the given message. In all builds, the
 * compiler is told that this code path is never taken.
 *
 * Example usage:
 * ```c++
 * JNI_UNREACHABLE("Invalid type_id.");
 * ```
 *
 * @param msg A string literal describing why the location is unreachable
 */
#define JNI_UNREACHABLE(msg)              \
  do {                                    \
    assert(false && "Unreachable: " msg); \
    __builtin_unreachable();              \
  } while (0)
