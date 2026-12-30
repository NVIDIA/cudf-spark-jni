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

#include "definitions.hpp"
#include "nvtx_ranges.hpp"

#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <rmm/exec_policy.hpp>

#include <cuda/memory_resource>
#include <cuda/std/type_traits>
#include <cuda/stream>
#include <thrust/find.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform.h>

#include <cudf_spark/exception_with_row_index.hpp>
#include <cudf_spark/round_float.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace cudf_spark_jni {

inline float __device__ generic_round(float f) { return roundf(f); }
inline double __device__ generic_round(double d) { return ::round(d); }

inline float __device__ generic_round_half_even(float f) { return rintf(f); }
inline double __device__ generic_round_half_even(double d) { return rint(d); }

template <typename T>
struct half_up_zero {
  double n;  // unused in the decimal_places = 0 case
  __device__ T operator()(T e) const { return generic_round(e); }
};

template <typename T>
struct half_even_zero {
  double n;  // unused in the decimal_places = 0 case
  __device__ T operator()(T e) const { return generic_round_half_even(e); }
};

template <typename T, cudf::rounding_method Method, bool Positive>
struct scaled_round;

template <cudf::rounding_method Method, bool Positive>
struct scaled_round<double, Method, Positive> {
  double n;

  __device__ double operator()(double x) const
  {
    auto round_value = [](double v) {
      return Method == cudf::rounding_method::HALF_UP ? ::round(v) : ::rint(v);
    };
    if constexpr (Positive) {
      double integer;
      double const fraction = ::modf(x, &integer);
      return integer + round_value(fraction * n) / n;
    } else {
      return round_value(x / n) * n;
    }
  }
};

// Scaling in float can turn a value just below a midpoint into a tie (cudf-spark#17609).
// Compute both factors in double once per column. The entire FLOAT range fits in double
// after scaling, so there is no need to split off the integer part.
template <cudf::rounding_method Method, bool Positive>
struct scaled_round<float, Method, Positive> {
  double multiplier;
  double step;
  float half_step;
  float unchanged_above;

  explicit scaled_round(double n) : multiplier(Positive ? n : 1.0 / n), step(Positive ? 1.0 / n : n)
  {
    constexpr double max_float = std::numeric_limits<float>::max();
    half_step                  = static_cast<float>(std::min(0.5 * step, max_float));
    unchanged_above            = static_cast<float>(std::min(0x1p24 * step, max_float));

    if constexpr (!Positive && Method == cudf::rounding_method::HALF_EVEN) {
      // A rounded reciprocal can move a true tie, e.g. 650000 / 1e5, off the midpoint.
      // Round the product in the opposite direction to the reciprocal error. Negating a
      // low reciprocal makes __dmul_rd round the magnitude up. We restore the sign below.
      if (std::fma(multiplier, n, -1.0) < 0) { multiplier = -multiplier; }
    }
  }

  __device__ float operator()(float x) const
  {
    float const magnitude = ::fabsf(x);
    // Beyond 2^24 steps, even the smaller adjacent FLOAT gap exceeds one step.
    // The negated comparison also passes NaNs and infinities through unchanged.
    if (!(magnitude <= unchanged_above)) { return x; }
    if (magnitude < half_step) { return 0.0f; }

    double rounded;
    if constexpr (Method == cudf::rounding_method::HALF_UP) {
      rounded = ::trunc(::fma(static_cast<double>(magnitude), multiplier, 0.5));
    } else {
      double const scaled = Positive ? magnitude * multiplier : __dmul_rd(magnitude, multiplier);
      rounded             = ::rint(scaled);
    }
    auto const result = static_cast<float>(rounded * step);
    // Spark's BigDecimal conversion drops the sign of zero.
    return result == 0.0f ? 0.0f : ::copysignf(result, x);
  }
};

template <typename T>
using half_up_positive = scaled_round<T, cudf::rounding_method::HALF_UP, true>;
template <typename T>
using half_up_negative = scaled_round<T, cudf::rounding_method::HALF_UP, false>;
template <typename T>
using half_even_positive = scaled_round<T, cudf::rounding_method::HALF_EVEN, true>;
template <typename T>
using half_even_negative = scaled_round<T, cudf::rounding_method::HALF_EVEN, false>;

template <typename T, template <typename> typename RoundFunctor>
std::unique_ptr<cudf::column> round_with(cudf::column_view const& input,
                                         int32_t decimal_places,
                                         bool normalize,
                                         cuda::stream_ref stream,
                                         cuda::mr::device_resource_ref mr)
  requires(std::is_floating_point_v<T>)
{
  using Functor = RoundFunctor<T>;

  auto result = cudf::make_fixed_width_column(input.type(),
                                              input.size(),
                                              cudf::copy_bitmask(input, stream, mr),
                                              input.null_count(),
                                              stream,
                                              mr);

  auto out_view = result->mutable_view();
  // At -39 every finite FLOAT rounds to zero. At +45 the step is smaller than even
  // the subnormal spacing. Bound the exponent before taking its magnitude.
  if constexpr (std::is_same_v<T, float>) { decimal_places = std::clamp(decimal_places, -39, 45); }
  double const factor = std::pow(10.0, std::abs(static_cast<double>(decimal_places)));

  thrust::transform(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                    input.begin<T>(),
                    input.end<T>(),
                    out_view.begin<T>(),
                    [round_value = Functor{factor}, normalize] __device__(T value) -> T {
                      auto const rounded = round_value(value);
                      return normalize && rounded == T{0} ? T{0} : rounded;
                    });

  result->set_null_count(input.null_count());

  return result;
}

struct round_type_dispatcher {
  bool normalize;

  template <typename T, typename... Args>
  std::unique_ptr<cudf::column> operator()(Args&&...)
    requires(!std::is_floating_point_v<T>)
  {
    JNI_FAIL("Type not supported for cudf_spark_jni::round");
  }

  template <typename T>
  std::unique_ptr<cudf::column> operator()(cudf::column_view const& input,
                                           int32_t decimal_places,
                                           cudf::rounding_method method,
                                           cuda::stream_ref stream,
                                           cuda::mr::device_resource_ref mr)
    requires(std::is_floating_point_v<T>)
  {
    // clang-format off
    switch (method) {
      case cudf::rounding_method::HALF_UP:
        if      (decimal_places == 0) return round_with<T, half_up_zero      >(input, decimal_places, normalize, stream, mr);
        else if (decimal_places >  0) return round_with<T, half_up_positive  >(input, decimal_places, normalize, stream, mr);
        else                          return round_with<T, half_up_negative  >(input, decimal_places, normalize, stream, mr);
      case cudf::rounding_method::HALF_EVEN:
        if      (decimal_places == 0) return round_with<T, half_even_zero    >(input, decimal_places, normalize, stream, mr);
        else if (decimal_places >  0) return round_with<T, half_even_positive>(input, decimal_places, normalize, stream, mr);
        else                          return round_with<T, half_even_negative>(input, decimal_places, normalize, stream, mr);
      default: JNI_FAIL("Undefined rounding method");
    }
    // clang-format on
  }
};

namespace {

bool should_normalize(negative_zero_policy zero_policy)
{
  switch (zero_policy) {
    case negative_zero_policy::RETAIN: return false;
    case negative_zero_policy::NORMALIZE: return true;
    default: JNI_FAIL("Undefined negative_zero_policy");
  }
}

std::unique_ptr<cudf::column> round_impl(cudf::column_view const& input,
                                         int32_t decimal_places,
                                         cudf::rounding_method method,
                                         bool normalize_negative_zero,
                                         cuda::stream_ref stream,
                                         cuda::mr::device_resource_ref mr)
{
  JNI_EXPECTS(cudf::is_numeric(input.type()) || cudf::is_fixed_point(input.type()),
              "Only integral/floating point/fixed point currently supported.");

  if (!cudf::is_floating_point(input.type())) {
    return cudf::round_decimal(input, decimal_places, method, stream, mr);
  }
  if (input.is_empty()) { return cudf::empty_like(input); }

  auto dispatch = round_type_dispatcher{normalize_negative_zero};
  return cudf::type_dispatcher(input.type(), dispatch, input, decimal_places, method, stream, mr);
}

}  // anonymous namespace

std::unique_ptr<cudf::column> round(cudf::column_view const& input,
                                    int32_t decimal_places,
                                    cudf::rounding_method method,
                                    cuda::stream_ref stream,
                                    cuda::mr::device_resource_ref mr)
{
  SRJ_FUNC_RANGE();
  return round_impl(input, decimal_places, method, false, stream, mr);
}

namespace {

/**
 * @brief Compute non-overflow range for integral type rounding.
 *
 * Returns [min_safe, max_safe] where values will NOT overflow when rounded.
 *
 * Examples:
 *   - round(127, -2) for ByteType = 100 (OK)
 *   - round(125, -1) for ByteType = 130, which overflows (throws in ANSI mode, wraps in non-ANSI)
 *
 * Statistics: All values safe when scale ≤ threshold:
 * - int8:  scale ≤ -2   (e.g., rounding to hundreds or more)
 * - int16: scale ≤ -4   (e.g., rounding to ten-thousands or more)
 * - int32: scale ≤ -8   (e.g., rounding to hundred-millions or more)
 * - int64: scale ≤ -20  (e.g., rounding to 10^20 or more)
 */
template <typename T>
std::pair<int64_t, int64_t> compute_non_overflow_range(int32_t decimal_places,
                                                       cudf::rounding_method method)
{
  int64_t const max_val = static_cast<int64_t>(std::numeric_limits<T>::max());
  int64_t const min_val = static_cast<int64_t>(std::numeric_limits<T>::min());

  // Early return: for large negative scales, all values round to 0 (safe)
  constexpr size_t type_bytes  = sizeof(T);
  constexpr int32_t safe_scale = (type_bytes == 1)   ? -2
                                 : (type_bytes == 2) ? -4
                                 : (type_bytes == 4) ? -8
                                                     : -20;
  if (decimal_places <= safe_scale) return {min_val, max_val};

  // Check rounding method
  bool half_up = (method == cudf::rounding_method::HALF_UP);
  if (!half_up && method != cudf::rounding_method::HALF_EVEN) {
    JNI_FAIL("Unsupported rounding method");
  }

  // Handle scale -19 for int64 (divisor would overflow int64)
  // From CSV analysis: scale -19 has special values for int64 only
  if (decimal_places == -19 && sizeof(T) == 8) {
    // int64, scale -19: half = 5*10^18
    return half_up ? std::make_pair(-4999999999999999999LL, 4999999999999999999LL)
                   : std::make_pair(-5000000000000000000LL, 5000000000000000000LL);
  }

  // Compute divisor = 10^(-decimal_places)
  int64_t divisor = 1;
  for (int32_t i = 0; i < -decimal_places; ++i) {
    divisor *= 10;
  }

  int64_t half     = divisor / 2;
  int64_t max_quot = max_val / divisor;
  int64_t min_quot = min_val / divisor;
  int64_t base_pos = max_quot * divisor;
  int64_t base_neg = min_quot * divisor;

  // HALF_EVEN adjustment: extend safe range by 1 when quotient is even
  int32_t even_pos = (!half_up && max_quot % 2 == 0) ? 1 : 0;
  int32_t even_neg = (!half_up && (-min_quot) % 2 == 0) ? 1 : 0;

  // Compute safe range boundaries
  int64_t max_safe =
    (base_pos <= max_val - half - even_pos) ? base_pos + half - 1 + even_pos : max_val;
  int64_t min_safe =
    (base_neg >= min_val + half - 1 + even_neg) ? base_neg - half + 1 - even_neg : min_val;

  return {min_safe, max_safe};
}

/**
 * @brief Find the first row that would overflow when rounded.
 *
 * Returns -1 if no overflow, or the row index of the first overflow.
 * - decimal_places >= 0: No overflow possible (returns identity)
 * - decimal_places < 0: Compute safe range and check values against it
 */
template <typename T>
cudf::size_type find_first_overflow_for_integral_type(cudf::column_view const& input,
                                                      int32_t decimal_places,
                                                      cudf::rounding_method method,
                                                      cuda::stream_ref stream)
{
  static_assert(cuda::std::is_integral_v<T>, "T must be an integral type");

  // decimal_places >= 0: no overflow possible (returns identity)
  if (decimal_places >= 0) { return -1; }

  // Compute safe range and check values against it
  auto [min_safe, max_safe] = compute_non_overflow_range<T>(decimal_places, method);

  auto const input_cdv =
    cudf::column_device_view::create(input, stream, cudf::get_current_device_resource_ref());
  auto overflow_iter = thrust::make_transform_iterator(
    thrust::make_counting_iterator<cudf::size_type>(0),
    [input_view = *input_cdv, min_safe, max_safe] __device__(cudf::size_type idx) -> bool {
      if (input_view.is_null(idx)) { return false; }
      auto val = static_cast<int64_t>(input_view.element<T>(idx));
      return val > max_safe || val < min_safe;
    });

  auto it = thrust::find(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                         overflow_iter,
                         overflow_iter + input.size(),
                         true);
  return (it != overflow_iter + input.size()) ? cuda::std::distance(overflow_iter, it) : -1;
}

/**
 * @brief Find first overflow row based on type.
 *
 * Uses unified logic for all integral types (int8, int16, int32, int64).
 */
struct find_overflow_dispatcher {
  template <typename T>
  cudf::size_type operator()(cudf::column_view const& input,
                             int32_t decimal_places,
                             cudf::rounding_method method,
                             cuda::stream_ref stream) const
  {
    if constexpr (cuda::std::is_integral_v<T>) {
      return find_first_overflow_for_integral_type<T>(input, decimal_places, method, stream);
    } else {
      JNI_FAIL("Unsupported type for overflow checking");
    }
  }
};

}  // anonymous namespace

std::unique_ptr<cudf::column> round(cudf::column_view const& input,
                                    int32_t decimal_places,
                                    cudf::rounding_method method,
                                    bool is_ansi_mode,
                                    cuda::stream_ref stream,
                                    cuda::mr::device_resource_ref mr)
{
  SRJ_FUNC_RANGE();
  return cudf_spark_jni::round(
    input, decimal_places, method, is_ansi_mode, negative_zero_policy::RETAIN, stream, mr);
}

std::unique_ptr<cudf::column> round(cudf::column_view const& input,
                                    int32_t decimal_places,
                                    cudf::rounding_method method,
                                    bool is_ansi_mode,
                                    negative_zero_policy zero_policy,
                                    cuda::stream_ref stream,
                                    cuda::mr::device_resource_ref mr)
{
  SRJ_FUNC_RANGE();
  bool const normalize_negative_zero = should_normalize(zero_policy);

  // Check if this is an integral type that needs overflow handling
  bool const is_integral =
    input.type().id() == cudf::type_id::INT8 || input.type().id() == cudf::type_id::INT16 ||
    input.type().id() == cudf::type_id::INT32 || input.type().id() == cudf::type_id::INT64;

  // For empty inputs, non-integral types, non-negative decimal_places, or non-ANSI mode, delegate
  // to round_impl so fixed-point output scale (-decimal_places) and type checks stay
  // consistent with cudf::round_decimal.
  if (input.is_empty() || !is_integral || decimal_places >= 0 || !is_ansi_mode) {
    return round_impl(input, decimal_places, method, normalize_negative_zero, stream, mr);
  }

  // ANSI mode: Check for overflow before throwing exception
  // First, check if overflow would occur
  auto const overflow_row_index = cudf::type_dispatcher(
    input.type(), find_overflow_dispatcher{}, input, decimal_places, method, stream);

  if (overflow_row_index >= 0) {
    // Overflow detected at row index, throw exception
    throw exception_with_row_index(overflow_row_index);
  }

  // No overflow, perform normal rounding
  return round_impl(input, decimal_places, method, normalize_negative_zero, stream, mr);
}

}  // namespace cudf_spark_jni
