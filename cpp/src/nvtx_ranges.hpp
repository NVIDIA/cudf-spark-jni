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

#pragma once

#include <nvtx3/nvtx3.hpp>

namespace cudf_spark {

/**
 * @brief Tag type for the cudf_spark NVTX domain.
 */
struct lib_domain {
  static constexpr char const* name{"cudf_spark"};
};

}  // namespace cudf_spark

#define CUDF_SPARK_FUNC_RANGE() NVTX3_FUNC_RANGE_IN(cudf_spark::lib_domain)
