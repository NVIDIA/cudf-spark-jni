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

#pragma once

#include <cudf/types.hpp>

#include <stdexcept>

namespace cudf_spark {

/**
 * @brief Exception class indicating which row in a column caused an error.
 *
 * Typically used in ANSI mode to indicate which row caused an arithmetic or cast error.
 */
class exception_with_row_index : public std::runtime_error {
 public:
  /**
   * @brief Constructs an exception_with_row_index with the row index that caused an error.
   */
  explicit exception_with_row_index(cudf::size_type row_index)
    : std::runtime_error(""), _row_index(row_index)
  {
  }

  /**
   * @brief Get the row index that caused the error.
   *
   * @return cudf::size_type row index
   */
  [[nodiscard]] cudf::size_type get_row_index() const { return _row_index; }

 private:
  cudf::size_type _row_index;
};

}  // namespace cudf_spark
