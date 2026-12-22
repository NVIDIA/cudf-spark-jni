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

#include <cstddef>

namespace cudf_spark_jni {

/** Minimum eligible copy size in bytes, or zero if streaming stores are unavailable. */
std::size_t min_stream_size();

/**
 * @brief Copy host bytes synchronously, preferring streaming stores for disjoint ranges.
 *
 * Overlap within one mapping is supported. Distinct mappings must not alias the same bytes.
 *
 * @param dst Writable destination of at least size bytes
 * @param src Readable source of at least size bytes
 * @param size Number of bytes to copy
 * @return Whether the explicit streaming store path was used
 */
bool copy_bytes(char* dst, char const* src, std::size_t size);

}  // namespace cudf_spark_jni
