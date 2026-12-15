/*
 * Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "../../../../cpp/src/json_parser.cuh"

namespace cudf_spark_jni {
using cudf_spark::char_range;
using cudf_spark::char_range_reader;
using cudf_spark::escape_style;
using cudf_spark::json_parser;
using cudf_spark::json_parser_impl;
using cudf_spark::json_token;
using cudf_spark::MAX_JSON_NESTING_DEPTH;
using cudf_spark::max_num_len;
using cudf_spark::swar_load32;
using cudf_spark::swar_load64;
using cudf_spark::swar_lowest_flag_offset32;
using cudf_spark::swar_lowest_flag_offset64;
using cudf_spark::swar_masked_head32;
using cudf_spark::swar_masked_head64;
using cudf_spark::swar_zero_byte_flags32;
using cudf_spark::swar_zero_byte_flags64;
}  // namespace cudf_spark_jni
