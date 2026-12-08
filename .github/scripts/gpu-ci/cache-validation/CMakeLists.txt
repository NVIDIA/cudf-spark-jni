# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.18)
project(PRCacheValidation LANGUAGES CXX)
if(FAIL_AT STREQUAL "configure")
  message(FATAL_ERROR "Intentional cache validation: configure failed before project compilation")
elseif(NOT FAIL_AT STREQUAL "compile")
  message(FATAL_ERROR "Expected a configure or compile validation")
endif()

set(source "${CMAKE_CURRENT_LIST_DIR}/../../../../src/main/cpp/src/ci_cache_validation.cpp")
add_library(cacheable_object OBJECT "${source}")
add_library(deliberate_error OBJECT "${source}")
target_compile_definitions(deliberate_error PRIVATE CI_EXPECT_COMPILE_FAILURE)
add_dependencies(deliberate_error cacheable_object)
