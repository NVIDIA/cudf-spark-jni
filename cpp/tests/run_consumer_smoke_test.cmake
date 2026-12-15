# =============================================================================
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License. You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software distributed under the License
# is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
# or implied. See the License for the specific language governing permissions and limitations under
# the License.
# =============================================================================

set(_stage_dir "${CONSUMER_TEST_ROOT}/stage")
set(_src_dir "${CONSUMER_TEST_ROOT}/src")
set(_bld_dir "${CONSUMER_TEST_ROOT}/build")

file(REMOVE_RECURSE "${CONSUMER_TEST_ROOT}")
file(MAKE_DIRECTORY "${_src_dir}")

execute_process(
  COMMAND "${CMAKE_COMMAND}" --install "${CUDF_SPARK_LIB_BINARY_DIR}" --prefix "${_stage_dir}"
  RESULT_VARIABLE _install_rc
)
if(NOT _install_rc EQUAL 0)
  message(FATAL_ERROR "cmake --install failed with exit code ${_install_rc}")
endif()

file(GLOB _installed_headers LIST_DIRECTORIES FALSE "${_stage_dir}/include/cudf_spark/*.hpp")
list(SORT _installed_headers)
if(NOT _installed_headers)
  message(FATAL_ERROR "No public headers installed under ${_stage_dir}/include/cudf_spark/")
endif()

set(_tu_sources "")
set(_extern_decls "")
set(_extern_calls "")

foreach(_hdr IN LISTS _installed_headers)
  get_filename_component(_hdr_name "${_hdr}" NAME)
  get_filename_component(_hdr_stem "${_hdr}" NAME_WE)
  string(MAKE_C_IDENTIFIER "check_hdr_${_hdr_stem}" _fn_name)
  set(_tu_name "hdr_${_hdr_stem}.cpp")
  file(
    WRITE "${_src_dir}/${_tu_name}"
    "#include <cudf_spark/${_hdr_name}>\n\nint ${_fn_name}() { return 0; }\n"
  )
  list(APPEND _tu_sources "${_tu_name}")
  string(APPEND _extern_decls "int ${_fn_name}();\n")
  string(APPEND _extern_calls "  total += ${_fn_name}();\n")
endforeach()

file(
  WRITE "${_src_dir}/main.cpp"
  "#include <cudf/column/column_factories.hpp>\n"
  "#include <cudf/fixed_point/fixed_point.hpp>\n"
  "#include <cudf_spark/get_json_object.hpp>\n"
  "#include <cudf_spark/round_float.hpp>\n"
  "#include <cudf_spark/utilities.hpp>\n"
  "#include <cassert>\n\n"
  "${_extern_decls}\n"
  "int main()\n"
  "{\n"
  "  int total = 0;\n"
  "${_extern_calls}"
  "  assert(total == 0);\n"
  "  assert(cudf_spark::is_basic_spark_numeric(cudf::data_type{cudf::type_id::INT64}));\n"
  "  auto parsed = cudf_spark::parse_json_path(\"$.store.book[0]['title']\");\n"
  "  assert(parsed.has_value() && parsed->size() == 4);\n"
  "  assert(!cudf_spark::parse_json_path(\"$.*\").has_value());\n"
  "  auto empty_dec = cudf::make_empty_column(\n"
  "    cudf::data_type{cudf::type_id::DECIMAL128, numeric::scale_type{-4}});\n"
  "  auto rounded =\n"
  "    cudf_spark::round(*empty_dec, 1, cudf::rounding_method::HALF_UP, /*is_ansi_mode=*/true);\n"
  "  assert(rounded->size() == 0);\n"
  "  assert((rounded->type() ==\n"
  "          cudf::data_type{cudf::type_id::DECIMAL128, numeric::scale_type{-1}}));\n"
  "  return 0;\n"
  "}\n"
)

string(JOIN " " _tu_sources_joined ${_tu_sources})
file(
  WRITE "${_src_dir}/CMakeLists.txt"
  "cmake_minimum_required(VERSION 4.3 FATAL_ERROR)\n"
  "project(cudf_spark_lib_consumer_smoke LANGUAGES CXX)\n"
  "set(CMAKE_CXX_STANDARD 20)\n"
  "set(CMAKE_CXX_STANDARD_REQUIRED ON)\n"
  "set(CMAKE_CXX_EXTENSIONS ON)\n"
  "find_package(cudf_spark_lib ${EXPECTED_VERSION} EXACT REQUIRED)\n"
  "add_executable(consumer_smoke main.cpp ${_tu_sources_joined})\n"
  "target_link_libraries(consumer_smoke PRIVATE cudf_spark::cudf_spark_lib)\n"
)

set(_prefix_paths "${_stage_dir}")
if(CUDF_INSTALL_DIR)
  list(APPEND _prefix_paths "${CUDF_INSTALL_DIR}")
endif()
string(REPLACE ";" "\\;" _escaped_prefix_path "${_prefix_paths}")

set(_build_opts
  "-DCMAKE_CXX_COMPILER=${CXX_COMPILER}"
  "-DCMAKE_BUILD_TYPE=Release"
  "-DCMAKE_PREFIX_PATH=${_escaped_prefix_path}"
)
if(MAKE_PROGRAM)
  list(APPEND _build_opts "-DCMAKE_MAKE_PROGRAM=${MAKE_PROGRAM}")
endif()
if(CXX_COMPILER_LAUNCHER)
  list(APPEND _build_opts "-DCMAKE_CXX_COMPILER_LAUNCHER=${CXX_COMPILER_LAUNCHER}")
endif()
if(CUDF_DIR_HINT)
  list(APPEND _build_opts "-Dcudf_DIR=${CUDF_DIR_HINT}")
endif()
if(CUDA_TOOLKIT_ROOT)
  list(APPEND _build_opts "-DCUDAToolkit_ROOT=${CUDA_TOOLKIT_ROOT}")
endif()

set(_ld_paths "${_stage_dir}/lib64" "${_stage_dir}/lib")
if(CUDF_INSTALL_DIR)
  list(APPEND _ld_paths "${CUDF_INSTALL_DIR}/lib64" "${CUDF_INSTALL_DIR}/lib")
endif()
if(DEFINED ENV{LD_LIBRARY_PATH} AND NOT "$ENV{LD_LIBRARY_PATH}" STREQUAL "")
  list(APPEND _ld_paths "$ENV{LD_LIBRARY_PATH}")
endif()
string(JOIN ":" _joined_ld_path ${_ld_paths})
set(ENV{LD_LIBRARY_PATH} "${_joined_ld_path}")

execute_process(
  COMMAND
    "${CTEST_CMD}" --build-and-test "${_src_dir}" "${_bld_dir}"
    --build-generator "${GENERATOR}"
    --build-options ${_build_opts}
    --test-command "${_bld_dir}/consumer_smoke"
  RESULT_VARIABLE _smoke_rc
)
if(NOT _smoke_rc EQUAL 0)
  message(FATAL_ERROR "External consumer smoke test failed with exit code ${_smoke_rc}")
endif()
