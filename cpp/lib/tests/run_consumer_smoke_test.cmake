# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set(_work_root "${CUDF_SPARK_LIB_BUILD_DIR}/consumer_smoke_test")
set(_stage_dir "${_work_root}/stage")
set(_reloc_dir "${_work_root}/relocated")
set(_src_dir "${_work_root}/src")
set(_bld_dir "${_work_root}/build")

file(REMOVE_RECURSE "${_work_root}")
file(MAKE_DIRECTORY "${_stage_dir}" "${_src_dir}" "${_bld_dir}")

execute_process(
  COMMAND "${CMAKE_COMMAND}" --install "${CUDF_SPARK_LIB_BUILD_DIR}" --prefix "${_stage_dir}"
  RESULT_VARIABLE _install_rc
)
if(NOT _install_rc EQUAL 0)
  message(FATAL_ERROR "cmake --install failed with exit code ${_install_rc}")
endif()

# Relocate installed package and delete the original install staging prefix to ensure
# exported CMake config/targets contain no hardcoded install-staging paths.
file(RENAME "${_stage_dir}" "${_reloc_dir}")

# Verify the exact 8-header public allowlist and confirm private headers were not installed.
set(_expected_headers
  case_when.hpp
  decimal_utils.hpp
  exception_with_row_index.hpp
  exception_with_row_index_utilities.hpp
  get_json_object.hpp
  json_path.hpp
  multiply.hpp
  round_float.hpp
)
file(GLOB _installed_paths RELATIVE "${_reloc_dir}/include/cudf_spark"
     "${_reloc_dir}/include/cudf_spark/*")
list(SORT _installed_paths)
list(SORT _expected_headers)
if(NOT "${_installed_paths}" STREQUAL "${_expected_headers}")
  message(FATAL_ERROR
    "Installed headers mismatch!\n  Expected: ${_expected_headers}\n  Actual:   ${_installed_paths}")
endif()

set(_hdr_tus "")
foreach(_hdr IN LISTS _expected_headers)
  string(MAKE_C_IDENTIFIER "hdr_${_hdr}" _id)
  set(_tu "${_src_dir}/${_id}.cpp")
  file(WRITE "${_tu}"
    "#include <cudf_spark/${_hdr}>\nint check_${_id}() { return 0; }\n")
  list(APPEND _hdr_tus "${_id}.cpp")
endforeach()

file(WRITE "${_src_dir}/main.cpp" [=[
#include <cudf_spark/case_when.hpp>
#include <cudf_spark/decimal_utils.hpp>
#include <cudf_spark/exception_with_row_index.hpp>
#include <cudf_spark/exception_with_row_index_utilities.hpp>
#include <cudf_spark/get_json_object.hpp>
#include <cudf_spark/json_path.hpp>
#include <cudf_spark/multiply.hpp>
#include <cudf_spark/round_float.hpp>

#include <cudf/column/column_factories.hpp>
#include <cudf/fixed_point/fixed_point.hpp>

int main()
{
  auto empty_json = cudf::make_empty_column(cudf::type_id::STRING);
  auto json = cudf_spark_jni::get_json_object_from_path(cudf::strings_column_view{*empty_json}, "$");
  if (json->size() != 0 || json->type().id() != cudf::type_id::STRING) { return 7; }
  auto const parsed_path = cudf_spark_jni::parse_json_path("$.store.book[0]");
  if (!parsed_path.has_value() || parsed_path->size() != 3) { return 5; }
  auto empty_dec = cudf::make_empty_column(
    cudf::data_type{cudf::type_id::DECIMAL128, numeric::scale_type{-4}});
  auto rounded =
    cudf_spark_jni::round(*empty_dec, 1, cudf::rounding_method::HALF_UP, /*is_ansi_mode=*/true);
  if (rounded->size() != 0) { return 1; }
  if (rounded->type() != cudf::data_type{cudf::type_id::DECIMAL128, numeric::scale_type{-1}}) {
    return 2;
  }

  auto empty_f64 = cudf::make_empty_column(cudf::type_id::FLOAT64);
  auto norm_f64  = cudf_spark_jni::round(*empty_f64,
                                         0,
                                         cudf::rounding_method::HALF_UP,
                                         /*is_ansi_mode=*/true,
                                         cudf_spark_jni::negative_zero_policy::NORMALIZE);
  if (norm_f64->size() != 0 || norm_f64->type().id() != cudf::type_id::FLOAT64) { return 8; }

  auto empty_i64 = cudf::make_empty_column(cudf::type_id::INT64);
  auto made_dec  = cudf_spark_jni::make_decimal(*empty_i64, 9, -40, /*null_on_overflow=*/false);
  if (made_dec->size() != 0 ||
      made_dec->type() != cudf::data_type{cudf::type_id::DECIMAL32, numeric::scale_type{40}}) {
    return 9;
  }

  auto prod_tbl = cudf::jni::multiply_decimal128(*empty_dec, *empty_dec, -2, true);
  if (prod_tbl->num_columns() != 2 || prod_tbl->num_rows() != 0) { return 3; }

  auto empty_i32 = cudf::make_empty_column(cudf::type_id::INT32);
  auto mul_col   = cudf_spark_jni::multiply(*empty_i32, *empty_i32, true, false);
  if (mul_col->size() != 0 || mul_col->type().id() != cudf::type_id::INT32) { return 4; }

  cudf_spark_jni::throw_row_error_if_any(*empty_i32, *mul_col);

  auto predicate = cudf::make_empty_column(cudf::type_id::BOOL8);
  auto indices = cudf_spark_jni::select_first_true_index(cudf::table_view{{predicate->view()}});
  if (indices->size() != 0 || indices->type().id() != cudf::type_id::INT32) { return 6; }
  return 0;
}
]=])

string(JOIN " " _hdr_tus_str ${_hdr_tus})
file(WRITE "${_src_dir}/CMakeLists.txt" "
cmake_minimum_required(VERSION 4.3 FATAL_ERROR)
project(cudf_spark_lib_external_consumer LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS ON)
find_package(cudf_spark_lib ${CUDF_SPARK_LIB_VERSION} EXACT REQUIRED CONFIG)
add_executable(consumer_smoke main.cpp ${_hdr_tus_str})
target_link_libraries(consumer_smoke PRIVATE cudf_spark::cudf_spark_lib)
")

set(_prefix "${_reloc_dir}")
if(CUDF_INSTALL_DIR)
  list(APPEND _prefix "${CUDF_INSTALL_DIR}")
endif()
if(CMAKE_PREFIX_PATH)
  list(APPEND _prefix ${CMAKE_PREFIX_PATH})
endif()
list(REMOVE_DUPLICATES _prefix)
string(REPLACE ";" "\\;" _escaped_prefix "${_prefix}")

set(_cfg_args
  "-DCMAKE_BUILD_TYPE=Release"
  "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}"
  "-DCMAKE_CXX_COMPILER_LAUNCHER="
  "-DCMAKE_PREFIX_PATH=${_escaped_prefix}"
)
if(CMAKE_MAKE_PROGRAM)
  list(APPEND _cfg_args "-DCMAKE_MAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}")
endif()

execute_process(
  COMMAND "${CMAKE_COMMAND}" -S "${_src_dir}" -B "${_bld_dir}" -G "${CMAKE_GENERATOR}" ${_cfg_args}
  RESULT_VARIABLE _cfg_rc
)
if(NOT _cfg_rc EQUAL 0)
  message(FATAL_ERROR "External consumer CMake configure failed with exit code ${_cfg_rc}")
endif()

execute_process(
  COMMAND "${CMAKE_COMMAND}" --build "${_bld_dir}" --config Release
  RESULT_VARIABLE _bld_rc
)
if(NOT _bld_rc EQUAL 0)
  message(FATAL_ERROR "External consumer build failed with exit code ${_bld_rc}")
endif()

set(_consumer_exe "${_bld_dir}/consumer_smoke${CMAKE_EXECUTABLE_SUFFIX}")
if(EXISTS "${_bld_dir}/Release/consumer_smoke${CMAKE_EXECUTABLE_SUFFIX}")
  set(_consumer_exe "${_bld_dir}/Release/consumer_smoke${CMAKE_EXECUTABLE_SUFFIX}")
endif()

set(_ld_path "${_reloc_dir}/lib64:${_reloc_dir}/lib")
if(CUDF_INSTALL_DIR)
  set(_ld_path "${CUDF_INSTALL_DIR}/lib64:${CUDF_INSTALL_DIR}/lib:${_ld_path}")
endif()
if(DEFINED ENV{LD_LIBRARY_PATH} AND NOT "$ENV{LD_LIBRARY_PATH}" STREQUAL "")
  set(_ld_path "${_ld_path}:$ENV{LD_LIBRARY_PATH}")
endif()

execute_process(
  COMMAND "${CMAKE_COMMAND}" -E env "LD_LIBRARY_PATH=${_ld_path}" "JAVA_HOME="
          "${_consumer_exe}"
  RESULT_VARIABLE _run_rc
)
if(NOT _run_rc EQUAL 0)
  message(FATAL_ERROR "External consumer execution failed with exit code ${_run_rc}")
endif()
