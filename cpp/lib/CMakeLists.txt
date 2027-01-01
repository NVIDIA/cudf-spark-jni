# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 4.3 FATAL_ERROR)

if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
  set(_default_cudf_dir "${CMAKE_CURRENT_SOURCE_DIR}/../../thirdparty/cudf")
  if(DEFINED ENV{CUDF_ROOT} AND NOT "$ENV{CUDF_ROOT}" STREQUAL "")
    set(_default_cudf_dir "$ENV{CUDF_ROOT}")
  endif()
  set(CUDF_DIR "${_default_cudf_dir}" CACHE STRING "path to cudf repository")
  set(CUDF_INSTALL_DIR "$ENV{CUDF_INSTALL_DIR}" CACHE STRING "path to libcudf install root")
  set(CUDA_STATIC_RUNTIME ON)
  include("${CUDF_DIR}/cmake/rapids_config.cmake")
  include(rapids-cmake)
  include(rapids-cpm)
  include(rapids-cuda)
  include(rapids-export)
  include(rapids-find)
  rapids_cpm_init()
  rapids_cuda_init_architectures(CUDF_SPARK_LIB)
endif()

# Record caller intent before options/dependencies populate cache variables.
set(_cudf_spark_user_set_shared FALSE)
if(DEFINED BUILD_SHARED_LIBS)
  set(_cudf_spark_user_set_shared TRUE)
  set(_cudf_spark_user_shared_val "${BUILD_SHARED_LIBS}")
endif()

if(NOT DEFINED CUDF_USE_PER_THREAD_DEFAULT_STREAM)
  set(_cudf_spark_ptds_user_set FALSE)
elseif(DEFINED CACHE{_CUDF_SPARK_PTDS_INHERITED}
       AND "${CUDF_USE_PER_THREAD_DEFAULT_STREAM}" STREQUAL "$CACHE{_CUDF_SPARK_PTDS_INHERITED}")
  set(_cudf_spark_ptds_user_set FALSE)
else()
  set(_cudf_spark_ptds_user_set TRUE)
  unset(_CUDF_SPARK_PTDS_INHERITED CACHE)
endif()

project(CUDF_SPARK_LIB VERSION 27.02.00 LANGUAGES CXX CUDA)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

option(CUDF_USE_PER_THREAD_DEFAULT_STREAM "Build with per-thread default stream" ON)
option(BUILD_TESTS "Configure CMake to build tests" OFF)
option(HIDE_PRIVATE_CUDA_SYMBOLS "Hide private symbols from static CUDA compiler libraries" ON)
option(CUDF_SPARK_LIB_INSTALL "Install cudf_spark_lib targets, headers, and CMake package"
       ${CUDF_SPARK_LIB_IS_TOP_LEVEL})
set(CUDF_SPARK_LIB_BUILD_SHARED "AUTO" CACHE STRING
    "Build cudf_spark_lib as a shared library (AUTO, ON, OFF)")
set(RMM_LOGGING_LEVEL "INFO" CACHE STRING "Choose the logging level.")

rapids_find_package(CUDAToolkit REQUIRED)
if(CUDF_SPARK_LIB_IS_TOP_LEVEL)
  rapids_cmake_build_type("Release")
endif()

if(CUDF_INSTALL_DIR)
  list(PREPEND CMAKE_PREFIX_PATH
    "${CUDF_INSTALL_DIR}" "${CUDF_INSTALL_DIR}/lib64/cmake" "${CUDF_INSTALL_DIR}/lib/cmake")
endif()

if(BUILD_TESTS AND NOT TARGET GTest::gtest)
  include(${rapids-cmake-dir}/cpm/gtest.cmake)
  rapids_cpm_gtest(BUILD_STATIC)
endif()

if(NOT TARGET cudf::cudf)
  rapids_find_package(cudf REQUIRED)
endif()

if(BUILD_TESTS AND NOT TARGET cudf::cudftestutil)
  get_target_property(_cudf_absorbed cudf::cudf CUDF_STATIC_LINKED_PROJECTS)
  if(_cudf_absorbed AND "rmm" IN_LIST _cudf_absorbed AND NOT TARGET rmm::rmm)
    add_library(rmm::rmm INTERFACE IMPORTED)
    target_link_libraries(rmm::rmm INTERFACE cudf::cudf)
  endif()
  rapids_find_package(cudf REQUIRED COMPONENTS testing)
endif()

get_target_property(_cudf_defs cudf::cudf INTERFACE_COMPILE_DEFINITIONS)
set(_cudf_has_ptds FALSE)
if(_cudf_defs AND "CUDF_USE_PER_THREAD_DEFAULT_STREAM" IN_LIST _cudf_defs)
  set(_cudf_has_ptds TRUE)
endif()
if(_cudf_spark_ptds_user_set)
  if((CUDF_USE_PER_THREAD_DEFAULT_STREAM AND NOT _cudf_has_ptds)
     OR (NOT CUDF_USE_PER_THREAD_DEFAULT_STREAM AND _cudf_has_ptds))
    message(FATAL_ERROR
      "CUDF_USE_PER_THREAD_DEFAULT_STREAM=${CUDF_USE_PER_THREAD_DEFAULT_STREAM} conflicts with "
      "the installed cudf::cudf target (PTDS=${_cudf_has_ptds}). Pass "
      "-UCUDF_USE_PER_THREAD_DEFAULT_STREAM to clear any cached value and inherit from "
      "cudf::cudf, or set it to match.")
  endif()
else()
  set(CUDF_USE_PER_THREAD_DEFAULT_STREAM ${_cudf_has_ptds} CACHE BOOL
      "Build with per-thread default stream (inherited from cudf::cudf)" FORCE)
  set(_CUDF_SPARK_PTDS_INHERITED "${CUDF_USE_PER_THREAD_DEFAULT_STREAM}" CACHE INTERNAL "" FORCE)
endif()

if(NOT TARGET nvtx3::nvtx3-cpp)
  find_package(nvtx3 QUIET)
endif()
if(NOT TARGET nvtx3::nvtx3-cpp)
  set(_nvtx3_inc "")
  get_target_property(_cudf_incs cudf::cudf INTERFACE_INCLUDE_DIRECTORIES)
  foreach(_inc_dir IN LISTS _cudf_incs)
    if(NOT _inc_dir MATCHES "^\\$<" AND EXISTS "${_inc_dir}/nvtx3/nvtx3.hpp")
      set(_nvtx3_inc "${_inc_dir}")
      break()
    endif()
  endforeach()
  if(NOT _nvtx3_inc AND CUDF_INSTALL_DIR AND EXISTS "${CUDF_INSTALL_DIR}/include/nvtx3/nvtx3.hpp")
    set(_nvtx3_inc "${CUDF_INSTALL_DIR}/include")
  endif()
  if(_nvtx3_inc)
    add_library(nvtx3::nvtx3-cpp INTERFACE IMPORTED)
    target_include_directories(nvtx3::nvtx3-cpp SYSTEM INTERFACE "${_nvtx3_inc}")
  else()
    include(${rapids-cmake-dir}/cpm/nvtx3.cmake)
    rapids_cpm_nvtx3()
  endif()
endif()

# Non-installed build-local INTERFACE targets shared between cpp/lib and JNI adapter
if(NOT TARGET cudf_spark::nvtx)
  add_library(cudf_spark_nvtx INTERFACE)
  add_library(cudf_spark::nvtx ALIAS cudf_spark_nvtx)
  target_include_directories(cudf_spark_nvtx INTERFACE
    "$<BUILD_INTERFACE:${CUDF_SPARK_LIB_SOURCE_DIR}/internal/instrumentation>")
  target_link_libraries(cudf_spark_nvtx INTERFACE nvtx3::nvtx3-cpp)
endif()

if(NOT TARGET cudf_spark::internal_support)
  add_library(cudf_spark_internal_support INTERFACE)
  add_library(cudf_spark::internal_support ALIAS cudf_spark_internal_support)
  target_include_directories(cudf_spark_internal_support INTERFACE
    "$<BUILD_INTERFACE:${CUDF_SPARK_LIB_SOURCE_DIR}/internal/support>")
endif()

get_target_property(CUDF_CXX_FLAGS cudf::cudf CUDF_CXX_FLAGS)
get_target_property(CUDF_CUDA_FLAGS cudf::cudf CUDF_CUDA_FLAGS)
get_target_property(CUDF_CXX_DEFINITIONS cudf::cudf CUDF_CXX_DEFINITIONS)
get_target_property(CUDF_CUDA_DEFINITIONS cudf::cudf CUDF_CUDA_DEFINITIONS)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

get_target_property(_cudf_lib_type cudf::cudf TYPE)
string(TOUPPER "${CUDF_SPARK_LIB_BUILD_SHARED}" _build_shared_mode)
if(CUDF_SPARK_LIB_FORCE_STATIC_PIC)
  set(_cudf_spark_lib_type STATIC)
elseif(_build_shared_mode STREQUAL "AUTO")
  if(_cudf_spark_user_set_shared)
    if(_cudf_spark_user_shared_val)
      set(_cudf_spark_lib_type SHARED)
    else()
      set(_cudf_spark_lib_type STATIC)
    endif()
  elseif(_cudf_lib_type STREQUAL "STATIC_LIBRARY")
    set(_cudf_spark_lib_type STATIC)
  else()
    set(_cudf_spark_lib_type SHARED)
  endif()
elseif(_build_shared_mode MATCHES "^(ON|TRUE|YES|1)$")
  set(_cudf_spark_lib_type SHARED)
elseif(_build_shared_mode MATCHES "^(OFF|FALSE|NO|0)$")
  set(_cudf_spark_lib_type STATIC)
else()
  message(FATAL_ERROR
    "Invalid CUDF_SPARK_LIB_BUILD_SHARED='${CUDF_SPARK_LIB_BUILD_SHARED}'. "
    "Expected AUTO, ON/TRUE/YES/1, or OFF/FALSE/NO/0.")
endif()

if(_cudf_spark_lib_type STREQUAL "SHARED" AND _cudf_lib_type STREQUAL "STATIC_LIBRARY")
  message(FATAL_ERROR
    "Cannot build shared cudf_spark_lib against a static cudf::cudf library because cudf::cudf "
    "is linked PUBLIC, which would embed duplicate static copies of libcudf in both "
    "libcudf_spark_lib.so and downstream consumers.")
endif()

add_library(
  cudf_spark_lib ${_cudf_spark_lib_type}
  src/arithmetic/decimal_utils.cu
  src/arithmetic/multiply.cu
  src/arithmetic/round_float.cu
  src/conditionals/case_when.cu
  src/json/get_json_object.cu
  src/json/json_path.cpp
  src/strings/dictionary_strings.cu
  src/utilities/cuda_memcpy.cu
  src/utilities/exception_with_row_index_utilities.cu
  src/utilities/utilities.cu
)
add_library(cudf_spark::cudf_spark_lib ALIAS cudf_spark_lib)

target_sources(
  cudf_spark_lib
  PUBLIC FILE_SET HEADERS
         BASE_DIRS "${CUDF_SPARK_LIB_SOURCE_DIR}/include"
         FILES
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/case_when.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/decimal_utils.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/dictionary_strings.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/exception_with_row_index.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/exception_with_row_index_utilities.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/get_json_object.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/json_path.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/multiply.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/round_float.hpp"
)

set_target_properties(
  cudf_spark_lib
  PROPERTIES BUILD_RPATH "\$ORIGIN"
             INSTALL_RPATH "\$ORIGIN"
             CXX_STANDARD 20
             CXX_STANDARD_REQUIRED ON
             CXX_EXTENSIONS ON
             CUDA_STANDARD 20
             CUDA_STANDARD_REQUIRED ON
             POSITION_INDEPENDENT_CODE ON
             INTERFACE_POSITION_INDEPENDENT_CODE ON
             CUDA_RUNTIME_LIBRARY Static
)

target_compile_options(
  cudf_spark_lib PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${CUDF_CXX_FLAGS}>"
                         "$<$<COMPILE_LANGUAGE:CUDA>:${CUDF_CUDA_FLAGS}>"
)

target_include_directories(cudf_spark_lib SYSTEM PRIVATE "${CUDAToolkit_INCLUDE_DIRS}")

target_compile_definitions(
  cudf_spark_lib PUBLIC "$<$<COMPILE_LANGUAGE:CXX>:${CUDF_CXX_DEFINITIONS}>"
                        "$<BUILD_INTERFACE:$<$<COMPILE_LANGUAGE:CUDA>:${CUDF_CUDA_DEFINITIONS}>>"
)

target_link_libraries(
  cudf_spark_lib
  PUBLIC cudf::cudf
         "$<LINK_ONLY:$<TARGET_NAME_IF_EXISTS:zstd::libzstd_static>>"
  PRIVATE "$<BUILD_LOCAL_INTERFACE:cudf_spark::nvtx>"
          "$<BUILD_LOCAL_INTERFACE:cudf_spark::internal_support>"
)

if(_cudf_spark_lib_type STREQUAL "SHARED")
  if(HIDE_PRIVATE_CUDA_SYMBOLS)
    target_link_options(
      cudf_spark_lib
      PRIVATE "LINKER:--exclude-libs,libnvrtc_static.a"
              "LINKER:--exclude-libs,libnvrtc-builtins_static.a"
              "LINKER:--exclude-libs,libnvptxcompiler_static.a"
              "LINKER:--exclude-libs,libnvJitLink_static.a"
              "LINKER:--exclude-libs,libnvcomp_static.a"
    )
  endif()
  rapids_cuda_set_runtime(cudf_spark_lib USE_STATIC ON)
endif()

if(CUDF_SPARK_LIB_INSTALL)
  if(NOT cudf_VERSION)
    get_target_property(cudf_VERSION cudf::cudf VERSION)
  endif()
  if(NOT cudf_VERSION)
    message(FATAL_ERROR "Unable to determine installed cudf_VERSION for package config generation.")
  endif()

  install(
    TARGETS cudf_spark_lib
    EXPORT cudf_spark_lib-targets
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    FILE_SET HEADERS DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
  )

  install(
    EXPORT cudf_spark_lib-targets
    FILE cudf_spark_lib-targets.cmake
    NAMESPACE cudf_spark::
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/cudf_spark_lib"
  )

  configure_package_config_file(
    "${CUDF_SPARK_LIB_SOURCE_DIR}/cmake/cudf_spark_lib-config.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/cudf_spark_lib-config.cmake"
    INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/cudf_spark_lib"
  )

  write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/cudf_spark_lib-config-version.cmake"
    VERSION "${PROJECT_VERSION}"
    COMPATIBILITY SameMinorVersion
  )

  install(
    FILES "${CMAKE_CURRENT_BINARY_DIR}/cudf_spark_lib-config.cmake"
          "${CMAKE_CURRENT_BINARY_DIR}/cudf_spark_lib-config-version.cmake"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/cudf_spark_lib"
  )
endif()

if(BUILD_TESTS)
  include(CTest)
  add_subdirectory(tests)
endif()
