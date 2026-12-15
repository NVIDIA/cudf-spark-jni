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

cmake_minimum_required(VERSION 4.3 FATAL_ERROR)

if(NOT COMMAND rapids_cpm_init)
  if(DEFINED ENV{CUDF_ROOT} AND NOT "$ENV{CUDF_ROOT}" STREQUAL "")
    set(_default_cudf_dir "$ENV{CUDF_ROOT}")
  else()
    set(_default_cudf_dir "${CMAKE_CURRENT_SOURCE_DIR}/../thirdparty/cudf")
  endif()
  set(CUDF_DIR
      "${_default_cudf_dir}"
      CACHE STRING "path to cudf repository"
  )
  set(CUDF_INSTALL_DIR
      "$ENV{CUDF_INSTALL_DIR}"
      CACHE STRING "path to libcudf install root"
  )

  # libcudf's kvikio dependency requires this to be set when statically linking CUDA runtime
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

project(
  CUDF_SPARK_LIB
  VERSION 27.02.00
  LANGUAGES CXX CUDA
)

# We use no C++20 modules; disable module scanning so CMake emits no ninja dyndep phase. Otherwise
# its dyndep refresh trips ninja's RefreshDyndepDependents assertion on incremental rebuilds after
# a structural source change. Mirrors libcudf (nvidia/cudf#19192).
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

# ##################################################################################################
# * build options ---------------------------------------------------------------------------------

if(NOT DEFINED CUDF_USE_PER_THREAD_DEFAULT_STREAM)
  set(_cudf_spark_ptds_user_set FALSE)
elseif(DEFINED CACHE{_CUDF_SPARK_PTDS_INHERITED}
       AND "${CUDF_USE_PER_THREAD_DEFAULT_STREAM}" STREQUAL
           "$CACHE{_CUDF_SPARK_PTDS_INHERITED}")
  set(_cudf_spark_ptds_user_set FALSE)
else()
  set(_cudf_spark_ptds_user_set TRUE)
  unset(_CUDF_SPARK_PTDS_INHERITED CACHE)
endif()
option(CUDF_USE_PER_THREAD_DEFAULT_STREAM "Build with per-thread default stream" ON)
option(BUILD_TESTS "Configure CMake to build tests" OFF)
option(CUDF_SPARK_LIB_INSTALL "Install cudf_spark_lib targets, headers, and CMake package" ON)
option(HIDE_PRIVATE_CUDA_SYMBOLS "Hide private symbols from static CUDA compiler libraries" ON)
set(CUDF_SPARK_LIB_BUILD_SHARED
    "AUTO"
    CACHE STRING "Build cudf_spark_lib as shared library (AUTO, ON, OFF)"
)
set_property(CACHE CUDF_SPARK_LIB_BUILD_SHARED PROPERTY STRINGS "AUTO" "ON" "OFF")

set(CUDF_SPARK_LIB_BUILD_TESTS ${BUILD_TESTS})

# Set RMM logging level
set(RMM_LOGGING_LEVEL
    "INFO"
    CACHE STRING "Choose the logging level."
)
set_property(
  CACHE RMM_LOGGING_LEVEL PROPERTY STRINGS "TRACE" "DEBUG" "INFO" "WARN" "ERROR" "CRITICAL" "OFF"
)

# ##################################################################################################
# * compiler & dependencies -----------------------------------------------------------------------

rapids_find_package(CUDAToolkit REQUIRED)

if(CUDF_SPARK_LIB_IS_TOP_LEVEL)
  rapids_cmake_build_type("Release")
endif()

if(CUDF_INSTALL_DIR)
  list(PREPEND CMAKE_PREFIX_PATH
    "${CUDF_INSTALL_DIR}"
    "${CUDF_INSTALL_DIR}/lib64/cmake"
    "${CUDF_INSTALL_DIR}/lib/cmake"
  )
endif()

if(CUDF_SPARK_LIB_BUILD_TESTS AND NOT TARGET GTest::gtest)
  include(${rapids-cmake-dir}/cpm/gtest.cmake)
  rapids_cpm_gtest(BUILD_STATIC)
endif()

if(NOT TARGET cudf::cudf)
  rapids_find_package(cudf REQUIRED)
endif()

# Tests link cudf::cudftestutil (cudf's "testing" component). In default shared libcudf installs
# where static rmm was absorbed into libcudf.so (CUDF_STATIC_LINKED_PROJECTS contains "rmm"),
# cudf-testing-targets.cmake still references rmm::rmm even though rmm-config.cmake is not exported;
# alias rmm::rmm to cudf::cudf before requesting the testing component.
if(CUDF_SPARK_LIB_BUILD_TESTS AND NOT TARGET cudf::cudftestutil)
  get_target_property(_cudf_absorbed_projects cudf::cudf CUDF_STATIC_LINKED_PROJECTS)
  if(_cudf_absorbed_projects AND "rmm" IN_LIST _cudf_absorbed_projects AND NOT TARGET rmm::rmm)
    add_library(rmm::rmm INTERFACE IMPORTED)
    target_link_libraries(rmm::rmm INTERFACE cudf::cudf)
  endif()
  rapids_find_package(cudf REQUIRED COMPONENTS testing)
endif()

# Match per-thread default stream (PTDS) configuration to cudf::cudf. Upstream libcudf exports
# CUDA_API_PER_THREAD_DEFAULT_STREAM and CUDF_USE_PER_THREAD_DEFAULT_STREAM as PUBLIC interface
# compile definitions whenever it is built with PTDS enabled.
get_target_property(_cudf_interface_defs cudf::cudf INTERFACE_COMPILE_DEFINITIONS)
set(_cudf_has_ptds FALSE)
if(_cudf_interface_defs AND "CUDF_USE_PER_THREAD_DEFAULT_STREAM" IN_LIST _cudf_interface_defs)
  set(_cudf_has_ptds TRUE)
endif()
if(_cudf_spark_ptds_user_set)
  if((CUDF_USE_PER_THREAD_DEFAULT_STREAM AND NOT _cudf_has_ptds)
     OR (NOT CUDF_USE_PER_THREAD_DEFAULT_STREAM AND _cudf_has_ptds))
    message(
      FATAL_ERROR
        "CUDF_USE_PER_THREAD_DEFAULT_STREAM=${CUDF_USE_PER_THREAD_DEFAULT_STREAM} conflicts with "
        "the installed cudf::cudf target (PTDS=${_cudf_has_ptds}). Pass "
        "-UCUDF_USE_PER_THREAD_DEFAULT_STREAM to clear any cached value and inherit from "
        "cudf::cudf, or set it to match."
    )
  endif()
else()
  set(CUDF_USE_PER_THREAD_DEFAULT_STREAM
      ${_cudf_has_ptds}
      CACHE BOOL "Build with per-thread default stream" FORCE)
  set(_CUDF_SPARK_PTDS_INHERITED
      "${CUDF_USE_PER_THREAD_DEFAULT_STREAM}"
      CACHE INTERNAL "PTDS setting inherited from cudf::cudf" FORCE)
endif()

# Resolve nvtx3: static libcudf installs export nvtx3-config.cmake via rmm, whereas default shared
# libcudf installs (CUDF_INSTALL_LIBRARY_DEPS=OFF) bundle include/nvtx3/ directly under cudf's
# include directories without exporting a standalone nvtx3 CMake package.
if(NOT TARGET nvtx3::nvtx3-cpp)
  find_package(nvtx3 QUIET)
endif()
if(NOT TARGET nvtx3::nvtx3-cpp)
  set(_cudf_nvtx3_include_dir "")
  get_target_property(_cudf_inc_dirs cudf::cudf INTERFACE_INCLUDE_DIRECTORIES)
  if(_cudf_inc_dirs)
    foreach(_inc_dir IN LISTS _cudf_inc_dirs)
      if(NOT _inc_dir MATCHES "^\\$<" AND EXISTS "${_inc_dir}/nvtx3/nvtx3.hpp")
        set(_cudf_nvtx3_include_dir "${_inc_dir}")
        break()
      endif()
    endforeach()
  endif()
  if(NOT _cudf_nvtx3_include_dir
     AND CUDF_INSTALL_DIR
     AND EXISTS "${CUDF_INSTALL_DIR}/include/nvtx3/nvtx3.hpp")
    set(_cudf_nvtx3_include_dir "${CUDF_INSTALL_DIR}/include")
  endif()
  if(_cudf_nvtx3_include_dir)
    message(STATUS "Using bundled nvtx3 headers from ${_cudf_nvtx3_include_dir}")
    add_library(nvtx3::nvtx3-cpp INTERFACE IMPORTED)
    target_include_directories(nvtx3::nvtx3-cpp SYSTEM INTERFACE "${_cudf_nvtx3_include_dir}")
  else()
    include(${rapids-cmake-dir}/cpm/nvtx3.cmake)
    rapids_cpm_nvtx3()
  endif()
endif()

get_target_property(CUDF_CXX_FLAGS cudf::cudf CUDF_CXX_FLAGS)
get_target_property(CUDF_CUDA_FLAGS cudf::cudf CUDF_CUDA_FLAGS)
get_target_property(CUDF_CXX_DEFINITIONS cudf::cudf CUDF_CXX_DEFINITIONS)
get_target_property(CUDF_CUDA_DEFINITIONS cudf::cudf CUDF_CUDA_DEFINITIONS)

# ##################################################################################################
# * library target & package export ---------------------------------------------------------------

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

get_target_property(_cudf_lib_type cudf::cudf TYPE)
string(TOUPPER "${CUDF_SPARK_LIB_BUILD_SHARED}" _build_shared_mode)
set(_cudf_spark_true_values ON TRUE YES 1)
set(_cudf_spark_false_values OFF FALSE NO 0)

if(_build_shared_mode STREQUAL "AUTO")
  if(CUDF_SPARK_LIB_DEFAULT_STATIC)
    set(_cudf_spark_lib_type STATIC)
  elseif(DEFINED BUILD_SHARED_LIBS)
    if(BUILD_SHARED_LIBS)
      set(_cudf_spark_lib_type SHARED)
    else()
      set(_cudf_spark_lib_type STATIC)
    endif()
  elseif(_cudf_lib_type STREQUAL "STATIC_LIBRARY")
    set(_cudf_spark_lib_type STATIC)
  else()
    set(_cudf_spark_lib_type SHARED)
  endif()
elseif(_build_shared_mode IN_LIST _cudf_spark_true_values)
  set(_cudf_spark_lib_type SHARED)
elseif(_build_shared_mode IN_LIST _cudf_spark_false_values)
  set(_cudf_spark_lib_type STATIC)
else()
  message(
    FATAL_ERROR
      "Invalid CUDF_SPARK_LIB_BUILD_SHARED='${CUDF_SPARK_LIB_BUILD_SHARED}'. "
      "Expected AUTO, ON/TRUE/YES/1, or OFF/FALSE/NO/0."
  )
endif()

if(_cudf_spark_lib_type STREQUAL "SHARED" AND _cudf_lib_type STREQUAL "STATIC_LIBRARY")
  message(
    FATAL_ERROR
      "Cannot build shared cudf_spark_lib against a static cudf::cudf library because cudf::cudf "
      "is linked PUBLIC, which would embed duplicate static copies of libcudf in both "
      "libcudf_spark_lib.so and downstream consumers. Set CUDF_SPARK_LIB_BUILD_SHARED=OFF (or "
      "AUTO without BUILD_SHARED_LIBS=ON), or build against a shared libcudf installation."
  )
endif()

add_library(
  cudf_spark_lib ${_cudf_spark_lib_type}
  src/decimal_utils.cu
  src/exception_with_row_index_utilities.cu
  src/get_json_object.cu
  src/multiply.cu
  src/round_float.cu
  src/utilities.cu
)
add_library(cudf_spark::cudf_spark_lib ALIAS cudf_spark_lib)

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
             LINKER_LANGUAGE "CXX"
)

target_compile_options(
  cudf_spark_lib PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${CUDF_CXX_FLAGS}>"
                         "$<$<COMPILE_LANGUAGE:CUDA>:${CUDF_CUDA_FLAGS}>"
)

target_include_directories(
  cudf_spark_lib
  PUBLIC "$<BUILD_INTERFACE:${CUDF_SPARK_LIB_SOURCE_DIR}/include>"
         "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
  PRIVATE "${CUDF_SPARK_LIB_SOURCE_DIR}/src"
)

target_include_directories(
  cudf_spark_lib SYSTEM
  PRIVATE "${CUDAToolkit_INCLUDE_DIRS}"
)

target_compile_definitions(
  cudf_spark_lib PUBLIC "$<$<COMPILE_LANGUAGE:CXX>:${CUDF_CXX_DEFINITIONS}>"
                        "$<BUILD_INTERFACE:$<$<COMPILE_LANGUAGE:CUDA>:${CUDF_CUDA_DEFINITIONS}>>"
)

# PTDS compile definitions (CUDA_API_PER_THREAD_DEFAULT_STREAM, CUDF_USE_PER_THREAD_DEFAULT_STREAM)
# and transitive dependencies are inherited directly from cudf::cudf. Wrap header-only nvtx3 in
# BUILD_LOCAL_INTERFACE so exported targets do not require a standalone nvtx3 CMake package.
# Static libcudf exports zstd::libzstd_static before rtcx::rtcx, whose librtcx.a references ZSTD
# symbols without declaring zstd in its own link interface; repeat it after cudf::cudf when the
# target exists (static libcudf) without requiring a zstd package on shared libcudf installs.
target_link_libraries(
  cudf_spark_lib
  PUBLIC cudf::cudf
         "$<LINK_ONLY:$<TARGET_NAME_IF_EXISTS:zstd::libzstd_static>>"
  PRIVATE "$<BUILD_LOCAL_INTERFACE:nvtx3::nvtx3-cpp>"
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
  install(
    TARGETS cudf_spark_lib
    EXPORT cudf_spark_lib-targets
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
  )

  install(
    DIRECTORY "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
  )

  install(
    EXPORT cudf_spark_lib-targets
    FILE cudf_spark_lib-targets.cmake
    NAMESPACE cudf_spark::
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/cudf_spark_lib"
  )

  if(DEFINED cudf_VERSION_MAJOR AND DEFINED cudf_VERSION_MINOR)
    set(CUDF_SPARK_REQUIRED_CUDF_VERSION "${cudf_VERSION_MAJOR}.${cudf_VERSION_MINOR}")
  elseif(DEFINED CUDF_VERSION_MAJOR AND DEFINED CUDF_VERSION_MINOR)
    set(CUDF_SPARK_REQUIRED_CUDF_VERSION "${CUDF_VERSION_MAJOR}.${CUDF_VERSION_MINOR}")
  else()
    message(FATAL_ERROR "Failed to determine cudf major.minor version for cudf_spark_lib-config.cmake")
  endif()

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

# ##################################################################################################
# * add tests -------------------------------------------------------------------------------------

if(CUDF_SPARK_LIB_BUILD_TESTS)
  include(CTest)
  add_subdirectory(tests)
endif()
