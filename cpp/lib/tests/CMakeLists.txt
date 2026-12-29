# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(cudf_spark_lib_test_common OBJECT)
target_compile_options(
  cudf_spark_lib_test_common
  PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${CUDF_CXX_FLAGS}>"
          "$<$<COMPILE_LANGUAGE:CUDA>:${CUDF_CUDA_FLAGS}>"
)
target_link_libraries(
  cudf_spark_lib_test_common
  PUBLIC cudf::cudftestutil GTest::gmock GTest::gmock_main GTest::gtest GTest::gtest_main
  PRIVATE cudf::cudftestutil_impl
)

function(ConfigureNativeTest CMAKE_TEST_NAME)
  cmake_parse_arguments(_ARG "PUBLIC_HEADERS_ONLY" "" "" ${ARGN})
  add_executable(${CMAKE_TEST_NAME} ${_ARG_UNPARSED_ARGUMENTS})
  target_compile_options(
    ${CMAKE_TEST_NAME}
    PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${CUDF_CXX_FLAGS}>"
            "$<$<COMPILE_LANGUAGE:CUDA>:${CUDF_CUDA_FLAGS}>"
  )
  set_target_properties(
    ${CMAKE_TEST_NAME}
    PROPERTIES RUNTIME_OUTPUT_DIRECTORY "$<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/gtests>"
               INSTALL_RPATH "\$ORIGIN/../../../lib"
               CXX_STANDARD 20
               CXX_STANDARD_REQUIRED ON
               CXX_EXTENSIONS ON
               CUDA_STANDARD 20
               CUDA_STANDARD_REQUIRED ON
  )
  target_compile_definitions(
    ${CMAKE_TEST_NAME} PRIVATE THRUST_FORCE_32_BIT_OFFSET_TYPE=1 CCCL_AVOID_SORT_UNROLL=1
  )
  if(_ARG_PUBLIC_HEADERS_ONLY)
    target_link_libraries(${CMAKE_TEST_NAME} PRIVATE cudf_spark_lib_test_common
                                                     cudf_spark::cudf_spark_lib)
  else()
    target_link_libraries(${CMAKE_TEST_NAME} PRIVATE cudf_spark_lib_test_common
                                                     cudf_spark::cudf_spark_lib
                                                     cudf_spark::internal_support)
  endif()
  add_test(NAME ${CMAKE_TEST_NAME} COMMAND ${CMAKE_TEST_NAME})
  install(
    TARGETS ${CMAKE_TEST_NAME}
    COMPONENT testing
    DESTINATION bin/gtests
    EXCLUDE_FROM_ALL
  )
endfunction()

ConfigureNativeTest(CASE_WHEN PUBLIC_HEADERS_ONLY case_when.cpp)
ConfigureNativeTest(CUDF_SPARK_LIB PUBLIC_HEADERS_ONLY cudf_spark_lib.cpp)
ConfigureNativeTest(GET_JSON_OBJECT PUBLIC_HEADERS_ONLY get_json_object.cpp)
# Tests use internal route observers and CUDA error checks.
target_link_libraries(GET_JSON_OBJECT PRIVATE cudf_spark::internal_support)
ConfigureNativeTest(JSON_PATH PUBLIC_HEADERS_ONLY json_path.cpp)
ConfigureNativeTest(MULTIPLY PUBLIC_HEADERS_ONLY multiply.cpp)
ConfigureNativeTest(OOM_FAULT_INJECTION PUBLIC_HEADERS_ONLY oom_fault_injection.cpp)
ConfigureNativeTest(PREDICATES PUBLIC_HEADERS_ONLY predicates.cpp)
ConfigureNativeTest(EXCEPTION_WITH_ROW_INDEX PUBLIC_HEADERS_ONLY exception_with_row_index.cpp)
ConfigureNativeTest(DEFINITIONS definitions.cu)
ConfigureNativeTest(UTILITIES utilities.cpp)
ConfigureNativeTest(DECIMAL_UTILS PUBLIC_HEADERS_ONLY decimal_utils.cpp)
find_program(
  CUDF_SPARK_COMPUTE_SANITIZER
  NAMES compute-sanitizer
  PATHS "${CUDAToolkit_BIN_DIR}" "${CUDAToolkit_BIN_DIR}/../compute-sanitizer"
)
if(CUDF_SPARK_COMPUTE_SANITIZER)
  foreach(_initcheck_target IN ITEMS DECIMAL_UTILS PREDICATES)
    add_test(
      NAME ${_initcheck_target}_INITCHECK
      COMMAND
        "${CUDF_SPARK_COMPUTE_SANITIZER}" --tool initcheck --error-exitcode 99
        "$<TARGET_FILE:${_initcheck_target}>"
    )
    set_tests_properties(
      ${_initcheck_target}_INITCHECK
      PROPERTIES ENVIRONMENT "LIBCUDF_PINNED_POOL_SIZE=0"
                 SKIP_REGULAR_EXPRESSION "========= Error: Device not supported\\."
    )
  endforeach()
endif()

if(CUDF_SPARK_LIB_INSTALL)
  add_test(
    NAME CUDF_SPARK_LIB_CONSUMER_SMOKE
    COMMAND
      "${CMAKE_COMMAND}"
      "-DCUDF_SPARK_LIB_BUILD_DIR=${CUDF_SPARK_LIB_BINARY_DIR}"
      "-DCUDF_SPARK_LIB_SOURCE_DIR=${CUDF_SPARK_LIB_SOURCE_DIR}"
      "-DCUDF_SPARK_LIB_VERSION=${PROJECT_VERSION}"
      "-DCUDF_INSTALL_DIR=${CUDF_INSTALL_DIR}"
      "-DCMAKE_GENERATOR=${CMAKE_GENERATOR}"
      "-DCMAKE_MAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}"
      "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}"
      "-DCMAKE_PREFIX_PATH=${CMAKE_PREFIX_PATH}"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/run_consumer_smoke_test.cmake"
  )
endif()
