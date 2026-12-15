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

add_library(cudf_spark_lib_test_common OBJECT)

target_include_directories(
  cudf_spark_lib_test_common
  PUBLIC "$<BUILD_INTERFACE:${CUDF_SPARK_LIB_SOURCE_DIR}/src>"
)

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
  add_executable(${CMAKE_TEST_NAME} ${ARGN})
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
  target_link_libraries(
    ${CMAKE_TEST_NAME} PRIVATE cudf_spark_lib_test_common cudf_spark::cudf_spark_lib
  )
  add_test(NAME ${CMAKE_TEST_NAME} COMMAND ${CMAKE_TEST_NAME})
  install(
    TARGETS ${CMAKE_TEST_NAME}
    COMPONENT testing
    DESTINATION bin/gtests
    EXCLUDE_FROM_ALL
  )
endfunction()

ConfigureNativeTest(CUDF_SPARK_LIB cudf_spark_lib.cpp)
ConfigureNativeTest(GET_JSON_OBJECT get_json_object.cpp)
ConfigureNativeTest(MULTIPLY multiply.cpp)
ConfigureNativeTest(ROUND round.cpp)
ConfigureNativeTest(EXCEPTION_WITH_ROW_INDEX exception_with_row_index.cpp)
ConfigureNativeTest(UTILITIES_BITMASK utilities_bitmask.cpp)

if(CUDF_SPARK_LIB_INSTALL)
  add_test(
    NAME CUDF_SPARK_LIB_CONSUMER_SMOKE
    COMMAND
      "${CMAKE_COMMAND}"
      "-DCUDF_SPARK_LIB_BINARY_DIR=${CUDF_SPARK_LIB_BINARY_DIR}"
      "-DCONSUMER_TEST_ROOT=${CMAKE_CURRENT_BINARY_DIR}/consumer_smoke"
      "-DCTEST_CMD=${CMAKE_CTEST_COMMAND}"
      "-DGENERATOR=${CMAKE_GENERATOR}"
      "-DMAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}"
      "-DCXX_COMPILER=${CMAKE_CXX_COMPILER}"
      "-DCXX_COMPILER_LAUNCHER=${CMAKE_CXX_COMPILER_LAUNCHER}"
      "-DCUDF_INSTALL_DIR=${CUDF_INSTALL_DIR}"
      "-DCUDF_DIR_HINT=${cudf_DIR}"
      "-DCUDA_TOOLKIT_ROOT=${CUDAToolkit_ROOT}"
      "-DEXPECTED_VERSION=${PROJECT_VERSION}"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/run_consumer_smoke_test.cmake"
  )
endif()
