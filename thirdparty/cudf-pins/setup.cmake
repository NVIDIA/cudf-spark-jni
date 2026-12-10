#
# Copyright (c) 2024-2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

# Redirect Arrow's bundled Thrift download to an optional mirror, or cache/retry it inside
# CPM_SOURCE_CACHE without hard-coding its pinned version or overriding an explicit ARROW_THRIFT_URL.
if(PROJECT_NAME STREQUAL arrow)
  if(NOT DEFINED ENV{ARROW_THRIFT_URL})
    file(STRINGS "${PROJECT_SOURCE_DIR}/thirdparty/versions.txt" arrow_thrift_version
      REGEX "^ARROW_THRIFT_BUILD_VERSION=")
    string(REPLACE "ARROW_THRIFT_BUILD_VERSION=" "" arrow_thrift_version "${arrow_thrift_version}")
    string(STRIP "${arrow_thrift_version}" arrow_thrift_version)
    if(DEFINED ENV{ARROW_THRIFT_MIRROR_URL})
      set(ENV{ARROW_THRIFT_URL}
        "$ENV{ARROW_THRIFT_MIRROR_URL}/thrift/${arrow_thrift_version}/thrift-${arrow_thrift_version}.tar.gz")
    elseif(DEFINED ENV{CPM_SOURCE_CACHE} AND NOT "$ENV{CPM_SOURCE_CACHE}" STREQUAL ""
           AND arrow_thrift_version MATCHES "^[0-9]+\\.[0-9]+\\.[0-9]+$")
      file(STRINGS "${PROJECT_SOURCE_DIR}/thirdparty/versions.txt" arrow_thrift_sha256
        REGEX "^ARROW_THRIFT_BUILD_SHA256_CHECKSUM=")
      string(REPLACE "ARROW_THRIFT_BUILD_SHA256_CHECKSUM=" "" arrow_thrift_sha256 "${arrow_thrift_sha256}")
      string(STRIP "${arrow_thrift_sha256}" arrow_thrift_sha256)
      string(TOLOWER "${arrow_thrift_sha256}" arrow_thrift_sha256)
      string(LENGTH "${arrow_thrift_sha256}" arrow_thrift_sha256_len)
      if(arrow_thrift_sha256_len EQUAL 64 AND arrow_thrift_sha256 MATCHES "^[0-9a-f]+$")
        set(arrow_thrift_cache_dir "$ENV{CPM_SOURCE_CACHE}/arrow-thirdparty")
        set(arrow_thrift_cache_file "${arrow_thrift_cache_dir}/thrift-${arrow_thrift_version}.tar.gz")
        set(arrow_thrift_cached FALSE)
        if(EXISTS "${arrow_thrift_cache_file}")
          file(SHA256 "${arrow_thrift_cache_file}" arrow_thrift_actual_sha256)
          if(arrow_thrift_actual_sha256 STREQUAL arrow_thrift_sha256)
            set(arrow_thrift_cached TRUE)
          else()
            message(WARNING "Cached Apache Thrift ${arrow_thrift_version} SHA-256 mismatch; re-downloading")
            file(REMOVE "${arrow_thrift_cache_file}")
          endif()
        endif()
        if(NOT arrow_thrift_cached)
          file(MAKE_DIRECTORY "${arrow_thrift_cache_dir}")
          set(arrow_thrift_tmp "${arrow_thrift_cache_file}.tmp")
          set(arrow_thrift_urls
            "https://dlcdn.apache.org/thrift/${arrow_thrift_version}/thrift-${arrow_thrift_version}.tar.gz"
            "https://www.apache.org/dyn/closer.lua/thrift/${arrow_thrift_version}/thrift-${arrow_thrift_version}.tar.gz?action=download"
            "https://archive.apache.org/dist/thrift/${arrow_thrift_version}/thrift-${arrow_thrift_version}.tar.gz")
          foreach(arrow_thrift_attempt RANGE 1 3)
            foreach(arrow_thrift_url IN LISTS arrow_thrift_urls)
              file(REMOVE "${arrow_thrift_tmp}")
              message(STATUS "Downloading Apache Thrift ${arrow_thrift_version} (attempt ${arrow_thrift_attempt}/3): ${arrow_thrift_url}")
              file(DOWNLOAD "${arrow_thrift_url}" "${arrow_thrift_tmp}"
                TIMEOUT 120
                TLS_VERIFY ON
                STATUS arrow_thrift_status)
              list(GET arrow_thrift_status 0 arrow_thrift_code)
              if(arrow_thrift_code EQUAL 0 AND EXISTS "${arrow_thrift_tmp}")
                file(SHA256 "${arrow_thrift_tmp}" arrow_thrift_actual_sha256)
                if(arrow_thrift_actual_sha256 STREQUAL arrow_thrift_sha256)
                  file(RENAME "${arrow_thrift_tmp}" "${arrow_thrift_cache_file}")
                  set(arrow_thrift_cached TRUE)
                  break()
                endif()
                message(WARNING "Apache Thrift download from ${arrow_thrift_url} failed SHA-256 verification")
              else()
                list(GET arrow_thrift_status 1 arrow_thrift_msg)
                message(WARNING "Apache Thrift download failed from ${arrow_thrift_url}: ${arrow_thrift_msg}")
              endif()
            endforeach()
            if(arrow_thrift_cached)
              break()
            endif()
            if(arrow_thrift_attempt LESS 3)
              execute_process(COMMAND "${CMAKE_COMMAND}" -E sleep 10)
            endif()
          endforeach()
          file(REMOVE "${arrow_thrift_tmp}")
        endif()
        if(arrow_thrift_cached)
          message(STATUS "Using cached Apache Thrift ${arrow_thrift_version}: ${arrow_thrift_cache_file}")
          set(ENV{ARROW_THRIFT_URL} "${arrow_thrift_cache_file}")
        endif()
      endif()
    endif()
  endif()
  return()
endif()

string(TOLOWER "${CUDF_DEPENDENCY_PIN_MODE}" CUDF_DEPENDENCY_PIN_MODE)
if(NOT (CUDF_DEPENDENCY_PIN_MODE STREQUAL pinned OR
        CUDF_DEPENDENCY_PIN_MODE STREQUAL latest))
  message(FATAL_ERROR "The CUDF_DEPENDENCY_PIN_MODE variable must be set to either `pinned` or `latest`.")
 endif()

function(set_rapids_cmake_pin_sha1)
  set(rapids-cmake-sha "${rapids-cmake-sha}" PARENT_SCOPE)

  message(STATUS "Pinning rapids-cmake SHA1 to ${rapids-cmake-sha}")
endfunction()

# We need to set the rapids-cmake SHA1 before any CMake code in libcudf is executed when
# we are in pin mode. Otherwise we will use the latest rapids-cmake version since that
# is what cudf does via `fetch_rapids.cmake`
if(CUDF_DEPENDENCY_PIN_MODE STREQUAL pinned)
  # Extract the rapids sha1 from the file
  file(READ "${CMAKE_CURRENT_LIST_DIR}/rapids-cmake.sha" rapids-cmake-sha)
  string(STRIP rapids-cmake-sha "${rapids-cmake-sha}")
  string(REPLACE "\n" "" rapids-cmake-sha "${rapids-cmake-sha}")
  set(rapids-cmake-sha "${rapids-cmake-sha}" CACHE STRING "rapids-cmake sha to use" FORCE)
  message(STATUS "Pinning rapids-cmake SHA1 [${rapids-cmake-sha}]")
else()
  set(rapids-cmake-fetch-via-git "ON" CACHE STRING "Make sure rapids-cmake is cloned so we can get SHA value" FORCE)
endif()

# We need to use a project() call hook, since rapids-cmake cpm_init()
# can't be called from a `-C` CMake file
set(CMAKE_PROJECT_TOP_LEVEL_INCLUDES "${CMAKE_CURRENT_LIST_DIR}/add_dependency_pins.cmake" CACHE FILEPATH "" )
set(CMAKE_PROJECT_arrow_INCLUDE "${CMAKE_CURRENT_LIST_FILE}" CACHE FILEPATH "")
