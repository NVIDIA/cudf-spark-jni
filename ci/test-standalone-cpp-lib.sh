#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
WORK_ROOT=${STANDALONE_WORK_ROOT:-"$REPO_ROOT/target/cpp-standalone-verify"}
PARALLEL_LEVEL=${PARALLEL_LEVEL:-$(nproc)}
CUDF_PATH=${CUDF_PATH:-"$REPO_ROOT/thirdparty/cudf"}
CUDF_PIN_PATH=${CUDF_PIN_PATH:-"$REPO_ROOT/thirdparty/cudf-pins"}
CMAKE_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES:-NATIVE}
export CMAKE_GENERATOR=${CMAKE_GENERATOR:-Ninja}

PROJECT_VERSION=$(sed -n 's/^[[:space:]]*project(CUDF_SPARK_LIB[[:space:]][[:space:]]*VERSION[[:space:]][[:space:]]*\([0-9][0-9.]*\).*/\1/p' "$REPO_ROOT/cpp/lib/CMakeLists.txt")
: "${PROJECT_VERSION:?Unable to extract PROJECT_VERSION from cpp/lib/CMakeLists.txt}"

CMAKE_BIN=$(command -v cmake)
CTEST_BIN=$(command -v ctest || true)
if [[ -z "$CTEST_BIN" ]]; then
  cmake_real_dir=$(dirname "$(readlink -f "$CMAKE_BIN")")
  if [[ -x "$cmake_real_dir/ctest" ]]; then
    CTEST_BIN="$cmake_real_dir/ctest"
  fi
fi
: "${CTEST_BIN:?Unable to locate ctest alongside $CMAKE_BIN}"

optional_netrc_args=()
if [[ -n "${CMAKE_NETRC:-}" || -n "${CMAKE_NETRC_FILE:-}" ]]; then
  optional_netrc_args=(
    "-DCMAKE_NETRC=${CMAKE_NETRC:-IGNORED}"
    "-DCMAKE_NETRC_FILE=${CMAKE_NETRC_FILE:-$HOME/.netrc}"
  )
fi

rm -rf "$WORK_ROOT"
mkdir -p "$WORK_ROOT"

# Build a JDK-masked PATH so CMake cannot accidentally discover javac/javah/jar or JNI.
masked_bin="$WORK_ROOT/masked-bin"
mkdir -p "$masked_bin"
clean_path=""
IFS=':' read -r -a path_entries <<< "${PATH:-}"
for dir in "${path_entries[@]}"; do
  [[ -z "$dir" || ! -d "$dir" ]] && continue
  if [[ -x "$dir/javac" ]]; then
    # Symlink non-JDK tools from this directory (e.g. /usr/bin) except java/javac/jar/javah/javap.
    for tool in "$dir"/*; do
      [[ -e "$tool" ]] || continue
      base=$(basename "$tool")
      case "$base" in
        java|javac|javadoc|javah|javap|jar|jarsigner|jcmd|jconsole|jdb|jdeprscan|jdeps|jfr|jhsdb|jimage|jinfo|jjs|jlink|jmap|jmod|jps|jrunscript|jshell|jstack|jstat|jstatd|keytool|pack200|rmic|rmid|rmiregistry|serialver|unpack200)
          continue
          ;;
        *)
          ;;
      esac
      [[ -e "$masked_bin/$base" ]] || ln -s "$tool" "$masked_bin/$base"
    done
    clean_path="${clean_path:+$clean_path:}$masked_bin"
  else
    clean_path="${clean_path:+$clean_path:}$dir"
  fi
done

run_jdk_masked() {
  env -u JAVA_HOME -u JDK_HOME -u JRE_HOME -u CLASSPATH PATH="$clean_path" "$@"
}

if run_jdk_masked bash -c 'command -v javac >/dev/null 2>&1'; then
  echo "ERROR: javac is still visible in JDK-masked environment" >&2
  exit 1
fi

CUDF_STATIC_INSTALL=${CUDF_INSTALL_DIR:-"$REPO_ROOT/target/libcudf-standalone-install"}
if [[ ! -f "$CUDF_STATIC_INSTALL/lib64/cmake/cudf/cudf-config.cmake" &&
      ! -f "$CUDF_STATIC_INSTALL/lib/cmake/cudf/cudf-config.cmake" ]]; then
  echo "=== Building static libcudf for standalone cpp/lib verification ==="
  if [[ ! -f "$CUDF_PATH/cpp/CMakeLists.txt" ]]; then
    git -C "$REPO_ROOT" submodule update --init --recursive
  fi
  if [[ -d "$REPO_ROOT/patches" ]] && compgen -G "$REPO_ROOT/patches/*.patch" >/dev/null; then
    git -C "$CUDF_PATH" apply --check "$REPO_ROOT"/patches/*.patch 2>/dev/null && \
      git -C "$CUDF_PATH" apply "$REPO_ROOT"/patches/*.patch || true
  fi
  run_jdk_masked cmake -S "$CUDF_PATH/cpp" -B "$WORK_ROOT/libcudf-build" \
    -DBUILD_BENCHMARKS=OFF \
    -DBUILD_SHARED_LIBS=OFF \
    -DBUILD_TESTS=OFF \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES="$CMAKE_CUDA_ARCHITECTURES" \
    -DCMAKE_INSTALL_PREFIX="$CUDF_STATIC_INSTALL" \
    "${optional_netrc_args[@]}" \
    -DCUDF_DEPENDENCY_PIN_MODE=pinned \
    -DCUDA_STATIC_CUFILE=ON \
    -DCUDA_STATIC_RUNTIME=ON \
    -DCUDF_USE_PER_THREAD_DEFAULT_STREAM=ON \
    -DCUDF_KVIKIO_REMOTE_IO=OFF \
    -DCUDF_LARGE_STRINGS_DISABLED=ON \
    -DCUDF_BUILD_STATIC_DEPS=FORCE \
    -DLIBCUDF_LOGGING_LEVEL=OFF \
    -DRMM_LOGGING_LEVEL=OFF \
    -C="$CUDF_PIN_PATH/setup.cmake"
  run_jdk_masked cmake --build "$WORK_ROOT/libcudf-build" --target install "-j$PARALLEL_LEVEL"
  rm -rf "$WORK_ROOT/libcudf-build"
fi

public_headers=(
  case_when.hpp
  decimal_utils.hpp
  exception_with_row_index.hpp
  exception_with_row_index_utilities.hpp
  get_json_object.hpp
  json_path.hpp
  multiply.hpp
  murmur_hash.hpp
  round_float.hpp
)

write_external_consumer() {
  local src_dir=$1
  mkdir -p "$src_dir"
  local hdr_tus=()
  for hdr in "${public_headers[@]}"; do
    local id="hdr_${hdr//./_}"
    cat > "$src_dir/${id}.cpp" <<EOF
#include <cudf_spark/${hdr}>
int check_${id}() { return 0; }
EOF
    hdr_tus+=("${id}.cpp")
  done

  cat > "$src_dir/CMakeLists.txt" <<EOF
cmake_minimum_required(VERSION 4.3 FATAL_ERROR)
project(cudf_spark_external_gpu_consumer LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS ON)
find_package(cudf_spark_lib ${PROJECT_VERSION} EXACT REQUIRED CONFIG)
add_executable(external_gpu_consumer main.cpp ${hdr_tus[*]})
target_link_libraries(external_gpu_consumer PRIVATE cudf_spark::cudf_spark_lib)
EOF

  cat > "$src_dir/main.cpp" <<'EOF'
#include <cudf_spark/case_when.hpp>
#include <cudf_spark/decimal_utils.hpp>
#include <cudf_spark/exception_with_row_index.hpp>
#include <cudf_spark/exception_with_row_index_utilities.hpp>
#include <cudf_spark/get_json_object.hpp>
#include <cudf_spark/json_path.hpp>
#include <cudf_spark/multiply.hpp>
#include <cudf_spark/murmur_hash.hpp>
#include <cudf_spark/round_float.hpp>

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/fixed_point/fixed_point.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/utilities/default_stream.hpp>

#include <cuda_runtime_api.h>

#include <cstdint>
#include <limits>
#include <vector>

int main()
{
  auto const parsed = cudf_spark_jni::parse_json_path("$.store['book'][0]");
  if (!parsed.has_value() || parsed->size() != 3) { return 9; }
  auto const stream = cudf::get_default_stream();
  auto json = cudf::make_column_from_scalar(cudf::string_scalar{R"({"a":42})", true, stream}, 1, stream);
  auto value = cudf_spark_jni::get_json_object_from_path(cudf::strings_column_view{*json}, "$.a", stream);
  auto scalar = cudf::get_element(*value, 0, stream);
  if (static_cast<cudf::string_scalar const&>(*scalar).to_string(stream) != "42") { return 19; }

  // 1. Non-empty GPU multiply + ANSI overflow row-index check (no assert; runs in Release/-DNDEBUG)
  std::vector<int32_t> const lhs_host{6, std::numeric_limits<int32_t>::max()};
  std::vector<int32_t> const rhs_host{7, 2};
  auto lhs = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT32}, 2, cudf::mask_state::UNALLOCATED, stream);
  auto rhs = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT32}, 2, cudf::mask_state::UNALLOCATED, stream);
  if (cudaMemcpyAsync(lhs->mutable_view().data<int32_t>(),
                      lhs_host.data(),
                      lhs_host.size() * sizeof(int32_t),
                      cudaMemcpyDefault,
                      stream.get()) != cudaSuccess) {
    return 10;
  }
  if (cudaMemcpyAsync(rhs->mutable_view().data<int32_t>(),
                      rhs_host.data(),
                      rhs_host.size() * sizeof(int32_t),
                      cudaMemcpyDefault,
                      stream.get()) != cudaSuccess) {
    return 11;
  }

  auto try_prod = cudf_spark_jni::multiply(lhs->view(), rhs->view(), false, true, stream);
  std::vector<int32_t> prod_host(2, 0);
  if (cudaMemcpyAsync(prod_host.data(),
                      try_prod->view().data<int32_t>(),
                      sizeof(int32_t),
                      cudaMemcpyDefault,
                      stream.get()) != cudaSuccess) {
    return 12;
  }
  stream.sync();
  if (prod_host[0] != 42 || try_prod->null_count() != 1) { return 13; }

  bool caught_overflow = false;
  try {
    (void)cudf_spark_jni::multiply(lhs->view(), rhs->view(), true, false, stream);
  } catch (cudf_spark_jni::exception_with_row_index const& e) {
    caught_overflow = (e.get_row_index() == 1);
  }
  if (!caught_overflow) { return 14; }

  // 2. Decimal128 round & multiply_decimal128
  auto empty_dec = cudf::make_empty_column(
    cudf::data_type{cudf::type_id::DECIMAL128, numeric::scale_type{-4}});
  auto rounded = cudf_spark_jni::round(*empty_dec, 1, cudf::rounding_method::HALF_UP, true, stream);
  if (rounded->type() != cudf::data_type{cudf::type_id::DECIMAL128, numeric::scale_type{-1}}) {
    return 15;
  }
  auto dec_tbl = cudf::jni::multiply_decimal128(*empty_dec, *empty_dec, -2, true, stream);
  if (dec_tbl->num_columns() != 2) { return 16; }

  // 3. CASE WHEN: a false predicate selects the one-past-end index.
  auto predicate = cudf::make_column_from_scalar(cudf::numeric_scalar<bool>{false, true, stream},
                                                  1, stream);
  auto indices = cudf_spark_jni::select_first_true_index(
    cudf::table_view{{predicate->view()}}, stream);
  if (indices->size() != 1 || indices->type().id() != cudf::type_id::INT32) { return 17; }
  auto index = cudf::get_element(*indices, 0, stream);
  if (static_cast<cudf::numeric_scalar<int32_t> const&>(*index).value(stream) != 1) { return 18; }

  // 4. MurmurHash3 + fused pmod on non-empty GPU keys
  auto hashes =
    cudf_spark_jni::murmur_hash3_32(cudf::table_view{{lhs->view(), rhs->view()}}, 42, stream);
  auto pmod64 = cudf_spark_jni::murmur_hash3_32_pmod(
    cudf::table_view{{lhs->view(), rhs->view()}}, 64, 42, stream);
  if (hashes->size() != 2 || pmod64->size() != 2) { return 20; }
  std::vector<int32_t> hashes_host(2, 0);
  std::vector<int32_t> pmod_host(2, 0);
  if (cudaMemcpyAsync(hashes_host.data(),
                      hashes->view().data<int32_t>(),
                      hashes_host.size() * sizeof(int32_t),
                      cudaMemcpyDefault,
                      stream.get()) != cudaSuccess) {
    return 21;
  }
  if (cudaMemcpyAsync(pmod_host.data(),
                      pmod64->view().data<int32_t>(),
                      pmod_host.size() * sizeof(int32_t),
                      cudaMemcpyDefault,
                      stream.get()) != cudaSuccess) {
    return 22;
  }
  stream.sync();
  for (std::size_t i = 0; i < hashes_host.size(); ++i) {
    int32_t const expected_pmod = ((hashes_host[i] % 64) + 64) % 64;
    if (pmod_host[i] != expected_pmod) { return 23; }
  }

  return 0;
}
EOF
}

verify_installed_manifest() {
  local prefix=$1
  local expected="${public_headers[*]}"
  local actual
  actual=$(find "$prefix/include/cudf_spark" -maxdepth 1 -mindepth 1 -printf '%f\n' | LC_ALL=C sort | tr '\n' ' ' | sed 's/ $//')
  if [[ "$actual" != "$expected" ]]; then
    echo "ERROR: Installed header allowlist mismatch in $prefix/include/cudf_spark" >&2
    echo "  Expected: $expected" >&2
    echo "  Actual:   $actual" >&2
    exit 1
  fi
  for forbidden in utilities.hpp definitions.hpp nvtx_ranges.hpp hash_common.cuh murmur_hash.cuh; do
    if [[ -n "$(find "$prefix/include" -name "$forbidden" -print -quit)" ]]; then
      echo "ERROR: Private header $forbidden leaked into install prefix $prefix" >&2
      exit 1
    fi
  done
}

verify_linkage_pair() {
  local label=$1
  local cudf_prefix=$2
  local extra_flag=$3
  local expect_lib_ext=$4

  echo "=== Verifying standalone cpp/lib ($label) ==="
  local pair_dir="$WORK_ROOT/$label"
  rm -rf "$pair_dir"
  mkdir -p "$pair_dir"

  local cfg_extra=()
  [[ -n "$extra_flag" ]] && cfg_extra+=("$extra_flag")

  run_jdk_masked cmake -S "$REPO_ROOT/cpp/lib" -B "$pair_dir/build" \
    -DBUILD_TESTS=ON \
    -DCUDF_DEPENDENCY_PIN_MODE=pinned \
    -DCUDF_INSTALL_DIR="$cudf_prefix" \
    -DCMAKE_CUDA_ARCHITECTURES="$CMAKE_CUDA_ARCHITECTURES" \
    "${optional_netrc_args[@]}" \
    "${cfg_extra[@]}" \
    -C="$CUDF_PIN_PATH/setup.cmake"

  run_jdk_masked cmake --build "$pair_dir/build" "-j$PARALLEL_LEVEL"

  LD_LIBRARY_PATH="$cudf_prefix/lib64:$cudf_prefix/lib:$pair_dir/build:${LD_LIBRARY_PATH:-}" \
    run_jdk_masked "$CTEST_BIN" --test-dir "$pair_dir/build" --output-on-failure

  run_jdk_masked cmake --install "$pair_dir/build" --prefix "$pair_dir/stage"

  # Relocate installed prefix and delete producer build & staging directories
  mv "$pair_dir/stage" "$pair_dir/relocated"
  rm -rf "$pair_dir/build"

  verify_installed_manifest "$pair_dir/relocated"
  if ! compgen -G "$pair_dir/relocated/lib*/libcudf_spark_lib.${expect_lib_ext}" >/dev/null; then
    echo "ERROR: Expected libcudf_spark_lib.${expect_lib_ext} in $pair_dir/relocated" >&2
    exit 1
  fi

  write_external_consumer "$pair_dir/consumer-src"
  run_jdk_masked cmake -S "$pair_dir/consumer-src" -B "$pair_dir/consumer-build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH="$pair_dir/relocated;$cudf_prefix"
  run_jdk_masked cmake --build "$pair_dir/consumer-build" "-j$PARALLEL_LEVEL"

  LD_LIBRARY_PATH="$cudf_prefix/lib64:$cudf_prefix/lib:$pair_dir/relocated/lib64:$pair_dir/relocated/lib:${LD_LIBRARY_PATH:-}" \
    run_jdk_masked "$pair_dir/consumer-build/external_gpu_consumer"
}

# 1. Default static cuDF -> static cudf_spark_lib + relocated external consumer
verify_linkage_pair "static-cudf-auto-static-core" "$CUDF_STATIC_INSTALL" "" "a"

# 2. Negative check: static cuDF + shared cudf_spark_lib must fail configuration
echo "=== Verifying negative check: static cuDF + shared cudf_spark_lib rejected ==="
if run_jdk_masked cmake -S "$REPO_ROOT/cpp/lib" -B "$WORK_ROOT/neg-static-shared" \
    -DCUDF_SPARK_LIB_BUILD_SHARED=ON \
    -DCUDF_DEPENDENCY_PIN_MODE=pinned \
    -DCUDF_INSTALL_DIR="$CUDF_STATIC_INSTALL" \
    -DCMAKE_CUDA_ARCHITECTURES="$CMAKE_CUDA_ARCHITECTURES" \
    "${optional_netrc_args[@]}" \
    -C="$CUDF_PIN_PATH/setup.cmake" >/dev/null 2>&1; then
  echo "ERROR: Expected static cuDF + CUDF_SPARK_LIB_BUILD_SHARED=ON to fail" >&2
  exit 1
fi
rm -rf "$WORK_ROOT/neg-static-shared"

# 3. Optional shared cuDF pairs (shared cuDF + shared core, and shared cuDF + static core)
if [[ -n "${CUDF_SHARED_INSTALL_DIR:-}" ]]; then
  verify_linkage_pair "shared-cudf-auto-shared-core" "$CUDF_SHARED_INSTALL_DIR" "-DCMAKE_DISABLE_FIND_PACKAGE_zstd=ON" "so"
  verify_linkage_pair "shared-cudf-forced-static-core" "$CUDF_SHARED_INSTALL_DIR" "-DCUDF_SPARK_LIB_BUILD_SHARED=OFF" "a"
fi

rm -rf "$WORK_ROOT"
echo "STANDALONE_CPP_LIB_ALL_CHECKS_PASSED"
