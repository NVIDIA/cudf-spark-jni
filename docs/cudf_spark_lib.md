# Using `cudf-spark-jni` as a Standalone C++ Native Library

`cudf-spark-jni` separates its JNI bindings (`*Jni.cpp`) from its underlying C++/CUDA implementations (`src/*.hpp` and `src/*.cu`). External native C++ or Rust query engines (such as Velox-cuDF, Gluten, or Comet) can build and link a JNI-free library target (`cudf_spark::cudf_spark_lib`) to directly reuse existing Spark CUDA kernels on `libcudf` columns and scalars—without requiring a JDK, JNI headers, `libcudfjni.a`, or `libarrow.a`, and without colliding with `libcudf.so`.

## Architecture Overview

- **Zero kernel duplication**: A shared CMake `OBJECT` library (`cudf_spark_lib_objs`) compiles the reusable C++/CUDA sources once.
  - When `BUILD_JNI=ON` (default), `cudf_spark_jni` (`libcudf.so`) links those object files exactly as before, preserving 100% compatibility with the Maven/JNI build and cuDF-Spark plugin.
  - When `BUILD_NATIVE_LIB=ON` (default), `cudf_spark_lib` packages those same object files, stages/installs the public headers under `<cudf_spark_jni/...>`, and exports the `cudf_spark_lib` CMake package (`cudf_spark::cudf_spark_lib`).
- **Direct native kernel reuse**: No eager multi-pass `libcudf` host wrappers or duplicate kernels are introduced. Callers include `<cudf_spark_jni/...>` headers and invoke the existing single-pass CUDA implementations directly.

## API Stability (Experimental)

The standalone C++ API surface in this initial slice is **experimental / provisional**:

- Existing headers are staged in-place under `<cudf_spark_jni/...>` without source tree reorganization, so public symbols currently span both `cudf_spark_jni::*` and `cudf::jni::*` (`decimal_utils.hpp`), while the CMake target is `cudf_spark::cudf_spark_lib`.
- Follow-up module separation tracked in [#5596](https://github.com/NVIDIA/cudf-spark-jni/issues/5596) plans to decouple the standalone library directory layout and unify public headers and namespaces under `include/cudf_spark/`. Early native consumers should expect header-path and namespace adjustments when [#5596](https://github.com/NVIDIA/cudf-spark-jni/issues/5596) lands.

## Building and Installing Standalone (`-DBUILD_JNI=OFF`)

### Prerequisites

- CUDA Toolkit (matching `libcudf`)
- CMake >= 4.3 and Ninja
- An installed `libcudf` prefix (`CUDF_INSTALL_DIR`) and the `thirdparty/cudf` submodule initialized (`git submodule update --init --recursive`)

### Configure, Build, and Install

```bash
cmake -S src/main/cpp -B target/native-lib-build -G Ninja \
  -DBUILD_JNI=OFF \
  -DBUILD_NATIVE_LIB=ON \
  -DBUILD_TESTS=ON \
  -DCUDF_DEPENDENCY_PIN_MODE=pinned \
  -DCUDF_INSTALL_DIR=/path/to/libcudf-install \
  -DCMAKE_INSTALL_PREFIX=/path/to/cudf-spark-lib-install \
  -DCMAKE_CUDA_ARCHITECTURES=NATIVE \
  -C thirdparty/cudf-pins/setup.cmake

cmake --build target/native-lib-build -j
cmake --install target/native-lib-build
```

### CMake Options

| Option | Default | Description |
|---|---|---|
| `BUILD_JNI` | `ON` | Build JNI shared libraries (`cudf_spark_jni`, `nvmljni`, `profilerjni`, etc.). Set to `OFF` for pure C++ builds without JNI/`libcudfjni`/`libarrow`. |
| `BUILD_NATIVE_LIB` | `ON` | Build and export the standalone `cudf_spark_lib` C++ library and headers. |
| `CUDF_SPARK_LIB_BUILD_SHARED` | `AUTO` | Library type for `cudf_spark_lib`: `AUTO` (matches `BUILD_SHARED_LIBS` if set, otherwise matches whether `cudf::cudf` is shared or static), `ON`/`TRUE`/`YES`/`1` (`SHARED`, requires shared `cudf::cudf`), or `OFF`/`FALSE`/`NO`/`0` (`STATIC`). |
| `CUDF_USE_PER_THREAD_DEFAULT_STREAM` | Inherited from `cudf::cudf` | Per-thread default stream (PTDS) mode (`CUDA_API_PER_THREAD_DEFAULT_STREAM` and `CUDF_USE_PER_THREAD_DEFAULT_STREAM`) is inherited directly from `cudf::cudf`. Explicitly passing a value that disagrees with the installed `cudf::cudf` target fails CMake configuration. |
| `BUILD_TESTS` | `OFF` | Build GoogleTest suites (`CUDF_SPARK_LIB`, `CUDA_MEMCPY`, `EXCEPTION_WITH_ROW_INDEX`, `MULTIPLY`, and `UTILITIES` when `BUILD_JNI=OFF` and `BUILD_NATIVE_LIB=ON`; full suite when `BUILD_JNI=ON`). |

### Known Limitations When Building with `BUILD_JNI=OFF`

- **Direct CMake build only (not Maven or `build/buildcpp.sh`)**: The top-level Maven build (`mvn ...`, `build/build-in-docker`) and `build/buildcpp.sh` always build JNI artifacts (`libcudfjni.a`, `libcudf.so`) and run the Java JUnit test suite (`src/test/java`), which requires JNI (`BUILD_JNI=ON`). Standalone JNI-free builds must invoke `cmake` directly on `src/main/cpp` as shown above.
- **Partial C++ test coverage when `BUILD_JNI=OFF`**: Most existing GoogleTest targets in `src/main/cpp/tests/` still link against `cudf_spark_jni`—either because their kernel `.cu` implementations have not yet been moved into `cudf_spark_lib_objs` (tracked in [#5596](https://github.com/NVIDIA/cudf-spark-jni/issues/5596)) or because they exercise JNI-coupled components (such as `PageableMemoryPool`, `HostTable`, or `GpuTimeZoneDB`). When configuring with `-DBUILD_JNI=OFF -DBUILD_TESTS=ON`, CMake builds and registers only the JNI-free native test subset (`CUDF_SPARK_LIB`, `CUDA_MEMCPY`, `EXCEPTION_WITH_ROW_INDEX`, `MULTIPLY`, and `UTILITIES`) and skips `cudf_spark_jni`-dependent tests, NVBench benchmarks, fault injection, and profiler targets.

## Consuming in an External CMake Project

Point `CMAKE_PREFIX_PATH` to both the `cudf_spark_lib` install prefix and the `libcudf` install prefix:

```cmake
cmake_minimum_required(VERSION 4.3 FATAL_ERROR)
project(my_native_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS ON)

find_package(cudf_spark_lib REQUIRED)

add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE cudf_spark::cudf_spark_lib)
```

Configure the consumer project:

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_PREFIX_PATH="/path/to/cudf-spark-lib-install;/path/to/libcudf-install"
cmake --build build -j
```

## Exported Headers and Usage Examples

Currently exported validation modules (**Multiply** and **Round**):

| Header | Functions / Types |
|---|---|
| `<cudf_spark_jni/multiply.hpp>` | `cudf_spark_jni::multiply` (Column-Column, Column-Scalar, Scalar-Column for `INT8`, `INT16`, `INT32`, `INT64`, `FLOAT32`, `FLOAT64`) |
| `<cudf_spark_jni/decimal_utils.hpp>` | `cudf::jni::multiply_decimal128` (plus `divide_decimal128`, `integer_divide_decimal128`, `remainder_decimal128`, `add_decimal128`, `sub_decimal128`, `floating_point_to_decimal`) |
| `<cudf_spark_jni/round_float.hpp>` | `cudf_spark_jni::round` (`HALF_UP` for Spark `round`, `HALF_EVEN` for Spark `bround`, supporting integral, floating-point, and fixed-point columns with optional ANSI overflow checking) |
| `<cudf_spark_jni/exception_with_row_index.hpp>` | `cudf_spark_jni::exception_with_row_index` thrown in ANSI mode with the first offending row index |
| `<cudf_spark_jni/exception_with_row_index_utilities.hpp>` | `cudf_spark_jni::throw_row_error_if_any` helper for ANSI overflow checks |

### 1. Integral and Floating-Point `Multiply`

```cpp
#include <cudf_spark_jni/exception_with_row_index.hpp>
#include <cudf_spark_jni/multiply.hpp>

// Spark legacy mode (spark.sql.ansi.enabled = false): wraps on integer overflow
auto legacy_col = cudf_spark_jni::multiply(
  left_view, right_view, /*is_ansi_mode=*/false, /*is_try_mode=*/false, stream, mr);

// Spark try_multiply: sets overflowing rows to NULL
auto try_col = cudf_spark_jni::multiply(
  left_view, right_view, /*is_ansi_mode=*/false, /*is_try_mode=*/true, stream, mr);

// Spark ANSI mode (spark.sql.ansi.enabled = true): throws exception_with_row_index
try {
  auto ansi_col = cudf_spark_jni::multiply(
    left_view, right_view, /*is_ansi_mode=*/true, /*is_try_mode=*/false, stream, mr);
} catch (cudf_spark_jni::exception_with_row_index const& e) {
  auto offending_row = e.get_row_index();
  // Translate to engine-specific Spark ArithmeticException
}
```

### 2. `DECIMAL128` `Multiply`

`cudf::jni::multiply_decimal128` takes two `DECIMAL128` columns (`DECIMAL32`/`DECIMAL64` inputs can be widened beforehand via `cudf::cast`), a target cuDF scale (`-spark_scale`), and `cast_interim_result`.

- **`cast_interim_result`**: Controls whether the intermediate 256-bit product is rounded to precision 38 before scaling to the final output scale (matching legacy Spark behavior prior to SPARK-45786 when `true`, or single-step rounding when `false`).
- **Return format**: Returns a 2-column `cudf::table` where column `0` (`BOOL8`) indicates per-row precision-38 overflow and column `1` (`DECIMAL128`) contains the scaled product.

```cpp
#include <cudf/copying.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf_spark_jni/decimal_utils.hpp>
#include <cudf_spark_jni/exception_with_row_index_utilities.hpp>

int32_t const cudf_product_scale = -spark_output_scale;
auto table        = cudf::jni::multiply_decimal128(
  lhs_dec128, rhs_dec128, cudf_product_scale, /*cast_interim_result=*/true, stream, mr);
auto cols         = table->release();
auto overflow_col = std::move(cols[0]);
auto product_col  = std::move(cols[1]);

// Replace overflowing rows with NULL (Spark non-ANSI Decimal behavior)
auto null_scalar = cudf::make_fixed_point_scalar<numeric::decimal128>(
  0, numeric::scale_type{cudf_product_scale}, stream);
null_scalar->set_valid_async(false, stream);
auto result = cudf::copy_if_else(*null_scalar, product_col->view(), overflow_col->view(), stream, mr);

// In ANSI mode, throw exception_with_row_index if a non-null input produced NULL
if (is_ansi_mode) {
  cudf_spark_jni::throw_row_error_if_any(lhs_dec128, rhs_dec128, result->view(), stream);
}
```

### 3. `Round` and `BRound`

```cpp
#include <cudf_spark_jni/round_float.hpp>

// Spark round(col, scale) -> HALF_UP
auto rounded = cudf_spark_jni::round(
  input_view, decimal_places, cudf::rounding_method::HALF_UP, is_ansi_mode, stream, mr);

// Spark bround(col, scale) -> HALF_EVEN
auto brounded = cudf_spark_jni::round(
  input_view, decimal_places, cudf::rounding_method::HALF_EVEN, is_ansi_mode, stream, mr);
```

> **Note (Kernel Primitive Scope)**: `cudf_spark_jni::round` is a low-level kernel primitive and does not include every Spark-specific host edge case currently handled in `cudf-spark`'s Scala expression layer (`GpuRoundBase`)—for example, non-ANSI `INT64` `scale = -19` overflow wrapping (`6000000000000000000` rounds to `0` in `libcudf` vs. `-8446744073709551616` in Spark), floating-point `-0.0` normalization and extreme `decimal_places` handling, or Catalyst Decimal output precision/scale adjustments.

## Extending to Other Expression Modules

Exposing additional JNI-free kernel implementations from `src/` requires no duplicate kernels or wrapper APIs:

1. Add the `.cu`/`.cpp` implementation file to `cudf_spark_lib_objs` (and remove the duplicate entry from `cudf_spark_jni`) in `src/main/cpp/CMakeLists.txt`.
2. Add the corresponding header from `src/` to `CUDF_SPARK_JNI_PUBLIC_HEADERS` in `src/main/cpp/CMakeLists.txt`.

| Module | Existing Native Header(s) in `src/` | Notes |
|---|---|---|
| `AddSub` / `DivMod` (Decimal128) | `decimal_utils.hpp` | Already compiled in `cudf_spark_lib` (`add_decimal128`, `sub_decimal128`, `divide_decimal128`, `integer_divide_decimal128`, `remainder_decimal128`). |
| `CastOps` | `cast_string.hpp`, `decimal_utils.hpp` | `string_to_integer`, `string_to_float`, `string_to_decimal`, `float_to_string`, `decimal_to_non_ansi_string`, `parse_strings_to_date`, `floating_point_to_decimal`. |
| `Conditionals` | `case_when.hpp` | `select_first_true_index` (combined with `cudf::gather` for multi-branch `CASE WHEN`). |
| `DateFormat` / `DateOps` | `datetime_utils.hpp`, `cast_string.hpp`, `timezones.hpp` | `truncate`, `rebase_gregorian_to_julian`, `rebase_julian_to_gregorian`, `parse_timestamp_strings_with_format`. |
| `Like` | `like.hpp` | `cudf_spark_jni::like`. |
| `StringFunctions` | `reverse_strings.hpp`, `substring_index.hpp`, `number_converter.hpp`, `parse_uri.hpp` | `reverse_strings`, `substring_index`, `convert` (`conv`), `parse_uri`. |
