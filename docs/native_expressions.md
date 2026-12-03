# Using `cudf-spark-jni` as a Standalone C++ Native Library

`cudf-spark-jni` separates its JNI bindings (`*Jni.cpp`) from its underlying C++/CUDA implementations (`src/*.hpp`, `src/*.cpp`, and `src/*.cu`). External native C++ query engines (such as Velox-cuDF or Gluten) can build and link a JNI-free C++ library target (`cudf_spark::cudf_spark_lib`) to directly reuse existing Spark expression implementations on `libcudf` columns and scalars—without requiring a JDK, JNI headers, `libcudfjni.a`, or `libarrow.a`, and without colliding with `libcudf.so`.

## Architecture Overview

- **Zero kernel duplication**: A shared CMake `OBJECT` library (`cudf_spark_lib_objs`) compiles the reusable C++/CUDA sources once.
  - When `BUILD_JNI=ON` (default), `spark_rapids_jni` (`libcudf.so`) links those object files exactly as before, preserving 100% compatibility with the Maven/JNI build and cuDF-Spark plugin, and also exposes `com.nvidia.spark.rapids.jni.NativeExpressions` so `cudf-spark` test suites can directly exercise the `spark_rapids_jni::expr::*` entry points.
  - When `BUILD_NATIVE_LIB=ON` (default), `cudf_spark_lib` packages those same object files, stages/installs the public headers under `<spark_rapids_jni/...>`, and exports the `cudf_spark_lib` CMake package (`cudf_spark::cudf_spark_lib`).
- **Direct native API reuse**: Callers include `<spark_rapids_jni/...>` headers and invoke either the high-level Spark expression entry points (`spark_rapids_jni::expr::*` in `<spark_rapids_jni/native_expressions.hpp>`) or the low-level primitives directly.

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
| `BUILD_JNI` | `ON` | Build JNI shared libraries (`spark_rapids_jni`, `nvmljni`, `profilerjni`, etc.). Set to `OFF` for pure C++ builds without JNI/`libcudfjni`/`libarrow`. |
| `BUILD_NATIVE_LIB` | `ON` | Build and export the standalone `cudf_spark_lib` C++ library and headers. |
| `CUDF_SPARK_LIB_BUILD_SHARED` | `AUTO` | Library type for `cudf_spark_lib`: `AUTO` (matches `BUILD_SHARED_LIBS` if set, otherwise matches whether `cudf::cudf` is shared or static), `ON` (`SHARED`), or `OFF` (`STATIC`). |
| `BUILD_TESTS` | `OFF` | Build GoogleTest suites (`NATIVE_EXPRESSIONS`, `MULTIPLY`, `EXCEPTION_WITH_ROW_INDEX`, `UTILITIES` when `BUILD_JNI=OFF`; full suite when `BUILD_JNI=ON`). |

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
| `<spark_rapids_jni/native_expressions.hpp>` | High-level Spark expression APIs: `spark_rapids_jni::expr::multiply`, `spark_rapids_jni::expr::decimal_multiply`, `spark_rapids_jni::expr::round` |
| `<spark_rapids_jni/multiply.hpp>` | `spark_rapids_jni::multiply` (Column-Column, Column-Scalar, Scalar-Column for `INT8`, `INT16`, `INT32`, `INT64`, `FLOAT32`, `FLOAT64`) |
| `<spark_rapids_jni/decimal_utils.hpp>` | `cudf::jni::multiply_decimal128` (plus `divide_decimal128`, `integer_divide_decimal128`, `remainder_decimal128`, `add_decimal128`, `sub_decimal128`, `floating_point_to_decimal`) |
| `<spark_rapids_jni/round_float.hpp>` | `spark_rapids_jni::round` (`HALF_UP` / `HALF_EVEN` kernel primitive) |
| `<spark_rapids_jni/exception_with_row_index.hpp>` | `spark_rapids_jni::exception_with_row_index` thrown in ANSI mode with the first offending row index |
| `<spark_rapids_jni/exception_with_row_index_utilities.hpp>` | `spark_rapids_jni::throw_row_error_if_any` helper for ANSI overflow checks |

### 1. Integral, Floating-Point, and Decimal `Multiply`

```cpp
#include <spark_rapids_jni/exception_with_row_index.hpp>
#include <spark_rapids_jni/native_expressions.hpp>

// Numeric multiply (INT8/16/32/64, FLOAT32/64; Column-Column, Column-Scalar, Scalar-Scalar)
auto prod = spark_rapids_jni::expr::multiply(
  left_view, right_view, /*is_ansi_mode=*/false, /*is_try_mode=*/false, stream, mr);

// Full Spark Decimal multiply across DECIMAL32/64/128 (regular & 128-bit paths + overflow handling)
auto dec_prod = spark_rapids_jni::expr::decimal_multiply(
  lhs_view, lhs_precision,
  rhs_view, rhs_precision,
  output_precision, output_scale,
  /*fail_on_error=*/is_ansi_mode,
  /*cast_interim_result=*/cast_interim,
  stream, mr);
```

### 2. `Round` and `BRound`

```cpp
#include <spark_rapids_jni/native_expressions.hpp>

// Spark round (HALF_UP) / bround (HALF_EVEN) with full Spark edge-case handling
// (-0.0 normalization, NaN/Inf preservation, Int64 -19 bound wrapping, Decimal rescaling)
auto rounded = spark_rapids_jni::expr::round(
  input_view, decimal_places, cudf::rounding_method::HALF_UP, output_dtype, is_ansi_mode, stream, mr);

auto brounded = spark_rapids_jni::expr::round(
  input_view, decimal_places, cudf::rounding_method::HALF_EVEN, output_dtype, is_ansi_mode, stream, mr);
```

## Extending to Other Expression Modules

Exposing additional modules from `src/` follows the same pattern:

1. Add the `.cu`/`.cpp` implementation file to `cudf_spark_lib_objs` (and remove the duplicate entry from `spark_rapids_jni`) in `src/main/cpp/CMakeLists.txt`.
2. Add the corresponding header from `src/` to `SPARK_RAPIDS_PUBLIC_HEADERS` in `src/main/cpp/CMakeLists.txt`.

| Module | Existing Native Header(s) in `src/` | Notes |
|---|---|---|
| `AddSub` / `DivMod` (Decimal128) | `decimal_utils.hpp` | Already compiled in `cudf_spark_lib` (`add_decimal128`, `sub_decimal128`, `divide_decimal128`, `integer_divide_decimal128`, `remainder_decimal128`). |
| `CastOps` | `cast_string.hpp`, `decimal_utils.hpp` | `string_to_integer`, `string_to_float`, `string_to_decimal`, `float_to_string`, `decimal_to_non_ansi_string`, `parse_strings_to_date`, `floating_point_to_decimal`. |
| `Conditionals` | `case_when.hpp` | `select_first_true_index` (combined with `cudf::gather` for multi-branch `CASE WHEN`). |
| `DateFormat` / `DateOps` | `datetime_utils.hpp`, `cast_string.hpp`, `timezones.hpp` | `truncate`, `rebase_gregorian_to_julian`, `rebase_julian_to_gregorian`, `parse_timestamp_strings_with_format`. |
| `Like` | `like.hpp` | `spark_rapids_jni::like`. |
| `StringFunctions` | `reverse_strings.hpp`, `substring_index.hpp`, `number_converter.hpp`, `parse_uri.hpp` | `reverse_strings`, `substring_index`, `convert` (`conv`), `parse_uri`. |
| `Abs`, `Bitwise`, `Concat`, `MakeDecimal`, `Predicates` | Provided directly by `libcudf` | Composed via `libcudf` C++ APIs (`cudf::unary_operation`, `cudf::binary_operation`, `cudf::strings::concatenate`, `cudf::make_fixed_point_column`). |
