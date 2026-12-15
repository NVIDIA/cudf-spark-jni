# Using `cudf-spark-jni` as a Standalone C++ Native Library

`cudf-spark-jni` splits its pure C++/CUDA kernel library (`cpp/`) from its JVM/JNI binding module (`src/main/cpp/`), mirroring `NVIDIA/cudf`'s split between `cpp/` and `java/src/main/native/`:

- **`cpp/` (`project(CUDF_SPARK_LIB)`)**: Standalone native C++/CUDA module that depends **only** on `CUDAToolkit` and `cudf::cudf` (zero JDK/JNI, `libcudfjni.a`, or `libarrow.a` dependencies), installs public headers under `<cudf_spark/...>` in canonical `namespace cudf_spark`, and exports `cudf_spark::cudf_spark_lib` via `cudf_spark_lib-config.cmake`.
- **`src/main/cpp/` (`project(CUDF_SPARK_JNI)`)**: JNI module that consumes `cpp/` via `add_subdirectory` (statically linking `cudf_spark::cudf_spark_lib` into `cudf_spark_jni` / `libcudf.so` by default) so existing Maven/JAR packaging and runtime loading in `cudf-spark` remain 100% unchanged.

## Module Layout

```text
cudf-spark-jni/
├── cpp/                                  # Standalone native module: project(CUDF_SPARK_LIB)
│   ├── CMakeLists.txt                    # Depends ONLY on CUDAToolkit + cudf::cudf
│   ├── cmake/cudf_spark_lib-config.cmake.in
│   ├── include/cudf_spark/               # Public JNI-free C++ headers (<cudf_spark/...>)
│   ├── src/                              # Pure C++/CUDA single-pass kernels (*.cu, *.cpp)
│   └── tests/                            # Standalone C++ GoogleTests
└── src/main/cpp/                         # JNI module: project(CUDF_SPARK_JNI)
    ├── CMakeLists.txt                    # Consumes ../../../cpp and links cudf_spark::cudf_spark_lib
    └── src/*Jni.cpp                      # JNI bindings & JVM-coupled components
```

## Building and Installing Standalone (`cmake -S cpp`)

### Prerequisites

- CUDA Toolkit (matching `libcudf`)
- CMake >= 4.3 and Ninja
- An installed `libcudf` prefix (`CUDF_INSTALL_DIR`) and the `thirdparty/cudf` submodule initialized (`git submodule update --init --recursive`)

### Configure, Build, and Install

External C++ and Rust builds point CMake directly at top-level `cpp/`:

```bash
cmake -S cpp -B target/native-lib-build -G Ninja \
  -DBUILD_TESTS=ON \
  -DCUDF_DEPENDENCY_PIN_MODE=pinned \
  -DCUDF_INSTALL_DIR=/path/to/libcudf-install \
  -DCMAKE_INSTALL_PREFIX=/path/to/cudf-spark-lib-install \
  -DCMAKE_CUDA_ARCHITECTURES=NATIVE \
  -C thirdparty/cudf-pins/setup.cmake

cmake --build target/native-lib-build -j
ctest --test-dir target/native-lib-build --output-on-failure
cmake --install target/native-lib-build
```

> **Backward compatibility (`-DBUILD_JNI=OFF`)**: Configuring `src/main/cpp` with `-DBUILD_JNI=OFF -DBUILD_NATIVE_LIB=ON` continues to work and delegates to `cpp/`.

### CMake Options (`cpp/CMakeLists.txt`)

| Option | Default | Description |
|---|---|---|
| `CUDF_SPARK_LIB_BUILD_SHARED` | `AUTO` | Library type for `cudf_spark_lib`: `AUTO` (matches `BUILD_SHARED_LIBS` if set, otherwise matches whether `cudf::cudf` is shared or static), `ON`/`TRUE`/`YES`/`1` (`SHARED`, requires shared `cudf::cudf`), or `OFF`/`FALSE`/`NO`/`0` (`STATIC`). |
| `CUDF_USE_PER_THREAD_DEFAULT_STREAM` | Inherited from `cudf::cudf` | Per-thread default stream (PTDS) mode (`CUDA_API_PER_THREAD_DEFAULT_STREAM` and `CUDF_USE_PER_THREAD_DEFAULT_STREAM`) is inherited directly from `cudf::cudf`. Explicitly passing a value that disagrees with the installed `cudf::cudf` target fails CMake configuration (pass `-UCUDF_USE_PER_THREAD_DEFAULT_STREAM` to clear any cached value). |
| `BUILD_TESTS` | `OFF` | Build standalone GoogleTest binaries (`CUDF_SPARK_LIB`, `GET_JSON_OBJECT`, `MULTIPLY`, `ROUND`, `EXCEPTION_WITH_ROW_INDEX`, `UTILITIES_BITMASK`) and the installed-package external C++ consumer smoke test (`CUDF_SPARK_LIB_CONSUMER_SMOKE`). |
| `CUDF_SPARK_LIB_INSTALL` | `ON` | Install `cudf_spark_lib`, `<cudf_spark/...>` headers, and `cudf_spark_lib-config.cmake`. |
| `HIDE_PRIVATE_CUDA_SYMBOLS` | `ON` | Exclude private static CUDA toolkit archives from dynamic exports when building shared `libcudf_spark_lib.so`. |

Additional `src/main/cpp/CMakeLists.txt` options when building from the JNI entry point:

| Option | Default | Description |
|---|---|---|
| `BUILD_JNI` | `ON` | Build JNI shared libraries (`cudf_spark_jni`, `nvmljni`, `profilerjni`, etc.). Set to `OFF` to delegate to `cpp/` without JNI/`libcudfjni`/`libarrow`. |
| `BUILD_NATIVE_LIB` | `ON` | Enable `CUDF_SPARK_LIB_INSTALL` when configuring through `src/main/cpp`. |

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

Public headers are installed under `<cudf_spark/...>` in canonical `namespace cudf_spark`:

| Header | Functions / Types |
|---|---|
| `<cudf_spark/multiply.hpp>` | `cudf_spark::multiply` (Column-Column, Column-Scalar, Scalar-Column for `INT8`, `INT16`, `INT32`, `INT64`, `FLOAT32`, `FLOAT64`) |
| `<cudf_spark/decimal_utils.hpp>` | `cudf_spark::multiply_decimal128`, `divide_decimal128`, `integer_divide_decimal128`, `remainder_decimal128`, `add_decimal128`, `sub_decimal128`, `floating_point_to_decimal` |
| `<cudf_spark/round_float.hpp>` | `cudf_spark::round` (`HALF_UP` for Spark `round`, `HALF_EVEN` for Spark `bround`, supporting integral, floating-point, and fixed-point columns with optional ANSI overflow checking) |
| `<cudf_spark/get_json_object.hpp>` | `cudf_spark::inspect_json_path`, `parse_json_path`, `get_json_object` (raw JSONPath string or pre-parsed instructions), `get_json_object_multiple_paths` (bounded-memory multi-path extraction), `json_tuple` (`LAST_NON_NULL` duplicate-key semantics) |
| `<cudf_spark/exception_with_row_index.hpp>` | `cudf_spark::exception_with_row_index` thrown in ANSI mode with the first offending row index |
| `<cudf_spark/exception_with_row_index_utilities.hpp>` | `cudf_spark::throw_row_error_if_any` helper for ANSI overflow checks |
| `<cudf_spark/utilities.hpp>` | `cudf_spark::is_basic_spark_numeric`, `cudf_spark::bitmask_bitwise_or` |

### 1. Integral and Floating-Point `Multiply`

```cpp
#include <cudf_spark/exception_with_row_index.hpp>
#include <cudf_spark/multiply.hpp>

// Spark legacy mode (spark.sql.ansi.enabled = false): wraps on integer overflow
auto legacy_col = cudf_spark::multiply(
  left_view, right_view, /*is_ansi_mode=*/false, /*is_try_mode=*/false, stream, mr);

// Spark try_multiply: sets overflowing rows to NULL
auto try_col = cudf_spark::multiply(
  left_view, right_view, /*is_ansi_mode=*/false, /*is_try_mode=*/true, stream, mr);

// Spark ANSI mode (spark.sql.ansi.enabled = true): throws exception_with_row_index
try {
  auto ansi_col = cudf_spark::multiply(
    left_view, right_view, /*is_ansi_mode=*/true, /*is_try_mode=*/false, stream, mr);
} catch (cudf_spark::exception_with_row_index const& e) {
  auto offending_row = e.get_row_index();
  // Translate to engine-specific Spark ArithmeticException
}
```

### 2. `DECIMAL128` `Multiply`

`cudf_spark::multiply_decimal128` takes two `DECIMAL128` columns (`DECIMAL32`/`DECIMAL64` inputs can be widened beforehand via `cudf::cast`), a target cuDF scale (`-spark_scale`), and `cast_interim_result`.

- **`cast_interim_result`**: Controls whether the intermediate 256-bit product is rounded to precision 38 before scaling to the final output scale (matching legacy Spark behavior prior to SPARK-45786 when `true`, or single-step rounding when `false`).
- **Return format**: Returns a 2-column `cudf::table` where column `0` (`BOOL8`) indicates per-row precision-38 overflow and column `1` (`DECIMAL128`) contains the scaled product.

```cpp
#include <cudf/copying.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf_spark/decimal_utils.hpp>
#include <cudf_spark/exception_with_row_index_utilities.hpp>

int32_t const cudf_product_scale = -spark_output_scale;
auto table        = cudf_spark::multiply_decimal128(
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
  cudf_spark::throw_row_error_if_any(lhs_dec128, rhs_dec128, result->view(), stream);
}
```

### 3. `Round` and `BRound`

```cpp
#include <cudf_spark/round_float.hpp>

// Spark round(col, scale) -> HALF_UP
auto rounded = cudf_spark::round(
  input_view, decimal_places, cudf::rounding_method::HALF_UP, is_ansi_mode, stream, mr);

// Spark bround(col, scale) -> HALF_EVEN
auto brounded = cudf_spark::round(
  input_view, decimal_places, cudf::rounding_method::HALF_EVEN, is_ansi_mode, stream, mr);
```

> **Note (Kernel Primitive Scope)**: `cudf_spark::round` is a low-level kernel primitive and does not include every Spark-specific host edge case currently handled in `cudf-spark`'s Scala expression layer (`GpuRoundBase`)—for example, non-ANSI `INT64` `scale = -19` overflow wrapping (`6000000000000000000` rounds to `0` in `libcudf` vs. `-8446744073709551616` in Spark), floating-point `-0.0` normalization and extreme `decimal_places` handling, or Catalyst Decimal output precision/scale adjustments.

### 4. `get_json_object` and `json_tuple`

```cpp
#include <cudf_spark/get_json_object.hpp>

// Plan-time inspection without exceptions (OK, ALWAYS_NULL, or DEPTH_EXCEEDED > 16)
auto inspected = cudf_spark::inspect_json_path("$.store.book[*]['title']");

// Single-path extraction directly from a Spark JSONPath string (malformed paths -> all NULLs)
auto col = cudf_spark::get_json_object(json_strings_view, "$.store.book[0].title", stream, mr);

// Multi-path extraction sharing scan/trie work within a soft scratch-memory budget
auto cols = cudf_spark::get_json_object_multiple_paths(
  json_strings_view, {"$.a", "$['b.c']", "$.items[*].id"}, memory_budget_bytes, -1, stream, mr);

// Spark json_tuple(json_col, "f1", "f2", ...) with LAST_NON_NULL duplicate-field semantics
auto tuple_cols = cudf_spark::json_tuple(
  json_strings_view, {"f1", "f2", "f3"}, memory_budget_bytes, -1, stream, mr);
```

## Migrating Additional Kernel Modules into `cpp/`

Migrating JNI-free single-pass kernel modules from `src/main/cpp/src/` into `cpp/` follows a clean incremental pattern:

1. Move the `.cu`/`.cpp` kernel source into `cpp/src/` (adding it to `cudf_spark_lib` in `cpp/CMakeLists.txt` and removing it from `cudf_spark_jni` in `src/main/cpp/CMakeLists.txt`).
2. Place its JNI-free public header under `cpp/include/cudf_spark/` in `namespace cudf_spark` (with defaulted `stream = cudf::get_default_stream()` and `mr = cudf::get_current_device_resource_ref()`), and leave a thin forwarding header in `src/main/cpp/src/` if existing `*Jni.cpp` files still reference `cudf_spark_jni::*`.
3. Move or add standalone GoogleTests in `cpp/tests/` (and ensure zero private `cudf::detail::*` hidden symbol calls so shared `libcudf.so` links cleanly).
