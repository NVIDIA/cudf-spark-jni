# Using `cudf-spark-jni` as a Standalone C++ Native Library

`cudf-spark-jni` separates its JNI bindings (`*Jni.cpp`) from its underlying C++/CUDA implementations (`src/*.hpp` and `src/*.cu`). External native C++ or Rust query engines (such as Velox-cuDF, Gluten, or Comet) can build and link a JNI-free library target (`cudf_spark::cudf_spark_lib`) to directly reuse existing Spark CUDA kernels on `libcudf` columns and scalars—without requiring a JDK, JNI headers, `libcudfjni.a`, or `libarrow.a`, and without colliding with `libcudf.so`.

## Architecture Overview

- **Standalone `cpp/lib/` module**: Pure JNI-free C++/CUDA implementations live under `cpp/lib/` (`project(CUDF_SPARK_LIB)`), grouped by domain (`cpp/lib/src/arithmetic/`, `cpp/lib/src/conditionals/`, `cpp/lib/src/json/`, `cpp/lib/src/strings/`, and `cpp/lib/src/utilities/`) with an explicit `FILE_SET HEADERS` allowlist under `cpp/lib/include/cudf_spark/` and non-installed internal `INTERFACE` targets (`cudf_spark::nvtx`, `cudf_spark::internal_support`).
  - Standalone C++ builds invoke `cmake -S cpp/lib` directly with zero JDK/JNI, `libcudfjni.a`, or `libarrow.a` dependency.
  - Combined JNI builds (`src/main/cpp`) consume `cpp/lib` via `add_subdirectory`, building static PIC `cudf_spark_lib` and linking `"$<LINK_LIBRARY:WHOLE_ARCHIVE,cudf_spark::cudf_spark_lib>"` into `cudf_spark_jni` (`libcudf.so`) with zero kernel duplication.
- **Direct native kernel reuse**: No eager multi-pass `libcudf` host wrappers or duplicate kernels are introduced. Callers include `<cudf_spark/...>` headers and invoke the existing single-pass CUDA implementations directly.

## API Stability (Experimental)

The standalone C++ API is **experimental / provisional**.

- Public headers are installed under `<cudf_spark/...>` via an explicit 9-header `FILE_SET HEADERS` allowlist, while existing symbols currently span `cudf_spark_jni::*` and `cudf::jni::*` (`decimal_utils.hpp`) pending follow-up namespace unification ([#5721](https://github.com/NVIDIA/cudf-spark-jni/issues/5721)).

## Building and Installing Standalone (`cmake -S cpp/lib`)

### Prerequisites

- CUDA Toolkit (matching `libcudf`)
- CMake >= 4.3 and Ninja
- An installed `libcudf` prefix (`CUDF_INSTALL_DIR`) and the `thirdparty/cudf` submodule initialized (`git submodule update --init --recursive`)

### Configure, Build, and Install

```bash
cmake -S cpp/lib -B target/native-lib-build -G Ninja \
  -DBUILD_TESTS=ON \
  -DCUDF_DEPENDENCY_PIN_MODE=pinned \
  -DCUDF_INSTALL_DIR=/path/to/libcudf-install \
  -DCMAKE_INSTALL_PREFIX=/path/to/cudf-spark-lib-install \
  -DCMAKE_CUDA_ARCHITECTURES=NATIVE \
  -C thirdparty/cudf-pins/setup.cmake

cmake --build target/native-lib-build -j
cmake --install target/native-lib-build
```

### CMake Options (`cpp/lib/CMakeLists.txt`)

| Option | Default | Description |
|---|---|---|
| `CUDF_SPARK_LIB_BUILD_SHARED` | `AUTO` | Library type for `cudf_spark_lib`: `AUTO` (matches `BUILD_SHARED_LIBS` if set, otherwise matches whether `cudf::cudf` is shared or static), `ON`/`TRUE`/`YES`/`1` (`SHARED`, requires shared `cudf::cudf`), or `OFF`/`FALSE`/`NO`/`0` (`STATIC`). |
| `CUDF_USE_PER_THREAD_DEFAULT_STREAM` | Inherited from `cudf::cudf` | Per-thread default stream (PTDS) mode (`CUDA_API_PER_THREAD_DEFAULT_STREAM` and `CUDF_USE_PER_THREAD_DEFAULT_STREAM`) is inherited directly from `cudf::cudf`. Explicitly passing a value that disagrees with the installed `cudf::cudf` target fails CMake configuration (pass `-UCUDF_USE_PER_THREAD_DEFAULT_STREAM` to clear any cached value). |
| `BUILD_TESTS` | `OFF` | Build standalone GoogleTest binaries (`CASE_WHEN`, `CUDF_SPARK_LIB`, `DECIMAL_UTILS`, `DEFINITIONS`, `DICTIONARY_STRINGS`, `EXCEPTION_WITH_ROW_INDEX`, `GET_JSON_OBJECT`, `JSON_PATH`, `MULTIPLY`, `OOM_FAULT_INJECTION`, `UTILITIES`) and the relocated-install external C++ consumer smoke test (`CUDF_SPARK_LIB_CONSUMER_SMOKE`). |
| `CUDF_SPARK_LIB_INSTALL` | `ON` (standalone) | Install `cudf_spark_lib`, the 9-header `FILE_SET HEADERS` allowlist under `<cudf_spark/...>`, and `cudf_spark_lib-config.cmake` (`find_dependency(cudf <X.Y.Z> EXACT CONFIG)`). |

### Known Limitations

- **Direct CMake build (not Maven or `build/buildcpp.sh`)**: The top-level Maven build (`mvn ...`, `build/build-in-docker`) and `build/buildcpp.sh` build JNI artifacts (`libcudfjni.a`, `libcudf.so`) and run the Java JUnit test suite (`src/test/java`). Standalone JNI-free builds invoke `cmake -S cpp/lib` directly (validated in CI via `ci/test-standalone-cpp-lib.sh`).
- **Incremental kernel migration**: Remaining GoogleTest targets in `src/main/cpp/tests/` still link against `cudf_spark_jni` until their expression families are promoted into `cpp/lib/src/<domain>/` ([#5721](https://github.com/NVIDIA/cudf-spark-jni/issues/5721)).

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

| Header | Functions / Types |
|---|---|
| `<cudf_spark/case_when.hpp>` | `cudf_spark_jni::select_first_true_index` (first true `CASE WHEN` predicate per row) |
| `<cudf_spark/multiply.hpp>` | `cudf_spark_jni::multiply` (Column-Column, Column-Scalar, Scalar-Column for `INT8`, `INT16`, `INT32`, `INT64`, `FLOAT32`, `FLOAT64`) |
| `<cudf_spark/decimal_utils.hpp>` | `cudf::jni::multiply_decimal128` (plus `divide_decimal128`, `integer_divide_decimal128`, `remainder_decimal128`, `add_decimal128`, `sub_decimal128`, `floating_point_to_decimal`) |
| `<cudf_spark/dictionary_strings.hpp>` | `cudf_spark_jni::dictionary_string_result`, `dictionary_to_upper`, `dictionary_to_lower`, `dictionary_trim`, `dictionary_starts_with`, `dictionary_ends_with`, `dictionary_contains` |
| `<cudf_spark/round_float.hpp>` | `cudf_spark_jni::round` (`HALF_UP` for Spark `round`, `HALF_EVEN` for Spark `bround`, supporting integral, floating-point, and fixed-point columns with optional ANSI overflow checking) |
| `<cudf_spark/get_json_object.hpp>` | `cudf_spark_jni::get_json_object` and `cudf_spark_jni::get_json_object_multiple_paths` accept parsed instructions. `cudf_spark_jni::get_json_object_from_path` and `cudf_spark_jni::get_json_object_from_paths` accept Spark JSONPath strings. Malformed paths, bare object wildcards and indices above INT32_MAX produce nulls. String paths follow `parse_json_path` and throw `std::invalid_argument` on excess depth. After `stream` and `mr`, pass `allow_quoted_question_mark=false` for Spark 3.x syntax. Only the instruction API `get_json_object_multiple_paths` accepts `named_field_match_policy::LAST_NON_NULL` for top-level named fields. |
| `<cudf_spark/json_path.hpp>` | `cudf_spark_jni::inspect_json_path`, `cudf_spark_jni::parse_json_path` (Spark-compatible `get_json_object` `JSONPath` parser) |
| `<cudf_spark/exception_with_row_index.hpp>` | `cudf_spark_jni::exception_with_row_index` thrown in ANSI mode with the first offending row index |
| `<cudf_spark/exception_with_row_index_utilities.hpp>` | `cudf_spark_jni::throw_row_error_if_any` helper for ANSI overflow checks |

`dictionary_to_upper`, `dictionary_to_lower`, and `dictionary_trim` return a
`cudf_spark_jni::dictionary_string_result` struct with `.output` (`cudf::column_view`) and
`.storage` (`std::unique_ptr<cudf::column>`). When `0 < keys_size() <= size()` and
`keys_size() <= max_retained_keys`, `.storage` owns the transformed `STRING` keys column and
`.output` is a `DICTIONARY32` view borrowing the input's indices and null mask (keys may collide
or change order). Otherwise—above `max_retained_keys`, when `keys_size() > size()`, or for empty
or zero-key all-null inputs—`.storage` owns a flat `STRING` column and `.output` views `.storage`,
short-circuiting all-null inputs before key transforms or decode and decoding the slice first when
`keys_size() > size()`. Callers must keep **both** the input
dictionary column and the returned `dictionary_string_result` alive through the last use of
`.output` (do not keep only `.output` from a temporary `dictionary_string_result`). Predicates
(`dictionary_starts_with`, `dictionary_ends_with`, `dictionary_contains`) return an owning `BOOL8`
column, returning all-null directly after validating `target` when all rows are null, gathering key
predicate results when `keys_size() <= 2 * size()`, and decoding first when
`keys_size() > 2 * size()`. Validating `target` synchronizes `stream` on nonempty predicate inputs,
and `dictionary_trim` synchronizes `stream` when delegating to `cudf::strings::strip`.
`dictionary_trim` strips only ASCII space (`0x20`), and `dictionary_to_upper` /
`dictionary_to_lower` use cuDF's context-free BMP (`<= U+FFFF`) per-code-point case mapping
(without conditional casing such as Greek final sigma; code points above `U+FFFF` pass through
unchanged). For example, uppercase leaves the Deseret letter `U+10428` unchanged rather
than mapping it to `U+10400` as Spark does. Callers requiring Spark casing must fall back
when these mappings are needed; decoding the dictionary alone does not change cuDF casing.

### 1. Integral and Floating-Point `Multiply`

```cpp
#include <cudf_spark/exception_with_row_index.hpp>
#include <cudf_spark/multiply.hpp>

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
#include <cudf_spark/decimal_utils.hpp>
#include <cudf_spark/exception_with_row_index_utilities.hpp>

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
#include <cudf_spark/round_float.hpp>

// Spark round(col, scale) -> HALF_UP
auto rounded = cudf_spark_jni::round(
  input_view, decimal_places, cudf::rounding_method::HALF_UP, is_ansi_mode, stream, mr);

// Spark bround(col, scale) -> HALF_EVEN
auto brounded = cudf_spark_jni::round(
  input_view, decimal_places, cudf::rounding_method::HALF_EVEN, is_ansi_mode, stream, mr);
```

> **Note (Kernel Primitive Scope)**: `cudf_spark_jni::round` is a low-level kernel primitive and does not include every Spark-specific host edge case currently handled in `cudf-spark`'s Scala expression layer (`GpuRoundBase`)—for example, non-ANSI `INT64` `scale = -19` overflow wrapping (`6000000000000000000` rounds to `0` in `libcudf` vs. `-8446744073709551616` in Spark), floating-point `-0.0` normalization and extreme `decimal_places` handling, or Catalyst Decimal output precision/scale adjustments.

### 4. `CASE WHEN`

Pass one `BOOL8` column per branch, in evaluation order. `select_first_true_index`
throws `cudf::logic_error` if the table has no columns or any column is not `BOOL8`,
even when there are zero rows.

The result is a non-nullable `INT32` column of zero-based indices suitable for
`cudf::gather`. Each row selects the first true predicate, skipping nulls. When
none is true, the index equals the number of predicates; put the `ELSE` value
(or null) at that position in the values column.

```cpp
#include <cudf_spark/case_when.hpp>

auto indices = cudf_spark_jni::select_first_true_index(
  cudf::table_view{{first_predicate, second_predicate}}, stream, mr);
```

## Extending to Other Expression Modules

Promoting additional JVM-free kernel families from `src/main/cpp/src/` into `cpp/lib/` requires no duplicate kernels or wrapper APIs:

1. Move the `.cu`/`.cpp` implementation file into `cpp/lib/src/<domain>/`, add it to `cudf_spark_lib` in `cpp/lib/CMakeLists.txt`, and remove its entry from `cudf_spark_jni` in `src/main/cpp/CMakeLists.txt`.
2. Move the public header into `cpp/lib/include/cudf_spark/` and register it in `cudf_spark_lib`'s `FILE_SET HEADERS` allowlist in `cpp/lib/CMakeLists.txt`.

| Module | Existing Native Header(s) in `src/` | Notes |
|---|---|---|
| `AddSub` / `DivMod` (Decimal128) | `decimal_utils.hpp` | Already compiled in `cudf_spark_lib` (`add_decimal128`, `sub_decimal128`, `divide_decimal128`, `integer_divide_decimal128`, `remainder_decimal128`). |
| `CastOps` | `cast_string.hpp`, `decimal_utils.hpp` | `string_to_integer`, `string_to_float`, `string_to_decimal`, `float_to_string`, `decimal_to_non_ansi_string`, `parse_strings_to_date`, `floating_point_to_decimal`. |
| `DateFormat` / `DateOps` | `datetime_utils.hpp`, `cast_string.hpp`, `timezones.hpp` | `truncate`, `rebase_gregorian_to_julian`, `rebase_julian_to_gregorian`, `parse_timestamp_strings_with_format`. |
| `Like` | `like.hpp` | `cudf_spark_jni::like`. |
| `StringFunctions` | `reverse_strings.hpp`, `substring_index.hpp`, `number_converter.hpp`, `parse_uri.hpp` | `reverse_strings`, `substring_index`, `convert` (`conv`), `parse_uri`. |
