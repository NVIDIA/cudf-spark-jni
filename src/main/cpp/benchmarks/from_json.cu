/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "common/generate_input.hpp"
#include "json_utils.hpp"

#include <cudf_test/column_wrapper.hpp>

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/detail/utilities/cuda.hpp>
#include <cudf/io/json.hpp>
#include <cudf/io/types.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/strings/split/split.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/strings/translate.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <cuda/buffer>
#include <cuda/functional>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/scan.h>

#include <nvbench/nvbench.cuh>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace {

// Default string value width (mirrors get_json_object.cu's min/max width of 10) so the generated
// JSON stays simple. Individual benchmarks may override the width via the `value_width` argument of
// `generate_input`.
constexpr auto default_value_width = 10;

// Build a list of `num_keys` all-STRING column types: string values are the dominant raw-map
// workload, so a homogeneous flat object is the default input shape. It reaches only the string
// rendering categories -- the integer, float, and non-numeric canonicalization paths need a
// mixed-type input.
std::vector<cudf::type_id> make_all_string_column_types(int num_keys)
{
  return std::vector<cudf::type_id>(num_keys, cudf::type_id::STRING);
}

// Canonical lenient parse options shared verbatim by every raw-map benchmark, so the tokenizer
// settings live in one place instead of being copy-pasted at each `state.exec` call site.
constexpr spark_rapids_jni::json_parse_options benchmark_parse_options()
{
  return {.normalize_single_quotes  = false,
          .allow_leading_zeros      = true,
          .allow_nonnumeric_numbers = true,
          .allow_unquoted_control   = false};
}

// Generate a strings column where each row is one FLAT JSON object whose scalar fields take the
// caller-supplied `column_types`. The number of keys is `column_types.size()`.
//
// `create_random_table` is deterministic (fixed default seed = 1), so the same arguments always
// yield the same input.
//
// Tunable inputs for `generate_input` (designated-initializer friendly so callers set only the
// fields they care about):
//   - `value_width`  : exact width of every generated STRING value (NORMAL dist, lower==upper).
//   - `null_pct`     : if > 0, fraction of null elements per column; if <= 0, no null mask at all.
//   - `key_name_len` : if <= 0, keys are "col0".."colN-1"; if > 0, keys are EXACTLY `key_name_len`
//                      chars ("k" + zero-padded i) so longer key names can be exercised.
//   - `row_count`    : if > 0, the table is sized by row count and `size_bytes` is ignored; else
//                      the table is sized by target byte count via `table_size_bytes`.
//   - `escape_free`  : if true, fold every character the JSON writer escapes out of the generated
//                      values, so the extraction stays on the verbatim raw-copy fast path. The
//                      character count per value is preserved; the byte count shrinks where a
//                      multi-byte character is folded away.
struct input_options {
  int value_width       = default_value_width;
  double null_pct       = 0.0;
  int key_name_len      = 0;
  std::size_t row_count = 0;
  bool escape_free      = false;
};

std::unique_ptr<cudf::column> generate_input(std::size_t size_bytes,
                                             std::vector<cudf::type_id> const& column_types,
                                             input_options options = {})
{
  auto const num_keys = column_types.size();

  auto profile_builder = data_profile_builder().distribution(
    cudf::type_id::STRING, distribution_id::NORMAL, options.value_width, options.value_width);
  if (options.null_pct > 0.0) {
    profile_builder.null_probability(options.null_pct);
  } else {
    profile_builder.no_validity();
  }
  data_profile const table_profile = std::move(profile_builder);

  // The cudf benchmark `row_count` size-tag struct selects the table-by-rows overload; name it via
  // `::row_count` to distinguish the tag type from `options.row_count` (the count value).
  auto input_table =
    options.row_count > 0
      ? create_random_table(
          column_types, ::row_count{static_cast<cudf::size_type>(options.row_count)}, table_profile)
      : create_random_table(column_types, table_size_bytes{size_bytes}, table_profile);

  // The random values span 32..137, which contains `"`, `/`, `\` and the multi-byte UTF-8 band --
  // every one of which `write_json` escapes -- so a generated column is escape-free only if it is
  // filtered to be. Without this, the value extraction always takes the transform path. The kept
  // ranges are printable ASCII minus those three characters; every other character, including the
  // non-ASCII band the writer emits as `\uXXXX`, folds to the replacement.
  if (options.escape_free) {
    std::vector<std::pair<cudf::char_utf8, cudf::char_utf8>> const keep_ranges{
      {' ', '!'}, {'#', '.'}, {'0', '['}, {']', '~'}};
    std::vector<std::unique_ptr<cudf::column>> filtered;
    filtered.reserve(num_keys);
    for (auto const& col : input_table->view()) {
      filtered.push_back(cudf::strings::filter_characters(cudf::strings_column_view{col},
                                                          keep_ranges,
                                                          cudf::strings::filter_type::KEEP,
                                                          cudf::string_scalar("x")));
    }
    input_table = std::make_unique<cudf::table>(std::move(filtered));
  }

  // JSON object keys must match the schema column names. With the default naming the keys are
  // "col0".."colN-1"; when `key_name_len > 0` the keys become "k" + zero-padded index, padded to
  // exactly `key_name_len` characters.
  std::vector<cudf::io::column_name_info> column_names(num_keys);
  if (options.key_name_len <= 0) {
    for (std::size_t i = 0; i < num_keys; ++i) {
      column_names[i].name = "col" + std::to_string(i);
    }
  } else {
    auto const num_digits = options.key_name_len - 1;
    CUDF_EXPECTS(num_digits > 0, "key_name_len must be at least 2 to hold 'k' plus one digit");
    // The largest index (num_keys - 1) must fit in `num_digits` decimal digits without truncation.
    auto max_representable = std::size_t{1};
    for (int d = 0; d < num_digits && max_representable < num_keys; ++d) {
      max_representable *= 10;
    }
    CUDF_EXPECTS(num_keys <= max_representable,
                 "key_name_len has too few digits to keep all key names unique");
    std::string name_str(static_cast<std::size_t>(options.key_name_len), '\0');
    for (std::size_t i = 0; i < num_keys; ++i) {
      std::snprintf(name_str.data(), name_str.size() + 1, "k%0*zu", num_digits, i);
      column_names[i].name = name_str;
    }
  }

  std::vector<char> buffer;
  cudf::io::sink_info sink(&buffer);
  cudf::io::table_metadata mt;
  mt.schema_info = std::move(column_names);
  auto write_opts =
    cudf::io::json_writer_options::builder(sink, input_table->view()).lines(true).metadata(mt);
  cudf::io::write_json(write_opts);

  // Split one JSON buffer into separate per-row JSON objects.
  auto const json_str = std::string{buffer.begin(), buffer.end()};
  auto const json_col = cudf::test::strings_column_wrapper{{json_str}};
  auto split_strs =
    cudf::strings::split_record(cudf::strings_column_view{json_col}, cudf::string_scalar("\n"))
      ->release();

  // split_strs is a LIST<STRING>; extract the child strings column.
  auto json_strings = std::move(split_strs.children[cudf::lists_column_view::child_column_index]);

  // The trailing newline from write_json yields a final empty string. Drop it by slicing the
  // strings column to [0, size - 1).
  auto const sliced = cudf::slice(json_strings->view(), {0, json_strings->size() - 1}).front();
  return std::make_unique<cudf::column>(sliced);
}

// Number of input bytes actually fed to an engine: the size of the strings column's character
// buffer. Used for `add_global_memory_reads` accounting on the row-shape sweep, where the input
// size is row-driven rather than declared via a `size_bytes` axis.
std::size_t input_char_bytes(cudf::column_view const& json_strings)
{
  auto const stream = cudf::get_default_stream();
  return static_cast<std::size_t>(cudf::strings_column_view{json_strings}.chars_size(stream));
}

// Upper bound for the deterministically varied width of every generated key and array-element
// string. A constexpr so the range is trivially adjustable.
constexpr cudf::size_type max_string_width = 20;

// SplitMix64 finalizer: a cheap, well-distributed hash used to spread token widths across
// [1, max_string_width] so generated keys and elements are not all the same length.
__device__ inline std::uint64_t hash_index(std::uint64_t x)
{
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

// Builds one JSON object row `{"<key>":["<elem>",...],...}` for the map-of-array engine. Every key
// and element is a quoted token whose width varies in [1, max_string_width] and whose content is a
// deterministic function of its index. A value is the literal `null` (null inner list, mask #1) at
// `value_null_stride`; an element is the literal `null` (null element, mask #2) at
// `element_null_stride`. At `mismatch_stride` a value is instead a scalar string (a non-array,
// non-null value) to exercise the bad-record nullification path. At `escape_stride` an element
// carries a `\"` escape, which routes the element extraction off the verbatim fast path.
// When `key_len > 0`, keys are exactly `key_len` content characters instead of a hashed width. The
// same code path computes the row size (when `d_chars == nullptr`) and writes the bytes, so the two
// passes cannot disagree.
struct map_of_array_row_fn {
  cudf::size_type keys_per_row;
  cudf::size_type array_len;
  cudf::size_type value_null_stride;    // 0 disables; else value null when index % stride == 0
  cudf::size_type element_null_stride;  // 0 disables; else element null when index % stride == 0
  cudf::size_type mismatch_stride;      // 0 disables; else scalar (non-array) value at this cadence
  cudf::size_type key_len;              // 0 = hashed key width; else exactly this many key chars
  cudf::size_type escape_stride;        // 0 disables; else element carries a \" escape here

  cudf::size_type* d_sizes{};
  char* d_chars{};
  int64_t const* d_offsets{};

  // Elements and scalar mismatch values draw from different content streams than keys so neither
  // mirrors the key it sits next to.
  static constexpr std::uint64_t element_seed_salt = 0x1000003ULL;
  static constexpr std::uint64_t scalar_seed_salt  = 0x2000033ULL;

  __device__ void operator()(cudf::size_type row) const
  {
    char* out         = d_chars ? d_chars + d_offsets[row] : nullptr;
    cudf::size_type n = 0;

    auto emit = [&](char c) {
      if (out) { out[n] = c; }
      ++n;
    };
    auto emit_literal = [&](char const* s) {
      for (; *s != '\0'; ++s) {
        emit(*s);
      }
    };
    // A quoted token seeded deterministically by `seed`. `fixed_width <= 0` selects a hashed width
    // in [1, max_string_width]; otherwise the token has exactly `fixed_width` content characters.
    // `escaped` prepends a `\"` escape, which makes the token classify `string_unescape`.
    auto emit_token = [&](std::uint64_t seed, cudf::size_type fixed_width, bool escaped = false) {
      auto const width = fixed_width > 0
                           ? fixed_width
                           : static_cast<cudf::size_type>(1 + hash_index(seed) % max_string_width);
      emit('"');
      if (escaped) {
        emit('\\');
        emit('"');
      }
      for (cudf::size_type c = 0; c < width; ++c) {
        emit(static_cast<char>('a' + (seed + c) % 26));
      }
      emit('"');
    };

    emit('{');
    for (cudf::size_type k = 0; k < keys_per_row; ++k) {
      if (k > 0) { emit(','); }
      auto const key_index = static_cast<std::uint64_t>(row) * keys_per_row + k;
      emit_token(key_index, key_len);
      emit(':');
      if (value_null_stride != 0 && key_index % value_null_stride == 0) {
        emit_literal("null");
        continue;
      }
      if (mismatch_stride != 0 && key_index % mismatch_stride == 0) {
        emit_token(key_index + scalar_seed_salt, 0);  // scalar value: not an array, not null
        continue;
      }
      emit('[');
      for (cudf::size_type e = 0; e < array_len; ++e) {
        if (e > 0) { emit(','); }
        auto const element_index = key_index * array_len + e;
        if (element_null_stride != 0 && element_index % element_null_stride == 0) {
          emit_literal("null");
        } else {
          auto const escaped = escape_stride != 0 && element_index % escape_stride == 0;
          emit_token(element_index + element_seed_salt, 0, escaped);
        }
      }
      emit(']');
    }
    emit('}');

    if (out == nullptr) { d_sizes[row] = n; }
  }
};

// Generate a strings column where each row is one JSON object mapping `keys_per_row` keys to JSON
// arrays of `array_len` strings, targeting `from_json_to_raw_map_array_values`. Element widths vary
// in [1, max_string_width]; key widths vary likewise unless `key_name_len > 0`, which forces every
// key to exactly that many characters. `element_null_pct` / `value_null_pct` inject literal `null`
// elements (mask #2) / values, i.e. null inner lists (mask #1), at a fixed cadence. `mismatch_pct`
// injects scalar (non-array, non-null) values to exercise the bad-record nullification path.
// `element_escape_pct` injects `\"` escapes into elements, which routes the element extraction from
// the verbatim raw-copy fast path onto the unescape transform. The column is built entirely on the
// GPU, so large row counts stay cheap.
// Tunable inputs for `generate_map_of_array_input` (designated-initializer friendly so callers set
// only the fields they need): each `*_pct` is a fraction in [0,1] mapped to a "1 in stride" cadence
// (0 disables); `key_name_len` <= 0 keeps the default "col" names, > 0 uses keys of exactly that
// many characters.
struct map_of_array_options {
  double element_null_pct   = 0.0;
  double value_null_pct     = 0.0;
  double mismatch_pct       = 0.0;
  int key_name_len          = 0;
  double element_escape_pct = 0.0;
};

std::unique_ptr<cudf::column> generate_map_of_array_input(std::size_t num_rows,
                                                          int keys_per_row,
                                                          int array_len,
                                                          map_of_array_options options = {})
{
  // Convert a fraction in [0,1] to a deterministic "1 in stride" cadence; 0 disables.
  auto const to_stride = [](double pct) {
    return static_cast<cudf::size_type>(pct > 0.0 ? std::max(1, static_cast<int>(1.0 / pct)) : 0);
  };

  map_of_array_row_fn fn{.keys_per_row        = static_cast<cudf::size_type>(keys_per_row),
                         .array_len           = static_cast<cudf::size_type>(array_len),
                         .value_null_stride   = to_stride(options.value_null_pct),
                         .element_null_stride = to_stride(options.element_null_pct),
                         .mismatch_stride     = to_stride(options.mismatch_pct),
                         .key_len             = static_cast<cudf::size_type>(options.key_name_len),
                         .escape_stride       = to_stride(options.element_escape_pct)};

  auto const stream    = cudf::get_default_stream();
  auto const row_count = static_cast<cudf::size_type>(num_rows);

  // Size pass: each row's byte count fits in size_type, so accumulate per-row sizes in size_type.
  rmm::device_uvector<cudf::size_type> sizes(num_rows, stream);
  fn.d_chars = nullptr;
  fn.d_sizes = sizes.data();
  thrust::for_each_n(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                     thrust::counting_iterator<cudf::size_type>{0},
                     row_count,
                     fn);

  // Offsets must be int64: at the largest axis the total byte count exceeds INT32_MAX, so an int32
  // scan would overflow. Scan row_count+1 inputs (the trailing element reads 0) into an int64
  // buffer so the prefix sum accumulates in int64 and the final offset holds the total byte count.
  cuda::device_buffer<int64_t> offsets(
    stream, cudf::get_current_device_resource_ref(), num_rows + 1, cuda::no_init);
  auto const sizes_in = thrust::make_transform_iterator(
    thrust::counting_iterator<cudf::size_type>{0},
    cuda::proclaim_return_type<int64_t>(
      [d_sizes = sizes.data(), row_count] __device__(cudf::size_type i) {
        return i < row_count ? static_cast<int64_t>(d_sizes[i]) : int64_t{0};
      }));
  thrust::exclusive_scan(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                         sizes_in,
                         sizes_in + (num_rows + 1),
                         offsets.begin(),
                         int64_t{0});
  int64_t total_bytes;
  CUDF_CUDA_TRY(cudaMemcpyAsync(
    &total_bytes, offsets.data() + num_rows, sizeof(total_bytes), cudaMemcpyDefault, stream.get()));
  cudf::detail::sync_stream(stream);

  // Char pass: write each row's bytes at d_chars + d_offsets[row].
  cuda::device_buffer<char> chars(
    stream, cudf::get_current_device_resource_ref(), total_bytes, cuda::no_init);
  fn.d_chars   = chars.data();
  fn.d_offsets = offsets.data();
  thrust::for_each_n(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                     thrust::counting_iterator<cudf::size_type>{0},
                     row_count,
                     fn);

  auto offsets_col = std::make_unique<cudf::column>(
    std::move(offsets), cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED), 0);
  return cudf::make_strings_column(row_count,
                                   std::move(offsets_col),
                                   std::move(chars),
                                   0,
                                   cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
}

// Convert a fraction in [0,1] to a deterministic "1 in stride" cadence; 0 disables. Shared shape
// with the lambda inside `generate_map_of_array_input`; kept separate so that function's body
// stays byte-identical.
cudf::size_type percent_to_stride(double pct)
{
  return static_cast<cudf::size_type>(pct > 0.0 ? std::max(1, static_cast<int>(1.0 / pct)) : 0);
}

// Builds one JSON object row `{"<key>":<number>,...}` whose values exercise the number
// canonicalization renderers. The value kind is `kind_base + (key_index % kind_modulus)`:
//   0 plain integer, 1 `007`, 2 `-0`, 3 `-007` (integer strip path),
//   4 plain float, 5 `1.00000`, 6 `1e2` (Java `Double.toString` path),
//   7 `NaN`, 8 `Infinity` (quoted non-numeric path), 9 `null` (SQL NULL value slot),
//   10 `9`-run digits past the parser's digit cap (rejected, bad-record row).
// So (base 0, modulus 4) isolates the int-strip family, (4, 3) the float renderer, (7, 2) the
// non-numeric renderer, (0, 10) the full mix, and (0, 11) adds the reject kind. Numeric kinds
// append a deterministic digit filler so values carry real digit counts; the fixed spellings
// (`-0`, `1e2`, `NaN`, `Infinity`, `null`) ignore it, which keeps their byte size constant. When
// `zero_prefix_pct` fires (a `key_index % 100` cadence), a non-negative numeric kind gains a `0`
// prefix, making the leading-zero tokenizer branch the common case instead of the exception;
// negative spellings (kinds 2, 3) are never prefixed because `0-0` would be invalid JSON, and
// `NaN`/`Infinity`/`null` kinds are never prefixed because `0NaN` would be invalid JSON. The same
// code path computes the row size (when `d_chars == nullptr`) and writes the bytes, so the two
// passes cannot disagree.
struct number_map_row_fn {
  cudf::size_type keys_per_row;
  cudf::size_type kind_base;        // first kind id in the rotation
  cudf::size_type kind_modulus;     // spellings rotate modulo this
  cudf::size_type zero_prefix_pct;  // 0 disables; else non-negative kinds get `0` at this %
  cudf::size_type reject_digits;    // digit run length for the rejected kind

  cudf::size_type* d_sizes{};
  char* d_chars{};
  int64_t const* d_offsets{};

  // Digit content draws from a different stream than the keys so values do not mirror the key
  // they sit next to.
  static constexpr std::uint64_t digit_seed_salt = 0x3000041ULL;

  // Emit a deterministic run of `width` ASCII digits (never a bare `0`, so an appended filler
  // never turns `007` into `0070...` ambiguously -- leading zeros stay the spelling's own).
  __device__ void emit_digits_filler(char* out, cudf::size_type& n, std::uint64_t seed) const
  {
    auto const width = static_cast<cudf::size_type>(1 + hash_index(seed) % 8);
    for (cudf::size_type c = 0; c < width; ++c) {
      if (out) { out[n] = static_cast<char>('1' + (seed + c) % 9); }
      ++n;
    }
  }

  __device__ void operator()(cudf::size_type row) const
  {
    char* out         = d_chars ? d_chars + d_offsets[row] : nullptr;
    cudf::size_type n = 0;

    auto emit = [&](char c) {
      if (out) { out[n] = c; }
      ++n;
    };
    auto emit_literal = [&](char const* s) {
      for (; *s != '\0'; ++s) {
        emit(*s);
      }
    };

    emit('{');
    for (cudf::size_type k = 0; k < keys_per_row; ++k) {
      if (k > 0) { emit(','); }
      auto const key_index = static_cast<std::uint64_t>(row) * keys_per_row + k;
      // Keys are quoted tokens like the device-written generators emit; the writer-backed
      // generators use "col<i>" names, but key shape is irrelevant to the number renderers.
      auto const key_width = static_cast<cudf::size_type>(1 + hash_index(key_index) % 8);
      emit('"');
      for (cudf::size_type c = 0; c < key_width; ++c) {
        emit(static_cast<char>('a' + (key_index + c) % 26));
      }
      emit('"');
      emit(':');

      auto const kind       = kind_base + static_cast<cudf::size_type>(key_index % kind_modulus);
      auto const digit_seed = key_index + digit_seed_salt;
      // Only non-negative spellings can take the extra `0` prefix; a negative kind would emit
      // `0-007` (invalid JSON). Kinds 1 and 3 already carry their own leading zeros.
      bool const zero_prefix = zero_prefix_pct != 0 && key_index % 100 < zero_prefix_pct &&
                               (kind == 0 || kind == 1 || (kind >= 4 && kind <= 6));

      if (kind >= 7 && kind <= 8) {
        // Non-numeric spellings (quoted NaN/Infinity canonical forms on render).
        emit_literal(kind == 7 ? "NaN" : "Infinity");
        continue;
      }
      if (kind == 9) {
        emit_literal("null");
        continue;
      }
      if (kind >= 10) {
        // Past the parser's digit cap: the row nullifies (Spark bad record).
        for (cudf::size_type c = 0; c < reject_digits; ++c) {
          emit('9');
        }
        continue;
      }
      if (zero_prefix) { emit('0'); }
      switch (kind) {
        case 0:
          emit_digits_filler(out, n, digit_seed);  // plain integer
          break;
        case 1:
          emit_literal("007");
          emit_digits_filler(out, n, digit_seed);  // integer with leading zeros
          break;
        case 2: emit_literal("-0"); break;  // negative zero
        case 3:
          emit_literal("-007");
          emit_digits_filler(out, n, digit_seed);  // negative integer with leading zeros
          break;
        case 4:
          emit_literal("1.5");
          emit_digits_filler(out, n, digit_seed);  // plain float
          break;
        case 5:
          emit_literal("1.00000");
          emit_digits_filler(out, n, digit_seed);  // float with trailing zeros
          break;
        default: emit_literal("1e2"); break;  // float in exponent form
      }
    }
    emit('}');

    if (out == nullptr) { d_sizes[row] = n; }
  }
};

// Generate a strings column where each row is one JSON object mapping `keys_per_row` keys to
// number spellings, targeting `from_json_to_raw_map_number_types`. The value kind rotates over
// `[kind_base, kind_base + kind_modulus)`; the mix semantics are in `number_map_row_fn`.
// `leading_zero_pct` makes the `0`-prefixed (tokenizer leading-zero branch) spellings fire on an
// integer percentage (index % 100 < pct); 0 keeps canonical spellings. The `null` SQL-NULL slot
// and the reject kind are part of the kind rotation, so they need no separate axis. The column is
// built entirely on the GPU, so large row counts stay cheap.
struct number_map_options {
  int leading_zero_pct = 0;
};

std::unique_ptr<cudf::column> generate_number_map_input(std::size_t num_rows,
                                                        int keys_per_row,
                                                        int kind_base,
                                                        int kind_modulus,
                                                        number_map_options options = {})
{
  number_map_row_fn fn{.keys_per_row    = static_cast<cudf::size_type>(keys_per_row),
                       .kind_base       = static_cast<cudf::size_type>(kind_base),
                       .kind_modulus    = static_cast<cudf::size_type>(kind_modulus),
                       .zero_prefix_pct = static_cast<cudf::size_type>(options.leading_zero_pct),
                       .reject_digits   = 1100};

  auto const stream    = cudf::get_default_stream();
  auto const row_count = static_cast<cudf::size_type>(num_rows);

  // Size pass: each row's byte count fits in size_type, so accumulate per-row sizes in size_type.
  rmm::device_uvector<cudf::size_type> sizes(num_rows, stream);
  fn.d_chars = nullptr;
  fn.d_sizes = sizes.data();
  thrust::for_each_n(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                     thrust::counting_iterator<cudf::size_type>{0},
                     row_count,
                     fn);

  // Offsets must be int64: at the largest axis the total byte count exceeds INT32_MAX, so an int32
  // scan would overflow. Scan row_count+1 inputs (the trailing element reads 0) into an int64
  // buffer so the prefix sum accumulates in int64 and the final offset holds the total byte count.
  cuda::device_buffer<int64_t> offsets(
    stream, cudf::get_current_device_resource_ref(), num_rows + 1, cuda::no_init);
  auto const sizes_in = thrust::make_transform_iterator(
    thrust::counting_iterator<cudf::size_type>{0},
    cuda::proclaim_return_type<int64_t>(
      [d_sizes = sizes.data(), row_count] __device__(cudf::size_type i) {
        return i < row_count ? static_cast<int64_t>(d_sizes[i]) : int64_t{0};
      }));
  thrust::exclusive_scan(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                         sizes_in,
                         sizes_in + (num_rows + 1),
                         offsets.begin(),
                         int64_t{0});
  int64_t total_bytes;
  CUDF_CUDA_TRY(cudaMemcpyAsync(
    &total_bytes, offsets.data() + num_rows, sizeof(total_bytes), cudaMemcpyDefault, stream.get()));
  cudf::detail::sync_stream(stream);

  // Char pass: write each row's bytes at d_chars + d_offsets[row].
  cuda::device_buffer<char> chars(
    stream, cudf::get_current_device_resource_ref(), total_bytes, cuda::no_init);
  fn.d_chars   = chars.data();
  fn.d_offsets = offsets.data();
  thrust::for_each_n(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                     thrust::counting_iterator<cudf::size_type>{0},
                     row_count,
                     fn);

  auto offsets_col = std::make_unique<cudf::column>(
    std::move(offsets), cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED), 0);
  return cudf::make_strings_column(row_count,
                                   std::move(offsets_col),
                                   std::move(chars),
                                   0,
                                   cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
}

// Builds one JSON object row `{"<key>":<nested>,...}` whose values are nested containers
// exercising `render_nested`. Value shape by `nested_depth`: 0 is a PLAIN STRING value (the
// verbatim control -- the walker never runs); depth d >= 1 nests `d` bracket layers, the leaves
// (inner strings / inner numbers / `null`s at their stride cadences) sit in the innermost array,
// and every layer below the outermost also carries a sibling `{ "a" : "s" }` object with spaces,
// so the compaction (whitespace drop) and the inner-object walk run exactly when the depth axis
// says so. Inner strings carry a `\"` escape at `escape_stride`, routing the nested walk's
// re-escape path; inner numbers rotate `007`/`-0`/`1.5e1` through the canonicalization
// renderers the nested walk invokes. The same code path computes the row size (when `d_chars ==
// nullptr`) and writes the bytes, so the two passes cannot disagree.
struct nested_map_row_fn {
  cudf::size_type keys_per_row;
  cudf::size_type nested_depth;     // 0 = string values; else bracket layers of the value
  cudf::size_type escape_stride;    // 0 disables; else inner string escapes at this cadence
  cudf::size_type null_stride;      // 0 disables; else inner `null` leaves at this cadence
  cudf::size_type number_stride;    // 0 disables; else inner numbers at this cadence
  cudf::size_type inner_array_len;  // inner leaves per innermost array

  cudf::size_type* d_sizes{};
  char* d_chars{};
  int64_t const* d_offsets{};

  // Element content draws from a different stream than the keys so neither mirrors the other.
  static constexpr std::uint64_t element_seed_salt = 0x4000053ULL;

  __device__ void operator()(cudf::size_type row) const
  {
    char* out         = d_chars ? d_chars + d_offsets[row] : nullptr;
    cudf::size_type n = 0;

    auto emit = [&](char c) {
      if (out) { out[n] = c; }
      ++n;
    };
    auto emit_literal = [&](char const* s) {
      for (; *s != '\0'; ++s) {
        emit(*s);
      }
    };
    // A quoted token whose content is deterministic in `seed`; `escaped` inserts a `\"` escape.
    auto emit_token = [&](std::uint64_t seed, bool escaped) {
      auto const width = static_cast<cudf::size_type>(1 + hash_index(seed) % 8);
      emit('"');
      if (escaped) {
        emit('\\');
        emit('"');
      }
      for (cudf::size_type c = 0; c < width; ++c) {
        emit(static_cast<char>('a' + (seed + c) % 26));
      }
      emit('"');
    };
    // Inner number spellings rotate through the three canonicalization classes.
    auto emit_inner_number = [&](std::uint64_t seed) {
      switch (seed % 3) {
        case 0: emit_literal("007"); break;
        case 1: emit_literal("-0"); break;
        default: emit_literal("1.5e1"); break;
      }
    };

    emit('{');
    for (cudf::size_type k = 0; k < keys_per_row; ++k) {
      if (k > 0) { emit(','); }
      auto const key_index = static_cast<std::uint64_t>(row) * keys_per_row + k;
      emit_token(key_index, false);
      emit(':');

      // Depth 0: a plain string value -- the verbatim control cell.
      if (nested_depth == 0) {
        emit_token(key_index + element_seed_salt, false);
        continue;
      }
      // Depth >= 1: `nested_depth` open brackets, the leaves innermost, one close, then a
      // sibling spaced-out inner object per remaining open layer, each closed in turn.
      for (cudf::size_type d = 0; d < nested_depth; ++d) {
        emit('[');
      }
      for (cudf::size_type e = 0; e < inner_array_len; ++e) {
        if (e > 0) { emit(','); }
        auto const element_index = key_index * inner_array_len + e;
        // The two cadences share the stride but on disjoint residues -- null on residue 0, number
        // on the stride's midpoint -- so a fixed-stride element can never be both.
        if (null_stride != 0 && element_index % null_stride == 0) {
          emit_literal("null");
        } else if (number_stride != 0 && element_index % number_stride == number_stride / 2) {
          emit_inner_number(element_index);
        } else {
          auto const escaped = escape_stride != 0 && element_index % escape_stride == 0;
          emit_token(element_index + element_seed_salt, escaped);
        }
      }
      emit(']');
      for (cudf::size_type d = nested_depth; d > 1; --d) {
        emit(',');
        emit_literal("{ \"a\" : \"s\" }");
        emit(']');
      }
    }
    emit('}');

    if (out == nullptr) { d_sizes[row] = n; }
  }
};

// Generate a strings column where each row is one JSON object mapping `keys_per_row` keys to
// nested object/array values, targeting `from_json_to_raw_map_nested_values`. `nested_depth` 0 is
// the plain-string verbatim control; 1-3 select the bracket-layer depth. `escape_pct` sets the
// inner-string `\"` cadence (0 = all inner strings escape-free); inner `null` (10%) and inner
// numbers (10%) run at fixed cadences so every nested walk also carries its scalar sub-renderers.
// The column is built entirely on the GPU, so large row counts stay cheap.
struct nested_map_options {
  double escape_pct = 0.0;
};

std::unique_ptr<cudf::column> generate_nested_map_input(std::size_t num_rows,
                                                        int keys_per_row,
                                                        int nested_depth,
                                                        nested_map_options options = {})
{
  nested_map_row_fn fn{.keys_per_row    = static_cast<cudf::size_type>(keys_per_row),
                       .nested_depth    = static_cast<cudf::size_type>(nested_depth),
                       .escape_stride   = percent_to_stride(options.escape_pct),
                       .null_stride     = percent_to_stride(0.10),
                       .number_stride   = percent_to_stride(0.10),
                       .inner_array_len = 3};

  auto const stream    = cudf::get_default_stream();
  auto const row_count = static_cast<cudf::size_type>(num_rows);

  // Size pass: each row's byte count fits in size_type, so accumulate per-row sizes in size_type.
  rmm::device_uvector<cudf::size_type> sizes(num_rows, stream);
  fn.d_chars = nullptr;
  fn.d_sizes = sizes.data();
  thrust::for_each_n(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                     thrust::counting_iterator<cudf::size_type>{0},
                     row_count,
                     fn);

  // Offsets must be int64: at the largest axis the total byte count exceeds INT32_MAX, so an int32
  // scan would overflow. Scan row_count+1 inputs (the trailing element reads 0) into an int64
  // buffer so the prefix sum accumulates in int64 and the final offset holds the total byte count.
  cuda::device_buffer<int64_t> offsets(
    stream, cudf::get_current_device_resource_ref(), num_rows + 1, cuda::no_init);
  auto const sizes_in = thrust::make_transform_iterator(
    thrust::counting_iterator<cudf::size_type>{0},
    cuda::proclaim_return_type<int64_t>(
      [d_sizes = sizes.data(), row_count] __device__(cudf::size_type i) {
        return i < row_count ? static_cast<int64_t>(d_sizes[i]) : int64_t{0};
      }));
  thrust::exclusive_scan(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                         sizes_in,
                         sizes_in + (num_rows + 1),
                         offsets.begin(),
                         int64_t{0});
  int64_t total_bytes;
  CUDF_CUDA_TRY(cudaMemcpyAsync(
    &total_bytes, offsets.data() + num_rows, sizeof(total_bytes), cudaMemcpyDefault, stream.get()));
  cudf::detail::sync_stream(stream);

  // Char pass: write each row's bytes at d_chars + d_offsets[row].
  cuda::device_buffer<char> chars(
    stream, cudf::get_current_device_resource_ref(), total_bytes, cuda::no_init);
  fn.d_chars   = chars.data();
  fn.d_offsets = offsets.data();
  thrust::for_each_n(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                     thrust::counting_iterator<cudf::size_type>{0},
                     row_count,
                     fn);

  auto offsets_col = std::make_unique<cudf::column>(
    std::move(offsets), cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED), 0);
  return cudf::make_strings_column(row_count,
                                   std::move(offsets_col),
                                   std::move(chars),
                                   0,
                                   cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
}

}  // namespace

// Map engine: token-walk parser producing the LIST<STRUCT<STRING,STRING>> raw-map output.
void BM_from_json_to_raw_map(nvbench::state& state)
{
  auto const size_bytes  = static_cast<std::size_t>(state.get_int64("size_bytes"));
  auto const num_keys    = static_cast<int>(state.get_int64("num_keys"));
  auto const escape_free = state.get_int64("escape_free") != 0;

  auto const json_strings = generate_input(
    size_bytes, make_all_string_column_types(num_keys), {.escape_free = escape_free});

  state.set_cuda_stream(nvbench::make_cuda_stream_view(cudf::get_default_stream().get()));
  state.add_global_memory_reads<nvbench::int8_t>(input_char_bytes(json_strings->view()));
  state.exec(nvbench::exec_tag::sync, [&](nvbench::launch&) {
    [[maybe_unused]] auto const output = spark_rapids_jni::from_json_to_raw_map(
      cudf::strings_column_view{json_strings->view()}, benchmark_parse_options());
  });
}

// Scenario: raw_map vs string value width.
void BM_from_json_to_raw_map_value_width(nvbench::state& state)
{
  constexpr std::size_t size_bytes = 10'000'000;
  constexpr int num_keys           = 8;
  auto const value_width           = static_cast<int>(state.get_int64("value_width"));

  auto const json_strings = generate_input(
    size_bytes, make_all_string_column_types(num_keys), {.value_width = value_width});

  state.set_cuda_stream(nvbench::make_cuda_stream_view(cudf::get_default_stream().get()));
  state.add_global_memory_reads<nvbench::int8_t>(input_char_bytes(json_strings->view()));
  state.exec(nvbench::exec_tag::sync, [&](nvbench::launch&) {
    [[maybe_unused]] auto const output = spark_rapids_jni::from_json_to_raw_map(
      cudf::strings_column_view{json_strings->view()}, benchmark_parse_options());
  });
}

// Scenario: raw_map vs null density.
void BM_from_json_to_raw_map_null_density(nvbench::state& state)
{
  constexpr std::size_t size_bytes = 10'000'000;
  constexpr int num_keys           = 8;
  auto const null_pct              = state.get_float64("null_pct");

  auto const json_strings =
    generate_input(size_bytes, make_all_string_column_types(num_keys), {.null_pct = null_pct});

  state.set_cuda_stream(nvbench::make_cuda_stream_view(cudf::get_default_stream().get()));
  state.add_global_memory_reads<nvbench::int8_t>(input_char_bytes(json_strings->view()));
  state.exec(nvbench::exec_tag::sync, [&](nvbench::launch&) {
    [[maybe_unused]] auto const output = spark_rapids_jni::from_json_to_raw_map(
      cudf::strings_column_view{json_strings->view()}, benchmark_parse_options());
  });
}

// Scenario: raw_map at sub-megabyte input sizes (fixed-overhead / launch-bound behavior).
void BM_from_json_to_raw_map_micro_size(nvbench::state& state)
{
  auto const size_bytes  = static_cast<std::size_t>(state.get_int64("size_bytes"));
  constexpr int num_keys = 8;

  auto const json_strings = generate_input(size_bytes, make_all_string_column_types(num_keys));

  state.set_cuda_stream(nvbench::make_cuda_stream_view(cudf::get_default_stream().get()));
  state.add_global_memory_reads<nvbench::int8_t>(input_char_bytes(json_strings->view()));
  state.exec(nvbench::exec_tag::sync, [&](nvbench::launch&) {
    [[maybe_unused]] auto const output = spark_rapids_jni::from_json_to_raw_map(
      cudf::strings_column_view{json_strings->view()}, benchmark_parse_options());
  });
}

// Scenario: raw_map across row shapes at roughly constant total bytes.
void BM_from_json_to_raw_map_row_shape(nvbench::state& state)
{
  constexpr int num_keys = 8;

  // Each shape maps to one (value_width, row_count) pair; build the options in one shot via an
  // immediately-invoked lambda so the two values can't drift apart.
  auto const options = [shape = state.get_string("shape")]() -> input_options {
    if (shape == "few_wide") { return {.value_width = 2'000, .row_count = 2'000}; }
    if (shape == "balanced") { return {.value_width = 100, .row_count = 40'000}; }
    if (shape == "many_narrow") { return {.value_width = 1, .row_count = 4'000'000}; }
    CUDF_FAIL("Unknown shape: " + shape);
  }();

  auto const json_strings =
    generate_input(/*size_bytes=*/0, make_all_string_column_types(num_keys), options);

  state.set_cuda_stream(nvbench::make_cuda_stream_view(cudf::get_default_stream().get()));
  state.add_global_memory_reads<nvbench::int8_t>(input_char_bytes(json_strings->view()));
  state.exec(nvbench::exec_tag::sync, [&](nvbench::launch&) {
    [[maybe_unused]] auto const output = spark_rapids_jni::from_json_to_raw_map(
      cudf::strings_column_view{json_strings->view()}, benchmark_parse_options());
  });
}

// Scenario: raw_map vs key-name length.
void BM_from_json_to_raw_map_key_name_len(nvbench::state& state)
{
  constexpr std::size_t size_bytes = 10'000'000;
  constexpr int num_keys           = 8;
  auto const key_name_len          = static_cast<int>(state.get_int64("key_name_len"));

  auto const json_strings = generate_input(
    size_bytes, make_all_string_column_types(num_keys), {.key_name_len = key_name_len});

  state.set_cuda_stream(nvbench::make_cuda_stream_view(cudf::get_default_stream().get()));
  state.add_global_memory_reads<nvbench::int8_t>(input_char_bytes(json_strings->view()));
  state.exec(nvbench::exec_tag::sync, [&](nvbench::launch&) {
    [[maybe_unused]] auto const output = spark_rapids_jni::from_json_to_raw_map(
      cudf::strings_column_view{json_strings->view()}, benchmark_parse_options());
  });
}

// Map-of-array engine: parses MapType[String, Array[String]] JSON into the
// LIST<STRUCT<STRING, LIST<STRING>>> raw-map-of-array output.

// HEADLINE: map-of-array vs array length and row count.
void BM_from_json_to_raw_map_array_values(nvbench::state& state)
{
  auto const array_len       = static_cast<int>(state.get_int64("array_len"));
  auto const num_rows        = static_cast<std::size_t>(state.get_int64("num_rows"));
  constexpr int keys_per_row = 5;

  auto const json_strings = generate_map_of_array_input(
    num_rows,
    keys_per_row,
    array_len,
    {.element_escape_pct = static_cast<double>(state.get_int64("element_escape_pct")) / 100.0});

  state.set_cuda_stream(nvbench::make_cuda_stream_view(cudf::get_default_stream().get()));
  state.add_global_memory_reads<nvbench::int8_t>(input_char_bytes(json_strings->view()));
  state.exec(nvbench::exec_tag::sync, [&](nvbench::launch&) {
    [[maybe_unused]] auto const output = spark_rapids_jni::from_json_to_raw_map_array_values(
      cudf::strings_column_view{json_strings->view()}, benchmark_parse_options());
  });
}

// Scenario: map-of-array vs null density. Two independent axes drive the value-null (null inner
// list, mask #1) and element-null (mask #2) cadences separately, so dense/sparse combinations of
// each mask are profiled in isolation. Axis values are percentages; 0 disables that mask.
void BM_from_json_to_raw_map_array_values_null_density(nvbench::state& state)
{
  constexpr std::size_t num_rows = 1'000'000;
  constexpr int array_len        = 3;
  constexpr int keys_per_row     = 5;

  auto const json_strings = generate_map_of_array_input(
    num_rows,
    keys_per_row,
    array_len,
    {.element_null_pct = static_cast<double>(state.get_int64("element_null_pct")) / 100.0,
     .value_null_pct   = static_cast<double>(state.get_int64("value_null_pct")) / 100.0});

  state.set_cuda_stream(nvbench::make_cuda_stream_view(cudf::get_default_stream().get()));
  state.add_global_memory_reads<nvbench::int8_t>(input_char_bytes(json_strings->view()));
  state.exec(nvbench::exec_tag::sync, [&](nvbench::launch&) {
    [[maybe_unused]] auto const output = spark_rapids_jni::from_json_to_raw_map_array_values(
      cudf::strings_column_view{json_strings->view()}, benchmark_parse_options());
  });
}

// Scenario: map-of-array vs keys (map entries) per row.
void BM_from_json_to_raw_map_array_values_keys_per_row(nvbench::state& state)
{
  auto const keys_per_row        = static_cast<int>(state.get_int64("keys_per_row"));
  constexpr std::size_t num_rows = 1'000'000;
  constexpr int array_len        = 3;

  auto const json_strings = generate_map_of_array_input(num_rows, keys_per_row, array_len);

  state.set_cuda_stream(nvbench::make_cuda_stream_view(cudf::get_default_stream().get()));
  state.add_global_memory_reads<nvbench::int8_t>(input_char_bytes(json_strings->view()));
  state.exec(nvbench::exec_tag::sync, [&](nvbench::launch&) {
    [[maybe_unused]] auto const output = spark_rapids_jni::from_json_to_raw_map_array_values(
      cudf::strings_column_view{json_strings->view()}, benchmark_parse_options());
  });
}

// Scenario: map-of-array vs key-name length (mirrors the scalar-path key_name_len sweep).
void BM_from_json_to_raw_map_array_values_key_name_len(nvbench::state& state)
{
  constexpr std::size_t num_rows = 1'000'000;
  constexpr int array_len        = 3;
  constexpr int keys_per_row     = 5;

  auto const json_strings = generate_map_of_array_input(
    num_rows,
    keys_per_row,
    array_len,
    {.key_name_len = static_cast<int>(state.get_int64("key_name_len"))});

  state.set_cuda_stream(nvbench::make_cuda_stream_view(cudf::get_default_stream().get()));
  state.add_global_memory_reads<nvbench::int8_t>(input_char_bytes(json_strings->view()));
  state.exec(nvbench::exec_tag::sync, [&](nvbench::launch&) {
    [[maybe_unused]] auto const output = spark_rapids_jni::from_json_to_raw_map_array_values(
      cudf::strings_column_view{json_strings->view()}, benchmark_parse_options());
  });
}

// Scenario: map-of-array vs type-mismatch density. Injecting scalar (non-array, non-null) values
// exercises the bad-record path: a hard value type mismatch nullifies the whole row and triggers
// the purge_nonempty_nulls scan, which the all-valid benchmarks never reach. Axis values are
// percentages of mismatched values.
void BM_from_json_to_raw_map_array_values_type_mismatch(nvbench::state& state)
{
  constexpr std::size_t num_rows = 1'000'000;
  constexpr int array_len        = 3;
  constexpr int keys_per_row     = 5;

  auto const json_strings = generate_map_of_array_input(
    num_rows,
    keys_per_row,
    array_len,
    {.mismatch_pct = static_cast<double>(state.get_int64("mismatch_pct")) / 100.0});

  state.set_cuda_stream(nvbench::make_cuda_stream_view(cudf::get_default_stream().get()));
  state.add_global_memory_reads<nvbench::int8_t>(input_char_bytes(json_strings->view()));
  state.exec(nvbench::exec_tag::sync, [&](nvbench::launch&) {
    [[maybe_unused]] auto const output = spark_rapids_jni::from_json_to_raw_map_array_values(
      cudf::strings_column_view{json_strings->view()}, benchmark_parse_options());
  });
}

// Map engine: parses MapType[String, String] JSON whose numeric values exercise the number
// canonicalization renderers into the LIST<STRUCT<STRING,STRING>> raw-map output.

// HEADLINE: raw_map number canonicalization vs spelling mix and row count.
// `value_mix` selects the value-kind rotation over `[kind_base, kind_base + kind_modulus)`:
// `int_strip` isolates the integer-strip family (`123`/`007`/`-0`/`-007`), `float_norm` the
// float renderer (`1.5`/`1.00000`/`1e2`), `nonnumeric` the quoted NaN/Infinity renderer, `full`
// the whole canonicalization mix plus a verbatim control (and the `null` SQL-NULL slot).
// `leading_zero_pct` is an integer percentage: the `0`-prefixed spellings fire on (key_index %
// 100) < pct, so 90 means exactly 90% (a stride formulation cannot represent any fraction in
// (0.50, 1.0)); 0 keeps every spelling it does not affect. 5 keys per row mirrors the array-path
// headline shape.
void BM_from_json_to_raw_map_number_types(nvbench::state& state)
{
  auto const mix       = state.get_string("value_mix");
  auto const kind_pair = [&]() -> std::pair<int, int> {
    if (mix == "int_strip") { return {0, 4}; }
    if (mix == "float_norm") { return {4, 3}; }
    if (mix == "nonnumeric") { return {7, 2}; }
    if (mix == "full") { return {0, 10}; }
    CUDF_FAIL("Unknown value_mix: " + mix);
  }();
  auto const leading_zero_pct = static_cast<int>(state.get_int64("leading_zero_pct"));
  auto const num_rows         = static_cast<std::size_t>(state.get_int64("num_rows"));
  constexpr int keys_per_row  = 5;

  auto const json_strings = generate_number_map_input(num_rows,
                                                      keys_per_row,
                                                      kind_pair.first,
                                                      kind_pair.second,
                                                      {.leading_zero_pct = leading_zero_pct});

  state.set_cuda_stream(nvbench::make_cuda_stream_view(cudf::get_default_stream().get()));
  state.add_global_memory_reads<nvbench::int8_t>(input_char_bytes(json_strings->view()));
  state.exec(nvbench::exec_tag::sync, [&](nvbench::launch&) {
    [[maybe_unused]] auto const output = spark_rapids_jni::from_json_to_raw_map(
      cudf::strings_column_view{json_strings->view()}, benchmark_parse_options());
  });
}

// Scenario: raw_map number canonicalization vs digit-cap reject density. Only the mix differs
// from the headline benchmark: (0, 11) carries the kind-10 reject spelling (1100 digits, past the
// parser's cap), so one value in 11 rejects per key and `keys_per_row` scales how many rejected
// rows a grid cell carries. The nullify+purge path runs on every contaminated row; the other
// ten kinds rotate through the non-canonical spellings (`007`, `-0`, floats, `NaN`/`Infinity`,
// `null`), so this cell also exercises rendering under contamination rather than a canonical
// control.
void BM_from_json_to_raw_map_number_types_reject_density(nvbench::state& state)
{
  auto const keys_per_row        = static_cast<int>(state.get_int64("keys_per_row"));
  constexpr std::size_t num_rows = 1'000'000;

  auto const json_strings = generate_number_map_input(num_rows, keys_per_row, 0, 11);

  state.set_cuda_stream(nvbench::make_cuda_stream_view(cudf::get_default_stream().get()));
  state.add_global_memory_reads<nvbench::int8_t>(input_char_bytes(json_strings->view()));
  state.exec(nvbench::exec_tag::sync, [&](nvbench::launch&) {
    [[maybe_unused]] auto const output = spark_rapids_jni::from_json_to_raw_map(
      cudf::strings_column_view{json_strings->view()}, benchmark_parse_options());
  });
}

// Map engine: parses MapType[String, String] JSON whose values are nested objects/arrays
// exercising the compact nested re-serialization into the LIST<STRUCT<STRING,STRING>> raw-map
// output.

// HEADLINE: raw_map nested re-serialization vs depth and inner escape density.
// `nested_depth` is the value shape: 0 is a plain string value, always verbatim -- the control
// cell where `render_nested` never runs -- and 1-3 nest that many bracket layers, growing the
// re-serialized token walk. Inner strings carry a `\"` escape at the `inner_escape_pct` cadence,
// routing the nested walk's re-escape path on; 0 keeps every inner string escape-free. Inner
// `null` (10%) and inner numbers (10%, `007`/`-0`/`1.5e1`) run at fixed cadences so every nested
// walk also carries its scalar sub-renderers. 5 keys per row mirrors the other headline shapes.
void BM_from_json_to_raw_map_nested_values(nvbench::state& state)
{
  auto const nested_depth     = static_cast<int>(state.get_int64("nested_depth"));
  auto const inner_escape_pct = static_cast<double>(state.get_int64("inner_escape_pct")) / 100.0;
  auto const num_rows         = static_cast<std::size_t>(state.get_int64("num_rows"));
  constexpr int keys_per_row  = 5;

  auto const json_strings = generate_nested_map_input(
    num_rows, keys_per_row, nested_depth, {.escape_pct = inner_escape_pct});

  state.set_cuda_stream(nvbench::make_cuda_stream_view(cudf::get_default_stream().get()));
  state.add_global_memory_reads<nvbench::int8_t>(input_char_bytes(json_strings->view()));
  state.exec(nvbench::exec_tag::sync, [&](nvbench::launch&) {
    [[maybe_unused]] auto const output = spark_rapids_jni::from_json_to_raw_map(
      cudf::strings_column_view{json_strings->view()}, benchmark_parse_options());
  });
}

// Scenario: raw_map nested re-serialization vs keys per row. Fixed at depth 2 with escape-free
// inner strings (the steady-state nested shape); keys per row scales how many nested walks each
// row carries. Not a tuning target; characterization only.
void BM_from_json_to_raw_map_nested_values_keys_per_row(nvbench::state& state)
{
  auto const keys_per_row        = static_cast<int>(state.get_int64("keys_per_row"));
  constexpr std::size_t num_rows = 1'000'000;
  constexpr int nested_depth     = 2;

  auto const json_strings = generate_nested_map_input(num_rows, keys_per_row, nested_depth);

  state.set_cuda_stream(nvbench::make_cuda_stream_view(cudf::get_default_stream().get()));
  state.add_global_memory_reads<nvbench::int8_t>(input_char_bytes(json_strings->view()));
  state.exec(nvbench::exec_tag::sync, [&](nvbench::launch&) {
    [[maybe_unused]] auto const output = spark_rapids_jni::from_json_to_raw_map(
      cudf::strings_column_view{json_strings->view()}, benchmark_parse_options());
  });
}

// ============================================================================================
// Benchmark roles.
//   PERF-OPTIMIZATION TARGETS -- profile/tune the labeled benchmarks against the engine paths
//   they isolate: the MAP<STRING,STRING> render paths (number canonicalization, digit-cap
//   reject, nested re-serialization) and the array-path kernel (throughput, null-mask
//   construction, row nullification + purge_nonempty_nulls).
//   Every benchmark WITHOUT a [PERF-OPTIMIZATION TARGET] tag is VERIFICATION ONLY -- run to
//   catch regressions / characterize behavior, never as a tuning target.
//
// Verification -- MAP<STRING,STRING> path: regression-guards the shared token-tree prelude so the
// existing from_json_to_raw_map kernel is not slowed by the code now shared with the array path.
// ============================================================================================
// `escape_free` selects the value-rendering path: 0 keeps the random values, which the JSON writer
// always escapes somewhere in the column, so the value extraction takes the unescape transform; 1
// folds those characters away so it takes the verbatim raw-copy fast path. Presence, not density,
// is the meaningful axis -- the gate is column-global, so any escape at all opens it.
NVBENCH_BENCH(BM_from_json_to_raw_map)
  .set_name("from_json_to_raw_map")
  .add_int64_axis("size_bytes", {1'000'000, 10'000'000, 100'000'000})
  .add_int64_axis("num_keys", {1, 8, 32, 64})
  .add_int64_axis("escape_free", {0, 1});

NVBENCH_BENCH(BM_from_json_to_raw_map_value_width)
  .set_name("from_json_to_raw_map_value_width")
  .add_int64_axis("value_width", {1, 10, 100, 1'000});

NVBENCH_BENCH(BM_from_json_to_raw_map_null_density)
  .set_name("from_json_to_raw_map_null_density")
  .add_float64_axis("null_pct", {0.0, 0.1, 0.5, 0.9});

NVBENCH_BENCH(BM_from_json_to_raw_map_micro_size)
  .set_name("from_json_to_raw_map_micro_size")
  .add_int64_axis("size_bytes", {1'000, 10'000, 100'000, 1'000'000});

NVBENCH_BENCH(BM_from_json_to_raw_map_row_shape)
  .set_name("from_json_to_raw_map_row_shape")
  .add_string_axis("shape", {"few_wide", "balanced", "many_narrow"});

NVBENCH_BENCH(BM_from_json_to_raw_map_key_name_len)
  .set_name("from_json_to_raw_map_key_name_len")
  .add_int64_axis("key_name_len", {3, 16, 64});

// [PERF-OPTIMIZATION TARGET] Canonical array-path throughput -- the primary tuning benchmark.
// num_rows tops out at 1M: the value-strings output holds num_rows * keys_per_row(5) * array_len
// strings, which must fit cudf's 2^31 column-size limit. At 10M rows the array_len 3 and 10 cells
// overflow it, so 1M is the largest count that keeps every array_len cell in range.
// `element_escape_pct` sweeps the element rendering path: 0 keeps every element on the verbatim
// raw-copy fast path, 1 is the worst case for the gate (the whole column pays the transform
// dispatch to unescape almost nothing), and 50 measures the unescape renderer under load. Keys
// carry no escape at any setting, so this isolates the element gate from the key gate.
NVBENCH_BENCH(BM_from_json_to_raw_map_array_values)
  .set_name("from_json_to_raw_map_array_values")
  .add_int64_axis("array_len", {1, 3, 10})
  .add_int64_axis("num_rows", {100'000, 1'000'000})
  .add_int64_axis("element_escape_pct", {0, 1, 50});

// [PERF-OPTIMIZATION TARGET] Null-mask construction (value/element validity) -- tune against this.
NVBENCH_BENCH(BM_from_json_to_raw_map_array_values_null_density)
  .set_name("from_json_to_raw_map_array_values_null_density")
  .add_int64_axis("value_null_pct", {0, 10, 50})
  .add_int64_axis("element_null_pct", {0, 10, 50});

// Verification -- array-path characterization (key count / key length sensitivity). Not a tuning
// target; run to confirm no behavioral regression across these axes.
NVBENCH_BENCH(BM_from_json_to_raw_map_array_values_keys_per_row)
  .set_name("from_json_to_raw_map_array_values_keys_per_row")
  .add_int64_axis("keys_per_row", {2, 5, 10});

NVBENCH_BENCH(BM_from_json_to_raw_map_array_values_key_name_len)
  .set_name("from_json_to_raw_map_array_values_key_name_len")
  .add_int64_axis("key_name_len", {4, 16, 64});

// [PERF-OPTIMIZATION TARGET] Row nullification + purge_nonempty_nulls -- tune against this.
NVBENCH_BENCH(BM_from_json_to_raw_map_array_values_type_mismatch)
  .set_name("from_json_to_raw_map_array_values_type_mismatch")
  .add_int64_axis("mismatch_pct", {0, 10, 50});

// [PERF-OPTIMIZATION TARGET] Number canonicalization renderers (int strip, float re-render,
// non-numeric quoting) -- tune against the `value_mix` cell where the target renderer dominates.
// `full` keeps a verbatim control kind (plain integers, kind 0) alongside the re-render kinds;
// the reject kind never fires in any cell here (its id 10 sits outside every rotation).
NVBENCH_BENCH(BM_from_json_to_raw_map_number_types)
  .set_name("from_json_to_raw_map_number_types")
  .add_string_axis("value_mix", {"int_strip", "float_norm", "nonnumeric", "full"})
  .add_int64_axis("leading_zero_pct", {0, 90})
  .add_int64_axis("num_rows", {100'000, 1'000'000});

// [PERF-OPTIMIZATION TARGET] Digit-cap reject (bad-record nullification) density on the numeric
// path -- keys per row scales the per-row reject share (1/11 of values reject per key).
NVBENCH_BENCH(BM_from_json_to_raw_map_number_types_reject_density)
  .set_name("from_json_to_raw_map_number_types_reject_density")
  .add_int64_axis("keys_per_row", {2, 5, 10});

// [PERF-OPTIMIZATION TARGET] Nested re-serialization (render_nested token walk, inner
// re-escape, inner scalar re-render) -- tune against the depth cells; `nested_depth` 0 is the
// always-verbatim control where the walker never runs.
NVBENCH_BENCH(BM_from_json_to_raw_map_nested_values)
  .set_name("from_json_to_raw_map_nested_values")
  .add_int64_axis("nested_depth", {0, 1, 2, 3})
  .add_int64_axis("inner_escape_pct", {0, 50})
  .add_int64_axis("num_rows", {100'000, 1'000'000});

// Verification -- map-path nested characterization (key count sensitivity; no key-length axis
// here). Not a tuning target; run to confirm no behavioral regression across these axes.
NVBENCH_BENCH(BM_from_json_to_raw_map_nested_values_keys_per_row)
  .set_name("from_json_to_raw_map_nested_values_keys_per_row")
  .add_int64_axis("keys_per_row", {2, 5, 10});
