/*
 * Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "cuda_memcpy.hpp"
#include "definitions.hpp"
#include "get_json_object_detail.hpp"
#include "json_parser.cuh"
#include "nvtx_ranges.hpp"

#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/string_view.cuh>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/strings/utilities.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/pinned_memory.hpp>
#include <cudf/utilities/span.hpp>

#include <rmm/cuda_stream_pool.hpp>
#include <rmm/device_uvector.hpp>

#include <cub/block/block_reduce.cuh>
#include <cub/device/device_memcpy.cuh>
#include <cub/device/device_scan.cuh>
#include <cuda/atomic>
#include <cuda/buffer>
#include <cuda/cmath>
#include <cuda/functional>
#include <cuda/hierarchy>
#include <cuda/iterator>
#include <cuda/memory_resource>
#include <cuda/std/algorithm>
#include <cuda/std/execution>
#include <cuda/std/functional>
#include <cuda/std/tuple>
#include <cuda/std/type_traits>
#include <cuda/std/utility>
#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <cudf_spark/get_json_object.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

namespace cudf_spark_jni {

void initialize_identifier_part_table(std::span<int8_t const> values, cuda::stream_ref stream)
{
  JNI_EXPECTS(values.size() == identifier_part_table_size,
              "Expected one identifier-part value for each UTF-16 code unit.");

  // Pack one bit per code unit on the host, mirroring the decimal digit table's packing.
  std::array<uint8_t, identifier_part_table_bytes> packed{};
  for (unsigned int code_unit = 0; code_unit < identifier_part_table_size; ++code_unit) {
    if (values[code_unit] != 0) {
      packed[code_unit >> 3] |= static_cast<uint8_t>(1u << (code_unit & 7));
    }
  }
  JNI_CUDA_TRY(cudaMemcpyToSymbolAsync(
    identifier_part_bits_device, packed.data(), packed.size(), 0, cudaMemcpyDefault, stream.get()));
  // Finish the upload before a parse on another stream can use the table.
  JNI_CUDA_TRY(cudaStreamSynchronize(stream.get()));
}

std::array<uint8_t, identifier_part_table_bytes> default_identifier_part_bits()
{
  std::array<uint8_t, identifier_part_table_bytes> bits{};
  JNI_CUDA_TRY(cudaMemcpyFromSymbol(
    bits.data(), identifier_part_bits_device, identifier_part_table_bytes, 0, cudaMemcpyDefault));
  return bits;
}

void set_identifier_part_bits_for_test(std::span<uint8_t const> values, cuda::stream_ref stream)
{
  JNI_EXPECTS(values.size() == identifier_part_table_bytes,
              "Expected one byte per eight UTF-16 code units.");
  JNI_CUDA_TRY(cudaMemcpyToSymbolAsync(
    identifier_part_bits_device, values.data(), values.size(), 0, cudaMemcpyDefault, stream.get()));
  JNI_CUDA_TRY(cudaStreamSynchronize(stream.get()));
}

inline constexpr std::size_t warp_size = 32;

namespace detail {

__device__ inline void set_device_flag(int8_t* flag)
{
  cuda::atomic_ref<int8_t, cuda::thread_scope_device> ref(*flag);
  ref.store(1, cuda::memory_order_relaxed);
}

// Mirrors Spark's WriteStyle: RAW writes the bare decoded leaf (the writeRaw
// branch), QUOTED buffers it through the escaping writer, FLATTEN unwraps one
// array level. A raw string leaf that cannot survive writeRaw (a lone
// surrogate) nulls the row instead of emitting it. Case 6 buffers each match
// through a StringWriter-like child block and re-emits it with writeRawValue:
// bit 2 (QUOTED_RAW / FLATTEN_RAW) carries that StringWriter scope in the same
// byte so escape_style::RAW keeps valid surrogate pairs as raw UTF-8 and rejects
// lone surrogates without a separate stack-frame flag. Case 6 always leaves RAW,
// so RAW never sets bit 2.
enum class write_style : int8_t {
  RAW         = 0,
  QUOTED      = 1,
  FLATTEN     = 2,
  QUOTED_RAW  = 5,
  FLATTEN_RAW = 6
};

static constexpr int8_t k_write_style_raw_bit = 4;
static_assert((static_cast<int8_t>(write_style::RAW) & (1 | 2 | k_write_style_raw_bit)) == 0);
static_assert(static_cast<int8_t>(write_style::QUOTED_RAW) ==
              (static_cast<int8_t>(write_style::QUOTED) | k_write_style_raw_bit));
static_assert(static_cast<int8_t>(write_style::FLATTEN_RAW) ==
              (static_cast<int8_t>(write_style::FLATTEN) | k_write_style_raw_bit));

__device__ __forceinline__ bool is_raw_buffered(write_style s)
{
  return (static_cast<int8_t>(s) & k_write_style_raw_bit) != 0;
}

__device__ __forceinline__ bool is_quoted_style(write_style s)
{
  return (static_cast<int8_t>(s) & 1) != 0;
}

__device__ __forceinline__ bool is_flatten_style(write_style s)
{
  return (static_cast<int8_t>(s) & 2) != 0;
}

__device__ __forceinline__ write_style with_base_style(write_style base, write_style inherited)
{
  return static_cast<write_style>(static_cast<int8_t>(base) |
                                  (static_cast<int8_t>(inherited) & k_write_style_raw_bit));
}

struct path_instruction {
  __host__ __device__ inline path_instruction(path_instruction_type _type) : type(_type) {}

  cudf::string_view name;  // used when type is named type
  int index{-1};           // used when type is index
  path_instruction_type type;
};

// Objects are copied whole; arrays and root-level values need separators.
class json_generator {
 public:
  // Trivial default constructor keeps context stack frames uninitialized until pushed, avoiding
  // per-row local-memory stores across unused slots.
  __device__ json_generator() = default;
  __device__ explicit json_generator(int _offset)
    : offset(_offset), output_len(0), array_depth(0), is_curr_array_empty(true)
  {
  }

  // The child writes after this generator in the shared output buffer.
  __device__ json_generator new_child_generator() const
  {
    return json_generator(offset + output_len);
  }

  __device__ void write_start_array(char* out_begin)
  {
    try_write_separator(out_begin);
    // Starting an array after `[[1,2,3]` yields `[[1,2,3],[`.

    out_begin[offset + output_len] = '[';
    output_len++;
    array_depth++;
    is_curr_array_empty = true;
  }

  __device__ void write_end_array(char* out_begin)
  {
    out_begin[offset + output_len] = ']';
    output_len++;
    array_depth--;
    is_curr_array_empty = false;
  }

  // Delay outer brackets until the wildcard match count is known.
  __device__ void write_first_start_array_without_output()
  {
    array_depth++;
    is_curr_array_empty = true;
  }

  // True when a value follows another at the same level: inside a non-empty array, or at the
  // root once a value has been written.
  __device__ inline bool need_separator() const
  {
    return array_depth > 0 ? !is_curr_array_empty : output_len > 0;
  }

  // Jackson separates array items with a comma and root-level values with a single space. Both
  // are one byte, so sizing is the same either way.
  __device__ inline char separator_char() const { return array_depth > 0 ? ',' : ' '; }

  __device__ void try_write_separator(char* out_begin)
  {
    if (need_separator()) {
      out_begin[offset + output_len] = separator_char();
      output_len++;
    }
  }

  // Both parser variants validate children through the matching close. When AllowRaw is true and
  // raw_mode is set (Case 6's StringWriter scope), a lone-surrogate string fails on the cold
  // escape tail of write_string_quoted_checked and reports every byte already written in copy_len
  // so retry sizing covers the exact write extent. Marked __noinline__ so shrinking its body does
  // not inline it into evaluate_path under the 64-register cap.
  template <bool AllowRaw = false>
  __device__ __noinline__ bool copy_current_structure(json_parser& parser,
                                                      char* out_begin,
                                                      bool raw_mode = false)
  {
    try_write_separator(out_begin);

    if (array_depth > 0) { is_curr_array_empty = false; }

    auto [b, copy_len] =
      parser.copy_current_structure<AllowRaw>(out_begin + offset + output_len, raw_mode);
    output_len += copy_len;
    return b;
  }

  // String escapes must be decoded into output rather than exposed as a source span. A string
  // whose escapes decode to an unpaired surrogate cannot be written raw: Jackson's writeRaw
  // throws "split surrogate" and Spark maps the whole row to null. Pure-ASCII strings copy in
  // one pass via write_string_raw_checked; strings with escapes or non-ASCII bytes check for a
  // lone surrogate before any expanding decode so a null row leaves output_len at zero.
  __device__ bool write_raw(json_parser& parser, char* out_begin)
  {
    char_range_reader reader(parser.current_range());
    auto const [ok, copied] =
      json_parser::write_string_raw_checked(reader, out_begin + offset + output_len);
    if (!ok) { return false; }
    // A raw leaf closes out an array element like any other write, even though its own write
    // adds no separator at a root leaf.
    if (array_depth > 0) { is_curr_array_empty = false; }
    output_len += copied;
    return true;
  }

  /**
   * Make room before the in-place child for deferred punctuation: [1 + 2,3,4 becomes
   * [1,2,3,4 or [1,[2,3,4]. A single wildcard match stays unwrapped.
   */
  __device__ void write_child_raw_value(char* child_block_begin,
                                        int child_block_len,
                                        bool write_outer_array_tokens)
  {
    // Read before the state update below, which would make `need_separator()` report a preceding
    // item even for this array's first one.
    bool const insert_separator = need_separator();
    char const separator        = separator_char();

    if (array_depth > 0) { is_curr_array_empty = false; }

    if (write_outer_array_tokens) {
      if (insert_separator) {
        *(child_block_begin + child_block_len + 2) = ']';
        move_forward(child_block_begin, child_block_len, 2);
        *(child_block_begin + 1) = '[';
        *(child_block_begin)     = separator;
      } else {
        *(child_block_begin + child_block_len + 1) = ']';
        move_forward(child_block_begin, child_block_len, 1);
        *(child_block_begin) = '[';
      }
    } else {
      if (insert_separator) {
        move_forward(child_block_begin, child_block_len, 1);
        *(child_block_begin) = separator;
      } else {
        // do not need separator && do not need write outer array tokens
        // do nothing, because child generator buff is directly after the
        // parent generator
      }
    }

    if (insert_separator) { output_len++; }
    if (write_outer_array_tokens) { output_len += 2; }
    output_len += child_block_len;
  }

  // Copy overlapping bytes backward: shifting 1 2 0 0 by one yields 1 1 2 0.
  static __device__ void move_forward(char* begin, size_t len, int forward)
  {
    char* pos = begin + len + forward - 1;
    char* e   = begin + forward - 1;
    while (pos > e) {
      *pos = *(pos - forward);
      pos--;
    }
  }

  __device__ inline int get_offset() const { return offset; }
  __device__ inline int get_output_len() const { return output_len; }

  __device__ inline void set_output_len(size_t len) { output_len = len; }

 private:
  int offset;  // global buffer offset
  int output_len;
  int array_depth;
  // Closing an inner array makes its parent non-empty, so one emptiness flag suffices.
  bool is_curr_array_empty;
};

__device__ inline bool path_is_empty(size_t path_size) { return path_size == 0; }

__device__ inline bool path_match_element(cudf::device_span<path_instruction const> path,
                                          path_instruction_type path_type0)
{
  if (path.size() < 1) { return false; }
  return path.data()[0].type == path_type0;
}

__device__ inline bool path_match_elements(cudf::device_span<path_instruction const> path,
                                           path_instruction_type path_type0,
                                           path_instruction_type path_type1)
{
  if (path.size() < 2) { return false; }
  return path.data()[0].type == path_type0 && path.data()[1].type == path_type1;
}

__device__ inline cuda::std::tuple<bool, int> path_match_index(
  cudf::device_span<path_instruction const> path)
{
  auto match = path_match_element(path, path_instruction_type::INDEX);
  if (match) {
    return cuda::std::make_tuple(true, path.data()[0].index);
  } else {
    return cuda::std::make_tuple(false, 0);
  }
}

__device__ inline cuda::std::tuple<bool, int> path_match_index_wildcard(
  cudf::device_span<path_instruction const> path)
{
  auto match =
    path_match_elements(path, path_instruction_type::INDEX, path_instruction_type::WILDCARD);
  if (match) {
    return cuda::std::make_tuple(true, path.data()[0].index);
  } else {
    return cuda::std::make_tuple(false, 0);
  }
}

// Spark JSONPath cases determine how parents resume after a child returns.
enum class evaluation_case_path : int8_t {
  INVALID                                           = -1,
  START_ARRAY___EMPTY_PATH___FLATTEN_STYLE          = 2,
  START_OBJECT___MATCHED_NAME_PATH                  = 4,
  START_ARRAY___MATCHED_DOUBLE_WILDCARD             = 5,
  START_ARRAY___MATCHED_WILDCARD___STYLE_NOT_QUOTED = 6,
  START_ARRAY___MATCHED_WILDCARD                    = 7,
  START_ARRAY___MATCHED_INDEX_AND_WILDCARD          = 8,
  START_ARRAY___MATCHED_INDEX                       = 9
};

// Keep trivial default construction so unused stack frames avoid per-row local-memory stores.
struct context_wildcard_state {
  // Saved across returns from children in case 6.
  json_generator child_g;
  // Carries both the Spark WriteStyle and bit 2 for Case 6's StringWriter scope.
  write_style style;
  // One-time setup must not repeat when a child returns to this context.
  bool is_first_enter;
};

struct empty_wildcard_state {};

template <bool AllowWildcard>
struct context {
  json_generator g;
  cudf::device_span<path_instruction const> path;
  // Match count for case 6's wrap decision; every child contribution is clamped to one match.
  int dirty;
  evaluation_case_path case_path;
  json_token token;
  bool task_is_done;
  [[no_unique_address]] cuda::std::
    conditional_t<AllowWildcard, context_wildcard_state, empty_wildcard_state> wild;
};

/**
 * @brief Evaluates the command buffer against one row.
 * @return {success, result bytes on success or write extent on failure, maximum write extent}
 *
 * The extent includes discarded child writes so retry slots cover every touched byte.
 * When AllowWildcard is false (no WILDCARD instruction in any path of the batch), wildcard cases
 * (2/5/6/7/8), child_g, write_style, and the RAW copy gates compile out completely.
 */
// Marked __noinline__ so shrinking its callees does not inline it into get_json_object_kernel
// and trigger register spilling under the 64-register launch-bounds ceiling.
template <bool ValidateRootScalar, bool AllowWildcard = false>
__device__ __noinline__ cuda::std::tuple<bool, cudf::size_type, cudf::size_type> evaluate_path(
  json_parser& p,
  cudf::device_span<path_instruction const> path_commands,
  char* out_buf,
  int8_t* max_path_depth_exceeded)
{
  // The root needs a frame in addition to the path frames.
  context<AllowWildcard> stack[MAX_JSON_PATH_DEPTH + 1];
  int stack_size = 0;

  // Include abandoned wildcard writes.
  int max_footprint = 0;

  auto const parse_failure = [&](json_generator const& g) {
    auto const extent = g.get_offset() + g.get_output_len();
    return cuda::std::tuple{false, extent, cuda::std::max(extent, max_footprint)};
  };

  auto const ctx_style = [](context<AllowWildcard> const& c) {
    if constexpr (AllowWildcard) {
      return c.wild.style;
    } else {
      return write_style::RAW;
    }
  };

  p.next_token();
  if (json_token::ERROR == p.get_current_token()) { return parse_failure(json_generator{0}); }
  if constexpr (ValidateRootScalar) {
    // Only an empty path (`$`) can emit a root scalar; non-empty paths already return null on any
    // non-container root without touching `max_path_depth_exceeded`.
    if (path_is_empty(path_commands.size()) && p.has_invalid_root_scalar_tail()) {
      return parse_failure(json_generator{0});
    }
  }

  auto const push_context = [&](evaluation_case_path _case_path,
                                json_generator _g,
                                [[maybe_unused]] write_style _style,
                                cudf::device_span<path_instruction const> _path) {
    if (stack_size > MAX_JSON_PATH_DEPTH) {
      set_device_flag(max_path_depth_exceeded);
      // The host rejects this batch, so partial output need not be repaired.
      return;
    }
    auto& ctx        = stack[stack_size++];
    ctx.g            = cuda::std::move(_g);
    ctx.path         = cuda::std::move(_path);
    ctx.dirty        = 0;
    ctx.case_path    = _case_path;
    ctx.token        = p.get_current_token();
    ctx.task_is_done = false;
    if constexpr (AllowWildcard) {
      ctx.wild.style          = _style;
      ctx.wild.is_first_enter = true;
    }
  };

  push_context(evaluation_case_path::INVALID, json_generator{0}, write_style::RAW, path_commands);

  while (stack_size > 0) {
    auto& ctx = stack[stack_size - 1];
    if (!ctx.task_is_done) {
      // Case 1: unbuffered raw string leaf. Case 6 always transitions style away from RAW, so
      // style == RAW implies !is_raw_buffered(style). Case 6's StringWriter-buffered string leaves
      // fall through to Case 3 with raw_mode=true, sharing its copy_current_structure site and
      // separator/lone-surrogate handling.
      if (json_token::VALUE_STRING == ctx.token && path_is_empty(ctx.path.size()) &&
          ctx_style(ctx) == write_style::RAW) {
        if (!ctx.g.write_raw(p, out_buf)) { return parse_failure(ctx.g); }
        ctx.dirty        = 1;
        ctx.task_is_done = true;
      }
      // Case 2: flatten a terminal array.
      else if (AllowWildcard && json_token::START_ARRAY == ctx.token &&
               path_is_empty(ctx.path.size()) && is_flatten_style(ctx_style(ctx))) {
        if constexpr (AllowWildcard) {
          if (json_token::END_ARRAY != p.next_token()) {
            if (json_token::ERROR == p.get_current_token()) { return parse_failure(ctx.g); }
            push_context(evaluation_case_path::START_ARRAY___EMPTY_PATH___FLATTEN_STYLE,
                         ctx.g,
                         ctx_style(ctx),
                         cudf::device_span<path_instruction const>{});
          } else {
            ctx.task_is_done = true;
          }
        }
      }
      // Case 3: terminal value (including Case 6's StringWriter-buffered string leaves).
      else if (path_is_empty(ctx.path.size())) {
        if (!(ctx.g.template copy_current_structure<AllowWildcard>(
              p, out_buf, is_raw_buffered(ctx_style(ctx))))) {
          return parse_failure(ctx.g);
        }
        ctx.dirty        = 1;
        ctx.task_is_done = true;
      }
      // Case 4: named object field.
      else if (json_token::START_OBJECT == ctx.token &&
               ctx.path.front().type == path_instruction_type::NAMED) {
        if (ctx.dirty > 0) {
          // A field already produced output, so skip every remaining field of this object.
          while (json_token::END_OBJECT != p.next_token()) {
            if (json_token::ERROR == p.get_current_token()) { return parse_failure(ctx.g); }

            p.next_token();
            if (json_token::ERROR == p.get_current_token()) { return parse_failure(ctx.g); }

            if (!p.try_skip_children()) { return parse_failure(ctx.g); }
          }
          ctx.task_is_done = true;
        } else {
          // Nothing matched yet: scan on entry, and again after a matched child produced no
          // output, so a later field with a duplicate name still gets its chance.
          bool found_expected_child = false;
          auto const to_match_name  = ctx.path.front().name;
          while (true) {
            auto const is_name_matched = p.parse_next_token_with_matching(to_match_name);
            if (json_token::END_OBJECT == p.get_current_token()) { break; }

            if (json_token::ERROR == p.get_current_token()) { return parse_failure(ctx.g); }

            // current token is FIELD_NAME; skip it so both arms start on the field's value
            p.next_token();
            if (json_token::ERROR == p.get_current_token()) { return parse_failure(ctx.g); }

            if (is_name_matched) {
              // A null value fails only this field, so keep scanning the rest of the object.
              if (json_token::VALUE_NULL == p.get_current_token()) { continue; }

              // push sub task; sub task will update the result of path 4
              push_context(evaluation_case_path::START_OBJECT___MATCHED_NAME_PATH,
                           ctx.g,
                           ctx_style(ctx),
                           {ctx.path.data() + 1, ctx.path.size() - 1});
              found_expected_child = true;
              break;
            }

            // current child is not expected, skip current child
            if (!p.try_skip_children()) {
              // JSON validation check
              return parse_failure(ctx.g);
            }
          }
          if (!found_expected_child) {
            ctx.task_is_done = true;
            ctx.dirty        = 0;
          }
        }
      }
      // Case 5: consecutive array wildcards.
      else if (AllowWildcard && json_token::START_ARRAY == ctx.token &&
               path_match_elements(
                 ctx.path, path_instruction_type::WILDCARD, path_instruction_type::WILDCARD)) {
        if constexpr (AllowWildcard) {
          // Consecutive wildcards flatten terminal arrays to match Hive rather than preserve
          // nesting.
          if (ctx.wild.is_first_enter) {
            ctx.wild.is_first_enter = false;
            ctx.g.write_start_array(out_buf);
          }

          if (p.next_token() != json_token::END_ARRAY) {
            if (json_token::ERROR == p.get_current_token()) { return parse_failure(ctx.g); }
            push_context(evaluation_case_path::START_ARRAY___MATCHED_DOUBLE_WILDCARD,
                         ctx.g,
                         with_base_style(write_style::FLATTEN, ctx.wild.style),
                         {ctx.path.data() + 2, ctx.path.size() - 2});
          } else {
            ctx.g.write_end_array(out_buf);
            ctx.task_is_done = true;
          }
        }
      }
      // Case 6: array wildcard outside quoted output.
      else if (AllowWildcard && json_token::START_ARRAY == ctx.token &&
               path_match_element(ctx.path, path_instruction_type::WILDCARD) &&
               !is_quoted_style(ctx_style(ctx))) {
        if constexpr (AllowWildcard) {
          // Raw strings would make multiple matches invalid JSON array items.
          write_style const next_style = (ctx.wild.style == write_style::RAW)
                                           ? write_style::QUOTED_RAW
                                           : write_style::FLATTEN_RAW;

          // Hive leaves one wildcard match unwrapped; multiple matches need outer brackets.
          json_generator child_g;
          if (ctx.wild.is_first_enter) {
            ctx.wild.is_first_enter = false;
            child_g                 = ctx.g.new_child_generator();
            child_g.write_first_start_array_without_output();
          } else {
            child_g = ctx.wild.child_g;
          }

          if (p.next_token() != json_token::END_ARRAY) {
            if (json_token::ERROR == p.get_current_token()) {
              // Include child writes or retry can miss the true overrun.
              auto const extent = cuda::std::max(ctx.g.get_offset() + ctx.g.get_output_len(),
                                                 child_g.get_offset() + child_g.get_output_len());
              return cuda::std::tuple{false, extent, cuda::std::max(extent, max_footprint)};
            }
            push_context(evaluation_case_path::START_ARRAY___MATCHED_WILDCARD___STYLE_NOT_QUOTED,
                         child_g,
                         next_style,
                         {ctx.path.data() + 1, ctx.path.size() - 1});
          } else {
            char* child_g_start = out_buf + child_g.get_offset();
            int child_g_len     = child_g.get_output_len();
            if (ctx.dirty > 1) {
              ctx.g.write_child_raw_value(child_g_start,
                                          child_g_len,
                                          /* write_outer_array_tokens */ true);
            } else if (ctx.dirty == 1) {
              ctx.g.write_child_raw_value(child_g_start,
                                          child_g_len,
                                          /* write_outer_array_tokens */ false);
            }

            ctx.task_is_done = true;
          }
        }
      }
      // Case 7: array wildcard with quoted output.
      else if (AllowWildcard && json_token::START_ARRAY == ctx.token &&
               path_match_element(ctx.path, path_instruction_type::WILDCARD)) {
        if constexpr (AllowWildcard) {
          if (ctx.wild.is_first_enter) {
            ctx.wild.is_first_enter = false;
            ctx.g.write_start_array(out_buf);
          }
          if (p.next_token() != json_token::END_ARRAY) {
            if (json_token::ERROR == p.get_current_token()) { return parse_failure(ctx.g); }

            push_context(evaluation_case_path::START_ARRAY___MATCHED_WILDCARD,
                         ctx.g,
                         ctx.wild.style,
                         {ctx.path.data() + 1, ctx.path.size() - 1});
          } else {
            ctx.g.write_end_array(out_buf);
            ctx.task_is_done = true;
          }
        }
      }
      // Case 8: array index followed by a wildcard.
      else if (AllowWildcard && json_token::START_ARRAY == ctx.token &&
               cuda::std::get<0>(path_match_index_wildcard(ctx.path))) {
        if constexpr (AllowWildcard) {
          int idx = cuda::std::get<1>(path_match_index_wildcard(ctx.path));

          ctx.wild.is_first_enter = false;
          p.next_token();
          if (json_token::ERROR == p.get_current_token()) { return parse_failure(ctx.g); }

          for (int i = idx; i > 0 && json_token::END_ARRAY != p.get_current_token(); --i) {
            if (!p.try_skip_children()) { return parse_failure(ctx.g); }

            p.next_token();
            if (json_token::ERROR == p.get_current_token()) { return parse_failure(ctx.g); }
          }

          if (json_token::END_ARRAY == p.get_current_token()) {
            // Running past the last element fails only this subscript; the pop arm's own fold
            // skips to this array's end, so an enclosing loop can still match a later element.
            ctx.dirty        = 0;
            ctx.task_is_done = true;
          } else {
            // Reached element idx.
            push_context(evaluation_case_path::START_ARRAY___MATCHED_INDEX_AND_WILDCARD,
                         ctx.g,
                         with_base_style(write_style::QUOTED, ctx.wild.style),
                         {ctx.path.data() + 1, ctx.path.size() - 1});
          }
        }
      }
      // Case 9: array index.
      else if (json_token::START_ARRAY == ctx.token &&
               cuda::std::get<0>(path_match_index(ctx.path))) {
        int idx = cuda::std::get<1>(path_match_index(ctx.path));

        p.next_token();
        if (json_token::ERROR == p.get_current_token()) { return parse_failure(ctx.g); }

        for (int i = idx; i > 0 && json_token::END_ARRAY != p.get_current_token(); --i) {
          if (!p.try_skip_children()) { return parse_failure(ctx.g); }

          p.next_token();
          if (json_token::ERROR == p.get_current_token()) { return parse_failure(ctx.g); }
        }

        if (json_token::END_ARRAY == p.get_current_token()) {
          // Running past the last element fails only this subscript; the pop arm's own fold
          // skips to this array's end, so an enclosing loop can still match a later element.
          ctx.dirty        = 0;
          ctx.task_is_done = true;
        } else {
          // Reached element idx.
          push_context(evaluation_case_path::START_ARRAY___MATCHED_INDEX,
                       ctx.g,
                       ctx_style(ctx),
                       {ctx.path.data() + 1, ctx.path.size() - 1});
        }
      }
      // Case 12: no match.
      else {
        if (!p.try_skip_children()) { return parse_failure(ctx.g); }
        ctx.dirty        = 0;
        ctx.task_is_done = true;
      }
    } else {
      stack_size--;

      if (stack_size == 0) { break; }

      auto& p_ctx = stack[stack_size - 1];

      switch (ctx.case_path) {
          // Cases 2, 5, 7: only case 6 needs a match count rather than a success flag.
        case evaluation_case_path::START_ARRAY___EMPTY_PATH___FLATTEN_STYLE:
        case evaluation_case_path::START_ARRAY___MATCHED_DOUBLE_WILDCARD:
        case evaluation_case_path::START_ARRAY___MATCHED_WILDCARD: {
          if constexpr (AllowWildcard) {
            p_ctx.dirty += ctx.dirty;
            if (p_ctx.dirty > 0) { p_ctx.dirty = 1; }
            p_ctx.g = ctx.g;
          }
          break;
        }

        case evaluation_case_path::START_OBJECT___MATCHED_NAME_PATH: {
          // A field contributes whether it produced output, never how many items; an enclosing
          // wildcard counts matching elements.
          p_ctx.dirty = (ctx.dirty > 0) ? 1 : 0;

          p_ctx.g = ctx.g;

          break;
        }

        case evaluation_case_path::START_ARRAY___MATCHED_WILDCARD___STYLE_NOT_QUOTED: {
          if constexpr (AllowWildcard) {
            // Count one per matching element, not the child's item count, or the wrap decision
            // below would keep outer array tokens for a single matching element and over-nest.
            p_ctx.dirty += (ctx.dirty > 0) ? 1 : 0;
            p_ctx.wild.child_g = ctx.g;
            max_footprint =
              cuda::std::max(max_footprint, ctx.g.get_offset() + ctx.g.get_output_len());
          }
          break;
        }

          // The indexed child returned; validate the rest of the array.
        case evaluation_case_path::START_ARRAY___MATCHED_INDEX_AND_WILDCARD:
        case evaluation_case_path::START_ARRAY___MATCHED_INDEX: {
          p_ctx.dirty += ctx.dirty;

          while (p.next_token() != json_token::END_ARRAY) {
            if (json_token::ERROR == p.get_current_token()) { return parse_failure(ctx.g); }
            if (!p.try_skip_children()) { return parse_failure(ctx.g); }
          }
          p_ctx.task_is_done = true;
          p_ctx.g            = ctx.g;
          break;
        }

        default:;
      }
    }
  }

  auto const success = stack[0].dirty > 0;

  auto const root_extent     = stack[0].g.get_offset() + stack[0].g.get_output_len();
  auto const write_footprint = cuda::std::max(max_footprint, root_extent);
  // Discarded writes affect retry sizing, never a valid result's length.
  return {success, success ? root_extent : write_footprint, write_footprint};
}

// A null range covers both a missing field and a parse failure. Only a discarded
// invalid string needs to invalidate sibling fields before the final write.
struct named_path_selection {
  char_range value;
  bool invalid_tuple{};
};

// Null duplicates preserve an earlier value; serialize only the final selection.
__device__ named_path_selection select_last_non_null(json_parser& p,
                                                     cudf::string_view name,
                                                     int8_t* max_path_depth_exceeded)
{
  auto selected = char_range::null();
  auto token    = p.next_token();
  if (token == json_token::ERROR) {
    if (p.max_nesting_depth_exceeded()) { set_device_flag(max_path_depth_exceeded); }
    return {char_range::null()};
  }

  if (token != json_token::START_OBJECT) { return {char_range::null()}; }

  while (true) {
    auto const is_name_matched = p.parse_next_token_with_matching(name);
    token                      = p.get_current_token();
    if (token == json_token::ERROR) {
      if (p.max_nesting_depth_exceeded()) { set_device_flag(max_path_depth_exceeded); }
      return {char_range::null()};
    }
    // The first object is validated to its end; trailing input is ignored.
    if (token == json_token::END_OBJECT) { return {selected}; }

    token = p.next_token();
    if (token == json_token::ERROR) {
      if (p.max_nesting_depth_exceeded()) { set_device_flag(max_path_depth_exceeded); }
      return {char_range::null()};
    }
    auto const value_begin = p.current_range().data();
    if (!p.try_skip_children()) {
      if (p.max_nesting_depth_exceeded()) { set_device_flag(max_path_depth_exceeded); }
      return {char_range::null()};
    }
    if (is_name_matched && token != json_token::VALUE_NULL) {
      // Spark writes every requested occurrence. Before discarding a duplicate, check
      // the raw string that evaluate_path would have written. Nested strings are quoted,
      // so even unpaired surrogates survive as escapes in objects and arrays.
      if (selected.size() >= 8 && (selected.data()[0] == '"' || selected.data()[0] == '\'') &&
          detail::cold_fmt::raw_string_has_lone_surrogate(
            selected.data() + 1, selected.size() - 1, selected.data()[0])) {
        return {char_range::null(), true};
      }
      auto const value_end_range = p.current_range();
      auto const value_end       = value_end_range.data() + value_end_range.size();
      selected = char_range{value_begin, static_cast<cudf::size_type>(value_end - value_begin)};
    }
  }
}

struct input_offsets {
  int32_t const* narrow{};
  int64_t const* wide{};

  __device__ int64_t operator[](int i) const { return wide ? wide[i] : narrow[i]; }
};

// One path's borrowed instructions, row-slot offsets, output views, scratch and retry marker.
struct json_path_processing_data {
  cudf::device_span<path_instruction const> path_commands;
  input_offsets offsets;
  // First input offset for sliced scratch; exact-size retry offsets start at zero.
  int64_t base_offset;
  cuda::std::pair<char const*, cudf::size_type>* out_stringviews;
  char* out_buf;
  int8_t* has_out_of_bound;
};

/**
 * Evaluates one (row, path) per active thread. Short multi-path batches pack rows into warps.
 * Keep both launch bounds: the NVCC default spilled; the residency target can allow more
 * registers and fewer instructions, but is not measured occupancy. Retain path data through
 * completion. Retry overwrites pairs using new scratch; the host checks depth before sizes.
 */
template <int block_size, int min_block_per_sm, bool use_last_non_null, bool allow_wildcard>
__launch_bounds__(block_size, min_block_per_sm) JNI_KERNEL
  void get_json_object_kernel(cudf::column_device_view input,
                              cudf::device_span<json_path_processing_data> path_data,
                              std::size_t num_threads_per_row,
                              int8_t* max_path_depth_exceeded)
{
  auto const tidx    = cuda::gpu_thread.index_as<cudf::thread_index_type>(cuda::grid).x;
  auto const row_idx = tidx / num_threads_per_row;
  if (row_idx >= input.size()) { return; }

  auto const path_idx = tidx % num_threads_per_row;
  if (path_idx >= path_data.size()) { return; }

  auto const& path = path_data[path_idx];
  if (input.is_null(row_idx)) {
    if (path.out_stringviews) { path.out_stringviews[row_idx] = {nullptr, 0}; }
    return;
  }

  // Slice offsets are absolute, but scratch owns only the selected bytes.
  char* const dst                 = path.out_buf + (path.offsets[row_idx] - path.base_offset);
  auto const max_size             = path.offsets[row_idx + 1] - path.offsets[row_idx];
  bool is_valid                   = false;
  cudf::size_type out_size        = 0;
  cudf::size_type write_footprint = 0;

  auto const str = input.element<cudf::string_view>(row_idx);
  if (str.size_bytes() > 0) {
    json_parser p{char_range{str}};
    if constexpr (use_last_non_null) {
      auto const selection =
        select_last_non_null(p, path.path_commands.front().name, max_path_depth_exceeded);
      bool invalid_tuple = selection.invalid_tuple;
      if (!selection.value.is_null()) {
        json_parser selected_parser{selection.value};
        cuda::std::tie(is_valid, out_size, write_footprint) =
          evaluate_path<false>(selected_parser,
                               cudf::device_span<path_instruction const>{},
                               dst,
                               max_path_depth_exceeded);
        invalid_tuple = !is_valid;
      }
      if (invalid_tuple) {
        // Tuple flags follow the depth flag and persist across batches and retries.
        auto* const any_invalid = max_path_depth_exceeded + 1;
        set_device_flag(any_invalid + 1 + row_idx);
        set_device_flag(any_invalid);
      }
    } else {
      cuda::std::tie(is_valid, out_size, write_footprint) =
        evaluate_path<true, allow_wildcard>(p, path.path_commands, dst, max_path_depth_exceeded);
    }

    // The host throws on depth overflow before using any output.
    if (p.max_nesting_depth_exceeded()) {
      set_device_flag(max_path_depth_exceeded);
      return;
    }

    // The footprint also covers discarded child writes.
    if (write_footprint > max_size) { set_device_flag(path.has_out_of_bound); }
  }

  // OOB rows carry the write footprint for retry sizing; others carry the result.
  if (path.out_stringviews) {
    path.out_stringviews[row_idx] =
      cuda::std::pair{is_valid ? dst : nullptr,
                      write_footprint > max_size ? write_footprint : (is_valid ? out_size : 0)};
  }
}

struct kernel_launcher {
  static void exec(cudf::column_device_view const& input,
                   cudf::device_span<json_path_processing_data> path_data,
                   int8_t* max_path_depth_exceeded,
                   bool use_last_non_null,
                   bool has_wildcard,
                   cuda::stream_ref stream)
  {
    // 128 threads / 8 blocks per SM beat 256 / 4.
    static constexpr int block_size       = 128;
    static constexpr int min_block_per_sm = 8;
    // Power-of-two groups pack short path batches: 3 paths use 4 threads; 1 and 33 use 32 and 64.
    auto const num_threads_per_row = path_data.size() <= warp_size && path_data.size() > 1
                                       ? std::bit_ceil(path_data.size())
                                       : cuda::ceil_div(path_data.size(), warp_size) * warp_size;
    auto const num_blocks =
      cuda::ceil_div(num_threads_per_row * input.size(), static_cast<std::size_t>(block_size));
    // Separate instantiations keep json_tuple and wildcard/RAW state out of plain named/index
    // batches under the 64-register launch-bounds cap.
    if (use_last_non_null) {
      get_json_object_kernel<block_size, min_block_per_sm, true, false>
        <<<num_blocks, block_size, 0, stream.get()>>>(
          input, path_data, num_threads_per_row, max_path_depth_exceeded);
    } else if (has_wildcard) {
      get_json_object_kernel<block_size, min_block_per_sm, false, true>
        <<<num_blocks, block_size, 0, stream.get()>>>(
          input, path_data, num_threads_per_row, max_path_depth_exceeded);
    } else {
      get_json_object_kernel<block_size, min_block_per_sm, false, false>
        <<<num_blocks, block_size, 0, stream.get()>>>(
          input, path_data, num_threads_per_row, max_path_depth_exceeded);
    }
    JNI_CHECK_CUDA(stream.get());
  }
};

using path_batch =
  std::vector<cudf::host_span<std::tuple<path_instruction_type, std::string, int32_t> const>>;

// Retain the pageable host source and device commands through the batch's error readback.
struct path_staging {
  std::vector<cudf::device_span<path_instruction const>> paths;
  std::vector<std::byte> host;
  std::optional<cuda::device_buffer<std::byte>> device;
};

path_staging stage_commands(path_batch const& paths,
                            std::vector<std::size_t> const& indices,
                            cuda::stream_ref stream)
{
  path_staging out;
  out.paths.resize(paths.size());
  std::size_t num_instructions = 0, name_bytes = 0;
  for (auto const i : indices) {
    num_instructions += paths[i].size();
    for (auto const& [type, name, index] : paths[i]) {
      if (type == path_instruction_type::NAMED) { name_bytes += name.size(); }
    }
  }
  if (num_instructions == 0) { return out; }
  auto const name_begin = num_instructions * sizeof(path_instruction);
  auto const bytes      = name_begin + name_bytes;
  out.host.resize(bytes);
  out.device.emplace(stream, cudf::get_current_device_resource_ref(), bytes, cuda::no_init);
  auto* const h           = out.host.data();
  auto* const d           = out.device->data();
  std::size_t command_pos = 0, name_pos = name_begin;
  for (auto const i : indices) {
    out.paths[i] = {reinterpret_cast<path_instruction const*>(d + command_pos), paths[i].size()};
    for (auto const& [type, name, index] : paths[i]) {
      path_instruction cmd{type};
      if (type == path_instruction_type::INDEX) {
        cmd.index = index;
      } else if (type == path_instruction_type::NAMED) {
        cmd.name = cudf::string_view{reinterpret_cast<char const*>(d + name_pos),
                                     static_cast<cudf::size_type>(name.size())};
        std::memcpy(h + name_pos, name.data(), name.size());
        name_pos += name.size();
      } else if (type != path_instruction_type::WILDCARD) {
        JNI_FAIL("Invalid path instruction type");
      }
      std::memcpy(h + command_pos, &cmd, sizeof(cmd));
      command_pos += sizeof(cmd);
    }
  }
  // No sync_on_throw: nothing throws after this copy, and the host source is returned in out.
  JNI_CUDA_TRY(cudf_spark_jni::memcpy_async(d, h, bytes, stream));
  return out;
}
// Launch overhead dominates small inputs; four warps times 16 B per path gives 768 in 48 KiB.
constexpr int k_merged_max_paths      = 768;
constexpr int k_merged_min_paths      = 4;
constexpr int k_merged_max_depth      = 2;
constexpr int k_merged_deep_max_depth = 5;
constexpr int k_deep_merged_min_paths = 8;
// A smaller group cannot amortize the merged launch overhead.
constexpr int k_min_rows_per_family = 32;
constexpr int k_request_deny        = k_merged_max_paths + 1;
// A budget split wider than this amortizes a fully rooted census's subtree skipping; narrower
// splits re-price through the exact walk.
constexpr std::size_t k_cap_rooted_min_width = 32;
constexpr int64_t k_request_credit           = 128;
constexpr int64_t k_request_member_cost      = 395;
constexpr int64_t k_request_width_scale      = 57;
constexpr int64_t k_request_margin           = 88;
constexpr int32_t k_request_bucket_free      = static_cast<int32_t>(warp_size);
constexpr int64_t k_request_probe_scale      = k_merged_max_paths;
constexpr int k_request_sample_bytes         = 12'288;
constexpr int k_exact_scan_threads           = 64;

// Byte sizing is exact in every state; a zero threshold requests the exact pass.
struct request_scan {
  int64_t max_row_bytes;
  int64_t selected_chars;
  int64_t base_offset;
  int32_t min_eligible;
};
static_assert(sizeof(request_scan) == 32);

__host__ __device__ int64_t request_width_cost(int64_t avg)
{
  return k_request_member_cost * avg / 5'800;
}

__host__ __device__ int64_t request_probe_cost(int64_t avg, int32_t bucket)
{
  return bucket > k_request_bucket_free
           ? (bucket - k_request_bucket_free) * avg / k_request_probe_scale
           : int64_t{0};
}

// Price count and credit from the same row, using the selected-view average.
__device__ int64_t request_score(int64_t m, int64_t avg, int64_t u, int64_t member_cost)
{
  return avg + member_cost * m +
         cuda::std::min(request_width_cost(avg) * m,
                        k_request_member_cost * cuda::std::min(avg, u) / k_request_width_scale);
}

// Two ceilings preserve equality at the 88% margin. INT64_MAX denies every batch.
__device__ int32_t request_threshold(int64_t score, int64_t avg)
{
  if (score == INT64_MAX) { return k_request_deny; }
  auto const scaled = (100 * score + k_request_margin - 1) / k_request_margin;
  auto const q      = scaled / avg + (scaled % avg != 0);
  return static_cast<int32_t>(
    cuda::std::min<int64_t>(k_request_deny, cuda::std::max<int64_t>(k_merged_min_paths, q)));
}

struct request_limit {
  int64_t avg;
  int64_t allowance;
  int64_t member_cost;
  int64_t min_members;
  int64_t escaped_weight;

  __device__ bool denies(int64_t m, int64_t u) const
  {
    return m >= min_members && member_cost * m + k_request_member_cost * cuda::std::min(avg, u) /
                                                   k_request_width_scale >
                                 allowance;
  }
};

// Both sides of the minimum must exceed the budget; equality admits.
__host__ __device__ request_limit make_request_limit(int64_t avg,
                                                     int64_t eligible,
                                                     int32_t max_bucket)
{
  auto const allowance      = k_request_margin * eligible * avg / 100 - avg;
  auto const bucket         = static_cast<int32_t>(cuda::std::min<int64_t>(max_bucket, eligible));
  auto const member_cost    = k_request_member_cost + request_probe_cost(avg, bucket);
  auto const min_members    = 1 + allowance / (member_cost + request_width_cost(avg));
  auto const escaped_weight = cuda::std::max<int64_t>(1, eligible / 4);
  return {avg, allowance, member_cost, min_members, escaped_weight};
}

struct request_prefix {
  int pos;
  int count;
  int credit;
};

// All lanes scan plain pairs; lane 0 gets exact prefix evidence unless denial already follows.
__device__ request_prefix flat_request_prefix(char const* row, int64_t len, request_limit limit)
{
  constexpr int width     = static_cast<int>(warp_size);
  constexpr unsigned mask = 0xffffffffu;
  if (len < width || row[0] != '{') { return {}; }
  auto const lane         = static_cast<int>(threadIdx.x % width);
  auto const end          = static_cast<int>(cuda::std::min<int64_t>(len, k_request_sample_bytes));
  auto const lanes_before = (1u << lane) - 1;
  request_prefix prefix{};
  int quotes = 0, last_quote = -1, credit = 0;
  for (int base = 0; base < end; base += width) {
    // Leave long strings to the word-at-a-time scalar walk.
    if ((quotes & 1) && base - last_quote >= k_request_credit) { break; }
    auto const pos   = base + lane;
    auto const ch    = pos < end ? row[pos] : '\0';
    auto const prev  = pos > 0 && pos < end ? row[pos - 1] : '\0';
    auto const hits  = __ballot_sync(mask, ch == '"');
    auto const prior = hits & lanes_before;
    auto const role  = (quotes + __popc(prior)) & 3;
    // Quotes cycle through name open/close, then value open/close.
    auto const separator  = role == 2 ? ':' : ',';
    auto const quote_from = pos == 1 ? '{' : separator;
    bool const valid      = pos == 0 || (role & 1    ? ch != '\\'
                                         : ch == '"' ? prev == quote_from
                                                     : prev == '"' && ch == separator);
    auto const stop       = __ballot_sync(mask, pos < end && !valid);
    bool const settled    = ch == '"' && role == 3 && (stop == 0 || lane < __ffs(stop) - 1);
    auto const closes     = __ballot_sync(mask, settled);
    if (settled) {
      // __clz returns unsigned on AArch64 with CUDA 13.4; cast it back to int so the credit
      // difference below stays signed and cuda::std::max clamps negative differences to zero.
      auto const open = prior == 0 ? last_quote : base + width - 1 - static_cast<int>(__clz(prior));
      credit += cuda::std::max(0, static_cast<int>(k_request_credit) - (pos - open - 1));
    }
    if (closes != 0) {
      prefix.pos = base + width - __clz(closes);
      prefix.count += __popc(closes);
      // Payload bytes fit within the prefix; this bound avoids reducing credit each chunk.
      auto const lower =
        cuda::std::max(0, static_cast<int>(k_request_credit) * prefix.count - prefix.pos);
      if (limit.denies(prefix.count, lower)) { return {prefix.pos, prefix.count, lower}; }
    }
    if (stop != 0) { break; }
    quotes += __popc(hits);
    if (hits != 0) { last_quote = base + width - 1 - __clz(hits); }
  }
  if (prefix.count != 0) {
#pragma unroll
    for (int delta = 16; delta > 0; delta /= 2) {
      credit += __shfl_down_sync(mask, credit, delta);
    }
  }
  prefix.credit = credit;
  return prefix;
}

// Starts on the opening quote; returns false at the byte limit, without decoding escapes.
template <bool sampled>
__device__ bool scan_raw_quote(char const* row, int64_t& pos, int64_t end, bool& plain)
{
  auto const quote = row[pos++];
  auto const body  = pos;
  while (pos < end) {
    auto const c = row[pos];
    if (c == quote) {
      ++pos;
      return true;
    }
    if (c == '\\') {
      plain = false;
      pos += cuda::std::min<int64_t>(2, end - pos);
    } else if (end - pos >= 8 &&
               (sampled ? pos - body >= 23 && (reinterpret_cast<uintptr_t>(row + pos) & 7) == 0
                        : pos >= 7)) {
      // Ramp on samples to amortize setup; exact can use any readable masked head.
      auto const n = static_cast<cudf::size_type>(cuda::std::min<int64_t>(end - pos, INT32_MAX));
      char_range_reader run{char_range{row + pos, n}};
      json_parser::swar_safe_run<false>(run, nullptr, quote, false);
      pos += n - run.size();
    } else {
      ++pos;
    }
  }
  return false;
}

// Below the counted frames, balance the opening delimiter without counting nested names.
__device__ bool skip_request_scope(char const* row, int64_t& pos, int64_t end)
{
  auto const open  = row[pos++];
  auto const close = open == '{' ? '}' : ']';
  int64_t depth    = 1;
  while (pos < end) {
    auto const c = row[pos];
    if (c == '"' || c == '\'') {
      bool plain = false;
      if (!scan_raw_quote<false>(row, pos, end, plain)) { return false; }
    } else {
      ++pos;
      depth += (c == open) - (c == close);
      if (depth == 0) { return true; }
    }
  }
  return false;
}

enum class request_walk_state { complete, clipped, deny };
struct request_members {
  int64_t count;
  int64_t credit;
  request_walk_state state;
};

// Offsets, not validity, define the row. This walk estimates work; evaluators validate JSON.
template <bool sampled>
__device__ request_members
walk_request_row(char const* row, int64_t len, request_limit limit, request_prefix prefix = {})
{
  using state = request_walk_state;
  enum { object = 1, want_name = 2, after_comma = 4, unpaid = 8 };
  // Null or empty rows parse to nothing on either route; they must not veto the request.
  if (len == 0) { return {0, 0, state::complete}; }
  // A warm cursor follows a whole root member; the next token is still unconsumed.
  auto const end    = sampled ? cuda::std::min<int64_t>(len, k_request_sample_bytes) : len;
  auto const at_end = end == len ? state::deny : state::clipped;
  int parents[k_merged_deep_max_depth];
  int depth       = prefix.pos != 0;
  int frame       = depth != 0 ? object : 0;
  int64_t members = prefix.count, credit = prefix.credit, pos = prefix.pos;
  if constexpr (sampled) {
    if (limit.denies(members, credit)) { return {members, credit, state::deny}; }
  }
  bool root_seen = false;
  while (pos < end) {
    auto const ch = row[pos];
    if (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') {
      ++pos;
      continue;
    }
    bool const name = (frame & want_name) != 0;
    // A counted name pays for at most one value, even on a permissively swallowed row.
    bool const pays_credit = !name && (frame & unpaid);
    if (ch == '"' || ch == '\'') {
      if (name && ch == '\'') { return {members, credit, state::deny}; }
      auto const start = pos;
      // Opening quote + 4095 raw bytes + closing quote.
      auto const cap = name ? pos + cuda::std::min<int64_t>(4'097, end - pos) : end;
      bool plain     = ch == '"';
      if (!scan_raw_quote<sampled>(row, pos, cap, plain)) {
        return {members, credit, sampled && name && cap - start == 4'097 ? state::clipped : at_end};
      }
      if (name) {
        // Escaped field names bypass length buckets in merged_scan_member and scan every child.
        members += plain ? int64_t{1} : limit.escaped_weight;
        if (members > (1 << 20) || limit.denies(members, credit)) {
          return {members, credit, state::deny};
        }
        frame |= unpaid;
      } else if (pays_credit) {
        credit += plain ? cuda::std::max<int64_t>(0, k_request_credit - (pos - start - 2))
                        : k_request_credit;
        frame &= ~unpaid;
      }
    } else if (ch == '{' || ch == '[') {
      if (pays_credit) {
        credit += k_request_credit;
        frame &= ~unpaid;
      }
      if (depth == k_merged_deep_max_depth) {
        if (sampled) { return {members, credit, state::clipped}; }
        if (!skip_request_scope(row, pos, end)) { return {members, credit, state::deny}; }
      } else {
        parents[depth++] = frame;
        frame            = ch == '{' ? object | want_name : 0;
        ++pos;
      }
    } else if (ch == '}' || ch == ']') {
      if (depth == 0 || ((ch == '}') != ((frame & object) != 0)) ||
          (name && (frame & after_comma))) {
        return {members, credit, state::deny};
      }
      ++pos;
      if (--depth == 0) {
        return {members,
                credit,
                end - pos > 1 ? state::deny
                : end < len   ? state::clipped
                              : state::complete};
      }
      frame = parents[depth];
    } else if (ch == ',' || ch == ':') {
      if (depth == 0 || (ch == ':' && !(frame & object))) { return {members, credit, state::deny}; }
      frame = ch == ':'          ? frame & ~want_name
              : (frame & object) ? object | want_name | after_comma
                                 : 0;
      ++pos;
    } else {
      // Swallow raw scalars such as x so a late invalid token can still exercise merged retry.
      if (pays_credit) { credit += k_request_credit; }
      root_seen |= depth == 0;
      frame &= ~(want_name | unpaid);
      while (++pos < end && row[pos] != ',' && row[pos] != '}' && row[pos] != ']') {}
    }
  }
  return {members, credit, root_seen && depth == 0 && end == len ? state::complete : at_end};
}

// Launch once with 256 threads. Offsets are slice-based; chars still points to the allocation base.
template <bool sample_members>
__global__ void scan_request_kernel(input_offsets offsets,
                                    char const* chars,
                                    cudf::size_type rows,
                                    int64_t budget,
                                    int32_t parallel_override,
                                    int32_t eligible_upper,
                                    int32_t max_bucket,
                                    bool partitioned_cap,
                                    request_scan* out)
{
  int64_t longest   = 0;
  auto const tidx   = cuda::gpu_thread.index_as<cudf::thread_index_type>(cuda::block).x;
  auto const stride = cuda::gpu_thread.count_as<cudf::thread_index_type>(cuda::block);
  for (auto i = tidx; i < rows; i += stride) {
    auto const r = static_cast<cudf::size_type>(i);
    longest      = cuda::std::max(longest, offsets[r + 1] - offsets[r]);
  }
  using reduce = cub::BlockReduce<int64_t, 256>;
  __shared__ typename reduce::TempStorage storage;
  longest        = reduce(storage).Reduce(longest, cuda::maximum{});
  auto const tid = threadIdx.x;
  if (tid == 0) {
    auto const base = rows > 0 ? offsets[0] : int64_t{0};
    *out            = {longest, rows > 0 ? offsets[rows] - base : int64_t{0}, base, k_request_deny};
  }
  // At the merged-record cap, a partitioned rooted census fires member/credit cutoffs long
  // before rows are counted, so the walk prices completeness only and lets the caller treat
  // cap saturation as its limit signal. Unpartitioned cap-sized censuses keep the bucket-priced
  // model directly.
  bool const cap_saturated = sample_members && partitioned_cap;
  if constexpr (sample_members) {
    __shared__ int64_t eligible;
    __shared__ request_limit limit;
    __shared__ request_members samples[8];
    __shared__ int64_t sample_len[8];
    if (tid == 0) {
      eligible         = 0;
      auto const bytes = out->selected_chars;
      // An average of zero on nonempty input guarantees a physical empty row.
      if (rows >= k_min_rows_per_family && bytes >= rows) {
        auto const avg     = bytes / rows;
        auto const scratch = bytes + 10 * longest;
        auto const cap     = parallel_override > 0 ? int64_t{parallel_override}
                             : budget > 0          ? 1 + (budget - 1) / scratch
                                                   : eligible_upper;
        eligible           = cuda::std::min<int64_t>(eligible_upper, cap);
        if (eligible >= k_merged_min_paths) {
          limit = cap_saturated ? request_limit{avg, INT64_MAX, k_request_member_cost, INT64_MAX, 1}
                                : make_request_limit(avg, eligible, max_bucket);
        }
      }
    }
    __syncthreads();
    if (eligible < k_merged_min_paths) { return; }
    auto const slot = tid / warp_size;
    auto const lane = tid % warp_size;
    auto const r0   = static_cast<cudf::size_type>(static_cast<int64_t>(slot) * (rows - 1) / 7);
    auto const next_r0 =
      slot < 7 ? static_cast<cudf::size_type>(static_cast<int64_t>(slot + 1) * (rows - 1) / 7)
               : rows;
    auto r   = r0;
    auto len = offsets[r + 1] - offsets[r];
    if (len == 0) {
      constexpr cudf::size_type k_sample_probe_rows = 64;
      auto const probe_limit = cuda::std::min(next_r0 - r0, k_sample_probe_rows + 1);
      for (cudf::size_type off = 1; off < probe_limit;
           off += static_cast<cudf::size_type>(warp_size)) {
        auto const step = off + static_cast<cudf::size_type>(lane);
        auto const mask = __ballot_sync(
          0xffffffffu, step < probe_limit && offsets[r0 + step + 1] > offsets[r0 + step]);
        if (mask != 0) {
          r   = r0 + off + __ffs(mask) - 1;
          len = offsets[r + 1] - offsets[r];
          break;
        }
      }
    }
    auto const begin  = offsets[r];
    auto const* row   = chars + begin;
    auto const prefix = flat_request_prefix(row, len, limit);
    if (lane == 0) {
      sample_len[slot] = len;
      samples[slot]    = walk_request_row<true>(row, len, limit, prefix);
    }
    __syncthreads();
    if (tid == 0) {
      int64_t max_m          = 0;
      bool complete          = true;
      int64_t max_sample_len = 0;
      for (int i = 0; i < 8; ++i) {
        auto const& s = samples[i];
        if (s.state == request_walk_state::deny || limit.denies(s.count, s.credit)) { return; }
        max_m = cuda::std::max(max_m, s.count);
        complete &= s.state == request_walk_state::complete;
        max_sample_len = cuda::std::max(max_sample_len, sample_len[i]);
      }
      // Defer to exact scan when all samples are empty or far shorter than the longest row.
      if (max_sample_len == 0 || max_sample_len * 2 < out->max_row_bytes) {
        out->min_eligible = 0;
        return;
      }
      if (cap_saturated) {
        if (complete) { out->min_eligible = k_merged_max_paths; }
        return;
      }
      auto const upper = request_threshold(
        request_score(max_m, limit.avg, k_request_credit * max_m, limit.member_cost), limit.avg);
      out->min_eligible = complete && upper <= eligible ? upper : 0;
    }
  }
}

// Each row stays on one thread; a decisive deny stops that thread's walk.
__global__ void scan_exact_admission(input_offsets offsets,
                                     char const* chars,
                                     cudf::size_type rows,
                                     request_limit limit,
                                     request_scan* out)
{
  auto const tidx   = cuda::gpu_thread.index_as<cudf::thread_index_type>(cuda::grid).x;
  auto const stride = cuda::gpu_thread.count_as<cudf::thread_index_type>(cuda::grid);
  int64_t score     = 0;
  for (auto i = tidx; i < rows; i += stride) {
    auto const r     = static_cast<cudf::size_type>(i);
    auto const begin = offsets[r];
    auto const row   = walk_request_row<false>(chars + begin, offsets[r + 1] - begin, limit);
    if (row.state != request_walk_state::complete || limit.denies(row.count, row.credit)) {
      score = INT64_MAX;
      break;
    }
    score =
      cuda::std::max(score, request_score(row.count, limit.avg, row.credit, limit.member_cost));
  }
  using reduce = cub::BlockReduce<int64_t, k_exact_scan_threads>;
  __shared__ typename reduce::TempStorage storage;
  score = reduce(storage).Reduce(score, cuda::maximum{});
  if (threadIdx.x == 0) {
    cuda::atomic_ref<int32_t, cuda::thread_scope_device>{out->min_eligible}.fetch_max(
      request_threshold(score, limit.avg), cuda::memory_order_relaxed);
  }
}

namespace {

// A borrowed trie maps object scopes to name edges and compact output IDs.
// The grouped upload owns all arrays, including descendant IDs killed by first matches.
struct merged_trie_view {
  int32_t const* children_beg;
  int32_t const* children_cnt;
  int32_t const* child_node;
  int32_t const* paths_beg;
  int32_t const* paths_cnt;
  int32_t const* flat_children;
  int32_t const* terminal_ids;
  char const* names;
  int32_t const* subtree_beg;
  int32_t const* subtree_cnt;
  int32_t const* subtree_pids;
  // Flat-order names avoid a slot-ID lookup.
  int32_t const* flat_name_off;
  int32_t const* flat_name_len;
  uint64_t const* flat_name_sig;
  // For multi-child nodes, the length row includes a final sentinel.
  int32_t const* len_prefix;
  std::size_t const* len_prefix_beg;
  int32_t const* max_name_len;
};

// A negative begin means unset; a later duplicate key may revive dead paths, mirroring Spark's
// object scan, which keeps scanning until a field produces output.
// Only the row leader writes; the warp barrier orders these reads before gather.
struct alignas(8) merged_path_out {
  uint64_t range = 0xffffffffu;
  int8_t kind    = 0;
};

constexpr int8_t k_merged_kind_string     = 1;
constexpr int8_t k_merged_kind_subtree    = 2;
constexpr int8_t k_merged_kind_dead       = 3;
constexpr int8_t k_merged_kind_string_raw = 4;
constexpr int8_t k_merged_kind_value_raw  = 5;

constexpr int k_merged_block_size        = 128;
constexpr int k_merged_min_blocks_per_sm = 8;

struct merged_rec_view {
  int32_t begin;
  int32_t end;
  int8_t kind;
};

__device__ __forceinline__ merged_rec_view load_record(merged_path_out const& r)
{
  return {static_cast<int32_t>(r.range), static_cast<int32_t>(r.range >> 32), r.kind};
}

__device__ __forceinline__ void store_record(merged_path_out& r,
                                             int32_t begin,
                                             int32_t end,
                                             int8_t kind)
{
  r = {static_cast<uint32_t>(begin) | (static_cast<uint64_t>(end) << 32), kind};
}

// Two rows per warp fit the same shared memory by using 29 bits for the exclusive end.
struct merged_path_packed {
  uint64_t word = 0xffffffffu;
};
constexpr int64_t k_packed_end_max = (uint64_t{1} << 29) - 1;

__device__ __forceinline__ merged_rec_view load_record(merged_path_packed const& r)
{
  return {static_cast<int32_t>(r.word),
          static_cast<int32_t>((r.word >> 32) & k_packed_end_max),
          static_cast<int8_t>(r.word >> 61)};
}

__device__ __forceinline__ void store_record(merged_path_packed& r,
                                             int32_t begin,
                                             int32_t end,
                                             int8_t kind)
{
  r.word = static_cast<uint32_t>(begin) | (static_cast<uint64_t>(end) << 32) |
           (static_cast<uint64_t>(kind) << 61);
}

// Returns the matching slot ID, not the flat child position, or -1 within the supplied child range.
__device__ __forceinline__ int32_t merged_exact_scan(merged_trie_view const& trie,
                                                     char_range const& raw,
                                                     int32_t from,
                                                     int32_t to)
{
  for (int32_t c = from; c < to; ++c) {
    int32_t const slot = trie.flat_children[c];
    cudf::string_view const cand(trie.names + trie.flat_name_off[c], trie.flat_name_len[c]);
    if (json_parser::match_decoded_name(raw, cand)) { return slot; }
  }
  return -1;
}

// Packs the first and last nonoverlapping bytes, up to four each; equal signatures alone never
// certify equal names. E.g. abcde packs abcd in the low half and e in the high half; there is
// no repeated overlap. Host and device use the same formula.
__host__ __device__ inline uint64_t name_sig(char const* p, int32_t n)
{
  uint64_t sig     = 0;
  int32_t const hn = n < 4 ? n : 4;
  int32_t const tn = n - 4 > hn ? 4 : n > 4 ? n - 4 : 0;
  for (int32_t i = 0; i < hn; ++i) {
    sig |= static_cast<uint64_t>(static_cast<uint8_t>(p[i])) << (i * 8);
  }
  for (int32_t i = 0; i < tn; ++i) {
    sig |= static_cast<uint64_t>(static_cast<uint8_t>(p[n - tn + i])) << (32 + i * 8);
  }
  return sig;
}

// Full byte comparison defends against length-bucket and signature collisions. The raw token is
// required to contain no malformed UTF-8 by the escaped-name gate below, so a plain compare is
// sound: the writer would otherwise replace malformed bytes and diverge from these raw bytes.
__device__ __forceinline__ bool signature_match(merged_trie_view const& trie,
                                                char_range const& raw,
                                                int32_t inner,
                                                int32_t c)
{
  int32_t const cand_len = trie.flat_name_len[c];
  if (cand_len != inner) { return false; }  // bucket drift defense
  char const* cand = trie.names + trie.flat_name_off[c];
  for (int32_t i = 0; i < inner; ++i) {
    if (cand[i] != raw.data()[1 + i]) { return false; }
  }
  return true;
}

/**
 * Certifies byte-identical serialization of a parsed subtree; this is not a JSON validator.
 * Requires double quotes, simple round-trip escapes, compact separators, canonical
 * integers/literals and string bytes the writer copies through: sequences the JDK decoder
 * accepts unchanged that are not astral, since the escaped writer re-emits an astral character
 * as its surrogate-pair escape. Other forms (including floats, -0, Unicode/slash escapes, astral
 * or malformed UTF-8) use the writer, which rewrites them.
 */
// Out-of-line so `merged_named` does not inline `swar_safe_run<true, true>` into the walk or
// materialization body; the bitmask replaces a 64-byte local-memory stack frame with one register.
__device__ __noinline__ bool certify_raw_subtree(char const* data, int32_t len)
{
  bool in_string = false;
  int32_t i      = 0;
  // Track object-key positions in the already-validated structure. A token holding malformed
  // UTF-8 cannot be borrowed raw: the writer rewrites it to U+FFFD, so such subtrees fail the
  // raw gate below rather than serializing byte-identically.
  static_assert(MAX_JSON_NESTING_DEPTH <= 64);
  uint64_t kind_mask  = 0ULL;
  int32_t stack_top   = 0;
  bool expect_obj_key = false;
  while (i < len) {
    char const b = data[i];
    if (in_string) {
      if (b == '\\') {
        // Only \" \\ \b \f \n \r \t round-trip; \/ and \u fall back.
        if (i + 1 >= len) { return false; }
        char const e = data[i + 1];
        bool const canonical =
          e == '"' || e == '\\' || e == 'b' || e == 'f' || e == 'n' || e == 'r' || e == 't';
        if (!canonical) { return false; }
        i += 2;  // consume backslash + escape char
      } else if (b == '"') {
        in_string = false;
        ++i;
      } else if (static_cast<uint8_t>(b) < 0x20) {
        return false;
      } else if (static_cast<uint8_t>(b) < 0x80) {
        // run >= 1 for an ASCII lead: data[i] is safe because the aligned head load masks bytes
        // before the cursor; the outer scanner consumes the stop byte. StopOnHighBit bounds the
        // run strictly to ASCII bytes (< 0x80), so no malformed or astral UTF-8 can occur in it.
        char_range_reader r{char_range(data + i, len - i)};
        int const run = json_parser::swar_safe_run<true, true>(r, nullptr, '"', false);
        i += run;
        if (i >= len) { return false; }  // unterminated string: parse would have failed
        continue;                        // scalar decisions handle the stop byte
      } else {
        // A high-bit lead classifies here: astral or malformed bytes the writer rewrites
        // reject, a valid 2/3-byte sequence advances one sequence per turn, so the scan can
        // never stick on a byte (the pre-fix hang when the stop run came back zero).
        auto const sequence = detail::utf8::classify_utf8_sequence(char_range(data + i, len - i));
        if (sequence.malformed || sequence.length == 4) { return false; }
        i += sequence.length;
        if (i >= len) { return false; }  // unterminated string: parse would have failed
        continue;                        // scalar decisions handle the stop byte
      }
      continue;
    }
    if (expect_obj_key) {
      // Only a quoted key or an immediate `{"}` empty-object close is canonical.
      if (b != '"' && !(b == '}' && i > 0 && data[i - 1] == '{')) { return false; }
    }
    if (b == '"') {
      expect_obj_key = false;  // this quote opens the key itself when the gate passed
      in_string      = true;
      ++i;
    } else if (b == '{' || b == '[') {
      // Track whether a comma must precede an object key.
      if (stack_top >= MAX_JSON_NESTING_DEPTH) {
        return false;  // deeper than the parser's own cap — uncertified, not parseable input
      }
      uint64_t const bit = uint64_t{1} << stack_top++;
      kind_mask          = (b == '{') ? (kind_mask | bit) : (kind_mask & ~bit);
      expect_obj_key     = (b == '{');
      ++i;
    } else if (b == '}' || b == ']') {
      if (stack_top == 0) { return false; }  // unbalanced — parse would have failed
      bool const was_object = ((kind_mask >> --stack_top) & 1ULL) != 0ULL;
      if ((b == '}') != was_object) { return false; }  // mismatched closer
      expect_obj_key = false;
      ++i;
    } else if (b == ',' || b == ':') {
      // The parent container determines whether a comma requires an object key.
      if (b == ',') {
        if (stack_top == 0) { return false; }  // top-level comma — parse would have failed
        expect_obj_key = ((kind_mask >> (stack_top - 1)) & 1ULL) != 0ULL;
      }
      ++i;
    } else if ((b >= '0' && b <= '9') || b == '-') {
      // Ints only (no float, no -0, no leading zero).
      int32_t const beg = i;
      while (i < len) {
        char const nb = data[i];
        if ((nb >= '0' && nb <= '9') || nb == '.' || nb == 'e' || nb == 'E' || nb == '+' ||
            nb == '-') {
          ++i;
        } else {
          break;
        }
      }
      int32_t digits_beg = beg;
      if (data[digits_beg] == '-') { ++digits_beg; }
      int32_t const digits_len = i - digits_beg;
      if (digits_len == 0) { return false; }  // bare `-`
      for (int32_t j = digits_beg; j < i; ++j) {
        if (data[j] < '0' || data[j] > '9') { return false; }  // float/exponent
      }
      if (digits_len > 1 && data[digits_beg] == '0') { return false; }  // leading zero
      if (data[beg] == '-' && digits_len == 1 && data[digits_beg] == '0') {
        return false;  // literal `-0` rewrites to `0`; `-1`..`-9` are verbatim
      }
    } else if ((b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z')) {
      int32_t const beg = i;
      while (i < len) {
        char const lb = data[i];
        if ((lb >= 'a' && lb <= 'z') || (lb >= 'A' && lb <= 'Z')) {
          ++i;
        } else {
          break;
        }
      }
      int32_t const run_len = i - beg;
      bool const is_literal =
        (run_len == 4 && data[beg] == 't' && data[beg + 1] == 'r' && data[beg + 2] == 'u' &&
         data[beg + 3] == 'e') ||
        (run_len == 5 && data[beg] == 'f' && data[beg + 1] == 'a' && data[beg + 2] == 'l' &&
         data[beg + 3] == 's' && data[beg + 4] == 'e') ||
        (run_len == 4 && data[beg] == 'n' && data[beg + 1] == 'u' && data[beg + 2] == 'l' &&
         data[beg + 3] == 'l');
      if (!is_literal) { return false; }
    } else {
      // Other bytes either normalize on write or fail the parser grammar.
      return false;
    }
  }
  return !in_string;
}

// Out-of-line cold subtree serializer: keeps the ~250 KB emitter out of the merged walk kernel's
// hot instruction-cache working set without spilling caller state (value parameters only).
__device__ __noinline__ cuda::std::pair<bool, cudf::size_type> emit_merged_subtree(
  char const* data, cudf::size_type len, char* dest)
{
  json_parser emitter{char_range{data, len}};
  emitter.next_token();
  auto const result = emitter.copy_current_structure(dest);
  return {result.first, static_cast<cudf::size_type>(result.second)};
}

// One member scan uses the parser's matcher for one child, or bucket-filtered exact matching.
// Advances one object-member token; returns its slot or -1, leaving END_OBJECT/ERROR in the parser.
// The caller must inspect the token before treating -1 as an unmatched name or reading its value.
// All width lanes in mask must call uniformly with identical p, trie, and node.
__device__ __forceinline__ int32_t merged_scan_member(json_parser_impl<true>& p,
                                                      merged_trie_view const& trie,
                                                      int32_t node,
                                                      int row_lane,
                                                      int group_base,
                                                      int width,
                                                      unsigned mask,
                                                      bool needs_utf8_name_check)
{
  int32_t const beg = trie.children_beg[node];
  int32_t const cnt = trie.children_cnt[node];
  if (cnt == 1) {
    int32_t const slot = trie.flat_children[beg];
    cudf::string_view const first_name(trie.names + trie.flat_name_off[beg],
                                       trie.flat_name_len[beg]);
    bool const matched = p.parse_next_token_with_matching(first_name);
    // The parser's match flag is only meaningful for a FIELD_NAME token.
    if (json_token::FIELD_NAME == p.get_current_token() && matched) { return slot; }
    return -1;
  }

  // With multiple candidates the parser's match flag is useless, so scan all of them after
  // parsing the FIELD_NAME token; a single candidate lets the parser match during tokenization.
  p.next_token();
  if (json_token::FIELD_NAME != p.get_current_token() || cnt == 0) { return -1; }

  // Escaped names need decoded comparison. When every trie name is pure ASCII, any raw name with
  // bytes >= 0x80 (valid or malformed UTF-8) fails both raw and decoded compares, so malformed
  // UTF-8 only needs checking when a trie name itself carries non-ASCII bytes.
  char_range const raw  = p.current_range();
  int32_t const tok_len = raw.size();  // raw, incl. quotes
  if (tok_len < 2 || p.current_token_is_escaped_field_name() ||
      (needs_utf8_name_check && detail::utf8::contains_malformed_utf8(raw))) {
    return merged_exact_scan(trie, raw, beg, beg + cnt);
  }

  int32_t const inner = tok_len - 2;

  if (inner > trie.max_name_len[node]) { return -1; }
  // Length-sorted children occupy [beg + row[L], beg + row[L+1]).
  int32_t const* row = trie.len_prefix + trie.len_prefix_beg[node];
  int32_t const lo   = beg + row[inner];
  int32_t const hi   = beg + row[inner + 1];
  if (lo == hi) { return -1; }

  if (lo + 1 < hi) {
    // Signature filters only; full raw-byte comparison decides every match.
    uint64_t const sig = name_sig(raw.data() + 1, inner);
    if (hi - lo <= 4) {
      for (int32_t c = lo; c < hi; ++c) {
        if (trie.flat_name_sig[c] != sig) { continue; }
        if (signature_match(trie, raw, inner, c)) { return trie.flat_children[c]; }
      }
      return -1;
    }
    for (int32_t base = lo; base < hi; base += width) {
      int32_t const c = base + row_lane;
      bool const hit =
        c < hi && trie.flat_name_sig[c] == sig && signature_match(trie, raw, inner, c);
      unsigned const hits = (__ballot_sync(mask, hit) & mask) >> group_base;
      if (hits != 0) { return trie.flat_children[base + __ffs(hits) - 1]; }
    }
    return -1;
  }
  // Singleton buckets skip signature loads and compare the only candidate.
  if (signature_match(trie, raw, inner, lo)) { return trie.flat_children[lo]; }
  return -1;
}

// One trie walk per row group. All its lanes parse in lockstep; only its leader records
// intervals. First matches own their subtree even for nulls or missing descendants.
template <int max_trie_depth, int R>
__launch_bounds__(k_merged_block_size, k_merged_min_blocks_per_sm) JNI_KERNEL
  void get_json_object_kernel_merged_named(cudf::column_device_view input,
                                           cudf::device_span<json_path_processing_data> paths,
                                           merged_trie_view trie,
                                           int8_t* depth_error,
                                           bool needs_utf8_name_check)
{
  using record        = cuda::std::conditional_t<R == 1, merged_path_out, merged_path_packed>;
  constexpr int width = warp_size / R;
  auto const row      = static_cast<cudf::size_type>(
    cuda::gpu_thread.index_as<cudf::thread_index_type>(cuda::grid).x / width);
  if (row >= input.size()) { return; }
  auto const lane     = threadIdx.x % warp_size;
  auto const row_lane = lane % width;
  auto const mask     = width == 32 ? 0xffffffffu : (0xffffu << ((lane / width) * width));
  auto const count    = static_cast<int32_t>(paths.size());
  extern __shared__ __align__(8) unsigned char records[];
  auto* const out  = reinterpret_cast<record*>(records) + (threadIdx.x / width) * count;
  bool const owner = row_lane == 0;
  auto const str = input.is_null(row) ? cudf::string_view{} : input.element<cudf::string_view>(row);
  if (str.size_bytes() == 0) {
    for (int32_t i = row_lane; i < count; i += width) {
      paths[i].out_stringviews[row] = {nullptr, 0};
    }
    return;
  }
  if (owner) {
    for (int32_t i = 0; i < count; ++i) {
      out[i] = record{};
    }
  }

  json_parser_impl<true> p{char_range{str}};
  p.enable_warp_cooperative_skip(static_cast<int>(lane), width, mask);
  auto const offset = [&] { return static_cast<int32_t>(p.current_range().data() - str.data()); };
  auto const record_slot = [&](int32_t slot, int32_t begin, int32_t end, int8_t kind) {
    for (int32_t i = 0; i < trie.paths_cnt[slot]; ++i) {
      auto& rec      = out[trie.terminal_ids[trie.paths_beg[slot] + i]];
      auto const old = load_record(rec);
      if (old.begin < 0) { store_record(rec, begin, end, kind); }
    }
  };
  auto const kill = [&](int32_t slot) {
    for (int32_t i = 0; i < trie.subtree_cnt[slot]; ++i) {
      auto& rec = out[trie.subtree_pids[trie.subtree_beg[slot] + i]];
      if (load_record(rec).begin < 0) { store_record(rec, -1, 0, k_merged_kind_dead); }
    }
  };
  // Defer subtree raw certification to the parallel materialization loop so `owner` does not
  // stall the row group or pull `certify_raw_subtree` into the walk's hot I-cache working set.
  auto const record_subtree = [&](int32_t slot, int32_t begin, int32_t end) {
    record_slot(slot, begin, end, k_merged_kind_subtree);
  };
  bool valid = true;
  if (p.next_token() != json_token::START_OBJECT) {
    valid = p.try_skip_children();
  } else {
    struct frame {
      int32_t node, parent_slot, begin;
    };
    frame stack[max_trie_depth];
    int sp = 0, node = 0;
    while (true) {
      auto const slot  = merged_scan_member(p,
                                           trie,
                                           node,
                                           static_cast<int>(row_lane),
                                           static_cast<int>(lane - row_lane),
                                           width,
                                           mask,
                                           needs_utf8_name_check);
      auto const token = p.get_current_token();
      if (token == json_token::ERROR) {
        valid = false;
        break;
      }
      if (token == json_token::END_OBJECT) {
        if (sp == 0) { break; }
        auto const fr = stack[--sp];
        if (owner) {
          if (trie.paths_cnt[fr.parent_slot] != 0) {
            record_subtree(fr.parent_slot, fr.begin, offset() + 1);
          }
          // An exhausted child kills its unmatched paths, not its siblings.
          for (int32_t i = 0; i < trie.children_cnt[node]; ++i) {
            kill(trie.flat_children[trie.children_beg[node] + i]);
          }
        }
        node = fr.node;
        continue;
      }
      auto const value = p.next_token();
      if (value == json_token::ERROR) {
        valid = false;
        break;
      }
      if (slot < 0) {
        if (!p.try_skip_children()) {
          valid = false;
          break;
        }
        continue;
      }
      auto const child = trie.child_node[slot];
      auto const begin = offset();
      if (value == json_token::START_OBJECT && child >= 0 && trie.children_cnt[child] > 0) {
        if (sp == max_trie_depth) {
          valid = false;
          break;
        }
        stack[sp++] = {node, slot, begin};
        node        = child;
        continue;
      }
      bool const container = value == json_token::START_OBJECT || value == json_token::START_ARRAY;
      if (container && !p.try_skip_children()) {
        valid = false;
        break;
      }
      if (owner) {
        if (value != json_token::VALUE_NULL && trie.paths_cnt[slot] != 0) {
          if (container) {
            record_subtree(slot, begin, offset() + 1);
          } else {
            auto const end = begin + static_cast<int32_t>(p.current_range().size());
            int8_t kind    = 0;
            if (value == json_token::VALUE_STRING) {
              // Raw borrowing requires bytes the writer copies through: no backslash escapes and
              // no malformed UTF-8. Lone surrogates arise only from `\uXXXX` escapes, so any
              // escape-free string is surrogate-safe and escaped strings check in materialization.
              kind = (!p.current_token_is_escaped_string() &&
                      !detail::utf8::contains_malformed_utf8(p.current_range()))
                       ? k_merged_kind_string_raw
                       : k_merged_kind_string;
            } else if (value == json_token::VALUE_TRUE || value == json_token::VALUE_FALSE ||
                       (value == json_token::VALUE_NUMBER_INT &&
                        !(end - begin == 2 && str.data()[begin] == '-' &&
                          str.data()[begin + 1] == '0'))) {
              kind = k_merged_kind_value_raw;
            }
            record_slot(slot, begin, end, kind);
          }
        }
        if (container || value == json_token::VALUE_NULL || child >= 0) { kill(slot); }
      }
    }
  }
  if (__shfl_sync(mask, static_cast<int>(p.max_nesting_depth_exceeded()), 0, width)) {
    // The general route throws on any depth wall for the row, so the merged walk must too;
    // exempting dead records would make results depend on the batch's routing.
    if (owner) { set_device_flag(depth_error); }
    valid = false;
  }
  valid = __shfl_sync(mask, static_cast<int>(valid), 0, width) != 0;
  __syncwarp(mask);
  for (int32_t i = row_lane; i < count; i += width) {
    auto const& path = paths[i];
    auto const rec   = load_record(out[i]);
    if (!valid || rec.begin < 0) {
      path.out_stringviews[row] = {nullptr, 0};
      continue;
    }
    // Use this path's offsets: retry slots can differ even for the same input row.
    auto const base      = path.offsets[row];
    char* const dest     = path.out_buf + (base - path.base_offset);
    char const* chars    = dest;
    auto const value     = char_range{str.data() + rec.begin, rec.end - rec.begin};
    cudf::size_type size = 0;
    bool ok              = true;
    // Borrow raw bytes through gather; a valid empty string still has a non-null pointer.
    // Check malformed UTF-8 on matched unescaped string leaves here across all row-group lanes
    // rather than tracking high bits on every skipped token during the walk.
    if (rec.kind == k_merged_kind_string_raw &&
        !detail::utf8::contains_malformed_utf8(value.data() + 1, value.size() - 2)) {
      chars = value.data() + 1;
      size  = value.size() - 2;
    } else if (rec.kind == k_merged_kind_value_raw ||
               (rec.kind == k_merged_kind_subtree &&
                certify_raw_subtree(value.data(), value.size()))) {
      chars = value.data();
      size  = value.size();
    } else if (rec.kind == k_merged_kind_string) {
      // Strings with escapes or malformed UTF-8 decode here; a lone `\uXXXX` surrogate nulls
      // just this (row, path) before writing any bytes, matching the general route.
      if (value.size() >= 8 && detail::cold_fmt::raw_string_has_lone_surrogate(
                                 value.data() + 1, value.size() - 1, value.data()[0])) {
        ok   = false;
        size = 0;
      } else {
        char_range_reader reader{value};
        size = json_parser::write_string<escape_style::UNESCAPED>(reader, dest);
      }
    } else {
      auto const result = emit_merged_subtree(value.data(), value.size(), dest);
      ok                = result.first;
      size              = result.second;
    }
    auto const oob = size > path.offsets[row + 1] - base;
    if (oob) { set_device_flag(path.has_out_of_bound); }
    path.out_stringviews[row] = {ok ? chars : nullptr, (ok || oob) ? size : 0};
  }
}

// Host offsets accompany one aligned upload; each section has its native alignment.
struct merged_group_plan {
  std::vector<uint8_t> h_blob;
  std::array<std::size_t, 17> offsets;
  merged_trie_view view{};
  int32_t num_paths;
  int max_trie_depth;
  bool has_non_ascii_names{false};
};

merged_group_plan build_merged_named_plan(path_batch const& paths,
                                          std::vector<std::size_t> const& indices,
                                          int max_trie_depth)
{
  JNI_EXPECTS(indices.size() <= k_merged_max_paths, "Too many paths in the merged trie");
  struct slot_rec {
    std::string_view name;
    int32_t child = -1;
    std::vector<int32_t> terminals, descendants;
  };
  std::vector<slot_rec> slots;
  std::vector<std::vector<int32_t>> nodes(1);
  for (std::size_t i = 0; i < indices.size(); ++i) {
    auto const path = paths[indices[i]];
    JNI_EXPECTS(!path.empty() && path.size() <= static_cast<std::size_t>(max_trie_depth),
                "Invalid depth in the merged trie");
    int32_t node = 0;
    for (std::size_t d = 0; d < path.size(); ++d) {
      auto const& [type, name, index] = path[d];
      JNI_EXPECTS(type == path_instruction_type::NAMED, "The merged trie requires named paths");
      auto const& children = nodes[node];
      auto const it        = std::find_if(
        children.begin(), children.end(), [&](int32_t child) { return slots[child].name == name; });
      int32_t slot = it == children.end() ? -1 : *it;
      if (slot < 0) {
        slot = static_cast<int32_t>(slots.size());
        nodes[node].push_back(slot);
        slots.push_back({name, -1, {}, {}});
      }
      auto& rec = slots[slot];
      rec.descendants.push_back(static_cast<int32_t>(i));
      if (d + 1 == path.size()) {
        rec.terminals.push_back(static_cast<int32_t>(i));
      } else {
        if (rec.child < 0) {
          rec.child = static_cast<int32_t>(nodes.size());
          nodes.emplace_back();
        }
        node = rec.child;
      }
    }
  }
  std::vector<int32_t> children_beg, children_cnt, flat_children, flat_name_off, flat_name_len;
  std::vector<int32_t> child_node(slots.size()), paths_beg(slots.size()), paths_cnt(slots.size()),
    subtree_beg(slots.size()), subtree_cnt(slots.size());
  std::vector<int32_t> terminal_ids, subtree_pids;
  std::string names;
  std::vector<uint64_t> flat_name_sig;
  std::vector<int32_t> len_prefix, max_name_len;
  std::vector<std::size_t> len_prefix_beg;
  for (auto& children : nodes) {
    std::stable_sort(children.begin(), children.end(), [&](int32_t a, int32_t b) {
      return slots[a].name.size() < slots[b].name.size();
    });
    children_beg.push_back(static_cast<int32_t>(flat_children.size()));
    children_cnt.push_back(static_cast<int32_t>(children.size()));
    len_prefix_beg.push_back(len_prefix.size());
    max_name_len.push_back(
      children.size() <= 1 ? 0 : static_cast<int32_t>(slots[children.back()].name.size()));
    if (children.size() > 1) {
      // Row[L] counts children shorter than L. Size by node to bound long-name metadata.
      std::size_t len = 0;
      for (std::size_t c = 0; c < children.size(); ++c) {
        auto const end = slots[children[c]].name.size() + 1;
        len_prefix.insert(len_prefix.end(), end - len, static_cast<int32_t>(c));
        len = end;
      }
      len_prefix.push_back(static_cast<int32_t>(children.size()));
    }
    for (auto const s : children) {
      auto const& slot = slots[s];
      flat_children.push_back(s);
      flat_name_off.push_back(static_cast<int32_t>(names.size()));
      flat_name_len.push_back(static_cast<int32_t>(slot.name.size()));
      names += slot.name;
      flat_name_sig.push_back(name_sig(slot.name.data(), flat_name_len.back()));
      child_node[s]           = slot.child;
      auto const append_paths = [](std::vector<int32_t>& ids,
                                   std::vector<int32_t> const& selected,
                                   int32_t& begin,
                                   int32_t& count) {
        begin = static_cast<int32_t>(ids.size());
        count = static_cast<int32_t>(selected.size());
        ids.insert(ids.end(), selected.begin(), selected.end());
      };
      append_paths(terminal_ids, slot.terminals, paths_beg[s], paths_cnt[s]);
      append_paths(subtree_pids, slot.descendants, subtree_beg[s], subtree_cnt[s]);
    }
  }
  bool const has_non_ascii = std::any_of(
    names.begin(), names.end(), [](char c) { return static_cast<unsigned char>(c) >= 0x80; });
  merged_group_plan plan{
    {}, {}, {}, static_cast<int32_t>(indices.size()), max_trie_depth, has_non_ascii};
  struct section {
    void const* data;
    std::size_t size, alignment;
  };
  auto const bytes_of = [](auto const& v) {
    using T = std::remove_reference_t<decltype(v[0])>;
    return section{v.data(), v.size() * sizeof(T), alignof(T)};
  };
  auto const sections = std::array{bytes_of(children_beg),
                                   bytes_of(children_cnt),
                                   bytes_of(child_node),
                                   bytes_of(paths_beg),
                                   bytes_of(paths_cnt),
                                   bytes_of(flat_children),
                                   bytes_of(terminal_ids),
                                   bytes_of(names),
                                   bytes_of(subtree_beg),
                                   bytes_of(subtree_cnt),
                                   bytes_of(subtree_pids),
                                   bytes_of(flat_name_off),
                                   bytes_of(flat_name_len),
                                   bytes_of(flat_name_sig),
                                   bytes_of(len_prefix),
                                   bytes_of(len_prefix_beg),
                                   bytes_of(max_name_len)};
  std::size_t total   = 0;
  for (std::size_t i = 0; i < sections.size(); ++i) {
    auto const alignment = sections[i].alignment;
    total                = (total + alignment - 1) & ~(alignment - 1);
    plan.offsets[i]      = total;
    total += sections[i].size;
  }
  plan.h_blob.resize(total);
  for (std::size_t i = 0; i < sections.size(); ++i) {
    auto const [data, bytes, alignment] = sections[i];
    if (bytes != 0) { std::memcpy(plan.h_blob.data() + plan.offsets[i], data, bytes); }
  }
  return plan;
}

void bind_merged_plan_view(merged_group_plan& plan, uint8_t const* base)
{
  auto const& s   = plan.offsets;
  auto const ints = [&](int i) { return reinterpret_cast<int32_t const*>(base + s[i]); };
  plan.view       = {ints(0),
                     ints(1),
                     ints(2),
                     ints(3),
                     ints(4),
                     ints(5),
                     ints(6),
                     reinterpret_cast<char const*>(base + s[7]),
                     ints(8),
                     ints(9),
                     ints(10),
                     ints(11),
                     ints(12),
                     reinterpret_cast<uint64_t const*>(base + s[13]),
                     ints(14),
                     reinterpret_cast<std::size_t const*>(base + s[15]),
                     ints(16)};
}

// Both kernels require the bound trie and group-ordered path data through completion.
void launch_merged_named(cudf::column_device_view const& input,
                         cudf::device_span<json_path_processing_data> paths,
                         merged_group_plan const& plan,
                         int64_t max_row_size,
                         int8_t* depth_error,
                         int* rows_per_warp_out,
                         cuda::stream_ref stream)
{
  constexpr auto warps = k_merged_block_size / warp_size;
  static_assert(warps * k_merged_max_paths * sizeof(merged_path_out) <= 48 * 1'024);
  static_assert(sizeof(merged_path_out) == 2 * sizeof(merged_path_packed));
  auto const rows = static_cast<std::size_t>(input.size());
  auto const smem = warps * plan.num_paths * sizeof(merged_path_out);
  int device = 0, sms = 0;
  JNI_CUDA_TRY(cudaGetDevice(&device));
  JNI_CUDA_TRY(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
  // Two rows per warp pay off after one estimated walk round, if row offsets fit 29 bits.
  bool const pair_rows =
    rows > sms * warps * k_merged_min_blocks_per_sm && max_row_size <= k_packed_end_max;
  auto const launch = [&]<int Depth, int R>() {
    if (rows_per_warp_out != nullptr) { *rows_per_warp_out = R; }
    auto const blocks = (rows + R * warps - 1) / (R * warps);
    get_json_object_kernel_merged_named<Depth, R>
      <<<blocks, k_merged_block_size, smem, stream.get()>>>(
        input, paths, plan.view, depth_error, plan.has_non_ascii_names);
    JNI_CHECK_CUDA(stream.get());
  };
  if (plan.max_trie_depth == k_merged_max_depth) {
    if (pair_rows) {
      launch.template operator()<k_merged_max_depth, 2>();
    } else {
      launch.template operator()<k_merged_max_depth, 1>();
    }
  } else {
    if (pair_rows) {
      launch.template operator()<k_merged_deep_max_depth, 2>();
    } else {
      launch.template operator()<k_merged_deep_max_depth, 1>();
    }
  }
}

// Per-path codes survive retry compaction; a different evaluator can exceed measured slots.
struct grouped_routes {
  std::vector<char> codes;
  std::vector<std::size_t> general;
  std::vector<std::size_t> merged;
  bool deep = false;
};

int named_depth(cudf::host_span<std::tuple<path_instruction_type, std::string, int32_t> const> path)
{
  return path.size() <= k_merged_deep_max_depth &&
             std::all_of(
               path.begin(),
               path.end(),
               [](auto const& op) { return std::get<0>(op) == path_instruction_type::NAMED; })
           ? static_cast<int>(path.size())
           : 0;
}

// Preserve batch order within each family. A deep group must qualify before absorbing shallow.
grouped_routes plan_routes(path_batch const& paths,
                           cudf::size_type rows,
                           bool last_non_null,
                           std::size_t min_eligible)
{
  grouped_routes plan{std::vector<char>(paths.size()), {}, {}, false};
  std::vector<std::size_t> deep;
  for (std::size_t i = 0; i < paths.size(); ++i) {
    auto const depth = last_non_null || rows < k_min_rows_per_family ? 0 : named_depth(paths[i]);
    if (depth == 0 || plan.merged.size() + deep.size() == k_merged_max_paths) {
      plan.general.push_back(i);
    } else if (depth > k_merged_max_depth) {
      deep.push_back(i);
    } else {
      plan.merged.push_back(i);
    }
  }
  if (deep.size() >= std::max<std::size_t>(k_deep_merged_min_paths, min_eligible)) {
    plan.deep = true;
    plan.merged.insert(plan.merged.end(), deep.begin(), deep.end());
    for (auto const i : deep) {
      plan.codes[i] = 2;
    }
  } else {
    plan.general.insert(plan.general.end(), deep.begin(), deep.end());
  }
  if (!plan.deep && plan.merged.size() < min_eligible) {
    plan.general.insert(plan.general.end(), plan.merged.begin(), plan.merged.end());
    plan.merged.clear();
  }
  for (auto const i : plan.merged) {
    if (plan.codes[i] == 0) { plan.codes[i] = 1; }
  }
  return plan;
}

// Mixed launch data stays live until readback has ordered both streams.
struct grouped_upload {
  cuda::host_buffer<std::byte> host;
  cuda::device_buffer<std::byte> device;
};

cuda::stream_ref borrow_fork_stream(cuda::device_ref device)
{
  // Keep pools alive through driver teardown, like libcudf's stream pool registry.
  static auto* pools = new std::map<int, rmm::cuda_stream_pool>;
  static std::mutex mutex;
  std::lock_guard lock{mutex};
  auto const [it, inserted] = pools->try_emplace(
    device.get(), rmm::cuda_stream_pool::default_size, rmm::cuda_stream::flags::non_blocking);
  return it->second.get_stream();
}

std::optional<grouped_upload> launch_grouped(
  cudf::column_device_view const& input,
  path_batch const& paths,
  grouped_routes const& routes,
  std::vector<json_path_processing_data> const& host_paths,
  int8_t* depth_error,
  bool use_last_non_null,
  int64_t max_row_size,
  int* rows_per_warp_out,
  cuda::stream_ref stream)
{
  auto const has_wildcard = [&](std::vector<std::size_t> const& indices) {
    for (auto const i : indices) {
      for (auto const& op : paths[i]) {
        if (std::get<0>(op) == path_instruction_type::WILDCARD) { return true; }
      }
    }
    return false;
  };
  auto const general_has_wildcard = has_wildcard(routes.general);
  auto const mr                   = cudf::get_current_device_resource_ref();
  if (routes.merged.empty()) {
    rmm::device_uvector<json_path_processing_data> data(host_paths.size(), stream, mr);
    JNI_CUDA_TRY(cudf_spark_jni::memcpy_async(
      data.data(), host_paths.data(), std::span{host_paths}.size_bytes(), stream));
    kernel_launcher::exec(
      input, data, depth_error, use_last_non_null, general_has_wildcard, stream);
    return std::nullopt;
  }
  auto const depth         = routes.deep ? k_merged_deep_max_depth : k_merged_max_depth;
  auto plan                = build_merged_named_plan(paths, routes.merged, depth);
  constexpr auto alignment = alignof(json_path_processing_data);
  auto const group_begin   = (plan.h_blob.size() + alignment - 1) & ~(alignment - 1);
  auto const bytes         = group_begin + host_paths.size() * sizeof(json_path_processing_data);
  cuda::host_buffer<std::byte> host(
    stream, cudf::get_pinned_memory_resource(), bytes, cuda::no_init);
  cuda::device_buffer<std::byte> device(stream, mr, bytes, cuda::no_init);
  std::memcpy(host.data(), plan.h_blob.data(), plan.h_blob.size());
  auto* h               = host.data() + group_begin;
  auto* d               = reinterpret_cast<json_path_processing_data*>(device.data() + group_begin);
  auto const pack_group = [&](std::vector<std::size_t> const& indices) {
    auto const span = cudf::device_span<json_path_processing_data>{d, indices.size()};
    for (auto const i : indices) {
      std::memcpy(h, &host_paths[i], sizeof(host_paths[i]));
      h += sizeof(host_paths[i]);
    }
    d += indices.size();
    return span;
  };
  auto const merged  = pack_group(routes.merged);
  auto const general = pack_group(routes.general);
  cudf_spark_jni::sync_on_throw(stream, [&] {
    JNI_CUDA_TRY(cudf_spark_jni::memcpy_async(device.data(), host.data(), bytes, stream));
    bind_merged_plan_view(plan, reinterpret_cast<uint8_t const*>(device.data()));
    if (general.empty()) {
      launch_merged_named(
        input, merged, plan, max_row_size, depth_error, rows_per_warp_out, stream);
    } else {
      auto const fork = borrow_fork_stream(stream.device());
      fork.wait(stream);
      // The fork stream is not drained by the enclosing guard, so it needs its own.
      cudf_spark_jni::sync_on_throw(fork, [&] {
        launch_merged_named(
          input, merged, plan, max_row_size, depth_error, rows_per_warp_out, stream);
        kernel_launcher::exec(
          input, general, depth_error, use_last_non_null, general_has_wildcard, fork);
        stream.wait(fork);
      });
    }
  });
  return grouped_upload{std::move(host), std::move(device)};
}

using row_pair = cuda::std::pair<char const*, cudf::size_type>;

// One descriptor per checked path. Pair bytes may borrow either input or scratch.
struct output_segment {
  row_pair const* pairs;
  cudf::bitmask_type* mask;
  unsigned long long bytes{};
  cudf::size_type valid{};
  std::byte* offsets{};
  char* chars{};
  cudf::data_type offset_type{};
};

// Only the invalid-row pass reads materialized strings instead of pairs.
struct rebuild_segment {
  std::byte const* src_offsets{};
  char const* src_chars{};
  cudf::bitmask_type const* src_mask{};
  cudf::bitmask_type* mask{};
  unsigned long long bytes{};
  cudf::size_type valid{};
  std::byte* offsets{};
  char* chars{};
  cudf::data_type src_offset_type{};
  cudf::data_type offset_type{};
};

__device__ inline int64_t load_offset(cudf::data_type type,
                                      std::byte const* base,
                                      cudf::size_type row)
{
  return type.id() == cudf::type_id::INT64 ? reinterpret_cast<int64_t const*>(base)[row]
                                           : reinterpret_cast<int32_t const*>(base)[row];
}

struct gather_source {
  __device__ static cuda::std::pair<bool, cudf::size_type> measure(output_segment const& col,
                                                                   cudf::size_type row)
  {
    auto const pair = col.pairs[row];
    return {pair.first != nullptr, pair.second};
  }
  __device__ static cudf::size_type size_at(output_segment const& col, cudf::size_type row)
  {
    return col.pairs[row].second;
  }
  __device__ static char const* src_at(output_segment const& col, cudf::size_type row)
  {
    return col.pairs[row].first;
  }
};

struct rebuild_source {
  int8_t const* invalid{};

  __device__ cuda::std::pair<bool, cudf::size_type> measure(rebuild_segment const& col,
                                                            cudf::size_type row) const
  {
    if (invalid[row] != 0 || !cudf::bit_value_or(col.src_mask, row, true)) { return {false, 0}; }
    auto const begin = load_offset(col.src_offset_type, col.src_offsets, row);
    auto const end   = load_offset(col.src_offset_type, col.src_offsets, row + 1);
    return {true, static_cast<cudf::size_type>(end - begin)};
  }
  __device__ cudf::size_type size_at(rebuild_segment const& col, cudf::size_type row) const
  {
    return measure(col, row).second;
  }
  // Zero-byte columns never reach Batched memcpy, so src_chars is non-null here.
  __device__ char const* src_at(rebuild_segment const& col, cudf::size_type row) const
  {
    return col.src_chars + load_offset(col.src_offset_type, col.src_offsets, row);
  }
};

constexpr int output_block_size = 256;

// Each block owns whole mask words; the descriptors start with zeroed totals.
template <typename Segment, typename Source>
JNI_KERNEL void measure_output(
  Segment* cols, Source source, int64_t tiles, cudf::size_type rows, int tiles_per_path)
{
  using reduce = cub::BlockReduce<unsigned long long, output_block_size>;
  __shared__ reduce::TempStorage temp;
  auto const block_idx = cuda::block.index_as<cudf::thread_index_type>(cuda::grid).x;
  auto const stride    = cuda::block.count_as<cudf::thread_index_type>(cuda::grid);
  for (auto tile = block_idx; tile < tiles; tile += stride) {
    auto& col = cols[tile / tiles_per_path];
    auto const row =
      static_cast<cudf::size_type>((tile % tiles_per_path) * output_block_size + threadIdx.x);
    auto const [is_valid, len] =
      row < rows ? source.measure(col, row) : cuda::std::pair<bool, cudf::size_type>{false, 0};
    auto const mask = __ballot_sync(0xffffffffu, is_valid);
    if (row < rows && threadIdx.x % warp_size == 0) { col.mask[row / warp_size] = mask; }
    auto const bytes = reduce(temp).Sum(static_cast<unsigned long long>(len));
    __syncthreads();
    auto const valid = reduce(temp).Sum(static_cast<unsigned long long>(is_valid));
    __syncthreads();
    if (threadIdx.x == 0) {
      cuda::atomic_ref<unsigned long long, cuda::thread_scope_device>{col.bytes}.fetch_add(
        bytes, cuda::memory_order_relaxed);
      cuda::atomic_ref<cudf::size_type, cuda::thread_scope_device>{col.valid}.fetch_add(
        static_cast<cudf::size_type>(valid), cuda::memory_order_relaxed);
    }
  }
}

// Gather writes accepted or retried paths. Rebuild visits all outputs in order.
template <typename Segment, typename Source>
void build_output_segments(Segment* host,
                           int64_t n,
                           Segment* d,
                           Source source,
                           cudf::size_type rows,
                           cuda::stream_ref stream,
                           cuda::mr::device_resource_ref mr,
                           std::span<std::unique_ptr<cudf::column>> out,
                           std::span<std::size_t const> ids = {})
{
  if (n == 0 || rows == 0) { return; }
  constexpr bool rebuilding = cuda::std::is_same_v<Source, rebuild_source>;
  auto const temp_mr        = cudf::get_current_device_resource_ref();
  auto const bytes          = static_cast<std::size_t>(n) * sizeof(Segment);
  std::vector<cuda::device_buffer<cudf::bitmask_type>> masks;
  masks.reserve(static_cast<std::size_t>(n));
  for (int64_t p = 0; p < n; ++p) {
    masks.push_back(cudf::create_null_mask(rows, cudf::mask_state::UNINITIALIZED, stream, mr));
    host[p].mask  = masks.back().data();
    host[p].bytes = 0;
    host[p].valid = 0;
  }
  cudf_spark_jni::sync_on_throw(stream, [stream, d, host, bytes, rows, n, source] {
    JNI_CUDA_TRY(cudf_spark_jni::memcpy_async(d, host, bytes, stream));
    auto const per_path = cuda::ceil_div(rows, output_block_size);
    auto const tiles    = n * per_path;
    measure_output<<<std::min<int64_t>(tiles, INT32_MAX), output_block_size, 0, stream.get()>>>(
      d, source, tiles, rows, per_path);
    JNI_CHECK_CUDA(stream.get());
    JNI_CUDA_TRY(cudf_spark_jni::memcpy_async(host, d, bytes, stream));
    stream.sync();
  });

  auto const limit = static_cast<unsigned long long>(cudf::strings::get_offset64_threshold());
  auto const wide  = [limit](Segment const& col) { return col.bytes >= limit; };
  JNI_EXPECTS(rows < INT32_MAX &&
                (cudf::strings::is_large_strings_enabled() || std::none_of(host, host + n, wide)),
              "Size of output exceeds the column size limit",
              std::overflow_error);

  // Keep replaced columns alive until the copies from their buffers are queued.
  std::vector<std::unique_ptr<cudf::column>> replaced;
  int64_t active = 0;
  for (int64_t p = 0; p < n; ++p) {
    auto& result = out[rebuilding ? p : ids[p]];
    auto& col    = host[p];
    if constexpr (rebuilding) {
      // Invalidation can only remove values, so equal counts mean no change.
      if (col.valid == rows - result->null_count()) { continue; }
      replaced.push_back(std::move(result));
    }
    col.offset_type = cudf::data_type{wide(col) ? cudf::type_id::INT64 : cudf::type_id::INT32};
    auto child      = cudf::make_numeric_column(
      col.offset_type, rows + 1, cudf::mask_state::UNALLOCATED, stream, mr);
    cuda::device_buffer<char> chars(stream, mr, col.bytes, cuda::no_init);
    col.offsets      = child->mutable_view().template head<std::byte>();
    col.chars        = chars.data();
    auto const nulls = rows - col.valid;
    if (nulls == 0) { masks[p] = cuda::device_buffer<cudf::bitmask_type>(stream, mr); }
    result = cudf::make_strings_column(
      rows, std::move(child), std::move(chars), nulls, std::move(masks[p]));
    if (active != p) { host[active] = col; }
    ++active;
  }
  if (active == 0) { return; }

  // Zero-byte columns still need offsets, but have no destination buffer for CUB.
  auto const end = std::partition(host, host + active, [](auto const& c) { return c.bytes != 0; });
  auto const active_bytes = static_cast<std::size_t>(active) * sizeof(Segment);
  cudf_spark_jni::sync_on_throw(stream, [stream, d, host, active_bytes] {
    JNI_CUDA_TRY(cudf_spark_jni::memcpy_async(d, host, active_bytes, stream));
    // Only rebuild uses local host storage. Fence its upload, not the scan and copies.
    if constexpr (rebuilding) { stream.sync(); }
  });
  auto const* cols  = d;
  auto const idx    = cuda::counting_iterator<int64_t>{0};
  auto const stride = cuda::fast_mod_div<int64_t>{rows};
  auto const keys =
    cuda::transform_iterator(idx, [stride] __device__(int64_t i) -> int64_t { return i / stride; });
  auto const sizes =
    cuda::transform_iterator(idx, [cols, stride, source] __device__(int64_t i) -> cudf::size_type {
      return source.size_at(cols[i / stride], static_cast<cudf::size_type>(i % stride));
    });
  // Inclusive prefixes write offsets at row + 1 without a sentinel input per path.
  auto const store = [cols, stride] __device__(int64_t i, int64_t value) -> void {
    auto const& col = cols[i / stride];
    auto const row  = static_cast<cudf::size_type>(i % stride);
    auto const put  = [row, value](auto* target) {
      if (row == 0) { target[0] = 0; }
      target[row + 1] = value;
    };
    if (col.offset_type.id() == cudf::type_id::INT64) {
      put(reinterpret_cast<int64_t*>(col.offsets));
    } else {
      put(reinterpret_cast<int32_t*>(col.offsets));
    }
  };
  auto const stream_prop = cuda::std::execution::prop{cuda::get_stream_t{}, stream};
  auto const mr_prop     = cuda::std::execution::prop{cuda::mr::get_memory_resource_t{}, temp_mr};
  auto const env         = cuda::std::execution::env{stream_prop, mr_prop};
  auto const target      = cuda::tabulate_output_iterator(store);
  JNI_CUDA_TRY(cub::DeviceScan::InclusiveScanByKey(
    keys, sizes, target, cuda::std::plus<int64_t>{}, active * rows, cuda::std::equal_to<>{}, env));
  if (end != host) {
    auto const dst = [cols, stride] __device__(int64_t i) -> char* {
      auto const& col = cols[i / stride];
      auto const row  = static_cast<cudf::size_type>(i % stride);
      return col.chars + load_offset(col.offset_type, col.offsets, row);
    };
    auto const src =
      cuda::transform_iterator(idx, [cols, stride, source] __device__(int64_t i) -> char const* {
        return source.src_at(cols[i / stride], static_cast<cudf::size_type>(i % stride));
      });
    auto const dest = cuda::transform_iterator(idx, dst);
    JNI_CUDA_TRY(cub::DeviceMemcpy::Batched(src, dest, sizes, (end - host) * rows, env));
  }
}

void invalidate_output_rows(std::span<std::unique_ptr<cudf::column>> out,
                            int8_t const* invalid,
                            cudf::size_type rows,
                            cuda::stream_ref stream,
                            cuda::mr::device_resource_ref mr)
{
  auto const n = static_cast<int64_t>(out.size());
  cuda::host_buffer<rebuild_segment> host(
    stream, cudf::get_pinned_memory_resource(), n, cuda::no_init);
  rmm::device_uvector<rebuild_segment> d(n, stream);
  for (int64_t p = 0; p < n; ++p) {
    auto const view = out[p]->view();
    auto const sv   = cudf::strings_column_view{view};
    auto const offs = sv.offsets();
    // Both gather paths materialize new owning columns, never slices of the input.
    JNI_EXPECTS(view.offset() == 0 && offs.offset() == 0, "Expected unsliced string outputs");
    host[p]                 = rebuild_segment{};
    host[p].src_offsets     = offs.head<std::byte>();
    host[p].src_chars       = sv.chars_begin(stream);
    host[p].src_mask        = view.null_mask();
    host[p].src_offset_type = offs.type();
  }
  build_output_segments(host.data(), n, d.data(), rebuild_source{invalid}, rows, stream, mr, out);
}

}  // namespace

// Reusable per-batch buffers sized once for the request's maximum batch width.
struct batch_workspace {
  cuda::stream_ref stream;
  bool needs_sync;
  // Per-path retry flags, a depth flag, then (only for json_tuple) an invalid-row
  // summary and one flag per row. Only the prefix through the summary is copied back.
  std::size_t const max_paths;
  cuda::host_buffer<int8_t> host_flags;
  rmm::device_uvector<int8_t> flags;
  cuda::device_buffer<row_pair> pairs;
  std::vector<cuda::device_buffer<char>> scratch;
  cuda::host_buffer<output_segment> segment_host;
  rmm::device_uvector<output_segment> segment_device;

  batch_workspace(std::size_t max_batch,
                  std::size_t rows,
                  bool use_segmented_gather,
                  bool use_last_non_null,
                  cuda::stream_ref stream)
    : stream(stream),
      needs_sync(use_segmented_gather),
      max_paths(max_batch),
      host_flags(stream,
                 cudf::get_pinned_memory_resource(),
                 max_batch + 1 + use_last_non_null,
                 cuda::no_init),
      flags(max_batch + 1 + (use_last_non_null ? rows + 1 : 0), stream),
      pairs(stream, cudf::get_current_device_resource_ref(), max_batch * rows, cuda::no_init),
      segment_host(stream,
                   cudf::get_pinned_memory_resource(),
                   use_segmented_gather ? max_batch : 0,
                   cuda::no_init),
      segment_device(use_segmented_gather ? max_batch : 0, stream)
  {
    scratch.reserve(max_batch);
    if (use_last_non_null) {
      JNI_CUDA_TRY(cudaMemsetAsync(tuple_flags(), 0, rows + 1, stream.get()));
    }
  }

  // The tuple summary and mask are initialized once and shared by every pass.
  int8_t* tuple_flags() { return flags.data() + max_paths + 1; }

  bool has_invalid_rows() const { return host_flags[max_paths + 1] != 0; }

  batch_workspace(batch_workspace const&)            = delete;
  batch_workspace& operator=(batch_workspace const&) = delete;

  // Intermediate gathers are ordered by the next run_pass sync; fence once before teardown so
  // any final or in-flight async descriptor upload finishes before segment_host frees.
  void sync()
  {
    if (needs_sync) {
      stream.sync();
      needs_sync = false;
    }
  }

  ~batch_workspace() noexcept
  {
    if (needs_sync) { (void)cudaStreamSynchronize(stream.get()); }
  }
};

[[nodiscard]] std::vector<std::unique_ptr<cudf::column>> eval_batch(
  cudf::column_device_view const& input,
  input_offsets const& offsets,
  path_batch const& paths,
  int64_t scratch_size,
  bool use_last_non_null,
  request_scan const& scan,
  bool use_segmented_gather,
  batch_workspace& workspace,
  cuda::stream_ref stream,
  cuda::mr::device_resource_ref mr,
  std::vector<char>* routes_out,
  int* rows_per_warp_out)
{
  auto const count  = paths.size();
  auto const rows   = input.size();
  auto const routes = plan_routes(paths, rows, use_last_non_null, scan.min_eligible);
  for (auto const& path : paths) {
    JNI_EXPECTS(path.size() <= MAX_JSON_PATH_DEPTH,
                "JSON Path has depth exceeds the maximum allowed value.");
  }
  while (workspace.scratch.size() > count) {
    workspace.scratch.pop_back();
  }
  while (workspace.scratch.size() < count) {
    workspace.scratch.emplace_back(
      stream, cudf::get_current_device_resource_ref(), scratch_size, cuda::no_init);
  }
  std::vector<json_path_processing_data> jobs;
  jobs.reserve(count);
  auto const commands = stage_commands(paths, routes.general, stream);
  // The flag readback orders both kernels and their uploads before any pair access.
  auto const run_pass = [&](path_batch const& pass, grouped_routes const& plan) {
    // The tuple mask and summary must stay at fixed offsets even for short retries.
    auto const n = use_last_non_null ? workspace.max_paths : pass.size();
    JNI_CUDA_TRY(cudaMemsetAsync(workspace.flags.data(), 0, n + 1, stream.get()));
    auto* const depth                  = workspace.flags.data() + n;
    [[maybe_unused]] auto const upload = launch_grouped(input,
                                                        pass,
                                                        plan,
                                                        jobs,
                                                        depth,
                                                        use_last_non_null,
                                                        scan.max_row_bytes,
                                                        rows_per_warp_out,
                                                        stream);
    cudf_spark_jni::sync_on_throw(stream, [&] {
      JNI_CUDA_TRY(cudf_spark_jni::memcpy_async(
        workspace.host_flags.data(), workspace.flags.data(), n + 1 + use_last_non_null, stream));
      stream.sync();
    });
    JNI_EXPECTS(workspace.host_flags[n] == 0,
                "The processed input has nesting depth exceeds depth limit.");
  };
  cudf_spark_jni::sync_on_throw(stream, [&] {
    for (std::size_t i = 0; i < count; ++i) {
      jobs.push_back({commands.paths[i],
                      offsets,
                      scan.base_offset,
                      workspace.pairs.data() + i * rows,
                      workspace.scratch[i].data(),
                      workspace.flags.data() + i});
    }
    run_pass(paths, routes);
  });
  if (routes_out != nullptr) { *routes_out = routes.codes; }
  std::vector<std::unique_ptr<cudf::column>> out(count);
  // Materialize only checked pairs; flagged scratch may contain overlapping writes.
  auto const gather = [use_segmented_gather, rows, &workspace, &out, stream, mr](
                        std::vector<std::size_t> const& ids) {
    if (ids.empty()) { return; }
    if (!use_segmented_gather) {
      JNI_EXPECTS(
        rows < INT32_MAX, "Size of output exceeds the column size limit", std::overflow_error);
      auto const i    = ids.front();
      auto const view = cudf::device_span<row_pair const>{workspace.pairs.data() + i * rows,
                                                          static_cast<std::size_t>(rows)};
      out[i]          = std::move(cudf::make_strings_column_batch({view}, stream, mr).front());
      return;
    }
    auto const n = static_cast<int64_t>(ids.size());
    auto& host   = workspace.segment_host;
    auto& d      = workspace.segment_device;
    for (int64_t p = 0; p < n; ++p) {
      host[p] = output_segment{workspace.pairs.data() + ids[p] * rows, nullptr};
    }
    build_output_segments(host.data(), n, d.data(), gather_source{}, rows, stream, mr, out, ids);
  };
  std::vector<std::size_t> accepted, flagged;
  for (std::size_t i = 0; i < count; ++i) {
    (workspace.host_flags[i] == 0 ? accepted : flagged).push_back(i);
  }
  gather(accepted);
  if (flagged.empty()) { return out; }
  workspace.scratch.clear();  // Device frees follow the accepted gather on this stream.

  auto const temp_mr = cudf::get_current_device_resource_ref();
  auto const mr_prop = cuda::std::execution::prop{cuda::mr::get_memory_resource_t{}, temp_mr};
  auto const env     = cuda::std::execution::env{stream, mr_prop};
  path_batch retry_paths;
  grouped_routes retry_routes;
  std::vector<rmm::device_uvector<int64_t>> retry_offsets;
  std::vector<cuda::device_buffer<char>> retry_scratch;
  retry_scratch.reserve(flagged.size());
  jobs.clear();
  // A different evaluator can exceed the slots measured by the first pass.
  for (auto const i : flagged) {
    auto const code = routes.codes[i];
    (code == 0 ? retry_routes.general : retry_routes.merged).push_back(retry_paths.size());
    retry_routes.deep |= code == 2;
    auto* const view = workspace.pairs.data() + i * rows;
    // Rows that did not overflow may have discarded writes up to their original slot size.
    JNI_EXPECTS(rows < INT32_MAX, "Too many string offsets", std::overflow_error);
    auto const sizes = cuda::transform_iterator(
      cuda::counting_iterator<cudf::size_type>{0},
      [view, offsets, rows] __device__(cudf::size_type row) -> int64_t {
        if (row == rows) { return 0; }
        return cuda::std::max<int64_t>(view[row].second, offsets[row + 1] - offsets[row]);
      });
    auto& slots = retry_offsets.emplace_back(rows + 1, stream, temp_mr);
    JNI_CUDA_TRY(cub::DeviceScan::ExclusiveSum(sizes, slots.data(), rows + 1, env));
    auto const bytes = slots.back_element(stream);
    JNI_EXPECTS(
      cudf::strings::is_large_strings_enabled() || bytes < cudf::strings::get_offset64_threshold(),
      "Size of output exceeds the column size limit",
      std::overflow_error);
    retry_scratch.emplace_back(stream, temp_mr, bytes, cuda::no_init);
    jobs.push_back({commands.paths[i],
                    {nullptr, slots.data()},
                    0,
                    view,
                    retry_scratch.back().data(),
                    workspace.flags.data() + retry_paths.size()});
    retry_paths.emplace_back(paths[i]);
  }
  cudf_spark_jni::sync_on_throw(stream, [&] { run_pass(retry_paths, retry_routes); });
  auto const end = workspace.host_flags.begin() + flagged.size();
  JNI_EXPECTS(std::none_of(workspace.host_flags.begin(), end, [](auto v) { return v != 0; }),
              "Unexpected out-of-bound write in get_json_object kernel.");
  // Retry offsets are capacities, not committed lengths; gather from the rewritten pairs.
  gather(flagged);
  return out;
}

std::vector<std::unique_ptr<cudf::column>> get_json_object(
  cudf::strings_column_view const& input,
  std::vector<std::vector<std::tuple<path_instruction_type, std::string, int32_t>>> const& paths,
  int64_t memory_budget_bytes,
  int32_t parallel_override,
  bool use_last_non_null,
  cuda::stream_ref stream,
  cuda::mr::device_resource_ref mr,
  std::vector<char>* routes_out,
  int* rows_per_warp_out,
  gjo_scan_mode* scan_mode)
{
  auto const count = paths.size();
  std::vector<std::unique_ptr<cudf::column>> out(count);
  if (routes_out != nullptr) { routes_out->assign(count, 0); }
  if (rows_per_warp_out != nullptr) { *rows_per_warp_out = 0; }
  if (scan_mode != nullptr) { *scan_mode = gjo_scan_mode::offset_only; }
  if (count == 0) { return out; }
  if (input.is_empty() || input.size() == input.null_count()) {
    for (auto& col : out) {
      col = std::make_unique<cudf::column>(input.parent(), stream, mr);
    }
    return out;
  }
  auto const child = input.offsets();
  JNI_EXPECTS(child.offset() == 0, "Strings offsets child column must not have a non-zero offset.");
  auto const offsets = child.type().id() == cudf::type_id::INT64
                         ? input_offsets{nullptr, child.data<int64_t>() + input.offset()}
                         : input_offsets{child.data<int32_t>() + input.offset(), nullptr};

  auto const rows  = input.size();
  auto const chars = input.chars_begin(stream);
  int32_t eligible = 0, shallow = 0, deep = 0, rooted = 0, max_bucket = 0, max_parent_paths = 0;
  if (!use_last_non_null && rows >= k_min_rows_per_family && count >= k_merged_min_paths &&
      (parallel_override <= 0 || parallel_override >= k_merged_min_paths)) {
    std::vector<std::size_t> shallow_ids, deep_ids;
    for (std::size_t i = 0; i < count; ++i) {
      auto const depth = named_depth(paths[i]);
      if (depth > k_merged_max_depth) {
        deep_ids.push_back(i);
      } else if (depth != 0) {
        shallow_ids.push_back(i);
        if (depth == k_merged_max_depth) { ++rooted; }
      }
    }
    shallow  = static_cast<int32_t>(shallow_ids.size());
    deep     = static_cast<int32_t>(deep_ids.size()) >= k_deep_merged_min_paths &&
               (parallel_override <= 0 || parallel_override >= k_deep_merged_min_paths)
                 ? static_cast<int32_t>(deep_ids.size())
                 : 0;
    eligible = std::min<int32_t>(std::max(shallow, deep), k_merged_max_paths);
    if (eligible >= k_merged_min_paths) {
      struct edge_key {
        std::array<std::string_view, k_merged_deep_max_depth - 1> parent{};
        uint8_t depth;
        std::string_view name;
      };
      std::vector<edge_key> edges;
      edges.reserve((shallow_ids.size() + (deep > 0 ? deep_ids.size() : 0)) *
                    k_merged_deep_max_depth);
      auto const add_edges = [&](std::vector<std::size_t> const& ids) {
        for (auto const idx : ids) {
          auto const& path = paths[idx];
          std::array<std::string_view, k_merged_deep_max_depth - 1> prefix{};
          for (std::size_t d = 0; d < path.size(); ++d) {
            std::string_view const name = std::get<1>(path[d]);
            edges.push_back({prefix, static_cast<uint8_t>(d), name});
            if (d + 1 < path.size()) { prefix[d] = name; }
          }
        }
      };
      add_edges(shallow_ids);
      if (deep > 0) { add_edges(deep_ids); }
      auto const same_parent = [](edge_key const& a, edge_key const& b) {
        return a.depth == b.depth && a.parent == b.parent;
      };
      std::sort(edges.begin(), edges.end(), [](edge_key const& a, edge_key const& b) {
        if (a.depth != b.depth) { return a.depth < b.depth; }
        if (a.parent != b.parent) { return a.parent < b.parent; }
        if (a.name.size() != b.name.size()) { return a.name.size() < b.name.size(); }
        return a.name < b.name;
      });
      edges.erase(std::unique(edges.begin(),
                              edges.end(),
                              [&](edge_key const& a, edge_key const& b) {
                                return same_parent(a, b) && a.name == b.name;
                              }),
                  edges.end());
      int32_t run = 0;
      for (std::size_t i = 0; i < edges.size(); ++i) {
        bool const same_bucket = i > 0 && same_parent(edges[i - 1], edges[i]) &&
                                 edges[i - 1].name.size() == edges[i].name.size();
        run        = same_bucket ? run + 1 : 1;
        max_bucket = std::max(max_bucket, run);
      }
      if (shallow == k_merged_max_paths && rooted == k_merged_max_paths && deep == 0) {
        std::vector<std::string_view> roots;
        roots.reserve(shallow_ids.size());
        for (auto const idx : shallow_ids) {
          roots.emplace_back(std::get<1>(paths[idx][0]));
        }
        std::sort(roots.begin(), roots.end());
        int32_t root_run = 0;
        for (std::size_t i = 0; i < roots.size(); ++i) {
          root_run         = i > 0 && roots[i - 1] == roots[i] ? root_run + 1 : 1;
          max_parent_paths = std::max(max_parent_paths, root_run);
        }
      }
    }
  }
  bool const partitioned_cap = shallow == k_merged_max_paths && rooted == k_merged_max_paths &&
                               deep == 0 && max_parent_paths <= k_merged_max_paths / 2;
  cuda::host_buffer<request_scan> h_scan(
    stream, cudf::get_pinned_memory_resource(), 1, cuda::no_init);
  rmm::device_uvector<request_scan> d_scan(1, stream);
  if (eligible >= k_merged_min_paths) {
    scan_request_kernel<true><<<1, 256, 0, stream.get()>>>(offsets,
                                                           chars,
                                                           rows,
                                                           memory_budget_bytes,
                                                           parallel_override,
                                                           eligible,
                                                           max_bucket,
                                                           partitioned_cap,
                                                           d_scan.data());
    if (scan_mode != nullptr) { *scan_mode = gjo_scan_mode::sampled; }
  } else {
    scan_request_kernel<false><<<1, 256, 0, stream.get()>>>(
      offsets, nullptr, rows, memory_budget_bytes, parallel_override, 0, 0, false, d_scan.data());
  }
  JNI_CHECK_CUDA(stream.get());
  auto const order        = cudf_spark_jni::sync_on_throw(stream, [&] {
    JNI_CUDA_TRY(
      cudf_spark_jni::memcpy_async(h_scan.data(), d_scan.data(), sizeof(request_scan), stream));
    std::vector<std::size_t> order(count);
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::sort(order.begin(), order.end(), [&](auto a, auto b) { return paths[a] < paths[b]; });
    stream.sync();
    return order;
  });
  request_scan scan       = h_scan[0];
  auto const scratch_size = scan.max_row_bytes * 10 + scan.selected_chars;
  // A budget charges each path after accepting it, even if a single path exceeds the budget.
  auto const width = parallel_override > 0 ? static_cast<std::size_t>(parallel_override)
                     : (memory_budget_bytes <= 0 || scratch_size == 0)
                       ? count
                       : static_cast<std::size_t>(1 + (memory_budget_bytes - 1) / scratch_size);
  // Cap saturation applies only to partitioned rooted censuses, where lexicographic batches
  // descend only their own roots and skip other subtrees. Full-width execution and wide budget
  // splits re-admit from the merged minimum; narrower splits re-price through the exact walk.
  bool const cap_admit = scan.min_eligible == k_merged_max_paths && partitioned_cap;
  bool const cap_remapped =
    partitioned_cap && (width >= static_cast<std::size_t>(k_merged_max_paths) ||
                        (parallel_override <= 0 && width >= k_cap_rooted_min_width));
  if (scan.min_eligible == 0 || (cap_admit && !cap_remapped)) {
    if (scan.min_eligible != 0) {
      // scan_exact_admission accumulates via atomic fetch_max; a saturated scan leaves
      // min_eligible at the cap, which would clamp every re-priced threshold to the cap.
      JNI_CUDA_TRY(
        cudaMemsetAsync(&d_scan.data()->min_eligible, 0, sizeof(scan.min_eligible), stream.get()));
    }
    int device = 0, sms = 0;
    JNI_CUDA_TRY(cudaGetDevice(&device));
    JNI_CUDA_TRY(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    auto const blocks = std::min(1 + (rows - 1) / k_exact_scan_threads, 8 * sms);
    auto const limit  = make_request_limit(
      scan.selected_chars / rows, std::min<std::size_t>(width, eligible), max_bucket);
    scan_exact_admission<<<blocks, k_exact_scan_threads, 0, stream.get()>>>(
      offsets, chars, rows, limit, d_scan.data());
    JNI_CHECK_CUDA(stream.get());
    JNI_CUDA_TRY(cudf_spark_jni::memcpy_async(
      &h_scan[0].min_eligible, &d_scan.data()->min_eligible, sizeof(scan.min_eligible), stream));
    stream.sync();
    scan.min_eligible = h_scan[0].min_eligible;
    if (scan_mode != nullptr) { *scan_mode = gjo_scan_mode::exact; }
  } else if (cap_admit) {
    scan.min_eligible = k_merged_min_paths;
  }
  auto const device = cudf::column_device_view::create(
    input.parent(), stream, cudf::get_current_device_resource_ref());
  auto const max_batch = std::min(width, count);
  // Keep singleton tails and retries of wider requests on the segmented gather.
  auto const use_segmented_gather = max_batch > 1;
  batch_workspace workspace(
    max_batch, static_cast<std::size_t>(rows), use_segmented_gather, use_last_non_null, stream);
  path_batch batch;
  std::vector<char> batch_routes;
  auto* const observed = routes_out == nullptr ? nullptr : &batch_routes;
  for (std::size_t begin = 0; begin < count; begin += width) {
    auto const size = std::min(width, count - begin);
    batch.clear();
    for (std::size_t i = 0; i < size; ++i) {
      batch.emplace_back(paths[order[begin + i]]);
    }
    auto next = eval_batch(*device,
                           offsets,
                           batch,
                           scratch_size,
                           use_last_non_null,
                           scan,
                           use_segmented_gather,
                           workspace,
                           stream,
                           mr,
                           observed,
                           rows_per_warp_out);
    for (std::size_t i = 0; i < size; ++i) {
      auto const id = order[begin + i];
      out[id]       = std::move(next[i]);
      if (routes_out != nullptr) { (*routes_out)[id] = batch_routes[i]; }
    }
  }
  if (out.size() > 1 && use_last_non_null && workspace.has_invalid_rows()) {
    // The invalid-row pass's readback sync also fences workspace.segment_host.
    invalidate_output_rows(out, workspace.tuple_flags() + 1, rows, stream, mr);
    workspace.needs_sync = false;
  } else {
    workspace.sync();
  }
  return out;
}
}  // namespace detail

std::unique_ptr<cudf::column> get_json_object(
  cudf::strings_column_view const& input,
  std::vector<std::tuple<path_instruction_type, std::string, int32_t>> const& instructions,
  cuda::stream_ref stream,
  cuda::mr::device_resource_ref mr)
{
  SRJ_FUNC_RANGE();
  return std::move(
    detail::get_json_object(input, {instructions}, -1, -1, false, stream, mr).front());
}

std::vector<std::unique_ptr<cudf::column>> get_json_object_multiple_paths(
  cudf::strings_column_view const& input,
  std::vector<std::vector<std::tuple<path_instruction_type, std::string, int32_t>>> const&
    json_paths,
  int64_t memory_budget_bytes,
  int32_t parallel_override,
  cuda::stream_ref stream,
  cuda::mr::device_resource_ref mr)
{
  SRJ_FUNC_RANGE();
  return detail::get_json_object(
    input, json_paths, memory_budget_bytes, parallel_override, false, stream, mr);
}

std::vector<std::unique_ptr<cudf::column>> get_json_object_multiple_paths(
  cudf::strings_column_view const& input,
  std::vector<std::vector<std::tuple<path_instruction_type, std::string, int32_t>>> const&
    json_paths,
  int64_t memory_budget_bytes,
  int32_t parallel_override,
  named_field_match_policy match_policy,
  cuda::stream_ref stream,
  cuda::mr::device_resource_ref mr)
{
  SRJ_FUNC_RANGE();
  JNI_EXPECTS(match_policy == named_field_match_policy::LAST_NON_NULL,
              "Invalid named-field match policy.");
  JNI_EXPECTS(std::all_of(json_paths.begin(),
                          json_paths.end(),
                          [](auto const& path) {
                            return path.size() == 1 &&
                                   std::get<0>(path.front()) == path_instruction_type::NAMED;
                          }),
              "LAST_NON_NULL requires paths containing exactly one named instruction.");
  return detail::get_json_object(
    input, json_paths, memory_budget_bytes, parallel_override, true, stream, mr);
}

std::unique_ptr<cudf::column> get_json_object_from_path(cudf::strings_column_view const& input,
                                                        std::string_view json_path,
                                                        cuda::stream_ref stream,
                                                        cuda::mr::device_resource_ref mr,
                                                        bool allow_quoted_question_mark)
{
  auto result = get_json_object_from_paths(
    input, {&json_path, 1}, -1, -1, stream, mr, allow_quoted_question_mark);
  return std::move(result.front());
}

std::vector<std::unique_ptr<cudf::column>> get_json_object_from_paths(
  cudf::strings_column_view const& input,
  std::span<std::string_view const> json_paths,
  int64_t memory_budget_bytes,
  int32_t parallel_override,
  cuda::stream_ref stream,
  cuda::mr::device_resource_ref mr,
  bool allow_quoted_question_mark)
{
  std::vector<std::vector<json_path_instruction>> paths;
  std::vector<std::size_t> positions;
  for (std::size_t i = 0; i < json_paths.size(); ++i) {
    if (auto path = parse_json_path(json_paths[i], allow_quoted_question_mark)) {
      paths.emplace_back(std::move(*path));
      positions.push_back(i);
    }
  }
  auto results = get_json_object_multiple_paths(
    input, paths, memory_budget_bytes, parallel_override, stream, mr);
  if (paths.size() == json_paths.size()) { return results; }
  auto const rows = input.size();
  JNI_EXPECTS(rows < INT32_MAX, "Too many string offsets", std::overflow_error);
  std::vector<std::unique_ptr<cudf::column>> out(json_paths.size());
  for (std::size_t i = 0; i < positions.size(); ++i) {
    out[positions[i]] = std::move(results[i]);
  }
  for (auto& col : out) {
    if (col) { continue; }
    if (input.is_empty()) {
      col = cudf::make_empty_column(cudf::type_id::STRING);
      continue;
    }
    auto offsets = cudf::make_numeric_column(
      cudf::data_type{cudf::type_id::INT32}, rows + 1, cudf::mask_state::UNALLOCATED, stream, mr);
    JNI_CUDA_TRY(cudaMemsetAsync(
      offsets->mutable_view().data<int32_t>(), 0, (rows + 1) * sizeof(int32_t), stream.get()));
    auto mask = cudf::create_null_mask(rows, cudf::mask_state::ALL_NULL, stream, mr);
    col       = cudf::make_strings_column(
      rows, std::move(offsets), cuda::device_buffer<char>{stream, mr}, rows, std::move(mask));
  }
  return out;
}
}  // namespace cudf_spark_jni
