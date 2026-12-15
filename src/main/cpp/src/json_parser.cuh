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
#pragma once

#include "ftos_converter.cuh"

#include <cudf/strings/detail/convert/string_to_float.cuh>
#include <cudf/strings/string_view.hpp>
#include <cudf/types.hpp>

#include <cuda/std/tuple>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include <cstdint>
#include <cstring>

namespace cudf_spark_jni {

enum class escape_style {
  // Omits quotes and decodes escapes, e.g. \r becomes one carriage-return byte.
  UNESCAPED,
  // Adds quotes and re-escapes: a lone double quote becomes four bytes; Unicode stays decoded.
  ESCAPED
};

// Increasing this limit requires widening context_stack.
constexpr int MAX_JSON_NESTING_DEPTH = 64;

// Counts digits, including exponent digits: -123.45e-67 has 7; nonpositive limits disable it.
constexpr int max_num_len = 1000;

enum class json_token : int8_t {
  INIT = 0,
  SUCCESS,
  ERROR,
  START_OBJECT,
  END_OBJECT,
  START_ARRAY,
  END_ARRAY,
  FIELD_NAME,
  VALUE_STRING,
  VALUE_NUMBER_INT,
  VALUE_NUMBER_FLOAT,
  VALUE_TRUE,
  VALUE_FALSE,
  VALUE_NULL
};

// Borrowed bytes, not UTF-8 characters; callers retain storage and bound each index and slice.
class char_range {
 public:
  __device__ inline char_range(char const* const start, cudf::size_type const len)
    : _data(start), _len(len)
  {
  }

  __device__ inline char_range(cudf::string_view const& input)
    : _data(input.data()), _len(input.size_bytes())
  {
  }

  // CUDA member-initialization workaround: use explicit construction, not this static factory.
  __device__ inline static char_range null() { return char_range(nullptr, 0); }

  __device__ inline char_range(char_range const&)            = default;
  __device__ inline char_range(char_range&&)                 = default;
  __device__ inline char_range& operator=(char_range const&) = default;
  __device__ inline char_range& operator=(char_range&&)      = default;
  __device__ inline ~char_range()                            = default;

  __device__ inline cudf::size_type size() const { return _len; }
  __device__ inline char const* data() const { return _data; }
  __device__ inline bool is_null() const { return _data == nullptr; }
  __device__ inline bool is_empty() const { return _len <= 0; }
  __device__ inline char operator[](cudf::size_type pos) const { return _data[pos]; }

  __device__ inline cudf::string_view slice_sv(cudf::size_type pos, cudf::size_type len) const
  {
    return cudf::string_view(_data + pos, len);
  }

  __device__ inline char_range slice(cudf::size_type pos, cudf::size_type len) const
  {
    return char_range(_data + pos, len);
  }

 protected:
  char const* _data;
  cudf::size_type _len;
};

// Consumes a borrowed range by moving its begin pointer; it neither owns nor validates bytes.
class char_range_reader : public char_range {
 public:
  __device__ inline explicit char_range_reader(char_range range)
    : char_range(cuda::std::move(range))
  {
  }
  __device__ inline void next()
  {
    _data++;
    _len--;
  }

  // Caller ensures at least n bytes remain.
  __device__ inline void advance(int n)
  {
    _data += n;
    _len -= n;
  }

  // Requires a non-empty range.
  __device__ inline char current_char() const { return _data[0]; }
};

// Requires eight readable bytes at an 8-byte-aligned address.
__device__ __forceinline__ uint64_t swar_load64(char const* p)
{
  return *static_cast<uint64_t const*>(__builtin_assume_aligned(p, 8));
}

// Requires four readable bytes at a four-byte-aligned address.
__device__ __forceinline__ uint32_t swar_load32(char const* p)
{
  return *static_cast<uint32_t const*>(__builtin_assume_aligned(p, 4));
}

/**
 * The aligned word containing p must be readable, including bytes before p.
 * Masking earlier bytes with 0xFF prevents false stops and subtraction borrows.
 */
__device__ __forceinline__ uint64_t swar_masked_head64(char const* p)
{
  int const misalign = static_cast<int>(reinterpret_cast<uintptr_t>(p) & 7);
  uint64_t const w   = swar_load64(p - misalign);
  return w | ((1ULL << (misalign * 8)) - 1);
}

// Requires the aligned four-byte word containing p to be readable.
__device__ __forceinline__ uint32_t swar_masked_head32(char const* p)
{
  int const misalign = static_cast<int>(reinterpret_cast<uintptr_t>(p) & 3);
  uint32_t const w   = swar_load32(p - misalign);
  return w | ((1u << (misalign * 8)) - 1);
}

// The lowest flag is exact; borrow can only flag later bytes.
__device__ __forceinline__ uint64_t swar_zero_byte_flags64(uint64_t x)
{
  return (x - 0x0101010101010101ULL) & ~x & 0x8080808080808080ULL;
}

__device__ __forceinline__ uint32_t swar_zero_byte_flags32(uint32_t x)
{
  return (x - 0x01010101u) & ~x & 0x80808080u;
}

// Flags must be nonzero; the lowest flag identifies the first true stop byte.
__device__ __forceinline__ int swar_lowest_flag_offset64(uint64_t flags)
{
  return (__ffsll(static_cast<long long>(flags)) - 1) / 8;
}

__device__ __forceinline__ int swar_lowest_flag_offset32(uint32_t flags)
{
  return (__ffs(flags) - 1) / 8;
}

/**
 * Token-by-token parser with Spark/Jackson's relaxed strings: single quotes and raw controls are
 * accepted, but whitespace is only space, tab, CR or LF. Scans do not validate UTF-8.
 * Valid strings: "\"" , '\'' , '\"' , "\'" and bare ' or "; ASCII control chars [0, 32) are
 * accepted inside strings. Numbers accept -0 and 1e01, but reject 01, +1, 1., 1e and 1e+.
 * Success covers the first root value; trailing bytes after a root string or container are
 * ignored, while trailing junk after a root scalar errors as Spark/Jackson requires. Malformed
 * input reports ERROR, and nesting overflow also sets max_nesting_depth_exceeded for the
 * caller's error policy.
 * CoopSkip=true supports collective skip; only the identical-state merged walk arms it.
 */
template <bool CoopSkip = false>
class json_parser_impl {
 public:
  __device__ inline explicit json_parser_impl(char_range _chars)
    : chars(_chars), curr_pos(0), current_token(json_token::INIT), max_depth_exceeded(false)
  {
  }

 private:
  static __device__ inline bool get_bit_value(int64_t number, int bit_index)
  {
    return (number >> bit_index) & 1;
  }

  static __device__ inline void set_bit_value(int64_t& number, int bit_index, bool value)
  {
    int64_t const mask = int64_t{1} << bit_index;
    number             = value ? (number | mask) : (number & ~mask);
  }

  __device__ inline bool eof(cudf::size_type pos) const { return pos >= chars.size(); }
  __device__ inline bool eof() const { return curr_pos >= chars.size(); }

 public:
  static __device__ inline bool is_hex_digit(char c)
  {
    return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'F') || (c >= 'a' && c <= 'f');
  }

  // A null destination counts bytes; a non-null destination copies the literal.
  static __device__ inline int write_lit(char* destination, char const* text, int len)
  {
    if (nullptr != destination) {
      for (int i = 0; i < len; ++i) {
        *destination++ = text[i];
      }
    }
    return len;
  }

  static __device__ inline bool is_digit(char c) { return (c >= '0' && c <= '9'); }

  static __device__ inline bool is_whitespace(char c)
  {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
  }

  // Whether the UTF-16 code unit `cu` continues a Java identifier, i.e. matches
  // `Character.isJavaIdentifierPart(char)`. The ranges are generated from the JDK (OpenJDK
  // 25.0.4: run `Character.isJavaIdentifierPart(char)` over all UTF-16 code units
  // 0x0080..0xFFFF and collect the inclusive true-ranges, sorted, as lo-hi pairs) rather than
  // derived from Unicode categories, because the predicate also accepts identifier-ignorable
  // controls that no single category covers.
  static __device__ inline bool is_java_identifier_part(unsigned int cu)
  {
    // Inclusive `lo, hi` pairs, sorted, covering everything above ASCII.
    static constexpr uint16_t identifier_part_ranges[] = {
      0x0080, 0x009F, 0x00A2, 0x00A5, 0x00AA, 0x00AA, 0x00AD, 0x00AD, 0x00B5, 0x00B5, 0x00BA,
      0x00BA, 0x00C0, 0x00D6, 0x00D8, 0x00F6, 0x00F8, 0x02C1, 0x02C6, 0x02D1, 0x02E0, 0x02E4,
      0x02EC, 0x02EC, 0x02EE, 0x02EE, 0x0300, 0x0374, 0x0376, 0x0377, 0x037A, 0x037D, 0x037F,
      0x037F, 0x0386, 0x0386, 0x0388, 0x038A, 0x038C, 0x038C, 0x038E, 0x03A1, 0x03A3, 0x03F5,
      0x03F7, 0x0481, 0x0483, 0x0487, 0x048A, 0x052F, 0x0531, 0x0556, 0x0559, 0x0559, 0x0560,
      0x0588, 0x058F, 0x058F, 0x0591, 0x05BD, 0x05BF, 0x05BF, 0x05C1, 0x05C2, 0x05C4, 0x05C5,
      0x05C7, 0x05C7, 0x05D0, 0x05EA, 0x05EF, 0x05F2, 0x0600, 0x0605, 0x060B, 0x060B, 0x0610,
      0x061A, 0x061C, 0x061C, 0x0620, 0x0669, 0x066E, 0x06D3, 0x06D5, 0x06DD, 0x06DF, 0x06E8,
      0x06EA, 0x06FC, 0x06FF, 0x06FF, 0x070F, 0x074A, 0x074D, 0x07B1, 0x07C0, 0x07F5, 0x07FA,
      0x07FA, 0x07FD, 0x082D, 0x0840, 0x085B, 0x0860, 0x086A, 0x0870, 0x0887, 0x0889, 0x088E,
      0x0890, 0x0891, 0x0897, 0x0963, 0x0966, 0x096F, 0x0971, 0x0983, 0x0985, 0x098C, 0x098F,
      0x0990, 0x0993, 0x09A8, 0x09AA, 0x09B0, 0x09B2, 0x09B2, 0x09B6, 0x09B9, 0x09BC, 0x09C4,
      0x09C7, 0x09C8, 0x09CB, 0x09CE, 0x09D7, 0x09D7, 0x09DC, 0x09DD, 0x09DF, 0x09E3, 0x09E6,
      0x09F3, 0x09FB, 0x09FC, 0x09FE, 0x09FE, 0x0A01, 0x0A03, 0x0A05, 0x0A0A, 0x0A0F, 0x0A10,
      0x0A13, 0x0A28, 0x0A2A, 0x0A30, 0x0A32, 0x0A33, 0x0A35, 0x0A36, 0x0A38, 0x0A39, 0x0A3C,
      0x0A3C, 0x0A3E, 0x0A42, 0x0A47, 0x0A48, 0x0A4B, 0x0A4D, 0x0A51, 0x0A51, 0x0A59, 0x0A5C,
      0x0A5E, 0x0A5E, 0x0A66, 0x0A75, 0x0A81, 0x0A83, 0x0A85, 0x0A8D, 0x0A8F, 0x0A91, 0x0A93,
      0x0AA8, 0x0AAA, 0x0AB0, 0x0AB2, 0x0AB3, 0x0AB5, 0x0AB9, 0x0ABC, 0x0AC5, 0x0AC7, 0x0AC9,
      0x0ACB, 0x0ACD, 0x0AD0, 0x0AD0, 0x0AE0, 0x0AE3, 0x0AE6, 0x0AEF, 0x0AF1, 0x0AF1, 0x0AF9,
      0x0AFF, 0x0B01, 0x0B03, 0x0B05, 0x0B0C, 0x0B0F, 0x0B10, 0x0B13, 0x0B28, 0x0B2A, 0x0B30,
      0x0B32, 0x0B33, 0x0B35, 0x0B39, 0x0B3C, 0x0B44, 0x0B47, 0x0B48, 0x0B4B, 0x0B4D, 0x0B55,
      0x0B57, 0x0B5C, 0x0B5D, 0x0B5F, 0x0B63, 0x0B66, 0x0B6F, 0x0B71, 0x0B71, 0x0B82, 0x0B83,
      0x0B85, 0x0B8A, 0x0B8E, 0x0B90, 0x0B92, 0x0B95, 0x0B99, 0x0B9A, 0x0B9C, 0x0B9C, 0x0B9E,
      0x0B9F, 0x0BA3, 0x0BA4, 0x0BA8, 0x0BAA, 0x0BAE, 0x0BB9, 0x0BBE, 0x0BC2, 0x0BC6, 0x0BC8,
      0x0BCA, 0x0BCD, 0x0BD0, 0x0BD0, 0x0BD7, 0x0BD7, 0x0BE6, 0x0BEF, 0x0BF9, 0x0BF9, 0x0C00,
      0x0C0C, 0x0C0E, 0x0C10, 0x0C12, 0x0C28, 0x0C2A, 0x0C39, 0x0C3C, 0x0C44, 0x0C46, 0x0C48,
      0x0C4A, 0x0C4D, 0x0C55, 0x0C56, 0x0C58, 0x0C5A, 0x0C5D, 0x0C5D, 0x0C60, 0x0C63, 0x0C66,
      0x0C6F, 0x0C80, 0x0C83, 0x0C85, 0x0C8C, 0x0C8E, 0x0C90, 0x0C92, 0x0CA8, 0x0CAA, 0x0CB3,
      0x0CB5, 0x0CB9, 0x0CBC, 0x0CC4, 0x0CC6, 0x0CC8, 0x0CCA, 0x0CCD, 0x0CD5, 0x0CD6, 0x0CDD,
      0x0CDE, 0x0CE0, 0x0CE3, 0x0CE6, 0x0CEF, 0x0CF1, 0x0CF3, 0x0D00, 0x0D0C, 0x0D0E, 0x0D10,
      0x0D12, 0x0D44, 0x0D46, 0x0D48, 0x0D4A, 0x0D4E, 0x0D54, 0x0D57, 0x0D5F, 0x0D63, 0x0D66,
      0x0D6F, 0x0D7A, 0x0D7F, 0x0D81, 0x0D83, 0x0D85, 0x0D96, 0x0D9A, 0x0DB1, 0x0DB3, 0x0DBB,
      0x0DBD, 0x0DBD, 0x0DC0, 0x0DC6, 0x0DCA, 0x0DCA, 0x0DCF, 0x0DD4, 0x0DD6, 0x0DD6, 0x0DD8,
      0x0DDF, 0x0DE6, 0x0DEF, 0x0DF2, 0x0DF3, 0x0E01, 0x0E3A, 0x0E3F, 0x0E4E, 0x0E50, 0x0E59,
      0x0E81, 0x0E82, 0x0E84, 0x0E84, 0x0E86, 0x0E8A, 0x0E8C, 0x0EA3, 0x0EA5, 0x0EA5, 0x0EA7,
      0x0EBD, 0x0EC0, 0x0EC4, 0x0EC6, 0x0EC6, 0x0EC8, 0x0ECE, 0x0ED0, 0x0ED9, 0x0EDC, 0x0EDF,
      0x0F00, 0x0F00, 0x0F18, 0x0F19, 0x0F20, 0x0F29, 0x0F35, 0x0F35, 0x0F37, 0x0F37, 0x0F39,
      0x0F39, 0x0F3E, 0x0F47, 0x0F49, 0x0F6C, 0x0F71, 0x0F84, 0x0F86, 0x0F97, 0x0F99, 0x0FBC,
      0x0FC6, 0x0FC6, 0x1000, 0x1049, 0x1050, 0x109D, 0x10A0, 0x10C5, 0x10C7, 0x10C7, 0x10CD,
      0x10CD, 0x10D0, 0x10FA, 0x10FC, 0x1248, 0x124A, 0x124D, 0x1250, 0x1256, 0x1258, 0x1258,
      0x125A, 0x125D, 0x1260, 0x1288, 0x128A, 0x128D, 0x1290, 0x12B0, 0x12B2, 0x12B5, 0x12B8,
      0x12BE, 0x12C0, 0x12C0, 0x12C2, 0x12C5, 0x12C8, 0x12D6, 0x12D8, 0x1310, 0x1312, 0x1315,
      0x1318, 0x135A, 0x135D, 0x135F, 0x1380, 0x138F, 0x13A0, 0x13F5, 0x13F8, 0x13FD, 0x1401,
      0x166C, 0x166F, 0x167F, 0x1681, 0x169A, 0x16A0, 0x16EA, 0x16EE, 0x16F8, 0x1700, 0x1715,
      0x171F, 0x1734, 0x1740, 0x1753, 0x1760, 0x176C, 0x176E, 0x1770, 0x1772, 0x1773, 0x1780,
      0x17D3, 0x17D7, 0x17D7, 0x17DB, 0x17DD, 0x17E0, 0x17E9, 0x180B, 0x1819, 0x1820, 0x1878,
      0x1880, 0x18AA, 0x18B0, 0x18F5, 0x1900, 0x191E, 0x1920, 0x192B, 0x1930, 0x193B, 0x1946,
      0x196D, 0x1970, 0x1974, 0x1980, 0x19AB, 0x19B0, 0x19C9, 0x19D0, 0x19D9, 0x1A00, 0x1A1B,
      0x1A20, 0x1A5E, 0x1A60, 0x1A7C, 0x1A7F, 0x1A89, 0x1A90, 0x1A99, 0x1AA7, 0x1AA7, 0x1AB0,
      0x1ABD, 0x1ABF, 0x1ACE, 0x1B00, 0x1B4C, 0x1B50, 0x1B59, 0x1B6B, 0x1B73, 0x1B80, 0x1BF3,
      0x1C00, 0x1C37, 0x1C40, 0x1C49, 0x1C4D, 0x1C7D, 0x1C80, 0x1C8A, 0x1C90, 0x1CBA, 0x1CBD,
      0x1CBF, 0x1CD0, 0x1CD2, 0x1CD4, 0x1CFA, 0x1D00, 0x1F15, 0x1F18, 0x1F1D, 0x1F20, 0x1F45,
      0x1F48, 0x1F4D, 0x1F50, 0x1F57, 0x1F59, 0x1F59, 0x1F5B, 0x1F5B, 0x1F5D, 0x1F5D, 0x1F5F,
      0x1F7D, 0x1F80, 0x1FB4, 0x1FB6, 0x1FBC, 0x1FBE, 0x1FBE, 0x1FC2, 0x1FC4, 0x1FC6, 0x1FCC,
      0x1FD0, 0x1FD3, 0x1FD6, 0x1FDB, 0x1FE0, 0x1FEC, 0x1FF2, 0x1FF4, 0x1FF6, 0x1FFC, 0x200B,
      0x200F, 0x202A, 0x202E, 0x203F, 0x2040, 0x2054, 0x2054, 0x2060, 0x2064, 0x2066, 0x206F,
      0x2071, 0x2071, 0x207F, 0x207F, 0x2090, 0x209C, 0x20A0, 0x20C0, 0x20D0, 0x20DC, 0x20E1,
      0x20E1, 0x20E5, 0x20F0, 0x2102, 0x2102, 0x2107, 0x2107, 0x210A, 0x2113, 0x2115, 0x2115,
      0x2119, 0x211D, 0x2124, 0x2124, 0x2126, 0x2126, 0x2128, 0x2128, 0x212A, 0x212D, 0x212F,
      0x2139, 0x213C, 0x213F, 0x2145, 0x2149, 0x214E, 0x214E, 0x2160, 0x2188, 0x2C00, 0x2CE4,
      0x2CEB, 0x2CF3, 0x2D00, 0x2D25, 0x2D27, 0x2D27, 0x2D2D, 0x2D2D, 0x2D30, 0x2D67, 0x2D6F,
      0x2D6F, 0x2D7F, 0x2D96, 0x2DA0, 0x2DA6, 0x2DA8, 0x2DAE, 0x2DB0, 0x2DB6, 0x2DB8, 0x2DBE,
      0x2DC0, 0x2DC6, 0x2DC8, 0x2DCE, 0x2DD0, 0x2DD6, 0x2DD8, 0x2DDE, 0x2DE0, 0x2DFF, 0x2E2F,
      0x2E2F, 0x3005, 0x3007, 0x3021, 0x302F, 0x3031, 0x3035, 0x3038, 0x303C, 0x3041, 0x3096,
      0x3099, 0x309A, 0x309D, 0x309F, 0x30A1, 0x30FA, 0x30FC, 0x30FF, 0x3105, 0x312F, 0x3131,
      0x318E, 0x31A0, 0x31BF, 0x31F0, 0x31FF, 0x3400, 0x4DBF, 0x4E00, 0xA48C, 0xA4D0, 0xA4FD,
      0xA500, 0xA60C, 0xA610, 0xA62B, 0xA640, 0xA66F, 0xA674, 0xA67D, 0xA67F, 0xA6F1, 0xA717,
      0xA71F, 0xA722, 0xA788, 0xA78B, 0xA7CD, 0xA7D0, 0xA7D1, 0xA7D3, 0xA7D3, 0xA7D5, 0xA7DC,
      0xA7F2, 0xA827, 0xA82C, 0xA82C, 0xA838, 0xA838, 0xA840, 0xA873, 0xA880, 0xA8C5, 0xA8D0,
      0xA8D9, 0xA8E0, 0xA8F7, 0xA8FB, 0xA8FB, 0xA8FD, 0xA92D, 0xA930, 0xA953, 0xA960, 0xA97C,
      0xA980, 0xA9C0, 0xA9CF, 0xA9D9, 0xA9E0, 0xA9FE, 0xAA00, 0xAA36, 0xAA40, 0xAA4D, 0xAA50,
      0xAA59, 0xAA60, 0xAA76, 0xAA7A, 0xAAC2, 0xAADB, 0xAADD, 0xAAE0, 0xAAEF, 0xAAF2, 0xAAF6,
      0xAB01, 0xAB06, 0xAB09, 0xAB0E, 0xAB11, 0xAB16, 0xAB20, 0xAB26, 0xAB28, 0xAB2E, 0xAB30,
      0xAB5A, 0xAB5C, 0xAB69, 0xAB70, 0xABEA, 0xABEC, 0xABED, 0xABF0, 0xABF9, 0xAC00, 0xD7A3,
      0xD7B0, 0xD7C6, 0xD7CB, 0xD7FB, 0xF900, 0xFA6D, 0xFA70, 0xFAD9, 0xFB00, 0xFB06, 0xFB13,
      0xFB17, 0xFB1D, 0xFB28, 0xFB2A, 0xFB36, 0xFB38, 0xFB3C, 0xFB3E, 0xFB3E, 0xFB40, 0xFB41,
      0xFB43, 0xFB44, 0xFB46, 0xFBB1, 0xFBD3, 0xFD3D, 0xFD50, 0xFD8F, 0xFD92, 0xFDC7, 0xFDF0,
      0xFDFC, 0xFE00, 0xFE0F, 0xFE20, 0xFE2F, 0xFE33, 0xFE34, 0xFE4D, 0xFE4F, 0xFE69, 0xFE69,
      0xFE70, 0xFE74, 0xFE76, 0xFEFC, 0xFEFF, 0xFEFF, 0xFF04, 0xFF04, 0xFF10, 0xFF19, 0xFF21,
      0xFF3A, 0xFF3F, 0xFF3F, 0xFF41, 0xFF5A, 0xFF66, 0xFFBE, 0xFFC2, 0xFFC7, 0xFFCA, 0xFFCF,
      0xFFD2, 0xFFD7, 0xFFDA, 0xFFDC, 0xFFE0, 0xFFE1, 0xFFE5, 0xFFE6, 0xFFF9, 0xFFFB};
    constexpr int range_count =
      sizeof(identifier_part_ranges) / sizeof(identifier_part_ranges[0]) / 2;

    int lo = 0;
    int hi = range_count - 1;
    while (lo <= hi) {
      auto const mid = (lo + hi) / 2;
      if (cu < identifier_part_ranges[2 * mid]) {
        hi = mid - 1;
      } else if (cu > identifier_part_ranges[2 * mid + 1]) {
        lo = mid + 1;
      } else {
        return true;
      }
    }
    return false;
  }

  // The code point at `str`, or -1 when it is not a well-formed 2- or 3-byte sequence. A
  // four-byte lead also reports -1: Jackson judges an astral character by its high surrogate,
  // which never continues an identifier. Answering only "can this be looked up" is what keeps
  // this independent of how many replacement characters a malformed run would produce.
  static __device__ inline int decode_bmp_code_point(char_range const& str)
  {
    auto const lead = static_cast<unsigned int>(static_cast<unsigned char>(str[0]));
    // 0xC0 and 0xC1 can only encode a value that fits in one byte, so the JDK decoder rejects them.
    if (lead >= 0xC2 && lead <= 0xDF) {
      if (str.size() < 2) { return -1; }
      auto const trail_1 = static_cast<unsigned int>(static_cast<unsigned char>(str[1]));
      if ((trail_1 & 0xC0) != 0x80) { return -1; }
      return static_cast<int>(((lead & 0x1F) << 6) | (trail_1 & 0x3F));
    }
    if (lead >= 0xE0 && lead <= 0xEF) {
      if (str.size() < 3) { return -1; }
      auto const trail_1 = static_cast<unsigned int>(static_cast<unsigned char>(str[1]));
      auto const trail_2 = static_cast<unsigned int>(static_cast<unsigned char>(str[2]));
      if ((trail_1 & 0xC0) != 0x80 || (trail_2 & 0xC0) != 0x80) { return -1; }
      // A low trail byte after 0xE0 is overlong and a high one after 0xED is a surrogate.
      if ((lead == 0xE0 && trail_1 < 0xA0) || (lead == 0xED && trail_1 >= 0xA0)) { return -1; }
      return static_cast<int>(((lead & 0x0F) << 12) | ((trail_1 & 0x3F) << 6) | (trail_2 & 0x3F));
    }
    return -1;
  }

  // Whether the character at `str` continues a root-level `true`/`false`/`null`; continuing one
  // makes the document invalid. Jackson consults `Character.isJavaIdentifierPart` only for bytes
  // at or above '0' other than ']' and '}', so every byte below that ends the keyword however
  // Java would classify it. Jackson also classifies the single UTF-16 code unit it read, so an
  // astral character is judged by its high surrogate and a malformed run by U+FFFD, neither of
  // which is an identifier part.
  static __device__ inline bool continues_root_keyword(char_range const& str)
  {
    auto const byte = static_cast<unsigned char>(str[0]);
    if (byte < '0' || byte == ']' || byte == '}') { return false; }
    if (byte < 0x80) {
      return byte == 0x7F || byte == '_' || is_digit(static_cast<char>(byte)) ||
             (byte >= 'a' && byte <= 'z') || (byte >= 'A' && byte <= 'Z');
    }

    auto const code_point = decode_bmp_code_point(str);
    return code_point >= 0 && is_java_identifier_part(static_cast<unsigned int>(code_point));
  }

  __device__ inline void skip_whitespaces()
  {
    while (!eof() && is_whitespace(chars[curr_pos])) {
      curr_pos++;
    }
  }

  static __device__ inline bool try_skip(char_range_reader& reader, char expected)
  {
    if (!reader.is_empty() && reader.current_char() == expected) {
      reader.next();
      return true;
    }
    return false;
  }

  __device__ inline bool try_skip(cudf::size_type& pos, char expected) const
  {
    if (!eof(pos) && chars[pos] == expected) {
      pos++;
      return true;
    }
    return false;
  }

  __device__ inline bool try_push_context(json_token token)
  {
    if (stack_size < MAX_JSON_NESTING_DEPTH) {
      push_context(token);
      return true;
    } else {
      return false;
    }
  }

  __device__ inline void push_context(json_token token)
  {
    bool v = json_token::START_OBJECT == token ? true : false;
    set_bit_value(context_stack, stack_size, v);
    stack_size++;
  }

  __device__ inline bool is_object_context() const
  {
    return get_bit_value(context_stack, stack_size - 1);
  }

  __device__ inline void pop_curr_context() { stack_size--; }

  __device__ inline bool is_context_stack_empty() const { return stack_size == 0; }

  __device__ inline void set_current_error() { current_token = json_token::ERROR; }

  // Rejects trailing content after a root-level scalar, as Jackson does: a root number ends only
  // at whitespace or end of input, and a root `true`/`false`/`null` only at a byte that cannot
  // continue a Java identifier.
  __device__ inline void check_root_scalar_end()
  {
    if (eof()) { return; }
    char const c = chars[curr_pos];
    if (current_token == json_token::VALUE_NUMBER_INT ||
        current_token == json_token::VALUE_NUMBER_FLOAT) {
      if (!is_whitespace(c)) { set_current_error(); }
    } else if (current_token == json_token::VALUE_TRUE ||
               current_token == json_token::VALUE_FALSE ||
               current_token == json_token::VALUE_NULL) {
      // The whole tail is passed because classifying a non-ASCII character needs its full sequence.
      if (continues_root_keyword(chars.slice(curr_pos, chars.size() - curr_pos))) {
        set_current_error();
      }
    }
  }

  __device__ inline void parse_first_token_in_value_and_set_current()
  {
    if (eof()) {
      set_current_error();
      return;
    }
    current_token_start_pos = curr_pos;
    char c                  = chars[curr_pos];
    switch (c) {
      case '{':
      case '[': {
        auto const token = c == '{' ? json_token::START_OBJECT : json_token::START_ARRAY;
        if (!try_push_context(token)) {
          max_depth_exceeded = true;
          set_current_error();
        } else {
          curr_pos++;
          current_token = token;
        }
        break;
      }
      case '"':
      case '\'': parse_string_token<true>(); break;
      case 't':
        curr_pos++;
        parse_literal<'r', 'u', 'e'>(json_token::VALUE_TRUE);
        break;
      case 'f':
        curr_pos++;
        parse_literal<'a', 'l', 's', 'e'>(json_token::VALUE_FALSE);
        break;
      case 'n':
        curr_pos++;
        parse_literal<'u', 'l', 'l'>(json_token::VALUE_NULL);
        break;
      default: parse_number_and_set_current(); break;
    }
    // An empty stack means the value just parsed is the whole document; a nested scalar is
    // already bounded by the ',', '}' or ']' its container requires.
    if (is_context_stack_empty()) { check_root_scalar_end(); }
  }

  template <bool IsValueString>
  __device__ inline bool parse_string_token(char_range to_match = char_range::null())
  {
    auto const str_reader = char_range_reader{chars.slice(curr_pos, chars.size() - curr_pos)};
    if constexpr (CoopSkip) {
      bool escaped = false;
      auto const [success, matched, end] =
        try_parse_string(str_reader,
                         char_range_reader{IsValueString ? char_range::null() : to_match},
                         &escaped,
                         coop.lane,
                         coop.width,
                         coop.mask);
      if (!success) {
        set_current_error();
        return false;
      }
      curr_pos                 = static_cast<cudf::size_type>(end - chars.data());
      current_token            = IsValueString ? json_token::VALUE_STRING : json_token::FIELD_NAME;
      coop.token_has_backslash = escaped;
      return matched;
    } else {
      auto const [success, matched, end] =
        IsValueString ? try_parse_string(str_reader)
                      : try_parse_string(str_reader, char_range_reader{to_match});
      if (!success) {
        set_current_error();
        return false;
      }
      curr_pos      = static_cast<cudf::size_type>(end - chars.data());
      current_token = IsValueString ? json_token::VALUE_STRING : json_token::FIELD_NAME;
      return matched;
    }
  }

  // Requires a control byte below 32: NUL becomes \u0000; a null output only counts bytes.
  static __device__ inline int escape_char(unsigned char c, char* output)
  {
    char letter = 0;
    switch (c) {
      case 8: letter = 'b'; break;
      case 9: letter = 't'; break;
      case 10: letter = 'n'; break;
      case 12: letter = 'f'; break;
      case 13: letter = 'r'; break;
      default: break;
    }
    if (output != nullptr) {
      output[0] = '\\';
      if (letter != 0) {
        output[1] = letter;
      } else {
        constexpr char hex[] = "0123456789ABCDEF";
        output[1]            = 'u';
        output[2]            = '0';
        output[3]            = '0';
        output[4]            = hex[c >> 4];
        output[5]            = hex[c & 0x0F];
      }
    }
    return letter != 0 ? 2 : 6;
  }

  /**
   * Advances to the first quote/backslash without consuming it; aligned loads skip ordinary runs.
   * The aligned head word must be readable, including bytes before the cursor; tails stay in range.
   * Copy=true returns bytes copied/counted and also stops at controls or a requested double quote.
   * Copy=false accepts raw controls and returns true at a stop, false if the range is exhausted.
   */
  template <bool Copy>
  static __device__ inline int swar_safe_run(char_range_reader& str,
                                             char* copy_dest,
                                             char quote_char,
                                             bool stop_on_plain_quote)
  {
    uint64_t const quote_w = static_cast<uint8_t>(quote_char) * 0x0101010101010101ULL;
    uint64_t const bs_w    = static_cast<uint8_t>('\\') * 0x0101010101010101ULL;
    // Control bytes have zero high three bits.
    uint64_t const ctl_mask = 0xE0E0E0E0E0E0E0E0ULL;
    uint64_t const plain_quote_w =
      stop_on_plain_quote ? static_cast<uint8_t>('"') * 0x0101010101010101ULL : 0ULL;

    int copied = 0;
    auto take  = [&](int n) {
      if constexpr (Copy) {
        if (copy_dest != nullptr) { memcpy(copy_dest, str.data(), n); }
      }
      str.advance(n);
      if constexpr (Copy) {
        copy_dest = copy_dest == nullptr ? nullptr : copy_dest + n;
        copied += n;
      }
    };
    auto stop64 = [&](uint64_t w) {
      // Combine stop flags; combining byte values before detecting zeros can hide matches.
      if constexpr (Copy) {
        return swar_zero_byte_flags64(w ^ quote_w) | swar_zero_byte_flags64(w ^ bs_w) |
               swar_zero_byte_flags64(w & ctl_mask) |
               (stop_on_plain_quote ? swar_zero_byte_flags64(w ^ plain_quote_w) : 0ULL);
      } else {
        return swar_zero_byte_flags64(w ^ quote_w) | swar_zero_byte_flags64(w ^ bs_w);
      }
    };
    auto stop32 = [&](uint32_t w) {
      if constexpr (Copy) {
        return swar_zero_byte_flags32(w ^ (static_cast<uint8_t>(quote_char) * 0x01010101u)) |
               swar_zero_byte_flags32(w ^ 0x5C5C5C5Cu) | swar_zero_byte_flags32(w & 0xE0E0E0E0u) |
               (stop_on_plain_quote ? swar_zero_byte_flags32(w ^ 0x22222222u) : 0u);
      } else {
        return swar_zero_byte_flags32(w ^ (static_cast<uint8_t>(quote_char) * 0x01010101u)) |
               swar_zero_byte_flags32(w ^ 0x5C5C5C5Cu);
      }
    };
    if (str.size() >= 8) {
      int const misalign  = static_cast<int>(reinterpret_cast<uintptr_t>(str.data()) & 7);
      uint64_t const w    = swar_masked_head64(str.data());
      uint64_t const stop = stop64(w);
      int const run       = (stop == 0 ? 8 : swar_lowest_flag_offset64(stop)) - misalign;
      if (run > 0) { take(run); }
      if (stop != 0) { return Copy ? copied : true; }
    } else if (str.size() >= 4) {
      int const misalign  = static_cast<int>(reinterpret_cast<uintptr_t>(str.data()) & 3);
      uint32_t const w    = swar_masked_head32(str.data());
      uint32_t const stop = stop32(w);
      int const run       = (stop == 0 ? 4 : swar_lowest_flag_offset32(stop)) - misalign;
      if (run > 0) { take(run); }
      if (stop != 0) { return Copy ? copied : true; }
    }
    while (str.size() >= 8 && (reinterpret_cast<uintptr_t>(str.data()) & 7) == 0 &&
           (copy_dest == nullptr || (reinterpret_cast<uintptr_t>(copy_dest) & 7) == 0)) {
      uint64_t const w    = swar_load64(str.data());
      uint64_t const stop = stop64(w);
      if (stop != 0) {
        int const run = swar_lowest_flag_offset64(stop);
        if (run > 0) { take(run); }
        return Copy ? copied : true;
      }
      take(8);
    }
    while (str.size() >= 4 && (reinterpret_cast<uintptr_t>(str.data()) & 3) == 0 &&
           (copy_dest == nullptr || (reinterpret_cast<uintptr_t>(copy_dest) & 3) == 0)) {
      uint32_t const w    = swar_load32(str.data());
      uint32_t const stop = stop32(w);
      if (stop != 0) {
        int const run = swar_lowest_flag_offset32(stop);
        if (run > 0) { take(run); }
        return Copy ? copied : true;
      }
      take(4);
    }
    while (!str.is_empty()) {
      char const c = str.current_char();
      if (c == quote_char || c == '\\') { return Copy ? copied : true; }
      if constexpr (Copy) {
        if ((stop_on_plain_quote && c == '"') || static_cast<uint8_t>(c) < 0x20) { return copied; }
        if (copy_dest != nullptr) { *copy_dest++ = c; }
      }
      str.next();
      if constexpr (Copy) { ++copied; }
    }
    return Copy ? copied : false;
  }

  /**
   * Decodes a previously validated quoted token and consumes its closing quote in the local reader.
   * A null destination only counts bytes. UNESCAPED omits quotes; ESCAPED emits double quotes and
   * re-escapes controls and simple escapes. Unicode escapes decode in either style.
   * Invalid input can return a partial byte count; callers must validate before using this writer.
   */
  static __device__ inline int write_string(char_range_reader& str,
                                            char* copy_destination,
                                            escape_style w_style)
  {
    if (str.is_empty()) { return 0; }
    char const quote_char = str.current_char();
    int output_size_bytes = 0;

    if (escape_style::ESCAPED == w_style) {
      output_size_bytes++;
      if (nullptr != copy_destination) { *copy_destination++ = '"'; }
    }

    str.next();

    // A double quote inside single quotes must stop the copy so quoted output can escape it.
    {
      bool const stop_on_plain_quote = (escape_style::ESCAPED == w_style);
      int const copied =
        swar_safe_run<true>(str, copy_destination, quote_char, stop_on_plain_quote);
      output_size_bytes += copied;
      if (copy_destination != nullptr) { copy_destination += copied; }
    }

    while (!str.is_empty()) {
      char const c = str.current_char();
      int const v  = static_cast<int>(c);
      if (c == quote_char) {
        str.next();

        if (escape_style::ESCAPED == w_style) {
          output_size_bytes++;
          if (nullptr != copy_destination) { *copy_destination++ = '"'; }
        }

        return output_size_bytes;
      } else if (v >= 0 && v < 32) {
        if (escape_style::UNESCAPED == w_style) {
          output_size_bytes++;
          if (copy_destination != nullptr) { *copy_destination++ = str.current_char(); }
        } else {
          int const escape_chars = escape_char(str.current_char(), copy_destination);
          if (copy_destination != nullptr) { copy_destination += escape_chars; }
          output_size_bytes += escape_chars;
        }

        str.next();
      } else if ('\\' == c) {
        str.next();
        char_range_reader to_match(char_range::null());
        bool matched_field_name{false};
        if (!try_skip_escape_part(
              str, to_match, copy_destination, w_style, output_size_bytes, matched_field_name)) {
          return output_size_bytes;
        }
      } else {
        // Quoted output escapes a double quote inside single quotes: 'A"' becomes "A\"".
        if ('\"' == c && escape_style::ESCAPED == w_style) {
          if (copy_destination != nullptr) { *copy_destination++ = '\\'; }
          output_size_bytes++;
        }

        if (copy_destination != nullptr) { *copy_destination++ = c; }
        str.next();
        output_size_bytes++;
      }
    }

    return output_size_bytes;
  }

  /**
   * From an opening quote, returns success, decoded-name match, and the cursor after close.
   * Controls and raw UTF-8 bytes are accepted; failure returns {false, false, nullptr}.
   * Only the merged walk arms collective skip; named lanes share cursor, quote, width, and
   * mask. A negative coop_lane selects serial skip; otherwise it is group-relative.
   * Initialize non-null has_backslash to false; true marks raw backslashes, not byte changes.
   */
  static __device__ inline cuda::std::tuple<bool, bool, char const*> try_parse_string(
    char_range_reader str,
    char_range_reader to_match = char_range_reader{char_range::null()},
    bool* has_backslash        = nullptr,
    int coop_lane              = -1,
    int coop_width             = 0,
    unsigned coop_mask         = 0u)
  {
    if (str.is_empty()) { return cuda::std::make_tuple(false, false, nullptr); }
    char const quote_char   = str.current_char();
    bool matched_field_name = !to_match.is_null();

    str.next();

    // Value-path skip accepts controls; matching still examines each byte serially.
    if (to_match.is_null()) {
      bool have_stop;
      if constexpr (CoopSkip) {
        have_stop = coop_lane >= 0
                      ? coop_skip_safe_run(str, quote_char, coop_lane, coop_width, coop_mask)
                      : swar_safe_run<false>(str, nullptr, quote_char, false);
      } else {
        have_stop = swar_safe_run<false>(str, nullptr, quote_char, false);
      }
      if (!have_stop) { return cuda::std::make_tuple(false, false, nullptr); }
    }

    // ASCII delimiters cannot occur inside valid UTF-8 multibyte sequences.
    while (!str.is_empty()) {
      char c = str.current_char();
      int v  = static_cast<int>(c);
      if (c == quote_char) {
        str.next();
        matched_field_name = matched_field_name && (to_match.is_null() || to_match.is_empty());
        return cuda::std::make_tuple(true, matched_field_name, str.data());
      } else if (v >= 0 && v < 32) {
        matched_field_name = matched_field_name && try_match_char(to_match, c);
        str.next();
        continue;
      } else if ('\\' == c) {
        if constexpr (CoopSkip) {
          if (has_backslash != nullptr) { *has_backslash = true; }
        }
        str.next();

        char* copy_dest_nullptr = nullptr;
        int output_size_bytes   = 0;
        if (!try_skip_escape_part(str,
                                  to_match,
                                  copy_dest_nullptr,
                                  escape_style::UNESCAPED,
                                  output_size_bytes,
                                  matched_field_name)) {
          return cuda::std::make_tuple(false, false, nullptr);
        }
      } else {
        str.next();
        matched_field_name = matched_field_name && try_match_char(to_match, c);
      }
    }

    return cuda::std::make_tuple(false, false, nullptr);
  }

  static __device__ inline bool try_match_char(char_range_reader& reader, char c)
  {
    if (!reader.is_null()) {
      if (!reader.is_empty() && reader.current_char() == c) {
        reader.next();
        return true;
      } else {
        return false;
      }
    } else {
      return true;
    }
  }

  // Starts after a backslash; accepts escaped apostrophes/slashes and advances past the escape.
  static __device__ inline bool try_skip_escape_part(char_range_reader& str,
                                                     char_range_reader& to_match,
                                                     char*& copy_dest,
                                                     escape_style w_style,
                                                     int& output_size_bytes,
                                                     bool& matched_field_name)
  {
    if (!str.is_empty()) {
      char const c = str.current_char();
      switch (c) {
        case '\"':
          if (nullptr != copy_dest && escape_style::UNESCAPED == w_style) { *copy_dest++ = c; }
          if (escape_style::ESCAPED == w_style) {
            if (copy_dest != nullptr) {
              *copy_dest++ = '\\';
              *copy_dest++ = '"';
            }
            output_size_bytes++;
          }
          output_size_bytes++;
          str.next();
          matched_field_name = matched_field_name && try_match_char(to_match, c);
          return true;
        case '\'':
          if (nullptr != copy_dest) { *copy_dest++ = c; }

          output_size_bytes++;
          str.next();
          matched_field_name = matched_field_name && try_match_char(to_match, c);
          return true;
        case '\\':
          if (nullptr != copy_dest && escape_style::UNESCAPED == w_style) { *copy_dest++ = c; }
          if (escape_style::ESCAPED == w_style) {
            if (copy_dest != nullptr) {
              *copy_dest++ = '\\';
              *copy_dest++ = '\\';
            }
            output_size_bytes++;
          }
          output_size_bytes++;
          str.next();
          matched_field_name = matched_field_name && try_match_char(to_match, c);
          return true;
        case '/':
          if (nullptr != copy_dest) { *copy_dest++ = c; }
          output_size_bytes++;
          str.next();
          matched_field_name = matched_field_name && try_match_char(to_match, c);
          return true;
        case 'b':
          if (nullptr != copy_dest && escape_style::UNESCAPED == w_style) { *copy_dest++ = '\b'; }
          if (escape_style::ESCAPED == w_style) {
            if (copy_dest != nullptr) {
              *copy_dest++ = '\\';
              *copy_dest++ = 'b';
            }
            output_size_bytes++;
          }
          output_size_bytes++;
          str.next();
          matched_field_name = matched_field_name && try_match_char(to_match, '\b');
          return true;
        case 'f':
          if (nullptr != copy_dest && escape_style::UNESCAPED == w_style) { *copy_dest++ = '\f'; }
          if (escape_style::ESCAPED == w_style) {
            if (copy_dest != nullptr) {
              *copy_dest++ = '\\';
              *copy_dest++ = 'f';
            }
            output_size_bytes++;
          }
          output_size_bytes++;
          str.next();
          matched_field_name = matched_field_name && try_match_char(to_match, '\f');
          return true;
        case 'n':
          if (nullptr != copy_dest && escape_style::UNESCAPED == w_style) { *copy_dest++ = '\n'; }
          if (escape_style::ESCAPED == w_style) {
            if (copy_dest != nullptr) {
              *copy_dest++ = '\\';
              *copy_dest++ = 'n';
            }
            output_size_bytes++;
          }
          output_size_bytes++;
          str.next();
          matched_field_name = matched_field_name && try_match_char(to_match, '\n');
          return true;
        case 'r':
          if (nullptr != copy_dest && escape_style::UNESCAPED == w_style) { *copy_dest++ = '\r'; }
          if (escape_style::ESCAPED == w_style) {
            if (copy_dest != nullptr) {
              *copy_dest++ = '\\';
              *copy_dest++ = 'r';
            }
            output_size_bytes++;
          }
          output_size_bytes++;
          str.next();
          matched_field_name = matched_field_name && try_match_char(to_match, '\r');
          return true;
        case 't':
          if (nullptr != copy_dest && escape_style::UNESCAPED == w_style) { *copy_dest++ = '\t'; }
          if (escape_style::ESCAPED == w_style) {
            if (copy_dest != nullptr) {
              *copy_dest++ = '\\';
              *copy_dest++ = 't';
            }
            output_size_bytes++;
          }
          output_size_bytes++;
          str.next();
          matched_field_name = matched_field_name && try_match_char(to_match, '\t');
          return true;
        case 'u':
          str.next();
          return try_skip_unicode(str, to_match, copy_dest, output_size_bytes, matched_field_name);
        default: return false;
      }
    } else {
      return false;
    }
  }

 public:
  /**
   * All lanes of one aligned 16- or 32-lane row group enter with identical cursor, quote, and
   * mask. group_lane is group-relative; complete aligned words, including the masked head, must
   * be readable. Short ranges use the scalar tail. True stops on the first quote or backslash;
   * false exhausts the range. Scalar parsing consumes the stop; clear windows always advance.
   */
  static __device__ inline bool coop_skip_safe_run(
    char_range_reader& str, char quote_char, int group_lane, int width, unsigned mask)
  {
    uint64_t const quote_w = static_cast<uint8_t>(quote_char) * 0x0101010101010101ULL;
    uint64_t const bs_w    = static_cast<uint8_t>('\\') * 0x0101010101010101ULL;
    // A sentinel cannot win a valid lane's first-stop ballot.
    int constexpr k_no_stop = 0x7fffffff;
    auto const resolve      = [&](uint64_t flags, int rel) {
      unsigned const ballot = __ballot_sync(mask, flags != 0);
      if (ballot == 0) { return false; }
      int const winner = __ffs(ballot) - 1;  // absolute lane, group-uniform
      str.advance(__shfl_sync(mask, rel, winner % width, width));
      return true;
    };

    if (str.size() >= 8) {
      int const misalign = static_cast<int>(reinterpret_cast<uintptr_t>(str.data()) & 7);
      int const avail    = misalign + cuda::std::min<int>(str.size(), 8 * width);
      // A partial word stays for the scalar tail to avoid skipping its bytes.
      int const nfull_words    = cuda::std::min(avail / 8, width);
      bool const word_in_range = group_lane < nfull_words;
      uint64_t const w     = word_in_range ? swar_load64(str.data() - misalign + 8 * group_lane) |
                                           (group_lane == 0 ? ((1ULL << (misalign * 8)) - 1) : 0ULL)
                                           : ~0ULL;
      uint64_t const flags = swar_zero_byte_flags64(w ^ quote_w) | swar_zero_byte_flags64(w ^ bs_w);
      int const rel =
        flags != 0 ? 8 * group_lane + swar_lowest_flag_offset64(flags) - misalign : k_no_stop;
      if (resolve(flags, rel)) { return true; }
      // Advance only past complete words; the partial tail remains unscanned.
      str.advance(8 * nfull_words - misalign);
    }

    // Out-of-range lanes use sentinel words and cannot vote for a stop.
    while (str.size() >= 8) {
      int const size_now       = static_cast<int>(str.size());
      int const nfull_words    = cuda::std::min(size_now / 8, width);
      bool const word_in_range = group_lane < nfull_words;
      uint64_t const w         = word_in_range ? swar_load64(str.data() + 8 * group_lane) : ~0ULL;
      uint64_t const flags = swar_zero_byte_flags64(w ^ quote_w) | swar_zero_byte_flags64(w ^ bs_w);
      int const rel = flags != 0 ? 8 * group_lane + swar_lowest_flag_offset64(flags) : k_no_stop;
      if (resolve(flags, rel)) { return true; }
      str.advance(8 * nfull_words);
    }

    // The caller's scalar resume consumes a stop byte and records backslashes.
    while (!str.is_empty()) {
      char const c = str.current_char();
      if (c == quote_char || c == '\\') { return true; }
      str.next();
    }
    return false;
  }

  // Call is_hex_digit first: zero also denotes a non-hex byte, so this is not a validator.
  static __device__ inline uint8_t hex_value(char c)
  {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return 0;
  }

  static __device__ cudf::size_type bytes_in_char_utf8(cudf::char_utf8 character)
  {
    return 1 + static_cast<cudf::size_type>((character & 0x0000'FF00u) > 0) +
           static_cast<cudf::size_type>((character & 0x00FF'0000u) > 0) +
           static_cast<cudf::size_type>((character & 0xFF00'0000u) > 0);
  }

  // Packs UTF-8 bytes, not a Unicode code-point value; from_char_utf8 emits them in byte order.
  static __device__ cudf::char_utf8 codepoint_to_utf8(uint32_t unchr)
  {
    cudf::char_utf8 utf8 = 0;
    if (unchr < 0x0000'0080) {
      utf8 = unchr;
    } else if (unchr < 0x0000'0800) {
      utf8 = (unchr << 2) & 0x1F00;
      utf8 |= (unchr & 0x3F);
      utf8 |= 0x0000'C080;
    } else if (unchr < 0x0001'0000) {
      utf8 = (unchr << 4) & 0x0F'0000;
      utf8 |= (unchr << 2) & 0x00'3F00;
      utf8 |= (unchr & 0x3F);
      utf8 |= 0x00E0'8080;
    } else if (unchr < 0x0011'0000) {
      utf8 = (unchr << 6) & 0x0700'0000;
      utf8 |= (unchr << 4) & 0x003F'0000;
      utf8 |= (unchr << 2) & 0x0000'3F00;
      utf8 |= (unchr & 0x3F);
      utf8 |= 0xF080'8080u;
    }
    return utf8;
  }

  static __device__ cudf::size_type from_char_utf8(cudf::char_utf8 character, char* str)
  {
    cudf::size_type const chr_width = bytes_in_char_utf8(character);
    for (cudf::size_type idx = 0; idx < chr_width; ++idx) {
      str[chr_width - idx - 1] = static_cast<char>(character) & 0xFF;
      character                = character >> 8;
    }
    return chr_width;
  }

  /**
   * Starts after \u; reads four hex digits.
   * Pairs a high surrogate only with an immediately following \u low surrogate.
   * E.g. \uD83E\uDD66 becomes U+1F966; unpaired surrogates are encoded directly.
   */
  static __device__ bool try_skip_unicode(char_range_reader& str,
                                          char_range_reader& to_match,
                                          char*& copy_dest,
                                          int& output_size_bytes,
                                          bool& matched_field_name)
  {
    cudf::char_utf8 code_point = 0;
    for (size_t i = 0; i < 4; i++) {
      if (str.is_empty()) { return false; }
      char const c = str.current_char();
      str.next();
      if (!is_hex_digit(c)) { return false; }
      code_point = (code_point * 16) + hex_value(c);
    }

    if (code_point >= 0xD800 && code_point <= 0xDBFF) {
      if (str.size() >= 6) {
        if (str[0] == '\\' && str[1] == 'u' && is_hex_digit(str[2]) && is_hex_digit(str[3]) &&
            is_hex_digit(str[4]) && is_hex_digit(str[5])) {
          cudf::char_utf8 low_surrogate = 0;
          for (size_t i = 0; i < 4; i++) {
            char const c  = str[i + 2];
            low_surrogate = (low_surrogate * 16) + hex_value(c);
          }
          if (low_surrogate >= 0xDC00 && low_surrogate <= 0xDFFF) {
            code_point = 0x10000 + ((code_point - 0xD800) << 10) + (low_surrogate - 0xDC00);
            str.next();
            str.next();
            str.next();
            str.next();
            str.next();
            str.next();
          }
        }
      }
    }

    auto utf_char = codepoint_to_utf8(code_point);
    // One decoded code point, including a combined surrogate pair, needs at most four UTF-8 bytes.
    char buff[4];
    cudf::size_type const bytes = from_char_utf8(utf_char, buff);
    output_size_bytes += bytes;

    // Decoded bytes are not re-escaped, even for quotes, backslashes or controls.
    if (nullptr != copy_dest) {
      for (cudf::size_type i = 0; i < bytes; i++) {
        *copy_dest++ = buff[i];
      }
    }

    if (matched_field_name && !to_match.is_null()) {
      for (cudf::size_type i = 0; i < bytes; i++) {
        if (to_match.is_empty() || to_match.current_char() != buff[i]) {
          matched_field_name = false;
          break;
        }
        to_match.next();
      }
    }

    return true;
  }

  /**
   * Compares a validated quoted field name with decoded candidate bytes, without moving parser
   * state. `raw` must be the whole raw token including both quotes, as current_range returns for
   * a FIELD_NAME token; `candidate` holds already-decoded bytes. Escape-free names decode to
   * their own bytes and match by plain byte compare that returns at the first mismatch; names
   * containing an escape delegate to try_parse_string — the single decoder for simple escapes
   * and \u including surrogate pairs — whose decoded bytes are never re-escaped. Returns false
   * when the raw name ends before the candidate is consumed, when an escape is invalid, or when
   * bytes follow the closing quote.
   */
  static __device__ bool match_decoded_name(char_range raw, cudf::string_view candidate)
  {
    if (raw.is_empty()) { return false; }
    // Failed probes dominate the multi-child name scan, so compare escape-free names byte by
    // byte and return at the first mismatch instead of decoding the whole token. Engagement
    // requires a same-quote wrapped token whose content holds neither a backslash nor the
    // quote byte: then the decoded content is exactly the raw content, and a byte compare
    // decides the match without the decoder. Coupling: this compare must mirror whatever
    // equivalence try_parse_string applies to escape-free content; if matching gains a
    // normalization step (e.g. malformed UTF-8 mapped to a replacement character), the
    // escape-free branch must adopt it too or it will disagree with the delegated result.
    if (raw.size() >= 2 && raw.data()[0] == raw.data()[raw.size() - 1]) {
      char const quote_char       = raw.data()[0];
      cudf::size_type const clen  = raw.size() - 2;
      char const* content         = raw.data() + 1;
      cudf::size_type const limit = clen < candidate.size_bytes() ? clen : candidate.size_bytes();
      cudf::size_type ci          = 0;
      for (; ci < limit; ++ci) {
        char const c = content[ci];
        // Escapes and stray delimiters need the decoder's semantics; hand the token over.
        if (c == '\\' || c == quote_char) { break; }
        if (c != candidate.data()[ci]) { return false; }
      }
      if (ci == clen) { return ci == candidate.size_bytes(); }
      // The loop reached the candidate's end with content left: every remaining content byte
      // decodes to at least one byte, so the candidate can no longer match. Anything else
      // broke on an escape or delimiter and delegates.
      if (ci == candidate.size_bytes()) { return false; }
    }
    auto const [success, matched, end] =
      try_parse_string(char_range_reader(raw), char_range_reader(candidate));
    return success && matched && end == raw.data() + raw.size();
  }

 private:
  // Number grammar: `-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?`; 1e01 is valid, 01 is not.
  __device__ inline void parse_number_and_set_current()
  {
    try_skip(curr_pos, '-');

    bool is_float            = false;
    int number_digits_length = 0;
    if (try_unsigned_number(is_float, number_digits_length)) {
      if (check_max_num_len(number_digits_length)) {
        current_token = (is_float ? json_token::VALUE_NUMBER_FLOAT : json_token::VALUE_NUMBER_INT);
      } else {
        set_current_error();
      }
    } else {
      set_current_error();
    }
  }

  static __device__ inline bool check_max_num_len(int number_digits_length)
  {
    return max_num_len <= 0 || (max_num_len > 0 && number_digits_length <= max_num_len);
  }

  // Only sets is_float to true and adds to the digit count; callers initialize both.
  __device__ inline bool try_unsigned_number(bool& is_float, int& number_digits_length)
  {
    if (!eof()) {
      char const c = chars[curr_pos];
      if (c >= '1' && c <= '9') {
        curr_pos++;
        number_digits_length++;
        number_digits_length += skip_zero_or_more_digits();
        return parse_number_from_fraction(is_float, number_digits_length);
      } else if (c == '0') {
        curr_pos++;
        number_digits_length++;

        if (!eof()) {
          char const next_char_after_zero = chars[curr_pos];
          if (next_char_after_zero >= '0' && next_char_after_zero <= '9') { return false; }
        }

        return parse_number_from_fraction(is_float, number_digits_length);
      } else {
        return false;
      }
    } else {
      return false;
    }
  }

  __device__ inline bool parse_number_from_fraction(bool& is_float, int& number_digits_length)
  {
    if (try_skip(curr_pos, '.')) {
      is_float = true;
      if (!try_skip_one_or_more_digits(number_digits_length)) { return false; }
    }

    if (!eof() && (chars[curr_pos] == 'e' || chars[curr_pos] == 'E')) {
      curr_pos++;
      is_float = true;
      return try_parse_exp(number_digits_length);
    }

    return true;
  }

  __device__ inline int skip_zero_or_more_digits()
  {
    int digits = 0;
    while (!eof()) {
      if (is_digit(chars[curr_pos])) {
        digits++;
        curr_pos++;
      } else {
        break;
      }
    }
    return digits;
  }

  __device__ inline bool try_skip_one_or_more_digits(int& number_digits_length)
  {
    if (!eof() && is_digit(chars[curr_pos])) {
      curr_pos++;
      number_digits_length++;
      number_digits_length += skip_zero_or_more_digits();
      return true;
    } else {
      return false;
    }
  }

  // The exponent marker has already been consumed.
  __device__ inline bool try_parse_exp(int& number_digits_length)
  {
    if (!eof() && (chars[curr_pos] == '+' || chars[curr_pos] == '-')) { curr_pos++; }

    return try_skip_one_or_more_digits(number_digits_length);
  }

  template <char... Chars>
  __device__ inline void parse_literal(json_token token)
  {
    if ((try_skip(curr_pos, Chars) && ...)) {
      current_token = token;
    } else {
      set_current_error();
    }
  }

  __device__ inline void parse_field_name_and_set_current(
    bool& matched_field_name, char_range to_match_field_name = char_range::null())
  {
    current_token_start_pos = curr_pos;
    // Spark leaves ALLOW_UNQUOTED_FIELD_NAMES off, but the string scanner adopts any byte as
    // the delimiter, so a missing opening quote must be rejected here.
    if (eof() || (chars[curr_pos] != '"' && chars[curr_pos] != '\'')) {
      // The caller returns this out-parameter even on the error path.
      matched_field_name = false;
      set_current_error();
      return;
    }
    matched_field_name = parse_string_token<false>(to_match_field_name);
  }

  // Inspecting callers zero separator; this only sets ':' or ','. Matching is FIELD_NAME-only.
  __device__ inline void parse_next_token_and_set_current(
    char& separator, bool& matched_field_name, char_range to_match_field_name = char_range::null())
  {
    auto const close = [&](json_token token) {
      current_token_start_pos = curr_pos;
      curr_pos++;
      pop_curr_context();
      current_token = token;
    };
    skip_whitespaces();
    if (!eof()) {
      char const c = chars[curr_pos];
      if (is_context_stack_empty()) {
        if (current_token == json_token::INIT) {
          parse_first_token_in_value_and_set_current();
        } else {
          // Trailing input after the root value is ignored.
          current_token = json_token::SUCCESS;
        }
      } else {
        if (is_object_context()) {
          if (current_token == json_token::START_OBJECT) {
            if (c == '}') {
              close(json_token::END_OBJECT);
            } else {
              parse_field_name_and_set_current(matched_field_name, to_match_field_name);
            }
          } else if (current_token == json_token::FIELD_NAME) {
            if (c == ':') {
              separator = ':';
              curr_pos++;
              skip_whitespaces();
              parse_first_token_in_value_and_set_current();
            } else {
              set_current_error();
            }
          } else {
            if (c == '}') {
              close(json_token::END_OBJECT);
            } else if (c == ',') {
              separator = ',';
              curr_pos++;
              skip_whitespaces();
              parse_field_name_and_set_current(matched_field_name, to_match_field_name);
            } else {
              set_current_error();
            }
          }
        } else {
          if (current_token == json_token::START_ARRAY) {
            if (c == ']') {
              close(json_token::END_ARRAY);
            } else {
              parse_first_token_in_value_and_set_current();
            }
          } else {
            if (c == ',') {
              separator = ',';
              curr_pos++;
              skip_whitespaces();
              parse_first_token_in_value_and_set_current();
            } else if (c == ']') {
              close(json_token::END_ARRAY);
            } else {
              set_current_error();
            }
          }
        }
      }
    } else {
      if (is_context_stack_empty() && current_token != json_token::INIT) {
        current_token = json_token::SUCCESS;
      } else {
        set_current_error();
      }
    }
  }

 public:
  /**
   * Arms only the identical-state merged walk; lane is the absolute warp lane, width is 16 or
   * 32, and mask names exactly that aligned row group. Every named lane must reach each
   * collective. General evaluation and lane-strided materialization stay unarmed, even with
   * CoopSkip=true.
   */
  __device__ inline void enable_warp_cooperative_skip(int lane, int width, unsigned mask)
  {
    if constexpr (CoopSkip) {
      coop.lane  = lane % width;
      coop.width = width;
      coop.mask  = mask;
    }
  }

  // ERROR and SUCCESS end the token stream even before input ends; SUCCESS ignores trailing bytes.
  // Keep the cooperative instantiation out-of-line to avoid merged-loop bloat while letting the
  // serial evaluator inline without ABI call overhead.
  __device__ json_token next_token()
  {
    if constexpr (CoopSkip) {
      return next_token_noinline();
    } else {
      return next_token_impl();
    }
  }

  // The match result is valid only for FIELD_NAME.
  __device__ bool parse_next_token_with_matching(cudf::string_view to_match_field_name)
  {
    // The write-only separator output is ignored.
    char separator          = 0;
    bool matched_field_name = false;
    parse_next_token_and_set_current(
      separator, matched_field_name, char_range{to_match_field_name});
    return matched_field_name;
  }

  // Valid only for the just-parsed numeric token.
  __device__ inline cudf::size_type number_len() const
  {
    return curr_pos - current_token_start_pos;
  }

  __device__ json_token get_current_token() const { return current_token; }

  // Requires CoopSkip=true and VALUE_STRING; reports raw backslashes, not decoded-byte changes.
  __device__ inline bool current_token_is_escaped_string() const
  {
    if constexpr (CoopSkip) { return coop.token_has_backslash; }
    return false;
  }

  // Requires CoopSkip=true and FIELD_NAME; false permits raw-byte comparison and length
  // buckets.
  __device__ inline bool current_token_is_escaped_field_name() const
  {
    if constexpr (CoopSkip) { return coop.token_has_backslash; }
    return false;
  }

  // Raw string and field-name ranges include both quotes and retain escapes.
  __device__ inline char_range current_range() const
  {
    return chars.slice(current_token_start_pos, curr_pos - current_token_start_pos);
  }

  /**
   * Opening object/array tokens advance to their matching end; other tokens stay in place.
   * INIT, ERROR, SUCCESS or malformed children return false.
   */
  __device__ bool try_skip_children()
  {
    if (current_token == json_token::ERROR || current_token == json_token::INIT ||
        current_token == json_token::SUCCESS) {
      return false;
    }

    if (current_token != json_token::START_OBJECT && current_token != json_token::START_ARRAY) {
      return true;
    }

    json_token t;
    int open = 1;
    do {
      t = next_token();
      if (t == json_token::START_OBJECT || t == json_token::START_ARRAY) {
        ++open;
      } else if (t == json_token::END_OBJECT || t == json_token::END_ARRAY) {
        if (--open == 0) { return true; }
      } else if (t == json_token::ERROR) {
        return false;
      }
    } while (t != json_token::SUCCESS);
    return false;
  }

  /**
   * Returns bytes written or counted for the current token without advancing parser state.
   * A null destination only counts bytes; strings follow style, numbers normalize in either style.
   * UNESCAPED omits quotes; ESCAPED emits double quotes and re-escapes controls and simple escapes.
   * Unicode escapes decode in either style.
   * E.g. \u4E2D\u56FD becomes six bytes: E4 B8 AD E5 9B BD; quoted output adds two bytes.
   * ESCAPED: a lone double quote becomes four bytes (quote, backslash, quote, quote).
   * Integer -0 becomes 0; floats normalize through double, e.g. 200.000 becomes 200.0.
   * Other integers retain their spelling; INIT, ERROR and SUCCESS produce zero bytes.
   */
  __device__ cudf::size_type write_token_text(char* destination, escape_style style) const
  {
    switch (current_token) {
      case json_token::VALUE_TRUE: return write_lit(destination, "true", 4);
      case json_token::VALUE_FALSE: return write_lit(destination, "false", 5);
      case json_token::VALUE_NULL: return write_lit(destination, "null", 4);
      case json_token::VALUE_NUMBER_INT:
        if (number_len() == 2 && chars[current_token_start_pos] == '-' &&
            chars[current_token_start_pos + 1] == '0') {
          if (nullptr != destination) *destination++ = '0';
          return 1;
        }
        if (nullptr != destination) {
          for (cudf::size_type i = 0; i < number_len(); ++i) {
            *destination++ = chars[current_token_start_pos + i];
          }
        }
        return number_len();
      case json_token::VALUE_NUMBER_FLOAT: {
        // Floats can expand: 1E308 becomes 1.0E308; 0.003 stays 0.003, but 0.0003 becomes 3.0E-4.
        // Trailing zeros drop: 351.980 becomes 351.98; 0.0000000000003 becomes 3.0E-13.
        // Large finite values also normalize: 12345678900000000000.0 becomes 1.23456789E19.
        // Even raw output quotes overflow: 1.0E309 becomes "Infinity", -1E309 becomes "-Infinity".
        double d_value =
          cudf::strings::detail::stod(chars.slice_sv(current_token_start_pos, number_len()));
        return cudf_spark_jni::ftos_converter::double_normalization(d_value, destination);
      }
      case json_token::VALUE_STRING:
      case json_token::FIELD_NAME: {
        char_range_reader reader(current_range());
        return write_string(reader, destination, style);
      }
      case json_token::START_ARRAY:
        if (nullptr != destination) { *destination++ = '['; }
        return 1;
      case json_token::END_ARRAY:
        if (nullptr != destination) { *destination++ = ']'; }
        return 1;
      case json_token::START_OBJECT:
        if (nullptr != destination) { *destination++ = '{'; }
        return 1;
      case json_token::END_OBJECT:
        if (nullptr != destination) { *destination++ = '}'; }
        return 1;
      case json_token::SUCCESS:
      case json_token::ERROR:
      case json_token::INIT: return 0;
    }
    return 0;
  }

  /**
   * Serializes one value with normalized tokens and separators, not a verbatim source copy.
   * A null destination counts bytes; containers advance to their matching close token.
   * Returns {false, sum_copy_len} when the copy itself fails midway through a container — the
   * count covers the bytes written before the error and must reach the out-of-bound check —
   * and {false, 0} for invalid tokens or malformed children; partial writes are invalid.
   */
  __device__ cuda::std::pair<bool, size_t> copy_current_structure(char* copy_to)
  {
    switch (current_token) {
      case json_token::INIT:
      case json_token::ERROR:
      case json_token::SUCCESS:
      case json_token::FIELD_NAME:
      case json_token::END_ARRAY:
      case json_token::END_OBJECT: return {false, 0};
      case json_token::VALUE_NUMBER_INT:
      case json_token::VALUE_NUMBER_FLOAT:
      case json_token::VALUE_STRING:
      case json_token::VALUE_TRUE:
      case json_token::VALUE_FALSE:
      case json_token::VALUE_NULL: {
        size_t copy_len = write_token_text(copy_to, escape_style::ESCAPED);
        return {true, copy_len};
      }
      case json_token::START_ARRAY:
      case json_token::START_OBJECT: {
        // The matching end token lowers stack_size by one from this saved depth.
        size_t sum_copy_len   = 0;
        int backup_stack_size = stack_size;

        int len = write_token_text(copy_to, escape_style::ESCAPED);
        sum_copy_len += len;
        if (nullptr != copy_to) { copy_to += len; }

        while (true) {
          char separator = 0;
          bool matched_field_name;  // ignored
          parse_next_token_and_set_current(separator, matched_field_name);

          // check the JSON format
          if (current_token == json_token::ERROR) {
            // The bytes copied before the error are real; report them.
            return {false, sum_copy_len};
          }

          if (separator != 0) {
            sum_copy_len++;
            if (nullptr != copy_to) { *copy_to++ = separator; }
          }
          len = write_token_text(copy_to, escape_style::ESCAPED);
          sum_copy_len += len;
          if (nullptr != copy_to) { copy_to += len; }

          if (backup_stack_size - 1 == stack_size) { return {true, sum_copy_len}; }
        }
      }
    }

    return {false, 0};
  }

  __device__ inline bool max_nesting_depth_exceeded() const { return max_depth_exceeded; }

 private:
  __device__ json_token next_token_impl()
  {
    // These write-only outputs are ignored.
    char separator = 0;
    bool matched_field_name;
    parse_next_token_and_set_current(separator, matched_field_name);
    return current_token;
  }

  __device__ __noinline__ json_token next_token_noinline() { return next_token_impl(); }

  struct coop_state {
    // Tracks raw backslashes in the last string token; populated only with CoopSkip=true.
    bool token_has_backslash = false;
    // Only the merged walk arms cooperative skip; -1 selects serial SWAR elsewhere.
    int lane      = -1;
    int width     = 0;
    unsigned mask = 0u;
  };
  struct empty_coop_state {};

  char_range const chars;
  cudf::size_type curr_pos;
  // One bit per nesting level: 1 for object, 0 for array.
  int64_t context_stack{};
  int stack_size = 0;
  cudf::size_type current_token_start_pos;
  json_token current_token;

  bool max_depth_exceeded;
  [[no_unique_address]] cuda::std::conditional_t<CoopSkip, coop_state, empty_coop_state> coop{};
};

// General evaluation uses the serial specialization.
using json_parser = json_parser_impl<>;

}  // namespace cudf_spark_jni
