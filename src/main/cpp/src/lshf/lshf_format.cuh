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

#pragma once

#include "lshf_shuffle.hpp"

#include <cudf/types.hpp>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace spark_rapids_jni::lshf::detail {

// ============================================================================
// LSHF v1 Wire Format Specification (little-endian host/device layout)
// ============================================================================
//
// Outer framing:
//   - Kudo-framed mode (include_kudo_header = true):
//       Each non-empty partition begins with a big-endian KudoTableHeader of
//       28 + ceil(num_cols / 8) bytes carrying magic kKudoLshfMagic ("KLSH",
//       0x4B4C5348) and totalDataLen = LSHF frame byte length.
//   - Unframed mode (include_kudo_header = false, UCX):
//       Each non-empty partition starts directly at LshfHeader (8B-aligned).
//
// Inner LSHF v1 frame (all fields little-endian; all offsets relative to start
// of LshfHeader; all column payloads and null masks 8-byte aligned; all
// padding and mask tail bytes are zero-filled):
//   [0 .. 16)                          LshfHeader
//   [16 .. 16 + num_cols * 40)         ShufColMeta[num_cols]
//   [align8(16 + num_cols * 40) ..)    Column payloads & optional validity masks
//
// Per-encoding payload layouts & `ShufColMeta::extra` meaning:
//   - RAW_FIXED (0):
//       Any non-nested fixed-width type. `payload_size == num_rows * sizeof(T)`.
//       `extra == 0`.
//   - FOR_BITPACK (1):
//       Integer / BOOL8 / TIMESTAMP_* / DURATION_* / DECIMAL32 / DECIMAL64
//       (not UINT64, FLOAT*, DECIMAL128, or STRING).
//       Rows are split into `nc = ceil(num_rows / 256)` blocks:
//         [off_min  .. +nc*8)  int64_t  mins[nc]   (block minimum)
//         [off_bw   .. +nc*1)  uint8_t  bws[nc]    (bit width in [0, 64])
//         [off_cwo  .. +nc*4)  uint32_t cwo[nc]    (word offset into `words`)
//         [off_pack .. end)    uint64_t words[W]   (packed unsigned deltas)
//       `extra == 0`.
//   - DICT_BITPACK (2):
//       STRING only (wire type_id == STRING; DICTIONARY32 inputs decode as STRING).
//       [0 .. 16)                            DictPayloadHeader
//       [16 .. 16 + (dict_size + 1) * 4)     int32_t dict_offsets[dict_size + 1]
//       [+0 .. +key_bytes)                   char    dict_chars[key_bytes]
//       [codes_offset .. payload_size)       FOR_BITPACK stream of int32 codes
//       `extra == dict_size`.
//   - RAW_STRING (3):
//       STRING only.
//       [0 .. (num_rows + 1) * 4)            int32_t offsets[num_rows + 1] (0-based)
//       [(num_rows + 1) * 4 .. payload_size) char    chars[extra]
//       `extra == raw_char_bytes`.
//   - NVCOMP_LZ4 (4):
//       DECIMAL128 / FLOAT32 / FLOAT64 only.
//       Raw nvCOMP LZ4 compressed byte stream of `num_rows * sizeof(T)` bytes.
//       `extra == payload_size` (compressed byte count).
//   - STRING_LZ4 (5):
//       STRING only.
//       [0 .. (num_rows + 1) * 4)            int32_t offsets[num_rows + 1] (0-based)
//       [(num_rows + 1) * 4 .. payload_size) nvCOMP LZ4 stream of `offsets[num_rows]` chars
//       `extra == compressed_char_bytes` (`payload_size - (num_rows + 1) * 4`).
//   - FLOAT_ALP (6):
//       FLOAT32 / FLOAT64 only. Exact IEEE-754 decimal quantization `q = llround(x * 10^extra)`
//       stored in a FOR_BITPACK stream. `extra` is the decimal exponent in [0, 4].
//
// Validity mask:
//   - `has_nulls == 0`: `null_offset == 0`, `null_size == 0` (all rows valid).
//   - `has_nulls == 1`: `null_offset` is 8B-aligned, `null_size` holds at least
//     `ceil(num_rows / 32) * 4` bytes of cuDF-format validity bitmask (LSB-first,
//     1 = valid, 0 = null), zero-padded to `null_size`.
//
// Unknown `version` or unknown `encoding` values are rejected with `cudf::logic_error`.

constexpr uint32_t kShufBlkSize    = 256u;
constexpr size_t kSharedBufAlign   = 64u;
constexpr uint32_t kMaxDictSize    = 1024u;
constexpr uint32_t kMaxDictBytes   = 20480u;
constexpr uint32_t kProbeMaxDist   = 512u;
constexpr uint32_t kProbeSlots     = 1024u;
constexpr size_t kMinLz4ChunkBytes = 256u;
constexpr size_t kMaxLz4ChunkBytes = 16u << 20;  // 16 MiB nvCOMP LZ4 limit
constexpr size_t kMinLz4TotalBytes = 65536u;

__host__ __device__ constexpr uint64_t align8(uint64_t v) noexcept { return (v + 7ULL) & ~7ULL; }

__host__ __device__ constexpr size_t align64(size_t v) noexcept
{
  return (v + (kSharedBufAlign - 1u)) & ~(kSharedBufAlign - 1u);
}

enum class ShufEnc : uint8_t {
  RAW_FIXED    = 0,
  FOR_BITPACK  = 1,
  DICT_BITPACK = 2,
  RAW_STRING   = 3,
  NVCOMP_LZ4   = 4,
  STRING_LZ4   = 5,
  FLOAT_ALP    = 6,
};

struct DictPayloadHeader {
  uint32_t dict_size;
  uint32_t key_bytes;
  uint64_t codes_offset;
};
static_assert(sizeof(DictPayloadHeader) == 16);

struct ShufColMeta {
  uint64_t payload_offset;  // relative to start of LshfHeader, 8B-aligned
  uint64_t payload_size;
  uint64_t null_offset;  // relative to start of LshfHeader, 8B-aligned (0 if !has_nulls)
  uint32_t null_size;
  uint32_t null_count;  // reserved (0; computed during decode)
  uint32_t extra;       // encoding-specific metadata (see specification above)
  uint8_t encoding;
  uint8_t has_nulls;
  int8_t scale;
  uint8_t type_id;
};
static_assert(sizeof(ShufColMeta) == 40);

struct LshfHeader {
  uint32_t magic;
  uint32_t num_rows;
  uint32_t num_cols;
  uint32_t version;
};
static_assert(sizeof(LshfHeader) == 16);

// Shared FOR256 section offsets used by both encoder sizing/packing and decoder validation/reading.
struct For256Layout {
  size_t off_min;
  size_t off_bw;
  size_t off_cwo;
  size_t off_pack;

  __host__ __device__ static constexpr For256Layout compute(uint32_t num_blocks) noexcept
  {
    size_t const o_min = 0u;
    size_t const o_bw  = o_min + static_cast<size_t>(num_blocks) * sizeof(int64_t);
    size_t const o_cwo = static_cast<size_t>(align8(o_bw + static_cast<size_t>(num_blocks)));
    size_t const o_pack =
      static_cast<size_t>(align8(o_cwo + static_cast<size_t>(num_blocks) * sizeof(uint32_t)));
    return {o_min, o_bw, o_cwo, o_pack};
  }
};

struct DecodeSliceTask {
  uint64_t payload_off;   // 8-byte aligned offset inside d_data
  uint64_t payload_size;  // validated byte length of this slice's column payload
  uint64_t null_off;      // 8-byte aligned offset inside d_data (0 if !has_nulls)
  uint32_t out_row_off;   // destination row offset inside coalesced output column
  uint32_t num_rows;
  uint32_t extra;
  uint8_t encoding;
  uint8_t has_nulls;
  uint16_t pad;
};

struct StrProbeDesc {
  int32_t const* offsets;
  char const* chars;
  cudf::bitmask_type const* null_mask;
  uint32_t col_off;
  uint32_t nrows;
};

inline void write_be32(uint8_t* p, uint32_t v) noexcept
{
  p[0] = static_cast<uint8_t>((v >> 24) & 0xFFu);
  p[1] = static_cast<uint8_t>((v >> 16) & 0xFFu);
  p[2] = static_cast<uint8_t>((v >> 8) & 0xFFu);
  p[3] = static_cast<uint8_t>(v & 0xFFu);
}

inline size_t kudo_header_size(uint32_t num_cols) noexcept { return 28u + ((num_cols + 7u) / 8u); }

inline bool is_for_i64_type(cudf::type_id tid) noexcept
{
  switch (tid) {
    case cudf::type_id::INT64:
    case cudf::type_id::TIMESTAMP_SECONDS:
    case cudf::type_id::TIMESTAMP_MILLISECONDS:
    case cudf::type_id::TIMESTAMP_MICROSECONDS:
    case cudf::type_id::TIMESTAMP_NANOSECONDS:
    case cudf::type_id::DURATION_SECONDS:
    case cudf::type_id::DURATION_MILLISECONDS:
    case cudf::type_id::DURATION_MICROSECONDS:
    case cudf::type_id::DURATION_NANOSECONDS:
    case cudf::type_id::DECIMAL64: return true;
    default: return false;
  }
}

inline bool is_for_i32_type(cudf::type_id tid) noexcept
{
  switch (tid) {
    case cudf::type_id::INT32:
    case cudf::type_id::TIMESTAMP_DAYS:
    case cudf::type_id::DURATION_DAYS:
    case cudf::type_id::DECIMAL32: return true;
    default: return false;
  }
}

inline bool is_for_supported_type(cudf::type_id tid) noexcept
{
  return is_for_i64_type(tid) || is_for_i32_type(tid) || tid == cudf::type_id::UINT32 ||
         tid == cudf::type_id::INT16 || tid == cudf::type_id::UINT16 ||
         tid == cudf::type_id::INT8 || tid == cudf::type_id::UINT8 || tid == cudf::type_id::BOOL8;
}

inline bool is_decimal_type(cudf::type_id tid) noexcept
{
  return tid == cudf::type_id::DECIMAL32 || tid == cudf::type_id::DECIMAL64 ||
         tid == cudf::type_id::DECIMAL128;
}

__device__ __forceinline__ uint8_t d_bits_needed(uint64_t range) noexcept
{
  return (range == 0ULL) ? 0u : static_cast<uint8_t>(64 - __clzll(range));
}

__device__ __forceinline__ void st_u64_u(uint8_t* dst, uint64_t v) noexcept
{
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    dst[k] = static_cast<uint8_t>((v >> (8 * k)) & 0xFFu);
  }
}

__device__ __forceinline__ void st_u32_u(uint8_t* dst, uint32_t v) noexcept
{
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    dst[k] = static_cast<uint8_t>((v >> (8 * k)) & 0xFFu);
  }
}

__device__ __forceinline__ uint64_t float_raw_bits(float v) noexcept
{
  return static_cast<uint64_t>(__float_as_uint(v));
}

__device__ __forceinline__ uint64_t float_raw_bits(double v) noexcept
{
  return static_cast<uint64_t>(__double_as_longlong(v));
}

__device__ __forceinline__ double alp_factor_for_exp(uint32_t exp) noexcept
{
  switch (exp) {
    case 0u: return 1.0;
    case 1u: return 10.0;
    case 2u: return 100.0;
    case 3u: return 1000.0;
    default: return 10000.0;
  }
}

template <typename T>
__device__ __forceinline__ bool alp_exact_quantize(T x, double f, int64_t& out_q) noexcept
{
  double const d = static_cast<double>(x);
  if (!isfinite(d)) { return false; }
  // Reject negative zero so -0.0 preserves its exact IEEE-754 sign bit via RAW_FIXED.
  if (d == 0.0 && signbit(d)) { return false; }
  double const scaled = d * f;
  if (fabs(scaled) > 4.5e15) { return false; }
  long long const q = llround(scaled);
  T const recon     = static_cast<T>(static_cast<double>(q) / f);
  if (float_raw_bits(recon) != float_raw_bits(x)) { return false; }
  out_q = static_cast<int64_t>(q);
  return true;
}

// Bounds-checked single-element FOR256 decoder shared by integer, FLOAT_ALP, and DICT_BITPACK
// readers. Sets `*d_corrupt = 1` and returns 0 if `bw > 64` or any accessed word falls outside
// `[0, for_payload_size)`.
__device__ __forceinline__ int64_t decode_for256_i64_at(uint8_t const* d_pay,
                                                        uint64_t for_payload_size,
                                                        uint32_t n,
                                                        uint32_t idx,
                                                        uint32_t* d_corrupt) noexcept
{
  uint32_t const nc     = (n + kShufBlkSize - 1u) / kShufBlkSize;
  For256Layout const fl = For256Layout::compute(nc);
  if (for_payload_size < fl.off_pack) {
    atomicOr(d_corrupt, 1u);
    return 0;
  }
  uint64_t const num_words = (for_payload_size - fl.off_pack) / sizeof(uint64_t);
  auto const* mins         = reinterpret_cast<int64_t const*>(d_pay + fl.off_min);
  auto const* bws          = d_pay + fl.off_bw;
  auto const* cwo          = reinterpret_cast<uint32_t const*>(d_pay + fl.off_cwo);
  auto const* words        = reinterpret_cast<uint64_t const*>(d_pay + fl.off_pack);

  uint32_t const c   = idx >> 8;
  uint32_t const bw  = bws[c];
  int64_t const base = mins[c];
  if (bw == 0u) { return base; }
  if (bw > 64u) {
    atomicOr(d_corrupt, 1u);
    return 0;
  }
  uint32_t const local   = idx & 255u;
  uint32_t const bit_pos = local * bw;
  uint64_t const widx    = static_cast<uint64_t>(cwo[c]) + static_cast<uint64_t>(bit_pos >> 6);
  uint32_t const bit_off = bit_pos & 63u;
  uint64_t const hi_word = widx + ((bit_off + bw > 64u) ? 1ULL : 0ULL);
  if (hi_word >= num_words) {
    atomicOr(d_corrupt, 1u);
    return 0;
  }
  uint64_t val = words[widx] >> bit_off;
  if (bit_off + bw > 64u) { val |= words[widx + 1u] << (64u - bit_off); }
  uint64_t const mask = (bw == 64u) ? ~0ULL : ((1ULL << bw) - 1ULL);
  return static_cast<int64_t>(static_cast<uint64_t>(base) + (val & mask));
}

}  // namespace spark_rapids_jni::lshf::detail
