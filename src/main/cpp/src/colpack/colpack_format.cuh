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

#include "colpack_shuffle.hpp"

#include <cudf/types.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/traits.hpp>

#include <rmm/device_uvector.hpp>

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace spark_rapids_jni::colpack::detail {

// ============================================================================
// ColPack v1 Wire Format Specification (little-endian host/device layout)
// ============================================================================
//
// Outer framing:
//   - Kudo-framed mode (include_kudo_header = true):
//       Each non-empty partition begins with a big-endian KudoTableHeader of
//       28 + ceil(num_cols / 8) bytes carrying magic kKudoColPackMagic ("KCPK",
//       0x4B43504B) and totalDataLen = ColPack frame byte length.
//   - Unframed mode (include_kudo_header = false, UCX):
//       Each non-empty partition starts directly at ColPackHeader (8B-aligned).
//
// Inner ColPack v1 frame (little-endian; all offsets relative to start of ColPackHeader;
// all column payloads and null masks 8B-aligned; padding bytes zero-filled):
//   [0 .. 16)                          ColPackHeader
//   [16 .. 16 + num_cols * 40)         ShufColMeta[num_cols]
//   [align8(16 + num_cols * 40) ..)    Column payloads & optional validity masks
//
// Per-encoding payload layouts & ShufColMeta::extra:
//   - RAW_FIXED (0):    fixed-width bytes, payload_size == num_rows * sizeof(T), extra == 0.
//   - FOR_BITPACK (1):  integer/bool/timestamp/duration/decimal32/decimal64 (not UINT64/float).
//                       nc = ceil(num_rows / 256) blocks: mins[nc], bws[nc], cwo[nc], words[W].
//   - DICT_BITPACK (2): STRING only. DictPayloadHeader + dict_offsets + dict_chars + FOR256 codes.
//                       extra == dict_size.
//   - RAW_STRING (3):   STRING only. int32 offsets[num_rows + 1] + chars[extra].
//   - NVCOMP_ANS (4):   DECIMAL128/FLOAT32/FLOAT64. If uncomp_bytes <= 64 KiB: raw nvCOMP rANS
//                       stream (states_per_lane=1, UCHAR). If uncomp_bytes > 64 KiB: uint32
//                       comp_lens[k] (k = ceil(ub/64KiB)) followed by k concatenated 64 KiB rANS
//                       sub-chunks. extra == payload_size.
//   - STRING_ANS (5):   STRING only. int32 offsets[num_rows + 1] + rANS stream of extra bytes
//                       (same single/multi-64 KiB sub-chunk rule using ub = offsets[num_rows]).
//   - FLOAT_ALP (6):    FLOAT32/FLOAT64. FOR256 of llround(x * 10^extra), extra in [0, 4].
//
// Validity mask: has_nulls == 0 -> null_offset == 0, null_size == 0;
// has_nulls == 1 -> 8B-aligned cuDF LSB-first bitmask of >= ceil(num_rows / 32) * 4 bytes.
// Unknown version or encoding values are rejected with cudf::logic_error.

constexpr uint32_t kShufBlkSize    = 256u;
constexpr size_t kSharedBufAlign   = 64u;
constexpr uint32_t kMaxDictSize    = 1024u;
constexpr uint32_t kMaxDictBytes   = 20480u;
constexpr uint32_t kProbeMaxDist   = 512u;
constexpr uint32_t kProbeSlots     = 1024u;
constexpr size_t kMinAnsChunkBytes = 1024u;
constexpr size_t kAnsSubChunkBytes = 65536u;  // 64 KiB sub-chunks for parallel GPU nvCOMP rANS
constexpr size_t kMinAnsTotalBytes = 65536u;

struct ChunkCopyTask {
  uint8_t const* src_ptr;
  uint8_t* dst_ptr;
  uint32_t size;
  uint32_t pad;
};

struct AnsScatterTask {
  uint64_t src_off;
  uint8_t* dst_ptr;
  uint32_t size;
  uint32_t from_hdr;  // 0 = copy from d_all_ans_comp, 1 = copy from d_ans_hdr_slab
};

__host__ __device__ constexpr uint64_t align8(uint64_t v) noexcept { return (v + 7ULL) & ~7ULL; }

__host__ __device__ constexpr uint64_t align16(uint64_t v) noexcept { return (v + 15ULL) & ~15ULL; }

__host__ __device__ constexpr size_t align64(size_t v) noexcept
{
  return (v + (kSharedBufAlign - 1u)) & ~(kSharedBufAlign - 1u);
}

enum class ShufEnc : uint8_t {
  RAW_FIXED    = 0,
  FOR_BITPACK  = 1,
  DICT_BITPACK = 2,
  RAW_STRING   = 3,
  NVCOMP_ANS   = 4,
  STRING_ANS   = 5,
  FLOAT_ALP    = 6,
};

struct DictPayloadHeader {
  uint32_t dict_size;
  uint32_t key_bytes;
  uint64_t codes_offset;
};
static_assert(sizeof(DictPayloadHeader) == 16);

struct ShufColMeta {
  uint64_t payload_offset;
  uint64_t payload_size;
  uint64_t null_offset;
  uint32_t null_size;
  uint32_t null_count;
  uint32_t extra;
  uint8_t encoding;
  uint8_t has_nulls;
  int8_t scale;
  uint8_t type_id;
};
static_assert(sizeof(ShufColMeta) == 40);

struct ColPackHeader {
  uint32_t magic;
  uint32_t num_rows;
  uint32_t num_cols;
  uint32_t version;
};
static_assert(sizeof(ColPackHeader) == 16);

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
  uint64_t payload_off;
  uint64_t payload_size;
  uint64_t null_off;
  uint32_t out_row_off;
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

inline void copy_async(void* dst, void const* src, size_t bytes, cuda::stream_ref stream)
{
  if (bytes > 0u) {
    CUDF_CUDA_TRY(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, stream.get()));
  }
}

template <typename T>
rmm::device_uvector<T> to_device_async(std::vector<T> const& h,
                                       cuda::stream_ref stream,
                                       rmm::device_async_resource_ref mr)
{
  rmm::device_uvector<T> d(h.size(), stream, mr);
  copy_async(d.data(), h.data(), h.size() * sizeof(T), stream);
  return d;
}

template <typename T>
void to_host_async(rmm::device_uvector<T> const& d, std::vector<T>& h, cuda::stream_ref stream)
{
  h.resize(d.size());
  copy_async(h.data(), d.data(), d.size() * sizeof(T), stream);
}

// Batches arbitrary device->host metadata reads into a single GPU gather + single D2H transfer
// to avoid per-item implicit stream synchronizations on pageable host memory.
struct D2HBatch {
  struct Item {
    uint8_t const* d_src;
    uint8_t* h_dst;
    size_t bytes;
    size_t pack_off;
  };
  std::vector<Item> items;
  size_t total_bytes = 0u;

  void add(void const* d_src, void* h_dst, size_t bytes)
  {
    if (bytes == 0u) { return; }
    size_t const off = static_cast<size_t>(align8(total_bytes));
    items.push_back({static_cast<uint8_t const*>(d_src), static_cast<uint8_t*>(h_dst), bytes, off});
    total_bytes = off + bytes;
  }

  template <typename T>
  void add_vec(rmm::device_uvector<T> const& d_vec, std::vector<T>& h_vec)
  {
    h_vec.resize(d_vec.size());
    add(d_vec.data(), h_vec.data(), d_vec.size() * sizeof(T));
  }

  template <typename CopyLauncher>
  void flush_sync(CopyLauncher&& launch_copy,
                  cuda::stream_ref stream,
                  rmm::device_async_resource_ref mr)
  {
    if (items.empty()) { return; }
    if (items.size() == 1u) {
      copy_async(items[0].h_dst, items[0].d_src, items[0].bytes, stream);
      stream.sync();
      items.clear();
      total_bytes = 0u;
      return;
    }
    rmm::device_buffer d_pack(total_bytes, stream, mr);
    auto* d_base = static_cast<uint8_t*>(d_pack.data());
    std::vector<ChunkCopyTask> tasks;
    tasks.reserve(items.size());
    constexpr size_t kCopyChunk = 65536u;
    for (auto const& it : items) {
      for (size_t off = 0u; off < it.bytes; off += kCopyChunk) {
        uint32_t const sz = static_cast<uint32_t>(std::min(kCopyChunk, it.bytes - off));
        tasks.push_back({it.d_src + off, d_base + it.pack_off + off, sz, 0u});
      }
    }
    auto d_tasks = to_device_async(tasks, stream, mr);
    launch_copy(d_tasks.data(), static_cast<uint32_t>(tasks.size()));
    std::vector<uint8_t> h_pack(total_bytes);
    copy_async(h_pack.data(), d_base, total_bytes, stream);
    stream.sync();
    for (auto const& it : items) {
      std::memcpy(it.h_dst, h_pack.data() + it.pack_off, it.bytes);
    }
    items.clear();
    total_bytes = 0u;
  }
};

inline void write_be32(uint8_t* p, uint32_t v) noexcept
{
  p[0] = static_cast<uint8_t>((v >> 24) & 0xFFu);
  p[1] = static_cast<uint8_t>((v >> 16) & 0xFFu);
  p[2] = static_cast<uint8_t>((v >> 8) & 0xFFu);
  p[3] = static_cast<uint8_t>(v & 0xFFu);
}

inline size_t kudo_header_size(uint32_t num_cols) noexcept { return 28u + ((num_cols + 7u) / 8u); }

inline bool is_for_supported_type(cudf::type_id tid) noexcept
{
  cudf::data_type const dt{tid};
  if (!cudf::is_fixed_width(dt) || cudf::is_floating_point(dt) || tid == cudf::type_id::UINT64 ||
      tid == cudf::type_id::DECIMAL128) {
    return false;
  }
  return true;
}

template <typename Fn>
void dispatch_for_type(cudf::type_id tid, Fn&& fn)
{
  cudf::data_type const dt{tid};
  if (tid == cudf::type_id::UINT8) {
    fn.template operator()<uint8_t>();
  } else if (tid == cudf::type_id::UINT16) {
    fn.template operator()<uint16_t>();
  } else if (tid == cudf::type_id::UINT32) {
    fn.template operator()<uint32_t>();
  } else {
    switch (cudf::size_of(dt)) {
      case 1u: fn.template operator()<int8_t>(); break;
      case 2u: fn.template operator()<int16_t>(); break;
      case 4u: fn.template operator()<int32_t>(); break;
      case 8u: fn.template operator()<int64_t>(); break;
      default: CUDF_FAIL("colpack: unsupported FOR256 column width");
    }
  }
}

template <typename Fn>
void dispatch_float_type(cudf::type_id tid, Fn&& fn)
{
  if (tid == cudf::type_id::FLOAT32) {
    fn.template operator()<float>();
  } else {
    fn.template operator()<double>();
  }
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

__host__ __device__ __forceinline__ double alp_factor_for_exp(uint32_t exp) noexcept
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
  if (!isfinite(d) || (d == 0.0 && signbit(d))) { return false; }
  double const scaled = d * f;
  if (fabs(scaled) > 4.5e15) { return false; }
  long long const q = llround(scaled);
  T const recon     = static_cast<T>(static_cast<double>(q) / f);
  if (float_raw_bits(recon) != float_raw_bits(x)) { return false; }
  out_q = static_cast<int64_t>(q);
  return true;
}

// Bounds-checked single-element FOR256 decoder shared by integer, FLOAT_ALP, and DICT_BITPACK
// readers. Sets *d_corrupt = 1 and returns 0 if bw > 64 or any word falls outside for_payload_size.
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

}  // namespace spark_rapids_jni::colpack::detail
