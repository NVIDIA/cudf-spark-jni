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

#include "lshf_shuffle.hpp"
#include "nvtx_ranges.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/error.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <cub/block/block_reduce.cuh>
#include <cuda/functional>
#include <cuda_runtime_api.h>
#include <thrust/scan.h>

#include <nvcomp/lz4.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace spark_rapids_jni::lshf {

namespace {

constexpr uint32_t kKudoMagic      = 0x4B554430u;  // "KUD0" (big-endian in KudoTableHeader)
constexpr uint32_t kShufBlkSize    = 256u;
constexpr size_t kSharedBufAlign   = 64u;
constexpr uint32_t kMaxDictSize    = 1024u;
constexpr uint32_t kMaxDictBytes   = 20480u;
constexpr uint32_t kProbeMaxDist   = 512u;
constexpr uint32_t kProbeSlots     = 1024u;
constexpr size_t kMinLz4ChunkBytes = 256u;
constexpr size_t kMaxLz4ChunkBytes = 16u << 20;  // 16 MiB (nvCOMP LZ4 limit)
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
  uint64_t payload_offset;  // relative to start of LshfHeader
  uint64_t payload_size;
  uint64_t null_offset;  // relative to start of LshfHeader (0 if !has_nulls)
  uint32_t null_size;
  uint32_t null_count;  // reserved (0; computed during decode)
  uint32_t extra;       // dict_size, alp_exp, raw_str_chars, or lz4_comp_size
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

inline void write_be32(uint8_t* p, uint32_t v) noexcept
{
  p[0] = static_cast<uint8_t>((v >> 24) & 0xFFu);
  p[1] = static_cast<uint8_t>((v >> 16) & 0xFFu);
  p[2] = static_cast<uint8_t>((v >> 8) & 0xFFu);
  p[3] = static_cast<uint8_t>(v & 0xFFu);
}

inline size_t kudo_header_size(uint32_t num_cols) noexcept { return 28u + ((num_cols + 7u) / 8u); }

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

// ============================================================================
// Write-Side CUDA Kernels
// ============================================================================

template <typename T>
__global__ void batched_for256_stats_kernel(T const* __restrict__ data,
                                            cudf::bitmask_type const* __restrict__ null_mask,
                                            cudf::size_type col_off,
                                            uint32_t const* __restrict__ blk_row_start,
                                            uint16_t const* __restrict__ blk_row_len,
                                            int64_t* __restrict__ min_vals,
                                            uint8_t* __restrict__ bit_widths,
                                            uint32_t* __restrict__ blk_words)
{
  using BlockReduce = cub::BlockReduce<int64_t, 256>;
  __shared__ typename BlockReduce::TempStorage ts_min;
  __shared__ typename BlockReduce::TempStorage ts_max;

  uint32_t const b     = blockIdx.x;
  uint32_t const start = blk_row_start[b];
  uint32_t const len   = blk_row_len[b];
  bool const in_bounds = (threadIdx.x < len);
  uint32_t const r     = start + threadIdx.x;
  bool const valid =
    in_bounds && (null_mask == nullptr ||
                  cudf::bit_is_set(null_mask, col_off + static_cast<cudf::size_type>(r)));

  int64_t const v_lo = valid ? static_cast<int64_t>(data[r]) : INT64_MAX;
  int64_t const v_hi = valid ? static_cast<int64_t>(data[r]) : INT64_MIN;
  int64_t const lo   = BlockReduce(ts_min).Reduce(v_lo, cuda::minimum<>{});
  int64_t const hi   = BlockReduce(ts_max).Reduce(v_hi, cuda::maximum<>{});

  if (threadIdx.x == 0) {
    if (lo > hi) {
      min_vals[b]   = 0;
      bit_widths[b] = 0u;
      blk_words[b]  = 0u;
    } else {
      min_vals[b]          = lo;
      uint64_t const range = static_cast<uint64_t>(hi) - static_cast<uint64_t>(lo);
      uint8_t const bw     = d_bits_needed(range);
      bit_widths[b]        = bw;
      blk_words[b]         = (bw == 0u) ? 0u : ((len * bw + 63u) / 64u + 1u);
    }
  }
}

// Single-pass direct FOR256 packer: writes per-block header (min, bw, relative word offset)
// and bit-packed words directly into final contiguous d_out without any intermediate d_words
// buffer.
template <typename T>
__global__ void pack_for256_direct_kernel(T const* __restrict__ data,
                                          cudf::bitmask_type const* __restrict__ null_mask,
                                          cudf::size_type col_off,
                                          uint32_t const* __restrict__ blk_row_start,
                                          uint16_t const* __restrict__ blk_row_len,
                                          uint32_t const* __restrict__ blk_part,
                                          uint32_t const* __restrict__ part_blk_start,
                                          uint32_t const* __restrict__ part_nblks,
                                          int64_t const* __restrict__ min_vals,
                                          uint8_t const* __restrict__ bit_widths,
                                          uint32_t const* __restrict__ blk_word_offs,
                                          uint64_t const* __restrict__ dst_payload_offs,
                                          uint8_t* __restrict__ d_out)
{
  __shared__ unsigned long long s_words[260];

  uint32_t const b       = blockIdx.x;
  uint32_t const p       = blk_part[b];
  uint32_t const nc      = part_nblks[p];
  uint32_t const b0      = part_blk_start[p];
  uint32_t const local_b = b - b0;
  uint32_t const wbase   = blk_word_offs[b0];
  uint32_t const local_w = blk_word_offs[b] - wbase;

  uint8_t* const dst    = d_out + dst_payload_offs[p];
  size_t const off_min  = 0u;
  size_t const off_bw   = off_min + static_cast<size_t>(nc) * sizeof(int64_t);
  size_t const off_cwo  = align8(off_bw + static_cast<size_t>(nc) * sizeof(uint8_t));
  size_t const off_pack = align8(off_cwo + static_cast<size_t>(nc) * sizeof(uint32_t));

  uint32_t const bw  = bit_widths[b];
  int64_t const base = min_vals[b];

  if (threadIdx.x == 0) {
    st_u64_u(dst + off_min + static_cast<size_t>(local_b) * 8u, static_cast<uint64_t>(base));
    dst[off_bw + local_b] = static_cast<uint8_t>(bw);
    st_u32_u(dst + off_cwo + static_cast<size_t>(local_b) * 4u, local_w);
  }
  if (bw == 0u) { return; }

  uint32_t const start  = blk_row_start[b];
  uint32_t const len    = blk_row_len[b];
  uint32_t const nwords = (len * bw + 63u) / 64u + 1u;

  if (threadIdx.x < nwords) { s_words[threadIdx.x] = 0ULL; }
  if (threadIdx.x + 256u < nwords) { s_words[threadIdx.x + 256u] = 0ULL; }
  __syncthreads();

  if (threadIdx.x < len) {
    uint32_t const r = start + threadIdx.x;
    bool const valid = (null_mask == nullptr ||
                        cudf::bit_is_set(null_mask, col_off + static_cast<cudf::size_type>(r)));
    // Unsigned subtraction avoids signed overflow UB across [INT64_MIN, INT64_MAX].
    uint64_t const delta =
      valid ? (static_cast<uint64_t>(static_cast<int64_t>(data[r])) - static_cast<uint64_t>(base))
            : 0ULL;
    uint32_t const bit_pos = threadIdx.x * bw;
    uint32_t const widx    = bit_pos >> 6;
    uint32_t const bit_off = bit_pos & 63u;
    atomicOr(&s_words[widx], static_cast<unsigned long long>(delta << bit_off));
    if (bit_off + bw > 64u) {
      atomicOr(&s_words[widx + 1u], static_cast<unsigned long long>(delta >> (64u - bit_off)));
    }
  }
  __syncthreads();

  uint8_t* const word_dst = dst + off_pack + static_cast<size_t>(local_w) * 8u;
  if (threadIdx.x < nwords) {
    st_u64_u(word_dst + static_cast<size_t>(threadIdx.x) * 8u,
             static_cast<uint64_t>(s_words[threadIdx.x]));
  }
  if (threadIdx.x + 256u < nwords) {
    st_u64_u(word_dst + static_cast<size_t>(threadIdx.x + 256u) * 8u,
             static_cast<uint64_t>(s_words[threadIdx.x + 256u]));
  }
}

template <typename T>
__global__ void float_alp_probe_kernel(T const* __restrict__ in_data,
                                       cudf::bitmask_type const* __restrict__ null_mask,
                                       uint32_t col_off,
                                       uint32_t nrows,
                                       uint32_t* __restrict__ d_ok)
{
  uint32_t const n_samp = min(nrows, 2048u);
  uint32_t const step   = max(1u, nrows / n_samp);
  for (uint32_t i = threadIdx.x; i < n_samp; i += blockDim.x) {
    uint32_t const r = i * step;
    if (null_mask != nullptr &&
        !cudf::bit_is_set(null_mask, static_cast<cudf::size_type>(col_off + r))) {
      continue;
    }
    T const x = in_data[r];
    for (uint32_t e = 0u; e < 5u; ++e) {
      if (d_ok[e] != 0u) {
        int64_t q = 0;
        if (!alp_exact_quantize(x, alp_factor_for_exp(e), q)) { d_ok[e] = 0u; }
      }
    }
  }
}

template <typename T>
__global__ void float_alp_encode_kernel(T const* __restrict__ in_data,
                                        cudf::bitmask_type const* __restrict__ null_mask,
                                        uint32_t col_off,
                                        uint32_t nrows,
                                        double f,
                                        int64_t* __restrict__ out_q,
                                        uint32_t* __restrict__ d_mismatch)
{
  uint32_t const tid    = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t const stride = gridDim.x * blockDim.x;
  for (uint32_t r = tid; r < nrows; r += stride) {
    if (null_mask != nullptr &&
        !cudf::bit_is_set(null_mask, static_cast<cudf::size_type>(col_off + r))) {
      out_q[r] = 0;
      continue;
    }
    int64_t q = 0;
    if (alp_exact_quantize(in_data[r], f, q)) {
      out_q[r] = q;
    } else {
      out_q[r] = 0;
      atomicAdd(d_mismatch, 1u);
    }
  }
}

struct StrProbeDesc {
  int32_t const* offsets;
  char const* chars;
  cudf::bitmask_type const* null_mask;
  uint32_t col_off;
  uint32_t nrows;
};

// Lightweight 1-block-per-column shared-memory FNV-1a cardinality probe across ALL raw string
// columns in a single kernel launch. Avoids launching expensive cudf::dictionary::encode sorts
// on high-cardinality string columns.
__global__ void string_dict_probe_kernel(StrProbeDesc const* __restrict__ descs,
                                         uint32_t n_cols,
                                         uint32_t* __restrict__ out_distinct,
                                         uint32_t* __restrict__ out_key_bytes)
{
  __shared__ unsigned long long s_hashes[kProbeSlots];
  __shared__ uint32_t s_distinct;
  __shared__ uint32_t s_key_bytes;

  uint32_t const ci = blockIdx.x;
  if (ci >= n_cols) { return; }

  for (uint32_t i = threadIdx.x; i < kProbeSlots; i += blockDim.x) {
    s_hashes[i] = 0ULL;
  }
  if (threadIdx.x == 0) {
    s_distinct  = 0u;
    s_key_bytes = 0u;
  }
  __syncthreads();

  StrProbeDesc const d  = descs[ci];
  uint32_t const n_samp = min(d.nrows, 2048u);
  uint32_t const step   = max(1u, d.nrows / n_samp);

  for (uint32_t i = threadIdx.x; i < n_samp; i += blockDim.x) {
    if (s_distinct > kProbeMaxDist || s_key_bytes > kMaxDictBytes) { break; }
    uint32_t const r = i * step;
    if (d.null_mask != nullptr &&
        !cudf::bit_is_set(d.null_mask, static_cast<cudf::size_type>(d.col_off + r))) {
      continue;
    }
    int32_t const s   = d.offsets[d.col_off + r];
    int32_t const e   = d.offsets[d.col_off + r + 1u];
    int32_t const len = e - s;
    uint64_t h        = 14695981039346656037ULL;
    for (int32_t k = 0; k < len; ++k) {
      h ^= static_cast<uint8_t>(d.chars[s + k]);
      h *= 1099511628211ULL;
    }
    h ^= static_cast<uint64_t>(static_cast<uint32_t>(len)) * 0x9E3779B97F4A7C15ULL;
    if (h == 0ULL) { h = 1ULL; }

    uint32_t slot = static_cast<uint32_t>(h ^ (h >> 32)) & (kProbeSlots - 1u);
    bool overflow = true;
    for (uint32_t probe = 0u; probe < kProbeSlots; ++probe) {
      unsigned long long const cur = s_hashes[slot];
      if (cur == static_cast<unsigned long long>(h)) {
        overflow = false;
        break;
      }
      if (cur == 0ULL) {
        unsigned long long const prev =
          atomicCAS(&s_hashes[slot], 0ULL, static_cast<unsigned long long>(h));
        if (prev == 0ULL) {
          atomicAdd(&s_distinct, 1u);
          atomicAdd(&s_key_bytes, static_cast<uint32_t>(len));
          overflow = false;
          break;
        }
        if (prev == static_cast<unsigned long long>(h)) {
          overflow = false;
          break;
        }
      }
      slot = (slot + 1u) & (kProbeSlots - 1u);
    }
    if (overflow) { atomicMax(&s_distinct, kProbeMaxDist + 1u); }
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    out_distinct[ci]  = s_distinct;
    out_key_bytes[ci] = s_key_bytes;
  }
}

__global__ void gather_str_boundary_offs_kernel(int32_t const* __restrict__ in_offs,
                                                uint32_t src_col_off,
                                                uint32_t const* __restrict__ part_start,
                                                uint32_t const* __restrict__ part_len,
                                                int32_t* __restrict__ out_part_chars,
                                                int32_t* __restrict__ out_part_starts,
                                                uint32_t num_parts)
{
  uint32_t const p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= num_parts) { return; }
  uint32_t const len = part_len[p];
  if (len == 0u) {
    out_part_chars[p] = 0;
    if (out_part_starts != nullptr) { out_part_starts[p] = 0; }
  } else {
    uint32_t const r0 = src_col_off + part_start[p];
    int32_t const b0  = in_offs[r0];
    out_part_chars[p] = in_offs[r0 + len] - b0;
    if (out_part_starts != nullptr) { out_part_starts[p] = b0; }
  }
}

__global__ void scatter_headers_kernel(uint8_t const* __restrict__ src_hdrs,
                                       uint8_t* __restrict__ d_out,
                                       int64_t const* __restrict__ part_offs,
                                       uint32_t const* __restrict__ part_lens,
                                       size_t hdr_stride,
                                       uint32_t num_parts)
{
  uint32_t const p = blockIdx.x;
  if (p >= num_parts || part_lens[p] == 0u) { return; }
  uint8_t const* s = src_hdrs + static_cast<size_t>(p) * hdr_stride;
  uint8_t* d       = d_out + part_offs[p];
  for (size_t i = threadIdx.x; i < hdr_stride; i += blockDim.x) {
    d[i] = s[i];
  }
}

__global__ void scatter_dict_blob_kernel(uint8_t const* __restrict__ d_blob,
                                         size_t blob_sz,
                                         uint8_t* __restrict__ d_out,
                                         uint64_t const* __restrict__ dst_payload_offs,
                                         uint32_t const* __restrict__ part_row_len,
                                         uint32_t num_parts)
{
  uint32_t const p = blockIdx.x;
  if (p >= num_parts || part_row_len[p] == 0u) { return; }
  uint8_t* dst          = d_out + dst_payload_offs[p];
  uint32_t const tid    = blockIdx.y * blockDim.x + threadIdx.x;
  uint32_t const stride = gridDim.y * blockDim.x;
  for (size_t i = tid; i < blob_sz; i += stride) {
    dst[i] = d_blob[i];
  }
}

__global__ void scatter_lz4_slices_kernel(uint8_t const* __restrict__ comp_base,
                                          uint8_t const* __restrict__ raw_base,
                                          uint8_t* __restrict__ d_out,
                                          uint64_t const* __restrict__ dst_payload_offs,
                                          uint64_t const* __restrict__ lz4_src_offs,
                                          uint64_t const* __restrict__ lz4_comp_szs,
                                          uint32_t const* __restrict__ part_row_start,
                                          uint32_t const* __restrict__ part_row_len,
                                          uint32_t elem_size,
                                          uint32_t num_parts)
{
  uint32_t const p = blockIdx.x;
  if (p >= num_parts) { return; }
  uint32_t const len = part_row_len[p];
  if (len == 0u) { return; }
  uint64_t const csz    = lz4_comp_szs[p];
  uint8_t* d            = d_out + dst_payload_offs[p];
  uint32_t const tid    = blockIdx.y * blockDim.x + threadIdx.x;
  uint32_t const stride = gridDim.y * blockDim.x;
  if (csz > 0ULL) {
    uint8_t const* s = comp_base + lz4_src_offs[p];
    for (uint64_t i = tid; i < csz; i += stride) {
      d[i] = s[i];
    }
  } else {
    size_t const nb  = static_cast<size_t>(len) * elem_size;
    uint8_t const* s = raw_base + static_cast<size_t>(part_row_start[p]) * elem_size;
    for (size_t i = tid; i < nb; i += stride) {
      d[i] = s[i];
    }
  }
}

__global__ void scatter_raw_fixed_kernel(uint8_t const* __restrict__ src,
                                         uint8_t* __restrict__ d_out,
                                         uint64_t const* __restrict__ dst_payload_offs,
                                         uint32_t const* __restrict__ part_row_start,
                                         uint32_t const* __restrict__ part_row_len,
                                         uint32_t elem_size,
                                         uint32_t num_parts)
{
  uint32_t const p = blockIdx.x;
  if (p >= num_parts) { return; }
  uint32_t const len = part_row_len[p];
  if (len == 0u) { return; }
  uint8_t const* s      = src + static_cast<size_t>(part_row_start[p]) * elem_size;
  uint8_t* d            = d_out + dst_payload_offs[p];
  size_t const nb       = static_cast<size_t>(len) * elem_size;
  uint32_t const tid    = blockIdx.y * blockDim.x + threadIdx.x;
  uint32_t const stride = gridDim.y * blockDim.x;
  if (((reinterpret_cast<uintptr_t>(s) | reinterpret_cast<uintptr_t>(d)) & 3u) == 0u) {
    size_t const n4 = nb >> 2;
    auto const* s4  = reinterpret_cast<uint32_t const*>(s);
    auto* d4        = reinterpret_cast<uint32_t*>(d);
    for (size_t i = tid; i < n4; i += stride) {
      d4[i] = s4[i];
    }
    for (size_t i = (n4 << 2) + tid; i < nb; i += stride) {
      d[i] = s[i];
    }
  } else {
    for (size_t i = tid; i < nb; i += stride) {
      d[i] = s[i];
    }
  }
}

__global__ void scatter_string_lz4_kernel(int32_t const* __restrict__ in_offs,
                                          uint8_t const* __restrict__ comp_base,
                                          char const* __restrict__ raw_chars,
                                          uint32_t src_col_off,
                                          uint8_t* __restrict__ d_out,
                                          uint64_t const* __restrict__ dst_payload_offs,
                                          uint64_t const* __restrict__ lz4_src_offs,
                                          uint64_t const* __restrict__ lz4_comp_szs,
                                          uint32_t const* __restrict__ part_row_start,
                                          uint32_t const* __restrict__ part_row_len,
                                          uint32_t num_parts)
{
  uint32_t const p = blockIdx.x;
  if (p >= num_parts) { return; }
  uint32_t const len = part_row_len[p];
  if (len == 0u) { return; }
  uint32_t const r0     = src_col_off + part_row_start[p];
  int32_t const base    = in_offs[r0];
  uint8_t* dst          = d_out + dst_payload_offs[p];
  uint32_t const tid    = blockIdx.y * blockDim.x + threadIdx.x;
  uint32_t const stride = gridDim.y * blockDim.x;
  for (uint32_t i = tid; i <= len; i += stride) {
    st_u32_u(dst + static_cast<size_t>(i) * 4u, static_cast<uint32_t>(in_offs[r0 + i] - base));
  }
  uint8_t* ch_dst    = dst + static_cast<size_t>(len + 1u) * sizeof(int32_t);
  uint64_t const csz = lz4_comp_szs[p];
  if (csz > 0ULL) {
    uint8_t const* s = comp_base + lz4_src_offs[p];
    for (uint64_t i = tid; i < csz; i += stride) {
      ch_dst[i] = s[i];
    }
  } else {
    uint32_t const nch = static_cast<uint32_t>(in_offs[r0 + len] - base);
    for (uint32_t i = tid; i < nch; i += stride) {
      ch_dst[i] = static_cast<uint8_t>(raw_chars[base + i]);
    }
  }
}

__global__ void scatter_raw_string_kernel(int32_t const* __restrict__ in_offs,
                                          char const* __restrict__ in_chars,
                                          uint32_t src_col_off,
                                          uint8_t* __restrict__ d_out,
                                          uint64_t const* __restrict__ dst_payload_offs,
                                          uint32_t const* __restrict__ part_row_start,
                                          uint32_t const* __restrict__ part_row_len,
                                          uint32_t num_parts)
{
  uint32_t const p = blockIdx.x;
  if (p >= num_parts) { return; }
  uint32_t const len = part_row_len[p];
  if (len == 0u) { return; }
  uint32_t const r0    = src_col_off + part_row_start[p];
  int32_t const base   = in_offs[r0];
  int32_t const end_ch = in_offs[r0 + len];
  uint32_t const nch   = static_cast<uint32_t>(end_ch - base);
  uint8_t* dst         = d_out + dst_payload_offs[p];
  auto* d_chars = reinterpret_cast<char*>(dst + static_cast<size_t>(len + 1u) * sizeof(int32_t));
  uint32_t const tid    = blockIdx.y * blockDim.x + threadIdx.x;
  uint32_t const stride = gridDim.y * blockDim.x;
  for (uint32_t i = tid; i <= len; i += stride) {
    st_u32_u(dst + static_cast<size_t>(i) * 4u, static_cast<uint32_t>(in_offs[r0 + i] - base));
  }
  for (uint32_t i = tid; i < nch; i += stride) {
    d_chars[i] = in_chars[base + i];
  }
}

__global__ void scatter_bitmask_kernel(cudf::bitmask_type const* __restrict__ src_mask,
                                       uint32_t src_col_off,
                                       uint8_t* __restrict__ d_out,
                                       uint64_t const* __restrict__ dst_null_offs,
                                       uint32_t const* __restrict__ part_row_start,
                                       uint32_t const* __restrict__ part_row_len,
                                       uint32_t num_parts)
{
  uint32_t const p = blockIdx.x;
  if (p >= num_parts) { return; }
  uint32_t const len = part_row_len[p];
  if (len == 0u) { return; }
  uint32_t const r0     = src_col_off + part_row_start[p];
  uint32_t const nwords = (len + 31u) >> 5;
  uint8_t* dst          = d_out + dst_null_offs[p];
  uint32_t const tid    = blockIdx.y * blockDim.x + threadIdx.x;
  uint32_t const stride = gridDim.y * blockDim.x;
  for (uint32_t w = tid; w < nwords; w += stride) {
    uint32_t const base  = r0 + (w << 5);
    cudf::bitmask_type v = 0u;
    uint32_t const lim   = min(32u, len - (w << 5));
    for (uint32_t b = 0; b < lim; ++b) {
      if (cudf::bit_is_set(src_mask, static_cast<cudf::size_type>(base + b))) { v |= (1u << b); }
    }
    st_u32_u(dst + static_cast<size_t>(w) * 4u, static_cast<uint32_t>(v));
  }
}

// ============================================================================
// Read-Side CUDA Kernels
// ============================================================================

struct DecodeSliceTask {
  uint64_t payload_off;  // 8-byte aligned offset inside d_data
  uint64_t null_off;     // 8-byte aligned offset inside d_data (0 if !has_nulls)
  uint32_t out_row_off;  // destination row offset inside coalesced output column
  uint32_t num_rows;
  uint32_t extra;
  uint8_t encoding;
  uint8_t has_nulls;
  uint16_t pad;
};

template <typename OutT>
__global__ void batched_decode_fixed_kernel(uint8_t const* __restrict__ d_data,
                                            DecodeSliceTask const* __restrict__ tasks,
                                            uint32_t num_tasks,
                                            OutT* __restrict__ out_col)
{
  uint32_t const t = blockIdx.x;
  if (t >= num_tasks) { return; }
  DecodeSliceTask const tk = tasks[t];
  uint32_t const n         = tk.num_rows;
  if (n == 0u) { return; }
  uint8_t const* d_pay  = d_data + tk.payload_off;
  OutT* dst             = out_col + tk.out_row_off;
  uint32_t const tid    = blockIdx.y * blockDim.x + threadIdx.x;
  uint32_t const stride = gridDim.y * blockDim.x;

  if (tk.encoding == static_cast<uint8_t>(ShufEnc::FOR_BITPACK)) {
    uint32_t const nc     = (n + kShufBlkSize - 1u) / kShufBlkSize;
    size_t const off_min  = 0u;
    size_t const off_bw   = off_min + static_cast<size_t>(nc) * sizeof(int64_t);
    size_t const off_cwo  = align8(off_bw + static_cast<size_t>(nc) * sizeof(uint8_t));
    size_t const off_pack = align8(off_cwo + static_cast<size_t>(nc) * sizeof(uint32_t));
    auto const* mins      = reinterpret_cast<int64_t const*>(d_pay + off_min);
    auto const* bws       = d_pay + off_bw;
    auto const* cwo       = reinterpret_cast<uint32_t const*>(d_pay + off_cwo);
    auto const* words     = reinterpret_cast<uint64_t const*>(d_pay + off_pack);
    for (uint32_t idx = tid; idx < n; idx += stride) {
      uint32_t const c   = idx >> 8;
      uint32_t const bw  = bws[c];
      int64_t const base = mins[c];
      if (bw == 0u) {
        dst[idx] = static_cast<OutT>(base);
      } else {
        uint32_t const local   = idx & 255u;
        uint32_t const bit_pos = local * bw;
        uint32_t const widx    = cwo[c] + (bit_pos >> 6);
        uint32_t const bit_off = bit_pos & 63u;
        uint64_t val           = words[widx] >> bit_off;
        if (bit_off + bw > 64u) { val |= words[widx + 1u] << (64u - bit_off); }
        uint64_t const mask = (bw == 64u) ? ~0ULL : ((1ULL << bw) - 1ULL);
        int64_t const recon = static_cast<int64_t>(static_cast<uint64_t>(base) + (val & mask));
        dst[idx]            = static_cast<OutT>(recon);
      }
    }
  } else if (tk.encoding == static_cast<uint8_t>(ShufEnc::FLOAT_ALP)) {
    if constexpr (std::is_floating_point_v<OutT>) {
      uint32_t const nc     = (n + kShufBlkSize - 1u) / kShufBlkSize;
      size_t const off_min  = 0u;
      size_t const off_bw   = off_min + static_cast<size_t>(nc) * sizeof(int64_t);
      size_t const off_cwo  = align8(off_bw + static_cast<size_t>(nc) * sizeof(uint8_t));
      size_t const off_pack = align8(off_cwo + static_cast<size_t>(nc) * sizeof(uint32_t));
      auto const* mins      = reinterpret_cast<int64_t const*>(d_pay + off_min);
      auto const* bws       = d_pay + off_bw;
      auto const* cwo       = reinterpret_cast<uint32_t const*>(d_pay + off_cwo);
      auto const* words     = reinterpret_cast<uint64_t const*>(d_pay + off_pack);
      double const f        = alp_factor_for_exp(tk.extra);
      for (uint32_t idx = tid; idx < n; idx += stride) {
        uint32_t const c   = idx >> 8;
        uint32_t const bw  = bws[c];
        int64_t const base = mins[c];
        int64_t q          = base;
        if (bw != 0u) {
          uint32_t const local   = idx & 255u;
          uint32_t const bit_pos = local * bw;
          uint32_t const widx    = cwo[c] + (bit_pos >> 6);
          uint32_t const bit_off = bit_pos & 63u;
          uint64_t val           = words[widx] >> bit_off;
          if (bit_off + bw > 64u) { val |= words[widx + 1u] << (64u - bit_off); }
          uint64_t const mask = (bw == 64u) ? ~0ULL : ((1ULL << bw) - 1ULL);
          q                   = static_cast<int64_t>(static_cast<uint64_t>(base) + (val & mask));
        }
        dst[idx] = static_cast<OutT>(static_cast<double>(q) / f);
      }
    }
  } else {
    auto const* src = reinterpret_cast<OutT const*>(d_pay);
    for (uint32_t idx = tid; idx < n; idx += stride) {
      dst[idx] = src[idx];
    }
  }
}

__global__ void batched_decode_raw16_kernel(uint8_t const* __restrict__ d_data,
                                            DecodeSliceTask const* __restrict__ tasks,
                                            uint32_t num_tasks,
                                            uint8_t* __restrict__ out_col)
{
  uint32_t const t = blockIdx.x;
  if (t >= num_tasks) { return; }
  DecodeSliceTask const tk = tasks[t];
  uint32_t const n         = tk.num_rows;
  if (n == 0u) { return; }
  uint8_t const* src    = d_data + tk.payload_off;
  uint8_t* dst          = out_col + static_cast<size_t>(tk.out_row_off) * 16u;
  size_t const total_b  = static_cast<size_t>(n) * 16u;
  uint32_t const tid    = blockIdx.y * blockDim.x + threadIdx.x;
  uint32_t const stride = gridDim.y * blockDim.x;
  for (size_t i = tid; i < total_b; i += stride) {
    dst[i] = src[i];
  }
}

// Coalesces validity bitmasks across slices AND accumulates exact null count in the same pass,
// eliminating per-column cudf::null_count() stream synchronizations.
__global__ void batched_decode_nulls_kernel(uint8_t const* __restrict__ d_data,
                                            DecodeSliceTask const* __restrict__ tasks,
                                            uint32_t num_tasks,
                                            cudf::bitmask_type* __restrict__ out_mask,
                                            uint32_t total_rows,
                                            uint32_t* __restrict__ out_null_count)
{
  using BlockReduce = cub::BlockReduce<uint32_t, 256>;
  __shared__ typename BlockReduce::TempStorage ts;

  uint32_t const widx   = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t const nwords = (total_rows + 31u) >> 5;
  uint32_t my_nulls     = 0u;

  if (widx < nwords) {
    uint32_t const r0  = widx << 5;
    uint32_t const lim = min(32u, total_rows - r0);
    uint32_t lo = 0u, hi = num_tasks;
    while (lo + 1u < hi) {
      uint32_t const mid = (lo + hi) >> 1;
      if (tasks[mid].out_row_off <= r0) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    cudf::bitmask_type word = 0u;
    uint32_t t              = lo;
    for (uint32_t b = 0u; b < lim; ++b) {
      uint32_t const row = r0 + b;
      while (t + 1u < num_tasks && row >= tasks[t + 1u].out_row_off) {
        ++t;
      }
      if (!tasks[t].has_nulls) {
        word |= (1u << b);
      } else {
        auto const* sm = reinterpret_cast<cudf::bitmask_type const*>(d_data + tasks[t].null_off);
        if (cudf::bit_is_set(sm, static_cast<cudf::size_type>(row - tasks[t].out_row_off))) {
          word |= (1u << b);
        }
      }
    }
    out_mask[widx] = word;
    my_nulls       = lim - static_cast<uint32_t>(__popc(word));
  }

  uint32_t const blk_nulls = BlockReduce(ts).Sum(my_nulls);
  if (threadIdx.x == 0 && blk_nulls > 0u) { atomicAdd(out_null_count, blk_nulls); }
}

__device__ __forceinline__ int32_t decode_for256_i32_at(uint8_t const* d_pay,
                                                        uint32_t n,
                                                        uint32_t idx) noexcept
{
  uint32_t const nc     = (n + kShufBlkSize - 1u) / kShufBlkSize;
  size_t const off_min  = 0u;
  size_t const off_bw   = off_min + static_cast<size_t>(nc) * sizeof(int64_t);
  size_t const off_cwo  = align8(off_bw + static_cast<size_t>(nc) * sizeof(uint8_t));
  size_t const off_pack = align8(off_cwo + static_cast<size_t>(nc) * sizeof(uint32_t));
  auto const* mins      = reinterpret_cast<int64_t const*>(d_pay + off_min);
  auto const* bws       = d_pay + off_bw;
  auto const* cwo       = reinterpret_cast<uint32_t const*>(d_pay + off_cwo);
  auto const* words     = reinterpret_cast<uint64_t const*>(d_pay + off_pack);
  uint32_t const c      = idx >> 8;
  uint32_t const bw     = bws[c];
  int64_t const base    = mins[c];
  if (bw == 0u) { return static_cast<int32_t>(base); }
  uint32_t const local   = idx & 255u;
  uint32_t const bit_pos = local * bw;
  uint32_t const widx    = cwo[c] + (bit_pos >> 6);
  uint32_t const bit_off = bit_pos & 63u;
  uint64_t val           = words[widx] >> bit_off;
  if (bit_off + bw > 64u) { val |= words[widx + 1u] << (64u - bit_off); }
  uint64_t const mask = (bw == 64u) ? ~0ULL : ((1ULL << bw) - 1ULL);
  return static_cast<int32_t>(static_cast<int64_t>(static_cast<uint64_t>(base) + (val & mask)));
}

__global__ void gather_slice_str_lz4_meta_kernel(int32_t const* __restrict__ d_oo,
                                                 uint8_t const* __restrict__ d_data,
                                                 DecodeSliceTask const* __restrict__ tasks,
                                                 uint32_t ntk,
                                                 bool need_uncomp_ch,
                                                 int32_t* __restrict__ out_dst_ch,
                                                 int32_t* __restrict__ out_uncomp_ch)
{
  uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= ntk) { return; }
  DecodeSliceTask const tk = tasks[i];
  if (tk.encoding == static_cast<uint8_t>(ShufEnc::STRING_LZ4)) {
    out_dst_ch[i] = d_oo[tk.out_row_off];
    if (need_uncomp_ch) {
      uint8_t const* p =
        d_data + tk.payload_off + static_cast<size_t>(tk.num_rows) * sizeof(int32_t);
      out_uncomp_ch[i] = static_cast<int32_t>(
        static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
        (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24));
    }
  } else {
    out_dst_ch[i] = 0;
    if (need_uncomp_ch) { out_uncomp_ch[i] = 0; }
  }
}

// Computes per-row decoded string byte lengths AND exact 64-bit total byte sum in one pass.
// For STRING_LZ4, preserves exact s_offs[i+1]-s_offs[i] even on null slots so bulk LZ4
// decompression writes 1:1 into out_chars with zero buffer overflow or offset drift.
__global__ void batched_decode_str_lens_kernel(uint8_t const* __restrict__ d_data,
                                               DecodeSliceTask const* __restrict__ tasks,
                                               uint32_t num_tasks,
                                               int32_t* __restrict__ out_lens,
                                               uint32_t total_rows,
                                               unsigned long long* __restrict__ out_tot_ch64)
{
  using BlockReduce = cub::BlockReduce<uint64_t, 256>;
  __shared__ typename BlockReduce::TempStorage ts;

  uint32_t const t    = blockIdx.x;
  uint64_t local_ch64 = 0ULL;
  if (t < num_tasks) {
    DecodeSliceTask const tk = tasks[t];
    uint32_t const n         = tk.num_rows;
    uint8_t const* d_pay     = d_data + tk.payload_off;
    cudf::bitmask_type const* sm =
      tk.has_nulls ? reinterpret_cast<cudf::bitmask_type const*>(d_data + tk.null_off) : nullptr;
    int32_t* dst          = out_lens + tk.out_row_off;
    uint32_t const tid    = blockIdx.y * blockDim.x + threadIdx.x;
    uint32_t const stride = gridDim.y * blockDim.x;

    if (tk.encoding == static_cast<uint8_t>(ShufEnc::DICT_BITPACK)) {
      auto const* dh          = reinterpret_cast<DictPayloadHeader const*>(d_pay);
      auto const* d_doffs     = reinterpret_cast<int32_t const*>(d_pay + sizeof(DictPayloadHeader));
      auto const* d_codes_pay = d_pay + dh->codes_offset;
      for (uint32_t i = tid; i < n; i += stride) {
        int32_t len = 0;
        if (sm == nullptr || cudf::bit_is_set(sm, static_cast<cudf::size_type>(i))) {
          int32_t const cid = decode_for256_i32_at(d_codes_pay, n, i);
          len               = d_doffs[cid + 1] - d_doffs[cid];
        }
        dst[i] = len;
        local_ch64 += static_cast<uint64_t>(len);
      }
    } else if (tk.encoding == static_cast<uint8_t>(ShufEnc::STRING_LZ4)) {
      auto const* s_offs = reinterpret_cast<int32_t const*>(d_pay);
      for (uint32_t i = tid; i < n; i += stride) {
        int32_t const len = s_offs[i + 1] - s_offs[i];
        dst[i]            = len;
        local_ch64 += static_cast<uint64_t>(len);
      }
    } else {
      auto const* s_offs = reinterpret_cast<int32_t const*>(d_pay);
      for (uint32_t i = tid; i < n; i += stride) {
        int32_t len = 0;
        if (sm == nullptr || cudf::bit_is_set(sm, static_cast<cudf::size_type>(i))) {
          len = s_offs[i + 1] - s_offs[i];
        }
        dst[i] = len;
        local_ch64 += static_cast<uint64_t>(len);
      }
    }
    if (t == 0u && tid == 0u) { out_lens[total_rows] = 0; }
  }

  uint64_t const blk_ch64 = BlockReduce(ts).Sum(local_ch64);
  if (threadIdx.x == 0 && blk_ch64 > 0ULL) {
    atomicAdd(out_tot_ch64, static_cast<unsigned long long>(blk_ch64));
  }
}

__global__ void batched_decode_str_copy_kernel(uint8_t const* __restrict__ d_data,
                                               DecodeSliceTask const* __restrict__ tasks,
                                               uint32_t num_tasks,
                                               int32_t const* __restrict__ out_offs,
                                               char* __restrict__ out_chars)
{
  uint32_t const t = blockIdx.x;
  if (t >= num_tasks) { return; }
  DecodeSliceTask const tk = tasks[t];
  uint32_t const n         = tk.num_rows;
  uint8_t const* d_pay     = d_data + tk.payload_off;
  cudf::bitmask_type const* sm =
    tk.has_nulls ? reinterpret_cast<cudf::bitmask_type const*>(d_data + tk.null_off) : nullptr;
  uint32_t const tid    = blockIdx.y * blockDim.x + threadIdx.x;
  uint32_t const stride = gridDim.y * blockDim.x;

  if (tk.encoding == static_cast<uint8_t>(ShufEnc::DICT_BITPACK)) {
    auto const* dh      = reinterpret_cast<DictPayloadHeader const*>(d_pay);
    auto const* d_doffs = reinterpret_cast<int32_t const*>(d_pay + sizeof(DictPayloadHeader));
    auto const* d_dch =
      reinterpret_cast<char const*>(d_pay + sizeof(DictPayloadHeader) +
                                    static_cast<size_t>(dh->dict_size + 1u) * sizeof(int32_t));
    auto const* d_codes_pay = d_pay + dh->codes_offset;
    for (uint32_t i = tid; i < n; i += stride) {
      if (sm != nullptr && !cudf::bit_is_set(sm, static_cast<cudf::size_type>(i))) { continue; }
      uint32_t const grow = tk.out_row_off + i;
      int32_t const dst   = out_offs[grow];
      int32_t const len   = out_offs[grow + 1u] - dst;
      if (len <= 0) { continue; }
      int32_t const cid = decode_for256_i32_at(d_codes_pay, n, i);
      int32_t const src = d_doffs[cid];
      for (int32_t k = 0; k < len; ++k) {
        out_chars[dst + k] = d_dch[src + k];
      }
    }
  } else {
    auto const* s_offs = reinterpret_cast<int32_t const*>(d_pay);
    auto const* s_chars =
      reinterpret_cast<char const*>(d_pay + static_cast<size_t>(n + 1u) * sizeof(int32_t));
    for (uint32_t i = tid; i < n; i += stride) {
      if (sm != nullptr && !cudf::bit_is_set(sm, static_cast<cudf::size_type>(i))) { continue; }
      uint32_t const grow = tk.out_row_off + i;
      int32_t const dst   = out_offs[grow];
      int32_t const len   = out_offs[grow + 1u] - dst;
      if (len <= 0) { continue; }
      int32_t const src = s_offs[i];
      for (int32_t k = 0; k < len; ++k) {
        out_chars[dst + k] = s_chars[src + k];
      }
    }
  }
}

bool is_for_i64_type(cudf::type_id tid) noexcept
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

bool is_for_i32_type(cudf::type_id tid) noexcept
{
  switch (tid) {
    case cudf::type_id::INT32:
    case cudf::type_id::TIMESTAMP_DAYS:
    case cudf::type_id::DURATION_DAYS:
    case cudf::type_id::DECIMAL32: return true;
    default: return false;
  }
}

}  // namespace

bool is_type_supported(cudf::data_type dtype) noexcept
{
  switch (dtype.id()) {
    case cudf::type_id::INT8:
    case cudf::type_id::UINT8:
    case cudf::type_id::BOOL8:
    case cudf::type_id::INT16:
    case cudf::type_id::UINT16:
    case cudf::type_id::INT32:
    case cudf::type_id::UINT32:
    case cudf::type_id::INT64:
    case cudf::type_id::UINT64:
    case cudf::type_id::FLOAT32:
    case cudf::type_id::FLOAT64:
    case cudf::type_id::TIMESTAMP_DAYS:
    case cudf::type_id::TIMESTAMP_SECONDS:
    case cudf::type_id::TIMESTAMP_MILLISECONDS:
    case cudf::type_id::TIMESTAMP_MICROSECONDS:
    case cudf::type_id::TIMESTAMP_NANOSECONDS:
    case cudf::type_id::DURATION_DAYS:
    case cudf::type_id::DURATION_SECONDS:
    case cudf::type_id::DURATION_MILLISECONDS:
    case cudf::type_id::DURATION_MICROSECONDS:
    case cudf::type_id::DURATION_NANOSECONDS:
    case cudf::type_id::DECIMAL32:
    case cudf::type_id::DECIMAL64:
    case cudf::type_id::DECIMAL128:
    case cudf::type_id::STRING:
    case cudf::type_id::DICTIONARY32: return true;
    default: return false;
  }
}

// ============================================================================
// Write Side: Two-Phase Whole-Table Planner + Direct Pack
// ============================================================================

lshf_split_result split_and_encode(cudf::table_view const& table,
                                   std::vector<cudf::size_type> const& splits,
                                   bool include_kudo_header,
                                   cuda::stream_ref stream,
                                   rmm::device_async_resource_ref mr)
{
  SRJ_FUNC_RANGE();

  CUDF_EXPECTS(table.num_columns() > 0, "lshf::split_and_encode: table has no columns");
  uint32_t const ncols  = static_cast<uint32_t>(table.num_columns());
  uint32_t const nrows  = static_cast<uint32_t>(table.num_rows());
  size_t const n_parts  = splits.size() + 1u;
  size_t const kudo_hdr = include_kudo_header ? kudo_header_size(ncols) : 0u;

  {
    cudf::size_type prev_sp = 0;
    for (auto const sp : splits) {
      CUDF_EXPECTS(sp >= prev_sp && sp <= table.num_rows(),
                   "lshf::split_and_encode: split index out of range or unsorted");
      prev_sp = sp;
    }
  }

  for (uint32_t c = 0; c < ncols; ++c) {
    auto const cv = table.column(static_cast<cudf::size_type>(c));
    CUDF_EXPECTS(is_type_supported(cv.type()), "lshf::split_and_encode: unsupported column type");
    if (cv.type().id() == cudf::type_id::STRING && nrows > 0u) {
      cudf::strings_column_view const scv(cv);
      CUDF_EXPECTS(scv.offsets().type().id() == cudf::type_id::INT32,
                   "lshf::split_and_encode: 64-bit string offsets not supported");
    }
  }

  if (nrows == 0u) {
    rmm::device_uvector<int64_t> empty_offs(n_parts + 1u, stream, mr);
    CUDF_CUDA_TRY(
      cudaMemsetAsync(empty_offs.data(), 0, (n_parts + 1u) * sizeof(int64_t), stream.get()));
    stream.sync();
    return {std::make_unique<rmm::device_buffer>(0u, stream, mr), std::move(empty_offs)};
  }

  auto temp_mr = cudf::get_current_device_resource_ref();

  // Build partition & 256-row block layout on CPU, upload in ONE single packed H2D transfer.
  std::vector<uint32_t> h_part_start(n_parts, 0u);
  std::vector<uint32_t> h_part_len(n_parts, 0u);
  std::vector<uint32_t> h_part_blk_start(n_parts, 0u);
  std::vector<uint32_t> h_part_nblks(n_parts, 0u);
  std::vector<uint32_t> h_blk_row_start;
  std::vector<uint16_t> h_blk_row_len;
  std::vector<uint32_t> h_blk_part;

  uint32_t prev = 0u;
  for (size_t p = 0; p < n_parts; ++p) {
    uint32_t const end  = (p < splits.size()) ? static_cast<uint32_t>(splits[p]) : nrows;
    uint32_t const len  = (end > prev) ? (end - prev) : 0u;
    h_part_start[p]     = prev;
    h_part_len[p]       = len;
    h_part_blk_start[p] = static_cast<uint32_t>(h_blk_row_start.size());
    uint32_t const nb   = (len + kShufBlkSize - 1u) / kShufBlkSize;
    h_part_nblks[p]     = nb;
    for (uint32_t b = 0; b < nb; ++b) {
      uint32_t const rs = prev + b * kShufBlkSize;
      uint16_t const rl = static_cast<uint16_t>(std::min<uint32_t>(kShufBlkSize, end - rs));
      h_blk_row_start.push_back(rs);
      h_blk_row_len.push_back(rl);
      h_blk_part.push_back(static_cast<uint32_t>(p));
    }
    prev = end;
  }
  uint32_t const total_blks = static_cast<uint32_t>(h_blk_row_start.size());
  uint32_t const stride_wo  = total_blks + 1u;

  size_t const off_ps  = 0u;
  size_t const off_pl  = align8(off_ps + n_parts * sizeof(uint32_t));
  size_t const off_pbs = align8(off_pl + n_parts * sizeof(uint32_t));
  size_t const off_pnb = align8(off_pbs + n_parts * sizeof(uint32_t));
  size_t const off_brs = align8(off_pnb + n_parts * sizeof(uint32_t));
  size_t const off_bp  = align8(off_brs + std::max<size_t>(total_blks, 1u) * sizeof(uint32_t));
  size_t const off_brl = align8(off_bp + std::max<size_t>(total_blks, 1u) * sizeof(uint32_t));
  size_t const lay_sz  = align8(off_brl + std::max<size_t>(total_blks, 1u) * sizeof(uint16_t));

  std::vector<uint8_t> h_layout(lay_sz, 0u);
  std::memcpy(h_layout.data() + off_ps, h_part_start.data(), n_parts * sizeof(uint32_t));
  std::memcpy(h_layout.data() + off_pl, h_part_len.data(), n_parts * sizeof(uint32_t));
  std::memcpy(h_layout.data() + off_pbs, h_part_blk_start.data(), n_parts * sizeof(uint32_t));
  std::memcpy(h_layout.data() + off_pnb, h_part_nblks.data(), n_parts * sizeof(uint32_t));
  if (total_blks > 0u) {
    std::memcpy(h_layout.data() + off_brs, h_blk_row_start.data(), total_blks * sizeof(uint32_t));
    std::memcpy(h_layout.data() + off_bp, h_blk_part.data(), total_blks * sizeof(uint32_t));
    std::memcpy(h_layout.data() + off_brl, h_blk_row_len.data(), total_blks * sizeof(uint16_t));
  }

  rmm::device_buffer d_layout(lay_sz, stream, temp_mr);
  CUDF_CUDA_TRY(
    cudaMemcpyAsync(d_layout.data(), h_layout.data(), lay_sz, cudaMemcpyDefault, stream.get()));
  auto const* d_lay_u8         = static_cast<uint8_t const*>(d_layout.data());
  auto const* d_part_start     = reinterpret_cast<uint32_t const*>(d_lay_u8 + off_ps);
  auto const* d_part_len       = reinterpret_cast<uint32_t const*>(d_lay_u8 + off_pl);
  auto const* d_part_blk_start = reinterpret_cast<uint32_t const*>(d_lay_u8 + off_pbs);
  auto const* d_part_nblks     = reinterpret_cast<uint32_t const*>(d_lay_u8 + off_pnb);
  auto const* d_blk_row_start  = reinterpret_cast<uint32_t const*>(d_lay_u8 + off_brs);
  auto const* d_blk_part       = reinterpret_cast<uint32_t const*>(d_lay_u8 + off_bp);
  auto const* d_blk_row_len    = reinterpret_cast<uint16_t const*>(d_lay_u8 + off_brl);

  struct ColWork {
    ShufEnc enc{ShufEnc::RAW_FIXED};
    cudf::type_id orig_tid{};
    cudf::type_id wire_tid{};
    int8_t scale{0};
    bool has_nulls{false};
    uint32_t elem_size{0u};

    // FOR256 stats (zero intermediate d_words; packed directly into d_data in Phase 3!)
    rmm::device_uvector<int64_t> d_mins;
    rmm::device_uvector<uint8_t> d_bws;
    rmm::device_uvector<uint32_t> d_word_offs;
    std::vector<uint32_t> h_word_offs;

    // FLOAT_ALP quantized values
    rmm::device_uvector<int64_t> d_alp_q;
    uint32_t alp_exp{0u};

    // DICT_BITPACK state
    std::unique_ptr<cudf::column> dict_col;
    std::unique_ptr<cudf::column> decoded_str_col;
    uint32_t dict_size{0u};
    uint32_t key_bytes{0u};
    std::vector<uint8_t> h_dict_blob;

    // STRING boundary state
    std::vector<int32_t> h_str_part_chars;
    std::vector<int32_t> h_str_part_starts;

    // nvCOMP LZ4 state
    std::vector<uint64_t> h_lz4_src_offs;
    std::vector<uint64_t> h_lz4_comp_szs;

    std::vector<uint64_t> part_payload_sz;
    std::vector<uint32_t> part_null_sz;

    ColWork(cuda::stream_ref s, rmm::device_async_resource_ref m)
      : d_mins(0, s, m), d_bws(0, s, m), d_word_offs(0, s, m), d_alp_q(0, s, m)
    {
    }
  };

  std::vector<ColWork> works;
  works.reserve(ncols);
  for (uint32_t c = 0; c < ncols; ++c) {
    works.emplace_back(stream, temp_mr);
    ColWork& w    = works.back();
    auto const cv = table.column(static_cast<cudf::size_type>(c));
    w.orig_tid    = cv.type().id();
    w.wire_tid  = (w.orig_tid == cudf::type_id::DICTIONARY32) ? cudf::type_id::STRING : w.orig_tid;
    w.scale     = static_cast<int8_t>(cv.type().scale());
    w.has_nulls = (cv.nullable() && cv.null_count() > 0);
    w.part_payload_sz.assign(n_parts, 0u);
    w.part_null_sz.assign(n_parts, 0u);
    if (w.has_nulls) {
      for (size_t p = 0; p < n_parts; ++p) {
        if (h_part_len[p] > 0u) {
          w.part_null_sz[p] =
            static_cast<uint32_t>(cudf::bitmask_allocation_size_bytes(h_part_len[p]));
        }
      }
    }
  }

  auto launch_for_stats = [&]<typename T>(ColWork& w, T const* d_in, cudf::column_view const& cv) {
    cudf::bitmask_type const* nmask = w.has_nulls ? cv.null_mask() : nullptr;
    cudf::size_type const coff      = cv.offset();
    w.d_mins.resize(total_blks, stream);
    w.d_bws.resize(total_blks, stream);
    w.d_word_offs.resize(stride_wo, stream);
    if (total_blks > 0u) {
      batched_for256_stats_kernel<T><<<total_blks, 256, 0, stream.get()>>>(d_in,
                                                                           nmask,
                                                                           coff,
                                                                           d_blk_row_start,
                                                                           d_blk_row_len,
                                                                           w.d_mins.data(),
                                                                           w.d_bws.data(),
                                                                           w.d_word_offs.data());
    }
    CUDF_CUDA_TRY(
      cudaMemsetAsync(w.d_word_offs.data() + total_blks, 0, sizeof(uint32_t), stream.get()));
    thrust::exclusive_scan(rmm::exec_policy_nosync(stream, temp_mr),
                           w.d_word_offs.begin(),
                           w.d_word_offs.end(),
                           w.d_word_offs.begin());
    w.h_word_offs.resize(stride_wo);
    CUDF_CUDA_TRY(cudaMemcpyAsync(w.h_word_offs.data(),
                                  w.d_word_offs.data(),
                                  stride_wo * sizeof(uint32_t),
                                  cudaMemcpyDefault,
                                  stream.get()));
  };

  auto compute_for_part_sizes =
    [&](ColWork const& w, size_t prefix_bytes, std::vector<uint64_t>& out_sz) -> size_t {
    out_sz.assign(n_parts, 0u);
    size_t tot = 0u;
    for (size_t p = 0; p < n_parts; ++p) {
      uint32_t const nc = h_part_nblks[p];
      if (nc == 0u) { continue; }
      uint32_t const b0 = h_part_blk_start[p];
      uint32_t const nw = w.h_word_offs[b0 + nc] - w.h_word_offs[b0];
      size_t const o_bw = static_cast<size_t>(nc) * sizeof(int64_t);
      size_t const o_cw = align8(o_bw + static_cast<size_t>(nc) * sizeof(uint8_t));
      size_t const o_pk = align8(o_cw + static_cast<size_t>(nc) * sizeof(uint32_t));
      out_sz[p]         = prefix_bytes + o_pk + static_cast<size_t>(nw) * sizeof(uint64_t);
      tot += out_sz[p];
    }
    return tot;
  };

  // ==========================================================================
  // PHASE 1: Unified GPU probe across ALL columns -> ONE single stream.sync()!
  // ==========================================================================
  std::vector<uint32_t> phase1_for_cols;
  std::vector<uint32_t> alp_cand_cols;
  std::vector<uint32_t> raw_str_probe_cols;
  std::vector<uint32_t> raw_str_gather_cols;
  std::vector<uint32_t> dict32_cols;

  for (uint32_t c = 0; c < ncols; ++c) {
    ColWork& w    = works[c];
    auto const cv = table.column(static_cast<cudf::size_type>(c));
    if (is_for_i64_type(w.orig_tid)) {
      w.enc       = ShufEnc::FOR_BITPACK;
      w.elem_size = 8u;
      launch_for_stats.template operator()<int64_t>(
        w, static_cast<int64_t const*>(cv.head()) + cv.offset(), cv);
      phase1_for_cols.push_back(c);
    } else if (is_for_i32_type(w.orig_tid)) {
      w.enc       = ShufEnc::FOR_BITPACK;
      w.elem_size = 4u;
      launch_for_stats.template operator()<int32_t>(
        w, static_cast<int32_t const*>(cv.head()) + cv.offset(), cv);
      phase1_for_cols.push_back(c);
    } else if (w.orig_tid == cudf::type_id::UINT32) {
      w.enc       = ShufEnc::FOR_BITPACK;
      w.elem_size = 4u;
      launch_for_stats.template operator()<uint32_t>(
        w, static_cast<uint32_t const*>(cv.head()) + cv.offset(), cv);
      phase1_for_cols.push_back(c);
    } else if (w.orig_tid == cudf::type_id::INT16) {
      w.enc       = ShufEnc::FOR_BITPACK;
      w.elem_size = 2u;
      launch_for_stats.template operator()<int16_t>(
        w, static_cast<int16_t const*>(cv.head()) + cv.offset(), cv);
      phase1_for_cols.push_back(c);
    } else if (w.orig_tid == cudf::type_id::UINT16) {
      w.enc       = ShufEnc::FOR_BITPACK;
      w.elem_size = 2u;
      launch_for_stats.template operator()<uint16_t>(
        w, static_cast<uint16_t const*>(cv.head()) + cv.offset(), cv);
      phase1_for_cols.push_back(c);
    } else if (w.orig_tid == cudf::type_id::INT8 || w.orig_tid == cudf::type_id::BOOL8) {
      w.enc       = ShufEnc::FOR_BITPACK;
      w.elem_size = 1u;
      launch_for_stats.template operator()<int8_t>(
        w, static_cast<int8_t const*>(cv.head()) + cv.offset(), cv);
      phase1_for_cols.push_back(c);
    } else if (w.orig_tid == cudf::type_id::UINT8) {
      w.enc       = ShufEnc::FOR_BITPACK;
      w.elem_size = 1u;
      launch_for_stats.template operator()<uint8_t>(
        w, static_cast<uint8_t const*>(cv.head()) + cv.offset(), cv);
      phase1_for_cols.push_back(c);
    } else if (w.orig_tid == cudf::type_id::UINT64) {
      w.enc       = ShufEnc::RAW_FIXED;
      w.elem_size = 8u;
      for (size_t p = 0; p < n_parts; ++p) {
        w.part_payload_sz[p] = static_cast<size_t>(h_part_len[p]) * 8u;
      }
    } else if (w.orig_tid == cudf::type_id::FLOAT32 || w.orig_tid == cudf::type_id::FLOAT64) {
      w.enc       = ShufEnc::RAW_FIXED;
      w.elem_size = static_cast<uint32_t>(cudf::size_of(cv.type()));
      for (size_t p = 0; p < n_parts; ++p) {
        w.part_payload_sz[p] = static_cast<size_t>(h_part_len[p]) * w.elem_size;
      }
      if (nrows >= 1024u && !w.has_nulls) { alp_cand_cols.push_back(c); }
    } else if (w.orig_tid == cudf::type_id::DECIMAL128) {
      w.enc       = ShufEnc::RAW_FIXED;
      w.elem_size = 16u;
      for (size_t p = 0; p < n_parts; ++p) {
        w.part_payload_sz[p] = static_cast<size_t>(h_part_len[p]) * 16u;
      }
    } else if (w.orig_tid == cudf::type_id::STRING) {
      w.enc = ShufEnc::RAW_STRING;
      raw_str_gather_cols.push_back(c);
      if (nrows >= 256u) { raw_str_probe_cols.push_back(c); }
    } else if (w.orig_tid == cudf::type_id::DICTIONARY32) {
      w.enc = ShufEnc::RAW_STRING;
      dict32_cols.push_back(c);
    }
  }

  // Batched dense float ALP probes
  std::vector<uint32_t> h_alp_ok(alp_cand_cols.size() * 5u, 1u);
  rmm::device_uvector<uint32_t> d_alp_ok(alp_cand_cols.size() * 5u, stream, temp_mr);
  if (!alp_cand_cols.empty()) {
    CUDF_CUDA_TRY(cudaMemcpyAsync(d_alp_ok.data(),
                                  h_alp_ok.data(),
                                  h_alp_ok.size() * sizeof(uint32_t),
                                  cudaMemcpyDefault,
                                  stream.get()));
    for (size_t i = 0; i < alp_cand_cols.size(); ++i) {
      uint32_t const c = alp_cand_cols[i];
      auto const cv    = table.column(static_cast<cudf::size_type>(c));
      if (works[c].orig_tid == cudf::type_id::FLOAT32) {
        float_alp_probe_kernel<float>
          <<<1, 256, 0, stream.get()>>>(static_cast<float const*>(cv.head()) + cv.offset(),
                                        nullptr,
                                        static_cast<uint32_t>(cv.offset()),
                                        nrows,
                                        d_alp_ok.data() + i * 5u);
      } else {
        float_alp_probe_kernel<double>
          <<<1, 256, 0, stream.get()>>>(static_cast<double const*>(cv.head()) + cv.offset(),
                                        nullptr,
                                        static_cast<uint32_t>(cv.offset()),
                                        nrows,
                                        d_alp_ok.data() + i * 5u);
      }
    }
    CUDF_CUDA_TRY(cudaMemcpyAsync(h_alp_ok.data(),
                                  d_alp_ok.data(),
                                  h_alp_ok.size() * sizeof(uint32_t),
                                  cudaMemcpyDefault,
                                  stream.get()));
  }

  // Single-launch GPU dictionary cardinality probe across ALL raw string columns
  std::vector<uint32_t> h_str_probe_dist(raw_str_probe_cols.size(), 0u);
  std::vector<uint32_t> h_str_probe_kb(raw_str_probe_cols.size(), 0u);
  rmm::device_uvector<StrProbeDesc> d_str_probes(raw_str_probe_cols.size(), stream, temp_mr);
  rmm::device_uvector<uint32_t> d_str_probe_dist(raw_str_probe_cols.size(), stream, temp_mr);
  rmm::device_uvector<uint32_t> d_str_probe_kb(raw_str_probe_cols.size(), stream, temp_mr);
  if (!raw_str_probe_cols.empty()) {
    std::vector<StrProbeDesc> h_descs(raw_str_probe_cols.size());
    for (size_t i = 0; i < raw_str_probe_cols.size(); ++i) {
      uint32_t const c = raw_str_probe_cols[i];
      auto const cv    = table.column(static_cast<cudf::size_type>(c));
      cudf::strings_column_view const scv(cv);
      h_descs[i] = StrProbeDesc{scv.offsets().data<int32_t>(),
                                scv.chars_begin(stream),
                                works[c].has_nulls ? cv.null_mask() : nullptr,
                                static_cast<uint32_t>(cv.offset()),
                                nrows};
    }
    CUDF_CUDA_TRY(cudaMemcpyAsync(d_str_probes.data(),
                                  h_descs.data(),
                                  h_descs.size() * sizeof(StrProbeDesc),
                                  cudaMemcpyDefault,
                                  stream.get()));
    string_dict_probe_kernel<<<static_cast<uint32_t>(raw_str_probe_cols.size()),
                               256,
                               0,
                               stream.get()>>>(d_str_probes.data(),
                                               static_cast<uint32_t>(raw_str_probe_cols.size()),
                                               d_str_probe_dist.data(),
                                               d_str_probe_kb.data());
    CUDF_CUDA_TRY(cudaMemcpyAsync(h_str_probe_dist.data(),
                                  d_str_probe_dist.data(),
                                  h_str_probe_dist.size() * sizeof(uint32_t),
                                  cudaMemcpyDefault,
                                  stream.get()));
    CUDF_CUDA_TRY(cudaMemcpyAsync(h_str_probe_kb.data(),
                                  d_str_probe_kb.data(),
                                  h_str_probe_kb.size() * sizeof(uint32_t),
                                  cudaMemcpyDefault,
                                  stream.get()));
  }

  // Batched raw string boundary gathers (already ready for RAW_STRING / STRING_LZ4 right after Sync
  // #1!)
  size_t const n_raw_str = raw_str_gather_cols.size();
  rmm::device_uvector<int32_t> d_all_str_chars(n_raw_str * n_parts, stream, temp_mr);
  rmm::device_uvector<int32_t> d_all_str_starts(n_raw_str * n_parts, stream, temp_mr);
  std::vector<int32_t> h_all_str_chars(n_raw_str * n_parts, 0);
  std::vector<int32_t> h_all_str_starts(n_raw_str * n_parts, 0);
  if (n_raw_str > 0u) {
    uint32_t const gpb = (static_cast<uint32_t>(n_parts) + 255u) / 256u;
    for (size_t i = 0; i < n_raw_str; ++i) {
      uint32_t const c = raw_str_gather_cols[i];
      auto const cv    = table.column(static_cast<cudf::size_type>(c));
      cudf::strings_column_view const scv(cv);
      gather_str_boundary_offs_kernel<<<gpb, 256, 0, stream.get()>>>(
        scv.offsets().data<int32_t>(),
        static_cast<uint32_t>(cv.offset()),
        d_part_start,
        d_part_len,
        d_all_str_chars.data() + i * n_parts,
        d_all_str_starts.data() + i * n_parts,
        static_cast<uint32_t>(n_parts));
    }
    CUDF_CUDA_TRY(cudaMemcpyAsync(h_all_str_chars.data(),
                                  d_all_str_chars.data(),
                                  h_all_str_chars.size() * sizeof(int32_t),
                                  cudaMemcpyDefault,
                                  stream.get()));
    CUDF_CUDA_TRY(cudaMemcpyAsync(h_all_str_starts.data(),
                                  d_all_str_starts.data(),
                                  h_all_str_starts.size() * sizeof(int32_t),
                                  cudaMemcpyDefault,
                                  stream.get()));
  }

  // Batched DICTIONARY32 key-byte reads
  std::vector<int32_t> h_dict32_kb(dict32_cols.size(), -1);
  for (size_t i = 0; i < dict32_cols.size(); ++i) {
    uint32_t const c = dict32_cols[i];
    cudf::dictionary_column_view const dcv(table.column(static_cast<cudf::size_type>(c)));
    uint32_t const ds = static_cast<uint32_t>(dcv.keys_size());
    if (ds > 0u && ds <= kMaxDictSize && dcv.keys().type().id() == cudf::type_id::STRING &&
        dcv.indices().type().id() == cudf::type_id::INT32) {
      cudf::strings_column_view const ksv(dcv.keys());
      CUDF_CUDA_TRY(cudaMemcpyAsync(&h_dict32_kb[i],
                                    ksv.offsets().data<int32_t>() + ds,
                                    sizeof(int32_t),
                                    cudaMemcpyDefault,
                                    stream.get()));
    }
  }

  bool const need_sync1 = !phase1_for_cols.empty() || !alp_cand_cols.empty() ||
                          !raw_str_probe_cols.empty() || !raw_str_gather_cols.empty() ||
                          !dict32_cols.empty();
  if (need_sync1) { stream.sync(); }

  // Process Phase 1 FOR256 zero-expansion guard (pure CPU!)
  for (uint32_t const c : phase1_for_cols) {
    ColWork& w = works[c];
    std::vector<uint64_t> for_sz;
    size_t const tot_for = compute_for_part_sizes(w, 0u, for_sz);
    size_t const tot_raw = static_cast<size_t>(nrows) * w.elem_size;
    if (tot_for < tot_raw) {
      w.part_payload_sz = std::move(for_sz);
    } else {
      w.enc = ShufEnc::RAW_FIXED;
      for (size_t p = 0; p < n_parts; ++p) {
        w.part_payload_sz[p] = static_cast<size_t>(h_part_len[p]) * w.elem_size;
      }
    }
  }

  // Unpack raw string partition char counts into ColWork
  for (size_t i = 0; i < n_raw_str; ++i) {
    ColWork& w = works[raw_str_gather_cols[i]];
    w.h_str_part_chars.assign(h_all_str_chars.begin() + static_cast<ptrdiff_t>(i * n_parts),
                              h_all_str_chars.begin() + static_cast<ptrdiff_t>((i + 1u) * n_parts));
    w.h_str_part_starts.assign(
      h_all_str_starts.begin() + static_cast<ptrdiff_t>(i * n_parts),
      h_all_str_starts.begin() + static_cast<ptrdiff_t>((i + 1u) * n_parts));
    for (size_t p = 0; p < n_parts; ++p) {
      if (h_part_len[p] == 0u) { continue; }
      w.part_payload_sz[p] = static_cast<size_t>(h_part_len[p] + 1u) * sizeof(int32_t) +
                             static_cast<size_t>(w.h_str_part_chars[p]);
    }
  }

  // ==========================================================================
  // PHASE 2: Encode ALP winners, Dict winners, & ONE batched nvCOMP LZ4 -> SYNC #2!
  // ==========================================================================

  // 2A. Dense float ALP exact quantization + fused FOR256 stats (0 extra sync!)
  struct AlpRun {
    uint32_t col;
    uint32_t exp;
  };
  std::vector<AlpRun> alp_runs;
  for (size_t i = 0; i < alp_cand_cols.size(); ++i) {
    int best_exp = -1;
    for (int e = 0; e < 5; ++e) {
      if (h_alp_ok[i * 5u + static_cast<size_t>(e)] != 0u) {
        best_exp = e;
        break;
      }
    }
    if (best_exp >= 0) { alp_runs.push_back({alp_cand_cols[i], static_cast<uint32_t>(best_exp)}); }
  }

  rmm::device_uvector<uint32_t> d_alp_mis(alp_runs.size(), stream, temp_mr);
  std::vector<uint32_t> h_alp_mis(alp_runs.size(), 0u);
  if (!alp_runs.empty()) {
    static constexpr double kHostFactors[5] = {1.0, 10.0, 100.0, 1000.0, 10000.0};
    CUDF_CUDA_TRY(
      cudaMemsetAsync(d_alp_mis.data(), 0, alp_runs.size() * sizeof(uint32_t), stream.get()));
    uint32_t const g_alp = std::min<uint32_t>((nrows + 255u) / 256u, 4096u);
    for (size_t i = 0; i < alp_runs.size(); ++i) {
      uint32_t const c = alp_runs[i].col;
      ColWork& w       = works[c];
      auto const cv    = table.column(static_cast<cudf::size_type>(c));
      w.d_alp_q.resize(nrows, stream);
      if (w.orig_tid == cudf::type_id::FLOAT32) {
        float_alp_encode_kernel<float>
          <<<g_alp, 256, 0, stream.get()>>>(static_cast<float const*>(cv.head()) + cv.offset(),
                                            nullptr,
                                            static_cast<uint32_t>(cv.offset()),
                                            nrows,
                                            kHostFactors[alp_runs[i].exp],
                                            w.d_alp_q.data(),
                                            d_alp_mis.data() + i);
      } else {
        float_alp_encode_kernel<double>
          <<<g_alp, 256, 0, stream.get()>>>(static_cast<double const*>(cv.head()) + cv.offset(),
                                            nullptr,
                                            static_cast<uint32_t>(cv.offset()),
                                            nrows,
                                            kHostFactors[alp_runs[i].exp],
                                            w.d_alp_q.data(),
                                            d_alp_mis.data() + i);
      }
      launch_for_stats.template operator()<int64_t>(w, w.d_alp_q.data(), cv);
    }
    CUDF_CUDA_TRY(cudaMemcpyAsync(h_alp_mis.data(),
                                  d_alp_mis.data(),
                                  h_alp_mis.size() * sizeof(uint32_t),
                                  cudaMemcpyDefault,
                                  stream.get()));
  }

  // 2B. Dictionary encoding ONLY for columns that passed the GPU probe / DICTIONARY32 check
  std::vector<uint32_t> dict_final_cols;
  std::vector<uint32_t> decoded_dict32_cols;

  auto queue_dict_pack = [&](uint32_t c,
                             cudf::dictionary_column_view const& dcv,
                             uint32_t ds,
                             uint32_t kb) {
    ColWork& w    = works[c];
    auto const cv = table.column(static_cast<cudf::size_type>(c));
    cudf::strings_column_view const ksv(dcv.keys());
    w.enc             = ShufEnc::DICT_BITPACK;
    w.dict_size       = ds;
    w.key_bytes       = kb;
    size_t const o_do = sizeof(DictPayloadHeader);
    size_t const o_dc = o_do + static_cast<size_t>(ds + 1u) * sizeof(int32_t);
    size_t const o_cd = align8(o_dc + kb);
    w.h_dict_blob.assign(o_cd, 0u);
    DictPayloadHeader const dh{ds, kb, o_cd};
    std::memcpy(w.h_dict_blob.data(), &dh, sizeof(dh));
    CUDF_CUDA_TRY(cudaMemcpyAsync(w.h_dict_blob.data() + o_do,
                                  ksv.offsets().data<int32_t>(),
                                  static_cast<size_t>(ds + 1u) * sizeof(int32_t),
                                  cudaMemcpyDefault,
                                  stream.get()));
    if (kb > 0u) {
      CUDF_CUDA_TRY(cudaMemcpyAsync(
        w.h_dict_blob.data() + o_dc, ksv.chars_begin(stream), kb, cudaMemcpyDefault, stream.get()));
    }
    launch_for_stats.template operator()<int32_t>(
      w, dcv.indices().data<int32_t>() + dcv.offset(), cv);
    dict_final_cols.push_back(c);
  };

  for (size_t i = 0; i < dict32_cols.size(); ++i) {
    uint32_t const c = dict32_cols[i];
    auto const cv    = table.column(static_cast<cudf::size_type>(c));
    cudf::dictionary_column_view const dcv(cv);
    uint32_t const ds = static_cast<uint32_t>(dcv.keys_size());
    if (h_dict32_kb[i] >= 0 && static_cast<uint32_t>(h_dict32_kb[i]) <= kMaxDictBytes) {
      queue_dict_pack(c, dcv, ds, static_cast<uint32_t>(h_dict32_kb[i]));
    } else {
      works[c].decoded_str_col = cudf::dictionary::decode(dcv, stream, temp_mr);
      decoded_dict32_cols.push_back(c);
    }
  }

  // Raw string columns that passed the fast GPU cardinality probe: encode & batch their kb check
  std::vector<uint32_t> raw_dict_encoded_cols;
  std::vector<int32_t> h_raw_dict_kb;
  for (size_t i = 0; i < raw_str_probe_cols.size(); ++i) {
    if (h_str_probe_dist[i] > 0u && h_str_probe_dist[i] <= kProbeMaxDist &&
        h_str_probe_kb[i] <= kMaxDictBytes) {
      uint32_t const c = raw_str_probe_cols[i];
      auto const cv    = table.column(static_cast<cudf::size_type>(c));
      auto dc =
        cudf::dictionary::encode(cv, cudf::data_type{cudf::type_id::INT32}, stream, temp_mr);
      cudf::dictionary_column_view const dcv(dc->view());
      uint32_t const ds = static_cast<uint32_t>(dcv.keys_size());
      if (ds > 0u && ds <= kMaxDictSize) {
        works[c].dict_col = std::move(dc);
        raw_dict_encoded_cols.push_back(c);
      }
    }
  }
  if (!raw_dict_encoded_cols.empty() || !decoded_dict32_cols.empty()) {
    h_raw_dict_kb.assign(raw_dict_encoded_cols.size(), 0);
    for (size_t i = 0; i < raw_dict_encoded_cols.size(); ++i) {
      uint32_t const c = raw_dict_encoded_cols[i];
      cudf::dictionary_column_view const dcv(works[c].dict_col->view());
      cudf::strings_column_view const ksv(dcv.keys());
      CUDF_CUDA_TRY(cudaMemcpyAsync(&h_raw_dict_kb[i],
                                    ksv.offsets().data<int32_t>() + dcv.keys_size(),
                                    sizeof(int32_t),
                                    cudaMemcpyDefault,
                                    stream.get()));
    }
    // Also gather boundary offsets for any fallback-decoded DICTIONARY32 columns in this same sync
    size_t const n_dec = decoded_dict32_cols.size();
    rmm::device_uvector<int32_t> d_dec_chars(n_dec * n_parts, stream, temp_mr);
    rmm::device_uvector<int32_t> d_dec_starts(n_dec * n_parts, stream, temp_mr);
    std::vector<int32_t> h_dec_chars(n_dec * n_parts, 0);
    std::vector<int32_t> h_dec_starts(n_dec * n_parts, 0);
    if (n_dec > 0u) {
      uint32_t const gpb = (static_cast<uint32_t>(n_parts) + 255u) / 256u;
      for (size_t i = 0; i < n_dec; ++i) {
        auto const str_cv = works[decoded_dict32_cols[i]].decoded_str_col->view();
        cudf::strings_column_view const scv(str_cv);
        gather_str_boundary_offs_kernel<<<gpb, 256, 0, stream.get()>>>(
          scv.offsets().data<int32_t>(),
          static_cast<uint32_t>(str_cv.offset()),
          d_part_start,
          d_part_len,
          d_dec_chars.data() + i * n_parts,
          d_dec_starts.data() + i * n_parts,
          static_cast<uint32_t>(n_parts));
      }
      CUDF_CUDA_TRY(cudaMemcpyAsync(h_dec_chars.data(),
                                    d_dec_chars.data(),
                                    h_dec_chars.size() * sizeof(int32_t),
                                    cudaMemcpyDefault,
                                    stream.get()));
      CUDF_CUDA_TRY(cudaMemcpyAsync(h_dec_starts.data(),
                                    d_dec_starts.data(),
                                    h_dec_starts.size() * sizeof(int32_t),
                                    cudaMemcpyDefault,
                                    stream.get()));
    }
    stream.sync();

    for (size_t i = 0; i < raw_dict_encoded_cols.size(); ++i) {
      uint32_t const c = raw_dict_encoded_cols[i];
      if (h_raw_dict_kb[i] >= 0 && static_cast<uint32_t>(h_raw_dict_kb[i]) <= kMaxDictBytes) {
        cudf::dictionary_column_view const dcv(works[c].dict_col->view());
        queue_dict_pack(
          c, dcv, static_cast<uint32_t>(dcv.keys_size()), static_cast<uint32_t>(h_raw_dict_kb[i]));
      } else {
        works[c].dict_col.reset();
      }
    }
    for (size_t i = 0; i < n_dec; ++i) {
      ColWork& w = works[decoded_dict32_cols[i]];
      w.h_str_part_chars.assign(h_dec_chars.begin() + static_cast<ptrdiff_t>(i * n_parts),
                                h_dec_chars.begin() + static_cast<ptrdiff_t>((i + 1u) * n_parts));
      w.h_str_part_starts.assign(h_dec_starts.begin() + static_cast<ptrdiff_t>(i * n_parts),
                                 h_dec_starts.begin() + static_cast<ptrdiff_t>((i + 1u) * n_parts));
      for (size_t p = 0; p < n_parts; ++p) {
        if (h_part_len[p] == 0u) { continue; }
        w.part_payload_sz[p] = static_cast<size_t>(h_part_len[p] + 1u) * sizeof(int32_t) +
                               static_cast<size_t>(w.h_str_part_chars[p]);
      }
    }
  }

  // 2C. ONE batched nvCOMP LZ4 compress across ALL DECIMAL128, nullable FLOAT, and non-dict
  // STRINGs. Allocates per-chunk max output prefix sum O(total_raw_b) instead of O(bn *
  // max_chunk_b) to eliminate skew-induced OOMs, and verifies nvcompStatus_t for every chunk!
  struct Lz4Job {
    uint32_t c;
    size_t p;
  };
  std::vector<Lz4Job> lz4_jobs;
  std::vector<void const*> h_lz4_in_ptrs;
  std::vector<size_t> h_lz4_in_szs;
  std::vector<uint64_t> h_lz4_out_offs;
  std::vector<size_t> h_lz4_os;
  std::vector<nvcompStatus_t> h_lz4_st;
  rmm::device_buffer d_all_lz4_comp(0u, stream, temp_mr);
  rmm::device_uvector<size_t> d_lz4_os(0u, stream, temp_mr);
  rmm::device_uvector<nvcompStatus_t> d_lz4_st(0u, stream, temp_mr);
  rmm::device_buffer d_lz4_tmp(0u, stream, temp_mr);
  rmm::device_uvector<void const*> d_lz4_ip(0u, stream, temp_mr);
  rmm::device_uvector<size_t> d_lz4_is(0u, stream, temp_mr);
  rmm::device_uvector<void*> d_lz4_op(0u, stream, temp_mr);
  bool launched_lz4 = false;

  {
    size_t max_chunk_b = 0u;
    size_t total_raw_b = 0u;
    for (uint32_t c = 0; c < ncols; ++c) {
      ColWork const& w     = works[c];
      bool const is_dec128 = (w.orig_tid == cudf::type_id::DECIMAL128);
      bool const is_float_lz4 =
        (w.orig_tid == cudf::type_id::FLOAT32 || w.orig_tid == cudf::type_id::FLOAT64) &&
        w.has_nulls;
      bool const is_str_lz4 = (w.enc == ShufEnc::RAW_STRING && !w.h_str_part_chars.empty());
      if (!is_dec128 && !is_float_lz4 && !is_str_lz4) { continue; }
      auto const cv = table.column(static_cast<cudf::size_type>(c));
      if (is_str_lz4) {
        auto const str_cv = w.decoded_str_col ? w.decoded_str_col->view() : cv;
        cudf::strings_column_view const scv(str_cv);
        char const* ch_base = scv.chars_begin(stream);
        for (size_t p = 0; p < n_parts; ++p) {
          size_t const rb = static_cast<size_t>(w.h_str_part_chars[p]);
          if (h_part_len[p] > 0u && rb >= kMinLz4ChunkBytes && rb <= kMaxLz4ChunkBytes) {
            lz4_jobs.push_back({c, p});
            h_lz4_in_ptrs.push_back(ch_base + w.h_str_part_starts[p]);
            h_lz4_in_szs.push_back(rb);
            max_chunk_b = std::max(max_chunk_b, rb);
            total_raw_b += rb;
          }
        }
      } else {
        auto const* col_base =
          static_cast<uint8_t const*>(cv.head()) + static_cast<size_t>(cv.offset()) * w.elem_size;
        for (size_t p = 0; p < n_parts; ++p) {
          size_t const rb = static_cast<size_t>(h_part_len[p]) * w.elem_size;
          if (rb >= kMinLz4ChunkBytes && rb <= kMaxLz4ChunkBytes) {
            lz4_jobs.push_back({c, p});
            h_lz4_in_ptrs.push_back(col_base + static_cast<size_t>(h_part_start[p]) * w.elem_size);
            h_lz4_in_szs.push_back(rb);
            max_chunk_b = std::max(max_chunk_b, rb);
            total_raw_b += rb;
          }
        }
      }
    }

    if (!lz4_jobs.empty() && total_raw_b >= kMinLz4TotalBytes && max_chunk_b <= kMaxLz4ChunkBytes) {
      size_t const bn                           = lz4_jobs.size();
      nvcompBatchedLZ4CompressOpts_t const opts = nvcompBatchedLZ4CompressDefaultOpts;
      size_t temp_b                             = 0u;
      bool sizes_ok =
        (nvcompBatchedLZ4CompressGetTempSize(
           bn, max_chunk_b, opts, &temp_b, total_raw_b, stream.get()) == nvcompSuccess);
      h_lz4_out_offs.resize(bn);
      size_t total_out_cap = 0u;
      for (size_t i = 0; sizes_ok && i < bn; ++i) {
        size_t chunk_max = 0u;
        if (nvcompBatchedLZ4CompressGetMaxOutputChunkSize(h_lz4_in_szs[i], opts, &chunk_max) !=
            nvcompSuccess) {
          sizes_ok = false;
          break;
        }
        h_lz4_out_offs[i] = total_out_cap;
        total_out_cap += static_cast<size_t>(align8(chunk_max));
      }

      if (sizes_ok && total_out_cap > 0u) {
        d_all_lz4_comp  = rmm::device_buffer(total_out_cap, stream, temp_mr);
        auto* comp_base = static_cast<uint8_t*>(d_all_lz4_comp.data());
        std::vector<void*> h_out_ptrs(bn);
        for (size_t i = 0; i < bn; ++i) {
          h_out_ptrs[i] = comp_base + h_lz4_out_offs[i];
        }
        d_lz4_ip.resize(bn, stream);
        d_lz4_is.resize(bn, stream);
        d_lz4_op.resize(bn, stream);
        d_lz4_os.resize(bn, stream);
        d_lz4_st.resize(bn, stream);
        d_lz4_tmp = rmm::device_buffer(std::max<size_t>(temp_b, 64u), stream, temp_mr);

        CUDF_CUDA_TRY(cudaMemcpyAsync(d_lz4_ip.data(),
                                      h_lz4_in_ptrs.data(),
                                      bn * sizeof(void*),
                                      cudaMemcpyDefault,
                                      stream.get()));
        CUDF_CUDA_TRY(cudaMemcpyAsync(d_lz4_is.data(),
                                      h_lz4_in_szs.data(),
                                      bn * sizeof(size_t),
                                      cudaMemcpyDefault,
                                      stream.get()));
        CUDF_CUDA_TRY(cudaMemcpyAsync(
          d_lz4_op.data(), h_out_ptrs.data(), bn * sizeof(void*), cudaMemcpyDefault, stream.get()));
        if (nvcompBatchedLZ4CompressAsync(d_lz4_ip.data(),
                                          d_lz4_is.data(),
                                          max_chunk_b,
                                          bn,
                                          d_lz4_tmp.data(),
                                          temp_b,
                                          d_lz4_op.data(),
                                          d_lz4_os.data(),
                                          opts,
                                          d_lz4_st.data(),
                                          stream.get()) == nvcompSuccess) {
          h_lz4_os.resize(bn, 0u);
          h_lz4_st.resize(bn, nvcompSuccess);
          CUDF_CUDA_TRY(cudaMemcpyAsync(h_lz4_os.data(),
                                        d_lz4_os.data(),
                                        bn * sizeof(size_t),
                                        cudaMemcpyDefault,
                                        stream.get()));
          CUDF_CUDA_TRY(cudaMemcpyAsync(h_lz4_st.data(),
                                        d_lz4_st.data(),
                                        bn * sizeof(nvcompStatus_t),
                                        cudaMemcpyDefault,
                                        stream.get()));
          launched_lz4 = true;
        }
      }
    }
  }

  // SYNC #2 (only if any ALP, Dict, or LZ4 work was launched!)
  if (!alp_runs.empty() || !dict_final_cols.empty() || launched_lz4) { stream.sync(); }

  // Finalize ALP decisions
  for (size_t i = 0; i < alp_runs.size(); ++i) {
    if (h_alp_mis[i] != 0u) { continue; }
    uint32_t const c = alp_runs[i].col;
    ColWork& w       = works[c];
    std::vector<uint64_t> cand_sz;
    size_t const tot_alp = compute_for_part_sizes(w, 0u, cand_sz);
    size_t const tot_raw = static_cast<size_t>(nrows) * w.elem_size;
    if (tot_alp * 100u < tot_raw * 85u) {
      w.enc             = ShufEnc::FLOAT_ALP;
      w.alp_exp         = alp_runs[i].exp;
      w.part_payload_sz = std::move(cand_sz);
    }
  }

  // Finalize DICT_BITPACK sizes (with zero-expansion check vs raw string if raw stats exist)
  for (uint32_t const c : dict_final_cols) {
    ColWork& w = works[c];
    std::vector<uint64_t> dict_sz;
    size_t const tot_dict = compute_for_part_sizes(w, w.h_dict_blob.size(), dict_sz);
    bool keep_dict        = true;
    if (!w.h_str_part_chars.empty()) {
      size_t tot_raw_str = 0u;
      for (size_t p = 0; p < n_parts; ++p) {
        tot_raw_str += w.part_payload_sz[p];
      }
      if (tot_dict >= tot_raw_str) { keep_dict = false; }
    }
    if (keep_dict) {
      w.part_payload_sz = std::move(dict_sz);
    } else {
      w.enc = ShufEnc::RAW_STRING;
      w.dict_col.reset();
      w.h_dict_blob.clear();
    }
  }

  // Finalize nvCOMP LZ4 decisions (verifying per-chunk nvcompStatus_t!)
  if (launched_lz4) {
    size_t const bn = lz4_jobs.size();
    std::vector<size_t> col_raw(ncols, 0u);
    std::vector<size_t> col_comp(ncols, 0u);
    for (size_t i = 0; i < bn; ++i) {
      if (h_lz4_st[i] != nvcompSuccess) { h_lz4_os[i] = h_lz4_in_szs[i]; }
      col_raw[lz4_jobs[i].c] += h_lz4_in_szs[i];
      col_comp[lz4_jobs[i].c] += std::min(h_lz4_os[i], h_lz4_in_szs[i]);
    }
    for (uint32_t c = 0; c < ncols; ++c) {
      if (col_raw[c] > 0u && col_comp[c] * 100u < col_raw[c] * 85u) {
        works[c].enc =
          (works[c].enc == ShufEnc::RAW_STRING) ? ShufEnc::STRING_LZ4 : ShufEnc::NVCOMP_LZ4;
        works[c].h_lz4_src_offs.assign(n_parts, 0u);
        works[c].h_lz4_comp_szs.assign(n_parts, 0u);
      }
    }
    for (size_t i = 0; i < bn; ++i) {
      ColWork& w = works[lz4_jobs[i].c];
      if (h_lz4_st[i] != nvcompSuccess || h_lz4_os[i] >= h_lz4_in_szs[i]) { continue; }
      size_t const p = lz4_jobs[i].p;
      if (w.enc == ShufEnc::NVCOMP_LZ4) {
        w.h_lz4_src_offs[p]  = h_lz4_out_offs[i];
        w.h_lz4_comp_szs[p]  = h_lz4_os[i];
        w.part_payload_sz[p] = h_lz4_os[i];
      } else if (w.enc == ShufEnc::STRING_LZ4) {
        w.h_lz4_src_offs[p] = h_lz4_out_offs[i];
        w.h_lz4_comp_szs[p] = h_lz4_os[i];
        w.part_payload_sz[p] =
          static_cast<size_t>(h_part_len[p] + 1u) * sizeof(int32_t) + h_lz4_os[i];
      }
    }
  }

  // ==========================================================================
  // PHASE 3: Single contiguous allocation + Direct Pack & 2D Scatter -> Sync
  // ==========================================================================
  std::vector<int64_t> h_part_offsets(n_parts + 1u, 0);
  std::vector<std::vector<uint64_t>> col_dst_pay(ncols, std::vector<uint64_t>(n_parts, 0u));
  std::vector<std::vector<uint64_t>> col_dst_null(ncols, std::vector<uint64_t>(n_parts, 0u));

  size_t total_out = 0u;
  for (size_t p = 0; p < n_parts; ++p) {
    h_part_offsets[p] = static_cast<int64_t>(total_out);
    if (h_part_len[p] == 0u) { continue; }
    size_t const lshf_base = total_out + kudo_hdr;
    size_t cur = static_cast<size_t>(align8(sizeof(LshfHeader) + ncols * sizeof(ShufColMeta)));
    for (uint32_t c = 0; c < ncols; ++c) {
      col_dst_pay[c][p] = lshf_base + cur;
      cur               = static_cast<size_t>(align8(cur + works[c].part_payload_sz[p]));
      if (works[c].has_nulls) {
        col_dst_null[c][p] = lshf_base + cur;
        cur                = static_cast<size_t>(align8(cur + works[c].part_null_sz[p]));
      }
    }
    if (include_kudo_header) {
      CUDF_EXPECTS(cur <= static_cast<size_t>(INT32_MAX),
                   "lshf::split_and_encode: single partition exceeds 2 GiB KudoTableHeader limit");
    }
    total_out += kudo_hdr + cur;
  }
  h_part_offsets[n_parts] = static_cast<int64_t>(total_out);

  auto d_data  = std::make_unique<rmm::device_buffer>(std::max<size_t>(total_out, 8u), stream, mr);
  auto* d_base = static_cast<uint8_t*>(d_data->data());
  rmm::device_uvector<int64_t> d_offs(n_parts + 1u, stream, mr);
  CUDF_CUDA_TRY(cudaMemcpyAsync(d_offs.data(),
                                h_part_offsets.data(),
                                (n_parts + 1u) * sizeof(int64_t),
                                cudaMemcpyDefault,
                                stream.get()));

  // Pack ALL headers into ONE H2D transfer + 1 scatter kernel
  size_t const hdr_stride = kudo_hdr + sizeof(LshfHeader) + ncols * sizeof(ShufColMeta);
  std::vector<uint8_t> h_hdrs(n_parts * hdr_stride, 0u);
  for (size_t p = 0; p < n_parts; ++p) {
    if (h_part_len[p] == 0u) { continue; }
    uint8_t* hp = h_hdrs.data() + p * hdr_stride;
    size_t const lshf_bytes =
      static_cast<size_t>(h_part_offsets[p + 1u] - h_part_offsets[p]) - kudo_hdr;
    if (include_kudo_header) {
      write_be32(hp + 0, kKudoMagic);
      write_be32(hp + 4, 0u);
      write_be32(hp + 8, h_part_len[p]);
      write_be32(hp + 12, 0u);
      write_be32(hp + 16, 0u);
      write_be32(hp + 20, static_cast<uint32_t>(lshf_bytes));
      write_be32(hp + 24, ncols);
    }
    LshfHeader const lh{kLshfMagic, h_part_len[p], ncols, kLshfVersion};
    std::memcpy(hp + kudo_hdr, &lh, sizeof(lh));
    size_t const lshf_base = static_cast<size_t>(h_part_offsets[p]) + kudo_hdr;
    for (uint32_t c = 0; c < ncols; ++c) {
      ColWork const& w = works[c];
      ShufColMeta m{};
      m.payload_offset = col_dst_pay[c][p] - lshf_base;
      m.payload_size   = w.part_payload_sz[p];
      m.null_offset    = w.has_nulls ? (col_dst_null[c][p] - lshf_base) : 0ULL;
      m.null_size      = w.part_null_sz[p];
      m.null_count     = 0u;
      if (w.enc == ShufEnc::DICT_BITPACK) {
        m.extra = w.dict_size;
      } else if (w.enc == ShufEnc::FLOAT_ALP) {
        m.extra = w.alp_exp;
      } else if (w.enc == ShufEnc::RAW_STRING) {
        m.extra = static_cast<uint32_t>(w.h_str_part_chars[p]);
      } else if (w.enc == ShufEnc::NVCOMP_LZ4 || w.enc == ShufEnc::STRING_LZ4) {
        m.extra = static_cast<uint32_t>(w.h_lz4_comp_szs[p]);
      } else {
        m.extra = 0u;
      }
      if (w.enc == ShufEnc::NVCOMP_LZ4 && w.h_lz4_comp_szs[p] == 0u) {
        m.encoding = static_cast<uint8_t>(ShufEnc::RAW_FIXED);
      } else if (w.enc == ShufEnc::STRING_LZ4 && w.h_lz4_comp_szs[p] == 0u) {
        m.encoding = static_cast<uint8_t>(ShufEnc::RAW_STRING);
        m.extra    = static_cast<uint32_t>(w.h_str_part_chars[p]);
      } else {
        m.encoding = static_cast<uint8_t>(w.enc);
      }
      m.has_nulls = w.has_nulls ? 1u : 0u;
      m.scale     = w.scale;
      m.type_id   = static_cast<uint8_t>(w.wire_tid);
      std::memcpy(hp + kudo_hdr + sizeof(lh) + c * sizeof(ShufColMeta), &m, sizeof(m));
    }
  }
  rmm::device_buffer d_hdrs(h_hdrs.size(), stream, temp_mr);
  if (!h_hdrs.empty()) {
    CUDF_CUDA_TRY(cudaMemcpyAsync(
      d_hdrs.data(), h_hdrs.data(), h_hdrs.size(), cudaMemcpyDefault, stream.get()));
    scatter_headers_kernel<<<static_cast<uint32_t>(n_parts), 64, 0, stream.get()>>>(
      static_cast<uint8_t const*>(d_hdrs.data()),
      d_base,
      d_offs.data(),
      d_part_len,
      hdr_stride,
      static_cast<uint32_t>(n_parts));
  }

  // Batch ALL destination/aux offset arrays into ONE host vector -> ONE H2D transfer!
  // Slot layout: [0..ncols) = pay_dst, [ncols..2*ncols) = null_dst, plus dict code_dst & lz4
  // arrays.
  std::vector<uint64_t> h_offset_slab;
  size_t const pay_slab_base  = 0u;
  size_t const null_slab_base = static_cast<size_t>(ncols) * n_parts;
  h_offset_slab.resize(2u * static_cast<size_t>(ncols) * n_parts, 0u);
  std::vector<size_t> dict_code_slab_off(ncols, 0u);
  std::vector<size_t> lz4_src_slab_off(ncols, 0u);
  std::vector<size_t> lz4_sz_slab_off(ncols, 0u);

  for (uint32_t c = 0; c < ncols; ++c) {
    std::memcpy(h_offset_slab.data() + pay_slab_base + static_cast<size_t>(c) * n_parts,
                col_dst_pay[c].data(),
                n_parts * sizeof(uint64_t));
    if (works[c].has_nulls) {
      std::memcpy(h_offset_slab.data() + null_slab_base + static_cast<size_t>(c) * n_parts,
                  col_dst_null[c].data(),
                  n_parts * sizeof(uint64_t));
    }
    if (works[c].enc == ShufEnc::DICT_BITPACK) {
      dict_code_slab_off[c] = h_offset_slab.size();
      size_t const dblob_sz = works[c].h_dict_blob.size();
      for (size_t p = 0; p < n_parts; ++p) {
        h_offset_slab.push_back((h_part_len[p] > 0u) ? (col_dst_pay[c][p] + dblob_sz) : 0ULL);
      }
    } else if (works[c].enc == ShufEnc::NVCOMP_LZ4 || works[c].enc == ShufEnc::STRING_LZ4) {
      lz4_src_slab_off[c] = h_offset_slab.size();
      h_offset_slab.insert(
        h_offset_slab.end(), works[c].h_lz4_src_offs.begin(), works[c].h_lz4_src_offs.end());
      lz4_sz_slab_off[c] = h_offset_slab.size();
      h_offset_slab.insert(
        h_offset_slab.end(), works[c].h_lz4_comp_szs.begin(), works[c].h_lz4_comp_szs.end());
    }
  }
  rmm::device_uvector<uint64_t> d_offset_slab(h_offset_slab.size(), stream, temp_mr);
  if (!h_offset_slab.empty()) {
    CUDF_CUDA_TRY(cudaMemcpyAsync(d_offset_slab.data(),
                                  h_offset_slab.data(),
                                  h_offset_slab.size() * sizeof(uint64_t),
                                  cudaMemcpyDefault,
                                  stream.get()));
  }

  // Batch ALL dict blobs into ONE device buffer -> ONE H2D transfer!
  std::vector<uint8_t> h_dict_slab;
  std::vector<size_t> dict_blob_off(ncols, 0u);
  for (uint32_t c = 0; c < ncols; ++c) {
    if (works[c].enc == ShufEnc::DICT_BITPACK) {
      dict_blob_off[c] = h_dict_slab.size();
      h_dict_slab.insert(
        h_dict_slab.end(), works[c].h_dict_blob.begin(), works[c].h_dict_blob.end());
    }
  }
  rmm::device_buffer d_dict_slab(h_dict_slab.size(), stream, temp_mr);
  if (!h_dict_slab.empty()) {
    CUDF_CUDA_TRY(cudaMemcpyAsync(
      d_dict_slab.data(), h_dict_slab.data(), h_dict_slab.size(), cudaMemcpyDefault, stream.get()));
  }

  auto launch_pack_direct =
    [&]<typename T>(
      ColWork const& w, T const* d_in, cudf::column_view const& cv, uint64_t const* d_dst_offs) {
      if (total_blks == 0u) { return; }
      cudf::bitmask_type const* nmask = w.has_nulls ? cv.null_mask() : nullptr;
      pack_for256_direct_kernel<T><<<total_blks, 256, 0, stream.get()>>>(d_in,
                                                                         nmask,
                                                                         cv.offset(),
                                                                         d_blk_row_start,
                                                                         d_blk_row_len,
                                                                         d_blk_part,
                                                                         d_part_blk_start,
                                                                         d_part_nblks,
                                                                         w.d_mins.data(),
                                                                         w.d_bws.data(),
                                                                         w.d_word_offs.data(),
                                                                         d_dst_offs,
                                                                         d_base);
    };

  uint32_t const y_sc = (n_parts < 64u) ? 256u : 1u;
  dim3 const sc_grid(static_cast<uint32_t>(n_parts), y_sc);

  for (uint32_t c = 0; c < ncols; ++c) {
    ColWork const& w   = works[c];
    auto const orig_cv = table.column(static_cast<cudf::size_type>(c));
    auto const str_cv  = w.decoded_str_col ? w.decoded_str_col->view() : orig_cv;
    uint64_t const* d_col_dst =
      d_offset_slab.data() + pay_slab_base + static_cast<size_t>(c) * n_parts;

    if (w.enc == ShufEnc::FOR_BITPACK) {
      if (is_for_i64_type(w.orig_tid)) {
        launch_pack_direct.template operator()<int64_t>(
          w, static_cast<int64_t const*>(orig_cv.head()) + orig_cv.offset(), orig_cv, d_col_dst);
      } else if (is_for_i32_type(w.orig_tid)) {
        launch_pack_direct.template operator()<int32_t>(
          w, static_cast<int32_t const*>(orig_cv.head()) + orig_cv.offset(), orig_cv, d_col_dst);
      } else if (w.orig_tid == cudf::type_id::UINT32) {
        launch_pack_direct.template operator()<uint32_t>(
          w, static_cast<uint32_t const*>(orig_cv.head()) + orig_cv.offset(), orig_cv, d_col_dst);
      } else if (w.orig_tid == cudf::type_id::INT16) {
        launch_pack_direct.template operator()<int16_t>(
          w, static_cast<int16_t const*>(orig_cv.head()) + orig_cv.offset(), orig_cv, d_col_dst);
      } else if (w.orig_tid == cudf::type_id::UINT16) {
        launch_pack_direct.template operator()<uint16_t>(
          w, static_cast<uint16_t const*>(orig_cv.head()) + orig_cv.offset(), orig_cv, d_col_dst);
      } else if (w.orig_tid == cudf::type_id::UINT8) {
        launch_pack_direct.template operator()<uint8_t>(
          w, static_cast<uint8_t const*>(orig_cv.head()) + orig_cv.offset(), orig_cv, d_col_dst);
      } else {
        launch_pack_direct.template operator()<int8_t>(
          w, static_cast<int8_t const*>(orig_cv.head()) + orig_cv.offset(), orig_cv, d_col_dst);
      }
    } else if (w.enc == ShufEnc::FLOAT_ALP) {
      launch_pack_direct.template operator()<int64_t>(w, w.d_alp_q.data(), orig_cv, d_col_dst);
    } else if (w.enc == ShufEnc::DICT_BITPACK) {
      auto const* d_blob = static_cast<uint8_t const*>(d_dict_slab.data()) + dict_blob_off[c];
      scatter_dict_blob_kernel<<<sc_grid, 256, 0, stream.get()>>>(d_blob,
                                                                  w.h_dict_blob.size(),
                                                                  d_base,
                                                                  d_col_dst,
                                                                  d_part_len,
                                                                  static_cast<uint32_t>(n_parts));
      cudf::dictionary_column_view const dcv(w.dict_col ? w.dict_col->view() : orig_cv);
      uint64_t const* d_code_dst = d_offset_slab.data() + dict_code_slab_off[c];
      launch_pack_direct.template operator()<int32_t>(
        w, dcv.indices().data<int32_t>() + dcv.offset(), orig_cv, d_code_dst);
    } else if (w.enc == ShufEnc::NVCOMP_LZ4) {
      scatter_lz4_slices_kernel<<<sc_grid, 256, 0, stream.get()>>>(
        static_cast<uint8_t const*>(d_all_lz4_comp.data()),
        static_cast<uint8_t const*>(orig_cv.head()) +
          static_cast<size_t>(orig_cv.offset()) * w.elem_size,
        d_base,
        d_col_dst,
        d_offset_slab.data() + lz4_src_slab_off[c],
        d_offset_slab.data() + lz4_sz_slab_off[c],
        d_part_start,
        d_part_len,
        w.elem_size,
        static_cast<uint32_t>(n_parts));
    } else if (w.enc == ShufEnc::RAW_FIXED) {
      scatter_raw_fixed_kernel<<<sc_grid, 256, 0, stream.get()>>>(
        static_cast<uint8_t const*>(orig_cv.head()) +
          static_cast<size_t>(orig_cv.offset()) * w.elem_size,
        d_base,
        d_col_dst,
        d_part_start,
        d_part_len,
        w.elem_size,
        static_cast<uint32_t>(n_parts));
    } else if (w.enc == ShufEnc::STRING_LZ4) {
      cudf::strings_column_view const scv(str_cv);
      scatter_string_lz4_kernel<<<sc_grid, 256, 0, stream.get()>>>(
        scv.offsets().data<int32_t>(),
        static_cast<uint8_t const*>(d_all_lz4_comp.data()),
        scv.chars_begin(stream),
        static_cast<uint32_t>(str_cv.offset()),
        d_base,
        d_col_dst,
        d_offset_slab.data() + lz4_src_slab_off[c],
        d_offset_slab.data() + lz4_sz_slab_off[c],
        d_part_start,
        d_part_len,
        static_cast<uint32_t>(n_parts));
    } else if (w.enc == ShufEnc::RAW_STRING) {
      cudf::strings_column_view const scv(str_cv);
      scatter_raw_string_kernel<<<sc_grid, 256, 0, stream.get()>>>(
        scv.offsets().data<int32_t>(),
        scv.chars_begin(stream),
        static_cast<uint32_t>(str_cv.offset()),
        d_base,
        d_col_dst,
        d_part_start,
        d_part_len,
        static_cast<uint32_t>(n_parts));
    }

    if (w.has_nulls) {
      uint64_t const* d_null_dst =
        d_offset_slab.data() + null_slab_base + static_cast<size_t>(c) * n_parts;
      scatter_bitmask_kernel<<<sc_grid, 256, 0, stream.get()>>>(
        orig_cv.null_mask(),
        static_cast<uint32_t>(orig_cv.offset()),
        d_base,
        d_null_dst,
        d_part_start,
        d_part_len,
        static_cast<uint32_t>(n_parts));
    }
  }

  stream.sync();
  return {std::move(d_data), std::move(d_offs)};
}

// ============================================================================
// Read Side: Shared-Buffer Coalescing Decoder (1-2 syncs, 0 cudf::null_count!)
// ============================================================================

namespace {

lshf_assemble_result build_empty_result(std::vector<cudf::data_type> const& col_types,
                                        cuda::stream_ref stream,
                                        rmm::device_async_resource_ref mr)
{
  lshf_assemble_result res(rmm::device_buffer(0u, stream, mr));
  res.column_views.reserve(col_types.size());
  for (auto const& dt : col_types) {
    res.column_views.push_back(std::make_unique<cudf::column_view>(dt, 0, nullptr, nullptr, 0));
  }
  return res;
}

lshf_assemble_result assemble_and_decode_impl(uint8_t const* h_data,
                                              uint8_t const* h_hdrs,
                                              size_t hdr_stride,
                                              uint8_t const* d_data,
                                              size_t total_data_len,
                                              int64_t const* h_offsets,
                                              size_t num_tables,
                                              std::vector<cudf::data_type> const& col_types,
                                              cuda::stream_ref stream,
                                              rmm::device_async_resource_ref mr)
{
  uint32_t const ncols = static_cast<uint32_t>(col_types.size());
  if (ncols == 0u || num_tables == 0u) { return build_empty_result(col_types, stream, mr); }

  size_t const min_hdr_sz = sizeof(LshfHeader) + static_cast<size_t>(ncols) * sizeof(ShufColMeta);
  std::vector<std::vector<DecodeSliceTask>> col_tasks(ncols);
  std::vector<uint8_t> col_any_nulls(ncols, 0u);
  uint64_t total_rows_u64 = 0ULL;

  for (size_t t = 0; t < num_tables; ++t) {
    CUDF_EXPECTS(h_offsets[t] >= 0 && h_offsets[t + 1] >= h_offsets[t],
                 "lshf::assemble_and_decode: invalid frame offsets");
    size_t const frame_off = static_cast<size_t>(h_offsets[t]);
    size_t const plen      = static_cast<size_t>(h_offsets[t + 1] - h_offsets[t]);
    CUDF_EXPECTS(frame_off + plen <= total_data_len,
                 "lshf::assemble_and_decode: frame offset exceeds buffer length");
    if (plen == 0u) { continue; }
    CUDF_EXPECTS(plen >= min_hdr_sz, "lshf::assemble_and_decode: truncated LSHF frame header");
    CUDF_EXPECTS((frame_off & 7u) == 0u, "lshf::assemble_and_decode: unaligned LSHF frame offset");

    uint8_t const* h_lshf = (h_data != nullptr) ? (h_data + frame_off) : (h_hdrs + t * hdr_stride);
    LshfHeader lh{};
    std::memcpy(&lh, h_lshf, sizeof(lh));
    CUDF_EXPECTS(lh.magic == kLshfMagic, "lshf::assemble_and_decode: bad LSHF magic");
    CUDF_EXPECTS(lh.version == kLshfVersion, "lshf::assemble_and_decode: unsupported LSHF version");
    CUDF_EXPECTS(lh.num_cols == ncols, "lshf::assemble_and_decode: column count mismatch");
    if (lh.num_rows == 0u) { continue; }
    CUDF_EXPECTS(total_rows_u64 + lh.num_rows <= static_cast<uint64_t>(INT32_MAX),
                 "lshf::assemble_and_decode: coalesced row count exceeds INT32_MAX");

    auto const* metas = reinterpret_cast<ShufColMeta const*>(h_lshf + sizeof(lh));
    for (uint32_t c = 0; c < ncols; ++c) {
      ShufColMeta const& m = metas[c];
      CUDF_EXPECTS(m.payload_offset <= plen && m.payload_size <= plen - m.payload_offset,
                   "lshf::assemble_and_decode: column payload out of frame bounds");
      if (m.has_nulls) {
        CUDF_EXPECTS(m.null_offset <= plen && m.null_size <= plen - m.null_offset,
                     "lshf::assemble_and_decode: column null mask out of frame bounds");
      }
      DecodeSliceTask tk{};
      tk.payload_off = static_cast<uint64_t>(frame_off) + m.payload_offset;
      tk.null_off    = m.has_nulls ? (static_cast<uint64_t>(frame_off) + m.null_offset) : 0ULL;
      tk.out_row_off = static_cast<uint32_t>(total_rows_u64);
      tk.num_rows    = lh.num_rows;
      tk.extra       = m.extra;
      tk.encoding    = m.encoding;
      tk.has_nulls   = m.has_nulls;
      if (m.has_nulls) { col_any_nulls[c] = 1u; }
      col_tasks[c].push_back(tk);
    }
    total_rows_u64 += lh.num_rows;
  }

  uint32_t const total_rows = static_cast<uint32_t>(total_rows_u64);
  if (total_rows == 0u) { return build_empty_result(col_types, stream, mr); }

  auto temp_mr = cudf::get_current_device_resource_ref();

  // Upload ALL DecodeSliceTask entries across all columns in ONE H2D transfer!
  std::vector<DecodeSliceTask> h_all_tasks;
  std::vector<size_t> col_task_off(ncols, 0u);
  for (uint32_t c = 0; c < ncols; ++c) {
    col_task_off[c] = h_all_tasks.size();
    h_all_tasks.insert(h_all_tasks.end(), col_tasks[c].begin(), col_tasks[c].end());
  }
  rmm::device_uvector<DecodeSliceTask> d_all_tasks(h_all_tasks.size(), stream, temp_mr);
  CUDF_CUDA_TRY(cudaMemcpyAsync(d_all_tasks.data(),
                                h_all_tasks.data(),
                                h_all_tasks.size() * sizeof(DecodeSliceTask),
                                cudaMemcpyDefault,
                                stream.get()));

  // ==========================================================================
  // PASS 1 (only if table has STRING columns): compute all string offsets &
  // STRING_LZ4 metadata in ONE shared stream.sync()!
  // ==========================================================================
  struct StrPassInfo {
    uint32_t col;
    uint32_t ntk;
    bool any_lz4;
    size_t offs_elem_base;
    size_t meta_base;
  };
  std::vector<StrPassInfo> str_infos;
  std::vector<int32_t> col_to_str_idx(ncols, -1);
  size_t total_str_offs_elems = 0u;
  size_t total_str_lz4_meta   = 0u;
  for (uint32_t c = 0; c < ncols; ++c) {
    if (col_types[c].id() == cudf::type_id::STRING) {
      bool any_lz4 = false;
      for (auto const& tk : col_tasks[c]) {
        if (tk.encoding == static_cast<uint8_t>(ShufEnc::STRING_LZ4)) {
          any_lz4 = true;
          break;
        }
      }
      uint32_t const ntk = static_cast<uint32_t>(col_tasks[c].size());
      col_to_str_idx[c]  = static_cast<int32_t>(str_infos.size());
      str_infos.push_back(
        {c, ntk, any_lz4, total_str_offs_elems, any_lz4 ? total_str_lz4_meta : 0u});
      total_str_offs_elems += static_cast<size_t>(total_rows + 1u);
      if (any_lz4) { total_str_lz4_meta += ntk; }
    }
  }

  rmm::device_uvector<int32_t> d_str_offs_tmp(total_str_offs_elems, stream, temp_mr);
  rmm::device_uvector<unsigned long long> d_str_tot_ch64(str_infos.size(), stream, temp_mr);
  std::vector<unsigned long long> h_str_tot_ch64(str_infos.size(), 0ULL);
  bool const need_uncomp_d2h = (h_data == nullptr);
  rmm::device_uvector<int32_t> d_str_lz4_dst_ch(total_str_lz4_meta, stream, temp_mr);
  rmm::device_uvector<int32_t> d_str_lz4_uncomp_ch(
    need_uncomp_d2h ? total_str_lz4_meta : 0u, stream, temp_mr);
  std::vector<int32_t> h_str_lz4_dst_ch(total_str_lz4_meta, 0);
  std::vector<int32_t> h_str_lz4_uncomp_ch(need_uncomp_d2h ? total_str_lz4_meta : 0u, 0);

  if (!str_infos.empty()) {
    CUDF_CUDA_TRY(cudaMemsetAsync(
      d_str_tot_ch64.data(), 0, str_infos.size() * sizeof(unsigned long long), stream.get()));
    for (size_t s = 0; s < str_infos.size(); ++s) {
      auto const& si              = str_infos[s];
      int32_t* d_oo               = d_str_offs_tmp.data() + si.offs_elem_base;
      DecodeSliceTask const* d_tk = d_all_tasks.data() + col_task_off[si.col];
      uint32_t const y_tiles      = (si.ntk < 64u) ? 256u : 1u;
      batched_decode_str_lens_kernel<<<dim3(si.ntk, y_tiles), 256, 0, stream.get()>>>(
        d_data, d_tk, si.ntk, d_oo, total_rows, d_str_tot_ch64.data() + s);
      thrust::exclusive_scan(
        rmm::exec_policy_nosync(stream, temp_mr), d_oo, d_oo + total_rows + 1u, d_oo);
      if (si.any_lz4) {
        uint32_t const g_sl = (si.ntk + 255u) / 256u;
        gather_slice_str_lz4_meta_kernel<<<g_sl, 256, 0, stream.get()>>>(
          d_oo,
          d_data,
          d_tk,
          si.ntk,
          need_uncomp_d2h,
          d_str_lz4_dst_ch.data() + si.meta_base,
          need_uncomp_d2h ? (d_str_lz4_uncomp_ch.data() + si.meta_base) : nullptr);
      }
    }
    CUDF_CUDA_TRY(cudaMemcpyAsync(h_str_tot_ch64.data(),
                                  d_str_tot_ch64.data(),
                                  str_infos.size() * sizeof(unsigned long long),
                                  cudaMemcpyDefault,
                                  stream.get()));
    if (total_str_lz4_meta > 0u) {
      CUDF_CUDA_TRY(cudaMemcpyAsync(h_str_lz4_dst_ch.data(),
                                    d_str_lz4_dst_ch.data(),
                                    total_str_lz4_meta * sizeof(int32_t),
                                    cudaMemcpyDefault,
                                    stream.get()));
      if (need_uncomp_d2h) {
        CUDF_CUDA_TRY(cudaMemcpyAsync(h_str_lz4_uncomp_ch.data(),
                                      d_str_lz4_uncomp_ch.data(),
                                      total_str_lz4_meta * sizeof(int32_t),
                                      cudaMemcpyDefault,
                                      stream.get()));
      }
    }
    stream.sync();

    for (size_t s = 0; s < str_infos.size(); ++s) {
      CUDF_EXPECTS(h_str_tot_ch64[s] <= static_cast<unsigned long long>(INT32_MAX),
                   "lshf::assemble_and_decode: decoded string column exceeds 2 GiB INT32 limit");
    }
  }

  // ==========================================================================
  // PASS 2: Allocate ONE shared output buffer, launch ALL decode kernels +
  // ONE combined nvCOMP LZ4 decompress -> Final sync + status check!
  // ==========================================================================
  size_t const mask_bytes =
    align64(cudf::bitmask_allocation_size_bytes(static_cast<cudf::size_type>(total_rows)));
  std::vector<size_t> col_val_off(ncols, 0u);
  std::vector<size_t> col_offs_off(ncols, 0u);
  std::vector<size_t> col_data_off(ncols, 0u);
  size_t shared_cur = 0u;

  for (uint32_t c = 0; c < ncols; ++c) {
    if (col_any_nulls[c]) {
      col_val_off[c] = shared_cur;
      shared_cur += mask_bytes;
    }
    if (col_types[c].id() == cudf::type_id::STRING) {
      int32_t const sidx = col_to_str_idx[c];
      col_offs_off[c]    = shared_cur;
      shared_cur += align64(static_cast<size_t>(total_rows + 1u) * sizeof(int32_t));
      col_data_off[c] = shared_cur;
      shared_cur += align64(static_cast<size_t>(h_str_tot_ch64[static_cast<size_t>(sidx)]));
    } else {
      col_data_off[c] = shared_cur;
      shared_cur += align64(static_cast<size_t>(total_rows) * cudf::size_of(col_types[c]));
    }
  }

  rmm::device_buffer shared_buf(std::max<size_t>(shared_cur, kSharedBufAlign), stream, mr);
  auto* const sb_base = static_cast<uint8_t*>(shared_buf.data());

  // Launch ALL nullable columns' fused validity+null_count kernels
  rmm::device_uvector<uint32_t> d_col_null_counts(ncols, stream, temp_mr);
  std::vector<uint32_t> h_col_null_counts(ncols, 0u);
  bool any_nullable_col = false;
  for (uint32_t c = 0; c < ncols; ++c) {
    if (col_any_nulls[c]) {
      any_nullable_col = true;
      break;
    }
  }
  if (any_nullable_col) {
    CUDF_CUDA_TRY(
      cudaMemsetAsync(d_col_null_counts.data(), 0, ncols * sizeof(uint32_t), stream.get()));
    uint32_t const nwords = (total_rows + 31u) >> 5;
    uint32_t const gw     = (nwords + 255u) / 256u;
    for (uint32_t c = 0; c < ncols; ++c) {
      if (!col_any_nulls[c]) { continue; }
      auto* d_mask = reinterpret_cast<cudf::bitmask_type*>(sb_base + col_val_off[c]);
      batched_decode_nulls_kernel<<<gw, 256, 0, stream.get()>>>(
        d_data,
        d_all_tasks.data() + col_task_off[c],
        static_cast<uint32_t>(col_tasks[c].size()),
        d_mask,
        total_rows,
        d_col_null_counts.data() + c);
    }
  }

  // Collect ALL LZ4 decompression jobs across BOTH STRING_LZ4 and NVCOMP_LZ4 columns into ONE call!
  std::vector<void const*> h_lz4_ip;
  std::vector<size_t> h_lz4_is;
  std::vector<void*> h_lz4_op;
  std::vector<size_t> h_lz4_os;
  size_t lz4_max_ub = 0u;
  size_t lz4_tot_ub = 0u;

  // Also collect non-LZ4 task subsets into one batched H2D vector when a column is mixed
  // LZ4/non-LZ4
  struct NonLz4Dispatch {
    uint32_t col;
    size_t task_off;
    uint32_t ntk;
  };
  std::vector<DecodeSliceTask> h_non_lz4_tasks;
  std::vector<NonLz4Dispatch> non_lz4_dispatches;

  for (uint32_t c = 0; c < ncols; ++c) {
    auto const tid = col_types[c].id();
    if (tid == cudf::type_id::STRING) {
      size_t const sidx = static_cast<size_t>(col_to_str_idx[c]);
      auto const& si    = str_infos[sidx];
      auto* d_dst_offs  = reinterpret_cast<int32_t*>(sb_base + col_offs_off[c]);
      CUDF_CUDA_TRY(cudaMemcpyAsync(d_dst_offs,
                                    d_str_offs_tmp.data() + si.offs_elem_base,
                                    static_cast<size_t>(total_rows + 1u) * sizeof(int32_t),
                                    cudaMemcpyDefault,
                                    stream.get()));
      if (h_str_tot_ch64[sidx] == 0ULL) { continue; }
      uint8_t* out_ch_u8 = sb_base + col_data_off[c];
      if (si.any_lz4) {
        size_t const start_non = h_non_lz4_tasks.size();
        for (size_t i = 0; i < si.ntk; ++i) {
          DecodeSliceTask const& tk = col_tasks[c][i];
          if (tk.encoding == static_cast<uint8_t>(ShufEnc::STRING_LZ4)) {
            int32_t uncomp_ch = 0;
            if (h_data != nullptr) {
              std::memcpy(
                &uncomp_ch,
                h_data + tk.payload_off + static_cast<size_t>(tk.num_rows) * sizeof(int32_t),
                sizeof(int32_t));
            } else {
              uncomp_ch = h_str_lz4_uncomp_ch[si.meta_base + i];
            }
            if (uncomp_ch > 0) {
              size_t const ub = static_cast<size_t>(uncomp_ch);
              h_lz4_ip.push_back(d_data + tk.payload_off +
                                 static_cast<size_t>(tk.num_rows + 1u) * sizeof(int32_t));
              h_lz4_is.push_back(tk.extra);
              h_lz4_op.push_back(out_ch_u8 + h_str_lz4_dst_ch[si.meta_base + i]);
              h_lz4_os.push_back(ub);
              lz4_max_ub = std::max(lz4_max_ub, ub);
              lz4_tot_ub += ub;
            }
          } else {
            h_non_lz4_tasks.push_back(tk);
          }
        }
        uint32_t const n_non = static_cast<uint32_t>(h_non_lz4_tasks.size() - start_non);
        if (n_non > 0u) { non_lz4_dispatches.push_back({c, start_non, n_non}); }
      } else {
        uint32_t const y_tiles = (si.ntk < 64u) ? 256u : 1u;
        batched_decode_str_copy_kernel<<<dim3(si.ntk, y_tiles), 256, 0, stream.get()>>>(
          d_data,
          d_all_tasks.data() + col_task_off[c],
          si.ntk,
          d_dst_offs,
          reinterpret_cast<char*>(out_ch_u8));
      }
    } else {
      size_t const esz  = cudf::size_of(col_types[c]);
      uint8_t* col_base = sb_base + col_data_off[c];
      bool any_lz4      = false;
      for (auto const& tk : col_tasks[c]) {
        if (tk.encoding == static_cast<uint8_t>(ShufEnc::NVCOMP_LZ4)) {
          any_lz4 = true;
          break;
        }
      }
      if (any_lz4) {
        size_t const start_non = h_non_lz4_tasks.size();
        for (auto const& tk : col_tasks[c]) {
          if (tk.encoding == static_cast<uint8_t>(ShufEnc::NVCOMP_LZ4)) {
            size_t const ub = static_cast<size_t>(tk.num_rows) * esz;
            h_lz4_ip.push_back(d_data + tk.payload_off);
            h_lz4_is.push_back(tk.extra);
            h_lz4_op.push_back(col_base + static_cast<size_t>(tk.out_row_off) * esz);
            h_lz4_os.push_back(ub);
            lz4_max_ub = std::max(lz4_max_ub, ub);
            lz4_tot_ub += ub;
          } else {
            h_non_lz4_tasks.push_back(tk);
          }
        }
        uint32_t const n_non = static_cast<uint32_t>(h_non_lz4_tasks.size() - start_non);
        if (n_non > 0u) { non_lz4_dispatches.push_back({c, start_non, n_non}); }
      } else {
        uint32_t const ntk          = static_cast<uint32_t>(col_tasks[c].size());
        uint32_t const y2           = (ntk < 64u) ? 256u : 1u;
        DecodeSliceTask const* d_tk = d_all_tasks.data() + col_task_off[c];
        if (tid == cudf::type_id::FLOAT64) {
          batched_decode_fixed_kernel<double><<<dim3(ntk, y2), 256, 0, stream.get()>>>(
            d_data, d_tk, ntk, reinterpret_cast<double*>(col_base));
        } else if (tid == cudf::type_id::FLOAT32) {
          batched_decode_fixed_kernel<float><<<dim3(ntk, y2), 256, 0, stream.get()>>>(
            d_data, d_tk, ntk, reinterpret_cast<float*>(col_base));
        } else if (esz == 16u) {
          batched_decode_raw16_kernel<<<dim3(ntk, y2), 256, 0, stream.get()>>>(
            d_data, d_tk, ntk, col_base);
        } else if (esz == 8u) {
          batched_decode_fixed_kernel<int64_t><<<dim3(ntk, y2), 256, 0, stream.get()>>>(
            d_data, d_tk, ntk, reinterpret_cast<int64_t*>(col_base));
        } else if (esz == 4u) {
          batched_decode_fixed_kernel<int32_t><<<dim3(ntk, y2), 256, 0, stream.get()>>>(
            d_data, d_tk, ntk, reinterpret_cast<int32_t*>(col_base));
        } else if (esz == 2u) {
          batched_decode_fixed_kernel<int16_t><<<dim3(ntk, y2), 256, 0, stream.get()>>>(
            d_data, d_tk, ntk, reinterpret_cast<int16_t*>(col_base));
        } else {
          batched_decode_fixed_kernel<int8_t><<<dim3(ntk, y2), 256, 0, stream.get()>>>(
            d_data, d_tk, ntk, reinterpret_cast<int8_t*>(col_base));
        }
      }
    }
  }

  // Dispatch any non-LZ4 slices from mixed columns via ONE single H2D upload
  rmm::device_uvector<DecodeSliceTask> d_non_lz4_tasks(h_non_lz4_tasks.size(), stream, temp_mr);
  if (!h_non_lz4_tasks.empty()) {
    CUDF_CUDA_TRY(cudaMemcpyAsync(d_non_lz4_tasks.data(),
                                  h_non_lz4_tasks.data(),
                                  h_non_lz4_tasks.size() * sizeof(DecodeSliceTask),
                                  cudaMemcpyDefault,
                                  stream.get()));
    for (auto const& disp : non_lz4_dispatches) {
      uint32_t const c            = disp.col;
      auto const tid              = col_types[c].id();
      uint32_t const n2           = disp.ntk;
      uint32_t const y2           = (n2 < 64u) ? 256u : 1u;
      DecodeSliceTask const* d_tk = d_non_lz4_tasks.data() + disp.task_off;
      uint8_t* col_base           = sb_base + col_data_off[c];
      if (tid == cudf::type_id::STRING) {
        auto const* d_dst_offs = reinterpret_cast<int32_t const*>(sb_base + col_offs_off[c]);
        batched_decode_str_copy_kernel<<<dim3(n2, y2), 256, 0, stream.get()>>>(
          d_data, d_tk, n2, d_dst_offs, reinterpret_cast<char*>(col_base));
      } else {
        size_t const esz = cudf::size_of(col_types[c]);
        if (tid == cudf::type_id::FLOAT64) {
          batched_decode_fixed_kernel<double><<<dim3(n2, y2), 256, 0, stream.get()>>>(
            d_data, d_tk, n2, reinterpret_cast<double*>(col_base));
        } else if (tid == cudf::type_id::FLOAT32) {
          batched_decode_fixed_kernel<float><<<dim3(n2, y2), 256, 0, stream.get()>>>(
            d_data, d_tk, n2, reinterpret_cast<float*>(col_base));
        } else if (esz == 16u) {
          batched_decode_raw16_kernel<<<dim3(n2, y2), 256, 0, stream.get()>>>(
            d_data, d_tk, n2, col_base);
        } else if (esz == 8u) {
          batched_decode_fixed_kernel<int64_t><<<dim3(n2, y2), 256, 0, stream.get()>>>(
            d_data, d_tk, n2, reinterpret_cast<int64_t*>(col_base));
        } else if (esz == 4u) {
          batched_decode_fixed_kernel<int32_t><<<dim3(n2, y2), 256, 0, stream.get()>>>(
            d_data, d_tk, n2, reinterpret_cast<int32_t*>(col_base));
        } else if (esz == 2u) {
          batched_decode_fixed_kernel<int16_t><<<dim3(n2, y2), 256, 0, stream.get()>>>(
            d_data, d_tk, n2, reinterpret_cast<int16_t*>(col_base));
        } else {
          batched_decode_fixed_kernel<int8_t><<<dim3(n2, y2), 256, 0, stream.get()>>>(
            d_data, d_tk, n2, reinterpret_cast<int8_t*>(col_base));
        }
      }
    }
  }

  // Launch ONE combined nvCOMP LZ4 decompress across ALL columns!
  size_t const lz4_bn = h_lz4_ip.size();
  rmm::device_uvector<void const*> d_dec_ip(lz4_bn, stream, temp_mr);
  rmm::device_uvector<size_t> d_dec_is(lz4_bn, stream, temp_mr);
  rmm::device_uvector<void*> d_dec_op(lz4_bn, stream, temp_mr);
  rmm::device_uvector<size_t> d_dec_os(lz4_bn, stream, temp_mr);
  rmm::device_uvector<size_t> d_dec_act(lz4_bn, stream, temp_mr);
  rmm::device_uvector<nvcompStatus_t> d_dec_st(lz4_bn, stream, temp_mr);
  rmm::device_buffer d_dec_tmp(0u, stream, temp_mr);
  std::vector<size_t> h_dec_act(lz4_bn, 0u);
  std::vector<nvcompStatus_t> h_dec_st(lz4_bn, nvcompSuccess);

  if (lz4_bn > 0u) {
    nvcompBatchedLZ4DecompressOpts_t const dopts = nvcompBatchedLZ4DecompressDefaultOpts;
    size_t temp_b                                = 0u;
    CUDF_EXPECTS(nvcompBatchedLZ4DecompressGetTempSize(
                   lz4_bn, lz4_max_ub, dopts, &temp_b, lz4_tot_ub, stream.get()) == nvcompSuccess,
                 "lshf::assemble_and_decode: nvCOMP LZ4 decompress GetTempSize failed");
    d_dec_tmp = rmm::device_buffer(std::max<size_t>(temp_b, 64u), stream, temp_mr);
    CUDF_CUDA_TRY(cudaMemcpyAsync(
      d_dec_ip.data(), h_lz4_ip.data(), lz4_bn * sizeof(void*), cudaMemcpyDefault, stream.get()));
    CUDF_CUDA_TRY(cudaMemcpyAsync(
      d_dec_is.data(), h_lz4_is.data(), lz4_bn * sizeof(size_t), cudaMemcpyDefault, stream.get()));
    CUDF_CUDA_TRY(cudaMemcpyAsync(
      d_dec_op.data(), h_lz4_op.data(), lz4_bn * sizeof(void*), cudaMemcpyDefault, stream.get()));
    CUDF_CUDA_TRY(cudaMemcpyAsync(
      d_dec_os.data(), h_lz4_os.data(), lz4_bn * sizeof(size_t), cudaMemcpyDefault, stream.get()));
    CUDF_EXPECTS(nvcompBatchedLZ4DecompressAsync(d_dec_ip.data(),
                                                 d_dec_is.data(),
                                                 d_dec_os.data(),
                                                 d_dec_act.data(),
                                                 lz4_bn,
                                                 d_dec_tmp.data(),
                                                 temp_b,
                                                 d_dec_op.data(),
                                                 dopts,
                                                 d_dec_st.data(),
                                                 stream.get()) == nvcompSuccess,
                 "lshf::assemble_and_decode: nvCOMP LZ4 decompress launch failed");
    CUDF_CUDA_TRY(cudaMemcpyAsync(h_dec_act.data(),
                                  d_dec_act.data(),
                                  lz4_bn * sizeof(size_t),
                                  cudaMemcpyDefault,
                                  stream.get()));
    CUDF_CUDA_TRY(cudaMemcpyAsync(h_dec_st.data(),
                                  d_dec_st.data(),
                                  lz4_bn * sizeof(nvcompStatus_t),
                                  cudaMemcpyDefault,
                                  stream.get()));
  }

  if (any_nullable_col) {
    CUDF_CUDA_TRY(cudaMemcpyAsync(h_col_null_counts.data(),
                                  d_col_null_counts.data(),
                                  ncols * sizeof(uint32_t),
                                  cudaMemcpyDefault,
                                  stream.get()));
  }

  // Final sync for all decode work, null counts, and LZ4 status verification!
  stream.sync();

  for (size_t i = 0; i < lz4_bn; ++i) {
    CUDF_EXPECTS(h_dec_st[i] == nvcompSuccess,
                 "lshf::assemble_and_decode: nvCOMP LZ4 decompression reported chunk error");
    CUDF_EXPECTS(h_dec_act[i] == h_lz4_os[i],
                 "lshf::assemble_and_decode: nvCOMP LZ4 decompressed size mismatch");
  }

  lshf_assemble_result result(std::move(shared_buf));
  result.column_views.reserve(ncols);
  auto const* const_sb = static_cast<uint8_t const*>(result.shared_buffer.data());

  for (uint32_t c = 0; c < ncols; ++c) {
    auto const dtype         = col_types[c];
    cudf::size_type const nc = static_cast<cudf::size_type>(h_col_null_counts[c]);
    auto const* const nmask =
      (nc > 0) ? reinterpret_cast<cudf::bitmask_type const*>(const_sb + col_val_off[c]) : nullptr;
    if (dtype.id() == cudf::type_id::STRING) {
      size_t const sidx = static_cast<size_t>(col_to_str_idx[c]);
      std::vector<cudf::column_view> children;
      children.emplace_back(cudf::data_type{cudf::type_id::INT32},
                            static_cast<cudf::size_type>(total_rows + 1u),
                            const_sb + col_offs_off[c],
                            nullptr,
                            0);
      void const* chars_ptr =
        (h_str_tot_ch64[sidx] > 0ULL) ? (const_sb + col_data_off[c]) : nullptr;
      result.column_views.push_back(std::make_unique<cudf::column_view>(
        dtype, static_cast<cudf::size_type>(total_rows), chars_ptr, nmask, nc, 0, children));
    } else {
      result.column_views.push_back(std::make_unique<cudf::column_view>(
        dtype, static_cast<cudf::size_type>(total_rows), const_sb + col_data_off[c], nmask, nc));
    }
  }

  return result;
}

}  // namespace

lshf_assemble_result assemble_and_decode_from_device(uint8_t const* h_data,
                                                     uint8_t const* d_data,
                                                     size_t total_data_len,
                                                     int64_t const* host_offsets,
                                                     size_t num_tables,
                                                     std::vector<cudf::data_type> const& dtypes,
                                                     cuda::stream_ref stream,
                                                     rmm::device_async_resource_ref mr)
{
  SRJ_FUNC_RANGE();
  return assemble_and_decode_impl(
    h_data, nullptr, 0u, d_data, total_data_len, host_offsets, num_tables, dtypes, stream, mr);
}

lshf_assemble_result decode_device_buffers(std::vector<uint8_t const*> const& d_bufs,
                                           std::vector<size_t> const& d_lens,
                                           std::vector<cudf::data_type> const& dtypes,
                                           cuda::stream_ref stream,
                                           rmm::device_async_resource_ref mr)
{
  SRJ_FUNC_RANGE();
  CUDF_EXPECTS(d_bufs.size() == d_lens.size(), "lshf::decode_device_buffers: size mismatch");
  size_t const nbuf       = d_bufs.size();
  size_t const ncols      = dtypes.size();
  size_t const hdr_stride = sizeof(LshfHeader) + ncols * sizeof(ShufColMeta);

  if (nbuf == 0u || ncols == 0u) { return build_empty_result(dtypes, stream, mr); }

  // Align every staged buffer offset to 8 bytes so aligned loads in decode kernels are always safe.
  std::vector<int64_t> h_offs(nbuf + 1u, 0);
  size_t total_nonempty = 0u;
  for (size_t i = 0; i < nbuf; ++i) {
    h_offs[i] = static_cast<int64_t>(total_nonempty);
    total_nonempty += static_cast<size_t>(align8(d_lens[i]));
  }
  h_offs[nbuf] = static_cast<int64_t>(total_nonempty);
  if (total_nonempty == 0u) { return build_empty_result(dtypes, stream, mr); }

  auto temp_mr = cudf::get_current_device_resource_ref();
  std::vector<uint8_t> h_hdrs(nbuf * hdr_stride, 0u);
  uint8_t const* d_src_all = nullptr;
  size_t d_src_len         = total_nonempty;
  rmm::device_buffer d_staged(0u, stream, temp_mr);

  if (nbuf == 1u && (reinterpret_cast<uintptr_t>(d_bufs[0]) & 7u) == 0u) {
    // Fast path: 1 already-aligned buffer -> ZERO D2D staging copy; only tiny header D2H!
    d_src_all         = d_bufs[0];
    d_src_len         = d_lens[0];
    h_offs[0]         = 0;
    h_offs[1]         = static_cast<int64_t>(d_lens[0]);
    size_t const hlen = std::min(d_lens[0], hdr_stride);
    if (hlen > 0u) {
      CUDF_CUDA_TRY(
        cudaMemcpyAsync(h_hdrs.data(), d_bufs[0], hlen, cudaMemcpyDefault, stream.get()));
    }
  } else {
    d_staged.resize(total_nonempty, stream);
    auto* d_dst = static_cast<uint8_t*>(d_staged.data());
    for (size_t i = 0; i < nbuf; ++i) {
      if (d_lens[i] == 0u) { continue; }
      CUDF_CUDA_TRY(
        cudaMemcpyAsync(d_dst + h_offs[i], d_bufs[i], d_lens[i], cudaMemcpyDefault, stream.get()));
      size_t const hlen = std::min(d_lens[i], hdr_stride);
      CUDF_CUDA_TRY(cudaMemcpyAsync(
        h_hdrs.data() + i * hdr_stride, d_bufs[i], hlen, cudaMemcpyDefault, stream.get()));
    }
    d_src_all = d_dst;
  }
  stream.sync();

  return assemble_and_decode_impl(nullptr,
                                  h_hdrs.data(),
                                  hdr_stride,
                                  d_src_all,
                                  d_src_len,
                                  h_offs.data(),
                                  nbuf,
                                  dtypes,
                                  stream,
                                  mr);
}

}  // namespace spark_rapids_jni::lshf
