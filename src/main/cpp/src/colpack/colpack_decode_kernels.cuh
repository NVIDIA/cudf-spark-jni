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

#include "colpack_format.cuh"

#include <cudf/types.hpp>
#include <cudf/utilities/bit.hpp>

#include <cub/block/block_reduce.cuh>
#include <cuda/atomic>
#include <cuda/functional>
#include <cuda/std/functional>

#include <climits>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace spark_rapids_jni::colpack::detail {

// ============================================================================
// Read-Side CUDA Kernels (with device-side payload bounds validation)
// ============================================================================

template <typename OutT>
__global__ void batched_decode_fixed_kernel(uint8_t const* __restrict__ d_data,
                                            DecodeSliceTask const* __restrict__ tasks,
                                            uint32_t num_tasks,
                                            OutT* __restrict__ out_col,
                                            uint32_t* __restrict__ d_corrupt)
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
    for (uint32_t idx = tid; idx < n; idx += stride) {
      int64_t const v = decode_for256_i64_at(d_pay, tk.payload_size, n, idx, d_corrupt);
      dst[idx]        = static_cast<OutT>(v);
    }
  } else if (tk.encoding == static_cast<uint8_t>(ShufEnc::FLOAT_ALP)) {
    if constexpr (std::is_floating_point_v<OutT>) {
      double const f = alp_factor_for_exp(tk.extra);
      for (uint32_t idx = tid; idx < n; idx += stride) {
        int64_t const q = decode_for256_i64_at(d_pay, tk.payload_size, n, idx, d_corrupt);
        dst[idx]        = static_cast<OutT>(static_cast<double>(q) / f);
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

// Coalesces validity bitmasks across slices and accumulates exact per-column null counts.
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
  if (tk.encoding == static_cast<uint8_t>(ShufEnc::STRING_ANS)) {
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

// Validates string offsets / dictionary layout on device, computes per-row decoded lengths, and
// accumulates the exact 64-bit total byte length.
// For STRING_LZ4, preserves `s_offs[i+1] - s_offs[i]` even on null slots so bulk LZ4
// decompression writes 1:1 into `out_chars` without overflow or offset drift.
__global__ void batched_decode_str_lens_kernel(uint8_t const* __restrict__ d_data,
                                               DecodeSliceTask const* __restrict__ tasks,
                                               uint32_t num_tasks,
                                               int32_t* __restrict__ out_lens,
                                               uint32_t total_rows,
                                               unsigned long long* __restrict__ out_tot_ch64,
                                               uint32_t* __restrict__ d_corrupt)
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
      if (tk.payload_size < sizeof(DictPayloadHeader)) {
        if (tid == 0u) { atomicOr(d_corrupt, 1u); }
      } else {
        auto const* dh          = reinterpret_cast<DictPayloadHeader const*>(d_pay);
        uint64_t const doffs_sz = (static_cast<uint64_t>(dh->dict_size) + 1ULL) * sizeof(int32_t);
        uint64_t const min_cd_off =
          align8(sizeof(DictPayloadHeader) + doffs_sz + static_cast<uint64_t>(dh->key_bytes));
        bool const hdr_ok = (dh->dict_size > 0u) && (dh->codes_offset >= min_cd_off) &&
                            (dh->codes_offset <= tk.payload_size) &&
                            ((dh->codes_offset & 7u) == 0u);
        if (!hdr_ok) {
          if (tid == 0u) { atomicOr(d_corrupt, 1u); }
          for (uint32_t i = tid; i < n; i += stride) {
            dst[i] = 0;
          }
        } else {
          auto const* d_doffs = reinterpret_cast<int32_t const*>(d_pay + sizeof(DictPayloadHeader));
          auto const* d_codes_pay     = d_pay + dh->codes_offset;
          uint64_t const codes_pay_sz = tk.payload_size - dh->codes_offset;
          for (uint32_t i = tid; i < n; i += stride) {
            int32_t len = 0;
            if (sm == nullptr || cudf::bit_is_set(sm, static_cast<cudf::size_type>(i))) {
              int64_t const cid64 =
                decode_for256_i64_at(d_codes_pay, codes_pay_sz, n, i, d_corrupt);
              if (cid64 < 0 || static_cast<uint64_t>(cid64) >= dh->dict_size) {
                atomicOr(d_corrupt, 1u);
              } else {
                int32_t const cid = static_cast<int32_t>(cid64);
                int32_t const s0  = d_doffs[cid];
                int32_t const s1  = d_doffs[cid + 1];
                if (s0 < 0 || s1 < s0 || static_cast<uint32_t>(s1) > dh->key_bytes) {
                  atomicOr(d_corrupt, 1u);
                } else {
                  len = s1 - s0;
                }
              }
            }
            dst[i] = len;
            local_ch64 += static_cast<uint64_t>(len);
          }
        }
      }
    } else if (tk.encoding == static_cast<uint8_t>(ShufEnc::STRING_ANS)) {
      auto const* s_offs    = reinterpret_cast<int32_t const*>(d_pay);
      int32_t const first_o = s_offs[0];
      int32_t const total_o = s_offs[n];
      if (tid == 0u && (first_o != 0 || total_o < 0)) { atomicOr(d_corrupt, 1u); }
      for (uint32_t i = tid; i < n; i += stride) {
        int32_t const o0 = s_offs[i];
        int32_t const o1 = s_offs[i + 1];
        int32_t len      = 0;
        if (o0 < 0 || o1 < o0 || o1 > total_o) {
          atomicOr(d_corrupt, 1u);
        } else {
          len = o1 - o0;
        }
        dst[i] = len;
        local_ch64 += static_cast<uint64_t>(len);
      }
    } else {
      auto const* s_offs    = reinterpret_cast<int32_t const*>(d_pay);
      uint64_t const offs_b = static_cast<uint64_t>(n + 1u) * sizeof(int32_t);
      uint64_t const max_ch = (tk.payload_size >= offs_b) ? (tk.payload_size - offs_b) : 0ULL;
      if (tid == 0u &&
          (s_offs[0] != 0 || s_offs[n] < 0 || static_cast<uint64_t>(s_offs[n]) > max_ch)) {
        atomicOr(d_corrupt, 1u);
      }
      for (uint32_t i = tid; i < n; i += stride) {
        int32_t const o0 = s_offs[i];
        int32_t const o1 = s_offs[i + 1];
        int32_t len      = 0;
        if (o0 < 0 || o1 < o0 || static_cast<uint64_t>(o1) > max_ch) {
          atomicOr(d_corrupt, 1u);
        } else if (sm == nullptr || cudf::bit_is_set(sm, static_cast<cudf::size_type>(i))) {
          len = o1 - o0;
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
                                               char* __restrict__ out_chars,
                                               uint32_t* __restrict__ d_corrupt)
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
    auto const* d_codes_pay     = d_pay + dh->codes_offset;
    uint64_t const codes_pay_sz = tk.payload_size - dh->codes_offset;
    for (uint32_t i = tid; i < n; i += stride) {
      if (sm != nullptr && !cudf::bit_is_set(sm, static_cast<cudf::size_type>(i))) { continue; }
      uint32_t const grow = tk.out_row_off + i;
      int32_t const dst   = out_offs[grow];
      int32_t const len   = out_offs[grow + 1u] - dst;
      if (len <= 0) { continue; }
      int64_t const cid64 = decode_for256_i64_at(d_codes_pay, codes_pay_sz, n, i, d_corrupt);
      if (cid64 < 0 || static_cast<uint64_t>(cid64) >= dh->dict_size) {
        atomicOr(d_corrupt, 1u);
        continue;
      }
      int32_t const src = d_doffs[static_cast<int32_t>(cid64)];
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

// Batched device-to-device copy kernel used to stage unaligned ANS inputs/outputs to 16B bounds.
__global__ void copy_chunk_tasks_dec_kernel(ChunkCopyTask const* __restrict__ tasks,
                                            uint32_t num_tasks)
{
  uint32_t const idx = blockIdx.x;
  if (idx >= num_tasks) { return; }
  ChunkCopyTask const tk = tasks[idx];
  uint8_t const* s       = tk.src_ptr;
  uint8_t* d             = tk.dst_ptr;
  uint32_t const nb      = tk.size;
  if (((reinterpret_cast<uintptr_t>(s) | reinterpret_cast<uintptr_t>(d)) & 3u) == 0u) {
    uint32_t const n4 = nb >> 2;
    auto const* s4    = reinterpret_cast<uint32_t const*>(s);
    auto* d4          = reinterpret_cast<uint32_t*>(d);
    for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
      d4[i] = s4[i];
    }
    for (uint32_t i = (n4 << 2) + threadIdx.x; i < nb; i += blockDim.x) {
      d[i] = s[i];
    }
  } else {
    for (uint32_t i = threadIdx.x; i < nb; i += blockDim.x) {
      d[i] = s[i];
    }
  }
}

}  // namespace spark_rapids_jni::colpack::detail
