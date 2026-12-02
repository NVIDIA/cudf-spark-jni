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

#include "lshf_format.cuh"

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

namespace spark_rapids_jni::lshf::detail {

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

// Writes per-block metadata and bit-packed words directly into the final output buffer without
// an intermediate packed-words allocation.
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
  For256Layout const fl = For256Layout::compute(nc);

  uint32_t const bw  = bit_widths[b];
  int64_t const base = min_vals[b];

  if (threadIdx.x == 0) {
    st_u64_u(dst + fl.off_min + static_cast<size_t>(local_b) * 8u, static_cast<uint64_t>(base));
    dst[fl.off_bw + local_b] = static_cast<uint8_t>(bw);
    st_u32_u(dst + fl.off_cwo + static_cast<size_t>(local_b) * 4u, local_w);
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

  uint8_t* const word_dst = dst + fl.off_pack + static_cast<size_t>(local_w) * 8u;
  if (threadIdx.x < nwords) {
    st_u64_u(word_dst + static_cast<size_t>(threadIdx.x) * 8u,
             static_cast<uint64_t>(s_words[threadIdx.x]));
  }
  if (threadIdx.x + 256u < nwords) {
    st_u64_u(word_dst + static_cast<size_t>(threadIdx.x + 256u) * 8u,
             static_cast<uint64_t>(s_words[threadIdx.x + 256u]));
  }
}

// Block-reduced strided ALP exponent probe: computes a 5-bit per-thread mask and writes each
// candidate result once from thread 0 with zero concurrent read/write races.
template <typename T>
__global__ void float_alp_probe_kernel(T const* __restrict__ in_data,
                                       cudf::bitmask_type const* __restrict__ null_mask,
                                       uint32_t col_off,
                                       uint32_t nrows,
                                       uint32_t* __restrict__ d_ok)
{
  using BlockReduce = cub::BlockReduce<uint32_t, 256>;
  __shared__ typename BlockReduce::TempStorage ts;

  uint32_t ok_mask      = 0x1Fu;
  uint32_t const n_samp = min(nrows, 2048u);
  uint32_t step         = max(1u, nrows / n_samp);
  if (step > 1u && (step & 1u) == 0u) { --step; }
  for (uint32_t i = threadIdx.x; i < n_samp && ok_mask != 0u; i += blockDim.x) {
    uint32_t const r = i * step;
    if (null_mask != nullptr &&
        !cudf::bit_is_set(null_mask, static_cast<cudf::size_type>(col_off + r))) {
      continue;
    }
    T const x = in_data[r];
    for (uint32_t e = 0u; e < 5u; ++e) {
      if ((ok_mask & (1u << e)) != 0u) {
        int64_t q = 0;
        if (!alp_exact_quantize(x, alp_factor_for_exp(e), q)) { ok_mask &= ~(1u << e); }
      }
    }
  }
  uint32_t const merged = BlockReduce(ts).Reduce(ok_mask, cuda::std::bit_and<>{});
  if (threadIdx.x == 0) {
    for (uint32_t e = 0u; e < 5u; ++e) {
      d_ok[e] = (merged >> e) & 1u;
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

// 1-block-per-column shared-memory FNV-1a cardinality probe across all raw string columns.
// Uses block-scoped atomics consistently for all shared table and counter accesses.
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

  cuda::atomic_ref<uint32_t, cuda::thread_scope_block> a_dist(s_distinct);
  cuda::atomic_ref<uint32_t, cuda::thread_scope_block> a_kb(s_key_bytes);

  StrProbeDesc const d  = descs[ci];
  uint32_t const n_samp = min(d.nrows, 2048u);
  uint32_t const step   = max(1u, d.nrows / n_samp);

  for (uint32_t i = threadIdx.x; i < n_samp; i += blockDim.x) {
    if (a_dist.load(cuda::memory_order_relaxed) > kProbeMaxDist ||
        a_kb.load(cuda::memory_order_relaxed) > kMaxDictBytes) {
      break;
    }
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

    unsigned long long const hv = static_cast<unsigned long long>(h);
    uint32_t slot               = static_cast<uint32_t>(h ^ (h >> 32)) & (kProbeSlots - 1u);
    bool overflow               = true;
    for (uint32_t probe = 0u; probe < kProbeSlots; ++probe) {
      cuda::atomic_ref<unsigned long long, cuda::thread_scope_block> a_slot(s_hashes[slot]);
      unsigned long long expected = a_slot.load(cuda::memory_order_relaxed);
      if (expected == hv) {
        overflow = false;
        break;
      }
      if (expected == 0ULL) {
        if (a_slot.compare_exchange_strong(expected, hv, cuda::memory_order_relaxed)) {
          a_dist.fetch_add(1u, cuda::memory_order_relaxed);
          a_kb.fetch_add(static_cast<uint32_t>(len), cuda::memory_order_relaxed);
          overflow = false;
          break;
        }
        if (expected == hv) {
          overflow = false;
          break;
        }
      }
      slot = (slot + 1u) & (kProbeSlots - 1u);
    }
    if (overflow) { a_dist.fetch_max(kProbeMaxDist + 1u, cuda::memory_order_relaxed); }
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

}  // namespace spark_rapids_jni::lshf::detail
