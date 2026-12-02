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

#include "lshf_decode_kernels.cuh"
#include "lshf_format.cuh"
#include "lshf_shuffle.hpp"
#include "nvtx_ranges.hpp"

#include <cudf/null_mask.hpp>
#include <cudf/utilities/error.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <cuda_runtime_api.h>
#include <thrust/scan.h>

#include <nvcomp/lz4.h>

#include <algorithm>
#include <climits>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

namespace spark_rapids_jni::lshf {

using namespace detail;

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

void validate_column_meta(ShufColMeta const& m,
                          cudf::data_type expected_dtype,
                          uint32_t num_rows,
                          size_t frame_len)
{
  auto const tid = expected_dtype.id();
  CUDF_EXPECTS(tid != cudf::type_id::DICTIONARY32 && is_type_supported(expected_dtype),
               "lshf::assemble_and_decode: unsupported target column type");
  CUDF_EXPECTS(m.type_id == static_cast<uint8_t>(tid),
               "lshf::assemble_and_decode: column type_id mismatch");
  if (is_decimal_type(tid)) {
    CUDF_EXPECTS(m.scale == static_cast<int8_t>(expected_dtype.scale()),
                 "lshf::assemble_and_decode: decimal scale mismatch");
  }
  CUDF_EXPECTS((m.payload_offset & 7u) == 0u,
               "lshf::assemble_and_decode: unaligned column payload offset");
  CUDF_EXPECTS(m.payload_offset <= frame_len && m.payload_size <= frame_len - m.payload_offset,
               "lshf::assemble_and_decode: column payload out of frame bounds");
  CUDF_EXPECTS(m.has_nulls <= 1u, "lshf::assemble_and_decode: invalid has_nulls flag");

  if (m.has_nulls == 1u) {
    uint64_t const min_mask_bytes =
      ((static_cast<uint64_t>(num_rows) + 31ULL) >> 5) * sizeof(cudf::bitmask_type);
    CUDF_EXPECTS((m.null_offset & 7u) == 0u,
                 "lshf::assemble_and_decode: unaligned column null mask offset");
    CUDF_EXPECTS(m.null_size >= min_mask_bytes,
                 "lshf::assemble_and_decode: column null mask too short for row count");
    CUDF_EXPECTS(m.null_offset <= frame_len && m.null_size <= frame_len - m.null_offset,
                 "lshf::assemble_and_decode: column null mask out of frame bounds");
  } else {
    CUDF_EXPECTS(
      m.null_offset == 0u && m.null_size == 0u,
      "lshf::assemble_and_decode: unexpected null mask metadata for non-nullable column");
  }

  uint32_t const nc     = (num_rows + kShufBlkSize - 1u) / kShufBlkSize;
  For256Layout const fl = For256Layout::compute(nc);

  switch (static_cast<ShufEnc>(m.encoding)) {
    case ShufEnc::RAW_FIXED: {
      CUDF_EXPECTS(tid != cudf::type_id::STRING,
                   "lshf::assemble_and_decode: RAW_FIXED not valid for STRING column");
      uint64_t const need = static_cast<uint64_t>(num_rows) * cudf::size_of(expected_dtype);
      CUDF_EXPECTS(m.payload_size == need,
                   "lshf::assemble_and_decode: RAW_FIXED payload size mismatch");
      break;
    }
    case ShufEnc::FOR_BITPACK: {
      CUDF_EXPECTS(is_for_supported_type(tid),
                   "lshf::assemble_and_decode: FOR_BITPACK not valid for column type");
      CUDF_EXPECTS(m.payload_size >= fl.off_pack && ((m.payload_size - fl.off_pack) & 7u) == 0u,
                   "lshf::assemble_and_decode: malformed FOR_BITPACK payload size");
      break;
    }
    case ShufEnc::FLOAT_ALP: {
      CUDF_EXPECTS(tid == cudf::type_id::FLOAT32 || tid == cudf::type_id::FLOAT64,
                   "lshf::assemble_and_decode: FLOAT_ALP not valid for non-float column");
      CUDF_EXPECTS(m.extra <= 4u, "lshf::assemble_and_decode: invalid FLOAT_ALP exponent");
      CUDF_EXPECTS(m.payload_size >= fl.off_pack && ((m.payload_size - fl.off_pack) & 7u) == 0u,
                   "lshf::assemble_and_decode: malformed FLOAT_ALP payload size");
      break;
    }
    case ShufEnc::NVCOMP_LZ4: {
      CUDF_EXPECTS(tid == cudf::type_id::DECIMAL128 || tid == cudf::type_id::FLOAT32 ||
                     tid == cudf::type_id::FLOAT64,
                   "lshf::assemble_and_decode: NVCOMP_LZ4 not valid for column type");
      CUDF_EXPECTS(m.payload_size > 0u && m.extra == m.payload_size,
                   "lshf::assemble_and_decode: malformed NVCOMP_LZ4 payload size");
      break;
    }
    case ShufEnc::RAW_STRING: {
      CUDF_EXPECTS(tid == cudf::type_id::STRING,
                   "lshf::assemble_and_decode: RAW_STRING not valid for non-string column");
      uint64_t const offs_b = (static_cast<uint64_t>(num_rows) + 1ULL) * sizeof(int32_t);
      CUDF_EXPECTS(m.payload_size == offs_b + static_cast<uint64_t>(m.extra),
                   "lshf::assemble_and_decode: RAW_STRING payload size mismatch");
      break;
    }
    case ShufEnc::STRING_LZ4: {
      CUDF_EXPECTS(tid == cudf::type_id::STRING,
                   "lshf::assemble_and_decode: STRING_LZ4 not valid for non-string column");
      uint64_t const offs_b = (static_cast<uint64_t>(num_rows) + 1ULL) * sizeof(int32_t);
      CUDF_EXPECTS(m.extra > 0u && m.payload_size == offs_b + static_cast<uint64_t>(m.extra),
                   "lshf::assemble_and_decode: STRING_LZ4 payload size mismatch");
      break;
    }
    case ShufEnc::DICT_BITPACK: {
      CUDF_EXPECTS(tid == cudf::type_id::STRING,
                   "lshf::assemble_and_decode: DICT_BITPACK not valid for non-string column");
      CUDF_EXPECTS(m.extra > 0u && m.payload_size >= sizeof(DictPayloadHeader),
                   "lshf::assemble_and_decode: malformed DICT_BITPACK payload size");
      break;
    }
    default: CUDF_FAIL("lshf::assemble_and_decode: unknown column encoding");
  }
}

void dispatch_non_lz4_fixed_column(cudf::data_type dtype,
                                   uint8_t const* d_data,
                                   DecodeSliceTask const* d_tk,
                                   uint32_t ntk,
                                   uint8_t* col_base,
                                   uint32_t* d_corrupt,
                                   cuda::stream_ref stream)
{
  auto const tid     = dtype.id();
  size_t const esz   = cudf::size_of(dtype);
  uint32_t const y_t = (ntk < 64u) ? 256u : 1u;
  dim3 const grid(ntk, y_t);

  if (tid == cudf::type_id::FLOAT64) {
    batched_decode_fixed_kernel<double><<<grid, 256, 0, stream.get()>>>(
      d_data, d_tk, ntk, reinterpret_cast<double*>(col_base), d_corrupt);
  } else if (tid == cudf::type_id::FLOAT32) {
    batched_decode_fixed_kernel<float><<<grid, 256, 0, stream.get()>>>(
      d_data, d_tk, ntk, reinterpret_cast<float*>(col_base), d_corrupt);
  } else if (esz == 16u) {
    batched_decode_raw16_kernel<<<grid, 256, 0, stream.get()>>>(d_data, d_tk, ntk, col_base);
  } else if (esz == 8u) {
    batched_decode_fixed_kernel<int64_t><<<grid, 256, 0, stream.get()>>>(
      d_data, d_tk, ntk, reinterpret_cast<int64_t*>(col_base), d_corrupt);
  } else if (esz == 4u) {
    batched_decode_fixed_kernel<int32_t><<<grid, 256, 0, stream.get()>>>(
      d_data, d_tk, ntk, reinterpret_cast<int32_t*>(col_base), d_corrupt);
  } else if (esz == 2u) {
    batched_decode_fixed_kernel<int16_t><<<grid, 256, 0, stream.get()>>>(
      d_data, d_tk, ntk, reinterpret_cast<int16_t*>(col_base), d_corrupt);
  } else {
    batched_decode_fixed_kernel<int8_t><<<grid, 256, 0, stream.get()>>>(
      d_data, d_tk, ntk, reinterpret_cast<int8_t*>(col_base), d_corrupt);
  }
}

lshf_assemble_result assemble_and_decode_impl(uint8_t const* h_data,
                                              size_t host_data_len,
                                              uint8_t const* h_hdrs,
                                              size_t hdr_stride,
                                              uint8_t const* d_data,
                                              size_t dev_data_len,
                                              int64_t const* frame_offs,
                                              size_t const* frame_lens,
                                              size_t num_tables,
                                              std::vector<cudf::data_type> const& col_types,
                                              cuda::stream_ref stream,
                                              rmm::device_async_resource_ref mr)
{
  uint32_t const ncols = static_cast<uint32_t>(col_types.size());
  if (ncols == 0u || num_tables == 0u) { return build_empty_result(col_types, stream, mr); }

  bool has_any_string_col = false;
  for (auto const& dt : col_types) {
    CUDF_EXPECTS(dt.id() != cudf::type_id::DICTIONARY32 && is_type_supported(dt),
                 "lshf::assemble_and_decode: unsupported target column type");
    if (dt.id() == cudf::type_id::STRING) { has_any_string_col = true; }
  }

  size_t const min_hdr_sz = sizeof(LshfHeader) + static_cast<size_t>(ncols) * sizeof(ShufColMeta);
  std::vector<std::vector<DecodeSliceTask>> col_tasks(ncols);
  std::vector<uint8_t> col_any_nulls(ncols, 0u);
  uint64_t total_rows_u64 = 0ULL;

  for (size_t t = 0; t < num_tables; ++t) {
    CUDF_EXPECTS(frame_offs[t] >= 0, "lshf::assemble_and_decode: negative frame offset");
    size_t const frame_off = static_cast<size_t>(frame_offs[t]);
    size_t const plen      = frame_lens[t];
    CUDF_EXPECTS(frame_off <= dev_data_len && plen <= dev_data_len - frame_off,
                 "lshf::assemble_and_decode: frame exceeds device buffer length");
    if (h_data != nullptr) {
      CUDF_EXPECTS(frame_off <= host_data_len && plen <= host_data_len - frame_off,
                   "lshf::assemble_and_decode: frame exceeds host buffer length");
    }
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

    auto const* metas = reinterpret_cast<ShufColMeta const*>(h_lshf + sizeof(lh));
    for (uint32_t c = 0; c < ncols; ++c) {
      validate_column_meta(metas[c], col_types[c], lh.num_rows, plen);
    }

    // Legitimate coalesced row overflow (or INT32_MAX rows with STRING offsets child of size
    // total_rows + 1) throws std::overflow_error so JNI maps it to CudfColumnSizeOverflowException
    // for Spark split-and-retry.
    uint64_t const next_rows = total_rows_u64 + static_cast<uint64_t>(lh.num_rows);
    uint64_t const row_limit = has_any_string_col ? (static_cast<uint64_t>(INT32_MAX) - 1ULL)
                                                  : static_cast<uint64_t>(INT32_MAX);
    if (next_rows > row_limit) {
      throw std::overflow_error(
        "lshf::assemble_and_decode: coalesced row count exceeds 32-bit cuDF column limit");
    }

    for (uint32_t c = 0; c < ncols; ++c) {
      ShufColMeta const& m = metas[c];
      DecodeSliceTask tk{};
      tk.payload_off  = static_cast<uint64_t>(frame_off) + m.payload_offset;
      tk.payload_size = m.payload_size;
      tk.null_off     = m.has_nulls ? (static_cast<uint64_t>(frame_off) + m.null_offset) : 0ULL;
      tk.out_row_off  = static_cast<uint32_t>(total_rows_u64);
      tk.num_rows     = lh.num_rows;
      tk.extra        = m.extra;
      tk.encoding     = m.encoding;
      tk.has_nulls    = m.has_nulls;
      if (m.has_nulls) { col_any_nulls[c] = 1u; }
      col_tasks[c].push_back(tk);
    }
    total_rows_u64 = next_rows;
  }

  uint32_t const total_rows = static_cast<uint32_t>(total_rows_u64);
  if (total_rows == 0u) { return build_empty_result(col_types, stream, mr); }

  auto temp_mr = cudf::get_current_device_resource_ref();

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

  rmm::device_uvector<uint32_t> d_corrupt(1u, stream, temp_mr);
  CUDF_CUDA_TRY(cudaMemsetAsync(d_corrupt.data(), 0, sizeof(uint32_t), stream.get()));
  uint32_t h_corrupt = 0u;

  // Pass 1 (STRING columns only): validate offsets/dict layout, compute offsets & 64-bit char sum.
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
      total_str_offs_elems += static_cast<size_t>(total_rows) + 1u;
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
        d_data, d_tk, si.ntk, d_oo, total_rows, d_str_tot_ch64.data() + s, d_corrupt.data());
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
    CUDF_CUDA_TRY(cudaMemcpyAsync(
      &h_corrupt, d_corrupt.data(), sizeof(uint32_t), cudaMemcpyDefault, stream.get()));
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

    // Reject malformed payloads as format errors before checking legitimate size overflow.
    CUDF_EXPECTS(h_corrupt == 0u,
                 "lshf::assemble_and_decode: malformed string offsets or dictionary payload");

    for (size_t s = 0; s < str_infos.size(); ++s) {
      if (h_str_tot_ch64[s] > static_cast<unsigned long long>(INT32_MAX)) {
        throw std::overflow_error(
          "lshf::assemble_and_decode: coalesced string column exceeds 2 GiB INT32 limit");
      }
    }
  }

  // Pass 2: Allocate one shared output buffer, launch all decode kernels + batched LZ4 decompress.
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
      shared_cur += align64((static_cast<size_t>(total_rows) + 1u) * sizeof(int32_t));
      col_data_off[c] = shared_cur;
      shared_cur += align64(static_cast<size_t>(h_str_tot_ch64[static_cast<size_t>(sidx)]));
    } else {
      col_data_off[c] = shared_cur;
      shared_cur += align64(static_cast<size_t>(total_rows) * cudf::size_of(col_types[c]));
    }
  }

  rmm::device_buffer shared_buf(std::max<size_t>(shared_cur, kSharedBufAlign), stream, mr);
  auto* const sb_base = static_cast<uint8_t*>(shared_buf.data());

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

  std::vector<void const*> h_lz4_ip;
  std::vector<size_t> h_lz4_is;
  std::vector<void*> h_lz4_op;
  std::vector<size_t> h_lz4_os;
  size_t lz4_max_ub = 0u;
  size_t lz4_tot_ub = 0u;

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
                                    (static_cast<size_t>(total_rows) + 1u) * sizeof(int32_t),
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
              size_t const ub  = static_cast<size_t>(uncomp_ch);
              size_t const dst = static_cast<size_t>(h_str_lz4_dst_ch[si.meta_base + i]);
              CUDF_EXPECTS(dst <= static_cast<size_t>(h_str_tot_ch64[sidx]) &&
                             ub <= static_cast<size_t>(h_str_tot_ch64[sidx]) - dst,
                           "lshf::assemble_and_decode: STRING_LZ4 output exceeds character buffer");
              h_lz4_ip.push_back(d_data + tk.payload_off +
                                 static_cast<size_t>(tk.num_rows + 1u) * sizeof(int32_t));
              h_lz4_is.push_back(tk.extra);
              h_lz4_op.push_back(out_ch_u8 + dst);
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
          reinterpret_cast<char*>(out_ch_u8),
          d_corrupt.data());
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
        dispatch_non_lz4_fixed_column(col_types[c],
                                      d_data,
                                      d_all_tasks.data() + col_task_off[c],
                                      static_cast<uint32_t>(col_tasks[c].size()),
                                      col_base,
                                      d_corrupt.data(),
                                      stream);
      }
    }
  }

  rmm::device_uvector<DecodeSliceTask> d_non_lz4_tasks(h_non_lz4_tasks.size(), stream, temp_mr);
  if (!h_non_lz4_tasks.empty()) {
    CUDF_CUDA_TRY(cudaMemcpyAsync(d_non_lz4_tasks.data(),
                                  h_non_lz4_tasks.data(),
                                  h_non_lz4_tasks.size() * sizeof(DecodeSliceTask),
                                  cudaMemcpyDefault,
                                  stream.get()));
    for (auto const& disp : non_lz4_dispatches) {
      uint32_t const c            = disp.col;
      uint32_t const n2           = disp.ntk;
      DecodeSliceTask const* d_tk = d_non_lz4_tasks.data() + disp.task_off;
      uint8_t* col_base           = sb_base + col_data_off[c];
      if (col_types[c].id() == cudf::type_id::STRING) {
        uint32_t const y2      = (n2 < 64u) ? 256u : 1u;
        auto const* d_dst_offs = reinterpret_cast<int32_t const*>(sb_base + col_offs_off[c]);
        batched_decode_str_copy_kernel<<<dim3(n2, y2), 256, 0, stream.get()>>>(
          d_data, d_tk, n2, d_dst_offs, reinterpret_cast<char*>(col_base), d_corrupt.data());
      } else {
        dispatch_non_lz4_fixed_column(
          col_types[c], d_data, d_tk, n2, col_base, d_corrupt.data(), stream);
      }
    }
  }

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
  CUDF_CUDA_TRY(cudaMemcpyAsync(
    &h_corrupt, d_corrupt.data(), sizeof(uint32_t), cudaMemcpyDefault, stream.get()));

  stream.sync();

  CUDF_EXPECTS(h_corrupt == 0u,
               "lshf::assemble_and_decode: malformed FOR256 or dictionary payload");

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
                                                     size_t host_data_len,
                                                     uint8_t const* d_data,
                                                     size_t dev_data_len,
                                                     int64_t const* host_offsets,
                                                     size_t num_tables,
                                                     std::vector<cudf::data_type> const& dtypes,
                                                     cuda::stream_ref stream,
                                                     rmm::device_async_resource_ref mr)
{
  SRJ_FUNC_RANGE();
  std::vector<int64_t> frame_offs(num_tables, 0);
  std::vector<size_t> frame_lens(num_tables, 0u);
  for (size_t t = 0; t < num_tables; ++t) {
    CUDF_EXPECTS(host_offsets[t] >= 0 && host_offsets[t + 1] >= host_offsets[t],
                 "lshf::assemble_and_decode: invalid frame offsets");
    frame_offs[t] = host_offsets[t];
    frame_lens[t] = static_cast<size_t>(host_offsets[t + 1] - host_offsets[t]);
  }
  return assemble_and_decode_impl(h_data,
                                  host_data_len,
                                  nullptr,
                                  0u,
                                  d_data,
                                  dev_data_len,
                                  frame_offs.data(),
                                  frame_lens.data(),
                                  num_tables,
                                  dtypes,
                                  stream,
                                  mr);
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

  // Stage multiple buffers at 8-byte aligned offsets while preserving each buffer's exact length
  // so trailing alignment padding bytes are never treated as part of a frame.
  std::vector<int64_t> frame_offs(nbuf, 0);
  size_t total_staged = 0u;
  for (size_t i = 0; i < nbuf; ++i) {
    frame_offs[i] = static_cast<int64_t>(total_staged);
    total_staged += static_cast<size_t>(align8(d_lens[i]));
  }
  if (total_staged == 0u) { return build_empty_result(dtypes, stream, mr); }

  auto temp_mr = cudf::get_current_device_resource_ref();
  std::vector<uint8_t> h_hdrs(nbuf * hdr_stride, 0u);
  uint8_t const* d_src_all = nullptr;
  size_t d_src_len         = total_staged;
  rmm::device_buffer d_staged(0u, stream, temp_mr);

  if (nbuf == 1u && (reinterpret_cast<uintptr_t>(d_bufs[0]) & 7u) == 0u) {
    d_src_all         = d_bufs[0];
    d_src_len         = d_lens[0];
    frame_offs[0]     = 0;
    size_t const hlen = std::min(d_lens[0], hdr_stride);
    if (hlen > 0u) {
      CUDF_CUDA_TRY(
        cudaMemcpyAsync(h_hdrs.data(), d_bufs[0], hlen, cudaMemcpyDefault, stream.get()));
    }
  } else {
    d_staged.resize(total_staged, stream);
    auto* d_dst = static_cast<uint8_t*>(d_staged.data());
    for (size_t i = 0; i < nbuf; ++i) {
      if (d_lens[i] == 0u) { continue; }
      CUDF_CUDA_TRY(cudaMemcpyAsync(
        d_dst + frame_offs[i], d_bufs[i], d_lens[i], cudaMemcpyDefault, stream.get()));
      size_t const hlen = std::min(d_lens[i], hdr_stride);
      CUDF_CUDA_TRY(cudaMemcpyAsync(
        h_hdrs.data() + i * hdr_stride, d_bufs[i], hlen, cudaMemcpyDefault, stream.get()));
    }
    d_src_all = d_dst;
  }
  stream.sync();

  return assemble_and_decode_impl(nullptr,
                                  0u,
                                  h_hdrs.data(),
                                  hdr_stride,
                                  d_src_all,
                                  d_src_len,
                                  frame_offs.data(),
                                  d_lens.data(),
                                  nbuf,
                                  dtypes,
                                  stream,
                                  mr);
}

}  // namespace spark_rapids_jni::lshf
