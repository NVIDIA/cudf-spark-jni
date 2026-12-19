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

#include "colpack_decode_kernels.cuh"
#include "colpack_format.cuh"
#include "colpack_shuffle.hpp"
#include "nvtx_ranges.hpp"

#include <cudf/null_mask.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/traits.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <cuda_runtime_api.h>
#include <thrust/scan.h>

#include <nvcomp/ans.h>

#include <algorithm>
#include <climits>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

namespace spark_rapids_jni::colpack {

using namespace detail;

namespace {

colpack_assemble_result build_empty_result(std::vector<cudf::data_type> const& col_types,
                                           cuda::stream_ref stream,
                                           rmm::device_async_resource_ref mr)
{
  colpack_assemble_result res(rmm::device_buffer(0u, stream, mr));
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
  CUDF_EXPECTS(is_type_supported(expected_dtype),
               "colpack::assemble_and_decode: unsupported target column type");
  CUDF_EXPECTS(m.type_id == static_cast<uint8_t>(tid),
               "colpack::assemble_and_decode: column type_id mismatch");
  if (cudf::is_fixed_point(expected_dtype)) {
    CUDF_EXPECTS(m.scale == static_cast<int8_t>(expected_dtype.scale()),
                 "colpack::assemble_and_decode: decimal scale mismatch");
  }
  CUDF_EXPECTS((m.payload_offset & 7u) == 0u,
               "colpack::assemble_and_decode: unaligned column payload offset");
  CUDF_EXPECTS(m.payload_offset <= frame_len && m.payload_size <= frame_len - m.payload_offset,
               "colpack::assemble_and_decode: column payload out of frame bounds");
  CUDF_EXPECTS(m.has_nulls <= 1u, "colpack::assemble_and_decode: invalid has_nulls flag");

  if (m.has_nulls == 1u) {
    uint64_t const min_mask_bytes =
      ((static_cast<uint64_t>(num_rows) + 31ULL) >> 5) * sizeof(cudf::bitmask_type);
    CUDF_EXPECTS((m.null_offset & 7u) == 0u && m.null_size >= min_mask_bytes &&
                   m.null_offset <= frame_len && m.null_size <= frame_len - m.null_offset,
                 "colpack::assemble_and_decode: invalid column null mask metadata");
  } else {
    CUDF_EXPECTS(m.null_offset == 0u && m.null_size == 0u,
                 "colpack::assemble_and_decode: unexpected null mask metadata");
  }

  uint32_t const nc     = (num_rows + kShufBlkSize - 1u) / kShufBlkSize;
  For256Layout const fl = For256Layout::compute(nc);

  switch (static_cast<ShufEnc>(m.encoding)) {
    case ShufEnc::RAW_FIXED:
      CUDF_EXPECTS(
        tid != cudf::type_id::STRING &&
          m.payload_size == static_cast<uint64_t>(num_rows) * cudf::size_of(expected_dtype),
        "colpack::assemble_and_decode: invalid RAW_FIXED column metadata");
      break;
    case ShufEnc::FOR_BITPACK:
      CUDF_EXPECTS(is_for_supported_type(tid) && m.payload_size >= fl.off_pack &&
                     ((m.payload_size - fl.off_pack) & 7u) == 0u,
                   "colpack::assemble_and_decode: invalid FOR_BITPACK column metadata");
      break;
    case ShufEnc::FLOAT_ALP:
      CUDF_EXPECTS(cudf::is_floating_point(expected_dtype) && m.extra <= 4u &&
                     m.payload_size >= fl.off_pack && ((m.payload_size - fl.off_pack) & 7u) == 0u,
                   "colpack::assemble_and_decode: invalid FLOAT_ALP column metadata");
      break;
    case ShufEnc::NVCOMP_ANS:
      CUDF_EXPECTS((tid == cudf::type_id::DECIMAL128 || cudf::is_floating_point(expected_dtype)) &&
                     m.payload_size > 0u && m.extra == m.payload_size,
                   "colpack::assemble_and_decode: invalid NVCOMP_LZ4 column metadata");
      break;
    case ShufEnc::RAW_STRING:
      CUDF_EXPECTS(tid == cudf::type_id::STRING &&
                     m.payload_size == (static_cast<uint64_t>(num_rows) + 1ULL) * sizeof(int32_t) +
                                         static_cast<uint64_t>(m.extra),
                   "colpack::assemble_and_decode: invalid RAW_STRING column metadata");
      break;
    case ShufEnc::STRING_ANS:
      CUDF_EXPECTS(tid == cudf::type_id::STRING && m.extra > 0u &&
                     m.payload_size == (static_cast<uint64_t>(num_rows) + 1ULL) * sizeof(int32_t) +
                                         static_cast<uint64_t>(m.extra),
                   "colpack::assemble_and_decode: invalid STRING_LZ4 column metadata");
      break;
    case ShufEnc::DICT_BITPACK:
      CUDF_EXPECTS(
        tid == cudf::type_id::STRING && m.extra > 0u && m.payload_size >= sizeof(DictPayloadHeader),
        "colpack::assemble_and_decode: invalid DICT_BITPACK column metadata");
      break;
    default: CUDF_FAIL("colpack::assemble_and_decode: unknown column encoding");
  }
}

dim3 slice_grid_for(uint32_t ntk, uint32_t total_rows) noexcept
{
  uint32_t const avg_rows = (total_rows + std::max(ntk, 1u) - 1u) / std::max(ntk, 1u);
  uint32_t const max_y    = std::max<uint32_t>(1u, 4096u / std::max(ntk, 1u));
  uint32_t const y_tiles  = std::clamp<uint32_t>((avg_rows + 255u) / 256u, 1u, max_y);
  return dim3(ntk, y_tiles);
}

void dispatch_non_lz4_fixed_column(cudf::data_type dtype,
                                   uint8_t const* d_data,
                                   DecodeSliceTask const* d_tk,
                                   uint32_t ntk,
                                   uint32_t total_rows,
                                   uint8_t* col_base,
                                   uint32_t* d_corrupt,
                                   cuda::stream_ref stream)
{
  dim3 const grid = slice_grid_for(ntk, total_rows);
  if (cudf::is_floating_point(dtype)) {
    dispatch_float_type(dtype.id(), [&]<typename FT>() {
      batched_decode_fixed_kernel<FT><<<grid, 256, 0, stream.get()>>>(
        d_data, d_tk, ntk, reinterpret_cast<FT*>(col_base), d_corrupt);
    });
  } else if (cudf::size_of(dtype) == 16u) {
    batched_decode_raw16_kernel<<<grid, 256, 0, stream.get()>>>(d_data, d_tk, ntk, col_base);
  } else {
    auto launch = [&]<typename IT>() {
      batched_decode_fixed_kernel<IT><<<grid, 256, 0, stream.get()>>>(
        d_data, d_tk, ntk, reinterpret_cast<IT*>(col_base), d_corrupt);
    };
    switch (cudf::size_of(dtype)) {
      case 8u: launch.template operator()<int64_t>(); break;
      case 4u: launch.template operator()<int32_t>(); break;
      case 2u: launch.template operator()<int16_t>(); break;
      default: launch.template operator()<int8_t>(); break;
    }
  }
}

colpack_assemble_result assemble_and_decode_impl(uint8_t const* h_data,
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
    CUDF_EXPECTS(is_type_supported(dt),
                 "colpack::assemble_and_decode: unsupported target column type");
    if (dt.id() == cudf::type_id::STRING) { has_any_string_col = true; }
  }

  size_t const min_hdr_sz =
    sizeof(ColPackHeader) + static_cast<size_t>(ncols) * sizeof(ShufColMeta);
  std::vector<std::vector<DecodeSliceTask>> col_tasks(ncols);
  std::vector<uint8_t> col_any_nulls(ncols, 0u);
  uint64_t total_rows_u64 = 0ULL;

  for (size_t t = 0; t < num_tables; ++t) {
    CUDF_EXPECTS(frame_offs[t] >= 0, "colpack::assemble_and_decode: negative frame offset");
    size_t const frame_off = static_cast<size_t>(frame_offs[t]);
    size_t const plen      = frame_lens[t];
    CUDF_EXPECTS(frame_off <= dev_data_len && plen <= dev_data_len - frame_off,
                 "colpack::assemble_and_decode: frame exceeds device buffer length");
    if (h_data != nullptr) {
      CUDF_EXPECTS(frame_off <= host_data_len && plen <= host_data_len - frame_off,
                   "colpack::assemble_and_decode: frame exceeds host buffer length");
    }
    if (plen == 0u) { continue; }
    CUDF_EXPECTS(plen >= min_hdr_sz && (frame_off & 7u) == 0u,
                 "colpack::assemble_and_decode: truncated or unaligned ColPack frame");

    uint8_t const* h_colpack =
      (h_data != nullptr) ? (h_data + frame_off) : (h_hdrs + t * hdr_stride);
    ColPackHeader lh{};
    std::memcpy(&lh, h_colpack, sizeof(lh));
    CUDF_EXPECTS(lh.magic == kColPackMagic && lh.version == kColPackVersion && lh.num_cols == ncols,
                 "colpack::assemble_and_decode: invalid ColPack header");
    if (lh.num_rows == 0u) { continue; }

    auto const* metas = reinterpret_cast<ShufColMeta const*>(h_colpack + sizeof(lh));
    for (uint32_t c = 0; c < ncols; ++c) {
      validate_column_meta(metas[c], col_types[c], lh.num_rows, plen);
    }

    uint64_t const next_rows = total_rows_u64 + static_cast<uint64_t>(lh.num_rows);
    uint64_t const row_limit = has_any_string_col ? (static_cast<uint64_t>(INT32_MAX) - 1ULL)
                                                  : static_cast<uint64_t>(INT32_MAX);
    if (next_rows > row_limit) {
      throw std::overflow_error(
        "colpack::assemble_and_decode: coalesced row count exceeds 32-bit cuDF column limit");
    }

    for (uint32_t c = 0; c < ncols; ++c) {
      ShufColMeta const& m = metas[c];
      col_tasks[c].push_back(
        DecodeSliceTask{static_cast<uint64_t>(frame_off) + m.payload_offset,
                        m.payload_size,
                        m.has_nulls ? (static_cast<uint64_t>(frame_off) + m.null_offset) : 0ULL,
                        static_cast<uint32_t>(total_rows_u64),
                        lh.num_rows,
                        m.extra,
                        m.encoding,
                        m.has_nulls,
                        0u});
      if (m.has_nulls) { col_any_nulls[c] = 1u; }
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
  auto d_all_tasks = to_device_async(h_all_tasks, stream, temp_mr);

  rmm::device_uvector<uint32_t> d_corrupt(1u, stream, temp_mr);
  CUDF_CUDA_TRY(cudaMemsetAsync(d_corrupt.data(), 0, sizeof(uint32_t), stream.get()));
  uint32_t h_corrupt = 0u;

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
      bool const any_lz4 =
        std::any_of(col_tasks[c].begin(), col_tasks[c].end(), [](DecodeSliceTask const& tk) {
          return tk.encoding == static_cast<uint8_t>(ShufEnc::STRING_ANS);
        });
      uint32_t const ntk = static_cast<uint32_t>(col_tasks[c].size());
      col_to_str_idx[c]  = static_cast<int32_t>(str_infos.size());
      str_infos.push_back(
        {c, ntk, any_lz4, total_str_offs_elems, any_lz4 ? total_str_lz4_meta : 0u});
      total_str_offs_elems += static_cast<size_t>(total_rows) + 1u;
      if (any_lz4) { total_str_lz4_meta += ntk; }
    }
  }

  rmm::device_uvector<int32_t> d_str_offs_tmp(total_str_offs_elems, stream, temp_mr);
  std::vector<unsigned long long> h_str_tot_ch64(str_infos.size(), 0ULL);
  bool const need_uncomp_d2h = (h_data == nullptr);
  std::vector<int32_t> h_str_lz4_dst_ch;
  std::vector<int32_t> h_str_lz4_uncomp_ch;

  if (!str_infos.empty()) {
    rmm::device_uvector<unsigned long long> d_str_tot_ch64(str_infos.size(), stream, temp_mr);
    rmm::device_uvector<int32_t> d_str_lz4_dst_ch(total_str_lz4_meta, stream, temp_mr);
    rmm::device_uvector<int32_t> d_str_lz4_uncomp_ch(
      need_uncomp_d2h ? total_str_lz4_meta : 0u, stream, temp_mr);
    CUDF_CUDA_TRY(cudaMemsetAsync(
      d_str_tot_ch64.data(), 0, str_infos.size() * sizeof(unsigned long long), stream.get()));
    for (size_t s = 0; s < str_infos.size(); ++s) {
      auto const& si              = str_infos[s];
      int32_t* d_oo               = d_str_offs_tmp.data() + si.offs_elem_base;
      DecodeSliceTask const* d_tk = d_all_tasks.data() + col_task_off[si.col];
      batched_decode_str_lens_kernel<<<slice_grid_for(si.ntk, total_rows), 256, 0, stream.get()>>>(
        d_data, d_tk, si.ntk, d_oo, total_rows, d_str_tot_ch64.data() + s, d_corrupt.data());
      thrust::exclusive_scan(
        rmm::exec_policy_nosync(stream, temp_mr), d_oo, d_oo + total_rows + 1u, d_oo);
      if (si.any_lz4) {
        gather_slice_str_lz4_meta_kernel<<<(si.ntk + 255u) / 256u, 256, 0, stream.get()>>>(
          d_oo,
          d_data,
          d_tk,
          si.ntk,
          need_uncomp_d2h,
          d_str_lz4_dst_ch.data() + si.meta_base,
          need_uncomp_d2h ? (d_str_lz4_uncomp_ch.data() + si.meta_base) : nullptr);
      }
    }
    auto launch_copy_dec = [&](ChunkCopyTask const* d_tasks, uint32_t n) {
      if (n > 0u) { copy_chunk_tasks_dec_kernel<<<n, 256, 0, stream.get()>>>(d_tasks, n); }
    };
    D2HBatch str_d2h;
    str_d2h.add(d_corrupt.data(), &h_corrupt, sizeof(uint32_t));
    str_d2h.add_vec(d_str_tot_ch64, h_str_tot_ch64);
    str_d2h.add_vec(d_str_lz4_dst_ch, h_str_lz4_dst_ch);
    if (need_uncomp_d2h) { str_d2h.add_vec(d_str_lz4_uncomp_ch, h_str_lz4_uncomp_ch); }
    str_d2h.flush_sync(launch_copy_dec, stream, temp_mr);

    CUDF_EXPECTS(h_corrupt == 0u,
                 "colpack::assemble_and_decode: malformed string offsets or dictionary payload");
    for (auto const tot_ch : h_str_tot_ch64) {
      if (tot_ch > static_cast<unsigned long long>(INT32_MAX)) {
        throw std::overflow_error(
          "colpack::assemble_and_decode: coalesced string column exceeds 2 GiB INT32 limit");
      }
    }
  }

  size_t const mask_bytes =
    align64(cudf::bitmask_allocation_size_bytes(static_cast<cudf::size_type>(total_rows)));
  std::vector<size_t> col_val_off(ncols, 0u), col_offs_off(ncols, 0u), col_data_off(ncols, 0u);
  size_t shared_cur = 0u;
  for (uint32_t c = 0; c < ncols; ++c) {
    if (col_any_nulls[c]) {
      col_val_off[c] = shared_cur;
      shared_cur += mask_bytes;
    }
    if (col_types[c].id() == cudf::type_id::STRING) {
      col_offs_off[c] = shared_cur;
      shared_cur += align64((static_cast<size_t>(total_rows) + 1u) * sizeof(int32_t));
      col_data_off[c] = shared_cur;
      shared_cur +=
        align64(static_cast<size_t>(h_str_tot_ch64[static_cast<size_t>(col_to_str_idx[c])]));
    } else {
      col_data_off[c] = shared_cur;
      shared_cur += align64(static_cast<size_t>(total_rows) * cudf::size_of(col_types[c]));
    }
  }

  rmm::device_buffer shared_buf(std::max<size_t>(shared_cur, kSharedBufAlign), stream, mr);
  auto* const sb_base = static_cast<uint8_t*>(shared_buf.data());

  auto launch_copy_dec = [&](ChunkCopyTask const* d_tasks, uint32_t n) {
    if (n > 0u) { copy_chunk_tasks_dec_kernel<<<n, 256, 0, stream.get()>>>(d_tasks, n); }
  };

  struct Lz4SliceReq {
    uint64_t src_off;
    size_t comp_total;
    uint8_t* dst_ptr;
    size_t uncomp_bytes;
    size_t hdr_slot_off;
    uint32_t num_sub;
  };
  std::vector<Lz4SliceReq> lz4_reqs;
  size_t total_multi_sub_u32 = 0u;

  struct NonLz4Dispatch {
    uint32_t col;
    size_t task_off;
    uint32_t ntk;
  };
  std::vector<DecodeSliceTask> h_non_lz4_tasks;
  std::vector<NonLz4Dispatch> non_lz4_dispatches;
  std::vector<uint32_t> full_str_copy_cols;
  std::vector<uint32_t> full_fixed_cols;

  auto record_lz4_req = [&](uint64_t src_off, size_t comp_total, uint8_t* dst_ptr, size_t ub) {
    uint32_t const n_sub = static_cast<uint32_t>((ub + kAnsSubChunkBytes - 1u) / kAnsSubChunkBytes);
    size_t hdr_slot      = 0u;
    if (n_sub > 1u) {
      CUDF_EXPECTS(comp_total > static_cast<size_t>(n_sub) * sizeof(uint32_t),
                   "colpack::assemble_and_decode: truncated multi-chunk ANS header");
      hdr_slot = total_multi_sub_u32;
      total_multi_sub_u32 += n_sub;
    }
    lz4_reqs.push_back({src_off, comp_total, dst_ptr, ub, hdr_slot, n_sub});
  };

  // Collect multi-chunk ANS requests BEFORE launching decode kernels so UCX length headers are
  // fetched in one coalesced D2H readback and ANS decompression overlaps with non-ANS decoding.
  for (uint32_t c = 0; c < ncols; ++c) {
    if (col_types[c].id() == cudf::type_id::STRING) {
      size_t const sidx = static_cast<size_t>(col_to_str_idx[c]);
      auto const& si    = str_infos[sidx];
      if (h_str_tot_ch64[sidx] == 0ULL) { continue; }
      uint8_t* out_ch_u8 = sb_base + col_data_off[c];
      if (si.any_lz4) {
        size_t const start_non = h_non_lz4_tasks.size();
        for (size_t i = 0; i < si.ntk; ++i) {
          DecodeSliceTask const& tk = col_tasks[c][i];
          if (tk.encoding == static_cast<uint8_t>(ShufEnc::STRING_ANS)) {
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
              CUDF_EXPECTS(
                dst <= static_cast<size_t>(h_str_tot_ch64[sidx]) &&
                  ub <= static_cast<size_t>(h_str_tot_ch64[sidx]) - dst,
                "colpack::assemble_and_decode: STRING_ANS output exceeds character buffer");
              record_lz4_req(
                tk.payload_off + static_cast<uint64_t>(tk.num_rows + 1u) * sizeof(int32_t),
                tk.extra,
                out_ch_u8 + dst,
                ub);
            }
          } else {
            h_non_lz4_tasks.push_back(tk);
          }
        }
        if (h_non_lz4_tasks.size() > start_non) {
          non_lz4_dispatches.push_back(
            {c, start_non, static_cast<uint32_t>(h_non_lz4_tasks.size() - start_non)});
        }
      } else {
        full_str_copy_cols.push_back(c);
      }
    } else {
      size_t const esz  = cudf::size_of(col_types[c]);
      uint8_t* col_base = sb_base + col_data_off[c];
      bool const any_lz4 =
        std::any_of(col_tasks[c].begin(), col_tasks[c].end(), [](DecodeSliceTask const& tk) {
          return tk.encoding == static_cast<uint8_t>(ShufEnc::NVCOMP_ANS);
        });
      if (any_lz4) {
        size_t const start_non = h_non_lz4_tasks.size();
        for (auto const& tk : col_tasks[c]) {
          if (tk.encoding == static_cast<uint8_t>(ShufEnc::NVCOMP_ANS)) {
            record_lz4_req(tk.payload_off,
                           tk.extra,
                           col_base + static_cast<size_t>(tk.out_row_off) * esz,
                           static_cast<size_t>(tk.num_rows) * esz);
          } else {
            h_non_lz4_tasks.push_back(tk);
          }
        }
        if (h_non_lz4_tasks.size() > start_non) {
          non_lz4_dispatches.push_back(
            {c, start_non, static_cast<uint32_t>(h_non_lz4_tasks.size() - start_non)});
        }
      } else {
        full_fixed_cols.push_back(c);
      }
    }
  }

  std::vector<uint32_t> h_multi_sub_lens(total_multi_sub_u32, 0u);
  if (total_multi_sub_u32 > 0u) {
    if (h_data != nullptr) {
      for (auto const& req : lz4_reqs) {
        if (req.num_sub > 1u) {
          std::memcpy(h_multi_sub_lens.data() + req.hdr_slot_off,
                      h_data + req.src_off,
                      static_cast<size_t>(req.num_sub) * sizeof(uint32_t));
        }
      }
    } else {
      D2HBatch hdr_d2h;
      for (auto const& req : lz4_reqs) {
        if (req.num_sub > 1u) {
          hdr_d2h.add(d_data + req.src_off,
                      h_multi_sub_lens.data() + req.hdr_slot_off,
                      static_cast<size_t>(req.num_sub) * sizeof(uint32_t));
        }
      }
      hdr_d2h.flush_sync(launch_copy_dec, stream, temp_mr);
    }
  }

  rmm::device_uvector<uint32_t> d_col_null_counts(ncols, stream, temp_mr);
  std::vector<uint32_t> h_col_null_counts(ncols, 0u);
  bool const any_nullable_col =
    std::any_of(col_any_nulls.begin(), col_any_nulls.end(), [](uint8_t v) { return v != 0u; });
  if (any_nullable_col) {
    CUDF_CUDA_TRY(
      cudaMemsetAsync(d_col_null_counts.data(), 0, ncols * sizeof(uint32_t), stream.get()));
    uint32_t const gw = (((total_rows + 31u) >> 5) + 255u) / 256u;
    for (uint32_t c = 0; c < ncols; ++c) {
      if (!col_any_nulls[c]) { continue; }
      batched_decode_nulls_kernel<<<gw, 256, 0, stream.get()>>>(
        d_data,
        d_all_tasks.data() + col_task_off[c],
        static_cast<uint32_t>(col_tasks[c].size()),
        reinterpret_cast<cudf::bitmask_type*>(sb_base + col_val_off[c]),
        total_rows,
        d_col_null_counts.data() + c);
    }
  }

  for (uint32_t c = 0; c < ncols; ++c) {
    if (col_types[c].id() == cudf::type_id::STRING) {
      auto const& si = str_infos[static_cast<size_t>(col_to_str_idx[c])];
      copy_async(reinterpret_cast<int32_t*>(sb_base + col_offs_off[c]),
                 d_str_offs_tmp.data() + si.offs_elem_base,
                 (static_cast<size_t>(total_rows) + 1u) * sizeof(int32_t),
                 stream);
    }
  }
  for (uint32_t const c : full_str_copy_cols) {
    auto const& si = str_infos[static_cast<size_t>(col_to_str_idx[c])];
    batched_decode_str_copy_kernel<<<slice_grid_for(si.ntk, total_rows), 256, 0, stream.get()>>>(
      d_data,
      d_all_tasks.data() + col_task_off[c],
      si.ntk,
      reinterpret_cast<int32_t const*>(sb_base + col_offs_off[c]),
      reinterpret_cast<char*>(sb_base + col_data_off[c]),
      d_corrupt.data());
  }
  for (uint32_t const c : full_fixed_cols) {
    dispatch_non_lz4_fixed_column(col_types[c],
                                  d_data,
                                  d_all_tasks.data() + col_task_off[c],
                                  static_cast<uint32_t>(col_tasks[c].size()),
                                  total_rows,
                                  sb_base + col_data_off[c],
                                  d_corrupt.data(),
                                  stream);
  }

  auto d_non_lz4_tasks = to_device_async(h_non_lz4_tasks, stream, temp_mr);
  for (auto const& disp : non_lz4_dispatches) {
    DecodeSliceTask const* d_tk = d_non_lz4_tasks.data() + disp.task_off;
    uint8_t* col_base           = sb_base + col_data_off[disp.col];
    if (col_types[disp.col].id() == cudf::type_id::STRING) {
      batched_decode_str_copy_kernel<<<slice_grid_for(disp.ntk, total_rows),
                                       256,
                                       0,
                                       stream.get()>>>(
        d_data,
        d_tk,
        disp.ntk,
        reinterpret_cast<int32_t const*>(sb_base + col_offs_off[disp.col]),
        reinterpret_cast<char*>(col_base),
        d_corrupt.data());
    } else {
      dispatch_non_lz4_fixed_column(col_types[disp.col],
                                    d_data,
                                    d_tk,
                                    disp.ntk,
                                    total_rows,
                                    col_base,
                                    d_corrupt.data(),
                                    stream);
    }
  }

  std::vector<void const*> h_lz4_ip;
  std::vector<size_t> h_lz4_is, h_lz4_os;
  std::vector<void*> h_lz4_op;
  size_t lz4_max_ub = 0u, lz4_tot_ub = 0u;
  for (auto const& req : lz4_reqs) {
    if (req.num_sub == 1u) {
      h_lz4_ip.push_back(d_data + req.src_off);
      h_lz4_is.push_back(req.comp_total);
      h_lz4_op.push_back(req.dst_ptr);
      h_lz4_os.push_back(req.uncomp_bytes);
      lz4_max_ub = std::max(lz4_max_ub, req.uncomp_bytes);
      lz4_tot_ub += req.uncomp_bytes;
    } else {
      size_t const hdr_b = static_cast<size_t>(req.num_sub) * sizeof(uint32_t);
      size_t cur_c       = hdr_b;
      for (uint32_t j = 0u; j < req.num_sub; ++j) {
        uint32_t const cl = h_multi_sub_lens[req.hdr_slot_off + j];
        CUDF_EXPECTS(cl > 0u && cl <= req.comp_total - cur_c,
                     "colpack::assemble_and_decode: invalid multi-chunk LZ4 sub-chunk length");
        size_t const u_off = static_cast<size_t>(j) * kAnsSubChunkBytes;
        size_t const u_sz  = std::min(kAnsSubChunkBytes, req.uncomp_bytes - u_off);
        h_lz4_ip.push_back(d_data + req.src_off + cur_c);
        h_lz4_is.push_back(cl);
        h_lz4_op.push_back(req.dst_ptr + u_off);
        h_lz4_os.push_back(u_sz);
        lz4_max_ub = std::max(lz4_max_ub, u_sz);
        lz4_tot_ub += u_sz;
        cur_c += cl;
      }
      CUDF_EXPECTS(cur_c == req.comp_total,
                   "colpack::assemble_and_decode: multi-chunk LZ4 sub-chunk lengths do not sum to "
                   "payload size");
    }
  }

  size_t const lz4_bn = h_lz4_ip.size();
  rmm::device_buffer d_ans_in_stage(0u, stream, temp_mr);
  rmm::device_buffer d_ans_out_stage(0u, stream, temp_mr);
  rmm::device_uvector<ChunkCopyTask> d_in_stage_tasks(0, stream, temp_mr);
  rmm::device_uvector<ChunkCopyTask> d_out_scatter_tasks(0, stream, temp_mr);
  rmm::device_uvector<void const*> d_dec_ip(0, stream, temp_mr);
  rmm::device_uvector<size_t> d_dec_is(0, stream, temp_mr), d_dec_os(0, stream, temp_mr);
  rmm::device_uvector<void*> d_dec_op(0, stream, temp_mr);
  rmm::device_uvector<size_t> d_dec_act(lz4_bn, stream, temp_mr);
  rmm::device_uvector<nvcompStatus_t> d_dec_st(lz4_bn, stream, temp_mr);
  rmm::device_buffer d_dec_tmp(0u, stream, temp_mr);
  std::vector<size_t> h_dec_act;
  std::vector<nvcompStatus_t> h_dec_st;

  if (lz4_bn > 0u) {
    // Stage any compressed input or decompressed output chunks that are not 16-byte aligned.
    size_t in_stage_bytes  = 0u;
    size_t out_stage_bytes = 0u;
    for (size_t i = 0; i < lz4_bn; ++i) {
      if ((reinterpret_cast<uintptr_t>(h_lz4_ip[i]) & 15u) != 0u) {
        in_stage_bytes += static_cast<size_t>(align16(h_lz4_is[i]));
      }
      if ((reinterpret_cast<uintptr_t>(h_lz4_op[i]) & 15u) != 0u) {
        out_stage_bytes += static_cast<size_t>(align16(h_lz4_os[i]));
      }
    }
    if (in_stage_bytes > 0u) {
      d_ans_in_stage = rmm::device_buffer(in_stage_bytes, stream, temp_mr);
      auto* st_base  = static_cast<uint8_t*>(d_ans_in_stage.data());
      std::vector<ChunkCopyTask> h_in_tasks;
      size_t cur = 0u;
      for (size_t i = 0; i < lz4_bn; ++i) {
        if ((reinterpret_cast<uintptr_t>(h_lz4_ip[i]) & 15u) != 0u) {
          uint8_t* dst = st_base + cur;
          h_in_tasks.push_back({static_cast<uint8_t const*>(h_lz4_ip[i]),
                                dst,
                                static_cast<uint32_t>(h_lz4_is[i]),
                                0u});
          h_lz4_ip[i] = dst;
          cur += static_cast<size_t>(align16(h_lz4_is[i]));
        }
      }
      d_in_stage_tasks = to_device_async(h_in_tasks, stream, temp_mr);
      copy_chunk_tasks_dec_kernel<<<static_cast<uint32_t>(h_in_tasks.size()),
                                    256,
                                    0,
                                    stream.get()>>>(d_in_stage_tasks.data(),
                                                    static_cast<uint32_t>(h_in_tasks.size()));
    }
    std::vector<ChunkCopyTask> h_out_tasks;
    if (out_stage_bytes > 0u) {
      d_ans_out_stage = rmm::device_buffer(out_stage_bytes, stream, temp_mr);
      auto* st_base   = static_cast<uint8_t*>(d_ans_out_stage.data());
      size_t cur      = 0u;
      for (size_t i = 0; i < lz4_bn; ++i) {
        if ((reinterpret_cast<uintptr_t>(h_lz4_op[i]) & 15u) != 0u) {
          uint8_t* staged = st_base + cur;
          h_out_tasks.push_back(
            {staged, static_cast<uint8_t*>(h_lz4_op[i]), static_cast<uint32_t>(h_lz4_os[i]), 0u});
          h_lz4_op[i] = staged;
          cur += static_cast<size_t>(align16(h_lz4_os[i]));
        }
      }
    }

    nvcompBatchedANSDecompressOpts_t dopts = nvcompBatchedANSDecompressDefaultOpts;
    dopts.data_type                        = NVCOMP_TYPE_CHAR;
    dopts.states_per_lane                  = 1u;
    size_t temp_b                          = 0u;
    CUDF_EXPECTS(nvcompBatchedANSDecompressGetTempSize(
                   lz4_bn, lz4_max_ub, dopts, &temp_b, lz4_tot_ub, stream.get()) == nvcompSuccess,
                 "colpack::assemble_and_decode: nvCOMP ANS decompress GetTempSize failed");
    d_dec_tmp = rmm::device_buffer(std::max<size_t>(temp_b, 64u), stream, temp_mr);
    d_dec_ip  = to_device_async(h_lz4_ip, stream, temp_mr);
    d_dec_is  = to_device_async(h_lz4_is, stream, temp_mr);
    d_dec_op  = to_device_async(h_lz4_op, stream, temp_mr);
    d_dec_os  = to_device_async(h_lz4_os, stream, temp_mr);
    CUDF_EXPECTS(nvcompBatchedANSDecompressAsync(d_dec_ip.data(),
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
                 "colpack::assemble_and_decode: nvCOMP ANS decompress launch failed");
    if (!h_out_tasks.empty()) {
      d_out_scatter_tasks = to_device_async(h_out_tasks, stream, temp_mr);
      copy_chunk_tasks_dec_kernel<<<static_cast<uint32_t>(h_out_tasks.size()),
                                    256,
                                    0,
                                    stream.get()>>>(d_out_scatter_tasks.data(),
                                                    static_cast<uint32_t>(h_out_tasks.size()));
    }
  }

  D2HBatch final_d2h;
  if (lz4_bn > 0u) {
    final_d2h.add_vec(d_dec_act, h_dec_act);
    final_d2h.add_vec(d_dec_st, h_dec_st);
  }
  if (any_nullable_col) { final_d2h.add_vec(d_col_null_counts, h_col_null_counts); }
  final_d2h.add(d_corrupt.data(), &h_corrupt, sizeof(uint32_t));
  final_d2h.flush_sync(launch_copy_dec, stream, temp_mr);

  CUDF_EXPECTS(h_corrupt == 0u,
               "colpack::assemble_and_decode: malformed FOR256 or dictionary payload");
  for (size_t i = 0; i < lz4_bn; ++i) {
    CUDF_EXPECTS(h_dec_st[i] == nvcompSuccess && h_dec_act[i] == h_lz4_os[i],
                 "colpack::assemble_and_decode: nvCOMP ANS decompression error or size mismatch");
  }

  colpack_assemble_result result(std::move(shared_buf));
  result.column_views.reserve(ncols);
  auto const* const_sb = static_cast<uint8_t const*>(result.shared_buffer.data());

  for (uint32_t c = 0; c < ncols; ++c) {
    auto const dtype         = col_types[c];
    cudf::size_type const nc = static_cast<cudf::size_type>(h_col_null_counts[c]);
    auto const* const nmask =
      (nc > 0) ? reinterpret_cast<cudf::bitmask_type const*>(const_sb + col_val_off[c]) : nullptr;
    if (dtype.id() == cudf::type_id::STRING) {
      std::vector<cudf::column_view> children;
      children.emplace_back(cudf::data_type{cudf::type_id::INT32},
                            static_cast<cudf::size_type>(total_rows + 1u),
                            const_sb + col_offs_off[c],
                            nullptr,
                            0);
      void const* chars_ptr = (h_str_tot_ch64[static_cast<size_t>(col_to_str_idx[c])] > 0ULL)
                                ? (const_sb + col_data_off[c])
                                : nullptr;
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

colpack_assemble_result assemble_and_decode_from_device(uint8_t const* h_data,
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
                 "colpack::assemble_and_decode: invalid frame offsets");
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

colpack_assemble_result decode_device_buffers(std::vector<uint8_t const*> const& d_bufs,
                                              std::vector<size_t> const& d_lens,
                                              std::vector<cudf::data_type> const& dtypes,
                                              cuda::stream_ref stream,
                                              rmm::device_async_resource_ref mr)
{
  SRJ_FUNC_RANGE();
  CUDF_EXPECTS(d_bufs.size() == d_lens.size(), "colpack::decode_device_buffers: size mismatch");
  size_t const nbuf       = d_bufs.size();
  size_t const ncols      = dtypes.size();
  size_t const hdr_stride = sizeof(ColPackHeader) + ncols * sizeof(ShufColMeta);
  if (nbuf == 0u || ncols == 0u) { return build_empty_result(dtypes, stream, mr); }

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
    d_src_all     = d_bufs[0];
    d_src_len     = d_lens[0];
    frame_offs[0] = 0;
    copy_async(h_hdrs.data(), d_bufs[0], std::min(d_lens[0], hdr_stride), stream);
    stream.sync();
  } else {
    d_staged.resize(total_staged, stream);
    auto* d_dst = static_cast<uint8_t*>(d_staged.data());
    rmm::device_buffer d_hdrs(nbuf * hdr_stride, stream, temp_mr);
    auto* d_hdr_base = static_cast<uint8_t*>(d_hdrs.data());
    CUDF_CUDA_TRY(cudaMemsetAsync(d_hdr_base, 0, d_hdrs.size(), stream.get()));
    std::vector<ChunkCopyTask> tasks;
    tasks.reserve(nbuf * 2u);
    constexpr size_t kCopyChunk = 65536u;
    for (size_t i = 0; i < nbuf; ++i) {
      if (d_lens[i] == 0u) { continue; }
      for (size_t off = 0u; off < d_lens[i]; off += kCopyChunk) {
        uint32_t const sz = static_cast<uint32_t>(std::min(kCopyChunk, d_lens[i] - off));
        tasks.push_back({d_bufs[i] + off, d_dst + frame_offs[i] + off, sz, 0u});
      }
      uint32_t const hsz = static_cast<uint32_t>(std::min(d_lens[i], hdr_stride));
      tasks.push_back({d_bufs[i], d_hdr_base + i * hdr_stride, hsz, 0u});
    }
    auto d_tasks = to_device_async(tasks, stream, temp_mr);
    if (!tasks.empty()) {
      copy_chunk_tasks_dec_kernel<<<static_cast<uint32_t>(tasks.size()), 256, 0, stream.get()>>>(
        d_tasks.data(), static_cast<uint32_t>(tasks.size()));
    }
    copy_async(h_hdrs.data(), d_hdr_base, h_hdrs.size(), stream);
    stream.sync();
    d_src_all = d_dst;
  }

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

}  // namespace spark_rapids_jni::colpack
