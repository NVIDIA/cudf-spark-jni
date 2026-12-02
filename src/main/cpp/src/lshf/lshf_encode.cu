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

#include "lshf_encode_kernels.cuh"
#include "lshf_format.cuh"
#include "lshf_shuffle.hpp"
#include "nvtx_ranges.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/strings/strings_column_view.hpp>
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
#include <vector>

namespace spark_rapids_jni::lshf {

using namespace detail;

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

bool is_column_supported(cudf::column_view const& col) noexcept
{
  if (!is_type_supported(col.type())) { return false; }
  if (col.type().id() == cudf::type_id::STRING) {
    if (col.size() == 0) { return true; }
    if (col.num_children() < 1) { return false; }
    cudf::strings_column_view const scv(col);
    return scv.offsets().type().id() == cudf::type_id::INT32;
  }
  if (col.type().id() == cudf::type_id::DICTIONARY32) {
    if (col.size() == 0) { return true; }
    if (col.num_children() < 2) { return false; }
    cudf::dictionary_column_view const dcv(col);
    if (dcv.keys().type().id() != cudf::type_id::STRING ||
        dcv.indices().type().id() != cudf::type_id::INT32) {
      return false;
    }
    if (dcv.keys_size() > 0) {
      cudf::strings_column_view const ksv(dcv.keys());
      if (ksv.offsets().type().id() != cudf::type_id::INT32) { return false; }
    }
    return true;
  }
  return true;
}

bool is_table_supported(cudf::table_view const& table) noexcept
{
  if (table.num_columns() <= 0) { return false; }
  for (cudf::size_type c = 0; c < table.num_columns(); ++c) {
    if (!is_column_supported(table.column(c))) { return false; }
  }
  return true;
}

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
    CUDF_EXPECTS(
      is_column_supported(cv),
      "lshf::split_and_encode: unsupported column type, string offset width, or dictionary keys");
  }

  if (nrows == 0u) {
    rmm::device_uvector<int64_t> empty_offs(n_parts + 1u, stream, mr);
    CUDF_CUDA_TRY(
      cudaMemsetAsync(empty_offs.data(), 0, (n_parts + 1u) * sizeof(int64_t), stream.get()));
    stream.sync();
    return {std::make_unique<rmm::device_buffer>(0u, stream, mr), std::move(empty_offs)};
  }

  auto temp_mr = cudf::get_current_device_resource_ref();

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

    rmm::device_uvector<int64_t> d_mins;
    rmm::device_uvector<uint8_t> d_bws;
    rmm::device_uvector<uint32_t> d_word_offs;
    std::vector<uint32_t> h_word_offs;

    rmm::device_uvector<int64_t> d_alp_q;
    uint32_t alp_exp{0u};

    std::unique_ptr<cudf::column> dict_col;
    std::unique_ptr<cudf::column> decoded_str_col;
    uint32_t dict_size{0u};
    uint32_t key_bytes{0u};
    std::vector<uint8_t> h_dict_blob;

    std::vector<int32_t> h_str_part_chars;
    std::vector<int32_t> h_str_part_starts;

    std::vector<uint64_t> h_lz4_src_offs;
    std::vector<uint64_t> h_lz4_comp_szs;

    std::vector<uint64_t> part_payload_sz;
    std::vector<uint32_t> part_null_sz;

    ColWork(cuda::stream_ref s, rmm::device_async_resource_ref m)
      : d_mins(0, s, m), d_bws(0, s, m), d_word_offs(0, s, m), d_alp_q(0, s, m)
    {
    }

    void release_for_buffers(cuda::stream_ref s)
    {
      d_mins.resize(0, s);
      d_mins.shrink_to_fit(s);
      d_bws.resize(0, s);
      d_bws.shrink_to_fit(s);
      d_word_offs.resize(0, s);
      d_word_offs.shrink_to_fit(s);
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
          w.part_null_sz[p] = ((h_part_len[p] + 31u) >> 5) * sizeof(cudf::bitmask_type);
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
      uint32_t const b0     = h_part_blk_start[p];
      uint32_t const nw     = w.h_word_offs[b0 + nc] - w.h_word_offs[b0];
      For256Layout const fl = For256Layout::compute(nc);
      out_sz[p] = prefix_bytes + fl.off_pack + static_cast<size_t>(nw) * sizeof(uint64_t);
      tot += out_sz[p];
    }
    return tot;
  };

  // Stage 1: Probe FOR stats, dense float ALP candidates, string cardinality, and string bounds.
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

  std::vector<uint32_t> h_alp_ok(alp_cand_cols.size() * 5u, 0u);
  rmm::device_uvector<uint32_t> d_alp_ok(alp_cand_cols.size() * 5u, stream, temp_mr);
  if (!alp_cand_cols.empty()) {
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

  std::vector<int32_t> h_dict32_kb(dict32_cols.size(), -1);
  for (size_t i = 0; i < dict32_cols.size(); ++i) {
    uint32_t const c = dict32_cols[i];
    cudf::dictionary_column_view const dcv(table.column(static_cast<cudf::size_type>(c)));
    uint32_t const ds = static_cast<uint32_t>(dcv.keys_size());
    if (ds > 0u && ds <= kMaxDictSize) {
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

  // Release Stage-1 probe scratch buffers immediately.
  d_alp_ok.resize(0, stream);
  d_alp_ok.shrink_to_fit(stream);
  d_str_probes.resize(0, stream);
  d_str_probes.shrink_to_fit(stream);
  d_str_probe_dist.resize(0, stream);
  d_str_probe_dist.shrink_to_fit(stream);
  d_str_probe_kb.resize(0, stream);
  d_str_probe_kb.shrink_to_fit(stream);
  d_all_str_chars.resize(0, stream);
  d_all_str_chars.shrink_to_fit(stream);
  d_all_str_starts.resize(0, stream);
  d_all_str_starts.shrink_to_fit(stream);

  for (uint32_t const c : phase1_for_cols) {
    ColWork& w = works[c];
    std::vector<uint64_t> for_sz;
    size_t const tot_for = compute_for_part_sizes(w, 0u, for_sz);
    size_t const tot_raw = static_cast<size_t>(nrows) * w.elem_size;
    if (tot_for < tot_raw) {
      w.part_payload_sz = std::move(for_sz);
    } else {
      w.enc = ShufEnc::RAW_FIXED;
      w.release_for_buffers(stream);
      for (size_t p = 0; p < n_parts; ++p) {
        w.part_payload_sz[p] = static_cast<size_t>(h_part_len[p]) * w.elem_size;
      }
    }
  }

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

  // Stage 2: Select encodings (ALP full verification, dictionary encode, batched nvCOMP LZ4).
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

  // Batched nvCOMP LZ4 across DECIMAL128, nullable floats, and non-dictionary strings.
  // Output staging allocates per-chunk max output prefix sums O(total_raw_b) to bound peak memory
  // under skewed partitions.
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

  if (!alp_runs.empty() || !dict_final_cols.empty() || launched_lz4) { stream.sync(); }

  // Release temporary Stage-2 scratch buffers before allocating final output.
  d_alp_mis.resize(0, stream);
  d_alp_mis.shrink_to_fit(stream);
  d_lz4_tmp = rmm::device_buffer(0u, stream, temp_mr);
  d_lz4_ip.resize(0, stream);
  d_lz4_ip.shrink_to_fit(stream);
  d_lz4_is.resize(0, stream);
  d_lz4_is.shrink_to_fit(stream);
  d_lz4_op.resize(0, stream);
  d_lz4_op.shrink_to_fit(stream);
  d_lz4_os.resize(0, stream);
  d_lz4_os.shrink_to_fit(stream);
  d_lz4_st.resize(0, stream);
  d_lz4_st.shrink_to_fit(stream);

  for (size_t i = 0; i < alp_runs.size(); ++i) {
    uint32_t const c = alp_runs[i].col;
    ColWork& w       = works[c];
    bool accepted    = false;
    if (h_alp_mis[i] == 0u) {
      std::vector<uint64_t> cand_sz;
      size_t const tot_alp = compute_for_part_sizes(w, 0u, cand_sz);
      size_t const tot_raw = static_cast<size_t>(nrows) * w.elem_size;
      if (tot_alp * 100u < tot_raw * 85u) {
        w.enc             = ShufEnc::FLOAT_ALP;
        w.alp_exp         = alp_runs[i].exp;
        w.part_payload_sz = std::move(cand_sz);
        accepted          = true;
      }
    }
    if (!accepted) {
      w.d_alp_q.resize(0, stream);
      w.d_alp_q.shrink_to_fit(stream);
      w.release_for_buffers(stream);
    }
  }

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
      w.release_for_buffers(stream);
    }
  }

  bool any_lz4_kept = false;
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
        any_lz4_kept = true;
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
  if (!any_lz4_kept) { d_all_lz4_comp = rmm::device_buffer(0u, stream, temp_mr); }

  // Stage 3: Plan partition layout, allocate final output buffer, zero padding, and pack directly.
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
  // Zero output allocation so alignment gaps and bitmask padding bytes never carry uninitialized
  // GPU memory across the wire.
  CUDF_CUDA_TRY(cudaMemsetAsync(d_base, 0, d_data->size(), stream.get()));

  rmm::device_uvector<int64_t> d_offs(n_parts + 1u, stream, mr);
  CUDF_CUDA_TRY(cudaMemcpyAsync(d_offs.data(),
                                h_part_offsets.data(),
                                (n_parts + 1u) * sizeof(int64_t),
                                cudaMemcpyDefault,
                                stream.get()));

  size_t const hdr_stride = kudo_hdr + sizeof(LshfHeader) + ncols * sizeof(ShufColMeta);
  std::vector<uint8_t> h_hdrs(n_parts * hdr_stride, 0u);
  for (size_t p = 0; p < n_parts; ++p) {
    if (h_part_len[p] == 0u) { continue; }
    uint8_t* hp = h_hdrs.data() + p * hdr_stride;
    size_t const lshf_bytes =
      static_cast<size_t>(h_part_offsets[p + 1u] - h_part_offsets[p]) - kudo_hdr;
    if (include_kudo_header) {
      write_be32(hp + 0, kKudoLshfMagic);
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

}  // namespace spark_rapids_jni::lshf
