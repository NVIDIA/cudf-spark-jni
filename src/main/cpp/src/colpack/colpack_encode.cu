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

#include "colpack_encode_kernels.cuh"
#include "colpack_format.cuh"
#include "colpack_shuffle.hpp"
#include "nvtx_ranges.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/strings/strings_column_view.hpp>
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
#include <vector>

namespace spark_rapids_jni::colpack {

using namespace detail;

bool is_type_supported(cudf::data_type dtype) noexcept
{
  return dtype.id() != cudf::type_id::EMPTY && dtype.id() != cudf::type_id::DICTIONARY32 &&
         (cudf::is_fixed_width(dtype) || dtype.id() == cudf::type_id::STRING);
}

bool is_column_supported(cudf::column_view const& col) noexcept
{
  if (!is_type_supported(col.type())) { return false; }
  if (col.type().id() == cudf::type_id::STRING && col.size() > 0) {
    if (col.num_children() < 1) { return false; }
    cudf::strings_column_view const scv(col);
    return scv.offsets().type().id() == cudf::type_id::INT32;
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

colpack_split_result split_and_encode(cudf::table_view const& table,
                                      std::vector<cudf::size_type> const& splits,
                                      bool include_kudo_header,
                                      cuda::stream_ref stream,
                                      rmm::device_async_resource_ref mr)
{
  SRJ_FUNC_RANGE();

  CUDF_EXPECTS(table.num_columns() > 0, "colpack::split_and_encode: table has no columns");
  uint32_t const ncols  = static_cast<uint32_t>(table.num_columns());
  uint32_t const nrows  = static_cast<uint32_t>(table.num_rows());
  size_t const n_parts  = splits.size() + 1u;
  size_t const kudo_hdr = include_kudo_header ? kudo_header_size(ncols) : 0u;

  cudf::size_type prev_sp = 0;
  for (auto const sp : splits) {
    CUDF_EXPECTS(sp >= prev_sp && sp <= table.num_rows(),
                 "colpack::split_and_encode: split index out of range or unsorted");
    prev_sp = sp;
  }
  for (uint32_t c = 0; c < ncols; ++c) {
    CUDF_EXPECTS(is_column_supported(table.column(static_cast<cudf::size_type>(c))),
                 "colpack::split_and_encode: unsupported column type or 64-bit string offsets");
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
      h_blk_row_start.push_back(rs);
      h_blk_row_len.push_back(static_cast<uint16_t>(std::min<uint32_t>(kShufBlkSize, end - rs)));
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
  copy_async(d_layout.data(), h_layout.data(), lay_sz, stream);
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
    cudf::type_id tid{};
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
    uint32_t dict_size{0u};
    std::vector<uint8_t> h_dict_blob;

    std::vector<int32_t> h_str_part_chars;
    std::vector<int32_t> h_str_part_starts;

    std::vector<uint64_t> h_lz4_comp_szs;
    std::vector<uint32_t> h_lz4_first_sub;
    std::vector<uint32_t> h_lz4_num_sub;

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
    w.tid         = cv.type().id();
    w.scale       = static_cast<int8_t>(cv.type().scale());
    w.has_nulls   = (cv.nullable() && cv.null_count() > 0);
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

  auto launch_copy_enc = [&](ChunkCopyTask const* d_tasks, uint32_t n) {
    if (n > 0u) { copy_chunk_tasks_enc_kernel<<<n, 256, 0, stream.get()>>>(d_tasks, n); }
  };

  auto launch_for_stats = [&]<typename T>(
                            ColWork& w, T const* d_in, cudf::column_view const& cv, D2HBatch& d2h) {
    w.d_mins.resize(total_blks, stream);
    w.d_bws.resize(total_blks, stream);
    w.d_word_offs.resize(stride_wo, stream);
    if (total_blks > 0u) {
      batched_for256_stats_kernel<T>
        <<<total_blks, 256, 0, stream.get()>>>(d_in,
                                               w.has_nulls ? cv.null_mask() : nullptr,
                                               cv.offset(),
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
    d2h.add_vec(w.d_word_offs, w.h_word_offs);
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
  std::vector<uint32_t> str_probe_cols;
  std::vector<uint32_t> str_cols;
  std::vector<uint32_t> h_alp_ok;
  std::vector<uint32_t> h_str_probe_dist;
  std::vector<uint32_t> h_str_probe_kb;

  {
    D2HBatch s1_d2h;
    for (uint32_t c = 0; c < ncols; ++c) {
      ColWork& w    = works[c];
      auto const cv = table.column(static_cast<cudf::size_type>(c));
      if (is_for_supported_type(w.tid)) {
        w.enc       = ShufEnc::FOR_BITPACK;
        w.elem_size = static_cast<uint32_t>(cudf::size_of(cv.type()));
        dispatch_for_type(w.tid, [&]<typename T>() {
          launch_for_stats.template operator()<T>(
            w, static_cast<T const*>(cv.head()) + cv.offset(), cv, s1_d2h);
        });
        phase1_for_cols.push_back(c);
      } else if (w.tid == cudf::type_id::STRING) {
        w.enc = ShufEnc::RAW_STRING;
        str_cols.push_back(c);
        if (nrows >= 256u) { str_probe_cols.push_back(c); }
      } else {
        w.enc       = ShufEnc::RAW_FIXED;
        w.elem_size = static_cast<uint32_t>(cudf::size_of(cv.type()));
        for (size_t p = 0; p < n_parts; ++p) {
          w.part_payload_sz[p] = static_cast<size_t>(h_part_len[p]) * w.elem_size;
        }
        if (cudf::is_floating_point(cv.type()) && nrows >= 1024u && !w.has_nulls) {
          alp_cand_cols.push_back(c);
        }
      }
    }

    rmm::device_uvector<uint32_t> d_alp_ok(alp_cand_cols.size() * 5u, stream, temp_mr);
    if (!alp_cand_cols.empty()) {
      for (size_t i = 0; i < alp_cand_cols.size(); ++i) {
        auto const cv = table.column(static_cast<cudf::size_type>(alp_cand_cols[i]));
        dispatch_float_type(works[alp_cand_cols[i]].tid, [&]<typename FT>() {
          float_alp_probe_kernel<FT><<<1, 256, 0, stream.get()>>>(
            static_cast<FT const*>(cv.head()) + cv.offset(), nrows, d_alp_ok.data() + i * 5u);
        });
      }
      s1_d2h.add_vec(d_alp_ok, h_alp_ok);
    }

    rmm::device_uvector<StrProbeDesc> d_str_probes(0, stream, temp_mr);
    rmm::device_uvector<uint32_t> d_str_probe_dist(str_probe_cols.size(), stream, temp_mr);
    rmm::device_uvector<uint32_t> d_str_probe_kb(str_probe_cols.size(), stream, temp_mr);
    if (!str_probe_cols.empty()) {
      std::vector<StrProbeDesc> h_descs(str_probe_cols.size());
      for (size_t i = 0; i < str_probe_cols.size(); ++i) {
        uint32_t const c = str_probe_cols[i];
        auto const cv    = table.column(static_cast<cudf::size_type>(c));
        cudf::strings_column_view const scv(cv);
        h_descs[i] = {scv.offsets().data<int32_t>(),
                      scv.chars_begin(stream),
                      works[c].has_nulls ? cv.null_mask() : nullptr,
                      static_cast<uint32_t>(cv.offset()),
                      nrows};
      }
      d_str_probes = to_device_async(h_descs, stream, temp_mr);
      string_dict_probe_kernel<<<static_cast<uint32_t>(str_probe_cols.size()),
                                 256,
                                 0,
                                 stream.get()>>>(d_str_probes.data(),
                                                 static_cast<uint32_t>(str_probe_cols.size()),
                                                 d_str_probe_dist.data(),
                                                 d_str_probe_kb.data());
      s1_d2h.add_vec(d_str_probe_dist, h_str_probe_dist);
      s1_d2h.add_vec(d_str_probe_kb, h_str_probe_kb);
    }

    rmm::device_uvector<int32_t> d_str_chars(str_cols.size() * n_parts, stream, temp_mr);
    rmm::device_uvector<int32_t> d_str_starts(str_cols.size() * n_parts, stream, temp_mr);
    std::vector<int32_t> h_str_chars;
    std::vector<int32_t> h_str_starts;
    if (!str_cols.empty()) {
      uint32_t const gpb = (static_cast<uint32_t>(n_parts) + 255u) / 256u;
      for (size_t i = 0; i < str_cols.size(); ++i) {
        auto const cv = table.column(static_cast<cudf::size_type>(str_cols[i]));
        cudf::strings_column_view const scv(cv);
        gather_str_boundary_offs_kernel<<<gpb, 256, 0, stream.get()>>>(
          scv.offsets().data<int32_t>(),
          static_cast<uint32_t>(cv.offset()),
          d_part_start,
          d_part_len,
          d_str_chars.data() + i * n_parts,
          d_str_starts.data() + i * n_parts,
          static_cast<uint32_t>(n_parts));
      }
      s1_d2h.add_vec(d_str_chars, h_str_chars);
      s1_d2h.add_vec(d_str_starts, h_str_starts);
    }

    s1_d2h.flush_sync(launch_copy_enc, stream, temp_mr);

    for (size_t i = 0; i < str_cols.size(); ++i) {
      ColWork& w = works[str_cols[i]];
      w.h_str_part_chars.assign(h_str_chars.begin() + static_cast<ptrdiff_t>(i * n_parts),
                                h_str_chars.begin() + static_cast<ptrdiff_t>((i + 1u) * n_parts));
      w.h_str_part_starts.assign(h_str_starts.begin() + static_cast<ptrdiff_t>(i * n_parts),
                                 h_str_starts.begin() + static_cast<ptrdiff_t>((i + 1u) * n_parts));
      for (size_t p = 0; p < n_parts; ++p) {
        if (h_part_len[p] > 0u) {
          w.part_payload_sz[p] = static_cast<size_t>(h_part_len[p] + 1u) * sizeof(int32_t) +
                                 static_cast<size_t>(w.h_str_part_chars[p]);
        }
      }
    }
  }  // Stage-1 probe buffers freed automatically on scope exit.

  for (uint32_t const c : phase1_for_cols) {
    ColWork& w = works[c];
    std::vector<uint64_t> for_sz;
    if (compute_for_part_sizes(w, 0u, for_sz) < static_cast<size_t>(nrows) * w.elem_size) {
      w.part_payload_sz = std::move(for_sz);
    } else {
      w.enc = ShufEnc::RAW_FIXED;
      w.release_for_buffers(stream);
      for (size_t p = 0; p < n_parts; ++p) {
        w.part_payload_sz[p] = static_cast<size_t>(h_part_len[p]) * w.elem_size;
      }
    }
  }

  // Stage 2: Select encodings (ALP full verification, dictionary encode, batched 64 KiB LZ4).
  rmm::device_buffer d_all_lz4_comp(0u, stream, temp_mr);
  std::vector<uint64_t> h_lz4_out_offs;
  std::vector<size_t> h_lz4_os;
  {
    struct AlpRun {
      uint32_t col;
      uint32_t exp;
    };
    std::vector<AlpRun> alp_runs;
    for (size_t i = 0; i < alp_cand_cols.size(); ++i) {
      for (uint32_t e = 0u; e < 5u; ++e) {
        if (h_alp_ok[i * 5u + e] != 0u) {
          alp_runs.push_back({alp_cand_cols[i], e});
          break;
        }
      }
    }

    D2HBatch s2_d2h;

    rmm::device_uvector<uint32_t> d_alp_mis(alp_runs.size(), stream, temp_mr);
    std::vector<uint32_t> h_alp_mis;
    if (!alp_runs.empty()) {
      CUDF_CUDA_TRY(
        cudaMemsetAsync(d_alp_mis.data(), 0, alp_runs.size() * sizeof(uint32_t), stream.get()));
      uint32_t const g_alp = std::min<uint32_t>((nrows + 255u) / 256u, 4096u);
      for (size_t i = 0; i < alp_runs.size(); ++i) {
        ColWork& w       = works[alp_runs[i].col];
        auto const cv    = table.column(static_cast<cudf::size_type>(alp_runs[i].col));
        double const fac = alp_factor_for_exp(alp_runs[i].exp);
        w.d_alp_q.resize(nrows, stream);
        dispatch_float_type(w.tid, [&]<typename FT>() {
          float_alp_encode_kernel<FT>
            <<<g_alp, 256, 0, stream.get()>>>(static_cast<FT const*>(cv.head()) + cv.offset(),
                                              nrows,
                                              fac,
                                              w.d_alp_q.data(),
                                              d_alp_mis.data() + i);
        });
        launch_for_stats.template operator()<int64_t>(w, w.d_alp_q.data(), cv, s2_d2h);
      }
      s2_d2h.add_vec(d_alp_mis, h_alp_mis);
    }

    std::vector<uint32_t> dict_final_cols;
    std::vector<uint32_t> dict_cand_cols;
    for (size_t i = 0; i < str_probe_cols.size(); ++i) {
      if (h_str_probe_dist[i] > 0u && h_str_probe_dist[i] <= kProbeMaxDist &&
          h_str_probe_kb[i] <= kMaxDictBytes) {
        uint32_t const c = str_probe_cols[i];
        auto dc          = cudf::dictionary::encode(table.column(static_cast<cudf::size_type>(c)),
                                           cudf::data_type{cudf::type_id::INT32},
                                           stream,
                                           temp_mr);
        cudf::dictionary_column_view const dcv(dc->view());
        if (dcv.keys_size() > 0 && static_cast<uint32_t>(dcv.keys_size()) <= kMaxDictSize) {
          works[c].dict_col = std::move(dc);
          dict_cand_cols.push_back(c);
        }
      }
    }
    if (!dict_cand_cols.empty()) {
      std::vector<int32_t> h_dict_kb(dict_cand_cols.size(), 0);
      D2HBatch dict_kb_d2h;
      for (size_t i = 0; i < dict_cand_cols.size(); ++i) {
        cudf::dictionary_column_view const dcv(works[dict_cand_cols[i]].dict_col->view());
        cudf::strings_column_view const ksv(dcv.keys());
        dict_kb_d2h.add(
          ksv.offsets().data<int32_t>() + dcv.keys_size(), &h_dict_kb[i], sizeof(int32_t));
      }
      dict_kb_d2h.flush_sync(launch_copy_enc, stream, temp_mr);
      for (size_t i = 0; i < dict_cand_cols.size(); ++i) {
        uint32_t const c = dict_cand_cols[i];
        if (h_dict_kb[i] >= 0 && static_cast<uint32_t>(h_dict_kb[i]) <= kMaxDictBytes) {
          ColWork& w    = works[c];
          auto const cv = table.column(static_cast<cudf::size_type>(c));
          cudf::dictionary_column_view const dcv(w.dict_col->view());
          cudf::strings_column_view const ksv(dcv.keys());
          uint32_t const ds = static_cast<uint32_t>(dcv.keys_size());
          uint32_t const kb = static_cast<uint32_t>(h_dict_kb[i]);
          w.enc             = ShufEnc::DICT_BITPACK;
          w.dict_size       = ds;
          size_t const o_do = sizeof(DictPayloadHeader);
          size_t const o_dc = o_do + static_cast<size_t>(ds + 1u) * sizeof(int32_t);
          size_t const o_cd = align8(o_dc + kb);
          w.h_dict_blob.assign(o_cd, 0u);
          DictPayloadHeader const dh{ds, kb, o_cd};
          std::memcpy(w.h_dict_blob.data(), &dh, sizeof(dh));
          s2_d2h.add(ksv.offsets().data<int32_t>(),
                     w.h_dict_blob.data() + o_do,
                     static_cast<size_t>(ds + 1u) * sizeof(int32_t));
          s2_d2h.add(ksv.chars_begin(stream), w.h_dict_blob.data() + o_dc, kb);
          launch_for_stats.template operator()<int32_t>(
            w, dcv.indices().data<int32_t>() + dcv.offset(), cv, s2_d2h);
          dict_final_cols.push_back(c);
        } else {
          works[c].dict_col.reset();
        }
      }
    }

    struct AnsPartGroup {
      uint32_t c;
      size_t p;
      uint32_t first_job;
      uint32_t num_sub;
      size_t raw_bytes;
    };
    std::vector<AnsPartGroup> lz4_groups;
    std::vector<void const*> h_lz4_in_ptrs;
    std::vector<size_t> h_lz4_in_szs;
    std::vector<nvcompStatus_t> h_lz4_st;
    rmm::device_buffer d_ans_in_stage(0u, stream, temp_mr);
    rmm::device_uvector<ChunkCopyTask> d_ans_stage_tasks(0, stream, temp_mr);
    rmm::device_uvector<void const*> d_lz4_ip(0, stream, temp_mr);
    rmm::device_uvector<size_t> d_lz4_is(0, stream, temp_mr);
    rmm::device_uvector<void*> d_lz4_op(0, stream, temp_mr);
    rmm::device_uvector<size_t> d_lz4_os(0, stream, temp_mr);
    rmm::device_uvector<nvcompStatus_t> d_lz4_st(0, stream, temp_mr);
    rmm::device_buffer d_lz4_tmp(0u, stream, temp_mr);
    bool launched_lz4 = false;

    size_t max_chunk_b = 0u;
    size_t total_raw_b = 0u;
    auto push_lz4_part = [&](uint32_t c, size_t p, uint8_t const* base_ptr, size_t rb) {
      uint32_t const first_job = static_cast<uint32_t>(h_lz4_in_ptrs.size());
      uint32_t n_sub           = 0u;
      for (size_t off = 0u; off < rb; off += kAnsSubChunkBytes) {
        size_t const sub_sz = std::min(kAnsSubChunkBytes, rb - off);
        h_lz4_in_ptrs.push_back(base_ptr + off);
        h_lz4_in_szs.push_back(sub_sz);
        max_chunk_b = std::max(max_chunk_b, sub_sz);
        ++n_sub;
      }
      lz4_groups.push_back({c, p, first_job, n_sub, rb});
      total_raw_b += rb;
    };

    for (uint32_t c = 0; c < ncols; ++c) {
      ColWork const& w      = works[c];
      bool const is_str_lz4 = (w.enc == ShufEnc::RAW_STRING && !w.h_str_part_chars.empty());
      bool const is_fix_lz4 = (w.tid == cudf::type_id::DECIMAL128) ||
                              (cudf::is_floating_point(cudf::data_type{w.tid}) && w.has_nulls);
      if (!is_str_lz4 && !is_fix_lz4) { continue; }
      auto const cv = table.column(static_cast<cudf::size_type>(c));
      if (is_str_lz4) {
        cudf::strings_column_view const scv(cv);
        auto const* ch_base = reinterpret_cast<uint8_t const*>(scv.chars_begin(stream));
        for (size_t p = 0; p < n_parts; ++p) {
          size_t const rb = static_cast<size_t>(w.h_str_part_chars[p]);
          if (h_part_len[p] > 0u && rb >= kMinAnsChunkBytes) {
            push_lz4_part(c, p, ch_base + w.h_str_part_starts[p], rb);
          }
        }
      } else {
        auto const* col_base =
          static_cast<uint8_t const*>(cv.head()) + static_cast<size_t>(cv.offset()) * w.elem_size;
        for (size_t p = 0; p < n_parts; ++p) {
          size_t const rb = static_cast<size_t>(h_part_len[p]) * w.elem_size;
          if (rb >= kMinAnsChunkBytes) {
            push_lz4_part(c, p, col_base + static_cast<size_t>(h_part_start[p]) * w.elem_size, rb);
          }
        }
      }
    }

    if (!h_lz4_in_ptrs.empty() && total_raw_b >= kMinAnsTotalBytes) {
      size_t const bn                     = h_lz4_in_ptrs.size();
      nvcompBatchedANSCompressOpts_t opts = nvcompBatchedANSCompressDefaultOpts;
      opts.states_per_lane                = 1u;
      size_t temp_b                       = 0u;
      bool sizes_ok =
        (nvcompBatchedANSCompressGetTempSize(
           bn, max_chunk_b, opts, &temp_b, total_raw_b, stream.get()) == nvcompSuccess);
      h_lz4_out_offs.resize(bn);
      size_t total_out_cap = 0u;
      for (size_t i = 0; sizes_ok && i < bn; ++i) {
        size_t chunk_max = 0u;
        if (nvcompBatchedANSCompressGetMaxOutputChunkSize(h_lz4_in_szs[i], opts, &chunk_max) !=
            nvcompSuccess) {
          sizes_ok = false;
          break;
        }
        h_lz4_out_offs[i] = total_out_cap;
        total_out_cap += static_cast<size_t>(align16(chunk_max));
      }
      if (sizes_ok && total_out_cap > 0u) {
        // nvCOMP rANS requires 16-byte alignment on input and output chunk pointers.
        // DECIMAL128 slices are natively 16B-aligned; stage only unaligned slices into one buffer.
        size_t in_stage_bytes = 0u;
        for (size_t i = 0; i < bn; ++i) {
          if ((reinterpret_cast<uintptr_t>(h_lz4_in_ptrs[i]) & 15u) != 0u) {
            in_stage_bytes += static_cast<size_t>(align16(h_lz4_in_szs[i]));
          }
        }
        if (in_stage_bytes > 0u) {
          d_ans_in_stage = rmm::device_buffer(in_stage_bytes, stream, temp_mr);
          auto* st_base  = static_cast<uint8_t*>(d_ans_in_stage.data());
          std::vector<ChunkCopyTask> h_st_tasks;
          size_t st_cur = 0u;
          for (size_t i = 0; i < bn; ++i) {
            if ((reinterpret_cast<uintptr_t>(h_lz4_in_ptrs[i]) & 15u) != 0u) {
              uint8_t* dst = st_base + st_cur;
              h_st_tasks.push_back({static_cast<uint8_t const*>(h_lz4_in_ptrs[i]),
                                    dst,
                                    static_cast<uint32_t>(h_lz4_in_szs[i]),
                                    0u});
              h_lz4_in_ptrs[i] = dst;
              st_cur += static_cast<size_t>(align16(h_lz4_in_szs[i]));
            }
          }
          d_ans_stage_tasks = to_device_async(h_st_tasks, stream, temp_mr);
          copy_chunk_tasks_enc_kernel<<<static_cast<uint32_t>(h_st_tasks.size()),
                                        256,
                                        0,
                                        stream.get()>>>(d_ans_stage_tasks.data(),
                                                        static_cast<uint32_t>(h_st_tasks.size()));
        }

        d_all_lz4_comp = rmm::device_buffer(total_out_cap, stream, temp_mr);
        std::vector<void*> h_out_ptrs(bn);
        auto* comp_base = static_cast<uint8_t*>(d_all_lz4_comp.data());
        for (size_t i = 0; i < bn; ++i) {
          h_out_ptrs[i] = comp_base + h_lz4_out_offs[i];
        }
        d_lz4_ip  = to_device_async(h_lz4_in_ptrs, stream, temp_mr);
        d_lz4_is  = to_device_async(h_lz4_in_szs, stream, temp_mr);
        d_lz4_op  = to_device_async(h_out_ptrs, stream, temp_mr);
        d_lz4_os  = rmm::device_uvector<size_t>(bn, stream, temp_mr);
        d_lz4_st  = rmm::device_uvector<nvcompStatus_t>(bn, stream, temp_mr);
        d_lz4_tmp = rmm::device_buffer(std::max<size_t>(temp_b, 64u), stream, temp_mr);
        if (nvcompBatchedANSCompressAsync(d_lz4_ip.data(),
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
          s2_d2h.add_vec(d_lz4_os, h_lz4_os);
          s2_d2h.add_vec(d_lz4_st, h_lz4_st);
          launched_lz4 = true;
        }
      }
    }

    s2_d2h.flush_sync(launch_copy_enc, stream, temp_mr);

    for (size_t i = 0; i < alp_runs.size(); ++i) {
      ColWork& w    = works[alp_runs[i].col];
      bool accepted = false;
      if (h_alp_mis[i] == 0u) {
        std::vector<uint64_t> cand_sz;
        if (compute_for_part_sizes(w, 0u, cand_sz) * 100u <
            static_cast<size_t>(nrows) * w.elem_size * 85u) {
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
      size_t tot_raw_str    = 0u;
      for (size_t p = 0; p < n_parts; ++p) {
        tot_raw_str += w.part_payload_sz[p];
      }
      if (tot_dict < tot_raw_str) {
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
      std::vector<size_t> col_raw(ncols, 0u), col_comp(ncols, 0u);
      std::vector<size_t> grp_comp_sz(lz4_groups.size(), 0u);
      for (size_t g = 0; g < lz4_groups.size(); ++g) {
        auto const& grp = lz4_groups[g];
        bool ok         = true;
        size_t sum_c =
          (grp.num_sub > 1u) ? (static_cast<size_t>(grp.num_sub) * sizeof(uint32_t)) : 0u;
        for (uint32_t k = 0u; k < grp.num_sub; ++k) {
          size_t const ji = grp.first_job + k;
          if (h_lz4_st[ji] != nvcompSuccess || h_lz4_os[ji] == 0u ||
              h_lz4_os[ji] > static_cast<size_t>(UINT32_MAX)) {
            ok = false;
            break;
          }
          sum_c += h_lz4_os[ji];
        }
        col_raw[grp.c] += grp.raw_bytes;
        if (ok && sum_c < grp.raw_bytes) {
          grp_comp_sz[g] = sum_c;
          col_comp[grp.c] += sum_c;
        } else {
          col_comp[grp.c] += grp.raw_bytes;
        }
      }
      for (uint32_t c = 0; c < ncols; ++c) {
        if (col_raw[c] > 0u && col_comp[c] * 100u < col_raw[c] * 85u) {
          works[c].enc =
            (works[c].enc == ShufEnc::RAW_STRING) ? ShufEnc::STRING_ANS : ShufEnc::NVCOMP_ANS;
          works[c].h_lz4_comp_szs.assign(n_parts, 0u);
          works[c].h_lz4_first_sub.assign(n_parts, 0u);
          works[c].h_lz4_num_sub.assign(n_parts, 0u);
          any_lz4_kept = true;
        }
      }
      for (size_t g = 0; g < lz4_groups.size(); ++g) {
        if (grp_comp_sz[g] == 0u) { continue; }
        auto const& grp = lz4_groups[g];
        ColWork& w      = works[grp.c];
        if (w.enc != ShufEnc::NVCOMP_ANS && w.enc != ShufEnc::STRING_ANS) { continue; }
        w.h_lz4_comp_szs[grp.p]  = grp_comp_sz[g];
        w.h_lz4_first_sub[grp.p] = grp.first_job;
        w.h_lz4_num_sub[grp.p]   = grp.num_sub;
        w.part_payload_sz[grp.p] =
          (w.enc == ShufEnc::STRING_ANS)
            ? (static_cast<size_t>(h_part_len[grp.p] + 1u) * sizeof(int32_t) + grp_comp_sz[g])
            : grp_comp_sz[g];
      }
    }
    if (!any_lz4_kept) { d_all_lz4_comp = rmm::device_buffer(0u, stream, temp_mr); }
  }  // Stage-2 temporary scratch buffers freed automatically on scope exit.

  // Stage 3: Plan partition layout, allocate & zero output buffer(s), and pack directly.
  std::vector<int64_t> h_part_offsets(n_parts + 1u, 0);
  std::vector<size_t> h_part_frame_bytes(n_parts, 0u);
  std::vector<std::vector<uint64_t>> col_local_pay(ncols, std::vector<uint64_t>(n_parts, 0u));
  std::vector<std::vector<uint64_t>> col_local_null(ncols, std::vector<uint64_t>(n_parts, 0u));

  size_t total_out = 0u;
  for (size_t p = 0; p < n_parts; ++p) {
    h_part_offsets[p] = static_cast<int64_t>(total_out);
    if (h_part_len[p] == 0u) { continue; }
    size_t cur = static_cast<size_t>(align8(sizeof(ColPackHeader) + ncols * sizeof(ShufColMeta)));
    for (uint32_t c = 0; c < ncols; ++c) {
      col_local_pay[c][p] = cur;
      cur                 = static_cast<size_t>(align8(cur + works[c].part_payload_sz[p]));
      if (works[c].has_nulls) {
        col_local_null[c][p] = cur;
        cur                  = static_cast<size_t>(align8(cur + works[c].part_null_sz[p]));
      }
    }
    if (kudo_hdr > 0u) {
      CUDF_EXPECTS(
        cur <= static_cast<size_t>(INT32_MAX),
        "colpack::split_and_encode: single partition exceeds 2 GiB KudoTableHeader limit");
    }
    h_part_frame_bytes[p] = kudo_hdr + cur;
    total_out += h_part_frame_bytes[p];
  }
  h_part_offsets[n_parts] = static_cast<int64_t>(total_out);

  auto d_data  = std::make_unique<rmm::device_buffer>(std::max<size_t>(total_out, 8u), stream, mr);
  auto* d_base = static_cast<uint8_t*>(d_data->data());
  CUDF_CUDA_TRY(cudaMemsetAsync(d_base, 0, d_data->size(), stream.get()));
  auto d_offs = to_device_async(h_part_offsets, stream, mr);
  std::vector<uint8_t*> h_part_base_ptrs(n_parts, nullptr);
  for (size_t p = 0; p < n_parts; ++p) {
    if (h_part_frame_bytes[p] > 0u) { h_part_base_ptrs[p] = d_base + h_part_offsets[p]; }
  }

  size_t const hdr_stride = kudo_hdr + sizeof(ColPackHeader) + ncols * sizeof(ShufColMeta);
  std::vector<uint8_t> h_hdrs(n_parts * hdr_stride, 0u);
  for (size_t p = 0; p < n_parts; ++p) {
    if (h_part_len[p] == 0u) { continue; }
    uint8_t* hp                = h_hdrs.data() + p * hdr_stride;
    size_t const colpack_bytes = h_part_frame_bytes[p] - kudo_hdr;
    if (kudo_hdr > 0u) {
      write_be32(hp + 0, kKudoColPackMagic);
      write_be32(hp + 8, h_part_len[p]);
      write_be32(hp + 20, static_cast<uint32_t>(colpack_bytes));
      write_be32(hp + 24, ncols);
    }
    ColPackHeader const lh{kColPackMagic, h_part_len[p], ncols, kColPackVersion};
    std::memcpy(hp + kudo_hdr, &lh, sizeof(lh));
    for (uint32_t c = 0; c < ncols; ++c) {
      ColWork const& w = works[c];
      ShufColMeta m{};
      m.payload_offset = col_local_pay[c][p];
      m.payload_size   = w.part_payload_sz[p];
      m.null_offset    = w.has_nulls ? col_local_null[c][p] : 0ULL;
      m.null_size      = w.part_null_sz[p];
      m.has_nulls      = w.has_nulls ? 1u : 0u;
      m.scale          = w.scale;
      m.type_id        = static_cast<uint8_t>(w.tid);
      if (w.enc == ShufEnc::NVCOMP_ANS && w.h_lz4_comp_szs[p] == 0u) {
        m.encoding = static_cast<uint8_t>(ShufEnc::RAW_FIXED);
      } else if (w.enc == ShufEnc::STRING_ANS && w.h_lz4_comp_szs[p] == 0u) {
        m.encoding = static_cast<uint8_t>(ShufEnc::RAW_STRING);
        m.extra    = static_cast<uint32_t>(w.h_str_part_chars[p]);
      } else {
        m.encoding = static_cast<uint8_t>(w.enc);
        if (w.enc == ShufEnc::DICT_BITPACK) {
          m.extra = w.dict_size;
        } else if (w.enc == ShufEnc::FLOAT_ALP) {
          m.extra = w.alp_exp;
        } else if (w.enc == ShufEnc::RAW_STRING) {
          m.extra = static_cast<uint32_t>(w.h_str_part_chars[p]);
        } else if (w.enc == ShufEnc::NVCOMP_ANS || w.enc == ShufEnc::STRING_ANS) {
          m.extra = static_cast<uint32_t>(w.h_lz4_comp_szs[p]);
        }
      }
      std::memcpy(hp + kudo_hdr + sizeof(lh) + c * sizeof(ShufColMeta), &m, sizeof(m));
    }
  }

  auto d_part_base_ptrs = to_device_async(h_part_base_ptrs, stream, temp_mr);
  rmm::device_buffer d_hdrs(h_hdrs.size(), stream, temp_mr);
  copy_async(d_hdrs.data(), h_hdrs.data(), h_hdrs.size(), stream);
  if (!h_hdrs.empty()) {
    scatter_headers_kernel<<<static_cast<uint32_t>(n_parts), 64, 0, stream.get()>>>(
      static_cast<uint8_t const*>(d_hdrs.data()),
      d_part_base_ptrs.data(),
      d_part_len,
      hdr_stride,
      static_cast<uint32_t>(n_parts));
  }

  size_t const null_slab_base = static_cast<size_t>(ncols) * n_parts;
  std::vector<uint8_t*> h_ptr_slab(2u * null_slab_base, nullptr);
  std::vector<uint64_t> h_lz4_sz_slab;
  std::vector<size_t> dict_code_off(ncols, 0u), lz4_sz_off(ncols, 0u);
  std::vector<uint8_t> h_dict_slab;
  std::vector<size_t> dict_blob_off(ncols, 0u);
  std::vector<AnsScatterTask> h_lz4_scatter;
  std::vector<uint32_t> h_lz4_hdr_u32;

  for (uint32_t c = 0; c < ncols; ++c) {
    for (size_t p = 0; p < n_parts; ++p) {
      if (h_part_base_ptrs[p] == nullptr) { continue; }
      uint8_t* colpack_ptr                             = h_part_base_ptrs[p] + kudo_hdr;
      h_ptr_slab[static_cast<size_t>(c) * n_parts + p] = colpack_ptr + col_local_pay[c][p];
      if (works[c].has_nulls) {
        h_ptr_slab[null_slab_base + static_cast<size_t>(c) * n_parts + p] =
          colpack_ptr + col_local_null[c][p];
      }
    }
    if (works[c].enc == ShufEnc::DICT_BITPACK) {
      dict_blob_off[c] = h_dict_slab.size();
      h_dict_slab.insert(
        h_dict_slab.end(), works[c].h_dict_blob.begin(), works[c].h_dict_blob.end());
      dict_code_off[c] = h_ptr_slab.size();
      for (size_t p = 0; p < n_parts; ++p) {
        h_ptr_slab.push_back(
          (h_part_base_ptrs[p] != nullptr)
            ? (h_part_base_ptrs[p] + kudo_hdr + col_local_pay[c][p] + works[c].h_dict_blob.size())
            : nullptr);
      }
    } else if (works[c].enc == ShufEnc::NVCOMP_ANS || works[c].enc == ShufEnc::STRING_ANS) {
      lz4_sz_off[c] = h_lz4_sz_slab.size();
      h_lz4_sz_slab.insert(
        h_lz4_sz_slab.end(), works[c].h_lz4_comp_szs.begin(), works[c].h_lz4_comp_szs.end());
      for (size_t p = 0; p < n_parts; ++p) {
        if (works[c].h_lz4_comp_szs[p] == 0u) { continue; }
        uint8_t* dst_cur = h_part_base_ptrs[p] + kudo_hdr + col_local_pay[c][p] +
                           ((works[c].enc == ShufEnc::STRING_ANS)
                              ? (static_cast<size_t>(h_part_len[p] + 1u) * sizeof(int32_t))
                              : 0u);
        uint32_t const first_sub = works[c].h_lz4_first_sub[p];
        uint32_t const n_sub     = works[c].h_lz4_num_sub[p];
        if (n_sub > 1u) {
          uint64_t const hdr_src_off =
            static_cast<uint64_t>(h_lz4_hdr_u32.size()) * sizeof(uint32_t);
          for (uint32_t k = 0u; k < n_sub; ++k) {
            h_lz4_hdr_u32.push_back(static_cast<uint32_t>(h_lz4_os[first_sub + k]));
          }
          uint32_t const hdr_bytes = n_sub * sizeof(uint32_t);
          h_lz4_scatter.push_back({hdr_src_off, dst_cur, hdr_bytes, 1u});
          dst_cur += hdr_bytes;
        }
        for (uint32_t k = 0u; k < n_sub; ++k) {
          size_t const ji   = first_sub + k;
          uint32_t const sz = static_cast<uint32_t>(h_lz4_os[ji]);
          h_lz4_scatter.push_back({h_lz4_out_offs[ji], dst_cur, sz, 0u});
          dst_cur += sz;
        }
      }
    }
  }
  auto d_ptr_slab    = to_device_async(h_ptr_slab, stream, temp_mr);
  auto d_lz4_sz_slab = to_device_async(h_lz4_sz_slab, stream, temp_mr);
  rmm::device_buffer d_dict_slab(h_dict_slab.size(), stream, temp_mr);
  copy_async(d_dict_slab.data(), h_dict_slab.data(), h_dict_slab.size(), stream);
  auto d_lz4_scatter = to_device_async(h_lz4_scatter, stream, temp_mr);
  auto d_lz4_hdr_u32 = to_device_async(h_lz4_hdr_u32, stream, temp_mr);

  if (!h_lz4_scatter.empty()) {
    scatter_ans_tasks_kernel<<<static_cast<uint32_t>(h_lz4_scatter.size()), 256, 0, stream.get()>>>(
      static_cast<uint8_t const*>(d_all_lz4_comp.data()),
      reinterpret_cast<uint8_t const*>(d_lz4_hdr_u32.data()),
      d_lz4_scatter.data(),
      static_cast<uint32_t>(h_lz4_scatter.size()));
  }

  auto launch_pack_direct =
    [&]<typename T>(
      ColWork const& w, T const* d_in, cudf::column_view const& cv, uint8_t* const* d_dst_ptrs) {
      if (total_blks == 0u) { return; }
      pack_for256_direct_kernel<T>
        <<<total_blks, 256, 0, stream.get()>>>(d_in,
                                               w.has_nulls ? cv.null_mask() : nullptr,
                                               cv.offset(),
                                               d_blk_row_start,
                                               d_blk_row_len,
                                               d_blk_part,
                                               d_part_blk_start,
                                               d_part_nblks,
                                               w.d_mins.data(),
                                               w.d_bws.data(),
                                               w.d_word_offs.data(),
                                               d_dst_ptrs);
    };

  uint32_t const avg_part_rows =
    (nrows + static_cast<uint32_t>(n_parts) - 1u) / static_cast<uint32_t>(n_parts);
  uint32_t const max_y_sc = std::max<uint32_t>(1u, 4096u / static_cast<uint32_t>(n_parts));
  uint32_t const y_sc     = std::clamp<uint32_t>((avg_part_rows + 255u) / 256u, 1u, max_y_sc);
  dim3 const sc_grid(static_cast<uint32_t>(n_parts), y_sc);

  for (uint32_t c = 0; c < ncols; ++c) {
    ColWork const& w           = works[c];
    auto const cv              = table.column(static_cast<cudf::size_type>(c));
    uint8_t* const* d_col_ptrs = d_ptr_slab.data() + static_cast<size_t>(c) * n_parts;

    if (w.enc == ShufEnc::FOR_BITPACK) {
      dispatch_for_type(w.tid, [&]<typename T>() {
        launch_pack_direct.template operator()<T>(
          w, static_cast<T const*>(cv.head()) + cv.offset(), cv, d_col_ptrs);
      });
    } else if (w.enc == ShufEnc::FLOAT_ALP) {
      launch_pack_direct.template operator()<int64_t>(w, w.d_alp_q.data(), cv, d_col_ptrs);
    } else if (w.enc == ShufEnc::DICT_BITPACK) {
      scatter_dict_blob_kernel<<<sc_grid, 256, 0, stream.get()>>>(
        static_cast<uint8_t const*>(d_dict_slab.data()) + dict_blob_off[c],
        w.h_dict_blob.size(),
        d_col_ptrs,
        d_part_len,
        static_cast<uint32_t>(n_parts));
      cudf::dictionary_column_view const dcv(w.dict_col->view());
      launch_pack_direct.template operator()<int32_t>(
        w, dcv.indices().data<int32_t>() + dcv.offset(), cv, d_ptr_slab.data() + dict_code_off[c]);
    } else if (w.enc == ShufEnc::NVCOMP_ANS || w.enc == ShufEnc::RAW_FIXED) {
      bool const is_lz4 = (w.enc == ShufEnc::NVCOMP_ANS);
      scatter_fixed_raw_kernel<<<sc_grid, 256, 0, stream.get()>>>(
        static_cast<uint8_t const*>(cv.head()) + static_cast<size_t>(cv.offset()) * w.elem_size,
        d_col_ptrs,
        is_lz4 ? (d_lz4_sz_slab.data() + lz4_sz_off[c]) : nullptr,
        d_part_start,
        d_part_len,
        w.elem_size,
        static_cast<uint32_t>(n_parts));
    } else {
      bool const is_lz4 = (w.enc == ShufEnc::STRING_ANS);
      cudf::strings_column_view const scv(cv);
      scatter_string_kernel<<<sc_grid, 256, 0, stream.get()>>>(
        scv.offsets().data<int32_t>(),
        scv.chars_begin(stream),
        static_cast<uint32_t>(cv.offset()),
        d_col_ptrs,
        is_lz4 ? (d_lz4_sz_slab.data() + lz4_sz_off[c]) : nullptr,
        d_part_start,
        d_part_len,
        static_cast<uint32_t>(n_parts));
    }

    if (w.has_nulls) {
      scatter_bitmask_kernel<<<sc_grid, 256, 0, stream.get()>>>(
        cv.null_mask(),
        static_cast<uint32_t>(cv.offset()),
        d_ptr_slab.data() + null_slab_base + static_cast<size_t>(c) * n_parts,
        d_part_start,
        d_part_len,
        static_cast<uint32_t>(n_parts));
    }
  }

  stream.sync();
  return {std::move(d_data), std::move(d_offs)};
}

}  // namespace spark_rapids_jni::colpack
