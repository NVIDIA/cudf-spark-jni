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

#include <cudf/types.hpp>

#include <cudf_spark/expr_ir.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <span>

namespace cudf_spark_jni {
namespace {
using enum cudf::type_id;
using enum error_policy;
using enum expr_ir_status;
using enum expr_opcode;
using bptr  = std::byte const*;
using tdesc = expr_type_desc;
enum : uint8_t { inv = 0, num, dec, bol, chr, str, dct };
constexpr uint8_t w_m = 31, k_sh = 5, a_m = 3, f_m = 15, f_p = 64, f_i = 128, f_b = 192;
constexpr uint8_t tm(uint8_t knd, uint8_t wid) { return (knd << k_sh) | wid; }
constexpr uint8_t om(uint8_t ar, uint8_t fl, uint8_t ex) { return ar | (fl << 2U) | ex; }
constexpr std::array<uint8_t, 29> k_ti{
  0U,         tm(num, 1), tm(num, 2), tm(num, 4),  tm(num, 8), tm(num, 1), tm(num, 2), tm(num, 4),
  tm(num, 8), tm(num, 4), tm(num, 8), tm(bol, 1),  tm(chr, 4), tm(chr, 8), tm(chr, 8), tm(chr, 8),
  tm(chr, 8), tm(chr, 4), tm(chr, 8), tm(chr, 8),  tm(chr, 8), tm(chr, 8), tm(dct, 0), tm(str, 0),
  0U,         tm(dec, 4), tm(dec, 8), tm(dec, 16), 0U};
constexpr uint8_t oc = om(0, 0, f_i), ol = om(0, 1, f_i), oa = om(2, 0, f_p), m2 = om(2, 2, f_p);
constexpr std::array<uint8_t, 9> k_ops{0, oc, ol, oa, oa, m2, 3, om(1, 8, f_b), om(1, 4, f_i)};
constexpr uint8_t to_u8(std::byte val) noexcept { return std::to_integer<uint8_t>(val); }
constexpr uint32_t tid_ix(auto id) noexcept { return std::bit_cast<uint32_t>(id); }
constexpr uint8_t tmeta(auto id) { return tid_ix(id) < k_ti.size() ? k_ti[tid_ix(id)] : 0U; }
static_assert(k_ti.size() == tid_ix(NUM_TYPE_IDS) && offsetof(tdesc, nullable) == 7 &&
              offsetof(expr_node, on_error) == 1 && tmeta(TIMESTAMP_NANOSECONDS) == tm(chr, 8));
constexpr tdesc btp(tdesc td) noexcept { return {td.id, td.scale, td.precision}; }
bool zpad(bptr p0, int lo, int hi) { return std::count(p0 + lo, p0 + hi, std::byte{}) == hi - lo; }
constexpr bool is_cont(std::byte val) noexcept { return (to_u8(val) & 0xC0U) == 0x80U; }
constexpr bool valid_type(tdesc const& td) noexcept
{
  uint8_t const m0 = tmeta(td.id), kd = m0 >> k_sh, wd = m0 & w_m;
  if (kd != dec) { return kd != inv && !td.precision && !td.scale; }
  int const mp = wd == 16U ? 38 : int{wd} * 9 / 4, pr = td.precision;
  return pr >= 1 && pr <= mp && td.scale >= -pr && td.scale <= mp;
}
constexpr uint32_t utf8_lead_len(uint8_t b0, uint8_t b1) noexcept
{
  uint32_t const pr = (uint32_t{b0} << 8U) | b1;
  if (b0 < 0x80U || (b0 >= 0xC2U && b0 <= 0xDFU)) { return b0 < 0x80U ? 1U : 2U; }
  if ((b0 >> 4U) == 0xEU) { return (pr >= 0xE0A0U && (pr <= 0xED9FU || b0 >= 0xEEU)) ? 3U : 0U; }
  return (pr >= 0xF090U && pr <= 0xF48FU) ? 4U : 0U;
}
struct node_checker {
  tdesc const* tp;
  expr_node const* nd;
  std::span<tdesc const> sc;
  expr_byte_span lits;
  std::array<uint64_t, max_expr_ir_literal_bytes / 256U> utf8_seen{};
  tdesc const& ct(expr_node const& en, int ix) const { return tp[nd[en.children[ix]].type_idx]; }
  expr_ir_status utf8(uint32_t off) noexcept
  {
    uint32_t len = 0;
    if ((off & 3U) || uint64_t{off} + 4U > lits.size()) { return lit; }
    if (utf8_seen[off >> 8U] & (1ULL << ((off >> 2U) & 63U))) { return ok; }
    if (std::memcpy(&len, &lits[off], 4U); uint64_t{off} + 4U + len > lits.size()) { return lit; }
    for (uint32_t i = 0, sq = 0; i < len; i += sq) {
      sq = utf8_lead_len(to_u8(lits[off + 4U + i]), i + 1U < len ? to_u8(lits[off + 5U + i]) : 0U);
      if (!sq || i + sq > len || !std::ranges::all_of(lits.subspan(off + 5U + i, sq - 1U), is_cont))
        return lit;
    }
    utf8_seen[off >> 8U] |= 1ULL << ((off >> 2U) & 63U);
    return ok;
  }
  expr_ir_status check_leaf(expr_node const& en, tdesc const& out) noexcept
  {
    if (en.op == column_ref) {
      bool okc = en.imm < sc.size() && valid_type(sc[en.imm]) && btp(out) == btp(sc[en.imm]);
      return (okc && (out.nullable || !sc[en.imm].nullable)) ? ok : col;
    }
    uint8_t const m0 = tmeta(out.id), kd = m0 >> k_sh, wd = m0 & w_m;
    if (kd == dct) { return type; }
    if ((en.flags & expr_flag_null_literal) != 0U) { return (out.nullable && !en.imm) ? ok : lit; }
    if (kd == str) { return utf8(en.imm); }
    bool okf = !(en.imm & (wd - 1U)) && uint64_t{en.imm} + wd <= lits.size();
    return (okf && (kd != bol || to_u8(lits[en.imm]) <= 1U)) ? ok : lit;
  }
  expr_ir_status check_unary(expr_node const& en, tdesc const& out) noexcept
  {
    auto const& in_t = ct(en, 0);
    uint8_t const kd = tmeta(in_t.id) >> k_sh;
    if (en.op == json) return (kd >= str && out.id == STRING && out.nullable) ? utf8(en.imm) : type;
    if (en.imm == 0x8000'0000U || (kd != num && kd != dec) || out.id != in_t.id) { return type; }
    if (!out.nullable && (in_t.nullable || en.on_error == null_on_error)) { return type; }
    int pl = std::bit_cast<int32_t>(en.imm), es = pl < 0 ? 0 : -std::min(-int{in_t.scale}, pl);
    return (kd != dec || out.scale == es) ? ok : type;
  }
  expr_ir_status check_nary(expr_node const& en, tdesc const& out) const noexcept
  {
    auto const &lhs = ct(en, 0), &rhs = ct(en, 1);
    if (en.op == if_else) {
      bool oki = lhs.id == BOOL8 && btp(rhs) == btp(out) && btp(ct(en, 2)) == btp(out);
      return (oki && (out.nullable || !(rhs.nullable || ct(en, 2).nullable))) ? ok : type;
    }
    uint8_t const kd = tmeta(lhs.id) >> k_sh;
    int const rsc    = en.op == mul ? int{lhs.scale} + rhs.scale : std::min(lhs.scale, rhs.scale);
    bool okn = out.nullable || !(lhs.nullable || rhs.nullable || en.on_error == null_on_error);
    bool okd = std::abs(out.scale - rsc) <= (en.op == mul ? 39 : 38) &&
               (en.op == mul || std::abs(lhs.scale - rhs.scale) <= 38);
    bool okk = (kd == num && !en.flags) || (kd == dec && okd);
    return (okn && lhs.id == rhs.id && out.id == lhs.id && okk) ? ok : type;
  }
  expr_ir_status operator()(expr_node const& en) noexcept
  {
    if (en.arity == 0U) { return check_leaf(en, tp[en.type_idx]); }
    return en.arity == 1U ? check_unary(en, tp[en.type_idx]) : check_nary(en, tp[en.type_idx]);
  }
};
expr_ir_status check_layout(expr_byte_span b0) noexcept
{
  auto const* raw = b0.data();
  if (!raw || b0.size() < sizeof(expr_ir_header) || b0.size() > max_expr_ir_bytes) return bounds;
  if (((reinterpret_cast<std::uintptr_t>(raw) | b0.size()) % expr_ir_align) != 0U) { return align; }
  auto const& h0 = *reinterpret_cast<expr_ir_header const*>(raw);
  if (h0.magic != expr_ir_magic || h0.version != expr_ir_version || h0.reserved != 0U ||
      h0.total_bytes != b0.size() || !h0.num_types || h0.num_types > max_expr_ir_types ||
      !h0.num_nodes || h0.num_nodes > max_expr_ir_nodes || !h0.num_outputs ||
      h0.num_outputs > max_expr_ir_outputs || h0.literals_bytes > max_expr_ir_literal_bytes)
    return header;
  if (h0 != make_expr_ir_header(h0.num_types, h0.num_nodes, h0.num_outputs, h0.literals_bytes))
    return bounds;
  bool zp = zpad(raw, h0.types_offset + h0.num_types * sizeof(tdesc), h0.nodes_offset);
  bool zo = zpad(raw, h0.outputs_offset + h0.num_outputs * sizeof(uint16_t), h0.literals_offset);
  return (zp && zo && zpad(raw, h0.literals_offset + h0.literals_bytes, b0.size())) ? ok : bounds;
}
expr_ir_status check_env(bptr rn, expr_node const& en, uint32_t idx, uint32_t nt) noexcept
{
  uint8_t const op_ix = to_u8(rn[0]), pol = to_u8(rn[1]);
  if (op_ix == 0U || op_ix >= k_ops.size()) { return op; }
  uint8_t const meta = k_ops[op_ix], fl_m = (meta >> 2U) & f_m;
  if (pol > 2U || (!(meta & f_p) && pol != 0U)) { return policy; }
  if (en.type_idx >= nt) { return type; }
  if (en.arity != (meta & a_m) || (en.flags & ~fl_m) || (!(meta & f_i) && en.imm)) { return dag; }
  for (uint8_t k = 0; k < 3U; ++k)
    if (k < en.arity ? en.children[k] >= idx : en.children[k] != no_expr_node) { return dag; }
  return ok;
}
}  // namespace
int expr_ir_builder::fw(cudf::type_id id) noexcept { return tmeta(id) & w_m; }
expr_ir_status validate_expr_ir(expr_byte_span b0, std::span<tdesc const> s0) noexcept
{
  if (auto const st = check_layout(b0); st != ok) { return st; }
  auto const* raw   = b0.data();
  auto const& hd    = *reinterpret_cast<expr_ir_header const*>(raw);
  auto const* tp    = reinterpret_cast<tdesc const*>(raw + hd.types_offset);
  auto const* nodes = reinterpret_cast<expr_node const*>(raw + hd.nodes_offset);
  for (uint32_t i = 0; i < hd.num_types; ++i)
    if (to_u8(*reinterpret_cast<bptr>(&tp[i].nullable)) > 1U || !valid_type(tp[i])) { return type; }
  node_checker chk{tp, nodes, s0, {raw + hd.literals_offset, hd.literals_bytes}};
  for (uint32_t i = 0; i < hd.num_nodes; ++i) {
    auto env = check_env(raw + hd.nodes_offset + i * sizeof(expr_node), nodes[i], i, hd.num_types);
    if (auto const res = env != ok ? env : chk(nodes[i]); res != ok) { return res; }
  }
  auto const* os = reinterpret_cast<uint16_t const*>(raw + hd.outputs_offset);
  return std::ranges::max(std::span{os, hd.num_outputs}) < hd.num_nodes ? ok : bounds;
}
}  // namespace cudf_spark_jni
