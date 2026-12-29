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

#include <cudf_spark/expr_ir.hpp>

#include <bit>
#include <cstdlib>

namespace cudf_spark {
namespace {
using enum error_policy;
using enum expr_ir_status;
using enum expr_opcode;
using bptr      = std::byte const*;
using byte_span = std::span<std::byte const>;
using tdesc     = expr_type_desc;
enum : uint8_t { k_num = 1, k_dec = 2, k_bool = 3, k_chr = 4, k_str = 5, k_dict = 6 };
constexpr std::array<uint8_t, 28> k_ti{0,    0x21, 0x22, 0x24, 0x28, 0x21, 0x22, 0x24, 0x28, 0x24,
                                       0x28, 0x61, 0x84, 0x88, 0x88, 0x88, 0x88, 0x84, 0x88, 0x88,
                                       0x88, 0x88, 0xC0, 0xA0, 0,    0x44, 0x48, 0x50};
constexpr std::array<uint8_t, 9> k_op_meta{0, 128, 132, 66, 66, 74, 3, 225, 145};
constexpr uint8_t u8b(std::byte b) noexcept { return std::to_integer<uint8_t>(b); }
constexpr uint32_t al16(uint64_t o) noexcept { return static_cast<uint32_t>((o + 15U) & ~15ULL); }
constexpr uint32_t tid_u32(cudf::type_id id) noexcept { return std::bit_cast<uint32_t>(id); }
constexpr uint8_t tmeta(cudf::type_id id) { return tid_u32(id) < 28U ? k_ti[tid_u32(id)] : 0U; }
static_assert(tmeta(cudf::type_id::INT8) == 0x21 && tmeta(cudf::type_id::BOOL8) == 0x61 &&
              tmeta(cudf::type_id::TIMESTAMP_NANOSECONDS) == 0x88 &&
              tmeta(cudf::type_id::DURATION_DAYS) == 0x84 &&
              tmeta(cudf::type_id::DICTIONARY32) == 0xC0 &&
              tmeta(cudf::type_id::DECIMAL128) == 0x50 && offsetof(expr_type_desc, nullable) == 7);
constexpr tdesc base_tp(tdesc desc) noexcept { return {desc.id, desc.scale, desc.precision}; }
bool zpad(bptr p, int a, int b) { return std::count(p + a, p + b, std::byte{}) == b - a; }
constexpr bool cont1(std::byte b) noexcept { return (u8b(b) & 0xC0U) == 0x80U; }
constexpr bool valid_type(tdesc const& td) noexcept
{
  uint8_t const meta = tmeta(td.id), kind = meta >> 5U, w = meta & 31U;
  if (kind != k_dec) { return kind != 0U && td.precision == 0U && td.scale == 0; }
  int const max_p = w == 16U ? 38 : static_cast<int>(w) * 9 / 4;
  return td.precision >= 1U && td.precision <= max_p && std::abs(int{td.scale}) <= max_p;
}
constexpr uint32_t utf8_lead_len(uint8_t b0, uint8_t b1) noexcept
{
  if (b0 < 0x80U || (b0 >= 0xC2U && b0 <= 0xDFU)) { return b0 < 0x80U ? 1U : 2U; }
  bool const bad3 = (b0 == 0xE0U && b1 < 0xA0U) || (b0 == 0xEDU && b1 > 0x9FU);
  if (b0 >= 0xE0U && b0 <= 0xEFU) { return bad3 ? 0U : 3U; }
  bool const bad4 = (b0 == 0xF0U && b1 < 0x90U) || (b0 == 0xF4U && b1 > 0x8FU);
  return (b0 >= 0xF0U && b0 <= 0xF4U && !bad4) ? 4U : 0U;
}
bool valid_utf8(byte_span lits, uint32_t off) noexcept
{
  uint32_t len = 0;
  if ((off & 3U) != 0U || uint64_t{off} + 4ULL > lits.size()) { return false; }
  std::memcpy(&len, lits.data() + off, 4U);
  if (uint64_t{off} + 4ULL + len > lits.size()) { return false; }
  for (uint32_t i = 0, sq = 0; i < len; i += sq) {
    sq = utf8_lead_len(u8b(lits[off + 4U + i]), i + 1U < len ? u8b(lits[off + 5U + i]) : 0U);
    bool const ok =
      sq && i + sq <= len && std::ranges::all_of(lits.subspan(off + 5U + i, sq - 1U), cont1);
    if (!ok) { return false; }
  }
  return true;
}
struct node_checker {
  tdesc const* tp;
  expr_node const* nd;
  std::span<tdesc const> sc;
  byte_span lits;
  tdesc const& ct(expr_node const& n, int i = 0) const { return tp[nd[n.children[i]].type_idx]; }
  expr_ir_status check_leaf(expr_node const& n, tdesc const& o) const noexcept
  {
    if (n.op == column_ref) {
      bool const ok_c = n.imm < sc.size() && valid_type(sc[n.imm]) &&
                        base_tp(o) == base_tp(sc[n.imm]) && (o.nullable || !sc[n.imm].nullable);
      return ok_c ? ok : col;
    }
    uint8_t const meta = tmeta(o.id), kind = meta >> 5U, ow = meta & 31U;
    if (kind == k_dict) { return type; }
    if ((n.flags & expr_flag_null_literal) != 0U) { return (o.nullable && !n.imm) ? ok : lit; }
    if (kind == k_str) { return valid_utf8(lits, n.imm) ? ok : lit; }
    bool const ok_f = !(n.imm & (ow - 1U)) && uint64_t{n.imm} + ow <= lits.size() &&
                      (kind != k_bool || u8b(lits[n.imm]) <= 1U);
    return ok_f ? ok : lit;
  }
  expr_ir_status check_unary(expr_node const& n, tdesc const& o) const noexcept
  {
    uint8_t const k = tmeta(ct(n).id) >> 5U;
    if (n.op == json) {
      if (k < k_str || (tmeta(o.id) >> 5U) != k_str || !o.nullable) { return type; }
      return valid_utf8(lits, n.imm) ? ok : lit;
    }
    bool const ok_r = n.imm != 0x80000000U && (k == k_num || k == k_dec) && o.id == ct(n).id &&
                      (o.nullable || (!ct(n).nullable && n.on_error != null_on_error)) &&
                      (k != k_dec || o.scale == -std::bit_cast<int32_t>(n.imm));
    return ok_r ? ok : type;
  }
  expr_ir_status check_nary(expr_node const& n, tdesc const& o) const noexcept
  {
    auto const &a = ct(n), &b = ct(n, 1);
    if (n.op == if_else) {
      auto const& c   = ct(n, 2);
      bool const ok_i = a.id == cudf::type_id::BOOL8 && base_tp(b) == base_tp(o) &&
                        base_tp(c) == base_tp(o) && (o.nullable || !(b.nullable || c.nullable));
      return ok_i ? ok : type;
    }
    uint8_t const k = tmeta(a.id) >> 5U;
    int const s     = n.op == mul ? int{a.scale} + b.scale : std::min(a.scale, b.scale);
    bool const nok  = o.nullable || !(a.nullable || b.nullable || n.on_error == null_on_error);
    bool const kok =
      (k == k_num && !n.flags) || (k == k_dec && std::abs(o.scale - s) <= 38 &&
                                   (n.op == mul || std::abs(a.scale - b.scale) <= 38));
    return (nok && a.id == b.id && o.id == a.id && kok) ? ok : type;
  }
  expr_ir_status operator()(expr_node const& n) const noexcept
  {
    auto const& o = tp[n.type_idx];
    if (n.arity == 0U) { return check_leaf(n, o); }
    return n.arity == 1U ? check_unary(n, o) : check_nary(n, o);
  }
};
expr_ir_status check_layout(byte_span blob) noexcept
{
  auto const* raw = blob.data();
  if (!raw || blob.size() < 48U || blob.size() > max_expr_ir_bytes) { return bounds; }
  if (((reinterpret_cast<std::uintptr_t>(raw) | blob.size()) & 15U) != 0U) { return align; }
  auto const* h = reinterpret_cast<expr_ir_header const*>(raw);
  auto const s  = static_cast<uint32_t>(blob.size());
  if (h->magic != expr_ir_magic || h->version != expr_ir_version || h->reserved ||
      h->total_bytes != s || !h->num_types || h->num_types > max_expr_ir_types || !h->num_nodes ||
      h->num_nodes > max_expr_ir_nodes || !h->num_outputs || h->num_outputs > max_expr_ir_outputs ||
      h->literals_bytes > max_expr_ir_literal_bytes) {
    return header;
  }
  uint32_t const te = 48U + h->num_types * 8U, nf = al16(te), of = nf + h->num_nodes * 16U;
  uint32_t const oe = of + h->num_outputs * 2U, lf = al16(oe);
  bool const ok_s = h->types_offset == 48U && h->nodes_offset == nf && h->outputs_offset == of &&
                    h->literals_offset == lf && al16(lf + h->literals_bytes) == s &&
                    zpad(raw, te, nf) && zpad(raw, oe, lf) && zpad(raw, lf + h->literals_bytes, s);
  return ok_s ? ok : bounds;
}
expr_ir_status check_env(bptr rn, expr_node const& n, uint32_t idx, uint32_t nt) noexcept
{
  uint8_t const op_ix = u8b(rn[0]), pol = u8b(rn[1]);
  if (op_ix == 0U || op_ix >= k_op_meta.size()) { return op; }
  uint8_t const m = k_op_meta[op_ix];
  if (pol > 2U || ((m & 64U) == 0U && pol != 0U)) { return policy; }
  if (n.type_idx >= nt) { return type; }
  if (n.arity != (m & 3U) || (n.flags & ~(m >> 2 & 15U)) || (!(m & 128U) && n.imm)) { return dag; }
  for (uint8_t k = 0; k < 3U; ++k)
    if (k < n.arity ? n.children[k] >= idx : n.children[k] != no_expr_node) { return dag; }
  return ok;
}
}  // namespace
std::size_t expr_ir_builder::fixed_width(cudf::type_id id) noexcept { return tmeta(id) & 31U; }
expr_ir_status validate_expr_ir(std::span<std::byte const> blob,
                                std::span<expr_type_desc const> input_schema) noexcept
{
  if (auto const st = check_layout(blob); st != ok) { return st; }
  auto const* raw = blob.data();
  auto const* h   = reinterpret_cast<expr_ir_header const*>(raw);
  auto const* tp  = reinterpret_cast<tdesc const*>(raw + 48U);
  auto const* nd  = reinterpret_cast<expr_node const*>(raw + h->nodes_offset);
  auto const* ou  = reinterpret_cast<uint16_t const*>(raw + h->outputs_offset);
  for (uint32_t i = 0; i < h->num_types; ++i)
    if (u8b(raw[48U + i * 8U + 7U]) > 1U || !valid_type(tp[i])) { return type; }
  node_checker const chk{tp, nd, input_schema, {raw + h->literals_offset, h->literals_bytes}};
  for (uint32_t i = 0; i < h->num_nodes; ++i) {
    auto const s = check_env(raw + h->nodes_offset + i * 16U, nd[i], i, h->num_types);
    if (auto const r = s != ok ? s : chk(nd[i]); r != ok) { return r; }
  }
  bool const ok_o = std::all_of(ou, ou + h->num_outputs, [h](auto x) { return x < h->num_nodes; });
  return ok_o ? ok : bounds;
}
}  // namespace cudf_spark
