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

#include <cstddef>
#include <cstdlib>

namespace cudf_spark {
namespace {
using bptr      = std::byte const*;
using byte_span = std::span<std::byte const>;
using td        = expr_type_desc;
using st        = expr_ir_status;
enum : uint8_t { k_num = 1, k_dec = 2, k_bool = 3, k_chr = 4, k_str = 5, k_dict = 6 };
constexpr uint8_t k_ti[]{0,    0x21, 0x22, 0x24, 0x28, 0x21, 0x22, 0x24, 0x28, 0x24,
                         0x28, 0x61, 0x84, 0x88, 0x88, 0x88, 0x84, 0x88, 0x88, 0x88,
                         0x88, 0x88, 0xC0, 0xA0, 0,    0x44, 0x48, 0x50};
static_assert(int(cudf::type_id::INT8) == 1 && int(cudf::type_id::BOOL8) == 11 &&
              int(cudf::type_id::DICTIONARY32) == 22 && int(cudf::type_id::DECIMAL128) == 27 &&
              offsetof(expr_type_desc, nullable) == 7);
constexpr uint8_t k_op_meta[]{0, 128, 132, 66, 66, 74, 3, 225, 145};
constexpr uint32_t al16(uint64_t off) noexcept { return uint32_t((off + 15U) & ~15ULL); }
constexpr uint8_t u8(std::byte val) noexcept { return std::to_integer<uint8_t>(val); }
constexpr uint8_t tmeta(cudf::type_id id) { return uint32_t(id) < 28U ? k_ti[int(id)] : 0U; }
constexpr td base_tp(td desc) { return {desc.id, desc.scale, desc.precision}; }
bool zpad(bptr p0, int a0, int a1) { return std::count(p0 + a0, p0 + a1, std::byte{}) == a1 - a0; }
constexpr bool valid_type(td const& desc) noexcept
{
  uint8_t const meta = tmeta(desc.id), kind = meta >> 5U, width = meta & 31U;
  if (kind == 0U) return false;
  if (kind != k_dec) return desc.precision == 0U && desc.scale == 0;
  int const mp = width == 16U ? 38 : int(width) * 9 / 4;
  return desc.precision >= 1U && desc.precision <= mp && std::abs(int{desc.scale}) <= mp;
}
constexpr uint32_t utf8_step(bptr ptr, uint32_t rem) noexcept
{
  uint8_t const b0 = u8(ptr[0]), seq = 2U + uint8_t(b0 >= 0xE0U) + uint8_t(b0 >= 0xF0U);
  if (b0 < 0x80U) return 1U;
  if (b0 < 0xC2U || b0 > 0xF4U || seq > rem) return 0U;
  uint8_t const lo = 0x80U + uint8_t(b0 == 0xE0U) * 0x20U + uint8_t(b0 == 0xF0U) * 0x10U;
  uint8_t const hi = 0xBFU - uint8_t(b0 == 0xEDU) * 0x20U - uint8_t(b0 == 0xF4U) * 0x30U;
  bool const c2 = (seq < 3U || (u8(ptr[2]) >> 6U) == 2U) && (seq < 4U || (u8(ptr[3]) >> 6U) == 2U);
  return (u8(ptr[1]) >= lo && u8(ptr[1]) <= hi && c2) ? seq : 0U;
}
bool valid_utf8(byte_span lits, uint32_t off) noexcept
{
  uint32_t len = 0;
  if ((off & 3U) || uint64_t{off} + 4ULL > lits.size()) return false;
  std::memcpy(&len, lits.data() + off, 4U);
  if (uint64_t{off} + 4ULL + len > lits.size()) return false;
  for (uint32_t i = 0, seq = 0; i < len; i += seq) {
    seq = utf8_step(lits.data() + off + 4U + i, len - i);
    if (!seq) return false;
  }
  return true;
}
struct node_checker {
  td const* types;
  expr_node const* nodes;
  std::span<td const> sc;
  byte_span lits;
  td const& ch(expr_node const& nd, int k) const { return types[nodes[nd.children[k]].type_idx]; }
  st check_ref(expr_node const& nd, td const& out) const noexcept
  {
    if (nd.op == expr_opcode::column_ref) {
      bool const ok = nd.imm < sc.size() && valid_type(sc[nd.imm]) &&
                      base_tp(out) == base_tp(sc[nd.imm]) && (out.nullable || !sc[nd.imm].nullable);
      return ok ? st::ok : st::col;
    }
    uint8_t const lk = tmeta(ch(nd, 0).id) >> 5U, ok = tmeta(out.id) >> 5U;
    if ((lk != k_str && lk != k_dict) || ok != k_str || !out.nullable) return st::type;
    return valid_utf8(lits, nd.imm) ? st::ok : st::lit;
  }
  st check_lit(expr_node const& nd, td const& out) const noexcept
  {
    uint8_t const meta = tmeta(out.id), kind = meta >> 5U, width = meta & 31U;
    if (kind == k_dict) return st::type;
    if (nd.flags & expr_flag_null_literal) return (out.nullable && !nd.imm) ? st::ok : st::lit;
    if (kind == k_str) return valid_utf8(lits, nd.imm) ? st::ok : st::lit;
    bool const ok_f = !(nd.imm & (width - 1U)) && uint64_t{nd.imm} + width <= lits.size() &&
                      (kind != k_bool || u8(lits[nd.imm]) <= 1U);
    return ok_f ? st::ok : st::lit;
  }
  bool ok_misc(expr_node const& nd, td const& out) const noexcept
  {
    auto const& lhs = ch(nd, 0);
    if (nd.op == expr_opcode::if_else)
      return lhs.id == cudf::type_id::BOOL8 && base_tp(ch(nd, 1)) == base_tp(out) &&
             base_tp(ch(nd, 2)) == base_tp(out) &&
             (out.nullable || (!ch(nd, 1).nullable && !ch(nd, 2).nullable));
    uint8_t const lk = tmeta(lhs.id) >> 5U;
    return nd.imm != 0x80000000U && (lk == k_num || lk == k_dec) && out.id == lhs.id &&
           (out.nullable || !lhs.nullable) && (lk != k_dec || out.scale == -int32_t(nd.imm));
  }
  bool ok_arith(expr_node const& nd, td const& out) const noexcept
  {
    auto const &lhs = ch(nd, 0), &rhs = ch(nd, 1);
    uint8_t const lk = tmeta(lhs.id) >> 5U;
    int const s0 = lhs.scale, s1 = rhs.scale;
    int const gap   = out.scale - (nd.op == expr_opcode::mul ? s0 + s1 : std::min(s0, s1));
    bool const ok_d = std::abs(gap) <= 38 && (nd.op == expr_opcode::mul || std::abs(s0 - s1) <= 38);
    return lhs.id == rhs.id && out.id == lhs.id &&
           (out.nullable || (!lhs.nullable && !rhs.nullable)) &&
           ((lk == k_num && !nd.flags) || (lk == k_dec && ok_d));
  }
  st operator()(expr_node const& nd) const noexcept
  {
    using enum expr_opcode;
    auto const& out = types[nd.type_idx];
    if (nd.on_error == error_policy::null_on_error && !out.nullable) return st::type;
    if (nd.op == column_ref || nd.op == json) return check_ref(nd, out);
    if (nd.op == literal) return check_lit(nd, out);
    bool const ok = (nd.op == if_else || nd.op == round) ? ok_misc(nd, out) : ok_arith(nd, out);
    return ok ? st::ok : st::type;
  }
};
st check_envelope(byte_span blob) noexcept
{
  bptr const raw = blob.data();
  if (!raw || blob.size() < 48U || blob.size() > max_expr_ir_bytes) return st::bounds;
  if (((reinterpret_cast<std::uintptr_t>(raw) | blob.size()) & 15U) != 0U) return st::align;
  auto const* hdr   = reinterpret_cast<expr_ir_header const*>(raw);
  uint32_t const nt = hdr->num_types, nn = hdr->num_nodes, no = hdr->num_outputs,
                 lb = hdr->literals_bytes;
  if (hdr->magic != expr_ir_magic || hdr->version != expr_ir_version || hdr->reserved ||
      hdr->total_bytes != blob.size() || !nt || nt > max_expr_ir_types || !nn ||
      nn > max_expr_ir_nodes || !no || no > max_expr_ir_outputs || lb > max_expr_ir_literal_bytes)
    return st::header;
  uint32_t const te = 48U + nt * 8U, nf = al16(te), of = nf + nn * 16U, lf = al16(of + no * 2U);
  if (hdr->types_offset != 48U || hdr->nodes_offset != nf || hdr->outputs_offset != of ||
      hdr->literals_offset != lf || al16(lf + lb) != blob.size() || !zpad(raw, te, nf) ||
      !zpad(raw, of + no * 2U, lf) || !zpad(raw, lf + lb, blob.size()))
    return st::bounds;
  return st::ok;
}
constexpr bool ok_ch(uint16_t ch, bool on, uint32_t i) { return on ? ch < i : ch == no_expr_node; }
st check_node_wire(bptr node_raw, expr_node const& nd, uint32_t idx, uint32_t nt) noexcept
{
  uint8_t const op_ix = u8(node_raw[0]), pol = u8(node_raw[1]);
  if (!op_ix || op_ix >= std::size(k_op_meta)) return st::op;
  uint8_t const meta = k_op_meta[op_ix], fmask = (meta >> 2U) & 15U;
  if (pol > 2U || (!(meta & 64U) && pol != 0U)) return st::policy;
  if (nd.type_idx >= nt) return st::type;
  bool const bad = nd.arity != (meta & 3U) || (nd.flags & ~fmask) || (!(meta & 128U) && nd.imm);
  bool const okc = ok_ch(nd.children[0], nd.arity > 0U, idx) &&
                   ok_ch(nd.children[1], nd.arity > 1U, idx) &&
                   ok_ch(nd.children[2], nd.arity > 2U, idx);
  return (!bad && okc) ? st::ok : st::dag;
}
}  // namespace

expr_ir_status validate_expr_ir(std::span<std::byte const> blob,
                                std::span<expr_type_desc const> input_schema) noexcept
{
  if (auto const env_st = check_envelope(blob); env_st != st::ok) return env_st;
  bptr const raw    = blob.data();
  auto const* hdr   = reinterpret_cast<expr_ir_header const*>(raw);
  uint32_t const nf = hdr->nodes_offset, nn = hdr->num_nodes, lf = hdr->literals_offset;
  auto const* types = reinterpret_cast<td const*>(raw + 48U);
  auto const* nodes = reinterpret_cast<expr_node const*>(raw + nf);
  for (uint32_t i = 0; i < hdr->num_types; ++i)
    if (u8(raw[48U + i * 8U + 7U]) > 1U || !valid_type(types[i])) return st::type;
  node_checker const chk{types, nodes, input_schema, {raw + lf, hdr->literals_bytes}};
  for (uint32_t i = 0; i < nn; ++i) {
    auto const wst = check_node_wire(raw + nf + i * 16U, nodes[i], i, hdr->num_types);
    if (wst != st::ok) return wst;
    if (auto const sst = chk(nodes[i]); sst != st::ok) return sst;
  }
  auto const* outs = reinterpret_cast<uint16_t const*>(raw + hdr->outputs_offset);
  bool const ok_o = std::all_of(outs, outs + hdr->num_outputs, [nn](uint16_t k) { return k < nn; });
  return ok_o ? st::ok : st::bounds;
}
}  // namespace cudf_spark
