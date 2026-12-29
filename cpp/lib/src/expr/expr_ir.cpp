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
using bptr        = std::byte const*;
using byte_span   = std::span<std::byte const>;
using schema_span = std::span<expr_type_desc const>;
using type_desc_t = expr_type_desc;
enum : uint8_t { k_num = 1, k_dec = 2, k_bool = 3, k_chr = 4, k_str = 5, k_dict = 6 };
constexpr uint8_t k_ti[]{0,    0x21, 0x22, 0x24, 0x28, 0x21, 0x22, 0x24, 0x28, 0x24,
                         0x28, 0x61, 0x84, 0x88, 0x88, 0x88, 0x84, 0x88, 0x88, 0x88,
                         0x88, 0x88, 0xC0, 0xA0, 0,    0x44, 0x48, 0x50};
static_assert(int(cudf::type_id::INT8) == 1 && int(cudf::type_id::BOOL8) == 11 &&
              int(cudf::type_id::DICTIONARY32) == 22 && int(cudf::type_id::DECIMAL128) == 27 &&
              offsetof(expr_type_desc, nullable) == 7);
constexpr uint8_t k_op_meta[]{0, 128, 132, 66, 66, 74, 3, 225, 145};
constexpr uint32_t al16(uint64_t off) noexcept { return uint32_t((off + 15U) & ~15ULL); }
constexpr uint8_t tmeta(cudf::type_id id) { return uint32_t(id) < 28U ? k_ti[int(id)] : 0U; }
constexpr type_desc_t base_tp(type_desc_t desc) { return {desc.id, desc.scale, desc.precision}; }
bool zpad(bptr raw, int a0, int a1)
{
  return std::count(raw + a0, raw + a1, std::byte{}) == a1 - a0;
}
constexpr bool valid_type(type_desc_t const& type_desc) noexcept
{
  uint8_t const meta = tmeta(type_desc.id), kind = meta >> 5U, width = meta & 31U;
  int const max_p = kind == k_dec ? (width == 16U ? 38 : int(width) * 9 / 4) : 0;
  bool const dec  = type_desc.precision >= 1 && type_desc.precision <= max_p &&
                   std::abs(int{type_desc.scale}) <= max_p;
  return kind && (kind == k_dec ? dec : (!type_desc.precision && !type_desc.scale));
}
bool valid_utf8(byte_span lits, uint32_t literal_offset) noexcept
{
  uint32_t len = 0;
  if ((literal_offset & 3U) || uint64_t{literal_offset} + 4ULL > lits.size()) return false;
  std::memcpy(&len, lits.data() + literal_offset, 4U);
  if (uint64_t{literal_offset} + 4ULL + len > lits.size()) return false;
  bptr const ptr = lits.data() + literal_offset + 4U;
  for (uint32_t i = 0; i < len;) {
    uint8_t const b0 = uint8_t(ptr[i]), b1 = i + 1U < len ? uint8_t(ptr[i + 1U]) : 0U;
    uint32_t seq = b0 < 0x80U ? 1U : ((b0 >= 0xC2U && b0 <= 0xDFU) ? 2U : 0U);
    if (b0 >= 0xE0U && b0 <= 0xF4U) seq = b0 < 0xF0U ? 3U : 4U;
    if (!seq || i + seq > len || (b0 == 0xE0U && b1 < 0xA0U) || (b0 == 0xEDU && b1 > 0x9FU) ||
        (b0 == 0xF0U && b1 < 0x90U) || (b0 == 0xF4U && b1 > 0x8FU))
      return false;
    for (uint32_t k = 1U; k < seq; ++k)
      if ((uint8_t(ptr[i + k]) & 0xC0U) != 0x80U) return false;
    i += seq;
  }
  return true;
}
struct node_checker {
  type_desc_t const* types;
  expr_node const* nodes;
  schema_span input_schema;
  byte_span lits;
  expr_ir_status operator()(expr_node const& node) const noexcept
  {
    using enum expr_ir_status;
    using enum expr_opcode;
    auto const& out  = types[node.type_idx];
    auto const& lhs  = types[nodes[node.arity ? node.children[0] : 0U].type_idx];
    uint8_t const om = tmeta(out.id), okind = om >> 5U, ow = om & 31U, lk = tmeta(lhs.id) >> 5U;
    if (node.op == column_ref) {
      bool const ok_c = node.imm < input_schema.size() && valid_type(input_schema[node.imm]) &&
                        base_tp(out) == base_tp(input_schema[node.imm]) &&
                        (out.nullable || !input_schema[node.imm].nullable);
      return ok_c ? ok : col;
    }
    if (node.op == literal) {
      if (okind == k_dict) return type;
      if (node.flags & expr_flag_null_literal) return (out.nullable && !node.imm) ? ok : lit;
      if (okind == k_str) return valid_utf8(lits, node.imm) ? ok : lit;
      bool const ok_f = !(node.imm & (ow - 1U)) && uint64_t{node.imm} + ow <= lits.size() &&
                        (okind != k_bool || uint8_t(lits[node.imm]) <= 1U);
      return ok_f ? ok : lit;
    }
    if (node.op == json) {
      if ((lk != k_str && lk != k_dict) || okind != k_str || !out.nullable) return type;
      return valid_utf8(lits, node.imm) ? ok : lit;
    }
    if (node.op == if_else) {
      auto const &t1  = types[nodes[node.children[1]].type_idx],
                 &t2  = types[nodes[node.children[2]].type_idx];
      bool const ok_i = lhs.id == cudf::type_id::BOOL8 && base_tp(t1) == base_tp(out) &&
                        base_tp(t2) == base_tp(out) &&
                        (!(t1.nullable || t2.nullable) || out.nullable);
      return ok_i ? ok : type;
    }
    if (node.op == round) {
      bool const ok_r = node.imm != 0x80000000U && (lk == k_num || lk == k_dec) &&
                        out.id == lhs.id && (!lhs.nullable || out.nullable) &&
                        (lk != k_dec || out.scale == -int32_t(node.imm));
      return ok_r ? ok : type;
    }
    auto const& rhs = types[nodes[node.children[1]].type_idx];
    int const s0 = lhs.scale, s1 = rhs.scale,
              gap    = out.scale - (node.op == mul ? s0 + s1 : std::min(s0, s1));
    bool const try_e = (node.on_error == error_policy::null_on_error);
    bool const ok_m =
      !((lhs.nullable || rhs.nullable || try_e) && !out.nullable) && lhs.id == rhs.id &&
      out.id == lhs.id &&
      ((lk == k_num && !node.flags) ||
       (lk == k_dec && std::abs(gap) <= 38 && (node.op == mul || std::abs(s0 - s1) <= 38)));
    return ok_m ? ok : type;
  }
};
}  // namespace

expr_ir_status validate_expr_ir(std::span<std::byte const> blob,
                                std::span<expr_type_desc const> input_schema) noexcept
{
  using enum expr_ir_status;
  bptr const raw = blob.data();
  if (!raw || blob.size() < 48U || blob.size() > max_expr_ir_bytes) return bounds;
  if (((reinterpret_cast<std::uintptr_t>(raw) | blob.size()) & 15U) != 0U) return align;
  auto const* hdr   = reinterpret_cast<expr_ir_header const*>(raw);
  uint32_t const nt = hdr->num_types, nn = hdr->num_nodes, no = hdr->num_outputs,
                 lb = hdr->literals_bytes;
  if (hdr->magic != expr_ir_magic || hdr->version != expr_ir_version || hdr->reserved ||
      hdr->total_bytes != blob.size() || !nt || nt > max_expr_ir_types || !nn ||
      nn > max_expr_ir_nodes || !no || no > max_expr_ir_outputs || lb > max_expr_ir_literal_bytes)
    return header;
  uint32_t const te = 48U + nt * 8U, nf = al16(te), of = nf + nn * 16U, oe = of + no * 2U,
                 lf = al16(oe);
  if (hdr->types_offset != 48U || hdr->nodes_offset != nf || hdr->outputs_offset != of ||
      hdr->literals_offset != lf || al16(lf + lb) != blob.size() || !zpad(raw, te, nf) ||
      !zpad(raw, oe, lf) || !zpad(raw, lf + lb, blob.size()))
    return bounds;
  for (uint32_t i = 0; i < nt; ++i)
    if (uint8_t(raw[48U + i * 8U + 7U]) > 1U) return type;
  auto const* types = reinterpret_cast<type_desc_t const*>(raw + 48U);
  auto const* nodes = reinterpret_cast<expr_node const*>(raw + nf);
  if (!std::all_of(types, types + nt, valid_type)) return type;
  node_checker const chk{types, nodes, input_schema, {raw + lf, lb}};
  for (uint32_t i = 0; i < nn; ++i) {
    uint8_t const op_ix = uint8_t(raw[nf + i * 16U]), pol = uint8_t(raw[nf + i * 16U + 1U]);
    if (!op_ix || op_ix >= std::size(k_op_meta)) return op;
    uint8_t const meta = k_op_meta[op_ix];
    if (pol > 2U || (!(meta & 64U) && pol != 0U)) return policy;
    auto const& nd = nodes[i];
    if (nd.type_idx >= nt) return type;
    if (nd.arity != (meta & 3U) || (nd.flags & ~((meta >> 2U) & 15U)) || (!(meta & 128U) && nd.imm))
      return dag;
    for (uint8_t k = 0; k < 3U; ++k)
      if (k < nd.arity ? nd.children[k] >= i : nd.children[k] != no_expr_node) return dag;
    if (auto const st = chk(nd); st != ok) return st;
  }
  auto const* outputs = reinterpret_cast<uint16_t const*>(raw + of);
  return std::all_of(outputs, outputs + no, [nn](uint16_t idx) { return idx < nn; }) ? ok : bounds;
}
}  // namespace cudf_spark
