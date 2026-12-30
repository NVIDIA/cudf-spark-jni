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

#include <cudf/types.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <span>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <vector>

namespace cudf_spark_jni {
using expr_byte_span                    = std::span<std::byte const>;
inline constexpr uint32_t expr_ir_magic = 0x5249'5845U, expr_ir_version = 1U, expr_ir_align = 16U;
inline constexpr uint32_t max_expr_ir_bytes = 1U << 20, max_expr_ir_types = 256U;
inline constexpr uint32_t max_expr_ir_literal_bytes = 65'536U, max_expr_ir_nodes = 512U;
inline constexpr uint32_t max_expr_ir_outputs   = 128U;
inline constexpr uint16_t no_expr_node          = 0xFFFFU;
inline constexpr uint8_t expr_flag_null_literal = 1U, expr_flag_interim_decimal_round = 2U;
inline constexpr uint8_t expr_flag_disallow_quoted_qmark = 4U, expr_flag_half_even = 8U;
enum class error_policy : uint8_t { unchecked = 0, null_on_error = 1, fail_with_row_index = 2 };
enum class expr_ir_status : uint8_t { ok, align, header, bounds, type, op, policy, dag, col, lit };
enum class expr_opcode : uint8_t { nop, column_ref, literal, add, sub, mul, if_else, round, json };
struct alignas(expr_ir_align) expr_ir_header {
  uint32_t magic{expr_ir_magic}, version{expr_ir_version}, total_bytes{0}, num_types{0};
  uint32_t num_nodes{0}, num_outputs{0}, types_offset{sizeof(expr_ir_header)}, nodes_offset{0};
  uint32_t outputs_offset{0}, literals_offset{0}, literals_bytes{0}, reserved{0};
  friend constexpr bool operator==(expr_ir_header const&, expr_ir_header const&) = default;
};
struct alignas(8) expr_type_desc {
  cudf::type_id id{cudf::type_id::EMPTY};
  int16_t scale{0};
  uint8_t precision{0};
  bool nullable{true};
  friend constexpr bool operator==(expr_type_desc const&, expr_type_desc const&) = default;
};
struct alignas(expr_ir_align) expr_node {
  expr_opcode op{expr_opcode::nop};
  error_policy on_error{error_policy::unchecked};
  uint8_t arity{0}, flags{0};
  uint16_t type_idx{0};
  std::array<uint16_t, 3> children{no_expr_node, no_expr_node, no_expr_node};
  uint32_t imm{0};
  friend constexpr bool operator==(expr_node const&, expr_node const&) = default;
};
struct alignas(expr_ir_align) expr_ir_word {
  uint64_t lo{}, hi{};
};
static_assert(sizeof(expr_ir_header) == 48 && sizeof(expr_type_desc) == 8 && sizeof(bool) == 1 &&
              sizeof(expr_node) == 16 && sizeof(expr_ir_word) == 16 && alignof(expr_node) == 16);
constexpr uint32_t align_expr_ir(uint64_t x0) { return (x0 + 15U) & ~uint64_t{expr_ir_align - 1U}; }
constexpr expr_ir_header make_expr_ir_header(uint32_t nt, uint32_t nn, uint32_t no, uint32_t lb)
{
  uint32_t const nodes_off = align_expr_ir(sizeof(expr_ir_header) + nt * sizeof(expr_type_desc));
  uint32_t const of0       = nodes_off + nn * sizeof(expr_node);
  uint32_t const lf0       = align_expr_ir(of0 + no * sizeof(uint16_t));
  return {.version         = expr_ir_version,
          .total_bytes     = align_expr_ir(lf0 + lb),
          .num_types       = nt,
          .num_nodes       = nn,
          .num_outputs     = no,
          .nodes_offset    = nodes_off,
          .outputs_offset  = of0,
          .literals_offset = lf0,
          .literals_bytes  = lb};
}
struct expr_ir_blob {
  std::vector<expr_ir_word> words{};
  [[nodiscard]] expr_byte_span bytes() const noexcept { return std::as_bytes(std::span{words}); }
};
class expr_ir_builder {
 public:
  using enum expr_opcode;
  using ids  = std::initializer_list<uint16_t>;
  using td_t = expr_type_desc;
  using ep_t = error_policy;
  uint32_t pool_string(std::string_view sv)
  {
    auto const len = static_cast<uint32_t>(sv.size());
    return pool(std::as_bytes(std::span{&len, 1}), std::as_bytes(std::span{sv}));
  }
  uint16_t add_node(expr_opcode op, ids ch, td_t td, ep_t pl = {}, uint8_t fl = 0, uint32_t im = 0)
  {
    require(ch.size() <= 3U && (ch.size() == 0U || std::ranges::max(ch) < nodes_.size()), "Child");
    expr_node nd{.op = op, .on_error = pl, .arity = uint8_t(ch.size()), .flags = fl, .imm = im};
    nd.type_idx = intern(types_, td, max_expr_ir_types);
    std::copy_n(ch.begin(), ch.size(), nd.children.begin());
    if (nd.arity == 2U && (op == add || op == mul) && nd.children[0] > nd.children[1])
      nd.children = {nd.children[1], nd.children[0], no_expr_node};
    return intern(nodes_, nd, max_expr_ir_nodes);
  }
  template <typename T>
    requires(std::is_trivially_copyable_v<T> && sizeof(T) <= 16)
  uint16_t add_literal(T const& v0, td_t td)
  {
    return add_node(literal, {}, td, {}, 0, pool(std::as_bytes(std::span{&v0, 1}), {}, fw(td.id)));
  }
  [[nodiscard]] expr_ir_blob build(std::span<uint16_t const> outs) const
  {
    uint32_t const nt = types_.size(), nn = nodes_.size(), no = outs.size(), lb = lits_.size();
    bool const ok_b = nt && nt <= max_expr_ir_types && nn && nn <= max_expr_ir_nodes &&
                      lb <= max_expr_ir_literal_bytes && no && no <= max_expr_ir_outputs;
    require(ok_b && std::ranges::max(outs) < nn, "Outputs");
    auto const hdr = make_expr_ir_header(nt, nn, no, lb);
    expr_ir_blob blob{std::vector<expr_ir_word>(hdr.total_bytes / sizeof(expr_ir_word))};
    auto* const dst = reinterpret_cast<std::byte*>(blob.words.data());
    std::memcpy(dst, &hdr, sizeof(hdr));
    std::memcpy(dst + hdr.types_offset, types_.data(), nt * sizeof(td_t));
    std::memcpy(dst + hdr.nodes_offset, nodes_.data(), nn * sizeof(expr_node));
    std::memcpy(dst + hdr.outputs_offset, outs.data(), no * sizeof(uint16_t));
    std::copy_n(lits_.data(), lb, dst + hdr.literals_offset);
    return blob;
  }
  [[nodiscard]] auto build(ids outs) const { return build({outs.begin(), outs.size()}); }

 private:
  static int fw(cudf::type_id id) noexcept;
  static void require(bool ok, char const* msg) { ok ? void() : throw std::invalid_argument{msg}; }
  static uint16_t intern(auto& items, auto const& item, std::size_t limit)
  {
    auto const slot = static_cast<std::size_t>(std::ranges::find(items, item) - items.begin());
    if (require(slot < limit, "IR full"); slot == items.size()) { items.push_back(item); }
    return static_cast<uint16_t>(slot);
  }
  uint32_t pool(expr_byte_span h0, expr_byte_span t0 = {}, int req_w = -1)
  {
    std::size_t const sz = h0.size() + t0.size();
    require((req_w < 0 || int(h0.size()) == req_w) && sz <= max_expr_ir_literal_bytes, "Literal");
    for (uint32_t k = 0; k + sz <= lits_.size(); k += expr_ir_align)
      if (std::equal(h0.begin(), h0.end(), &lits_[k]) &&
          std::equal(t0.begin(), t0.end(), &lits_[k + h0.size()]))
        return k;
    uint32_t const off = align_expr_ir(lits_.size());
    require(uint64_t{off} + sz <= max_expr_ir_literal_bytes, "Literal overflow");
    lits_.resize(off + sz);
    std::copy_n(t0.data(), t0.size(), std::copy_n(h0.data(), h0.size(), &lits_[off]));
    return off;
  }
  std::vector<td_t> types_{};
  std::vector<expr_node> nodes_{};
  std::vector<std::byte> lits_{};
};
[[nodiscard]] expr_ir_status validate_expr_ir(expr_byte_span b0,
                                              std::span<expr_type_desc const> s0) noexcept;
}  // namespace cudf_spark_jni
