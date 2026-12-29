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

namespace cudf_spark {
/// @brief Wire magic (`"EXIR"`), format version, child sentinel, capacity bounds, and node flags.
inline constexpr uint32_t expr_ir_magic = 0x52495845U, expr_ir_version = 1U;
inline constexpr uint32_t max_expr_ir_bytes = 1U << 20, max_expr_ir_literal_bytes = 65536U;
inline constexpr uint32_t max_expr_ir_types = 256U, max_expr_ir_nodes = 512U;
inline constexpr uint32_t max_expr_ir_outputs   = 128U;
inline constexpr uint16_t no_expr_node          = 0xFFFFU;
inline constexpr uint8_t expr_flag_null_literal = 1U, expr_flag_interim_decimal_round = 2U;
inline constexpr uint8_t expr_flag_disallow_quoted_qmark = 4U, expr_flag_half_even = 8U;
/// @brief Engine-neutral per-node runtime error handling policy.
enum class error_policy : uint8_t { unchecked = 0, null_on_error = 1, fail_with_row_index = 2 };
/// @brief Zero-allocation validation status returned by `validate_expr_ir`.
enum class expr_ir_status : uint8_t { ok, align, header, bounds, type, op, policy, dag, col, lit };
/// @brief Core expression DAG opcodes encoded in `expr_node::op`.
enum class expr_opcode : uint8_t { nop, column_ref, literal, add, sub, mul, if_else, round, json };
/// @brief 48-byte 16-byte aligned header at byte offset `0` of a serialized expression IR blob.
struct alignas(16) expr_ir_header {
  uint32_t magic{expr_ir_magic}, version{expr_ir_version}, total_bytes{0}, num_types{0};
  uint32_t num_nodes{0}, num_outputs{0}, types_offset{0}, nodes_offset{0};
  uint32_t outputs_offset{0}, literals_offset{0}, literals_bytes{0}, reserved{0};
};
/// @brief 8-byte logical data type descriptor supporting primitives, decimals, strings, and dicts.
struct alignas(8) expr_type_desc {
  cudf::type_id id{cudf::type_id::EMPTY};
  int16_t scale{0};
  uint8_t precision{0};
  bool nullable{true};
  friend constexpr bool operator==(expr_type_desc const&, expr_type_desc const&) = default;
};
/// @brief 16-byte aligned topological expression DAG node.
struct alignas(16) expr_node {
  expr_opcode op{expr_opcode::nop};
  error_policy on_error{error_policy::unchecked};
  uint8_t arity{0}, flags{0};
  uint16_t type_idx{0};
  std::array<uint16_t, 3> children{no_expr_node, no_expr_node, no_expr_node};
  uint32_t imm{0};
  friend constexpr bool operator==(expr_node const&, expr_node const&) = default;
};
/// @brief 16-byte aligned POD word backing `expr_ir_blob` in standard C++20.
struct alignas(16) expr_ir_word {
  uint64_t lo{}, hi{};
};
static_assert(sizeof(expr_ir_header) == 48 && sizeof(expr_type_desc) == 8 && sizeof(bool) == 1 &&
              sizeof(expr_node) == 16 && sizeof(expr_ir_word) == 16 && alignof(expr_node) == 16);
/// @brief Owning 16-byte aligned serialized expression IR buffer.
struct expr_ir_blob {
  std::vector<expr_ir_word> words{};
  /// @brief Returns a read-only byte span viewing the 16-byte aligned serialized IR buffer.
  [[nodiscard]] auto bytes() const noexcept { return std::as_bytes(std::span{words}); }
};
/// @brief Host builder deduplicating types, pooled literals, commutative operands, and CSE nodes.
struct expr_ir_builder {
  using index_list = std::initializer_list<uint16_t>;
  std::vector<expr_type_desc> types{};
  std::vector<expr_node> nodes{};
  std::vector<std::byte> literals{};
  /// @brief Interns a 4-byte length-prefixed UTF-8 string in the literal pool.
  /// @param utf8 UTF-8 string payload
  /// @return 16-byte aligned byte offset within the literal pool
  /// @throws std::invalid_argument If pooling exceeds `max_expr_ir_literal_bytes`
  uint32_t pool_string(std::string_view utf8)
  {
    req(utf8.size() <= max_expr_ir_literal_bytes - 4U, "String size");
    auto const len = static_cast<uint32_t>(utf8.size());
    std::vector<std::byte> buf(4U + len);
    std::memcpy(buf.data(), &len, 4U);
    if (len > 0U) { std::memcpy(buf.data() + 4U, utf8.data(), len); }
    return pool(buf);
  }
  /// @brief Appends or CSE-deduplicates an `expr_node` (canonicalizing commutative child order).
  /// @param op Node opcode
  /// @param ch Topological child indices (`0..3` elements, each `< nodes.size()`)
  /// @param td Output logical type descriptor
  /// @param on_error Per-node runtime error handling policy
  /// @param flags Opcode-specific bitmask flags
  /// @param imm Immediate column index, literal offset, or bit-cast rounding scale
  /// @return Deduplicated `uint16_t` node index
  /// @throws std::invalid_argument If arity/child bounds are invalid or table capacity is exceeded
  uint16_t add_node(expr_opcode op,
                    index_list ch,
                    expr_type_desc td,
                    error_policy on_error = error_policy::unchecked,
                    uint8_t flags         = 0,
                    uint32_t imm          = 0)
  {
    req(ch.size() <= 3U && (!ch.size() || std::ranges::max(ch) < nodes.size()), "Child");
    expr_node nd{
      op, on_error, static_cast<uint8_t>(ch.size()), flags, intern(types, td, max_expr_ir_types)};
    nd.imm = imm;
    std::copy_n(ch.begin(), ch.size(), nd.children.begin());
    bool const comm = nd.arity == 2U && (op == expr_opcode::add || op == expr_opcode::mul);
    if (comm && nd.children[0] > nd.children[1]) { std::swap(nd.children[0], nd.children[1]); }
    return intern(nodes, nd, max_expr_ir_nodes);
  }
  /// @brief Pools a trivially copyable fixed-width scalar and adds a deduplicated `literal` node.
  /// @tparam T Trivially copyable scalar type of size `1`, `2`, `4`, `8`, or `16` bytes
  /// @param v Scalar value to pool
  /// @param td Logical type descriptor whose fixed byte width must match `sizeof(T)`
  /// @return Deduplicated `uint16_t` node index
  /// @throws std::invalid_argument If `sizeof(T)` mismatches `td.id` or capacity is exceeded
  template <typename T>
  uint16_t add_literal(T const& v, expr_type_desc td)
  {
    static_assert(std::is_trivially_copyable_v<T> && sizeof(T) <= 16);
    req(sizeof(T) == fixed_width(td.id), "Literal width");
    return add_node(expr_opcode::literal, {}, td, {}, 0, pool(std::as_bytes(std::span{&v, 1})));
  }
  /// @brief Serializes the accumulated DAG and outputs into a 16-byte aligned `expr_ir_blob`.
  /// @param outputs Non-empty list of output node indices (`[1, max_expr_ir_outputs]`)
  /// @return 16-byte aligned serialized `expr_ir_blob`
  /// @throws std::invalid_argument If `outputs` is empty, oversized, or references invalid nodes
  [[nodiscard]] expr_ir_blob build(index_list outputs) const
  {
    uint32_t const nt = types.size(), nn = nodes.size(), no = outputs.size(), lb = literals.size();
    req(no > 0U && no <= max_expr_ir_outputs && std::ranges::max(outputs) < nn, "Outputs");
    uint32_t const nf = a16(48 + nt * 8), o = nf + nn * 16, l = a16(o + no * 2), t = a16(l + lb);
    expr_ir_blob blob{std::vector<expr_ir_word>(t / 16U)};
    auto* const dst = std::as_writable_bytes(std::span{blob.words}).data();
    expr_ir_header const hdr{expr_ir_magic, 1U, t, nt, nn, no, 48U, nf, o, l, lb, 0U};
    std::memcpy(dst, &hdr, 48U);
    std::memcpy(dst + 48U, types.data(), nt * 8U);
    std::memcpy(dst + nf, nodes.data(), nn * 16U);
    std::memcpy(dst + o, std::data(outputs), no * 2U);
    if (lb > 0U) { std::memcpy(dst + l, literals.data(), lb); }
    return blob;
  }

 private:
  static std::size_t fixed_width(cudf::type_id id) noexcept;
  static constexpr uint32_t a16(uint64_t v) { return static_cast<uint32_t>((v + 15U) & ~15ULL); }
  static void req(bool ok, char const* m) { ok ? void() : throw std::invalid_argument{m}; }
  template <typename T>
  static uint16_t intern(std::vector<T>& vec, T const& item, uint32_t lim)
  {
    auto const slot = static_cast<uint16_t>(std::ranges::find(vec, item) - vec.begin());
    req(slot < lim, "IR full");
    if (slot == vec.size()) { vec.push_back(item); }
    return slot;
  }
  uint32_t pool(std::span<std::byte const> buf)
  {
    for (uint32_t k = 0; k + buf.size() <= literals.size(); k += 16U)
      if (buf.empty() || !std::memcmp(&literals[k], buf.data(), buf.size())) { return k; }
    uint32_t const off = a16(literals.size());
    req(uint64_t{off} + buf.size() <= max_expr_ir_literal_bytes, "Literal overflow");
    literals.resize(off + buf.size());
    if (!buf.empty()) { std::memcpy(&literals[off], buf.data(), buf.size()); }
    return off;
  }
};
/// @brief Validates a serialized expression IR buffer against `input_schema` with zero allocations.
/// @param blob Candidate 16-byte aligned serialized expression IR byte span
/// @param input_schema Logical type descriptors of the available input table columns
/// @return `expr_ir_status::ok` if valid, or the specific first validation failure status
[[nodiscard]] expr_ir_status validate_expr_ir(
  std::span<std::byte const> blob, std::span<expr_type_desc const> input_schema) noexcept;
}  // namespace cudf_spark
