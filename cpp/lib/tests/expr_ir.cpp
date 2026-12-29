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

#include <cudf_test/cudf_gtest.hpp>

#include <cudf_spark/expr_ir.hpp>
#include <malloc.h>

#include <array>
#include <cstdint>
#include <random>
#include <span>
#include <stdexcept>

namespace {
using namespace cudf_spark;
using enum expr_opcode;
using enum error_policy;
std::size_t heap_used() noexcept
{
#if defined(__GLIBC__) && __GLIBC_PREREQ(2, 33)
  return mallinfo2().uordblks;
#else
  return 0U;
#endif
}
TEST(ExprIrTest, BuilderDedupAndZeroAllocValidation)
{
  using enum expr_ir_status;
  using enum cudf::type_id;
  constexpr expr_type_desc i32{INT32}, ki{INT32, 0, 0, false}, d2{DECIMAL128, -2, 18};
  constexpr expr_type_desc d1{DECIMAL128, -1, 18}, b8{BOOL8}, str{STRING}, dt{DICTIONARY32};
  constexpr std::array sc{i32, d2, b8, dt}, bad_sc{i32, expr_type_desc{DECIMAL128, -4, 18}, b8, dt};
  auto const cv = [sc](std::span<std::byte const> s) { return validate_expr_ir(s, sc); };
  expr_ir_builder b;
  auto const c0 = b.add_node(column_ref, {}, i32), c1 = b.add_node(column_ref, {}, d2, {}, 0, 1);
  auto const c2 = b.add_node(column_ref, {}, b8, {}, 0, 2);
  auto const c3 = b.add_node(column_ref, {}, dt, {}, 0, 3);
  auto const k2 = b.add_literal(2, ki), m1 = b.add_node(mul, {c0, k2}, i32, null_on_error);
  EXPECT_EQ(b.add_node(mul, {b.add_literal(2, ki), c0}, i32, null_on_error), m1);
  auto const m3 = b.add_node(mul, {c0, k2}, i32, fail_with_row_index);
  auto const sl = b.add_node(if_else, {c2, m1, m3}, i32), d0 = b.add_node(sub, {c1, c1}, d2);
  auto const rn = b.add_node(round, {d0}, d1, {}, expr_flag_half_even, 1U);
  auto const js = b.add_node(json, {c3}, str, {}, 0, b.pool_string("$.x_\xF0\x9F\x9A\x80"));
  auto const st = b.add_node(literal, {}, str, {}, 0, b.pool_string("ok_\xE2\xA0\x80"));
  auto const r0 = b.add_node(round, {k2}, i32, null_on_error, 0, ~0U);
  auto v        = b.build({sl, rn, js, st, b.add_node(literal, {}, i32, {}, 1U), r0});
  auto const r  = b.build({b.add_node(round, {k2}, ki, null_on_error)});
  EXPECT_TRUE(m1 != m3 && b.add_literal<int64_t>(1, {TIMESTAMP_NANOSECONDS}) > r0);
  EXPECT_THROW((void)b.build({}), std::invalid_argument);
  EXPECT_THROW((void)b.add_node(add, {c0, 999U}, i32), std::invalid_argument);
  EXPECT_THROW((void)b.add_literal(-1, {INT64}), std::invalid_argument);
  EXPECT_THROW((void)b.add_literal(1, str), std::invalid_argument);
  auto bytes        = std::as_writable_bytes(std::span{v.words});
  auto const sp     = v.bytes();
  auto const* hdr   = reinterpret_cast<expr_ir_header const*>(sp.data());
  auto const h0     = heap_used();
  uint32_t const tb = hdr->total_bytes - 1U, oo = hdr->outputs_offset;
  uint32_t const nf = hdr->nodes_offset, lf = hdr->literals_offset;
  std::array const of{0U, tb, oo, 55U, 54U, nf, nf + 1U, nf + 6U, nf + 86U, lf + 32U, lf + 39U};
  std::array<uint8_t, 11> const vl{0, 1, 99, 2, 99, 0, 2, 0, 5, 7, 0xED};
  std::array const ex{header, bounds, bounds, type, type, op, policy, dag, dag, lit, lit};
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(sp.data()) & 15U, 0U);
  EXPECT_TRUE(cv(sp) == ok && validate_expr_ir(sp, bad_sc) == col && cv({}) == bounds);
  EXPECT_TRUE(cv(sp.subspan(1, 48)) == align && cv(sp.first(50)) == align && cv(r.bytes()) == type);
  std::mt19937_64 rng{0x57812026ULL};
  for (std::size_t i = 0; i < 523U; ++i) {
    std::size_t const pos = i < 11U ? of[i] : rng() % bytes.size();
    std::byte const prev  = bytes[pos];
    bytes[pos] = i < 11U ? std::byte{vl[i]} : (prev ^ static_cast<std::byte>(1U + rng() % 255U));
    auto const res = cv(sp);
    bytes[pos]     = prev;
    EXPECT_TRUE(i >= 11U || res == ex[i]);
  }
  EXPECT_EQ(heap_used(), h0);
}
}  // namespace
