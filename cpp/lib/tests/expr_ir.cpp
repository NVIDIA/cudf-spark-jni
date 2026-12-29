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
#elif defined(__GLIBC__)
  return static_cast<std::size_t>(mallinfo().uordblks);
#else
  return 0U;
#endif
}
TEST(ExprIrTest, BuilderDedupAndZeroAllocValidation)
{
  using enum expr_ir_status;
  using enum cudf::type_id;
  constexpr expr_type_desc i32{INT32}, ki{INT32, 0, 0, false}, d2{DECIMAL128, -2, 18};
  constexpr expr_type_desc d1{DECIMAL128, -1, 18}, b8{BOOL8, 0, 0, false}, str{STRING};
  expr_type_desc const dt{DICTIONARY32}, sc[]{i32, d2, b8, dt};
  expr_type_desc const bad_sc[]{i32, {DECIMAL128, -4, 18}, b8, dt};
  expr_ir_builder ir;
  auto const c0 = ir.add_node(column_ref, {}, i32), c1 = ir.add_node(column_ref, {}, d2, {}, 0, 1);
  auto const c2 = ir.add_node(column_ref, {}, b8, {}, 0, 2);
  auto const c3 = ir.add_node(column_ref, {}, dt, {}, 0, 3);
  auto const k2 = ir.add_literal<int32_t>(2, ki);
  auto const m1 = ir.add_node(mul, {c0, k2}, i32, null_on_error);
  auto const m2 = ir.add_node(mul, {ir.add_literal(2, ki), c0}, i32, null_on_error);
  auto const m3 = ir.add_node(mul, {c0, k2}, i32, fail_with_row_index);
  auto const rn =
    ir.add_node(round, {ir.add_node(sub, {c1, c1}, d2)}, d1, {}, expr_flag_half_even, 1U);
  auto const sl = ir.add_node(if_else, {c2, m1, m3}, i32);
  auto const js = ir.add_node(json, {c3}, str, {}, 0, ir.pool_string("$.x_\xF0\x9F\x9A\x80"));
  auto const st = ir.add_node(literal, {}, str, {}, 0, ir.pool_string("ok_\xE2\xA0\x80"));
  auto const nl = ir.add_node(literal, {}, i32, {}, expr_flag_null_literal);
  EXPECT_TRUE(m1 == m2 && m1 != m3);
  EXPECT_THROW((void)ir.build({}), std::invalid_argument);
  EXPECT_THROW((void)ir.add_node(add, {c0, 999U}, i32), std::invalid_argument);
  auto valid = ir.build({m1, m3, rn, sl, js, st, nl});
  auto bytes = std::as_writable_bytes(std::span{valid.words});
  std::span<std::byte const> const sp{valid};
  auto const* hdr   = reinterpret_cast<expr_ir_header const*>(sp.data());
  auto const h0     = heap_used();
  uint32_t const tb = hdr->total_bytes - 1U, oo = hdr->outputs_offset;
  uint32_t const nf = hdr->nodes_offset, lf = hdr->literals_offset;
  uint32_t const of[]{0, tb, oo, 55, 54, nf, nf + 1, nf + 6, nf + 86, lf + 32, lf + 39};
  uint8_t const vl[]{0, 1, 99, 2, 99, 0, 2, 0, 5, 7, 0xED};
  expr_ir_status const ex[]{header, bounds, bounds, type, type, op, policy, dag, dag, lit, lit};
  EXPECT_TRUE(validate_expr_ir(sp, sc) == ok &&
              !(reinterpret_cast<std::uintptr_t>(sp.data()) & 15U));
  EXPECT_TRUE(validate_expr_ir({}, sc) == bounds && validate_expr_ir(sp, bad_sc) == col);
  EXPECT_TRUE(validate_expr_ir(sp.subspan(1, 64), sc) == align &&
              validate_expr_ir(sp.subspan(0, 50), sc) == align);
  std::mt19937_64 rng{0x57812026ULL};
  for (std::size_t i = 0; i < 523U; ++i) {
    std::size_t const pos = i < 11U ? of[i] : rng() % bytes.size();
    std::byte const prev  = bytes[pos];
    bytes[pos]            = i < 11U ? std::byte{vl[i]} : (prev ^ std::byte(1U + rng() % 255U));
    auto const res        = validate_expr_ir(valid, sc);
    bytes[pos]            = prev;
    EXPECT_TRUE(i >= 11U || res == ex[i]);
  }
  EXPECT_EQ(heap_used(), h0);
}
}  // namespace
