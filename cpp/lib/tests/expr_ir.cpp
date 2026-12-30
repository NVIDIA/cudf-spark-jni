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

#include <cudf/types.hpp>

#include <cudf_spark/expr_ir.hpp>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>

namespace {
auto bump(int dn = 0) noexcept
{
  static std::atomic<int> cn{0};
  return cn.fetch_add(dn);
}
auto* chk_p(auto* p0, std::size_t) { return p0 ? p0 : throw std::bad_alloc{}; }
using namespace cudf_spark_jni;
using enum cudf::type_id;
using enum error_policy;
using enum expr_ir_status;
using enum expr_opcode;
constexpr expr_type_desc ti{INT32}, tki{INT32, 0, 0, false}, tb8{BOOL8}, ts0{STRING};
constexpr expr_type_desc td2{DECIMAL128, -2, 18}, td1{DECIMAL128, -1, 18}, td0{DECIMAL128, 0, 18};
constexpr expr_type_desc td8{DECIMAL128, -38, 38}, td7{DECIMAL128, -37, 38}, tdt{DICTIONARY32};
constexpr expr_type_desc td6{DECIMAL64, -2, 10}, tdn{DECIMAL32, 2, 4}, tdi{DECIMAL128, 0, 38};
constexpr std::array k_sc{ti, td2, tb8, tdt, td8, td6, tdn};
constexpr std::array bsc{expr_type_desc{td8.id, -38, 1}, td2, tb8, tdt, td8, td6, tdn};
void one_bad(auto fn) { EXPECT_THROW((void)fn(), std::invalid_argument); }
void bad(auto... fns) { (one_bad(fns), ...); }
using wm = std::tuple<uint32_t, uint8_t, expr_ir_status>;
expr_ir_status cv(expr_byte_span s0) { return validate_expr_ir(s0, k_sc); }
TEST(ExprIrTest, BuilderDedupLimitsUtf8MemoizationAndValidation)
{
  expr_ir_builder ir, c0;
  for (uint32_t i = 0; i < k_sc.size(); ++i)
    (void)ir.add_node(column_ref, {}, k_sc[i], {}, 0, i);
  auto k2 = ir.add_literal(2, tki), m1 = ir.add_node(mul, {0, k2}, ti, null_on_error);
  auto sl = ir.add_node(if_else, {2, m1, ir.add_node(mul, {0, k2}, ti, fail_with_row_index)}, ti);
  auto ds = ir.add_node(sub, {1, 1}, td2), r1 = ir.add_node(round, {ds}, td1, {}, 8, 1);
  uint32_t sf = ir.pool_string("ok_\xE2\xA0\x80"), nl = ir.add_node(literal, {}, {INT64}, {}, 1);
  auto r4 = ir.add_node(round, {ds}, td2, {}, 0, 4), rn = ir.add_node(round, {ds}, td0, {}, 8, ~0U);
  auto dm = ir.add_node(mul, {4, 4}, td7, {}, 2), r0 = ir.add_node(round, {k2}, ti, null_on_error);
  auto js = ir.add_node(json, {3}, ts0, {}, 0, ir.pool_string("$.x\xF0\x9F\x9A\x80"));
  auto st = ir.add_node(literal, {}, ts0, {}, 0, sf), da = ir.add_node(add, {4, 4}, tdi);
  auto ts = ir.add_literal<int64_t>(4, {TIMESTAMP_NANOSECONDS}), b1 = ir.add_literal(true, tb8);
  auto vb               = ir.build({k2, sl, r1, r4, rn, dm, js, st, r0, ts, da, uint16_t(nl), b1});
  std::string const s64 = std::string(65'528U, 'a') + "\xF0\x9F\x9A\x80";
  uint16_t cur = c0.add_node(column_ref, {}, ts0), oob = uint16_t(b1 + 1U + c0.pool_string(s64));
  for (int i = 1; i < 512; ++i)
    i < 256 ? void(c0.add_node(literal, {}, {td8.id, int16_t(-i / 31), uint8_t(8 + i % 31)}, {}, 1))
            : void(cur = c0.add_node(json, {cur}, ts0));
  bad([&ir] { return ir.build(std::array<uint16_t, 129>{}); }, [&ir] { return ir.build({}); });
  bad([&ir] { ir.add_node(add, {0, 0, 0, 0}, ti); }, [&ir] { ir.add_literal(1, ts0); });
  bad([&ir, &s64] { ir.pool_string(s64); }, [&ir, &s64] { ir.pool_string(s64 + 'a'); });
  bad([&ir, oob] { return ir.build({oob}); }, [&c0] { c0.add_literal(1, ti); });
  bad([&ir, oob] { ir.add_node(round, {oob}, ti); }, [&ir] { ir.add_literal(-1, {INT64}); });
  EXPECT_THROW((void)c0.add_node(json, {cur}, ts0), std::invalid_argument);
  auto const cb = c0.build({cur});
  EXPECT_TRUE(ir.add_literal(2, tki) == k2 && ir.add_node(mul, {k2, 0}, ti, null_on_error) == m1);
  alignas(16) static std::array<std::byte, max_expr_ir_bytes + 16U> const hg{};
  auto mb       = std::as_writable_bytes(std::span{vb.words});
  auto const hr = *reinterpret_cast<expr_ir_header const*>(mb.data());
  auto nf = hr.nodes_offset, lf = hr.literals_offset, oo = hr.outputs_offset, ls = lf + sf;
  auto te = 48 + hr.num_types * 8, oe = oo + hr.num_outputs * 2, zl = nf + sl * 16;
  auto z0 = nf + nl * 16, zj = nf + js * 16, zr = nf + r0 * 16, zm = nf + m1 * 16;
  auto zs = nf + st * 16, z4 = nf + r4 * 16, zn = nf + rn * 16, z2 = nf + k2 * 16;
  constexpr auto hd = header, bd = bounds, tp = type, pl = policy, dg = dag, cl = col, lt = lit;
  auto cw = [mb, rn = std::mt19937_64{0x5781'2026ULL}]<std::size_t N>(wm const(&ms)[N],
                                                                      int fz = 0) mutable {
    for (std::size_t i = 0; i < N + std::size_t(fz); ++i) {
      auto [mp, mv, me] = i < N ? ms[i] : wm{rn() % mb.size(), 1 + rn() % 9, ok};
      auto const prev   = mb[mp];
      mb[mp]            = i < N ? std::byte{mv} : (prev ^ std::byte{mv});
      auto const res    = validate_expr_ir(mb, k_sc);
      mb[mp]            = prev;
      EXPECT_TRUE(i < N ? res == me : uint8_t(res) <= uint8_t(lit));
    }
  };
  auto const a0 = bump();
  EXPECT_TRUE(!c0.pool_string(s64) && a0 && cv(vb.bytes()) == ok && cv({}) == bd && cv(hg) == bd);
  EXPECT_TRUE(cv(mb.first(32)) == bd && cv(mb.first(50)) == align && cv(mb.subspan(1)) == align &&
              validate_expr_ir(cb.bytes(), {&ts0, 1}) == ok && validate_expr_ir(mb, bsc) == cl);
  cw({{zm + 3, 2, tp}, {zm + 8, 1, tp}, {z4 + 4, 8, tp}, {zn + 4, 8, tp}, {20, 129, hd}});
  cw({{nf + 2, 1, dg}, {nf + 3, 1, dg}, {nf + 6, 0, dg}, {nf + 4, 7, cl}, {nf + 4, 1, cl}});
  cw({{z0 + 4, 3, tp}, {z0 + 4, 7, lt}, {zj + 6, 0, tp}, {zr + 4, 7, tp}, {zr + 3, 1, dg}});
  cw({{zr + 8, 0, dg}, {zl + 6, 0, tp}, {zl + 8, 1, tp}, {zl + 4, 7, tp}, {zm + 4, 7, tp}});
  cw({{102, 10, tp}, {120, 24, tp}, {oo, 99, bd}, {48, 99, tp}, {60, 39, tp}, {151, 0, tp}});
  cw({{z2 + 12, 2, lt}, {zs + 12, 1, lt}, {140, 0xDC, tp}, {nf + 1, 3, pl}, {nf + 1, 1, pl}});
  cw({{20, 0, hd}, {42, 2, hd}, {44, 1, hd}, {28, 0, bd}, {32, 0, bd}, {36, 0, bd}, {te, 1, bd}});
  cw({{oe, 1, bd}, {55, 2, tp}, {52, 1, tp}, {54, 1, tp}, {62, 1, tp}, {62, 0, tp}, {nf, 0, op}});
  cw({{z0 + 12, 16, lt}, {zj + 12, 99, lt}, {lf + 64, 2, lt}, {zl + 12, 1, dg}, {zl + 8, sl, dg}});
  cw({{uint32_t(mb.size() - 1), 1, bd}, {zr + 15, 0x80, tp}, {ls + 8, 0x20, lt}, {nf + 4, 99, tp}});
  cw({{ls + 9, 0xC2, lt}, {ls + 7, 0xC0, lt}, {ls + 7, 0xED, lt}, {nf + 12, 99, cl}, {24, 64, bd}});
  cw({{156, 1, tp},
      {ls, 99, lt},
      {8, 16, hd},
      {12, 0, hd},
      {13, 1, hd},
      {16, 0, hd},
      {17, 2, hd},
      {nf, 9, op},
      {0, 0, hd},
      {4, 2, hd}},
     1'000);
  EXPECT_EQ(bump(), a0);
}
}  // namespace
#if defined(__SANITIZE_ADDRESS__)
extern "C" void __sanitizer_malloc_hook(void const volatile*, std::size_t) noexcept { bump(1); }
#else
void* operator new(std::size_t sz)
{
  return chk_p(std::malloc(sz ? sz : 1U), std::size_t(bump(1)));
}
void operator delete(void* p0) noexcept { std::free(p0); }
void operator delete(void* p0, std::size_t) noexcept { std::free(p0); }
#endif
